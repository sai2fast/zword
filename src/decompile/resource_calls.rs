//! PE resources named by the calls that load them (semantic row 82).
//!
//! A call to `LoadStringW`, `FormatMessageW` (from a module), `FindResource`
//! (and the `LoadResource` of its result), `DialogBoxParamW`,
//! `CreateDialogParamW`, `LoadMenuW` or `LoadIconW` whose resource ID is a
//! constant and whose module handle is soundly the image's own module gets a
//! trailing comment naming the resource: the text of a string or message,
//! the caption and control count of a dialog, the top-level items of a menu.
//!
//! What is observed: the constant ID (an operand the function computes as
//! a constant) and the resource bytes (read from the image or from a `.mui`
//! file linked to it, with that file's MUI checksum compared to the
//! image's). What is inferred: that the call loads that resource, which
//! rests on the module handle and on the documented meaning of the
//! arguments. The comment says `inferred: loads ...`.
//!
//! The module handle is the image's own when it is a constant equal to the
//! image base (`__ImageBase`, `HINST_THISCOMPONENT`); for an EXE, the result
//! of `GetModuleHandleW(NULL)`, or NULL itself for the calls documented to
//! search the process image then (`FormatMessage`, `FindResource`,
//! `LoadResource`); or, on x86-64, the first argument of the image's DLL
//! entry point or of a function a symbol names `WinMain`, `wWinMain` or
//! `DllMain`. Anything else is not annotated.
//!
//! The pass reads the call table and the simplified function the emitter
//! printed, and appends to the lines it printed; the call text, tokens and
//! every other document stay as they are. The resources come through
//! [`CalleeSource::resource_note`], whose answers are recorded with the
//! saved output like every other callee answer.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::fast_hash::FastHashMap;

use crate::pe_resources::{
    Bytes, DecodeOptions, Decoded, Limits, RT_DIALOG, RT_GROUP_ICON, RT_MENU, RT_MESSAGETABLE,
    RT_STRING, ResKey, ResourceReader, State,
};

use super::calls::{CallTable, CalleeKind, CalleeSource, RecoveredCall};
use super::hir::{Function, Op, ValueId};
use super::pipeline::{Output, SsaDocument};

/// Notes added to one function at most.
pub(crate) const MAX_NOTES: usize = 32;
/// Characters of resource text shown in one note.
pub(crate) const MAX_TEXT_CHARS: usize = 120;
/// Top-level menu items named in one note.
const MAX_MENU_ITEMS: usize = 8;

const KIND_STRING: u64 = 1;
const KIND_MESSAGE: u64 = 2;
const KIND_DIALOG: u64 = 3;
const KIND_MENU: u64 = 4;
const KIND_ICON: u64 = 5;
const KIND_RESOURCE: u64 = 6;
const KIND_MODULE: u64 = 15;

/// The query whose answer describes the image itself:
/// `pe <image base> <entry> <exe|dll>`.
pub(crate) const MODULE_QUERY: u64 = KIND_MODULE << 60;

/// A query for a string, dialog, menu or icon group with a 16-bit ID.
fn id_query(kind: u64, id: u16) -> u64 {
    kind << 60 | u64::from(id)
}

/// A query for a message: its 32-bit ID and the language the call asks
/// for (0: the default selection).
fn message_query(id: u32, language: u16) -> u64 {
    KIND_MESSAGE << 60 | u64::from(language) << 32 | u64::from(id)
}

/// A query for a resource of any type, by numeric type and ID.
fn resource_query(resource_type: u16, id: u16, language: u16) -> u64 {
    KIND_RESOURCE << 60 | u64::from(language) << 32 | u64::from(resource_type) << 16 | u64::from(id)
}

/// The resource loaders this pass knows, by import name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Api {
    LoadString,
    FormatMessage,
    FindResource,
    FindResourceEx,
    LoadResource,
    Dialog,
    Menu,
    Icon,
    GetModuleHandle,
}

fn api(name: &str) -> Option<Api> {
    Some(match name {
        "LoadStringW" | "LoadStringA" => Api::LoadString,
        "FormatMessageW" | "FormatMessageA" => Api::FormatMessage,
        "FindResourceW" | "FindResourceA" => Api::FindResource,
        "FindResourceExW" | "FindResourceExA" => Api::FindResourceEx,
        "LoadResource" => Api::LoadResource,
        "DialogBoxParamW" | "DialogBoxParamA" | "CreateDialogParamW" | "CreateDialogParamA" => {
            Api::Dialog
        }
        "LoadMenuW" | "LoadMenuA" => Api::Menu,
        "LoadIconW" | "LoadIconA" => Api::Icon,
        "GetModuleHandleW" | "GetModuleHandleA" => Api::GetModuleHandle,
        _ => return None,
    })
}

/// Whether a graph is one row 82 is for: PE32+ x86-64 code that calls a
/// resource loader through an import slot the graph names.
pub(crate) fn graph_calls_resource_loader(graph: &crate::analysis::FunctionGraph) -> bool {
    graph.format == "pe"
        && graph.architecture == "x86_64"
        && graph
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .any(|instruction| {
                instruction
                    .pe_import
                    .as_ref()
                    .and_then(|import| import.target.name.as_ref())
                    .and_then(|name| api(&name.text))
                    .is_some_and(|api| api != Api::GetModuleHandle)
            })
}

/// What the module query says about the image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ImageFacts {
    base: u64,
    entry: u64,
    dll: bool,
}

fn image_facts(answer: &str) -> Option<ImageFacts> {
    let mut words = answer.split(' ');
    let hex = |word: Option<&str>| u64::from_str_radix(word?.strip_prefix("0x")?, 16).ok();
    (words.next()? == "pe").then_some(())?;
    let base = hex(words.next())?;
    let entry = hex(words.next())?;
    let dll = match words.next()? {
        "dll" => true,
        "exe" => false,
        _ => return None,
    };
    Some(ImageFacts { base, entry, dll })
}

/// The answer of the module query for an image.
pub(crate) fn module_answer(base: u64, entry: u64, dll: bool) -> String {
    format!(
        "pe {base:#x} {entry:#x} {}",
        if dll { "dll" } else { "exe" }
    )
}

/// Why a module handle is taken to be the image's own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Module {
    /// A constant equal to the image base.
    ImageBase,
    /// NULL, which some calls take to mean the process image.
    Null,
    /// `GetModuleHandle(NULL)`: the process image.
    ProcessHandle,
    /// The instance argument of the entry point or of a named `WinMain`.
    EntryArgument,
}

/// A constant operand, through zero extension and low-bit extraction.
fn constant(function: &Function, mut value: ValueId) -> Option<u64> {
    for _ in 0..8 {
        match &function.value(value).op {
            Op::Const(constant) => return u64::try_from(constant.get()).ok(),
            Op::Ext { signed: false, v } | Op::Extract { lo: 0, v } => value = *v,
            _ => return None,
        }
    }
    None
}

/// The call whose integer result `value` is.
fn result_of<'a>(
    function: &Function,
    table: &'a CallTable,
    results: &FastHashMap<ValueId, usize>,
    value: ValueId,
) -> Option<&'a RecoveredCall> {
    if let Some(&index) = results.get(&value) {
        return table.calls.get(index);
    }
    match &function.value(value).op {
        Op::CallResult { call, .. } => table.of_value(*call),
        Op::Call(_) => table.of_value(value),
        _ => None,
    }
}

fn module(
    function: &Function,
    table: &CallTable,
    results: &FastHashMap<ValueId, usize>,
    image: ImageFacts,
    value: ValueId,
) -> Option<Module> {
    if let Some(constant) = constant(function, value) {
        return if constant == image.base {
            Some(Module::ImageBase)
        } else if constant == 0 {
            Some(Module::Null)
        } else {
            None
        };
    }
    if let Some(call) = result_of(function, table, results, value) {
        let null_argument = call
            .args
            .first()
            .is_some_and(|arg| constant(function, arg.value) == Some(0));
        return (call_api(call) == Some(Api::GetModuleHandle) && null_argument && !image.dll)
            .then_some(Module::ProcessHandle);
    }
    let Op::LiveIn(var) = function.value(value).op else {
        return None;
    };
    if !function.var_is(var, "rcx") {
        return None;
    }
    let named = table.definition_name.as_deref().or(table
        .own_name
        .as_ref()
        .filter(|(_, inferred)| !inferred)
        .map(|(name, _)| name.as_str()));
    let entry = function.entry == image.entry && image.dll;
    let main = match named {
        Some("WinMain" | "wWinMain") => !image.dll,
        Some("DllMain") => image.dll,
        _ => false,
    };
    (entry || main).then_some(Module::EntryArgument)
}

fn call_api(call: &RecoveredCall) -> Option<Api> {
    if !matches!(call.kind, CalleeKind::Import | CalleeKind::Symbol) {
        return None;
    }
    api(call.name.as_deref()?)
}

/// The module argument holds the image's own module for this call.
fn own_module(api: Api, module: Option<Module>, image: ImageFacts) -> bool {
    match module {
        Some(Module::ImageBase | Module::EntryArgument) => true,
        Some(Module::ProcessHandle) => !image.dll,
        // Documented: a NULL module means the module that created the
        // process (FindResource, FindResourceEx, LoadResource, FormatMessage
        // with FORMAT_MESSAGE_FROM_HMODULE). LoadString finds its string
        // block with FindResourceEx on the handle it is given, so NULL reads
        // the process image there too. The dialog, menu and icon loaders do
        // not document it (LoadIcon then loads a system icon).
        Some(Module::Null) => {
            !image.dll
                && matches!(
                    api,
                    Api::LoadString
                        | Api::FindResource
                        | Api::FindResourceEx
                        | Api::LoadResource
                        | Api::FormatMessage
                )
        }
        None => false,
    }
}

/// A `MAKEINTRESOURCE` constant: an ID below 0x10000 (not a name pointer).
fn int_resource(function: &Function, call: &RecoveredCall, index: usize) -> Option<u16> {
    let value = constant(function, call.args.get(index)?.value)?;
    u16::try_from(value).ok().filter(|&id| id != 0)
}

const FORMAT_MESSAGE_FROM_STRING: u64 = 0x400;
const FORMAT_MESSAGE_FROM_HMODULE: u64 = 0x800;

/// The query a call makes, when its arguments name a resource of the
/// image's own module.
fn call_query(
    function: &Function,
    table: &CallTable,
    results: &FastHashMap<ValueId, usize>,
    found: &FastHashMap<ValueId, u64>,
    image: ImageFacts,
    call: &RecoveredCall,
) -> Option<u64> {
    let api = call_api(call)?;
    let module_at = usize::from(api == Api::FormatMessage);
    let module = module(
        function,
        table,
        results,
        image,
        call.args.get(module_at)?.value,
    );
    if !own_module(api, module, image) {
        return None;
    }
    match api {
        Api::LoadString => {
            let id = constant(function, call.args.get(1)?.value)?;
            Some(id_query(KIND_STRING, u16::try_from(id).ok()?))
        }
        Api::FormatMessage => {
            let flags = constant(function, call.args.first()?.value)?;
            if flags & FORMAT_MESSAGE_FROM_HMODULE == 0 || flags & FORMAT_MESSAGE_FROM_STRING != 0 {
                return None;
            }
            let id = u32::try_from(constant(function, call.args.get(2)?.value)?).ok()?;
            let language = call
                .args
                .get(3)
                .and_then(|arg| constant(function, arg.value))
                .and_then(|language| u16::try_from(language).ok())
                .unwrap_or(0);
            Some(message_query(id, language))
        }
        Api::FindResource => {
            let id = int_resource(function, call, 1)?;
            let resource_type = int_resource(function, call, 2)?;
            Some(typed_query(resource_type, id, 0))
        }
        Api::FindResourceEx => {
            let resource_type = int_resource(function, call, 1)?;
            let id = int_resource(function, call, 2)?;
            let language = call
                .args
                .get(3)
                .and_then(|arg| constant(function, arg.value))
                .and_then(|language| u16::try_from(language).ok())
                .unwrap_or(0);
            Some(typed_query(resource_type, id, language))
        }
        Api::LoadResource => found.get(&call.args.get(1)?.value).copied(),
        Api::Dialog => Some(id_query(KIND_DIALOG, int_resource(function, call, 1)?)),
        Api::Menu => Some(id_query(KIND_MENU, int_resource(function, call, 1)?)),
        Api::Icon => Some(id_query(KIND_ICON, int_resource(function, call, 1)?)),
        Api::GetModuleHandle => None,
    }
}

/// The query of a typed resource: a dialog, menu or icon group by its own
/// kind (described as such), any other type by size.
fn typed_query(resource_type: u16, id: u16, language: u16) -> u64 {
    match (u32::from(resource_type), language) {
        (RT_DIALOG, 0) => id_query(KIND_DIALOG, id),
        (RT_MENU, 0) => id_query(KIND_MENU, id),
        (RT_GROUP_ICON, 0) => id_query(KIND_ICON, id),
        _ => resource_query(resource_type, id, language),
    }
}

/// Add the resource notes of the profile's calls to the printed lines.
pub(crate) fn annotate(output: &mut Output, callees: &dyn CalleeSource) {
    if !output.profile.annotates_pe_resource_calls() || output.fallback.is_some() {
        return;
    }
    let (Some(emitted), SsaDocument::Pruned(ssa)) = (output.emitted.as_ref(), &output.ssa) else {
        return;
    };
    let table = &emitted.calls;
    let function = &ssa.function;
    if !table
        .calls
        .iter()
        .any(|call| call_api(call).is_some_and(|api| api != Api::GetModuleHandle))
    {
        return;
    }
    let Some(image) = callees
        .resource_note(MODULE_QUERY)
        .as_deref()
        .and_then(image_facts)
    else {
        return;
    };
    let results: FastHashMap<ValueId, usize> = table
        .calls
        .iter()
        .enumerate()
        .filter_map(|(index, call)| Some((call.result?, index)))
        .collect();
    // Calls in instruction order, so that a `FindResource` is seen before
    // the `LoadResource` of its result.
    let mut order: Vec<usize> = (0..table.calls.len()).collect();
    order.sort_by_key(|&index| {
        function
            .insns
            .get(table.calls[index].instruction as usize)
            .map_or(u64::MAX, |insn| insn.address)
    });
    let mut found: FastHashMap<ValueId, u64> = FastHashMap::default();
    let mut notes: BTreeMap<u64, Vec<String>> = BTreeMap::new();
    let mut count = 0;
    for index in order {
        if count >= MAX_NOTES {
            break;
        }
        let call = &table.calls[index];
        let Some(query) = call_query(function, table, &results, &found, image, call) else {
            continue;
        };
        if matches!(
            call_api(call),
            Some(Api::FindResource | Api::FindResourceEx)
        ) && let Some(result) = call.result
        {
            found.insert(result, query);
        }
        let Some(note) = callees.resource_note(query) else {
            continue;
        };
        let Some(insn) = function.insns.get(call.instruction as usize) else {
            continue;
        };
        notes.entry(insn.address).or_default().push(note);
        count += 1;
    }
    if notes.is_empty() {
        return;
    }
    let mut bytes: usize = output
        .decompilation
        .lines
        .iter()
        .map(|line| line.text.len() + 1)
        .sum();
    let provenance = output.provenance.as_deref();
    for line in &mut output.decompilation.lines {
        // The line's call sites, or, under a profile without call-site
        // evidence, the instructions its callee names derive from (the
        // provenance of its import and function tokens).
        let mut addresses: Vec<u64> = line
            .call_sites
            .iter()
            .map(|site| site.source.address)
            .collect();
        if addresses.is_empty()
            && let Some(provenance) = provenance
        {
            for token in &line.tokens {
                if !matches!(
                    token.kind,
                    super::tokens::TokenKind::Import | super::tokens::TokenKind::Function
                ) {
                    continue;
                }
                let set = provenance.origins.get(token.origin as usize);
                addresses.extend(set.into_iter().flatten().filter_map(|&insn| {
                    provenance.instructions.get(insn as usize).map(|row| row.0)
                }));
            }
        }
        let mut placed = Vec::new();
        for address in addresses {
            if let Some(texts) = notes.remove(&address) {
                placed.extend(texts);
            }
        }
        for note in placed {
            let comment = format!(" /* {note} */");
            if bytes + comment.len() >= super::MAX_TEXT_BYTES {
                return;
            }
            bytes += comment.len();
            line.text.push_str(&comment);
        }
        if notes.is_empty() {
            return;
        }
    }
}

// ---------------------------------------------------------------------------
// The index of an image's resources and of its linked `.mui` file.

/// Caps of one index.
const INDEX_LIMITS: Limits = Limits {
    max_section_bytes: 64 << 20,
    max_entries: 65_536,
    max_work: 262_144,
    max_name_units: 512,
    max_resource_bytes: 4 << 20,
};
/// Characters of resource text an index keeps in all.
const MAX_INDEX_TEXT: usize = 16 << 20;

/// A `.mui` file linked to the image, as the store records it.
#[derive(Debug, Clone)]
pub(crate) struct CompanionFile {
    /// The language folder it was found in (`en-US`).
    pub folder: String,
    pub file_name: String,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Checksum {
    Matches,
    Differs,
    /// One of the files has no readable MUI configuration.
    Unknown,
}

#[derive(Debug, Clone)]
enum Summary {
    Dialog {
        caption: String,
        controls: usize,
        declared: u16,
        partial: bool,
    },
    Menu {
        items: Vec<String>,
        partial: bool,
    },
    Icon {
        images: usize,
    },
    Bytes(u32),
}

/// The resources of one file, by kind and ID, each with its languages.
#[derive(Debug, Default)]
struct FileResources {
    strings: FastHashMap<u32, Vec<(u16, String)>>,
    messages: FastHashMap<u32, Vec<(u16, String)>>,
    /// (type, ID) to the languages present.
    typed: FastHashMap<(u16, u16), Vec<(u16, Summary)>>,
    /// The tree or a decoder stopped short: an ID not found may be there.
    partial: bool,
}

#[derive(Debug)]
struct Companion {
    label: String,
    file_name: String,
    checksum: Checksum,
    resources: FileResources,
}

/// The resources a resource-loading call of the image may name.
#[derive(Debug)]
pub(crate) struct ResourceIndex {
    image: ImageFacts,
    /// Shown for text from the image itself.
    image_name: String,
    resources: FileResources,
    companion: Option<Companion>,
    /// Languages preferred among the image's own entries, in order.
    preferred: Vec<u16>,
}

fn mui_checksums(
    reader: &mut ResourceReader<Bytes<'_>>,
) -> Option<(String, String, Option<String>)> {
    match reader.mui_config()? {
        (_, Ok(config)) => Some((
            config.checksum,
            config.service_checksum,
            config.language.or(config.ultimate_fallback_language),
        )),
        (_, Err(_)) => None,
    }
}

fn collect(reader: &mut ResourceReader<Bytes<'_>>, budget: &mut usize) -> FileResources {
    let mut resources = FileResources {
        partial: reader.tree.state != State::Complete,
        ..FileResources::default()
    };
    let options = DecodeOptions {
        max_items: 4096,
        ..DecodeOptions::default()
    };
    let entries = reader.tree.entries.clone();
    for entry in entries {
        let (ResKey::Id(resource_type), Some(language)) = (&entry.type_key, entry.language_id())
        else {
            continue;
        };
        let Ok(resource_type) = u16::try_from(*resource_type) else {
            continue;
        };
        if *budget == 0 {
            resources.partial = true;
            break;
        }
        let decoded = match u32::from(resource_type) {
            RT_STRING | RT_MESSAGETABLE | RT_DIALOG | RT_MENU | RT_GROUP_ICON => {
                reader.decode(&entry, &options)
            }
            _ => {
                if let Some(id) = entry.name.id().and_then(|id| u16::try_from(id).ok()) {
                    resources
                        .typed
                        .entry((resource_type, id))
                        .or_default()
                        .push((language, Summary::Bytes(entry.size)));
                }
                continue;
            }
        };
        let mut keep = |text: &str| {
            let cost = text.len().max(1);
            if cost > *budget {
                *budget = 0;
                false
            } else {
                *budget -= cost;
                true
            }
        };
        let id = entry.name.id().and_then(|id| u16::try_from(id).ok());
        match decoded {
            Decoded::StringTable(table) => {
                resources.partial |= table.status.partial || table.status.items_truncated;
                for item in table.strings {
                    if !keep(&item.text) {
                        resources.partial = true;
                        break;
                    }
                    resources
                        .strings
                        .entry(item.id)
                        .or_default()
                        .push((language, item.text));
                }
            }
            Decoded::MessageTable(table) => {
                resources.partial |= table.status.partial || table.status.items_truncated;
                for message in table.messages {
                    if !keep(&message.text) {
                        resources.partial = true;
                        break;
                    }
                    resources
                        .messages
                        .entry(message.id)
                        .or_default()
                        .push((language, message.text));
                }
            }
            Decoded::Dialog(dialog) => {
                if let Some(id) = id
                    && keep(&dialog.title)
                {
                    resources
                        .typed
                        .entry((resource_type, id))
                        .or_default()
                        .push((
                            language,
                            Summary::Dialog {
                                caption: dialog.title,
                                controls: dialog.controls.len(),
                                declared: dialog.declared_controls,
                                partial: dialog.status.partial || dialog.status.items_truncated,
                            },
                        ));
                }
            }
            Decoded::Menu(menu) => {
                if let Some(id) = id {
                    let items: Vec<String> = menu
                        .items
                        .into_iter()
                        .filter(|item| item.depth == 0)
                        .map(|item| item.text)
                        .take(MAX_MENU_ITEMS + 1)
                        .collect();
                    if items.iter().all(|item| keep(item)) {
                        resources
                            .typed
                            .entry((resource_type, id))
                            .or_default()
                            .push((
                                language,
                                Summary::Menu {
                                    items,
                                    partial: menu.status.partial,
                                },
                            ));
                    }
                }
            }
            Decoded::GroupIcon(group) => {
                if let Some(id) = id {
                    resources
                        .typed
                        .entry((resource_type, id))
                        .or_default()
                        .push((
                            language,
                            Summary::Icon {
                                images: group.entries.len(),
                            },
                        ));
                }
            }
            _ => resources.partial = true,
        }
    }
    resources
}

/// The language names the index prints, for the common LANGIDs.
const LANGUAGES: [(u16, &str); 27] = [
    (0x0401, "ar-SA"),
    (0x0404, "zh-TW"),
    (0x0405, "cs-CZ"),
    (0x0406, "da-DK"),
    (0x0407, "de-DE"),
    (0x0408, "el-GR"),
    (0x0409, "en-US"),
    (0x040b, "fi-FI"),
    (0x040c, "fr-FR"),
    (0x040d, "he-IL"),
    (0x040e, "hu-HU"),
    (0x0410, "it-IT"),
    (0x0411, "ja-JP"),
    (0x0412, "ko-KR"),
    (0x0413, "nl-NL"),
    (0x0414, "nb-NO"),
    (0x0415, "pl-PL"),
    (0x0416, "pt-BR"),
    (0x0419, "ru-RU"),
    (0x041d, "sv-SE"),
    (0x041e, "th-TH"),
    (0x041f, "tr-TR"),
    (0x0804, "zh-CN"),
    (0x0809, "en-GB"),
    (0x0816, "pt-PT"),
    (0x0c0a, "es-ES"),
    (0x0000, "neutral"),
];

fn language_id(name: &str) -> Option<u16> {
    LANGUAGES
        .iter()
        .find(|(_, known)| known.eq_ignore_ascii_case(name))
        .map(|(id, _)| *id)
}

fn language_label(id: u16) -> String {
    match LANGUAGES.iter().find(|(known, _)| *known == id) {
        Some((0, name)) => (*name).to_owned(),
        Some((_, name)) => format!("{name} 0x{id:04x}"),
        None => format!("lang 0x{id:04x}"),
    }
}

/// The entry of the first preferred language present; else the neutral
/// one; else the lowest language.
fn pick<'a, T>(entries: &'a [(u16, T)], preferred: &[u16]) -> Option<&'a (u16, T)> {
    preferred
        .iter()
        .chain(std::iter::once(&0))
        .find_map(|language| entries.iter().find(|(id, _)| id == language))
        .or_else(|| entries.iter().min_by_key(|(id, _)| *id))
}

impl ResourceIndex {
    /// Index the image's resources and those of the `.mui` file the
    /// operator's language (`configured`, a folder name such as `en-US`)
    /// selects among `companions`, or the first of them. `None` when the
    /// image is not a PE file.
    pub(crate) fn build(
        image: &[u8],
        image_name: Option<&str>,
        companions: Vec<CompanionFile>,
        configured: Option<&str>,
    ) -> Option<Self> {
        let mut reader = ResourceReader::from_source(Bytes(image), INDEX_LIMITS).ok()?;
        let summary = reader.tree.image.clone()?;
        let facts = ImageFacts {
            base: summary.image_base,
            entry: summary
                .image_base
                .wrapping_add(u64::from(summary.entry_rva)),
            dll: summary.dll,
        };
        let base_checksums = mui_checksums(&mut reader);
        let mut budget = MAX_INDEX_TEXT;
        let resources = collect(&mut reader, &mut budget);
        drop(reader);
        let mut companions = companions;
        companions.sort_by(|left, right| left.folder.cmp(&right.folder));
        let chosen = configured
            .and_then(|language| {
                companions
                    .iter()
                    .position(|file| file.folder.eq_ignore_ascii_case(language))
            })
            .or((!companions.is_empty()).then_some(0));
        let companion = chosen.and_then(|index| {
            let file = companions.swap_remove(index);
            let mut reader = ResourceReader::from_source(Bytes(&file.bytes), INDEX_LIMITS).ok()?;
            reader.tree.image.as_ref()?;
            let checksums = mui_checksums(&mut reader);
            let checksum = match (&base_checksums, &checksums) {
                (Some((checksum, service, _)), Some((other, other_service, _))) => {
                    if checksum == other || service == other_service {
                        Checksum::Matches
                    } else {
                        Checksum::Differs
                    }
                }
                _ => Checksum::Unknown,
            };
            let label = plain(
                checksums
                    .as_ref()
                    .and_then(|(_, _, language)| language.as_deref())
                    .unwrap_or(&file.folder),
            );
            let resources = collect(&mut reader, &mut budget);
            Some(Companion {
                label,
                file_name: plain(&file.file_name),
                checksum,
                resources,
            })
        });
        let mut preferred = Vec::new();
        for name in configured
            .into_iter()
            .chain(companion.as_ref().map(|companion| companion.label.as_str()))
        {
            if let Some(id) = language_id(name)
                && !preferred.contains(&id)
            {
                preferred.push(id);
            }
        }
        Some(Self {
            image: facts,
            image_name: image_name.map_or_else(|| "image".to_owned(), plain),
            resources,
            companion,
            preferred,
        })
    }

    /// The note for one query, or the module facts for [`MODULE_QUERY`].
    pub(crate) fn note(&self, query: u64) -> Option<String> {
        let kind = query >> 60;
        if kind == KIND_MODULE {
            return (query == MODULE_QUERY)
                .then(|| module_answer(self.image.base, self.image.entry, self.image.dll));
        }
        let id16 = (query & 0xffff) as u16;
        let language = ((query >> 32) & 0xffff) as u16;
        let mut preferred = Vec::with_capacity(self.preferred.len() + 1);
        if language != 0 {
            preferred.push(language);
        }
        preferred.extend_from_slice(&self.preferred);
        match kind {
            KIND_STRING => {
                let id = u32::from(id16);
                self.describe(
                    &format!("string {id}"),
                    &preferred,
                    |files| files.strings.get(&id).map(Vec::as_slice),
                    |text| quoted(text),
                )
            }
            KIND_MESSAGE => {
                let id = (query & 0xffff_ffff) as u32;
                self.describe(
                    &format!("message {id:#x}"),
                    &preferred,
                    |files| files.messages.get(&id).map(Vec::as_slice),
                    |text| quoted(text),
                )
            }
            KIND_DIALOG | KIND_MENU | KIND_ICON => {
                let (resource_type, what) = match kind {
                    KIND_DIALOG => (RT_DIALOG as u16, "dialog"),
                    KIND_MENU => (RT_MENU as u16, "menu"),
                    _ => (RT_GROUP_ICON as u16, "icon group"),
                };
                self.describe(
                    &format!("{what} {id16}"),
                    &preferred,
                    |files| files.typed.get(&(resource_type, id16)).map(Vec::as_slice),
                    describe_summary,
                )
            }
            KIND_RESOURCE => {
                let resource_type = ((query >> 16) & 0xffff) as u16;
                if (query >> 48) & 0xfff != 0 {
                    return None;
                }
                let what = match crate::pe_resources::type_name(u32::from(resource_type)) {
                    Some(name) => format!("{name} {id16}"),
                    None => format!("resource type {resource_type} {id16}"),
                };
                self.describe(
                    &what,
                    &preferred,
                    |files| files.typed.get(&(resource_type, id16)).map(Vec::as_slice),
                    describe_summary,
                )
            }
            _ => None,
        }
    }

    /// Look the resource up the way the MUI loader does (a `.mui` whose
    /// checksum matches, then the image, then a `.mui` whose checksum does
    /// not match, said so) and describe it with the file it came from.
    fn describe<T>(
        &self,
        what: &str,
        preferred: &[u16],
        lookup: impl for<'a> Fn(&'a FileResources) -> Option<&'a [(u16, T)]>,
        show: impl Fn(&T) -> String,
    ) -> Option<String> {
        let companion = self.companion.as_ref();
        let in_companion = |companion: &Companion| {
            let entries = lookup(&companion.resources)?;
            let (_, value) = pick(entries, preferred)?;
            let state = match companion.checksum {
                Checksum::Matches => "checksum matches",
                Checksum::Differs => "MUI checksum does not match the image",
                Checksum::Unknown => "MUI checksum not compared",
            };
            Some(format!(
                "inferred: loads {what} [{}, {}, {state}]: {}",
                companion.label,
                companion.file_name,
                show(value)
            ))
        };
        if let Some(companion) =
            companion.filter(|companion| companion.checksum == Checksum::Matches)
            && let Some(note) = in_companion(companion)
        {
            return Some(note);
        }
        if let Some((language, value)) =
            lookup(&self.resources).and_then(|entries| pick(entries, preferred))
        {
            return Some(format!(
                "inferred: loads {what} [{}, {}]: {}",
                language_label(*language),
                self.image_name,
                show(value)
            ));
        }
        if let Some(companion) =
            companion.filter(|companion| companion.checksum != Checksum::Matches)
            && let Some(note) = in_companion(companion)
        {
            return Some(note);
        }
        // An explicit state for an ID no file holds, unless a file was read
        // only in part.
        let partial = self.resources.partial
            || companion.is_some_and(|companion| companion.resources.partial);
        (!partial).then(|| match companion {
            Some(companion) => format!(
                "inferred: loads {what}: not in {} or {}",
                self.image_name, companion.file_name
            ),
            None => format!(
                "inferred: loads {what}: not in {} (no .mui file linked)",
                self.image_name
            ),
        })
    }
}

fn describe_summary(summary: &Summary) -> String {
    match summary {
        Summary::Dialog {
            caption,
            controls,
            declared,
            partial,
        } => {
            let mut text = format!("caption {}, {controls} controls", quoted(caption));
            if *partial || *controls != usize::from(*declared) {
                let _ = write!(text, " ({declared} declared)");
            }
            text
        }
        Summary::Menu { items, partial } => {
            let mut text = items
                .iter()
                .take(MAX_MENU_ITEMS)
                .map(|item| quoted(item))
                .collect::<Vec<_>>()
                .join(", ");
            if items.len() > MAX_MENU_ITEMS || *partial {
                text.push_str(", ...");
            }
            if items.is_empty() {
                text.push_str("no items");
            }
            text
        }
        Summary::Icon { images } => format!("{images} images"),
        Summary::Bytes(size) => format!("{size} bytes"),
    }
}

/// A file or language name as printed: letters, digits, `.`, `-` and `_`,
/// anything else as `_`, at most 64 characters.
fn plain(text: &str) -> String {
    text.chars()
        .take(64)
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '-' | '_') {
                ch
            } else {
                '_'
            }
        })
        .collect()
}

/// Whether a character must not appear raw in the text: controls, format
/// characters (bidirectional overrides and isolates, zero-width marks, the
/// byte order mark) and line or paragraph separators.
pub(crate) fn is_hidden_or_control(ch: char) -> bool {
    ch.is_control()
        || matches!(
            ch,
            '\u{00ad}'
                | '\u{0600}'..='\u{0605}'
                | '\u{061c}'
                | '\u{06dd}'
                | '\u{070f}'
                | '\u{180e}'
                | '\u{200b}'..='\u{200f}'
                | '\u{2028}'..='\u{202e}'
                | '\u{2060}'..='\u{206f}'
                | '\u{feff}'
                | '\u{fff9}'..='\u{fffb}'
                | '\u{e0000}'..='\u{e007f}'
        )
}

/// Resource text as a quoted, escaped literal inside a C comment: quotes,
/// backslashes, controls and invisible characters escaped, `*/` and `/*`
/// broken so the comment cannot end or nest early, at most
/// [`MAX_TEXT_CHARS`] characters with the full length after a cut.
pub(crate) fn quoted(text: &str) -> String {
    let total = text.chars().count();
    let mut out = String::with_capacity(text.len().min(4 * MAX_TEXT_CHARS) + 16);
    out.push('"');
    let mut previous = '\0';
    for ch in text.chars().take(MAX_TEXT_CHARS) {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '/' if previous == '*' => out.push_str("\\/"),
            '*' if previous == '/' => out.push_str("\\*"),
            ch if is_hidden_or_control(ch) => {
                let _ = write!(out, "\\u{:04x}", u32::from(ch));
            }
            ch => out.push(ch),
        }
        previous = ch;
    }
    out.push('"');
    if total > MAX_TEXT_CHARS {
        let _ = write!(out, "... ({total} chars)");
    }
    out
}

#[cfg(test)]
#[path = "resource_calls_tests.rs"]
mod tests;
