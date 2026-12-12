use super::*;
use crate::analysis::{
    AnalysisStatus, Block, BoundaryConfidence, FunctionGraph, InstructionRecord,
    Limits as GraphLimits,
};
use crate::decompile::{pipeline, profile};
use crate::pe_import_calls::{PeImportTransfer, PeImportUse};
use crate::pe_metadata::{PeImportTable, PeImportTarget, PeString};
use crate::pe_resources::tests::{
    Key, RSRC_RVA, Res, dialog_block, menu_block, message_block, mui_block, pe, rsrc, string_block,
};

// --- The index ---------------------------------------------------------------

const EN_US: u32 = 0x409;
const DE_DE: u32 = 0x407;

fn base_image(checksum: u8) -> Vec<u8> {
    let items = vec![
        Res {
            ty: Key::Name("MUI"),
            name: Key::Id(1),
            lang: 0,
            data: mui_block(0x11, checksum, &[6, 11], ""),
        },
        // String 40 stays in the image; string 42 is only in the `.mui`.
        Res {
            ty: Key::Id(RT_STRING),
            name: Key::Id(3),
            lang: EN_US,
            data: string_block(&[(8, "kept in the image")]),
        },
        Res {
            ty: Key::Id(RT_DIALOG),
            name: Key::Id(101),
            lang: EN_US,
            data: dialog_block(),
        },
        Res {
            ty: Key::Id(RT_MENU),
            name: Key::Id(1),
            lang: EN_US,
            data: menu_block(),
        },
    ];
    pe(&rsrc(RSRC_RVA, &items), true, None)
}

fn mui_image(checksum: u8, language: &str, lang: u32, text: &str) -> Vec<u8> {
    let items = vec![
        Res {
            ty: Key::Name("MUI"),
            name: Key::Id(1),
            lang: 0,
            data: mui_block(0x12, checksum, &[6, 11], language),
        },
        Res {
            ty: Key::Id(RT_STRING),
            name: Key::Id(3),
            lang,
            data: string_block(&[(10, text)]),
        },
        Res {
            ty: Key::Id(RT_MESSAGETABLE),
            name: Key::Id(1),
            lang,
            data: message_block(&[(0x100, "Message one %1"), (0x101, "Message two")]),
        },
    ];
    pe(&rsrc(RSRC_RVA, &items), false, None)
}

fn companion(folder: &str, bytes: Vec<u8>) -> CompanionFile {
    CompanionFile {
        folder: folder.to_owned(),
        file_name: "demo.exe.mui".to_owned(),
        bytes,
    }
}

#[test]
fn strings_and_messages_come_from_the_matching_mui_and_the_image() {
    let index = ResourceIndex::build(
        &base_image(7),
        Some("demo.exe"),
        vec![companion(
            "en-US",
            mui_image(7, "en-US", EN_US, "Save changes to %1?"),
        )],
        None,
    )
    .unwrap();
    assert_eq!(
        index.note(id_query(KIND_STRING, 42)).unwrap(),
        "inferred: loads string 42 [en-US, demo.exe.mui, checksum matches]: \"Save changes to %1?\""
    );
    assert_eq!(
        index.note(id_query(KIND_STRING, 40)).unwrap(),
        "inferred: loads string 40 [en-US 0x0409, demo.exe]: \"kept in the image\""
    );
    assert_eq!(
        index.note(message_query(0x100, 0)).unwrap(),
        "inferred: loads message 0x100 [en-US, demo.exe.mui, checksum matches]: \"Message one %1\""
    );
    // The ANSI entry of the fixture's message table.
    assert!(
        index
            .note(message_query(0x101, 0))
            .unwrap()
            .ends_with(": \"Message two\"")
    );
    assert_eq!(
        index.note(id_query(KIND_STRING, 99)).unwrap(),
        "inferred: loads string 99: not in demo.exe or demo.exe.mui"
    );
    assert_eq!(
        index.note(id_query(KIND_DIALOG, 101)).unwrap(),
        "inferred: loads dialog 101 [en-US 0x0409, demo.exe]: caption \"Find\", 1 controls"
    );
    assert_eq!(
        index.note(id_query(KIND_MENU, 1)).unwrap(),
        "inferred: loads menu 1 [en-US 0x0409, demo.exe]: \"&File\""
    );
    // FindResource(RT_DIALOG) reads as the dialog.
    assert_eq!(
        index.note(typed_query(RT_DIALOG as u16, 101, 0)),
        index.note(id_query(KIND_DIALOG, 101))
    );
    let facts = image_facts(&index.note(MODULE_QUERY).unwrap()).unwrap();
    assert_eq!(
        facts,
        ImageFacts {
            base: 0x1000_0000,
            entry: 0x1000_2000,
            dll: true
        }
    );
}

#[test]
fn a_mui_whose_checksum_differs_is_said_so() {
    let index = ResourceIndex::build(
        &base_image(7),
        None,
        vec![companion("en-US", mui_image(9, "en-US", EN_US, "stale"))],
        None,
    )
    .unwrap();
    assert_eq!(
        index.note(id_query(KIND_STRING, 42)).unwrap(),
        "inferred: loads string 42 [en-US, demo.exe.mui, MUI checksum does not match the image]: \"stale\""
    );
    // Text the image itself holds wins over a mismatched `.mui`.
    assert!(
        index
            .note(id_query(KIND_STRING, 40))
            .unwrap()
            .contains("[en-US 0x0409, image]")
    );
}

#[test]
fn the_operators_language_selects_the_mui() {
    let files = || {
        vec![
            companion("en-US", mui_image(7, "en-US", EN_US, "Save")),
            companion("de-DE", mui_image(7, "de-DE", DE_DE, "Speichern")),
        ]
    };
    let german = ResourceIndex::build(&base_image(7), None, files(), Some("de-DE")).unwrap();
    assert_eq!(
        german.note(id_query(KIND_STRING, 42)).unwrap(),
        "inferred: loads string 42 [de-DE, demo.exe.mui, checksum matches]: \"Speichern\""
    );
    // Without one, the first folder in name order.
    let default = ResourceIndex::build(&base_image(7), None, files(), None).unwrap();
    assert!(
        default
            .note(id_query(KIND_STRING, 42))
            .unwrap()
            .contains("[de-DE,")
    );
    let english = ResourceIndex::build(&base_image(7), None, files(), Some("en-US")).unwrap();
    assert!(
        english
            .note(id_query(KIND_STRING, 42))
            .unwrap()
            .ends_with(": \"Save\"")
    );
}

#[test]
fn no_mui_is_an_explicit_state() {
    let index = ResourceIndex::build(&base_image(7), None, Vec::new(), None).unwrap();
    assert_eq!(
        index.note(id_query(KIND_STRING, 42)).unwrap(),
        "inferred: loads string 42: not in image (no .mui file linked)"
    );
    assert!(ResourceIndex::build(b"not a PE file", None, Vec::new(), None).is_none());
}

#[test]
fn hostile_resource_text_cannot_leave_the_comment() {
    let long = "x".repeat(500);
    let hostile = format!("say \"hi\"\r\n*/ evil(); /* \\ \u{202e}gnp.exe\u{2066}\t{long}");
    let index = ResourceIndex::build(
        &base_image(7),
        Some("we*/ird name.exe"),
        vec![CompanionFile {
            folder: "en-US".to_owned(),
            file_name: "a*/b\nc.mui".to_owned(),
            bytes: mui_image(7, "en-US*/", EN_US, &hostile),
        }],
        None,
    )
    .unwrap();
    let note = index.note(id_query(KIND_STRING, 42)).unwrap();
    let comment = format!("/* {note} */");
    assert_eq!(comment.matches("*/").count(), 1, "{comment}");
    assert_eq!(comment.matches("/*").count(), 1, "{comment}");
    assert!(
        !note.contains(['\n', '\r', '\t', '\u{202e}', '\u{2066}']),
        "{note}"
    );
    assert!(note.contains("\\\"hi\\\""), "{note}");
    assert!(
        note.contains("\\r\\n*\\/ evil(); /\\* \\\\ \\u202egnp.exe\\u2066\\t"),
        "{note}"
    );
    assert!(
        note.ends_with(&format!("... ({} chars)", hostile.chars().count())),
        "{note}"
    );
    assert!(note.contains("[en-US__, a__b_c.mui,"), "{note}");
    assert!(note.len() < 400, "{}", note.len());
    // The image's own name is printed as plainly.
    let image = index.note(id_query(KIND_STRING, 40)).unwrap();
    assert!(image.contains(", we__ird_name.exe]"), "{image}");
}

#[test]
fn quoted_breaks_every_comment_delimiter() {
    assert_eq!(quoted("a*/b"), "\"a*\\/b\"");
    assert_eq!(quoted("a/*b"), "\"a/\\*b\"");
    assert_eq!(quoted("*/*/"), "\"*\\/\\*\\/\"");
    assert_eq!(quoted("/*/"), "\"/\\*\\/\"");
    assert_eq!(quoted("\u{0}\u{7f}\u{feff}"), "\"\\u0000\\u007f\\ufeff\"");
    assert_eq!(quoted("Grüße 日本"), "\"Grüße 日本\"");
}

// --- The pass ----------------------------------------------------------------

const BASE: u64 = 0x1_4000_0000;
const ENTRY: u64 = 0x1_4000_1000;
const SLOT: u64 = 0x1_4000_3000;
const GLOBAL: u64 = 0x1_4000_4000;

fn record(address: u64, bytes: &[u8], flow: &str, successors: &[u64]) -> InstructionRecord {
    InstructionRecord {
        address,
        size: bytes.len() as u32,
        bytes: crate::analysis::RecordBytes::new(&bytes),
        text: String::new(),
        flow: flow.to_owned().into(),
        successors: successors.into(),
        thumb_it: None,
        jump_table: None,
        go_call: None,
        pe_import: None,
        xbe_kernel_import: None,
    }
}

fn import(name: &str, call: u64) -> Box<PeImportTransfer> {
    Box::new(PeImportTransfer {
        use_site: PeImportUse {
            slot_address: SLOT,
            load_address: call,
            setup_address: None,
        },
        target: PeImportTarget {
            slot_address: SLOT,
            iat_file_offset: 0x3000,
            descriptor_file_offset: 0x3100,
            lookup_file_offset: 0x3200,
            library: PeString {
                text: "USER32.dll".to_owned(),
                file_offset: 0x3300,
            },
            name: Some(PeString {
                text: name.to_owned(),
                file_offset: 0x3400,
            }),
            ordinal: None,
            table: PeImportTable::Ordinary,
        },
    })
}

/// `sub rsp, 28h; <module>; <id>; lea r8, [rsp+30h]; mov r9d, 104h;
/// call [slot]; add rsp, 28h; ret`, the slot bound to `name`.
fn loader(name: &str, module: &[u8], id: &[u8]) -> FunctionGraph {
    fn push(instructions: &mut Vec<InstructionRecord>, at: &mut u64, bytes: &[u8], flow: &str) {
        let next = *at + bytes.len() as u64;
        instructions.push(record(*at, bytes, flow, &[next]));
        *at = next;
    }
    let mut instructions = Vec::new();
    let mut at = ENTRY;
    push(
        &mut instructions,
        &mut at,
        &[0x48, 0x83, 0xec, 0x28],
        "next",
    );
    let mut module = module.to_vec();
    if module.starts_with(&[0x48, 0x8b, 0x0d]) {
        // mov rcx, [rip + disp32] to GLOBAL.
        let next = at + 7;
        let disp = (GLOBAL as i64 - next as i64) as i32;
        module[3..7].copy_from_slice(&disp.to_le_bytes());
    }
    push(&mut instructions, &mut at, &module, "next");
    push(&mut instructions, &mut at, id, "next");
    push(
        &mut instructions,
        &mut at,
        &[0x4c, 0x8d, 0x44, 0x24, 0x30],
        "next",
    );
    push(
        &mut instructions,
        &mut at,
        &[0x41, 0xb9, 0x04, 0x01, 0x00, 0x00],
        "next",
    );
    let call_at = at;
    let disp = (SLOT as i64 - (call_at + 6) as i64) as i32;
    let mut call = vec![0xff, 0x15];
    call.extend_from_slice(&disp.to_le_bytes());
    push(&mut instructions, &mut at, &call, "indirect_call");
    instructions.last_mut().unwrap().pe_import = Some(import(name, call_at));
    push(
        &mut instructions,
        &mut at,
        &[0x48, 0x83, 0xc4, 0x28],
        "next",
    );
    push(&mut instructions, &mut at, &[0xc3], "return");
    instructions.last_mut().unwrap().successors.clear();
    let count = instructions.len();
    FunctionGraph {
        schema_version: 1,
        stage: "reachable_disassembly".to_owned(),
        format: "pe".to_owned(),
        architecture: "x86_64".to_owned(),
        arm_mode: None,
        entry: ENTRY,
        limits: GraphLimits {
            max_instructions: 64,
            max_blocks: 16,
        },
        status: AnalysisStatus::Complete,
        boundary_confidence: BoundaryConfidence::Verified,
        instruction_count: count,
        blocks: vec![Block {
            start: ENTRY,
            instructions,
            successors: smallvec::SmallVec::new(),
        }],
        exception_cleanup: None,
        call_targets: Vec::new(),
        warnings: Vec::new(),
    }
}

/// `mov rcx, 140000000h`
fn image_base() -> Vec<u8> {
    let mut bytes = vec![0x48, 0xb9];
    bytes.extend_from_slice(&BASE.to_le_bytes());
    bytes
}
/// `mov edx, 42`
const ID_42: [u8; 5] = [0xba, 0x2a, 0x00, 0x00, 0x00];
/// `mov edx, ecx`: an ID the function does not know.
const ID_UNKNOWN: [u8; 2] = [0x89, 0xca];
/// `mov rcx, [rip + disp32]`: a module handle loaded from a global.
const MODULE_GLOBAL: [u8; 7] = [0x48, 0x8b, 0x0d, 0, 0, 0, 0];
/// `xor ecx, ecx`
const MODULE_NULL: [u8; 2] = [0x31, 0xc9];

const NOTE: &str = "inferred: loads string 42 [en-US, demo.exe.mui, checksum matches]: \"Save\"";

/// Answers the module query and one string, and counts the questions.
struct Resources {
    dll: bool,
    asked: std::cell::RefCell<Vec<u64>>,
}

impl Resources {
    fn exe() -> Self {
        Self {
            dll: false,
            asked: Default::default(),
        }
    }
}

impl CalleeSource for Resources {
    fn resource_note(&self, query: u64) -> Option<String> {
        self.asked.borrow_mut().push(query);
        if query == MODULE_QUERY {
            Some(module_answer(BASE, ENTRY + 0x100, self.dll))
        } else if query == id_query(KIND_STRING, 42) {
            Some(NOTE.to_owned())
        } else {
            None
        }
    }
}

fn text(graph: &FunctionGraph, callees: &dyn CalleeSource) -> (profile::ProfileId, String) {
    let output = pipeline::run_with(graph, &pipeline::Context::current(), callees);
    (output.profile.id, output.decompilation.text())
}

/// The same graph under the dispatcher before row 82.
fn text_before(graph: &FunctionGraph, callees: &dyn CalleeSource) -> (profile::ProfileId, String) {
    let current = profile::current();
    let before = profile::profile(
        current.id - profile::base_profile_id(current.id) + profile::X86_GUARD_DISPATCH_PROFILE,
    )
    .expect("the twin of row 81, the dispatcher before row 82");
    let output = pipeline::run_with(graph, &pipeline::Context::for_profile(before), callees);
    (output.profile.id, output.decompilation.text())
}

#[test]
fn a_constant_string_id_of_the_image_is_named_on_the_call_line() {
    let graph = loader("LoadStringW", &image_base(), &ID_42);
    assert!(graph_calls_resource_loader(&graph));
    let callees = Resources::exe();
    let (id, after) = text(&graph, &callees);
    assert_eq!(
        profile::base_profile_id(id),
        profile::PE_RESOURCE_CALLS_PROFILE
    );
    let line = after
        .lines()
        .find(|line| line.contains("LoadStringW("))
        .unwrap_or_else(|| panic!("{after}"));
    assert!(line.ends_with(&format!(" /* {NOTE} */")), "{after}");
    assert!(line.contains("0x2a"), "{line}");
    // A sweep's profile has no call-site evidence: the line's own citation
    // places the note.
    let sweep = profile::profile(profile::current().id - 0x1000).expect("twin without evidence");
    assert!(!sweep.has_call_site_evidence());
    let output = pipeline::run_with(&graph, &pipeline::Context::for_profile(sweep), &callees);
    assert!(
        output
            .decompilation
            .text()
            .contains(&format!(" /* {NOTE} */")),
        "{}",
        output.decompilation.text()
    );
    // Everything but the comment is the text of the dispatcher before.
    let (before_id, before) = text_before(&graph, &callees);
    // Row 73's dispatcher selects the plain native row for this graph.
    assert_ne!(
        profile::base_profile_id(before_id),
        profile::PE_RESOURCE_CALLS_PROFILE
    );
    assert_eq!(after.replace(&format!(" /* {NOTE} */"), ""), before);
}

#[test]
fn a_computed_id_is_not_named() {
    let graph = loader("LoadStringW", &image_base(), &ID_UNKNOWN);
    let callees = Resources::exe();
    let (id, after) = text(&graph, &callees);
    // The row is selected by the call alone; the text has no note.
    assert_eq!(
        profile::base_profile_id(id),
        profile::PE_RESOURCE_CALLS_PROFILE
    );
    assert!(!after.contains("inferred: loads"), "{after}");
    assert_eq!(after, text_before(&graph, &callees).1);
}

#[test]
fn an_unknown_module_handle_is_not_named() {
    // A handle loaded from a global; NULL in a DLL (the process image,
    // not the DLL).
    for (module, dll) in [(&MODULE_GLOBAL[..], false), (&MODULE_NULL[..], true)] {
        let graph = loader("LoadStringW", module, &ID_42);
        let callees = Resources {
            dll,
            asked: Default::default(),
        };
        let (_, after) = text(&graph, &callees);
        assert!(!after.contains("inferred: loads"), "{after}");
        // Only the image facts were asked for.
        assert!(
            callees
                .asked
                .borrow()
                .iter()
                .all(|&query| query == MODULE_QUERY),
            "{:x?}",
            callees.asked.borrow()
        );
    }
}

#[test]
fn null_is_the_process_image_of_an_exe() {
    let graph = loader("LoadStringW", &MODULE_NULL, &ID_42);
    let (_, after) = text(&graph, &Resources::exe());
    assert!(after.contains(&format!(" /* {NOTE} */")), "{after}");
    // Not for the dialog loaders, which do not document it.
    let graph = loader("DialogBoxParamW", &MODULE_NULL, &ID_42);
    let callees = Resources::exe();
    let (_, after) = text(&graph, &callees);
    assert!(!after.contains("inferred: loads"), "{after}");
    assert_eq!(*callees.asked.borrow(), [MODULE_QUERY]);
    // With the image base it is asked for.
    let graph = loader("DialogBoxParamW", &image_base(), &ID_42);
    let callees = Resources::exe();
    text(&graph, &callees);
    assert!(callees.asked.borrow().contains(&id_query(KIND_DIALOG, 42)));
}

#[test]
fn a_graph_without_a_resource_loader_keeps_its_earlier_profile() {
    let graph = loader("MessageBoxW", &image_base(), &ID_42);
    assert!(!graph_calls_resource_loader(&graph));
    let callees = Resources::exe();
    let (id, after) = text(&graph, &callees);
    let (before_id, before) = text_before(&graph, &callees);
    assert_eq!(id, before_id);
    assert_eq!(after, before);
    assert!(callees.asked.borrow().is_empty());
}

#[test]
fn recorded_answers_replay_the_same_text() {
    let graph = loader("LoadStringW", &image_base(), &ID_42);
    let callees = Resources::exe();
    let recording = crate::decomp_store::Recording::new(&callees);
    let (_, recorded) = text(&graph, &recording);
    let log = recording.into_log();
    let bytes = log.encode(ENTRY).unwrap();
    let replay = crate::decomp_store::CalleeLog::decode(&bytes, ENTRY).unwrap();
    assert_eq!(replay, log);
    let (_, replayed) = text(&graph, &replay);
    assert_eq!(replayed, recorded);
    assert!(replayed.contains(NOTE));
}

#[test]
fn quoted_breaks_overlapping_comment_delimiters_and_escapes_unicode_tags() {
    for hostile in ["/*/", "*/*", "/**/", "a/*/b*/*c"] {
        let out = quoted(hostile);
        assert!(
            !out.contains("*/") && !out.contains("/*"),
            "quoted({hostile:?}) leaked raw comment delimiter: {out}"
        );
    }
    assert_eq!(quoted("/*/"), "\"/\\*\\/\"");
    assert_eq!(quoted("*/*"), "\"*\\/\\*\"");
    assert!(is_hidden_or_control('\u{e0001}'));
    assert!(is_hidden_or_control('\u{e0041}'));
    assert!(is_hidden_or_control('\u{e007f}'));
    let tagged = quoted("ok\u{e0041}end");
    assert_eq!(tagged, "\"ok\\ue0041end\"");
}

/// Not a fixture: decompile one stored function and print what the pass
/// sees (`ZWORD_RESOURCE_STORE`, `_BINARY`, `_ADDRESS`).
#[test]
#[ignore = "reads a real store: set ZWORD_RESOURCE_STORE, _BINARY and _ADDRESS"]
fn print_the_resource_calls_of_a_stored_function() {
    let variable = |name: &str| std::env::var(name).unwrap_or_else(|_| panic!("set {name}"));
    let root = std::path::PathBuf::from(variable("ZWORD_RESOURCE_STORE"));
    let binary = variable("ZWORD_RESOURCE_BINARY");
    let address = variable("ZWORD_RESOURCE_ADDRESS");
    let address = u64::from_str_radix(address.trim_start_matches("0x"), 16).unwrap();
    let (graph, _) =
        crate::store::load_function_graph(&root, &binary, address, None, 65_536, 4_096).unwrap();
    let callees = crate::decompile::callees::for_binary(&root, &binary, None);
    println!("module: {:?}", callees.resource_note(MODULE_QUERY));
    let output = pipeline::run_owned_with(graph, &pipeline::Context::current(), callees.as_ref());
    println!("profile: {:#x}", output.profile.id);
    if let (Some(emitted), SsaDocument::Pruned(ssa)) = (&output.emitted, &output.ssa) {
        for call in &emitted.calls.calls {
            let args: Vec<_> = call
                .args
                .iter()
                .map(|arg| constant(&ssa.function, arg.value))
                .collect();
            println!("call {:?} {:?} {:?}", call.kind, call.name, args);
        }
    }
    for line in &output.decompilation.lines {
        if !line.call_sites.is_empty() {
            let sites: Vec<u64> = line
                .call_sites
                .iter()
                .map(|site| site.source.address)
                .collect();
            println!("{sites:x?} {}", line.text);
        }
    }
}
