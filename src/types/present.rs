//! Read-time application of types to `decompile` answers.
//!
//! Stored pseudocode is never rewritten. When the binary's annotation set
//! holds types, each returned line is scanned with its tokens and gets a
//! list of edits (byte ranges of the stored text and their replacement),
//! which the annotation layer (`annotations::present`) merges with its own
//! token renames. Lines are never added or removed, so paging keeps its
//! meaning.
//!
//! What is applied, only on an exact match (anything else prints as before):
//!
//! - `*(T*)(p + 0xN)` and `*(T*)p`, where `p` has a known pointer type
//!   (an applied signature's parameter, an applied variable type, or an
//!   earlier access of this kind), becomes `p->field` (`p->a.b[2]`,
//!   `p[1].x`) when a member starts exactly at `N` with exactly
//!   `sizeof(T)` bytes;
//! - `p[k]`, `*p` and `*(T*)(p + k)`, where the stored text declares `p`
//!   as a pointer of known element size and an applied type (a variable
//!   type, or a prototype the header shows for a parameter) makes it a
//!   pointer to a structure or union, becomes `p->field` (or `p[j].field`)
//!   when the byte address `k * sizeof(element)` is a member of exactly the
//!   access width; `p + k` used as a value (an argument, a returned or
//!   assigned value) becomes `&p->field` when a member starts there. Each
//!   use is rewritten on its own: any other use whose meaning depends on
//!   the element size is printed through a cast to the stored pointer type
//!   (`((uint64_t *)p)[1]`), which C reads as before, and is listed in the
//!   reply's `fields_unresolved`. The declaration is printed with the
//!   applied type, and so is the pointer cast its initializer starts with.
//!   This needs every line of the function; a use no cast keeps (`p++`,
//!   `p += 2`, `&p`) leaves the variable as printed;
//! - a constant byte step of a typed pointer (`p + 4`) prints in its
//!   elements instead, because C scales it (`p + 1` for a `uint32_t *p`);
//!   a step no whole element reaches is taken through `(char*)p + 5`. A
//!   step that cannot be rewritten (a dynamic amount, a pointer with no
//!   known element size, a page that does not show its declaration) is left
//!   as printed and listed in the reply's `pointer_steps`;
//! - `*(T*)(rsp - 0xN)` (a stack slot relative to the stack pointer at
//!   entry) becomes the name of a local or parameter that debug info or an
//!   applied variable type places there with that size;
//! - `*(T*)0xADDR` and `*(T*)(0xADDR + 0xN)` inside a typed global becomes
//!   `g`, `g.field` or `g[i]`;
//! - a signature names the function's parameters (by the ABI's argument
//!   registers, as the pseudocode prints them) and replaces the header
//!   line with the declared prototype. When the counts differ, the
//!   parameters both have show the declared types and names, a parameter
//!   only the code has keeps its inferred type, one only the prototype has
//!   is left out, and the reply's `signature.header_partial` says so;
//! - a debug-info signature's name is shown for function tokens that have
//!   no annotated name;
//! - `p->field_N`, a field of a structure the struct-types layer inferred
//!   (`decompile::struct_types`), where `p` has a known pointer type, is
//!   shown as the known member at `N` on the same rule as `*(T*)(p + N)`,
//!   with the field's width from the definition the text prints above the
//!   function (`uint32_t field_10;`): known types come before inferred
//!   ones.

use std::{
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

use serde_json::{Value, json};

use super::{
    builtin::Platform,
    c::{self, Resolver},
    layout::{self, PathStep},
    model::{Abi, DefKind, Encoding, Signature, Ty, TypeDef},
    store::{self, Resolvers},
};
use crate::{
    annotations::{self, AnnotationSet},
    decompile::{
        SourceLine,
        tokens::{EntityRef, TokenKind},
    },
};

/// One replacement of a byte range of a stored line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LineEdit {
    pub start: usize,
    pub end: usize,
    pub text: String,
    pub kind: &'static str,
    /// The stored text replaced (for the reply's substitution list).
    pub was: String,
}

/// What a typed pointer's `± constant` use becomes in the read-time layer.
enum StepAction {
    /// A line edit; the flag says it replaces the pointer's token itself.
    Edit(LineEdit, bool),
    /// The use is a step this layer cannot rewrite; it stays as printed.
    Unresolved(&'static str),
}

/// Substitutions listed one by one in a reply.
const MAX_LISTED: usize = 64;
/// Nested dereferences parsed in one expression.
const MAX_EXPR_DEPTH: usize = 16;
/// Globals indexed per set.
const MAX_GLOBALS: usize = 1_000_000;

const NOTE: &str = "Types were applied at read time: field names, parameter and local names \
                    and prototypes come from types and signatures a user or an agent declared \
                    or from a debug file the caller loaded (each listed with its source); zword \
                    did not infer them. Only exact matches are rewritten. Pass types false for \
                    the text without types.";

const FIELDS_KEPT_NOTE: &str = "A use of a struct pointer whose byte offset is no member of exactly the width it reads (no member there, one of another width, a byte inside one, or a dynamic index) is printed through a cast to the pointer type the stored text declared, so C reads the bytes it read before. Each such use is listed here (the first 64), so the text names only some of its accesses.";

/// Added to the reply only when something shown has source `imported`, so
/// answers without imported types keep their bytes.
const IMPORTED_NOTE: &str = "Entries with source imported were stated by another tool's export (a Ghidra or IDA interchange file; origin names the format and the file's SHA-256) and read by interop_import. The export does not say whether a person typed a prototype or the other tool's analysis produced it. zword neither observed nor inferred these entries and did not check them against the code.";

/// Does the set hold anything this layer applies?
pub fn has_types(set: &AnnotationSet) -> bool {
    [
        store::SIGNATURE,
        store::VARIABLE,
        store::GLOBAL,
        store::STRUCT,
        store::UNION,
    ]
    .iter()
    .any(|kind| set.kind(kind).next().is_some())
}

/// Whether a stored name matches the query's pre-folded `needle`.
fn name_matches(candidate: &str, needle: &str, contains: bool, ignore_case: bool) -> bool {
    let folded;
    let candidate = if ignore_case {
        folded = candidate.to_lowercase();
        folded.as_str()
    } else {
        candidate
    };
    if contains {
        candidate.contains(needle)
    } else {
        candidate == needle
    }
}

/// Names of a stored kind that match a query, as `(address, name, source)`
/// in address order, at most `limit`.
fn stored_names(
    set: &AnnotationSet,
    kind: &str,
    text: &str,
    contains: bool,
    ignore_case: bool,
    limit: usize,
) -> Vec<(u64, String, String)> {
    let needle = if ignore_case {
        text.to_lowercase()
    } else {
        text.to_owned()
    };
    let mut found = Vec::new();
    for (key, entry) in set.kind(kind) {
        let Some(name) = entry.value["name"].as_str() else {
            continue;
        };
        let matched = |candidate: &str| name_matches(candidate, &needle, contains, ignore_case);
        if (matched(name) || entry.value["linkage_name"].as_str().is_some_and(matched))
            && let Some(address) = annotations::parse_address_key(key)
        {
            found.push((
                address,
                name.to_owned(),
                store::provenance(set, &entry.value).to_owned(),
            ));
        }
    }
    found.sort();
    found.truncate(limit);
    found
}

/// Function names of saved signatures that match a query, as
/// `(entry, name, source)` in address order, at most `limit`.
pub fn signature_names(
    set: &AnnotationSet,
    text: &str,
    contains: bool,
    ignore_case: bool,
    limit: usize,
) -> Vec<(u64, String, String)> {
    stored_names(set, store::SIGNATURE, text, contains, ignore_case, limit)
}

/// Data names of saved global types (debug info or a declared global) that
/// match a query, as `(address, name, source)` in address order.
pub fn global_names(
    set: &AnnotationSet,
    text: &str,
    contains: bool,
    ignore_case: bool,
    limit: usize,
) -> Vec<(u64, String, String)> {
    stored_names(set, store::GLOBAL, text, contains, ignore_case, limit)
}

#[derive(Debug, Clone)]
struct Var {
    name: Option<String>,
    ty: Ty,
    source: String,
    /// The key the variable is stored under (`v3`, `rsp-0x20`). A
    /// signature's parameter is keyed by its argument register.
    key: String,
    /// Stated by an applied variable annotation, not by a signature.
    applied: bool,
}

#[derive(Debug, Clone)]
struct GlobalEntry {
    name: Option<String>,
    ty: Ty,
    size: u64,
}

type GlobalIndex = BTreeMap<u64, GlobalEntry>;

/// Index of typed globals, kept with the (immutable) set it is built from.
fn globals(set: &AnnotationSet, abi: &Abi, resolver: &dyn Resolver) -> Arc<GlobalIndex> {
    set.memo("types.globals", || build_globals(set, abi, resolver))
}

fn build_globals(set: &AnnotationSet, abi: &Abi, resolver: &dyn Resolver) -> GlobalIndex {
    let mut index = GlobalIndex::new();
    for (key, entry) in set.kind(store::GLOBAL).take(MAX_GLOBALS) {
        let value = store::unpack(&entry.value);
        let (Some(address), Ok(ty)) = (
            annotations::parse_address_key(key),
            store::ty_from_json(&value["type"]),
        ) else {
            continue;
        };
        let Some((size, _)) = layout::size_align(&ty, abi, resolver) else {
            continue;
        };
        if size == 0 {
            continue;
        }
        index.insert(
            address,
            GlobalEntry {
                // A name of the debug file or of a caller: printed as code.
                name: entry.value["name"]
                    .as_str()
                    .map(|name| crate::ident::display(name).into_owned()),
                ty,
                size,
            },
        );
    }
    index
}

/// A function's signature and typed variables as [`apply`] reads them
/// from the set.
/// A stored signature the text's field accesses do not fit: its name,
/// parameters, source and the reason it is not shown.
type WithheldSignature = (Option<String>, Signature, String, String);

struct Loaded {
    signature: Option<(Option<String>, Signature, String)>,
    withheld: Option<WithheldSignature>,
    vars: HashMap<String, Var>,
    slots: BTreeMap<i64, Var>,
}

/// What a page of one function shows of the types.
pub struct Applied {
    /// One list of edits per line, sorted, not overlapping.
    pub edits: Vec<Vec<LineEdit>>,
    /// The reply's `types` object.
    pub summary: Value,
}

struct Context<'a> {
    set: &'a AnnotationSet,
    abi: Abi,
    resolvers: Resolvers<'a>,
    entry: u64,
    artifact: &'a str,
    stack_pointer: &'static str,
    vars: HashMap<String, Var>,
    slots: BTreeMap<i64, Var>,
    globals: Arc<GlobalIndex>,
    used_types: BTreeMap<String, String>,
    /// The set names a variable of this function.
    variable_names: bool,
    /// Member lookups given up at the layout step budget on this page.
    member_lookups_cut: usize,
    /// The bytes of each field the struct-types layer's definitions name
    /// (`field_10`); `None` when two structures give one name two widths.
    struct_fields: HashMap<String, Option<u64>>,
    /// The bytes of the frame slots and globals the inferred-types layer
    /// names, from their declarations on the page (`named_widths`).
    named_widths: HashMap<String, u64>,
    /// The element size of each pointer variable the stored text declares
    /// (`uint32_t *v1 = ...`): what a subscript of it counts in. The
    /// declaration is read from the stored text, which read-time edits do
    /// not change.
    printed_pointers: HashMap<String, u64>,
    /// Keys of applied variable entries that produced a read-time edit.
    used_variables: std::collections::BTreeSet<String>,
    /// Start addresses of typed globals that produced a read-time edit.
    used_globals: std::collections::BTreeSet<u64>,
    /// Applied values that produced no edit, each with the reason (only
    /// when every line of the function was given).
    variables_unresolved: BTreeMap<String, &'static str>,
    /// How the stored text declares each declared identifier: as a pointer
    /// (arithmetic printed already scales), as a non-pointer (byte
    /// arithmetic), or not on this page. The steps of a typed pointer are
    /// rewritten in elements only when the stored text treated it as bytes.
    stored_decls: HashMap<String, StoredDecl>,
    /// Constant byte steps of typed pointers printed in elements.
    steps_scaled: usize,
    /// Steps of typed pointers that could not be scaled, by identifier.
    steps_unresolved: BTreeMap<String, &'static str>,
    /// Whether the applied signature's prototype (and so its parameters'
    /// pointer types) is shown on this page.
    signature_shown: bool,
    /// The stored signature was withheld; its name is not shown.
    signature_withheld: bool,
    /// Applied variables whose typed declaration is rewritten on this page.
    /// A step is scaled only under a declaration that shows the type.
    declared_vars: std::collections::BTreeSet<String>,
    /// The argument registers whose declared type the rewritten header
    /// shows (every parameter of the prototype when the counts agree, the
    /// ones it covers when they do not).
    header_registers: std::collections::BTreeSet<String>,
    /// Why the rewritten header shows the prototype only in part (its
    /// parameter count differs from the code's).
    header_partial: Option<String>,
    /// Uses of a planned struct pointer that no member maps exactly, kept
    /// through a cast to the pointer type the stored text declared: listed
    /// (at most [`MAX_LISTED`]) and counted.
    fields_kept: Vec<Value>,
    fields_kept_count: usize,
}

/// How the stored pseudocode declares an identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StoredDecl {
    /// A pointer type the stored text already scales arithmetic for, with
    /// the element size it scales by when the declaration's pointee is
    /// known.
    Pointer { element: Option<u64> },
    /// A non-pointer (an integer holding an address): its `± constant` is
    /// in bytes.
    Base,
    /// Two declarations disagree; leave its steps as printed.
    Unknown,
}

/// The fields of the structures the struct-types layer defines above a
/// function (`struct s_<entry>_<n> {` ... `uint32_t field_10;` ... `};`),
/// with their bytes; a name two definitions give two widths is `None`.
fn struct_fields<'l>(lines: impl Iterator<Item = &'l str>) -> HashMap<String, Option<u64>> {
    let mut fields: HashMap<String, Option<u64>> = HashMap::new();
    let mut inside = false;
    for line in lines {
        if line.starts_with("struct s_") && line.ends_with(" {") {
            inside = true;
            continue;
        }
        if !inside {
            continue;
        }
        if line == "};" {
            inside = false;
            continue;
        }
        let Some(rest) = without_storage_comment(line).trim().strip_suffix(';') else {
            continue;
        };
        let Some((ty, name)) = rest.rsplit_once(' ') else {
            continue;
        };
        // A pointer to another structure (`struct s_1000_2 *field_8`).
        let (ty, name) = match name.strip_prefix('*') {
            Some(name) => ("pointer", name),
            None => (ty, name),
        };
        let bytes = match ty {
            "uint8_t" => 1,
            "uint16_t" => 2,
            "uint32_t" => 4,
            "uint64_t" | "pointer" => 8,
            "uint128_t" => 16,
            _ => continue,
        };
        if !name.starts_with("field_") {
            continue;
        }
        fields
            .entry(name.to_owned())
            .and_modify(|known| {
                if *known != Some(bytes) {
                    *known = None;
                }
            })
            .or_insert(Some(bytes));
    }
    fields
}

/// A declaration line without the trailing comment the variable-storage
/// layer adds (`// stack -0xc`, `// ram 0x4010`).
fn without_storage_comment(line: &str) -> &str {
    line.split_once(" // ").map_or(line, |(code, _)| code)
}

/// The bytes of each frame slot and global the inferred-types layer names
/// (`local_<hex>`, `local_<hex>_<bits>`, `g_<hex>`), read from their
/// declarations: `uint32_t local_24, local_c;`, `extern uint64_t g_6b4f0;`,
/// `extern code_ptr_t g_1400353a0;`, or a pointer on a line of its own
/// (`const char *local_30;`). A name two declarations give two widths has
/// none.
fn named_widths<'l>(
    lines: impl Iterator<Item = &'l str>,
    pointer_size: u64,
) -> HashMap<String, u64> {
    let named = |name: &str, is_extern: bool| {
        let hex =
            |text: &str| !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_hexdigit());
        if is_extern {
            return !name.is_empty()
                && name
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
                && !name.as_bytes()[0].is_ascii_digit();
        }
        match name.strip_prefix("local_") {
            Some(rest) => match rest.split_once('_') {
                Some((offset, bits)) => {
                    hex(offset) && !bits.is_empty() && bits.bytes().all(|b| b.is_ascii_digit())
                }
                None => hex(rest),
            },
            None => name.strip_prefix("g_").is_some_and(hex),
        }
    };
    let mut widths: HashMap<String, Option<u64>> = HashMap::new();
    for line in lines {
        // The variable-storage layer ends a declaration with a comment
        // (`uint32_t local_c; // stack -0xc`): the declaration is before it.
        let Some(declaration) = without_storage_comment(line).trim().strip_suffix(';') else {
            continue;
        };
        let (is_extern, declaration) = match declaration.strip_prefix("extern ") {
            Some(rest) => (true, rest),
            None => (false, declaration),
        };
        let (bytes, names): (u64, Vec<&str>) = match declaration.split_once(' ') {
            Some(("uint8_t", names)) => (1, names.split(", ").collect()),
            Some(("uint16_t", names)) => (2, names.split(", ").collect()),
            Some(("uint32_t", names)) => (4, names.split(", ").collect()),
            Some(("uint64_t", names)) => (8, names.split(", ").collect()),
            Some(("uint128_t", names)) => (16, names.split(", ").collect()),
            // The use-types layer's code pointers (`extern code_ptr_t g_1400353a0;`).
            Some(("code_ptr_t", names)) => (pointer_size, names.split(", ").collect()),
            _ => match declaration.rsplit_once(" *") {
                Some((_, name)) if !name.contains([' ', ',', '*']) => (pointer_size, vec![name]),
                _ => continue,
            },
        };
        for name in names {
            if !named(name, is_extern) {
                continue;
            }
            widths
                .entry(name.to_owned())
                .and_modify(|known| {
                    if *known != Some(bytes) {
                        *known = None;
                    }
                })
                .or_insert(Some(bytes));
        }
    }
    widths
        .into_iter()
        .filter_map(|(name, bytes)| Some((name, bytes?)))
        .collect()
}

/// The type a pointer declarator points to: the declaration without one
/// trailing `*` (`char **v` declares a pointer to `char *`), so a
/// multi-level pointer's element is a pointer.
fn pointee_type(declaration: &str) -> &str {
    let trimmed = declaration.trim();
    trimmed
        .strip_suffix('*')
        .map(str::trim_end)
        .unwrap_or(trimmed)
}

/// The element size of each pointer-typed variable the text declares
/// (`uint32_t *v1`, `uint64_t *rcx`), read from the type token the emitter
/// attaches to its declarator, or, for the declaration block the emitter
/// prints without a type token, from the text before the name. A type whose
/// size cannot be worked out here (an inferred `struct s_*` that only the
/// text defines) is left out.
fn pointer_declarations<'a>(
    lines: impl Iterator<Item = &'a SourceLine>,
    abi: &Abi,
    resolver: &dyn Resolver,
) -> HashMap<String, u64> {
    let mut widths: HashMap<String, Option<u64>> = HashMap::new();
    for line in lines {
        let mut tokens: Vec<_> = line.tokens.iter().collect();
        tokens.sort_by_key(|token| token.start);
        for (index, token) in tokens.iter().enumerate() {
            if !matches!(token.kind, TokenKind::Param | TokenKind::Local) {
                continue;
            }
            let start = token.start as usize;
            let end = start + usize::from(token.len);
            let Some(ident) = line.text.get(start..end) else {
                continue;
            };
            let typed = previous_nonempty(&tokens, index).and_then(|previous| {
                if previous.kind != TokenKind::Type {
                    return None;
                }
                let previous_start = previous.start as usize;
                let previous_end = previous_start + usize::from(previous.len);
                if previous_end != start {
                    return None;
                }
                let text = line.text.get(previous_start..previous_end)?;
                (text.ends_with('*') && !text.starts_with('(')).then_some(text)
            });
            // A header's parameter is read from its own segment of the
            // parameter list, never from the text before the list.
            let header = (token.kind == TokenKind::Param)
                .then(|| header_parameter_type(line, start, end))
                .flatten()
                .map(|(_, ty)| ty);
            let Some(declaration) = typed
                .or(header)
                .or_else(|| declaration_prefix(&line.text, start, end))
            else {
                continue;
            };
            let head = pointee_type(declaration);
            let Some(bytes) = element_size(head, abi, resolver) else {
                continue;
            };
            widths
                .entry(ident.to_owned())
                .and_modify(|known| {
                    if *known != Some(bytes) {
                        *known = None;
                    }
                })
                .or_insert(Some(bytes));
        }
    }
    widths
        .into_iter()
        .filter_map(|(name, bytes)| Some((name, bytes?)))
        .collect()
}

/// Whether a use of `base` is the pointer value itself, so `base ± step` is
/// pointer arithmetic on it: the expression starts there rather than being
/// a dereference, a cast to an integer, or the result of another operation.
fn step_context_allows(
    text: &str,
    tokens: &[&crate::decompile::tokens::Token],
    index: usize,
) -> bool {
    let previous = previous_nonempty(tokens, index);
    // Text between the previous token and the base that no token covers
    // (the `(` after a cast-dereference operator `*(uint32_t*)`, or after
    // a callee's name) decides first: its last character is what the base
    // follows.
    let gap_start = previous.map_or(0, |token| token.start as usize + usize::from(token.len));
    let Some(gap) = text.get(gap_start..tokens[index].start as usize) else {
        return false;
    };
    let gap = gap.trim_end();
    if !gap.is_empty() {
        let opens = gap.ends_with(['(', ',', '=', ';', '?', ':'])
            && !["==", "!=", "<=", ">="]
                .iter()
                .any(|comparison| gap.ends_with(comparison));
        return opens || gap.ends_with("&&") || gap.ends_with("||");
    }
    let Some(previous) = previous else {
        return true;
    };
    let Some(previous_text) = token_text(text, previous) else {
        return false;
    };
    match previous.kind {
        TokenKind::Keyword => true,
        TokenKind::Operator | TokenKind::Punct => matches!(
            previous_text,
            "(" | "," | "=" | ";" | "?" | ":" | "&&" | "||"
        ),
        _ => false,
    }
}

/// Whether the text after a step's operand ends that operand: nothing
/// follows on the line, or a token that binds less tightly than `+` and
/// cannot take part in the pointer's arithmetic (`;`, `)`, `,`, `]`, `?`,
/// `:`, a comparison or a logical operator). Anything else (`+`, `*`, a
/// shift, ...) continues the step.
fn ends_step_operand(after: &str) -> bool {
    let after = after.trim_start();
    if after.is_empty() {
        return true;
    }
    if ["==", "!=", "<=", ">=", "&&", "||"]
        .iter()
        .any(|operator| after.starts_with(operator))
    {
        return true;
    }
    let mut chars = after.chars();
    match chars.next() {
        Some(';' | ')' | ',' | ']' | '?' | ':') => true,
        // `<` and `>` compare; `<<` and `>>` shift.
        Some(first @ ('<' | '>')) => chars.next() != Some(first),
        _ => false,
    }
}

/// The pointer type the text before a declarator spells, when the emitter
/// left no type token on the line (its top declaration block). None unless
/// the name ends a declaration (`=`, `;` or `,` follows it).
fn declaration_prefix(text: &str, start: usize, end: usize) -> Option<&str> {
    let prefix = text.get(..start)?.trim();
    if !prefix.ends_with('*') || prefix.starts_with('(') {
        return None;
    }
    let after = text.get(end..)?.trim_start();
    after
        .chars()
        .next()
        .is_some_and(|c| matches!(c, '=' | ';' | ','))
        .then_some(prefix)
}

/// The pointer type a function header spells for the parameter at
/// `start..end` (`void f(uint64_t *rdi, uint32_t rsi) {`), with the byte
/// where it starts: the text between the `(` or `,` before the name and the
/// name. None unless the line is a header (a function token before the
/// name, `) {` at its end) and a `,` or `)` follows the name.
fn header_parameter_type(line: &SourceLine, start: usize, end: usize) -> Option<(usize, &str)> {
    let text = line.text.as_str();
    if !text.trim_end().ends_with(") {") || text.trim_start().starts_with("//") {
        return None;
    }
    if !line
        .tokens
        .iter()
        .any(|token| token.kind == TokenKind::Function && (token.start as usize) < start)
    {
        return None;
    }
    let after = text.get(end..)?.trim_start();
    if !after.starts_with([',', ')']) {
        return None;
    }
    let before = text.get(..start)?;
    let cut = before.rfind(['(', ','])? + 1;
    let segment = &before[cut..];
    let type_start = cut + (segment.len() - segment.trim_start().len());
    let ty = text.get(type_start..start)?;
    (ty.ends_with('*') && !ty.starts_with('(')).then_some((type_start, ty))
}

/// How the stored text declares each identifier: the type segment before a
/// declarator name, when it parses as a C type. Used to tell byte arithmetic
/// on an integer parameter from element arithmetic already printed for a
/// stored pointer.
fn stored_declarations(
    lines: &[SourceLine],
    abi: &Abi,
    resolver: &dyn Resolver,
) -> HashMap<String, StoredDecl> {
    let mut decls: HashMap<String, StoredDecl> = HashMap::new();
    for line in lines {
        let mut tokens: Vec<_> = line.tokens.iter().collect();
        tokens.sort_by_key(|token| token.start);
        for (index, token) in tokens.iter().enumerate() {
            if !matches!(token.kind, TokenKind::Param | TokenKind::Local) {
                continue;
            }
            let start = token.start as usize;
            let end = start + usize::from(token.len);
            let Some(ident) = line.text.get(start..end) else {
                continue;
            };
            if ident.is_empty() {
                continue;
            }
            let after = line.text.get(end..).unwrap_or("").trim_start();
            if !after
                .chars()
                .next()
                .is_some_and(|c| matches!(c, ')' | ',' | '=' | ';'))
            {
                continue;
            }
            // A cast before a name is an expression using it, not a declaration.
            if let Some(previous) = previous_nonempty(&tokens, index)
                && (previous.kind == TokenKind::Type || previous.kind == TokenKind::Operator)
                && token_text(&line.text, previous).is_some_and(|text| text.ends_with(')'))
            {
                continue;
            }
            let before = line.text.get(..start).unwrap_or("");
            let cut = before
                .rfind(|c: char| matches!(c, '(' | ',' | '=' | ';' | '{' | '}'))
                .map_or(0, |at| at + 1);
            let segment = before.get(cut..).unwrap_or("").trim();
            if segment.is_empty() {
                continue;
            }
            let Ok(ty) = c::parse_type(segment, abi, resolver) else {
                continue;
            };
            let class = if pointerish_type(&ty, resolver, 0) {
                StoredDecl::Pointer {
                    element: stored_pointer_element(&ty, abi, resolver, 0),
                }
            } else {
                StoredDecl::Base
            };
            match decls.get(ident) {
                Some(existing) if *existing != class => {
                    decls.insert(ident.to_owned(), StoredDecl::Unknown);
                }
                Some(_) => {}
                None => {
                    decls.insert(ident.to_owned(), class);
                }
            }
        }
    }
    decls
}

/// The bytes of the element a stored declaration's pointer points at,
/// following typedefs and qualifiers.
fn stored_pointer_element(
    ty: &Ty,
    abi: &Abi,
    resolver: &dyn Resolver,
    depth: usize,
) -> Option<u64> {
    if depth > 16 {
        return None;
    }
    match ty {
        Ty::Qualified { ty, .. } => stored_pointer_element(ty, abi, resolver, depth + 1),
        Ty::Named {
            kind: DefKind::Typedef,
            name,
        } => resolver
            .lookup(DefKind::Typedef, name)
            .and_then(|def| def.target)
            .and_then(|target| stored_pointer_element(&target, abi, resolver, depth + 1)),
        Ty::Pointer { to, .. } | Ty::Array { of: to, .. } => {
            layout::size_align(to, abi, resolver).map(|(size, _)| size)
        }
        _ => None,
    }
}

/// Whether a type is a pointer or an array, following typedefs and
/// qualifiers.
fn pointerish_type(ty: &Ty, resolver: &dyn Resolver, depth: usize) -> bool {
    if depth > 16 {
        return false;
    }
    match ty {
        Ty::Qualified { ty, .. } => pointerish_type(ty, resolver, depth + 1),
        Ty::Named {
            kind: DefKind::Typedef,
            name,
        } => resolver
            .lookup(DefKind::Typedef, name)
            .and_then(|def| def.target)
            .is_some_and(|target| pointerish_type(&target, resolver, depth + 1)),
        Ty::Pointer { .. } | Ty::Array { .. } => true,
        _ => false,
    }
}

/// A byte constant as a signed step: `4`, `0xfffffffffffffffc` and `-4` are
/// 4, -4 and -4.
fn step_constant(text: &str) -> Option<i64> {
    let parse = |text: &str| -> Option<u64> {
        match text.strip_prefix("0x") {
            Some(digits) => u64::from_str_radix(digits, 16).ok(),
            None => text.parse().ok(),
        }
    };
    match text.strip_prefix('-') {
        Some(rest) => {
            let magnitude = parse(rest)?;
            (magnitude <= 1u64 << 63).then(|| (magnitude as i64).wrapping_neg())
        }
        None => Some(parse(text)? as i64),
    }
}

/// The bytes of an element type as a declaration spells it
/// (`uint32_t`, `struct node`, `const char`).
fn element_size(text: &str, abi: &Abi, resolver: &dyn Resolver) -> Option<u64> {
    if let Some(bytes) = cast_size(text) {
        return Some(bytes);
    }
    let ty = c::parse_type(text, abi, resolver).ok()?;
    layout::size_align(&ty, abi, resolver).map(|(size, _)| size)
}

/// A subscript index as the array-types layer prints it (`0xe`, `5`,
/// `-0x1`).
fn index_literal(text: &str) -> Option<i64> {
    let (negative, digits) = match text.strip_prefix('-') {
        Some(digits) => (true, digits),
        None => (false, text),
    };
    let value = match digits.strip_prefix("0x") {
        Some(digits) => i128::from_str_radix(digits, 16).ok()?,
        None => digits.parse::<i128>().ok()?,
    };
    let value = i64::try_from(value).ok()?;
    Some(if negative { -value } else { value })
}

/// A use of a typed pointer that does not depend on the size of its
/// elements: assigning it, passing it to a call, comparing it, storing it
/// or returning it. Pointer arithmetic, indexing, dereferencing and taking
/// its address do depend on the declared element type and are not allowed
/// once the declaration is rewritten.
fn safe_value_use(text: &str, start: usize, end: usize) -> bool {
    let before = text.get(..start).unwrap_or("").trim_end();
    let after = text.get(end..).unwrap_or("").trim_start();
    let before_char = before.chars().next_back();
    let after_char = after.chars().next();
    let before_two: String = before
        .chars()
        .rev()
        .take(2)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    let after_two: String = after.chars().take(2).collect();
    // A shift or a compound assignment changes the value through the
    // pointer's arithmetic, and an increment is a step.
    let arithmetic_operator = [
        "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<", ">>", "++", "--",
    ];
    if arithmetic_operator.contains(&before_two.as_str())
        || arithmetic_operator.contains(&after_two.as_str())
    {
        return false;
    }
    // Logical operators and comparisons read the pointer's value; they do
    // not scale it.
    let value_only = ["&&", "||", "==", "!=", "<=", ">="];
    if value_only.contains(&before_two.as_str()) || value_only.contains(&after_two.as_str()) {
        return true;
    }
    if (before_char == Some('<') && !before.ends_with("<<"))
        || (after_char == Some('<') && !after.starts_with("<<"))
        || (before_char == Some('>') && !before.ends_with(">>"))
        || (after_char == Some('>') && !after.starts_with(">>"))
    {
        return true;
    }
    let arithmetic = |c: char| {
        matches!(
            c,
            '+' | '-' | '*' | '/' | '%' | '&' | '|' | '^' | '~' | '<' | '>'
        )
    };
    !before_char.is_some_and(arithmetic)
        && !after_char.is_some_and(arithmetic)
        && !before_char.is_some_and(|c| c == '[')
        && !after_char.is_some_and(|c| c == '[' || c == ']')
}

/// Type spellings compared without spaces: `uint32_t *` and
/// `(uint32_t *)` name one type.
fn normalized_type(text: &str) -> String {
    text.chars().filter(|c| !c.is_whitespace()).collect()
}

/// Whether `cast` is the outermost operation of the initializer of the
/// declarator ending at `declarator_end`: it is the first non-space token
/// after `=` and the operand it casts runs to the end of the initializer.
/// A cast inside arithmetic (`(char *)out + 5`) is not: its type decides
/// that arithmetic, so changing it would change the address.
fn cast_is_outermost(
    text: &str,
    declarator_end: usize,
    cast: &crate::decompile::tokens::Token,
) -> bool {
    let start = cast.start as usize;
    let Some(head) = text.get(declarator_end..start) else {
        return false;
    };
    let Some(equal) = head.rfind('=') else {
        return false;
    };
    if !head[equal + 1..].trim().is_empty() {
        return false;
    }
    let bytes = text.as_bytes();
    let Some(mut at) = unary_expression_end(bytes, start + usize::from(cast.len), 0) else {
        return false;
    };
    while at < bytes.len() && bytes[at].is_ascii_whitespace() {
        at += 1;
    }
    matches!(bytes.get(at).copied(), None | Some(b';') | Some(b','))
}

/// The end of the operand expression starting at `at` (a C unary or
/// postfix expression), for telling whether a cast is the outermost
/// operation. Parenthesized expressions, calls, subscripts, member steps and
/// literals are consumed; a binary operator ends the operand.
fn unary_expression_end(bytes: &[u8], at: usize, depth: usize) -> Option<usize> {
    if depth > 16 {
        return None;
    }
    let mut at = at;
    skip_space(bytes, &mut at);
    while matches!(
        bytes.get(at).copied(),
        Some(b'*' | b'&' | b'-' | b'+' | b'!' | b'~')
    ) {
        at += 1;
        skip_space(bytes, &mut at);
    }
    // One primary.
    let parenthesized = match bytes.get(at).copied()? {
        b'(' => {
            at = skip_balanced(bytes, at, b'(', b')')?;
            true
        }
        b'[' => {
            at = skip_balanced(bytes, at, b'[', b']')?;
            true
        }
        b'"' | b'\'' => {
            at = skip_quoted(bytes, at)?;
            false
        }
        byte if byte.is_ascii_alphanumeric() || byte == b'_' => {
            at = identifier_end(bytes, at);
            false
        }
        _ => return None,
    };
    // Postfix calls, subscripts and members.
    loop {
        skip_space(bytes, &mut at);
        match bytes.get(at).copied() {
            Some(b'(') => at = skip_balanced(bytes, at, b'(', b')')?,
            Some(b'[') => at = skip_balanced(bytes, at, b'[', b']')?,
            Some(b'.') => {
                at += 1;
                skip_space(bytes, &mut at);
                at = identifier_end(bytes, at);
            }
            Some(b'-') if bytes.get(at + 1).copied() == Some(b'>') => {
                at += 2;
                skip_space(bytes, &mut at);
                at = identifier_end(bytes, at);
            }
            _ => break,
        }
    }
    skip_space(bytes, &mut at);
    // `(type)name` is a cast whose operand runs on; the type is not known
    // here, but `(expression)name` is not valid C, so a name after a
    // parenthesized group is the operand of a cast.
    if parenthesized
        && bytes
            .get(at)
            .is_some_and(|byte| byte.is_ascii_alphabetic() || *byte == b'_')
    {
        at = unary_expression_end(bytes, at, depth + 1)?;
    }
    Some(at)
}

fn skip_space(bytes: &[u8], at: &mut usize) {
    while bytes
        .get(*at)
        .is_some_and(|byte| byte.is_ascii_whitespace())
    {
        *at += 1;
    }
}

fn identifier_end(bytes: &[u8], at: usize) -> usize {
    let mut at = at;
    while bytes
        .get(at)
        .is_some_and(|byte| byte.is_ascii_alphanumeric() || *byte == b'_' || *byte == b'.')
    {
        at += 1;
    }
    at
}

fn skip_quoted(bytes: &[u8], at: usize) -> Option<usize> {
    let quote = *bytes.get(at)?;
    let mut at = at + 1;
    while let Some(&byte) = bytes.get(at) {
        if byte == b'\\' {
            at += 2;
            continue;
        }
        at += 1;
        if byte == quote {
            return Some(at);
        }
    }
    None
}

fn skip_balanced(bytes: &[u8], at: usize, open: u8, close: u8) -> Option<usize> {
    let mut depth = 0usize;
    let mut at = at;
    while let Some(&byte) = bytes.get(at) {
        if byte == b'"' || byte == b'\'' {
            at = skip_quoted(bytes, at)?;
            continue;
        }
        if byte == open {
            depth += 1;
        } else if byte == close {
            depth = depth.checked_sub(1)?;
            if depth == 0 {
                return Some(at + 1);
            }
        }
        at += 1;
    }
    None
}

fn token_text<'a>(text: &'a str, token: &crate::decompile::tokens::Token) -> Option<&'a str> {
    let start = token.start as usize;
    text.get(start..start + usize::from(token.len))
}

/// The token before `index` that covers bytes; the pipeline puts
/// zero-length type tokens at the start of an operand.
fn previous_nonempty<'a>(
    tokens: &[&'a crate::decompile::tokens::Token],
    index: usize,
) -> Option<&'a crate::decompile::tokens::Token> {
    tokens[..index]
        .iter()
        .rev()
        .copied()
        .find(|token| token.len != 0)
}

/// The index of the first token after `index` that covers bytes.
fn next_nonempty_index(tokens: &[&crate::decompile::tokens::Token], index: usize) -> Option<usize> {
    (index + 1..tokens.len()).find(|&at| tokens[at].len != 0)
}

/// `base[k]` from `tokens[index]` on, with a constant `k` the array-types
/// layer prints for a step of whole elements: the end of the `]` token and
/// `k`. None for any other use of `base`.
fn subscript(
    text: &str,
    tokens: &[&crate::decompile::tokens::Token],
    index: usize,
) -> Option<(usize, i64)> {
    let base = tokens[index];
    let base_end = base.start as usize + usize::from(base.len);
    let literal = tokens[index + 1..]
        .iter()
        .copied()
        .find(|token| token.len != 0)?;
    if literal.kind != TokenKind::Literal {
        return None;
    }
    let literal_start = literal.start as usize;
    let literal_end = literal_start + usize::from(literal.len);
    if literal_start != base_end + 1 || text.as_bytes().get(base_end) != Some(&b'[') {
        return None;
    }
    let close = tokens[index + 1..]
        .iter()
        .copied()
        .find(|token| token.start as usize >= literal_end && token.len != 0)?;
    if close.kind != TokenKind::Operator
        || close.start as usize != literal_end
        || text.get(literal_end..literal_end + usize::from(close.len)) != Some("]")
    {
        return None;
    }
    let end = literal_end + usize::from(close.len);
    Some((end, index_literal(text.get(literal_start..literal_end)?)?))
}

/// Why a use of a planned struct pointer keeps the stored pointer type:
/// no structure to name a member of, an offset that overflows, or no
/// member at the byte offset (of exactly `width` bytes, or, for an
/// address, `width` 0, one that starts there).
fn no_member_reason(structure: bool, offset: Option<i64>, width: u64) -> String {
    if !structure {
        return "the declared type is no structure or union, so no member names it; it keeps the stored pointer type".to_owned();
    }
    let Some(offset) = offset else {
        return "its byte offset overflows, so it keeps the stored pointer type".to_owned();
    };
    let at = if offset < 0 {
        format!("-0x{:x}", offset.unsigned_abs())
    } else {
        format!("0x{offset:x}")
    };
    if width == 0 {
        format!("no member starts at byte {at}, so the address keeps the stored pointer type")
    } else {
        format!(
            "no member of exactly {width} bytes starts at byte {at} (no member there, one of another width, or a byte inside one), so it keeps the stored pointer type"
        )
    }
}

/// `*(T*)(p + k)` around the step of `tokens[index]` that ends at `stop`:
/// the range of the whole dereference and the bytes `T` reads.
fn cast_dereference_around(
    text: &str,
    tokens: &[&crate::decompile::tokens::Token],
    index: usize,
    stop: usize,
) -> Option<(usize, usize, u64)> {
    let previous = previous_nonempty(tokens, index)?;
    if previous.kind != TokenKind::Operator {
        return None;
    }
    let cast = token_text(text, previous)?;
    let inner = cast.strip_prefix("*(")?.strip_suffix("*)")?;
    let width = cast_size(inner.trim())?;
    let previous_end = previous.start as usize + usize::from(previous.len);
    if text.get(previous_end..tokens[index].start as usize)?.trim() != "(" {
        return None;
    }
    let after = text.get(stop..)?;
    let close = stop + (after.len() - after.trim_start().len());
    (text.as_bytes().get(close) == Some(&b')')).then_some((
        previous.start as usize,
        close + 1,
        width,
    ))
}

/// Whether the address `start..stop` (a step of `ident`) is used only as a
/// value whose type does not matter to C's arithmetic: a call argument, a
/// returned value or the value assigned to another variable. Its address
/// may then be printed as `&p->member`.
fn address_value_context(text: &str, start: usize, stop: usize, ident: &str) -> bool {
    let word = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let ends_with_word = |head: &str, name: &str| {
        head.strip_suffix(name)
            .is_some_and(|rest| !rest.chars().next_back().is_some_and(word))
    };
    let (Some(before), Some(after)) = (text.get(..start), text.get(stop..)) else {
        return false;
    };
    let before = before.trim_end();
    let next = after.trim_start().chars().next();
    if ends_with_word(before, "return") {
        return next == Some(';');
    }
    match before.chars().next_back() {
        Some(',') => matches!(next, Some(',' | ')')),
        Some('(') => {
            let head = before[..before.len() - 1].trim_end();
            let call = head.chars().next_back().is_some_and(word)
                && !["if", "while", "for", "switch", "return", "sizeof"]
                    .iter()
                    .any(|keyword| ends_with_word(head, keyword));
            call && matches!(next, Some(',' | ')'))
        }
        Some('=') => {
            let head = &before[..before.len() - 1];
            let assignment =
                !head.ends_with(['=', '!', '<', '>', '+', '-', '*', '/', '%', '&', '|', '^']);
            assignment && !ends_with_word(head.trim_end(), ident) && next == Some(';')
        }
        _ => false,
    }
}

/// Whether a use changes the pointer itself by its elements (`p++`,
/// `--p`, `p += 2`) or takes its address (`&p`): no cast keeps those.
fn changes_pointer(text: &str, start: usize, end: usize) -> bool {
    let before = text.get(..start).unwrap_or("").trim_end();
    let after = text.get(end..).unwrap_or("").trim_start();
    if before.ends_with("++") || before.ends_with("--") {
        return true;
    }
    if before.ends_with('&') && !before.ends_with("&&") {
        return true;
    }
    if after.starts_with("++") || after.starts_with("--") {
        return true;
    }
    ["+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="]
        .iter()
        .any(|operator| after.starts_with(operator))
}

/// Whether a postfix operator (`[`, `(`, `.`, `->`) follows `end`: a cast
/// of the operand before it needs parentheses.
fn postfix_follows(text: &str, end: usize) -> bool {
    let after = text.get(end..).unwrap_or("").trim_start();
    after.starts_with(['[', '(', '.']) || after.starts_with("->")
}

/// The edits for `lines` (stored lines of the function at `entry`, from
/// decompilation `artifact`). None when the set holds no types.
/// `definitions` are the stored lines before `lines` that define the
/// struct-types layer's structures, when the page starts after them.
/// `whole_function` says the lines are every line of the function: only
/// then is a variable's declaration rewritten, because the size of the
/// elements every use steps by must be known for every line that shows it.
pub fn apply(
    set: &AnnotationSet,
    binary_id: &str,
    entry: u64,
    artifact: &str,
    lines: &[SourceLine],
    definitions: &[SourceLine],
    whole_function: bool,
) -> Option<Applied> {
    if !has_types(set) {
        return None;
    }
    let (abi, platform) = store::config_of(set).unwrap_or((Abi::SYSV_X86_64, Platform::Posix));
    let resolvers = Resolvers::new(set, &abi, platform);
    let _ = binary_id;
    let globals = globals(set, &abi, &resolvers);
    let pointer_size = u64::from(abi.pointer_size);
    // A variable's or a signature parameter's subscripts and steps count
    // in the elements the stored declaration gives it.
    let printed_pointers = if whole_function
        && (set.kind(store::VARIABLE).next().is_some()
            || set
                .get(store::SIGNATURE, &annotations::address_key(entry))
                .is_some())
    {
        pointer_declarations(definitions.iter().chain(lines), &abi, &resolvers)
    } else {
        HashMap::new()
    };
    let mut context = Context {
        set,
        abi,
        resolvers,
        entry,
        artifact,
        stack_pointer: store::stack_pointer(&abi),
        vars: HashMap::new(),
        slots: BTreeMap::new(),
        globals,
        used_types: BTreeMap::new(),
        variable_names: set
            .prefixed(annotations::VARIABLE_NAME, &format!("0x{entry:x}/"))
            .next()
            .is_some(),
        member_lookups_cut: 0,
        struct_fields: struct_fields(
            definitions
                .iter()
                .chain(lines)
                .map(|line| line.text.as_str()),
        ),
        named_widths: named_widths(lines.iter().map(|line| line.text.as_str()), pointer_size),
        printed_pointers,
        used_variables: std::collections::BTreeSet::new(),
        used_globals: std::collections::BTreeSet::new(),
        variables_unresolved: BTreeMap::new(),
        stored_decls: HashMap::new(),
        steps_scaled: 0,
        steps_unresolved: BTreeMap::new(),
        signature_shown: false,
        signature_withheld: false,
        declared_vars: std::collections::BTreeSet::new(),
        header_registers: std::collections::BTreeSet::new(),
        header_partial: None,
        fields_kept: Vec::new(),
        fields_kept_count: 0,
    };
    // The function's signature and typed variables, read once per set
    // revision and decompilation artifact.
    // (The set is immutable: what it says of a function is kept with it.)
    let loaded = set.memo(&format!("types.loaded/{entry:x}/{artifact}"), || {
        let (signature, withheld) = context.load_signature(lines);
        context.load_variables();
        Loaded {
            signature,
            withheld,
            vars: std::mem::take(&mut context.vars),
            slots: std::mem::take(&mut context.slots),
        }
    });
    context.vars = loaded.vars.clone();
    context.slots = loaded.slots.clone();
    // How the stored text declares each name; a typed pointer's steps are
    // only rescaled when the text treated it as a byte address.
    if context
        .vars
        .values()
        .any(|var| context.pointer_like(&var.ty))
    {
        context.stored_decls = stored_declarations(lines, &context.abi, &context.resolvers);
    }
    let signature = loaded.signature.clone();
    let withheld_signature = loaded.withheld.clone();
    context.signature_withheld = withheld_signature.is_some();
    // The header line the prototype replaces, found before planning: the
    // parameters whose type it shows are planned like applied variables.
    let header = signature.as_ref().and_then(|(name, sig, _)| {
        lines.iter().enumerate().find_map(|(index, line)| {
            context
                .header(line, name.as_deref(), sig)
                .map(|edit| (index, edit))
        })
    });
    // A variable whose declaration the text prints as a pointer of known
    // element size, and whose uses a rewritten declaration leaves
    // meaningful, is planned across every line before any is edited.
    let planned = if whole_function {
        context.plan_struct_pointers(lines, signature.is_some(), header.is_some())
    } else {
        vec![Vec::new(); lines.len()]
    };
    let mut edits = Vec::with_capacity(lines.len());
    let mut header_done = false;
    for (index, line) in lines.iter().enumerate() {
        let planned_line = &planned[index];
        let mut line_edits = Vec::new();
        if !header_done
            && let Some((header_index, edit)) = &header
            && *header_index == index
        {
            header_done = true;
            // The prototype replaces the whole header line: a planned
            // declaration edit there would overlap it.
            line_edits.push(edit.clone());
            // Its parameters' types are now shown, so their steps can be
            // printed in elements on the lines that follow.
            context.signature_shown = true;
        } else {
            line_edits.extend(planned_line.iter().cloned());
            context.line(line, &mut line_edits, planned_line);
        }
        line_edits.sort_by_key(|edit| edit.start);
        edits.push(line_edits);
    }
    // After every edit is planned: a variable the older access path used
    // is not also reported as having produced no edit.
    if whole_function {
        context.note_unresolved(lines);
    }
    let mut substitutions = Vec::new();
    let mut count = 0;
    let mut seen = std::collections::BTreeSet::new();
    for edit in edits.iter().flatten() {
        count += 1;
        if substitutions.len() < MAX_LISTED && seen.insert((edit.text.clone(), edit.was.clone())) {
            substitutions.push(json!({"shown": edit.text, "was": edit.was, "kind": edit.kind}));
        }
    }
    let mut summary = json!({
        "applied": true,
        "revision": set.revision(),
        "abi": abi.name,
        "substitution_count": count,
        "substitutions": substitutions,
        "note": NOTE,
    });
    let mut imported = false;
    if let Some((name, sig, source, reason)) = &withheld_signature {
        // The prototype stays stored but is not shown: the body already
        // names fields through a parameter, and the stored text's accesses
        // are not proven to fit the prototype's layout.
        summary["signature"] = json!({
            "decl": c::render_signature(name.as_deref().unwrap_or("f"), sig),
            "source": source,
            "withheld": reason,
        });
        summary["partial"] = json!(true);
    }
    if let Some((name, sig, source)) = &signature {
        summary["signature"] = json!({
            "decl": c::render_signature(name.as_deref().unwrap_or("f"), sig),
            "source": source,
        });
        // The header is rewritten only when the pseudocode has the
        // signature's parameter count; a caller that set the signature can
        // tell whether the text shows it.
        if !header_done {
            summary["signature"]["header_rewritten"] = json!(false);
        }
        // The header shows the parameters the prototype and the code both
        // have; the reply says which are left as inferred or not shown.
        if let Some(reason) = &context.header_partial {
            summary["signature"]["header_partial"] = json!(reason);
            summary["partial"] = json!(true);
        }
        if source == store::IMPORTED {
            imported = true;
            summary["signature"]["header_rewritten"] = json!(header_done);
            if let Some(entry) = set.get(store::SIGNATURE, &annotations::address_key(entry)) {
                for key in ["from", "origin"] {
                    if !entry.value[key].is_null() {
                        summary["signature"][key] = entry.value[key].clone();
                    }
                }
            }
        }
    }
    imported |= context
        .used_types
        .values()
        .any(|source| source == store::IMPORTED);
    if !context.used_types.is_empty() {
        summary["types_used"] = json!(
            context
                .used_types
                .iter()
                .map(|(name, source)| json!({"name": name, "source": source}))
                .collect::<Vec<_>>()
        );
    }
    let sources: std::collections::BTreeSet<&str> = context
        .vars
        .values()
        .chain(context.slots.values())
        .map(|var| var.source.as_str())
        .collect();
    imported |= sources.contains(store::IMPORTED);
    if !sources.is_empty() {
        summary["variable_sources"] = json!(sources);
    }
    if imported {
        summary["imported_note"] = json!(IMPORTED_NOTE);
    }
    // Present only when an applied variable actually changed a line, so
    // replies for ordinary types are unchanged. A caller that stored a
    // variable type reads this to tell whether the type changed anything.
    if !context.used_variables.is_empty() {
        summary["variables_used"] = json!(
            context
                .used_variables
                .iter()
                .cloned()
                .collect::<Vec<String>>()
        );
    }
    // Present only when an applied variable or slot produced no edit, so
    // the caller can say why instead of "no access matched".
    if !context.variables_unresolved.is_empty() {
        summary["variables_unresolved"] = json!(
            context
                .variables_unresolved
                .iter()
                .map(|(variable, reason)| json!({"variable": variable, "reason": reason}))
                .collect::<Vec<_>>()
        );
    }
    if !context.used_globals.is_empty() {
        summary["globals_used"] = json!(
            context
                .used_globals
                .iter()
                .map(|address| format!("0x{address:x}"))
                .collect::<Vec<_>>()
        );
    }
    // A typed pointer's byte steps are printed in elements; any step this
    // layer could not rewrite is listed so the answer says so rather than
    // leaving wrong C silently.
    if context.steps_scaled > 0 || !context.steps_unresolved.is_empty() {
        let mut steps = json!({
            "scaled": context.steps_scaled,
            "note": "A step of a typed pointer prints in its elements because C scales it (out + 1 is the second element of a uint32_t *out); a step no whole element reaches is taken through (char*)out. A step that could not be rewritten is left as printed and listed here.",
        });
        if !context.steps_unresolved.is_empty() {
            steps["status"] = json!("partial");
            steps["unresolved"] = json!(
                context
                    .steps_unresolved
                    .iter()
                    .map(|(variable, reason)| json!({"variable": variable, "reason": reason}))
                    .collect::<Vec<_>>()
            );
        }
        summary["pointer_steps"] = steps;
    }
    // Uses of a struct pointer no member maps exactly: printed through a
    // cast to the stored pointer type, which C reads as before, and listed
    // so the answer says the type names only some of them.
    if context.fields_kept_count > 0 {
        summary["fields_unresolved"] = json!({
            "status": "partial",
            "count": context.fields_kept_count,
            "uses": context.fields_kept,
            "note": FIELDS_KEPT_NOTE,
        });
    }
    // Present only when it happened, so replies for ordinary types are
    // unchanged.
    if context.member_lookups_cut > 0 {
        summary["member_lookups_unresolved"] = json!({
            "count": context.member_lookups_cut,
            "reason": format!(
                "a type's members overlap too much to search within {} members a lookup; \
                 those accesses are printed as offsets, which does not mean no member is there",
                layout::MAX_MEMBER_STEPS
            ),
        });
    }
    Some(Applied { edits, summary })
}

/// The first typed-pointer step an applied summary lists as unresolved, as
/// `variable: reason`. Such a step is left in its byte form, which C scales
/// by the element size, so text showing the applied type is not exact.
pub fn unresolved_step_reason(summary: &Value) -> Option<String> {
    let row = summary["pointer_steps"]["unresolved"].as_array()?.first()?;
    Some(format!(
        "{}: {}",
        row["variable"].as_str().unwrap_or("?"),
        row["reason"].as_str().unwrap_or("unresolved")
    ))
}

/// Why an applied summary's text shows the applied types only in part,
/// other than a step left in bytes ([`unresolved_step_reason`]): uses of a
/// struct pointer kept through a cast to the stored pointer type, and a
/// header that shows a prototype whose parameter count differs from the
/// code's.
pub fn partial_reason(summary: &Value) -> Option<String> {
    let mut reasons = Vec::new();
    if let Some(reason) = fields_reason(summary) {
        reasons.push(reason);
    }
    if let Some(reason) = summary["signature"]["header_partial"].as_str() {
        reasons.push(format!("the header shows the prototype in part: {reason}"));
    }
    (!reasons.is_empty()).then(|| reasons.join("; "))
}

fn fields_reason(summary: &Value) -> Option<String> {
    let kept = &summary["fields_unresolved"];
    let count = kept["count"].as_u64().filter(|count| *count > 0)?;
    let first = &kept["uses"][0];
    Some(format!(
        "{count} use{} of a struct pointer {} no member of exactly that offset and width and {} printed through a cast to the stored pointer type (first: {}: {})",
        if count == 1 { "" } else { "s" },
        if count == 1 { "has" } else { "have" },
        if count == 1 { "is" } else { "are" },
        first["was"].as_str().unwrap_or("?"),
        first["reason"].as_str().unwrap_or("unresolved"),
    ))
}

/// Whether the edits rewrite a variable declaration (the edits that must be
/// shown together with every use of the variable).
pub fn declaration_rewritten(applied: &Applied) -> bool {
    applied
        .edits
        .iter()
        .flatten()
        .any(|edit| edit.kind == "declaration")
}

/// Whether the edits leave every line of the function within
/// `answer_bytes`: the whole rewritten text must fit one answer before a
/// declaration may change, so no page can show the declaration without a
/// use of it.
pub fn fits_answer(applied: &Applied, lines: &[SourceLine], answer_bytes: usize) -> bool {
    let mut total = 0usize;
    for (line, edits) in lines.iter().zip(&applied.edits) {
        let mut removed = 0usize;
        let mut added = 0usize;
        for edit in edits {
            removed = removed.saturating_add(edit.end - edit.start);
            added = added.saturating_add(edit.text.len());
        }
        total = total
            .saturating_add(line.text.len() + 1)
            .saturating_sub(removed)
            .saturating_add(added);
    }
    for line in lines.iter().skip(applied.edits.len()) {
        total = total.saturating_add(line.text.len() + 1);
    }
    total <= answer_bytes
}

/// The reply's `types` object with the substitutions of the lines an
/// answer keeps: a substitution on a line cut from the reply is not shown
/// and is not listed.
pub fn summary_kept(applied: &Applied, kept: usize) -> Value {
    let mut summary = applied.summary.clone();
    let mut substitutions = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    let mut count = 0usize;
    for edit in applied.edits.iter().take(kept).flatten() {
        count += 1;
        if substitutions.len() < MAX_LISTED && seen.insert((edit.text.clone(), edit.was.clone())) {
            substitutions.push(json!({
                "shown": edit.text.clone(),
                "was": edit.was.clone(),
                "kind": edit.kind,
            }));
        }
    }
    summary["substitution_count"] = json!(count);
    summary["substitutions"] = json!(substitutions);
    summary
}

/// Integer, pointer or enum: passed in an integer argument register.
fn integer_class(ty: &Ty, abi: &Abi, resolver: &dyn Resolver, depth: usize) -> bool {
    if depth > 16 {
        return false;
    }
    match ty {
        Ty::Base { encoding, size, .. } => *encoding != Encoding::Float && *size <= 8,
        Ty::Pointer { .. } => true,
        Ty::Qualified { ty, .. } => integer_class(ty, abi, resolver, depth + 1),
        Ty::Named {
            kind: DefKind::Enum,
            ..
        } => true,
        Ty::Named {
            kind: DefKind::Typedef,
            name,
        } => resolver
            .lookup(DefKind::Typedef, name)
            .and_then(|def| def.target)
            .is_some_and(|target| integer_class(&target, abi, resolver, depth + 1)),
        _ => false,
    }
}

impl Context<'_> {
    /// A reason the stored text's field accesses through the signature's
    /// parameter registers do not fit the signature's pointee types. None
    /// when every `param->field_<hex>` is a member of exactly that width at
    /// that byte offset in the parameter's type.
    fn signature_body_conflict(
        &mut self,
        params: &[(String, Ty)],
        lines: &[SourceLine],
    ) -> Option<String> {
        let used_types = self.used_types.clone();
        let cut = self.member_lookups_cut;
        let mut conflict = None;
        'lines: for line in lines {
            let mut tokens: Vec<_> = line.tokens.iter().collect();
            tokens.sort_by_key(|token| token.start);
            for (index, token) in tokens.iter().enumerate() {
                if token.kind != TokenKind::Param {
                    continue;
                }
                let start = token.start as usize;
                let end = start + usize::from(token.len);
                let Some(ident) = line.text.get(start..end) else {
                    continue;
                };
                let Some((_, ty)) = params.iter().find(|(register, _)| register == ident) else {
                    continue;
                };
                let Some(arrow) = tokens.get(index + 1) else {
                    continue;
                };
                let arrow_start = arrow.start as usize;
                let arrow_end = arrow_start + usize::from(arrow.len);
                if arrow.kind != TokenKind::Operator
                    || arrow_start != end
                    || line.text.get(end..arrow_end) != Some("->")
                {
                    continue;
                }
                let Some(field) = tokens.get(index + 2) else {
                    conflict = Some(format!(
                        "the text reads a field through {ident}, which the prototype does not prove"
                    ));
                    break 'lines;
                };
                if field.kind != TokenKind::Field || field.start as usize != arrow_end {
                    conflict = Some(format!(
                        "the text reads a field through {ident}, which the prototype does not prove"
                    ));
                    break 'lines;
                }
                let field_start = field.start as usize;
                let field_end = field_start + usize::from(field.len);
                let Some(field_name) = line.text.get(field_start..field_end) else {
                    continue;
                };
                let Some(offset) = field_name
                    .strip_prefix("field_")
                    .and_then(|hex| i64::from_str_radix(hex, 16).ok())
                else {
                    conflict = Some(format!(
                        "the text names the field {field_name} through {ident}, and its layout is not known here"
                    ));
                    break 'lines;
                };
                let Some(Some(size)) = self.struct_fields.get(field_name).copied() else {
                    conflict = Some(format!(
                        "the text reads {field_name} through {ident}, and its width is not known here"
                    ));
                    break 'lines;
                };
                let pointee = match self.strip(ty) {
                    Ty::Pointer { to, .. } => *to,
                    _ => {
                        conflict = Some(format!(
                            "the text reads a field through {ident}, which the prototype does not make a pointer"
                        ));
                        break 'lines;
                    }
                };
                if self.field_member("p", &pointee, offset, size).is_none() {
                    conflict = Some(format!(
                        "the text reads {field_name} at byte 0x{offset:x} through {ident}, which the prototype's type does not have there"
                    ));
                    break 'lines;
                }
            }
        }
        if conflict.is_some() {
            self.used_types = used_types;
            self.member_lookups_cut = cut;
        }
        conflict
    }

    /// The stored signature when the text can show it, or the signature and
    /// the reason its field accesses do not fit it.
    #[allow(clippy::type_complexity)]
    fn load_signature(
        &mut self,
        lines: &[SourceLine],
    ) -> (
        Option<(Option<String>, Signature, String)>,
        Option<WithheldSignature>,
    ) {
        let Some(entry) = self
            .set
            .get(store::SIGNATURE, &annotations::address_key(self.entry))
        else {
            return (None, None);
        };
        let value = store::unpack(&entry.value);
        let Ok(signature) = store::signature_from_json(&value) else {
            return (None, None);
        };
        let source = store::provenance(self.set, &entry.value).to_owned();
        let name = entry.value["name"].as_str().map(str::to_owned);
        // Parameters by argument register.
        let registers = store::argument_registers(&self.abi);
        let positional = self.abi.name.starts_with("win64") && !self.abi.name.contains("arm");
        let mut next = 0;
        let mut entries: Vec<(String, Ty, Option<String>)> = Vec::new();
        for (index, (param, ty)) in signature.params.iter().enumerate() {
            let integer = integer_class(ty, &self.abi, &self.resolvers, 0);
            let slot = if positional { index } else { next };
            if !integer {
                if positional {
                    continue;
                }
                let floating = matches!(
                    ty,
                    Ty::Base {
                        encoding: Encoding::Float,
                        ..
                    }
                );
                if floating {
                    continue;
                }
                // A struct passed by value: later positions are unknown.
                break;
            }
            next += 1;
            let Some(register) = registers.get(slot) else {
                break;
            };
            entries.push((
                (*register).to_owned(),
                ty.clone(),
                (!param.is_empty()).then(|| param.clone()),
            ));
        }
        let params: Vec<(String, Ty)> = entries
            .iter()
            .map(|(register, ty, _)| (register.clone(), ty.clone()))
            .collect();
        let conflict = self.signature_body_conflict(&params, lines);
        // Frame slots a debug file names.
        for slot in value["slots"].as_array().map(Vec::as_slice).unwrap_or(&[]) {
            let (Some(offset), Some(name), Ok(ty)) = (
                slot["offset"].as_i64(),
                slot["name"].as_str(),
                store::ty_from_json(&slot["type"]),
            ) else {
                continue;
            };
            self.slots.insert(
                offset,
                Var {
                    name: Some(name.to_owned()),
                    ty,
                    source: source.clone(),
                    key: offset.to_string(),
                    applied: false,
                },
            );
        }
        if let Some(reason) = conflict {
            return (None, Some((name, signature, source, reason)));
        }
        for (register, ty, param) in entries {
            self.vars.insert(
                register.clone(),
                Var {
                    name: param,
                    ty,
                    source: source.clone(),
                    key: register,
                    applied: false,
                },
            );
        }
        (Some((name, signature, source)), None)
    }

    fn load_variables(&mut self) {
        let prefix = format!("0x{:x}/", self.entry);
        for (key, entry) in self.set.prefixed(store::VARIABLE, &prefix) {
            if let Some(pin) = entry.value["pin"].as_str()
                && pin != self.artifact
            {
                continue;
            }
            let Ok(ty) = store::ty_from_json(&entry.value["type"]) else {
                continue;
            };
            let variable = &key[prefix.len()..];
            let var = Var {
                // Printed as code in place of an identifier: see crate::ident.
                name: entry.value["name"]
                    .as_str()
                    .map(|name| crate::ident::display(name).into_owned()),
                ty,
                source: store::provenance(self.set, &entry.value).to_owned(),
                key: variable.to_owned(),
                applied: true,
            };
            if let Some(offset) = store::stack_slot(variable, self.stack_pointer) {
                self.slots.insert(offset, var);
            } else {
                self.vars.insert(variable.to_owned(), var);
            }
        }
    }

    /// The name shown for an identifier: an annotated variable name, else
    /// a typed variable's name, else the identifier.
    fn display(&self, ident: &str) -> String {
        if self.variable_names
            && let Some(name) = self
                .set
                .get(
                    annotations::VARIABLE_NAME,
                    &annotations::variable_key(self.entry, ident),
                )
                .filter(|entry| {
                    entry.value["pin"]
                        .as_str()
                        .is_none_or(|pin| pin == self.artifact)
                })
                .and_then(|entry| entry.value["name"].as_str())
        {
            return crate::ident::display(name).into_owned();
        }
        self.vars
            .get(ident)
            .and_then(|var| var.name.clone())
            .unwrap_or_else(|| ident.to_owned())
    }

    /// Note that an applied variable's type produced an edit, so the caller
    /// can tell whether storing it changed anything.
    fn note_used(&mut self, ident: &str) {
        if let Some(var) = self.vars.get(ident)
            && var.applied
        {
            self.used_variables.insert(var.key.clone());
        }
    }

    fn note_used_var(&mut self, var: &Var) {
        if var.applied {
            self.used_variables.insert(var.key.clone());
        }
    }

    fn function_name(&self, address: u64) -> Option<String> {
        if address == self.entry && self.signature_withheld {
            // The stored signature is not shown: its name must not rename
            // the header either.
            return None;
        }
        if self.set.function_name(address).is_some() {
            return None;
        }
        // Names of saved signatures by entry, kept with the set.
        let names = self.set.memo("types.signature_names", || {
            self.set
                .kind(store::SIGNATURE)
                .filter_map(|(key, entry)| {
                    let address = annotations::parse_address_key(key)?;
                    (annotations::address_key(address) == key)
                        .then(|| Some((address, entry.value["name"].as_str()?.to_owned())))
                        .flatten()
                })
                .collect::<HashMap<u64, String>>()
        });
        // Replaces a call-site token: one identifier, never other code.
        names
            .get(&address)
            .map(|name| crate::ident::display(name).into_owned())
    }

    fn note_type(&mut self, ty: &Ty) {
        let mut ty = ty;
        for _ in 0..8 {
            match ty {
                Ty::Pointer { to, .. } => ty = to,
                Ty::Qualified { ty: inner, .. } => ty = inner,
                Ty::Array { of, .. } => ty = of,
                _ => break,
            }
        }
        if let Ty::Named { kind, name } = ty
            && self.used_types.len() < MAX_LISTED
        {
            let source = self
                .resolvers
                .source(*kind, name)
                .unwrap_or_else(|| "undefined".to_owned());
            self.used_types
                .insert(format!("{} {name}", kind.keyword()), source);
        }
    }

    /// The prototype in place of the header line. When its parameter count
    /// agrees with the code's, the whole prototype is shown. When it does
    /// not, the parameters both have (the code names its parameters by
    /// argument register, in order) are shown with the declared types and
    /// names, a parameter only the code has keeps its inferred type, and
    /// a parameter only the prototype has is left out; the reply says the
    /// header shows the prototype in part. A function the binary names
    /// (`sub_<entry>` is the name of one it does not) keeps its header
    /// when the counts differ, as before.
    fn header(
        &mut self,
        line: &SourceLine,
        name: Option<&str>,
        sig: &Signature,
    ) -> Option<LineEdit> {
        let function = line.tokens.iter().find(|token| {
            token.kind == TokenKind::Function
                && token.entity
                    == Some(EntityRef::Address {
                        address: self.entry,
                    })
        })?;
        let mut params: Vec<_> = line
            .tokens
            .iter()
            .filter(|token| token.kind == TokenKind::Param)
            .collect();
        params.sort_by_key(|token| token.start);
        let end = line.text.rfind(") {").map(|at| at + 1)?;
        if line.text.trim_start().starts_with("//") || (function.start as usize) > end {
            return None;
        }
        let registers = store::argument_registers(&self.abi);
        let covered = params.len().min(sig.params.len());
        let counts_agree = params.len() == sig.params.len();
        if !counts_agree {
            // The k-th parameter the code shows is the k-th argument
            // register, and the k-th parameter of the prototype is passed
            // there only when every one before it is an integer one.
            let in_order = params.iter().enumerate().all(|(index, token)| {
                registers.get(index).is_some_and(|register| {
                    token_text(&line.text, token) == Some(*register) && (token.start as usize) < end
                })
            });
            let integers = sig.params[..covered]
                .iter()
                .all(|(_, ty)| integer_class(ty, &self.abi, &self.resolvers, 0));
            let returns_function = sig.ret.as_ref().is_some_and(|ret| {
                matches!(self.strip(ret), Ty::Pointer { ref to, .. } if matches!(self.strip(to), Ty::Function(_)))
            });
            // A function the binary names keeps its header: its symbol
            // (a mangled C++ name states every parameter) is evidence of
            // the count that a prototype of another count contradicts.
            let unnamed = token_text(&line.text, function)
                .is_some_and(|text| text == format!("sub_{:x}", self.entry));
            if !in_order || !integers || sig.variadic || returns_function || !unnamed {
                return None;
            }
        }
        let original = line
            .text
            .get(function.start as usize..function.start as usize + usize::from(function.len))?;
        let shown = self
            .set
            .function_name(self.entry)
            .or(name)
            .map(|name| crate::ident::display(name).into_owned())
            .unwrap_or_else(|| original.to_owned());
        // Parameter names as the body shows them.
        let mut shown_sig = sig.clone();
        if !counts_agree {
            shown_sig.params.truncate(covered);
        }
        for (index, (param, _)) in shown_sig.params.iter_mut().enumerate() {
            if let Some(register) = registers.get(index)
                && self
                    .vars
                    .get(*register)
                    .is_some_and(|var| var.name.as_deref() == Some(param.as_str()))
            {
                *param = self.display(register);
            }
        }
        for (_, ty) in &shown_sig.params {
            self.note_type(ty);
        }
        // Every name in the prototype is printed as code.
        let shown_sig = safe_signature(&shown_sig);
        let mut text = c::render_signature(&shown, &shown_sig);
        if !counts_agree {
            // The parameters only the code has, as it prints them.
            let mut extra = Vec::new();
            for token in &params[covered..] {
                let start = token.start as usize;
                let token_end = start + usize::from(token.len);
                let register = token_text(&line.text, token)?;
                let before = line.text.get(..start)?;
                let cut = before.rfind(['(', ','])? + 1;
                let ty = line.text.get(cut..start)?.trim();
                if ty.is_empty() || token_end > end {
                    return None;
                }
                let separator = if ty.ends_with('*') { "" } else { " " };
                extra.push(format!("{ty}{separator}{}", self.display(register)));
            }
            let open = text.rfind('(')?;
            if !text.ends_with(')') {
                return None;
            }
            let mut list: Vec<String> = Vec::new();
            if covered > 0 {
                list.push(text[open + 1..text.len() - 1].to_owned());
            }
            list.extend(extra);
            text = format!("{}({})", &text[..open], list.join(", "));
            let missing: Vec<String> = sig.params[covered..]
                .iter()
                .enumerate()
                .map(|(index, (param, _))| {
                    if param.is_empty() {
                        format!("#{}", covered + index + 1)
                    } else {
                        crate::ident::display(param).into_owned()
                    }
                })
                .collect();
            let mut reason = format!(
                "the applied prototype has {} parameter{}, the code uses {}",
                sig.params.len(),
                if sig.params.len() == 1 { "" } else { "s" },
                params.len()
            );
            if params.len() > covered {
                reason.push_str(&format!(
                    "; the header shows the declared types of the first {covered} and the inferred types of the rest"
                ));
            } else {
                reason.push_str(&format!(
                    "; the header shows the {covered} the code uses, and {} {} not shown",
                    missing.join(", "),
                    if missing.len() == 1 { "is" } else { "are" }
                ));
            }
            self.header_partial = Some(reason);
        }
        self.header_registers = registers
            .iter()
            .take(if counts_agree {
                registers.len()
            } else {
                covered
            })
            .filter(|register| self.vars.get(**register).is_some_and(|var| !var.applied))
            .map(|register| (*register).to_owned())
            .collect();
        let start = line.text.len() - line.text.trim_start().len();
        Some(LineEdit {
            start,
            end,
            text,
            kind: "signature",
            was: line.text[start..end].to_owned(),
        })
    }

    /// The edits of one line, after the [`Context::plan_struct_pointers`]
    /// edits planned for it: a token inside a planned edit is left to it.
    fn line(&mut self, line: &SourceLine, edits: &mut Vec<LineEdit>, planned: &[LineEdit]) {
        let text = line.text.as_str();
        let mut tokens: Vec<_> = line.tokens.iter().collect();
        tokens.sort_by_key(|token| token.start);
        let mut covered = 0usize;
        for (index, token) in tokens.iter().enumerate() {
            let start = token.start as usize;
            if start < covered {
                continue;
            }
            let end = start + usize::from(token.len);
            if let Some(edit) = planned
                .iter()
                .find(|edit| start < edit.end && end > edit.start)
            {
                covered = edit.end;
                continue;
            }
            let Some(original) = text.get(start..start + usize::from(token.len)) else {
                continue;
            };
            // A constant byte step of a typed pointer, printed in elements
            // because C scales it.
            if matches!(token.kind, TokenKind::Param | TokenKind::Local) {
                match self.pointer_step(text, &tokens, index) {
                    Some(StepAction::Edit(edit, true)) => {
                        covered = edit.end;
                        edits.push(edit);
                        continue;
                    }
                    Some(StepAction::Edit(edit, false)) => {
                        edits.push(edit);
                    }
                    Some(StepAction::Unresolved(reason)) => {
                        self.note_step_unresolved(original, reason);
                    }
                    None => {
                        if let Some(reason) = self.pointer_rhs_step(text, &tokens, index) {
                            self.note_step_unresolved(original, reason);
                        }
                    }
                }
            }
            // A field of an inferred structure through a typed pointer.
            if matches!(token.kind, TokenKind::Param | TokenKind::Local)
                && let Some(edit) = self.inferred_field(text, &tokens, index, false)
            {
                covered = edit.end;
                edits.push(edit);
                continue;
            }
            // A frame slot or a global the inferred-types layer names.
            if matches!(token.kind, TokenKind::Local | TokenKind::Global)
                && let Some(edit) = self.named_place(original, start, token.kind, token.entity)
            {
                covered = edit.end;
                edits.push(edit);
                continue;
            }
            // The address of a frame slot a debug file names.
            if original == self.stack_pointer
                && let Some(edit) = self.slot_address(text, start)
            {
                covered = edit.end;
                edits.push(edit);
                continue;
            }
            // The address of a frame slot a debug file names.
            if original == self.stack_pointer
                && let Some(edit) = self.slot_address(text, start)
            {
                covered = edit.end;
                edits.push(edit);
                continue;
            }
            if token.kind == TokenKind::Operator && original.starts_with("*(") {
                // Nothing typed: no access can be rewritten.
                if self.vars.is_empty() && self.slots.is_empty() && self.globals.is_empty() {
                    continue;
                }
                // A dereference around a planned edit (a step of a planned
                // pointer kept through a cast) is left to the plan.
                if let Some((end, node)) = Parser::new(text, start).deref(0)
                    && !planned
                        .iter()
                        .any(|edit| start < edit.end && end > edit.start)
                    && let Some(value) = self.eval(&node, 0)
                    && value.rewritten
                {
                    edits.push(LineEdit {
                        start,
                        end,
                        text: value.text,
                        kind: value.kind,
                        was: text[start..end].to_owned(),
                    });
                    covered = end;
                }
                continue;
            }
            match (token.kind, token.entity) {
                // Only a typed variable gets a name here.
                (TokenKind::Param | TokenKind::Local, _) if self.vars.contains_key(original) => {
                    let shown = self.display(original);
                    if shown != original
                        && self
                            .vars
                            .get(original)
                            .is_some_and(|var| var.name.is_some())
                        && self
                            .set
                            .get(
                                annotations::VARIABLE_NAME,
                                &annotations::variable_key(self.entry, original),
                            )
                            .is_none()
                    {
                        self.note_used(original);
                        edits.push(LineEdit {
                            start,
                            end: start + original.len(),
                            text: shown,
                            kind: "parameter",
                            was: original.to_owned(),
                        });
                    }
                }
                (TokenKind::Function | TokenKind::Import, Some(EntityRef::Address { address })) => {
                    if let Some(name) = self.function_name(address)
                        && name != original
                    {
                        edits.push(LineEdit {
                            start,
                            end: start + original.len(),
                            text: name,
                            kind: "function_name",
                            was: original.to_owned(),
                        });
                    }
                }
                _ => {}
            }
        }
    }
}

impl Context<'_> {
    /// `local_<hex>`, `&local_<hex>` or `g_<hex>`: a frame slot or a global
    /// the inferred-types layer names in place of `*(T*)(rsp - 0xN)` or
    /// `*(T*)0xADDR`, rewritten on the same rule as that access when its
    /// declaration on the page gives its width: the local or parameter
    /// placed at the slot with that size, the global (or its member)
    /// at the address with that size.
    fn named_place(
        &mut self,
        original: &str,
        start: usize,
        kind: TokenKind,
        entity: Option<EntityRef>,
    ) -> Option<LineEdit> {
        let (taken, name) = match original.strip_prefix('&') {
            Some(name) => (true, name),
            None => (false, original),
        };
        let size = *self.named_widths.get(name)?;
        let mut typed = None;
        let (text, kind) = match kind {
            TokenKind::Local => {
                let hex = name.strip_prefix("local_")?;
                let hex = hex.split_once('_').map_or(hex, |(hex, _)| hex);
                let offset = i64::from_str_radix(hex, 16).ok()?.checked_neg()?;
                let var = self.slots.get(&offset)?.clone();
                if self.size_of(&var.ty) != Some(size) {
                    return None;
                }
                self.note_type(&var.ty);
                typed = Some(var.clone());
                (var.name?, "local")
            }
            TokenKind::Global if !taken => {
                if self.globals.is_empty() {
                    return None;
                }
                let address = match entity {
                    Some(EntityRef::Address { address }) => address,
                    _ => u64::from_str_radix(name.strip_prefix("g_")?, 16).ok()?,
                };
                (self.global(address, size)?.0, "global")
            }
            _ => return None,
        };
        let text = if taken { format!("&{text}") } else { text };
        if text == original {
            return None;
        }
        if let Some(var) = typed {
            self.note_used_var(&var);
        }
        Some(LineEdit {
            start,
            end: start + original.len(),
            text,
            kind,
            was: original.to_owned(),
        })
    }

    /// `p->field_N` from `tokens[index]` on, where `p` has a known pointer
    /// type and `field_N` is a field of the struct-types layer whose width
    /// the definitions give: the known member at `N` of that size.
    fn inferred_field(
        &mut self,
        text: &str,
        tokens: &[&crate::decompile::tokens::Token],
        index: usize,
        planning: bool,
    ) -> Option<LineEdit> {
        let base = tokens[index];
        let start = base.start as usize;
        let arrow_at = start + usize::from(base.len);
        let ident = text.get(start..arrow_at)?;
        if self.struct_fields.is_empty()
            || (!planning && self.vars.get(ident)?.applied && !self.declared_vars.contains(ident))
        {
            return None;
        }
        let (arrow, field) = (tokens.get(index + 1)?, tokens.get(index + 2)?);
        let field_at = arrow_at + 2;
        if arrow.kind != TokenKind::Operator
            || arrow.start as usize != arrow_at
            || text.get(arrow_at..field_at)? != "->"
            || field.kind != TokenKind::Field
            || field.start as usize != field_at
        {
            return None;
        }
        let end = field_at + usize::from(field.len);
        let name = text.get(field_at..end)?;
        let offset = i64::from_str_radix(name.strip_prefix("field_")?, 16).ok()?;
        let size = (*self.struct_fields.get(name)?)?;
        let ty = self.vars.get(ident)?.ty.clone();
        let pointee = match self.strip(&ty) {
            Ty::Pointer { to, .. } => *to,
            _ => return None,
        };
        let shown = self.display(ident);
        let base_text = if shown.contains(' ') {
            format!("({shown})")
        } else {
            shown
        };
        let element = self.size_of(&pointee)?;
        if u64::try_from(offset).ok()?.checked_add(size)? > element {
            return None;
        }
        let def = self.aggregate(&pointee)?;
        let (member, _) = self.member_in(&base_text, &pointee, &def, element, offset, size)?;
        if !planning {
            self.note_used(ident);
        }
        Some(LineEdit {
            start,
            end,
            text: member,
            kind: "field",
            was: text[start..end].to_owned(),
        })
    }
}

/// A parsed memory access.
#[derive(Debug)]
enum Node {
    Ident(String),
    Number(u64),
    Offset(Box<Node>, i64),
    Deref { size: u64, operand: Box<Node> },
}

struct Parser<'a> {
    text: &'a [u8],
    at: usize,
}

fn cast_size(name: &str) -> Option<u64> {
    Some(match name {
        "int8_t" | "uint8_t" | "char" | "bool" => 1,
        "int16_t" | "uint16_t" => 2,
        "int32_t" | "uint32_t" | "float" => 4,
        "int64_t" | "uint64_t" | "double" => 8,
        "int128_t" | "uint128_t" => 16,
        _ => return None,
    })
}

impl<'a> Parser<'a> {
    fn new(text: &'a str, at: usize) -> Self {
        Self {
            text: text.as_bytes(),
            at,
        }
    }

    fn eat(&mut self, literal: &str) -> bool {
        if self.text[self.at.min(self.text.len())..].starts_with(literal.as_bytes()) {
            self.at += literal.len();
            true
        } else {
            false
        }
    }

    fn spaces(&mut self) {
        while self.text.get(self.at) == Some(&b' ') {
            self.at += 1;
        }
    }

    fn word(&mut self) -> Option<&'a str> {
        let start = self.at;
        while self
            .text
            .get(self.at)
            .is_some_and(|byte| byte.is_ascii_alphanumeric() || *byte == b'_')
        {
            self.at += 1;
        }
        (self.at > start)
            .then(|| std::str::from_utf8(&self.text[start..self.at]).ok())
            .flatten()
    }

    /// `*(T*)operand`; returns the end offset and the node.
    fn deref(&mut self, depth: usize) -> Option<(usize, Node)> {
        if depth > MAX_EXPR_DEPTH || !self.eat("*(") {
            return None;
        }
        let size = cast_size(self.word()?)?;
        if !self.eat("*)") {
            return None;
        }
        let operand = self.operand(depth + 1)?;
        Some((
            self.at,
            Node::Deref {
                size,
                operand: Box::new(operand),
            },
        ))
    }

    fn atom(&mut self, depth: usize) -> Option<Node> {
        match self.text.get(self.at)? {
            b'*' => self.deref(depth).map(|(_, node)| node),
            // A constant address the constant-literal pass printed as the
            // named data it points at, with the address in a comment after
            // it (`&g_counter /* 0x4010 */`): the address, as printed
            // before that pass.
            b'&' => {
                self.at += 1;
                self.word()?;
                self.spaces();
                if !self.eat("/* 0x") {
                    return None;
                }
                let value = u64::from_str_radix(self.word()?, 16).ok()?;
                self.spaces();
                self.eat("*/").then_some(Node::Number(value))
            }
            b'0' if self.text.get(self.at + 1) == Some(&b'x') => {
                self.at += 2;
                let digits = self.word()?;
                u64::from_str_radix(digits, 16).ok().map(Node::Number)
            }
            byte if byte.is_ascii_alphabetic() || *byte == b'_' => {
                let word = self.word()?;
                // A call or an index is not a plain operand.
                if matches!(self.text.get(self.at), Some(b'(' | b'[')) {
                    return None;
                }
                Some(Node::Ident(word.to_owned()))
            }
            byte if byte.is_ascii_digit() => {
                let digits = self.word()?;
                digits.parse().ok().map(Node::Number)
            }
            _ => None,
        }
    }

    fn operand(&mut self, depth: usize) -> Option<Node> {
        if !self.eat("(") {
            return self.atom(depth);
        }
        let base = self.atom(depth)?;
        self.spaces();
        let node = if self.eat(")") {
            return Some(base);
        } else if self.eat("+") || self.text.get(self.at) == Some(&b'-') {
            let negative = self.eat("-");
            self.spaces();
            let Node::Number(value) = self.atom(depth)? else {
                return None;
            };
            let value = i64::try_from(value).ok()?;
            Node::Offset(Box::new(base), if negative { -value } else { value })
        } else {
            return None;
        };
        self.spaces();
        self.eat(")").then_some(node)
    }
}

/// The value of a node: its text, its type when known, and whether this
/// layer changed it.
struct Shown {
    text: String,
    ty: Option<Ty>,
    rewritten: bool,
    kind: &'static str,
    /// The node is an address (a number), not a value.
    address: Option<u64>,
}

/// A base-type name as code: `unsigned long long` is words of letters,
/// digits and _, one space; anything else is escaped by [`crate::ident`].
fn safe_base_name(name: &str) -> String {
    let words = !name.is_empty()
        && !name.starts_with(' ')
        && !name.ends_with(' ')
        && !name.contains("  ")
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b' ');
    if words {
        name.to_owned()
    } else {
        crate::ident::display(name).into_owned()
    }
}

/// A type with every name a debug file or a caller chose printable as code
/// (see [`crate::ident`]).
fn safe_ty(ty: &Ty) -> Ty {
    match ty {
        Ty::Base {
            name,
            size,
            encoding,
        } => Ty::Base {
            name: safe_base_name(name),
            size: *size,
            encoding: *encoding,
        },
        Ty::Named { kind, name } => Ty::Named {
            kind: *kind,
            name: crate::ident::display(name).into_owned(),
        },
        Ty::Pointer {
            to,
            size,
            reference,
        } => Ty::Pointer {
            to: Box::new(safe_ty(to)),
            size: *size,
            reference: *reference,
        },
        Ty::Array { of, count } => Ty::Array {
            of: Box::new(safe_ty(of)),
            count: *count,
        },
        Ty::Function(sig) => Ty::Function(Box::new(safe_signature(sig))),
        Ty::Qualified {
            ty,
            is_const,
            is_volatile,
        } => Ty::Qualified {
            ty: Box::new(safe_ty(ty)),
            is_const: *is_const,
            is_volatile: *is_volatile,
        },
        Ty::Unknown { reason, size } => Ty::Unknown {
            reason: crate::ident::display_text(reason).into_owned(),
            size: *size,
        },
        Ty::Void => Ty::Void,
    }
}

/// A signature with every name a debug file or a caller chose (parameter,
/// type and base-type names, calling convention) made printable as code
/// (see [`crate::ident`]).
pub(crate) fn safe_signature(sig: &Signature) -> Signature {
    let mut safe = sig.clone();
    safe.ret = sig.ret.as_ref().map(safe_ty);
    for (name, ty) in &mut safe.params {
        if !name.is_empty() {
            *name = crate::ident::display(name).into_owned();
        }
        *ty = safe_ty(ty);
    }
    safe.calling_convention = sig
        .calling_convention
        .as_deref()
        .map(|convention| crate::ident::display(convention).into_owned());
    safe
}

fn path_text(base: &str, path: &[PathStep], arrow: bool) -> String {
    let mut out = base.to_owned();
    let mut first = true;
    for step in path {
        match step {
            PathStep::Field(name) => {
                out.push_str(if first && arrow { "->" } else { "." });
                // A member name of a type definition: one identifier.
                out.push_str(&crate::ident::display(name));
            }
            PathStep::Index(index) => {
                if first && arrow {
                    out = format!("{out}[0]");
                }
                out.push_str(&format!("[{index}]"));
            }
        }
        first = false;
    }
    out
}

impl Context<'_> {
    /// Follow typedefs and qualifiers to the type itself.
    fn strip(&self, ty: &Ty) -> Ty {
        let mut ty = ty.clone();
        for _ in 0..32 {
            ty = match ty {
                Ty::Qualified { ty, .. } => *ty,
                Ty::Named {
                    kind: DefKind::Typedef,
                    ref name,
                } => match self
                    .resolvers
                    .lookup(DefKind::Typedef, name)
                    .and_then(|def| def.target)
                {
                    Some(target) => target,
                    None => return ty,
                },
                other => return other,
            };
        }
        ty
    }

    fn aggregate(&self, ty: &Ty) -> Option<TypeDef> {
        match self.strip(ty) {
            Ty::Named {
                kind: kind @ (DefKind::Struct | DefKind::Union),
                name,
            } => self.resolvers.lookup(kind, &name),
            _ => None,
        }
    }

    /// The pointee of a pointer to a structure or union, after typedefs and
    /// qualifiers; None for anything else.
    fn aggregate_pointer(&self, ty: &Ty) -> Option<Ty> {
        let stripped = self.strip(ty);
        let Ty::Pointer { to, .. } = stripped else {
            return None;
        };
        self.aggregate(&to)?;
        Some(*to)
    }

    /// `base` points to the aggregate `pointee`: the member at `offset`
    /// reached by an access of `size` bytes, as `p->field` or
    /// `p[k].field`. None when no field of exactly `size` bytes starts
    /// there.
    fn field_member(
        &mut self,
        base: &str,
        pointee: &Ty,
        offset: i64,
        size: u64,
    ) -> Option<(String, Ty)> {
        u64::try_from(offset).ok()?;
        let element = self.size_of(pointee).filter(|size| *size > 0)?;
        let def = self.aggregate(pointee)?;
        self.member_in(base, pointee, &def, element, offset, size)
    }

    /// [`Context::field_member`] with the aggregate and its size already
    /// resolved (a plan resolves them once for every use).
    fn member_in(
        &mut self,
        base: &str,
        pointee: &Ty,
        def: &TypeDef,
        element: u64,
        offset: i64,
        size: u64,
    ) -> Option<(String, Ty)> {
        let offset = u64::try_from(offset).ok()?;
        let index = offset / element;
        let within = offset % element;
        let (path, ty) = self.member_lookup(def, within, size)?;
        if path.is_empty() {
            return None;
        }
        self.note_type(pointee);
        let base = if index > 0 {
            format!("{base}[{index}]")
        } else {
            base.to_owned()
        };
        Some((path_text(&base, &path, index == 0), ty))
    }

    /// The address of the member that starts at `offset`, as `&p->field`:
    /// the member of exactly `size` bytes there (the width the stored
    /// pointer's elements have), else the outermost named member that
    /// starts there. None when no member starts at `offset`.
    fn member_address(
        &mut self,
        base: &str,
        pointee: &Ty,
        def: &TypeDef,
        element: u64,
        offset: i64,
        size: u64,
    ) -> Option<String> {
        if let Some((member, _)) = self.member_in(base, pointee, def, element, offset, size) {
            return Some(format!("&{member}"));
        }
        let offset = u64::try_from(offset).ok()?;
        let index = offset / element;
        let within = offset % element;
        let field = def.fields.iter().find(|field| {
            field.bits.is_none() && !field.name.is_empty() && field.offset == within
        })?;
        let path = [PathStep::Field(field.name.clone())];
        self.note_type(pointee);
        let base = if index > 0 {
            format!("{base}[{index}]")
        } else {
            base.to_owned()
        };
        Some(format!("&{}", path_text(&base, &path, index == 0)))
    }

    /// The edits a pointer variable's applied or declared type allows once
    /// it points to a structure: the declaration, the first pointer cast
    /// after its declarator, and every use whose meaning depends on its
    /// elements. A subscript, dereference or cast-dereference whose byte
    /// offset is a member of exactly the access width becomes the member;
    /// an address step to where a member starts becomes `&p->member`; any
    /// other such use is printed through a cast to the pointer type the
    /// stored text declared, so C reads the bytes it read before, and is
    /// listed in the reply's `fields_unresolved`.
    ///
    /// The candidates are the applied variables and, when the prototype
    /// replaces the header, the parameters whose type it shows. A variable
    /// that has a use no cast can keep (an increment, a compound
    /// assignment, its address) is left as it is. Every line is scanned
    /// once for the uses of all candidates.
    fn plan_struct_pointers(
        &mut self,
        lines: &[SourceLine],
        prototype_rewrites_header: bool,
        header_shown: bool,
    ) -> Vec<Vec<LineEdit>> {
        let mut planned: Vec<Vec<LineEdit>> = vec![Vec::new(); lines.len()];
        let mut candidates: Vec<(String, bool)> = self
            .vars
            .iter()
            .filter_map(|(ident, var)| {
                if var.applied {
                    Some((ident.clone(), false))
                } else if header_shown
                    && self.header_registers.contains(ident)
                    && self.printed_pointers.contains_key(ident)
                {
                    Some((ident.clone(), true))
                } else {
                    None
                }
            })
            .collect();
        if candidates.is_empty() {
            return planned;
        }
        candidates.sort();
        let sorted: Vec<Vec<&crate::decompile::tokens::Token>> = lines
            .iter()
            .map(|line| {
                let mut tokens: Vec<_> = line.tokens.iter().collect();
                tokens.sort_by_key(|token| token.start);
                tokens
            })
            .collect();
        let mut uses: HashMap<String, Vec<(usize, usize)>> = candidates
            .iter()
            .map(|(ident, _)| (ident.clone(), Vec::new()))
            .collect();
        for (line_index, tokens) in sorted.iter().enumerate() {
            for (index, token) in tokens.iter().enumerate() {
                if !matches!(token.kind, TokenKind::Param | TokenKind::Local) {
                    continue;
                }
                if let Some(ident) = token_text(&lines[line_index].text, token)
                    && let Some(list) = uses.get_mut(ident)
                {
                    list.push((line_index, index));
                }
            }
        }
        for (ident, parameter) in candidates {
            let occurrences = uses.remove(&ident).unwrap_or_default();
            match self.plan_one(
                &ident,
                parameter,
                lines,
                &sorted,
                &occurrences,
                prototype_rewrites_header,
            ) {
                Ok(None) => {}
                Ok(Some((edits, kept))) => {
                    self.note_used(&ident);
                    if !parameter {
                        self.declared_vars.insert(ident.clone());
                    }
                    for (line_index, edit) in edits {
                        planned[line_index].push(edit);
                    }
                    for row in kept {
                        self.fields_kept_count += 1;
                        if self.fields_kept.len() < MAX_LISTED {
                            self.fields_kept.push(row);
                        }
                    }
                }
                Err(reason) if parameter => {
                    // The header shows the declared type, and a use of the
                    // parameter that steps by the stored elements stays as
                    // printed: the answer must say so.
                    self.note_step_unresolved(&ident, reason);
                }
                Err(reason) => {
                    self.variables_unresolved.insert(ident, reason);
                }
            }
        }
        planned
    }

    /// The edits one candidate allows (see
    /// [`Context::plan_struct_pointers`]) with a row for each use kept
    /// through a cast, None when its declared type needs none, or why it
    /// allows none. `occurrences` are its tokens as (line, index into that
    /// line's sorted tokens).
    #[allow(clippy::type_complexity)]
    fn plan_one(
        &mut self,
        ident: &str,
        parameter: bool,
        lines: &[SourceLine],
        sorted: &[Vec<&crate::decompile::tokens::Token>],
        occurrences: &[(usize, usize)],
        prototype_rewrites_header: bool,
    ) -> Result<Option<(Vec<(usize, LineEdit)>, Vec<Value>)>, &'static str> {
        let var = self
            .vars
            .get(ident)
            .cloned()
            .ok_or("the saved variable is not a parameter or local of this text")?;
        let pointee = self.aggregate_pointer(&var.ty);
        if pointee.is_none() && !parameter {
            return Err("the applied type is not a pointer to a declared struct or union");
        }
        if lines.iter().all(|line| line.tokens.is_empty()) {
            return Err("the stored pseudocode has no tokens, so its declaration cannot be read");
        }
        let element = self.printed_pointers.get(ident).copied();
        let unknown_element =
            "the stored text does not declare it as a pointer whose element type is known";
        if element.is_none() && (parameter || self.struct_fields.is_empty()) {
            return Err(unknown_element);
        }
        if parameter && pointee.is_none() && self.pointer_element_size(&var.ty) == element {
            return Ok(None);
        }
        let rendered = c::render(&safe_ty(&var.ty), "");
        if !parameter && (rendered.is_empty() || rendered.chars().any(crate::ident::hides_text)) {
            return Err("the applied type cannot be written as a C declaration");
        }
        // A pointer spelling ends in `*` and sits next to the name; a
        // typedef to one needs the space between it and the name.
        let declaration_text = if rendered.ends_with('*') {
            rendered.clone()
        } else {
            format!("{rendered} ")
        };
        let mut proved_field = false;
        // The structure, resolved once for every use.
        let layout = match &pointee {
            Some(pointee) => {
                let size = self.size_of(pointee).filter(|size| *size > 0);
                match (self.aggregate(pointee), size) {
                    (Some(def), Some(size)) => Some((pointee.clone(), def, size)),
                    _ => None,
                }
            }
            None => None,
        };
        let shown = self.display(ident);
        // A rejected plan must not leave the types it looked at in the
        // reply's `types_used`, nor count its unresolved lookups.
        let used_types = self.used_types.clone();
        let member_lookups_cut = self.member_lookups_cut;
        let outcome = (|| -> Result<(Vec<(usize, LineEdit)>, Vec<Value>), &'static str> {
            let mut edits: Vec<(usize, LineEdit)> = Vec::new();
            let mut declarations: Vec<(usize, Option<LineEdit>, String)> = Vec::new();
            // Uses kept through a cast: line, token range, whether a postfix
            // operator follows, the use's text and why.
            let mut kept: Vec<(usize, usize, usize, bool, String, String)> = Vec::new();
            let field = |this: &mut Self, offset: Option<i64>, size: u64| -> Option<String> {
                let (pointee, def, element) = layout.as_ref()?;
                this.member_in(&shown, pointee, def, *element, offset?, size)
                    .map(|(member, _)| member)
            };
            for &(line_index, index) in occurrences {
                let line = &lines[line_index];
                let text = line.text.as_str();
                let tokens = &sorted[line_index];
                let token = tokens[index];
                let start = token.start as usize;
                let end = start + usize::from(token.len);
                // A declarator, with or without a type token.
                if let Some((type_start, type_end, declaration)) =
                    self.declaration_at(line, tokens, index, element)
                {
                    let header = line.tokens.iter().any(|token| {
                        token.kind == TokenKind::Function
                            && token.entity
                                == Some(EntityRef::Address {
                                    address: self.entry,
                                })
                    });
                    if parameter {
                        // The prototype that replaces the header declares
                        // it; a second declaration would keep the stored
                        // type where it is.
                        if !header {
                            return Err(
                                "it is declared again in the body, where the prototype's type does not hold",
                            );
                        }
                        declarations.push((line_index, None, declaration));
                        continue;
                    }
                    // A prototype replaces the header line, including a
                    // declaration edit planned on it: leave the variable
                    // alone rather than change its uses and not its
                    // declaration.
                    if header && prototype_rewrites_header {
                        return Err(
                            "a prototype replaces the header line, so its declaration cannot change",
                        );
                    }
                    declarations.push((
                        line_index,
                        Some(LineEdit {
                            start: type_start,
                            end: type_end,
                            text: declaration_text.clone(),
                            kind: "declaration",
                            was: declaration.clone(),
                        }),
                        declaration,
                    ));
                    continue;
                }
                // `p[k]` with a constant k in elements of the stored type.
                // An inferred struct has field widths, but no proven array stride.
                // Commit its new declaration only if each access has a matching member.
                let Some(element) = element else {
                    if let Some(edit) = self.inferred_field(text, tokens, index, true) {
                        proved_field = true;
                        edits.push((line_index, edit));
                        continue;
                    }
                    return Err(unknown_element);
                };
                let element_i64 =
                    i64::try_from(element).map_err(|_| "its element size is not usable")?;
                if let Some((close, elements)) = subscript(text, tokens, index) {
                    let offset = elements.checked_mul(element_i64);
                    match field(self, offset, element) {
                        Some(member) => edits.push((
                            line_index,
                            LineEdit {
                                start,
                                end: close,
                                text: member,
                                kind: "field",
                                was: text[start..close].to_owned(),
                            },
                        )),
                        None => kept.push((
                            line_index,
                            start,
                            end,
                            true,
                            text[start..close].to_owned(),
                            no_member_reason(layout.is_some(), offset, element),
                        )),
                    }
                    continue;
                }
                // `*p`: the value at offset 0.
                if let Some(previous) = previous_nonempty(tokens, index)
                    && previous.kind == TokenKind::Operator
                    && text.get(previous.start as usize..start) == Some("*")
                {
                    match field(self, Some(0), element) {
                        Some(member) => edits.push((
                            line_index,
                            LineEdit {
                                start: previous.start as usize,
                                end,
                                text: member,
                                kind: "field",
                                was: text[previous.start as usize..end].to_owned(),
                            },
                        )),
                        None => kept.push((
                            line_index,
                            start,
                            end,
                            false,
                            text[previous.start as usize..end].to_owned(),
                            no_member_reason(layout.is_some(), Some(0), element),
                        )),
                    }
                    continue;
                }
                // `p + k` (with the bytes in a comment): an address k
                // elements on, read through a cast-dereference or used as a
                // value.
                if let Some((elements, stop)) = self.element_step(text, tokens, index) {
                    let offset = elements.checked_mul(element_i64);
                    if let Some((deref_start, deref_end, width)) =
                        cast_dereference_around(text, tokens, index, stop)
                    {
                        match field(self, offset, width) {
                            Some(member) => edits.push((
                                line_index,
                                LineEdit {
                                    start: deref_start,
                                    end: deref_end,
                                    text: member,
                                    kind: "field",
                                    was: text[deref_start..deref_end].to_owned(),
                                },
                            )),
                            None => kept.push((
                                line_index,
                                start,
                                end,
                                false,
                                text[deref_start..deref_end].to_owned(),
                                no_member_reason(layout.is_some(), offset, width),
                            )),
                        }
                        continue;
                    }
                    let address = if address_value_context(text, start, stop, ident) {
                        match (&layout, offset) {
                            (Some((pointee, def, size)), Some(offset)) => {
                                self.member_address(&shown, pointee, def, *size, offset, element)
                            }
                            _ => None,
                        }
                    } else {
                        None
                    };
                    match address {
                        Some(member) => edits.push((
                            line_index,
                            LineEdit {
                                start,
                                end: stop,
                                text: member,
                                kind: "field_address",
                                was: text[start..stop].to_owned(),
                            },
                        )),
                        None => {
                            let reason = if address_value_context(text, start, stop, ident) {
                                no_member_reason(layout.is_some(), offset, 0)
                            } else {
                                "the address it steps to takes part in more arithmetic, a comparison or its own assignment, so it keeps the stored pointer type".to_owned()
                            };
                            kept.push((
                                line_index,
                                start,
                                end,
                                false,
                                text[start..stop].to_owned(),
                                reason,
                            ));
                        }
                    }
                    continue;
                }
                // A use that does not depend on the element size.
                if safe_value_use(text, start, end) {
                    continue;
                }
                if changes_pointer(text, start, end) {
                    return Err(
                        "a use of it steps it by elements in place or takes its address, which no cast can keep",
                    );
                }
                // The use as listed: with the subscript that follows it.
                let bracket = end + (text[end..].len() - text[end..].trim_start().len());
                let use_end = if text.as_bytes().get(bracket) == Some(&b'[') {
                    skip_balanced(text.as_bytes(), bracket, b'[', b']').unwrap_or(end)
                } else {
                    end
                };
                kept.push((
                    line_index,
                    start,
                    end,
                    postfix_follows(text, end),
                    text[start..use_end].to_owned(),
                    "a use of it depends on its element type (a dynamic index or other arithmetic)"
                        .to_owned(),
                ));
            }
            if element.is_none() && !proved_field {
                return Err(unknown_element);
            }
            if occurrences.is_empty() {
                return Err(if lines.iter().all(|line| line.tokens.is_empty()) {
                    "the stored pseudocode has no tokens, so its declaration cannot be read"
                } else {
                    "the stored pseudocode has no token for it"
                });
            }
            if declarations.is_empty() {
                return Err(
                    "no declaration of it with a known element type was found in the stored text",
                );
            }
            // Every declaration spells the same old type.
            let old = normalized_type(declarations[0].2.trim());
            if declarations
                .iter()
                .any(|(_, _, declaration)| normalized_type(declaration.trim()) != old)
            {
                return Err("its declarations spell different pointer types");
            }
            let old_spelling = declarations[0].2.trim().to_owned();
            if old_spelling.chars().any(crate::ident::hides_text) {
                return Err("the stored pointer type cannot be written as a cast");
            }
            for (line_index, declaration, _) in declarations {
                let Some(declaration) = declaration else {
                    continue;
                };
                let line = &lines[line_index];
                let ident_end = declaration.end + ident.len();
                edits.push((line_index, declaration));
                // Only an initializer cast that is the outermost value it
                // starts with may change with the declaration. One inside
                // arithmetic is left as it is: its operand's type decides
                // the arithmetic.
                let cast = line
                    .tokens
                    .iter()
                    .filter(|token| token.kind == TokenKind::Type)
                    .filter(|token| token.start as usize >= ident_end)
                    .filter_map(|token| {
                        let text = token_text(&line.text, token)?;
                        let inner = text.strip_prefix('(').and_then(|c| c.strip_suffix(')'))?;
                        inner.contains('*').then_some((token, inner))
                    })
                    .min_by_key(|(token, _)| token.start);
                if let Some((token, inner)) = cast
                    && cast_is_outermost(&line.text, ident_end, token)
                    && normalized_type(inner) == old
                {
                    edits.push((
                        line_index,
                        LineEdit {
                            start: token.start as usize,
                            end: token.start as usize + usize::from(token.len),
                            text: format!("({rendered})"),
                            kind: "declaration_cast",
                            was: token_text(&line.text, token).unwrap_or_default().to_owned(),
                        },
                    ));
                }
            }
            // Under the new declaration a raw step of it would count in
            // the structure's size: each kept use reads through the stored
            // pointer type instead.
            let mut rows = Vec::with_capacity(kept.len());
            for (line_index, start, end, postfix, was, reason) in kept {
                let text = if postfix {
                    format!("(({old_spelling}){shown})")
                } else {
                    format!("({old_spelling}){shown}")
                };
                rows.push(json!({
                    "variable": ident,
                    "was": was,
                    "shown": text,
                    "reason": reason,
                }));
                edits.push((
                    line_index,
                    LineEdit {
                        start,
                        end,
                        text,
                        kind: "stored_pointer_cast",
                        was: lines[line_index].text[start..end].to_owned(),
                    },
                ));
            }
            Ok((edits, rows))
        })();
        if outcome.is_err() {
            self.used_types = used_types;
            self.member_lookups_cut = member_lookups_cut;
        }
        outcome.map(Some)
    }

    /// `p + k` or `p - k` from `tokens[index]` on, with a constant `k` in
    /// the stored pointer's elements and, optionally, the bytes it makes in
    /// a comment after it (`p + 0xa62b /* 0x53158 bytes */`): the signed
    /// element count and the end of the step. None unless the step is the
    /// whole operand (nothing that continues the arithmetic follows).
    fn element_step(
        &self,
        text: &str,
        tokens: &[&crate::decompile::tokens::Token],
        index: usize,
    ) -> Option<(i64, usize)> {
        let base = tokens[index];
        let end = base.start as usize + usize::from(base.len);
        let op_index = next_nonempty_index(tokens, index)?;
        let op = tokens[op_index];
        let op_start = op.start as usize;
        let op_end = op_start + usize::from(op.len);
        if op.kind != TokenKind::Operator || !text.get(end..op_start)?.trim().is_empty() {
            return None;
        }
        let negative = match text.get(op_start..op_end)? {
            "+" => false,
            "-" => true,
            _ => return None,
        };
        if !step_context_allows(text, tokens, index) {
            return None;
        }
        let operand = next_nonempty_index(tokens, op_index)?;
        if !text
            .get(op_end..tokens[operand].start as usize)?
            .trim()
            .is_empty()
        {
            return None;
        }
        let (value, mut stop) = self.step_operand(text, tokens, operand).ok()?;
        let rest = text.get(stop..)?;
        let trimmed = rest.trim_start();
        if trimmed.starts_with("/*") {
            let close = trimmed.find("*/")?;
            stop += rest.len() - trimmed.len() + close + 2;
        }
        if !ends_step_operand(text.get(stop..)?) {
            return None;
        }
        let elements = if negative {
            value.checked_neg()?
        } else {
            value
        };
        Some((elements, stop))
    }

    /// The declaration type range and text at `tokens[index]`, when that
    /// token declares `ident` as a pointer: the adjacent type token, or,
    /// where the emitter left no type token (its top declaration block and
    /// the function's header), the type text before the name.
    fn declaration_at(
        &self,
        line: &SourceLine,
        tokens: &[&crate::decompile::tokens::Token],
        index: usize,
        element: Option<u64>,
    ) -> Option<(usize, usize, String)> {
        let token = tokens[index];
        let start = token.start as usize;
        if let Some(previous) = previous_nonempty(tokens, index)
            && previous.kind == TokenKind::Type
        {
            let previous_start = previous.start as usize;
            let previous_end = previous_start + usize::from(previous.len);
            if previous_end == start
                && let Some(text) = line.text.get(previous_start..start)
                && text.ends_with('*')
                && !text.starts_with('(')
                && (element.is_some() || text.starts_with("struct s_"))
            {
                return Some((previous_start, start, text.to_owned()));
            }
        }
        let end = start + usize::from(token.len);
        if token.kind == TokenKind::Param
            && let Some((type_start, ty)) = header_parameter_type(line, start, end)
        {
            return (element_size(pointee_type(ty), &self.abi, &self.resolvers) == Some(element?))
                .then(|| (type_start, start, ty.to_owned()));
        }
        let raw = line.text.get(..start)?;
        let prefix = raw.trim();
        let after = line.text.get(end..)?.trim_start();
        if !prefix.ends_with('*')
            || prefix.starts_with('(')
            || !after
                .chars()
                .next()
                .is_some_and(|c| matches!(c, '=' | ';' | ','))
        {
            return None;
        }
        let head = pointee_type(prefix);
        if (element.is_none() && !head.starts_with("struct s_"))
            || element_size(head, &self.abi, &self.resolvers) != element
        {
            return None;
        }
        let type_start = raw.len() - raw.trim_start().len();
        Some((type_start, start, raw.get(type_start..)?.to_owned()))
    }

    /// Note the applied variables and slots that produced no edit and why.
    fn note_unresolved(&mut self, lines: &[SourceLine]) {
        let no_tokens = lines.iter().all(|line| line.tokens.is_empty());
        let has_token = |ident: &str| {
            lines.iter().any(|line| {
                line.tokens.iter().any(|token| {
                    matches!(token.kind, TokenKind::Param | TokenKind::Local)
                        && token_text(&line.text, token) == Some(ident)
                })
            })
        };
        for (ident, var) in &self.vars {
            if !var.applied
                || self.used_variables.contains(ident)
                || self.variables_unresolved.contains_key(ident)
            {
                continue;
            }
            let reason = if no_tokens {
                "the stored pseudocode has no tokens, so its declaration cannot be read"
            } else if !has_token(ident) {
                "the stored pseudocode has no token for it"
            } else {
                "no declaration of it with a known element type was found in the stored text"
            };
            self.variables_unresolved.insert(ident.clone(), reason);
        }
        for var in self.slots.values() {
            if !var.applied
                || self.used_variables.contains(&var.key)
                || self.variables_unresolved.contains_key(&var.key)
            {
                continue;
            }
            self.variables_unresolved.insert(
                var.key.clone(),
                "the stored pseudocode has no access through the stack slot",
            );
        }
    }

    /// Whether the type is a pointer or array, following typedefs.
    fn pointer_like(&self, ty: &Ty) -> bool {
        matches!(self.strip(ty), Ty::Pointer { .. } | Ty::Array { .. })
    }

    /// The bytes one element of a pointer (or array) type takes, from the
    /// declared layout.
    fn pointer_element_size(&self, ty: &Ty) -> Option<u64> {
        match self.strip(ty) {
            Ty::Pointer { to, .. } => self.size_of(&to).filter(|size| *size > 0),
            Ty::Array { of, .. } => self.size_of(&of).filter(|size| *size > 0),
            _ => None,
        }
    }

    fn note_step_unresolved(&mut self, ident: &str, reason: &'static str) {
        self.steps_unresolved
            .entry(ident.to_owned())
            .or_insert(reason);
    }

    /// A typed pointer used as the right operand of `+`/`-`: C scales the
    /// other operand by the element size, but the stored text added bytes.
    fn pointer_rhs_step(
        &self,
        text: &str,
        tokens: &[&crate::decompile::tokens::Token],
        index: usize,
    ) -> Option<&'static str> {
        let base = tokens[index];
        let start = base.start as usize;
        let end = start + usize::from(base.len);
        let ident = text.get(start..end)?;
        let var = self.vars.get(ident)?;
        if !self.pointer_like(&var.ty)
            || !matches!(
                self.stored_decls.get(ident).copied(),
                Some(StoredDecl::Base)
            )
        {
            return None;
        }
        let previous = previous_nonempty(tokens, index)?;
        if previous.kind == TokenKind::Operator
            && matches!(token_text(text, previous), Some("+" | "-"))
        {
            return Some("a step of it is added to another value, so it was left as printed");
        }
        None
    }

    /// A constant byte step of a typed pointer, `p ± constant`, printed in
    /// the pointer's elements (`p + 1` for four bytes of a `uint32_t *`), or
    /// through `(char*)` when the step is no whole element. None when this
    /// is not a step of the typed pointer itself.
    fn pointer_step(
        &mut self,
        text: &str,
        tokens: &[&crate::decompile::tokens::Token],
        index: usize,
    ) -> Option<StepAction> {
        let base = tokens[index];
        let start = base.start as usize;
        let end = start + usize::from(base.len);
        let ident = text.get(start..end)?;
        let var = self.vars.get(ident)?;
        let ty = var.ty.clone();
        if !self.pointer_like(&ty) {
            return None;
        }
        // The step may change only where the text shows the declaration
        // with the applied pointer type: an integer declaration plus
        // element-scaled steps would mean other bytes in C. Applied
        // variables get a rewritten declaration (the planner records it);
        // a signature's parameters get the rewritten prototype.
        let declared = self.declared_vars.contains(ident)
            || (!var.applied && self.signature_shown && self.header_registers.contains(ident));
        if !declared {
            return self.detect_step(text, tokens, index).then_some(
                StepAction::Unresolved(
                    "its declaration does not show the applied pointer type on this page, so a step of it was left as printed",
                ),
            );
        }
        // The stored text already scales a pointer it declares as one.
        match self.stored_decls.get(ident).copied() {
            Some(StoredDecl::Pointer { element }) => {
                // A stored step is scaled for the stored pointee; the
                // applied type must not change it under the same step. A
                // use that is no step is left to the other paths.
                if self.detect_step(text, tokens, index)
                    && let (Some(stored), Some(applied)) = (element, self.pointer_element_size(&ty))
                    && stored != applied
                {
                    return Some(StepAction::Unresolved(
                        "its element size changed with the applied type, so a step printed for the stored type was left as printed",
                    ));
                }
                return None;
            }
            Some(StoredDecl::Base) => {}
            Some(StoredDecl::Unknown) | None => {
                return self.detect_step(text, tokens, index).then_some(
                    StepAction::Unresolved(
                        "its declaration is not on this page or is inconsistent, so a step of it was left as printed",
                    ),
                );
            }
        }
        let op_index = next_nonempty_index(tokens, index)?;
        let op = tokens[op_index];
        let op_start = op.start as usize;
        let op_end = op_start + usize::from(op.len);
        if op.kind != TokenKind::Operator {
            return None;
        }
        let sign = match text.get(op_start..op_end)? {
            "+" => 1i128,
            "-" => -1i128,
            _ => return None,
        };
        if !text.get(end..op_start)?.chars().all(char::is_whitespace) {
            return None;
        }
        // Only arithmetic on the pointer value itself: not on a dereference,
        // a cast to an integer or the result of another operation.
        if !step_context_allows(text, tokens, index) {
            return None;
        }
        let lit_index = next_nonempty_index(tokens, op_index)?;
        let literal = tokens[lit_index];
        let lit_start = literal.start as usize;
        if !text
            .get(op_end..lit_start)?
            .chars()
            .all(char::is_whitespace)
        {
            return None;
        }
        let (constant, lit_end) = match self.step_operand(text, tokens, lit_index) {
            Ok(found) => found,
            Err(reason) => {
                return self
                    .dynamic_step(text, tokens, start, sign, lit_index, ident)
                    .or(Some(StepAction::Unresolved(reason)));
            }
        };
        // The constant must be the whole step. `p + 4 + i` scaled to
        // `p + 1 + i` would make C scale `i` too, and `p + 8 * i` is a step
        // of `8 * i`, not of 8.
        if !ends_step_operand(text.get(lit_end..)?) {
            return Some(StepAction::Unresolved(
                "a step of it continues past its constant, so it was left as printed",
            ));
        }
        let Some(element) = self.pointer_element_size(&ty) else {
            return Some(StepAction::Unresolved(
                "a step of it is through a pointer with no known element size, so it was left as printed",
            ));
        };
        let delta = sign * i128::from(constant);
        if delta == 0 {
            return None;
        }
        let element = i128::from(element);
        if delta % element == 0 {
            let count = delta / element;
            let (mark, magnitude) = if count < 0 {
                ('-', count.unsigned_abs())
            } else {
                ('+', count as u128)
            };
            let number = if magnitude < 10 {
                magnitude.to_string()
            } else {
                format!("0x{magnitude:x}")
            };
            let replacement = format!("{mark} {number}");
            if replacement == text[op_start..lit_end] {
                return None;
            }
            self.steps_scaled += 1;
            self.note_used(ident);
            self.variables_unresolved.remove(ident);
            return Some(StepAction::Edit(
                LineEdit {
                    start: op_start,
                    end: lit_end,
                    text: replacement,
                    kind: "step",
                    was: text[op_start..lit_end].to_owned(),
                },
                false,
            ));
        }
        let (mark, magnitude) = if delta < 0 {
            ('-', delta.unsigned_abs())
        } else {
            ('+', delta as u128)
        };
        let number = if magnitude < 10 {
            magnitude.to_string()
        } else {
            format!("0x{magnitude:x}")
        };
        let shown = self.display(ident);
        self.steps_scaled += 1;
        self.note_used(ident);
        self.variables_unresolved.remove(ident);
        Some(StepAction::Edit(
            LineEdit {
                start,
                end: lit_end,
                text: format!("(char*){shown} {mark} {number}"),
                kind: "step",
                was: text[start..lit_end].to_owned(),
            },
            true,
        ))
    }

    /// A non-constant byte step of a typed pointer: C scales `base + n`, so
    /// the step is printed through `(char*)`, and a pointer-typed step is
    /// printed as an address. Only a step of one further token is
    /// rewritten; a larger expression stays as printed and is reported.
    fn dynamic_step(
        &mut self,
        text: &str,
        tokens: &[&crate::decompile::tokens::Token],
        start: usize,
        sign: i128,
        operand_index: usize,
        ident: &str,
    ) -> Option<StepAction> {
        let operand = tokens[operand_index];
        let operand_start = operand.start as usize;
        let operand_end = operand_start + usize::from(operand.len);
        if !matches!(
            operand.kind,
            TokenKind::Param | TokenKind::Local | TokenKind::Global
        ) {
            return None;
        }
        // The operand must be the whole step: nothing that continues an
        // expression may follow it.
        if let Some(next) = next_nonempty_index(tokens, operand_index) {
            let following = tokens[next];
            if !matches!(token_text(text, following), Some(";" | ")" | "," | "]")) {
                return None;
            }
        }
        let rhs = text.get(operand_start..operand_end)?;
        let shown_rhs = self.display(rhs);
        let rhs = if self
            .vars
            .get(rhs)
            .is_some_and(|var| self.pointer_like(&var.ty))
        {
            format!("(uintptr_t){shown_rhs}")
        } else {
            shown_rhs
        };
        let mark = if sign < 0 { '-' } else { '+' };
        let replacement = format!("(char*){} {mark} {rhs}", self.display(ident));
        let was = text.get(start..operand_end)?.to_owned();
        if replacement == was {
            return None;
        }
        self.steps_scaled += 1;
        self.note_used(ident);
        self.variables_unresolved.remove(ident);
        Some(StepAction::Edit(
            LineEdit {
                start,
                end: operand_end,
                text: replacement,
                kind: "step",
                was,
            },
            true,
        ))
    }

    /// Whether the tokens after a typed pointer name are `±` and a constant:
    /// a step this layer must rewrite or report, rather than an unrelated
    /// expression.
    fn detect_step(
        &self,
        text: &str,
        tokens: &[&crate::decompile::tokens::Token],
        index: usize,
    ) -> bool {
        let base = tokens[index];
        let end = base.start as usize + usize::from(base.len);
        let Some(op_index) = next_nonempty_index(tokens, index) else {
            return false;
        };
        let op = tokens[op_index];
        let op_start = op.start as usize;
        let op_end = op_start + usize::from(op.len);
        if op.kind != TokenKind::Operator
            || !matches!(text.get(op_start..op_end), Some("+" | "-"))
            || !text
                .get(end..op_start)
                .is_some_and(|gap| gap.trim().is_empty())
            || !step_context_allows(text, tokens, index)
        {
            return false;
        }
        next_nonempty_index(tokens, op_index).is_some()
    }

    /// The constant operand at `index`: a literal, or a `-` operator before
    /// one. The end offset of the operand is returned with its value.
    fn step_operand(
        &self,
        text: &str,
        tokens: &[&crate::decompile::tokens::Token],
        index: usize,
    ) -> Result<(i64, usize), &'static str> {
        let token = tokens[index];
        let start = token.start as usize;
        let end = start + usize::from(token.len);
        let Some(text_at) = text.get(start..end) else {
            return Err("a step of it is not a constant byte offset, so it was left as printed");
        };
        if token.kind == TokenKind::Literal {
            return step_constant(text_at)
                .map(|value| (value, end))
                .ok_or("a step of it is not a constant byte offset, so it was left as printed");
        }
        if token.kind == TokenKind::Operator && text_at == "-" {
            let Some(inner_index) = next_nonempty_index(tokens, index) else {
                return Err(
                    "a step of it is not a constant byte offset, so it was left as printed",
                );
            };
            let inner = tokens[inner_index];
            let inner_start = inner.start as usize;
            let inner_end = inner_start + usize::from(inner.len);
            if inner.kind != TokenKind::Literal
                || !text
                    .get(end..inner_start)
                    .is_some_and(|gap| gap.trim().is_empty())
            {
                return Err(
                    "a step of it is not a constant byte offset, so it was left as printed",
                );
            }
            let value = text
                .get(inner_start..inner_end)
                .and_then(step_constant)
                .ok_or("a step of it is not a constant byte offset, so it was left as printed")?;
            let negated = -i128::from(value);
            let negated = i64::try_from(negated).map_err(
                |_| "a step of it is not a constant byte offset, so it was left as printed",
            )?;
            return Ok((negated, inner_end));
        }
        Err("a step of it is not a constant byte offset, so it was left as printed")
    }

    fn size_of(&self, ty: &Ty) -> Option<u64> {
        layout::size_align(ty, &self.abi, &self.resolvers).map(|(size, _)| size)
    }

    /// `base` points to `pointee`: the member at `offset` of `size` bytes.
    fn member(&mut self, base: &str, pointee: &Ty, offset: i64, size: u64) -> Option<(String, Ty)> {
        let offset = u64::try_from(offset).ok()?;
        let element = self.size_of(pointee).filter(|size| *size > 0)?;
        let index = offset / element;
        let within = offset % element;
        self.note_type(pointee);
        let base = if index > 0 {
            format!("{base}[{index}]")
        } else {
            base.to_owned()
        };
        if let Some(def) = self.aggregate(pointee) {
            let (path, ty) = self.member_lookup(&def, within, size)?;
            if path.is_empty() {
                return (within == 0 && element == size).then(|| {
                    (
                        if index > 0 { base } else { format!("*{base}") },
                        pointee.clone(),
                    )
                });
            }
            return Some((path_text(&base, &path, index == 0), ty));
        }
        (within == 0 && element == size).then(|| {
            (
                if index > 0 { base } else { format!("*{base}") },
                pointee.clone(),
            )
        })
    }

    fn global(&mut self, address: u64, size: u64) -> Option<(String, Ty)> {
        let (&start, global) = self.globals.range(..=address).next_back()?;
        let offset = address - start;
        if offset >= global.size {
            return None;
        }
        let global = global.clone();
        let name = self
            .set
            .global_name(start)
            .map(str::to_owned)
            .or(global.name.clone())
            .unwrap_or_else(|| format!("g_{start:x}"));
        self.note_type(&global.ty);
        if offset == 0 && size == global.size {
            self.used_globals.insert(start);
            return Some((name, global.ty));
        }
        // The global as the only, unnamed member of a wrapper, so arrays,
        // structs and their nesting are searched alike (`g[2][4]`, `g.a.b`).
        let mut wrapper = TypeDef::new(DefKind::Struct, "");
        wrapper.size = Some(global.size);
        wrapper.fields.push(super::model::Field {
            name: String::new(),
            ty: global.ty.clone(),
            offset: 0,
            bits: None,
        });
        let (path, ty) = self.member_lookup(&wrapper, offset, size)?;
        if path.is_empty() {
            return None;
        }
        self.used_globals.insert(start);
        Some((path_text(&name, &path, false), ty))
    }

    /// The member of `def` at `offset` with `size` bytes. A lookup given up
    /// because the type's members overlap too much to search
    /// ([`layout::MAX_MEMBER_STEPS`]) leaves the access as printed, like no
    /// member, and is counted so the reply says some accesses were not
    /// resolved rather than that they have no member.
    fn member_lookup(
        &mut self,
        def: &TypeDef,
        offset: u64,
        size: u64,
    ) -> Option<(Vec<layout::PathStep>, Ty)> {
        match layout::member_at_checked(def, offset, size, &self.abi, &self.resolvers) {
            Ok(found) => found,
            Err(layout::MemberLookupCut) => {
                self.member_lookups_cut += 1;
                None
            }
        }
    }

    /// The array slot holding `offset` whole elements of `size` bytes
    /// past its start, and the element's index.
    fn array_slot_element(&self, offset: i64, size: u64) -> Option<(Var, Option<u64>)> {
        let (start, var) = self.slots.range(..offset).next_back()?;
        let Ty::Array {
            count: Some(count), ..
        } = self.strip(&var.ty)
        else {
            return None;
        };
        let element = self.pointer_element_size(&var.ty)?;
        let step = u64::try_from(offset - start).ok()?;
        (element == size && step % element == 0 && step / element < count)
            .then(|| (var.clone(), Some(step / element)))
    }

    /// `rsp - 0xN` used as a value (an argument, an assigned value) where a
    /// debug file names the slot: `name` for an array (it decays to the
    /// address of its first element), `&name[i]` for a whole element of
    /// one, `&name` otherwise. Left alone inside a larger expression,
    /// where C would scale the pointer.
    fn slot_address(&mut self, text: &str, start: usize) -> Option<LineEdit> {
        let before = text.get(..start)?.trim_end();
        let opener = before.chars().next_back()?;
        let ok_before = match opener {
            ',' => true,
            '(' => !before[..before.len() - 1].trim_end().ends_with("*)"),
            '=' => !before[..before.len() - 1].ends_with(['=', '!', '<', '>']),
            _ => false,
        };
        if !ok_before {
            return None;
        }
        let mut parser = Parser::new(text, start + self.stack_pointer.len());
        parser.spaces();
        if !parser.eat("- 0x") {
            return None;
        }
        let offset = i64::from_str_radix(parser.word()?, 16)
            .ok()?
            .checked_neg()?;
        let end = parser.at;
        if !matches!(
            text[end..].trim_start().chars().next(),
            Some(')' | ',' | ';')
        ) {
            return None;
        }
        let (var, shown) = match self.slots.get(&offset) {
            Some(var) if matches!(self.strip(&var.ty), Ty::Array { .. }) => {
                (var.clone(), var.name.clone()?)
            }
            Some(var) => (var.clone(), format!("&{}", var.name.clone()?)),
            None => {
                let (_, below) = self.slots.range(..offset).next_back()?;
                let element = self.pointer_element_size(&below.ty)?;
                let (var, index) = self.array_slot_element(offset, element)?;
                let shown = format!("&{}[{}]", var.name.clone()?, index?);
                (var, shown)
            }
        };
        self.note_type(&var.ty);
        self.note_used_var(&var);
        Some(LineEdit {
            start,
            end,
            text: shown,
            kind: "local",
            was: text[start..end].to_owned(),
        })
    }

    fn eval(&mut self, node: &Node, depth: usize) -> Option<Shown> {
        if depth > MAX_EXPR_DEPTH {
            return None;
        }
        match node {
            Node::Ident(ident) => {
                let ty = self.vars.get(ident).map(|var| var.ty.clone());
                Some(Shown {
                    text: self.display(ident),
                    ty,
                    rewritten: false,
                    kind: "variable",
                    address: None,
                })
            }
            Node::Number(number) => Some(Shown {
                text: format!("0x{number:x}"),
                ty: None,
                rewritten: false,
                kind: "number",
                address: Some(*number),
            }),
            Node::Offset(..) => None,
            Node::Deref { size, operand } => {
                let (base, offset) = match operand.as_ref() {
                    Node::Offset(base, offset) => (base.as_ref(), *offset),
                    other => (other, 0),
                };
                // A stack slot.
                if let Node::Ident(ident) = base
                    && ident == self.stack_pointer
                {
                    let (var, index) = match self.slots.get(&offset) {
                        Some(var) => (var.clone(), None),
                        None => self.array_slot_element(offset, *size)?,
                    };
                    if index.is_none() && self.size_of(&var.ty) != Some(*size) {
                        return None;
                    }
                    self.note_type(&var.ty);
                    let text = match index {
                        Some(index) => format!("{}[{index}]", var.name.clone()?),
                        None => var.name.clone()?,
                    };
                    self.note_used_var(&var);
                    return Some(Shown {
                        text,
                        ty: Some(var.ty),
                        rewritten: true,
                        kind: "local",
                        address: None,
                    });
                }
                // Only a typed variable or a typed global can be rewritten:
                // anything else is left as printed, without building its
                // text.
                match base {
                    Node::Ident(ident) if !self.vars.contains_key(ident) => return None,
                    Node::Number(_) if self.globals.is_empty() => return None,
                    _ => {}
                }
                // The text declares this variable as an integer: a field
                // access through the applied pointer type would use a type
                // its declaration does not give it. A parameter whose type
                // the rewritten header shows has that type's declaration.
                if let Node::Ident(ident) = base
                    && matches!(self.stored_decls.get(ident), Some(StoredDecl::Base))
                    && !(self.signature_shown
                        && self.header_registers.contains(ident)
                        && self.vars.get(ident).is_some_and(|var| !var.applied))
                {
                    return None;
                }
                let inner = self.eval(base, depth + 1)?;
                if let Some(address) = inner.address {
                    let address = address.checked_add_signed(offset)?;
                    let (text, ty) = self.global(address, *size)?;
                    return Some(Shown {
                        text,
                        ty: Some(ty),
                        rewritten: true,
                        kind: "global",
                        address: None,
                    });
                }
                let pointee = match self.strip(inner.ty.as_ref()?) {
                    Ty::Pointer { to, .. } => *to,
                    Ty::Array { of, .. } => *of,
                    _ => return None,
                };
                let base_text = if inner.text.contains(' ') {
                    format!("({})", inner.text)
                } else {
                    inner.text
                };
                let (text, ty) = self.member(&base_text, &pointee, offset, *size)?;
                if let Node::Ident(ident) = base {
                    self.note_used(ident);
                }
                Some(Shown {
                    text,
                    ty: Some(ty),
                    rewritten: true,
                    kind: "field",
                    address: None,
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        annotations::{Entry, Source},
        decompile::{origin::Basis, tokens::Token},
        types::c::ParseOptions,
    };

    fn token(start: u32, len: u16, kind: TokenKind, entity: Option<EntityRef>) -> Token {
        Token {
            start,
            len,
            kind,
            origin: 0,
            basis: Basis::Derived,
            origin_truncated: false,
            entity,
            assumption: None,
        }
    }

    fn entry(value: Value) -> Entry {
        Entry {
            value,
            by: Source::Agent,
            author: None,
            time_ms: 0,
            revision: 1,
        }
    }

    /// Tokens as the native pipeline gives them for a simple line.
    fn line(text: &str) -> SourceLine {
        let mut tokens = Vec::new();
        let bytes = text.as_bytes();
        let mut at = 0;
        while at < bytes.len() {
            if text[at..].starts_with("*(")
                && let Some(end) = text[at..].find("*)")
            {
                tokens.push(token(
                    at as u32,
                    (end + 2) as u16,
                    TokenKind::Operator,
                    None,
                ));
                at += end + 2;
                continue;
            }
            if text[at..].starts_with("->") {
                tokens.push(token(at as u32, 2, TokenKind::Operator, None));
                at += 2;
                continue;
            }
            if bytes[at].is_ascii_alphabetic() {
                let start = at;
                while at < bytes.len() && (bytes[at].is_ascii_alphanumeric() || bytes[at] == b'_') {
                    at += 1;
                }
                let word = &text[start..at];
                let kind = if word.starts_with("sub_") {
                    TokenKind::Function
                } else if text[..start].ends_with("->") {
                    TokenKind::Field
                } else if ["rdi", "rsi", "rdx", "rcx"].contains(&word) {
                    TokenKind::Param
                } else if word == "rsp" {
                    TokenKind::Global
                } else {
                    TokenKind::Local
                };
                let entity = (kind == TokenKind::Function).then(|| EntityRef::Address {
                    address: u64::from_str_radix(&word[4..], 16).unwrap_or(0),
                });
                tokens.push(token(start as u32, (at - start) as u16, kind, entity));
                continue;
            }
            at += 1;
        }
        SourceLine {
            text: text.to_owned(),
            source: None,
            call_sites: Vec::new(),
            stack_accesses: Vec::new(),
            tokens,
        }
    }

    fn set() -> AnnotationSet {
        let abi = Abi::SYSV_X86_64;
        let parsed = c::parse(
            "struct inner { short a; short b[4]; };\
             struct conn { int fd; int state; struct conn *next; struct inner in; \
             unsigned flags : 3; long total; };",
            &abi,
            &c::NoTypes,
            ParseOptions::default(),
        )
        .unwrap();
        let mut set = AnnotationSet::default();
        let local = store::SetResolver::new(&set);
        let _ = &local;
        let values: Vec<(String, Value)> = parsed
            .types
            .iter()
            .map(|def| {
                (
                    def.name.clone(),
                    store::def_to_json(def, store::DECLARED, &abi, &c::NoTypes, None),
                )
            })
            .collect();
        for (name, value) in values {
            set.insert_for_tests(store::STRUCT, &name, entry(value));
        }
        let (name, sig) = c::parse_prototype(
            "long handle(struct conn *c, int n)",
            &abi,
            &crate::types::store::SetResolver::new(&set),
        )
        .unwrap();
        set.insert_for_tests(
            store::SIGNATURE,
            "0x1000",
            entry(store::signature_to_json(Some(&name), &sig, store::DECLARED)),
        );
        set.insert_for_tests(
            store::CONFIG,
            store::CONFIG_KEY,
            entry(store::config_value(&abi, Platform::Posix, "elf", "x86_64")),
        );
        let array = c::parse_type("struct conn [4]", &abi, &store::SetResolver::new(&set)).unwrap();
        set.insert_for_tests(
            store::GLOBAL,
            "0x5000",
            entry(
                json!({"source": "declared", "name": "g_conns", "type": store::ty_to_json(&array)}),
            ),
        );
        set.insert_for_tests(
            store::VARIABLE,
            "0x1000/rsp-0x20",
            entry(json!({"source": "debug_info", "name": "count", "type": store::ty_to_json(&Ty::Base{name: "int".into(), size: 4, encoding: Encoding::Signed})})),
        );
        set
    }

    fn shown(set: &AnnotationSet, text: &str) -> String {
        let lines = [line(text)];
        let applied = apply(
            set,
            &"a".repeat(64),
            0x1000,
            &"b".repeat(64),
            &lines,
            &[],
            true,
        )
        .unwrap();
        let mut out = String::new();
        let mut last = 0;
        for edit in &applied.edits[0] {
            out.push_str(&text[last..edit.start]);
            out.push_str(&edit.text);
            last = edit.end;
        }
        out.push_str(&text[last..]);
        out
    }

    #[test]
    fn exact_members_are_named_and_the_rest_is_left_alone() {
        let set = set();
        assert_eq!(
            shown(&set, "    v1 = *(uint32_t*)(rdi + 0x4);"),
            "    v1 = c->state;"
        );
        assert_eq!(shown(&set, "    v1 = *(uint32_t*)rdi;"), "    v1 = c->fd;");
        assert_eq!(
            shown(
                &set,
                "    v1 = *(uint32_t*)(*(uint64_t*)(rdi + 0x8) + 0x4);"
            ),
            "    v1 = c->next->state;"
        );
        assert_eq!(
            shown(&set, "    v1 = *(uint16_t*)(rdi + 0x14);"),
            "    v1 = c->in.b[1];"
        );
        // Inside a member, a size that differs, a bitfield: unchanged.
        assert_eq!(
            shown(&set, "    v1 = *(uint16_t*)(rdi + 0x5);"),
            "    v1 = *(uint16_t*)(c + 0x5);"
        );
        assert_eq!(
            shown(&set, "    v1 = *(uint64_t*)(rdi + 0x4);"),
            "    v1 = *(uint64_t*)(c + 0x4);"
        );
        assert_eq!(
            shown(&set, "    v1 = *(uint32_t*)(rdi + 0x20);"),
            "    v1 = *(uint32_t*)(c + 0x20);"
        );
        // An untyped register is left alone, a parameter is renamed.
        assert_eq!(
            shown(&set, "    v1 = *(uint32_t*)(rdx + 0x4) + rsi;"),
            "    v1 = *(uint32_t*)(rdx + 0x4) + n;"
        );
        // A typed global array and a stack slot.
        assert_eq!(
            shown(&set, "    *(uint64_t*)0x5058 = 1;"),
            "    g_conns[2].next = 1;"
        );
        assert_eq!(
            shown(&set, "    *(uint32_t*)(rsp - 0x20) = 1;"),
            "    count = 1;"
        );
        assert_eq!(
            shown(&set, "    *(uint64_t*)(rsp - 0x20) = 1;"),
            "    *(uint64_t*)(rsp - 0x20) = 1;"
        );
        // Index expressions are not guessed.
        assert_eq!(
            shown(&set, "    v1 = *(uint32_t*)(rdi + rsi * 8 + 0x4);"),
            "    v1 = *(uint32_t*)(c + n * 8 + 0x4);"
        );
    }

    /// The struct-types layer's fields through a pointer of a known type
    /// are shown as its members when the width agrees, from definitions on
    /// the page or before it.
    #[test]
    fn inferred_fields_through_a_known_pointer_are_its_members() {
        let set = set();
        let definitions: Vec<SourceLine> = [
            "struct s_1000_1 {",
            "    uint32_t field_0;",
            "    uint32_t field_4;",
            "    uint64_t field_8;",
            "    uint64_t field_10;",
            "    uint64_t field_20;",
            "};",
        ]
        .into_iter()
        .map(line)
        .collect();
        let shown_with = |text: &str| {
            let lines = [line(text)];
            let applied = apply(
                &set,
                &"a".repeat(64),
                0x1000,
                &"b".repeat(64),
                &lines,
                &definitions,
                true,
            )
            .unwrap();
            let mut out = String::new();
            let mut last = 0;
            for edit in &applied.edits[0] {
                out.push_str(&text[last..edit.start]);
                out.push_str(&edit.text);
                last = edit.end;
            }
            out.push_str(&text[last..]);
            out
        };
        assert_eq!(shown_with("    v1 = rdi->field_4;"), "    v1 = c->state;");
        assert_eq!(shown_with("    v1 = rdi->field_0;"), "    v1 = c->fd;");
        assert_eq!(shown_with("    rdi->field_8 = 0;"), "    c->next = 0;");
        assert_eq!(shown_with("    v1 = rdi->field_20;"), "    v1 = c->total;");
        // No member of 8 bytes at 0x10 (`in` is 10), or an untyped base:
        // unchanged but for the parameter's name.
        assert_eq!(
            shown_with("    v1 = rdi->field_10;"),
            "    v1 = c->field_10;"
        );
        assert_eq!(
            shown_with("    v1 = rdx->field_4;"),
            "    v1 = rdx->field_4;"
        );
        // Without the definitions the width is not known: unchanged.
        assert_eq!(
            shown(&set, "    v1 = rdi->field_4;"),
            "    v1 = c->field_4;"
        );
    }

    #[test]
    fn the_header_shows_the_prototype() {
        let set = set();
        let header = "uint64_t sub_1000(uint64_t rdi, uint64_t rsi) {";
        assert_eq!(shown(&set, header), "long handle(struct conn *c, int n) {");
        // A count that differs shows the parameters both have, with the
        // prototype's types and names (the reply marks it partial).
        let other = "uint64_t sub_1000(uint64_t rdi) {";
        assert_eq!(shown(&set, other), "long handle(struct conn *c) {");
        // Parameters that are not the argument registers in order keep
        // the header and are renamed by register.
        let other = "uint64_t sub_1000(uint64_t rsi) {";
        assert_eq!(shown(&set, other), "uint64_t handle(uint64_t n) {");
    }

    #[test]
    fn hostile_lines_do_not_panic() {
        let set = set();
        for text in [
            "*(",
            "*(uint32_t*)",
            "*(uint32_t*)(",
            "*(uint32_t*)(rdi +",
            "*(uint32_t*)(rdi + 0x)",
            "*(uint32_t*)(rdi - 0xffffffffffffffff)",
            "*(uint32_t*)0xffffffffffffffff",
            "*(uint32_t*)*(uint32_t*)*(uint32_t*)*(uint32_t*)*(uint32_t*)*(uint32_t*)*(uint32_t*)*(uint32_t*)*(uint32_t*)*(uint32_t*)*(uint32_t*)*(uint32_t*)*(uint32_t*)*(uint32_t*)*(uint32_t*)*(uint32_t*)*(uint32_t*)*(uint32_t*)rdi",
        ] {
            let _ = shown(&set, text);
        }
    }

    /// A line with the byte spans the native pipeline's tokens cover.
    fn tokened(text: &str, spans: &[(usize, usize, TokenKind)]) -> SourceLine {
        SourceLine {
            text: text.to_owned(),
            source: None,
            call_sites: Vec::new(),
            stack_accesses: Vec::new(),
            tokens: spans
                .iter()
                .map(|&(start, len, kind)| token(start as u32, len as u16, kind, None))
                .collect(),
        }
    }

    /// A set that declares `declarations`, configures the ABI and applies
    /// `ty` to the variable `variable` of the function at 0x1000.
    fn pointer_set(declarations: &str, variable: &str, ty: &str) -> AnnotationSet {
        let abi = Abi::SYSV_X86_64;
        let parsed = c::parse(declarations, &abi, &c::NoTypes, ParseOptions::default()).unwrap();
        let mut set = AnnotationSet::default();
        for def in &parsed.types {
            set.insert_for_tests(
                store::def_kind_name(def.kind),
                &def.name,
                entry(store::def_to_json(
                    def,
                    store::DECLARED,
                    &abi,
                    &c::NoTypes,
                    None,
                )),
            );
        }
        set.insert_for_tests(
            store::CONFIG,
            store::CONFIG_KEY,
            entry(store::config_value(&abi, Platform::Posix, "elf", "x86_64")),
        );
        let resolver = store::SetResolver::new(&set);
        let ty = c::parse_type(ty, &abi, &resolver).unwrap();
        set.insert_for_tests(
            store::VARIABLE,
            &format!("0x1000/{variable}"),
            entry(json!({
                "source": "declared",
                "type": store::ty_to_json(&ty),
                "c": c::render(&ty, ""),
                "pin": "b".repeat(64),
            })),
        );
        set
    }

    /// The lines as the answer shows them, and the reply's types object.
    fn shown_lines(set: &AnnotationSet, lines: &[SourceLine], whole: bool) -> (Vec<String>, Value) {
        let applied = applied_lines(set, lines, whole);
        let mut shown = Vec::new();
        for (line, edits) in lines.iter().zip(&applied.edits) {
            let mut text = String::new();
            let mut last = 0;
            for edit in edits {
                text.push_str(&line.text[last..edit.start]);
                text.push_str(&edit.text);
                last = edit.end;
            }
            text.push_str(&line.text[last..]);
            shown.push(text);
        }
        (shown, applied.summary)
    }

    fn applied_lines(set: &AnnotationSet, lines: &[SourceLine], whole: bool) -> Applied {
        let artifact = "b".repeat(64);
        apply(set, &"a".repeat(64), 0x1000, &artifact, lines, &[], whole).unwrap()
    }

    fn declaration_line(
        text: &str,
        ty_len: usize,
        var_start: usize,
        cast_start: usize,
        cast_len: usize,
    ) -> SourceLine {
        tokened(
            text,
            &[
                (4, ty_len, TokenKind::Type),
                (var_start, 2, TokenKind::Local),
                (cast_start, cast_len, TokenKind::Type),
            ],
        )
    }

    /// A variable the text declares `uint32_t *` and applies as a struct
    /// pointer: its constant subscripts are the struct's fields, and the
    /// declaration and the cast of the old type change with it.
    #[test]
    fn an_applied_struct_pointer_renders_subscripts_as_fields() {
        let set = pointer_set(
            "struct account { unsigned char pad[0x38]; unsigned balance; unsigned other; };",
            "v1",
            "struct account *",
        );
        let declaration = declaration_line(
            "    uint32_t *v1 = (uint32_t *)sub_2000(?);",
            10,
            14,
            19,
            12,
        );
        let body = tokened(
            "    return v1[0xe] + v1[0xe];",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 2, TokenKind::Local),
                (14, 3, TokenKind::Literal),
                (17, 1, TokenKind::Operator),
                (19, 1, TokenKind::Operator),
                (21, 2, TokenKind::Local),
                (24, 3, TokenKind::Literal),
                (27, 1, TokenKind::Operator),
            ],
        );
        let (shown, summary) = shown_lines(&set, &[declaration, body], true);
        assert_eq!(
            shown[0],
            "    struct account *v1 = (struct account *)sub_2000(?);"
        );
        assert_eq!(shown[1], "    return v1->balance + v1->balance;");
        assert_eq!(summary["variables_used"], json!(["v1"]));
        assert!(
            summary["substitutions"]
                .as_array()
                .unwrap()
                .iter()
                .any(|row| row["kind"] == "field" && row["shown"] == "v1->balance"),
            "{summary}"
        );
    }

    /// An applied typedef to a struct pointer is printed as the typedef,
    /// with the space its spelling needs before the declarator.
    #[test]
    fn an_applied_typedef_to_a_struct_pointer_keeps_its_spelling() {
        let set = pointer_set(
            "struct account { unsigned char pad[0x38]; unsigned balance; }; typedef struct account *account_p;",
            "v1",
            "account_p",
        );
        let declaration = declaration_line(
            "    uint32_t *v1 = (uint32_t *)sub_2000(?);",
            10,
            14,
            19,
            12,
        );
        let body = tokened(
            "    return v1[0xe];",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 2, TokenKind::Local),
                (14, 3, TokenKind::Literal),
                (17, 1, TokenKind::Operator),
            ],
        );
        let (shown, _) = shown_lines(&set, &[declaration, body], true);
        assert_eq!(shown[0], "    account_p v1 = (account_p)sub_2000(?);");
        assert_eq!(shown[1], "    return v1->balance;");
    }

    /// A use the new type cannot name (a subscript whose byte offset is
    /// padding, no member) no longer keeps the whole variable as printed:
    /// the declaration takes the applied type, and that use reads through
    /// the stored pointer type, so C still counts it in 4-byte elements.
    /// The answer lists it as unresolved.
    #[test]
    fn a_use_the_new_type_cannot_render_reads_through_the_stored_type() {
        let set = pointer_set(
            "struct hole { unsigned a; unsigned long long b; };",
            "v1",
            "struct hole *",
        );
        let declaration = declaration_line(
            "    uint32_t *v1 = (uint32_t *)sub_2000(?);",
            10,
            14,
            19,
            12,
        );
        let body = tokened(
            "    return v1[0x1];",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 2, TokenKind::Local),
                (14, 3, TokenKind::Literal),
                (17, 1, TokenKind::Operator),
            ],
        );
        let (shown, summary) = shown_lines(&set, &[declaration, body], true);
        assert_eq!(
            shown[0],
            "    struct hole *v1 = (struct hole *)sub_2000(?);"
        );
        assert_eq!(shown[1], "    return ((uint32_t *)v1)[0x1];");
        assert_eq!(summary["variables_used"], json!(["v1"]));
        assert_eq!(summary["fields_unresolved"]["status"], "partial");
        assert_eq!(summary["fields_unresolved"]["count"], 1);
        assert_eq!(summary["fields_unresolved"]["uses"][0]["was"], "v1[0x1]");
    }

    /// `*p` of an applied struct pointer is its first field.
    #[test]
    fn an_applied_struct_pointer_renders_a_dereference_as_its_first_field() {
        let set = pointer_set(
            "struct point { unsigned x; unsigned y; };",
            "v2",
            "struct point *",
        );
        let declaration = declaration_line(
            "    uint32_t *v2 = (uint32_t *)sub_2000(?);",
            10,
            14,
            19,
            12,
        );
        let body = tokened(
            "    return *v2;",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 1, TokenKind::Operator),
                (12, 2, TokenKind::Local),
            ],
        );
        let (shown, summary) = shown_lines(&set, &[declaration, body], true);
        assert_eq!(
            shown[0],
            "    struct point *v2 = (struct point *)sub_2000(?);"
        );
        assert_eq!(shown[1], "    return v2->x;");
        assert_eq!(summary["variables_used"], json!(["v2"]));
    }

    /// A page that is not the whole function keeps the declaration and the
    /// subscripts: a later page's uses are not here to be rewritten too.
    #[test]
    fn inferred_pointer_requires_the_member_offset_and_width() {
        let set = pointer_set(
            "struct account { unsigned pad; unsigned balance; };",
            "v1",
            "struct account *",
        );
        for (decl, field, expected) in [
            ("    uint32_t field_4;", "field_4", true),
            ("    uint64_t field_4;", "field_4", false),
            ("    uint32_t field_8;", "field_8", false),
        ] {
            let input = [
                tokened("struct s_1000_1 {", &[]),
                tokened(decl, &[]),
                tokened("};", &[]),
                tokened(
                    "    struct s_1000_1 *v1;",
                    &[(4, 17, TokenKind::Type), (21, 2, TokenKind::Local)],
                ),
                tokened(
                    &format!("    return v1->{field};"),
                    &[
                        (11, 2, TokenKind::Local),
                        (13, 2, TokenKind::Operator),
                        (15, 7, TokenKind::Field),
                    ],
                ),
            ];
            let (shown, info) = shown_lines(&set, &input, true);
            if expected {
                assert_eq!(shown[3], "    struct account *v1;", "{info}");
                assert_eq!(shown[4], "    return v1->balance;");
            } else {
                assert_eq!(shown[3], input[3].text);
                assert_eq!(shown[4], input[4].text);
            }
        }
    }

    #[test]
    fn a_partial_page_leaves_declarations_and_subscripts_alone() {
        let set = pointer_set(
            "struct account { unsigned char pad[0x38]; unsigned balance; unsigned other; };",
            "v1",
            "struct account *",
        );
        let declaration = declaration_line(
            "    uint32_t *v1 = (uint32_t *)sub_2000(?);",
            10,
            14,
            19,
            12,
        );
        let body = tokened(
            "    return v1[0xe];",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 2, TokenKind::Local),
                (14, 3, TokenKind::Literal),
                (17, 1, TokenKind::Operator),
            ],
        );
        let (shown, summary) = shown_lines(&set, &[declaration, body], false);
        assert_eq!(shown[0], "    uint32_t *v1 = (uint32_t *)sub_2000(?);");
        assert_eq!(shown[1], "    return v1[0xe];");
        assert!(summary["variables_used"].is_null(), "{summary}");
    }

    /// A pointer to an integer is no structure: the inferred pointer text
    /// stays as printed.
    #[test]
    fn a_pointer_to_an_integer_leaves_the_inferred_pointer_text_alone() {
        let set = pointer_set(
            "struct account { unsigned char pad[0x38]; unsigned balance; };",
            "v1",
            "unsigned int *",
        );
        let declaration = declaration_line(
            "    uint32_t *v1 = (uint32_t *)sub_2000(?);",
            10,
            14,
            19,
            12,
        );
        let body = tokened(
            "    return v1[0xe];",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 2, TokenKind::Local),
                (14, 3, TokenKind::Literal),
                (17, 1, TokenKind::Operator),
            ],
        );
        let (shown, summary) = shown_lines(&set, &[declaration, body], true);
        assert_eq!(shown[0], "    uint32_t *v1 = (uint32_t *)sub_2000(?);");
        assert_eq!(shown[1], "    return v1[0xe];");
        assert_eq!(summary["substitution_count"], 0);
    }

    /// The dereference form the older emitter prints, through an applied
    /// struct pointer, still becomes the field.
    #[test]
    fn an_applied_struct_pointer_renders_a_cast_dereference_as_a_field() {
        let set = pointer_set(
            "struct account { unsigned char pad[0x38]; unsigned balance; };",
            "v1",
            "struct account *",
        );
        let (shown, summary) =
            shown_lines(&set, &[line("    v1 = *(uint32_t*)(v1 + 0x38);")], true);
        assert_eq!(shown[0], "    v1 = v1->balance;");
        assert_eq!(summary["variables_used"], json!(["v1"]));
    }

    /// The emitter's top declaration block prints the type without a token;
    /// the text before the name still gives the element size and is
    /// rewritten with the applied type.
    #[test]
    fn a_top_declaration_without_a_type_token_is_rewritten() {
        let set = pointer_set(
            "struct account { unsigned char pad[0x38]; unsigned balance; };",
            "v1",
            "struct account *",
        );
        let declaration = tokened("    uint32_t *v1;", &[(14, 2, TokenKind::Local)]);
        let body = tokened(
            "    return v1[0xe];",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 2, TokenKind::Local),
                (14, 3, TokenKind::Literal),
                (17, 1, TokenKind::Operator),
            ],
        );
        let (shown, summary) = shown_lines(&set, &[declaration, body], true);
        assert_eq!(shown[0], "    struct account *v1;");
        assert_eq!(shown[1], "    return v1->balance;");
        assert_eq!(summary["variables_used"], json!(["v1"]));
    }

    /// A cast that is not the initializer's outermost value is left alone:
    /// its operand's type decides the arithmetic, so changing it would move
    /// the address.
    #[test]
    fn a_cast_inside_an_initializer_arithmetic_is_left_alone() {
        let set = pointer_set(
            "struct bytefield { unsigned char pad[0xe]; unsigned char b; };",
            "v1",
            "struct bytefield *",
        );
        let declaration = tokened(
            "    char *v1 = (char*)out + 5;",
            &[
                (4, 6, TokenKind::Type),
                (10, 2, TokenKind::Local),
                (15, 7, TokenKind::Type),
                (22, 3, TokenKind::Local),
            ],
        );
        let body = tokened(
            "    return v1[0xe];",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 2, TokenKind::Local),
                (14, 3, TokenKind::Literal),
                (17, 1, TokenKind::Operator),
            ],
        );
        let (shown, _) = shown_lines(&set, &[declaration, body], true);
        assert_eq!(shown[0], "    struct bytefield *v1 = (char*)out + 5;");
        assert_eq!(shown[1], "    return v1->b;");
    }

    /// The budget rule: the rewritten text must fit one answer, and the
    /// reply's substitutions are only those of the lines it keeps.
    #[test]
    fn an_answer_budget_bounds_the_rewritten_text_and_its_substitutions() {
        let set = pointer_set(
            "struct account { unsigned char pad[0x38]; unsigned balance; };",
            "v1",
            "struct account *",
        );
        let declaration = declaration_line(
            "    uint32_t *v1 = (uint32_t *)sub_2000(?);",
            10,
            14,
            19,
            12,
        );
        let body = tokened(
            "    return v1[0xe];",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 2, TokenKind::Local),
                (14, 3, TokenKind::Literal),
                (17, 1, TokenKind::Operator),
            ],
        );
        let lines = [declaration, body];
        let applied = applied_lines(&set, &lines, true);
        assert!(fits_answer(&applied, &lines, usize::MAX));
        assert!(!fits_answer(&applied, &lines, 10));
        let kept = summary_kept(&applied, 1);
        assert_eq!(kept["substitution_count"], 2);
        assert!(
            !kept["substitutions"]
                .as_array()
                .unwrap()
                .iter()
                .any(|row| row["kind"] == "field"),
            "{kept}"
        );
    }

    /// A typed global that an access names is recorded, so a caller can
    /// tell whether storing it changed the text.
    #[test]
    fn a_typed_global_access_is_recorded_as_used() {
        let abi = Abi::SYSV_X86_64;
        let parsed = c::parse(
            "struct account { unsigned balance; unsigned other; };",
            &abi,
            &c::NoTypes,
            ParseOptions::default(),
        )
        .unwrap();
        let mut set = AnnotationSet::default();
        for def in &parsed.types {
            set.insert_for_tests(
                store::def_kind_name(def.kind),
                &def.name,
                entry(store::def_to_json(
                    def,
                    store::DECLARED,
                    &abi,
                    &c::NoTypes,
                    None,
                )),
            );
        }
        set.insert_for_tests(
            store::CONFIG,
            store::CONFIG_KEY,
            entry(store::config_value(&abi, Platform::Posix, "elf", "x86_64")),
        );
        let resolver = store::SetResolver::new(&set);
        let ty = c::parse_type("struct account", &abi, &resolver).unwrap();
        set.insert_for_tests(
            store::GLOBAL,
            "0x3000",
            entry(json!({
                "source": "declared",
                "name": "g_account",
                "type": store::ty_to_json(&ty),
            })),
        );
        let lines = [line("    return *(uint32_t*)0x3000;")];
        let applied = applied_lines(&set, &lines, true);
        let mut shown = String::new();
        let mut last = 0;
        let text = &lines[0].text;
        for edit in &applied.edits[0] {
            shown.push_str(&text[last..edit.start]);
            shown.push_str(&edit.text);
            last = edit.end;
        }
        shown.push_str(&text[last..]);
        assert_eq!(shown, "    return g_account.balance;");
        assert_eq!(applied.summary["globals_used"], json!(["0x3000"]));
    }

    /// A variable in a pseudocode page without token spans is reported with
    /// that cause, not "no access matched".
    #[test]
    fn a_variable_without_tokens_is_unresolved_with_its_cause() {
        let set = pointer_set(
            "struct account { unsigned char pad[0x38]; unsigned balance; };",
            "v1",
            "struct account *",
        );
        let lines = [SourceLine {
            text: "    return v1[0xe];".to_owned(),
            source: None,
            call_sites: Vec::new(),
            stack_accesses: Vec::new(),
            tokens: Vec::new(),
        }];
        let applied = applied_lines(&set, &lines, true);
        let rows = applied.summary["variables_unresolved"].as_array().unwrap();
        let row = rows.iter().find(|row| row["variable"] == "v1").unwrap();
        assert!(
            row["reason"].as_str().unwrap().contains("no tokens"),
            "{row}"
        );
        assert!(applied.summary["variables_used"].is_null());
    }

    /// The stored header the signature rewrite replaces; its parameters
    /// carry no type tokens, as the emitter prints them.
    fn h3_header() -> SourceLine {
        let mut line = tokened(
            "uint64_t sub_1000(uint64_t rdi, uint64_t rsi) {",
            &[
                (0, 8, TokenKind::Type),
                (9, 8, TokenKind::Function),
                (27, 3, TokenKind::Param),
                (41, 3, TokenKind::Param),
            ],
        );
        line.tokens[1].entity = Some(EntityRef::Address { address: 0x1000 });
        line
    }

    fn signature_set(declarations: &str, prototype: &str) -> AnnotationSet {
        let abi = Abi::SYSV_X86_64;
        let parsed = c::parse(declarations, &abi, &c::NoTypes, ParseOptions::default()).unwrap();
        let mut set = AnnotationSet::default();
        for def in &parsed.types {
            set.insert_for_tests(
                store::def_kind_name(def.kind),
                &def.name,
                entry(store::def_to_json(
                    def,
                    store::DECLARED,
                    &abi,
                    &c::NoTypes,
                    None,
                )),
            );
        }
        set.insert_for_tests(
            store::CONFIG,
            store::CONFIG_KEY,
            entry(store::config_value(&abi, Platform::Posix, "elf", "x86_64")),
        );
        let resolver = store::SetResolver::new(&set);
        let (name, sig) = c::parse_prototype(prototype, &abi, &resolver).unwrap();
        set.insert_for_tests(
            store::SIGNATURE,
            "0x1000",
            entry(store::signature_to_json(Some(&name), &sig, store::DECLARED)),
        );
        set
    }

    /// A typed `uint32_t *out` stepped by four bytes prints `out + 1`,
    /// because C scales the step.
    #[test]
    fn a_typed_pointer_step_is_printed_in_elements() {
        let set = signature_set("", "uint32_t *next(const char *s, uint32_t *out)");
        let body = tokened(
            "    return rsi + 4;",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 3, TokenKind::Param),
                (15, 1, TokenKind::Operator),
                (17, 1, TokenKind::Literal),
            ],
        );
        let (shown, summary) = shown_lines(&set, &[h3_header(), body], true);
        assert_eq!(shown[0], "uint32_t *next(const char *s, uint32_t *out) {");
        assert_eq!(shown[1], "    return out + 1;");
        assert_eq!(summary["pointer_steps"]["scaled"], 1);
        assert!(summary["pointer_steps"]["unresolved"].is_null());
    }

    /// A step that is no whole element is taken through `(char*)`.
    #[test]
    fn a_step_no_element_reaches_is_taken_through_char_pointer() {
        let set = signature_set("", "uint32_t *next(const char *s, uint32_t *out)");
        let body = tokened(
            "    return rsi + 5;",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 3, TokenKind::Param),
                (15, 1, TokenKind::Operator),
                (17, 1, TokenKind::Literal),
            ],
        );
        let (shown, _) = shown_lines(&set, &[h3_header(), body], true);
        assert_eq!(shown[1], "    return (char*)out + 5;");
    }

    /// `Add` of a wrapped negative constant is a negative step, and
    /// `Subtract` of one is a positive step.
    #[test]
    fn wrapped_negative_constants_scale_with_their_sign() {
        let set = signature_set("", "uint32_t *next(const char *s, uint32_t *out)");
        let add = tokened(
            "    return rsi + 0xfffffffffffffffc;",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 3, TokenKind::Param),
                (15, 1, TokenKind::Operator),
                (17, 18, TokenKind::Literal),
            ],
        );
        let (shown, _) = shown_lines(&set, &[h3_header(), add], true);
        assert_eq!(shown[1], "    return out - 1;");

        let subtract = tokened(
            "    return rsi - 0xfffffffffffffffc;",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 3, TokenKind::Param),
                (15, 1, TokenKind::Operator),
                (17, 18, TokenKind::Literal),
            ],
        );
        let (shown, _) = shown_lines(&set, &[h3_header(), subtract], true);
        assert_eq!(shown[1], "    return out + 1;");
    }

    /// A pointer declarator's element is its pointee: `char **v1` points to
    /// a `char *`, so its element size is a pointer's, not a `char`'s.
    #[test]
    fn a_multi_level_pointer_declaration_has_a_pointer_element() {
        let header = tokened(
            "char **v1;",
            &[(0, 7, TokenKind::Type), (7, 2, TokenKind::Local)],
        );
        let widths = pointer_declarations(std::iter::once(&header), &Abi::SYSV_X86_64, &c::NoTypes);
        assert_eq!(widths.get("v1"), Some(&8), "{widths:?}");
    }

    /// A pointer to a struct or union (or a typedef of one) takes its
    /// element size from the declared layout.
    #[test]
    fn a_struct_pointer_step_uses_the_declared_layout() {
        let set = signature_set(
            "struct pair { unsigned a; unsigned b; };",
            "struct pair *next(const char *s, struct pair *out)",
        );
        let body = tokened(
            "    return rsi + 8;",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 3, TokenKind::Param),
                (15, 1, TokenKind::Operator),
                (17, 1, TokenKind::Literal),
            ],
        );
        let (shown, _) = shown_lines(&set, &[h3_header(), body], true);
        assert_eq!(shown[1], "    return out + 1;");

        let set = signature_set(
            "union pair { unsigned a; unsigned long long b; }; typedef union pair pair_t;",
            "pair_t *next(const char *s, pair_t *out)",
        );
        let body = tokened(
            "    return rsi + 8;",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 3, TokenKind::Param),
                (15, 1, TokenKind::Operator),
                (17, 1, TokenKind::Literal),
            ],
        );
        let (shown, _) = shown_lines(&set, &[h3_header(), body], true);
        assert_eq!(shown[1], "    return out + 1;");
    }

    /// A dynamic step cannot be printed in elements: it is printed through
    /// `(char*)`, with a pointer-typed step as an address, so C adds the
    /// bytes the IR adds.
    #[test]
    fn a_dynamic_step_prints_through_a_char_pointer() {
        let set = signature_set("", "uint32_t *next(const char *s, uint32_t *out)");
        let body = tokened(
            "    return rsi + rdi;",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 3, TokenKind::Param),
                (15, 1, TokenKind::Operator),
                (17, 3, TokenKind::Param),
            ],
        );
        let (shown, summary) = shown_lines(&set, &[h3_header(), body], true);
        assert_eq!(shown[1], "    return (char*)out + (uintptr_t)s;");
        assert_eq!(summary["pointer_steps"]["scaled"], 1, "{summary}");
        assert!(
            summary["pointer_steps"]["unresolved"].is_null(),
            "{summary}"
        );
    }

    /// Whether the summary lists a step of `variable` as unresolved.
    fn step_unresolved(summary: &Value, variable: &str) -> bool {
        summary["pointer_steps"]["unresolved"]
            .as_array()
            .is_some_and(|rows| rows.iter().any(|row| row["variable"] == variable))
    }

    /// `p + 4 + i` is not a step of 4 alone: scaling the constant to
    /// `p + 1 + i` would make C scale `i` by the element size too.
    #[test]
    fn a_constant_followed_by_more_arithmetic_is_not_scaled() {
        let set = signature_set("", "uint32_t *f(uint64_t n, uint32_t *out)");
        let body = tokened(
            "    return rsi + 4 + rdi;",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 3, TokenKind::Param),
                (15, 1, TokenKind::Operator),
                (17, 1, TokenKind::Literal),
                (19, 1, TokenKind::Operator),
                (21, 3, TokenKind::Param),
            ],
        );
        let (shown, summary) = shown_lines(&set, &[h3_header(), body], true);
        assert!(!shown[1].contains("+ 1 +"), "{}", shown[1]);
        assert!(step_unresolved(&summary, "rsi"), "{summary}");
    }

    /// `p + 8 * i` is a step of `8 * i`: the literal is a factor, not the
    /// step, and must not be divided by the element size.
    #[test]
    fn a_constant_factor_of_a_step_is_not_scaled() {
        let set = signature_set("", "uint32_t *f(uint64_t n, uint32_t *out)");
        let body = tokened(
            "    return rsi + 8 * rdi;",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 3, TokenKind::Param),
                (15, 1, TokenKind::Operator),
                (17, 1, TokenKind::Literal),
                (19, 1, TokenKind::Operator),
                (21, 3, TokenKind::Param),
            ],
        );
        let (shown, summary) = shown_lines(&set, &[h3_header(), body], true);
        assert!(!shown[1].contains("+ 2 *"), "{}", shown[1]);
        assert!(step_unresolved(&summary, "rsi"), "{summary}");
    }

    /// A step inside a cast-dereference, `*(uint32_t*)(rsi + rdi * 4)`, is
    /// pointer arithmetic on the parameter too: it is reported, not left
    /// renamed as `out + n * 4` without a word.
    #[test]
    fn a_step_inside_a_cast_dereference_is_reported() {
        let set = signature_set("", "uint32_t *f(uint64_t n, uint32_t *out)");
        let body = tokened(
            "    return *(uint32_t*)(rsi + rdi * 4);",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 12, TokenKind::Operator),
                (24, 3, TokenKind::Param),
                (28, 1, TokenKind::Operator),
                (30, 3, TokenKind::Param),
                (34, 1, TokenKind::Operator),
                (36, 1, TokenKind::Literal),
            ],
        );
        let (_, summary) = shown_lines(&set, &[h3_header(), body], true);
        assert!(step_unresolved(&summary, "rsi"), "{summary}");
        assert!(
            unresolved_step_reason(&summary).is_some_and(|reason| reason.starts_with("rsi: ")),
            "{summary}"
        );
    }

    /// A constant step that a comparison or a closing bracket ends is still
    /// the whole step and prints in elements.
    #[test]
    fn a_constant_step_ended_by_a_comparison_is_scaled() {
        let set = signature_set("", "uint32_t *f(uint64_t n, uint32_t *out)");
        let body = tokened(
            "    return (rsi + 8 < rdi);",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 1, TokenKind::Punct),
                (12, 3, TokenKind::Param),
                (16, 1, TokenKind::Operator),
                (18, 1, TokenKind::Literal),
                (20, 1, TokenKind::Operator),
                (22, 3, TokenKind::Param),
                (25, 1, TokenKind::Punct),
            ],
        );
        let (shown, summary) = shown_lines(&set, &[h3_header(), body], true);
        assert!(shown[1].contains("(out + 2 < "), "{}", shown[1]);
        assert!(!step_unresolved(&summary, "rsi"), "{summary}");
    }

    /// A step on the loaded value (`*p + 4`) is not pointer arithmetic and
    /// is left alone without a partial report.
    #[test]
    fn an_addition_on_a_dereferenced_value_is_not_a_pointer_step() {
        let set = signature_set("", "uint32_t *next(const char *s, uint32_t *out)");
        let body = tokened(
            "    return *rsi + 4;",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 1, TokenKind::Operator),
                (12, 3, TokenKind::Param),
                (16, 1, TokenKind::Operator),
                (18, 1, TokenKind::Literal),
            ],
        );
        let (shown, summary) = shown_lines(&set, &[h3_header(), body], true);
        assert_eq!(shown[1], "    return *out + 4;");
        assert!(summary["pointer_steps"].is_null(), "{summary}");
    }

    /// An applied variable whose declaration the types layer does not
    /// rewrite keeps its byte steps: printing `rsi + 1` under the stored
    /// integer declaration would mean one byte, not four.
    #[test]
    fn a_step_without_a_shown_declaration_is_left_and_reported() {
        let set = pointer_set("", "rsi", "uint32_t *");
        let mut header = tokened(
            "uint64_t sub_1000(uint64_t rsi) {",
            &[
                (0, 8, TokenKind::Type),
                (9, 8, TokenKind::Function),
                (27, 3, TokenKind::Param),
            ],
        );
        header.tokens[1].entity = Some(EntityRef::Address { address: 0x1000 });
        let body = tokened(
            "    return rsi + 4;",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 3, TokenKind::Param),
                (15, 1, TokenKind::Operator),
                (17, 1, TokenKind::Literal),
            ],
        );
        let (shown, summary) = shown_lines(&set, &[header, body], true);
        assert_eq!(shown[1], "    return rsi + 4;");
        assert_eq!(summary["pointer_steps"]["status"], "partial");
        let rows = summary["pointer_steps"]["unresolved"].as_array().unwrap();
        assert!(
            rows.iter().any(|row| row["variable"] == "rsi"
                && row["reason"].as_str().is_some_and(
                    |reason| reason.contains("does not show the applied pointer type")
                )),
            "{summary}"
        );
    }
    /// An applied struct pointer whose stored declaration is not a pointer
    /// has no plan: the cast-dereference keeps its text rather than naming a
    /// member through a type the header does not declare.
    #[test]
    fn a_refused_plan_keeps_the_cast_dereference_as_printed() {
        let set = pointer_set(
            "struct account { unsigned char pad[4]; unsigned balance; };",
            "rdi",
            "struct account *",
        );
        let body = tokened(
            "    return *(uint32_t*)(rdi + 4);",
            &[(4, 6, TokenKind::Keyword), (11, 2, TokenKind::Operator)],
        );
        let (shown, summary) = shown_lines(&set, &[h3_header(), body], true);
        assert_eq!(shown[1], "    return *(uint32_t*)(rdi + 4);");
        assert!(summary["variables_used"].is_null(), "{summary}");
        let rows = summary["variables_unresolved"].as_array().unwrap();
        assert!(rows.iter().any(|row| row["variable"] == "rdi"), "{summary}");
    }
    /// A prototype whose pointee has no member at the byte offset the body
    /// already names is stored but not shown: the header and the field
    /// access stay as the text printed them, and the answer says the
    /// prototype was withheld.
    #[test]
    fn a_prototype_whose_layout_contradicts_the_body_is_withheld() {
        let set = signature_set(
            "struct other { unsigned short pad[2]; unsigned long long field_4; };",
            "struct other *f(struct other *rdi)",
        );
        let defined = tokened("struct s_1000_1 {", &[]);
        let field = tokened("    uint64_t field_4;", &[]);
        let close = tokened("};", &[]);
        let body = tokened(
            "    return rdi->field_4;",
            &[
                (4, 6, TokenKind::Keyword),
                (11, 3, TokenKind::Param),
                (14, 2, TokenKind::Operator),
                (16, 7, TokenKind::Field),
            ],
        );
        let mut header = tokened(
            "uint64_t sub_1000(uint64_t rdi) {",
            &[
                (0, 8, TokenKind::Type),
                (9, 8, TokenKind::Function),
                (27, 3, TokenKind::Param),
            ],
        );
        header.tokens[1].entity = Some(EntityRef::Address { address: 0x1000 });
        let (shown, summary) = shown_lines(&set, &[defined, field, close, header, body], true);
        assert_eq!(shown[3], "uint64_t sub_1000(uint64_t rdi) {");
        assert_eq!(shown[4], "    return rdi->field_4;");
        assert!(summary["signature"]["withheld"].is_string(), "{summary}");
        assert_eq!(summary["partial"], true, "{summary}");
    }

    /// Tokens as the native emitter gives them: a type token before a body
    /// declarator and on a cast, names by kind, literals and operators. A
    /// header's parameter types, parentheses, commas, semicolons, `[` and
    /// comments carry none.
    fn lexed(text: &str) -> SourceLine {
        const TYPES: [&str; 7] = [
            "uint8_t", "uint16_t", "uint32_t", "uint64_t", "int32_t", "char", "void",
        ];
        let header = text.ends_with(") {") && text.contains("sub_");
        let bytes = text.as_bytes();
        let mut tokens = Vec::new();
        let mut at = 0;
        let word_end = |from: usize| {
            let mut end = from;
            while end < bytes.len() && (bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_') {
                end += 1;
            }
            end
        };
        while at < bytes.len() {
            let rest = &text[at..];
            if rest.starts_with("/*") {
                at += rest.find("*/").map_or(rest.len(), |end| end + 2);
                continue;
            }
            if let Some(inner) = rest.strip_prefix("*(")
                && let Some(close) = inner.find("*)")
                && TYPES.contains(&&inner[..close])
            {
                tokens.push(token(
                    at as u32,
                    (close + 4) as u16,
                    TokenKind::Operator,
                    None,
                ));
                at += close + 4;
                continue;
            }
            if let Some(inner) = rest.strip_prefix('(')
                && let Some(close) = inner.find(')')
                && TYPES.iter().any(|ty| inner[..close].starts_with(ty))
                && inner[..close].ends_with('*')
            {
                tokens.push(token(at as u32, (close + 2) as u16, TokenKind::Type, None));
                at += close + 2;
                continue;
            }
            if bytes[at].is_ascii_alphabetic() || bytes[at] == b'_' {
                let end = word_end(at);
                let word = &text[at..end];
                if TYPES.contains(&word) || word == "struct" {
                    // The type up to the declarator it stands before.
                    let mut type_end = if word == "struct" {
                        word_end(end + 1)
                    } else {
                        end
                    };
                    while type_end < bytes.len() && matches!(bytes[type_end], b' ' | b'*') {
                        type_end += 1;
                    }
                    let declarator = type_end < bytes.len()
                        && (bytes[type_end].is_ascii_alphabetic() || bytes[type_end] == b'_');
                    if !header && declarator && at > 0 {
                        tokens.push(token(
                            at as u32,
                            (type_end - at) as u16,
                            TokenKind::Type,
                            None,
                        ));
                    }
                    at = type_end;
                    continue;
                }
                let kind = if word.starts_with("sub_") {
                    TokenKind::Function
                } else if text[..at].ends_with("->") || text[..at].ends_with('.') {
                    TokenKind::Field
                } else if ["rdi", "rsi", "rdx", "rcx", "r8", "r9"].contains(&word) {
                    TokenKind::Param
                } else if word.starts_with("g_") {
                    TokenKind::Global
                } else if ["return", "if", "while"].contains(&word) {
                    TokenKind::Keyword
                } else {
                    TokenKind::Local
                };
                let entity = (kind == TokenKind::Function).then(|| EntityRef::Address {
                    address: u64::from_str_radix(&word[4..], 16).unwrap_or(0),
                });
                tokens.push(token(at as u32, (end - at) as u16, kind, entity));
                at = end;
                continue;
            }
            if bytes[at].is_ascii_digit() {
                let end = word_end(at);
                tokens.push(token(
                    at as u32,
                    (end - at) as u16,
                    TokenKind::Literal,
                    None,
                ));
                at = end;
                continue;
            }
            let operator = [
                "->", "++", "--", "+=", "-=", "==", "!=", "<=", ">=", "&&", "||",
            ]
            .into_iter()
            .find(|operator| rest.starts_with(operator))
            .map(str::len)
            .or_else(|| "+-*/&|^~!<>=?:]".contains(bytes[at] as char).then_some(1));
            if let Some(len) = operator {
                tokens.push(token(at as u32, len as u16, TokenKind::Operator, None));
                at += len;
                continue;
            }
            at += 1;
        }
        SourceLine {
            text: text.to_owned(),
            source: None,
            call_sites: Vec::new(),
            stack_accesses: Vec::new(),
            tokens,
        }
    }

    fn lexed_lines(texts: &[&str]) -> Vec<SourceLine> {
        texts.iter().map(|text| lexed(text)).collect()
    }

    /// The reporter's structure: `x` at 0x195f8, `y` at 0x53158.
    const BIG: &str =
        "struct P { uint8_t a[0x195f8]; uint64_t x; uint8_t b[0x39b58]; uint32_t *y; };";

    /// Every use of `name` in `shown` is a member access (`name->`,
    /// `&name->`), a read through the stored pointer type `(cast)name`, the
    /// declarator after `declared`, or a value use (an argument, an
    /// assigned or compared value): never a raw subscript, step or
    /// dereference, which C would count in the structure's size.
    fn assert_no_raw_use(shown: &[String], name: &str, cast: &str, declared: &str) {
        for line in shown {
            let bytes = line.as_bytes();
            let mut from = 0;
            while let Some(found) = line[from..].find(name) {
                let start = from + found;
                let end = start + name.len();
                from = end;
                let word =
                    |at: Option<&u8>| at.is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_');
                if word(start.checked_sub(1).and_then(|at| bytes.get(at))) || word(bytes.get(end)) {
                    continue;
                }
                let before = line[..start].trim_end();
                let after = line[end..].trim_start();
                let member = after.starts_with("->") || after.starts_with('.');
                let cast_read = line[..start].ends_with(cast);
                let declarator = line[..start].ends_with(declared);
                let value = before.ends_with(['(', ',', '='])
                    && !before.ends_with("==")
                    && after.starts_with([',', ')', ';']);
                assert!(
                    member || cast_read || declarator || value,
                    "a raw use of {name} remains in {line:?}"
                );
            }
        }
    }

    fn fields_kept(summary: &Value) -> Vec<String> {
        summary["fields_unresolved"]["uses"]
            .as_array()
            .map(|rows| {
                rows.iter()
                    .map(|row| row["was"].as_str().unwrap_or("").to_owned())
                    .collect()
            })
            .unwrap_or_default()
    }

    /// The reporter's first form: a constant subscript of a `uint64_t *`
    /// whose byte offset (0x32bf * 8 = 0x195f8) is an 8-byte member.
    #[test]
    fn an_index_whose_offset_is_a_member_prints_the_member() {
        let set = pointer_set(BIG, "v1", "struct P *");
        let lines = lexed_lines(&["    uint64_t *v1 = g_4040;", "    sub_112e(v1[0x32bf]);"]);
        let (shown, summary) = shown_lines(&set, &lines, true);
        assert_eq!(shown[0], "    struct P *v1 = g_4040;");
        assert_eq!(shown[1], "    sub_112e(v1->x);");
        assert!(summary["fields_unresolved"].is_null(), "{summary}");
        assert_eq!(summary["variables_used"], json!(["v1"]));
    }

    /// The reporter's second form: a step whose bytes (in the comment) are
    /// where a member starts is that member's address.
    #[test]
    fn an_address_step_to_a_member_prints_its_address() {
        let set = pointer_set(BIG, "v1", "struct P *");
        let lines = lexed_lines(&[
            "    uint64_t *v1 = g_4040;",
            "    sub_1129(v1 + 0xa62b /* 0x53158 bytes */);",
        ]);
        let (shown, summary) = shown_lines(&set, &lines, true);
        assert_eq!(shown[0], "    struct P *v1 = g_4040;");
        assert_eq!(shown[1], "    sub_1129(&v1->y);");
        assert!(summary["fields_unresolved"].is_null(), "{summary}");
    }

    /// One variable with both forms (the reporter's function), and uses no
    /// member maps: each use is rewritten on its own, the unmapped ones
    /// read through the stored pointer type, and the answer is partial.
    #[test]
    fn mapped_uses_are_named_when_another_use_of_the_variable_is_not() {
        let set = pointer_set(BIG, "v1", "struct P *");
        let lines = lexed_lines(&[
            "    uint64_t *v1 = g_4040;",
            "    sub_112e(v1[0x32bf]);",
            "    sub_112e(v1[0x1]);",
            "    sub_1129(v1 + 0xa62b /* 0x53158 bytes */);",
            "    sub_1129(v1 + 0x2 /* 0x10 bytes */);",
            "    sub_112e(v1[v2]);",
            "    v3 = *(uint32_t*)(v1 + 0x1 /* 0x8 bytes */);",
            "    v4 = v1 + 0xa62b /* 0x53158 bytes */ + v3;",
            "    sub_112e(*v1);",
            "    sub_1129(v1);",
        ]);
        let (shown, summary) = shown_lines(&set, &lines, true);
        assert_eq!(shown[0], "    struct P *v1 = g_4040;");
        assert_eq!(shown[1], "    sub_112e(v1->x);");
        assert_eq!(shown[2], "    sub_112e(((uint64_t *)v1)[0x1]);");
        assert_eq!(shown[3], "    sub_1129(&v1->y);");
        assert_eq!(
            shown[4],
            "    sub_1129((uint64_t *)v1 + 0x2 /* 0x10 bytes */);"
        );
        assert_eq!(shown[5], "    sub_112e(((uint64_t *)v1)[v2]);");
        assert_eq!(
            shown[6],
            "    v3 = *(uint32_t*)((uint64_t *)v1 + 0x1 /* 0x8 bytes */);"
        );
        assert_eq!(
            shown[7],
            "    v4 = (uint64_t *)v1 + 0xa62b /* 0x53158 bytes */ + v3;"
        );
        assert_eq!(shown[8], "    sub_112e(*(uint64_t *)v1);");
        assert_eq!(shown[9], "    sub_1129(v1);");
        assert_no_raw_use(&shown, "v1", "(uint64_t *)", "struct P *");
        assert_eq!(
            summary["fields_unresolved"]["status"], "partial",
            "{summary}"
        );
        assert_eq!(summary["fields_unresolved"]["count"], 6, "{summary}");
        assert_eq!(
            fields_kept(&summary),
            [
                "v1[0x1]",
                "v1 + 0x2 /* 0x10 bytes */",
                "v1[v2]",
                "*(uint32_t*)(v1 + 0x1 /* 0x8 bytes */)",
                "v1",
                "*v1",
            ]
        );
        assert_eq!(summary["variables_used"], json!(["v1"]));
    }

    /// An offset whose member has another width is no member access: the
    /// 8-byte read at 0 of a structure that starts with a 4-byte member.
    #[test]
    fn a_member_of_another_width_is_not_named() {
        let set = pointer_set(
            "struct W { uint32_t lo; uint32_t hi; uint64_t whole; };",
            "v1",
            "struct W *",
        );
        let lines = lexed_lines(&[
            "    uint64_t *v1 = g_4040;",
            "    sub_112e(v1[0x0]);",
            "    sub_112e(v1[0x1]);",
        ]);
        let (shown, summary) = shown_lines(&set, &lines, true);
        assert_eq!(shown[0], "    struct W *v1 = g_4040;");
        assert_eq!(shown[1], "    sub_112e(((uint64_t *)v1)[0x0]);");
        assert_eq!(shown[2], "    sub_112e(v1->whole);");
        assert_eq!(fields_kept(&summary), ["v1[0x0]"]);
        assert_eq!(summary["fields_unresolved"]["status"], "partial");
    }

    /// An offset inside a member (byte 4 of an 8-byte member) is no member
    /// access either.
    #[test]
    fn an_offset_inside_a_member_is_not_named() {
        let set = pointer_set(
            "struct I { uint64_t wide; uint32_t next; };",
            "v1",
            "struct I *",
        );
        let lines = lexed_lines(&[
            "    uint32_t *v1 = g_4040;",
            "    sub_112e(v1[0x1]);",
            "    sub_112e(v1[0x2]);",
        ]);
        let (shown, summary) = shown_lines(&set, &lines, true);
        assert_eq!(shown[1], "    sub_112e(((uint32_t *)v1)[0x1]);");
        assert_eq!(shown[2], "    sub_112e(v1->next);");
        assert_eq!(fields_kept(&summary), ["v1[0x1]"]);
        let reason = summary["fields_unresolved"]["uses"][0]["reason"]
            .as_str()
            .unwrap();
        assert!(reason.contains("byte 0x4"), "{reason}");
    }

    /// A member of a nested structure is named by its path; an address
    /// where a nested structure starts is that structure's address.
    #[test]
    fn a_nested_member_is_named_by_its_path() {
        let set = pointer_set(
            "struct In { uint32_t a; uint64_t b; }; struct O { uint64_t h; struct In in; };",
            "v1",
            "struct O *",
        );
        let lines = lexed_lines(&[
            "    uint64_t *v1 = g_4040;",
            "    sub_112e(v1[0x2]);",
            "    sub_1129(v1 + 0x1 /* 0x8 bytes */);",
            "    v2 = *(uint32_t*)(v1 + 0x1 /* 0x8 bytes */);",
        ]);
        let (shown, summary) = shown_lines(&set, &lines, true);
        assert_eq!(shown[1], "    sub_112e(v1->in.b);");
        assert_eq!(shown[2], "    sub_1129(&v1->in);");
        assert_eq!(shown[3], "    v2 = v1->in.a;");
        assert!(summary["fields_unresolved"].is_null(), "{summary}");
    }

    /// A pointer the function changes in place by its elements cannot keep
    /// its stored meaning through a cast: the variable is left as printed.
    #[test]
    fn a_pointer_stepped_in_place_is_left_as_printed() {
        let set = pointer_set(BIG, "v1", "struct P *");
        let lines = lexed_lines(&[
            "    uint64_t *v1 = g_4040;",
            "    sub_112e(v1[0x32bf]);",
            "    v1++;",
        ]);
        let (shown, summary) = shown_lines(&set, &lines, true);
        assert_eq!(shown[0], "    uint64_t *v1 = g_4040;");
        assert_eq!(shown[1], "    sub_112e(v1[0x32bf]);");
        assert_eq!(shown[2], "    v1++;");
        assert!(summary["variables_used"].is_null(), "{summary}");
        assert!(
            summary["variables_unresolved"]
                .as_array()
                .is_some_and(|rows| rows.iter().any(|row| row["variable"] == "v1")),
            "{summary}"
        );
    }

    /// A parameter typed by an applied prototype: the header shows the
    /// prototype, so its subscripts and steps are planned like a local's,
    /// without a declaration of their own.
    #[test]
    fn a_parameter_typed_by_a_prototype_names_its_members() {
        let set = signature_set(BIG, "void prm(struct P *p)");
        let lines = lexed_lines(&[
            "void sub_1000(uint64_t *rdi) {",
            "    sub_112e(rdi[0x32bf]);",
            "    sub_1129(rdi + 0xa62b /* 0x53158 bytes */);",
            "    sub_112e(rdi[0x1]);",
            "}",
        ]);
        let (shown, summary) = shown_lines(&set, &lines, true);
        assert_eq!(shown[0], "void prm(struct P *p) {");
        assert_eq!(shown[1], "    sub_112e(p->x);");
        assert_eq!(shown[2], "    sub_1129(&p->y);");
        assert_eq!(shown[3], "    sub_112e(((uint64_t *)p)[0x1]);");
        assert_no_raw_use(&shown, "p", "(uint64_t *)", "struct P *");
        assert_eq!(fields_kept(&summary), ["rdi[0x1]"]);
        assert!(
            summary["pointer_steps"]["unresolved"].is_null(),
            "{summary}"
        );
    }

    /// A parameter typed by an applied variable type: its declaration in
    /// the header is rewritten with the type.
    #[test]
    fn a_parameter_typed_by_a_variable_type_is_declared_in_the_header() {
        let set = pointer_set(BIG, "rdi", "struct P *");
        let lines = lexed_lines(&[
            "void sub_1000(uint64_t *rdi, uint64_t rsi) {",
            "    sub_112e(rdi[0x32bf]);",
            "    sub_1129(rdi + 0xa62b /* 0x53158 bytes */);",
            "}",
        ]);
        let (shown, summary) = shown_lines(&set, &lines, true);
        assert_eq!(shown[0], "void sub_1000(struct P *rdi, uint64_t rsi) {");
        assert_eq!(shown[1], "    sub_112e(rdi->x);");
        assert_eq!(shown[2], "    sub_1129(&rdi->y);");
        assert_eq!(summary["variables_used"], json!(["rdi"]));
        assert!(summary["fields_unresolved"].is_null(), "{summary}");
    }

    const INPUT: &str = "struct Input { uint8_t pad[0x90]; uint64_t client; uint32_t code; };";

    /// A prototype with fewer parameters than the code uses: the ones it
    /// covers show its types and names, the rest keep their inferred
    /// types, and the reply says the header is the prototype in part.
    #[test]
    fn a_prototype_with_fewer_parameters_types_the_ones_it_covers() {
        let set = signature_set(INPUT, "void OnKeyDown(struct Input *this, int32_t keycode)");
        let lines = lexed_lines(&[
            "void sub_1000(uint64_t *rdi, uint32_t rsi, uint64_t rdx) {",
            "    sub_1180(rdi[0x12]);",
            "    sub_1180(rsi + rdx);",
            "}",
        ]);
        let (shown, summary) = shown_lines(&set, &lines, true);
        assert_eq!(
            shown[0],
            "void OnKeyDown(struct Input *this, int32_t keycode, uint64_t rdx) {"
        );
        assert_eq!(shown[1], "    sub_1180(this->client);");
        assert_eq!(shown[2], "    sub_1180(keycode + rdx);");
        let reason = summary["signature"]["header_partial"].as_str().unwrap();
        assert!(
            reason.contains("the applied prototype has 2 parameters, the code uses 3"),
            "{reason}"
        );
        assert_eq!(summary["partial"], true, "{summary}");
        assert!(
            summary["signature"]["header_rewritten"].is_null(),
            "{summary}"
        );
    }

    /// A prototype with more parameters than the code uses: the ones the
    /// code has are shown, and the rest are named as not shown.
    #[test]
    fn a_prototype_with_more_parameters_shows_the_ones_the_code_uses() {
        let set = signature_set(INPUT, "void OnKeyDown(struct Input *this, int32_t keycode)");
        let lines = lexed_lines(&[
            "void sub_1000(uint64_t *rdi) {",
            "    sub_1180(rdi[0x12]);",
            "}",
        ]);
        let (shown, summary) = shown_lines(&set, &lines, true);
        assert_eq!(shown[0], "void OnKeyDown(struct Input *this) {");
        assert_eq!(shown[1], "    sub_1180(this->client);");
        let reason = summary["signature"]["header_partial"].as_str().unwrap();
        assert!(
            reason.contains("the applied prototype has 2 parameters, the code uses 1"),
            "{reason}"
        );
        assert!(reason.contains("keycode is not shown"), "{reason}");

        // No parameter in the code: the prototype's name and return type,
        // with an empty list rather than `(void)`.
        let lines = lexed_lines(&["void sub_1000() {", "}"]);
        let (shown, summary) = shown_lines(&set, &lines, true);
        assert_eq!(shown[0], "void OnKeyDown() {");
        assert!(
            summary["signature"]["header_partial"]
                .as_str()
                .is_some_and(|reason| reason.contains("this, keycode are not shown")),
            "{summary}"
        );
    }

    /// The code's parameters must be the argument registers in order for
    /// the k-th to be the prototype's k-th: otherwise the header stays.
    #[test]
    fn parameters_out_of_register_order_keep_the_header() {
        let set = signature_set(INPUT, "void OnKeyDown(struct Input *this, int32_t keycode)");
        let lines = lexed_lines(&["void sub_1000(uint64_t rsi) {", "}"]);
        let (shown, summary) = shown_lines(&set, &lines, true);
        assert_eq!(shown[0], "void OnKeyDown(uint64_t keycode) {");
        assert_eq!(summary["signature"]["header_rewritten"], false);
        assert!(summary["signature"]["header_partial"].is_null());
    }

    /// A function the binary names keeps its header when the counts
    /// differ: its symbol may state the parameters the prototype
    /// contradicts.
    #[test]
    fn a_named_function_keeps_its_header_when_the_counts_differ() {
        let set = signature_set(INPUT, "void OnKeyDown(struct Input *this, int32_t keycode)");
        let mut header = tokened(
            "void on_key(uint64_t *rdi) {",
            &[(5, 6, TokenKind::Function), (22, 3, TokenKind::Param)],
        );
        header.tokens[0].entity = Some(EntityRef::Address { address: 0x1000 });
        let (shown, summary) = shown_lines(&set, &[header], true);
        // The prototype's name and the parameter's name are shown by token,
        // as for any header the prototype does not replace.
        assert_eq!(shown[0], "void OnKeyDown(uint64_t *this) {");
        assert_eq!(summary["signature"]["header_rewritten"], false);
        assert!(summary["signature"]["header_partial"].is_null());
    }

    /// A covered parameter the stored text declares as an integer reads
    /// its members through a cast-dereference: under the prototype the
    /// header shows, that access is the member.
    #[test]
    fn a_covered_integer_parameter_names_its_cast_dereference() {
        let set = signature_set(
            INPUT,
            "uint64_t OnKeyDown(struct Input *this, uint64_t keycode)",
        );
        let lines = lexed_lines(&[
            "uint64_t sub_1000(uint64_t rdi, uint64_t rsi, uint64_t rdx) {",
            "    return *(uint64_t*)(rdi + 0x90) + rsi + rdx;",
            "}",
        ]);
        let (shown, summary) = shown_lines(&set, &lines, true);
        assert_eq!(
            shown[0],
            "uint64_t OnKeyDown(struct Input *this, uint64_t keycode, uint64_t rdx) {"
        );
        assert_eq!(shown[1], "    return this->client + keycode + rdx;");
        assert!(
            summary["signature"]["header_partial"].is_string(),
            "{summary}"
        );
    }
}
