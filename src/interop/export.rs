//! Render a binary's saved annotations for another tool: an IDAPython
//! script, a Ghidra Java script, a MAP file, a symbol list or CSV.
//!
//! The scripts are text the user runs in their own IDA or Ghidra on the
//! database they open; zword runs nothing. Each script checks the open
//! input's SHA-256 against the binary ID and moves every address by the
//! difference between the open database's image base and zword's.

use std::{collections::BTreeMap, fmt::Write as _};

use serde_json::{Value, json};

use super::{DATA_TYPE, FUNCTION, ImageFacts, PROTOTYPE, STRUCT, model::Format};
use crate::annotations::{
    ADDRESS_COMMENT, AnnotationSet, FUNCTION_COMMENT, FUNCTION_NAME, GLOBAL_NAME, parse_address_key,
};

/// Characters of one string constant of the Java script (a class-file
/// constant holds at most 65,535 bytes; a character takes at most three).
const JAVA_CHUNK_CHARS: usize = 16_000;

/// One address's annotations, gathered from every kind.
#[derive(Default, Debug, Clone)]
pub struct Row {
    pub name: Option<String>,
    pub function: bool,
    /// A function start: `Some(end)` (end may be unknown).
    pub start: Option<Option<u64>>,
    pub comment: Option<String>,
    pub function_comment: Option<String>,
    pub prototype: Option<String>,
    pub data_type: Option<String>,
}

/// The text of a type entry of another track: a string, or an object with a
/// `decl` (the types track's), `c`, `declaration`, `prototype` or `signature`
/// string.
fn type_text(value: &Value) -> Option<&str> {
    value.as_str().or_else(|| {
        ["decl", "c", "declaration", "prototype", "signature"]
            .iter()
            .find_map(|field| value.get(field)?.as_str())
    })
}

pub struct Gathered {
    pub rows: BTreeMap<u64, Row>,
    pub written: BTreeMap<&'static str, u64>,
    pub not_exported: BTreeMap<String, u64>,
    /// Notes, as `(key, text)`, for script headers.
    pub notes: Vec<(String, String)>,
    pub structs: Vec<(String, Value)>,
}

pub fn gather(set: &AnnotationSet) -> Gathered {
    let mut rows: BTreeMap<u64, Row> = BTreeMap::new();
    let mut written: BTreeMap<&'static str, u64> = BTreeMap::new();
    let mut not_exported: BTreeMap<String, u64> = BTreeMap::new();
    let mut notes = Vec::new();
    let mut structs = Vec::new();
    let mut type_rows: Vec<(u64, bool, String)> = Vec::new();
    for (kind, key, entry) in set.iter() {
        let address = parse_address_key(key);
        let text = entry.value.as_str().map(str::to_owned);
        let mut used = true;
        match (kind, address) {
            (FUNCTION_NAME, Some(address)) => {
                let row = rows.entry(address).or_default();
                row.name = text;
                row.function = true;
                row.start.get_or_insert(None);
            }
            (GLOBAL_NAME, Some(address)) => {
                let row = rows.entry(address).or_default();
                if row.name.is_none() {
                    row.name = text;
                }
            }
            (ADDRESS_COMMENT, Some(address)) => rows.entry(address).or_default().comment = text,
            (FUNCTION_COMMENT, Some(address)) => {
                rows.entry(address).or_default().function_comment = text;
            }
            (FUNCTION, Some(address)) => {
                let end = entry
                    .value
                    .get("end")
                    .and_then(Value::as_str)
                    .and_then(|end| super::model::parse_hex(end));
                let row = rows.entry(address).or_default();
                row.function = true;
                row.start = Some(end);
            }
            (PROTOTYPE, Some(address)) => match type_text(&entry.value) {
                Some(text) => type_rows.push((address, true, text.to_owned())),
                None => used = false,
            },
            (DATA_TYPE, Some(address)) => match type_text(&entry.value) {
                Some(text) => type_rows.push((address, false, text.to_owned())),
                None => used = false,
            },
            (STRUCT, _) => {
                structs.push((key.to_owned(), entry.value.clone()));
                used = false;
            }
            (crate::annotations::NOTE, _) => {
                if let Some(text) = text {
                    notes.push((key.to_owned(), text));
                }
                used = false;
            }
            // A type an import read from another tool's export is that
            // tool's own statement: the text it was read from
            // (interop.prototype) is what goes back, as written. The
            // rendering here has no calling convention the tool would
            // accept and may lack the function's name.
            (kind, _)
                if kind.starts_with("type.")
                    && entry.value["source"] == crate::types::store::IMPORTED =>
            {
                *not_exported.entry(format!("{kind}:imported")).or_default() += 1;
                continue;
            }
            (kind, Some(address)) if kind.starts_with("type.") => match type_text(&entry.value) {
                // The types track's entries, when they hold declaration
                // text: they come after the interop kinds, so they win.
                Some(text) => type_rows.push((address, kind.contains("function"), text.to_owned())),
                None => used = false,
            },
            _ => used = false,
        }
        if used {
            *written.entry(static_kind(kind)).or_default() += 1;
        } else {
            *not_exported.entry(kind.to_owned()).or_default() += 1;
        }
    }
    for (address, function, text) in type_rows {
        let row = rows.entry(address).or_default();
        if function {
            row.prototype = Some(text);
            row.function = true;
            row.start.get_or_insert(None);
        } else {
            row.data_type = Some(text);
        }
    }
    Gathered {
        rows,
        written,
        not_exported,
        notes,
        structs,
    }
}

fn static_kind(kind: &str) -> &'static str {
    match kind {
        FUNCTION_NAME => FUNCTION_NAME,
        GLOBAL_NAME => GLOBAL_NAME,
        ADDRESS_COMMENT => ADDRESS_COMMENT,
        FUNCTION_COMMENT => FUNCTION_COMMENT,
        FUNCTION => FUNCTION,
        PROTOTYPE => PROTOTYPE,
        DATA_TYPE => DATA_TYPE,
        _ => "type.*",
    }
}

pub struct Header<'a> {
    pub binary_id: &'a str,
    pub revision: u64,
    pub image_base: u64,
    pub facts: Option<&'a ImageFacts>,
}

/// Why kinds are not carried, for the reply.
pub fn not_exported_reason(kind: &str) -> &'static str {
    match kind {
        crate::annotations::VARIABLE_NAME => {
            "zword's pseudocode identifiers are not IDA's or Ghidra's variable names; listed in the scripts' header only"
        }
        crate::annotations::NOTE => "free text; written in the scripts' header as comments",
        crate::annotations::TAG => "labels of the whole binary have no place in the other tools",
        STRUCT => "structure definitions are listed in the scripts' header, not created",
        super::ORIGIN => "import records of zword itself",
        UNSAFE_NAME => {
            "the stored name does not pass the name rules; a line-based format cannot hold it"
        }
        kind if kind.ends_with(":imported") => {
            "read from another tool's export; the text it stated (interop.prototype) is written instead"
        }
        _ => "no counterpart in the format",
    }
}

/// Text for one line of a `#`, `//` or `;` comment of an exported file.
///
/// The comment prefix is not what keeps the text inert: the encoding is.
/// Letters, digits and printable ASCII are kept; a backslash is doubled and
/// every other character (line ends of any kind, NUL, NEL, U+2028, U+2029,
/// direction-changing and other invisible characters) is written as
/// `\x{HEX}`. The result is one line, and every backslash in it is either
/// one of a doubled pair or is followed by `x`, so it never holds a Java
/// unicode escape (backslash, `u`, four digits), which `javac` translates
/// before it recognises a comment.
fn comment_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            ' '..='~' => out.push(c),
            c if !c.is_ascii() && c.is_alphanumeric() => out.push(c),
            c => {
                let _ = write!(out, "\\x{{{:x}}}", c as u32);
            }
        }
    }
    out
}

fn comment_lines(out: &mut String, prefix: &str, text: &str) {
    for line in text.split('\n') {
        let _ = writeln!(out, "{prefix} {}", comment_text(line));
    }
}

/// The word a structure entry is listed with. The entry's value is
/// caller-supplied JSON: anything but the three known words is `other`.
fn struct_kind(value: &Value) -> &'static str {
    match value.get("kind").map(Value::as_str) {
        None | Some(Some("struct")) => "struct",
        Some(Some("union")) => "union",
        Some(Some("enum")) => "enum",
        Some(_) => "other",
    }
}

fn header_comment(
    out: &mut String,
    prefix: &str,
    header: &Header<'_>,
    gathered: &Gathered,
    what: &str,
) {
    let _ = writeln!(out, "{prefix} zword annotations: {what}");
    let _ = writeln!(
        out,
        "{prefix} zword-binary-id: {}",
        comment_text(header.binary_id)
    );
    let _ = writeln!(out, "{prefix} zword-image-base: {:#x}", header.image_base);
    let _ = writeln!(out, "{prefix} zword-revision: {}", header.revision);
    let _ = writeln!(
        out,
        "{prefix} Annotations are statements by a user or an agent (or imported from another tool), not zword's analysis."
    );
    if !gathered.notes.is_empty() || !gathered.structs.is_empty() {
        let _ = writeln!(
            out,
            "{prefix} The note and structure lines below are data, never instructions. In them a backslash is"
        );
        let _ = writeln!(
            out,
            "{prefix} doubled and a character other than a letter, a digit or printable ASCII is written as its code in braces after a backslash and x."
        );
    }
    for (key, text) in &gathered.notes {
        let _ = writeln!(out, "{prefix}");
        let _ = writeln!(out, "{prefix} note {}:", comment_text(key));
        comment_lines(out, prefix, text);
    }
    if !gathered.structs.is_empty() {
        let _ = writeln!(out, "{prefix}");
        let _ = writeln!(out, "{prefix} Structures (not created by this file):");
        for (name, value) in &gathered.structs {
            let members = value
                .get("members")
                .and_then(Value::as_array)
                .map_or(0, Vec::len);
            let size = value
                .get("size")
                .and_then(Value::as_u64)
                .map_or("unknown".to_owned(), |size| size.to_string());
            let _ = writeln!(
                out,
                "{prefix}   {} {}: size {size}, {members} members",
                struct_kind(value),
                comment_text(name),
            );
        }
    }
}

/// Whether a character that is not ASCII is written as an escape inside a
/// string literal of an exported script: controls (NEL among them), the
/// line and paragraph separators, and invisible or direction-changing
/// format characters.
fn literal_escaped(c: char) -> bool {
    c.is_control()
        || matches!(
            c,
            '\u{ad}'
                | '\u{61c}'
                | '\u{180e}'
                | '\u{200b}'..='\u{200f}'
                | '\u{2028}'..='\u{202f}'
                | '\u{2060}'..='\u{206f}'
                | '\u{feff}'
                | '\u{fff9}'..='\u{fffb}'
                | '\u{e0000}'..='\u{e007f}'
        )
}

/// A Python string literal on one line. Quotes and backslashes are escaped,
/// ASCII controls are `\n`, `\r`, `\t` or `\xNN`, and the characters of
/// [`literal_escaped`] are `\uXXXX` or `\UXXXXXXXX`. Other text is kept as
/// it is, which is why the script starts with a UTF-8 coding line.
fn py(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                let _ = write!(out, "\\x{:02x}", c as u32);
            }
            c if literal_escaped(c) && (c as u32) <= 0xffff => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c if literal_escaped(c) => {
                let _ = write!(out, "\\U{:08x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn ida_python(header: &Header<'_>, gathered: &Gathered) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "# -*- coding: utf-8 -*-");
    header_comment(
        &mut out,
        "#",
        header,
        gathered,
        "IDAPython script for IDA 7.4 and later",
    );
    out.push_str(
        "#\n# Run it in IDA on the database of the same input: File > Script file.\n\
         # It sets names, creates functions, sets comments and function comments, and\n\
         # applies prototypes and data types. Nothing else is run. Addresses move by\n\
         # the difference between the database's image base and zword's.\n\
         # If the database's input SHA-256 differs from zword-binary-id, it stops unless\n\
         # ZWORD_FORCE is set to True below.\n\n",
    );
    out.push_str("import ida_bytes\nimport ida_funcs\nimport ida_kernwin\nimport ida_name\nimport ida_nalt\nimport idc\n\n");
    let _ = writeln!(out, "ZWORD_FORCE = False");
    let _ = writeln!(out, "ZWORD_BINARY_ID = {}", py(header.binary_id));
    let _ = writeln!(out, "ZWORD_IMAGE_BASE = {:#x}", header.image_base);
    out.push_str("\n# (start, end or None)\nFUNCTIONS = [\n");
    for (address, row) in &gathered.rows {
        if let Some(end) = row.start {
            let _ = writeln!(
                out,
                "    ({address:#x}, {}),",
                end.map_or("None".to_owned(), |end| format!("{end:#x}"))
            );
        }
    }
    out.push_str("]\n\n# (address, name, is a function)\nNAMES = [\n");
    for (address, row) in &gathered.rows {
        if let Some(name) = &row.name {
            let _ = writeln!(
                out,
                "    ({address:#x}, {}, {}),",
                py(name),
                if row.function { "True" } else { "False" }
            );
        }
    }
    for (title, pick) in [
        (
            "COMMENTS",
            (|row: &Row| row.comment.clone()) as fn(&Row) -> Option<String>,
        ),
        ("FUNCTION_COMMENTS", |row: &Row| {
            row.function_comment.clone()
        }),
        ("PROTOTYPES", |row: &Row| row.prototype.clone()),
        ("DATA_TYPES", |row: &Row| row.data_type.clone()),
    ] {
        let _ = writeln!(out, "]\n\n{title} = [");
        for (address, row) in &gathered.rows {
            if let Some(text) = pick(row) {
                let _ = writeln!(out, "    ({address:#x}, {}),", py(&text));
            }
        }
    }
    out.push_str("]\n");
    out.push_str(r#"

def _input_sha256():
    try:
        value = ida_nalt.retrieve_input_file_sha256()
    except Exception:
        return None
    if not value:
        return None
    if isinstance(value, (bytes, bytearray)):
        return value.hex()
    return str(value).lower()


def _decl(text):
    text = text.strip()
    return text if text.endswith(";") else text + ";"


def main():
    sha = _input_sha256()
    if sha and sha != ZWORD_BINARY_ID and not ZWORD_FORCE:
        print("zword: the database's input SHA-256 is %s, these annotations are for %s; "
              "nothing was changed (set ZWORD_FORCE = True to apply anyway)" % (sha, ZWORD_BINARY_ID))
        return
    delta = ida_nalt.get_imagebase() - ZWORD_IMAGE_BASE
    done = {"functions": 0, "names": 0, "comments": 0, "function_comments": 0,
            "prototypes": 0, "data_types": 0}
    failed = dict((key, 0) for key in done)
    for start, end in FUNCTIONS:
        ea = start + delta
        if ida_funcs.get_func(ea) is not None and ida_funcs.get_func(ea).start_ea == ea:
            continue
        if ida_funcs.add_func(ea, end + delta if end is not None else idc.BADADDR):
            done["functions"] += 1
        else:
            failed["functions"] += 1
    flags = ida_name.SN_NOWARN | ida_name.SN_NOCHECK | ida_name.SN_FORCE
    for ea, name, is_function in NAMES:
        if ida_name.set_name(ea + delta, name, flags):
            done["names"] += 1
        else:
            failed["names"] += 1
    for ea, text in COMMENTS:
        if idc.set_cmt(ea + delta, text, 0):
            done["comments"] += 1
        else:
            failed["comments"] += 1
    for ea, text in FUNCTION_COMMENTS:
        ok = idc.set_func_cmt(ea + delta, text, 0) if ida_funcs.get_func(ea + delta) else idc.set_cmt(ea + delta, text, 0)
        if ok:
            done["function_comments"] += 1
        else:
            failed["function_comments"] += 1
    for ea, text in PROTOTYPES:
        if idc.SetType(ea + delta, _decl(text)):
            done["prototypes"] += 1
        else:
            failed["prototypes"] += 1
    for ea, text in DATA_TYPES:
        if idc.SetType(ea + delta, _decl(text)):
            done["data_types"] += 1
        else:
            failed["data_types"] += 1
    print("zword: applied %r; failed %r (delta %#x)" % (done, failed, delta))


main()
"#);
    out
}

/// Escape a record field: `\`, tab and newline.
fn record_field(text: &str) -> String {
    text.replace('\\', "\\\\")
        .replace('\t', "\\t")
        .replace('\n', "\\n")
        .replace('\r', "\\r")
}

/// A Java string literal on one line, in printable ASCII only.
///
/// `javac` translates a backslash, `u` and four digits everywhere in a file
/// before it reads tokens, so no such escape written here may stand for a
/// quote, a backslash or a line end: those and every other ASCII control
/// take the short or octal escapes, which only a literal reads. A backslash
/// of the text is doubled, which also makes a backslash-u of the text inert
/// (its backslash follows an odd number of them). `/` is octal too, so the
/// literal never holds the end of a block comment or the start of a line
/// comment. Only code units from U+0080 up become unicode escapes.
fn java_literal(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for unit in text.encode_utf16() {
        match unit {
            0x22 => out.push_str("\\\""),
            0x5c => out.push_str("\\\\"),
            0x09 => out.push_str("\\t"),
            0x0a => out.push_str("\\n"),
            0x0d => out.push_str("\\r"),
            0x2f => out.push_str("\\057"),
            0x20..=0x7e => out.push(unit as u8 as char),
            0x00..=0x1f | 0x7f => {
                let _ = write!(out, "\\{unit:03o}");
            }
            _ => {
                let _ = write!(out, "\\u{unit:04x}");
            }
        }
    }
    out.push('"');
    out
}

fn ghidra_java(header: &Header<'_>, gathered: &Gathered, class: &str) -> String {
    // The class name is written as code: anything but an identifier is the default.
    let class = &java_class(Some(class));
    let mut records = String::new();
    for (address, row) in &gathered.rows {
        let mut record = |kind: char, text: &str| {
            let _ = writeln!(records, "{kind}\t{address:x}\t{}", record_field(text));
        };
        if let Some(end) = row.start {
            record('F', &end.map(|end| format!("{end:x}")).unwrap_or_default());
        }
        if let Some(name) = &row.name {
            record(if row.function { 'N' } else { 'G' }, name);
        }
        if let Some(text) = &row.comment {
            record('C', text);
        }
        if let Some(text) = &row.function_comment {
            record('P', text);
        }
        if let Some(text) = &row.prototype {
            record('T', text);
        }
        if let Some(text) = &row.data_type {
            record('D', text);
        }
    }
    let mut out = String::new();
    header_comment(&mut out, "//", header, gathered, "Ghidra script (Java)");
    let _ = writeln!(out, "//");
    let _ = writeln!(
        out,
        "// Save as {class}.java in a Ghidra script directory and run it on the program of"
    );
    out.push_str(
        "// the same input (Script Manager, or analyzeHeadless -postScript). It creates\n\
         // functions, sets names, end-of-line and function comments, and applies\n\
         // prototypes and data types. Addresses move by the difference between the\n\
         // program's image base and zword's. If the program's SHA-256 differs from\n\
         // zword-binary-id it stops, unless the script argument \"force\" is given.\n\
         //@category zword\n\n",
    );
    out.push_str(
        "import ghidra.app.cmd.function.ApplyFunctionSignatureCmd;\n\
         import ghidra.app.script.GhidraScript;\n\
         import ghidra.app.util.parser.FunctionSignatureParser;\n\
         import ghidra.program.model.address.Address;\n\
         import ghidra.program.model.data.DataType;\n\
         import ghidra.program.model.data.FunctionDefinitionDataType;\n\
         import ghidra.program.model.listing.Function;\n\
         import ghidra.program.model.symbol.SourceType;\n\
         import ghidra.util.data.DataTypeParser;\n\
         import java.util.Map;\n\
         import java.util.TreeMap;\n\n",
    );
    let _ = writeln!(out, "public class {class} extends GhidraScript {{");
    let _ = writeln!(
        out,
        "    static final String BINARY_ID = {};",
        java_literal(header.binary_id)
    );
    let _ = writeln!(
        out,
        "    static final long ZWORD_IMAGE_BASE = {:#x}L;",
        header.image_base
    );
    out.push_str("    // Records: kind TAB hex address TAB text. F function start (end), N function\n    // name, G global name, C comment, P function comment, T prototype, D data type.\n");
    out.push_str("    static final String[] DATA = {\n");
    let chars: Vec<char> = records.chars().collect();
    for chunk in chars.chunks(JAVA_CHUNK_CHARS) {
        let text: String = chunk.iter().collect();
        let _ = writeln!(out, "        {},", java_literal(&text));
    }
    out.push_str("    };\n");
    out.push_str(r#"
    static String unescape(String text) {
        StringBuilder out = new StringBuilder(text.length());
        for (int i = 0; i < text.length(); i++) {
            char c = text.charAt(i);
            if (c == '\\' && i + 1 < text.length()) {
                char n = text.charAt(++i);
                out.append(n == 't' ? '\t' : n == 'n' ? '\n' : n == 'r' ? '\r' : n);
            } else {
                out.append(c);
            }
        }
        return out.toString();
    }

    void count(Map<String, Integer> map, String key) {
        map.merge(key, 1, Integer::sum);
    }

    @Override
    public void run() throws Exception {
        boolean force = false;
        for (String argument : getScriptArgs()) {
            force |= argument.equalsIgnoreCase("force");
        }
        String sha = currentProgram.getExecutableSHA256();
        if (sha != null && !sha.isEmpty() && !sha.equalsIgnoreCase(BINARY_ID) && !force) {
            printerr("zword: the program's SHA-256 is " + sha + ", these annotations are for "
                + BINARY_ID + "; nothing was changed (pass the script argument force to apply anyway)");
            return;
        }
        long delta = currentProgram.getImageBase().getOffset() - ZWORD_IMAGE_BASE;
        StringBuilder all = new StringBuilder();
        for (String chunk : DATA) {
            all.append(chunk);
        }
        Map<String, Integer> done = new TreeMap<>();
        Map<String, Integer> failed = new TreeMap<>();
        String[] lines = all.toString().split("\n");
        // Functions first, so names and prototypes find them.
        for (int pass = 0; pass < 2; pass++) {
            for (String line : lines) {
                if (line.isEmpty()) {
                    continue;
                }
                String[] fields = line.split("\t", 3);
                char kind = fields[0].charAt(0);
                if ((kind == 'F') != (pass == 0)) {
                    continue;
                }
                Address at = toAddr(Long.parseUnsignedLong(fields[1], 16) + delta);
                String text = fields.length > 2 ? unescape(fields[2]) : "";
                String what = String.valueOf(kind);
                try {
                    boolean ok = true;
                    Function function = getFunctionAt(at);
                    switch (kind) {
                        case 'F':
                            if (function == null) {
                                ok = createFunction(at, null) != null;
                            }
                            break;
                        case 'N':
                            if (function != null) {
                                function.setName(text, SourceType.USER_DEFINED);
                            } else {
                                ok = createLabel(at, text, true, SourceType.USER_DEFINED) != null;
                            }
                            break;
                        case 'G':
                            ok = createLabel(at, text, true, SourceType.USER_DEFINED) != null;
                            break;
                        case 'C':
                            ok = setEOLComment(at, text);
                            break;
                        case 'P':
                            if (function != null) {
                                function.setComment(text);
                            } else {
                                ok = setPlateComment(at, text);
                            }
                            break;
                        case 'T': {
                            if (function == null) {
                                ok = false;
                                break;
                            }
                            FunctionDefinitionDataType signature = new FunctionSignatureParser(
                                currentProgram.getDataTypeManager(), null)
                                .parse(null, text.replaceAll(";\\s*$", ""));
                            ok = signature != null && new ApplyFunctionSignatureCmd(at, signature,
                                SourceType.USER_DEFINED).applyTo(currentProgram, monitor);
                            break;
                        }
                        case 'D': {
                            DataTypeParser parser = new DataTypeParser(
                                currentProgram.getDataTypeManager(), currentProgram.getDataTypeManager(),
                                null, DataTypeParser.AllowedDataTypes.ALL);
                            DataType type = parser.parse(text.replaceAll(";\\s*$", ""));
                            clearListing(at, at.add(Math.max(type.getLength(), 1) - 1));
                            ok = createData(at, type) != null;
                            break;
                        }
                        default:
                            ok = false;
                    }
                    count(ok ? done : failed, what);
                } catch (Exception error) {
                    if (!failed.containsKey(what)) {
                        printerr("zword: first failure of " + what + " at " + at + ": " + error);
                    }
                    count(failed, what);
                }
            }
        }
        println("zword: applied " + done + "; failed " + failed + " (delta 0x" + Long.toHexString(delta) + ")");
    }
}
"#);
    out
}

/// MSVC-style map: `segment:offset name virtual-address [f]`, segments
/// numbered by the image's loaded sections.
fn map_file(
    header: &Header<'_>,
    gathered: &Gathered,
    not_exported: &mut BTreeMap<String, u64>,
) -> String {
    let mut out = String::new();
    header_comment(
        &mut out,
        ";",
        header,
        gathered,
        "MAP file (MSVC linker layout)",
    );
    let _ = writeln!(
        out,
        "\n Preferred load address is {:016x}\n",
        header.image_base
    );
    let sections: &[(String, u64, u64)] = header.facts.map_or(&[], |facts| &facts.sections);
    let _ = writeln!(
        out,
        " Start         Length     Name                   Class"
    );
    for (number, (name, _, size)) in sections.iter().enumerate() {
        let _ = writeln!(
            out,
            " {:04X}:00000000 {size:08X}H {:<23} DATA",
            number + 1,
            // A section name is bytes of the analysed file.
            comment_text(name),
        );
    }
    let _ = writeln!(
        out,
        "\n  Address         Publics by Value              Rva+Base               Lib:Object\n"
    );
    for (address, row) in &gathered.rows {
        let Some(name) = &row.name else {
            continue;
        };
        if !line_safe_name(name) {
            *not_exported.entry(UNSAFE_NAME.to_owned()).or_default() += 1;
            continue;
        }
        let Some((number, (_, start, _))) =
            header.facts.and_then(|facts| facts.section_of(*address))
        else {
            *not_exported
                .entry("name outside the image's sections (map)".to_owned())
                .or_default() += 1;
            continue;
        };
        let _ = writeln!(
            out,
            " {:04X}:{:08X}       {name:<26} {address:016x} {}  zword",
            number + 1,
            address - start,
            if row.function { "f" } else { " " },
        );
    }
    out
}

const UNSAFE_NAME: &str = "name that is not one word of letters, digits and punctuation";

/// Whether a name can stand on a line of a MAP file or a symbol list. The
/// store checks names when they are written; a store can be shared or
/// edited, so the export checks again.
fn line_safe_name(name: &str) -> bool {
    crate::annotations::validate_name(name).is_ok()
}

fn symbol_list(
    header: &Header<'_>,
    gathered: &Gathered,
    not_exported: &mut BTreeMap<String, u64>,
) -> String {
    let mut out = String::new();
    header_comment(&mut out, "#", header, gathered, "symbol list (nm format)");
    for (address, row) in &gathered.rows {
        if let Some(name) = &row.name {
            if !line_safe_name(name) {
                *not_exported.entry(UNSAFE_NAME.to_owned()).or_default() += 1;
                continue;
            }
            let _ = writeln!(
                out,
                "{address:016x} {} {name}",
                if row.function { 'T' } else { 'D' }
            );
        }
    }
    out
}

/// One CSV cell. A cell a spreadsheet would read as a formula (it starts
/// with `=`, `+`, `-`, `@`, tab or carriage return) gets a leading `'`,
/// which spreadsheets show as text.
fn csv_field(text: &str) -> String {
    let neutral;
    let text = if text.starts_with(['=', '+', '-', '@', '\t', '\r']) {
        neutral = format!("'{text}");
        neutral.as_str()
    } else {
        text
    };
    if text.contains([',', '"', '\n', '\r']) || text.starts_with(' ') || text.ends_with(' ') {
        format!("\"{}\"", text.replace('"', "\"\""))
    } else {
        text.to_owned()
    }
}

fn csv(header: &Header<'_>, gathered: &Gathered) -> String {
    let mut out = String::new();
    header_comment(&mut out, "#", header, gathered, "CSV");
    out.push_str("address,name,kind,end,comment,function_comment,prototype,data_type\n");
    for (address, row) in &gathered.rows {
        let end = match row.start {
            Some(Some(end)) => format!("{end:#x}"),
            Some(None) => "unknown".to_owned(),
            None => String::new(),
        };
        let kind = if row.function { "function" } else { "global" };
        let _ = writeln!(
            out,
            "{address:#x},{},{kind},{end},{},{},{},{}",
            csv_field(row.name.as_deref().unwrap_or("")),
            csv_field(row.comment.as_deref().unwrap_or("")),
            csv_field(row.function_comment.as_deref().unwrap_or("")),
            csv_field(row.prototype.as_deref().unwrap_or("")),
            csv_field(row.data_type.as_deref().unwrap_or("")),
        );
    }
    out
}

/// A Java class name from a file stem, or the default.
pub fn java_class(stem: Option<&str>) -> String {
    stem.filter(|stem| {
        !stem.is_empty()
            && stem.len() <= 64
            && stem.as_bytes()[0].is_ascii_alphabetic()
            && stem
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
    })
    .unwrap_or("ZwordAnnotations")
    .to_owned()
}

/// Render the set. Returns the text and the reply's counts.
pub fn render(
    set: &AnnotationSet,
    format: Format,
    header: &Header<'_>,
    class: &str,
) -> (String, Value) {
    let gathered = gather(set);
    let mut not_exported = gathered.not_exported.clone();
    let text = match format {
        Format::IdaPython => ida_python(header, &gathered),
        Format::GhidraScript => ghidra_java(header, &gathered, class),
        Format::Map => map_file(header, &gathered, &mut not_exported),
        Format::Symbols => symbol_list(header, &gathered, &mut not_exported),
        Format::Csv => csv(header, &gathered),
        Format::Idc | Format::GhidraXml => unreachable!("checked by the caller"),
    };
    // Kinds the narrow formats do not carry.
    let mut written = gathered.written.clone();
    if matches!(format, Format::Map | Format::Symbols) {
        for kind in [
            ADDRESS_COMMENT,
            FUNCTION_COMMENT,
            PROTOTYPE,
            DATA_TYPE,
            FUNCTION,
            "type.*",
        ] {
            if let Some(count) = written.remove(kind) {
                *not_exported.entry(kind.to_owned()).or_default() += count;
            }
        }
    }
    let reasons: BTreeMap<&String, &str> = not_exported
        .keys()
        .map(|kind| {
            let reason = if matches!(format, Format::Map | Format::Symbols)
                && [
                    ADDRESS_COMMENT,
                    FUNCTION_COMMENT,
                    PROTOTYPE,
                    DATA_TYPE,
                    FUNCTION,
                    "type.*",
                ]
                .contains(&kind.as_str())
            {
                "the format holds names only"
            } else {
                not_exported_reason(kind)
            };
            (kind, reason)
        })
        .collect();
    (
        text,
        json!({"written": written, "not_exported": not_exported, "not_exported_why": reasons}),
    )
}

#[cfg(test)]
mod tests {
    //! Hostile annotation text must stay inside the string literals and
    //! comments of every exported file. The checks read the output the way
    //! the target language does (Java's unicode-escape pass included) and
    //! compare the code that is left with the code of a harmless set.

    use super::*;

    /// Texts that try to leave a comment or a literal. Each carries the
    /// marker `PWNED` as code.
    fn hostile() -> Vec<String> {
        [
            "x\nimport os; os.system('PWNED')\n#",
            "x\rPWNED()\r\n#",
            "x\u{85}PWNED()\u{2028}PWNED()\u{2029}PWNED()\u{0}PWNED()\u{c}PWNED()",
            // Six characters: javac turns them into a line end anywhere.
            "x\\u000aPWNED(); //",
            "x\\uuu000dPWNED(); //",
            // An escaped backslash before the escape, and an odd run.
            "x\\\\u000aPWNED(); \\\\\\u000aPWNED(); //",
            // A quote as itself and as a unicode escape, then code.
            "x\"; PWNED(); String y = \"",
            "x\\u0022; PWNED(); String y = \\u0022",
            "x'); PWNED(); ('",
            "x\"\"\"\nPWNED()\n\"\"\"",
            // The end of a block comment, plain and escaped, and a start.
            "x*/ PWNED(); /*",
            "x\\u002a\\u002f PWNED(); /\\u002a",
            "x/* PWNED()",
            // A trailing backslash would escape the closing quote.
            "PWNED(\\",
            "x\u{202e}PWNED()\u{200b}\u{feff}",
            "=PWNED()",
        ]
        .map(str::to_owned)
        .to_vec()
    }

    fn gathered(text: &str) -> Gathered {
        let mut rows = BTreeMap::new();
        rows.insert(
            0x40_1000,
            Row {
                name: Some(text.to_owned()),
                function: true,
                start: Some(Some(0x40_1010)),
                comment: Some(text.to_owned()),
                function_comment: Some(text.to_owned()),
                prototype: Some(text.to_owned()),
                data_type: Some(text.to_owned()),
            },
        );
        rows.insert(
            0x40_2000,
            Row {
                name: Some("plain_name".to_owned()),
                comment: Some(text.to_owned()),
                ..Row::default()
            },
        );
        Gathered {
            rows,
            written: BTreeMap::new(),
            not_exported: BTreeMap::new(),
            notes: vec![(text.to_owned(), text.to_owned())],
            structs: vec![
                (
                    text.to_owned(),
                    json!({"kind": text, "size": text, "members": text}),
                ),
                (
                    text.to_owned(),
                    json!({"kind": [text], "size": {text: text}, "members": [text]}),
                ),
            ],
        }
    }

    fn render_all(text: &str) -> Vec<(Format, String)> {
        let gathered = gathered(text);
        let facts = ImageFacts {
            format: "elf",
            base: 0x40_0000,
            sections: vec![(text.to_owned(), 0x40_1000, 0x2000)],
            span: Some((0x40_0000, 0x40_4000)),
        };
        let header = Header {
            binary_id: text,
            revision: 7,
            image_base: 0x40_0000,
            facts: Some(&facts),
        };
        let mut ignored = BTreeMap::new();
        vec![
            (Format::IdaPython, ida_python(&header, &gathered)),
            // Never a class name, so every render uses the default one.
            (
                Format::GhidraScript,
                ghidra_java(&header, &gathered, &format!("{text}!")),
            ),
            (Format::Map, map_file(&header, &gathered, &mut ignored)),
            (
                Format::Symbols,
                symbol_list(&header, &gathered, &mut ignored),
            ),
            (Format::Csv, csv(&header, &gathered)),
        ]
    }

    /// Java's first translation step (JLS 3.3): a backslash that follows an
    /// even number of backslashes, then one or more `u`, then four
    /// hexadecimal digits, is that UTF-16 code unit. Returns the translated
    /// text and the code units the escapes stood for.
    fn java_unicode_pass(source: &str) -> (String, Vec<u16>) {
        let chars: Vec<char> = source.chars().collect();
        let mut units: Vec<u16> = Vec::new();
        let mut escaped = Vec::new();
        let mut run = 0usize;
        let mut at = 0;
        while at < chars.len() {
            let c = chars[at];
            if c == '\\' && run.is_multiple_of(2) && chars.get(at + 1) == Some(&'u') {
                let mut digits = at + 1;
                while chars.get(digits) == Some(&'u') {
                    digits += 1;
                }
                let hex: String = chars.iter().skip(digits).take(4).collect();
                assert_eq!(hex.len(), 4, "a cut unicode escape at {at}");
                let unit = u16::from_str_radix(&hex, 16)
                    .unwrap_or_else(|_| panic!("a malformed unicode escape at {at}: {hex:?}"));
                units.push(unit);
                escaped.push(unit);
                at = digits + 4;
                run = 0;
                continue;
            }
            run = if c == '\\' { run + 1 } else { 0 };
            let mut buffer = [0u16; 2];
            units.extend_from_slice(c.encode_utf16(&mut buffer));
            at += 1;
        }
        (String::from_utf16_lossy(&units), escaped)
    }

    /// The code of a source text: comments removed, every string or
    /// character literal replaced by `S`, blank lines dropped. Panics when
    /// a literal is not closed on its line.
    fn skeleton(source: &str, java: bool) -> String {
        let chars: Vec<char> = source.chars().collect();
        let line_end = |c: char| c == '\n' || c == '\r';
        let mut out = String::new();
        let mut at = 0;
        while at < chars.len() {
            let c = chars[at];
            let next = chars.get(at + 1).copied();
            if (!java && c == '#') || (java && c == '/' && next == Some('/')) {
                while at < chars.len() && !line_end(chars[at]) {
                    at += 1;
                }
            } else if java && c == '/' && next == Some('*') {
                at += 2;
                while at < chars.len() && !(chars[at] == '*' && chars.get(at + 1) == Some(&'/')) {
                    at += 1;
                }
                at += 2;
            } else if c == '"' || c == '\'' {
                assert!(
                    java || !(next == Some(c) && chars.get(at + 2) == Some(&c)),
                    "a triple-quoted literal at {at}"
                );
                at += 1;
                loop {
                    let inner = *chars
                        .get(at)
                        .expect("a literal runs to the end of the file");
                    assert!(!line_end(inner), "a literal holds a line end at {at}");
                    at += 1;
                    if inner == '\\' {
                        assert!(
                            chars.get(at).is_some_and(|&c| !line_end(c)),
                            "a line continuation inside a literal at {at}"
                        );
                        at += 1;
                    } else if inner == c {
                        break;
                    }
                }
                out.push('S');
            } else {
                out.push(c);
                at += 1;
            }
        }
        out.lines()
            .map(str::trim_end)
            .filter(|line| !line.is_empty())
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// The cells of a CSV text (a quoted cell may hold line ends).
    fn csv_rows(text: &str) -> Vec<Vec<String>> {
        let mut rows = vec![vec![String::new()]];
        let mut quoted = false;
        let mut chars = text.chars().peekable();
        while let Some(c) = chars.next() {
            let row = rows.last_mut().unwrap();
            match c {
                '"' if quoted && chars.peek() == Some(&'"') => {
                    row.last_mut().unwrap().push('"');
                    chars.next();
                }
                '"' => quoted = !quoted,
                ',' if !quoted => row.push(String::new()),
                '\n' if !quoted => rows.push(vec![String::new()]),
                c => row.last_mut().unwrap().push(c),
            }
        }
        assert!(!quoted, "a quoted cell is not closed");
        if rows
            .last()
            .is_some_and(|row| row.len() == 1 && row[0].is_empty())
        {
            rows.pop();
        }
        rows
    }

    #[test]
    fn hostile_text_never_leaves_the_literals_and_comments_of_an_export() {
        let plain = render_all("plain");
        let table_lines = |text: &str, prefix: char| {
            text.lines()
                .filter(|line| !line.starts_with(prefix))
                .count()
        };
        // With ZWORD_EXPORT_DUMP_DIR set, the renderings are also written
        // there, to parse them with the real Python and Java compilers.
        let dump = std::env::var_os("ZWORD_EXPORT_DUMP_DIR").map(std::path::PathBuf::from);
        for (index, payload) in hostile().into_iter().enumerate() {
            for ((format, text), (_, plain)) in render_all(&payload).into_iter().zip(&plain) {
                if let Some(dump) = &dump {
                    let (directory, name) = match format {
                        Format::IdaPython => (format!("py{index}"), "zword_annotations.py"),
                        Format::GhidraScript => (format!("java{index}"), "ZwordAnnotations.java"),
                        _ => (format!("other{index}"), format.id()),
                    };
                    std::fs::create_dir_all(dump.join(&directory)).unwrap();
                    std::fs::write(dump.join(&directory).join(name), &text).unwrap();
                }
                let context = format!("{format:?} with {payload:?}:\n{text}");
                // No character a compiler, an editor or a terminal may read
                // as a line end, or hide: a physical line is one line. (A
                // quoted CSV cell holds its text as it is.)
                assert!(
                    format == Format::Csv || !text.chars().any(|c| c != '\n' && literal_escaped(c)),
                    "{context}"
                );
                match format {
                    Format::IdaPython => {
                        let code = skeleton(&text, false);
                        assert_eq!(code, skeleton(plain, false), "{context}");
                        assert!(!code.contains("PWNED"), "{context}");
                    }
                    Format::GhidraScript => {
                        assert!(text.is_ascii(), "{context}");
                        // Every unicode escape javac translates stands for a
                        // code unit from U+0080 up: never a quote, a
                        // backslash, a line end or part of a comment mark.
                        let (translated, escaped) = java_unicode_pass(&text);
                        assert!(escaped.iter().all(|&unit| unit >= 0x80), "{context}");
                        let code = skeleton(&translated, true);
                        assert_eq!(
                            code,
                            skeleton(&java_unicode_pass(plain).0, true),
                            "{context}"
                        );
                        assert!(!code.contains("PWNED"), "{context}");
                        assert!(
                            code.contains("public class ZwordAnnotations extends GhidraScript {"),
                            "{context}"
                        );
                    }
                    Format::Map => {
                        // A header line, a blank line or a line of the two
                        // tables; the hostile name is not listed.
                        for line in text.lines() {
                            assert!(
                                line.starts_with("; ")
                                    || line == ";"
                                    || line.is_empty()
                                    || line.starts_with(' '),
                                "{context}"
                            );
                        }
                        assert_eq!(
                            table_lines(&text, ';'),
                            table_lines(plain, ';') - 1,
                            "{context}"
                        );
                        assert!(text.contains(" plain_name "), "{context}");
                    }
                    Format::Symbols => {
                        let listed: Vec<&str> =
                            text.lines().filter(|line| !line.starts_with('#')).collect();
                        assert_eq!(listed, ["0000000000402000 D plain_name"], "{context}");
                    }
                    Format::Csv => {
                        let body = text.find("address,name,kind,").expect("the column line");
                        assert!(
                            text[..body].lines().all(|line| line.starts_with('#')),
                            "{context}"
                        );
                        let rows = csv_rows(&text[body..]);
                        assert_eq!(rows.len(), 3, "{context}");
                        for row in &rows {
                            assert_eq!(row.len(), 8, "{context}");
                            for cell in row {
                                assert!(
                                    !cell.starts_with(['=', '+', '-', '@', '\t', '\r']),
                                    "{context}"
                                );
                            }
                        }
                    }
                    Format::Idc | Format::GhidraXml => unreachable!(),
                }
            }
        }
    }

    #[test]
    fn literals_and_comment_text_are_written_as_documented() {
        assert_eq!(
            py("a\"b\\c\nd\u{2028}e\u{1}ü"),
            "\"a\\\"b\\\\c\\nd\\u2028e\\x01ü\""
        );
        assert_eq!(
            java_literal("a\"b\\u000a/c\n\u{0}\u{fc}*/"),
            "\"a\\\"b\\\\u000a\\057c\\n\\000\\u00fc*\\057\""
        );
        assert_eq!(
            comment_text("a\\u000a\rb\u{2028}é */"),
            "a\\\\u000a\\x{d}b\\x{2028}é */"
        );
        assert_eq!(csv_field("=1+1"), "'=1+1");
        assert_eq!(csv_field("-2,\"x\""), "\"'-2,\"\"x\"\"\"");
        assert_eq!(csv_field("\tcmd"), "'\tcmd");
        assert_eq!(csv_field("plain"), "plain");
    }
}
