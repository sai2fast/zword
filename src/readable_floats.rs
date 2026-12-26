//! Read-time spelling of x86 scalar floating-point arithmetic, for a
//! `decompile` that asks for it (`readable_floats`).
//!
//! Stored pseudocode is never rewritten: it prints an SSE instruction as an
//! intrinsic that names the MXCSR input and the whole XMM register. Here the
//! text of one answer shows the value of the register's low lane instead.
//! Lines are never added or removed.
//!
//! - `v3 = __x86_float_bits32_multiply__xmm6(mxcsr=mxcsr, xmm6=v1,
//!   src=*(uint32_t*)0x1000)` prints as `v3 = v1 * 0.45f /* 0x1000 */`: the
//!   four operations, the square root, MIN and MAX with their operand rule,
//!   and the conversions from a signed integer.
//! - A constant is read from a segment mapped without write access. Its
//!   address stays in a comment.
//! - An operand that is neither a register, a constant nor a load keeps its
//!   text in `zw_as_float` or `zw_as_double` (`include/zword.h`), because
//!   its bits are read as a number.
//! - `__x86_cond_a(v4)` keeps its text and gets the comparison that set `v4`
//!   as a comment, with what an unordered result gives.
//!
//! A call with another MXCSR input or a visible exception flag, a packed
//! operation and a conversion to an integer keep their intrinsic.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Value, json};

use crate::{image::Image, onecall::Session};

const CALL: &str = "__x86_float_bits";
const CONDITION: &str = "__x86_cond_";
/// The longest pair of operands MIN and MAX print twice.
const MAX_REPEATED: usize = 64;

const NOTE: &str = "XMM arithmetic is shown as the value of the register's low lane. The register \
    keeps its other lanes, and rounding follows MXCSR. The stored pseudocode keeps the intrinsics: \
    leave out readable_floats to see them.";

/// Rewrite the pseudocode text of a `decompile` answer. An answer of line
/// records is left as it is.
pub fn apply(session: &Session<'_>, answer: &mut Value) {
    let Some(text) = answer["pseudocode"].as_str() else {
        return;
    };
    let constant = |address, bits| {
        let (_, image) = session.image().ok()?.as_ref().ok()?;
        read_only_bits(image, address, bits)
    };
    let (shown, count) = rewrite(text, &constant);
    if count > 0 {
        answer["pseudocode"] = json!(shown);
    }
    answer["readable_floats"] = json!({ "rewritten": count, "note": NOTE });
}

/// The `bits` stored at `address`, when no segment maps it writable.
fn read_only_bits(image: &Image, address: u64, bits: u16) -> Option<u64> {
    let size = usize::from(bits / 8);
    let (index, delta) = image
        .info
        .segments
        .iter()
        .enumerate()
        .find_map(|(index, segment)| {
            let delta = address.checked_sub(segment.address)?;
            (delta < segment.memory_size && !segment.writable).then_some((index, delta))
        })?;
    let bytes = image.read_data_chunk(index, delta, size).ok()?;
    let mut word = [0; 8];
    word[..size].copy_from_slice(bytes.get(..size)?);
    Some(u64::from_le_bytes(word))
}

fn rewrite(text: &str, constant: &dyn Fn(u64, u16) -> Option<u64>) -> (String, usize) {
    if !text.contains(CALL) {
        return (text.to_owned(), 0);
    }
    let page = Page::read(text, constant);
    let mut out = String::with_capacity(text.len());
    let mut count = 0;
    for line in text.split_inclusive('\n') {
        let mut last = 0;
        for (at, byte, _) in code(line) {
            if byte != b'_' || at < last || !name_before(&line[..at]).is_empty() {
                continue;
            }
            let Some((start, end, shown)) = page.replacement(line, at) else {
                continue;
            };
            out.push_str(&line[last..start]);
            out.push_str(&shown);
            last = end;
            count += 1;
        }
        out.push_str(&line[last..]);
    }
    (out, count)
}

/// What the text of one answer says about its names.
struct Page<'a> {
    /// Names that hold a whole XMM register.
    registers: BTreeSet<&'a str>,
    words: BTreeSet<&'a str>,
    quadwords: BTreeSet<&'a str>,
    /// The operands of the one comparison that sets each flags name.
    comparisons: BTreeMap<&'a str, (String, String)>,
    constant: &'a dyn Fn(u64, u16) -> Option<u64>,
}

impl<'a> Page<'a> {
    fn read(text: &'a str, constant: &'a dyn Fn(u64, u16) -> Option<u64>) -> Self {
        let mut page = Self {
            registers: declared(text, "uint128_t"),
            words: declared(text, "uint32_t"),
            quadwords: declared(text, "uint64_t"),
            comparisons: BTreeMap::new(),
            constant,
        };
        let assignments = || {
            text.lines().filter_map(|line| {
                let (target, value) = line.split_once(" = ")?;
                Some((assigned_name(target)?, value))
            })
        };
        // A later page does not show the declarations.
        for (target, value) in assignments() {
            let callee = name_at(value);
            if callee == "__result_xmm0" || callee.starts_with(CALL) && callee.contains("__xmm") {
                page.registers.insert(target);
            }
        }
        let flags = declared(text, "flags_t");
        let mut set_again = BTreeSet::new();
        for (target, value) in assignments() {
            if !flags.contains(target) {
                continue;
            }
            let operands = Call::read(value).and_then(|call| page.compared(&call));
            match operands {
                Some(operands) if !page.comparisons.contains_key(target) => {
                    page.comparisons.insert(target, operands);
                }
                _ => {
                    set_again.insert(target);
                }
            }
        }
        page.comparisons
            .retain(|target, _| !set_again.contains(target));
        page
    }

    /// The range of `line` that the intrinsic at `at` takes, and its text.
    fn replacement(&self, line: &str, at: usize) -> Option<(usize, usize, String)> {
        let text = &line[at..];
        if let Some(rest) = text.strip_prefix(CONDITION) {
            let code = name_at(rest);
            let flags = name_at(rest[code.len()..].strip_prefix('(')?);
            let end = CONDITION.len() + code.len() + 1 + flags.len();
            if !text[end..].starts_with(')') {
                return None;
            }
            let (left, right) = self.comparisons.get(flags)?;
            let shown = condition(code, left, right)?;
            let end = at + end + 1;
            return Some((end, end, format!(" /* {shown} */")));
        }
        let call = Call::read(text)?;
        let end = at + call.end;
        let before = &line[..at];
        // The label of an argument or a result says how its bits are read.
        let (label, cast) = if call.width == 32 {
            ("/*float*/ ", "(uint32_t)")
        } else {
            ("/*double*/ ", "(uint64_t)")
        };
        let start = if before
            .strip_suffix(cast)
            .is_some_and(|before| before.ends_with(label))
        {
            at - cast.len()
        } else if before
            .strip_suffix(" = ")
            .is_some_and(|target| assigned_name(target).is_some())
            && line[end..].starts_with(';')
        {
            at
        } else {
            return None;
        };
        Some((start, end, self.expression(&call)?))
    }

    fn expression(&self, call: &Call<'_>) -> Option<String> {
        let binary = |operator: &str| {
            let left = self.operand(call.left?, call.width, true);
            let source = self.operand(call.source, call.width, true);
            Some(format!("{left} {operator} {source}"))
        };
        let (real, root) = if call.width == 32 {
            ("float", "sqrtf")
        } else {
            ("double", "sqrt")
        };
        match call.operation {
            "add" => binary("+"),
            "subtract" => binary("-"),
            "multiply" => binary("*"),
            "divide" => binary("/"),
            "minimum" | "maximum" => {
                // The source when the operands are unordered or both zero.
                let left = self.operand(call.left?, call.width, true);
                let source = self.operand(call.source, call.width, true);
                let operator = if call.operation == "minimum" {
                    "<"
                } else {
                    ">"
                };
                (left.len() + source.len() <= MAX_REPEATED)
                    .then(|| format!("{left} {operator} {source} ? {left} : {source}"))
            }
            "square_root" => Some(format!(
                "{root}({})",
                self.operand(call.source, call.width, true)
            )),
            "integer_bits32_from_signed" => {
                Some(format!("({real})(int32_t){}", grouped(call.source)))
            }
            "integer_bits64_from_signed" => {
                Some(format!("({real})(int64_t){}", grouped(call.source)))
            }
            // MSVC converts one integer with the packed instruction: the
            // source is that integer, extended to the register.
            "integer_bits32_packed_from_signed" => {
                let source = without_cast(call.source, "uint128_t")?;
                (!self.registers.contains(source)).then(|| format!("({real})(int32_t){source}"))
            }
            _ => None,
        }
    }

    fn compared(&self, call: &Call<'_>) -> Option<(String, String)> {
        if !matches!(call.operation, "compare_ordered" | "compare_unordered") {
            return None;
        }
        let left = self.operand(call.left?, call.width, false);
        let source = self.operand(call.source, call.width, false);
        // They print inside a comment.
        (!left.contains("*/") && !source.contains("*/")).then_some((left, source))
    }

    /// The low lane `text` gives. `cite` adds the address of a constant.
    fn operand(&self, text: &str, width: u16, cite: bool) -> String {
        let (lane, real, convert, names) = if width == 32 {
            ("uint32_t", "float", "zw_as_float", &self.words)
        } else {
            ("uint64_t", "double", "zw_as_double", &self.quadwords)
        };
        let value = without_cast(text, "uint128_t").unwrap_or(text);
        let low = without_cast(value, lane).unwrap_or(value);
        let constant = |address, shown: &str| {
            let number = literal((self.constant)(address, width)?, width)?;
            Some(if cite {
                format!("{number} /* {shown} */")
            } else {
                number
            })
        };
        let load = low
            .strip_prefix("*(")
            .and_then(|rest| rest.strip_prefix(lane))
            .and_then(|rest| rest.strip_prefix("*)"))
            .filter(|place| is_unit(place));
        let shown = if let Some(place) = load {
            integer(place)
                .and_then(|address| constant(address, place))
                .or_else(|| Some(format!("*({real}*){place}")))
        } else if let Some(bits) = integer(low) {
            literal(bits, width)
        } else if self.registers.contains(low) {
            Some(low.to_owned())
        } else {
            low.strip_prefix("g_")
                .filter(|_| names.contains(low))
                .and_then(|digits| u64::from_str_radix(digits, 16).ok())
                .and_then(|address| constant(address, low))
        };
        shown.unwrap_or_else(|| format!("{convert}({value})"))
    }
}

/// One `__x86_float_bits<width>_<operation>__<result>(mxcsr=mxcsr, ..)`.
struct Call<'a> {
    width: u16,
    operation: &'a str,
    /// The register operand, when the instruction reads one.
    left: Option<&'a str>,
    source: &'a str,
    /// The length of the call.
    end: usize,
}

impl<'a> Call<'a> {
    fn read(text: &'a str) -> Option<Self> {
        let name = name_at(text);
        let rest = name.strip_prefix(CALL)?;
        let (width, rest) = match rest.strip_prefix("32_") {
            Some(rest) => (32, rest),
            None => (64, rest.strip_prefix("64_")?),
        };
        let (operation, _) = rest.rsplit_once("__")?;
        let list = &text[name.len()..];
        if !list.starts_with('(') {
            return None;
        }
        let (close, ..) = code(list).find(|&(_, byte, depth)| byte == b')' && depth == 1)?;
        let mut left = None;
        let mut source = None;
        for argument in arguments(&list[1..close]) {
            match argument.split_once('=')? {
                ("mxcsr", "mxcsr") => {}
                ("src", value) => source = Some(value),
                (register, value) if register.starts_with("xmm") => left = Some(value),
                _ => return None,
            }
        }
        Some(Self {
            width,
            operation,
            left,
            source: source?,
            end: name.len() + close + 1,
        })
    }
}

/// What a condition of the flags of `left` compared with `right` says. The
/// comparison sets ZF, PF and CF when the operands are unordered.
fn condition(code: &str, left: &str, right: &str) -> Option<String> {
    Some(match code {
        "a" => format!("{left} > {right}"),
        "ae" => format!("{left} >= {right}"),
        "b" => format!("!({left} >= {right})"),
        "be" => format!("!({left} > {right})"),
        "e" => format!("!({left} < {right} || {left} > {right})"),
        "ne" => format!("{left} < {right} || {left} > {right}"),
        "p" => format!("isnan({left}) || isnan({right})"),
        "np" => format!("!(isnan({left}) || isnan({right}))"),
        _ => return None,
    })
}

/// A finite number of `width` bits as a C literal that reads back the same.
fn literal(bits: u64, width: u16) -> Option<String> {
    if width == 32 {
        let value = f32::from_bits(u32::try_from(bits).ok()?);
        value.is_finite().then(|| format!("{value:?}f"))
    } else {
        let value = f64::from_bits(bits);
        value.is_finite().then(|| format!("{value:?}"))
    }
}

fn integer(text: &str) -> Option<u64> {
    if let Some(digits) = text.strip_prefix("0x") {
        return u64::from_str_radix(digits, 16).ok();
    }
    text.bytes()
        .all(|byte| byte.is_ascii_digit())
        .then(|| text.parse().ok())
        .flatten()
}

/// `text` without a leading `(ty)` that covers all of it.
fn without_cast<'a>(text: &'a str, ty: &str) -> Option<&'a str> {
    text.strip_prefix('(')?
        .strip_prefix(ty)?
        .strip_prefix(')')
        .filter(|rest| is_unit(rest))
}

/// Whether `text` has no operator that binds weaker than a cast. The
/// printer puts spaces around those.
fn is_unit(text: &str) -> bool {
    !text.is_empty() && code(text).all(|(_, byte, depth)| depth > 0 || byte != b' ')
}

fn grouped(text: &str) -> String {
    if is_unit(text) {
        text.to_owned()
    } else {
        format!("({text})")
    }
}

/// The names `text` declares as plain `ty`: `ty a, b;`, `ty a = ..` and
/// parameters.
fn declared<'a>(text: &'a str, ty: &str) -> BTreeSet<&'a str> {
    let mut names = BTreeSet::new();
    for (at, _) in text.match_indices(ty) {
        if !name_before(&text[..at]).is_empty() {
            continue;
        }
        let mut rest = &text[at + ty.len()..];
        let mut separator = " ";
        while let Some(list) = rest.strip_prefix(separator) {
            let name = name_at(list);
            rest = &list[name.len()..];
            if name.is_empty() || !(rest.starts_with([',', ';', ')']) || rest.starts_with(" = ")) {
                break;
            }
            names.insert(name);
            separator = ", ";
        }
    }
    names
}

fn is_name(character: char) -> bool {
    character.is_ascii_alphanumeric() || character == '_'
}

fn name_at(text: &str) -> &str {
    let end = text.find(|c| !is_name(c)).unwrap_or(text.len());
    &text[..end]
}

fn name_before(text: &str) -> &str {
    let start = text.rfind(|c| !is_name(c)).map_or(0, |at| {
        at + text[at..].chars().next().map_or(0, char::len_utf8)
    });
    &text[start..]
}

/// The variable an assignment sets, from the text in front of its ` = `.
/// `None` for a store: `*(uint128_t*)rcx` or `p->field`.
fn assigned_name(target: &str) -> Option<&str> {
    let name = name_before(target);
    let ahead = &target[..target.len() - name.len()];
    (!name.is_empty() && (ahead.is_empty() || ahead.ends_with(' '))).then_some(name)
}

/// Split an argument list at its top-level commas.
fn arguments(text: &str) -> Vec<&str> {
    let mut found = Vec::new();
    let mut start = 0;
    for (at, byte, depth) in code(text) {
        if byte == b',' && depth == 0 {
            found.push(text[start..at].trim());
            start = at + 1;
        }
    }
    found.push(text[start..].trim());
    found
}

/// Every byte of `text` outside comments and string literals, with its
/// index and the parenthesis depth in front of it.
fn code(text: &str) -> impl Iterator<Item = (usize, u8, usize)> {
    let bytes = text.as_bytes();
    let mut at = 0;
    let mut depth = 0_usize;
    std::iter::from_fn(move || {
        loop {
            let byte = *bytes.get(at)?;
            let rest = &bytes[at..];
            if rest.starts_with(b"//") {
                return None;
            }
            if rest.starts_with(b"/*") {
                let close = rest[2..].windows(2).position(|pair| pair == b"*/");
                at += close.map_or(rest.len(), |close| close + 4);
                continue;
            }
            if byte == b'"' {
                at += 1;
                while bytes.get(at).is_some_and(|&byte| byte != b'"') {
                    at += 1 + usize::from(bytes[at] == b'\\');
                }
                at += 1;
                continue;
            }
            let found = (at, byte, depth);
            match byte {
                b'(' => depth += 1,
                b')' => depth = depth.saturating_sub(1),
                _ => {}
            }
            at += 1;
            return Some(found);
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn constant(address: u64, bits: u16) -> Option<u64> {
        match (address, bits) {
            (0x1000, 32) => Some(0x3ee6_6666),
            (0x1004, 32) => Some(0x7f80_0000),
            (0x2000, 64) => Some(0x3ff8_0000_0000_0000),
            _ => None,
        }
    }

    fn shown(text: &str) -> String {
        let (shown, count) = rewrite(text, &constant);
        assert_eq!(shown.lines().count(), text.lines().count());
        assert_eq!(count == 0, shown == text, "{shown}");
        shown
    }

    /// `name = <operation>(mxcsr, xmm6=left, src=source)` after a header
    /// that declares the names, without that header.
    fn assigned(operation: &str, left: &str, source: &str) -> String {
        let header = "uint128_t f(uint128_t xmm6, uint32_t rcx, uint64_t *rdx) {\n    \
            extern uint32_t g_1000, g_3000;\n    uint128_t v1, v2;\n    uint32_t v7 = rcx;\n";
        let left = if left.is_empty() {
            String::new()
        } else {
            format!("xmm6={left}, ")
        };
        let text = format!(
            "{header}    v2 = __x86_float_{operation}__xmm6(mxcsr=mxcsr, {left}src={source});\n"
        );
        shown(&text)[header.len()..].trim().to_owned()
    }

    #[test]
    fn arithmetic_prints_its_operator_and_its_constants() {
        for (operation, left, source, expected) in [
            (
                "bits32_multiply",
                "v1",
                "*(uint32_t*)0x1000",
                "v1 * 0.45f /* 0x1000 */",
            ),
            (
                "bits64_divide",
                "xmm6",
                "*(uint64_t*)0x2000",
                "xmm6 / 1.5 /* 0x2000 */",
            ),
            ("bits32_add", "v1", "(uint32_t)v1", "v1 + v1"),
            (
                "bits32_subtract",
                "0",
                "*(uint32_t*)(rcx + 0x2c)",
                "0.0f - *(float*)(rcx + 0x2c)",
            ),
            (
                "bits32_add",
                "(uint128_t)g_1000",
                "g_3000",
                "0.45f /* g_1000 */ + zw_as_float(g_3000)",
            ),
            // Bits of an integer, a field and an expression are not numbers.
            (
                "bits32_add",
                "(uint128_t)v7",
                "rdx->field_80",
                "zw_as_float(v7) + zw_as_float(rdx->field_80)",
            ),
            (
                "bits32_multiply",
                "v1",
                "(uint32_t)(v1 & *(uint128_t*)&g_1000)",
                "v1 * zw_as_float((uint32_t)(v1 & *(uint128_t*)&g_1000))",
            ),
            (
                "bits32_multiply",
                "(uint128_t)v7 + v1",
                "(uint32_t)v1",
                "zw_as_float((uint128_t)v7 + v1) * v1",
            ),
            // An infinity has no literal.
            (
                "bits32_add",
                "v1",
                "*(uint32_t*)0x1004",
                "v1 + *(float*)0x1004",
            ),
            (
                "bits32_maximum",
                "v1",
                "(uint32_t)xmm6",
                "v1 > xmm6 ? v1 : xmm6",
            ),
            ("bits32_square_root", "v1", "(uint32_t)v1", "sqrtf(v1)"),
            (
                "bits64_integer_bits64_from_signed",
                "v1",
                "rdx[2] + 1",
                "(double)(int64_t)(rdx[2] + 1)",
            ),
            (
                "bits32_integer_bits32_packed_from_signed",
                "",
                "(uint128_t)rdx[0x19]",
                "(float)(int32_t)rdx[0x19]",
            ),
        ] {
            assert_eq!(
                assigned(operation, left, source),
                format!("v2 = {expected};"),
                "{operation}"
            );
        }
    }

    #[test]
    fn a_labelled_result_or_argument_drops_the_cast_of_its_bits() {
        let call =
            "__x86_float_bits32_multiply__xmm0(mxcsr=mxcsr, xmm0=v1, src=*(uint32_t*)0x1000)";
        let text = format!(
            "    uint128_t v1 = __result_xmm0();\n    f(/*float*/ (uint32_t){call}, 1);\n    \
             return /*float*/ (uint32_t){call};\n"
        );
        assert_eq!(
            shown(&text),
            "    uint128_t v1 = __result_xmm0();\n    f(/*float*/ v1 * 0.45f /* 0x1000 */, 1);\n    \
             return /*float*/ v1 * 0.45f /* 0x1000 */;\n"
        );
    }

    #[test]
    fn what_the_low_lane_does_not_say_keeps_its_intrinsic() {
        let call = |name: &str, list: &str| format!("    v2 = __x86_float_{name}({list});\n");
        for text in [
            // Another control value, and a visible exception flag.
            call("bits32_add__xmm0", "mxcsr=v9, xmm0=v1, src=(uint32_t)v1"),
            call(
                "bits32_add__xmm0__mxcsr_status",
                "mxcsr=mxcsr, mxcsr_status=v8, xmm0=v1, src=(uint32_t)v1",
            ),
            call("bits64_packed_widen__xmm0", "mxcsr=mxcsr, src=(uint64_t)v1"),
            call(
                "bits32_integer_bits32_to_signed_truncate__rax",
                "mxcsr=mxcsr, src=(uint32_t)v1",
            ),
            // More than one integer may be converted.
            call(
                "bits32_integer_bits32_packed_from_signed__xmm0",
                "mxcsr=mxcsr, src=*(uint128_t*)rcx",
            ),
            call("bits32_add__xmm0", "mxcsr=mxcsr, xmm0=v1, src=(uint32_t)v1")
                .replace("v2 = ", "*(uint128_t*)rcx = "),
            call("bits32_add__xmm0", "mxcsr=mxcsr, xmm0=v1").replace(")", ""),
            "    puts(\"v2 = __x86_float_bits32_add__xmm0(mxcsr=mxcsr, xmm0=v1, src=v1);\");\n"
                .to_owned(),
        ] {
            assert_eq!(shown(&text), text);
        }
    }

    #[test]
    fn a_condition_names_the_one_comparison_that_set_its_flags() {
        let compare = |name: &str, left: &str, source: &str| {
            format!(
                "__x86_float_bits32_compare_ordered__flags(mxcsr=mxcsr, {name}={left}, src={source})"
            )
        };
        let first = compare("xmm0", "v1", "*(uint32_t*)0x1000");
        let text = format!(
            "    uint128_t v1 = __result_xmm0();\n    flags_t v5;\n    flags_t v4 = {first};\n    \
             if (!__x86_cond_be(v4)) {{\n    v5 = {first};\n    v5 = {};\n    \
             if (__x86_cond_a(v5)) return;\n    if (__x86_cond_e(v4)) return;\n",
            compare("xmm1", "0", "(uint32_t)v1")
        );
        let shown = shown(&text);
        assert!(shown.contains("if (!__x86_cond_be(v4) /* !(v1 > 0.45f) */) {\n"));
        assert!(shown.contains("(__x86_cond_e(v4) /* !(v1 < 0.45f || v1 > 0.45f) */) return;"));
        // v5 is set twice, and the comparisons keep their text.
        assert!(shown.contains("if (__x86_cond_a(v5)) return;"));
        assert_eq!(shown.matches(&first).count(), 2);
    }
}
