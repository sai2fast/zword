//! x87 values as C expressions (Delphi images).
//!
//! `long double` is the 80-bit format of the x87 registers. With the control
//! word the run-time library sets, every operation rounds to its 64-bit
//! precision, which is C's arithmetic on that type, and a store to 4 or 8
//! bytes rounds as the cast to `float` or `double` does.
//!
//! A number is only given its floating-point type where the text really
//! holds one: a slot the function reads or writes in any other way keeps its
//! integer type, and the number in it is read as `*(double*)&local_24`.

use std::collections::HashMap;

use super::*;
use crate::decompile::hir::{FloatPred, ValueOp};
use crate::ir::{X87Format, X87Op};

/// The names declared with a floating-point type, and that type.
pub(super) type FloatNames = HashMap<String, &'static str>;

fn c_type(format: X87Format) -> &'static str {
    match format {
        X87Format::F32 => "float",
        X87Format::F64 => "double",
        X87Format::F80 => "long double",
        X87Format::I16 => "int16_t",
        X87Format::I32 => "int32_t",
        X87Format::I64 => "int64_t",
    }
}

/// The x87 operation an expression is, with its operands.
pub(super) fn operation(function: &Function, id: ValueId) -> Option<(ValueOp, &[ValueId])> {
    let Op::Intrinsic { name, args } = &function.value(id).op else {
        return None;
    };
    match function.intrinsics.get(*name as usize)? {
        IntrinsicDef::Value {
            op: op @ (ValueOp::X87 { .. } | ValueOp::X87From { .. } | ValueOp::X87To { .. }),
        } => Some((*op, args)),
        _ => None,
    }
}

impl Printer<'_> {
    /// Print an x87 operation. `false` when `id` is none.
    pub(super) fn x87_value(&mut self, line: &mut Line, id: ValueId, min: u8) -> bool {
        let function = self.function;
        let Some((op, args)) = operation(function, id) else {
            return false;
        };
        let value = function.value(id);
        match (op, args) {
            (ValueOp::X87From { format }, &[arg]) => self.x87_number(line, id, format, arg, min),
            // Cut toward zero, as a C cast does.
            (ValueOp::X87To { format }, &[arg])
                if self.tree.var(arg).is_none()
                    && let Some((
                        ValueOp::X87 {
                            op: X87Op::Truncate,
                        },
                        &[number],
                    )) = operation(function, arg) =>
            {
                let parens = UNARY < min;
                if parens {
                    line.text.push('(');
                }
                self.cast(line, id, &format!("uint{}_t", format.bits()));
                self.cast(line, id, c_type(format));
                self.operand(line, number, UNARY);
                if parens {
                    line.text.push(')');
                }
            }
            (ValueOp::X87To { format }, &[arg]) => {
                let (outer, inner) = match format {
                    X87Format::F32 => ("__f32_bits", "(float)"),
                    X87Format::F64 => ("__f64_bits", "(double)"),
                    X87Format::I16 => ("(uint16_t)lrintl", ""),
                    X87Format::I32 => ("(uint32_t)lrintl", ""),
                    _ => ("(uint64_t)llrintl", ""),
                };
                self.token(line, outer, TokenKind::Intrinsic, value.origin, value.basis);
                line.text.push('(');
                line.text.push_str(inner);
                self.operand(line, arg, if inner.is_empty() { TERNARY } else { UNARY });
                line.text.push(')');
            }
            (ValueOp::X87 { op }, &[left, right]) => {
                let (sign, level) = match op {
                    X87Op::Scale => {
                        self.token(
                            line,
                            "ldexpl",
                            TokenKind::Intrinsic,
                            value.origin,
                            value.basis,
                        );
                        line.text.push('(');
                        self.operand(line, left, TERNARY);
                        line.text.push_str(", ");
                        self.cast(line, id, "int32_t");
                        self.operand(line, right, UNARY);
                        line.text.push(')');
                        return true;
                    }
                    X87Op::Add => ("+", ADD),
                    X87Op::Subtract => ("-", ADD),
                    X87Op::Multiply => ("*", MULTIPLY),
                    X87Op::Divide => ("/", MULTIPLY),
                    _ => {
                        self.call_like(line, id, "__x87_compare", args);
                        return true;
                    }
                };
                let parens = level < min;
                if parens {
                    line.text.push('(');
                }
                // C would compute on two numbers of a narrower type in that
                // type.
                if self.narrow_number(left) && self.narrow_number(right) {
                    self.cast(line, id, "long double");
                    self.operand(line, left, UNARY);
                } else {
                    self.operand(line, left, level);
                }
                line.text.push(' ');
                self.token(line, sign, TokenKind::Operator, value.origin, value.basis);
                line.text.push(' ');
                self.operand(line, right, level + 1);
                if parens {
                    line.text.push(')');
                }
            }
            (ValueOp::X87 { op }, &[arg]) => {
                let name = match op {
                    X87Op::PowerMinusOne => {
                        let parens = ADD < min;
                        if parens {
                            line.text.push('(');
                        }
                        self.call_like(line, id, "exp2l", args);
                        line.text.push_str(" - 1.0L");
                        if parens {
                            line.text.push(')');
                        }
                        return true;
                    }
                    X87Op::Sine => "sinl",
                    X87Op::Cosine => "cosl",
                    X87Op::OutOfRange => "__x87_out_of_range",
                    X87Op::Negate => {
                        let parens = UNARY < min;
                        if parens {
                            line.text.push('(');
                        }
                        self.token(line, "-", TokenKind::Operator, value.origin, value.basis);
                        // Not `--x`.
                        let negated = self.tree.var(arg).is_none()
                            && matches!(
                                operation(function, arg),
                                Some((ValueOp::X87 { op: X87Op::Negate }, _))
                            );
                        self.operand(line, arg, if negated { PRIMARY } else { UNARY });
                        if parens {
                            line.text.push(')');
                        }
                        return true;
                    }
                    X87Op::Absolute => "fabsl",
                    X87Op::SquareRoot => "sqrtl",
                    X87Op::Truncate => "truncl",
                    _ => "rintl",
                };
                self.call_like(line, id, name, args);
            }
            (
                ValueOp::X87 {
                    op:
                        X87Op::Number {
                            negative,
                            exponent,
                            mantissa,
                        },
                },
                _,
            ) => {
                let text = extended_text(exponent, mantissa);
                let text = match (negative, UNARY < min) {
                    (false, _) => text,
                    (true, false) => format!("-{text}"),
                    (true, true) => format!("(-{text})"),
                };
                self.token(line, &text, TokenKind::Literal, value.origin, value.basis);
            }
            (ValueOp::X87 { op }, _) => {
                let text = match op {
                    X87Op::Pi => "3.14159265358979323846L",
                    X87Op::Log2E => "1.44269504088896340736L",
                    X87Op::Log2Ten => "3.32192809488736234787L",
                    X87Op::Log10Two => "0.30102999566398119521L",
                    _ => "0.69314718055994530942L",
                };
                self.token(line, text, TokenKind::Literal, value.origin, value.basis);
            }
            _ => return false,
        }
        true
    }

    /// Whether an operand prints as a `float` or `double`.
    fn narrow_number(&self, id: ValueId) -> bool {
        if self.tree.var(id).is_some() {
            return false;
        }
        // `-x` has the type of `x`.
        if let Some((ValueOp::X87 { op: X87Op::Negate }, &[number])) = operation(self.function, id)
        {
            return self.narrow_number(number);
        }
        matches!(
            operation(self.function, id),
            Some((
                ValueOp::X87From {
                    format: X87Format::F32 | X87Format::F64
                },
                _
            ))
        )
    }

    /// The number `arg` holds in `format`.
    fn x87_number(
        &mut self,
        line: &mut Line,
        id: ValueId,
        format: X87Format,
        arg: ValueId,
        min: u8,
    ) {
        let value = self.function.value(id);
        let inline = self.tree.var(arg).is_none();
        if !matches!(format, X87Format::F32 | X87Format::F64) {
            if inline && let Op::Const(constant) = self.function.value(arg).op {
                let number = constant.get() as u64 as i64;
                let number = match format {
                    X87Format::I16 => i64::from(number as i16),
                    X87Format::I32 => i64::from(number as i32),
                    _ => number,
                };
                let text = format!("{number}.0L");
                self.token(line, &text, TokenKind::Literal, value.origin, value.basis);
                return;
            }
            let parens = UNARY < min;
            if parens {
                line.text.push('(');
            }
            self.cast(line, id, "long double");
            self.cast(line, id, c_type(format));
            self.operand(line, arg, UNARY);
            if parens {
                line.text.push(')');
            }
            return;
        }
        if inline
            && let Op::Const(constant) = self.function.value(arg).op
            && let Some(text) = narrow_text(format, constant.get() as u64)
        {
            let parens = text.starts_with('-') && UNARY < min;
            let text = if parens { format!("({text})") } else { text };
            self.token(line, &text, TokenKind::Literal, value.origin, value.basis);
            return;
        }
        if inline
            && let Op::Load { addr, .. } = self.function.value(arg).op
            && self.float_place(line, arg, format, addr)
        {
            return;
        }
        let name = if format == X87Format::F32 {
            "__f32_from_bits"
        } else {
            "__f64_from_bits"
        };
        self.call_like(line, id, name, &[arg]);
    }

    /// The memory at `address` as an object of the type of `format`. `false`
    /// when the text has no object there of that size.
    fn float_place(
        &mut self,
        line: &mut Line,
        id: ValueId,
        format: X87Format,
        address: ValueId,
    ) -> bool {
        let bits = format.bits();
        let ty = c_type(format);
        // What the place is called.
        let kept = (
            self.folded.clone(),
            self.substitute,
            self.assign_fold.clone(),
            self.stats,
        );
        let mut scratch = self.line(0);
        self.place(&mut scratch, id, bits, address);
        (self.folded, self.substitute, self.assign_fold, self.stats) = kept;
        let shown = scratch.text;
        if shown.starts_with('(') {
            return false;
        }
        let value = self.function.value(id);
        if shown.starts_with('*') {
            self.float_type = Some(ty);
            self.place(line, id, bits, address);
            self.float_type = None;
        } else {
            if self.float_names.get(&shown) != Some(&ty) {
                let text = format!("*({ty}*)&");
                self.token(line, &text, TokenKind::Operator, value.origin, value.basis);
            }
            self.place(line, id, bits, address);
        }
        true
    }

    /// The object at `address`: the stack parameter there, or what
    /// [`Printer::dereference`] prints.
    fn place(&mut self, line: &mut Line, id: ValueId, bits: u16, address: ValueId) {
        match self.incoming_param(address, bits) {
            Some((name, declared)) if declared == bits => {
                let value = self.function.value(id);
                self.token(line, &name, TokenKind::Param, value.origin, value.basis);
            }
            Some((name, _)) => {
                line.text.push('(');
                line.text.push_str(&name);
                line.text.push(')');
            }
            None => self.dereference(line, id, bits, address),
        }
    }

    /// A store of a `float` or `double` the x87 unit rounded: `false` when
    /// the stored value is none.
    pub(super) fn x87_store(
        &mut self,
        line: &mut Line,
        id: ValueId,
        address: ValueId,
        stored: ValueId,
    ) -> bool {
        if self.tree.var(stored).is_some() {
            return false;
        }
        let Some((ValueOp::X87To { format }, &[number])) = operation(self.function, stored) else {
            return false;
        };
        if !matches!(format, X87Format::F32 | X87Format::F64)
            || !self.float_place(line, id, format, address)
        {
            return false;
        }
        line.text.push_str(" = ");
        // A number of that type, copied, needs no cast.
        let same = self.tree.var(number).is_none()
            && matches!(operation(self.function, number),
                Some((ValueOp::X87From { format: from }, _)) if from == format);
        if !same {
            self.cast(line, stored, c_type(format));
        }
        self.operand(line, number, if same { TERNARY } else { UNARY });
        true
    }

    /// A compare of two x87 numbers as C writes it, negated or not. An
    /// unordered compare raises the invalid-operation exception, which the
    /// run-time library leaves unmasked, so both numbers are ordered.
    pub(super) fn x87_compare(
        &mut self,
        line: &mut Line,
        id: ValueId,
        negate: bool,
        min: u8,
    ) -> bool {
        let Op::FloatCmp { pred, compare } = self.function.value(id).op else {
            return false;
        };
        if self.tree.var(compare).is_some() {
            return false;
        }
        let (left, right) = match operation(self.function, compare) {
            Some((ValueOp::X87 { op: X87Op::Compare }, &[left, right])) => (left, right),
            Some((
                ValueOp::X87 {
                    op: X87Op::OutOfRange,
                },
                &[number],
            )) => {
                let out = match pred {
                    FloatPred::Uno => !negate,
                    FloatPred::Ord => negate,
                    _ => return false,
                };
                let parens = RELATION < min;
                if parens {
                    line.text.push('(');
                }
                self.cite(line, compare);
                self.call_like(line, id, "fabsl", &[number]);
                let sign = if out { " >= " } else { " < " };
                line.text.push_str(sign);
                line.text.push_str("9223372036854775808.0L");
                if parens {
                    line.text.push(')');
                }
                return true;
            }
            _ => return false,
        };
        let (plain, inverted, level) = match pred {
            FloatPred::Olt => ("<", ">=", RELATION),
            FloatPred::Oge => (">=", "<", RELATION),
            FloatPred::Ole => ("<=", ">", RELATION),
            FloatPred::Ogt => (">", "<=", RELATION),
            FloatPred::Oeq => ("==", "!=", EQUAL),
            FloatPred::Une => ("!=", "==", EQUAL),
            _ => return false,
        };
        let value = self.function.value(id);
        let parens = level < min;
        if parens {
            line.text.push('(');
        }
        self.operand(line, left, level + 1);
        line.text.push(' ');
        self.cite(line, compare);
        let sign = if negate { inverted } else { plain };
        self.token(line, sign, TokenKind::Operator, value.origin, value.basis);
        line.text.push(' ');
        self.operand(line, right, level + 1);
        if parens {
            line.text.push(')');
        }
        true
    }
}

/// The bit of a stack argument mask that the `stack_<hex>` parameter
/// `name` stands for: the dword at entry offset `hex` is bit `(hex - 4) / 4`.
/// None for any other name.
fn stack_param_bit(name: &str) -> Option<u32> {
    let offset = u32::from_str_radix(name.strip_prefix("stack_")?, 16).ok()?;
    (offset >= 4 && offset % 4 == 0).then(|| (offset - 4) / 4)
}

/// Whether a parameter `name` may print as `float` under `mask` (the callee's
/// `float_args`). A `stack_<hex>` parameter may only when its bit is set.
pub(super) fn may_print_float(mask: u64, name: &str) -> bool {
    match stack_param_bit(name) {
        Some(bit) => bit < 64 && (mask >> bit) & 1 == 1,
        None => true,
    }
}

/// Whether the stack argument at `offset` of a call (relative to the stack
/// pointer at the call, so the callee's entry offset is `offset + 4`) is
/// one the callee reads as a float under `mask` (`I386Call::floats`).
pub(super) fn stack_float_arg(mask: u64, offset: u32) -> bool {
    offset.is_multiple_of(4) && offset / 4 < 64 && (mask >> (offset / 4)) & 1 == 1
}

impl Printer<'_> {
    /// A stack argument the callee reads as a `float`. An x87 value with no
    /// variable of its own is cast as C does; a constant prints as its
    /// `float` text; anything else has its bits reinterpreted.
    pub(super) fn stack_float(&mut self, line: &mut Line, id: ValueId) {
        let function = self.function;
        let value = function.value(id);
        if self.tree.var(id).is_none() {
            if let Some((
                ValueOp::X87To {
                    format: X87Format::F32,
                },
                &[number],
            )) = operation(function, id)
            {
                line.text.push_str("(float)(");
                self.operand(line, number, 0);
                line.text.push(')');
                return;
            }
            if let Op::Const(constant) = value.op {
                let bits = constant.get() as u64 as u32;
                let text = narrow_text(X87Format::F32, u64::from(bits))
                    .unwrap_or_else(|| format!("__f32_from_bits({bits:#x})"));
                self.token(line, &text, TokenKind::Literal, value.origin, value.basis);
                return;
            }
        }
        self.call_like(line, id, "__f32_from_bits", &[id]);
    }
}

/// Which of `names` the text reads and writes only as `float` or `double`
/// objects, `*(double*)&local_24`, apart from the one declaration.
pub(super) fn float_names<'n>(
    text: &[SourceLine],
    names: impl Iterator<Item = &'n str>,
) -> FloatNames {
    let mut found = FloatNames::new();
    if !text
        .iter()
        .any(|line| line.text.contains("*(float*)&") || line.text.contains("*(double*)&"))
    {
        return found;
    }
    for name in names {
        let mut total = 0;
        let mut typed = [0; 2];
        for line in text {
            for (at, _) in line.text.match_indices(name) {
                let (before, after) = (&line.text[..at], &line.text[at + name.len()..]);
                let part = |c: char| c.is_ascii_alphanumeric() || c == '_';
                if before.ends_with(part) || after.starts_with(part) {
                    continue;
                }
                total += 1;
                if after.starts_with('.') || after.starts_with('[') {
                    continue;
                }
                typed[0] += usize::from(before.ends_with("*(float*)&"));
                typed[1] += usize::from(before.ends_with("*(double*)&"));
            }
        }
        for (count, ty) in typed.into_iter().zip(["float", "double"]) {
            if count > 0 && total == count + 1 {
                found.insert(name.to_owned(), ty);
            }
        }
    }
    found
}

/// A `float` or `double` constant: the shortest decimal that reads back as
/// it. None for an infinity or a NaN.
fn narrow_text(format: X87Format, bits: u64) -> Option<String> {
    match format {
        X87Format::F32 => {
            let number = f32::from_bits(bits as u32);
            number.is_finite().then(|| format!("{number:?}f"))
        }
        _ => {
            let number = f64::from_bits(bits);
            number.is_finite().then(|| format!("{number:?}"))
        }
    }
}

/// Digits after the point tried for an extended constant. Ten to this, and
/// a mantissa times it, fit 128 bits.
const MAX_DECIMALS: u32 = 19;

/// The size of an extended constant: the shortest decimal that reads back as
/// it, or its exact value in hexadecimal.
fn extended_text(exponent: u16, mantissa: u64) -> String {
    if mantissa == 0 && exponent == 0 {
        return "0.0L".to_owned();
    }
    // A `double` the compiler stored in this format.
    let double = f64::from_bits(
        u64::from(exponent).wrapping_sub(16383 - 1023) << 52 | (mantissa << 1) >> 12,
    );
    if mantissa >> 63 == 1
        && mantissa & 0x7ff == 0
        && (16383 - 1022..16383 + 1024).contains(&exponent)
    {
        let text = format!("{double:?}");
        // `1.0L` is the same number; `0.8L` is not.
        return match double.fract() == 0.0 && !text.contains('e') {
            true => format!("{text}L"),
            false => format!("(long double){text}"),
        };
    }
    let power = i32::from(exponent) - 16383 - 63;
    let shift = power.unsigned_abs();
    if mantissa >> 63 == 1 && power <= 0 && shift < 127 {
        for decimals in 0..=MAX_DECIMALS {
            let scale = 10_u128.pow(decimals);
            let exact = u128::from(mantissa) * scale;
            let half = (1_u128 << shift) >> 1;
            let Some(rounded) = exact.checked_add(half).map(|sum| sum >> shift) else {
                break;
            };
            if extended(rounded, scale) == Some((exponent, mantissa)) {
                let (whole, part) = (rounded / scale, rounded % scale);
                let part = match decimals {
                    0 => "0".to_owned(),
                    _ => format!("{part:0width$}", width = decimals as usize),
                };
                return format!("{whole}.{part}L");
            }
        }
    }
    format!("0x{mantissa:x}p{power}L")
}

/// The extended number nearest to `over / under`, ties to even, as exponent
/// and mantissa. `under` is at most 10^19.
fn extended(over: u128, under: u128) -> Option<(u16, u64)> {
    if over == 0 {
        return None;
    }
    let (mut quotient, mut rest) = (over / under, over % under);
    let mut power = 0_i32;
    // 64 bits of the quotient, then what is left decides the rounding.
    while quotient >> 63 == 0 {
        rest *= 2;
        quotient = quotient * 2 + rest / under;
        rest %= under;
        power -= 1;
    }
    if quotient >> 64 != 0 {
        return None;
    }
    if rest * 2 > under || rest * 2 == under && quotient & 1 == 1 {
        quotient += 1;
    }
    if quotient >> 64 != 0 {
        quotient >>= 1;
        power += 1;
    }
    Some((u16::try_from(power + 16383 + 63).ok()?, quotient as u64))
}

#[cfg(test)]
mod tests {
    use super::extended_text;

    /// Extended constants, as the bytes of the number say: 0.1, 1.0, 1e-7, the
    /// largest integer of 64 bits, and one with no short decimal.
    #[test]
    fn extended_constants_print_as_the_number_they_read_back_as() {
        for (exponent, mantissa, shown) in [
            (0, 0, "0.0L"),
            (0x3fff, 1 << 63, "1.0L"),
            (0x3ffb, 0xcccc_cccc_cccc_cccd, "0.1L"),
            (0x3fe7, 0xd6bf_94d5_e57a_42bc, "0.0000001L"),
            (0x403e, u64::MAX, "18446744073709551615.0L"),
            (0x3ffe, 0xcccc_cccc_cccc_d000, "(long double)0.8"),
            (0x0001, 1 << 63, "0x8000000000000000p-16445L"),
        ] {
            assert_eq!(extended_text(exponent, mantissa), shown);
        }
    }
}
