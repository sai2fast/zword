//! Advanced SIMD instructions first lifted by IR schema 47, where earlier
//! schemas leave them opaque. Each becomes a write of the whole destination
//! V register with a `Value::Aarch64Intrinsic` whose meaning
//! `crate::ir::aarch64_intrinsic` defines, except SMOV, which is an
//! ordinary sign extension. Encodings follow DDI 0602 (Advanced SIMD
//! three same, two-register miscellaneous, across lanes, shift by
//! immediate, permute, extract, table lookup, three different, copy).

use super::{Effect, LiftStatus, Location, RegisterSlice, Value};
use crate::ir::{Aarch64IntrinsicOp, Aarch64Permute, Aarch64Reduction, Aarch64VectorCompare};

pub(super) fn lift(word: u32) -> Option<(LiftStatus, Vec<Effect>)> {
    lift_with_scalar_shifts(word, false)
}

/// Schema 60 addition: scalar 64-bit AdvSIMD shift-by-immediate ops
/// (`SSHR`, `USHR`, `SSRA`, `USRA`, `SRI`, `SLI` on D registers).
pub(super) fn lift_scalar_shift_immediate(word: u32) -> Option<(LiftStatus, Vec<Effect>)> {
    if !is_scalar_shift_immediate(word) {
        return None;
    }
    lift_with_scalar_shifts(word, true)
}

pub(super) fn is_scalar_shift_immediate(word: u32) -> bool {
    word & 0xdf80_0400 == 0x5f00_0400 && ((word >> 19) & 15) >= 8
}

fn lift_with_scalar_shifts(
    word: u32,
    allow_scalar_shift_imm: bool,
) -> Option<(LiftStatus, Vec<Effect>)> {
    if let Some((op, operands)) = sha3(word) {
        return Some((
            LiftStatus::Exact,
            vec![Effect::Write {
                destination: v(word & 31, 128),
                value: Value::Aarch64Intrinsic { op, operands },
                zero_extend_upper: false,
            }],
        ));
    }
    if word & 0x8000_0000 != 0 {
        return None;
    }
    if let Some(lifted) = smov(word) {
        return Some(lifted);
    }
    let rd = word & 31;
    let (op, operands) = three_same(word)
        .or_else(|| scalar_three_same(word))
        .or_else(|| two_register(word))
        .or_else(|| scalar_two_register(word))
        .or_else(|| across(word))
        .or_else(|| shift_immediate(word, allow_scalar_shift_imm))
        .or_else(|| permute(word))
        .or_else(|| extract(word))
        .or_else(|| table(word))
        .or_else(|| three_different(word))?;
    if !op.valid() || operands.len() != op.operand_bits().len() {
        return None;
    }
    Some((
        LiftStatus::Exact,
        vec![Effect::Write {
            destination: v(rd, 128),
            value: Value::Aarch64Intrinsic { op, operands },
            zero_extend_upper: false,
        }],
    ))
}

type Lifted = (Aarch64IntrinsicOp, Vec<Value>);

fn v(number: u32, bits: u8) -> Location {
    Location::Register {
        slice: RegisterSlice {
            root: format!("v{}", number & 31).into(),
            low_bit: 0,
            bits,
        },
    }
}

fn read_v(number: u32, bits: u8) -> Value {
    Value::Read {
        location: Box::new(v(number, bits)),
    }
}

fn width(word: u32) -> u8 {
    if word & (1 << 30) != 0 { 128 } else { 64 }
}

fn fields(word: u32) -> (bool, u32, u32, u32, u32) {
    let unsigned = word & (1 << 29) != 0;
    let size = (word >> 22) & 3;
    let rm = (word >> 16) & 31;
    let rn = (word >> 5) & 31;
    let rd = word & 31;
    (unsigned, size, rm, rn, rd)
}

/// A lane width the arrangement allows: 64-bit lanes need Q.
fn lane(word: u32, size: u32) -> Option<u8> {
    let lane = 8u8 << size;
    (lane < 64 || width(word) == 128).then_some(lane)
}

fn three_same(word: u32) -> Option<Lifted> {
    if word & 0x9f20_0400 != 0x0e20_0400 {
        return None;
    }
    let (unsigned, size, rm, rn, _) = fields(word);
    let bits = width(word);
    let lane = lane(word, size)?;
    let compare = |condition| Aarch64IntrinsicOp::VectorCompare {
        condition,
        bits,
        lane,
    };
    let op = match ((word >> 11) & 31, unsigned) {
        (0b00110, false) => compare(Aarch64VectorCompare::SignedGreater),
        (0b00111, false) => compare(Aarch64VectorCompare::SignedGreaterOrEqual),
        (0b00110, true) => compare(Aarch64VectorCompare::UnsignedHigher),
        (0b00111, true) => compare(Aarch64VectorCompare::UnsignedHigherOrSame),
        (0b10001, false) => compare(Aarch64VectorCompare::Test),
        (0b10001, true) => compare(Aarch64VectorCompare::Equal),
        (0b01000, signed) => Aarch64IntrinsicOp::ShiftByRegister {
            signed: !signed,
            bits,
            lane,
        },
        _ => return None,
    };
    Some((op, vec![read_v(rn, bits), read_v(rm, bits)]))
}

/// Scalar 64-bit AdvSIMD three-same shifts (`SSHL Dd, Dn, Dm`, `USHL Dd, Dn, Dm`).
fn scalar_three_same(word: u32) -> Option<Lifted> {
    if word & 0xdfe0_fc00 != 0x5ee0_4400 {
        return None;
    }
    let (unsigned, _, rm, rn, _) = fields(word);
    let op = Aarch64IntrinsicOp::ShiftByRegister {
        signed: !unsigned,
        bits: 64,
        lane: 64,
    };
    Some((op, vec![read_v(rn, 64), read_v(rm, 64)]))
}

/// Scalar 64-bit AdvSIMD two-register miscellaneous (`NEG Dd, Dn`, `ABS Dd, Dn`).
fn scalar_two_register(word: u32) -> Option<Lifted> {
    if word & 0xdfff_fc00 != 0x5ee0_b800 {
        return None;
    }
    let (unsigned, _, _, rn, _) = fields(word);
    let op = if unsigned {
        Aarch64IntrinsicOp::Negate { bits: 64, lane: 64 }
    } else {
        Aarch64IntrinsicOp::LaneAbsolute { bits: 64, lane: 64 }
    };
    Some((op, vec![read_v(rn, 64)]))
}

fn two_register(word: u32) -> Option<Lifted> {
    if word & 0x9f3e_0c00 != 0x0e20_0800 {
        return None;
    }
    let (unsigned, size, _, rn, rd) = fields(word);
    let bits = width(word);
    let upper = bits == 128;
    let zero = |condition| -> Option<Lifted> {
        let lane = lane(word, size)?;
        Some((
            Aarch64IntrinsicOp::VectorCompare {
                condition,
                bits,
                lane,
            },
            vec![
                read_v(rn, bits),
                Value::Constant {
                    value: 0,
                    bits: bits.into(),
                },
            ],
        ))
    };
    let one = |op| Some((op, vec![read_v(rn, bits)]));
    match ((word >> 12) & 31, unsigned) {
        (0b00000, false) if size < 3 => one(Aarch64IntrinsicOp::ReverseLanes {
            bits,
            lane: 8 << size,
            container: 64,
        }),
        (0b00001, false) if size == 0 => one(Aarch64IntrinsicOp::ReverseLanes {
            bits,
            lane: 8,
            container: 16,
        }),
        (0b00000, true) if size < 2 => one(Aarch64IntrinsicOp::ReverseLanes {
            bits,
            lane: 8 << size,
            container: 32,
        }),
        (0b00010 | 0b00110, signed) if size < 3 => {
            let accumulate = (word >> 12) & 31 == 0b00110;
            let op = Aarch64IntrinsicOp::PairwiseAddLong {
                signed: !signed,
                accumulate,
                bits,
                lane: 8 << size,
            };
            let mut operands = vec![read_v(rn, bits)];
            if accumulate {
                operands.push(read_v(rd, bits));
            }
            Some((op, operands))
        }
        (0b00101, false) if size == 0 => one(Aarch64IntrinsicOp::CountLaneOnes { bits }),
        (0b01000, false) => zero(Aarch64VectorCompare::SignedGreater),
        (0b01001, false) => zero(Aarch64VectorCompare::Equal),
        (0b01010, false) => zero(Aarch64VectorCompare::SignedLess),
        (0b01000, true) => zero(Aarch64VectorCompare::SignedGreaterOrEqual),
        (0b01001, true) => zero(Aarch64VectorCompare::SignedLessOrEqual),
        (0b01011, negate) => {
            let lane = lane(word, size)?;
            one(if negate {
                Aarch64IntrinsicOp::Negate { bits, lane }
            } else {
                Aarch64IntrinsicOp::LaneAbsolute { bits, lane }
            })
        }
        (0b10010, false) if size < 3 => narrow(upper, 8 << size, 0, rn, rd),
        (0b10011, true) if size < 3 => {
            let lane = 8u8 << size;
            Some((
                Aarch64IntrinsicOp::ShiftLeftLong {
                    signed: false,
                    upper,
                    lane,
                    amount: lane,
                },
                vec![read_v(rn, 128)],
            ))
        }
        _ => None,
    }
}

fn narrow(upper: bool, lane: u8, amount: u8, rn: u32, rd: u32) -> Option<Lifted> {
    let mut operands = vec![read_v(rn, 128)];
    if upper {
        operands.push(read_v(rd, 128));
    }
    Some((
        Aarch64IntrinsicOp::ShiftRightNarrow {
            upper,
            lane,
            amount,
        },
        operands,
    ))
}

fn across(word: u32) -> Option<Lifted> {
    if word & 0x9f3e_0c00 != 0x0e30_0800 {
        return None;
    }
    let (unsigned, size, _, rn, _) = fields(word);
    let bits = width(word);
    let reduction = match ((word >> 12) & 31, unsigned) {
        (0b00011, false) => Aarch64Reduction::SignedAddLong,
        (0b00011, true) => Aarch64Reduction::UnsignedAddLong,
        (0b01010, false) => Aarch64Reduction::SignedMaximum,
        (0b01010, true) => Aarch64Reduction::UnsignedMaximum,
        (0b11010, false) => Aarch64Reduction::SignedMinimum,
        (0b11010, true) => Aarch64Reduction::UnsignedMinimum,
        (0b11011, false) => Aarch64Reduction::Add,
        _ => return None,
    };
    // 4S needs Q; 2S and 64-bit lanes are reserved for these.
    if size == 3 || (size == 2 && bits == 64) {
        return None;
    }
    Some((
        Aarch64IntrinsicOp::Reduce {
            reduction,
            bits,
            lane: 8 << size,
        },
        vec![read_v(rn, bits)],
    ))
}

fn shift_immediate(word: u32, allow_scalar: bool) -> Option<Lifted> {
    let scalar = allow_scalar && word & 0xdf80_0400 == 0x5f00_0400;
    if !scalar && word & 0x9f80_0400 != 0x0f00_0400 {
        return None;
    }
    let immh = (word >> 19) & 15;
    if immh == 0 || (scalar && immh < 8) {
        return None;
    }
    let (unsigned, _, _, rn, rd) = fields(word);
    let bits = if scalar { 64 } else { width(word) };
    let element = 8u32 << (31 - immh.leading_zeros());
    let immhb = (word >> 16) & 127;
    let lane = u8::try_from(element).ok()?;
    if !scalar && lane == 64 && bits == 64 && !matches!((word >> 11) & 31, 0b10000 | 0b10100) {
        return None;
    }
    let right = (2 * element)
        .checked_sub(immhb)
        .and_then(|n| u8::try_from(n).ok());
    let left = immhb
        .checked_sub(element)
        .and_then(|n| u8::try_from(n).ok());
    let shift_right = |signed, accumulate, insert| -> Option<Lifted> {
        let op = Aarch64IntrinsicOp::ShiftRight {
            signed,
            accumulate,
            insert,
            bits,
            lane,
            amount: right?,
        };
        let mut operands = vec![read_v(rn, bits)];
        if accumulate || insert {
            operands.push(read_v(rd, bits));
        }
        Some((op, operands))
    };
    match ((word >> 11) & 31, unsigned) {
        (0b00000, signed) => shift_right(!signed, false, false),
        (0b00010, signed) => shift_right(!signed, true, false),
        (0b01000, true) => shift_right(false, false, true),
        (0b01010, true) => Some((
            Aarch64IntrinsicOp::ShiftLeftInsert {
                bits,
                lane,
                amount: left?,
            },
            vec![read_v(rn, bits), read_v(rd, bits)],
        )),
        (0b10000, false) if lane < 64 => narrow(bits == 128, lane, right?, rn, rd),
        (0b10100, signed) if lane < 64 => Some((
            Aarch64IntrinsicOp::ShiftLeftLong {
                signed: !signed,
                upper: bits == 128,
                lane,
                amount: left?,
            },
            vec![read_v(rn, 128)],
        )),
        _ => None,
    }
}

fn permute(word: u32) -> Option<Lifted> {
    if word & 0xbf20_8c00 != 0x0e00_0800 {
        return None;
    }
    let (_, size, rm, rn, _) = fields(word);
    let bits = width(word);
    let permute = match (word >> 12) & 7 {
        0b001 => Aarch64Permute::Unzip1,
        0b010 => Aarch64Permute::Transpose1,
        0b011 => Aarch64Permute::Zip1,
        0b101 => Aarch64Permute::Unzip2,
        0b110 => Aarch64Permute::Transpose2,
        0b111 => Aarch64Permute::Zip2,
        _ => return None,
    };
    Some((
        Aarch64IntrinsicOp::Permute {
            permute,
            bits,
            lane: lane(word, size)?,
        },
        vec![read_v(rn, bits), read_v(rm, bits)],
    ))
}

fn extract(word: u32) -> Option<Lifted> {
    if word & 0xbfe0_8400 != 0x2e00_0000 {
        return None;
    }
    let (_, _, rm, rn, _) = fields(word);
    let bits = width(word);
    let byte = ((word >> 11) & 15) as u8;
    Some((
        Aarch64IntrinsicOp::Extract { bits, byte },
        vec![read_v(rn, bits), read_v(rm, bits)],
    ))
}

fn table(word: u32) -> Option<Lifted> {
    if word & 0xbfe0_8c00 != 0x0e00_0000 {
        return None;
    }
    let (_, _, rm, rn, rd) = fields(word);
    let bits = width(word);
    let registers = ((word >> 13) & 3) as u8 + 1;
    let extend = word & (1 << 12) != 0;
    let mut operands: Vec<Value> = (0..u32::from(registers))
        .map(|index| read_v((rn + index) % 32, 128))
        .collect();
    operands.push(read_v(rm, bits));
    if extend {
        operands.push(read_v(rd, bits));
    }
    Some((
        Aarch64IntrinsicOp::TableLookup {
            registers,
            extend,
            bits,
        },
        operands,
    ))
}

fn three_different(word: u32) -> Option<Lifted> {
    let (unsigned, size, rm, rn, _) = fields(word);
    let upper = width(word) == 128;
    if word & 0xbf20_fc00 == 0x0e20_e000 && matches!(size, 0 | 3) {
        return Some((
            Aarch64IntrinsicOp::PolynomialMultiplyLong {
                upper,
                lane: 8 << size,
            },
            vec![read_v(rn, 128), read_v(rm, 128)],
        ));
    }
    if word & 0x9f20_fc00 == 0x0e20_1000 && size < 3 {
        return Some((
            Aarch64IntrinsicOp::AddWide {
                signed: !unsigned,
                upper,
                lane: 8 << size,
            },
            vec![read_v(rn, 128), read_v(rm, 128)],
        ));
    }
    None
}

/// EOR3, BCAX, RAX1 and XAR (FEAT_SHA3).
fn sha3(word: u32) -> Option<Lifted> {
    let (rm, ra, rn) = ((word >> 16) & 31, (word >> 10) & 31, (word >> 5) & 31);
    let (op, operands) = match word {
        _ if word & 0xffe0_8000 == 0xce00_0000 => (
            Aarch64IntrinsicOp::ExclusiveOr3,
            vec![read_v(rn, 128), read_v(rm, 128), read_v(ra, 128)],
        ),
        _ if word & 0xffe0_8000 == 0xce20_0000 => (
            Aarch64IntrinsicOp::BitClearExclusiveOr,
            vec![read_v(rn, 128), read_v(rm, 128), read_v(ra, 128)],
        ),
        _ if word & 0xffe0_fc00 == 0xce60_8c00 => (
            Aarch64IntrinsicOp::RotateExclusiveOr,
            vec![read_v(rn, 128), read_v(rm, 128)],
        ),
        _ if word & 0xffe0_0000 == 0xce80_0000 => (
            Aarch64IntrinsicOp::ExclusiveOrRotate {
                amount: ((word >> 10) & 63) as u8,
            },
            vec![read_v(rn, 128), read_v(rm, 128)],
        ),
        _ => return None,
    };
    Some((op, operands))
}

/// SMOV Wd|Xd, Vn.T[index]: the lane, sign-extended.
fn smov(word: u32) -> Option<(LiftStatus, Vec<Effect>)> {
    if word & 0xbfe0_fc00 != 0x0e00_2c00 {
        return None;
    }
    let imm5 = (word >> 16) & 31;
    let size = imm5.trailing_zeros();
    let x_register = word & (1 << 30) != 0;
    // Byte and halfword lanes to W or X; word lanes only to X.
    if size > 2 || (size == 2 && !x_register) {
        return None;
    }
    let lane_bits = 8u8 << size;
    let index = (imm5 >> (size + 1)) as u8;
    let target = if x_register { 64 } else { 32 };
    let value = Value::Extend {
        value: Box::new(Value::Read {
            location: Box::new(Location::Register {
                slice: RegisterSlice {
                    root: format!("v{}", (word >> 5) & 31).into(),
                    low_bit: index * lane_bits,
                    bits: lane_bits,
                },
            }),
        }),
        bits: target.into(),
        signed: true,
    };
    Some(super::exact_write(word & 31, target, false, value))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn op(word: u32) -> Aarch64IntrinsicOp {
        let (status, effects) = lift(word).unwrap_or_else(|| panic!("{word:#010x}"));
        assert_eq!(status, LiftStatus::Exact);
        let [
            Effect::Write {
                value: Value::Aarch64Intrinsic { op, .. },
                ..
            },
        ] = effects.as_slice()
        else {
            panic!("{effects:?}");
        };
        *op
    }

    #[test]
    fn measured_words_decode_to_their_operations() {
        use Aarch64IntrinsicOp as O;
        // From the batch 9 measurement of opaque instructions.
        assert_eq!(
            op(0x6e24_3425), // cmhi v5.16b, v1.16b, v4.16b
            O::VectorCompare {
                condition: Aarch64VectorCompare::UnsignedHigher,
                bits: 128,
                lane: 8
            }
        );
        assert_eq!(
            op(0x4e00_0000), // tbl v0.16b, {v0.16b}, v1.16b (Rm = 0 here)
            O::TableLookup {
                registers: 1,
                extend: false,
                bits: 128
            }
        );
        assert_eq!(op(0x6e00_4021), O::Extract { bits: 128, byte: 8 }); // ext #8
        assert_eq!(op(0x0e20_5800), O::CountLaneOnes { bits: 64 }); // cnt v0.8b
        assert_eq!(
            op(0x2e30_3800), // uaddlv h0, v0.8b
            O::Reduce {
                reduction: Aarch64Reduction::UnsignedAddLong,
                bits: 64,
                lane: 8
            }
        );
        assert_eq!(
            op(0x6f2c_47c4), // sri v4.4s, v30.4s, #0x14
            O::ShiftRight {
                signed: false,
                accumulate: false,
                insert: true,
                bits: 128,
                lane: 32,
                amount: 20
            }
        );
        assert_eq!(
            op(0x6e60_098c), // rev32 v12.8h, v12.8h
            O::ReverseLanes {
                bits: 128,
                lane: 16,
                container: 32
            }
        );
        assert_eq!(
            op(0x0efd_e083), // pmull v3.1q, v4.1d, v29.1d
            O::PolynomialMultiplyLong {
                upper: false,
                lane: 64
            }
        );
        assert_eq!(
            op(0x2e20_2821), // uaddlp v1.4h, v1.8b
            O::PairwiseAddLong {
                signed: false,
                accumulate: false,
                bits: 64,
                lane: 8
            }
        );
        assert_eq!(
            op(0x0e01_3821), // zip1 v1.8b, v1.8b, v1.8b
            O::Permute {
                permute: Aarch64Permute::Zip1,
                bits: 64,
                lane: 8
            }
        );
        assert_eq!(
            op(0x2f08_a421), // ushll v1.8h, v1.8b, #0
            O::ShiftLeftLong {
                signed: false,
                upper: false,
                lane: 8,
                amount: 0
            }
        );
        assert_eq!(
            op(0x0e21_2800), // xtn v0.8b, v0.8h
            O::ShiftRightNarrow {
                upper: false,
                lane: 8,
                amount: 0
            }
        );
        assert_eq!(
            op(0x0f08_8400), // shrn v0.8b, v0.8h, #8
            O::ShiftRightNarrow {
                upper: false,
                lane: 8,
                amount: 8
            }
        );
        assert_eq!(
            op(0x6f78_0624), // ushr v4.2d, v17.2d, #8
            O::ShiftRight {
                signed: false,
                accumulate: false,
                insert: false,
                bits: 128,
                lane: 64,
                amount: 8
            }
        );
        assert_eq!(
            op(0x4f1a_1402), // ssra v2.8h, v0.8h, #6
            O::ShiftRight {
                signed: true,
                accumulate: true,
                insert: false,
                bits: 128,
                lane: 16,
                amount: 6
            }
        );
        assert_eq!(
            op(0x0e31_b800), // addv b0, v0.8b
            O::Reduce {
                reduction: Aarch64Reduction::Add,
                bits: 64,
                lane: 8
            }
        );
        assert_eq!(
            op(0x6ea3_4421), // ushl v1.4s, v1.4s, v3.4s
            O::ShiftByRegister {
                signed: false,
                bits: 128,
                lane: 32
            }
        );
        assert_eq!(
            op(0x2ea4_1021), // uaddw v1.2d, v1.2d, v4.2s
            O::AddWide {
                signed: false,
                upper: false,
                lane: 32
            }
        );
        assert_eq!(
            op(0x6ea0_b800), // neg v0.4s, v0.4s
            O::Negate {
                bits: 128,
                lane: 32
            }
        );
        // cmeq v2.4s, v2.4s, #0 (the emulator example's stop)
        assert_eq!(
            op(0x4ea0_9842),
            O::VectorCompare {
                condition: Aarch64VectorCompare::Equal,
                bits: 128,
                lane: 32
            }
        );
        // smov x15, v1.s[0]
        assert!(matches!(
            lift(0x4e04_2c2f).unwrap().1[0],
            Effect::Write {
                value: Value::Extend { signed: true, .. },
                ..
            }
        ));
        // SHA3 from the BootabilityBrain measurement.
        assert_eq!(op(0xce37_5915), O::BitClearExclusiveOr); // bcax
        assert_eq!(op(0xce9e_fc39), O::ExclusiveOrRotate { amount: 63 }); // xar #0x3f
        assert_eq!(op(0xce05_2819), O::ExclusiveOr3); // eor3
        assert_eq!(op(0xce7b_8f3e), O::RotateExclusiveOr); // rax1
        // Scalar 64-bit AdvSIMD NEG/ABS/USHL/SSHL (observed in zstd-arm64).
        assert_eq!(
            op(0x7ee0_bbff), // neg d31, d31
            O::Negate { bits: 64, lane: 64 }
        );
        assert_eq!(
            op(0x5ee0_b800), // abs d0, d0
            O::LaneAbsolute { bits: 64, lane: 64 }
        );
        assert_eq!(
            op(0x7eff_47df), // ushl d31, d30, d31
            O::ShiftByRegister {
                signed: false,
                bits: 64,
                lane: 64
            }
        );
        assert_eq!(
            op(0x5ee1_4400), // sshl d0, d0, d1
            O::ShiftByRegister {
                signed: true,
                bits: 64,
                lane: 64
            }
        );
        // Scalar 64-bit AdvSIMD shift-by-immediate (SSHR/USHR/SSRA/USRA/SRI/SLI):
        // gated on schema 60 (`lift_scalar_shift_immediate`), opaque at schema 47 (`lift`).
        let scalar_op = |word: u32| -> Aarch64IntrinsicOp {
            assert!(
                lift(word).is_none(),
                "schema 47 must leave scalar shift-imm opaque: {word:#x}"
            );
            let (_, effects) = lift_scalar_shift_immediate(word).expect("lifts at schema 60");
            match effects.as_slice() {
                [
                    Effect::Write {
                        value: Value::Aarch64Intrinsic { op, .. },
                        ..
                    },
                ] => *op,
                other => panic!("unexpected effects: {other:?}"),
            }
        };
        assert_eq!(
            scalar_op(0x5f41_0420), // sshr d0, d1, #63
            O::ShiftRight {
                signed: true,
                accumulate: false,
                insert: false,
                bits: 64,
                lane: 64,
                amount: 63,
            }
        );
        assert_eq!(
            scalar_op(0x7f7c_0420), // ushr d0, d1, #4
            O::ShiftRight {
                signed: false,
                accumulate: false,
                insert: false,
                bits: 64,
                lane: 64,
                amount: 4,
            }
        );
        assert_eq!(
            scalar_op(0x5f78_1420), // ssra d0, d1, #8
            O::ShiftRight {
                signed: true,
                accumulate: true,
                insert: false,
                bits: 64,
                lane: 64,
                amount: 8,
            }
        );
        assert_eq!(
            scalar_op(0x7f78_1420), // usra d0, d1, #8
            O::ShiftRight {
                signed: false,
                accumulate: true,
                insert: false,
                bits: 64,
                lane: 64,
                amount: 8,
            }
        );
        assert_eq!(
            scalar_op(0x7f78_4420), // sri d0, d1, #8
            O::ShiftRight {
                signed: false,
                accumulate: false,
                insert: true,
                bits: 64,
                lane: 64,
                amount: 8,
            }
        );
        assert_eq!(
            scalar_op(0x7f44_5420), // sli d0, d1, #4
            O::ShiftLeftInsert {
                bits: 64,
                lane: 64,
                amount: 4,
            }
        );
        // Scalar shift-by-immediate rejects immh < 8 (not 64-bit D form).
        assert!(lift_scalar_shift_immediate(0x7f20_0420).is_none());
        // Reserved arrangements stay out: cmhi .1d (Q = 0, size 3), addv .2s.
        assert!(lift(0x2ee4_3425).is_none());
        assert!(lift(0x0eb1_b800).is_none());
    }
}
