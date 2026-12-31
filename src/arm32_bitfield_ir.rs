//! Bitfield extracts and inserts and the register extends, from IR schema
//! 61. Earlier schemas leave the forms here opaque.
//!
//! - `UBFX`, `SBFX`, `BFI` and `BFC` (32-bit Thumb and A32): shifts and
//!   masks of the 32-bit registers.
//! - `UXTB`, `UXTH`, `SXTB`, `SXTH` and the adding forms `UXTAB`, `UXTAH`,
//!   `SXTAB`, `SXTAH`, with their rotation (32-bit Thumb and A32), and the
//!   16-bit Thumb `UXTH`, `SXTB` and `SXTH`. The two-lane forms (`UXTB16`
//!   and the like) are not lifted here.
//!
//! All are exact; an A32 condition selects the old register value when it
//! fails.

use super::{BinaryOp, Lifted, Value, binary, conditional_write, constant, read};

const SP: u32 = 13;
const PC: u32 = 15;

pub(super) fn thumb16(halfword: u16) -> Option<Lifted> {
    let word = u32::from(halfword);
    let (rd, rm) = (word & 7, (word >> 3) & 7);
    let (signed, bits) = match halfword & 0xffc0 {
        0xb200 => (true, 16),
        0xb240 => (true, 8),
        0xb280 => (false, 16),
        // UXTB (0xb2c0) is lifted by an earlier schema.
        _ => return None,
    };
    conditional_write(rd, extend(read(rm), signed, bits), 14)
}

pub(super) fn thumb32(first: u16, second: u16) -> Option<Lifted> {
    let rn = u32::from(first & 0xf);
    let rd = u32::from((second >> 8) & 0xf);
    // Bitfields: 1111 0011 op 0 Rn | 0 imm3 Rd imm2 0 imm5.
    if first & 0xff10 == 0xf300 && second & 0x8020 == 0 {
        let lsb = u32::from(((second >> 10) & 0x1c) | ((second >> 6) & 3));
        let field = u32::from(second & 0x1f);
        let value = match first & 0xfff0 {
            0xf340 => extract(rn, lsb, field + 1, true)?,
            0xf3c0 => extract(rn, lsb, field + 1, false)?,
            0xf360 => insert(rd, (rn != PC).then_some(rn), lsb, field)?,
            _ => return None,
        };
        return valid(rd, rn, first & 0xfff0 == 0xf360 && rn == PC)
            .then(|| conditional_write(rd, value, 14))
            .flatten();
    }
    // Extends: 1111 1010 0 op Rn | 1111 Rd 10 rot Rm.
    if first & 0xff80 == 0xfa00 && second & 0xf0c0 == 0xf080 {
        let rm = u32::from(second & 0xf);
        let rotation = u32::from((second >> 4) & 3) * 8;
        let (signed, bits) = match (first >> 4) & 7 {
            0 => (true, 16),
            1 => (false, 16),
            4 => (true, 8),
            5 => (false, 8),
            _ => return None,
        };
        if matches!(rd, SP | PC) || matches!(rm, SP | PC) || rn == SP {
            return None;
        }
        return conditional_write(rd, extend_add(rn, rm, rotation, signed, bits), 14);
    }
    None
}

pub(super) fn a32(word: u32) -> Option<Lifted> {
    let condition = (word >> 28) as u8;
    if condition == 15 {
        return None;
    }
    let rd = (word >> 12) & 0xf;
    let rn = word & 0xf;
    // Bitfields: cond 0111 1 op(2) imm5 Rd lsb(5) op2 Rn.
    let lsb = (word >> 7) & 0x1f;
    let field = (word >> 16) & 0x1f;
    let bitfield = match word & 0x0fe0_0070 {
        0x07a0_0050 => Some((extract(rn, lsb, field + 1, true), false)),
        0x07e0_0050 => Some((extract(rn, lsb, field + 1, false), false)),
        0x07c0_0010 => Some((insert(rd, (rn != PC).then_some(rn), lsb, field), rn == PC)),
        _ => None,
    };
    if let Some((value, clear)) = bitfield {
        return valid(rd, rn, clear)
            .then(|| conditional_write(rd, value?, condition))
            .flatten();
    }
    // Extends: cond 0110 1 op(3) Rn Rd rot 00 0111 Rm.
    if word & 0x0f80_03f0 == 0x0680_0070 {
        let rn = (word >> 16) & 0xf;
        let rm = word & 0xf;
        let rotation = ((word >> 10) & 3) * 8;
        let (signed, bits) = match (word >> 20) & 7 {
            2 => (true, 8),
            3 => (true, 16),
            6 => (false, 8),
            7 => (false, 16),
            _ => return None,
        };
        if matches!(rd, SP | PC) || rm == PC || rn == SP {
            return None;
        }
        return conditional_write(rd, extend_add(rn, rm, rotation, signed, bits), condition);
    }
    None
}

/// Registers an encoding may name: never SP or PC, except PC as the source
/// of `BFC`.
fn valid(rd: u32, rn: u32, clear: bool) -> bool {
    !matches!(rd, SP | PC) && rn != SP && (rn != PC || clear)
}

fn mask(width: u32) -> u32 {
    if width >= 32 {
        u32::MAX
    } else {
        (1 << width) - 1
    }
}

/// Bits `lsb` to `lsb + width - 1` of Rn, zero- or sign-extended.
fn extract(rn: u32, lsb: u32, width: u32, signed: bool) -> Option<Value> {
    if lsb + width > 32 || rn == PC {
        return None;
    }
    Some(if signed {
        let up = 32 - lsb - width;
        let shifted = if up == 0 {
            read(rn)
        } else {
            binary(BinaryOp::ShiftLeft, read(rn), constant(up), 32)
        };
        if width == 32 {
            shifted
        } else {
            binary(
                BinaryOp::ShiftArithmeticRight,
                shifted,
                constant(32 - width),
                32,
            )
        }
    } else {
        let shifted = if lsb == 0 {
            read(rn)
        } else {
            binary(BinaryOp::ShiftRight, read(rn), constant(lsb), 32)
        };
        if width == 32 {
            shifted
        } else {
            binary(BinaryOp::And, shifted, constant(mask(width)), 32)
        }
    })
}

/// Rd with bits `lsb` to `msb` replaced by the low bits of Rn, or cleared.
fn insert(rd: u32, rn: Option<u32>, lsb: u32, msb: u32) -> Option<Value> {
    if msb < lsb {
        return None;
    }
    let width = msb - lsb + 1;
    let field = mask(width) << lsb;
    let kept = binary(BinaryOp::And, read(rd), constant(!field), 32);
    let Some(rn) = rn else {
        return Some(kept);
    };
    let low = binary(BinaryOp::And, read(rn), constant(mask(width)), 32);
    let placed = if lsb == 0 {
        low
    } else {
        binary(BinaryOp::ShiftLeft, low, constant(lsb), 32)
    };
    Some(binary(BinaryOp::Or, kept, placed, 32))
}

/// The low `bits` of `value`, zero- or sign-extended to 32 bits.
fn extend(value: Value, signed: bool, bits: u32) -> Value {
    if signed {
        let up = binary(BinaryOp::ShiftLeft, value, constant(32 - bits), 32);
        binary(BinaryOp::ShiftArithmeticRight, up, constant(32 - bits), 32)
    } else {
        binary(BinaryOp::And, value, constant(mask(bits)), 32)
    }
}

/// `Rn + extend(ROR(Rm, rotation))`, or the extend alone when Rn is PC.
fn extend_add(rn: u32, rm: u32, rotation: u32, signed: bool, bits: u32) -> Value {
    let rotated = if rotation == 0 {
        read(rm)
    } else {
        binary(BinaryOp::RotateRight, read(rm), constant(rotation), 32)
    };
    let extended = extend(rotated, signed, bits);
    if rn == PC {
        extended
    } else {
        binary(BinaryOp::Add, read(rn), extended, 32)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{
        ARM32_INDIRECT_IR_SCHEMA_VERSION, Effect, LiftStatus, Location, lift_record, register,
    };
    use super::*;
    use crate::analysis::InstructionRecord;
    use crate::arm32::ArmMode;
    use crate::decompile::eval::binary as evaluate;

    fn lifted(mode: ArmMode, hex: &str, schema: u32) -> (LiftStatus, Vec<Effect>) {
        let size = (hex.len() / 2) as u32;
        let record = InstructionRecord {
            address: 0x1000,
            size,
            bytes: crate::analysis::RecordBytes::from_hex(hex).unwrap(),
            text: String::new(),
            flow: "next".into(),
            successors: smallvec::smallvec![0x1000 + u64::from(size)],
            jump_table: None,
            go_call: None,
            pe_import: None,
            xbe_kernel_import: None,
            thumb_it: None,
        };
        let lifted = lift_record(&record, mode, schema);
        (lifted.status, lifted.effects)
    }

    /// The value written to `rd`, with every register read as `registers`
    /// gives it.
    fn result(mode: ArmMode, hex: &str, rd: u32, registers: &[u32; 16]) -> u32 {
        let (status, effects) = lifted(mode, hex, ARM32_INDIRECT_IR_SCHEMA_VERSION);
        assert_eq!(status, LiftStatus::Exact, "{hex}");
        let (_, before) = lifted(mode, hex, ARM32_INDIRECT_IR_SCHEMA_VERSION - 1);
        assert!(
            !matches!(before.as_slice(), [Effect::Write { .. }]),
            "{hex} is new in schema 61"
        );
        let [
            Effect::Write {
                destination: Location::Register { slice },
                value,
                ..
            },
        ] = effects.as_slice()
        else {
            panic!("{hex}: {effects:?}");
        };
        assert_eq!(*slice, register(rd), "{hex}");
        value_of(value, registers)
    }

    fn value_of(value: &Value, registers: &[u32; 16]) -> u32 {
        match value {
            Value::Constant { value, .. } => *value as u32,
            Value::Read { location } => match location.as_ref() {
                Location::Register { slice } => {
                    let number: usize = slice.root.strip_prefix("arm_r").unwrap().parse().unwrap();
                    registers[number]
                }
                other => panic!("{other:?}"),
            },
            Value::Binary {
                op,
                left,
                right,
                bits,
            } => evaluate(
                *op,
                u128::from(value_of(left, registers)),
                u128::from(value_of(right, registers)),
                *bits,
            ) as u32,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn bitfield_extracts_and_inserts_compute_the_architectural_value() {
        let mut registers = [0u32; 16];
        registers[0] = 0x8765_4321;
        registers[1] = 0xffff_ffff;
        registers[2] = 0x0000_00a5;
        registers[6] = 0x1234_5678;
        let thumb = ArmMode::Thumb;
        // ubfx r6, r0, #1, #16 (libopencm3 adc-dac-printf main).
        assert_eq!(
            result(thumb, "c0f34f06", 6, &registers),
            (0x8765_4321 >> 1) & 0xffff
        );
        // sbfx r3, r0, #28, #4: the top nibble 0x8, sign-extended.
        assert_eq!(result(thumb, "40f30373", 3, &registers), 0xffff_fff8);
        // bfi r6, r2, #8, #8: bits 8-15 of r6 become 0xa5.
        assert_eq!(result(thumb, "62f30f26", 6, &registers), 0x1234_a578);
        // bfc r6, #4, #8.
        assert_eq!(result(thumb, "6ff30b16", 6, &registers), 0x1234_5008);
        let arm = ArmMode::Arm;
        // ubfx r3, r0, #4, #8 (A32).
        assert_eq!(result(arm, "5032e7e7", 3, &registers), 0x32);
        // sbfx r3, r0, #0, #16 (A32): 0x4321, positive.
        assert_eq!(result(arm, "5030afe7", 3, &registers), 0x4321);
        // bfi r6, r2, #0, #4 (A32).
        assert_eq!(result(arm, "1260c3e7", 6, &registers), 0x1234_5675);
        // lsb + width above 32 and msb below lsb are unpredictable.
        assert!(thumb32(0xf3c0, 0x7f1f).is_none());
        assert!(thumb32(0xf360, 0x1102).is_none());
    }

    #[test]
    fn extends_rotate_extend_and_add() {
        let mut registers = [0u32; 16];
        registers[1] = 0x1234_80f0;
        registers[2] = 0x0000_1000;
        let thumb = ArmMode::Thumb;
        // sxth r0, r1; sxtb r0, r1; uxth r0, r1 (16-bit).
        assert_eq!(result(thumb, "08b2", 0, &registers), 0xffff_80f0);
        assert_eq!(result(thumb, "48b2", 0, &registers), 0xffff_fff0);
        assert_eq!(result(thumb, "88b2", 0, &registers), 0x80f0);
        // uxtb.w r0, r1, ror #8: 0x80.
        assert_eq!(result(thumb, "5ffa91f0", 0, &registers), 0x80);
        // sxtah r0, r2, r1: 0x1000 + 0xffff80f0.
        assert_eq!(
            result(thumb, "02fa81f0", 0, &registers),
            0x1000u32.wrapping_add(0xffff_80f0)
        );
        let arm = ArmMode::Arm;
        // uxth r0, r1 (A32); sxtb r0, r1, ror #16 (A32): 0x34.
        assert_eq!(result(arm, "7100ffe6", 0, &registers), 0x80f0);
        assert_eq!(result(arm, "7108afe6", 0, &registers), 0x34);
    }
}
