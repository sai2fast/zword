//! Load and store multiple with a base register other than SP, from IR
//! schema 61 (`ARM32_INDIRECT_IR_SCHEMA_VERSION`); in A32 SP too, without
//! write-back, from schema 62 (`ARM32_FRAMES_IR_SCHEMA_VERSION`). Earlier
//! schemas leave these instructions opaque; `PUSH`, `POP` and the other SP
//! forms are the stack lifter's (`arm32_stack_ir`).
//!
//! - `STM` (`STMIA`, `STMDB`, and in A32 also `STMIB`, `STMDA`): the listed
//!   registers, lowest first, to consecutive words from the start address
//!   the addressing mode gives (`Rn`, `Rn - 4n`, `Rn + 4`, `Rn - 4n + 4`).
//! - `LDM` of the same forms without the PC: each listed register from its
//!   word, all addresses from the original `Rn`.
//! - With write-back, `Rn` moves by `4n` up (increment) or down
//!   (decrement); a 16-bit Thumb `LDM` writes back only when `Rn` is not
//!   in the list, as the encoding defines.
//!
//! Only the unconditional A32 forms, and the T32 and 16-bit forms outside
//! an IT block, are lifted. Register lists the Arm ARM makes UNPREDICTABLE
//! (a stored or written-back `Rn` in the list, SP or PC where not allowed,
//! fewer than two registers in a 32-bit encoding) and the user-register
//! and exception-return forms (A32 `^`) stay unmodeled.

use super::{
    ArmMode, BinaryOp, Effect, LiftStatus, Lifted, Location, binary, constant, memory, read,
    read_location, register,
};

const SP: u32 = 13;
const PC: u32 = 15;

struct Block {
    load: bool,
    base: u32,
    list: u16,
    /// Increment (IA, IB) or decrement (DA, DB).
    increment: bool,
    /// The address moves before the first transfer (IB, DB) or after the
    /// last (IA, DA).
    before: bool,
    writeback: bool,
}

/// `frames` is IR schema 62: an A32 block through SP without write-back.
pub(super) fn lift(mode: ArmMode, bytes: &[u8], frames: bool) -> Option<Lifted> {
    let block = match (mode, bytes) {
        (ArmMode::Thumb, &[lo, hi]) => decode_t16(u16::from_le_bytes([lo, hi]))?,
        (ArmMode::Thumb, &[b0, b1, b2, b3]) => {
            decode_t32(u16::from_le_bytes([b0, b1]), u16::from_le_bytes([b2, b3]))?
        }
        (ArmMode::Arm, &[b0, b1, b2, b3]) => {
            decode_a32(u32::from_le_bytes([b0, b1, b2, b3]), frames)?
        }
        _ => return None,
    };
    Some(lift_block(&block))
}

fn lift_block(block: &Block) -> Lifted {
    let count = block.list.count_ones();
    let bytes = i64::from(count) * 4;
    let start = match (block.increment, block.before) {
        (true, false) => 0,
        (true, true) => 4,
        (false, true) => -bytes,
        (false, false) => -bytes + 4,
    };
    let registers: Vec<u32> = (0..16).filter(|&r| block.list & (1 << r) != 0).collect();
    let mut effects = Vec::with_capacity(registers.len() + 1);
    if block.load {
        for (index, &rt) in registers.iter().enumerate() {
            effects.push(Effect::Write {
                destination: Location::Register {
                    slice: register(rt),
                },
                value: read_location(memory(block.base, start + 4 * index as i64)),
                zero_extend_upper: false,
            });
        }
    } else {
        let Location::Memory { address, .. } = memory(block.base, start) else {
            unreachable!("memory helper produces a memory location");
        };
        effects.push(Effect::StoreWords32 {
            address,
            values: registers.iter().map(|&rt| read(rt)).collect(),
        });
    }
    if block.writeback {
        let op = if block.increment {
            BinaryOp::Add
        } else {
            BinaryOp::Subtract
        };
        effects.push(Effect::Write {
            destination: Location::Register {
                slice: register(block.base),
            },
            value: binary(op, read(block.base), constant(count * 4), 32),
            zero_extend_upper: false,
        });
    }
    (LiftStatus::Exact, effects)
}

/// `STMIA Rn!, {list}` (1100 0 Rn list) and `LDMIA Rn{!}, {list}`
/// (1100 1 Rn list), low registers only.
fn decode_t16(halfword: u16) -> Option<Block> {
    if halfword & 0xf000 != 0xc000 {
        return None;
    }
    let load = halfword & 0x0800 != 0;
    let base = u32::from((halfword >> 8) & 7);
    let list = halfword & 0xff;
    if list == 0 {
        return None;
    }
    let in_list = list & (1 << base) != 0;
    if !load && in_list {
        // A stored base other than the lowest register is UNKNOWN.
        return None;
    }
    Some(Block {
        load,
        base,
        list,
        increment: true,
        before: false,
        writeback: !(load && in_list),
    })
}

/// `STM`/`LDM` (IA, encoding T2) and `STMDB`/`LDMDB` (T1):
/// `1110 100 op 0 W L Rn | P M 0 list(13)`.
fn decode_t32(first: u16, second: u16) -> Option<Block> {
    let increment = match first & 0xffc0 {
        0xe880 => true,
        0xe900 => false,
        _ => return None,
    };
    if first & 0x0010 != 0 && second & 0x8000 != 0 {
        return None; // LDM with the PC: a branch.
    }
    let load = first & 0x0010 != 0;
    let writeback = first & 0x0020 != 0;
    let base = u32::from(first & 0xf);
    let list = second;
    // SP never; the PC only in a load (excluded above); M and P not both.
    if base == PC
        || base == SP
        || list & (1 << SP) != 0
        || (!load && list & (1 << PC) != 0)
        || list.count_ones() < 2
        || (writeback && list & (1 << base) != 0)
    {
        return None;
    }
    Some(Block {
        load,
        base,
        list,
        increment,
        before: !increment,
        writeback,
    })
}

/// A32 `LDM`/`STM` (cond 100 P U 0 W L Rn list), unconditional, without
/// the user-register bit.
fn decode_a32(word: u32, frames: bool) -> Option<Block> {
    if word & 0xfe40_0000 != 0xe800_0000 {
        return None;
    }
    let load = word & 0x0010_0000 != 0;
    let writeback = word & 0x0020_0000 != 0;
    let increment = word & 0x0080_0000 != 0;
    let before = word & 0x0100_0000 != 0;
    let base = (word >> 16) & 0xf;
    let list = word as u16;
    // SP as the base only without write-back (`STM SP, {r1, r2}`, from
    // schema 62): those with write-back are PUSH, POP and the stack
    // lifter's other forms.
    if base == PC
        || (base == SP && !(frames && !writeback && list & (1 << SP) == 0))
        || list == 0
        || list & (1 << PC) != 0
        || (writeback && list & (1 << base) != 0)
    {
        return None;
    }
    Some(Block {
        load,
        base,
        list,
        increment,
        before,
        writeback,
    })
}

#[cfg(test)]
mod tests {
    use super::super::{ARM32_INDIRECT_IR_SCHEMA_VERSION, InstructionRecord, lift_record};
    use super::*;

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
        let ir = lift_record(&record, mode, schema);
        (ir.status, ir.effects)
    }

    fn store(base: u32, displacement: i64, values: &[u32]) -> Effect {
        let Location::Memory { address, .. } = memory(base, displacement) else {
            unreachable!()
        };
        Effect::StoreWords32 {
            address,
            values: values.iter().map(|&r| read(r)).collect(),
        }
    }

    fn load(rt: u32, base: u32, displacement: i64) -> Effect {
        Effect::Write {
            destination: Location::Register {
                slice: register(rt),
            },
            value: read_location(memory(base, displacement)),
            zero_extend_upper: false,
        }
    }

    fn moved(base: u32, op: BinaryOp, bytes: u32) -> Effect {
        Effect::Write {
            destination: Location::Register {
                slice: register(base),
            },
            value: binary(op, read(base), constant(bytes), 32),
            zero_extend_upper: false,
        }
    }

    /// Encodings from `arm-none-eabi-objdump -d` of GCC 13 Cortex-M4 code
    /// (`stmia.w ip, {r0, r1}`) and of the assembler.
    #[test]
    fn block_transfers_with_a_general_base_are_exact_from_schema_61() {
        use ArmMode::{Arm, Thumb};
        for (mode, hex, effects) in [
            // stmia.w ip, {r0, r1}
            (Thumb, "8ce80300", vec![store(12, 0, &[0, 1])]),
            // stmia r3!, {r0, r1, r2}
            (
                Thumb,
                "07c3",
                vec![store(3, 0, &[0, 1, 2]), moved(3, BinaryOp::Add, 12)],
            ),
            // ldmia r3!, {r0, r1}
            (
                Thumb,
                "03cb",
                vec![load(0, 3, 0), load(1, 3, 4), moved(3, BinaryOp::Add, 8)],
            ),
            // ldmia r0, {r0, r1}: the base is in the list, no write-back
            (Thumb, "03c8", vec![load(0, 0, 0), load(1, 0, 4)]),
            // ldmia.w r4!, {r0, r1, r2, r3}
            (
                Thumb,
                "b4e80f00",
                vec![
                    load(0, 4, 0),
                    load(1, 4, 4),
                    load(2, 4, 8),
                    load(3, 4, 12),
                    moved(4, BinaryOp::Add, 16),
                ],
            ),
            // stmdb r4!, {r0, r1}
            (
                Thumb,
                "24e90300",
                vec![store(4, -8, &[0, 1]), moved(4, BinaryOp::Subtract, 8)],
            ),
            // stmia r0, {r1, r2} / ldmib r0!, {r1, r2} / stmda r0, {r1, r2}
            (Arm, "060080e8", vec![store(0, 0, &[1, 2])]),
            (
                Arm,
                "0600b0e9",
                vec![load(1, 0, 4), load(2, 0, 8), moved(0, BinaryOp::Add, 8)],
            ),
            (Arm, "060000e8", vec![store(0, -4, &[1, 2])]),
            // stmia.w r3!, {r0, r1}
            (
                Thumb,
                "a3e80300",
                vec![store(3, 0, &[0, 1]), moved(3, BinaryOp::Add, 8)],
            ),
        ] {
            let (status, actual) = lifted(mode, hex, ARM32_INDIRECT_IR_SCHEMA_VERSION);
            assert_eq!(status, LiftStatus::Exact, "{hex}");
            assert_eq!(actual, effects, "{hex}");
            let (status, _) = lifted(mode, hex, ARM32_INDIRECT_IR_SCHEMA_VERSION - 1);
            assert_ne!(status, LiftStatus::Exact, "{hex} before schema 61");
        }
    }

    /// `STM SP, {r1, r2}` and `LDM SP, {r1, r2}` (no write-back, SP not in
    /// the list) are plain blocks from schema 62; schema 61 leaves them.
    #[test]
    fn a32_blocks_through_sp_lift_from_schema_62() {
        use crate::ir::ARM32_FRAMES_IR_SCHEMA_VERSION as SCHEMA;
        for (hex, effects) in [
            ("06008de8", vec![store(13, 0, &[1, 2])]),
            ("06009de8", vec![load(1, 13, 0), load(2, 13, 4)]),
        ] {
            let (status, actual) = lifted(ArmMode::Arm, hex, SCHEMA);
            assert_eq!(status, LiftStatus::Exact, "{hex}");
            assert_eq!(actual, effects, "{hex}");
            let (status, _) = lifted(ArmMode::Arm, hex, SCHEMA - 1);
            assert_ne!(status, LiftStatus::Exact, "{hex} before schema 62");
        }
    }

    #[test]
    fn unpredictable_and_other_block_forms_are_left_alone() {
        for (mode, hex) in [
            (ArmMode::Thumb, "0fc3"),     // stmia r3!, {r0-r3}: r3 stored, not lowest
            (ArmMode::Thumb, "a0e80300"), // stmia.w r0!, {r0, r1}: written-back base in the list
            (ArmMode::Thumb, "8ce80100"), // stmia.w ip, {r0}: one register
            (ArmMode::Thumb, "bde80300"), // ldmia.w sp!, {r0, r1}: the stack lifter's
            (ArmMode::Arm, "06008018"),   // stmiane r0, {r1, r2}
            (ArmMode::Arm, "0600ade8"),   // stmia sp!, {r1, r2}: the stack lifter's
            (ArmMode::Arm, "0600c0e8"),   // stmia r0, {r1, r2}^
            (ArmMode::Arm, "068090e8"),   // ldm r0, {r1, r2, pc}
        ] {
            let bytes: Vec<u8> = (0..hex.len())
                .step_by(2)
                .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
                .collect();
            assert!(lift(mode, &bytes, true).is_none(), "{hex}");
        }
    }
}
