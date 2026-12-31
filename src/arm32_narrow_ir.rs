//! 16-bit Thumb data processing that sets flags outside an IT block, from IR
//! schema 61 (`ARM32_INDIRECT_IR_SCHEMA_VERSION`). Earlier schemas leave
//! these instructions opaque.
//!
//! - `LSLS`, `LSRS` and `ASRS Rd, Rm, #imm`: the shifted value, and N, Z
//!   and C (the last bit shifted out) by `FlagRule::Arm32ShiftCarry`. An
//!   immediate of 0 means 32 for `LSRS` and `ASRS` (`LSLS #0` is `MOVS`,
//!   lifted before this schema).
//! - `LSLS`, `LSRS` and `ASRS Rdn, Rm` (register): the value shifted by the
//!   low byte of Rm, and the flags by `FlagRule::Arm32ShiftCarry` with that
//!   count: a count of 0 keeps C, and past 32 C is 0 (or the sign bit for
//!   `ASRS`). `RORS` stays unmodeled.
//! - `NEGS Rd, Rn` (`RSBS Rd, Rn, #0`): `0 - Rn` with the flags of the
//!   subtraction.
//! - `MULS Rdm, Rn, Rdm`: the low 32 bits of the product; N and Z from it,
//!   C and V unchanged (ARMv6 and later).
//! - `BICS Rdn, Rm` and `MVNS Rd, Rm`: `Rdn & ~Rm` and `~Rm`; N and Z from
//!   the result, C and V unchanged (no shift).
//!
//! Inside an IT block these encodings do not set flags; the IT lifter keeps
//! them as before.

use super::{
    BinaryOp, Effect, FlagRule, LiftStatus, Location, Value, binary, constant, read, register,
};

type Lifted = (LiftStatus, Vec<Effect>);

pub(super) fn lift(halfword: u16) -> Option<Lifted> {
    let word = u32::from(halfword);
    let rd = word & 7;
    let rm = (word >> 3) & 7;
    match halfword {
        0x0040..=0x17ff => {
            let kind = (word >> 11) & 3;
            let imm5 = (word >> 6) & 0x1f;
            let (op, count) = match (kind, imm5) {
                (0, _) => (BinaryOp::ShiftLeft, imm5),
                (1, 0) => (BinaryOp::ShiftRight, 32),
                (1, _) => (BinaryOp::ShiftRight, imm5),
                (2, 0) => (BinaryOp::ShiftArithmeticRight, 32),
                (2, _) => (BinaryOp::ShiftArithmeticRight, imm5),
                _ => return None,
            };
            // The value of a shift by 32: zero, or 31 copies of the sign.
            let value = match (op, count) {
                (BinaryOp::ShiftRight, 32) => constant(0),
                (BinaryOp::ShiftArithmeticRight, 32) => binary(op, read(rm), constant(31), 32),
                _ => binary(op, read(rm), constant(count), 32),
            };
            Some(with_flags(
                rd,
                value,
                op,
                FlagRule::Arm32ShiftCarry,
                read(rm),
                constant(count),
            ))
        }
        // LSLS, LSRS and ASRS Rdn, Rm: a shift by the low byte of Rm. The
        // IR shifts give 0 (LSL, LSR) or 32 copies of the sign (ASR) for a
        // count past 31, as the Arm ARM's Shift_C does.
        0x4080..=0x413f => {
            let op = match (word >> 6) & 0xf {
                2 => BinaryOp::ShiftLeft,
                3 => BinaryOp::ShiftRight,
                _ => BinaryOp::ShiftArithmeticRight,
            };
            let count = binary(BinaryOp::And, read(rm), constant(0xff), 32);
            Some(with_flags(
                rd,
                binary(op, read(rd), count.clone(), 32),
                op,
                FlagRule::Arm32ShiftCarry,
                read(rd),
                count,
            ))
        }
        // NEGS Rd, Rn.
        0x4240..=0x427f => Some(with_flags(
            rd,
            binary(BinaryOp::Subtract, constant(0), read(rm), 32),
            BinaryOp::Subtract,
            FlagRule::Arm32Subtract,
            constant(0),
            read(rm),
        )),
        // MULS Rdm, Rn, Rdm.
        0x4340..=0x437f => Some(with_flags(
            rd,
            binary(BinaryOp::Multiply, read(rm), read(rd), 32),
            BinaryOp::Multiply,
            FlagRule::Arm32LogicKeepCv,
            read(rm),
            read(rd),
        )),
        // BICS Rdn, Rm.
        0x4380..=0x43bf => {
            let inverted = binary(BinaryOp::Xor, read(rm), constant(u32::MAX), 32);
            Some(with_flags(
                rd,
                binary(BinaryOp::And, read(rd), inverted.clone(), 32),
                BinaryOp::And,
                FlagRule::Arm32LogicKeepCv,
                read(rd),
                inverted,
            ))
        }
        // MVNS Rd, Rm.
        0x43c0..=0x43ff => Some(with_flags(
            rd,
            binary(BinaryOp::Xor, read(rm), constant(u32::MAX), 32),
            BinaryOp::Xor,
            FlagRule::Arm32LogicKeepCv,
            read(rm),
            constant(u32::MAX),
        )),
        _ => None,
    }
}

fn with_flags(
    rd: u32,
    value: Value,
    op: BinaryOp,
    rule: FlagRule,
    left: Value,
    right: Value,
) -> Lifted {
    (
        LiftStatus::Exact,
        vec![
            Effect::Write {
                destination: Location::Register {
                    slice: register(rd),
                },
                value,
                zero_extend_upper: false,
            },
            Effect::Flags {
                op,
                rule,
                left,
                right,
                bits: 32,
            },
        ],
    )
}

#[cfg(test)]
mod tests {
    use super::super::{ARM32_INDIRECT_IR_SCHEMA_VERSION, lift_record};
    use super::*;
    use crate::analysis::InstructionRecord;
    use crate::arm32::ArmMode;
    use crate::decompile::eval::{FlagsValue, flags};

    fn lifted(hex: &str, schema: u32) -> (LiftStatus, Vec<Effect>) {
        let record = InstructionRecord {
            address: 0x1000,
            size: 2,
            bytes: crate::analysis::RecordBytes::from_hex(hex).unwrap(),
            text: String::new(),
            flow: "next".into(),
            successors: smallvec::smallvec![0x1002],
            jump_table: None,
            go_call: None,
            pe_import: None,
            xbe_kernel_import: None,
            thumb_it: None,
        };
        let lifted = lift_record(&record, ArmMode::Thumb, schema);
        (lifted.status, lifted.effects)
    }

    fn shift(
        rd: u32,
        op: BinaryOp,
        rm: u32,
        count: u32,
        value: Value,
    ) -> (LiftStatus, Vec<Effect>) {
        with_flags(
            rd,
            value,
            op,
            FlagRule::Arm32ShiftCarry,
            read(rm),
            constant(count),
        )
    }

    #[test]
    fn thumb16_immediate_shifts_set_the_carry_out_from_schema_61() {
        // lsls r1, r0, #1; lsrs r1, r1, #2; asrs r2, r3, #31; lsrs r0, r1, #32;
        // asrs r0, r1, #32.
        for (hex, expected) in [
            (
                "4100",
                shift(
                    1,
                    BinaryOp::ShiftLeft,
                    0,
                    1,
                    binary(BinaryOp::ShiftLeft, read(0), constant(1), 32),
                ),
            ),
            (
                "8908",
                shift(
                    1,
                    BinaryOp::ShiftRight,
                    1,
                    2,
                    binary(BinaryOp::ShiftRight, read(1), constant(2), 32),
                ),
            ),
            (
                "da17",
                shift(
                    2,
                    BinaryOp::ShiftArithmeticRight,
                    3,
                    31,
                    binary(BinaryOp::ShiftArithmeticRight, read(3), constant(31), 32),
                ),
            ),
            ("0808", shift(0, BinaryOp::ShiftRight, 1, 32, constant(0))),
            (
                "0810",
                shift(
                    0,
                    BinaryOp::ShiftArithmeticRight,
                    1,
                    32,
                    binary(BinaryOp::ShiftArithmeticRight, read(1), constant(31), 32),
                ),
            ),
        ] {
            assert_eq!(
                lifted(hex, ARM32_INDIRECT_IR_SCHEMA_VERSION),
                expected,
                "{hex}"
            );
            let (status, _) = lifted(hex, ARM32_INDIRECT_IR_SCHEMA_VERSION - 1);
            assert_eq!(status, LiftStatus::Opaque, "{hex}");
        }
    }

    #[test]
    fn shift_carry_is_the_last_bit_shifted_out() {
        let previous = FlagsValue {
            c: Some(false),
            v: Some(true),
            ..FlagsValue::default()
        };
        let carry = |op, left: u128, count: u128| {
            let value = flags(
                FlagRule::Arm32ShiftCarry,
                op,
                Some(left),
                Some(count),
                32,
                Some(&previous),
            )
            .unwrap();
            assert_eq!(value.v, Some(true), "V is preserved");
            (value.n, value.z, value.c)
        };
        // LSLS #1 of 0x80000000: zero, carry out of bit 31.
        assert_eq!(
            carry(BinaryOp::ShiftLeft, 0x8000_0000, 1),
            (Some(false), Some(true), Some(true))
        );
        // LSLS #4 of 0x0f000001: 0xf0000010, bit 28 out (0).
        assert_eq!(
            carry(BinaryOp::ShiftLeft, 0x0f00_0001, 4),
            (Some(true), Some(false), Some(false))
        );
        // LSRS #1 of 3: 1, bit 0 out.
        assert_eq!(
            carry(BinaryOp::ShiftRight, 3, 1),
            (Some(false), Some(false), Some(true))
        );
        // LSRS #32 of 0x80000000: zero, bit 31 out.
        assert_eq!(
            carry(BinaryOp::ShiftRight, 0x8000_0000, 32),
            (Some(false), Some(true), Some(true))
        );
        // ASRS #4 of 0x80000008: 0xf8000000, bit 3 out.
        assert_eq!(
            carry(BinaryOp::ShiftArithmeticRight, 0x8000_0008, 4),
            (Some(true), Some(false), Some(true))
        );
        // ASRS #32 of 0x7fffffff: zero, bit 31 out (0).
        assert_eq!(
            carry(BinaryOp::ShiftArithmeticRight, 0x7fff_ffff, 32),
            (Some(false), Some(true), Some(false))
        );
    }

    /// `lsls r0, r1`, `lsrs r2, r3` and `asrs r4, r5` (GCC's
    /// `x << n` at -O2 outside an IT block): the shift count is the low
    /// byte of the second register.
    #[test]
    fn thumb16_register_shifts_count_by_the_low_byte_from_schema_61() {
        for (hex, rd, op, rm) in [
            ("8840", 0, BinaryOp::ShiftLeft, 1),
            ("da40", 2, BinaryOp::ShiftRight, 3),
            ("2c41", 4, BinaryOp::ShiftArithmeticRight, 5),
        ] {
            let count = binary(BinaryOp::And, read(rm), constant(0xff), 32);
            assert_eq!(
                lifted(hex, ARM32_INDIRECT_IR_SCHEMA_VERSION),
                with_flags(
                    rd,
                    binary(op, read(rd), count.clone(), 32),
                    op,
                    FlagRule::Arm32ShiftCarry,
                    read(rd),
                    count,
                ),
                "{hex}"
            );
            let (status, _) = lifted(hex, ARM32_INDIRECT_IR_SCHEMA_VERSION - 1);
            assert_eq!(status, LiftStatus::Opaque, "{hex}");
        }
        // RORS r0, r1 stays unmodeled.
        let (status, _) = lifted("c841", ARM32_INDIRECT_IR_SCHEMA_VERSION);
        assert_ne!(status, LiftStatus::Exact);
    }

    /// Shift_C by a register's low byte (Arm ARM): 0 keeps the value and C;
    /// 32 shifts every bit out; past 32 a logical shift leaves 0 with C
    /// clear and an arithmetic one the sign everywhere.
    #[test]
    fn register_shift_carry_covers_zero_and_counts_past_32() {
        let previous = FlagsValue {
            c: Some(true),
            v: Some(false),
            ..FlagsValue::default()
        };
        let carry = |op, left: u128, count: u128| {
            let value = flags(
                FlagRule::Arm32ShiftCarry,
                op,
                Some(left),
                Some(count),
                32,
                Some(&previous),
            )
            .unwrap();
            assert_eq!(value.v, Some(false), "V is preserved");
            (value.n, value.z, value.c)
        };
        // LSLS by 0 of 0x80000000: unchanged, C kept (set).
        assert_eq!(
            carry(BinaryOp::ShiftLeft, 0x8000_0000, 0),
            (Some(true), Some(false), Some(true))
        );
        // LSLS by 32 of 1: zero, bit 0 out.
        assert_eq!(
            carry(BinaryOp::ShiftLeft, 1, 32),
            (Some(false), Some(true), Some(true))
        );
        // LSRS by 33 of 0xffffffff: zero, C clear.
        assert_eq!(
            carry(BinaryOp::ShiftRight, 0xffff_ffff, 33),
            (Some(false), Some(true), Some(false))
        );
        // ASRS by 200 of 0x80000000: all ones, C set; of 0x7fffffff: zero.
        assert_eq!(
            carry(BinaryOp::ShiftArithmeticRight, 0x8000_0000, 200),
            (Some(true), Some(false), Some(true))
        );
        assert_eq!(
            carry(BinaryOp::ShiftArithmeticRight, 0x7fff_ffff, 200),
            (Some(false), Some(true), Some(false))
        );
    }

    #[test]
    fn thumb16_negs_muls_bics_and_mvns_are_exact_from_schema_61() {
        let not = |rm| binary(BinaryOp::Xor, read(rm), constant(u32::MAX), 32);
        for (hex, expected) in [
            // negs r3, r3
            (
                "5b42",
                with_flags(
                    3,
                    binary(BinaryOp::Subtract, constant(0), read(3), 32),
                    BinaryOp::Subtract,
                    FlagRule::Arm32Subtract,
                    constant(0),
                    read(3),
                ),
            ),
            // muls r0, r1, r0
            (
                "4843",
                with_flags(
                    0,
                    binary(BinaryOp::Multiply, read(1), read(0), 32),
                    BinaryOp::Multiply,
                    FlagRule::Arm32LogicKeepCv,
                    read(1),
                    read(0),
                ),
            ),
            // bics r2, r1
            (
                "8a43",
                with_flags(
                    2,
                    binary(BinaryOp::And, read(2), not(1), 32),
                    BinaryOp::And,
                    FlagRule::Arm32LogicKeepCv,
                    read(2),
                    not(1),
                ),
            ),
            // mvns r1, r2
            (
                "d143",
                with_flags(
                    1,
                    not(2),
                    BinaryOp::Xor,
                    FlagRule::Arm32LogicKeepCv,
                    read(2),
                    constant(u32::MAX),
                ),
            ),
        ] {
            assert_eq!(
                lifted(hex, ARM32_INDIRECT_IR_SCHEMA_VERSION),
                expected,
                "{hex}"
            );
            let (status, _) = lifted(hex, ARM32_INDIRECT_IR_SCHEMA_VERSION - 1);
            assert_eq!(status, LiftStatus::Opaque, "{hex}");
        }
    }
}
