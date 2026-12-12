//! Scalar single- and double-precision encodings from Arm DDI 0602.
//! https://developer.arm.com/documentation/ddi0602/latest/

use super::super::{Aarch64FloatFixedOp, Aarch64FloatOp, Aarch64RoundingMode};
use super::{Effect, LiftStatus, Location, RegisterSlice, SelectCondition, Value};

const VECTOR_BITS: u8 = 128;

pub(super) fn lift(word: u32, pe_gaps: bool) -> Option<(LiftStatus, Vec<Effect>)> {
    use Aarch64FloatOp::*;

    // Scalar FP data processing and FP/general register transfers.
    if word & 0x7e00_0000 != 0x1e00_0000 {
        return None;
    }
    let bits = scalar_bits(word)?;
    let rd = word & 31;
    let rn = (word >> 5) & 31;
    let rm = (word >> 16) & 31;
    let unary_merge = (!pe_gaps).then_some(rd);
    let left = || read_vector(rn, bits);
    let right = || read_vector(rm, bits);

    let op = match word & 0xff20_fc00 {
        0x1e20_2800 => Some(Add),
        0x1e20_3800 => Some(Subtract),
        0x1e20_0800 => Some(Multiply),
        0x1e20_1800 => Some(Divide),
        _ => None,
    };
    if let Some(op) = op {
        return Some(fp(op, bits, vec![left(), right()], Some((rd, Some(rn)))));
    }

    let op = match word & 0xff20_8000 {
        0x1f00_0000 => Some(FusedMultiplyAdd),
        0x1f00_8000 => Some(FusedMultiplySubtract),
        0x1f20_0000 => Some(NegatedFusedMultiplyAdd),
        0x1f20_8000 => Some(NegatedFusedMultiplySubtract),
        _ => None,
    };
    if let Some(op) = op {
        let ra = (word >> 10) & 31;
        return Some(fp(
            op,
            bits,
            vec![left(), right(), read_vector(ra, bits)],
            Some((rd, Some(ra))),
        ));
    }

    let op = match word & 0xff3f_fc00 {
        0x1e20_c000 => Some(Abs),
        0x1e21_4000 => Some(Negate),
        0x1e21_c000 => Some(SquareRoot),
        _ => None,
    };
    if let Some(op) = op {
        return Some(fp(op, bits, vec![left()], Some((rd, unary_merge))));
    }

    match word & 0xffff_fc00 {
        0x1e22_c000 => return Some(fp(Convert, 64, vec![left()], Some((rd, unary_merge)))),
        0x1e62_4000 => return Some(fp(Convert, 32, vec![left()], Some((rd, unary_merge)))),
        0x1e26_0000 | 0x9e66_0000 => {
            return Some(super::exact_write(rd, bits, false, left()));
        }
        0x1e27_0000 | 0x9e67_0000 => {
            return Some(write_vector(rd, super::read(rn, bits, false)));
        }
        _ => {}
    }

    if pe_gaps && word & 0xff20_0c00 == 0x1e20_0400 {
        let code = ((word >> 12) & 15) as u8;
        let signaling = word & 0x10 != 0;
        let fallback = (word & 15) as u8;
        return Some(fp(
            ConditionalCompare {
                code,
                fallback,
                signaling,
            },
            bits,
            vec![left(), right()],
            None,
        ));
    }

    if word & 0xff20_fc07 == 0x1e20_2000 {
        let op = if word & 0x10 == 0 {
            Compare
        } else {
            CompareSignaling
        };
        let rhs = if word & 8 == 0 {
            right()
        } else {
            // The canonical compare-to-zero encoding has the unused Rm field clear.
            if rm != 0 {
                return None;
            }
            super::constant(0, bits)
        };
        return Some(fp(op, bits, vec![left(), rhs], None));
    }

    let value = if word & 0xff3f_fc00 == 0x1e20_4000 {
        left()
    } else if word & 0xff20_1fe0 == 0x1e20_1000 {
        super::constant(expand_immediate(u64::from((word >> 13) & 0xff), bits), bits)
    } else if word & 0xff20_0c00 == 0x1e20_0c00 {
        let code = ((word >> 12) & 15) as u8;
        // ConditionHolds returns true for both AL and NV.
        if code < 14 {
            Value::Select {
                condition: SelectCondition::Aarch64 { code },
                when_true: Box::new(left()),
                when_false: Box::new(right()),
                bits: bits.into(),
            }
        } else {
            left()
        }
    } else {
        return None;
    };
    Some(write_vector(rd, value))
}

pub(super) fn lift_extrema(word: u32) -> Option<(LiftStatus, Vec<Effect>)> {
    use Aarch64FloatOp::*;
    let op = match word & 0xff20_fc00 {
        0x1e20_4800 => Maximum,
        0x1e20_5800 => Minimum,
        0x1e20_6800 => MaximumNumber,
        0x1e20_7800 => MinimumNumber,
        _ => return None,
    };
    let bits = scalar_bits(word)?;
    let rd = word & 31;
    let rn = (word >> 5) & 31;
    let rm = (word >> 16) & 31;
    Some(fp(
        op,
        bits,
        vec![read_vector(rn, bits), read_vector(rm, bits)],
        Some((rd, Some(rn))),
    ))
}

pub(super) fn lift_rounding_and_conversion(
    word: u32,
    pe_gaps: bool,
) -> Option<(LiftStatus, Vec<Effect>)> {
    use Aarch64FloatFixedOp::*;
    use Aarch64RoundingMode::*;

    let floating_bits = if (word >> 22) & 3 == 3 {
        16
    } else {
        scalar_bits(word)?
    };
    let rd = word & 31;
    let rn = (word >> 5) & 31;
    let unary_merge = (!pe_gaps).then_some(rd);
    let rounding = match word & 0xff3f_fc00 {
        0x1e24_4000 => Some((NearestEven, false)),
        0x1e24_c000 => Some((PositiveInfinity, false)),
        0x1e25_4000 => Some((NegativeInfinity, false)),
        0x1e25_c000 => Some((TowardZero, false)),
        0x1e26_4000 => Some((NearestAway, false)),
        0x1e27_4000 => Some((Fpcr, true)),
        0x1e27_c000 => Some((Fpcr, false)),
        _ => None,
    };
    if let Some((round, exact)) = rounding {
        return Some(fp(
            Aarch64FloatOp::RoundToIntegral { round, exact },
            floating_bits,
            vec![read_vector(rn, floating_bits)],
            Some((rd, unary_merge)),
        ));
    }

    let integer_bits = if word >> 31 == 0 { 32 } else { 64 };
    // Both masks exclude sf, ftype, and bit 16 (signed vs. unsigned).
    // Fixed-point forms put the scale in bits 15 through 10.
    let (opcode, fractional_bits) = match word & 0x7f3e_0000 {
        0x1e02_0000 | 0x1e18_0000 => {
            let fractional_bits = 64 - ((word >> 10) & 63) as u8;
            if fractional_bits > integer_bits {
                return None;
            }
            (word & 0x7f3e_0000, fractional_bits)
        }
        _ => (word & 0x7f3e_fc00, 0),
    };
    let unsigned = word & (1 << 16) != 0;
    let (op, source, destination, merge_from) = if matches!(opcode, 0x1e02_0000 | 0x1e22_0000) {
        let destination = vector(rd, VECTOR_BITS);
        // Under FPCR.AH=0 / FPCR.NEP=0 (standard AAPCS64), scalar SCVTF/UCVTF
        // zero-extends the 128-bit destination and never reads old Rd (schema 60+).
        // Archived schemas (< 60) keep `merge_from: Some(destination)` bit-identically.
        let merge_from = (!pe_gaps).then(|| destination.clone());
        (
            if unsigned { FromUnsigned } else { FromSigned },
            super::read(rn, integer_bits, false),
            Some(destination),
            merge_from,
        )
    } else {
        let round = match opcode {
            0x1e20_0000 => NearestEven,
            0x1e24_0000 => NearestAway,
            0x1e28_0000 => PositiveInfinity,
            0x1e30_0000 => NegativeInfinity,
            0x1e18_0000 | 0x1e38_0000 => TowardZero,
            _ => return None,
        };
        let destination = (rd != 31).then(|| RegisterSlice {
            root: format!("x{rd}").into(),
            low_bit: 0,
            bits: integer_bits,
        });
        (
            if unsigned {
                ToUnsigned { round }
            } else {
                ToSigned { round }
            },
            read_vector(rn, floating_bits),
            destination,
            None,
        )
    };
    Some((
        LiftStatus::Exact,
        vec![Effect::Aarch64FloatFixed {
            op,
            source: Box::new(source),
            destination,
            merge_from,
            floating_bits: floating_bits.into(),
            integer_bits: integer_bits.into(),
            fractional_bits,
        }],
    ))
}

fn scalar_bits(word: u32) -> Option<u8> {
    match (word >> 22) & 3 {
        0 => Some(32),
        1 => Some(64),
        _ => None,
    }
}

fn fp(
    op: Aarch64FloatOp,
    bits: u8,
    operands: Vec<Value>,
    registers: Option<(u32, Option<u32>)>,
) -> (LiftStatus, Vec<Effect>) {
    let (destination, merge_from) = registers
        .map(|(rd, merge)| {
            (
                Some(vector(rd, VECTOR_BITS)),
                merge.map(|reg| vector(reg, VECTOR_BITS)),
            )
        })
        .unwrap_or((None, None));
    (
        LiftStatus::Exact,
        vec![Effect::Aarch64Float {
            op,
            bits: bits.into(),
            operands,
            destination,
            merge_from,
        }],
    )
}

fn vector(number: u32, bits: u8) -> RegisterSlice {
    RegisterSlice {
        root: format!("v{number}").into(),
        low_bit: 0,
        bits,
    }
}

fn read_vector(number: u32, bits: u8) -> Value {
    Value::Read {
        location: Box::new(Location::Register {
            slice: vector(number, bits),
        }),
    }
}

fn write_vector(rd: u32, value: Value) -> (LiftStatus, Vec<Effect>) {
    (
        LiftStatus::Exact,
        vec![Effect::Write {
            destination: Location::Register {
                slice: vector(rd, VECTOR_BITS),
            },
            value: Value::Extend {
                value: Box::new(value),
                bits: VECTOR_BITS.into(),
                signed: false,
            },
            zero_extend_upper: false,
        }],
    )
}

fn expand_immediate(imm8: u64, bits: u8) -> u64 {
    // VFPExpandImm forms the exponent from NOT(imm8[6]), copies of imm8[6],
    // and imm8[5:4]. The high four fraction bits are imm8[3:0].
    let exponent_bits = if bits == 32 { 8 } else { 11 };
    let fraction_bits = bits - exponent_bits - 1;
    let sign = imm8 >> 7;
    let exp_bit = (imm8 >> 6) & 1;
    let repeated = exp_bit * ((1 << (exponent_bits - 3)) - 1);
    let exponent = ((exp_bit ^ 1) << (exponent_bits - 1)) | (repeated << 2) | ((imm8 >> 4) & 3);
    (sign << (bits - 1)) | (exponent << fraction_bits) | ((imm8 & 15) << (fraction_bits - 4))
}

#[cfg(test)]
mod tests {
    use super::*;
    use Aarch64FloatFixedOp::*;
    use Aarch64FloatOp::*;
    use Aarch64RoundingMode::*;

    fn lift(word: u32) -> Option<(LiftStatus, Vec<Effect>)> {
        super::lift(word, true)
    }

    fn lift_rounding_and_conversion(word: u32) -> Option<(LiftStatus, Vec<Effect>)> {
        super::lift_rounding_and_conversion(word, true)
    }

    #[test]
    fn scalar_frint_preserves_width_rounding_exactness_and_destination_merge() {
        // The bases specify S0, S0; D and H are selected by ftype.
        for (base, round, exact) in [
            (0x1e24_4000, NearestEven, false),
            (0x1e24_c000, PositiveInfinity, false),
            (0x1e25_4000, NegativeInfinity, false),
            (0x1e25_c000, TowardZero, false),
            (0x1e26_4000, NearestAway, false),
            (0x1e27_4000, Fpcr, true),
            (0x1e27_c000, Fpcr, false),
        ] {
            for (ftype, bits) in [(0, 32), (1, 64), (3, 16)] {
                let word = base | (ftype << 22) | (11 << 5) | 31;
                assert_eq!(
                    lift_rounding_and_conversion(word),
                    Some(fp(
                        RoundToIntegral { round, exact },
                        bits,
                        vec![read_vector(11, bits)],
                        Some((31, None)),
                    )),
                    "{word:#x}"
                );
            }
        }
    }

    #[test]
    fn fixed_conversions_preserve_signedness_widths_rounding_and_zero_registers() {
        for (base, round) in [
            (0x1e20_0000, NearestEven),
            (0x1e24_0000, NearestAway),
            (0x1e28_0000, PositiveInfinity),
            (0x1e30_0000, NegativeInfinity),
            (0x1e38_0000, TowardZero),
        ] {
            for (suffix, op) in [(0, ToSigned { round }), (1 << 16, ToUnsigned { round })] {
                let word = base | suffix | (3 << 22) | (31 << 5) | 31;
                assert_eq!(
                    lift_rounding_and_conversion(word),
                    Some((
                        LiftStatus::Exact,
                        vec![Effect::Aarch64FloatFixed {
                            op,
                            source: Box::new(read_vector(31, 16)),
                            destination: None,
                            merge_from: None,
                            floating_bits: 16,
                            integer_bits: 32,
                            fractional_bits: 0,
                        }],
                    )),
                    "{word:#x}"
                );
            }
        }

        for (word, op, integer_bits, fractional_bits) in [
            (0x1e62_03ff, FromSigned, 32, 0),   // SCVTF D31, WZR
            (0x9e63_03ff, FromUnsigned, 64, 0), // UCVTF D31, XZR
            (0x1e42_83ff, FromSigned, 32, 32),  // SCVTF D31, WZR, #32
        ] {
            assert_eq!(
                lift_rounding_and_conversion(word),
                Some((
                    LiftStatus::Exact,
                    vec![Effect::Aarch64FloatFixed {
                        op,
                        source: Box::new(super::super::constant(0, integer_bits)),
                        destination: Some(vector(31, VECTOR_BITS)),
                        merge_from: None,
                        floating_bits: 64,
                        integer_bits: integer_bits.into(),
                        fractional_bits,
                    }],
                )),
                "{word:#x}"
            );
        }

        for (word, op, floating_bits, integer_bits, fractional_bits) in [
            (0x9e64_0061, ToSigned { round: NearestAway }, 64, 64, 0), // FCVTAS X1, D3
            (0x1e38_0045, ToSigned { round: TowardZero }, 32, 32, 0),  // FCVTZS W5, S2
            (0x1e59_8045, ToUnsigned { round: TowardZero }, 64, 32, 32), // FCVTZU W5, D2, #32
            (0x9e18_0045, ToSigned { round: TowardZero }, 32, 64, 64), // FCVTZS X5, S2, #64
        ] {
            let rd = word & 31;
            let rn = (word >> 5) & 31;
            assert_eq!(
                lift_rounding_and_conversion(word),
                Some((
                    LiftStatus::Exact,
                    vec![Effect::Aarch64FloatFixed {
                        op,
                        source: Box::new(read_vector(rn, floating_bits)),
                        destination: Some(RegisterSlice {
                            root: format!("x{rd}").into(),
                            low_bit: 0,
                            bits: integer_bits,
                        }),
                        merge_from: None,
                        floating_bits: floating_bits.into(),
                        integer_bits: integer_bits.into(),
                        fractional_bits,
                    }],
                )),
                "{word:#x}"
            );
        }
    }

    #[test]
    fn libm_fixed_to_float_words_keep_source_and_scale() {
        for (word, op, rd, rn, fractional_bits) in [
            (0x9e62_0042, FromSigned, 2, 2, 0),    // SCVTF D2, X2
            (0x9e42_4c00, FromSigned, 0, 0, 45),   // SCVTF D0, X0, #45
            (0x9e43_0c80, FromUnsigned, 0, 4, 61), // UCVTF D0, X4, #61
        ] {
            assert_eq!(
                lift_rounding_and_conversion(word),
                Some((
                    LiftStatus::Exact,
                    vec![Effect::Aarch64FloatFixed {
                        op,
                        source: Box::new(super::super::read(rn, 64, false)),
                        destination: Some(vector(rd, VECTOR_BITS)),
                        merge_from: None,
                        floating_bits: 64,
                        integer_bits: 64,
                        fractional_bits,
                    }],
                )),
                "{word:#x}"
            );
        }
    }

    #[test]
    fn rounding_and_conversion_reject_adjacent_unmodeled_encodings() {
        for word in [
            0x1ea4_4000, // reserved FRINTN ftype
            0x1ea2_0000, // reserved SCVTF ftype
            0x1e42_7fff, // undefined SCVTF D31, WZR, #33
            0x1e59_0045, // undefined FCVTZU W5, D2, #64
            0x1e22_0400, // unscaled SCVTF requires zero in bits 15:10
            0x1e26_0000, // FMOV W0, S0
            0x4e21_a820, // vector FCVTNS V0.4S, V1.4S
        ] {
            assert_eq!(lift_rounding_and_conversion(word), None, "{word:#x}");
        }
    }

    #[test]
    fn arithmetic_uses_the_instruction_specific_merge_register() {
        // v0 destination, v1/v2 operands, v3 addend.
        for (word, op, bits, operands, merge) in [
            (
                0x1e22_2820,
                Add,
                32,
                vec![read_vector(1, 32), read_vector(2, 32)],
                Some(1),
            ),
            (
                0x1e62_3820,
                Subtract,
                64,
                vec![read_vector(1, 64), read_vector(2, 64)],
                Some(1),
            ),
            (
                0x1e62_0820,
                Multiply,
                64,
                vec![read_vector(1, 64), read_vector(2, 64)],
                Some(1),
            ),
            (
                0x1e22_1820,
                Divide,
                32,
                vec![read_vector(1, 32), read_vector(2, 32)],
                Some(1),
            ),
            (0x1e20_c020, Abs, 32, vec![read_vector(1, 32)], None),
            (0x1e61_4020, Negate, 64, vec![read_vector(1, 64)], None),
            (0x1e61_c020, SquareRoot, 64, vec![read_vector(1, 64)], None),
            (0x1e22_c020, Convert, 64, vec![read_vector(1, 32)], None),
            (0x1e62_4020, Convert, 32, vec![read_vector(1, 64)], None),
        ] {
            assert_eq!(
                lift(word),
                Some(fp(op, bits, operands, Some((0, merge)))),
                "{word:#x}"
            );
        }
        for (word, op) in [
            (0x1f42_0c20, FusedMultiplyAdd),
            (0x1f42_8c20, FusedMultiplySubtract),
            (0x1f62_0c20, NegatedFusedMultiplyAdd),
            (0x1f62_8c20, NegatedFusedMultiplySubtract),
        ] {
            assert_eq!(
                lift(word),
                Some(fp(
                    op,
                    64,
                    vec![read_vector(1, 64), read_vector(2, 64), read_vector(3, 64)],
                    Some((0, Some(3))),
                )),
                "{word:#x}"
            );
        }
    }

    #[test]
    fn compares_keep_operand_width_signaling_and_zero_form() {
        assert_eq!(
            lift(0x1e62_2020),
            Some(fp(
                Compare,
                64,
                vec![read_vector(1, 64), read_vector(2, 64)],
                None
            ))
        );
        assert_eq!(
            lift(0x1e20_2038),
            Some(fp(
                CompareSignaling,
                32,
                vec![read_vector(1, 32), Value::Constant { value: 0, bits: 32 }],
                None
            ))
        );
    }

    #[test]
    fn copies_and_selects_write_full_vector_and_keep_gpr_zero_rules() {
        assert_eq!(lift(0x1e20_4020), Some(write_vector(0, read_vector(1, 32))));
        assert_eq!(
            lift(0x1e2e_1000),
            Some(write_vector(
                0,
                Value::Constant {
                    value: 0x3f80_0000,
                    bits: 32
                }
            ))
        );
        assert_eq!(
            lift(0x1e70_1000),
            Some(write_vector(
                0,
                Value::Constant {
                    value: 0xc000_0000_0000_0000,
                    bits: 64
                }
            ))
        );
        assert_eq!(
            lift(0x1e27_03e0),
            Some(write_vector(0, Value::Constant { value: 0, bits: 32 }))
        );
        assert_eq!(
            lift(0x9e66_003f),
            Some((LiftStatus::Exact, vec![Effect::Nop]))
        );
        assert!(matches!(
            lift(0x1e26_0020).unwrap().1.as_slice(),
            [Effect::Write { destination: Location::Register { slice }, value, zero_extend_upper: true }]
                if slice.root == "x0" && slice.bits == 32 && *value == read_vector(1, 32)
        ));
        assert_eq!(
            lift(0x1e62_1c20),
            Some(write_vector(
                0,
                Value::Select {
                    condition: SelectCondition::Aarch64 { code: 1 },
                    when_true: Box::new(read_vector(1, 64)),
                    when_false: Box::new(read_vector(2, 64)),
                    bits: 64,
                }
            ))
        );
        assert_eq!(lift(0x1e62_fc20), Some(write_vector(0, read_vector(1, 64))));
    }

    #[test]
    fn similar_unmodeled_and_reserved_words_do_not_lift() {
        for word in [
            0x1ee2_2820, // FADD H0, H1, H2
            0x1ea2_2820, // reserved FADD ftype
            0x4e22_d420, // FADD V0.4S, V1.4S, V2.4S
            0x1e23_c020, // FCVT H0, S1
            0x1e22_4000, // reserved FCVT to the same format
            0x9e26_0020, // scalar FP-to-GPR width mismatch
            0x9eae_0020, // FMOV X0, V1.D[1]
            0x1e22_2028, // noncanonical FCMP zero with nonzero Rm
        ] {
            assert_eq!(lift(word), None, "{word:#x}");
        }
    }

    #[test]
    fn lifts_fccmp_and_fccmpe_and_omits_merge_on_fcvt_and_scvtf() {
        // fccmp d1, d2, #0x4, ne (ftype=01, rm=2, cond=1, rn=1, op=0, nzcv=4)
        assert_eq!(
            lift(0x1e62_1424),
            Some((
                LiftStatus::Exact,
                vec![Effect::Aarch64Float {
                    op: Aarch64FloatOp::ConditionalCompare {
                        code: 1,
                        fallback: 4,
                        signaling: false,
                    },
                    bits: 64,
                    operands: vec![read_vector(1, 64), read_vector(2, 64)],
                    destination: None,
                    merge_from: None,
                }]
            ))
        );
        // fccmpe s3, s4, #0xa, lt (ftype=00, rm=4, cond=11, rn=3, op=1, nzcv=0xa)
        assert_eq!(
            lift(0x1e24_b47a),
            Some((
                LiftStatus::Exact,
                vec![Effect::Aarch64Float {
                    op: Aarch64FloatOp::ConditionalCompare {
                        code: 11,
                        fallback: 0xa,
                        signaling: true,
                    },
                    bits: 32,
                    operands: vec![read_vector(3, 32), read_vector(4, 32)],
                    destination: None,
                    merge_from: None,
                }]
            ))
        );
        // fcvt d0, s1 does not merge from prior d0 under schema 60 (FPCR.AH=0),
        // while archived schemas (< 60) keep FCCMP opaque and preserve legacy merge_from (I11).
        assert!(matches!(
            lift(0x1e22_c020),
            Some((
                LiftStatus::Exact,
                ref effects
            )) if matches!(
                effects.as_slice(),
                [Effect::Aarch64Float {
                    op: Aarch64FloatOp::Convert,
                    bits: 64,
                    merge_from: None,
                    ..
                }]
            )
        ));
        assert_eq!(super::lift(0x1e62_1424, false), None);
        assert_eq!(super::lift(0x1e24_b47a, false), None);
        assert!(matches!(
            super::lift(0x1e22_c020, false),
            Some((LiftStatus::Exact, ref effects)) if matches!(
                effects.as_slice(),
                [Effect::Aarch64Float {
                    op: Aarch64FloatOp::Convert,
                    bits: 64,
                    merge_from: Some(_),
                    ..
                }]
            )
        ));
        assert!(matches!(
            super::lift_rounding_and_conversion(0x1e62_03ff, false),
            Some((LiftStatus::Exact, ref effects)) if matches!(
                effects.as_slice(),
                [Effect::Aarch64FloatFixed {
                    merge_from: Some(_),
                    ..
                }]
            )
        ));
    }
}
