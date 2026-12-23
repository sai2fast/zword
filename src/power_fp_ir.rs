//! PowerPC / Cell PPU scalar floating-point semantics for zword IR.
//!
//! Follows the Power ISA Version 2.02 / 3.1 Book I register and memory model,
//! sharing `crate::power_ir`'s register naming (`ppc_f0..ppc_f31` as 64-bit
//! IEEE-754 double containers, `ppc_r*` / `ppc32_r*` GPRs, and
//! `ppc_cr0..ppc_cr7` 1-bit condition roots) and big-endian byte-swap memory
//! convention:
//!
//! - Exact `Effect::Write` for single-precision loads/stores (`lfs`, `lfsu`,
//!   `lfsx`, `lfsux`, `stfs`, `stfsu`, `stfsx`, `stfsux`) through
//!   `Value::PowerFloat` (`SingleToDouble` widens the loaded word to the
//!   double an FPR holds, `DoubleToSingle` narrows it for the store), double-
//!   precision loads/stores (`lfd`, `lfdu`, `lfdx`, `lfdux`, `stfd`, `stfdu`,
//!   `stfdx`, `stfdux`), integer-in-FPR memory forms (`lfiwax`, `lfiwzx`,
//!   `stfiwx`), and base-register updates on `*u`/`*ux` forms.
//! - Exact `Effect::Write` for sign/move instructions (`fmr`, `fneg`, `fabs`,
//!   `fnabs`, `fcpsgn`). Record forms (`.` suffix) additionally emit a
//!   tightly scoped `Effect::BoundedOpaque` on `CR1` (`ppc_cr1_lt/gt/eq/so`)
//!   because FPSCR is not tracked.
//! - Exact `Effect::Write` of a `Value::PowerFloat` (`crate::ir::PowerFloatOp`)
//!   for scalar arithmetic, fused multiply-add, `fsel`, square root,
//!   reciprocal estimates, `frsp` and the signed integer conversions into the
//!   destination FPR, and for `fcmpu`/`fcmpo` into the target CR field's
//!   `lt`/`gt`/`eq`/`so` bits (`so` is the unordered result). FPSCR is not
//!   tracked.
//! - Tightly scoped `Effect::BoundedOpaque` (`memory: false`) for the
//!   unsigned conversions and round-to-integral forms, and for the FPSCR->CR1
//!   update of record forms.

use crate::ir::{
    BinaryOp, Effect, EffectiveAddress, EffectiveAddressParts, LiftStatus, Location, PowerFloatOp,
    PowerVectorOp, RegisterSlice, Value,
};
use crate::power::{Insn, Op, Variant};
use crate::power_ir::{CR_BITS, FPRS, Names, names};

const F64_SIGN_BIT: u64 = 0x8000_0000_0000_0000;
const F64_MAG_MASK: u64 = 0x7fff_ffff_ffff_ffff;

type Lifted = Option<(LiftStatus, Vec<Effect>)>;

/// Lift a single decoded PowerPC scalar floating-point instruction.
///
/// Returns `None` if `instruction` is not a scalar FP instruction handled by
/// this module (or has an invalid update form with `RA == 0`).
pub(crate) fn lift_fp(instruction: &Insn, word: u32, variant: Variant) -> Lifted {
    let reg_names = names(variant);
    let m = instruction.mnemonic;
    match m {
        "lfs" | "lfsu" | "stfs" | "stfsu" | "lfd" | "lfdu" | "stfd" | "stfdu" => {
            lift_fp_memory_d(instruction, word, variant, reg_names)
        }
        "lfsx" | "lfsux" | "stfsx" | "stfsux" | "lfdx" | "lfdux" | "stfdx" | "stfdux"
        | "lfiwax" | "lfiwzx" | "stfiwx" => lift_fp_memory_x(instruction, word, variant, reg_names),
        "fmr" | "fneg" | "fabs" | "fnabs" | "fcpsgn" => lift_fp_sign_or_move(instruction, word),
        "fadd" | "fadds" | "fsub" | "fsubs" | "fmul" | "fmuls" | "fdiv" | "fdivs" | "fmadd"
        | "fmadds" | "fmsub" | "fmsubs" | "fnmadd" | "fnmadds" | "fnmsub" | "fnmsubs" | "fsel"
        | "fsqrt" | "fsqrts" | "fre" | "fres" | "frsqrte" | "frsqrtes" | "frsp" | "fctiw"
        | "fctiwz" | "fctid" | "fctidz" | "fcfid" | "fcfids" => {
            lift_fp_arithmetic(instruction, word)
        }
        // Unsigned conversions, round-to-integral, and FPSCR read stay
        // explicit unknowns of their destination.
        "fctiwu" | "fctiwuz" | "fctidu" | "fctiduz" | "fcfidu" | "fcfidus" | "frin" | "friz"
        | "frip" | "frim" | "mffs" => lift_fp_bounded_dest(instruction, word),
        "mtfsf" => Some((
            LiftStatus::Partial,
            vec![Effect::BoundedOpaque {
                reason: "PowerPC mtfsf FPSCR write is not modelled".to_owned(),
                registers: if instruction.rc {
                    cr_field_roots(1).into_iter().collect()
                } else {
                    Vec::new()
                },
                segment_bases: Vec::new(),
                flags: false,
                direction_flag: false,
                memory: false,
            }],
        )),
        "fcmpu" | "fcmpo" => lift_fp_compare(instruction, word),
        _ => None,
    }
}

fn lift_fp_memory_d(
    instruction: &Insn,
    word: u32,
    variant: Variant,
    reg_names: &'static Names,
) -> Lifted {
    let (displacement, base) = mem_operand(instruction)?;
    let m = instruction.mnemonic;
    let update = m.ends_with('u');
    if update && base == 0 {
        return None;
    }
    let addr = d_address(variant, reg_names, base, displacement);
    let fpr_index = rt(word);
    let mut effects = match m {
        "lfs" | "lfsu" => {
            let raw = load_memory(variant, addr, 32);
            vec![write_fpr(
                fpr_index,
                power_float(PowerFloatOp::SingleToDouble, false, vec![raw]),
            )]
        }
        "stfs" | "stfsu" => {
            let narrowed = power_float(
                PowerFloatOp::DoubleToSingle,
                false,
                vec![read_fpr(fpr_index)],
            );
            vec![store_memory(variant, addr, 32, narrowed)]
        }
        "lfd" | "lfdu" => vec![write_fpr(fpr_index, load_memory(variant, addr, 64))],
        "stfd" | "stfdu" => vec![store_memory(variant, addr, 64, read_fpr(fpr_index))],
        _ => return None,
    };
    if update {
        let bits = u16::from(reg_names.bits);
        effects.push(write_gpr(
            reg_names,
            base,
            binary(
                BinaryOp::Add,
                read_gpr(reg_names, base),
                constant(displacement as u64, bits),
                bits,
            ),
        ));
    }
    Some((LiftStatus::Exact, effects))
}

fn lift_fp_memory_x(
    instruction: &Insn,
    word: u32,
    variant: Variant,
    reg_names: &'static Names,
) -> Lifted {
    let m = instruction.mnemonic;
    let base = ra(word);
    let index = rb(word);
    let fpr_index = rt(word);
    let update = m.ends_with("ux");
    if update && base == 0 {
        return None;
    }
    let addr = x_address(reg_names, base, index);
    let mut effects = match m {
        "lfsx" | "lfsux" => {
            let raw = load_memory(variant, addr, 32);
            vec![write_fpr(
                fpr_index,
                power_float(PowerFloatOp::SingleToDouble, false, vec![raw]),
            )]
        }
        "stfsx" | "stfsux" => {
            let narrowed = power_float(
                PowerFloatOp::DoubleToSingle,
                false,
                vec![read_fpr(fpr_index)],
            );
            vec![store_memory(variant, addr, 32, narrowed)]
        }
        "lfdx" | "lfdux" => vec![write_fpr(fpr_index, load_memory(variant, addr, 64))],
        "stfdx" | "stfdux" => vec![store_memory(variant, addr, 64, read_fpr(fpr_index))],
        "lfiwax" => {
            let raw = load_memory(variant, addr, 32);
            vec![write_fpr(fpr_index, extend(raw, 64, true))]
        }
        "lfiwzx" => {
            let raw = load_memory(variant, addr, 32);
            vec![write_fpr(fpr_index, extend(raw, 64, false))]
        }
        "stfiwx" => {
            let low32 = read_loc(reg(FPRS[usize::from(fpr_index & 31)], 0, 32));
            vec![store_memory(variant, addr, 32, low32)]
        }
        _ => return None,
    };
    if update {
        let bits = u16::from(reg_names.bits);
        effects.push(write_gpr(
            reg_names,
            base,
            binary(
                BinaryOp::Add,
                read_gpr(reg_names, base),
                read_gpr(reg_names, index),
                bits,
            ),
        ));
    }
    Some((LiftStatus::Exact, effects))
}

fn lift_fp_sign_or_move(instruction: &Insn, word: u32) -> Lifted {
    let dest = rt(word);
    let src_b = read_fpr(rb(word));
    let value = match instruction.mnemonic {
        "fmr" => src_b,
        "fneg" => binary(BinaryOp::Xor, src_b, constant(F64_SIGN_BIT, 64), 64),
        "fabs" => binary(BinaryOp::And, src_b, constant(F64_MAG_MASK, 64), 64),
        "fnabs" => binary(BinaryOp::Or, src_b, constant(F64_SIGN_BIT, 64), 64),
        "fcpsgn" => {
            let sign = binary(
                BinaryOp::And,
                read_fpr(ra(word)),
                constant(F64_SIGN_BIT, 64),
                64,
            );
            let mag = binary(BinaryOp::And, src_b, constant(F64_MAG_MASK, 64), 64);
            binary(BinaryOp::Or, sign, mag, 64)
        }
        _ => return None,
    };
    let mut effects = vec![write_fpr(dest, value)];
    if instruction.rc {
        effects.push(cr1_unknown(instruction));
        return Some((LiftStatus::Partial, effects));
    }
    Some((LiftStatus::Exact, effects))
}

fn lift_fp_bounded_dest(instruction: &Insn, word: u32) -> Lifted {
    let mut registers = vec![FPRS[usize::from(rt(word) & 31)].to_owned()];
    if instruction.rc {
        registers.extend(cr_field_roots(1));
    }
    Some((
        LiftStatus::Partial,
        vec![Effect::BoundedOpaque {
            reason: format!(
                "PowerPC {} scalar floating-point operation is not modelled",
                full_mnemonic(instruction)
            ),
            registers,
            segment_bases: Vec::new(),
            flags: false,
            direction_flag: false,
            memory: false,
        }],
    ))
}

/// Arithmetic, fused multiply-add, select, square root, estimates, rounding
/// and integer conversions as `Effect::PowerFloat` writing the destination
/// FPR. A record form (`.`) also changes CR1 from FPSCR, which is not
/// tracked: that part stays a bounded unknown of CR1.
fn lift_fp_arithmetic(instruction: &Insn, word: u32) -> Lifted {
    use PowerFloatOp as F;
    let (a, b, c) = (ra(word), rb(word), frc(word));
    let (op, single, operands) = match instruction.mnemonic {
        "fadd" => (F::Add, false, vec![a, b]),
        "fadds" => (F::Add, true, vec![a, b]),
        "fsub" => (F::Subtract, false, vec![a, b]),
        "fsubs" => (F::Subtract, true, vec![a, b]),
        "fmul" => (F::Multiply, false, vec![a, c]),
        "fmuls" => (F::Multiply, true, vec![a, c]),
        "fdiv" => (F::Divide, false, vec![a, b]),
        "fdivs" => (F::Divide, true, vec![a, b]),
        "fmadd" => (F::MultiplyAdd, false, vec![a, c, b]),
        "fmadds" => (F::MultiplyAdd, true, vec![a, c, b]),
        "fmsub" => (F::MultiplySubtract, false, vec![a, c, b]),
        "fmsubs" => (F::MultiplySubtract, true, vec![a, c, b]),
        "fnmadd" => (F::NegatedMultiplyAdd, false, vec![a, c, b]),
        "fnmadds" => (F::NegatedMultiplyAdd, true, vec![a, c, b]),
        "fnmsub" => (F::NegatedMultiplySubtract, false, vec![a, c, b]),
        "fnmsubs" => (F::NegatedMultiplySubtract, true, vec![a, c, b]),
        "fsel" => (F::Select, false, vec![a, c, b]),
        "fsqrt" => (F::SquareRoot, false, vec![b]),
        "fsqrts" => (F::SquareRoot, true, vec![b]),
        "fre" => (F::ReciprocalEstimate, false, vec![b]),
        "fres" => (F::ReciprocalEstimate, true, vec![b]),
        "frsqrte" => (F::ReciprocalSqrtEstimate, false, vec![b]),
        "frsqrtes" => (F::ReciprocalSqrtEstimate, true, vec![b]),
        "frsp" => (F::RoundToSingle, true, vec![b]),
        "fctiw" => (F::ToInt32, false, vec![b]),
        "fctiwz" => (F::ToInt32TowardZero, false, vec![b]),
        "fctid" => (F::ToInt64, false, vec![b]),
        "fctidz" => (F::ToInt64TowardZero, false, vec![b]),
        "fcfid" => (F::FromInt64, false, vec![b]),
        "fcfids" => (F::FromInt64, true, vec![b]),
        _ => return None,
    };
    let mut effects = vec![write_fpr(
        rt(word),
        power_float(op, single, operands.into_iter().map(read_fpr).collect()),
    )];
    if instruction.rc {
        effects.push(cr1_unknown(instruction));
        return Some((LiftStatus::Partial, effects));
    }
    Some((LiftStatus::Exact, effects))
}

fn cr1_unknown(instruction: &Insn) -> Effect {
    Effect::BoundedOpaque {
        reason: format!(
            "PowerPC {} FPSCR->CR1 update is not modelled",
            full_mnemonic(instruction)
        ),
        registers: cr_field_roots(1),
        segment_bases: Vec::new(),
        flags: false,
        direction_flag: false,
        memory: false,
    }
}

/// fcmpu and fcmpo: the CR field's LT, GT, EQ and SO (unordered) bits.
fn lift_fp_compare(_instruction: &Insn, word: u32) -> Lifted {
    let base = 4 * (((word >> 23) & 7) as u8);
    let relation = |op| power_float(op, false, vec![read_fpr(ra(word)), read_fpr(rb(word))]);
    Some((
        LiftStatus::Exact,
        [
            PowerFloatOp::CompareLess,
            PowerFloatOp::CompareGreater,
            PowerFloatOp::CompareEqual,
            PowerFloatOp::CompareUnordered,
        ]
        .into_iter()
        .enumerate()
        .map(|(index, op)| write_loc(reg(CR_BITS[usize::from(base) + index], 0, 1), relation(op)))
        .collect(),
    ))
}

fn power_float(op: PowerFloatOp, single: bool, operands: Vec<Value>) -> Value {
    Value::PowerFloat {
        op,
        single,
        operands,
    }
}

/// The double an FPR holds after `lfs` of the single-precision word `word`:
/// every value exactly, NaN payloads shifted into the double's mantissa (a
/// signalling NaN stays signalling, as in hardware), subnormals normalized.
pub(crate) fn single_to_double_bits(word: u32) -> u64 {
    let sign = u64::from(word >> 31) << 63;
    let exponent = (word >> 23) & 0xff;
    let fraction = u64::from(word & 0x007f_ffff);
    sign | match (exponent, fraction) {
        (0, 0) => 0,
        (0, fraction) => {
            // Normalize: the leading one moves to the implicit bit.
            let lead = 63 - fraction.leading_zeros();
            let shift = 52 - lead;
            let exponent = 1023 - 126 - u64::from(shift - 29);
            (exponent << 52) | ((fraction << shift) & 0x000f_ffff_ffff_ffff)
        }
        (0xff, fraction) => 0x7ff0_0000_0000_0000 | (fraction << 29),
        (exponent, fraction) => ((u64::from(exponent) + 896) << 52) | (fraction << 29),
    }
}

/// The single-precision word `stfs` stores from the double `bits`: exact for
/// every value a single holds; a double beyond the single range stores as
/// infinity or (below it) as a subnormal or zero, with the extra mantissa
/// bits cut off (the architecture's denormalized-operand rule; rounding by
/// FPSCR[RN] is outside the model). A NaN stays a NaN.
pub(crate) fn double_to_single_bits(bits: u64) -> u32 {
    let sign = ((bits >> 32) & 0x8000_0000) as u32;
    let exponent = ((bits >> 52) & 0x7ff) as i64;
    let fraction = bits & 0x000f_ffff_ffff_ffff;
    if exponent == 0x7ff {
        let payload = (fraction >> 29) as u32;
        let payload = if fraction != 0 && payload == 0 {
            0x0040_0000
        } else {
            payload
        };
        return sign | 0x7f80_0000 | payload;
    }
    // The single's biased exponent.
    let narrow = exponent - 896;
    if narrow >= 0xff {
        sign | 0x7f80_0000
    } else if narrow >= 1 {
        sign | ((narrow as u32) << 23) | (fraction >> 29) as u32
    } else if narrow >= -23 {
        // Subnormal: the implicit one joins the fraction and shifts down.
        let full = fraction | 0x0010_0000_0000_0000;
        sign | (full >> (30 - narrow)) as u32
    } else {
        sign
    }
}

/// The bits of `op` of the operand bits `values`, for the operations whose
/// result the host's IEEE-754 arithmetic gives exactly (round to nearest
/// even, FPSCR ignored). `None` for the estimates, the integer conversions
/// and any operation with a NaN to produce or consume: their payloads and
/// saturations are the architecture's own.
pub(crate) fn evaluate(op: PowerFloatOp, single: bool, values: &[u64]) -> Option<u64> {
    use PowerFloatOp as F;
    if values.len() != op.operand_count() {
        return None;
    }
    let double = |index: usize| f64::from_bits(values[index]);
    let round = |value: f64| -> Option<u64> {
        if value.is_nan() {
            return None;
        }
        let value = if single {
            f64::from(value as f32)
        } else {
            value
        };
        Some(value.to_bits())
    };
    match op {
        F::SingleToDouble => Some(single_to_double_bits(values[0] as u32)),
        F::DoubleToSingle => Some(u64::from(double_to_single_bits(values[0]))),
        F::Add => round(double(0) + double(1)),
        F::Subtract => round(double(0) - double(1)),
        F::Multiply => round(double(0) * double(1)),
        F::Divide => round(double(0) / double(1)),
        F::MultiplyAdd => round(double(0).mul_add(double(1), double(2))),
        F::MultiplySubtract => round(double(0).mul_add(double(1), -double(2))),
        F::NegatedMultiplyAdd => round(-double(0).mul_add(double(1), double(2))),
        F::NegatedMultiplySubtract => round(-double(0).mul_add(double(1), -double(2))),
        F::Select => Some(if double(0) >= 0.0 {
            values[1]
        } else {
            values[2]
        }),
        F::SquareRoot => round(double(0).sqrt()),
        F::RoundToSingle => round(double(0)),
        F::CompareLess => Some(u64::from(double(0) < double(1))),
        F::CompareGreater => Some(u64::from(double(0) > double(1))),
        F::CompareEqual => Some(u64::from(double(0) == double(1))),
        F::CompareUnordered => Some(u64::from(double(0).is_nan() || double(1).is_nan())),
        _ => None,
    }
}

/// The 128-bit result of a vector operation on whole registers, for the
/// operations the host's IEEE-754 arithmetic defines exactly (round to
/// nearest even). Lane 0 is the most significant word. `None` for the
/// estimates and for any lane that is a NaN, an infinity produced from
/// finite inputs aside, or (to stay clear of VSCR[NJ]) a denormal input:
/// those results are the architecture's own.
pub(crate) fn evaluate_vector(op: PowerVectorOp, values: &[u128]) -> Option<u128> {
    use PowerVectorOp as V;
    if values.len() != op.operand_count() {
        return None;
    }
    let word = |value: u128, lane: usize| (value >> (96 - 32 * lane)) as u32;
    let float = |value: u128, lane: usize| f32::from_bits(word(value, lane));
    // Inputs that leave the result to the architecture.
    let plain = |x: f32| !x.is_nan() && !(x != 0.0 && x.is_subnormal());
    let lanes = |function: &dyn Fn(usize) -> Option<u32>| -> Option<u128> {
        let mut result = 0u128;
        for lane in 0..4 {
            result |= u128::from(function(lane)?) << (96 - 32 * lane);
        }
        Some(result)
    };
    let checked = |x: f32| (!x.is_nan() && !(x != 0.0 && x.is_subnormal())).then(|| x.to_bits());
    let binary = |f: &dyn Fn(f32, f32) -> f32| {
        lanes(&|lane| {
            let (a, b) = (float(values[0], lane), float(values[1], lane));
            if !plain(a) || !plain(b) {
                return None;
            }
            checked(f(a, b))
        })
    };
    let unary = |f: &dyn Fn(f32) -> f32| {
        lanes(&|lane| {
            let b = float(values[0], lane);
            if !plain(b) {
                return None;
            }
            checked(f(b))
        })
    };
    let compare = |f: &dyn Fn(f32, f32) -> bool| {
        lanes(&|lane| {
            let (a, b) = (float(values[0], lane), float(values[1], lane));
            if !plain(a) || !plain(b) {
                return None;
            }
            Some(if f(a, b) { u32::MAX } else { 0 })
        })
    };
    match op {
        V::FloatAdd => binary(&|a, b| a + b),
        V::FloatSubtract => binary(&|a, b| a - b),
        V::FloatMaximum => binary(&f32::max),
        V::FloatMinimum => binary(&f32::min),
        V::FloatMultiplyAdd | V::FloatNegatedMultiplySubtract => lanes(&|lane| {
            let (a, c, b) = (
                float(values[0], lane),
                float(values[1], lane),
                float(values[2], lane),
            );
            if !plain(a) || !plain(b) || !plain(c) {
                return None;
            }
            checked(if op == V::FloatMultiplyAdd {
                a.mul_add(c, b)
            } else {
                -a.mul_add(c, -b)
            })
        }),
        V::FloatRoundNearest => unary(&f32::round_ties_even),
        V::FloatRoundTowardZero => unary(&f32::trunc),
        V::FloatRoundPlusInfinity => unary(&f32::ceil),
        V::FloatRoundMinusInfinity => unary(&f32::floor),
        V::FromSigned { scale } => lanes(&|lane| {
            let x = f64::from(word(values[0], lane) as i32) / f64::from(1u32 << scale);
            Some((x as f32).to_bits())
        }),
        V::FromUnsigned { scale } => lanes(&|lane| {
            let x = f64::from(word(values[0], lane)) / f64::from(1u32 << scale);
            Some((x as f32).to_bits())
        }),
        V::ToSignedSaturate { scale } => lanes(&|lane| {
            let x = float(values[0], lane);
            plain(x).then(|| (f64::from(x) * f64::from(1u32 << scale)) as i32 as u32)
        }),
        V::ToUnsignedSaturate { scale } => lanes(&|lane| {
            let x = float(values[0], lane);
            plain(x).then(|| (f64::from(x) * f64::from(1u32 << scale)) as u32)
        }),
        V::Permute => {
            let bytes: [u8; 32] = {
                let mut bytes = [0u8; 32];
                bytes[..16].copy_from_slice(&values[0].to_be_bytes());
                bytes[16..].copy_from_slice(&values[1].to_be_bytes());
                bytes
            };
            let control = values[2].to_be_bytes();
            let mut result = [0u8; 16];
            for (byte, select) in result.iter_mut().zip(control) {
                *byte = bytes[usize::from(select & 31)];
            }
            Some(u128::from_be_bytes(result))
        }
        V::FloatCompareEqual => compare(&|a, b| a == b),
        V::FloatCompareGreaterEqual => compare(&|a, b| a >= b),
        V::FloatCompareGreater => compare(&|a, b| a > b),
        V::FloatCompareBounds => lanes(&|lane| {
            let (a, b) = (float(values[0], lane), float(values[1], lane));
            if !plain(a) || !plain(b) {
                return None;
            }
            let mut bits = 0u32;
            if a > b {
                bits |= 0x8000_0000;
            }
            if a < -b {
                bits |= 0x4000_0000;
            }
            Some(bits)
        }),
        V::FloatReciprocalEstimate
        | V::FloatReciprocalSqrtEstimate
        | V::FloatExp2Estimate
        | V::FloatLog2Estimate => None,
    }
}

fn cr_field_roots(field: u8) -> Vec<String> {
    let base = usize::from(field & 7) * 4;
    CR_BITS[base..base + 4]
        .iter()
        .map(|root| (*root).to_owned())
        .collect()
}

fn d_address(
    variant: Variant,
    reg_names: &'static Names,
    base: u8,
    displacement: i64,
) -> EffectiveAddress {
    let (base, absolute, displacement) = if base == 0 {
        (None, Some(variant.wrap(displacement as u64)), 0)
    } else {
        (
            Some(slice(
                reg_names.gpr[usize::from(base & 31)],
                0,
                reg_names.bits,
            )),
            None,
            displacement,
        )
    };
    EffectiveAddress::from(EffectiveAddressParts {
        segment: None,
        linear_bits: None,
        base,
        index: None,
        index_signed: false,
        scale: 1,
        displacement,
        address_bits: reg_names.bits,
        absolute,
        align_down: 0,
    })
}

fn x_address(reg_names: &'static Names, base: u8, index: u8) -> EffectiveAddress {
    let index_slice = slice(reg_names.gpr[usize::from(index & 31)], 0, reg_names.bits);
    if base == 0 {
        return EffectiveAddress::from(EffectiveAddressParts {
            segment: None,
            linear_bits: None,
            base: Some(index_slice),
            index: None,
            index_signed: false,
            scale: 1,
            displacement: 0,
            address_bits: reg_names.bits,
            absolute: None,
            align_down: 0,
        });
    }
    EffectiveAddress::from(EffectiveAddressParts {
        segment: None,
        linear_bits: None,
        base: Some(slice(
            reg_names.gpr[usize::from(base & 31)],
            0,
            reg_names.bits,
        )),
        index: Some(index_slice),
        index_signed: false,
        scale: 1,
        displacement: 0,
        address_bits: reg_names.bits,
        absolute: None,
        align_down: 0,
    })
}

fn load_memory(variant: Variant, address: EffectiveAddress, bits: u16) -> Value {
    let raw = read_loc(Location::Memory { address, bits });
    if bits > 8 && !variant.little_endian() {
        Value::ByteSwap {
            value: Box::new(raw),
            bits,
            lane_bits: bits,
        }
    } else {
        raw
    }
}

fn store_memory(variant: Variant, address: EffectiveAddress, bits: u16, value: Value) -> Effect {
    let value = if bits > 8 && !variant.little_endian() {
        Value::ByteSwap {
            value: Box::new(value),
            bits,
            lane_bits: bits,
        }
    } else {
        value
    };
    write_loc(Location::Memory { address, bits }, value)
}

fn constant(value: u64, bits: u16) -> Value {
    let value = if bits >= 64 {
        value
    } else {
        value & ((1u64 << bits) - 1)
    };
    Value::Constant { value, bits }
}

fn binary(op: BinaryOp, left: Value, right: Value, bits: u16) -> Value {
    Value::Binary {
        op,
        left: Box::new(left),
        right: Box::new(right),
        bits,
    }
}

fn extend(value: Value, bits: u16, signed: bool) -> Value {
    Value::Extend {
        value: Box::new(value),
        bits,
        signed,
    }
}

fn slice(root: &str, low_bit: u8, bits: u8) -> RegisterSlice {
    RegisterSlice {
        root: root.into(),
        low_bit,
        bits,
    }
}

fn reg(root: &str, low_bit: u8, bits: u8) -> Location {
    Location::Register {
        slice: slice(root, low_bit, bits),
    }
}

fn read_loc(location: Location) -> Value {
    Value::Read {
        location: Box::new(location),
    }
}

fn write_loc(destination: Location, value: Value) -> Effect {
    Effect::Write {
        destination,
        value,
        zero_extend_upper: false,
    }
}

fn read_fpr(index: u8) -> Value {
    read_loc(reg(FPRS[usize::from(index & 31)], 0, 64))
}

fn write_fpr(index: u8, value: Value) -> Effect {
    write_loc(reg(FPRS[usize::from(index & 31)], 0, 64), value)
}

fn read_gpr(reg_names: &'static Names, index: u8) -> Value {
    read_loc(reg(
        reg_names.gpr[usize::from(index & 31)],
        0,
        reg_names.bits,
    ))
}

fn write_gpr(reg_names: &'static Names, index: u8, value: Value) -> Effect {
    write_loc(
        reg(reg_names.gpr[usize::from(index & 31)], 0, reg_names.bits),
        value,
    )
}

fn mem_operand(instruction: &Insn) -> Option<(i64, u8)> {
    instruction.operands().iter().find_map(|op| match op {
        Op::Mem(d, b) => Some((*d, *b)),
        _ => None,
    })
}

fn rt(word: u32) -> u8 {
    ((word >> 21) & 31) as u8
}

fn ra(word: u32) -> u8 {
    ((word >> 16) & 31) as u8
}

fn rb(word: u32) -> u8 {
    ((word >> 11) & 31) as u8
}

/// FRC of an A-form instruction (bits 21-25).
fn frc(word: u32) -> u8 {
    ((word >> 6) & 31) as u8
}

fn full_mnemonic(instruction: &Insn) -> String {
    let mut text = instruction.mnemonic.to_owned();
    if instruction.oe {
        text.push('o');
    }
    if instruction.rc {
        text.push('.');
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::power::decode::decode;

    fn lift(word: u32, variant: Variant) -> (LiftStatus, Vec<Effect>) {
        let insn = decode(word, None, 0x1000, variant.wide())
            .unwrap_or_else(|| panic!("failed to decode {word:#010x}"));
        lift_fp(&insn, word, variant)
            .unwrap_or_else(|| panic!("failed to lift {} ({word:#010x})", insn.mnemonic))
    }

    fn root_of(value: &Value) -> String {
        match value {
            Value::Read { location } => match location.as_ref() {
                Location::Register { slice } => slice.root.to_string(),
                other => panic!("{other:?}"),
            },
            other => panic!("{other:?}"),
        }
    }

    /// The one write of an instruction: its register root and `PowerFloat`.
    fn float_write(effects: &[Effect]) -> (String, PowerFloatOp, bool, Vec<Value>) {
        let [
            Effect::Write {
                destination: Location::Register { slice },
                value:
                    Value::PowerFloat {
                        op,
                        single,
                        operands,
                    },
                ..
            },
        ] = effects
        else {
            panic!("expected one PowerFloat write: {effects:?}");
        };
        assert!(crate::ir::power_float_valid(*op, operands));
        (slice.root.to_string(), *op, *single, operands.clone())
    }

    #[test]
    fn single_precision_loads_widen_and_stores_narrow() {
        // lfs f1, 4(r3), big-endian: a byte-swapped word widened to f1.
        let (status, effects) = lift(0xc023_0004, Variant::Ppc64);
        assert_eq!(status, LiftStatus::Exact);
        let (root, op, single, operands) = float_write(&effects);
        assert_eq!(
            (root.as_str(), op, single),
            ("ppc_f1", PowerFloatOp::SingleToDouble, false)
        );
        let [Value::ByteSwap { bits: 32, .. }] = operands.as_slice() else {
            panic!("{operands:?}");
        };
        // The same word little-endian reads memory as it is.
        let (_, effects) = lift(0xc023_0004, Variant::Ppc64Le);
        let (_, _, _, operands) = float_write(&effects);
        assert!(matches!(
            operands.as_slice(),
            [Value::Read { location }] if matches!(location.as_ref(), Location::Memory { bits: 32, .. })
        ));
        // stfs f1, 8(r3) writes the narrowed f1 as a swapped word.
        let (status, effects) = lift(0xd023_0008, Variant::Ppc64);
        assert_eq!(status, LiftStatus::Exact);
        let [
            Effect::Write {
                destination, value, ..
            },
        ] = effects.as_slice()
        else {
            panic!("{effects:?}");
        };
        assert!(matches!(destination, Location::Memory { bits: 32, .. }));
        let Value::ByteSwap {
            value: inner,
            bits: 32,
            ..
        } = value
        else {
            panic!("{value:?}");
        };
        let Value::PowerFloat { op, operands, .. } = inner.as_ref() else {
            panic!("{inner:?}");
        };
        assert_eq!(*op, PowerFloatOp::DoubleToSingle);
        assert_eq!(root_of(&operands[0]), "ppc_f1");
    }

    #[test]
    fn single_to_double_matches_hardware_widening() {
        let cases: [u32; 17] = [
            0x0000_0000,
            0x8000_0000,
            0x3f80_0000,
            0xbf80_0000,
            0x3fc0_0000,
            0x4049_0fdb,
            0x0080_0000,
            0x7f7f_ffff,
            0x0000_0001,
            0x8000_0001,
            0x007f_ffff,
            0x0012_3456,
            0x7f80_0000,
            0xff80_0000,
            0x7fc1_2345,
            0xff80_0001,
            0x0040_0000,
        ];
        for word in cases {
            let got = single_to_double_bits(word);
            let host = (f32::from_bits(word) as f64).to_bits();
            if f32::from_bits(word).is_nan() {
                // The host quiets a signalling NaN; the PPC widening does
                // not: the mantissa is the single's shifted up.
                assert_eq!(
                    got & 0x000f_ffff_ffff_ffff,
                    u64::from(word & 0x007f_ffff) << 29
                );
                assert_eq!(got >> 52 & 0x7ff, 0x7ff);
                assert_eq!(got >> 63, u64::from(word >> 31));
            } else {
                assert_eq!(got, host, "{word:#010x}");
            }
        }
    }

    #[test]
    fn double_to_single_matches_hardware_narrowing() {
        let cases: [f32; 13] = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            1.5,
            std::f32::consts::PI,
            f32::MIN_POSITIVE,
            f32::MAX,
            f32::from_bits(1),
            f32::from_bits(0x8000_0001),
            f32::from_bits(0x007f_ffff),
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        for sample in cases {
            let wide = (sample as f64).to_bits();
            assert_eq!(double_to_single_bits(wide), sample.to_bits(), "{sample:?}");
        }
        // Every single survives the round trip, signalling NaNs included.
        for word in [
            0x7fc1_2345_u32,
            0xff80_0001,
            0x0040_0000,
            0x0000_0001,
            0x007f_ffff,
        ] {
            assert_eq!(double_to_single_bits(single_to_double_bits(word)), word);
        }
        // A NaN whose payload sits below the single's stays a NaN.
        let nan = double_to_single_bits(0x7ff0_0000_0000_0001);
        assert!(f32::from_bits(nan).is_nan());
        // Out of range: infinity above, signed zero below.
        assert_eq!(double_to_single_bits((1e300_f64).to_bits()), 0x7f80_0000);
        assert_eq!(double_to_single_bits((-1e-300_f64).to_bits()), 0x8000_0000);
    }

    #[test]
    fn evaluates_the_exactly_defined_operations() {
        use PowerFloatOp as F;
        let bits = |value: f64| value.to_bits();
        assert_eq!(
            evaluate(F::Add, false, &[bits(1.5), bits(2.25)]),
            Some(bits(3.75))
        );
        // A single-precision sum rounds to single.
        assert_eq!(
            evaluate(F::Add, true, &[bits(1.0), bits(1e-10)]),
            Some(bits(1.0))
        );
        assert_eq!(
            evaluate(
                F::MultiplySubtract,
                false,
                &[bits(3.0), bits(4.0), bits(2.0)]
            ),
            Some(bits(10.0))
        );
        assert_eq!(
            evaluate(
                F::NegatedMultiplyAdd,
                false,
                &[bits(3.0), bits(4.0), bits(2.0)]
            ),
            Some(bits(-14.0))
        );
        assert_eq!(
            evaluate(F::Select, false, &[bits(-1.0), bits(5.0), bits(7.0)]),
            Some(bits(7.0))
        );
        assert_eq!(
            evaluate(F::Select, false, &[bits(f64::NAN), bits(5.0), bits(7.0)]),
            Some(bits(7.0))
        );
        assert_eq!(
            evaluate(F::CompareLess, false, &[bits(1.0), bits(2.0)]),
            Some(1)
        );
        assert_eq!(
            evaluate(F::CompareGreater, false, &[bits(1.0), bits(2.0)]),
            Some(0)
        );
        let nan = bits(f64::NAN);
        assert_eq!(
            evaluate(F::CompareUnordered, false, &[nan, bits(2.0)]),
            Some(1)
        );
        assert_eq!(evaluate(F::CompareEqual, false, &[nan, nan]), Some(0));
        // A NaN result and the estimates are not evaluated.
        assert_eq!(evaluate(F::Add, false, &[nan, bits(1.0)]), None);
        assert_eq!(evaluate(F::ReciprocalEstimate, true, &[bits(2.0)]), None);
        assert_eq!(evaluate(F::Add, false, &[bits(1.0)]), None);
    }

    #[test]
    fn evaluates_vector_operations_lane_by_lane() {
        use PowerVectorOp as V;
        let pack = |lanes: [f32; 4]| {
            lanes
                .iter()
                .fold(0u128, |acc, lane| (acc << 32) | u128::from(lane.to_bits()))
        };
        let a = pack([1.0, 2.0, -3.0, 0.5]);
        let b = pack([0.5, 4.0, 1.0, 0.25]);
        assert_eq!(
            evaluate_vector(V::FloatAdd, &[a, b]),
            Some(pack([1.5, 6.0, -2.0, 0.75]))
        );
        assert_eq!(
            evaluate_vector(V::FloatSubtract, &[a, b]),
            Some(pack([0.5, -2.0, -4.0, 0.25]))
        );
        // a * c + b, the operands in the order a, c, b (c = b here).
        assert_eq!(
            evaluate_vector(V::FloatMultiplyAdd, &[a, b, b]),
            Some(pack([1.0, 12.0, -2.0, 0.375]))
        );
        // -(a * c - b) with c = b: the first lane is -(0.5 - 0.5) = -0.0.
        assert_eq!(
            evaluate_vector(V::FloatNegatedMultiplySubtract, &[a, b, b]),
            Some(pack([-0.0, -4.0, 4.0, 0.125]))
        );
        assert_eq!(
            evaluate_vector(V::FloatMaximum, &[a, b]),
            Some(pack([1.0, 4.0, 1.0, 0.5]))
        );
        let x = pack([1.5, -1.5, 2.5, -0.4]);
        assert_eq!(
            evaluate_vector(V::FloatRoundNearest, &[x]),
            Some(pack([2.0, -2.0, 2.0, -0.0]))
        );
        assert_eq!(
            evaluate_vector(V::FloatRoundTowardZero, &[x]),
            Some(pack([1.0, -1.0, 2.0, -0.0]))
        );
        assert_eq!(
            evaluate_vector(V::FloatRoundPlusInfinity, &[x]),
            Some(pack([2.0, -1.0, 3.0, -0.0]))
        );
        assert_eq!(
            evaluate_vector(V::FloatRoundMinusInfinity, &[x]),
            Some(pack([1.0, -2.0, 2.0, -1.0]))
        );
        // vcfsx / vctsxs with a scale of 2: words 8, -6, 0, 1 are 2.0,
        // -1.5, 0.0, 0.25.
        let words = (8u128 << 96) | (u128::from((-6i32) as u32) << 64) | 1u128;
        assert_eq!(
            evaluate_vector(V::FromSigned { scale: 2 }, &[words]),
            Some(pack([2.0, -1.5, 0.0, 0.25]))
        );
        let big = pack([1e30, -1e30, f32::NAN, 2.9]);
        assert_eq!(
            evaluate_vector(V::ToSignedSaturate { scale: 0 }, &[big]),
            None
        );
        let big = pack([1e30, -1e30, 0.0, 2.9]);
        assert_eq!(
            evaluate_vector(V::ToSignedSaturate { scale: 0 }, &[big]),
            Some((0x7fff_ffffu128 << 96) | (0x8000_0000u128 << 64) | 2)
        );
        assert_eq!(
            evaluate_vector(V::ToUnsignedSaturate { scale: 1 }, &[big]),
            Some((0xffff_ffffu128 << 96) | 5)
        );
        // Comparisons give a mask per word: a > b in words 0 and 3.
        assert_eq!(
            evaluate_vector(V::FloatCompareGreater, &[a, b]),
            Some((u128::from(u32::MAX) << 96) | u128::from(u32::MAX))
        );
        assert_eq!(
            evaluate_vector(V::FloatCompareEqual, &[a, a]),
            Some(u128::MAX)
        );
        // vperm picks bytes of a then b.
        let low: u128 = 0x0001_0203_0405_0607_0809_0a0b_0c0d_0e0f;
        let high: u128 = 0x1011_1213_1415_1617_1819_1a1b_1c1d_1e1f;
        let reverse: u128 = 0x1f1e_1d1c_1b1a_1918_1716_1514_1312_1110;
        assert_eq!(
            evaluate_vector(V::Permute, &[low, high, reverse]),
            Some(0x1f1e_1d1c_1b1a_1918_1716_1514_1312_1110)
        );
        // A NaN lane and the estimates are not evaluated.
        let nan = pack([f32::NAN, 1.0, 1.0, 1.0]);
        assert_eq!(evaluate_vector(V::FloatAdd, &[nan, a]), None);
        assert_eq!(evaluate_vector(V::FloatReciprocalEstimate, &[a]), None);
    }

    #[test]
    fn memory_update_and_indexed_forms() {
        for (word, effects) in [
            (0xc443_fffc_u32, 2), // lfsu f2, -4(r3)
            (0x7c60_242e, 1),     // lfsx f3, 0, r4
            (0x7c65_246e, 2),     // lfsux f3, r5, r4
            (0xd423_0004, 2),     // stfsu f1, 4(r3)
            (0x7c23_252e, 1),     // stfsx f1, r3, r4
            (0x7c23_256e, 2),     // stfsux f1, r3, r4
            (0x7c40_1fae, 1),     // stfiwx f2, 0, r3
        ] {
            let (status, lifted) = lift(word, Variant::Ppc64);
            assert_eq!(status, LiftStatus::Exact, "{word:#010x}");
            assert_eq!(lifted.len(), effects, "{word:#010x}");
        }
    }

    #[test]
    fn sign_and_move_instructions_are_exact_and_record_bounds_cr1() {
        let value_of = |effects: &[Effect]| match &effects[0] {
            Effect::Write { value, .. } => value.clone(),
            other => panic!("{other:?}"),
        };
        // fmr f1, f2
        let (status, effects) = lift(0xfc20_1090, Variant::Ppc64);
        assert_eq!(status, LiftStatus::Exact);
        assert_eq!(effects, [write_fpr(1, read_fpr(2))]);
        // fneg f3, f4; fabs; fnabs
        for (word, op) in [
            (0xfc60_2050_u32, "xor"),
            (0xfc60_2210, "and"),
            (0xfc60_2110, "or"),
        ] {
            let (status, effects) = lift(word, Variant::Ppc64);
            assert_eq!(status, LiftStatus::Exact);
            let Value::Binary { op: found, .. } = value_of(&effects) else {
                panic!("{effects:?}");
            };
            assert_eq!(format!("{found:?}").to_lowercase(), op);
        }
        // fmr. f1, f2 keeps the exact write and bounds CR1 only.
        let (status, effects) = lift(0xfc20_1091, Variant::Ppc64);
        assert_eq!(status, LiftStatus::Partial);
        assert_eq!(effects.len(), 2);
        let Effect::BoundedOpaque {
            registers, memory, ..
        } = &effects[1]
        else {
            panic!("expected BoundedOpaque on CR1");
        };
        assert!(!memory);
        assert_eq!(
            registers,
            &["ppc_cr1_lt", "ppc_cr1_gt", "ppc_cr1_eq", "ppc_cr1_so"]
        );
    }

    #[test]
    fn arithmetic_and_conversions_are_power_float_values() {
        use PowerFloatOp as F;
        let cases: [(u32, PowerFloatOp, bool, &[&str]); 29] = [
            (0xfc22_182a, F::Add, false, &["ppc_f2", "ppc_f3"]),
            (0xec22_182a, F::Add, true, &["ppc_f2", "ppc_f3"]),
            (0xfc22_1828, F::Subtract, false, &["ppc_f2", "ppc_f3"]),
            (0xec22_1828, F::Subtract, true, &["ppc_f2", "ppc_f3"]),
            (0xfc22_00f2, F::Multiply, false, &["ppc_f2", "ppc_f3"]),
            (0xec22_00f2, F::Multiply, true, &["ppc_f2", "ppc_f3"]),
            (0xfc22_1824, F::Divide, false, &["ppc_f2", "ppc_f3"]),
            (0xec22_1824, F::Divide, true, &["ppc_f2", "ppc_f3"]),
            (
                0xfc22_20fa,
                F::MultiplyAdd,
                false,
                &["ppc_f2", "ppc_f3", "ppc_f4"],
            ),
            (
                0xec22_20fa,
                F::MultiplyAdd,
                true,
                &["ppc_f2", "ppc_f3", "ppc_f4"],
            ),
            (
                0xfc22_20f8,
                F::MultiplySubtract,
                false,
                &["ppc_f2", "ppc_f3", "ppc_f4"],
            ),
            (
                0xec22_20f8,
                F::MultiplySubtract,
                true,
                &["ppc_f2", "ppc_f3", "ppc_f4"],
            ),
            (
                0xfc22_20fe,
                F::NegatedMultiplyAdd,
                false,
                &["ppc_f2", "ppc_f3", "ppc_f4"],
            ),
            (
                0xec22_20fe,
                F::NegatedMultiplyAdd,
                true,
                &["ppc_f2", "ppc_f3", "ppc_f4"],
            ),
            (
                0xfc22_20fc,
                F::NegatedMultiplySubtract,
                false,
                &["ppc_f2", "ppc_f3", "ppc_f4"],
            ),
            (
                0xec22_20fc,
                F::NegatedMultiplySubtract,
                true,
                &["ppc_f2", "ppc_f3", "ppc_f4"],
            ),
            (
                0xfc22_20ee,
                F::Select,
                false,
                &["ppc_f2", "ppc_f3", "ppc_f4"],
            ),
            (0xfc20_102c, F::SquareRoot, false, &["ppc_f2"]),
            (0xec20_102c, F::SquareRoot, true, &["ppc_f2"]),
            (0xec20_1030, F::ReciprocalEstimate, true, &["ppc_f2"]),
            (0xfc20_1034, F::ReciprocalSqrtEstimate, false, &["ppc_f2"]),
            (0xfc20_1018, F::RoundToSingle, true, &["ppc_f2"]),
            (0xfc20_101c, F::ToInt32, false, &["ppc_f2"]),
            (0xfc20_101e, F::ToInt32TowardZero, false, &["ppc_f2"]),
            (0xfc20_165c, F::ToInt64, false, &["ppc_f2"]),
            (0xfc20_165e, F::ToInt64TowardZero, false, &["ppc_f2"]),
            (0xfc20_169c, F::FromInt64, false, &["ppc_f2"]),
            // fmuls f4, f7, f8 puts f8 in FRC.
            (0xec87_0232, F::Multiply, true, &["ppc_f7", "ppc_f8"]),
            // fmsubs f3, f3, f31, f7: a * c - b.
            (
                0xec63_3ff8,
                F::MultiplySubtract,
                true,
                &["ppc_f3", "ppc_f31", "ppc_f7"],
            ),
        ];
        for (word, op, single, expected) in cases {
            let (status, effects) = lift(word, Variant::Ppc64);
            assert_eq!(status, LiftStatus::Exact, "{word:#010x}");
            let (destination, got_op, got_single, operands) = float_write(&effects);
            assert_eq!((got_op, got_single), (op, single), "{word:#010x}");
            let roots: Vec<String> = operands.iter().map(root_of).collect();
            assert_eq!(roots, expected, "{word:#010x}");
            assert!(destination.starts_with("ppc_f"), "{word:#010x}");
        }
        // The destination is FRT: fsubs f7, f2, f5.
        let (_, effects) = lift(0xece2_2828, Variant::Ppc64);
        let (destination, _, _, operands) = float_write(&effects);
        assert_eq!(destination, "ppc_f7");
        assert_eq!(
            operands.iter().map(root_of).collect::<Vec<_>>(),
            ["ppc_f2", "ppc_f5"]
        );
        // fadd. adds an unknown CR1 and is partial.
        let (status, effects) = lift(0xfc22_182b, Variant::Ppc64);
        assert_eq!(status, LiftStatus::Partial);
        let [
            Effect::Write { .. },
            Effect::BoundedOpaque {
                registers, memory, ..
            },
        ] = effects.as_slice()
        else {
            panic!("{effects:?}");
        };
        assert!(!memory);
        assert_eq!(
            registers,
            &["ppc_cr1_lt", "ppc_cr1_gt", "ppc_cr1_eq", "ppc_cr1_so"]
        );
    }

    #[test]
    fn compares_write_the_four_bits_of_their_cr_field() {
        let relations = |effects: &[Effect]| -> Vec<(String, PowerFloatOp, Vec<String>)> {
            effects
                .iter()
                .map(|effect| {
                    let Effect::Write {
                        destination: Location::Register { slice },
                        value: Value::PowerFloat { op, operands, .. },
                        ..
                    } = effect
                    else {
                        panic!("{effect:?}");
                    };
                    assert_eq!(slice.bits, 1);
                    (
                        slice.root.to_string(),
                        *op,
                        operands.iter().map(root_of).collect(),
                    )
                })
                .collect()
        };
        // fcmpu cr2, f1, f2
        let (status, effects) = lift(0xfd01_1000, Variant::Ppc64);
        assert_eq!(status, LiftStatus::Exact);
        let found = relations(&effects);
        assert_eq!(
            found
                .iter()
                .map(|(root, op, _)| (root.as_str(), *op))
                .collect::<Vec<_>>(),
            [
                ("ppc_cr2_lt", PowerFloatOp::CompareLess),
                ("ppc_cr2_gt", PowerFloatOp::CompareGreater),
                ("ppc_cr2_eq", PowerFloatOp::CompareEqual),
                ("ppc_cr2_so", PowerFloatOp::CompareUnordered),
            ]
        );
        assert!(
            found
                .iter()
                .all(|(_, _, roots)| roots == &["ppc_f1", "ppc_f2"])
        );
        // fcmpo cr7, f0, f3
        let (_, effects) = lift(0xff80_1840, Variant::Ppc64);
        let found = relations(&effects);
        assert_eq!(found[0].0, "ppc_cr7_lt");
        assert_eq!(found[3].0, "ppc_cr7_so");
        assert_eq!(found[0].2, ["ppc_f0", "ppc_f3"]);
        // fcmpu cr0, f7, f1 (0xfc070800)
        let (_, effects) = lift(0xfc07_0800, Variant::Ppc64);
        let found = relations(&effects);
        assert_eq!(found[2].0, "ppc_cr0_eq");
        assert_eq!(found[0].2, ["ppc_f7", "ppc_f1"]);
    }

    #[test]
    fn unsigned_conversions_stay_bounded_unknowns() {
        // fctiwuz f1, f2 (xo 143)
        let word = (63 << 26) | (1 << 21) | (2 << 11) | (143 << 1);
        let (status, effects) = lift(word, Variant::Ppc64);
        assert_eq!(status, LiftStatus::Partial);
        let [
            Effect::BoundedOpaque {
                registers, memory, ..
            },
        ] = effects.as_slice()
        else {
            panic!("{effects:?}");
        };
        assert!(!memory);
        assert_eq!(registers, &["ppc_f1"]);
    }
}
