//! PowerPC / Cell PPU VMX (AltiVec) semantics for zword IR.
//!
//! The vector registers are the 128-bit roots `ppc_v0..ppc_v31`. Memory is
//! little-endian in zword's IR, so a big-endian quadword access is a
//! `ByteSwap` of the 128-bit access. IBM element numbering applies: element
//! 0 is the most significant one, so element `i` of `w` bits occupies bits
//! `128 - (i + 1) * w` up to `128 - i * w` of the register.
//!
//! One instruction writes its vector register once, with the whole 128-bit
//! value (the IR reads every operand in the state before the instruction),
//! so lane operations are built by reading lane slices and joining the
//! results.
//!
//! - Exact: integer add and subtract modulo the lane width, `vadduws`/
//!   `vsubuws`, `vsumsws`, the bitwise operations, `vsel`, `vsldoi`,
//!   `vsl`/`vsr`/`vslo`/`vsro`, the per-lane shifts and rotates, `vsplt*`,
//!   `vspltis*`, the merges, equality and ordered integer compares (with the
//!   CR6 summary of a record form), integer maximum and minimum, widening
//!   multiplies (`vmul*`), `vmsumuhm`/`vmsumshm`, signed unpacks (`vupk*`),
//!   unsigned packs (`vpkuhum`/`vpkuwum`/`vpkuhus`/`vpkuwus`), `vpkswss`,
//!   float lane ops including `vexptefp`/`vlogefp`/`vcmpbfp`, `lvsl`/`lvsr`,
//!   aligned quadword loads/stores (`lvx`/`lvxl`/`stvx`/`stvxl`), Cell
//!   unaligned loads/stores (`lvlx`/`lvlxl`/`lvrx`/`lvrxl`/`stvlx`/`stvlxl`/
//!   `stvrx`/`stvrxl`), and element stores (`stvebx`/`stvehx`/`stvewx`).
//! - Partial: `lvebx`/`lvehx`/`lvewx` load the naturally aligned element into
//!   its lane and zero the remaining bytes (undefined on hardware).
//! - Everything else that decodes as VMX (remaining saturating ops, `mfvscr`/
//!   `mtvscr`) is a tightly scoped `Effect::BoundedOpaque`: only the
//!   destination vector register (and the CR6 bits of a record form, or
//!   memory for a store) becomes unknown. VSCR is not tracked.

use crate::ir::{
    BinaryOp, Effect, EffectiveAddress, EffectiveAddressParts, LiftStatus, Location, MipsPredicate,
    PackedBinaryOp, PowerVectorOp, RegisterSlice, SelectCondition, Value,
};
use crate::power::{Insn, Op, Variant};
use crate::power_ir::{CR_BITS, Names, names};

type Lifted = Option<(LiftStatus, Vec<Effect>)>;

macro_rules! vrs {
    ($($n:literal)*) => { [$(concat!("ppc_v", $n)),*] };
}

/// The vector register roots, 128 bits each.
pub(crate) const VRS: [&str; 32] = vrs!(
    "0" "1" "2" "3" "4" "5" "6" "7" "8" "9" "10" "11" "12" "13" "14" "15" "16" "17" "18" "19" "20"
    "21" "22" "23" "24" "25" "26" "27" "28" "29" "30" "31"
);

/// The vector status and control register, written by `mtvscr`.
const VSCR: &str = "ppc_vscr";

/// Lift one decoded VMX instruction: primary opcode 4, or one of the VMX
/// forms of opcode 31. `None` when `instruction` is not a VMX instruction
/// this module covers.
pub(crate) fn lift_vmx(instruction: &Insn, word: u32, variant: Variant) -> Lifted {
    let m = instruction.mnemonic;
    let reg_names = names(variant);
    if word >> 26 == 31 {
        return lift_memory(instruction, word, variant, reg_names);
    }
    if word >> 26 != 4 {
        return None;
    }
    let t = rt(word);
    let a = ra(word);
    let b = rb(word);
    let c = rc_field(word);
    let rc = instruction.rc;
    let exact = |value: Value| Some((LiftStatus::Exact, vec![write_vr(t, value)]));
    match m {
        "vaddubm" => exact(packed(PackedBinaryOp::Add, a, b, 8)),
        "vadduhm" => exact(packed(PackedBinaryOp::Add, a, b, 16)),
        "vadduwm" => exact(packed(PackedBinaryOp::Add, a, b, 32)),
        "vsububm" => exact(packed(PackedBinaryOp::Subtract, a, b, 8)),
        "vsubuhm" => exact(packed(PackedBinaryOp::Subtract, a, b, 16)),
        "vsubuwm" => exact(packed(PackedBinaryOp::Subtract, a, b, 32)),
        "vand" => exact(bin(BinaryOp::And, read_vr(a), read_vr(b))),
        "vor" => exact(bin(BinaryOp::Or, read_vr(a), read_vr(b))),
        "vxor" if a == b => exact(constant(0, 128)),
        "vxor" => exact(bin(BinaryOp::Xor, read_vr(a), read_vr(b))),
        "vandc" => exact(bin(BinaryOp::And, read_vr(a), invert(read_vr(b)))),
        "vnor" => exact(invert(bin(BinaryOp::Or, read_vr(a), read_vr(b)))),
        "vorc" => exact(bin(BinaryOp::Or, read_vr(a), invert(read_vr(b)))),
        "vnand" => exact(invert(bin(BinaryOp::And, read_vr(a), read_vr(b)))),
        "veqv" => exact(invert(bin(BinaryOp::Xor, read_vr(a), read_vr(b)))),
        "vmr" => exact(read_vr(a)),
        "vnot" => exact(invert(read_vr(a))),
        "vsel" => {
            // (A and not C) or (B and C).
            let kept = bin(BinaryOp::And, read_vr(a), invert(read_vr(c)));
            let taken = bin(BinaryOp::And, read_vr(b), read_vr(c));
            exact(bin(BinaryOp::Or, kept, taken))
        }
        "vsldoi" => {
            let shift = u64::from(c & 15) * 8;
            if shift == 0 {
                return exact(read_vr(a));
            }
            let high = bin(BinaryOp::ShiftLeft, read_vr(a), constant(shift, 128));
            let low = bin(BinaryOp::ShiftRight, read_vr(b), constant(128 - shift, 128));
            exact(bin(BinaryOp::Or, high, low))
        }
        "vsl" => exact(bin(
            BinaryOp::ShiftLeft,
            read_vr(a),
            bin(BinaryOp::And, read_vr(b), constant(7, 128)),
        )),
        "vsr" => exact(bin(
            BinaryOp::ShiftRight,
            read_vr(a),
            bin(BinaryOp::And, read_vr(b), constant(7, 128)),
        )),
        // The octet count is bits 121:124 of B: the shift in bits is
        // those bits left in place, `B & 0x78`.
        "vslo" => exact(bin(
            BinaryOp::ShiftLeft,
            read_vr(a),
            bin(BinaryOp::And, read_vr(b), constant(0x78, 128)),
        )),
        "vsro" => exact(bin(
            BinaryOp::ShiftRight,
            read_vr(a),
            bin(BinaryOp::And, read_vr(b), constant(0x78, 128)),
        )),
        "vspltb" | "vsplth" | "vspltw" => {
            let w = splat_width(m);
            let index = imm(instruction, 0)? as u16 & (128 / w - 1);
            exact(Value::RepeatLane {
                value: Box::new(lane(b, index, w)),
                bits: 128,
                lane_bits: w,
            })
        }
        "vspltisb" | "vspltish" | "vspltisw" => {
            let w = splat_width(m);
            let value = imm(instruction, 0)? as u64;
            exact(Value::RepeatLane {
                value: Box::new(constant(value & lane_mask(w), w)),
                bits: 128,
                lane_bits: w,
            })
        }
        "vmrghb" | "vmrghh" | "vmrghw" | "vmrglb" | "vmrglh" | "vmrglw" => {
            let w = splat_width(m);
            let count = 128 / w;
            // `vmrgh*` merges the high half (elements 0..n/2), `vmrgl*` the low.
            let first = if m.as_bytes()[4] == b'h' {
                0
            } else {
                count / 2
            };
            let parts = (0..count / 2)
                .flat_map(|k| [lane(a, first + k, w), lane(b, first + k, w)])
                .collect();
            exact(join(parts, w))
        }
        "vslb" | "vslh" | "vslw" | "vsrb" | "vsrh" | "vsrw" | "vsrab" | "vsrah" | "vsraw"
        | "vrlb" | "vrlh" | "vrlw" => {
            let w = match m.as_bytes()[m.len() - 1] {
                b'b' => 8,
                b'h' => 16,
                _ => 32,
            };
            let op = match &m[..m.len() - 1] {
                "vsl" => BinaryOp::ShiftLeft,
                "vsr" => BinaryOp::ShiftRight,
                "vsra" => BinaryOp::ShiftArithmeticRight,
                _ => BinaryOp::RotateLeft,
            };
            let parts = (0..128 / w)
                .map(|i| {
                    let count = binary(
                        BinaryOp::And,
                        lane(b, i, w),
                        constant(u64::from(w - 1), w),
                        w,
                    );
                    binary(op, lane(a, i, w), count, w)
                })
                .collect();
            exact(join(parts, w))
        }
        "vcmpequb" | "vcmpequh" | "vcmpequw" => {
            let w = compare_width(m);
            compare(t, rc, packed(PackedBinaryOp::CompareEqual, a, b, w))
        }
        "vcmpgtub" | "vcmpgtuh" | "vcmpgtuw" | "vcmpgtsb" | "vcmpgtsh" | "vcmpgtsw" => {
            let w = compare_width(m);
            let signed = m.as_bytes()[6] == b's';
            let parts = (0..128 / w)
                .map(|i| {
                    let (left, right, predicate) = if signed {
                        (lane(a, i, w), lane(b, i, w), MipsPredicate::Gt)
                    } else {
                        // a >u b is b <u a.
                        (lane(b, i, w), lane(a, i, w), MipsPredicate::Ltu)
                    };
                    select(
                        predicate,
                        left,
                        right,
                        constant(lane_mask(w), w),
                        constant(0, w),
                        w,
                    )
                })
                .collect();
            compare(t, rc, join(parts, w))
        }
        "vmaxub" | "vmaxuh" | "vmaxuw" | "vmaxsb" | "vmaxsh" | "vmaxsw" | "vminub" | "vminuh"
        | "vminuw" | "vminsb" | "vminsh" | "vminsw" => {
            let w = compare_width(m);
            let maximum = m.as_bytes()[2] == b'a';
            let signed = m.as_bytes()[4] == b's';
            let parts = (0..128 / w)
                .map(|i| {
                    let (x, y) = (lane(a, i, w), lane(b, i, w));
                    // Keep `x` when it is the larger (maximum) or smaller
                    // (minimum) of the two, otherwise `y`.
                    let (left, right, predicate) = match (maximum, signed) {
                        (true, true) => (x.clone(), y.clone(), MipsPredicate::Gt),
                        (true, false) => (y.clone(), x.clone(), MipsPredicate::Ltu),
                        (false, true) => (x.clone(), y.clone(), MipsPredicate::Lt),
                        (false, false) => (x.clone(), y.clone(), MipsPredicate::Ltu),
                    };
                    select(predicate, left, right, x, y, w)
                })
                .collect();
            exact(join(parts, w))
        }
        "vaddfp" | "vsubfp" | "vmaxfp" | "vminfp" => {
            let op = match m {
                "vaddfp" => PowerVectorOp::FloatAdd,
                "vsubfp" => PowerVectorOp::FloatSubtract,
                "vmaxfp" => PowerVectorOp::FloatMaximum,
                _ => PowerVectorOp::FloatMinimum,
            };
            exact(Value::PowerVector {
                op,
                operands: vec![read_vr(a), read_vr(b)],
            })
        }
        "vmaddfp" | "vnmsubfp" => {
            let op = if m == "vmaddfp" {
                PowerVectorOp::FloatMultiplyAdd
            } else {
                PowerVectorOp::FloatNegatedMultiplySubtract
            };
            // Operand order is (a, c, b): a * c + b or -(a * c - b).
            exact(Value::PowerVector {
                op,
                operands: vec![read_vr(a), read_vr(rc_field(word)), read_vr(b)],
            })
        }
        "vrefp" | "vrsqrtefp" | "vexptefp" | "vlogefp" | "vrfin" | "vrfiz" | "vrfip" | "vrfim" => {
            let op = match m {
                "vrefp" => PowerVectorOp::FloatReciprocalEstimate,
                "vrsqrtefp" => PowerVectorOp::FloatReciprocalSqrtEstimate,
                "vexptefp" => PowerVectorOp::FloatExp2Estimate,
                "vlogefp" => PowerVectorOp::FloatLog2Estimate,
                "vrfin" => PowerVectorOp::FloatRoundNearest,
                "vrfiz" => PowerVectorOp::FloatRoundTowardZero,
                "vrfip" => PowerVectorOp::FloatRoundPlusInfinity,
                _ => PowerVectorOp::FloatRoundMinusInfinity,
            };
            exact(Value::PowerVector {
                op,
                operands: vec![read_vr(b)],
            })
        }
        "vcfsx" | "vcfux" | "vctsxs" | "vctuxs" => {
            // In VX-form `v* vT, vB, UIMM`, the 5-bit scale is in field A.
            let scale = a & 31;
            let op = match m {
                "vcfsx" => PowerVectorOp::FromSigned { scale },
                "vcfux" => PowerVectorOp::FromUnsigned { scale },
                "vctsxs" => PowerVectorOp::ToSignedSaturate { scale },
                _ => PowerVectorOp::ToUnsignedSaturate { scale },
            };
            exact(Value::PowerVector {
                op,
                operands: vec![read_vr(b)],
            })
        }
        "vperm" => exact(Value::PowerVector {
            op: PowerVectorOp::Permute,
            operands: vec![read_vr(a), read_vr(b), read_vr(rc_field(word))],
        }),
        "vcmpeqfp" | "vcmpgefp" | "vcmpgtfp" => {
            let op = match m {
                "vcmpeqfp" => PowerVectorOp::FloatCompareEqual,
                "vcmpgefp" => PowerVectorOp::FloatCompareGreaterEqual,
                _ => PowerVectorOp::FloatCompareGreater,
            };
            compare(
                t,
                rc,
                Value::PowerVector {
                    op,
                    operands: vec![read_vr(a), read_vr(b)],
                },
            )
        }
        "vcmpbfp" => compare_bounds(
            t,
            rc,
            Value::PowerVector {
                op: PowerVectorOp::FloatCompareBounds,
                operands: vec![read_vr(a), read_vr(b)],
            },
        ),
        "vadduws" => {
            let parts = (0..4u16)
                .map(|i| {
                    let x = lane(a, i, 32);
                    let y = lane(b, i, 32);
                    let sum = binary(BinaryOp::Add, x.clone(), y, 32);
                    select(
                        MipsPredicate::Ltu,
                        sum.clone(),
                        x,
                        constant(0xffff_ffff, 32),
                        sum,
                        32,
                    )
                })
                .collect();
            exact(join(parts, 32))
        }
        "vsubuws" => {
            let parts = (0..4u16)
                .map(|i| {
                    let x = lane(a, i, 32);
                    let y = lane(b, i, 32);
                    select(
                        MipsPredicate::Ltu,
                        x.clone(),
                        y.clone(),
                        constant(0, 32),
                        binary(BinaryOp::Subtract, x, y, 32),
                        32,
                    )
                })
                .collect();
            exact(join(parts, 32))
        }
        "vpkswss" => {
            let sat = |src: u8, i: u16| {
                let v = lane(src, i, 32);
                let hi = select(
                    MipsPredicate::Gt,
                    v.clone(),
                    constant(32767, 32),
                    constant(32767, 32),
                    v,
                    32,
                );
                let lo = select(
                    MipsPredicate::Lt,
                    hi.clone(),
                    constant((-32768i32) as u32 as u64, 32),
                    constant((-32768i32) as u32 as u64, 32),
                    hi,
                    32,
                );
                Value::Extend {
                    value: Box::new(lo),
                    signed: false,
                    bits: 16,
                }
            };
            let parts = (0..4u16)
                .map(|i| sat(a, i))
                .chain((0..4u16).map(|i| sat(b, i)))
                .collect();
            exact(join(parts, 16))
        }
        "vsumsws" => {
            let sext64 = |v: Value| Value::Extend {
                value: Box::new(v),
                signed: true,
                bits: 64,
            };
            let sum = (0..4u16).fold(sext64(lane(b, 3, 32)), |acc, i| {
                binary(BinaryOp::Add, acc, sext64(lane(a, i, 32)), 64)
            });
            let max_i32 = i32::MAX as i64 as u64;
            let min_i32 = i32::MIN as i64 as u64;
            let hi = select(
                MipsPredicate::Gt,
                sum.clone(),
                constant(max_i32, 64),
                constant(max_i32, 64),
                sum,
                64,
            );
            let lo = select(
                MipsPredicate::Lt,
                hi.clone(),
                constant(min_i32, 64),
                constant(min_i32, 64),
                hi,
                64,
            );
            let clamped = Value::Extend {
                value: Box::new(lo),
                signed: false,
                bits: 32,
            };
            exact(join(
                vec![constant(0, 32), constant(0, 32), constant(0, 32), clamped],
                32,
            ))
        }
        "vmuleub" | "vmuloub" | "vmulesb" | "vmulosb" | "vmuleuh" | "vmulouh" | "vmulesh"
        | "vmulosh" => {
            let src_w: u16 = if m.ends_with('b') { 8 } else { 16 };
            let dst_w = src_w * 2;
            let odd = m.as_bytes()[4] == b'o';
            let signed = m.as_bytes()[5] == b's';
            let count = 128 / dst_w;
            let parts = (0..count)
                .map(|i| {
                    let idx = 2 * i + u16::from(odd);
                    let lhs = Value::Extend {
                        value: Box::new(lane(a, idx, src_w)),
                        signed,
                        bits: dst_w,
                    };
                    let rhs = Value::Extend {
                        value: Box::new(lane(b, idx, src_w)),
                        signed,
                        bits: dst_w,
                    };
                    binary(BinaryOp::Multiply, lhs, rhs, dst_w)
                })
                .collect();
            exact(join(parts, dst_w))
        }
        "vmsumuhm" | "vmsumshm" => {
            let signed = m.as_bytes()[5] == b's';
            let c = rc_field(word);
            let parts = (0..4u16)
                .map(|i| {
                    let prod = |idx: u16| {
                        let lhs = Value::Extend {
                            value: Box::new(lane(a, idx, 16)),
                            signed,
                            bits: 32,
                        };
                        let rhs = Value::Extend {
                            value: Box::new(lane(b, idx, 16)),
                            signed,
                            bits: 32,
                        };
                        binary(BinaryOp::Multiply, lhs, rhs, 32)
                    };
                    let sum = binary(BinaryOp::Add, prod(2 * i), prod(2 * i + 1), 32);
                    binary(BinaryOp::Add, sum, lane(c, i, 32), 32)
                })
                .collect();
            exact(join(parts, 32))
        }
        "vupkhsb" | "vupklsb" | "vupkhsh" | "vupklsh" => {
            let src_w: u16 = if m.ends_with('b') { 8 } else { 16 };
            let dst_w = src_w * 2;
            let count = 128 / dst_w;
            let first = if m.as_bytes()[4] == b'h' { 0 } else { count };
            let parts = (0..count)
                .map(|i| Value::Extend {
                    value: Box::new(lane(b, first + i, src_w)),
                    signed: true,
                    bits: dst_w,
                })
                .collect();
            exact(join(parts, dst_w))
        }
        "vpkuhum" | "vpkuwum" => {
            let src_w: u16 = if m.as_bytes()[4] == b'h' { 16 } else { 32 };
            let dst_w = src_w / 2;
            let n = 128 / src_w;
            let parts = (0..n)
                .map(|i| Value::Extend {
                    value: Box::new(lane(a, i, src_w)),
                    signed: false,
                    bits: dst_w,
                })
                .chain((0..n).map(|i| Value::Extend {
                    value: Box::new(lane(b, i, src_w)),
                    signed: false,
                    bits: dst_w,
                }))
                .collect();
            exact(join(parts, dst_w))
        }
        "vpkuhus" | "vpkuwus" => {
            let src_w: u16 = if m.as_bytes()[4] == b'h' { 16 } else { 32 };
            let dst_w = src_w / 2;
            let max = (1u64 << dst_w) - 1;
            let n = 128 / src_w;
            let sat = |src: u8, i: u16| {
                let v = lane(src, i, src_w);
                let trunc = Value::Extend {
                    value: Box::new(v.clone()),
                    signed: false,
                    bits: dst_w,
                };
                select(
                    MipsPredicate::Ltu,
                    constant(max, 32),
                    extend(v, 32),
                    constant(max, dst_w),
                    trunc,
                    dst_w,
                )
            };
            let parts = (0..n)
                .map(|i| sat(a, i))
                .chain((0..n).map(|i| sat(b, i)))
                .collect();
            exact(join(parts, dst_w))
        }
        "mfvscr" => bounded(instruction, vec![VRS[usize::from(t)].to_owned()], false),
        "mtvscr" => bounded(instruction, vec![VSCR.to_owned()], false),
        _ if m.starts_with('v') => {
            let mut registers = vec![VRS[usize::from(t)].to_owned()];
            if rc {
                registers.extend(cr6_roots());
            }
            bounded(instruction, registers, false)
        }
        _ => None,
    }
}

/// The VMX memory forms of opcode 31.
fn lift_memory(
    instruction: &Insn,
    word: u32,
    variant: Variant,
    reg_names: &'static Names,
) -> Lifted {
    let m = instruction.mnemonic;
    let t = rt(word);
    let base = ra(word);
    let index = rb(word);
    match m {
        "lvx" | "lvxl" => {
            let mut address = x_address(reg_names, base, index);
            address.align_down = 16;
            Some((
                LiftStatus::Exact,
                vec![write_vr(t, load_quad(variant, address))],
            ))
        }
        "stvx" | "stvxl" => {
            let mut address = x_address(reg_names, base, index);
            address.align_down = 16;
            Some((
                LiftStatus::Exact,
                vec![store_quad(variant, address, read_vr(t))],
            ))
        }
        "lvlx" | "lvlxl" | "lvrx" | "lvrxl" => {
            let wide = u16::from(reg_names.bits);
            let ea = binary(
                BinaryOp::Add,
                gpr_or_zero(reg_names, base),
                gpr(reg_names, index),
                wide,
            );
            let sh = binary(BinaryOp::And, ea, constant(15, wide), wide);
            let sh_bits = extend(
                binary(BinaryOp::ShiftLeft, sh.clone(), constant(3, wide), wide),
                128,
            );
            let mut address = x_address(reg_names, base, index);
            address.align_down = 16;
            let raw = load_quad(variant, address);
            // Cell `lvlx`: shift left by `sh` bytes (zero-filled right).
            // Cell `lvrx`: if `sh == 0` -> 0, else shift right by `16 - sh` bytes (zero-filled left).
            let shifted = if matches!(m, "lvlx" | "lvlxl") {
                bin(BinaryOp::ShiftLeft, raw, sh_bits)
            } else {
                let right_bytes = binary(BinaryOp::Subtract, constant(16, wide), sh.clone(), wide);
                let right_bits = extend(
                    binary(BinaryOp::ShiftLeft, right_bytes, constant(3, wide), wide),
                    128,
                );
                select(
                    MipsPredicate::Eq,
                    sh,
                    constant(0, wide),
                    constant(0, 128),
                    bin(BinaryOp::ShiftRight, raw, right_bits),
                    128,
                )
            };
            Some((LiftStatus::Exact, vec![write_vr(t, shifted)]))
        }
        "lvsl" | "lvsr" => {
            let wide = u16::from(reg_names.bits);
            let offset = binary(
                BinaryOp::And,
                binary(
                    BinaryOp::Add,
                    gpr_or_zero(reg_names, base),
                    gpr(reg_names, index),
                    wide,
                ),
                constant(15, wide),
                wide,
            );
            // Bytes `sh..sh+15` (lvsl) or `16-sh..31-sh` (lvsr) of
            // 0x00..0x1f.
            let value = if m == "lvsl" {
                bin(
                    BinaryOp::Add,
                    constant128(0x0001_0203_0405_0607, 0x0809_0a0b_0c0d_0e0f),
                    repeat_byte(offset),
                )
            } else {
                bin(
                    BinaryOp::Subtract,
                    constant128(0x1011_1213_1415_1617, 0x1819_1a1b_1c1d_1e1f),
                    repeat_byte(offset),
                )
            };
            Some((LiftStatus::Exact, vec![write_vr(t, value)]))
        }
        // Element loads: the hardware loads the naturally aligned element into
        // its lane; Power ISA leaves the remaining bytes undefined (zeroed here
        // for determinism, so status stays Partial).
        "lvebx" | "lvehx" | "lvewx" => {
            let elem_bytes: u8 = match m {
                "lvebx" => 1,
                "lvehx" => 2,
                _ => 4,
            };
            let elem_bits = u16::from(elem_bytes) * 8;
            let count = 128 / elem_bits;
            let shift = match elem_bytes {
                1 => 0,
                2 => 1,
                _ => 2,
            };
            let wide = u16::from(reg_names.bits);
            let ea = binary(
                BinaryOp::Add,
                gpr_or_zero(reg_names, base),
                gpr(reg_names, index),
                wide,
            );
            let elem = binary(
                BinaryOp::And,
                if shift == 0 {
                    ea
                } else {
                    binary(BinaryOp::ShiftRight, ea, constant(shift, wide), wide)
                },
                constant(u64::from(count - 1), wide),
                wide,
            );
            let mut address = x_address(reg_names, base, index);
            address.align_down = if elem_bytes == 1 { 0 } else { elem_bytes };
            let raw = read_loc(Location::Memory {
                address,
                bits: elem_bits,
            });
            let elem_val = if variant.little_endian() || elem_bits == 8 {
                raw
            } else {
                Value::ByteSwap {
                    value: Box::new(raw),
                    bits: elem_bits,
                    lane_bits: elem_bits,
                }
            };
            let parts = (0..count)
                .map(|i| {
                    let target = if variant.little_endian() {
                        count - 1 - i
                    } else {
                        i
                    };
                    select(
                        MipsPredicate::Eq,
                        elem.clone(),
                        constant(u64::from(target), wide),
                        elem_val.clone(),
                        constant(0, elem_bits),
                        elem_bits,
                    )
                })
                .collect();
            Some((
                LiftStatus::Partial,
                vec![write_vr(t, join(parts, elem_bits))],
            ))
        }
        "stvebx" | "stvehx" => {
            let elem_bytes: u8 = if m == "stvebx" { 1 } else { 2 };
            let elem_bits = u16::from(elem_bytes) * 8;
            let count = 128 / elem_bits;
            let shift = if elem_bytes == 1 { 0 } else { 1 };
            let wide = u16::from(reg_names.bits);
            let ea = binary(
                BinaryOp::Add,
                gpr_or_zero(reg_names, base),
                gpr(reg_names, index),
                wide,
            );
            let elem = binary(
                BinaryOp::And,
                if shift == 0 {
                    ea
                } else {
                    binary(BinaryOp::ShiftRight, ea, constant(shift, wide), wide)
                },
                constant(u64::from(count - 1), wide),
                wide,
            );
            let elem_lane = |i: u16| {
                let idx = if variant.little_endian() {
                    count - 1 - i
                } else {
                    i
                };
                lane(t, idx, elem_bits)
            };
            let selected = (0..count - 1).fold(elem_lane(count - 1), |acc, i| {
                select(
                    MipsPredicate::Eq,
                    elem.clone(),
                    constant(u64::from(i), wide),
                    elem_lane(i),
                    acc,
                    elem_bits,
                )
            });
            let stored = if variant.little_endian() || elem_bits == 8 {
                selected
            } else {
                Value::ByteSwap {
                    value: Box::new(selected),
                    bits: elem_bits,
                    lane_bits: elem_bits,
                }
            };
            let mut address = x_address(reg_names, base, index);
            address.align_down = if elem_bytes == 1 { 0 } else { elem_bytes };
            Some((
                LiftStatus::Exact,
                vec![write_loc(
                    Location::Memory {
                        address,
                        bits: elem_bits,
                    },
                    stored,
                )],
            ))
        }
        "stvewx" => {
            let wide = u16::from(reg_names.bits);
            let ea = binary(
                BinaryOp::Add,
                gpr_or_zero(reg_names, base),
                gpr(reg_names, index),
                wide,
            );
            let elem = binary(
                BinaryOp::And,
                binary(BinaryOp::ShiftRight, ea, constant(2, wide), wide),
                constant(3, wide),
                wide,
            );
            let word_lane = |i: u16| {
                let idx = if variant.little_endian() { 3 - i } else { i };
                lane(t, idx, 32)
            };
            let selected = (0..3u16).fold(word_lane(3), |acc, i| {
                select(
                    MipsPredicate::Eq,
                    elem.clone(),
                    constant(u64::from(i), wide),
                    word_lane(i),
                    acc,
                    32,
                )
            });
            let stored = if variant.little_endian() {
                selected
            } else {
                Value::ByteSwap {
                    value: Box::new(selected),
                    bits: 32,
                    lane_bits: 32,
                }
            };
            let mut address = x_address(reg_names, base, index);
            address.align_down = 4;
            Some((
                LiftStatus::Exact,
                vec![write_loc(Location::Memory { address, bits: 32 }, stored)],
            ))
        }
        "stvlx" | "stvrx" | "stvlxl" | "stvrxl" if !variant.little_endian() => {
            let wide = u16::from(reg_names.bits);
            let ea = binary(
                BinaryOp::Add,
                gpr_or_zero(reg_names, base),
                gpr(reg_names, index),
                wide,
            );
            let sh = binary(BinaryOp::And, ea, constant(15, wide), wide);
            let sh_bits = extend(
                binary(BinaryOp::ShiftLeft, sh.clone(), constant(3, wide), wide),
                128,
            );
            let inv_bits = bin(BinaryOp::Subtract, constant(128, 128), sh_bits.clone());
            let mut address = x_address(reg_names, base, index);
            address.align_down = 16;
            let old = load_quad(variant, address.clone());
            let src = read_vr(t);
            let value = if matches!(m, "stvlx" | "stvlxl") {
                // Write bytes 0..(16-sh) of src into aligned bytes sh..16.
                let keep_mask = bin(BinaryOp::ShiftLeft, ones128(), inv_bits);
                let merged = bin(
                    BinaryOp::Or,
                    bin(BinaryOp::And, old, keep_mask),
                    bin(BinaryOp::ShiftRight, src.clone(), sh_bits),
                );
                select(MipsPredicate::Eq, sh, constant(0, wide), src, merged, 128)
            } else {
                // Write bytes (16-sh)..16 of src into aligned bytes 0..sh.
                let keep_mask = bin(BinaryOp::ShiftRight, ones128(), sh_bits);
                let merged = bin(
                    BinaryOp::Or,
                    bin(BinaryOp::And, old.clone(), keep_mask),
                    bin(BinaryOp::ShiftLeft, src, inv_bits),
                );
                select(MipsPredicate::Eq, sh, constant(0, wide), old, merged, 128)
            };
            Some((LiftStatus::Exact, vec![store_quad(variant, address, value)]))
        }
        "stvlx" | "stvrx" | "stvlxl" | "stvrxl" => bounded(instruction, Vec::new(), true),
        _ => None,
    }
}

fn bounded(instruction: &Insn, registers: Vec<String>, memory: bool) -> Lifted {
    Some((
        LiftStatus::Partial,
        vec![Effect::BoundedOpaque {
            reason: format!(
                "PowerPC {} vector operation is not modelled",
                instruction.mnemonic
            ),
            registers,
            segment_bases: Vec::new(),
            flags: false,
            direction_flag: false,
            memory,
        }],
    ))
}

/// The writes of a compare's result and, for a record form, CR6: LT is
/// "every lane true", EQ is "every lane false", GT and SO are zero.
fn compare(t: u8, record: bool, value: Value) -> Lifted {
    let mut effects = vec![write_vr(t, value.clone())];
    if record {
        let cr6 = |bit: usize, value: Value| write_loc(reg(CR_BITS[24 + bit], 0, 1), value);
        // `SelectCondition::Compare` accepts 32/64-bit operands, so compare
        // the two 64-bit halves of the 128-bit mask.
        let half = |v: &Value, low_bit: u16| Value::Extend {
            value: Box::new(if low_bit == 0 {
                v.clone()
            } else {
                bin(
                    BinaryOp::ShiftRight,
                    v.clone(),
                    constant(u64::from(low_bit), 128),
                )
            }),
            signed: false,
            bits: 64,
        };
        let test = |expected: u64| {
            let hi = select(
                MipsPredicate::Eq,
                half(&value, 64),
                constant(expected, 64),
                constant(1, 1),
                constant(0, 1),
                1,
            );
            let lo = select(
                MipsPredicate::Eq,
                half(&value, 0),
                constant(expected, 64),
                constant(1, 1),
                constant(0, 1),
                1,
            );
            binary(BinaryOp::And, hi, lo, 1)
        };
        effects.push(cr6(0, test(u64::MAX)));
        effects.push(cr6(1, constant(0, 1)));
        effects.push(cr6(2, test(0)));
        effects.push(cr6(3, constant(0, 1)));
    }
    Some((LiftStatus::Exact, effects))
}

/// Bounds compare (`vcmpbfp`/`vcmpbfp.`): CR6[EQ] is 1 when every lane is 0
/// (all lanes in bounds); LT, GT, and SO are 0.
fn compare_bounds(t: u8, record: bool, value: Value) -> Lifted {
    let mut effects = vec![write_vr(t, value.clone())];
    if record {
        let cr6 = |bit: usize, value: Value| write_loc(reg(CR_BITS[24 + bit], 0, 1), value);
        let half = |v: &Value, low_bit: u16| Value::Extend {
            value: Box::new(if low_bit == 0 {
                v.clone()
            } else {
                bin(
                    BinaryOp::ShiftRight,
                    v.clone(),
                    constant(u64::from(low_bit), 128),
                )
            }),
            signed: false,
            bits: 64,
        };
        let hi = select(
            MipsPredicate::Eq,
            half(&value, 64),
            constant(0, 64),
            constant(1, 1),
            constant(0, 1),
            1,
        );
        let lo = select(
            MipsPredicate::Eq,
            half(&value, 0),
            constant(0, 64),
            constant(1, 1),
            constant(0, 1),
            1,
        );
        effects.push(cr6(0, constant(0, 1)));
        effects.push(cr6(1, constant(0, 1)));
        effects.push(cr6(2, binary(BinaryOp::And, hi, lo, 1)));
        effects.push(cr6(3, constant(0, 1)));
    }
    Some((LiftStatus::Exact, effects))
}

fn cr6_roots() -> Vec<String> {
    CR_BITS[24..28]
        .iter()
        .map(|root| (*root).to_owned())
        .collect()
}

fn splat_width(mnemonic: &str) -> u16 {
    match mnemonic.as_bytes()[mnemonic.len() - 1] {
        b'b' => 8,
        b'h' => 16,
        _ => 32,
    }
}

/// The lane width of a compare, maximum or minimum, from its last letter.
fn compare_width(mnemonic: &str) -> u16 {
    splat_width(mnemonic)
}

fn lane_mask(width: u16) -> u64 {
    (1u64 << width) - 1
}

/// Element `index` (IBM numbering) of `width` bits of vector register `n`.
fn lane(n: u8, index: u16, width: u16) -> Value {
    let low = 128 - (index + 1) * width;
    read_loc(reg(VRS[usize::from(n & 31)], low as u8, width as u8))
}

/// Join elements, the first one most significant, into one value of their
/// combined width. Pairs are joined level by level to keep the tree shallow.
fn join(mut parts: Vec<Value>, mut width: u16) -> Value {
    while parts.len() > 1 {
        let doubled = width * 2;
        parts = parts
            .chunks(2)
            .map(|pair| {
                let high = binary(
                    BinaryOp::ShiftLeft,
                    extend(pair[0].clone(), doubled),
                    constant(u64::from(width), doubled),
                    doubled,
                );
                binary(
                    BinaryOp::Or,
                    high,
                    extend(pair[1].clone(), doubled),
                    doubled,
                )
            })
            .collect();
        width = doubled;
    }
    parts.remove(0)
}

fn packed(op: PackedBinaryOp, a: u8, b: u8, lane_bits: u16) -> Value {
    Value::PackedBinary {
        op,
        left: Box::new(read_vr(a)),
        right: Box::new(read_vr(b)),
        bits: 128,
        lane_bits,
    }
}

/// The low byte of a 64-bit value in all 16 byte lanes.
fn repeat_byte(value: Value) -> Value {
    Value::RepeatLane {
        value: Box::new(value),
        bits: 128,
        lane_bits: 8,
    }
}

fn ones128() -> Value {
    binary(BinaryOp::Subtract, constant(0, 128), constant(1, 128), 128)
}

fn invert(value: Value) -> Value {
    bin(BinaryOp::Xor, value, ones128())
}

fn constant128(high: u64, low: u64) -> Value {
    bin(
        BinaryOp::Or,
        bin(
            BinaryOp::ShiftLeft,
            extend(constant(high, 64), 128),
            constant(64, 128),
        ),
        extend(constant(low, 64), 128),
    )
}

/// An aligned-address quadword read in the image's byte order.
fn load_quad(variant: Variant, address: EffectiveAddress) -> Value {
    let raw = read_loc(Location::Memory { address, bits: 128 });
    if variant.little_endian() {
        raw
    } else {
        Value::ByteSwap {
            value: Box::new(raw),
            bits: 128,
            lane_bits: 128,
        }
    }
}

fn store_quad(variant: Variant, address: EffectiveAddress, value: Value) -> Effect {
    let value = if variant.little_endian() {
        value
    } else {
        Value::ByteSwap {
            value: Box::new(value),
            bits: 128,
            lane_bits: 128,
        }
    };
    write_loc(Location::Memory { address, bits: 128 }, value)
}

fn x_address(reg_names: &'static Names, base: u8, index: u8) -> EffectiveAddress {
    let index_slice = slice(reg_names.gpr[usize::from(index & 31)], 0, reg_names.bits);
    let (base, index) = if base == 0 {
        (Some(index_slice), None)
    } else {
        (
            Some(slice(
                reg_names.gpr[usize::from(base & 31)],
                0,
                reg_names.bits,
            )),
            Some(index_slice),
        )
    };
    EffectiveAddress::from(EffectiveAddressParts {
        segment: None,
        linear_bits: None,
        base,
        index,
        index_signed: false,
        scale: 1,
        displacement: 0,
        address_bits: reg_names.bits,
        absolute: None,
        align_down: 0,
    })
}

fn gpr(reg_names: &'static Names, index: u8) -> Value {
    read_loc(reg(
        reg_names.gpr[usize::from(index & 31)],
        0,
        reg_names.bits,
    ))
}

fn gpr_or_zero(reg_names: &'static Names, index: u8) -> Value {
    if index == 0 {
        constant(0, u16::from(reg_names.bits))
    } else {
        gpr(reg_names, index)
    }
}

fn imm(instruction: &Insn, index: usize) -> Option<i64> {
    instruction
        .operands()
        .iter()
        .filter_map(|op| match op {
            Op::Imm(value) => Some(*value),
            _ => None,
        })
        .nth(index)
}

fn constant(value: u64, bits: u16) -> Value {
    let value = if bits >= 64 {
        value
    } else {
        value & ((1 << bits) - 1)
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

/// A 128-bit operation.
fn bin(op: BinaryOp, left: Value, right: Value) -> Value {
    binary(op, left, right, 128)
}

fn extend(value: Value, bits: u16) -> Value {
    Value::Extend {
        value: Box::new(value),
        bits,
        signed: false,
    }
}

fn select(
    predicate: MipsPredicate,
    left: Value,
    right: Value,
    yes: Value,
    no: Value,
    bits: u16,
) -> Value {
    Value::Select {
        condition: SelectCondition::Compare {
            predicate,
            operands: Box::new([left, right]),
        },
        when_true: Box::new(yes),
        when_false: Box::new(no),
        bits,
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

fn read_vr(index: u8) -> Value {
    read_loc(reg(VRS[usize::from(index & 31)], 0, 128))
}

fn write_vr(index: u8, value: Value) -> Effect {
    write_loc(reg(VRS[usize::from(index & 31)], 0, 128), value)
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

/// The fourth register field of a VA-form word (bits 6-10).
fn rc_field(word: u32) -> u8 {
    ((word >> 6) & 31) as u8
}
