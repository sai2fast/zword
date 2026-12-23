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
//! - Exact: integer add and subtract modulo the lane width, the bitwise
//!   operations, `vsel`, `vsldoi`, `vsl`/`vsr`/`vslo`/`vsro`, the per-lane
//!   shifts and rotates, `vsplt*`, `vspltis*`, the merges, equality and
//!   ordered integer compares (with the CR6 summary of a record form),
//!   integer maximum and minimum, and `lvsl`/`lvsr`.
//! - Partial: `lvx`, `lvxl`, `stvx` and `stvxl` move the quadword at the
//!   effective address as written. The hardware clears the low four bits of
//!   the address, which a memory operand cannot express, so the modelled
//!   domain is an aligned address.
//! - Everything else that decodes as VMX (floating-point lanes, saturating
//!   and widening arithmetic, packs, unpacks, `vperm`, the element and
//!   Cell-unaligned transfers) is a tightly scoped `Effect::BoundedOpaque`:
//!   only the destination vector register (and the CR6 bits of a record
//!   form, or memory for a store) becomes unknown. VSCR is not tracked.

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
        "vrefp" | "vrsqrtefp" | "vrfin" | "vrfiz" | "vrfip" | "vrfim" => {
            let op = match m {
                "vrefp" => PowerVectorOp::FloatReciprocalEstimate,
                "vrsqrtefp" => PowerVectorOp::FloatReciprocalSqrtEstimate,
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
            let address = x_address(reg_names, base, index);
            Some((
                LiftStatus::Partial,
                vec![write_vr(t, load_quad(variant, address))],
            ))
        }
        "stvx" | "stvxl" => {
            let address = x_address(reg_names, base, index);
            Some((
                LiftStatus::Partial,
                vec![store_quad(variant, address, read_vr(t))],
            ))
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
        // Element and Cell-unaligned loads write a destination that
        // depends on the low address bits.
        "lvebx" | "lvehx" | "lvewx" | "lvlx" | "lvrx" | "lvlxl" | "lvrxl" => {
            bounded(instruction, vec![VRS[usize::from(t)].to_owned()], false)
        }
        "stvebx" | "stvehx" | "stvewx" | "stvlx" | "stvrx" | "stvlxl" | "stvrxl" => {
            bounded(instruction, Vec::new(), true)
        }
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
        let test = |expected: Value| {
            select(
                MipsPredicate::Eq,
                value.clone(),
                expected,
                constant(1, 1),
                constant(0, 1),
                1,
            )
        };
        effects.push(cr6(0, test(ones128())));
        effects.push(cr6(1, constant(0, 1)));
        effects.push(cr6(2, test(constant(0, 128))));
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
