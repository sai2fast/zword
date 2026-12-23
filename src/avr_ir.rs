//! AVR semantics for zword IR, from the "AVR Instruction Set Manual"
//! (Microchip DS40002198).
//!
//! Registers: the 32 byte registers live in 16 register-pair roots,
//! `avr_w0` (r1:r0) to `avr_w30` (r31:r30), 16 bits each; `rN` is the low
//! (even N) or high (odd N) byte of its pair. So `movw`, `adiw`, `sbiw`,
//! the X/Y/Z pointers (`avr_w26`, `avr_w28`, `avr_w30`) and the avr-gcc
//! convention's 16-bit arguments read as one value, and a byte operation
//! writes its half. The stack pointer is `avr_sp` (16 bits; SPL and SPH,
//! I/O 0x3d and 0x3e, are its halves), and the status register bits are
//! 1-bit roots (`avr_c`, `avr_z`, `avr_n`, `avr_v`, `avr_s`, `avr_h`,
//! `avr_t`, `avr_i`).
//!
//! Memory: data-space addresses (16 bits, as the instructions form them).
//! I/O registers other than SP and SREG are data-space bytes at 0x20 plus
//! their number, as the hardware maps them.
//!
//! Exact: arithmetic and logic with all the flags they set, compares,
//! moves, multiplies, loads and stores of the data space (all pointer
//! modes), `push`/`pop`, `in`/`out`, `sbi`/`cbi`, bit and flag operations,
//! branches, skips (as compare-and-branch over the next instruction),
//! jumps and returns. Calls are `AbiCall` under the avr-gcc convention
//! (`partial`, an assumption about the callee); `rcall .+0` (avr-gcc's way
//! to allocate two bytes of stack) is the push of a return address.
//!
//! Opaque, naming the instruction: program-memory loads and stores (`lpm`,
//! `elpm`, `spm`: a separate address space), `des`, `xch`/`las`/`lac`/
//! `lat`, `sleep`, `wdr`, `break`, `reti`, `eijmp`/`eicall` (EIND), and the
//! `fmul*` forms.

use crate::analysis::{Block, InstructionRecord};
use crate::avr::{Insn, Mode, Op, Ptr};
use crate::ir::{
    BinaryOp, CallConvention, ControlTarget, Effect, EffectiveAddress, EffectiveAddressParts,
    InstructionIr, LiftStatus, Location, MipsPredicate, RegisterSlice, SelectCondition, Value,
    opaque,
};

pub(crate) const SP: &str = "avr_sp";
pub(crate) const PAIRS: [&str; 16] = [
    "avr_w0", "avr_w2", "avr_w4", "avr_w6", "avr_w8", "avr_w10", "avr_w12", "avr_w14", "avr_w16",
    "avr_w18", "avr_w20", "avr_w22", "avr_w24", "avr_w26", "avr_w28", "avr_w30",
];
/// SREG bits by bit number: C, Z, N, V, S, H, T, I.
pub(crate) const SREG: [&str; 8] = [
    "avr_c", "avr_z", "avr_n", "avr_v", "avr_s", "avr_h", "avr_t", "avr_i",
];
const C: usize = 0;
const Z: usize = 1;
const N: usize = 2;
const V: usize = 3;
const S: usize = 4;
const H: usize = 5;
const T: usize = 6;

/// 1-bit roots, for `crate::ir::register_root_bits`.
pub(crate) fn is_bit_root(root: &str) -> bool {
    SREG.contains(&root)
}

/// 16-bit roots, for `crate::ir::register_root_bits`.
pub(crate) fn is_word_root(root: &str) -> bool {
    root == SP || PAIRS.contains(&root)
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

fn extend(value: Value, bits: u16, signed: bool) -> Value {
    Value::Extend {
        value: Box::new(value),
        bits,
        signed,
    }
}

/// A comparison on AVR's 8- and 16-bit values as zword's 32-bit compares:
/// both operands extended by the predicate's signedness.
fn widen(predicate: MipsPredicate, left: Value, right: Value) -> (MipsPredicate, Value, Value) {
    let signed = matches!(
        predicate,
        MipsPredicate::Lt | MipsPredicate::Ge | MipsPredicate::Le | MipsPredicate::Gt
    );
    (
        predicate,
        extend(left, 32, signed),
        extend(right, 32, signed),
    )
}

/// A 1-bit value: 1 when `left predicate right` holds (8- or 16-bit
/// operands).
fn bit(predicate: MipsPredicate, left: Value, right: Value) -> Value {
    let (predicate, left, right) = widen(predicate, left, right);
    Value::Select {
        condition: SelectCondition::Compare {
            predicate,
            operands: Box::new([left, right]),
        },
        when_true: Box::new(constant(1, 1)),
        when_false: Box::new(constant(0, 1)),
        bits: 1,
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

fn slice(root: &str, low_bit: u8, bits: u8) -> Location {
    Location::Register {
        slice: RegisterSlice {
            root: root.into(),
            low_bit,
            bits,
        },
    }
}

/// Byte register `n`: a half of its pair root.
fn r(n: u8) -> Location {
    slice(PAIRS[usize::from((n >> 1) & 15)], 8 * (n & 1), 8)
}

fn rv(n: u8) -> Value {
    read_loc(r(n))
}

/// The pair root holding `n` and `n + 1` (`n` even).
fn pair(n: u8) -> Location {
    slice(PAIRS[usize::from((n >> 1) & 15)], 0, 16)
}

fn flag(index: usize) -> Location {
    slice(SREG[index], 0, 1)
}

fn flag_value(index: usize) -> Value {
    read_loc(flag(index))
}

fn sp() -> Location {
    slice(SP, 0, 16)
}

/// Bit `index` of an 8- or 16-bit value as a 1-bit value.
fn bit_of(value: Value, index: u32, bits: u16) -> Value {
    bit(
        MipsPredicate::Ne,
        binary(BinaryOp::And, value, constant(1 << index, bits), bits),
        constant(0, bits),
    )
}

fn or1(a: Value, b: Value) -> Value {
    binary(BinaryOp::Or, a, b, 1)
}

fn and1(a: Value, b: Value) -> Value {
    binary(BinaryOp::And, a, b, 1)
}

fn xor1(a: Value, b: Value) -> Value {
    binary(BinaryOp::Xor, a, b, 1)
}

fn not(value: Value, bits: u16) -> Value {
    binary(BinaryOp::Xor, value, constant(u64::MAX, bits), bits)
}

fn address(base: Option<Location>, displacement: i64) -> EffectiveAddress {
    let base = base.map(|location| match location {
        Location::Register { slice } => slice,
        _ => unreachable!("address bases are registers"),
    });
    let absolute = base.is_none().then(|| (displacement as u64) & 0xffff);
    EffectiveAddress::from(EffectiveAddressParts {
        segment: None,
        linear_bits: None,
        base,
        index: None,
        index_signed: false,
        scale: 1,
        displacement: if absolute.is_some() { 0 } else { displacement },
        address_bits: 16,
        absolute,
        align_down: 0,
    })
}

fn memory(address: EffectiveAddress) -> Location {
    Location::Memory { address, bits: 8 }
}

fn absolute(data: u64) -> Location {
    memory(address(None, data as i64))
}

fn pointer(p: Ptr) -> u8 {
    match p {
        Ptr::X => 26,
        Ptr::Y => 28,
        Ptr::Z => 30,
    }
}

/// The calling convention of AVR code.
pub(crate) const CONVENTION: CallConvention = CallConvention::AvrGcc;

/// What set the flags, when a later branch may use it directly.
#[derive(Clone)]
struct Compared {
    left: Value,
    right: Value,
    /// Register roots the operands read.
    reads: Vec<&'static str>,
    /// The low byte compare of a 16-bit `cp`/`cpc` pair: (left register,
    /// right register or `None` for `cpi`'s immediate, immediate).
    low: Option<(u8, Option<u8>, u8)>,
}

struct Lifter {
    compared: Option<Compared>,
    /// r1 (avr-gcc's zero register) still holds 0 in this block.
    r1_zero: bool,
}

/// A value with every read of r1 replaced by 0.
fn zero_r1(value: Value) -> Value {
    match value {
        Value::Read { location } => match location.as_ref() {
            Location::Register { slice }
                if slice.root.as_str() == PAIRS[0] && slice.low_bit == 8 && slice.bits == 8 =>
            {
                constant(0, 8)
            }
            _ => Value::Read { location },
        },
        Value::Binary {
            op,
            left,
            right,
            bits,
        } => Value::Binary {
            op,
            left: Box::new(zero_r1(*left)),
            right: Box::new(zero_r1(*right)),
            bits,
        },
        Value::Extend {
            value,
            bits,
            signed,
        } => Value::Extend {
            value: Box::new(zero_r1(*value)),
            bits,
            signed,
        },
        Value::Select {
            condition:
                SelectCondition::Compare {
                    predicate,
                    operands,
                },
            when_true,
            when_false,
            bits,
        } => {
            let [left, right] = *operands;
            Value::Select {
                condition: SelectCondition::Compare {
                    predicate,
                    operands: Box::new([zero_r1(left), zero_r1(right)]),
                },
                when_true: Box::new(zero_r1(*when_true)),
                when_false: Box::new(zero_r1(*when_false)),
                bits,
            }
        }
        other => other,
    }
}

fn zero_r1_effect(effect: Effect) -> Effect {
    match effect {
        Effect::Write {
            destination,
            value,
            zero_extend_upper,
        } => Effect::Write {
            destination,
            value: zero_r1(value),
            zero_extend_upper,
        },
        Effect::RiscvBranch {
            target,
            predicate,
            left,
            right,
        } => Effect::RiscvBranch {
            target,
            predicate,
            left: zero_r1(left),
            right: Box::new(zero_r1(*right)),
        },
        other => other,
    }
}

/// Lift every record of a block in order.
pub(crate) fn lift_block(block: &Block) -> Vec<InstructionIr> {
    let mut lifter = Lifter {
        compared: None,
        r1_zero: true,
    };
    let mut previous_end = None;
    block
        .instructions
        .iter()
        .map(|record| {
            if previous_end != Some(record.address) {
                lifter.compared = None;
            }
            previous_end = record.address.checked_add(u64::from(record.size));
            match crate::avr::record_instruction(record.address, &record.bytes.as_str())
                .filter(|_| record.flow != "invalid")
            {
                Some(instruction) => lifter.lift(record, &instruction),
                None => {
                    lifter.compared = None;
                    opaque(record, "invalid or unrecognized AVR instruction bytes")
                }
            }
        })
        .collect()
}

/// The flags of `left - right (- carry) = result` on `bits`-bit values.
fn subtract_flags(
    left: &Value,
    right: &Value,
    result: &Value,
    bits: u16,
    carry: bool,
) -> Vec<Effect> {
    let top = u32::from(bits) - 1;
    let zero = constant(0, bits);
    let mut effects = Vec::new();
    let z = bit(MipsPredicate::Eq, result.clone(), zero.clone());
    // cpc/sbc keep Z when the result is zero.
    let z = if carry { and1(z, flag_value(Z)) } else { z };
    let borrow = bit(MipsPredicate::Ltu, left.clone(), right.clone());
    let c = if carry {
        or1(
            borrow,
            and1(
                flag_value(C),
                bit(MipsPredicate::Eq, left.clone(), right.clone()),
            ),
        )
    } else {
        borrow
    };
    let n = bit_of(result.clone(), top, bits);
    let v = bit_of(
        binary(
            BinaryOp::And,
            binary(BinaryOp::Xor, left.clone(), right.clone(), bits),
            binary(BinaryOp::Xor, left.clone(), result.clone(), bits),
            bits,
        ),
        top,
        bits,
    );
    // Half borrow out of bit 3: (~a & b) | (b & r) | (r & ~a).
    let na = not(left.clone(), bits);
    let half = binary(
        BinaryOp::Or,
        binary(
            BinaryOp::Or,
            binary(BinaryOp::And, na.clone(), right.clone(), bits),
            binary(BinaryOp::And, right.clone(), result.clone(), bits),
            bits,
        ),
        binary(BinaryOp::And, result.clone(), na, bits),
        bits,
    );
    effects.push(write_loc(flag(H), bit_of(half, 3, bits)));
    effects.push(write_loc(flag(V), v.clone()));
    effects.push(write_loc(flag(N), n.clone()));
    effects.push(write_loc(flag(S), xor1(n, v)));
    effects.push(write_loc(flag(Z), z));
    effects.push(write_loc(flag(C), c));
    effects
}

/// The flags of `left + right (+ carry) = result` on bytes.
fn add_flags(left: &Value, right: &Value, result: &Value, carry: bool) -> Vec<Effect> {
    let zero = constant(0, 8);
    let c = bit(MipsPredicate::Ltu, result.clone(), left.clone());
    let c = if carry {
        or1(
            c,
            and1(
                flag_value(C),
                bit(MipsPredicate::Eq, result.clone(), left.clone()),
            ),
        )
    } else {
        c
    };
    let n = bit_of(result.clone(), 7, 8);
    let v = bit_of(
        binary(
            BinaryOp::And,
            not(binary(BinaryOp::Xor, left.clone(), right.clone(), 8), 8),
            binary(BinaryOp::Xor, left.clone(), result.clone(), 8),
            8,
        ),
        7,
        8,
    );
    // Half carry out of bit 3: (a & b) | (b & ~r) | (~r & a).
    let nr = not(result.clone(), 8);
    let half = binary(
        BinaryOp::Or,
        binary(
            BinaryOp::Or,
            binary(BinaryOp::And, left.clone(), right.clone(), 8),
            binary(BinaryOp::And, right.clone(), nr.clone(), 8),
            8,
        ),
        binary(BinaryOp::And, nr, left.clone(), 8),
        8,
    );
    vec![
        write_loc(flag(H), bit_of(half, 3, 8)),
        write_loc(flag(V), v.clone()),
        write_loc(flag(N), n.clone()),
        write_loc(flag(S), xor1(n, v)),
        write_loc(flag(Z), bit(MipsPredicate::Eq, result.clone(), zero)),
        write_loc(flag(C), c),
    ]
}

/// N, Z, V = 0, S = N of a logical result.
fn logic_flags(result: &Value, bits: u16) -> Vec<Effect> {
    let n = bit_of(result.clone(), u32::from(bits) - 1, bits);
    vec![
        write_loc(flag(V), constant(0, 1)),
        write_loc(flag(N), n.clone()),
        write_loc(flag(S), n),
        write_loc(
            flag(Z),
            bit(MipsPredicate::Eq, result.clone(), constant(0, bits)),
        ),
    ]
}

type Lifted = Option<(LiftStatus, Vec<Effect>)>;

fn exact(effects: Vec<Effect>) -> Lifted {
    Some((LiftStatus::Exact, effects))
}

fn reg_op(op: &Op) -> Option<u8> {
    match op {
        Op::R(n) => Some(*n),
        _ => None,
    }
}

fn imm_op(op: &Op) -> Option<u8> {
    match op {
        Op::Imm(n) | Op::Io(n) | Op::Bit(n) => Some(*n),
        _ => None,
    }
}

fn root_of(n: u8) -> &'static str {
    PAIRS[usize::from((n >> 1) & 15)]
}

impl Lifter {
    fn lift(&mut self, record: &InstructionRecord, instruction: &Insn) -> InstructionIr {
        let mut compared = None;
        let lifted = self.lift_one(record, instruction, &mut compared);
        let (status, effects) = lifted.unwrap_or_else(|| {
            (
                LiftStatus::Opaque,
                vec![Effect::Opaque {
                    reason: format!("AVR {} is not modelled", instruction.mnemonic),
                }],
            )
        });
        // avr-gcc keeps r1 zero (its `__zero_reg__`) at every function
        // boundary and clears it right after the multiplies that use it:
        // while this block has not written r1, r1 reads as 0 (an ABI
        // assumption, as the convention's other rules are).
        let effects = if self.r1_zero {
            effects.into_iter().map(zero_r1_effect).collect()
        } else {
            effects
        };
        let writes_r1 = effects.iter().any(|effect| {
            matches!(effect, Effect::Write { destination: Location::Register { slice }, .. }
                if slice.root.as_str() == PAIRS[0] && slice.low_bit + slice.bits > 8)
        });
        if writes_r1 {
            let clears = matches!(instruction.mnemonic, "clr" | "eor")
                && instruction.operands() == [Op::R(1)]
                || instruction.operands() == [Op::R(1), Op::R(1)];
            self.r1_zero = clears;
        }
        if !matches!(status, LiftStatus::Exact | LiftStatus::Partial) {
            self.r1_zero = false;
        }
        self.update(&effects, compared);
        InstructionIr {
            address: record.address,
            size: record.size,
            bytes: record.bytes.as_str().into(),
            status,
            effects,
            pe_import: None,
        }
    }

    fn update(&mut self, effects: &[Effect], compared: Option<Compared>) {
        if compared.is_some() {
            self.compared = compared;
            return;
        }
        let mut flags = false;
        for effect in effects {
            match effect {
                Effect::Write {
                    destination: Location::Register { slice },
                    ..
                } => {
                    if is_bit_root(&slice.root) {
                        flags = true;
                    }
                    if self
                        .compared
                        .as_ref()
                        .is_some_and(|c| c.reads.contains(&slice.root.as_str()))
                    {
                        self.compared = None;
                    }
                }
                Effect::Write { .. } | Effect::Nop | Effect::RiscvBranch { .. } => {}
                _ => self.compared = None,
            }
        }
        if flags {
            self.compared = None;
        }
    }

    /// The branch condition "SREG bit `s` is `set`".
    fn condition(&self, s: usize, set: bool) -> (MipsPredicate, Value, Value) {
        use MipsPredicate::*;
        if let Some(c) = &self.compared {
            let (l, r) = (c.left.clone(), c.right.clone());
            let found = match (s, set) {
                (Z, true) => Some((Eq, l, r)),
                (Z, false) => Some((Ne, l, r)),
                (C, true) => Some((Ltu, l, r)),
                (C, false) => Some((Geu, l, r)),
                (S, true) => Some((Lt, l, r)),
                (S, false) => Some((Ge, l, r)),
                _ => None,
            };
            if let Some((predicate, left, right)) = found {
                return widen(predicate, left, right);
            }
        }
        (
            if set { Ne } else { Eq },
            extend(flag_value(s), 32, false),
            constant(0, 32),
        )
    }

    fn lift_one(
        &mut self,
        record: &InstructionRecord,
        instruction: &Insn,
        compared: &mut Option<Compared>,
    ) -> Lifted {
        let ops = instruction.operands();
        let pc = record.address;
        let next = pc.wrapping_add(u64::from(instruction.len));
        let rd = ops.first().and_then(reg_op);
        let second = ops.get(1);
        let rr = second.and_then(reg_op);
        let k = second.and_then(imm_op);
        let m = instruction.mnemonic;
        let byte_result = |d: u8, value: Value, flags: Vec<Effect>| {
            let mut effects = vec![write_loc(r(d), value)];
            effects.extend(flags);
            exact(effects)
        };
        match m {
            "nop" => exact(vec![Effect::Nop]),
            "mov" => exact(vec![write_loc(r(rd?), rv(rr?))]),
            "ldi" => exact(vec![write_loc(r(rd?), constant(u64::from(k?), 8))]),
            "movw" => exact(vec![write_loc(pair(rd?), read_loc(pair(rr?)))]),
            "add" | "adc" | "lsl" | "rol" => {
                let d = rd?;
                let s = rr.unwrap_or(d);
                let (a, b) = (rv(d), rv(s));
                let carry = matches!(m, "adc" | "rol");
                let mut sum = binary(BinaryOp::Add, a.clone(), b.clone(), 8);
                if carry {
                    sum = binary(BinaryOp::Add, sum, extend(flag_value(C), 8, false), 8);
                }
                let flags = add_flags(&a, &b, &sum, carry);
                byte_result(d, sum, flags)
            }
            "sub" | "sbc" | "subi" | "sbci" | "cp" | "cpc" | "cpi" => {
                let d = rd?;
                let a = rv(d);
                let b = match (rr, k) {
                    (Some(s), _) => rv(s),
                    (None, Some(k)) => constant(u64::from(k), 8),
                    _ => return None,
                };
                let carry = matches!(m, "sbc" | "sbci" | "cpc");
                let mut diff = binary(BinaryOp::Subtract, a.clone(), b.clone(), 8);
                if carry {
                    diff = binary(BinaryOp::Subtract, diff, extend(flag_value(C), 8, false), 8);
                }
                let flags = subtract_flags(&a, &b, &diff, 8, carry);
                let compare = m.starts_with("cp");
                // A compare (or subtraction) a branch may read directly.
                let mut reads = vec![root_of(d)];
                if let Some(s) = rr {
                    reads.push(root_of(s));
                }
                *compared = if !carry {
                    Some(Compared {
                        left: a.clone(),
                        right: b.clone(),
                        reads: reads.clone(),
                        low: Some((d, rr, k.unwrap_or(0))),
                    })
                } else {
                    // cpc/sbc of the high bytes after the low bytes' cp:
                    // one 16-bit comparison of the pairs.
                    self.compared
                        .as_ref()
                        .and_then(|c| c.low)
                        .and_then(|(low_d, low_r, low_k)| {
                            let pair_left = low_d & 1 == 0 && low_d + 1 == d;
                            let right = match (low_r, rr, k) {
                                (Some(lr), Some(hr), _) if lr & 1 == 0 && lr + 1 == hr => {
                                    read_loc(pair(lr))
                                }
                                // cpi low; cpc high, r1 (avr-gcc's zero register).
                                (None, Some(1), _) => constant(u64::from(low_k), 16),
                                // cpi low; sbci high, K.
                                (None, None, Some(hk)) => {
                                    constant(u64::from(low_k) | (u64::from(hk) << 8), 16)
                                }
                                _ => return None,
                            };
                            pair_left.then(|| Compared {
                                left: read_loc(pair(low_d)),
                                right,
                                reads: {
                                    let mut reads = self
                                        .compared
                                        .as_ref()
                                        .map_or_else(Vec::new, |c| c.reads.clone());
                                    reads.extend(rr.map(root_of));
                                    reads
                                },
                                low: None,
                            })
                        })
                };
                if compare {
                    exact(flags)
                } else {
                    // A subtraction's result changes its own left operand:
                    // its comparison no longer reads as one.
                    *compared = None;
                    byte_result(d, diff, flags)
                }
            }
            "and" | "andi" | "or" | "ori" | "eor" | "tst" | "clr" => {
                let d = rd?;
                let b = match (rr, k) {
                    (Some(s), _) => rv(s),
                    (None, Some(k)) => constant(u64::from(k), 8),
                    _ => rv(d),
                };
                let op = match m {
                    "and" | "andi" | "tst" => BinaryOp::And,
                    "or" | "ori" => BinaryOp::Or,
                    _ => BinaryOp::Xor,
                };
                let value = binary(op, rv(d), b, 8);
                let flags = logic_flags(&value, 8);
                if m == "tst" {
                    *compared = Some(Compared {
                        left: rv(d),
                        right: constant(0, 8),
                        reads: vec![root_of(d)],
                        low: None,
                    });
                    let mut effects = flags;
                    effects.push(write_loc(flag(C), constant(0, 1)));
                    // tst leaves C; only the logical flags change.
                    effects.pop();
                    return exact(effects);
                }
                byte_result(rd?, value, flags)
            }
            "com" => {
                let d = rd?;
                let value = not(rv(d), 8);
                let mut flags = logic_flags(&value, 8);
                flags.push(write_loc(flag(C), constant(1, 1)));
                byte_result(d, value, flags)
            }
            "neg" => {
                let d = rd?;
                let zero = constant(0, 8);
                let value = binary(BinaryOp::Subtract, zero.clone(), rv(d), 8);
                let flags = subtract_flags(&zero, &rv(d), &value, 8, false);
                byte_result(d, value, flags)
            }
            "inc" | "dec" => {
                let d = rd?;
                let op = if m == "inc" {
                    BinaryOp::Add
                } else {
                    BinaryOp::Subtract
                };
                let value = binary(op, rv(d), constant(1, 8), 8);
                let n = bit_of(value.clone(), 7, 8);
                // Overflow: inc 0x7f -> 0x80, dec 0x80 -> 0x7f.
                let edge = if m == "inc" { 0x7f } else { 0x80 };
                let v = bit(MipsPredicate::Eq, rv(d), constant(edge, 8));
                byte_result(
                    d,
                    value.clone(),
                    vec![
                        write_loc(flag(V), v.clone()),
                        write_loc(flag(N), n.clone()),
                        write_loc(flag(S), xor1(n, v)),
                        write_loc(flag(Z), bit(MipsPredicate::Eq, value, constant(0, 8))),
                    ],
                )
            }
            "lsr" | "asr" | "ror" => {
                let d = rd?;
                let op = if m == "asr" {
                    BinaryOp::ShiftArithmeticRight
                } else {
                    BinaryOp::ShiftRight
                };
                let mut value = binary(op, rv(d), constant(1, 8), 8);
                if m == "ror" {
                    value = binary(
                        BinaryOp::Or,
                        value,
                        binary(
                            BinaryOp::ShiftLeft,
                            extend(flag_value(C), 8, false),
                            constant(7, 8),
                            8,
                        ),
                        8,
                    );
                }
                let c = bit_of(rv(d), 0, 8);
                let n = bit_of(value.clone(), 7, 8);
                let v = xor1(n.clone(), c.clone());
                byte_result(
                    d,
                    value.clone(),
                    vec![
                        write_loc(flag(C), c),
                        write_loc(flag(N), n.clone()),
                        write_loc(flag(V), v.clone()),
                        write_loc(flag(S), xor1(n, v)),
                        write_loc(flag(Z), bit(MipsPredicate::Eq, value, constant(0, 8))),
                    ],
                )
            }
            "swap" => {
                let d = rd?;
                let value = binary(
                    BinaryOp::Or,
                    binary(BinaryOp::ShiftLeft, rv(d), constant(4, 8), 8),
                    binary(BinaryOp::ShiftRight, rv(d), constant(4, 8), 8),
                    8,
                );
                exact(vec![write_loc(r(d), value)])
            }
            "adiw" | "sbiw" => {
                let d = rd?;
                let op = if m == "adiw" {
                    BinaryOp::Add
                } else {
                    BinaryOp::Subtract
                };
                let a = read_loc(pair(d));
                let b = constant(u64::from(k?), 16);
                let value = binary(op, a.clone(), b.clone(), 16);
                let mut effects = vec![write_loc(pair(d), value.clone())];
                let n = bit_of(value.clone(), 15, 16);
                let (v, c) = if m == "adiw" {
                    (
                        and1(not(bit_of(a.clone(), 15, 16), 1), n.clone()),
                        bit(MipsPredicate::Ltu, value.clone(), a.clone()),
                    )
                } else {
                    (
                        and1(bit_of(a.clone(), 15, 16), not(n.clone(), 1)),
                        bit(MipsPredicate::Ltu, a.clone(), b.clone()),
                    )
                };
                effects.extend([
                    write_loc(flag(V), v.clone()),
                    write_loc(flag(N), n.clone()),
                    write_loc(flag(S), xor1(n, v)),
                    write_loc(flag(Z), bit(MipsPredicate::Eq, value, constant(0, 16))),
                    write_loc(flag(C), c),
                ]);
                if m == "sbiw" {
                    *compared = None;
                }
                exact(effects)
            }
            "mul" | "muls" | "mulsu" => {
                let (d, s) = (rd?, rr?);
                let (sd, ss) = match m {
                    "mul" => (false, false),
                    "muls" => (true, true),
                    _ => (true, false),
                };
                let product = binary(
                    BinaryOp::Multiply,
                    extend(rv(d), 16, sd),
                    extend(rv(s), 16, ss),
                    16,
                );
                exact(vec![
                    write_loc(pair(0), product.clone()),
                    write_loc(flag(C), bit_of(product.clone(), 15, 16)),
                    write_loc(flag(Z), bit(MipsPredicate::Eq, product, constant(0, 16))),
                ])
            }
            "ld" | "st" | "ldd" | "std" => {
                let (register, place) = if m.starts_with('l') {
                    (rd?, *second?)
                } else {
                    (reg_op(second?)?, *ops.first()?)
                };
                let (p, mode, displacement) = match place {
                    Op::Ptr(p, mode) => (p, mode, 0),
                    Op::Disp(p, q) => (p, Mode::Plain, i64::from(q)),
                    _ => return None,
                };
                let base = pointer(p);
                let mut effects = Vec::new();
                if mode == Mode::PreDec {
                    effects.push(write_loc(
                        pair(base),
                        binary(
                            BinaryOp::Subtract,
                            read_loc(pair(base)),
                            constant(1, 16),
                            16,
                        ),
                    ));
                }
                let location = memory(address(Some(pair(base)), displacement));
                if m.starts_with('l') {
                    effects.push(write_loc(r(register), read_loc(location)));
                } else {
                    effects.push(write_loc(location, rv(register)));
                }
                if mode == Mode::PostInc {
                    effects.push(write_loc(
                        pair(base),
                        binary(BinaryOp::Add, read_loc(pair(base)), constant(1, 16), 16),
                    ));
                }
                exact(effects)
            }
            "lds" => match second? {
                Op::Data(a) => exact(vec![write_loc(r(rd?), read_loc(absolute(u64::from(*a))))]),
                _ => None,
            },
            "sts" => match ops.first()? {
                Op::Data(a) => exact(vec![write_loc(
                    absolute(u64::from(*a)),
                    rv(reg_op(second?)?),
                )]),
                _ => None,
            },
            // Post-decrement push, pre-increment pop.
            "push" => exact(vec![
                write_loc(memory(address(Some(sp()), 0)), rv(rd?)),
                write_loc(
                    sp(),
                    binary(BinaryOp::Subtract, read_loc(sp()), constant(1, 16), 16),
                ),
            ]),
            "pop" => exact(vec![
                write_loc(
                    sp(),
                    binary(BinaryOp::Add, read_loc(sp()), constant(1, 16), 16),
                ),
                write_loc(r(rd?), read_loc(memory(address(Some(sp()), 0)))),
            ]),
            "in" => {
                let d = rd?;
                let value = match k? {
                    0x3d => read_loc(slice(SP, 0, 8)),
                    0x3e => read_loc(slice(SP, 8, 8)),
                    0x3f => (0..8).fold(constant(0, 8), |value, index| {
                        binary(
                            BinaryOp::Or,
                            value,
                            binary(
                                BinaryOp::ShiftLeft,
                                extend(flag_value(index), 8, false),
                                constant(index as u64, 8),
                                8,
                            ),
                            8,
                        )
                    }),
                    io => read_loc(absolute(0x20 + u64::from(io))),
                };
                exact(vec![write_loc(r(d), value)])
            }
            "out" => {
                let io = imm_op(ops.first()?)?;
                let s = rr?;
                match io {
                    0x3d => exact(vec![write_loc(slice(SP, 0, 8), rv(s))]),
                    0x3e => exact(vec![write_loc(slice(SP, 8, 8), rv(s))]),
                    0x3f => exact(
                        (0..8)
                            .map(|index| write_loc(flag(index), bit_of(rv(s), index as u32, 8)))
                            .collect(),
                    ),
                    io => exact(vec![write_loc(absolute(0x20 + u64::from(io)), rv(s))]),
                }
            }
            "sbi" | "cbi" => {
                let io = imm_op(ops.first()?)?;
                let b = k?;
                if io >= 0x1d {
                    return None;
                }
                let location = absolute(0x20 + u64::from(io));
                let value = if m == "sbi" {
                    binary(
                        BinaryOp::Or,
                        read_loc(location.clone()),
                        constant(1 << b, 8),
                        8,
                    )
                } else {
                    binary(
                        BinaryOp::And,
                        read_loc(location.clone()),
                        constant(!(1u64 << b), 8),
                        8,
                    )
                };
                exact(vec![write_loc(location, value)])
            }
            "bst" => exact(vec![write_loc(flag(T), bit_of(rv(rd?), u32::from(k?), 8))]),
            "bld" => {
                let d = rd?;
                let b = k?;
                let cleared = binary(BinaryOp::And, rv(d), constant(!(1u64 << b), 8), 8);
                let set = binary(
                    BinaryOp::ShiftLeft,
                    extend(flag_value(T), 8, false),
                    constant(u64::from(b), 8),
                    8,
                );
                exact(vec![write_loc(r(d), binary(BinaryOp::Or, cleared, set, 8))])
            }
            "sec" | "sez" | "sen" | "sev" | "ses" | "seh" | "set" | "sei" | "clc" | "clz"
            | "cln" | "clv" | "cls" | "clh" | "clt" | "cli" => {
                let index = ["c", "z", "n", "v", "s", "h", "t", "i"]
                    .iter()
                    .position(|name| *name == &m[2..])?;
                exact(vec![write_loc(
                    flag(index),
                    constant(u64::from(m.starts_with("se")), 1),
                )])
            }
            // Conditional branches on one SREG bit.
            _ if m.starts_with("br") => {
                let target = instruction.target?;
                let word = instruction.words[0];
                let s = usize::from(word & 7);
                let set = word & 0x0400 == 0;
                let (predicate, left, right) = self.condition(s, set);
                exact(vec![Effect::RiscvBranch {
                    target,
                    predicate,
                    left,
                    right: Box::new(right),
                }])
            }
            // Skips: a branch over the next instruction.
            "cpse" | "sbrc" | "sbrs" | "sbic" | "sbis" => {
                let target = instruction.target?;
                let (predicate, left, right) = match m {
                    "cpse" => (MipsPredicate::Eq, rv(rd?), rv(rr?)),
                    "sbrc" | "sbrs" => (
                        if m == "sbrc" {
                            MipsPredicate::Eq
                        } else {
                            MipsPredicate::Ne
                        },
                        binary(BinaryOp::And, rv(rd?), constant(1 << k?, 8), 8),
                        constant(0, 8),
                    ),
                    _ => {
                        let io = imm_op(ops.first()?)?;
                        (
                            if m == "sbic" {
                                MipsPredicate::Eq
                            } else {
                                MipsPredicate::Ne
                            },
                            binary(
                                BinaryOp::And,
                                read_loc(absolute(0x20 + u64::from(io))),
                                constant(1 << k?, 8),
                                8,
                            ),
                            constant(0, 8),
                        )
                    }
                };
                let (predicate, left, right) = widen(predicate, left, right);
                exact(vec![Effect::RiscvBranch {
                    target,
                    predicate,
                    left,
                    right: Box::new(right),
                }])
            }
            "rjmp" | "jmp" => exact(vec![Effect::Branch {
                target: ControlTarget::Direct {
                    address: instruction.target?,
                },
                condition: None,
            }]),
            "rcall" | "call" => {
                let target = instruction.target?;
                if target == next {
                    // `rcall .+0`: pushes the return address; two bytes of
                    // stack for the frame.
                    let ret = next >> 1;
                    return exact(vec![
                        write_loc(memory(address(Some(sp()), 0)), constant(ret & 0xff, 8)),
                        write_loc(
                            memory(address(Some(sp()), -1)),
                            constant((ret >> 8) & 0xff, 8),
                        ),
                        write_loc(
                            sp(),
                            binary(BinaryOp::Subtract, read_loc(sp()), constant(2, 16), 16),
                        ),
                    ]);
                }
                Some((
                    LiftStatus::Partial,
                    vec![Effect::AbiCall {
                        target: ControlTarget::Direct { address: target },
                        convention: CONVENTION,
                        link_address: Some(next),
                        go_evidence: None,
                    }],
                ))
            }
            "icall" => Some((
                LiftStatus::Partial,
                vec![Effect::AbiCall {
                    target: ControlTarget::Indirect {
                        value: binary(
                            BinaryOp::ShiftLeft,
                            extend(read_loc(pair(30)), 32, false),
                            constant(1, 32),
                            32,
                        ),
                    },
                    convention: CONVENTION,
                    link_address: Some(next),
                    go_evidence: None,
                }],
            )),
            "ijmp" => exact(vec![Effect::Branch {
                target: ControlTarget::Indirect {
                    value: binary(
                        BinaryOp::ShiftLeft,
                        extend(read_loc(pair(30)), 32, false),
                        constant(1, 32),
                        32,
                    ),
                },
                condition: None,
            }]),
            // The return address the call pushed: a big-endian word
            // address at SP+1.
            "ret" => exact(vec![Effect::RegisterReturn {
                target: binary(
                    BinaryOp::ShiftLeft,
                    extend(
                        Value::ByteSwap {
                            value: Box::new(read_loc(Location::Memory {
                                address: address(Some(sp()), 1),
                                bits: 16,
                            })),
                            bits: 16,
                            lane_bits: 16,
                        },
                        32,
                        false,
                    ),
                    constant(1, 32),
                    32,
                ),
            }]),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(address: u64, bytes: &[u8]) -> InstructionRecord {
        InstructionRecord {
            address,
            size: bytes.len() as u32,
            bytes: crate::analysis::RecordBytes::new(bytes),
            text: String::new(),
            flow: "next".into(),
            successors: smallvec::SmallVec::new(),
            thumb_it: None,
            jump_table: None,
            go_call: None,
            pe_import: None,
            xbe_kernel_import: None,
        }
    }

    fn lift(rows: &[&[u8]]) -> Vec<InstructionIr> {
        let mut address = 0x100;
        let instructions = rows
            .iter()
            .map(|bytes| {
                let row = record(address, bytes);
                address += bytes.len() as u64;
                row
            })
            .collect();
        lift_block(&Block {
            start: 0x100,
            instructions,
            successors: smallvec::SmallVec::new(),
        })
    }

    #[test]
    fn registers_are_halves_of_pairs() {
        // movw r24, r22; ldi r25, 0x12
        let lifted = lift(&[&[0xcb, 0x01], &[0x92, 0xe1]]);
        assert_eq!(lifted[0].effects, [write_loc(pair(24), read_loc(pair(22)))]);
        assert_eq!(
            lifted[1].effects,
            [write_loc(slice("avr_w24", 8, 8), constant(0x12, 8))]
        );
    }

    #[test]
    fn sixteen_bit_compares_read_as_one() {
        // cp r24, r22; cpc r25, r23; brlt .+2
        let lifted = lift(&[&[0x86, 0x17], &[0x97, 0x07], &[0x0c, 0xf0]]);
        let Effect::RiscvBranch {
            predicate,
            left,
            right,
            ..
        } = &lifted[2].effects[0]
        else {
            panic!("{:?}", lifted[2].effects)
        };
        assert_eq!(*predicate, MipsPredicate::Lt);
        assert_eq!(*left, extend(read_loc(pair(24)), 32, true));
        assert_eq!(**right, extend(read_loc(pair(22)), 32, true));
    }

    #[test]
    fn calls_returns_and_unmodelled_instructions() {
        // rcall .+4
        let lifted = lift(&[&[0x02, 0xd0]]);
        assert!(matches!(
            lifted[0].effects[..],
            [Effect::AbiCall {
                convention: CallConvention::AvrGcc,
                ..
            }]
        ));
        // rcall .+0 allocates two bytes of stack.
        let lifted = lift(&[&[0x00, 0xd0]]);
        assert_eq!(lifted[0].status, LiftStatus::Exact);
        assert_eq!(lifted[0].effects.len(), 3);
        // lpm r24, Z is named, not guessed.
        let lifted = lift(&[&[0x84, 0x91]]);
        assert_eq!(
            lifted[0].effects,
            [Effect::Opaque {
                reason: "AVR lpm is not modelled".into()
            }]
        );
    }
}
