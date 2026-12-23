//! Motorola 68000-family semantics for zword IR, from the "M68000 Family
//! Programmer's Reference Manual" (M68000PRM/AD, section 4 and table 3-18,
//! "Condition Code Computations").
//!
//! Registers: `m68k_d0`..`m68k_d7`, `m68k_a0`..`m68k_a6` and `m68k_sp` (A7,
//! whichever stack pointer is active), 32 bits each; a byte or word
//! operation writes the low slice of a data register and leaves the rest.
//! The condition codes are 1-bit roots: `m68k_x`, `m68k_n`, `m68k_z`,
//! `m68k_v`, `m68k_c`. The system byte of the status register (trace,
//! supervisor, interrupt mask) is not modelled.
//!
//! All effects of one instruction read the state before it, so `(An)+` and
//! `-(An)` operands are addresses relative to the register as it was, and
//! one write of the register carries every adjustment of the instruction.
//! A byte pushed or popped through A7 moves it by 2.
//!
//! Memory is big-endian: a word or long access is a byte swap of zword's
//! little-endian memory access (exact for every consumer).
//!
//! Exact: `move`, `movea`, `moveq`, `movem`, `lea`, `pea`, `clr`, `ext`,
//! `extb`, `swap`, `exg`, `add`/`sub`/`cmp` in all their forms (`adda`,
//! `addi`, `addq`, `addx`, `cmpm`, ...), `neg`, `negx`, `and`, `or`, `eor`,
//! `not`, `tst`, `tas`, shifts and rotates by an immediate count and on
//! memory, `mulu.w`/`muls.w`, bit tests and updates, `scc`, `dbcc`, `bcc`,
//! `bra`, `jmp`, `link`, `unlk`, `rts`, `rtr`, `nop`, the CCR forms of
//! `move`, `andi`, `ori` and `eori`.
//!
//! Partial: `divu.w`/`divs.w` by a nonzero constant (the quotient is
//! assumed to fit 16 bits; overflow, which leaves the register unchanged
//! and sets V, is outside the model). `jsr` and `bsr` are calls with no
//! calling convention: these platforms have no single one, so nothing is
//! assumed about arguments, results or preserved registers, and every
//! register and memory is unknown after a call.
//!
//! Not modelled, each a bounded effect naming the instruction (only the
//! registers the instruction can write, the condition codes and, for a
//! memory destination, memory become unknown): BCD arithmetic (`abcd`,
//! `sbcd`, `nbcd`, `pack`, `unpk`), `movep`, shifts and rotates by a
//! register count, division by a register or memory operand, the 68020
//! long multiply and divide, bit fields, `cas`/`cas2`, `chk`/`chk2`/`cmp2`,
//! `moves`, `movec`, and everything that reads or writes the system byte of
//! SR or the user stack pointer (`move` to and from SR, the SR forms of
//! `andi`/`ori`/`eori`, `move usp`, `stop`, `reset`). Memory-indirect
//! (68020) operands are not modelled either. `trap`, `trapv`, `trapcc`,
//! `rte`, `rtd`, `illegal`, `bkpt`, line-A and line-F are opaque.

use crate::analysis::{Block, InstructionRecord};
use crate::ir::{
    BinaryOp, CallConvention, ControlTarget, Effect, EffectiveAddress, EffectiveAddressParts,
    InstructionIr, LiftStatus, Location, MipsPredicate, RegisterSlice, SelectCondition, Value,
    opaque,
};
use crate::m68k::{Base, Cpu, Ea, Indirect, Insn, Op, Size};

pub(crate) const DATA: [&str; 8] = [
    "m68k_d0", "m68k_d1", "m68k_d2", "m68k_d3", "m68k_d4", "m68k_d5", "m68k_d6", "m68k_d7",
];
pub(crate) const ADDRESS: [&str; 8] = [
    "m68k_a0", "m68k_a1", "m68k_a2", "m68k_a3", "m68k_a4", "m68k_a5", "m68k_a6", "m68k_sp",
];
/// CCR bits by bit number: C, V, Z, N, X.
pub(crate) const CCR: [&str; 5] = ["m68k_c", "m68k_v", "m68k_z", "m68k_n", "m68k_x"];
const C: usize = 0;
const V: usize = 1;
const Z: usize = 2;
const N: usize = 3;
const X: usize = 4;

/// 1-bit roots, for `crate::ir::register_root_bits`.
pub(crate) fn is_bit_root(root: &str) -> bool {
    CCR.contains(&root)
}

fn is_root(root: &str) -> bool {
    root.starts_with("m68k_")
}

/// A `partial` instruction whose effects are exact on the defined domain
/// of its values (division without a zero divisor or overflow): every
/// effect is a write of one of this family's registers, so no other
/// register becomes unknown.
pub(crate) fn defined_domain_partial(instruction: &InstructionIr) -> bool {
    instruction.status == LiftStatus::Partial
        && !instruction.effects.is_empty()
        && instruction.effects.iter().all(|effect| {
            matches!(effect, Effect::Write { destination: Location::Register { slice }, .. }
                if is_root(&slice.root))
        })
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

/// `value` (of `from` bits) at 32 bits.
fn ext32(value: Value, from: u16, signed: bool) -> Value {
    match value {
        value if from == 32 => value,
        Value::Constant { value, .. } => {
            let shift = 64 - u32::from(from);
            let wide = if signed {
                ((value << shift) as i64 >> shift) as u64
            } else {
                value
            };
            constant(wide, 32)
        }
        value => Value::Extend {
            value: Box::new(value),
            bits: 32,
            signed,
        },
    }
}

/// A 1-bit value: 1 when `left predicate right` holds on `bits`-bit
/// operands (compared at 32 bits, extended by the predicate's signedness).
fn test(predicate: MipsPredicate, left: Value, right: Value, bits: u16) -> Value {
    let signed = matches!(
        predicate,
        MipsPredicate::Lt | MipsPredicate::Ge | MipsPredicate::Le | MipsPredicate::Gt
    );
    Value::Select {
        condition: SelectCondition::Compare {
            predicate,
            operands: Box::new([ext32(left, bits, signed), ext32(right, bits, signed)]),
        },
        when_true: Box::new(constant(1, 1)),
        when_false: Box::new(constant(0, 1)),
        bits: 1,
    }
}

/// The most significant bit of a `bits`-bit value.
fn msb(value: Value, bits: u16) -> Value {
    test(MipsPredicate::Lt, value, constant(0, bits), bits)
}

fn is_zero(value: Value, bits: u16) -> Value {
    test(MipsPredicate::Eq, value, constant(0, bits), bits)
}

/// Bit `index` of a `bits`-bit value.
fn bit_of(value: Value, index: u32, bits: u16) -> Value {
    test(
        MipsPredicate::Ne,
        binary(BinaryOp::And, value, constant(1 << index, bits), bits),
        constant(0, bits),
        bits,
    )
}

fn and1(a: Value, b: Value) -> Value {
    binary(BinaryOp::And, a, b, 1)
}

fn or1(a: Value, b: Value) -> Value {
    binary(BinaryOp::Or, a, b, 1)
}

fn xor1(a: Value, b: Value) -> Value {
    binary(BinaryOp::Xor, a, b, 1)
}

fn not1(a: Value) -> Value {
    xor1(a, constant(1, 1))
}

fn not(value: Value, bits: u16) -> Value {
    binary(BinaryOp::Xor, value, constant(u64::MAX, bits), bits)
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

fn register(root: &'static str, bits: u16) -> RegisterSlice {
    RegisterSlice {
        root: root.into(),
        low_bit: 0,
        bits: bits as u8,
    }
}

fn slice(root: &'static str, bits: u16) -> Location {
    Location::Register {
        slice: register(root, bits),
    }
}

fn flag(index: usize) -> Location {
    slice(CCR[index], 1)
}

fn flag_value(index: usize) -> Value {
    read_loc(flag(index))
}

fn set_flag(index: usize, value: Value) -> Effect {
    write_loc(flag(index), value)
}

/// The root of a register numbered D0-D7 (0-7), A0-A7 (8-15).
fn general(number: u8) -> &'static str {
    if number & 8 == 0 {
        DATA[usize::from(number & 7)]
    } else {
        ADDRESS[usize::from(number & 7)]
    }
}

/// A big-endian load.
fn load(address: EffectiveAddress, bits: u16) -> Value {
    let value = read_loc(Location::Memory { address, bits });
    if bits == 8 {
        value
    } else {
        Value::ByteSwap {
            value: Box::new(value),
            bits,
            lane_bits: bits,
        }
    }
}

/// A big-endian store.
fn store(address: EffectiveAddress, bits: u16, value: Value) -> Effect {
    let value = if bits == 8 {
        value
    } else {
        Value::ByteSwap {
            value: Box::new(value),
            bits,
            lane_bits: bits,
        }
    };
    write_loc(Location::Memory { address, bits }, value)
}

fn based(base: Option<&'static str>, displacement: i64) -> EffectiveAddress {
    let absolute = base.is_none().then_some(displacement as u64 & 0xffff_ffff);
    EffectiveAddress::from(EffectiveAddressParts {
        segment: None,
        linear_bits: None,
        base: base.map(|root| register(root, 32)),
        index: None,
        index_signed: false,
        scale: 1,
        displacement: if absolute.is_some() { 0 } else { displacement },
        address_bits: 32,
        absolute,
        align_down: 0,
    })
}

fn indexed(
    base: Option<&'static str>,
    displacement: i64,
    index: crate::m68k::Index,
) -> EffectiveAddress {
    EffectiveAddress::from(EffectiveAddressParts {
        segment: None,
        linear_bits: None,
        base: base.map(|root| register(root, 32)),
        index: Some(register(
            general(index.reg),
            if index.long { 32 } else { 16 },
        )),
        index_signed: !index.long,
        scale: u32::from(index.scale),
        displacement,
        address_bits: 32,
        absolute: None,
        align_down: 0,
    })
}

/// Where an operand lives.
#[derive(Clone)]
enum Place {
    Data(u8),
    Address(u8),
    Memory(EffectiveAddress),
    Immediate(u32),
}

/// What set the condition codes, when a later condition may read it as a
/// comparison of two values still held where they were.
#[derive(Clone)]
struct Compared {
    left: Value,
    right: Value,
    bits: u16,
    kind: ComparedKind,
    /// Register roots the operands read.
    reads: Vec<&'static str>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ComparedKind {
    /// The flags of `left - right` (`cmp`).
    Difference,
    /// N and Z of `left`, V and C clear (`tst`, `move`, logic).
    Value,
    /// N and Z of `left` only (the result of an addition or subtraction).
    ResultOnly,
}

/// The state of one instruction's lift.
struct Cx {
    cpu: Cpu,
    /// Adjustment of each address register by the `(An)+` and `-(An)`
    /// operands formed so far.
    delta: [i64; 8],
    /// The instruction writes the address register itself.
    written: [bool; 8],
    effects: Vec<Effect>,
    compared: Option<Compared>,
}

type Lifted = Option<LiftStatus>;

impl Cx {
    fn step(register: u8, size: Size) -> i64 {
        if register == 7 && size == Size::Byte {
            2
        } else {
            i64::from(size.bytes())
        }
    }

    /// The address a memory operand names; `None` for one that is not
    /// modelled (memory indirection) or not memory.
    fn address(&mut self, ea: &Ea, size: Size) -> Option<EffectiveAddress> {
        let delta = |cx: &Self, n: u8| cx.delta[usize::from(n)];
        let index_ok =
            |cx: &Self, index: &crate::m68k::Index| index.reg < 8 || delta(cx, index.reg & 7) == 0;
        Some(match *ea {
            Ea::Ind(n) => based(Some(ADDRESS[usize::from(n)]), delta(self, n)),
            Ea::PostInc(n) => {
                let address = based(Some(ADDRESS[usize::from(n)]), delta(self, n));
                self.delta[usize::from(n)] += Self::step(n, size);
                address
            }
            Ea::PreDec(n) => {
                self.delta[usize::from(n)] -= Self::step(n, size);
                based(Some(ADDRESS[usize::from(n)]), delta(self, n))
            }
            Ea::Disp(n, d) => based(Some(ADDRESS[usize::from(n)]), i64::from(d) + delta(self, n)),
            Ea::Index(n, d, index) if index_ok(self, &index) => indexed(
                Some(ADDRESS[usize::from(n)]),
                i64::from(d) + delta(self, n),
                index,
            ),
            Ea::AbsW(address) | Ea::AbsL(address) | Ea::PcDisp(address) => {
                based(None, i64::from(address))
            }
            Ea::PcIndex(address, index) if index_ok(self, &index) => {
                indexed(None, i64::from(address), index)
            }
            Ea::Full(full) if full.indirect == Indirect::None => {
                let (base, displacement) = match full.base {
                    Base::An(n) => (
                        Some(ADDRESS[usize::from(n)]),
                        i64::from(full.bd) + delta(self, n),
                    ),
                    Base::Pc(pc) => (None, i64::from(pc.wrapping_add(full.bd as u32))),
                    Base::None => (None, i64::from(full.bd as u32)),
                };
                match full.index {
                    Some(index) if index_ok(self, &index) => indexed(base, displacement, index),
                    Some(_) => return None,
                    None => based(base, displacement),
                }
            }
            _ => return None,
        })
    }

    fn place(&mut self, ea: &Ea, size: Size) -> Option<Place> {
        Some(match *ea {
            Ea::Dn(n) => Place::Data(n),
            Ea::An(n) => Place::Address(n),
            Ea::Imm(value) => Place::Immediate(value),
            _ => Place::Memory(self.address(ea, size)?),
        })
    }

    /// The value at a place, at the operation size.
    fn value(&self, place: &Place, size: Size) -> Value {
        let bits = size.bits();
        match place {
            Place::Data(n) => read_loc(slice(DATA[usize::from(*n)], bits)),
            Place::Address(n) => self.address_register(*n, bits),
            Place::Memory(address) => load(address.clone(), bits),
            Place::Immediate(value) => constant(u64::from(*value), bits),
        }
    }

    /// An address register as the operands formed so far leave it.
    fn address_register(&self, n: u8, bits: u16) -> Value {
        let value = read_loc(slice(ADDRESS[usize::from(n)], bits));
        match self.delta[usize::from(n)] {
            0 => value,
            delta => binary(BinaryOp::Add, value, constant(delta as u64, bits), bits),
        }
    }

    fn operand(&mut self, op: &Op, size: Size) -> Option<(Place, Value)> {
        let place = match op {
            Op::Ea(ea) => self.place(ea, size)?,
            Op::Imm(value) => Place::Immediate(*value),
            _ => return None,
        };
        let value = self.value(&place, size);
        Some((place, value))
    }

    /// Write a place at the operation size. An address register takes the
    /// value whole (callers extend it).
    fn put(&mut self, place: &Place, size: Size, value: Value) -> Option<()> {
        match place {
            Place::Data(n) => {
                self.effects
                    .push(write_loc(slice(DATA[usize::from(*n)], size.bits()), value));
            }
            Place::Address(n) => self.put_address(*n, value),
            Place::Memory(address) => {
                self.effects
                    .push(store(address.clone(), size.bits(), value));
            }
            Place::Immediate(_) => return None,
        }
        Some(())
    }

    fn put_address(&mut self, n: u8, value: Value) {
        self.written[usize::from(n)] = true;
        self.effects
            .push(write_loc(slice(ADDRESS[usize::from(n)], 32), value));
    }

    fn flags(&mut self, flags: impl IntoIterator<Item = (usize, Value)>) {
        self.effects.extend(
            flags
                .into_iter()
                .map(|(index, value)| set_flag(index, value)),
        );
    }

    /// N and Z of a result, V and C clear.
    fn logic_flags(&mut self, result: &Value, bits: u16) {
        self.flags([
            (N, msb(result.clone(), bits)),
            (Z, is_zero(result.clone(), bits)),
            (V, constant(0, 1)),
            (C, constant(0, 1)),
        ]);
    }

    /// The flags of `destination + source = result`.
    fn add_flags(&mut self, d: &Value, s: &Value, r: &Value, bits: u16, x: bool) {
        let carry = test(MipsPredicate::Ltu, r.clone(), d.clone(), bits);
        let overflow = msb(
            binary(
                BinaryOp::And,
                binary(BinaryOp::Xor, d.clone(), r.clone(), bits),
                binary(BinaryOp::Xor, s.clone(), r.clone(), bits),
                bits,
            ),
            bits,
        );
        self.flags([
            (N, msb(r.clone(), bits)),
            (Z, is_zero(r.clone(), bits)),
            (V, overflow),
            (C, carry.clone()),
        ]);
        if x {
            self.flags([(X, carry)]);
        }
    }

    /// The flags of `destination - source = result`.
    fn subtract_flags(&mut self, d: &Value, s: &Value, r: &Value, bits: u16, x: bool) {
        let borrow = test(MipsPredicate::Ltu, d.clone(), s.clone(), bits);
        let overflow = msb(
            binary(
                BinaryOp::And,
                binary(BinaryOp::Xor, d.clone(), s.clone(), bits),
                binary(BinaryOp::Xor, d.clone(), r.clone(), bits),
                bits,
            ),
            bits,
        );
        self.flags([
            (N, msb(r.clone(), bits)),
            (Z, is_zero(r.clone(), bits)),
            (V, overflow),
            (C, borrow.clone()),
        ]);
        if x {
            self.flags([(X, borrow)]);
        }
    }

    /// The flags of an operation with extend (`addx`, `subx`, `negx`): Z is
    /// cleared by a nonzero result and kept otherwise.
    fn extend_flags(&mut self, r: &Value, carry: Value, overflow: Value, bits: u16) {
        self.flags([
            (N, msb(r.clone(), bits)),
            (Z, and1(flag_value(Z), is_zero(r.clone(), bits))),
            (V, msb(overflow, bits)),
            (C, msb(carry.clone(), bits)),
            (X, msb(carry, bits)),
        ]);
    }

    /// A comparison a later condition may read: both operands must still
    /// be readable where they are (registers or constants).
    fn compare(&mut self, left: &Value, right: &Value, bits: u16, kind: ComparedKind) {
        let mut reads = Vec::new();
        for value in [left, right] {
            match value {
                Value::Constant { .. } => {}
                Value::Read { location } => match location.as_ref() {
                    Location::Register { slice } => {
                        let Some(root) = DATA
                            .iter()
                            .chain(&ADDRESS)
                            .find(|root| **root == slice.root.as_str())
                        else {
                            return;
                        };
                        reads.push(*root);
                    }
                    Location::Memory { .. } => return,
                },
                _ => return,
            }
        }
        self.compared = Some(Compared {
            left: left.clone(),
            right: right.clone(),
            bits,
            kind,
            reads,
        });
    }

    /// The result of this instruction, as the place holds it afterwards,
    /// set N and Z (and cleared V and C when `kind` says so).
    fn compare_result(&mut self, place: &Place, size: Size, kind: ComparedKind) {
        if let Place::Data(n) = place {
            let left = read_loc(slice(DATA[usize::from(*n)], size.bits()));
            self.compare(&left, &constant(0, size.bits()), size.bits(), kind);
        }
    }

    /// One write per address register the operands adjusted.
    fn finish(&mut self) {
        for n in 0..8 {
            let delta = self.delta[n];
            if delta != 0 && !self.written[n] {
                let root = ADDRESS[n];
                self.effects.push(write_loc(
                    slice(root, 32),
                    binary(
                        BinaryOp::Add,
                        read_loc(slice(root, 32)),
                        constant(delta as u64, 32),
                        32,
                    ),
                ));
            }
        }
    }
}

/// A condition as a comparison of what set the flags, when that is known.
fn compared_condition(compared: &Compared, cond: u8) -> Option<(MipsPredicate, Value, Value)> {
    use MipsPredicate::{Eq, Ge, Geu, Gt, Le, Lt, Ltu, Ne};
    let (l, r) = (compared.left.clone(), compared.right.clone());
    Some(match (compared.kind, cond) {
        (_, 6) => (Ne, l, r),
        (_, 7) => (Eq, l, r),
        (ComparedKind::Difference, 2) => (Ltu, r, l),
        (ComparedKind::Difference, 3) => (Geu, r, l),
        (ComparedKind::Difference, 4) => (Geu, l, r),
        (ComparedKind::Difference, 5) => (Ltu, l, r),
        (ComparedKind::Value, 2) => (Ne, l, r),
        (ComparedKind::Value, 3) => (Eq, l, r),
        (ComparedKind::Value | ComparedKind::ResultOnly, 10) => (Ge, l, r),
        (ComparedKind::Value | ComparedKind::ResultOnly, 11) => (Lt, l, r),
        (ComparedKind::Difference | ComparedKind::Value, 12) => (Ge, l, r),
        (ComparedKind::Difference | ComparedKind::Value, 13) => (Lt, l, r),
        (ComparedKind::Difference | ComparedKind::Value, 14) => (Gt, l, r),
        (ComparedKind::Difference | ComparedKind::Value, 15) => (Le, l, r),
        _ => return None,
    })
}

/// A condition on the condition codes as a 1-bit value (M68000PRM table
/// 3-19).
fn flag_condition(cond: u8) -> Value {
    let f = flag_value;
    let n_xor_v = || xor1(f(N), f(V));
    match cond & 15 {
        0 => constant(1, 1),
        1 => constant(0, 1),
        2 => and1(not1(f(C)), not1(f(Z))),
        3 => or1(f(C), f(Z)),
        4 => not1(f(C)),
        5 => f(C),
        6 => not1(f(Z)),
        7 => f(Z),
        8 => not1(f(V)),
        9 => f(V),
        10 => not1(f(N)),
        11 => f(N),
        12 => not1(n_xor_v()),
        13 => n_xor_v(),
        14 => and1(not1(f(Z)), not1(n_xor_v())),
        _ => or1(f(Z), n_xor_v()),
    }
}

struct Lifter {
    cpu: Cpu,
    /// The convention calls are read under, when the view names one.
    convention: Option<CallConvention>,
    compared: Option<Compared>,
}

/// Lift every record of a block in order.
pub(crate) fn lift_block(
    block: &Block,
    cpu: Cpu,
    convention: Option<CallConvention>,
) -> Vec<InstructionIr> {
    let mut lifter = Lifter {
        cpu,
        convention,
        compared: None,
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
            match crate::m68k::record_instruction(record.address, &record.bytes.as_str(), cpu)
                .filter(|_| record.flow != "invalid")
            {
                Some(instruction) => lifter.lift(record, &instruction),
                None => {
                    lifter.compared = None;
                    opaque(record, "invalid or unrecognized m68k instruction bytes")
                }
            }
        })
        .collect()
}

/// The registers an instruction this module does not model can write: its
/// register destinations, every address register an operand adjusts, and
/// whether it can write memory.
fn bounds(instruction: &Insn) -> (Vec<String>, bool) {
    let mut registers = Vec::new();
    let mut memory = false;
    let mut add = |root: &str| {
        if !registers.iter().any(|name| name == root) {
            registers.push(root.to_owned());
        }
    };
    let operands = instruction.operands();
    for (index, op) in operands.iter().enumerate() {
        // Every operand but a first of several may be written.
        let destination = index > 0 || operands.len() == 1;
        match op {
            Op::Ea(Ea::Dn(n)) if destination => add(DATA[usize::from(*n)]),
            Op::Ea(Ea::An(n)) if destination => add(ADDRESS[usize::from(*n)]),
            Op::Ea(Ea::PostInc(n) | Ea::PreDec(n)) => {
                add(ADDRESS[usize::from(*n)]);
                memory |= destination;
            }
            Op::Ea(Ea::Dn(_) | Ea::An(_) | Ea::Imm(_)) => {}
            Op::Ea(_) => memory |= destination,
            Op::Pair(a, b) => {
                add(DATA[usize::from(*a)]);
                add(DATA[usize::from(*b)]);
            }
            Op::IndirectPair(..) => memory = true,
            Op::RegList(mask) => {
                for n in (0..16).filter(|n| mask >> n & 1 == 1) {
                    add(general(n));
                }
            }
            _ => {}
        }
    }
    // `movep`, `cas` and `moves` write their first operand in one direction.
    if matches!(
        instruction.mnemonic,
        "movep" | "cas" | "cas2" | "moves" | "exg"
    ) {
        for op in operands {
            match op {
                Op::Ea(Ea::Dn(n)) => add(DATA[usize::from(*n)]),
                Op::Ea(Ea::An(n)) => add(ADDRESS[usize::from(*n)]),
                Op::Ea(Ea::Imm(_)) => {}
                Op::Ea(_) => memory = true,
                _ => {}
            }
        }
    }
    for root in CCR {
        add(root);
    }
    (registers, memory)
}

impl Lifter {
    fn lift(&mut self, record: &InstructionRecord, instruction: &Insn) -> InstructionIr {
        let mut cx = Cx {
            cpu: self.cpu,
            delta: [0; 8],
            written: [false; 8],
            effects: Vec::new(),
            compared: None,
        };
        let lifted = self.lift_one(&mut cx, instruction);
        let (status, effects) = match lifted {
            Some(status) => {
                cx.finish();
                if cx.effects.is_empty() {
                    cx.effects.push(Effect::Nop);
                }
                (status, cx.effects)
            }
            None => {
                cx.compared = None;
                unmodelled(instruction)
            }
        };
        self.update(&effects, cx.compared);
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
        for effect in effects {
            match effect {
                Effect::Write {
                    destination: Location::Register { slice },
                    ..
                } => {
                    if is_bit_root(&slice.root)
                        || self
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
    }

    /// The branch condition `cond` as a comparison of two 32-bit values.
    fn condition(&self, cond: u8) -> (MipsPredicate, Value, Value) {
        if let Some(compared) = &self.compared
            && let Some((predicate, left, right)) = compared_condition(compared, cond)
        {
            let signed = matches!(
                predicate,
                MipsPredicate::Lt | MipsPredicate::Ge | MipsPredicate::Le | MipsPredicate::Gt
            );
            return (
                predicate,
                ext32(left, compared.bits, signed),
                ext32(right, compared.bits, signed),
            );
        }
        (
            MipsPredicate::Ne,
            ext32(flag_condition(cond), 1, false),
            constant(0, 32),
        )
    }

    /// The condition `cond` as a 1-bit value.
    fn condition_bit(&self, cond: u8) -> Value {
        if let Some(compared) = &self.compared
            && let Some((predicate, left, right)) = compared_condition(compared, cond)
        {
            return test(predicate, left, right, compared.bits);
        }
        flag_condition(cond)
    }

    fn lift_one(&mut self, cx: &mut Cx, i: &Insn) -> Lifted {
        let ops = i.operands();
        let size = i.size.unwrap_or(Size::Word);
        let bits = size.bits();
        match i.mnemonic {
            "nop" => Some(LiftStatus::Exact),
            "move" => match (&ops[0], &ops[1]) {
                (Op::Ea(_), Op::Ea(_)) => {
                    let (_, value) = cx.operand(&ops[0], size)?;
                    let destination = cx.operand(&ops[1], size)?.0;
                    cx.logic_flags(&value, bits);
                    cx.put(&destination, size, value)?;
                    cx.compare_result(&destination, size, ComparedKind::Value);
                    Some(LiftStatus::Exact)
                }
                (Op::Ea(_), Op::Ccr) => {
                    let (_, value) = cx.operand(&ops[0], Size::Word)?;
                    for index in 0..5 {
                        cx.flags([(index, bit_of(value.clone(), index as u32, 16))]);
                    }
                    Some(LiftStatus::Exact)
                }
                _ => None,
            },
            "movea" => {
                let (_, value) = cx.operand(&ops[0], size)?;
                let Op::Ea(Ea::An(n)) = ops[1] else {
                    return None;
                };
                cx.put_address(n, ext32(value, bits, true));
                Some(LiftStatus::Exact)
            }
            "moveq" => {
                let Op::Imm(value) = ops[0] else { return None };
                let value = constant(u64::from(value), 32);
                let destination = cx.operand(&ops[1], Size::Long)?.0;
                cx.logic_flags(&value, 32);
                cx.put(&destination, Size::Long, value)?;
                cx.compare_result(&destination, Size::Long, ComparedKind::Value);
                Some(LiftStatus::Exact)
            }
            "lea" => {
                let Op::Ea(ea) = &ops[0] else { return None };
                let Op::Ea(Ea::An(n)) = ops[1] else {
                    return None;
                };
                let address = cx.address(ea, Size::Long)?;
                cx.put_address(n, Value::Address { address, bits: 32 });
                Some(LiftStatus::Exact)
            }
            "pea" => {
                let Op::Ea(ea) = &ops[0] else { return None };
                let address = cx.address(ea, Size::Long)?;
                let slot = cx.address(&Ea::PreDec(7), Size::Long)?;
                cx.effects
                    .push(store(slot, 32, Value::Address { address, bits: 32 }));
                Some(LiftStatus::Exact)
            }
            "clr" => {
                let destination = cx.operand(&ops[0], size)?.0;
                let zero = constant(0, bits);
                cx.logic_flags(&zero, bits);
                cx.put(&destination, size, zero)?;
                Some(LiftStatus::Exact)
            }
            "ext" | "extb" => {
                let Op::Ea(Ea::Dn(n)) = ops[0] else {
                    return None;
                };
                let from = if i.mnemonic == "extb" || size == Size::Word {
                    8
                } else {
                    16
                };
                let value = Value::Extend {
                    value: Box::new(read_loc(slice(DATA[usize::from(n)], from))),
                    bits,
                    signed: true,
                };
                cx.logic_flags(&value, bits);
                cx.put(&Place::Data(n), size, value)?;
                cx.compare_result(&Place::Data(n), size, ComparedKind::Value);
                Some(LiftStatus::Exact)
            }
            "swap" => {
                let Op::Ea(Ea::Dn(n)) = ops[0] else {
                    return None;
                };
                let old = read_loc(slice(DATA[usize::from(n)], 32));
                let value = binary(BinaryOp::RotateLeft, old, constant(16, 32), 32);
                cx.logic_flags(&value, 32);
                cx.put(&Place::Data(n), Size::Long, value)?;
                cx.compare_result(&Place::Data(n), Size::Long, ComparedKind::Value);
                Some(LiftStatus::Exact)
            }
            "exg" => {
                let (first, a) = cx.operand(&ops[0], Size::Long)?;
                let (second, b) = cx.operand(&ops[1], Size::Long)?;
                if ops[0] != ops[1] {
                    cx.put(&first, Size::Long, b)?;
                    cx.put(&second, Size::Long, a)?;
                }
                Some(LiftStatus::Exact)
            }
            "add" | "addi" | "addq" | "sub" | "subi" | "subq" | "cmp" | "cmpi" | "cmpm" => {
                let add = i.mnemonic.starts_with("add");
                let compare = i.mnemonic.starts_with("cmp");
                let (_, source) = cx.operand(&ops[0], size)?;
                let (destination, old) = cx.operand(&ops[1], size)?;
                if let Place::Address(n) = destination {
                    // addq/subq to An: the whole register, no flags.
                    let Value::Constant { value, .. } = source else {
                        return None;
                    };
                    let op = if add {
                        BinaryOp::Add
                    } else {
                        BinaryOp::Subtract
                    };
                    let old = cx.address_register(n, 32);
                    cx.put_address(n, binary(op, old, constant(value, 32), 32));
                    return Some(LiftStatus::Exact);
                }
                let op = if add {
                    BinaryOp::Add
                } else {
                    BinaryOp::Subtract
                };
                let result = binary(op, old.clone(), source.clone(), bits);
                if add {
                    cx.add_flags(&old, &source, &result, bits, true);
                } else {
                    cx.subtract_flags(&old, &source, &result, bits, !compare);
                }
                if compare {
                    cx.compare(&old, &source, bits, ComparedKind::Difference);
                } else {
                    cx.put(&destination, size, result)?;
                    cx.compare_result(&destination, size, ComparedKind::ResultOnly);
                }
                Some(LiftStatus::Exact)
            }
            "adda" | "suba" | "cmpa" => {
                let (_, source) = cx.operand(&ops[0], size)?;
                let Op::Ea(Ea::An(n)) = ops[1] else {
                    return None;
                };
                let source = ext32(source, bits, true);
                let old = cx.address_register(n, 32);
                match i.mnemonic {
                    "cmpa" => {
                        let result = binary(BinaryOp::Subtract, old.clone(), source.clone(), 32);
                        cx.subtract_flags(&old, &source, &result, 32, false);
                        cx.compare(&old, &source, 32, ComparedKind::Difference);
                    }
                    "adda" => cx.put_address(n, binary(BinaryOp::Add, old, source, 32)),
                    _ => cx.put_address(n, binary(BinaryOp::Subtract, old, source, 32)),
                }
                Some(LiftStatus::Exact)
            }
            "addx" | "subx" => {
                let (_, source) = cx.operand(&ops[0], size)?;
                let (destination, old) = cx.operand(&ops[1], size)?;
                let x = Value::Extend {
                    value: Box::new(flag_value(X)),
                    bits,
                    signed: false,
                };
                let (result, carry, overflow);
                if i.mnemonic == "addx" {
                    result = binary(
                        BinaryOp::Add,
                        binary(BinaryOp::Add, old.clone(), source.clone(), bits),
                        x,
                        bits,
                    );
                    // Carry: (S & D) | (!R & (S | D)).
                    carry = binary(
                        BinaryOp::Or,
                        binary(BinaryOp::And, source.clone(), old.clone(), bits),
                        binary(
                            BinaryOp::And,
                            not(result.clone(), bits),
                            binary(BinaryOp::Or, source.clone(), old.clone(), bits),
                            bits,
                        ),
                        bits,
                    );
                    overflow = binary(
                        BinaryOp::And,
                        binary(BinaryOp::Xor, source, result.clone(), bits),
                        binary(BinaryOp::Xor, old, result.clone(), bits),
                        bits,
                    );
                } else {
                    result = binary(
                        BinaryOp::Subtract,
                        binary(BinaryOp::Subtract, old.clone(), source.clone(), bits),
                        x,
                        bits,
                    );
                    // Borrow: (S & !D) | (R & (S | !D)).
                    let not_old = not(old.clone(), bits);
                    carry = binary(
                        BinaryOp::Or,
                        binary(BinaryOp::And, source.clone(), not_old.clone(), bits),
                        binary(
                            BinaryOp::And,
                            result.clone(),
                            binary(BinaryOp::Or, source.clone(), not_old, bits),
                            bits,
                        ),
                        bits,
                    );
                    overflow = binary(
                        BinaryOp::And,
                        binary(BinaryOp::Xor, old.clone(), source, bits),
                        binary(BinaryOp::Xor, old, result.clone(), bits),
                        bits,
                    );
                }
                cx.extend_flags(&result, carry, overflow, bits);
                cx.put(&destination, size, result)?;
                Some(LiftStatus::Exact)
            }
            "neg" | "negx" => {
                let (destination, old) = cx.operand(&ops[0], size)?;
                let zero = constant(0, bits);
                if i.mnemonic == "neg" {
                    let result = binary(BinaryOp::Subtract, zero.clone(), old.clone(), bits);
                    cx.subtract_flags(&zero, &old, &result, bits, true);
                    cx.put(&destination, size, result)?;
                } else {
                    let x = Value::Extend {
                        value: Box::new(flag_value(X)),
                        bits,
                        signed: false,
                    };
                    let result = binary(
                        BinaryOp::Subtract,
                        binary(BinaryOp::Subtract, zero, old.clone(), bits),
                        x,
                        bits,
                    );
                    let carry = binary(BinaryOp::Or, old.clone(), result.clone(), bits);
                    let overflow = binary(BinaryOp::And, old, result.clone(), bits);
                    cx.extend_flags(&result, carry, overflow, bits);
                    cx.put(&destination, size, result)?;
                }
                Some(LiftStatus::Exact)
            }
            "and" | "andi" | "or" | "ori" | "eor" | "eori" => {
                let op = match &i.mnemonic[..2] {
                    "an" => BinaryOp::And,
                    "or" => BinaryOp::Or,
                    _ => BinaryOp::Xor,
                };
                if ops[1] == Op::Ccr {
                    let Op::Ea(Ea::Imm(value)) = ops[0] else {
                        return None;
                    };
                    for index in 0..5 {
                        let bit = constant(u64::from(value >> index & 1), 1);
                        cx.flags([(index, binary(op, flag_value(index), bit, 1))]);
                    }
                    return Some(LiftStatus::Exact);
                }
                let (_, source) = cx.operand(&ops[0], size)?;
                let (destination, old) = cx.operand(&ops[1], size)?;
                let result = binary(op, old, source, bits);
                cx.logic_flags(&result, bits);
                cx.put(&destination, size, result)?;
                cx.compare_result(&destination, size, ComparedKind::Value);
                Some(LiftStatus::Exact)
            }
            "not" => {
                let (destination, old) = cx.operand(&ops[0], size)?;
                let result = not(old, bits);
                cx.logic_flags(&result, bits);
                cx.put(&destination, size, result)?;
                cx.compare_result(&destination, size, ComparedKind::Value);
                Some(LiftStatus::Exact)
            }
            "tst" => {
                let (_, value) = cx.operand(&ops[0], size)?;
                cx.logic_flags(&value, bits);
                cx.compare(&value, &constant(0, bits), bits, ComparedKind::Value);
                Some(LiftStatus::Exact)
            }
            "tas" => {
                let (destination, old) = cx.operand(&ops[0], Size::Byte)?;
                cx.logic_flags(&old, 8);
                let set = binary(BinaryOp::Or, old, constant(0x80, 8), 8);
                cx.put(&destination, Size::Byte, set)?;
                Some(LiftStatus::Exact)
            }
            "mulu" | "muls" if size == Size::Word => {
                let signed = i.mnemonic == "muls";
                let (_, source) = cx.operand(&ops[0], Size::Word)?;
                let Op::Ea(Ea::Dn(n)) = ops[1] else {
                    return None;
                };
                let old = read_loc(slice(DATA[usize::from(n)], 16));
                let result = binary(
                    BinaryOp::Multiply,
                    ext32(old, 16, signed),
                    ext32(source, 16, signed),
                    32,
                );
                cx.logic_flags(&result, 32);
                cx.put(&Place::Data(n), Size::Long, result)?;
                cx.compare_result(&Place::Data(n), Size::Long, ComparedKind::Value);
                Some(LiftStatus::Exact)
            }
            "divu" | "divs" if size == Size::Word => {
                let signed = i.mnemonic == "divs";
                let Op::Ea(Ea::Imm(divisor)) = ops[0] else {
                    return None;
                };
                let Op::Ea(Ea::Dn(n)) = ops[1] else {
                    return None;
                };
                if divisor & 0xffff == 0 {
                    return None;
                }
                let part = |remainder| Value::MipsDivide {
                    left: Box::new(read_loc(slice(DATA[usize::from(n)], 32))),
                    right: Box::new(ext32(constant(u64::from(divisor), 16), 16, signed)),
                    signed,
                    remainder,
                };
                let low = |value| binary(BinaryOp::And, value, constant(0xffff, 32), 32);
                let quotient = low(part(false));
                let result = binary(
                    BinaryOp::Or,
                    binary(BinaryOp::ShiftLeft, low(part(true)), constant(16, 32), 32),
                    quotient.clone(),
                    32,
                );
                cx.flags([
                    (N, bit_of(quotient.clone(), 15, 32)),
                    (Z, is_zero(quotient, 32)),
                    (V, constant(0, 1)),
                    (C, constant(0, 1)),
                ]);
                cx.put(&Place::Data(n), Size::Long, result)?;
                Some(LiftStatus::Partial)
            }
            "btst" | "bchg" | "bclr" | "bset" => {
                let Op::Ea(target) = &ops[1] else { return None };
                let size = if matches!(target, Ea::Dn(_)) {
                    Size::Long
                } else {
                    Size::Byte
                };
                let bits = size.bits();
                let modulus = u64::from(bits) - 1;
                let mask = match &ops[0] {
                    Op::Imm(number) => constant(1 << (u64::from(*number) & modulus), bits),
                    Op::Ea(Ea::Dn(n)) => {
                        let number = binary(
                            BinaryOp::And,
                            read_loc(slice(DATA[usize::from(*n)], bits)),
                            constant(modulus, bits),
                            bits,
                        );
                        binary(BinaryOp::ShiftLeft, constant(1, bits), number, bits)
                    }
                    _ => return None,
                };
                let (destination, old) = cx.operand(&ops[1], size)?;
                let selected = binary(BinaryOp::And, old.clone(), mask.clone(), bits);
                cx.flags([(Z, is_zero(selected, bits))]);
                let new = match i.mnemonic {
                    "btst" => return Some(LiftStatus::Exact),
                    "bchg" => binary(BinaryOp::Xor, old, mask, bits),
                    "bclr" => binary(BinaryOp::And, old, not(mask, bits), bits),
                    _ => binary(BinaryOp::Or, old, mask, bits),
                };
                cx.put(&destination, size, new)?;
                Some(LiftStatus::Exact)
            }
            "asl" | "asr" | "lsl" | "lsr" | "rol" | "ror" | "roxl" | "roxr" => {
                self.shift(cx, i, size)
            }
            "movem" => self.movem(cx, i, size),
            "link" => {
                let Op::Ea(Ea::An(n)) = ops[0] else {
                    return None;
                };
                let Op::Imm(displacement) = ops[1] else {
                    return None;
                };
                if n == 7 {
                    return None;
                }
                let sp = ADDRESS[7];
                cx.effects.push(store(
                    based(Some(sp), -4),
                    32,
                    read_loc(slice(ADDRESS[usize::from(n)], 32)),
                ));
                cx.put_address(
                    n,
                    binary(
                        BinaryOp::Add,
                        read_loc(slice(sp, 32)),
                        constant(-4_i64 as u64, 32),
                        32,
                    ),
                );
                let total = i64::from(displacement as i32) - 4;
                cx.put_address(
                    7,
                    binary(
                        BinaryOp::Add,
                        read_loc(slice(sp, 32)),
                        constant(total as u64, 32),
                        32,
                    ),
                );
                Some(LiftStatus::Exact)
            }
            "unlk" => {
                let Op::Ea(Ea::An(n)) = ops[0] else {
                    return None;
                };
                if n == 7 {
                    return None;
                }
                let frame = ADDRESS[usize::from(n)];
                cx.put_address(
                    7,
                    binary(
                        BinaryOp::Add,
                        read_loc(slice(frame, 32)),
                        constant(4, 32),
                        32,
                    ),
                );
                cx.put_address(n, load(based(Some(frame), 0), 32));
                Some(LiftStatus::Exact)
            }
            _ if i.target.is_some() && i.mnemonic.starts_with("db") => {
                let Op::Ea(Ea::Dn(n)) = ops[0] else {
                    return None;
                };
                let target = u64::from(i.target?);
                let counter = read_loc(slice(DATA[usize::from(n)], 16));
                let decremented = binary(BinaryOp::Subtract, counter.clone(), constant(1, 16), 16);
                let nonzero = test(MipsPredicate::Ne, counter.clone(), constant(0, 16), 16);
                let (value, taken) = match i.cond {
                    // dbt never counts or branches.
                    0 => (counter.clone(), constant(0, 1)),
                    1 => (decremented, nonzero),
                    cond => {
                        let holds = self.condition_bit(cond);
                        (
                            Value::Select {
                                condition: SelectCondition::Compare {
                                    predicate: MipsPredicate::Ne,
                                    operands: Box::new([
                                        ext32(holds.clone(), 1, false),
                                        constant(0, 32),
                                    ]),
                                },
                                when_true: Box::new(counter),
                                when_false: Box::new(decremented),
                                bits: 16,
                            },
                            and1(not1(holds), nonzero),
                        )
                    }
                };
                cx.put(&Place::Data(n), Size::Word, value)?;
                cx.effects.push(Effect::RiscvBranch {
                    target,
                    predicate: MipsPredicate::Ne,
                    left: ext32(taken, 1, false),
                    right: Box::new(constant(0, 32)),
                });
                Some(LiftStatus::Exact)
            }
            "bra" => {
                cx.effects.push(Effect::Branch {
                    target: ControlTarget::Direct {
                        address: u64::from(i.target?),
                    },
                    condition: None,
                });
                Some(LiftStatus::Exact)
            }
            "bsr" | "jsr" => {
                let target = match (i.target, &ops[0]) {
                    (Some(address), _) => ControlTarget::Direct {
                        address: u64::from(address),
                    },
                    (None, Op::Ea(ea)) => ControlTarget::Indirect {
                        value: Value::Address {
                            address: cx.address(ea, Size::Long)?,
                            bits: 32,
                        },
                    },
                    _ => return None,
                };
                // Under a convention the call is one effect: the callee
                // returns past the address the call pushed, so the stack
                // pointer is as it was. The pushed address itself (below
                // the stack pointer afterwards) is not written.
                match self.convention {
                    Some(convention) => {
                        cx.effects.clear();
                        cx.effects.push(Effect::AbiCall {
                            target,
                            convention,
                            link_address: None,
                            go_evidence: None,
                        });
                    }
                    None => cx.effects.push(Effect::Call { target }),
                }
                Some(LiftStatus::Partial)
            }
            "jmp" => {
                let target = match (i.target, &ops[0]) {
                    (Some(address), _) => ControlTarget::Direct {
                        address: u64::from(address),
                    },
                    (None, Op::Ea(ea)) => ControlTarget::Indirect {
                        value: Value::Address {
                            address: cx.address(ea, Size::Long)?,
                            bits: 32,
                        },
                    },
                    _ => return None,
                };
                cx.effects.push(Effect::Branch {
                    target,
                    condition: None,
                });
                Some(LiftStatus::Exact)
            }
            _ if i.target.is_some() && i.mnemonic.starts_with('b') => {
                let (predicate, left, right) = self.condition(i.cond);
                cx.effects.push(Effect::RiscvBranch {
                    target: u64::from(i.target?),
                    predicate,
                    left,
                    right: Box::new(right),
                });
                Some(LiftStatus::Exact)
            }
            "rts" | "rtr" => {
                let sp = ADDRESS[7];
                let (pc_offset, total) = if i.mnemonic == "rtr" { (2, 6) } else { (0, 4) };
                if i.mnemonic == "rtr" {
                    let ccr = load(based(Some(sp), 0), 16);
                    for index in 0..5 {
                        cx.flags([(index, bit_of(ccr.clone(), index as u32, 16))]);
                    }
                }
                cx.effects.push(Effect::RegisterReturn {
                    target: load(based(Some(sp), pc_offset), 32),
                });
                cx.put_address(
                    7,
                    binary(
                        BinaryOp::Add,
                        read_loc(slice(sp, 32)),
                        constant(total, 32),
                        32,
                    ),
                );
                Some(LiftStatus::Exact)
            }
            mnemonic
                if i.cond != 0
                    && mnemonic.starts_with('s')
                    && crate::m68k::decode::condition_name(i.cond) == &mnemonic[1..]
                    || matches!(mnemonic, "st" | "sf") =>
            {
                let destination = cx.operand(&ops[0], Size::Byte)?.0;
                let value = match i.cond {
                    0 => constant(0xff, 8),
                    1 => constant(0, 8),
                    cond => Value::Select {
                        condition: SelectCondition::Compare {
                            predicate: MipsPredicate::Ne,
                            operands: Box::new([
                                ext32(self.condition_bit(cond), 1, false),
                                constant(0, 32),
                            ]),
                        },
                        when_true: Box::new(constant(0xff, 8)),
                        when_false: Box::new(constant(0, 8)),
                        bits: 8,
                    },
                };
                cx.put(&destination, Size::Byte, value)?;
                Some(LiftStatus::Exact)
            }
            _ => None,
        }
    }

    /// Shifts and rotates by an immediate count, and of a memory word by
    /// one. A register count is not modelled.
    fn shift(&mut self, cx: &mut Cx, i: &Insn, size: Size) -> Lifted {
        let ops = i.operands();
        let bits = size.bits();
        let width = u32::from(bits);
        let (count, target) = match ops {
            [Op::Imm(count), target] => (*count, target),
            [Op::Ea(Ea::Dn(counter)), Op::Ea(Ea::Dn(n))] => {
                return self.shift_by_register(cx, i, size, *counter, *n);
            }
            [target] => (1, target),
            _ => return None,
        };
        if count == 0 || count > 8 {
            return None;
        }
        let (destination, old) = cx.operand(target, size)?;
        let amount = constant(u64::from(count), bits);
        let x = || Value::Extend {
            value: Box::new(flag_value(X)),
            bits,
            signed: false,
        };
        let left = i.mnemonic.ends_with('l');
        // The last bit shifted out.
        let out = if left {
            bit_of(old.clone(), width - count.min(width), bits)
        } else {
            bit_of(old.clone(), count - 1, bits)
        };
        let shifted = |op: BinaryOp, by: u32| {
            if by >= width {
                constant(0, bits)
            } else {
                binary(op, old.clone(), constant(u64::from(by), bits), bits)
            }
        };
        let (result, overflow, carry, extend) = match i.mnemonic {
            "lsl" => (
                shifted(BinaryOp::ShiftLeft, count),
                constant(0, 1),
                out,
                true,
            ),
            "asl" => {
                // V: the sign changed at some point, so the top count + 1
                // bits were not all alike.
                let overflow = if count >= width {
                    not1(is_zero(old.clone(), bits))
                } else {
                    let top = binary(
                        BinaryOp::ShiftArithmeticRight,
                        old.clone(),
                        constant(u64::from(width - 1 - count), bits),
                        bits,
                    );
                    and1(
                        not1(is_zero(top.clone(), bits)),
                        not1(test(MipsPredicate::Eq, top, constant(u64::MAX, bits), bits)),
                    )
                };
                (shifted(BinaryOp::ShiftLeft, count), overflow, out, true)
            }
            "lsr" => (
                shifted(BinaryOp::ShiftRight, count),
                constant(0, 1),
                out,
                true,
            ),
            "asr" => {
                let by = count.min(width - 1);
                (
                    binary(
                        BinaryOp::ShiftArithmeticRight,
                        old.clone(),
                        constant(u64::from(by), bits),
                        bits,
                    ),
                    constant(0, 1),
                    out,
                    true,
                )
            }
            "rol" | "ror" => {
                let op = if left {
                    BinaryOp::RotateLeft
                } else {
                    BinaryOp::RotateRight
                };
                // A byte rotated by 8 is unchanged.
                let result = match count % width {
                    0 => old.clone(),
                    _ => binary(op, old.clone(), amount, bits),
                };
                let carry = if left {
                    bit_of(result.clone(), 0, bits)
                } else {
                    msb(result.clone(), bits)
                };
                (result, constant(0, 1), carry, false)
            }
            // Rotates through X: bits + 1 positions.
            _ => {
                let (toward, away) = if left {
                    (BinaryOp::ShiftLeft, BinaryOp::ShiftRight)
                } else {
                    (BinaryOp::ShiftRight, BinaryOp::ShiftLeft)
                };
                let x_position = if left { count - 1 } else { width - count };
                let mut result = binary(
                    BinaryOp::Or,
                    shifted(toward, count),
                    binary(
                        BinaryOp::ShiftLeft,
                        x(),
                        constant(u64::from(x_position), bits),
                        bits,
                    ),
                    bits,
                );
                if count > 1 {
                    result = binary(BinaryOp::Or, result, shifted(away, width + 1 - count), bits);
                }
                (result, constant(0, 1), out, true)
            }
        };
        cx.flags([
            (N, msb(result.clone(), bits)),
            (Z, is_zero(result.clone(), bits)),
            (V, overflow),
            (C, carry.clone()),
        ]);
        if extend {
            cx.flags([(X, carry)]);
        }
        cx.put(&destination, size, result)?;
        Some(LiftStatus::Exact)
    }

    /// Shifts and rotates of a data register by the count in another (its
    /// low six bits). A count of zero clears C and leaves X; a shift by the
    /// width or more leaves zero (or the sign, for `asr`). Rotates through
    /// X by a register count are not modelled.
    fn shift_by_register(
        &mut self,
        cx: &mut Cx,
        i: &Insn,
        size: Size,
        counter: u8,
        n: u8,
    ) -> Lifted {
        if matches!(i.mnemonic, "roxl" | "roxr") {
            return None;
        }
        let bits = size.bits();
        let width = u64::from(bits);
        let old = read_loc(slice(DATA[usize::from(n)], bits));
        let count = binary(
            BinaryOp::And,
            read_loc(slice(DATA[usize::from(counter)], bits)),
            constant(63, bits),
            bits,
        );
        // `otherwise` unless the count is zero.
        let unless_zero = |when_zero: Value, otherwise: Value| Value::Select {
            condition: SelectCondition::Compare {
                predicate: MipsPredicate::Eq,
                operands: Box::new([ext32(count.clone(), bits, false), constant(0, 32)]),
            },
            when_true: Box::new(when_zero),
            when_false: Box::new(otherwise),
            bits: 1,
        };
        let by = |op: BinaryOp, amount: Value| binary(op, old.clone(), amount, bits);
        let less_one = binary(BinaryOp::Subtract, count.clone(), constant(1, bits), bits);
        let (result, carry, overflow, extend) = match i.mnemonic {
            "lsl" | "asl" => {
                // The last bit out: the top bit after count - 1 positions.
                let carry = msb(by(BinaryOp::ShiftLeft, less_one), bits);
                let overflow = if i.mnemonic == "asl" {
                    let top = by(
                        BinaryOp::ShiftArithmeticRight,
                        binary(
                            BinaryOp::Subtract,
                            constant(width - 1, bits),
                            count.clone(),
                            bits,
                        ),
                    );
                    let mixed = and1(
                        not1(is_zero(top.clone(), bits)),
                        not1(test(MipsPredicate::Eq, top, constant(u64::MAX, bits), bits)),
                    );
                    Value::Select {
                        condition: SelectCondition::Compare {
                            predicate: MipsPredicate::Ltu,
                            operands: Box::new([
                                ext32(count.clone(), bits, false),
                                constant(width, 32),
                            ]),
                        },
                        when_true: Box::new(mixed),
                        when_false: Box::new(not1(is_zero(old.clone(), bits))),
                        bits: 1,
                    }
                } else {
                    constant(0, 1)
                };
                (
                    by(BinaryOp::ShiftLeft, count.clone()),
                    carry,
                    overflow,
                    true,
                )
            }
            "lsr" => (
                by(BinaryOp::ShiftRight, count.clone()),
                bit_of(by(BinaryOp::ShiftRight, less_one), 0, bits),
                constant(0, 1),
                true,
            ),
            "asr" => (
                by(BinaryOp::ShiftArithmeticRight, count.clone()),
                bit_of(by(BinaryOp::ShiftArithmeticRight, less_one), 0, bits),
                constant(0, 1),
                true,
            ),
            _ => {
                let left = i.mnemonic == "rol";
                let op = if left {
                    BinaryOp::RotateLeft
                } else {
                    BinaryOp::RotateRight
                };
                let amount = binary(
                    BinaryOp::And,
                    count.clone(),
                    constant(width - 1, bits),
                    bits,
                );
                let result = by(op, amount);
                let carry = if left {
                    bit_of(result.clone(), 0, bits)
                } else {
                    msb(result.clone(), bits)
                };
                (result, carry, constant(0, 1), false)
            }
        };
        cx.flags([
            (N, msb(result.clone(), bits)),
            (Z, is_zero(result.clone(), bits)),
            (V, overflow),
            (C, unless_zero(constant(0, 1), carry.clone())),
        ]);
        if extend {
            cx.flags([(X, unless_zero(flag_value(X), carry))]);
        }
        cx.put(&Place::Data(n), size, result)?;
        Some(LiftStatus::Exact)
    }

    fn movem(&mut self, cx: &mut Cx, i: &Insn, size: Size) -> Lifted {
        let ops = i.operands();
        let bits = size.bits();
        let step = i64::from(size.bytes());
        match (&ops[0], &ops[1]) {
            (Op::RegList(mask), Op::Ea(ea)) => {
                let registers: Vec<u8> = (0..16).filter(|n| mask >> n & 1 == 1).collect();
                let count = registers.len() as i64;
                let (base, adjusted) = match ea {
                    Ea::PreDec(n) => {
                        cx.delta[usize::from(*n)] -= count * step;
                        (cx.address(&Ea::Ind(*n), size)?, Some(*n))
                    }
                    _ => (cx.address(ea, size)?, None),
                };
                // One instruction has one memory effect: the registers go
                // out as consecutive 32-bit words (two 16-bit registers to
                // a word), each in big-endian order.
                if registers.len() > 1 && size == Size::Word && registers.len() % 2 == 1 {
                    return None;
                }
                let mut values = Vec::with_capacity(registers.len());
                for (position, number) in registers.iter().enumerate() {
                    let mut address = base.clone().into_parts();
                    let offset = position as i64 * step;
                    match &mut address.absolute {
                        Some(absolute) => *absolute = absolute.wrapping_add(offset as u64),
                        None => address.displacement += offset,
                    }
                    let mut value = read_loc(slice(general(*number), bits));
                    // The 68020 stores the predecremented register itself
                    // already decremented by the operand size; the 68000
                    // and 68010 store its initial value.
                    if adjusted.is_some_and(|n| *number == 8 + n) && cx.cpu == Cpu::M68020 {
                        value =
                            binary(BinaryOp::Subtract, value, constant(step as u64, bits), bits);
                    }
                    if registers.len() == 1 {
                        cx.effects.push(store(address.into(), bits, value));
                    } else {
                        values.push(Value::ByteSwap {
                            value: Box::new(value),
                            bits,
                            lane_bits: bits,
                        });
                    }
                }
                if registers.len() > 1 {
                    let words = if size == Size::Long {
                        values
                    } else {
                        // The first of two words is at the lower address:
                        // the low half of the little-endian 32-bit word.
                        values
                            .chunks(2)
                            .map(|pair| {
                                binary(
                                    BinaryOp::Or,
                                    ext32(pair[0].clone(), 16, false),
                                    binary(
                                        BinaryOp::ShiftLeft,
                                        ext32(pair[1].clone(), 16, false),
                                        constant(16, 32),
                                        32,
                                    ),
                                    32,
                                )
                            })
                            .collect()
                    };
                    cx.effects.push(Effect::StoreWords32 {
                        address: base,
                        values: words,
                    });
                }
                Some(LiftStatus::Exact)
            }
            (Op::Ea(ea), Op::RegList(mask)) => {
                let registers: Vec<u8> = (0..16).filter(|n| mask >> n & 1 == 1).collect();
                let count = registers.len() as i64;
                let (base, adjusted) = match ea {
                    Ea::PostInc(n) => {
                        let base = cx.address(&Ea::Ind(*n), size)?;
                        cx.delta[usize::from(*n)] += count * step;
                        (base, Some(*n))
                    }
                    _ => (cx.address(ea, size)?, None),
                };
                for (position, number) in registers.iter().enumerate() {
                    // The postincremented register keeps the incremented
                    // address when it is in the list.
                    if adjusted.is_some_and(|n| *number == 8 + n) {
                        continue;
                    }
                    let mut address = base.clone().into_parts();
                    let offset = position as i64 * step;
                    match &mut address.absolute {
                        Some(absolute) => *absolute = absolute.wrapping_add(offset as u64),
                        None => address.displacement += offset,
                    }
                    // A word is sign-extended into the whole register.
                    let value = ext32(load(address.into(), bits), bits, true);
                    if *number < 8 {
                        cx.put(&Place::Data(*number), Size::Long, value)?;
                    } else {
                        cx.put_address(*number & 7, value);
                    }
                }
                Some(LiftStatus::Exact)
            }
            _ => None,
        }
    }
}

/// An instruction this module does not model: what it can write is
/// unknown afterwards, and nothing else.
fn unmodelled(instruction: &Insn) -> (LiftStatus, Vec<Effect>) {
    let name = instruction.mnemonic;
    // Exceptions and returns through a frame the IR does not model.
    if matches!(
        name,
        "trap"
            | "trapv"
            | "rte"
            | "rtd"
            | "rtm"
            | "callm"
            | "illegal"
            | "bkpt"
            | "linea"
            | "linef"
            | "stop"
            | "reset"
    ) || name.starts_with("trap")
    {
        let reason = match name {
            "linea" | "linef" => format!("m68k {name} opcode: unimplemented-instruction exception"),
            "rte" | "rtd" | "rtm" | "callm" => format!("m68k {name} is not modelled"),
            _ => format!("m68k {name}: exception or privileged operation is not modelled"),
        };
        return (LiftStatus::Opaque, vec![Effect::Opaque { reason }]);
    }
    let (registers, memory) = bounds(instruction);
    (
        LiftStatus::Opaque,
        vec![Effect::BoundedOpaque {
            reason: format!("m68k {name} is not modelled"),
            registers,
            segment_bases: Vec::new(),
            flags: false,
            direction_flag: false,
            memory,
        }],
    )
}

#[cfg(test)]
#[path = "m68k_ir_tests.rs"]
mod tests;
