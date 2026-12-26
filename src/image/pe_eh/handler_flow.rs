//! Bounded symbolic execution of small x64 language-handler routines.
//!
//! The CRT's stack-cookie handlers are compiled C, so their bytes differ
//! between toolsets while their effect does not. This module decodes one
//! routine, follows every path through it, and reports what each path does
//! with the four handler arguments, the stack and the routines it transfers
//! to. Anything outside a small set of register, stack and compare
//! instructions ends the exploration with a reason.
//!
//! A value is tracked as an expression over the entry state. A result this
//! module does not model becomes a fresh opaque value, which equals nothing
//! else, so an unmodeled computation can only fail a later check.

use std::{
    collections::{BTreeMap, btree_map::Entry},
    ops::Range,
    rc::Rc,
};

use iced_x86::{
    Code, ConditionCode, Decoder, DecoderOptions, FlowControl, Instruction, InstructionInfoFactory,
    Mnemonic, OpAccess, OpKind, Register,
};

const MAX_BODY_BYTES: u64 = 512;
const MAX_LEAF_BYTES: u64 = 192;
const MAX_PATH_INSTRUCTIONS: usize = 128;
const MAX_TOTAL_INSTRUCTIONS: usize = 2048;
const MAX_PATHS: usize = 64;
/// Nodes of one tracked expression. A routine that builds a larger one is
/// refused, so comparing two tracked values costs at most this much however
/// their subtrees are shared.
const MAX_VALUE_NODES: u32 = 64;
/// How far below its entry stack pointer a routine may address its frame.
const MAX_FRAME: i64 = 0x1_0000;
/// The home space a caller keeps above the return address of its callee.
const HOME_SPACE: i64 = 0x20;
const RSP: usize = 4;
/// RBX, RBP, RSI, RDI and R12 to R15: a callee returns them unchanged.
const NONVOLATILE: [usize; 8] = [3, 5, 6, 7, 12, 13, 14, 15];
/// What joined paths disagree on. Two of these are two different values.
const UNKNOWN: Value = Value::Opaque(0);

/// An expression over the routine's entry state.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Value {
    /// Entry RCX, RDX, R8 or R9.
    Arg(u8),
    /// The entry value of another general register.
    Entry(u8),
    /// The entry stack pointer plus a displacement.
    Frame(i64),
    Const(u64),
    /// An address in the image, as an RVA: the target of a RIP-relative
    /// operand. An immediate is a `Const` and is never an image address.
    Image(u64),
    Off(Rc<Value>, i64),
    Sum(Rc<Value>, Rc<Value>),
    Shl(Rc<Value>, u8),
    /// A read of memory outside the routine's frame. `epoch` counts the
    /// calls made before the read, since a callee may have written there.
    Load {
        address: Rc<Value>,
        bits: u8,
        signed: bool,
        epoch: u32,
    },
    /// RAX after the transfer with this ordinal on the path.
    Returned(u32),
    Opaque(u32),
}

impl Value {
    pub(super) fn offset(self, by: i64) -> Self {
        if by == 0 {
            return self;
        }
        match self {
            Self::Const(value) => Self::Const(value.wrapping_add_signed(by)),
            Self::Image(rva) => Self::Image(rva.wrapping_add_signed(by)),
            Self::Frame(at) => Self::Frame(at.wrapping_add(by)),
            Self::Off(base, at) => match at.wrapping_add(by) {
                0 => Rc::unwrap_or_clone(base),
                sum => Self::Off(base, sum),
            },
            other => Self::Off(Rc::new(other), by),
        }
    }

    pub(super) fn plus(self, other: Self) -> Self {
        match (self, other) {
            (Self::Const(value), other) | (other, Self::Const(value)) => other.offset(value as i64),
            (Self::Off(base, at), other) | (other, Self::Off(base, at)) => {
                Rc::unwrap_or_clone(base).plus(other).offset(at)
            }
            (left, right) => {
                let (low, high) = if left <= right {
                    (left, right)
                } else {
                    (right, left)
                };
                Self::Sum(Rc::new(low), Rc::new(high))
            }
        }
    }

    pub(super) fn shifted(self, by: u8) -> Self {
        match (self, by) {
            (value, 0) => value,
            (Self::Const(value), by) => Self::Const(value.wrapping_shl(u32::from(by))),
            (value, by) => Self::Shl(Rc::new(value), by),
        }
    }

    pub(super) fn load(address: Self, bits: u8, signed: bool, epoch: u32) -> Self {
        Self::Load {
            address: Rc::new(address),
            bits,
            signed,
            epoch,
        }
    }

    /// The expression both are, with [`UNKNOWN`] in place of each part they
    /// disagree on.
    fn common(&self, other: &Self) -> Self {
        let both = |a: &Rc<Self>, b: &Rc<Self>| Rc::new(a.common(b));
        match (self, other) {
            (a, b) if a == b => a.clone(),
            (Self::Off(a, by), Self::Off(b, other)) if by == other => Self::Off(both(a, b), *by),
            (Self::Shl(a, by), Self::Shl(b, other)) if by == other => Self::Shl(both(a, b), *by),
            (Self::Sum(a, c), Self::Sum(b, d)) => Self::Sum(both(a, b), both(c, d)),
            (
                Self::Load {
                    address: a,
                    bits,
                    signed,
                    epoch,
                },
                Self::Load {
                    address: b,
                    bits: other_bits,
                    signed: other_signed,
                    epoch: other_epoch,
                },
            ) if (bits, signed, epoch) == (other_bits, other_signed, other_epoch) => Self::Load {
                address: both(a, b),
                bits: *bits,
                signed: *signed,
                epoch: *epoch,
            },
            _ => UNKNOWN,
        }
    }

    /// Whether the expression has more than `budget` nodes. The count stops
    /// at the budget, so shared subtrees cannot make it expensive.
    fn exceeds(&self, budget: &mut u32) -> bool {
        if *budget == 0 {
            return true;
        }
        *budget -= 1;
        match self {
            Self::Off(base, _) | Self::Shl(base, _) => base.exceeds(budget),
            Self::Sum(left, right) => left.exceeds(budget) || right.exceeds(budget),
            Self::Load { address, .. } => address.exceeds(budget),
            _ => false,
        }
    }

    /// Whether the expression is built from the routine's stack pointer.
    pub(super) fn mentions_frame(&self) -> bool {
        match self {
            Self::Frame(_) => true,
            Self::Off(base, _) | Self::Shl(base, _) => base.mentions_frame(),
            Self::Sum(left, right) => left.mentions_frame() || right.mentions_frame(),
            _ => false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Target {
    /// A direct call or jump to this RVA.
    Direct(u64),
    /// A call or jump through the eight-byte slot at this RVA.
    Slot(u64),
}

/// One call or tail jump on a path, with the argument registers it saw.
#[derive(Debug, Clone)]
pub(super) struct Transfer {
    pub target: Target,
    pub tail: bool,
    pub arguments: [Value; 4],
    /// The stack pointer at the transfer, as an entry displacement.
    pub stack: i64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Exit {
    /// A near return with the entry stack pointer restored, and RAX.
    Return(Value),
    /// A jump out of the routine with the entry stack pointer restored.
    /// The last transfer of the path is the jump.
    Tail,
    /// `int 0x29`: the kernel terminates the process.
    FastFail,
    /// `int3`: a breakpoint exception. Compilers put it after a call that
    /// does not return. It is not an end of the process and not a return.
    Trap,
}

#[derive(Debug, Clone)]
pub(super) struct Path {
    pub transfers: Vec<Transfer>,
    pub exit: Exit,
    /// Whether the nonvolatile registers hold their entry values at the
    /// exit. Calls on the path are assumed to return them unchanged, which
    /// the caller of [`explore`] has to establish for each callee.
    pub preserved: bool,
}

#[derive(Debug)]
pub(super) struct Exploration {
    pub extent: Range<u64>,
    pub file_offset: u64,
    pub first: Instruction,
    pub paths: Vec<Path>,
}

#[derive(Clone)]
struct State {
    registers: [Value; 16],
    /// Eight-byte frame slots the routine wrote, by entry-RSP displacement.
    slots: BTreeMap<i64, Value>,
    transfers: Vec<Transfer>,
    epoch: u32,
    steps: usize,
}

impl State {
    /// Let another path that reaches the same instruction join this one.
    /// What the two disagree on is unknown from here on. Returns whether
    /// that changed this state.
    fn join(&mut self, other: &Self) -> Result<bool, &'static str> {
        let same_transfers = self.transfers.len() == other.transfers.len()
            && self
                .transfers
                .iter()
                .zip(&other.transfers)
                .all(|(a, b)| (a.target, a.tail, a.stack) == (b.target, b.tail, b.stack));
        if !same_transfers || self.registers[RSP] != other.registers[RSP] {
            return Err("paths with different transfers or stacks join");
        }
        let mut changed = false;
        let arguments = self.transfers.iter_mut().flat_map(|t| &mut t.arguments);
        let other_arguments = other.transfers.iter().flat_map(|t| &t.arguments);
        for (value, other) in self
            .registers
            .iter_mut()
            .chain(arguments)
            .zip(other.registers.iter().chain(other_arguments))
        {
            let common = value.common(other);
            changed |= common != *value;
            *value = common;
        }
        let slots = self.slots.len();
        self.slots
            .retain(|at, value| other.slots.get(at) == Some(value));
        Ok(changed || self.slots.len() != slots)
    }
}

fn full(register: Register) -> Option<usize> {
    let full = register.full_register();
    (Register::RAX..=Register::R15)
        .contains(&full)
        .then(|| full.number())
}

struct Machine<'a> {
    bytes: &'a [u8],
    extent: Range<u64>,
    fresh: u32,
    total: usize,
    info: InstructionInfoFactory,
    /// Whether a store to this image range (RVA, size) is accepted. `None`
    /// accepts no store outside the frame.
    image_stores: Option<&'a dyn Fn(u64, u64) -> bool>,
    /// Whether paths join and a switch is followed ([`explore_joined`]).
    joins: bool,
}

impl Machine<'_> {
    fn opaque(&mut self) -> Value {
        self.fresh += 1;
        Value::Opaque(self.fresh)
    }

    fn decode(&self, rva: u64) -> Result<Instruction, &'static str> {
        let at = rva
            .checked_sub(self.extent.start)
            .filter(|_| rva < self.extent.end)
            .ok_or("control leaves the routine without a transfer")? as usize;
        let mut decoder = Decoder::with_ip(64, &self.bytes[at..], rva, DecoderOptions::NONE);
        let instruction = decoder.decode();
        if instruction.is_invalid() || instruction.next_ip() > self.extent.end {
            return Err("an instruction is invalid or crosses the routine's end");
        }
        Ok(instruction)
    }

    /// Whether the instruction carries an operand-size prefix. On a branch,
    /// call or return it changes the width of the instruction pointer on
    /// some processors and not on others.
    fn operand_size_prefix(&self, instruction: &Instruction) -> bool {
        let at = (instruction.ip() - self.extent.start) as usize;
        self.bytes[at..at + instruction.len()]
            .iter()
            .take_while(|byte| {
                matches!(
                    **byte,
                    0x66 | 0x67 | 0xf0 | 0xf2 | 0xf3 | 0x26 | 0x2e | 0x36 | 0x3e | 0x64 | 0x65
                )
            })
            .any(|byte| *byte == 0x66)
    }

    fn read_register(&mut self, state: &State, register: Register) -> Value {
        let Some(index) = full(register) else {
            return self.opaque();
        };
        let value = &state.registers[index];
        match (register.size(), value) {
            (8, value) => value.clone(),
            (4, Value::Const(value)) => Value::Const(value & 0xffff_ffff),
            (
                4,
                Value::Load {
                    bits: 8 | 16 | 32,
                    signed: false,
                    ..
                },
            ) => value.clone(),
            _ => self.opaque(),
        }
    }

    fn write_register(
        &mut self,
        state: &mut State,
        register: Register,
        value: Value,
    ) -> Result<(), &'static str> {
        // A segment, control or debug register is not modeled, so a write to
        // one is refused, not dropped.
        let index =
            full(register).ok_or("the routine writes a register outside the general set")?;
        state.registers[index] = match (register.size(), value) {
            (8, value) => value,
            (4, Value::Const(value)) => Value::Const(value & 0xffff_ffff),
            (
                4,
                value @ Value::Load {
                    bits: 8 | 16 | 32,
                    signed: false,
                    ..
                },
            ) => value,
            _ => self.opaque(),
        };
        Ok(())
    }

    /// The address of the instruction's memory operand. A segment override
    /// makes it opaque.
    fn address(&mut self, state: &State, instruction: &Instruction) -> Value {
        if instruction.segment_prefix() != Register::None {
            return self.opaque();
        }
        if instruction.memory_base() == Register::RIP {
            return Value::Image(instruction.memory_displacement64());
        }
        let mut value = match instruction.memory_base() {
            Register::None => Value::Const(0),
            base if base.size() == 8 => self.read_register(state, base),
            _ => return self.opaque(),
        };
        match instruction.memory_index() {
            Register::None => {}
            index if index.size() == 8 => {
                let scale = instruction.memory_index_scale().trailing_zeros() as u8;
                value = value.plus(self.read_register(state, index).shifted(scale));
            }
            _ => return self.opaque(),
        }
        value.offset(instruction.memory_displacement64() as i64)
    }

    fn load(&mut self, state: &State, address: Value, bytes: usize, signed: bool) -> Value {
        match address {
            Value::Frame(at) => match state.slots.get(&at) {
                Some(value) if bytes == 8 => value.clone(),
                _ => self.opaque(),
            },
            Value::Opaque(_) => self.opaque(),
            address => Value::load(address, (bytes * 8) as u8, signed, state.epoch),
        }
    }

    /// A store is accepted only into the routine's own frame: below the entry
    /// stack pointer, or the caller-provided home space above the return
    /// address. With `image_stores`, also into the image ranges it accepts.
    fn store(
        &mut self,
        state: &mut State,
        address: &Value,
        bytes: usize,
        value: Value,
    ) -> Result<(), &'static str> {
        const OUTSIDE: &str = "the routine writes memory outside its own frame";
        let at = match *address {
            Value::Frame(at) => at,
            Value::Image(rva)
                if self
                    .image_stores
                    .is_some_and(|accepts| accepts(rva, bytes as u64)) =>
            {
                // A later load of the same address is another value.
                state.epoch += 1;
                return Ok(());
            }
            _ => return Err(OUTSIDE),
        };
        // The displacement is bounded before any arithmetic on it.
        if !(-MAX_FRAME..=8 + HOME_SPACE).contains(&at) || bytes > 64 {
            return Err(OUTSIDE);
        }
        let end = at + bytes as i64;
        if !(end <= 0 || (at >= 8 && end <= 8 + HOME_SPACE)) {
            return Err(OUTSIDE);
        }
        let stale: Vec<i64> = state
            .slots
            .range(at - 7..end)
            .map(|(slot, _)| *slot)
            .collect();
        for slot in stale {
            state.slots.remove(&slot);
        }
        state
            .slots
            .insert(at, if bytes == 8 { value } else { self.opaque() });
        Ok(())
    }

    fn operand(&mut self, state: &State, instruction: &Instruction, index: u32) -> Value {
        match instruction.op_kind(index) {
            OpKind::Register => self.read_register(state, instruction.op_register(index)),
            OpKind::Memory => {
                let address = self.address(state, instruction);
                self.load(state, address, instruction.memory_size().size(), false)
            }
            OpKind::Immediate8
            | OpKind::Immediate16
            | OpKind::Immediate32
            | OpKind::Immediate64
            | OpKind::Immediate8to16
            | OpKind::Immediate8to32
            | OpKind::Immediate8to64
            | OpKind::Immediate32to64 => {
                let value = instruction.immediate(index);
                Value::Const(match instruction.op0_kind() {
                    OpKind::Register if instruction.op0_register().size() == 4 => {
                        value & 0xffff_ffff
                    }
                    _ => value,
                })
            }
            _ => self.opaque(),
        }
    }

    fn assign(
        &mut self,
        state: &mut State,
        instruction: &Instruction,
        value: Value,
    ) -> Result<(), &'static str> {
        match instruction.op0_kind() {
            OpKind::Register => {
                let register = instruction.op0_register();
                if full(register) == Some(RSP) {
                    return Err("the routine computes its stack pointer");
                }
                self.write_register(state, register, value)
            }
            OpKind::Memory => {
                let address = self.address(state, instruction);
                self.store(state, &address, instruction.memory_size().size(), value)
            }
            _ => Err("unsupported destination operand"),
        }
    }

    /// Apply an instruction with no modeled result: every register it writes
    /// becomes opaque and every memory write must land in the frame.
    fn havoc(&mut self, state: &mut State, instruction: &Instruction) -> Result<(), &'static str> {
        let info = self.info.info(instruction);
        let written: Vec<Register> = info
            .used_registers()
            .iter()
            .filter(|used| {
                matches!(
                    used.access(),
                    OpAccess::Write
                        | OpAccess::CondWrite
                        | OpAccess::ReadWrite
                        | OpAccess::ReadCondWrite
                )
            })
            .map(|used| used.register())
            .collect();
        let writes_memory = info.used_memory().iter().any(|used| {
            matches!(
                used.access(),
                OpAccess::Write
                    | OpAccess::CondWrite
                    | OpAccess::ReadWrite
                    | OpAccess::ReadCondWrite
            )
        });
        for register in written {
            let Some(index) = full(register) else {
                return Err("the routine writes a register outside the general set");
            };
            if index == RSP {
                return Err("the routine computes its stack pointer");
            }
            state.registers[index] = self.opaque();
        }
        if writes_memory {
            let address = self.address(state, instruction);
            let opaque = self.opaque();
            self.store(state, &address, instruction.memory_size().size(), opaque)?;
        }
        Ok(())
    }

    /// The stack pointer as an entry displacement: at or below the entry
    /// value and within the frame bound.
    fn stack_pointer(state: &State) -> Result<i64, &'static str> {
        match state.registers[RSP] {
            Value::Frame(at) if (-MAX_FRAME..=0).contains(&at) => Ok(at),
            _ => Err("the routine's stack pointer is not tracked"),
        }
    }

    fn preserved(state: &State) -> bool {
        NONVOLATILE
            .iter()
            .all(|&index| state.registers[index] == Value::Entry(index as u8))
    }

    fn transfer(
        &mut self,
        state: &mut State,
        target: Target,
        tail: bool,
    ) -> Result<(), &'static str> {
        let stack = Self::stack_pointer(state)?;
        // The callee owns the home space above its return address. A call
        // made with less than that below the entry stack pointer hands the
        // routine's own return address to the callee.
        if !tail && stack > -HOME_SPACE {
            return Err("the routine calls without home space for its callee");
        }
        state.transfers.push(Transfer {
            target,
            tail,
            arguments: [1, 2, 8, 9].map(|index| state.registers[index].clone()),
            stack,
        });
        if tail {
            return Ok(());
        }
        let ordinal = state.transfers.len() as u32 - 1;
        state.registers[0] = Value::Returned(ordinal);
        for index in [1, 2, 8, 9, 10, 11] {
            state.registers[index] = self.opaque();
        }
        state.epoch += 1;
        // Everything below the home space is the callee's: its return
        // address, its frame, and whatever the routine left under its own
        // stack pointer.
        state.slots.retain(|slot, _| *slot >= stack + HOME_SPACE);
        Ok(())
    }

    /// The cases of a switch as MSVC writes one: `image + table[map[x]]`,
    /// with a table of image-relative rows and, from its end to the end of
    /// the routine, a byte map. That `x` stays inside the map is assumed.
    fn cases(&self, target: &Value) -> Option<Vec<u64>> {
        fn in_image(value: &Value) -> Option<&Value> {
            match value {
                Value::Sum(base, offset) if **base == Value::Image(0) => Some(offset),
                _ => None,
            }
        }
        /// The array an element of `width` bits is loaded from, and its
        /// scaled index.
        fn element(value: &Value, width: u8) -> Option<(u64, &Value)> {
            let Value::Load {
                address,
                bits,
                signed: false,
                ..
            } = value
            else {
                return None;
            };
            let Value::Off(place, array) = &**address else {
                return None;
            };
            (*bits == width).then_some((u64::try_from(*array).ok()?, in_image(place)?))
        }
        let (table, row) = element(in_image(target)?, 32)?;
        let Value::Shl(row, 2) = row else {
            return None;
        };
        let (map, _) = element(row, 8)?;
        let own = |from: u64, to: u64| {
            let at = |rva: u64| Some(rva.checked_sub(self.extent.start)? as usize);
            self.bytes.get(at(from)?..at(to)?)
        };
        let cases: Vec<u64> = own(table, map)?
            .chunks_exact(4)
            .map(|row| u64::from(u32::from_le_bytes([row[0], row[1], row[2], row[3]])))
            .collect();
        let map = own(map, self.extent.end)?;
        (!map.is_empty()
            && map.iter().all(|&row| usize::from(row) < cases.len())
            && cases
                .iter()
                .all(|case| (self.extent.start..table).contains(case)))
        .then_some(cases)
    }

    /// Execute one instruction. `Ok(Some(exit))` ends the path. A
    /// conditional branch pushes its taken state onto `pending`.
    fn step(
        &mut self,
        state: &mut State,
        rva: &mut u64,
        pending: &mut Vec<(u64, State)>,
    ) -> Result<Option<Exit>, &'static str> {
        let instruction = self.decode(*rva)?;
        self.total += 1;
        state.steps += 1;
        if self.total > MAX_TOTAL_INSTRUCTIONS || state.steps > MAX_PATH_INSTRUCTIONS {
            return Err("the routine exceeds the path exploration budget");
        }
        *rva = instruction.next_ip();
        let extent = self.extent.clone();
        let inside = |target: u64| extent.contains(&target);
        if instruction.flow_control() != FlowControl::Next && self.operand_size_prefix(&instruction)
        {
            return Err("a control transfer carries an operand-size prefix");
        }
        match instruction.flow_control() {
            FlowControl::Next => {}
            FlowControl::Return => {
                if instruction.code() != Code::Retnq || Self::stack_pointer(state)? != 0 {
                    return Err("the routine returns with an unbalanced stack");
                }
                return Ok(Some(Exit::Return(state.registers[0].clone())));
            }
            FlowControl::ConditionalBranch => {
                if !instruction.code().is_jcc_short_or_near() {
                    return Err("unsupported conditional transfer");
                }
                let target = instruction.near_branch_target();
                if !inside(target) {
                    return Err("a conditional branch leaves the routine");
                }
                if pending.len() >= MAX_PATHS {
                    return Err("the routine exceeds the path exploration budget");
                }
                pending.push((target, state.clone()));
                return Ok(None);
            }
            FlowControl::UnconditionalBranch | FlowControl::IndirectBranch => {
                let target = match instruction.op0_kind() {
                    OpKind::NearBranch64 => {
                        let target = instruction.near_branch_target();
                        if inside(target) {
                            *rva = target;
                            return Ok(None);
                        }
                        Target::Direct(target)
                    }
                    OpKind::Memory
                        if instruction.memory_base() == Register::RIP
                            && instruction.segment_prefix() == Register::None
                            && instruction.mnemonic() == Mnemonic::Jmp =>
                    {
                        Target::Slot(instruction.memory_displacement64())
                    }
                    OpKind::Register if self.joins => {
                        let target = self.read_register(state, instruction.op0_register());
                        let cases = self.cases(&target).ok_or("unsupported indirect jump")?;
                        if pending.len() + cases.len() > MAX_PATHS {
                            return Err("the routine exceeds the path exploration budget");
                        }
                        *rva = cases[0];
                        pending.extend(cases[1..].iter().map(|&case| (case, state.clone())));
                        return Ok(None);
                    }
                    _ => return Err("unsupported indirect jump"),
                };
                if Self::stack_pointer(state)? != 0 {
                    return Err("the routine jumps away with an unbalanced stack");
                }
                self.transfer(state, target, true)?;
                return Ok(Some(Exit::Tail));
            }
            FlowControl::Call => {
                let target = match instruction.op0_kind() {
                    OpKind::NearBranch64 => Target::Direct(instruction.near_branch_target()),
                    _ => return Err("unsupported call operand"),
                };
                self.transfer(state, target, false)?;
                return Ok(None);
            }
            FlowControl::IndirectCall => {
                if instruction.op0_kind() != OpKind::Memory
                    || instruction.memory_base() != Register::RIP
                    || instruction.segment_prefix() != Register::None
                {
                    return Err("unsupported indirect call");
                }
                let target = Target::Slot(instruction.memory_displacement64());
                self.transfer(state, target, false)?;
                return Ok(None);
            }
            FlowControl::Interrupt => {
                if instruction.code() == Code::Int_imm8 && instruction.immediate8() == 0x29 {
                    return Ok(Some(Exit::FastFail));
                }
                if instruction.code() == Code::Int3 {
                    return Ok(Some(Exit::Trap));
                }
                return Err("unsupported interrupt");
            }
            _ => return Err("unsupported control transfer"),
        }

        match instruction.mnemonic() {
            Mnemonic::Nop | Mnemonic::Test | Mnemonic::Cmp => {}
            Mnemonic::Mov if instruction.op_count() == 2 => {
                let value = self.operand(state, &instruction, 1);
                self.assign(state, &instruction, value)?;
            }
            Mnemonic::Movsxd | Mnemonic::Movsx | Mnemonic::Movzx
                if instruction.op0_kind() == OpKind::Register
                    && instruction.op1_kind() == OpKind::Memory
                    && instruction.op0_register().size() >= 4 =>
            {
                let signed = instruction.mnemonic() != Mnemonic::Movzx;
                let address = self.address(state, &instruction);
                let size = instruction.memory_size().size();
                let value = self.load(state, address, size, signed);
                // A sign extension into a 32-bit register is not tracked.
                let value = if signed && instruction.op0_register().size() == 4 {
                    self.opaque()
                } else {
                    value
                };
                let index = full(instruction.op0_register()).ok_or("unsupported register")?;
                if index == RSP {
                    return Err("the routine computes its stack pointer");
                }
                state.registers[index] = value;
            }
            Mnemonic::Lea if instruction.op0_register().size() == 8 => {
                let value = self.address(state, &instruction);
                self.assign(state, &instruction, value)?;
            }
            Mnemonic::Push => {
                // With an operand-size prefix a push moves the stack pointer
                // by two bytes, not eight.
                if instruction.stack_pointer_increment() != -8 {
                    return Err("unsupported push operand size");
                }
                let value = match instruction.op0_kind() {
                    OpKind::Register if instruction.op0_register().size() == 8 => {
                        self.read_register(state, instruction.op0_register())
                    }
                    _ => self.opaque(),
                };
                let at = Self::stack_pointer(state)? - 8;
                self.store(state, &Value::Frame(at), 8, value)?;
                state.registers[RSP] = Value::Frame(at);
            }
            Mnemonic::Pop => {
                if instruction.op0_kind() != OpKind::Register
                    || instruction.op0_register().size() != 8
                    || instruction.stack_pointer_increment() != 8
                {
                    return Err("unsupported pop operand");
                }
                let at = Self::stack_pointer(state)?;
                if at > -8 {
                    return Err("the routine pops above its frame");
                }
                let value = self.load(state, Value::Frame(at), 8, false);
                // The popped slot is below the stack pointer now.
                state.slots.remove(&at);
                state.registers[RSP] = Value::Frame(at + 8);
                let index = full(instruction.op0_register()).ok_or("unsupported register")?;
                if index == RSP {
                    return Err("the routine computes its stack pointer");
                }
                state.registers[index] = value;
            }
            Mnemonic::Add | Mnemonic::Sub
                if instruction.op0_kind() == OpKind::Register
                    && instruction.op0_register().size() == 8 =>
            {
                let register = instruction.op0_register();
                let index = full(register).ok_or("unsupported register")?;
                let subtract = instruction.mnemonic() == Mnemonic::Sub;
                let left = state.registers[index].clone();
                let right = self.operand(state, &instruction, 1);
                let value = match (right, subtract) {
                    (Value::Const(by), false) => left.offset(by as i64),
                    (Value::Const(by), true) => left.offset((by as i64).wrapping_neg()),
                    (right, false) => left.plus(right),
                    (_, true) => self.opaque(),
                };
                if index == RSP {
                    let Value::Frame(at) = value else {
                        return Err("the routine computes its stack pointer");
                    };
                    if at > 0 {
                        return Err("the routine releases stack above its frame");
                    }
                    if at < -MAX_FRAME {
                        return Err("the routine's frame exceeds the tracked size");
                    }
                    // Released slots are dead.
                    state.slots.retain(|slot, _| *slot >= at || *slot >= 8);
                }
                state.registers[index] = value;
            }
            // `imul r, r, imm` of a known value: unoptimized code indexes its
            // arrays this way.
            Mnemonic::Imul
                if instruction.op_count() == 3
                    && instruction.op0_kind() == OpKind::Register
                    && instruction.op1_kind() == OpKind::Register
                    && instruction.op0_register().size() >= 4
                    && full(instruction.op0_register()).is_some_and(|index| index != RSP)
                    && matches!(
                        self.read_register(state, instruction.op1_register()),
                        Value::Const(_)
                    ) =>
            {
                let Value::Const(left) = self.read_register(state, instruction.op1_register())
                else {
                    return Err("unsupported multiplication");
                };
                let product = Value::Const(left.wrapping_mul(instruction.immediate(2)));
                self.write_register(state, instruction.op0_register(), product)?;
            }
            Mnemonic::Shl
                if instruction.op0_kind() == OpKind::Register
                    && instruction.op0_register().size() == 8
                    && instruction.op1_kind() == OpKind::Immediate8
                    && full(instruction.op0_register()) != Some(RSP) =>
            {
                let index = full(instruction.op0_register()).ok_or("unsupported register")?;
                let by = instruction.immediate8() & 63;
                state.registers[index] = state.registers[index].clone().shifted(by);
            }
            Mnemonic::Xor
                if instruction.op0_kind() == OpKind::Register
                    && instruction.op1_kind() == OpKind::Register
                    && instruction.op0_register() == instruction.op1_register()
                    && instruction.op0_register().size() >= 4
                    && full(instruction.op0_register()) != Some(RSP) =>
            {
                let index = full(instruction.op0_register()).ok_or("unsupported register")?;
                state.registers[index] = Value::Const(0);
            }
            Mnemonic::Mov
            | Mnemonic::Movsxd
            | Mnemonic::Movsx
            | Mnemonic::Movzx
            | Mnemonic::Lea
            | Mnemonic::Add
            | Mnemonic::Sub
            | Mnemonic::Adc
            | Mnemonic::Sbb
            | Mnemonic::And
            | Mnemonic::Or
            | Mnemonic::Xor
            | Mnemonic::Not
            | Mnemonic::Neg
            | Mnemonic::Inc
            | Mnemonic::Dec
            | Mnemonic::Shl
            | Mnemonic::Shr
            | Mnemonic::Sar
            | Mnemonic::Rol
            | Mnemonic::Ror
            | Mnemonic::Imul
            | Mnemonic::Bt
            | Mnemonic::Cdqe
            | Mnemonic::Cdq
            | Mnemonic::Cqo => self.havoc(state, &instruction)?,
            // SETcc and CMOVcc.
            _ if instruction.condition_code() != ConditionCode::None => {
                self.havoc(state, &instruction)?
            }
            _ => return Err("an instruction is outside the supported handler subset"),
        }
        if state
            .registers
            .iter()
            .any(|value| value.exceeds(&mut { MAX_VALUE_NODES }))
        {
            return Err("the routine builds an expression beyond the tracked size");
        }
        Ok(None)
    }

    /// The routine's exits, with the paths that reach an instruction joined
    /// there. A loop is done when another round changes nothing.
    fn joined_paths(&mut self, mut pending: Vec<(u64, State)>) -> Result<Vec<Path>, &'static str> {
        let mut seen: BTreeMap<u64, State> = BTreeMap::new();
        let mut exits = BTreeMap::new();
        // The lowest address first, so the paths to a join arrive before
        // the code behind it is followed.
        while let Some(lowest) = (0..pending.len()).min_by_key(|&index| pending[index].0) {
            let (at, arriving) = pending.swap_remove(lowest);
            let mut state = match seen.entry(at) {
                Entry::Vacant(first) => first.insert(arriving).clone(),
                Entry::Occupied(mut known) => {
                    if !known.get_mut().join(&arriving)? {
                        continue;
                    }
                    known.get().clone()
                }
            };
            state.steps = 0;
            let mut rva = at;
            match self.step(&mut state, &mut rva, &mut pending)? {
                None => pending.push((rva, state)),
                // A later round replaces the exit an earlier one reached.
                Some(exit) => {
                    exits.insert(
                        at,
                        Path {
                            preserved: Self::preserved(&state),
                            transfers: state.transfers,
                            exit,
                        },
                    );
                }
            }
        }
        Ok(exits.into_values().collect())
    }
}

/// The extent of a routine with no unwind row: through the first return,
/// jump or fast-fail that no earlier forward branch skips.
pub(super) fn leaf_extent(bytes: &[u8], start: u64) -> Option<u64> {
    // A transfer target comes from the image's bytes and can be any value,
    // so the end of the bytes is checked rather than added.
    let limit = start.checked_add(bytes.len() as u64)?;
    let mut decoder = Decoder::with_ip(64, bytes, start, DecoderOptions::NONE);
    let mut furthest = start;
    while decoder.can_decode() {
        let instruction = decoder.decode();
        if instruction.is_invalid() {
            return None;
        }
        let next = instruction.next_ip();
        let forward = |target: u64| (next..limit).contains(&target);
        match instruction.flow_control() {
            FlowControl::ConditionalBranch => {
                let target = instruction.near_branch_target();
                if forward(target) {
                    furthest = furthest.max(target);
                }
            }
            FlowControl::UnconditionalBranch => {
                // A short forward jump joins two arms of the same routine.
                if matches!(instruction.code(), Code::Jmp_rel8_64)
                    && forward(instruction.near_branch_target())
                {
                    furthest = furthest.max(instruction.near_branch_target());
                } else if next > furthest {
                    return Some(next);
                }
            }
            FlowControl::Return | FlowControl::Interrupt | FlowControl::IndirectBranch
                if next > furthest =>
            {
                return Some(next);
            }
            _ => {}
        }
    }
    None
}

/// The original bytes of the routine at `rva`: its unwind row when it has
/// one (at most `max_body` bytes), otherwise its leaf extent. Returns the
/// file offset, the bytes and the end RVA.
pub(super) fn routine_bytes<'data>(
    rva: u64,
    unwind_end: Option<u64>,
    max_body: u64,
    read_code: impl Fn(u64, u64) -> Option<(u64, &'data [u8])>,
) -> Result<(u64, &'data [u8], u64), &'static str> {
    let (file_offset, bytes, end) = match unwind_end {
        Some(end) => {
            let length = end
                .checked_sub(rva)
                .filter(|length| (1..=max_body).contains(length))
                .ok_or("the routine's unwind extent is empty or too large")?;
            let (offset, bytes) =
                read_code(rva, length).ok_or("the routine has no original executable bytes")?;
            (offset, bytes, end)
        }
        None => {
            // A leaf near the end of its section has fewer bytes to offer.
            let (offset, bytes) = [MAX_LEAF_BYTES, 96, 48, 32, 16, 8, 6]
                .into_iter()
                .find_map(|length| read_code(rva, length))
                .ok_or("the routine has no original executable bytes")?;
            let end =
                leaf_extent(bytes, rva).ok_or("the routine has no recognizable leaf extent")?;
            (offset, &bytes[..(end - rva) as usize], end)
        }
    };
    if bytes.len() as u64 != end - rva {
        return Err("the routine has no original executable bytes");
    }
    Ok((file_offset, bytes, end))
}

/// Explore the routine at `rva`. `unwind_end` is the end of its unwind row,
/// if it has one. `read_code` returns executable original bytes.
pub(super) fn explore<'data>(
    rva: u64,
    unwind_end: Option<u64>,
    read_code: impl Fn(u64, u64) -> Option<(u64, &'data [u8])>,
) -> Result<Exploration, &'static str> {
    explore_with(rva, unwind_end, read_code, None)
}

/// [`explore`], for a routine with loops or a switch: paths join where they
/// meet, so an exit says what holds on every path to it. The switch is
/// assumed to stay inside its table ([`Machine::cases`]).
pub(super) fn explore_joined<'data>(
    rva: u64,
    unwind_end: Option<u64>,
    read_code: impl Fn(u64, u64) -> Option<(u64, &'data [u8])>,
) -> Result<Exploration, &'static str> {
    run(rva, unwind_end, read_code, None, true)
}

/// [`explore`], for a routine that may also store into the image ranges
/// (RVA, size) `image_stores` accepts.
pub(super) fn explore_with<'data>(
    rva: u64,
    unwind_end: Option<u64>,
    read_code: impl Fn(u64, u64) -> Option<(u64, &'data [u8])>,
    image_stores: Option<&dyn Fn(u64, u64) -> bool>,
) -> Result<Exploration, &'static str> {
    run(rva, unwind_end, read_code, image_stores, false)
}

fn run<'data>(
    rva: u64,
    unwind_end: Option<u64>,
    read_code: impl Fn(u64, u64) -> Option<(u64, &'data [u8])>,
    image_stores: Option<&dyn Fn(u64, u64) -> bool>,
    joins: bool,
) -> Result<Exploration, &'static str> {
    let (file_offset, bytes, end) = routine_bytes(rva, unwind_end, MAX_BODY_BYTES, read_code)?;
    let mut machine = Machine {
        bytes,
        extent: rva..end,
        fresh: 0,
        total: 0,
        info: InstructionInfoFactory::new(),
        image_stores,
        joins,
    };
    let first = machine.decode(rva)?;
    let registers = std::array::from_fn(|index| match index {
        1 => Value::Arg(0),
        2 => Value::Arg(1),
        8 => Value::Arg(2),
        9 => Value::Arg(3),
        RSP => Value::Frame(0),
        index => Value::Entry(index as u8),
    });
    let mut pending = vec![(
        rva,
        State {
            registers,
            slots: BTreeMap::new(),
            transfers: Vec::new(),
            epoch: 0,
            steps: 0,
        },
    )];
    if joins {
        return Ok(Exploration {
            extent: rva..end,
            file_offset,
            first,
            paths: machine.joined_paths(pending)?,
        });
    }
    let mut paths = Vec::new();
    while let Some((mut at, mut state)) = pending.pop() {
        let exit = loop {
            if let Some(exit) = machine.step(&mut state, &mut at, &mut pending)? {
                break exit;
            }
        };
        if paths.len() >= MAX_PATHS {
            return Err("the routine exceeds the path exploration budget");
        }
        paths.push(Path {
            preserved: Machine::preserved(&state),
            transfers: state.transfers,
            exit,
        });
    }
    Ok(Exploration {
        extent: rva..end,
        file_offset,
        first,
        paths,
    })
}

/// Trace the null/null path of a local CRT routine to its first call. The
/// caller resolves the resulting slot to the ordinary RaiseException import.
pub(super) fn cpp_rethrow_slot(bytes: &[u8], start: u64) -> Option<u64> {
    let end = start.checked_add(bytes.len() as u64)?;
    let mut machine = Machine {
        bytes,
        extent: start..end,
        fresh: 0,
        total: 0,
        info: InstructionInfoFactory::new(),
        image_stores: None,
        joins: false,
    };
    let mut state = State {
        registers: std::array::from_fn(|index| match index {
            1 | 2 => Value::Const(0),
            RSP => Value::Frame(0),
            _ => Value::Entry(index as u8),
        }),
        slots: BTreeMap::new(),
        transfers: Vec::new(),
        epoch: 0,
        steps: 0,
    };
    let mut ip = start;
    let mut test_zero: Option<bool> = None;
    for _ in 0..MAX_PATH_INSTRUCTIONS {
        let instruction = machine.decode(ip).ok()?;
        let previous_test = test_zero.take();
        match instruction.flow_control() {
            FlowControl::ConditionalBranch => {
                let target = instruction.near_branch_target();
                if !instruction.code().is_jcc_short_or_near()
                    || machine.operand_size_prefix(&instruction)
                    || target < instruction.next_ip()
                    || target >= end
                {
                    return None;
                }
                let branch = match instruction.condition_code() {
                    ConditionCode::e => previous_test?,
                    ConditionCode::ne => !previous_test?,
                    _ => return None,
                };
                ip = if branch {
                    target
                } else {
                    instruction.next_ip()
                };
            }
            FlowControl::IndirectCall => {
                let encoded = &bytes[(ip - start) as usize..][..instruction.len()];
                if !matches!(encoded, [0xff, 0x15, _, _, _, _]) {
                    return None;
                }
                let [
                    Value::Const(0xe06d7363),
                    Value::Const(1),
                    Value::Const(4),
                    Value::Frame(packet),
                ] = [1, 2, 8, 9].map(|index| &state.registers[index])
                else {
                    return None;
                };
                let stack = Machine::stack_pointer(&state).ok()?;
                if *packet < stack + HOME_SPACE
                    || packet.checked_add(32)? > 0
                    || (stack + 8).rem_euclid(16) != 0
                {
                    return None;
                }
                // MSVC x64 exception data. Both object and throw info are
                // null for a rethrow, whose image base is also null.
                let values = [0x19930520, 0, 0, 0];
                if !values.iter().enumerate().all(|(i, value)| {
                    state.slots.get(&(*packet + i as i64 * 8)) == Some(&Value::Const(*value))
                }) {
                    return None;
                }
                return super::rel32_target(ip, encoded, 2);
            }
            FlowControl::Next => {
                if instruction.mnemonic() == Mnemonic::Test
                    && instruction.op0_kind() == OpKind::Register
                    && instruction.op1_kind() == OpKind::Register
                    && instruction.op0_register() == instruction.op1_register()
                    && matches!(instruction.op0_register().size(), 4 | 8)
                    && let Value::Const(tested) =
                        machine.read_register(&state, instruction.op0_register())
                {
                    test_zero = Some(tested == 0);
                }
                if instruction.mnemonic() == Mnemonic::Lea
                    && instruction.op0_register().size() == 4
                    && let value @ Value::Const(_) = machine.address(&state, &instruction)
                {
                    machine.assign(&mut state, &instruction, value).ok()?;
                    ip = instruction.next_ip();
                } else {
                    machine.step(&mut state, &mut ip, &mut Vec::new()).ok()?;
                }
            }
            _ => return None,
        }
    }
    None
}

/// The handler's `DispatcherContext->HandlerData`, read before any call.
pub(super) fn handler_data() -> Value {
    Value::load(Value::Arg(3).offset(0x38), 64, false, 0)
}

#[cfg(test)]
mod tests {
    use super::super::handler_fixtures::unwind_code_helper;
    use super::*;

    #[test]
    fn cpp_rethrow_requires_known_branch_and_noncontinuable_exception_data() {
        let original = [
            0x48, 0x83, 0xec, 0x48, // sub rsp,0x48
            0x48, 0x85, 0xd2, // test rdx,rdx
            0x74, 5, // jz over a distinct call
            0xe8, 0, 0, 0, 0, 0x33, 0xc0, // xor eax,eax
            0xbf, 0x20, 5, 0x93, 0x19, // mov edi,0x19930520
            0x48, 0x89, 0x7c, 0x24, 0x20, // mov [rsp+0x20],rdi
            0x48, 0x89, 0x4c, 0x24, 0x28, // mov [rsp+0x28],rcx
            0x48, 0x89, 0x54, 0x24, 0x30, // mov [rsp+0x30],rdx
            0x48, 0x89, 0x44, 0x24, 0x38, // mov [rsp+0x38],rax
            0xba, 1, 0, 0, 0, // mov edx,1
            0xb9, 0x63, 0x73, 0x6d, 0xe0, // mov ecx,0xe06d7363
            0x44, 0x8d, 0x42, 3, // lea r8d,[rdx+3]
            0x4c, 0x8d, 0x4c, 0x24, 0x20, // lea r9,[rsp+0x20]
            0xff, 0x15, 0x40, 0, 0, 0, // call [rip+0x40]
            0xc3,
        ];
        assert_eq!(cpp_rethrow_slot(&original, 0x1000), Some(0x1082));
        for (offset, replacement) in [
            (6, 0xdb),  // Unknown RBX condition.
            (7, 0x75),  // First reachable call is unknown.
            (28, 0x7c), // Exception object argument becomes nonzero.
            (42, 0),    // Continuable exception.
            (47, 0x62), // Different exception code.
            (54, 2),    // Wrong argument count.
            (59, 0x18), // Packet now lies in the call's home space.
        ] {
            let mut changed = original;
            changed[offset] = replacement;
            assert_eq!(cpp_rethrow_slot(&changed, 0x1000), None, "byte {offset}");
        }
    }

    fn run(code: &[u8]) -> Result<Exploration, &'static str> {
        explore(0x1000, Some(0x1000 + code.len() as u64), |rva, length| {
            let at = rva.checked_sub(0x1000)? as usize;
            Some((0x400 + at as u64, code.get(at..at + length as usize)?))
        })
    }

    #[test]
    fn tracks_arguments_through_saved_registers_and_frame_slots() {
        // mov [rsp+8],rbx; push rdi; sub rsp,0x20; mov rbx,rcx; mov rdi,r9
        // call +0; mov r9,rdi; mov rcx,rbx; mov rbx,[rsp+0x30]
        // add rsp,0x20; pop rdi; ret
        let code = [
            0x48, 0x89, 0x5c, 0x24, 0x08, 0x57, 0x48, 0x83, 0xec, 0x20, 0x48, 0x8b, 0xd9, 0x49,
            0x8b, 0xf9, 0xe8, 0x00, 0x10, 0x00, 0x00, 0x4c, 0x8b, 0xcf, 0x48, 0x8b, 0xcb, 0x48,
            0x8b, 0x5c, 0x24, 0x30, 0x48, 0x83, 0xc4, 0x20, 0x5f, 0xc3,
        ];
        let explored = run(&code).unwrap();
        assert_eq!(explored.paths.len(), 1);
        let path = &explored.paths[0];
        assert_eq!(path.transfers.len(), 1);
        assert_eq!(path.transfers[0].target, Target::Direct(0x2015));
        assert_eq!(path.transfers[0].arguments[0], Value::Arg(0));
        assert_eq!(path.exit, Exit::Return(Value::Returned(0)));
        assert!(path.preserved);
    }

    #[test]
    fn refuses_writes_through_arguments_unbalanced_returns_and_unknown_instructions() {
        // mov [r9+0x18],rax; ret
        assert_eq!(
            run(&[0x49, 0x89, 0x41, 0x18, 0xc3]).unwrap_err(),
            "the routine writes memory outside its own frame"
        );
        // sub rsp,0x28; ret
        assert_eq!(
            run(&[0x48, 0x83, 0xec, 0x28, 0xc3]).unwrap_err(),
            "the routine returns with an unbalanced stack"
        );
        // mov [rsp],rax; ret overwrites the return address
        assert!(run(&[0x48, 0x89, 0x04, 0x24, 0xc3]).is_err());
        // syscall; ret
        assert!(run(&[0x0f, 0x05, 0xc3]).is_err());
        // jmp -2 never ends
        assert_eq!(
            run(&[0xeb, 0xfe]).unwrap_err(),
            "the routine exceeds the path exploration budget"
        );
    }

    #[test]
    fn both_arms_of_a_branch_are_reported_and_fast_fail_ends_a_path() {
        // cmp dword [rcx],0xc0000006; je +9; xor edx,edx; mov ecx,0xa
        // int 0x29; nop; mov eax,1; ret
        let code = [
            0x81, 0x39, 0x06, 0x00, 0x00, 0xc0, 0x74, 0x0a, 0x33, 0xd2, 0xb9, 0x0a, 0x00, 0x00,
            0x00, 0xcd, 0x29, 0x90, 0xb8, 0x01, 0x00, 0x00, 0x00, 0xc3,
        ];
        let explored = run(&code).unwrap();
        let mut exits: Vec<_> = explored.paths.iter().map(|path| &path.exit).collect();
        exits.sort_by_key(|exit| matches!(exit, Exit::FastFail));
        assert_eq!(exits, [&Exit::Return(Value::Const(1)), &Exit::FastFail]);
    }

    #[test]
    fn a_leaf_without_an_unwind_row_ends_at_its_last_jump() {
        // cmp rcx,[rip+0x100]; jne +0x10; rol rcx,16; test cx,0xffff
        // jne +1; ret; ror rcx,16; jmp +0x40
        let code = [
            0x48, 0x3b, 0x0d, 0x00, 0x01, 0x00, 0x00, 0x75, 0x10, 0x48, 0xc1, 0xc1, 0x10, 0x66,
            0xf7, 0xc1, 0xff, 0xff, 0x75, 0x01, 0xc3, 0x48, 0xc1, 0xc9, 0x10, 0xe9, 0x40, 0x00,
            0x00, 0x00, 0xcc, 0xcc, 0xcc, 0xcc,
        ];
        let explored = explore(0x1000, None, |rva, length| {
            let at = rva.checked_sub(0x1000)? as usize;
            Some((at as u64, code.get(at..at + length as usize)?))
        })
        .unwrap();
        assert_eq!(explored.extent, 0x1000..0x101e);
        assert_eq!(explored.paths.len(), 3);
        assert!(explored.paths.iter().all(|path| match &path.exit {
            Exit::Return(_) => path.transfers.is_empty(),
            Exit::Tail => path.transfers[0].target == Target::Direct(0x105e),
            Exit::FastFail | Exit::Trap => false,
        }));
    }

    /// Finding 1 of the batch 9 review. Sixty `add rax,rax` build a value
    /// whose two halves are one shared tree at every level, and ordering the
    /// operands of each sum compared the tree with itself: about 2^59
    /// comparisons, inside the image's one-time index build.
    #[test]
    fn a_doubling_chain_is_refused_instead_of_compared() {
        const REFUSED: &str = "the routine builds an expression beyond the tracked size";
        let mut code = [0x48, 0x01, 0xc0].repeat(60);
        code.push(0xc3);
        let started = std::time::Instant::now();
        assert_eq!(run(&code).unwrap_err(), REFUSED);
        // As a leaf with no unwind row: it fits the 192 bytes a leaf may have.
        code.resize(192, 0xcc);
        let leaf = explore(0x1000, None, |rva, length| {
            let at = rva.checked_sub(0x1000)? as usize;
            Some((at as u64, code.get(at..at + length as usize)?))
        });
        assert_eq!(leaf.unwrap_err(), REFUSED);
        assert!(started.elapsed() < std::time::Duration::from_secs(5));
        // Five doublings are 63 nodes, a tracked value. Six are not.
        let mut short = [0x48, 0x01, 0xc0].repeat(5);
        short.push(0xc3);
        assert!(run(&short).is_ok());
        short.splice(0..0, [0x48, 0x01, 0xc0]);
        assert_eq!(run(&short).unwrap_err(), REFUSED);
    }

    /// Review of lines 141-804 (parsers-2): a routine address is a branch
    /// target decoded from the image, so it can sit at the top of the
    /// address space. A leaf there has no extent; nothing wraps or panics.
    #[test]
    fn a_leaf_at_the_top_of_the_address_space_has_no_extent() {
        let ret = [0xc3_u8; 8];
        for start in [u64::MAX, u64::MAX - 3, u64::MAX - 6] {
            assert_eq!(leaf_extent(&ret, start), None, "{start:#x}");
            let read = |_: u64, length: u64| Some((0, ret.get(..length as usize)?));
            assert!(routine_bytes(start, None, MAX_BODY_BYTES, read).is_err());
            assert!(explore(start, None, read).is_err());
        }
        // One byte below the top still holds a one-byte return.
        assert_eq!(leaf_extent(&ret[..1], u64::MAX - 1), Some(u64::MAX));
    }

    /// Finding 2 of the batch 9 review. A frame displacement of `i64::MIN`
    /// passed the store check, and the range of stale slots then started at
    /// `i64::MIN - 7`.
    #[test]
    fn frame_displacements_are_bounded_before_any_arithmetic() {
        const OUTSIDE: &str = "the routine writes memory outside its own frame";
        // mov rax,0x8000000000000000; add rax,rsp; mov [rax],rcx; ret
        let low = [
            0x48, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0x80, 0x48, 0x01, 0xe0, 0x48, 0x89, 0x08, 0xc3,
        ];
        assert_eq!(run(&low).unwrap_err(), OUTSIDE);
        // The same after a store to a home slot: with a tracked slot in the
        // map the range lookup itself panicked.
        // mov [rsp+8],rcx; then as above
        let mut slotted = vec![0x48, 0x89, 0x4c, 0x24, 0x08];
        slotted.extend(low);
        assert_eq!(run(&slotted).unwrap_err(), OUTSIDE);
        // mov rax,0x7fffffffffffffff; add rax,rsp; mov [rax],rcx; ret
        let high = [
            0x48, 0xb8, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f, 0x48, 0x01, 0xe0, 0x48,
            0x89, 0x08, 0xc3,
        ];
        assert_eq!(run(&high).unwrap_err(), OUTSIDE);
        // mov rax,-0x10001; add rax,rsp; mov [rax],rcx; ret: past the bound.
        let far = [
            0x48, 0xc7, 0xc0, 0xff, 0xff, 0xfe, 0xff, 0x48, 0x01, 0xe0, 0x48, 0x89, 0x08, 0xc3,
        ];
        assert_eq!(run(&far).unwrap_err(), OUTSIDE);
        // sub rsp,0x7fffffff; ret
        assert_eq!(
            run(&[0x48, 0x81, 0xec, 0xff, 0xff, 0xff, 0x7f, 0xc3]).unwrap_err(),
            "the routine's frame exceeds the tracked size"
        );
        // sub rsp,4; pop rax; ret: the pop would read part of the return
        // address and leave the stack pointer above the entry value.
        assert_eq!(
            run(&[0x48, 0x83, 0xec, 0x04, 0x58, 0xc3]).unwrap_err(),
            "the routine pops above its frame"
        );
        // A load through such a pointer is an unknown value, not an error.
        // mov rax,0x8000000000000000; add rax,rsp; mov rcx,[rax]; mov eax,1; ret
        let load = [
            0x48, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0x80, 0x48, 0x01, 0xe0, 0x48, 0x8b, 0x08, 0xb8, 1, 0,
            0, 0, 0xc3,
        ];
        assert_eq!(
            run(&load).unwrap().paths[0].exit,
            Exit::Return(Value::Const(1))
        );
    }

    /// Finding 5 of the batch 9 review. Every push was modeled as eight
    /// bytes: after `push ax` the model's stack pointer was six bytes off.
    #[test]
    fn pushes_pops_and_transfers_with_an_operand_size_prefix_are_refused() {
        // mov r10,rsp; push ax; mov [r10+8],rax; mov eax,1; add rsp,8; ret
        let code = [
            0x49, 0x89, 0xe2, 0x66, 0x50, 0x49, 0x89, 0x42, 0x08, 0xb8, 1, 0, 0, 0, 0x48, 0x83,
            0xc4, 0x08, 0xc3,
        ];
        assert_eq!(run(&code).unwrap_err(), "unsupported push operand size");
        // sub rsp,8; pop ax; ret
        assert_eq!(
            run(&[0x48, 0x83, 0xec, 0x08, 0x66, 0x58, 0xc3]).unwrap_err(),
            "unsupported pop operand"
        );
        // The same prefix on a return, a jump and a call.
        const PREFIXED: &str = "a control transfer carries an operand-size prefix";
        assert_eq!(run(&[0x66, 0xc3]).unwrap_err(), PREFIXED);
        assert_eq!(
            run(&[0x66, 0xe9, 0x00, 0x10, 0x00, 0x00]).unwrap_err(),
            PREFIXED
        );
        assert_eq!(
            run(&[
                0x48, 0x83, 0xec, 0x28, 0x66, 0xe8, 0x00, 0x10, 0x00, 0x00, 0xc3
            ])
            .unwrap_err(),
            PREFIXED
        );
        // The eight-byte forms are still read: push rax; pop rcx; ret.
        assert!(run(&[0x50, 0x59, 0xc3]).is_ok());
    }

    /// Finding 10 of the batch 9 review: a move to a segment, control or
    /// debug register was dropped without a word.
    #[test]
    fn writes_to_segment_control_and_debug_registers_are_refused() {
        // mov ds,ax / mov cr0,rax / mov dr0,rax, then mov eax,1; ret
        for write in [&[0x8e, 0xd8][..], &[0x0f, 0x22, 0xc0], &[0x0f, 0x23, 0xc0]] {
            let mut code = write.to_vec();
            code.extend([0xb8, 1, 0, 0, 0, 0xc3]);
            assert_eq!(
                run(&code).unwrap_err(),
                "the routine writes a register outside the general set"
            );
        }
    }

    /// Finding 6 of the batch 9 review, the explorer's part: what a routine
    /// left below its stack pointer survived a call in the model, although
    /// the call's own return address is written there.
    #[test]
    fn a_call_owns_everything_below_the_callers_home_space() {
        // sub rsp,0x28; mov [rsp-0x10],r9; call 0x2000; mov r9,[rsp-0x10]
        // add rsp,0x28; jmp 0x3000. The slot is in the callee's frame.
        let below = [
            0x48, 0x83, 0xec, 0x28, 0x4c, 0x89, 0x4c, 0x24, 0xf0, 0xe8, 0xf2, 0x0f, 0x00, 0x00,
            0x4c, 0x8b, 0x4c, 0x24, 0xf0, 0x48, 0x83, 0xc4, 0x28, 0xe9, 0xe4, 0x1f, 0x00, 0x00,
        ];
        let explored = run(&below).unwrap();
        let tail = &explored.paths[0].transfers[1];
        assert_eq!(tail.target, Target::Direct(0x3000));
        assert_ne!(tail.arguments[3], Value::Arg(3));
        // The same through a slot above the callee's home space:
        // sub rsp,0x28; mov [rsp+0x20],r9; call 0x2000; mov r9,[rsp+0x20]
        // add rsp,0x28; jmp 0x3000
        let above = [
            0x48, 0x83, 0xec, 0x28, 0x4c, 0x89, 0x4c, 0x24, 0x20, 0xe8, 0xf2, 0x0f, 0x00, 0x00,
            0x4c, 0x8b, 0x4c, 0x24, 0x20, 0x48, 0x83, 0xc4, 0x28, 0xe9, 0xe4, 0x1f, 0x00, 0x00,
        ];
        let explored = run(&above).unwrap();
        assert_eq!(explored.paths[0].transfers[0].stack, -0x28);
        assert_eq!(explored.paths[0].transfers[1].arguments[3], Value::Arg(3));
        assert!(explored.paths[0].preserved);
        // A call made with less than the home space below the entry stack
        // pointer hands the callee the routine's own return address.
        const NO_HOME: &str = "the routine calls without home space for its callee";
        assert_eq!(run(&[0xe8, 0, 0x10, 0, 0, 0xc3]).unwrap_err(), NO_HOME);
        assert_eq!(
            run(&[
                0x48, 0x83, 0xec, 0x18, 0xe8, 0, 0x10, 0, 0, 0x48, 0x83, 0xc4, 0x18, 0xc3
            ])
            .unwrap_err(),
            NO_HOME
        );
        // A path reports whether it leaves the nonvolatile registers alone:
        // xor ebx,ebx; mov eax,1; ret
        let explored = run(&[0x33, 0xdb, 0xb8, 1, 0, 0, 0, 0xc3]).unwrap();
        assert!(!explored.paths[0].preserved);
    }

    #[test]
    fn image_stores_are_accepted_only_where_the_caller_allows_them() {
        // sub rsp,0x38; mov eax,8; imul rax,rax,1; mov [rsp+rax+0x20],rcx
        // mov [rip+0x1fe7],rcx (0x3000); add rsp,0x38; ret
        let code = [
            0x48, 0x83, 0xec, 0x38, 0xb8, 0x08, 0x00, 0x00, 0x00, 0x48, 0x6b, 0xc0, 0x01, 0x48,
            0x89, 0x4c, 0x04, 0x20, 0x48, 0x89, 0x0d, 0xe7, 0x1f, 0x00, 0x00, 0x48, 0x83, 0xc4,
            0x38, 0xc3,
        ];
        let read = |rva: u64, length: u64| {
            let at = rva.checked_sub(0x1000)? as usize;
            Some((at as u64, code.get(at..at + length as usize)?))
        };
        let end = Some(0x1000 + code.len() as u64);
        assert_eq!(
            explore(0x1000, end, read).unwrap_err(),
            "the routine writes memory outside its own frame"
        );
        let data = |rva: u64, size: u64| rva == 0x3000 && size == 8;
        assert!(explore_with(0x1000, end, read, Some(&data)).is_ok());
        let other = |rva: u64, _: u64| rva == 0x4000;
        assert!(explore_with(0x1000, end, read, Some(&other)).is_err());
        // An immediate is not an image address, whatever its value:
        // mov rax,0x3000; mov [rax],rcx; ret
        let immediate = [
            0x48, 0xc7, 0xc0, 0x00, 0x30, 0x00, 0x00, 0x48, 0x89, 0x08, 0xc3,
        ];
        let read = |rva: u64, length: u64| {
            let at = rva.checked_sub(0x1000)? as usize;
            Some((at as u64, immediate.get(at..at + length as usize)?))
        };
        assert!(explore_with(0x1000, Some(0x1000 + 11), read, Some(&data)).is_err());
    }

    /// `handler_fixtures::unwind_code_helper` at 0x1000, with some bytes
    /// changed.
    fn run_joined(changes: &[(usize, &[u8])]) -> Result<Exploration, &'static str> {
        let mut code = unwind_code_helper(0x1000, 0x2000, 0x3000).bytes;
        for (at, bytes) in changes {
            code[*at..*at + bytes.len()].copy_from_slice(bytes);
        }
        let read = |rva: u64, length: u64| {
            let at = rva.checked_sub(0x1000)? as usize;
            Some((0x400 + at as u64, code.get(at..at + length as usize)?))
        };
        let end = Some(0x1000 + code.len() as u64);
        assert!(explore(0x1000, end, read).is_err());
        explore_joined(0x1000, end, read)
    }

    #[test]
    fn joined_paths_follow_a_loop_and_its_switch_to_what_every_path_keeps() {
        let exits = |changes: &[(usize, &[u8])]| {
            run_joined(changes).map(|found| {
                found
                    .paths
                    .iter()
                    .map(|path| {
                        let targets: Vec<_> = path.transfers.iter().map(|t| t.target).collect();
                        (targets, path.exit.clone(), path.preserved)
                    })
                    .collect::<Vec<_>>()
            })
        };
        let refused = |preserved| {
            [
                (vec![Target::Direct(0x2000)], Exit::Tail, preserved),
                (vec![Target::Direct(0x3000)], Exit::Trap, false),
            ]
        };
        assert_eq!(exits(&[]).unwrap(), refused(true));
        // One case writes RBP, which the routine does not save: add ebp,2.
        assert_eq!(exits(&[(56, &[0x83, 0xc5])]).unwrap(), refused(false));
        // RBX is not restored: mov rcx,[rsp+0x30].
        assert_eq!(exits(&[(64, &[0x8b, 0x4c])]).unwrap(), refused(false));
        // One case leaves RSP lower than the other: push rax twice.
        assert_eq!(
            exits(&[(56, &[0x50, 0x50, 0x90])]).unwrap_err(),
            "paths with different transfers or stacks join"
        );
        // A map entry past the table, a row outside the routine, and a jump
        // to the row itself: nop for add rcx,r10.
        for change in [(92, &[2][..]), (84, &[0, 0x20]), (47, &[0x90, 0x90, 0x90])] {
            assert_eq!(
                exits(&[change]).unwrap_err(),
                "unsupported indirect jump",
                "{change:?}"
            );
        }
        // A store through a pointer is refused in a loop too: mov [rcx],eax
        // for inc edi.
        assert_eq!(
            exits(&[(52, &[0x89, 0x01])]).unwrap_err(),
            "the routine writes memory outside its own frame"
        );
    }

    #[test]
    fn a_breakpoint_after_a_call_ends_the_path_as_a_trap() {
        // sub rsp,0x28; call 0x2000; int3
        let explored = run(&[0x48, 0x83, 0xec, 0x28, 0xe8, 0xf7, 0x0f, 0x00, 0x00, 0xcc]).unwrap();
        assert_eq!(explored.paths[0].exit, Exit::Trap);
        assert_eq!(
            explored.paths[0].transfers[0].target,
            Target::Direct(0x2000)
        );
    }
}
