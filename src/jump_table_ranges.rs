//! PE x64 dispatch tables whose bound and base reach the jump over any path
//! of the function, not only from a comparison right in front of it.
//!
//! The other readers want one shape: `cmp`, `ja`, and the dispatch in the
//! block behind it. MSVC also writes
//!
//! * `cmp eax, 5`, `je case5`, `ja default`, with the dispatch behind the
//!   second branch;
//! * one bounds check in front of a test that picks one of two tables, or a
//!   second table over the same selector inside a case of the first;
//! * a loop whose cases check the next value themselves and jump back to the
//!   dispatch, with the image base loaded once in front of the loop.
//!
//! So this reader follows, over the whole graph, the most each register can
//! hold ([`Value`]). A conditional branch behind a comparison lowers it on the
//! edge where the comparison says so, and a block with several predecessors
//! takes the largest value of any of them. At an unresolved jump the
//! instructions of its block then say which table it reads and which register
//! picks the row, and the register's bound says how many rows there are.
//!
//! A bound counts only when a comparison, a mask or a constant gave it: a
//! byte's own 255 is no evidence that a table has 256 rows. Every row must
//! lead into the function, outside the table and between instructions, or
//! nothing is recovered.
//!
//! The facts hold for the graph they were computed on. A case found later may
//! come back with a larger value, so the caller infers the table again on the
//! graph it completes (`analysis::refine`), and takes the larger table or
//! none. Code entered from outside the graph's edges (a call into the middle
//! of the function) starts with nothing known.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use iced_x86::{
    Code, ConditionCode, FlowControl, Instruction, InstructionInfoFactory, Mnemonic, OpAccess,
    OpKind, Register,
};

use super::general::{MAX_ENTRIES, REGISTER_NAMES, gpr, preserved, register_is_high_byte};
use super::{
    Dispatch, IndexRemapEvidence, JumpTableEntry, JumpTableEvidence, SelectorProof, decode_any,
};
use crate::analysis::{Block, FunctionGraph, InstructionRecord};
use crate::image::Image;

/// Visits of a block after which a bound that still grows is given up. Only
/// a counting loop without a check does that.
const MAX_GROWING_VISITS: usize = 6;
/// Largest graph the facts are computed for, in blocks.
const MAX_BLOCKS: usize = 16 * 1024;

/// What bits 63:32 of a register hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Upper {
    Zero,
    /// Copies of bit 31.
    Sign,
    Any,
}

/// What a general-purpose register can hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Value {
    /// An address `lea reg, [rip + disp]` made. `assumed`: a call was relied
    /// on to keep the register.
    Address { address: u64, assumed: bool },
    /// Bits 31:0 are at most `low`. `checked`: a comparison, a mask or a
    /// constant says so, and not the width of what was read.
    Number {
        low: u32,
        upper: Upper,
        checked: bool,
        assumed: bool,
    },
}

const UNKNOWN: Value = Value::Number {
    low: u32::MAX,
    upper: Upper::Any,
    checked: false,
    assumed: false,
};

impl Value {
    fn number(low: u32, upper: Upper, checked: bool, assumed: bool) -> Self {
        // The sign extension of a value below 2^31 is its zero extension.
        let upper = match upper {
            Upper::Sign if low <= i32::MAX as u32 => Upper::Zero,
            upper => upper,
        };
        if low == u32::MAX && upper == Upper::Any {
            return UNKNOWN;
        }
        Self::Number {
            low,
            upper,
            checked: checked && low != u32::MAX,
            assumed,
        }
    }

    /// A 32-bit result nothing is known of but its width.
    fn narrow() -> Self {
        Self::number(u32::MAX, Upper::Zero, false, false)
    }

    fn meet(self, other: Self) -> Self {
        match (self, other) {
            (
                Self::Address {
                    address,
                    assumed: a,
                },
                Self::Address {
                    address: same,
                    assumed: b,
                },
            ) if address == same => Self::Address {
                address,
                assumed: a || b,
            },
            (
                Self::Number {
                    low: a,
                    upper: x,
                    checked: c,
                    assumed: f,
                },
                Self::Number {
                    low: b,
                    upper: y,
                    checked: d,
                    assumed: g,
                },
            ) => {
                let upper = match (x, y) {
                    (x, y) if x == y => x,
                    // Below 2^31 the two say the same, else neither holds.
                    (Upper::Zero, Upper::Sign) if a <= i32::MAX as u32 => Upper::Sign,
                    (Upper::Sign, Upper::Zero) if b <= i32::MAX as u32 => Upper::Sign,
                    _ => Upper::Any,
                };
                Self::number(a.max(b), upper, c && d, f || g)
            }
            _ => UNKNOWN,
        }
    }

    fn assume(self) -> Self {
        match self {
            Self::Address { address, .. } => Self::Address {
                address,
                assumed: true,
            },
            UNKNOWN => UNKNOWN,
            Self::Number {
                low,
                upper,
                checked,
                ..
            } => Self::Number {
                low,
                upper,
                checked,
                assumed: true,
            },
        }
    }
}

/// The last comparison, as long as nothing changed the flags or the register.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Comparison {
    register: usize,
    /// The whole register was compared, not its low half.
    wide: bool,
    /// The register was compared with a value of at most this.
    with: u32,
    /// With exactly that value.
    exact: bool,
    /// A branch behind it ruled out that the two are equal (`cmp eax, 5`,
    /// `je`, `ja`).
    differs: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct State {
    registers: [Value; 16],
    flags: Option<Comparison>,
}

const NOTHING: State = State {
    registers: [UNKNOWN; 16],
    flags: None,
};

impl State {
    fn meet(&self, other: &Self) -> Self {
        Self {
            registers: std::array::from_fn(|at| self.registers[at].meet(other.registers[at])),
            flags: self.flags.filter(|_| self.flags == other.flags),
        }
    }

    fn value(&self, register: Register) -> Value {
        gpr(register).map_or(UNKNOWN, |at| self.registers[at])
    }

    /// The most an operand register holds in the width it is read at.
    fn read(&self, register: Register) -> Value {
        let Value::Number {
            low,
            checked,
            assumed,
            ..
        } = self.value(register)
        else {
            // An address read whole is itself; a part of it is anything.
            return if register.size() == 8 {
                self.value(register)
            } else {
                Value::number(width_limit(register), Upper::Zero, false, false)
            };
        };
        if register.size() == 8 {
            return self.value(register);
        }
        let limit = width_limit(register);
        if register_is_high_byte(register) || low > limit {
            return Value::number(limit, Upper::Zero, false, false);
        }
        Value::number(low, Upper::Zero, checked, assumed)
    }

    /// The state behind a conditional branch, on the edge where `condition`
    /// holds.
    fn on_edge(mut self, condition: ConditionCode) -> Self {
        let Some(Comparison {
            register,
            wide,
            with,
            exact,
            differs,
        }) = self.flags
        else {
            return self;
        };
        let Value::Number {
            low,
            upper,
            checked,
            assumed,
        } = self.registers[register]
        else {
            return self;
        };
        if exact
            && condition == ConditionCode::ne
            && let Some(flags) = &mut self.flags
        {
            flags.differs = true;
        }
        let limit = match condition {
            ConditionCode::be if differs => with.checked_sub(1),
            ConditionCode::be | ConditionCode::e => Some(with),
            // Below 0 there is nothing: the edge is not taken.
            ConditionCode::b => with.checked_sub(1),
            // The largest value itself is ruled out.
            ConditionCode::ne if exact && low == with && (!wide || upper == Upper::Zero) => {
                with.checked_sub(1)
            }
            _ => None,
        };
        let Some(limit) = limit else {
            return self;
        };
        let upper = if wide { Upper::Zero } else { upper };
        self.registers[register] = if limit < low || (limit == low && !checked) {
            Value::number(limit, upper, true, assumed)
        } else {
            Value::number(low, upper, checked, assumed)
        };
        self
    }
}

fn width_limit(register: Register) -> u32 {
    match register.size() {
        1 => 0xff,
        2 => 0xffff,
        _ => u32::MAX,
    }
}

/// What a dispatch block makes of the table, beside what registers hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Loaded {
    /// A byte of the map at this address, for the row.
    Mapped { map: u64, selector: Selector },
    Row {
        table: u64,
        bytes: u8,
        signed: bool,
        map: Option<u64>,
        selector: Selector,
    },
    Target {
        table: u64,
        base: u64,
        signed: bool,
        map: Option<u64>,
        selector: Selector,
        assumed: Option<usize>,
    },
}

/// The register that picks the row, with the most it holds there.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Selector {
    register: usize,
    most: u32,
    assumed: bool,
    /// The register that holds the table's base, if a call kept it.
    base_assumed: Option<usize>,
}

pub(super) struct Facts {
    entry: BTreeMap<u64, State>,
    /// Another jump of the function reads a table and stays unresolved.
    open_tables: BTreeSet<u64>,
}

thread_local! {
    static INFO: std::cell::RefCell<InstructionInfoFactory> =
        std::cell::RefCell::new(InstructionInfoFactory::new());
}

impl Facts {
    /// `None` for a graph that is entered in the middle of an instruction or
    /// is too large.
    fn compute(graph: &FunctionGraph) -> Option<Self> {
        if graph.blocks.len() > MAX_BLOCKS {
            return None;
        }
        let blocks: BTreeMap<u64, &Block> = graph
            .blocks
            .iter()
            .map(|block| (block.start, block))
            .collect();
        let mut entry: BTreeMap<u64, State> = BTreeMap::new();
        let mut work = BTreeSet::new();
        let mut reached: BTreeSet<u64> = BTreeSet::new();
        for block in &graph.blocks {
            reached.extend(block.successors.iter().copied());
        }
        let called = graph.call_targets.iter().copied();
        let mut roots = vec![graph.entry];
        for target in called.filter(|&target| target != graph.entry) {
            let Some((&start, block)) = blocks.range(..=target).next_back() else {
                continue;
            };
            let end = block
                .instructions
                .last()
                .map_or(start, |last| last.address + u64::from(last.size));
            if start == target {
                roots.push(target);
            } else if target < end {
                return None;
            }
        }
        roots.extend(blocks.keys().filter(|start| !reached.contains(start)));
        for root in roots {
            entry.insert(root, NOTHING);
            work.insert(root);
        }
        let mut visits: BTreeMap<u64, usize> = BTreeMap::new();
        while let Some(start) = work.pop_first() {
            let Some(block) = blocks.get(&start) else {
                continue;
            };
            let mut state = entry[&start];
            for record in &block.instructions {
                transfer(record, &mut state);
            }
            let branch = block
                .instructions
                .last()
                .and_then(decode_any)
                .filter(|last| last.flow_control() == FlowControl::ConditionalBranch);
            for &successor in &block.successors {
                let incoming = match &branch {
                    // Both edges to one place say nothing.
                    Some(branch) if branch.near_branch_target() == branch.next_ip() => state,
                    Some(branch) if successor == branch.near_branch_target() => {
                        state.on_edge(branch.condition_code())
                    }
                    Some(branch) if successor == branch.next_ip() => {
                        state.on_edge(opposite(branch.condition_code()))
                    }
                    _ => state,
                };
                let merged = match entry.get(&successor) {
                    None => incoming,
                    Some(known) => {
                        let mut merged = known.meet(&incoming);
                        let count = visits.entry(successor).or_default();
                        if merged != *known {
                            *count += 1;
                        }
                        if *count > MAX_GROWING_VISITS {
                            give_up_growth(known, &mut merged);
                        }
                        merged
                    }
                };
                if entry.get(&successor) != Some(&merged) {
                    entry.insert(successor, merged);
                    work.insert(successor);
                }
            }
        }
        let open_tables = graph
            .blocks
            .iter()
            .filter(|block| unresolved_jump(block).is_some() && loads_a_row(block))
            .map(|block| block.start)
            .collect();
        Some(Self { entry, open_tables })
    }
}

/// A bound that grew once more grows without end as far as this reader looks.
fn give_up_growth(known: &State, merged: &mut State) {
    for (new, old) in merged.registers.iter_mut().zip(&known.registers) {
        if let (
            Value::Number {
                low,
                upper,
                assumed,
                ..
            },
            Value::Number { low: before, .. },
        ) = (*new, *old)
            && low != before
        {
            *new = Value::number(u32::MAX, upper, false, assumed);
        }
    }
}

fn opposite(condition: ConditionCode) -> ConditionCode {
    match condition {
        ConditionCode::a => ConditionCode::be,
        ConditionCode::be => ConditionCode::a,
        ConditionCode::ae => ConditionCode::b,
        ConditionCode::b => ConditionCode::ae,
        ConditionCode::e => ConditionCode::ne,
        ConditionCode::ne => ConditionCode::e,
        // The signed and the other conditions say nothing here.
        _ => ConditionCode::None,
    }
}

fn unresolved_jump(block: &Block) -> Option<&InstructionRecord> {
    block
        .instructions
        .last()
        .filter(|last| last.flow == "indirect_branch" && last.jump_table.is_none())
}

/// Whether the block reads memory the way a table's row is read.
fn loads_a_row(block: &Block) -> bool {
    block
        .instructions
        .iter()
        .rev()
        .take(super::MAX_DISPATCH_INSTRUCTIONS)
        .filter_map(decode_any)
        .any(|instruction| {
            instruction.memory_index() != Register::None
                && matches!(instruction.memory_index_scale(), 4 | 8)
        })
}

fn transfer(record: &InstructionRecord, state: &mut State) {
    if matches!(record.flow.as_str(), "call" | "indirect_call") {
        for (at, value) in state.registers.iter_mut().enumerate() {
            *value = if preserved("pe", at) {
                value.assume()
            } else {
                UNKNOWN
            };
        }
        state.flags = None;
        return;
    }
    let Some(instruction) = decode_any(record) else {
        *state = NOTHING;
        return;
    };
    let result = written(&instruction, state);
    let flags = compared(&instruction, state);
    INFO.with_borrow_mut(|factory| {
        for used in factory.info(&instruction).used_registers() {
            if matches!(
                used.access(),
                OpAccess::Read | OpAccess::CondRead | OpAccess::None
            ) {
                continue;
            }
            let Some(at) = gpr(used.register()) else {
                continue;
            };
            let own = instruction.op_count() > 0
                && instruction.op0_kind() == OpKind::Register
                && gpr(instruction.op0_register()) == Some(at);
            let implied = matches!(instruction.code(), Code::Cdqe) && at == 0;
            state.registers[at] = match result {
                Some(value) if own || implied => value,
                // A 32-bit destination clears the upper half.
                _ if own && instruction.op0_register().size() == 4 => Value::narrow(),
                _ => UNKNOWN,
            };
            if state.flags.is_some_and(|flags| flags.register == at) {
                state.flags = None;
            }
        }
    });
    if flags.is_some() {
        state.flags = flags;
    } else if instruction.rflags_modified() != 0 {
        state.flags = None;
    }
}

/// The comparison `cmp` leaves in the flags.
fn compared(instruction: &Instruction, state: &State) -> Option<Comparison> {
    if instruction.mnemonic() != Mnemonic::Cmp || instruction.op0_kind() != OpKind::Register {
        return None;
    }
    let register = instruction.op0_register();
    let at = gpr(register)?;
    let wide = register.size() == 8;
    // A byte or a word is the register only when nothing stands above it.
    if register.size() < 4 {
        let whole = matches!(state.registers[at], Value::Number { low, .. }
            if low <= width_limit(register));
        if register_is_high_byte(register) || !whole {
            return None;
        }
    }
    let (with, exact) = if instruction.op1_kind() == OpKind::Register {
        let Value::Number { low, upper, .. } = state.read(instruction.op1_register()) else {
            return None;
        };
        if wide && upper != Upper::Zero {
            return None;
        }
        (low, false)
    } else {
        (immediate(instruction, register.size())?, true)
    };
    Some(Comparison {
        register: at,
        wide,
        with,
        exact,
        differs: false,
    })
}

/// The immediate operand as an unsigned value of `size` bytes, below 2^32.
fn immediate(instruction: &Instruction, size: usize) -> Option<u32> {
    let value = match instruction.op1_kind() {
        OpKind::Immediate8
        | OpKind::Immediate16
        | OpKind::Immediate32
        | OpKind::Immediate64
        | OpKind::Immediate8to16
        | OpKind::Immediate8to32
        | OpKind::Immediate8to64
        | OpKind::Immediate32to64 => instruction.immediate(1),
        _ => return None,
    };
    let value = match size {
        1 => value & 0xff,
        2 => value & 0xffff,
        4 => value & 0xffff_ffff,
        _ => value,
    };
    u32::try_from(value).ok()
}

/// What the instruction leaves in its register destination, when that says
/// more than the destination's width.
fn written(instruction: &Instruction, state: &State) -> Option<Value> {
    if instruction.code() == Code::Cdqe {
        return Some(extended(state.read(Register::EAX)));
    }
    if instruction.op_count() == 0 || instruction.op0_kind() != OpKind::Register {
        return None;
    }
    let to = instruction.op0_register();
    let size = to.size();
    if size < 4 {
        return None;
    }
    let register_source = instruction.op1_kind() == OpKind::Register;
    let constant = |value: u64| {
        let value = if size == 4 {
            value & 0xffff_ffff
        } else {
            value
        };
        u32::try_from(value)
            .ok()
            .map(|low| Value::number(low, Upper::Zero, true, false))
    };
    // The low half and whether the upper is zero, of a number.
    let whole = |value: Value| match value {
        Value::Number {
            low,
            upper: Upper::Zero,
            checked,
            assumed,
        } => Some((low, checked, assumed)),
        _ => None,
    };
    match instruction.mnemonic() {
        Mnemonic::Mov if register_source => Some(state.read(instruction.op1_register())),
        Mnemonic::Mov if instruction.op1_kind() != OpKind::Memory => {
            constant(instruction.immediate(1))
        }
        Mnemonic::Movzx => Some(if register_source {
            state.read(instruction.op1_register())
        } else {
            let limit = match instruction.memory_size().size() {
                1 => 0xff,
                _ => 0xffff,
            };
            Value::number(limit, Upper::Zero, false, false)
        }),
        Mnemonic::Movsxd | Mnemonic::Movsx => {
            let from = if register_source {
                state.read(instruction.op1_register())
            } else {
                UNKNOWN
            };
            let bits = if register_source {
                8 * instruction.op1_register().size()
            } else {
                8 * instruction.memory_size().size()
            };
            let Value::Number {
                low,
                checked,
                assumed,
                ..
            } = from
            else {
                return None;
            };
            let positive = low < 1 << (bits - 1);
            Some(match (positive, size) {
                (true, _) => Value::number(low, Upper::Zero, checked, assumed),
                (false, 8) => Value::number(u32::MAX, Upper::Sign, false, false),
                (false, _) => Value::narrow(),
            })
        }
        Mnemonic::Lea if instruction.is_ip_rel_memory_operand() => {
            (size == 8).then(|| Value::Address {
                address: instruction.ip_rel_memory_address(),
                assumed: false,
            })
        }
        Mnemonic::Lea if instruction.memory_index() == Register::None => {
            let base = instruction.memory_base();
            if base.size() != 8 {
                return None;
            }
            let by = instruction.memory_displacement64();
            match state.value(base) {
                Value::Address { address, assumed } if size == 8 => Some(Value::Address {
                    address: address.wrapping_add(by),
                    assumed,
                }),
                value => {
                    // Only a sum that cannot wrap keeps the order.
                    let (low, checked, assumed) = if size == 8 {
                        whole(value)?
                    } else if let Value::Number {
                        low,
                        checked,
                        assumed,
                        ..
                    } = value
                    {
                        (low, checked, assumed)
                    } else {
                        return None;
                    };
                    let sum = low.checked_add(u32::try_from(by).ok()?)?;
                    Some(Value::number(sum, Upper::Zero, checked, assumed))
                }
            }
        }
        Mnemonic::Xor | Mnemonic::Sub if register_source && instruction.op1_register() == to => {
            constant(0)
        }
        Mnemonic::And if !register_source && instruction.op1_kind() != OpKind::Memory => {
            let mask = instruction.immediate(1);
            let mask = if size == 4 { mask & 0xffff_ffff } else { mask };
            let value = state.value(to);
            let (low, checked, assumed, upper) = match value {
                Value::Number {
                    low,
                    upper,
                    checked,
                    assumed,
                } => (low, checked, assumed, upper),
                Value::Address { .. } => (u32::MAX, false, false, Upper::Any),
            };
            Some(match u32::try_from(mask) {
                Ok(mask) if mask < low => Value::number(mask, Upper::Zero, true, assumed),
                Ok(_) => Value::number(low, Upper::Zero, checked, assumed),
                // The mask keeps high bits: only a zero upper half stays.
                Err(_) if upper == Upper::Zero => Value::number(low, Upper::Zero, checked, assumed),
                Err(_) => Value::number(low, Upper::Any, checked, assumed),
            })
        }
        Mnemonic::Shr if instruction.op1_kind() == OpKind::Immediate8 => {
            let by = u32::from(instruction.immediate8()) & if size == 8 { 63 } else { 31 };
            let (low, checked, assumed) = if size == 8 {
                whole(state.value(to))?
            } else if let Value::Number {
                low,
                checked,
                assumed,
                ..
            } = state.value(to)
            {
                (low, checked, assumed)
            } else {
                return None;
            };
            Some(Value::number(
                low.checked_shr(by).unwrap_or(0),
                Upper::Zero,
                checked,
                assumed,
            ))
        }
        Mnemonic::Add | Mnemonic::Inc => {
            let by = if instruction.mnemonic() == Mnemonic::Inc {
                1
            } else if register_source || instruction.op1_kind() == OpKind::Memory {
                return None;
            } else {
                immediate(instruction, size)?
            };
            let (low, checked, assumed) = whole(state.read(to))?;
            let sum = low.checked_add(by)?;
            Some(Value::number(sum, Upper::Zero, checked, assumed))
        }
        _ => None,
    }
}

/// CDQE and MOVSXD of a 32-bit value.
fn extended(value: Value) -> Value {
    match value {
        Value::Number {
            low,
            checked,
            assumed,
            ..
        } => Value::number(low, Upper::Sign, checked, assumed),
        Value::Address { .. } => Value::number(u32::MAX, Upper::Sign, false, false),
    }
}

/// The tables of the jumps that no other reader resolved, or whose table of
/// another reader the graph does not hold.
pub(super) fn infer(image: &Image, graph: &FunctionGraph, others: &[Dispatch]) -> Vec<Dispatch> {
    if image.info.format != "pe" {
        return Vec::new();
    }
    // The jumps to look at: unresolved in this graph, or resolved by a table
    // that has to be found again, this reader's or one the others lost.
    let lost = |jump: u64| !others.iter().any(|table| table.jump_address == jump);
    let wanted: Vec<&Block> = graph
        .blocks
        .iter()
        .filter(|block| {
            let Some(last) = block.instructions.last() else {
                return false;
            };
            last.flow == "indirect_branch"
                && match &last.jump_table {
                    Some(table) => {
                        lost(last.address)
                            || matches!(table.selector_proof, Some(SelectorProof::Tracked { .. }))
                    }
                    None => loads_a_row(block),
                }
        })
        .collect();
    if wanted.is_empty() {
        return Vec::new();
    }
    let Some(facts) = Facts::compute(graph) else {
        return Vec::new();
    };
    wanted
        .into_iter()
        .filter_map(|block| table(image, graph, &facts, block))
        .collect()
}

/// The code of the function that holds `address`: its unwind rows, or for a
/// function without one (a leaf keeps no frame) the room between the rows
/// around it. The graph may have followed a jump into another function, whose
/// tables stay in that one.
fn extent(image: &Image, address: u64) -> Option<Range<u64>> {
    let cover = image.pe_x64_handler_cover()?;
    let row = |at: u64| cover.cover.range(at);
    let Some((mut start, mut end)) = row(address) else {
        let extents = image.code_extents();
        let next = *extents.range(address.checked_add(1)?..).next()?.0;
        let (&before, end) = extents.range(..=address).next_back()?;
        let start = end.map_or(before, |end| end.max(before));
        return (start <= address).then_some(start..next);
    };
    // The compiler splits the row where the frame changes. The rows that
    // continue it right behind are the same function.
    while cover.continuing.contains(&start)
        && let Some((before, up_to)) = row(start.checked_sub(1)?)
        && up_to == start
    {
        start = before;
    }
    while cover.continuing.contains(&end)
        && let Some((next, up_to)) = row(end)
        && next == end
    {
        end = up_to;
    }
    Some(start..end)
}

fn table(image: &Image, graph: &FunctionGraph, facts: &Facts, block: &Block) -> Option<Dispatch> {
    let [before @ .., last] = block.instructions.as_slice() else {
        return None;
    };
    let extent = extent(image, last.address)?;
    let mut state = *facts.entry.get(&block.start)?;
    let mut loaded: [Option<Loaded>; 16] = [None; 16];
    for record in before {
        let instruction = decode_any(record)?;
        let made = load(&instruction, &state, &loaded);
        transfer(record, &mut state);
        INFO.with_borrow_mut(|factory| {
            for used in factory.info(&instruction).used_registers() {
                if !matches!(
                    used.access(),
                    OpAccess::Read | OpAccess::CondRead | OpAccess::None
                ) && let Some(at) = gpr(used.register())
                {
                    loaded[at] = None;
                }
            }
        });
        if matches!(record.flow.as_str(), "call" | "indirect_call") {
            loaded = [None; 16];
        }
        if let Some((at, made)) = made {
            loaded[at] = Some(made);
        }
    }
    let jump = super::decode_jump(last)?;
    if jump.code() != Code::Jmp_rm64 {
        return None;
    }
    let (table, bytes, signed, base, map, selector, base_assumed) = match jump.op0_kind() {
        OpKind::Register => match loaded[gpr(jump.op0_register())?]? {
            Loaded::Target {
                table,
                base,
                signed,
                map,
                selector,
                assumed,
            } => (table, 4, signed, Some(base), map, selector, assumed),
            Loaded::Row {
                table,
                bytes: 8,
                map,
                selector,
                ..
            } => (table, 8, false, None, map, selector, None),
            _ => return None,
        },
        OpKind::Memory => {
            let (table, scale, map, selector) = place(&jump, &state, &loaded)?;
            if scale != 8 || jump.memory_size().size() != 8 {
                return None;
            }
            (table, 8, false, None, map, selector, None)
        }
        _ => return None,
    };
    let width = usize::from(bytes as u8);
    let count = u64::from(selector.most) + 1;
    if !(2..=MAX_ENTRIES).contains(&count) || table % width as u64 != 0 {
        return None;
    }
    let remap = match map {
        Some(map) if width == 4 => Some(super::remap::read(image, map, count, table)?),
        Some(_) => return None,
        None => None,
    };
    let (file_offset, rows) = match &remap {
        Some(remap) => (remap.target_file_offset, remap.target_rows.clone()),
        None => image
            .read_static_dispatch_table(table, count as usize * width)
            .ok()?,
    };
    let data = [
        table..table.checked_add(rows.len() as u64)?,
        map.map_or(0..0, |map| map..map.saturating_add(count)),
    ];
    let jump_range = jump.ip()..jump.next_ip();
    let mut entries = Vec::with_capacity(count as usize);
    for index in 0..count as usize {
        let slot = remap
            .as_ref()
            .map_or(index, |remap| usize::from(remap.remap_bytes[index]));
        let row = rows.get(slot * width..(slot + 1) * width)?;
        let target_address = match base {
            Some(base) => {
                let word = u32::from_le_bytes(row.try_into().ok()?);
                if signed {
                    base.checked_add_signed(i64::from(word as i32))?
                } else {
                    base.checked_add(u64::from(word))?
                }
            }
            None => u64::from_le_bytes(row.try_into().ok()?),
        };
        if !extent.contains(&target_address)
            || jump_range.contains(&target_address)
            || data.iter().any(|data| data.contains(&target_address))
            || !image.is_executable_address(target_address)
            || super::unguarded::inside_instruction(graph, target_address)
        {
            return None;
        }
        let offset = (slot * width) as u64;
        entries.push(JumpTableEntry {
            index: index as u32,
            entry_address: table.checked_add(offset)?,
            file_offset: file_offset.checked_add(offset)?,
            bytes: crate::analysis::hex(row),
            target_address,
        });
    }
    let mut kept: Vec<usize> = [selector.base_assumed, base_assumed]
        .into_iter()
        .flatten()
        .collect();
    if selector.assumed {
        kept.push(selector.register);
    }
    kept.sort_unstable();
    kept.dedup();
    let mut assumptions: Vec<String> = kept
        .into_iter()
        .map(|at| {
            format!(
                "{} keeps its value across a call, as the Microsoft x64 calling convention requires",
                REGISTER_NAMES[at]
            )
        })
        .collect();
    if facts.open_tables.iter().any(|&start| start != block.start) {
        assumptions.push(
            "no unresolved jump of this function comes here with another selector".to_owned(),
        );
    }
    Some(Dispatch {
        jump_address: jump.ip(),
        // Every edge into the block is part of the facts. Only the jump
        // itself may not be entered in its middle.
        protected_start: jump.ip().checked_add(1)?,
        compare_address: jump.ip(),
        evidence: JumpTableEvidence {
            encoding: super::general::table_encoding(bytes as u8, signed, base, table).to_owned(),
            selector: REGISTER_NAMES[selector.register].to_owned(),
            guard_address: jump.ip(),
            alternate_guard_address: None,
            reentry_guards: Vec::new(),
            default_address: None,
            table_address: table,
            table_file_offset: file_offset,
            target_base: base.filter(|base| *base != table),
            index_remap: map.zip(remap).map(|(address, remap)| IndexRemapEvidence {
                address,
                file_offset: remap.remap_file_offset,
                bytes: crate::analysis::hex(&remap.remap_bytes),
            }),
            selector_proof: Some(SelectorProof::Tracked {
                upper_bound: selector.most,
            }),
            entries,
            assumptions,
        },
    })
}

/// The table and the row's size a memory operand names, with the byte map
/// and the register that pick the row.
fn place(
    instruction: &Instruction,
    state: &State,
    loaded: &[Option<Loaded>; 16],
) -> Option<(u64, u32, Option<u64>, Selector)> {
    if instruction.is_ip_rel_memory_operand()
        || !matches!(instruction.segment_prefix(), Register::None | Register::DS)
    {
        return None;
    }
    let scale = instruction.memory_index_scale();
    let (base, index) = (instruction.memory_base(), instruction.memory_index());
    let ordered = [(base, index), (index, base)];
    ordered[..if scale == 1 { 2 } else { 1 }]
        .iter()
        .find_map(|&(base, index)| {
            if index.size() != 8 {
                return None;
            }
            let (address, base_assumed) = match base {
                Register::None => (0, None),
                base if base.size() == 8 => match state.value(base) {
                    Value::Address { address, assumed } => (address, gpr(base).filter(|_| assumed)),
                    Value::Number { .. } => return None,
                },
                _ => return None,
            };
            let at = gpr(index)?;
            let table = address.wrapping_add(instruction.memory_displacement64());
            if let Some(Loaded::Mapped { map, selector }) = loaded[at] {
                return Some((table, scale, Some(map), selector));
            }
            match state.registers[at] {
                Value::Number {
                    low,
                    upper: Upper::Zero,
                    checked: true,
                    assumed,
                } => Some((
                    table,
                    scale,
                    None,
                    Selector {
                        register: at,
                        most: low,
                        assumed,
                        base_assumed,
                    },
                )),
                _ => None,
            }
        })
}

/// What the instruction makes of the table, and in which register.
fn load(
    instruction: &Instruction,
    state: &State,
    loaded: &[Option<Loaded>; 16],
) -> Option<(usize, Loaded)> {
    if instruction.op_count() < 2 || instruction.op0_kind() != OpKind::Register {
        return None;
    }
    let to = gpr(instruction.op0_register())?;
    let from = |register: Register| gpr(register).and_then(|at| loaded[at]);
    let made = match instruction.code() {
        Code::Movzx_r32_rm8 if instruction.op1_kind() == OpKind::Memory => {
            let (map, 1, None, selector) = place(instruction, state, loaded)? else {
                return None;
            };
            Loaded::Mapped { map, selector }
        }
        Code::Mov_r32_rm32 | Code::Movsxd_r64_rm32 | Code::Mov_r64_rm64
            if instruction.op1_kind() == OpKind::Memory =>
        {
            let (table, scale, map, selector) = place(instruction, state, loaded)?;
            let bytes = if instruction.code() == Code::Mov_r64_rm64 {
                8
            } else {
                4
            };
            if scale != u32::from(bytes) {
                return None;
            }
            Loaded::Row {
                table,
                bytes,
                signed: instruction.code() == Code::Movsxd_r64_rm32,
                map,
                selector,
            }
        }
        Code::Mov_r64_rm64 | Code::Mov_rm64_r64 if instruction.op1_kind() == OpKind::Register => {
            from(instruction.op1_register())?
        }
        Code::Add_r64_rm64 | Code::Add_rm64_r64 if instruction.op1_kind() == OpKind::Register => {
            let (to, with) = (instruction.op0_register(), instruction.op1_register());
            let sum = |row: Register, base: Register| {
                let Some(Loaded::Row {
                    table,
                    bytes: 4,
                    signed,
                    map,
                    selector,
                }) = from(row)
                else {
                    return None;
                };
                let Value::Address { address, assumed } = state.value(base) else {
                    return None;
                };
                Some(Loaded::Target {
                    table,
                    base: address,
                    signed,
                    map,
                    selector,
                    assumed: gpr(base).filter(|_| assumed),
                })
            };
            sum(to, with).or_else(|| sum(with, to))?
        }
        _ => return None,
    };
    Some((to, made))
}

#[cfg(test)]
mod tests {
    use crate::analysis::pe_noreturn_closure_tests::image_of;
    use crate::analysis::{AnalysisProfile, FunctionGraph, Limits, analyze_function_with_profile};
    use crate::image::Image;
    use crate::jump_table::{JumpTableEvidence, SelectorProof};
    use crate::strings::fixtures;

    const BASE: u64 = 0x1_4000_0000;
    const ENTRY: u64 = BASE + 0x1000;
    /// The offset of the table in the code of every function here.
    const TABLE: usize = 0x60;

    /// `code` at `ENTRY`, `mov eax, <offset>; ret` at each offset of `cases`,
    /// and image-relative `rows` to offsets of the code at `TABLE`. Traps fill
    /// the room between.
    fn function(code: &[u8], cases: &[usize], rows: &[u32]) -> Vec<u8> {
        let mut text = vec![0xcc_u8; TABLE + 4 * rows.len().max(8)];
        text[..code.len()].copy_from_slice(code);
        for &case in cases {
            text[case..case + 6].copy_from_slice(&[0xb8, case as u8, 0, 0, 0, 0xc3]);
        }
        for (index, row) in rows.iter().enumerate() {
            text[TABLE + 4 * index..][..4].copy_from_slice(&(0x1000 + row).to_le_bytes());
        }
        text
    }

    fn graph(text: &[u8], profile: AnalysisProfile, name: &str) -> anyhow::Result<FunctionGraph> {
        let rows = [(0x1000, 0x1000 + text.len() as u32)];
        let bytes = image_of(text, &rows, None, "KERNEL32.dll", "ExitProcess");
        let scratch = fixtures::Scratch::new(name);
        let image = Image::open(&fixtures::write(&scratch.0, &bytes))?;
        let limits = Limits {
            max_instructions: 256,
            max_blocks: 64,
        };
        analyze_function_with_profile(&image, ENTRY, limits, profile, None)
    }

    fn table(graph: &FunctionGraph, jump: u64) -> Option<&JumpTableEvidence> {
        graph
            .blocks
            .iter()
            .filter_map(|block| block.instructions.last())
            .find(|last| last.address == ENTRY + jump)
            .expect("the jump is reached")
            .jump_table
            .as_deref()
    }

    fn rows(table: &JumpTableEvidence) -> Vec<u64> {
        let entries = table.entries.iter();
        entries.map(|row| row.target_address - ENTRY).collect()
    }

    fn text(graph: &FunctionGraph) -> String {
        let context = crate::decompile::pipeline::Context::current();
        crate::decompile::pipeline::run(graph, &context)
            .decompilation
            .text()
    }

    /// `cmp ecx, 3; je 0x40; ja 0x48`, and the dispatch behind both.
    const TWO_BRANCHES: [u8; 28] = [
        0x83, 0xf9, 0x03, // 0x00 cmp ecx, 3
        0x74, 0x3b, // 0x03 je 0x40
        0x77, 0x41, // 0x05 ja 0x48
        0x8b, 0xc1, // 0x07 mov eax, ecx
        0x48, 0x8d, 0x15, 0xf0, 0xef, 0xff, 0xff, // 0x09 lea rdx, [image base]
        0x8b, 0x8c, 0x82, 0x60, 0x10, 0x00, 0x00, // 0x10 mov ecx, [rdx + rax*4 + 0x1060]
        0x48, 0x03, 0xca, // 0x17 add rcx, rdx
        0xff, 0xe1, // 0x1a jmp rcx
    ];
    const CASES: [usize; 5] = [0x28, 0x30, 0x38, 0x40, 0x48];

    /// The branch on equality takes the bound's own value out, so the table
    /// has one row less than the comparison admits: what stands behind it is
    /// not read.
    #[test]
    fn a_table_behind_two_branches_of_one_comparison_is_read() -> anyhow::Result<()> {
        let code = function(&TWO_BRANCHES, &CASES, &[0x28, 0x30, 0x38]);
        let found = graph(&code, AnalysisProfile::Current, "ranges-two-branches")?;
        let read = table(&found, 0x1a).expect("the table is read");
        assert_eq!(rows(read), [0x28, 0x30, 0x38]);
        assert_eq!(
            read.selector_proof,
            Some(SelectorProof::Tracked { upper_bound: 2 })
        );
        assert!(read.assumptions.is_empty(), "{:?}", read.assumptions);
        let shown = text(&found);
        assert!(shown.contains("switch ("), "{shown}");
        for case in ["case 0:", "case 1:", "case 2:"] {
            assert!(shown.contains(case), "{case} {shown}");
        }
        assert!(!shown.contains("case 3:"), "{shown}");
        // Plans of earlier releases keep their graphs.
        for (profile, name) in [
            (AnalysisProfile::PreOutputs026, "ranges-at-026"),
            (AnalysisProfile::PreOutputs027, "ranges-at-027"),
        ] {
            assert!(table(&graph(&code, profile, name)?, 0x1a).is_none());
        }
        Ok(())
    }

    /// Without a check, with a signed one, and with a row that leads out of
    /// the function or between two instructions, the jump stays unresolved.
    #[test]
    fn a_table_without_a_bound_or_with_a_row_elsewhere_is_not_read() -> anyhow::Result<()> {
        let with = |changes: &[(usize, u8)]| {
            let mut code = TWO_BRANCHES;
            for &(at, byte) in changes {
                code[at] = byte;
            }
            code
        };
        let good = [0x28, 0x30, 0x38];
        for (name, code, rows) in [
            // jne in place of ja: larger values come through too.
            ("ranges-no-bound", with(&[(5, 0x75), (6, 0x00)]), good),
            // jg: a negative value passes.
            ("ranges-signed", with(&[(5, 0x7f)]), good),
            ("ranges-outside", TWO_BRANCHES, [0x28, 0x30, 0x800]),
            ("ranges-inside", TWO_BRANCHES, [0x28, 0x30, 0x11]),
        ] {
            let found = graph(
                &function(&code, &CASES, &rows),
                AnalysisProfile::Current,
                name,
            )?;
            assert!(table(&found, 0x1a).is_none(), "{name}");
            assert!(!text(&found).contains("switch ("), "{name}");
        }
        Ok(())
    }

    /// A loop over bytes: `case 0` reads the next one, compares it with
    /// `bound` and goes back to the dispatch by `branch`, past the check in
    /// front of the loop.
    fn looping(bound: u8, branch: u8, rows: &[u32]) -> Vec<u8> {
        let head = [
            0x0f, 0xb6, 0x01, // 0x00 movzx eax, byte ptr [rcx]
            0x83, 0xf8, 0x02, // 0x03 cmp eax, 2
            0x77, 0x40, // 0x06 ja 0x48
            0x48, 0x8d, 0x15, 0xf1, 0xef, 0xff, 0xff, // 0x08 lea rdx, [image base]
            0x48, 0x98, // 0x0f cdqe
            0x44, 0x8b, 0x84, 0x82, 0x60, 0x10, 0x00,
            0x00, // 0x11 mov r8d, [rdx+rax*4+0x1060]
            0x4c, 0x03, 0xc2, // 0x19 add r8, rdx
            0x41, 0xff, 0xe0, // 0x1c jmp r8
        ];
        let mut text = function(&head, &[0x38, 0x40, 0x48, 0x50, 0x58], rows);
        text[0x28..0x34].copy_from_slice(&[
            0x48, 0xff, 0xc1, // inc rcx
            0x0f, 0xb6, 0x01, // movzx eax, byte ptr [rcx]
            0x83, 0xf8, bound, // cmp eax, bound
            branch, 0xdc, // 0x31 to 0x0f
            0xc3, // ret
        ]);
        text
    }

    #[test]
    fn a_case_that_returns_to_the_dispatch_brings_its_own_bound() -> anyhow::Result<()> {
        const JBE: u8 = 0x76;
        const JMP: u8 = 0xeb;
        let five = [0x28, 0x38, 0x40, 0x50, 0x58];
        for (name, bound, branch, table_rows, expected) in [
            ("ranges-loop", 2, JBE, &five[..3], Some(3)),
            // The case admits more: the table has the rows for that as well.
            ("ranges-loop-grows", 4, JBE, &five[..], Some(5)),
            // Those rows are no code, or there is no bound: nothing is read.
            ("ranges-loop-short", 4, JBE, &five[..3], None),
            ("ranges-loop-unchecked", 2, JMP, &five[..], None),
        ] {
            let code = looping(bound, branch, table_rows);
            let found = graph(&code, AnalysisProfile::Current, name)?;
            let read = table(&found, 0x1c);
            assert_eq!(read.map(|table| table.entries.len()), expected, "{name}");
            assert_eq!(
                text(&found).contains("switch ("),
                expected.is_some(),
                "{name}"
            );
        }
        Ok(())
    }

    /// The last case ends in a call that nothing proves not to return, and
    /// the table stands right behind it. The rows are data, so the path ends
    /// there and the table is kept.
    #[test]
    fn a_call_in_front_of_the_table_does_not_run_into_the_rows() -> anyhow::Result<()> {
        let mut code = function(&TWO_BRANCHES, &CASES[..4], &[0x28, 0x30, 0x38]);
        // 0x48 to 0x5b: nops, then call 0x140001078 (a leaf that returns).
        code[0x48..0x5b].fill(0x90);
        code[0x5b..0x60].copy_from_slice(&[0xe8, 0x18, 0, 0, 0]);
        // Read as code, the rows would run into this: no instruction.
        code[0x6c] = 0x06;
        code[0x78..0x7b].copy_from_slice(&[0x31, 0xc0, 0xc3]);
        let found = graph(&code, AnalysisProfile::Current, "ranges-call-before")?;
        let read = table(&found, 0x1a).expect("the table is read");
        assert_eq!(rows(read), [0x28, 0x30, 0x38]);
        assert!(
            found
                .warnings
                .iter()
                .any(|warning| warning.contains("the function's jump table follows it")),
            "{:?}",
            found.warnings
        );
        Ok(())
    }
}
