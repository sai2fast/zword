//! Unknown bits nothing observes.
//!
//! A register a call left unknown is often written in part afterwards and
//! then only read in that part: `mov cl, 1` over what a call left in RCX,
//! with only CL compared or passed on; a call preserving the low half of
//! an AArch64 V8 (D8) and only D8 read again. The merged value then still
//! names the unknown, `(unknown_rcx & ~0xff) | 1`, although no bit of the
//! unknown reaches anything the function computes, stores, compares,
//! returns or passes on.
//!
//! This pass computes, for every value, the bits its readers demand,
//! backwards from everything that observes a value whole (a store, a call,
//! a comparison, an exit, an effect intrinsic) through the operations that
//! read only some bits of an operand (a partial insert, an extract, a
//! mask, a low-bit arithmetic result, a join). An unknown of which no bit
//! is demanded reaches nothing observable: it is replaced by zero, and
//! simplification folds the merges it was part of. An unknown of which
//! some bit is demanded stays as it is. Every value takes part, including
//! values nothing reads any more, so the demand is an over-approximation.
//!
//! Under the unread-unknown-bits layer (`PassSet::UNREAD_UNKNOWN_BITS`)
//! four more rules narrow demand or drop unread unknowns:
//!
//! - An x86-64 call argument, or a result at a return, that the function
//!   wrote in its low 8 or 16 bits only over what a call left (through
//!   joins, zero extensions and low extracts; every path) is a narrow
//!   argument or result. Both x86-64 conventions leave the bits above a
//!   narrow argument or result undefined, so its reader demands only the
//!   bits written (`narrow_args` makes the same reading of a merge that
//!   only call arguments read, before simplification).
//! - `inc` and `dec` keep the carry flag of the flags before them and set
//!   the others as `add` and `sub` of one do. Over unknown flags, when no
//!   reader asks for the carry, they are those of the addition or
//!   subtraction, which reads no earlier flags.
//! - `pcmpeq` of a register with itself sets every lane whatever the
//!   register held: all ones.
//! - Bitwise `and` demands of each operand only the bits the other operand
//!   can set (provably zero bits from zero extensions, masks, shifts and
//!   constants demand nothing from the other side).
//!
//! Before calls are recovered a call reads every candidate argument
//! register. Once the call table says which arguments each call shows
//! (`unread_by_shown`), an unknown that is only the upper part a narrow
//! write kept, and that no reader the text shows demands, may be replaced
//! by zero too: a call reads the arguments it shows, as the text says (an
//! arity the text infers is an assumption it lists), and a call shown
//! without its arguments (`(?)`) reads every candidate. The replacement
//! stands only if every call then shows what it showed before
//! (`same_calls`): an unknown may end a call's inferred arguments.

use super::calls::{CallTable, RecoveredCall, Source};
use super::hir::{
    BlockId, CallSite, Class, CondCode, Flag, Function, IntrinsicDef, Op, RetLoc, Terminator,
    ValueId, ValueOp, X86Cc,
};
use super::origin::InsnIx;
use crate::ir::{BinaryOp, CallConvention, FlagRule, X86IntrinsicOp, X86LaneOp};

/// Rounds of demand propagation over the function at most; joins around
/// loops settle in a few.
const MAX_ROUNDS: usize = 64;

fn mask(bits: u16) -> u128 {
    if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    }
}

/// The bits at and below the highest demanded one: what addition,
/// subtraction, multiplication and negation need of their operands.
fn low_fill(demand: u128) -> u128 {
    if demand == 0 {
        0
    } else {
        mask(128 - demand.leading_zeros() as u16)
    }
}

/// What the bits of a value above its low ones hold, on the lattice
/// `Unset < {CallLeft, Narrow8 < Narrow16} < Other`. `Narrow8` and
/// `Narrow16`: every path wrote the low 8 or 16 bits over what a call left
/// (or zero). Joining `CallLeft` (unwritten) with `Narrow8`/`Narrow16`
/// yields `Other`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Upper {
    /// Not known yet: a join whose inputs are not settled.
    Unset,
    /// Every bit is what a call left.
    CallLeft,
    Narrow8,
    Narrow16,
    /// Anything else.
    Other,
}

impl Upper {
    fn narrow(bits: u16) -> Self {
        if bits <= 8 {
            Self::Narrow8
        } else {
            Self::Narrow16
        }
    }

    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Unset, x) | (x, Self::Unset) => x,
            (Self::CallLeft, Self::CallLeft) => Self::CallLeft,
            (Self::Narrow8, Self::Narrow8) => Self::Narrow8,
            (Self::Narrow8 | Self::Narrow16, Self::Narrow16) | (Self::Narrow16, Self::Narrow8) => {
                Self::Narrow16
            }
            _ => Self::Other,
        }
    }

    /// The bits a narrow argument or result of this kind demands.
    fn demand(self) -> u128 {
        match self {
            Self::Narrow8 => mask(8),
            Self::Narrow16 => mask(16),
            _ => u128::MAX,
        }
    }
}

/// For every value, what its upper bits hold (`Upper`). Empty when the
/// function writes no low 8 or 16 bits of an integer.
fn upper_bits(function: &Function) -> Vec<Upper> {
    let narrow_insert = |op: &Op| {
        matches!(op, Op::Insert { lo: 0, v, .. }
            if matches!(function.value(*v).bits, 8 | 16))
    };
    if !function.values.iter().any(|value| narrow_insert(&value.op)) {
        return Vec::new();
    }
    // The instructions of the function's calls, sorted: an unknown one of
    // them caused is what a call left.
    let mut calls_at: Vec<InsnIx> = function
        .values
        .iter()
        .filter(|value| matches!(value.op, Op::Call(_)))
        .flat_map(|value| function.origins.members(value.origin).iter().copied())
        .collect();
    calls_at.sort_unstable();
    calls_at.dedup();
    let mut upper = vec![Upper::Unset; function.values.len()];
    for _ in 0..MAX_ROUNDS {
        let mut changed = false;
        for (id, value) in function.values.iter().enumerate() {
            let of =
                |operand: ValueId| upper.get(operand as usize).copied().unwrap_or(Upper::Other);
            let next = match &value.op {
                _ if value.class != Class::Int => Upper::Other,
                Op::Unknown { cause, .. } if calls_at.binary_search(cause).is_ok() => {
                    Upper::CallLeft
                }
                Op::Insert { lo: 0, into, v } => {
                    let (narrow, into_bits) = (function.value(*v).bits, function.value(*into).bits);
                    if !matches!(narrow, 8 | 16) || narrow >= value.bits || into_bits != value.bits
                    {
                        Upper::Other
                    } else {
                        match of(*into) {
                            Upper::Unset => Upper::Unset,
                            Upper::CallLeft => Upper::narrow(narrow),
                            held @ (Upper::Narrow8 | Upper::Narrow16) => {
                                held.join(Upper::narrow(narrow))
                            }
                            Upper::Other => Upper::Other,
                        }
                    }
                }
                Op::Ext { signed: false, v } => match function.value(*v).bits {
                    0..=8 => Upper::Narrow8,
                    9..=16 => match of(*v) {
                        Upper::Unset => Upper::Unset,
                        Upper::Narrow8 => Upper::Narrow8,
                        _ => Upper::Narrow16,
                    },
                    _ => of(*v),
                },
                Op::Extract { lo: 0, v } => match of(*v) {
                    Upper::Narrow16 if value.bits < 16 => Upper::Other,
                    Upper::Narrow8 if value.bits < 8 => Upper::Other,
                    held => held,
                },
                Op::Phi { inputs, .. } => {
                    if inputs.is_empty() {
                        Upper::Other
                    } else {
                        inputs
                            .iter()
                            .fold(Upper::Unset, |acc, &(_, input)| acc.join(of(input)))
                    }
                }
                _ => Upper::Other,
            };
            if next != upper[id] {
                upper[id] = next;
                changed = true;
            }
        }
        if !changed {
            return upper;
        }
    }
    // Not settled within the bound: no value is narrow.
    Vec::new()
}

/// For every integer value, an over-approximation of the bits that may be 1
/// (every bit 0 in the result is provably 0 in that value). Empty when the
/// function has no bitwise `And` or when iteration does not settle.
fn may_be_one(function: &Function) -> Vec<u128> {
    if !function
        .values
        .iter()
        .any(|value| matches!(value.op, Op::Bin(BinaryOp::And, _, _)))
    {
        return Vec::new();
    }
    let count = function.values.len();
    let bits = |id: ValueId| function.values[id as usize].bits;
    let constant = |id: ValueId| match function.values[id as usize].op {
        Op::Const(value) => Some(value.get()),
        _ => None,
    };
    let mut ones = vec![0u128; count];
    for _ in 0..MAX_ROUNDS {
        let mut changed = false;
        for (id, value) in function.values.iter().enumerate() {
            let of = |operand: ValueId| {
                ones.get(operand as usize)
                    .copied()
                    .unwrap_or_else(|| mask(bits(operand)))
            };
            let width_mask = mask(value.bits);
            let next = if value.class != Class::Int || value.bits > 128 {
                width_mask
            } else {
                match &value.op {
                    Op::Const(c) => c.get() & width_mask,
                    Op::Ext { signed: false, v } if bits(*v) <= 128 => {
                        of(*v) & mask(bits(*v)) & width_mask
                    }
                    Op::Ext { signed: true, v } if bits(*v) <= 128 => {
                        let w = bits(*v);
                        let src = of(*v) & mask(w);
                        let extended = if w > 0 && (src & (1u128 << (w - 1))) != 0 {
                            src | !mask(w)
                        } else {
                            src
                        };
                        extended & width_mask
                    }
                    Op::Extract { lo, v } if bits(*v) <= 128 => {
                        of(*v).checked_shr(u32::from(*lo)).unwrap_or(0) & width_mask
                    }
                    Op::Insert { lo, into, v } if bits(*into) <= 128 && bits(*v) <= 128 => {
                        let field = mask(bits(*v)).checked_shl(u32::from(*lo)).unwrap_or(0);
                        let placed = (of(*v) & mask(bits(*v)))
                            .checked_shl(u32::from(*lo))
                            .unwrap_or(0);
                        ((of(*into) & !field) | placed) & width_mask
                    }
                    Op::Select { t, f, .. } => (of(*t) | of(*f)) & width_mask,
                    Op::Phi { inputs, .. } => {
                        if inputs.is_empty() {
                            width_mask
                        } else {
                            inputs
                                .iter()
                                .fold(0u128, |acc, &(_, input)| acc | of(input))
                                & width_mask
                        }
                    }
                    Op::Bin(BinaryOp::And, a, b) => (of(*a) & of(*b)) & width_mask,
                    Op::Bin(BinaryOp::Or | BinaryOp::Xor, a, b) => (of(*a) | of(*b)) & width_mask,
                    Op::Bin(BinaryOp::ShiftLeft, a, b) if constant(*b).is_some_and(|k| k < 128) => {
                        let k = constant(*b).unwrap_or(0) as u32;
                        of(*a).checked_shl(k).unwrap_or(0) & width_mask
                    }
                    Op::Bin(BinaryOp::ShiftRight, a, b)
                        if constant(*b).is_some_and(|k| k < 128) =>
                    {
                        let k = constant(*b).unwrap_or(0) as u32;
                        of(*a).checked_shr(k).unwrap_or(0) & width_mask
                    }
                    _ => width_mask,
                }
            };
            let merged = ones[id] | next;
            if merged != ones[id] {
                ones[id] = merged;
                changed = true;
            }
        }
        if !changed {
            return ones;
        }
    }
    Vec::new()
}

/// Whether an x86 condition reads the carry flag.
fn reads_carry(cc: X86Cc) -> bool {
    matches!(cc, X86Cc::B | X86Cc::Ae | X86Cc::Be | X86Cc::A)
}

/// `inc` and `dec` whose incoming flags reach an unknown and of which no
/// reader (directly, through a join or through another `inc`/`dec`) asks
/// the carry become the flags of `add` and `sub`; returns how many.
fn carry_free_steps(function: &mut Function) -> u32 {
    let count = function.values.len();
    let is_step = |op: &Op| {
        matches!(
            op,
            Op::Flags {
                rule: FlagRule::X86Increment | FlagRule::X86Decrement,
                prev: Some(_),
                ..
            }
        )
    };
    let has_step = function.values.iter().any(|value| is_step(&value.op));
    let has_unknown_flags = function
        .values
        .iter()
        .any(|value| value.class == Class::Flags && matches!(value.op, Op::Unknown { .. }));
    if !has_step || !has_unknown_flags {
        return 0;
    }
    // Which flag tuples reach an unknown flag tuple through joins or
    // carry-preserving `inc`/`dec` steps.
    let mut reaches_unknown = vec![false; count];
    for _ in 0..MAX_ROUNDS {
        let mut changed = false;
        for (id, value) in function.values.iter().enumerate() {
            if reaches_unknown[id] || value.class != Class::Flags {
                continue;
            }
            let reaches = match &value.op {
                Op::Unknown { .. } => true,
                Op::Phi { inputs, .. } => inputs
                    .iter()
                    .any(|&(_, input)| reaches_unknown.get(input as usize) == Some(&true)),
                Op::Flags {
                    rule: FlagRule::X86Increment | FlagRule::X86Decrement,
                    prev: Some(prev),
                    ..
                } => reaches_unknown.get(*prev as usize) == Some(&true),
                _ => false,
            };
            if reaches {
                reaches_unknown[id] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    // A flag tuple whose carry flag some reader may observe (directly, or
    // propagated through a join or another `inc`/`dec`).
    let mut needs_carry = vec![false; count];
    let mark = |needs_carry: &mut Vec<bool>, operand: ValueId| -> bool {
        if let Some(slot) = needs_carry.get_mut(operand as usize)
            && !*slot
        {
            *slot = true;
            return true;
        }
        false
    };
    for block in &function.blocks {
        block.term.for_each_operand(|operand| {
            mark(&mut needs_carry, operand);
        });
    }
    for _ in 0..MAX_ROUNDS {
        let mut changed = false;
        for (id, value) in function.values.iter().enumerate() {
            match &value.op {
                Op::Cond {
                    cc: CondCode::X86(cc),
                    ..
                } if !reads_carry(*cc) => {}
                Op::FlagBit { which, .. } if *which != Flag::Carry => {}
                Op::Flags {
                    rule: FlagRule::X86Increment | FlagRule::X86Decrement,
                    a,
                    b,
                    prev: Some(prev),
                    ..
                } => {
                    changed |= mark(&mut needs_carry, *a);
                    changed |= mark(&mut needs_carry, *b);
                    if needs_carry[id] {
                        changed |= mark(&mut needs_carry, *prev);
                    }
                }
                Op::Phi { inputs, .. } if value.class == Class::Flags => {
                    if needs_carry[id] {
                        for &(_, input) in inputs.iter() {
                            changed |= mark(&mut needs_carry, input);
                        }
                    }
                }
                op => op.for_each_operand(|operand| {
                    changed |= mark(&mut needs_carry, operand);
                }),
            }
        }
        if !changed {
            let mut changed_count = 0;
            for (id, &needs) in needs_carry.iter().enumerate() {
                if needs {
                    continue;
                }
                let prev_reaches = matches!(
                    function.values[id].op,
                    Op::Flags {
                        rule: FlagRule::X86Increment | FlagRule::X86Decrement,
                        prev: Some(prev),
                        ..
                    } if reaches_unknown.get(prev as usize) == Some(&true)
                );
                if !prev_reaches {
                    continue;
                }
                if let Op::Flags { rule, prev, .. } = &mut function.values[id].op {
                    *rule = if *rule == FlagRule::X86Increment {
                        FlagRule::X86Add
                    } else {
                        FlagRule::X86Subtract
                    };
                    *prev = None;
                    changed_count += 1;
                }
            }
            return changed_count;
        }
    }
    // Not settled within the bound: change nothing.
    0
}

/// `pcmpeq` of one value with itself becomes all ones; returns how many.
fn self_compares(function: &mut Function) -> u32 {
    let mut changed = 0;
    for id in 0..function.values.len() {
        let value = &function.values[id];
        let Op::Intrinsic { name, args } = &value.op else {
            continue;
        };
        let compare = matches!(
            function.intrinsics.get(*name as usize),
            Some(IntrinsicDef::Value {
                op: ValueOp::X86Intrinsic {
                    op: X86IntrinsicOp::Lanes {
                        lanes: X86LaneOp::CompareEqual,
                        ..
                    }
                }
            })
        );
        if compare
            && value.class == Class::Int
            && value.bits <= 128
            && matches!(**args, [a, b] if a == b)
        {
            let bits = value.bits;
            function.values[id].op = Op::constant(mask(bits));
            changed += 1;
        }
    }
    changed
}

/// Whether a call follows an x86-64 convention, whose narrow arguments
/// leave the bits above them undefined.
fn x86_64_call(convention: Option<CallConvention>) -> bool {
    matches!(
        convention,
        Some(CallConvention::SysvAmd64 | CallConvention::MicrosoftX64)
    )
}

/// Replace every unknown of which no bit is demanded by zero, and under
/// the unread-unknown-bits layer (`unread`) apply its rules (see the
/// module). Returns whether anything changed.
pub fn run(function: &mut Function, unread: bool) -> bool {
    let mut rewritten = 0;
    if unread {
        rewritten += carry_free_steps(function) + self_compares(function);
        if rewritten > 0 {
            function.recount();
        }
    }
    let readers = if unread {
        Readers::Narrow
    } else {
        Readers::Whole
    };
    let ids = unread_unknowns(function, readers, None);
    zero(function, &ids);
    !ids.is_empty() || rewritten > 0
}

/// After call recovery, under the unread-unknown-bits layer: the unknowns
/// that only narrow writes (as the part they keep) and call arguments read
/// and that nothing the text shows demands, the calls reading the
/// arguments `table` shows. The caller replaces them by zero ([`zero`]),
/// simplifies, recovers the calls again and keeps the result only when
/// [`same_calls`] holds.
pub fn unread_by_shown(function: &Function, table: &CallTable) -> Vec<ValueId> {
    if !function
        .values
        .iter()
        .any(|value| matches!(value.op, Op::Unknown { .. }))
    {
        return Vec::new();
    }
    let count = function.values.len();
    // Unknowns read otherwise than as the kept part of a narrow write or a
    // call's candidate argument, which the table decides.
    let mut other = vec![false; count];
    let mut mark = |operand: ValueId| {
        if let Some(slot) = other.get_mut(operand as usize) {
            *slot = true;
        }
    };
    let mark_site = |site: &CallSite, mark: &mut dyn FnMut(ValueId)| {
        if let super::hir::Target::Indirect { value } = site.target {
            mark(value);
        }
        mark(site.mem);
    };
    for value in &function.values {
        match &value.op {
            Op::Insert { lo: 0, into: _, v } if matches!(function.value(*v).bits, 8 | 16) => {
                mark(*v);
            }
            Op::Call(site) => mark_site(site, &mut mark),
            op => op.for_each_operand(&mut mark),
        }
    }
    for block in &function.blocks {
        match &block.term {
            Terminator::TailCall { site, values } => {
                mark_site(site, &mut mark);
                for &(_, value) in values {
                    mark(value);
                }
            }
            term => term.for_each_operand(&mut mark),
        }
    }
    let kept: Vec<bool> = function
        .values
        .iter()
        .zip(&other)
        .map(|(value, &other)| !other && value.uses > 0 && matches!(value.op, Op::Unknown { .. }))
        .collect();
    if !kept.contains(&true) {
        return Vec::new();
    }
    unread_unknowns(function, Readers::Shown(table), Some(&kept))
}

/// Replace the unknowns `ids` by zero.
pub fn zero(function: &mut Function, ids: &[ValueId]) {
    for &id in ids {
        if let Some(value) = function.values.get_mut(id as usize) {
            value.op = Op::constant(0);
        }
    }
}

/// Whether every call of `after` shows what the same call of `before`
/// shows: its arity, its argument slots and whether its arguments are
/// shown at all.
pub fn same_calls(before: &CallTable, after: &CallTable) -> bool {
    before.calls.len() == after.calls.len()
        && before
            .calls
            .iter()
            .zip(&after.calls)
            .all(|(before, after)| {
                before.instruction == after.instruction
                    && before.arity == after.arity
                    && before.args.len() == after.args.len()
                    && before
                        .args
                        .iter()
                        .zip(&after.args)
                        .all(|(a, b)| a.place == b.place)
                    && before.hide_arguments == after.hide_arguments
                    && before.incomplete_arguments == after.incomplete_arguments
            })
}

/// What a call reads.
#[derive(Clone, Copy)]
enum Readers<'a> {
    /// Every candidate argument, whole.
    Whole,
    /// Every candidate argument, a narrow one in the bits written.
    Narrow,
    /// The arguments the call table shows, a narrow one in the bits
    /// written; a call it shows without an arity, every candidate.
    Shown(&'a CallTable),
}

impl<'a> Readers<'a> {
    fn narrow(self) -> bool {
        !matches!(self, Self::Whole)
    }

    /// The recovered call whose shown arguments are what it reads.
    fn shown(self, call: Option<ValueId>, block: BlockId) -> Option<&'a RecoveredCall> {
        let Self::Shown(table) = self else {
            return None;
        };
        let recovered = match call {
            Some(call) => table.of_value(call),
            None => table.of_block(block),
        }?;
        // As the emitter: a call whose arguments it does not show reads
        // every candidate.
        let unknown = recovered.hide_arguments
            || recovered.incomplete_arguments
            || matches!(recovered.arity, Source::Unknown | Source::AbiDefault)
            || (recovered.arity == Source::Heuristic && recovered.args.is_empty());
        (!unknown).then_some(recovered)
    }
}

/// The unknowns of which no bit is demanded, among those `replace` allows
/// (all when `None`).
fn unread_unknowns(
    function: &Function,
    readers: Readers<'_>,
    replace: Option<&[bool]>,
) -> Vec<ValueId> {
    let unread = readers.narrow();
    if !function
        .values
        .iter()
        .any(|value| matches!(value.op, Op::Unknown { .. }))
    {
        return Vec::new();
    }
    let count = function.values.len();
    let upper = if unread {
        upper_bits(function)
    } else {
        Vec::new()
    };
    let nonzero = if unread {
        may_be_one(function)
    } else {
        Vec::new()
    };
    // What a narrow argument or result demands of `id`; everything else.
    let narrow = |id: ValueId| {
        upper
            .get(id as usize)
            .map_or(u128::MAX, |held| held.demand())
    };
    let mut demand = vec![0u128; count];
    let bits = |id: ValueId| function.values[id as usize].bits;
    let constant = |id: ValueId| match function.values[id as usize].op {
        Op::Const(value) => Some(value.get()),
        _ => None,
    };
    let add = |demand: &mut Vec<u128>, id: ValueId, wanted: u128| -> bool {
        if (id as usize) >= count {
            return false;
        }
        let wanted = wanted & mask(bits(id));
        let slot = &mut demand[id as usize];
        let before = *slot;
        *slot |= wanted;
        *slot != before
    };
    // What a call reads: its target and memory whole, and its arguments,
    // the ones the table shows when it shows them, a narrow one of an
    // x86-64 call in the bits written.
    let call_reads = |demand: &mut Vec<u128>, site: &CallSite, shown: Option<&RecoveredCall>| {
        let mut changed = false;
        if let super::hir::Target::Indirect { value } = site.target {
            changed |= add(demand, value, u128::MAX);
        }
        let x86_64 = x86_64_call(site.convention);
        let wanted = |value: ValueId| if x86_64 { narrow(value) } else { u128::MAX };
        match shown {
            Some(recovered) => {
                for arg in &recovered.args {
                    changed |= add(demand, arg.value, wanted(arg.value));
                }
            }
            None => {
                for arg in &site.args {
                    changed |= add(demand, arg.value, wanted(arg.value));
                }
            }
        }
        changed |= add(demand, site.mem, u128::MAX);
        changed
    };
    // Exits observe their values whole, but for the arguments of a tail
    // call (as at a call) and the narrow results of an x86-64 return.
    for (index, block) in function.blocks.iter().enumerate() {
        match &block.term {
            Terminator::TailCall { site, values } if unread => {
                call_reads(&mut demand, site, readers.shown(None, index as BlockId));
                for &(_, value) in values {
                    add(&mut demand, value, u128::MAX);
                }
            }
            Terminator::Return { values, target, .. } if unread => {
                for &(loc, value) in values {
                    let result = matches!(loc, RetLoc::Integer(var)
                        if function.var_is(var, "rax") && bits(value) == 64);
                    let wanted = if result { narrow(value) } else { u128::MAX };
                    add(&mut demand, value, wanted);
                }
                if let Some(target) = target {
                    add(&mut demand, *target, u128::MAX);
                }
            }
            term => term.for_each_operand(|operand| {
                add(&mut demand, operand, u128::MAX);
            }),
        }
    }
    for _ in 0..MAX_ROUNDS {
        let mut changed = false;
        // Every value, placed or not, takes part: a value nothing reads only
        // adds demand, which keeps an unknown, never removes one.
        for id in (0..count as ValueId).rev() {
            let value = &function.values[id as usize];
            let wanted = demand[id as usize];
            match &value.op {
                Op::Phi { inputs, .. } => {
                    for &(_, input) in inputs.iter() {
                        changed |= add(&mut demand, input, wanted);
                    }
                }
                Op::Insert { lo, into, v } => {
                    let field = mask(bits(*v)).checked_shl(u32::from(*lo)).unwrap_or(0);
                    changed |= add(&mut demand, *into, wanted & !field);
                    changed |= add(&mut demand, *v, (wanted & field) >> lo);
                }
                Op::Extract { lo, v } => {
                    let part = (wanted & mask(value.bits))
                        .checked_shl(u32::from(*lo))
                        .unwrap_or(0);
                    changed |= add(&mut demand, *v, part);
                }
                Op::Ext { signed, v } => {
                    let width = bits(*v);
                    let mut part = wanted & mask(width);
                    if *signed && wanted & !mask(width) != 0 && width > 0 {
                        part |= 1u128 << (width - 1);
                    }
                    changed |= add(&mut demand, *v, part);
                }
                Op::Not(v) => changed |= add(&mut demand, *v, wanted),
                Op::Neg(v) => changed |= add(&mut demand, *v, low_fill(wanted)),
                Op::Select { c, t, f } => {
                    changed |= add(&mut demand, *c, u128::MAX);
                    changed |= add(&mut demand, *t, wanted);
                    changed |= add(&mut demand, *f, wanted);
                }
                Op::Bin(op, a, b) => {
                    let (a, b) = (*a, *b);
                    match op {
                        BinaryOp::And => {
                            if unread && !nonzero.is_empty() {
                                let a_ones = nonzero.get(a as usize).copied().unwrap_or(u128::MAX);
                                let b_ones = nonzero.get(b as usize).copied().unwrap_or(u128::MAX);
                                changed |= add(&mut demand, a, wanted & b_ones);
                                changed |= add(&mut demand, b, wanted & a_ones);
                            } else {
                                match (constant(a), constant(b)) {
                                    (_, Some(c)) => changed |= add(&mut demand, a, wanted & c),
                                    (Some(c), _) => changed |= add(&mut demand, b, wanted & c),
                                    _ => {
                                        changed |= add(&mut demand, a, wanted);
                                        changed |= add(&mut demand, b, wanted);
                                    }
                                }
                            }
                        }
                        BinaryOp::Or => match (constant(a), constant(b)) {
                            (_, Some(c)) => changed |= add(&mut demand, a, wanted & !c),
                            (Some(c), _) => changed |= add(&mut demand, b, wanted & !c),
                            _ => {
                                changed |= add(&mut demand, a, wanted);
                                changed |= add(&mut demand, b, wanted);
                            }
                        },
                        BinaryOp::Xor => {
                            changed |= add(&mut demand, a, wanted);
                            changed |= add(&mut demand, b, wanted);
                        }
                        BinaryOp::Add | BinaryOp::Subtract | BinaryOp::Multiply => {
                            changed |= add(&mut demand, a, low_fill(wanted));
                            changed |= add(&mut demand, b, low_fill(wanted));
                        }
                        BinaryOp::ShiftLeft if constant(b).is_some_and(|k| k < 128) => {
                            let k = constant(b).unwrap_or(0) as u32;
                            changed |= add(&mut demand, a, wanted >> k);
                            changed |= add(&mut demand, b, u128::MAX);
                        }
                        BinaryOp::ShiftRight if constant(b).is_some_and(|k| k < 128) => {
                            let k = constant(b).unwrap_or(0) as u32;
                            changed |= add(&mut demand, a, wanted.checked_shl(k).unwrap_or(0));
                            changed |= add(&mut demand, b, u128::MAX);
                        }
                        _ => {
                            changed |= add(&mut demand, a, u128::MAX);
                            changed |= add(&mut demand, b, u128::MAX);
                        }
                    }
                }
                Op::Call(site) if unread => {
                    changed |= call_reads(&mut demand, site, readers.shown(Some(id), 0));
                }
                // Everything else reads its operands whole.
                op => op.for_each_operand(|operand| {
                    changed |= add(&mut demand, operand, u128::MAX);
                }),
            }
        }
        if !changed {
            return (0..count as ValueId)
                .filter(|&id| {
                    let value = &function.values[id as usize];
                    matches!(value.op, Op::Unknown { .. })
                        && value.class == Class::Int
                        && value.bits <= 128
                        && demand[id as usize] == 0
                        && value.uses > 0
                        && replace.is_none_or(|replace| replace.get(id as usize) == Some(&true))
                })
                .collect();
        }
    }
    // Not settled within the bound: change nothing.
    Vec::new()
}

#[cfg(test)]
#[path = "condense_demand_tests.rs"]
mod tests;
