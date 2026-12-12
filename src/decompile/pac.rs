//! Return-address signing with pointer authentication (FEAT_PAuth).
//!
//! Compilers that protect return addresses sign the link register in the
//! prologue (PACIASP, PACIBSP, or PACIA/PACIB X30 with SP as the modifier),
//! save it with the frame, reload it in the epilogue and authenticate it
//! with the same key and modifier (AUTIASP, AUTIBSP) before RET, or
//! return with RETAA/RETAB, which authenticate on the way. Before a tail
//! call compilers also test the authenticated address (`eor x16, x30, x30,
//! lsl #1; tbz x16, #62, ok; brk`) so that a failed check traps.
//!
//! Signing and authentication are keyed with system state outside the IR,
//! so the lifter keeps both as effects whose results the IR does not
//! determine. This pass recognises the pairing and nothing else: a value
//! signed from the return address the function was entered with, under SP
//! as it was at entry (or the zero modifier), that only flows unchanged
//! through stack slots of this frame into an authentication with the same
//! key and modifiers, or into an authenticated return. A second modifier,
//! as in the PC-relative PAC-LR instructions, must be an equal 64-bit
//! constant on both operations. Under one stated
//! assumption, that this authentication succeeds, the authenticated value
//! is the entry return address again (Arm ARM, AuthIA/AuthIB: a successful
//! check restores the pointer's extension bits), and the trap test above
//! cannot fire: a restored user-space pointer has equal bits 61 and 62.
//! The pass replaces the authenticated value by the entry value of x30,
//! the saved copy by that entry value, and folds the trap test; the signing
//! and authentication are then dead and drop out of the text. The function
//! records `AssumptionKind::AuthenticatedReturn`.
//!
//! Every other use of pointer authentication stays: a signed value passed
//! to a call or stored outside a private slot of the frame, data keys,
//! authentication of a value that was modified or loaded from memory the
//! function does not own, PACGA and the authenticated branches with other
//! targets.
//!
//! What a slot of the frame holds rests on the assumption hidden register
//! saves already make: nothing reaches the slot through another pointer.
//! A slot qualifies only if no address of it escapes, every store that
//! overlaps it stores a signed return address of the same key and
//! modifiers, and such a store dominates every load from it.

use crate::fast_hash::{FastHashMap as HashMap, FastHashSet as HashSet};

use crate::ir::{
    Aarch64PacKey, Aarch64PacOp, BinaryOp, Effect, FunctionIr, Location, Value as IrValue,
};
use crate::ssa::Variable;

use super::calls::{Frame, entry_stack_offset};
use super::dom::Ancestry;
use super::hir::{
    Assumption, AssumptionKind, BlockId, Class, Function, IntrinsicDef, Op, RetLoc, Target,
    Terminator, ValueId, VarId,
};
use super::id_hash::{IdMap, IdSet};
use super::origin::{AssumptionId, Basis};
use super::simplify;

/// Rounds of the fixpoint that finds signed copies. Each round adds every
/// copy whose sources the previous round found, so a chain of phis and
/// reloads longer than this is left alone.
const MAX_ROUNDS: usize = 16;

/// Bounds that keep the pass linear on hostile input; a function past one
/// of them keeps its signing in the text. Compiled code signs once or twice
/// and reloads the saved copy a handful of times.
const MAX_PACS: usize = 1_024;
/// PAC-LR can introduce a different constant modifier at each signing site.
/// Bound the number of whole-frame proofs even when each site is different.
const MAX_SIGNATURES: usize = 16;
/// Loads of signed slots times stores into the frame: what one round of the
/// fixpoint compares.
const MAX_SLOT_PAIRS: usize = 1 << 18;
/// Signed copies, and stores of them, the containment check follows.
const MAX_SIGNED: usize = 4_096;
const MAX_SIGNED_STORES: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Modifier {
    Zero,
    EntrySp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Signature {
    key: Aarch64PacKey,
    modifier: Modifier,
    modifier2: Option<u64>,
}

#[derive(Debug, Clone)]
struct Pac {
    tuple: ValueId,
    op: Aarch64PacOp,
    /// Key and modifiers, when this pass can prove their values.
    signature: Option<Signature>,
    /// The pointer operand: x30 before the instruction.
    pointer: ValueId,
    /// The new value of x30, when the instruction writes it and it is used.
    result: Option<ValueId>,
}

fn register_var(function: &Function, root: &str) -> Option<VarId> {
    function
        .vars
        .iter()
        .position(|var| matches!(&var.variable, Variable::Register { root: name } if name == root))
        .map(|index| index as VarId)
}

fn is_x30(value: &IrValue) -> bool {
    matches!(value, IrValue::Read { location }
        if matches!(location.as_ref(), Location::Register { slice }
            if slice.root == "x30" && slice.bits == 64 && slice.low_bit == 0))
}

fn is_sp(value: &IrValue) -> bool {
    matches!(value, IrValue::Read { location }
        if matches!(location.as_ref(), Location::Register { slice }
            if slice.root == "sp" && slice.bits == 64 && slice.low_bit == 0))
}

/// None is unproved. Some(None) is the single-modifier operation.
fn known_second_modifier(modifier: Option<&IrValue>) -> Option<Option<u64>> {
    match modifier {
        None => Some(None),
        Some(IrValue::Constant { value, bits: 64 }) => Some(Some(*value)),
        Some(_) => None,
    }
}

/// Every pointer authentication of x30 by an instruction key.
fn collect(function: &Function, x30: VarId, sp: VarId) -> Vec<Pac> {
    let mut results: HashMap<ValueId, Vec<(u8, ValueId)>> = HashMap::default();
    for (id, value) in function.values.iter().enumerate() {
        if let Op::Result { of, index } = value.op {
            results.entry(of).or_default().push((index, id as ValueId));
        }
    }
    let mut found = Vec::new();
    for (id, value) in function.values.iter().enumerate() {
        let Op::Intrinsic { name, args } = &value.op else {
            continue;
        };
        let Some(IntrinsicDef::Effect {
            effect,
            reads,
            writes,
            ..
        }) = function.intrinsics.get(*name as usize)
        else {
            continue;
        };
        let Effect::Aarch64PointerAuth {
            op,
            key,
            pointer,
            modifier,
            modifier2,
            destination,
        } = effect.as_ref()
        else {
            continue;
        };
        if !matches!(key, Aarch64PacKey::Ia | Aarch64PacKey::Ib)
            || !is_x30(pointer)
            || destination
                .as_ref()
                .is_some_and(|slice| slice.root != "x30")
            || reads.len() != args.len()
        {
            continue;
        }
        let arg = |var: VarId| {
            reads
                .iter()
                .position(|&read| read == var)
                .map(|index| args[index])
        };
        let Some(pointer) = arg(x30) else {
            continue;
        };
        let modifier = match modifier {
            None => Some(Modifier::Zero),
            Some(modifier) if is_sp(modifier) => arg(sp)
                .filter(|&value| entry_stack_offset(function, value, sp) == Some(0))
                .map(|_| Modifier::EntrySp),
            Some(_) => None,
        };
        let id = id as ValueId;
        let result = destination.as_ref().and_then(|_| {
            let index = writes.iter().position(|&var| var == x30)?;
            results
                .get(&id)?
                .iter()
                .find(|(at, _)| usize::from(*at) == index)
                .map(|&(_, result)| result)
        });
        found.push(Pac {
            tuple: id,
            op: *op,
            signature: modifier.and_then(|modifier| {
                Some(Signature {
                    key: *key,
                    modifier,
                    modifier2: known_second_modifier(modifier2.as_deref())?,
                })
            }),
            pointer,
            result,
        });
    }
    found
}

/// Run this pass and the exclusive-store pass (`atomic`) on a simplified
/// function and simplify again what they changed, at most twice, within
/// what is left of the budget. A second round sees joins the first one
/// made equal.
pub fn run_and_simplify(
    function: &mut Function,
    ir: &FunctionIr,
    options: &simplify::Options,
    mut stats: simplify::Stats,
) -> simplify::Stats {
    for _ in 0..2 {
        if stats.limit.is_some() {
            break;
        }
        let signed = run(function, ir);
        let exclusive = super::atomic::run(function);
        if !(signed || exclusive) {
            break;
        }
        let again = simplify::run(
            function,
            &simplify::Options {
                work_budget: options.work_budget.saturating_sub(stats.work),
                ..options.clone()
            },
        );
        stats.values_after = again.values_after;
        stats.placed_after = again.placed_after;
        stats.rounds += again.rounds;
        stats.rewrites += again.rewrites;
        stats.forwards += again.forwards;
        stats.merged += again.merged;
        stats.constants += again.constants;
        stats.folded_branches += again.folded_branches;
        stats.removed_blocks += again.removed_blocks;
        stats.dead_values += again.dead_values;
        stats.eliminated_dead += again.eliminated_dead;
        stats.eliminated_forwarded += again.eliminated_forwarded;
        stats.eliminated_never_executed += again.eliminated_never_executed;
        if stats.fired.len() < again.fired.len() {
            stats.fired.resize(again.fired.len(), 0);
        }
        for (total, count) in stats.fired.iter_mut().zip(&again.fired) {
            *total += count;
        }
        stats.limit = again.limit;
        stats.work += again.work;
    }
    stats
}

/// Where each placed value is: its block and its position in the block.
fn positions(function: &Function) -> Vec<Option<(BlockId, u32)>> {
    let mut at = vec![None; function.values.len()];
    for (block, data) in function.blocks.iter().enumerate() {
        for (index, &id) in data.phis.iter().chain(&data.body).enumerate() {
            if let Some(slot) = at.get_mut(id as usize) {
                *slot = Some((block as BlockId, index as u32));
            }
        }
    }
    at
}

/// The authenticated-return pairing, replaced as the module describes.
/// Returns whether anything changed.
pub fn run(function: &mut Function, ir: &FunctionIr) -> bool {
    let signs = function.intrinsics.iter().any(|def| {
        matches!(def, IntrinsicDef::Effect { effect, .. }
            if matches!(effect.as_ref(), Effect::Aarch64PointerAuth { op: Aarch64PacOp::Sign, .. }))
    });
    if !signs {
        return false;
    }
    let (Some(x30), Some(sp)) = (register_var(function, "x30"), register_var(function, "sp"))
    else {
        return false;
    };
    let Some(entry_x30) = function
        .values
        .iter()
        .position(|value| matches!(value.op, Op::LiveIn(var) if var == x30))
        .map(|index| index as ValueId)
    else {
        return false;
    };
    let pacs = collect(function, x30, sp);
    if !pacs.iter().any(|pac| pac.op == Aarch64PacOp::Sign) || pacs.len() > MAX_PACS {
        return false;
    }
    let at = positions(function);
    // Dominance as the walk up `idom` decides it, in constant time a query.
    let dominators = Ancestry::new(function.blocks.iter().map(|block| block.idom).collect());
    let frame = Frame::new(function, sp);
    // An effect other than a plain store that writes memory through a
    // stack address could write a slot; then no slot is trusted.
    let stack_effect = function.values.iter().any(|value| {
        let Op::Intrinsic { name, args } = &value.op else {
            return false;
        };
        let writes_memory = matches!(
            function.intrinsics.get(*name as usize),
            Some(IntrinsicDef::Effect { writes, .. })
                if writes.iter().any(|&var| function.vars.get(usize::from(var))
                    .is_some_and(|var| var.class == Class::Mem))
        );
        writes_memory
            && args
                .iter()
                .any(|&arg| entry_stack_offset(function, arg, sp).is_some())
    });
    // Stores into the frame, by entry offset.
    let mut stores: Vec<(ValueId, i64, ValueId)> = Vec::new();
    let mut loads: Vec<(ValueId, i64)> = Vec::new();
    for (id, value) in function.values.iter().enumerate() {
        let id = id as ValueId;
        if at[id as usize].is_none() {
            continue;
        }
        match value.op {
            Op::Store { addr, v, .. } => {
                if let Some(offset) = entry_stack_offset(function, addr, sp) {
                    stores.push((id, offset, v));
                }
            }
            Op::Load { addr, .. } => {
                if let Some(offset) = entry_stack_offset(function, addr, sp) {
                    loads.push((id, offset));
                }
            }
            _ => {}
        }
    }
    let width = |id: ValueId| i64::from(function.value(id).bits.div_ceil(8));
    let overlaps = |a: i64, a_bytes: i64, b: i64, b_bytes: i64| {
        a < b.saturating_add(b_bytes) && b < a.saturating_add(a_bytes)
    };

    // Signed copies of the entry return address, with their signature,
    // and the authentications that restore it. Found as a greatest
    // fixpoint, one signature at a time: every candidate is assumed
    // signed and dropped once a rule fails for it. The result is sound by
    // induction over execution order: a slot is read only after a
    // candidate store to it ran, a phi merges candidates computed before
    // it, and a re-signing signs an authenticated candidate, which under
    // the assumption is the entry address again.
    let mut signed: HashMap<ValueId, Signature> = HashMap::default();
    let mut restored: HashSet<ValueId> = HashSet::default();
    let mut checks: HashMap<ValueId, ()> = HashMap::default();
    let mut signatures: Vec<Signature> = Vec::new();
    for pac in &pacs {
        if pac.op == Aarch64PacOp::Sign
            && pac.result.is_some()
            && let Some(signature) = pac.signature
            && !signatures.contains(&signature)
        {
            if signatures.len() == MAX_SIGNATURES {
                return false;
            }
            signatures.push(signature);
        }
    }
    // Slots a signing's result is stored to; other loads are not copies.
    let pac_results: IdSet<ValueId> = pacs.iter().filter_map(|pac| pac.result).collect();
    let signed_slots: HashSet<i64> = stores
        .iter()
        .filter(|&&(_, _, v)| pac_results.contains(&v))
        .map(|&(_, offset, _)| offset)
        .collect();
    let candidate_loads: Vec<(ValueId, i64)> = loads
        .iter()
        .copied()
        .filter(|&(load, offset)| {
            function.value(load).bits == 64
                && signed_slots.contains(&offset)
                && !stack_effect
                && !frame.escapes(offset)
        })
        .collect();
    if candidate_loads.len().saturating_mul(stores.len()) > MAX_SLOT_PAIRS {
        return false;
    }
    let phis: Vec<ValueId> = function
        .blocks
        .iter()
        .flat_map(|block| block.phis.iter().copied())
        .filter(|&phi| function.value(phi).bits == 64)
        .collect();
    let slot_holds = |set: &IdMap<ValueId, ()>, offset: i64| {
        stores.iter().all(|&(_, at_offset, v)| {
            !overlaps(at_offset, width(v), offset, 8)
                || (at_offset == offset && function.value(v).bits == 64 && set.contains_key(&v))
        })
    };
    for &signature in &signatures {
        let mut set: HashMap<ValueId, ()> = HashMap::default();
        for pac in &pacs {
            if pac.op == Aarch64PacOp::Sign
                && pac.signature == Some(signature)
                && let Some(result) = pac.result
            {
                set.insert(result, ());
            }
        }
        candidate_loads.iter().for_each(|&(load, _)| {
            set.insert(load, ());
        });
        phis.iter().for_each(|&phi| {
            set.insert(phi, ());
        });
        let authenticated = |set: &IdMap<ValueId, ()>| -> Vec<&Pac> {
            pacs.iter()
                .filter(|pac| {
                    pac.op == Aarch64PacOp::Authenticate
                        && pac.signature == Some(signature)
                        && set.contains_key(&pac.pointer)
                })
                .collect()
        };
        let mut converged = false;
        for _ in 0..MAX_ROUNDS {
            let restoring: IdSet<ValueId> = authenticated(&set)
                .iter()
                .filter_map(|pac| pac.result)
                .collect();
            let mut drop: Vec<ValueId> = Vec::new();
            for pac in &pacs {
                if pac.op == Aarch64PacOp::Sign
                    && let Some(result) = pac.result
                    && set.contains_key(&result)
                    && pac.pointer != entry_x30
                    && !restoring.contains(&pac.pointer)
                {
                    drop.push(result);
                }
            }
            for &(load, offset) in &candidate_loads {
                if !set.contains_key(&load) {
                    continue;
                }
                let Some((load_block, load_index)) = at[load as usize] else {
                    drop.push(load);
                    continue;
                };
                let covered = stores.iter().any(|&(store, at_offset, v)| {
                    at_offset == offset
                        && set.contains_key(&v)
                        && at[store as usize].is_some_and(|(block, index)| {
                            if block == load_block {
                                index < load_index
                            } else {
                                dominators.is_ancestor(block, load_block)
                            }
                        })
                });
                if !covered || !slot_holds(&set, offset) {
                    drop.push(load);
                }
            }
            for &phi in &phis {
                if !set.contains_key(&phi) {
                    continue;
                }
                let Op::Phi { inputs, .. } = &function.value(phi).op else {
                    drop.push(phi);
                    continue;
                };
                if !inputs
                    .iter()
                    .all(|&(_, input)| input == phi || set.contains_key(&input))
                {
                    drop.push(phi);
                }
            }
            if drop.is_empty() {
                converged = true;
                break;
            }
            for id in drop {
                set.remove(&id);
            }
        }
        if !converged {
            continue;
        }
        for pac in authenticated(&set) {
            checks.insert(pac.tuple, ());
            if let Some(result) = pac.result {
                restored.insert(result);
            }
        }
        for (id, ()) in set {
            // A value signed under two signatures cannot be: drop it.
            if signed.insert(id, signature).is_some() {
                return false;
            }
        }
    }
    if signed.is_empty()
        || signed.len() > MAX_SIGNED
        || stores
            .iter()
            .filter(|&&(_, _, v)| signed.contains_key(&v))
            .count()
            > MAX_SIGNED_STORES
    {
        return false;
    }
    // What a slot holds, by offset, computed once per slot.
    let mut slot_signatures: HashMap<i64, Option<Signature>> = HashMap::default();
    let compute_slot_signature = |signed: &HashMap<ValueId, Signature>, offset: i64| {
        if stack_effect || frame.escapes(offset) {
            return None;
        }
        let mut signature = None;
        for &(_, at_offset, v) in &stores {
            if !overlaps(at_offset, width(v), offset, 8) {
                continue;
            }
            let this = (at_offset == offset && function.value(v).bits == 64)
                .then(|| signed.get(&v).copied())
                .flatten()?;
            if signature.is_some_and(|known| known != this) {
                return None;
            }
            signature = Some(this);
        }
        signature
    };
    for &(_, offset, v) in &stores {
        if signed.contains_key(&v) {
            slot_signatures
                .entry(offset)
                .or_insert_with(|| compute_slot_signature(&signed, offset));
        }
    }
    let slot_signature = |offset: i64| slot_signatures.get(&offset).copied().flatten();

    // A signed copy may only reach: a matching authentication, a store
    // into a trusted slot, another signed copy that is itself contained,
    // and state an exit observes (an authenticated return's target and
    // the link register the caller does not rely on). Anything else keeps
    // the signing in the text.
    let mut users: HashMap<ValueId, Vec<ValueId>> = HashMap::default();
    for (id, value) in function.values.iter().enumerate() {
        if at[id].is_none() {
            continue;
        }
        value.op.for_each_operand(|operand| {
            if signed.contains_key(&operand) {
                users.entry(operand).or_default().push(id as ValueId);
            }
        });
    }
    let mut contained: IdMap<ValueId, bool> = signed.keys().map(|&id| (id, true)).collect();
    // Each round drops at least one copy; a longer chain than the bound
    // leaves the function as it is.
    let mut settled = false;
    for _ in 0..MAX_ROUNDS * 4 {
        let mut changed = false;
        for (&id, &signature) in &signed {
            if !contained[&id] {
                continue;
            }
            let ok = users.get(&id).is_none_or(|list| {
                list.iter().all(|&user| {
                    if checks.contains_key(&user) {
                        return true;
                    }
                    if contained.get(&user) == Some(&true) {
                        return true;
                    }
                    match function.value(user).op {
                        Op::Store { addr, v, .. } if v == id => {
                            entry_stack_offset(function, addr, sp)
                                .is_some_and(|offset| slot_signature(offset) == Some(signature))
                        }
                        _ => false,
                    }
                })
            });
            if !ok {
                contained.insert(id, false);
                changed = true;
            }
        }
        if !changed {
            settled = true;
            break;
        }
    }
    if !settled {
        return false;
    }
    // Terminators may observe a signed copy only as exit state and as the
    // target of a return.
    for block in &function.blocks {
        let mut bad: Vec<ValueId> = Vec::new();
        match &block.term {
            Terminator::Branch { cond, .. } => bad.push(*cond),
            Terminator::Switch { sel, .. } => bad.push(*sel),
            Terminator::TailCall { site, .. } => {
                if let Target::Indirect { value } = site.target {
                    bad.push(value);
                }
                bad.extend(site.args.iter().map(|arg| arg.value));
            }
            Terminator::IndirectJump { target, .. } => bad.push(*target),
            // A return through a signed address is a return to the entry
            // address only when the returning instruction authenticates
            // it (RETAA, RETAB, RETAASPPC, RETABSPPC) with the copy's key and modifiers.
            Terminator::Return {
                target: Some(target),
                values,
                ..
            } if signed.contains_key(target) => {
                let signature = signed[target];
                let stack = values.iter().find_map(|&(loc, value)| match loc {
                    RetLoc::Preserved(var) if var == sp => Some(value),
                    _ => None,
                });
                let modifier_ok = match signature.modifier {
                    Modifier::Zero => true,
                    Modifier::EntrySp => stack
                        .is_some_and(|value| entry_stack_offset(function, value, sp) == Some(0)),
                };
                if !(modifier_ok && authenticated_return(function, ir, block, signature)) {
                    bad.push(*target);
                }
            }
            _ => {}
        }
        for id in bad {
            if let Some(flag) = contained.get_mut(&id) {
                *flag = false;
            }
        }
    }
    // A slot is rewritten when every load from it is a contained copy.
    let rewrite_slot = |offset: i64| {
        loads.iter().all(|&(load, at_offset)| {
            !overlaps(at_offset, width(load), offset, 8)
                || (at_offset == offset && contained.get(&load) == Some(&true))
        })
    };
    let mut store_rewrites: Vec<ValueId> = Vec::new();
    for &(store, offset, v) in &stores {
        if contained.get(&v) == Some(&true)
            && slot_signature(offset).is_some()
            && rewrite_slot(offset)
        {
            store_rewrites.push(store);
        }
    }
    if restored.is_empty() && store_rewrites.is_empty() {
        return false;
    }

    // The trap test of an authenticated address: bit 62 of
    // `a ^ (a << 1)`, as an extract or as a shift and mask.
    let mut folded: Vec<ValueId> = Vec::new();
    for (id, value) in function.values.iter().enumerate() {
        let id = id as ValueId;
        if at[id as usize].is_none() {
            continue;
        }
        let tested = match value.op {
            Op::Extract { lo: 62, v } if value.bits == 1 => Some(v),
            Op::Bin(BinaryOp::And, shifted, one)
                if is_const(function, one, 1)
                    && matches!(function.value(shifted).op,
                        Op::Bin(BinaryOp::ShiftRight, _, count) if is_const(function, count, 62)) =>
            {
                match function.value(shifted).op {
                    Op::Bin(_, x, _) => Some(x),
                    _ => None,
                }
            }
            _ => None,
        };
        if let Some(x) = tested
            && let Some(a) = xor_with_shifted_self(function, x)
            && restored.contains(&a)
        {
            folded.push(id);
        }
    }

    // A constant is a leaf: it leaves its block. Everything rewritten here
    // holds only under the assumption, and says so in its basis.
    let folded: IdSet<ValueId> = folded.into_iter().collect();
    for &id in &folded {
        let value = &mut function.values[id as usize];
        value.op = Op::constant(0);
        value.basis = Basis::Assumed;
    }
    if !folded.is_empty() {
        for block in &mut function.blocks {
            block.body.retain(|placed| !folded.contains(placed));
        }
    }
    for &store in &store_rewrites {
        let value = &mut function.values[store as usize];
        if let Op::Store { v, .. } = &mut value.op {
            *v = entry_x30;
            value.basis = Basis::Assumed;
        }
    }
    if !restored.is_empty() {
        let map = |operand: ValueId| {
            if restored.contains(&operand) {
                entry_x30
            } else {
                operand
            }
        };
        for value in &mut function.values {
            let mut reads_restored = false;
            value
                .op
                .for_each_operand(|operand| reads_restored |= restored.contains(&operand));
            if reads_restored {
                value.op.map_operands(map);
                value.basis = value.basis.weakest(Basis::Assumed);
            }
        }
        for block in &mut function.blocks {
            block.term.map_operands(map);
        }
    }
    if !function
        .assumptions
        .iter()
        .any(|known| known.kind == AssumptionKind::AuthenticatedReturn)
    {
        let id = function.assumptions.len() as AssumptionId;
        function.assumptions.push(Assumption {
            id,
            kind: AssumptionKind::AuthenticatedReturn,
        });
    }
    function.recount();
    true
}

/// Whether the last instruction of `block` is a return that authenticates
/// x30 with this key and modifiers before it transfers.
fn authenticated_return(
    function: &Function,
    ir: &FunctionIr,
    block: &super::hir::Block,
    signature: Signature,
) -> bool {
    let Some(last) = (block.first_insn + block.insn_count)
        .checked_sub(1)
        .filter(|_| block.insn_count > 0)
        .and_then(|index| function.insns.get(index as usize))
    else {
        return false;
    };
    let Some(instruction) = ir
        .blocks
        .get(last.ir_block as usize)
        .and_then(|data| data.instructions.get(last.ir_index as usize))
    else {
        return false;
    };
    let returns = instruction
        .effects
        .iter()
        .any(|effect| matches!(effect, Effect::RegisterReturn { target } if is_x30(target)));
    returns
        && instruction.effects.iter().any(|effect| {
            matches!(effect, Effect::Aarch64PointerAuth {
                op: Aarch64PacOp::Authenticate,
                key,
                pointer,
                modifier,
                modifier2,
                destination: None,
            } if *key == signature.key
                && is_x30(pointer)
                && known_second_modifier(modifier2.as_deref()) == Some(signature.modifier2)
                && match signature.modifier {
                    Modifier::Zero => modifier.is_none(),
                    Modifier::EntrySp => modifier.as_deref().is_some_and(is_sp),
                })
        })
}

fn is_const(function: &Function, id: ValueId, constant: u128) -> bool {
    matches!(function.value(id).op, Op::Const(value) if value == constant)
}

/// `a` when `x` is `a ^ (a << 1)`, in either operand order.
fn xor_with_shifted_self(function: &Function, x: ValueId) -> Option<ValueId> {
    let Op::Bin(BinaryOp::Xor, left, right) = function.value(x).op else {
        return None;
    };
    let shifted_of = |shifted: ValueId, base: ValueId| {
        matches!(function.value(shifted).op,
            Op::Bin(BinaryOp::ShiftLeft, a, one) if a == base && is_const(function, one, 1))
    };
    if shifted_of(right, left) {
        Some(left)
    } else if shifted_of(left, right) {
        Some(right)
    } else {
        None
    }
}

#[cfg(test)]
#[path = "pac_tests.rs"]
mod tests;
