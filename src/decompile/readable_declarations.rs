//! The readable-declarations layer (`PassSet::READABLE_DECLARATIONS`,
//! docs/pseudocode-semantics.md "Readable declarations"): fewer and typed
//! declarations over the readable-structure layer.
//!
//! - A load read again at its readers (`condense_loads`) may be read past
//!   plain stores that provably write none of its bytes (`condense_alias`),
//!   so a stack argument's store no longer keeps a global's load in a
//!   variable of its own.
//! - `void` functions. The integer result of a call whose callee's
//!   prototype declares none is no value of the callee's: where it only
//!   reaches returns, through joins of such results and of the return
//!   register's entry value, it is forgotten (`forget_void_results`) and
//!   those returns show no value. A function whose returns show no value
//!   and whose every tail call is to a `void` callee (or whose own
//!   prototype, found by its symbol, declares no result) is declared
//!   `void` (`void_return`): its tail calls print as `f(...); return;`.
//! - The function's own prototype found by its symbol types its parameters,
//!   and facts of one type that differ only in `const` keep the plain
//!   spelling (`library_types`).
//!
//! Every type the layer prints is inferred and listed in the reply's
//! `library_types` metadata with its evidence.

use crate::fast_hash::FastHashMap;

use super::hir::{Function, Op, RetLoc, Terminator, ValueId};
use super::library_types::{VoidCallee, VoidExits};
use super::summary::{FunctionSummary, Returns};

/// Joins followed from a forgotten result.
const MAX_JOINS: usize = 256;

/// Replace the integer results of calls to `void` callees (`results`, with
/// the callees' names) by unknown values of their register, when every
/// result reaches nothing but returns and the state other exits may
/// observe, through joins whose other inputs show no value either. Returns
/// the callees whose results were forgotten; nothing changes otherwise.
pub(crate) fn forget_void_results(
    function: &mut Function,
    results: &[(ValueId, VoidCallee)],
) -> Vec<VoidCallee> {
    if results.is_empty() {
        return Vec::new();
    }
    let mut users: FastHashMap<ValueId, Vec<ValueId>> = FastHashMap::default();
    for block in &function.blocks {
        for &id in block.phis.iter().chain(&block.body) {
            function.value(id).op.for_each_operand(|operand| {
                users.entry(operand).or_default().push(id);
            });
        }
    }
    let candidates: Vec<(ValueId, &VoidCallee)> = results
        .iter()
        .filter(|(id, _)| {
            matches!(
                function.value(*id).op,
                Op::CallResult {
                    loc: RetLoc::Integer(_),
                    ..
                }
            )
        })
        .map(|(id, callee)| (*id, callee))
        .collect();
    // The results and the joins they reach.
    let mut set: Vec<ValueId> = candidates.iter().map(|&(id, _)| id).collect();
    let mut at = 0;
    while at < set.len() {
        let id = set[at];
        at += 1;
        for &user in users.get(&id).map_or(&[][..], Vec::as_slice) {
            if !matches!(function.value(user).op, Op::Phi { .. }) {
                return Vec::new();
            }
            if !set.contains(&user) {
                if set.len() >= candidates.len() + MAX_JOINS {
                    return Vec::new();
                }
                set.push(user);
            }
        }
    }
    // A join's other inputs show no value: the register's entry value or
    // an unknown.
    for &id in &set {
        if let Op::Phi { inputs, .. } = &function.value(id).op
            && !inputs.iter().all(|&(_, input)| {
                set.contains(&input)
                    || matches!(function.value(input).op, Op::LiveIn(_) | Op::Unknown { .. })
            })
        {
            return Vec::new();
        }
    }
    // Terminators read them only as the state a caller may observe.
    let mut returned = false;
    for block in &function.blocks {
        let observed: &[(RetLoc, ValueId)] = match &block.term {
            Terminator::Return { values, target, .. } => {
                if target.is_some_and(|target| set.contains(&target)) {
                    return Vec::new();
                }
                returned |= values.iter().any(|(_, value)| set.contains(value));
                values
            }
            Terminator::TailCall { values, .. }
            | Terminator::IndirectJump { values, .. }
            | Terminator::Unrecovered { values, .. } => values,
            _ => &[],
        };
        let mut other = false;
        block.term.for_each_operand(|operand| {
            if set.contains(&operand) && !observed.iter().any(|&(_, value)| value == operand) {
                other = true;
            }
        });
        if other {
            return Vec::new();
        }
    }
    if !returned {
        return Vec::new();
    }
    let mut forgotten: Vec<VoidCallee> = Vec::new();
    for &(id, callee) in &candidates {
        let Op::CallResult {
            call,
            loc: RetLoc::Integer(var),
        } = function.value(id).op
        else {
            continue;
        };
        let Some(&cause) = function
            .origins
            .members(function.value(call).origin)
            .first()
        else {
            continue;
        };
        let value = &mut function.values[id as usize];
        value.op = Op::Unknown { var, cause };
        value.basis = super::origin::Basis::Unknown;
        if !forgotten.contains(callee) {
            forgotten.push(callee.clone());
        }
    }
    if !forgotten.is_empty() {
        function.recount();
    }
    forgotten
}

/// Why a function that returns a value under the layers before is declared
/// `void`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct VoidReturn {
    /// The `void` callees whose tail calls end it.
    pub via: Vec<VoidCallee>,
    /// The function's own symbol, when its prototype declares no result.
    pub own: Option<String>,
}

/// Whether a function the summary has return a value is declared `void`:
/// no return shows a value, at least one exit is a tail call, every tail
/// call is to a callee whose prototype declares no result or the
/// function's own prototype declares none, and control leaves no other way
/// (an unrecovered or indirect continuation may return anything).
pub(crate) fn void_return(
    function: &Function,
    summary: &FunctionSummary,
    exits: &VoidExits,
) -> Option<VoidReturn> {
    if !matches!(summary.returns, Returns::Value | Returns::Sometimes) {
        return None;
    }
    let mut via: Vec<VoidCallee> = Vec::new();
    let mut own_needed = false;
    let mut tails = 0;
    for (index, block) in function.blocks.iter().enumerate() {
        match &block.term {
            Terminator::Return { values, target, .. } => {
                if super::emit::pac_lr_return_target(function, *target).is_some()
                    || super::emit::returned(function, values).is_some()
                {
                    return None;
                }
            }
            Terminator::TailCall { .. } => {
                tails += 1;
                match exits.tails.iter().find(|(block, _)| *block == index as u32) {
                    Some((_, callee)) => {
                        if !via.contains(callee) {
                            via.push(callee.clone());
                        }
                    }
                    None => own_needed = true,
                }
            }
            Terminator::Unrecovered { .. } => return None,
            Terminator::IndirectJump { targets, .. } if targets.is_empty() => return None,
            Terminator::IndirectJump { .. } => {}
            Terminator::Jump(_)
            | Terminator::Branch { .. }
            | Terminator::Switch { .. }
            | Terminator::NoReturn => {}
        }
    }
    if tails == 0 || (own_needed && exits.own.is_none()) {
        return None;
    }
    via.sort_by(|a, b| a.name.cmp(&b.name));
    Some(VoidReturn {
        via,
        own: if own_needed { exits.own.clone() } else { None },
    })
}
