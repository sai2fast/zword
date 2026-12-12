//! Load-exclusive/store-exclusive retry loops (A64 LDXR/STXR and their
//! acquire and release forms).
//!
//! A store-exclusive writes memory only while the exclusive monitor still
//! holds the address a preceding load-exclusive marked; its status register
//! receives 0 when the store happened and 1 when it did not. The monitor is
//! outside the IR, and the architecture lets the store fail at any time, so
//! the lifter leaves the outcome undetermined.
//!
//! Compilers and runtimes use the pair in one shape: load-exclusive,
//! compute, store-exclusive, and branch back to the load while the status
//! is non-zero. In one thread every way through such a loop ends with the
//! iteration whose store succeeded, and that iteration starts from a fresh
//! load, so its outcome is the outcome of the loop: the loop is an atomic
//! read-modify-write. This pass rewrites such a store-exclusive as the
//! plain store of its successful iteration with status 0, under the
//! assumption `AssumptionKind::ExclusiveStoreSucceeds`; simplification then
//! folds the retry branch. The text shows the read-modify-write as a load
//! and a store, as it shows the LSE atomics (LDADD, SWP, CAS): memory
//! ordering and atomicity against other threads are not represented.
//!
//! A store-exclusive whose status is used any other way stays an effect
//! with an undetermined outcome.

use std::collections::BTreeMap;

use crate::fast_hash::FastHashMap;

use crate::ir::{Effect, Value as IrValue};
use crate::ssa::Variable;

use super::dom::Ancestry;
use super::hir::{
    Assumption, AssumptionKind, BlockId, Class, Function, IntrinsicDef, Op, Pred, Terminator,
    Value, ValueId, VarId,
};
use super::origin::{AssumptionId, Basis};

#[cfg(test)]
thread_local! {
    /// Variable entries and dominator steps examined on this thread: a
    /// work count for tests.
    pub(crate) static WORK: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[inline]
fn work() {
    #[cfg(test)]
    WORK.with(|count| count.set(count.get() + 1));
}

/// What every candidate looks up, built once per run: each variable's
/// first id, and dominance over the blocks' immediate dominators.
struct Lookup<'a> {
    vars: BTreeMap<&'a Variable, VarId>,
    dominators: Ancestry,
}

impl<'a> Lookup<'a> {
    fn new(function: &'a Function) -> Self {
        let mut vars = BTreeMap::new();
        for (index, var) in function.vars.iter().enumerate() {
            work();
            vars.entry(&var.variable).or_insert(index as VarId);
        }
        Self {
            vars,
            dominators: Ancestry::new(function.blocks.iter().map(|block| block.idom).collect()),
        }
    }

    /// The first variable that is `variable`.
    fn var_of(&self, variable: &Variable) -> Option<VarId> {
        work();
        self.vars.get(variable).copied()
    }

    /// Whether `a` dominates `b`, as the walk up `idom` from `b` decides
    /// (bounded by the block count on a malformed chain).
    fn dominates(&self, a: BlockId, b: BlockId) -> bool {
        self.dominators.is_ancestor(a, b)
    }
}

fn register(root: &str) -> Variable {
    Variable::Register { root: root.into() }
}

/// One store-exclusive the pass can rewrite.
struct Candidate {
    block: BlockId,
    tuple: ValueId,
    mem_in: ValueId,
    address: ValueId,
    stored: ValueId,
    bits: u16,
    status: ValueId,
    memory: ValueId,
}

/// The results of every intrinsic tuple, by tuple, in one pass.
fn results_by_tuple(function: &Function) -> FastHashMap<ValueId, Vec<(u8, ValueId)>> {
    let mut results: FastHashMap<ValueId, Vec<(u8, ValueId)>> = FastHashMap::default();
    for (id, value) in function.values.iter().enumerate() {
        if let Op::Result { of, index } = value.op {
            results.entry(of).or_default().push((index, id as ValueId));
        }
    }
    results
}

fn candidate(
    function: &Function,
    lookup: &Lookup<'_>,
    results: &FastHashMap<ValueId, Vec<(u8, ValueId)>>,
    block: BlockId,
    tuple: ValueId,
) -> Option<Candidate> {
    let Op::Intrinsic { name, args } = &function.value(tuple).op else {
        return None;
    };
    let IntrinsicDef::Effect {
        effect,
        reads,
        writes,
        ..
    } = function.intrinsics.get(*name as usize)?
    else {
        return None;
    };
    let Effect::Aarch64StoreExclusive {
        status,
        value,
        address,
        bits,
    } = effect.as_ref()
    else {
        return None;
    };
    if reads.len() != args.len()
        || address.segment.is_some()
        || address.index.is_some()
        || address.absolute.is_some()
        || address.displacement != 0
        || address.address_bits != 64
    {
        return None;
    }
    let base = address.base.as_ref()?;
    let IrValue::Read { location } = value else {
        return None;
    };
    let crate::ir::Location::Register { slice } = location.as_ref() else {
        return None;
    };
    if slice.low_bit != 0 || u16::from(slice.bits) != *bits || base.bits != 64 {
        return None;
    }
    let arg = |variable: &Variable| {
        let var = lookup.var_of(variable)?;
        reads
            .iter()
            .position(|&read| read == var)
            .map(|index| args[index])
    };
    let address_value = arg(&register(&base.root))?;
    let stored = arg(&register(&slice.root))?;
    let mem_in = arg(&Variable::Memory)?;
    let status_var = lookup.var_of(&register(&status.root))?;
    let memory_var = lookup.var_of(&Variable::Memory)?;
    let mut status_value = None;
    let mut memory_value = None;
    for &(index, id) in results.get(&tuple).map_or(&[][..], Vec::as_slice) {
        match writes.get(usize::from(index)) {
            Some(&var) if var == status_var => status_value = Some(id),
            Some(&var) if var == memory_var => memory_value = Some(id),
            _ => return None,
        }
    }
    Some(Candidate {
        block,
        tuple,
        mem_in,
        address: address_value,
        stored,
        bits: *bits,
        status: status_value?,
        memory: memory_value?,
    })
}

/// The test of a retry edge: the branch that ends the store's block, when
/// a non-zero status goes back to a block that dominates the store. Returns
/// the branch condition and the extension of the status it reads, if any.
fn retry_test(
    function: &Function,
    lookup: &Lookup<'_>,
    candidate: &Candidate,
) -> Option<(ValueId, Option<ValueId>)> {
    let Terminator::Branch { cond, then_, else_ } = function.blocks[candidate.block as usize].term
    else {
        return None;
    };
    let status = candidate.status;
    // The status may be tested as it is, after a zero extension, or in
    // its low bits: it is 0 or 1, so each is zero exactly when it is.
    let tested = |id: ValueId| {
        id == status
            || matches!(function.value(id).op,
                Op::Ext { signed: false, v } | Op::Extract { lo: 0, v } if v == status)
    };
    let zero = |id: ValueId| matches!(function.value(id).op, Op::Const(constant) if constant == 0);
    let failure = match function.value(cond).op {
        Op::Cmp {
            pred: Pred::Ne,
            a,
            b,
        } if (tested(a) && zero(b)) || (tested(b) && zero(a)) => then_,
        Op::Cmp {
            pred: Pred::Eq,
            a,
            b,
        } if (tested(a) && zero(b)) || (tested(b) && zero(a)) => else_,
        _ if function.value(cond).bits == 1 && tested(cond) => then_,
        _ => return None,
    };
    if then_ == else_ || !lookup.dominates(failure, candidate.block) {
        return None;
    }
    let ext = match function.value(cond).op {
        Op::Cmp { a, b, .. } => [a, b]
            .into_iter()
            .find(|&operand| operand != status && tested(operand)),
        _ if cond != status => Some(cond),
        _ => None,
    };
    Some((cond, ext))
}

/// Whether nothing but the retry branch reads the status, or the
/// extension the test reads. `readers` lists every value that reads each
/// value of interest.
fn retried(
    candidate: &Candidate,
    (cond, ext): (ValueId, Option<ValueId>),
    readers: &FastHashMap<ValueId, Vec<ValueId>>,
) -> bool {
    let only = |of: ValueId, allowed: &[ValueId]| {
        readers
            .get(&of)
            .is_none_or(|list| list.iter().all(|reader| allowed.contains(reader)))
    };
    let status = candidate.status;
    let status_readers: Vec<ValueId> = [Some(cond), ext].into_iter().flatten().collect();
    only(status, &status_readers)
        && ext.is_none_or(|ext| only(ext, &[cond]))
        && (cond == status || only(cond, &[]))
}

/// Rewrite every retried store-exclusive. Returns whether anything changed.
pub fn run(function: &mut Function) -> bool {
    let any = function.intrinsics.iter().any(|def| {
        matches!(def, IntrinsicDef::Effect { effect, .. }
            if matches!(effect.as_ref(), Effect::Aarch64StoreExclusive { .. }))
    });
    if !any {
        return false;
    }
    function.recount();
    // Each step is linear in the function: the results and the readers
    // are gathered once, not per store-exclusive, and so are the variable
    // ids and the dominator numbering every candidate looks up.
    let results = results_by_tuple(function);
    let lookup = Lookup::new(function);
    let mut shaped = Vec::new();
    for (block, data) in function.blocks.iter().enumerate() {
        for &id in &data.body {
            if let Some(candidate) = candidate(function, &lookup, &results, block as BlockId, id)
                && let Some(test) = retry_test(function, &lookup, &candidate)
            {
                shaped.push((candidate, test));
            }
        }
    }
    let mut readers: FastHashMap<ValueId, Vec<ValueId>> = FastHashMap::default();
    for (candidate, (cond, ext)) in &shaped {
        for of in [Some(candidate.status), Some(*cond), *ext]
            .into_iter()
            .flatten()
        {
            readers.entry(of).or_default();
        }
    }
    if !readers.is_empty() {
        for (id, value) in function.values.iter().enumerate() {
            value.op.for_each_operand(|operand| {
                if let Some(list) = readers.get_mut(&operand) {
                    list.push(id as ValueId);
                }
            });
        }
    }
    let found: Vec<Candidate> = shaped
        .into_iter()
        .filter(|(candidate, test)| retried(candidate, *test, &readers))
        .map(|(candidate, _)| candidate)
        .collect();
    if found.is_empty() {
        return false;
    }
    for candidate in &found {
        let stored = if candidate.bits < function.value(candidate.stored).bits {
            let id = function.values.len() as ValueId;
            let origin = function.value(candidate.tuple).origin;
            function.values.push(Value {
                op: Op::Extract {
                    lo: 0,
                    v: candidate.stored,
                },
                bits: candidate.bits,
                class: Class::Int,
                origin,
                basis: Basis::Derived,
                uses: 0,
                tainted: function.value(candidate.stored).tainted,
                rule: None,
            });
            let body = &mut function.blocks[candidate.block as usize].body;
            let at = body
                .iter()
                .position(|&placed| placed == candidate.tuple)
                .unwrap_or(body.len());
            body.insert(at, id);
            id
        } else {
            candidate.stored
        };
        let memory = &mut function.values[candidate.memory as usize];
        memory.op = Op::Store {
            mem_in: candidate.mem_in,
            addr: candidate.address,
            v: stored,
        };
        memory.basis = Basis::Assumed;
        let status = &mut function.values[candidate.status as usize];
        status.op = Op::constant(0);
        status.basis = Basis::Assumed;
        // The tuple and the status constant are leaves now, without a place.
        let tuple = &mut function.values[candidate.tuple as usize];
        tuple.op = Op::constant(0);
        let body = &mut function.blocks[candidate.block as usize].body;
        body.retain(|&placed| placed != candidate.tuple && placed != candidate.status);
    }
    if !function
        .assumptions
        .iter()
        .any(|known| known.kind == AssumptionKind::ExclusiveStoreSucceeds)
    {
        let id = function.assumptions.len() as AssumptionId;
        function.assumptions.push(Assumption {
            id,
            kind: AssumptionKind::ExclusiveStoreSucceeds,
        });
    }
    function.recount();
    true
}

#[cfg(test)]
#[path = "atomic_tests.rs"]
mod tests;
