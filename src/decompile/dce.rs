//! Dead-code elimination by mark and sweep.
//!
//! The roots are what an observer can see: stores, calls, opaque effects,
//! intrinsics with a side effect or a memory result, and everything a
//! terminator reads. Whatever the roots do not reach is removed, including
//! flag tuples nobody tests and unknown values nobody reads. The value
//! arena is then renumbered densely and the origin table rebuilt, so the
//! stored function carries nothing dead.
//!
//! No instruction is lost silently. An instruction that some value cited
//! before simplification and none cites afterwards is recorded as
//! eliminated, with the reason.

use super::hir::{Elimination, Fate, Function, Op, ValueId};
use super::origin::InsnIx;
use super::scratch::{MAX_SCRATCH_BLOCKS, MAX_SCRATCH_VALUES, clear_vec_capped, reset_vec_filled};
use super::simplify::Records;

/// Reused scratch buffers for [`run_with_scratch`].
#[derive(Default)]
pub(crate) struct DceScratch {
    live: Vec<bool>,
    pending: Vec<ValueId>,
    remap: Vec<ValueId>,
    used: Vec<bool>,
    last_instructions: Vec<InsnIx>,
    cited: Vec<bool>,
}

impl DceScratch {
    pub(crate) fn reset_capped(&mut self) {
        clear_vec_capped(&mut self.live, MAX_SCRATCH_VALUES);
        clear_vec_capped(&mut self.pending, MAX_SCRATCH_VALUES);
        clear_vec_capped(&mut self.remap, MAX_SCRATCH_VALUES);
        clear_vec_capped(&mut self.used, MAX_SCRATCH_VALUES);
        clear_vec_capped(&mut self.last_instructions, MAX_SCRATCH_BLOCKS);
        clear_vec_capped(&mut self.cited, MAX_SCRATCH_VALUES);
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Outcome {
    pub removed_values: usize,
    pub eliminated_dead: u32,
    pub eliminated_forwarded: u32,
    /// Instructions of blocks removed because a branch tests a constant.
    pub never_executed: u32,
}

/// Remove what nothing observable depends on. `records` describes the
/// instructions before simplification.
pub fn run(function: &mut Function, records: &Records) -> Outcome {
    let mut scratch = DceScratch::default();
    run_with_scratch(function, records, &mut scratch)
}

/// As [`run`], reusing scratch buffers across functions.
pub(crate) fn run_with_scratch(
    function: &mut Function,
    records: &Records,
    scratch: &mut DceScratch,
) -> Outcome {
    let count = function.values.len();
    reset_vec_filled(&mut scratch.live, count, false);
    scratch.pending.clear();
    let live = &mut scratch.live;
    let pending = &mut scratch.pending;
    fn mark(id: ValueId, live: &mut [bool], pending: &mut Vec<ValueId>) {
        if let Some(seen) = live.get_mut(id as usize)
            && !std::mem::replace(seen, true)
        {
            pending.push(id);
        }
    }
    for block in &function.blocks {
        for &id in block.phis.iter().chain(&block.body) {
            if function.is_root(id) {
                mark(id, live, pending);
            }
        }
        block
            .term
            .for_each_operand(|operand| mark(operand, live, pending));
    }
    while let Some(id) = pending.pop() {
        function.values[id as usize]
            .op
            .for_each_operand(|operand| mark(operand, live, pending));
    }

    // Renumber the survivors densely, keeping their order.
    reset_vec_filled(&mut scratch.remap, count, ValueId::MAX);
    let remap = &mut scratch.remap;
    let mut kept = 0;
    for id in 0..count {
        if live[id] {
            remap[id] = kept;
            kept += 1;
        }
    }
    let removed_values = count - kept as usize;
    for block in &mut function.blocks {
        block.phis.retain(|&id| live[id as usize]);
        block.body.retain(|&id| live[id as usize]);
    }
    if removed_values > 0 {
        let mut id = 0;
        function.values.retain(|_| {
            let keep = live[id];
            id += 1;
            keep
        });
        for value in &mut function.values {
            value.op.map_operands(|operand| remap[operand as usize]);
        }
        for block in &mut function.blocks {
            block
                .phis
                .iter_mut()
                .for_each(|id| *id = remap[*id as usize]);
            block
                .body
                .iter_mut()
                .for_each(|id| *id = remap[*id as usize]);
            block.term.map_operands(|operand| remap[operand as usize]);
        }
    }

    // Keep only the origin sets a surviving value names, and the set of
    // each block's last instruction, which its terminator line cites.
    reset_vec_filled(&mut scratch.used, function.origins.len(), false);
    let used = &mut scratch.used;
    for value in &function.values {
        if let Some(used) = used.get_mut(value.origin as usize) {
            *used = true;
        }
    }
    scratch.last_instructions.clear();
    scratch.last_instructions.extend(
        function
            .blocks
            .iter()
            .filter(|block| block.insn_count > 0)
            .map(|block| block.first_insn + block.insn_count - 1),
    );
    let (origins, renamed) = function.origins.rebuild(used, &scratch.last_instructions);
    for value in &mut function.values {
        value.origin = renamed.get(value.origin as usize).copied().unwrap_or(0);
    }
    function.origins = origins;

    // Fates. A phi cites the first instruction of its block only to have a
    // position, so phis do not count as citing.
    reset_vec_filled(&mut scratch.cited, function.insns.len(), false);
    let cited = &mut scratch.cited;
    for value in &function.values {
        if matches!(value.op, Op::Phi { .. }) {
            continue;
        }
        for &instruction in function.origins.members(value.origin) {
            if let Some(cited) = cited.get_mut(instruction as usize) {
                *cited = true;
            }
        }
    }
    let mut outcome = Outcome {
        removed_values,
        ..Outcome::default()
    };
    for (index, insn) in function.insns.iter_mut().enumerate() {
        match insn.fate {
            Fate::Eliminated {
                reason: Elimination::NeverExecuted,
            } => outcome.never_executed += 1,
            Fate::Lowered
                if records.cited.get(index).copied().unwrap_or(false)
                    && !cited[index]
                    && !records.control.get(index).copied().unwrap_or(false) =>
            {
                let reason = if records.forwarded.get(index).copied().unwrap_or(false) {
                    outcome.eliminated_forwarded += 1;
                    Elimination::Forwarded
                } else {
                    outcome.eliminated_dead += 1;
                    Elimination::Dead
                };
                insn.fate = Fate::Eliminated { reason };
            }
            _ => {}
        }
    }
    outcome
}
