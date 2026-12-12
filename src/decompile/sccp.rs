//! Sparse conditional constant propagation.
//!
//! Every value starts as "not yet seen to hold anything" and every block as
//! not executable. Values are lowered to a constant, then to "varies", only
//! along edges that can run: a branch on a constant makes one edge
//! executable. A phi therefore ignores inputs that arrive over edges that
//! never run, which a pass that folds one value at a time cannot do.
//!
//! The result is applied in place: a value that is one constant becomes
//! that constant, a branch on a constant becomes a jump, and blocks no edge
//! reaches are removed with their instructions recorded as never executed.

use crate::fast_hash::FastHashMap;
use std::collections::HashSet;

use super::dom;
use super::eval::mips_divide;
use super::hir::{
    Block, BlockId, Class, Elimination, Fate, Function, IntrinsicDef, Op, Terminator, ValueId,
    ValueOp,
};
use super::limits::{Budget, LimitHit, Stage};
use super::rules::{self, SCCP_CONSTANT, low_mask};
use super::scratch::{
    MAX_SCRATCH_BLOCKS, MAX_SCRATCH_MAP_CAP, MAX_SCRATCH_VALUES, clear_map_capped,
    clear_set_capped, clear_vec_capped, reset_vec_filled,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Lattice {
    /// No executable path has given it a value yet.
    Unseen,
    Constant(u128),
    Varies,
}

fn meet(left: Lattice, right: Lattice) -> Lattice {
    match (left, right) {
        (Lattice::Unseen, other) | (other, Lattice::Unseen) => other,
        (Lattice::Constant(a), Lattice::Constant(b)) if a == b => left,
        _ => Lattice::Varies,
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Outcome {
    pub constants: u64,
    pub folded_branches: u32,
    pub removed_blocks: u32,
}

impl Outcome {
    pub fn changed(&self) -> bool {
        self.constants > 0 || self.folded_branches > 0 || self.removed_blocks > 0
    }
}

/// Reused scratch buffers for [`run_with_scratch`].
#[derive(Default)]
pub(crate) struct SccpScratch {
    lattice: Vec<Lattice>,
    block_of: Vec<u32>,
    user_offsets: Vec<u32>,
    users: Vec<u32>,
    next: Vec<u32>,
    branches: FastHashMap<ValueId, Vec<BlockId>>,
    executable: Vec<bool>,
    edges: HashSet<(BlockId, BlockId)>,
    flow: Vec<(BlockId, BlockId)>,
    pending: Vec<ValueId>,
    branch_scratch: Vec<BlockId>,
    folded: Vec<Option<BlockId>>,
    remap: Vec<u32>,
    block_ids: Vec<ValueId>,
    consumed: Vec<ValueId>,
}

impl SccpScratch {
    pub(crate) fn reset_capped(&mut self) {
        clear_vec_capped(&mut self.lattice, MAX_SCRATCH_VALUES);
        clear_vec_capped(&mut self.block_of, MAX_SCRATCH_VALUES);
        clear_vec_capped(&mut self.user_offsets, MAX_SCRATCH_VALUES + 1);
        clear_vec_capped(&mut self.users, MAX_SCRATCH_VALUES * 2);
        clear_vec_capped(&mut self.next, MAX_SCRATCH_VALUES + 1);
        clear_map_capped(&mut self.branches, MAX_SCRATCH_BLOCKS);
        clear_vec_capped(&mut self.executable, MAX_SCRATCH_BLOCKS);
        clear_set_capped(&mut self.edges, MAX_SCRATCH_MAP_CAP);
        clear_vec_capped(&mut self.flow, MAX_SCRATCH_BLOCKS * 2);
        clear_vec_capped(&mut self.pending, MAX_SCRATCH_VALUES);
        clear_vec_capped(&mut self.branch_scratch, MAX_SCRATCH_BLOCKS);
        clear_vec_capped(&mut self.folded, MAX_SCRATCH_BLOCKS);
        clear_vec_capped(&mut self.remap, MAX_SCRATCH_BLOCKS);
        clear_vec_capped(&mut self.block_ids, MAX_SCRATCH_VALUES);
        clear_vec_capped(&mut self.consumed, 64);
    }
}

struct Solver<'a> {
    function: &'a Function,
    lattice: &'a mut [Lattice],
    block_of: &'a [u32],
    user_offsets: &'a [u32],
    users: &'a [u32],
    /// Blocks whose branch tests a value.
    branches: &'a FastHashMap<ValueId, Vec<BlockId>>,
    executable: &'a mut [bool],
    edges: &'a mut HashSet<(BlockId, BlockId)>,
    flow: &'a mut Vec<(BlockId, BlockId)>,
    pending: &'a mut Vec<ValueId>,
    branch_scratch: &'a mut Vec<BlockId>,
}

impl Solver<'_> {
    fn of(&self, id: ValueId) -> Lattice {
        self.lattice[id as usize]
    }

    fn bits(&self, id: ValueId) -> u16 {
        self.function.values[id as usize].bits
    }

    /// What a value holds, given what its operands hold now.
    fn transfer(&self, id: ValueId, block: BlockId) -> Lattice {
        let value = &self.function.values[id as usize];
        let bits = value.bits;
        if value.class != Class::Int || !(1..=128).contains(&bits) {
            return Lattice::Varies;
        }
        let both = |a: Lattice, b: Lattice, fold: &dyn Fn(u128, u128) -> Option<u128>| match (a, b)
        {
            (Lattice::Varies, _) | (_, Lattice::Varies) => Lattice::Varies,
            (Lattice::Constant(a), Lattice::Constant(b)) => {
                fold(a, b).map_or(Lattice::Varies, Lattice::Constant)
            }
            _ => Lattice::Unseen,
        };
        let one = |a: Lattice, fold: &dyn Fn(u128) -> u128| match a {
            Lattice::Constant(a) => Lattice::Constant(fold(a)),
            other => other,
        };
        match &value.op {
            Op::Phi { inputs, .. } => {
                let mut result = Lattice::Unseen;
                for &(from, input) in inputs.iter() {
                    if self.edges.contains(&(from, block)) {
                        result = meet(result, self.of(input));
                    }
                }
                result
            }
            Op::Bin(op, a, b) => {
                if self.bits(*a) != bits || (!rules::takes_count(*op) && self.bits(*b) != bits) {
                    return Lattice::Varies;
                }
                both(self.of(*a), self.of(*b), &|a, b| {
                    rules::const_binary(*op, a, b, bits)
                })
            }
            Op::Intrinsic { name, args } if bits == 32 => {
                let Some(IntrinsicDef::Value {
                    op: ValueOp::MipsDivide { signed, remainder },
                }) = self.function.intrinsics.get(*name as usize)
                else {
                    return Lattice::Varies;
                };
                let [left, right] = args.as_ref() else {
                    return Lattice::Varies;
                };
                if self.bits(*left) != 32 || self.bits(*right) != 32 {
                    return Lattice::Varies;
                }
                both(self.of(*left), self.of(*right), &|left, right| {
                    mips_divide(left, right, *signed, *remainder)
                })
            }
            Op::Not(a) => one(self.of(*a), &|a| !a & low_mask(bits)),
            Op::Neg(a) => one(self.of(*a), &|a| a.wrapping_neg() & low_mask(bits)),
            Op::Ext { signed, v } => {
                let from = self.bits(*v);
                if from == 0 || from >= bits {
                    return Lattice::Varies;
                }
                one(self.of(*v), &|a| rules::const_ext(*signed, a, from, bits))
            }
            Op::Extract { lo, v } => {
                if u16::from(*lo) + bits > self.bits(*v) {
                    return Lattice::Varies;
                }
                one(self.of(*v), &|a| rules::const_extract(a, *lo, bits))
            }
            Op::Insert { lo, into, v } => {
                let field = self.bits(*v);
                if self.bits(*into) != bits || field == 0 || u16::from(*lo) + field > bits {
                    return Lattice::Varies;
                }
                both(self.of(*into), self.of(*v), &|into, v| {
                    Some(rules::const_insert(into, *lo, v, field, bits))
                })
            }
            Op::Cmp { pred, a, b } => {
                let width = self.bits(*a);
                if width != self.bits(*b) || !(1..=128).contains(&width) {
                    return Lattice::Varies;
                }
                both(self.of(*a), self.of(*b), &|a, b| {
                    Some(u128::from(rules::const_compare(*pred, a, b, width)))
                })
            }
            Op::Select { c, t, f } => match self.of(*c) {
                Lattice::Unseen => Lattice::Unseen,
                Lattice::Constant(1) => self.of(*t),
                Lattice::Constant(_) => self.of(*f),
                Lattice::Varies => meet(self.of(*t), self.of(*f)),
            },
            _ => Lattice::Varies,
        }
    }

    fn visit(&mut self, id: ValueId, budget: &mut Budget) -> Result<(), LimitHit> {
        budget.spend(1)?;
        let block = self.block_of[id as usize];
        if block == u32::MAX || !self.executable[block as usize] {
            return Ok(());
        }
        let old = self.of(id);
        if old == Lattice::Varies {
            return Ok(());
        }
        // A value only moves down: a second constant means it varies.
        let new = meet(old, self.transfer(id, block));
        if new == old {
            return Ok(());
        }
        self.lattice[id as usize] = new;
        let range =
            self.user_offsets[id as usize] as usize..self.user_offsets[id as usize + 1] as usize;
        budget.spend(range.len() as u64)?;
        self.pending.extend_from_slice(&self.users[range]);
        if let Some(blocks) = self.branches.get(&id) {
            let start = self.branch_scratch.len();
            self.branch_scratch.extend_from_slice(blocks);
            let end = self.branch_scratch.len();
            for idx in start..end {
                let block = self.branch_scratch[idx];
                if self.executable[block as usize] {
                    self.leave(block, budget)?;
                }
            }
            self.branch_scratch.truncate(start);
        }
        Ok(())
    }

    /// The successor a branch on a constant takes, or `None` when both can
    /// run or the condition has not been seen yet (`Err`).
    fn taken(&self, block: BlockId) -> Result<Option<BlockId>, ()> {
        match &self.function.blocks[block as usize].term {
            Terminator::Branch { cond, then_, else_ } => match self.of(*cond) {
                Lattice::Unseen => Err(()),
                Lattice::Constant(1) => Ok(Some(*then_)),
                Lattice::Constant(_) => Ok(Some(*else_)),
                Lattice::Varies => Ok(None),
            },
            _ => Ok(None),
        }
    }

    /// Mark the edges that can leave a block.
    fn leave(&mut self, block: BlockId, budget: &mut Budget) -> Result<(), LimitHit> {
        match self.taken(block) {
            Err(()) => Ok(()),
            Ok(Some(target)) => {
                budget.spend(2)?;
                if self.edges.insert((block, target)) {
                    self.flow.push((block, target));
                }
                Ok(())
            }
            Ok(None) => {
                let succs = &self.function.blocks[block as usize].succs;
                budget.spend(succs.len() as u64 + 1)?;
                for &target in succs {
                    if self.edges.insert((block, target)) {
                        self.flow.push((block, target));
                    }
                }
                Ok(())
            }
        }
    }

    fn enter(&mut self, block: BlockId, budget: &mut Budget) -> Result<(), LimitHit> {
        let function = self.function;
        let source = &function.blocks[block as usize];
        let first = !std::mem::replace(&mut self.executable[block as usize], true);
        for &phi in &source.phis {
            self.visit(phi, budget)?;
        }
        if first {
            for &id in &source.body {
                self.visit(id, budget)?;
            }
            self.leave(block, budget)?;
        }
        Ok(())
    }

    fn solve(&mut self, budget: &mut Budget) -> Result<(), LimitHit> {
        self.enter(0, budget)?;
        loop {
            if let Some((_, target)) = self.flow.pop() {
                self.enter(target, budget)?;
            } else if let Some(id) = self.pending.pop() {
                self.visit(id, budget)?;
            } else {
                return Ok(());
            }
        }
    }
}

/// Propagate constants and fold what they decide. On a resource cap the
/// function is left as it was.
pub fn run(function: &mut Function, budget: &mut Budget) -> Result<Outcome, LimitHit> {
    let mut scratch = SccpScratch::default();
    run_with_scratch(function, budget, &mut scratch)
}

/// As [`run`], reusing scratch buffers across fixpoint rounds and functions.
pub(crate) fn run_with_scratch(
    function: &mut Function,
    budget: &mut Budget,
    scratch: &mut SccpScratch,
) -> Result<Outcome, LimitHit> {
    budget.enter(Stage::ConstantPropagation);
    let count = function.values.len();
    let blocks = function.blocks.len();
    if blocks == 0 {
        return Ok(Outcome::default());
    }
    budget.spend(count as u64 + blocks as u64)?;
    reset_vec_filled(&mut scratch.lattice, count, Lattice::Varies);
    reset_vec_filled(&mut scratch.block_of, count, u32::MAX);
    scratch.branches.clear();
    for (index, block) in function.blocks.iter().enumerate() {
        for &id in block.phis.iter().chain(&block.body) {
            scratch.block_of[id as usize] = index as u32;
            scratch.lattice[id as usize] = Lattice::Unseen;
        }
        if let Terminator::Branch { cond, .. } = &block.term {
            scratch
                .branches
                .entry(*cond)
                .or_default()
                .push(index as BlockId);
        }
    }
    reset_vec_filled(&mut scratch.user_offsets, count + 1, 0);
    for (index, value) in function.values.iter().enumerate() {
        if let Op::Const(constant) = value.op
            && value.class == Class::Int
        {
            scratch.lattice[index] = Lattice::Constant(constant & low_mask(value.bits));
        }
        value
            .op
            .for_each_operand(|operand| scratch.user_offsets[operand as usize + 1] += 1);
    }
    for index in 0..count {
        scratch.user_offsets[index + 1] += scratch.user_offsets[index];
    }
    let total_edges = scratch.user_offsets[count] as usize;
    budget.spend(total_edges as u64)?;
    reset_vec_filled(&mut scratch.users, total_edges, 0);
    scratch.next.clear();
    scratch.next.extend_from_slice(&scratch.user_offsets);
    for (index, value) in function.values.iter().enumerate() {
        value.op.for_each_operand(|operand| {
            scratch.users[scratch.next[operand as usize] as usize] = index as u32;
            scratch.next[operand as usize] += 1;
        });
    }
    reset_vec_filled(&mut scratch.executable, blocks, false);
    scratch.edges.clear();
    scratch.flow.clear();
    scratch.pending.clear();
    scratch.branch_scratch.clear();
    {
        let mut solver = Solver {
            function,
            lattice: &mut scratch.lattice,
            block_of: &scratch.block_of,
            user_offsets: &scratch.user_offsets,
            users: &scratch.users,
            branches: &scratch.branches,
            executable: &mut scratch.executable,
            edges: &mut scratch.edges,
            flow: &mut scratch.flow,
            pending: &mut scratch.pending,
            branch_scratch: &mut scratch.branch_scratch,
        };
        solver.solve(budget)?;
    }
    let lattice = &scratch.lattice;
    let executable = &scratch.executable;
    let edges = &scratch.edges;

    // Dominators of the folded graph are computed before anything is
    // changed, so a cap leaves the function untouched.
    reset_vec_filled(&mut scratch.folded, blocks, None);
    let folded = &mut scratch.folded;
    let mut successors: Vec<Vec<u32>> = Vec::with_capacity(blocks);
    for (index, block) in function.blocks.iter().enumerate() {
        let index = index as BlockId;
        if !executable[index as usize] {
            successors.push(Vec::new());
            continue;
        }
        if let Terminator::Branch { cond, .. } = &block.term
            && lattice[*cond as usize] == Lattice::Unseen
        {
            // A block that runs tests a value nothing was learned about:
            // the function is not in the form this pass relies on.
            return Ok(Outcome::default());
        }
        if let Terminator::Branch { cond, then_, else_ } = &block.term
            && let Lattice::Constant(constant) = lattice[*cond as usize]
        {
            let target = if constant == 1 { *then_ } else { *else_ };
            folded[index as usize] = Some(target);
            successors.push(vec![target]);
            continue;
        }
        successors.push(
            block
                .succs
                .iter()
                .copied()
                .filter(|&target| edges.contains(&(index, target)))
                .collect(),
        );
    }
    let order = dom::reverse_postorder(&successors, 0, budget)?;
    reset_vec_filled(&mut scratch.remap, blocks, u32::MAX);
    let remap = &mut scratch.remap;
    for (position, &old) in order.iter().enumerate() {
        remap[old as usize] = position as u32;
    }
    let cfg_changes = order.len() != blocks || folded.iter().any(Option::is_some);
    let mut new_successors: Vec<Vec<u32>> = Vec::new();
    let mut new_predecessors: Vec<Vec<u32>> = Vec::new();
    let mut tree = None;
    if cfg_changes {
        new_successors = order
            .iter()
            .map(|&old| {
                successors[old as usize]
                    .iter()
                    .map(|&target| remap[target as usize])
                    .collect()
            })
            .collect();
        new_predecessors = order
            .iter()
            .map(|&old| {
                function.blocks[old as usize]
                    .preds
                    .iter()
                    .copied()
                    .filter(|&pred| {
                        remap[pred as usize] != u32::MAX && successors[pred as usize].contains(&old)
                    })
                    .map(|pred| remap[pred as usize])
                    .collect()
            })
            .collect();
        tree = Some(dom::dominators(
            &new_successors,
            &new_predecessors,
            0,
            budget,
        )?);
    }

    // Constants, in block order so that an operand's origin is final before
    // its users take it over.
    let mut outcome = Outcome::default();
    for &old in &order {
        scratch.block_ids.clear();
        {
            let block = &function.blocks[old as usize];
            scratch
                .block_ids
                .extend(block.phis.iter().chain(&block.body).copied());
        }
        for idx in 0..scratch.block_ids.len() {
            let id = scratch.block_ids[idx];
            let Lattice::Constant(constant) = lattice[id as usize] else {
                continue;
            };
            let value = &function.values[id as usize];
            if matches!(value.op, Op::Const(_)) || value.class != Class::Int {
                continue;
            }
            scratch.consumed.clear();
            match &value.op {
                Op::Phi { inputs, .. } => {
                    for &(from, input) in inputs.iter() {
                        if edges.contains(&(from, old)) {
                            scratch.consumed.push(input);
                        }
                    }
                }
                op => op.for_each_operand(|operand| scratch.consumed.push(operand)),
            }
            let consumed = &scratch.consumed;
            let mut origin = value.origin;
            let mut basis = value.basis;
            for operand in consumed {
                let operand = &function.values[*operand as usize];
                origin = function.origins.union(origin, operand.origin);
                basis = basis.weakest(operand.basis);
            }
            let value = &mut function.values[id as usize];
            value.op = Op::constant(constant);
            value.origin = origin;
            value.basis = basis;
            value.rule = Some(SCCP_CONSTANT);
            outcome.constants += 1;
        }
    }
    if outcome.constants > 0 {
        let values = &function.values;
        for block in &mut function.blocks {
            block.phis.retain(|&id| !values[id as usize].op.is_leaf());
            block.body.retain(|&id| !values[id as usize].op.is_leaf());
        }
    }
    let Some(tree) = tree else {
        return Ok(outcome);
    };

    // Fold the branches and drop the blocks that cannot run.
    outcome.folded_branches = folded.iter().filter(|target| target.is_some()).count() as u32;
    outcome.removed_blocks = (blocks - order.len()) as u32;
    for (index, block) in function.blocks.iter().enumerate() {
        if remap[index] != u32::MAX {
            continue;
        }
        let range = block.first_insn as usize..(block.first_insn + block.insn_count) as usize;
        for insn in &mut function.insns[range] {
            insn.fate = Fate::Eliminated {
                reason: Elimination::NeverExecuted,
            };
        }
    }
    let mut old_blocks: Vec<Option<Block>> = std::mem::take(&mut function.blocks)
        .into_iter()
        .map(Some)
        .collect();
    let mut kept = Vec::with_capacity(order.len());
    for (position, &old) in order.iter().enumerate() {
        let mut block = old_blocks[old as usize]
            .take()
            .expect("each block is kept once");
        if let Some(target) = folded[old as usize] {
            block.term = Terminator::Jump(target);
        }
        block.term.map_blocks(|target| remap[target as usize]);
        // Phi inputs follow the predecessors that remain.
        let keep: Vec<bool> = block
            .preds
            .iter()
            .map(|&pred| {
                remap[pred as usize] != u32::MAX && successors[pred as usize].contains(&old)
            })
            .collect();
        if keep.iter().any(|keep| !keep)
            || block.preds.iter().any(|&pred| remap[pred as usize] != pred)
        {
            for &phi in &block.phis {
                if let Op::Phi { inputs, .. } = &mut function.values[phi as usize].op {
                    let filtered: Vec<(BlockId, ValueId)> = inputs
                        .iter()
                        .zip(&keep)
                        .filter(|(_, keep)| **keep)
                        .map(|(&(from, input), _)| (remap[from as usize], input))
                        .collect();
                    *inputs = filtered.into_boxed_slice();
                }
            }
        }
        block.preds = new_predecessors[position].clone();
        block.succs = new_successors[position].clone();
        block.idom = tree.idom[position];
        block.loop_header = None;
        kept.push(block);
    }
    function.blocks = kept;
    Ok(outcome)
}

/// The use-types layer: a load of constant data is the constant.
///
/// A load of 8, 16, 32 or 64 bits at a constant 64-bit address is replaced
/// by the integer `read` answers for that address and width
/// (`LiteralSource::read_only_value`): the bytes of a segment mapped
/// without write access that no relocation or fixup writes, so no run reads
/// anything else there, at the load's own width and as the unsigned integer
/// the load is. `read` answers nothing for a value that is itself an
/// address of the image. The constant keeps the load's origin joined with
/// its address's, and holds under the assumption every read-only literal
/// rests on (that the image's protected memory is what the file says):
/// basis `assumed`.
///
/// This runs after `run` has made every address it can a constant; the
/// simplification that follows propagates the new constants. Returns how
/// many loads were replaced.
pub fn fold_read_only(function: &mut Function, read: &dyn Fn(u64, u16) -> Option<u128>) -> u64 {
    let mut folded = 0_u64;
    for block in 0..function.blocks.len() {
        for position in 0..function.blocks[block].body.len() {
            let id = function.blocks[block].body[position];
            let value = &function.values[id as usize];
            let Op::Load { addr, .. } = value.op else {
                continue;
            };
            if value.class != Class::Int || !matches!(value.bits, 8 | 16 | 32 | 64) {
                continue;
            }
            let address = &function.values[addr as usize];
            let Op::Const(constant) = address.op else {
                continue;
            };
            if address.class != Class::Int || address.bits != 64 {
                continue;
            }
            let Ok(at) = u64::try_from(constant.get()) else {
                continue;
            };
            let Some(found) = read(at, value.bits) else {
                continue;
            };
            let origin = function.origins.union(value.origin, address.origin);
            let value = &mut function.values[id as usize];
            value.op = Op::constant(found & low_mask(value.bits));
            value.origin = origin;
            value.basis = super::origin::Basis::Assumed;
            value.rule = Some(SCCP_CONSTANT);
            folded += 1;
        }
    }
    if folded > 0 {
        let values = &function.values;
        for block in &mut function.blocks {
            block.body.retain(|&id| !values[id as usize].op.is_leaf());
        }
        function.recount();
    }
    folded
}
