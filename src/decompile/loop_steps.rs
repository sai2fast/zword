//! Loop steps at the end of the pass, where source code has them.
//!
//! A compiler schedules `p = p + 1` early and goes on reading the old `p`,
//! so the text needs two variables: `q = p + 1; *p = x; p = q;`. Where the
//! new value is needed only by the next pass and the loop's own test, it is
//! computed last instead, and the two are one variable: `*p = x; p = p + 1;`.
//! A test of the old value, `p == k`, becomes one of the new, `p + 1 == k + 1`.
//!
//! Two more tests at the end of a pass are restated in the terms of the test
//! that guards the loop. One of a value the loop variable widens, `c != 0`
//! with `v = (uint32_t)c`, becomes one of the variable. One for inequality,
//! `p != end` after a step of one from below `end`, becomes `p < end`.

use std::collections::{HashMap, HashSet};

use super::hir::{BlockId, Function, Op, Pred, Terminator, Value, ValueId};
use super::rules::low_mask;
use crate::ir::BinaryOp;

/// Tests before a loop looked at for its guard.
const MAX_GUARDS: usize = 8;

/// A place that reads a value: a statement of a block, or the block's end.
#[derive(Clone, Copy)]
struct Use {
    block: BlockId,
    by: Option<ValueId>,
}

struct Step {
    header: BlockId,
    latch: BlockId,
    /// The value of this pass and of the next.
    old: ValueId,
    new: ValueId,
}

/// Who reads the loop variables and the comparisons, and where every
/// statement stands.
struct Uses {
    reads: HashMap<ValueId, Vec<Use>>,
    home: HashMap<ValueId, BlockId>,
}

impl Uses {
    fn new(function: &Function, steps: &[Step]) -> Self {
        let mut reads: HashMap<ValueId, Vec<Use>> = steps
            .iter()
            .flat_map(|step| [(step.old, Vec::new()), (step.new, Vec::new())])
            .collect();
        let mut home = HashMap::new();
        for (index, block) in function.blocks.iter().enumerate() {
            for &id in &block.body {
                if matches!(function.value(id).op, Op::Cmp { .. }) {
                    reads.entry(id).or_default();
                }
                if reads.contains_key(&id) {
                    home.insert(id, index as BlockId);
                }
            }
        }
        for (index, block) in function.blocks.iter().enumerate() {
            let index = index as BlockId;
            let mut read = |value: ValueId, block: BlockId, by: Option<ValueId>| {
                if let Some(uses) = reads.get_mut(&value) {
                    uses.push(Use { block, by });
                }
            };
            for &phi in &block.phis {
                if let Op::Phi { inputs, .. } = &function.value(phi).op {
                    for &(from, input) in inputs {
                        read(input, from, None);
                    }
                }
            }
            for &id in &block.body {
                let op = &function.value(id).op;
                op.for_each_operand(|operand| read(operand, index, Some(id)));
            }
            block
                .term
                .for_each_operand(|operand| read(operand, index, None));
        }
        Uses { reads, home }
    }

    fn of(&self, value: ValueId) -> &[Use] {
        self.reads.get(&value).map_or(&[], Vec::as_slice)
    }

    /// Whether `value` is a comparison that only the end of `latch` reads.
    fn ends_pass(&self, function: &Function, value: ValueId, latch: BlockId) -> bool {
        matches!(function.value(value).op, Op::Cmp { .. })
            && self
                .of(value)
                .iter()
                .all(|read| read.block == latch && read.by.is_none())
    }
}

/// The value as a constant.
fn constant(function: &Function, id: ValueId) -> Option<u128> {
    match function.value(id).op {
        Op::Const(value) => Some(value.get()),
        _ => None,
    }
}

/// Test the loop variable instead of the value its next one widens.
fn test_widened(function: &mut Function) -> bool {
    let mut found = Vec::new();
    for (latch, block) in function.blocks.iter().enumerate() {
        let latch = latch as BlockId;
        let Terminator::Branch { cond, then_, else_ } = block.term else {
            continue;
        };
        let Op::Cmp { pred, a, b } = function.value(cond).op else {
            continue;
        };
        let Some(limit) = constant(function, b) else {
            continue;
        };
        let widened = [then_, else_]
            .into_iter()
            .filter(|&header| header <= latch)
            .flat_map(|header| &function.blocks[header as usize].phis)
            .filter_map(|&phi| match &function.value(phi).op {
                Op::Phi { inputs, .. } => inputs.iter().find(|(from, _)| *from == latch),
                _ => None,
            })
            .find_map(|&(_, next)| match function.value(next).op {
                Op::Ext { signed, v } if v == a => Some((next, signed)),
                _ => None,
            });
        let Some((next, signed)) = widened else {
            continue;
        };
        let kept = match pred {
            Pred::Eq | Pred::Ne => true,
            Pred::Ult | Pred::Ule | Pred::Ugt | Pred::Uge => !signed,
            Pred::Slt | Pred::Sle | Pred::Sgt | Pred::Sge => signed,
        };
        // Both stand in the latch, and only its end reads the test.
        let read = |id: &ValueId| {
            let mut read = false;
            function
                .value(*id)
                .op
                .for_each_operand(|operand| read |= operand == cond);
            read
        };
        if kept
            && block.body.contains(&cond)
            && block.body.contains(&next)
            && !function
                .blocks
                .iter()
                .any(|block| block.phis.iter().chain(&block.body).any(read))
        {
            found.push((latch, cond, pred, next, signed, limit, b));
        }
    }
    for &(latch, cond, pred, next, signed, limit, b) in &found {
        let (narrow, wide) = (function.value(b).bits, function.value(next).bits);
        let negative = signed && limit >> (narrow - 1) & 1 == 1;
        let high = if negative { !low_mask(narrow) } else { 0 };
        let value = Value {
            op: Op::constant((limit | high) & low_mask(wide)),
            bits: wide,
            ..function.value(b).clone()
        };
        let limit = add(function, value);
        function.values[cond as usize].op = Op::Cmp {
            pred,
            a: next,
            b: limit,
        };
        let body = &mut function.blocks[latch as usize].body;
        body.retain(|&id| id != cond);
        body.push(cond);
    }
    !found.is_empty()
}

/// The list is already at its length: doubling it for a few values would cost
/// more memory than the rest of the pass.
fn add(function: &mut Function, value: Value) -> ValueId {
    let values = &mut function.values;
    if values.len() == values.capacity() {
        values.reserve_exact(values.len() / 16 + 1);
    }
    values.push(value);
    values.len() as ValueId - 1
}

/// Make the test for inequality at the end of a loop that steps by one one
/// for order, where the loop is entered in that order only.
fn test_order(function: &mut Function, steps: &[Step]) -> bool {
    let mut found = Vec::new();
    for step in steps {
        let latch = &function.blocks[step.latch as usize];
        let (Terminator::Branch { cond, then_, .. }, Op::Phi { inputs, .. }) =
            (&latch.term, &function.value(step.old).op)
        else {
            continue;
        };
        let (Op::Cmp { pred, a, b }, Op::Bin(op, _, by)) =
            (&function.value(*cond).op, &function.value(step.new).op)
        else {
            continue;
        };
        let up = match (op, constant(function, *by)) {
            (BinaryOp::Add, Some(1)) => true,
            (BinaryOp::Subtract, Some(1)) => false,
            (BinaryOp::Add, Some(by)) if by == low_mask(function.value(step.new).bits) => false,
            _ => continue,
        };
        let end = match (*a == step.new, *b == step.new) {
            (true, false) => *b,
            (false, true) => *a,
            _ => continue,
        };
        let [(from, first), _] = inputs[..] else {
            continue;
        };
        // The loop goes on while the two differ.
        let goes_on = if *then_ == step.header {
            Pred::Ne
        } else {
            Pred::Eq
        };
        if *pred != goes_on || from >= step.header {
            continue;
        }
        let Some(signed) = entered(function, step.header, from, first, end, up) else {
            continue;
        };
        let stays = match (signed, up) {
            (false, true) => Pred::Ult,
            (false, false) => Pred::Ugt,
            (true, true) => Pred::Slt,
            (true, false) => Pred::Sgt,
        };
        let pred = if *pred == Pred::Ne {
            stays
        } else {
            super::structure_loops::inverse(stays)
        };
        found.push((
            *cond,
            Op::Cmp {
                pred,
                a: step.new,
                b: end,
            },
        ));
    }
    let any = !found.is_empty();
    for (cond, op) in found {
        function.values[cond as usize].op = op;
    }
    any
}

/// Whether every way into `header` from `from` tests that `first` is below
/// `end`, or above it, and whether that test is signed.
fn entered(
    function: &Function,
    mut header: BlockId,
    mut from: BlockId,
    first: ValueId,
    end: ValueId,
    below: bool,
) -> Option<bool> {
    let same = |a: ValueId, b: ValueId| {
        a == b || constant(function, a).is_some() && constant(function, a) == constant(function, b)
    };
    for _ in 0..MAX_GUARDS {
        let block = &function.blocks[from as usize];
        if let Terminator::Branch { cond, then_, else_ } = block.term
            && then_ != else_
            && let Op::Cmp { pred, a, b } = function.value(cond).op
        {
            let pred = if then_ == header {
                pred
            } else {
                super::structure_loops::inverse(pred)
            };
            let (low, high) = if below { (first, end) } else { (end, first) };
            match pred {
                Pred::Ult | Pred::Slt if same(a, low) && same(b, high) => {
                    return Some(pred == Pred::Slt);
                }
                Pred::Ugt | Pred::Sgt if same(a, high) && same(b, low) => {
                    return Some(pred == Pred::Sgt);
                }
                _ => {}
            }
        }
        let [before] = block.preds[..] else {
            return None;
        };
        (header, from) = (from, before);
    }
    None
}

/// Move the steps of `function`'s loops; returns how many moved.
pub(super) fn run(function: &mut Function) -> u32 {
    if test_widened(function) {
        function.recount();
    }
    let steps = steps(function);
    if steps.is_empty() {
        return 0;
    }
    if test_order(function, &steps) {
        function.recount();
    }
    let mut uses = Uses::new(function, &steps);
    let (mut count, mut retested) = (0, false);
    for step in &steps {
        let before = test_new(function, &mut uses, step);
        let Some((place, moved)) = plan(function, &uses, step) else {
            if let Some((test, op)) = before {
                set_test(function, &mut uses, test, op);
            }
            continue;
        };
        retested |= before.is_some();
        if !moved.is_empty() {
            relocate(function, &mut uses, step.latch, place, moved);
            count += 1;
        }
    }
    if retested {
        function.recount();
    }
    count
}

/// Every loop variable that one operation with a constant steps.
fn steps(function: &Function) -> Vec<Step> {
    let mut steps = Vec::new();
    for (header, block) in function.blocks.iter().enumerate() {
        let header = header as BlockId;
        for &old in &block.phis {
            let Op::Phi { inputs, .. } = &function.value(old).op else {
                continue;
            };
            let mut back = inputs.iter().filter(|(from, _)| *from >= header);
            let (Some(&(latch, new)), None) = (back.next(), back.next()) else {
                continue;
            };
            if let Op::Bin(_, base, by) = function.value(new).op
                && base == old
                && matches!(function.value(by).op, Op::Const(_))
            {
                steps.push(Step {
                    header,
                    latch,
                    old,
                    new,
                });
            }
        }
    }
    steps
}

/// Make the loop's own test `old == k` one of the new value; returns the
/// test and what it was.
fn test_new(function: &mut Function, uses: &mut Uses, step: &Step) -> Option<(ValueId, Op)> {
    let by = match function.value(step.new).op {
        Op::Bin(BinaryOp::Add, _, by) => constant(function, by)?,
        Op::Bin(BinaryOp::Subtract, _, by) => constant(function, by)?.wrapping_neg(),
        _ => return None,
    };
    let (test, pred, last, end) = uses.of(step.old).iter().find_map(|read| {
        let test = read.by?;
        match function.value(test).op {
            Op::Cmp {
                pred: pred @ (Pred::Eq | Pred::Ne),
                a,
                b,
            } if a == step.old && uses.ends_pass(function, test, step.latch) => {
                Some((test, pred, b, constant(function, b)?.wrapping_add(by)))
            }
            _ => None,
        }
    })?;
    let like = function.value(last);
    let value = Value {
        op: Op::constant(end & low_mask(like.bits)),
        ..like.clone()
    };
    let end = add(function, value);
    let op = Op::Cmp {
        pred,
        a: step.new,
        b: end,
    };
    Some((test, set_test(function, uses, test, op)))
}

/// Give `test` another operation; returns the one it had.
fn set_test(function: &mut Function, uses: &mut Uses, test: ValueId, op: Op) -> Op {
    let old = std::mem::replace(&mut function.values[test as usize].op, op);
    old.for_each_operand(|operand| {
        if let Some(reads) = uses.reads.get_mut(&operand) {
            reads.retain(|read| read.by != Some(test));
        }
    });
    let home = uses.home[&test];
    function.value(test).op.for_each_operand(|operand| {
        if let Some(reads) = uses.reads.get_mut(&operand) {
            reads.push(Use {
                block: home,
                by: Some(test),
            });
        }
    });
    old
}

/// Move `moved` before the statement at `place` of `latch`.
fn relocate(
    function: &mut Function,
    uses: &mut Uses,
    latch: BlockId,
    mut place: usize,
    moved: Vec<ValueId>,
) {
    for id in &moved {
        let home = uses.home.insert(*id, latch).unwrap_or(latch);
        let body = &mut function.blocks[home as usize].body;
        if let Some(at) = body.iter().position(|other| other == id) {
            body.remove(at);
            place -= usize::from(home == latch && at < place);
        }
        function.value(*id).op.for_each_operand(|operand| {
            for read in uses.reads.get_mut(&operand).into_iter().flatten() {
                if read.by == Some(*id) {
                    read.block = latch;
                }
            }
        });
    }
    function.blocks[latch as usize]
        .body
        .splice(place..place, moved);
}

/// The blocks of the loop from `header` that `latch` closes.
fn members(function: &Function, header: BlockId, latch: BlockId) -> HashSet<BlockId> {
    let mut members = HashSet::from([header]);
    let mut pending = vec![latch];
    while let Some(block) = pending.pop() {
        if members.insert(block) {
            pending.extend(&function.blocks[block as usize].preds);
        }
    }
    members
}

/// Where in the latch the step goes, and the values to move there: the
/// step and the comparisons of it that only the latch's end reads. Nothing
/// moves where the old value is not read after the step.
fn plan(function: &Function, uses: &Uses, step: &Step) -> Option<(usize, Vec<ValueId>)> {
    let body = &function.blocks[step.latch as usize].body;
    let place_of = |block: BlockId, by: Option<ValueId>| {
        by.and_then(|by| {
            let body = &function.blocks[block as usize].body;
            body.iter().position(|&id| id == by)
        })
        .unwrap_or(usize::MAX)
    };
    let mut tests = Vec::new();
    let mut place = body.len();
    for read in uses.of(step.new) {
        if read.block != step.latch {
            return None;
        }
        let Some(by) = read.by else {
            continue;
        };
        if uses.ends_pass(function, by, step.latch) {
            tests.push(by);
        } else {
            place = place.min(place_of(step.latch, read.by));
        }
    }
    // A test past the place stays: what else it reads may be made after it.
    let before = |test: &ValueId| place_of(step.latch, Some(*test)) < place;
    let mut moved = vec![step.new];
    moved.extend(tests.iter().copied().filter(before));
    let from = *uses.home.get(&step.new)?;
    let start = place_of(from, Some(step.new));
    let members = members(function, step.header, step.latch);
    let mut overlaps = false;
    for read in uses.of(step.old) {
        if read
            .by
            .is_some_and(|by| moved.contains(&by) || tests.contains(&by))
        {
            continue;
        }
        let last = read.block == step.latch;
        let at = if last || read.block == from {
            place_of(read.block, read.by)
        } else {
            0
        };
        if !members.contains(&read.block)
            || (last && at >= place)
            || read
                .by
                .is_some_and(|by| last && uses.ends_pass(function, by, step.latch))
        {
            return None;
        }
        overlaps |= read.block > from || (read.block == from && at > start);
    }
    if !overlaps {
        moved.clear();
    }
    Some((place, moved))
}
