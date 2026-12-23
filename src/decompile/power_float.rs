//! PowerPC scalar floating-point values that print as C floating-point
//! expressions.
//!
//! The IR keeps an FPR as 64 integer bits: `Value::PowerFloat` computes the
//! double an FPR holds from other FPRs. Text that does arithmetic on those
//! bits as integers would say something else than the instruction does, so
//! a value prints as `a + b` only where everything it touches is a floating-
//! point value too: its operands are floating-point values or loads the text
//! prints as `float` or `double`, and every reader of its result is another
//! such operation (or a join of such values). A local that holds only such
//! values is declared `float` or `double`. Anything else keeps the
//! call-style text (`__ppc_fadds(a, b)`) of an operation on bits.
//!
//! The proof is a greatest fixed point: every candidate is assumed to
//! qualify and is removed when an operand or a reader does not.

use super::super::calls::CallTable;
use super::super::emit::{self, Node, Stmt, Tree, VarIx};
use super::super::hir::{Function, IntrinsicDef, Op, RetLoc, Terminator, ValueId, ValueOp};
use crate::ir::PowerFloatOp;

/// The precision a floating-point value has: PowerPC holds a single widened
/// in the FPR, so an operation of the single forms is a `float`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Lane {
    Float,
    Double,
}

impl Lane {
    pub(super) fn ty(self) -> &'static str {
        match self {
            Self::Float => "float",
            Self::Double => "double",
        }
    }
}

pub(super) struct Plan {
    /// The lane of each value that prints as a floating-point expression.
    lanes: Vec<Option<Lane>>,
    /// Whether each `PowerFloat` operation prints as an expression of its
    /// operands (its result may be an integer or a relation).
    printable: Vec<bool>,
    /// The type of each local that holds only floating-point values.
    locals: Vec<Option<Lane>>,
    /// Every return that shows F1 returns a floating-point value, so the
    /// function is declared to return one.
    returns: bool,
    /// Some return shows F1.
    shows_f1: bool,
}

/// The operation and precision of a `PowerFloat` intrinsic value.
pub(super) fn operation(
    function: &Function,
    id: ValueId,
) -> Option<(PowerFloatOp, bool, &[ValueId])> {
    let Op::Intrinsic { name, args } = &function.value(id).op else {
        return None;
    };
    match function.intrinsics.get(*name as usize)? {
        IntrinsicDef::Value {
            op: ValueOp::PowerFloat { op, single },
        } => Some((*op, *single, args)),
        _ => None,
    }
}

/// The operations that print as C operators, calls of the C library or
/// conversions; the others keep the call-style text of an operation on bits
/// (the estimates, whose result the architecture only bounds, and the
/// conversions that read or write integers).
fn expression(op: PowerFloatOp) -> bool {
    use PowerFloatOp::*;
    matches!(
        op,
        Add | Subtract
            | Multiply
            | Divide
            | MultiplyAdd
            | MultiplySubtract
            | NegatedMultiplyAdd
            | NegatedMultiplySubtract
            | Select
            | SquareRoot
            | RoundToSingle
            | SingleToDouble
            | DoubleToSingle
            | CompareLess
            | CompareGreater
            | CompareEqual
            | CompareUnordered
    )
}

/// Whether the operation's result is a floating-point value.
fn produces_float(op: PowerFloatOp) -> bool {
    use PowerFloatOp::*;
    !matches!(
        op,
        ToInt32
            | ToInt32TowardZero
            | ToInt64
            | ToInt64TowardZero
            | DoubleToSingle
            | CompareLess
            | CompareGreater
            | CompareEqual
            | CompareUnordered
    )
}

impl Plan {
    /// The plan of a function, when it has a `PowerFloat` operation. A
    /// value the function returns in F1 is a floating-point value when every
    /// such return is; otherwise none is, and the returns show bits.
    pub(super) fn prove(
        function: &Function,
        tree: &Tree,
        calls: &CallTable,
        big_endian: bool,
    ) -> Option<Self> {
        let plan = Self::solve(function, tree, calls, big_endian, true)?;
        if plan.returns || !plan.shows_f1 {
            return Some(plan);
        }
        Self::solve(function, tree, calls, big_endian, false)
    }

    fn solve(
        function: &Function,
        tree: &Tree,
        calls: &CallTable,
        big_endian: bool,
        f1_is_float: bool,
    ) -> Option<Self> {
        let count = function.values.len();
        let operations: Vec<ValueId> = (0..count as ValueId)
            .filter(|&id| operation(function, id).is_some())
            .collect();
        if operations.is_empty() {
            return None;
        }
        let mut readers: Vec<Vec<ValueId>> = vec![Vec::new(); count];
        let mut outside = vec![false; count];
        let mut f1_returns: Vec<ValueId> = Vec::new();
        for block in &function.blocks {
            for &id in &block.phis {
                function
                    .value(id)
                    .op
                    .for_each_operand(|operand| readers[operand as usize].push(id));
            }
            // What a statement reads is what the text shows of it: a call
            // lists registers it passes no argument in.
            let mut shown = Vec::new();
            for &id in &block.body {
                emit::printed_operands(function, calls, id, &mut shown);
                for &operand in &shown {
                    readers[operand as usize].push(id);
                }
            }
            match &block.term {
                // The registers a return only observes are not shown.
                Terminator::Return { values, target, .. } => {
                    let shown = emit::float_returned(function, values);
                    for &(location, value) in values.iter() {
                        match location {
                            RetLoc::Live(_) | RetLoc::Preserved(_) | RetLoc::Memory(_) => {}
                            // F1 is shown as a floating-point value where the
                            // function returns one; elsewhere a return only
                            // observes it.
                            RetLoc::Vector(var) if function.var_is(var, "ppc_f1") => {
                                if shown == Some(value) {
                                    f1_returns.push(value);
                                    if !f1_is_float {
                                        outside[value as usize] = true;
                                    }
                                }
                            }
                            _ => outside[value as usize] = true,
                        }
                    }
                    if let Some(target) = target {
                        outside[*target as usize] = true;
                    }
                }
                term => term.for_each_operand(|operand| outside[operand as usize] = true),
            }
        }
        // A join nothing printed reads (the registers a return only
        // observes) does not constrain the values that reach it.
        let mut live = vec![false; count];
        loop {
            let mut changed = false;
            for id in 0..count {
                if live[id] {
                    continue;
                }
                let read = outside[id]
                    || readers[id].iter().any(|&reader| {
                        !matches!(function.value(reader).op, Op::Phi { .. })
                            || live[reader as usize]
                    });
                if read {
                    live[id] = true;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        let mut plan = Plan {
            lanes: vec![None; count],
            printable: vec![false; count],
            locals: vec![None; tree.vars.len()],
            returns: false,
            shows_f1: !f1_returns.is_empty(),
        };
        // Candidates: every operation, and every join of values.
        let mut qualifies = vec![false; count];
        for &id in &operations {
            if operation(function, id).is_some_and(|(op, _, _)| expression(op)) {
                plan.printable[id as usize] = true;
                qualifies[id as usize] = true;
            }
        }
        let phis: Vec<ValueId> = (0..count as ValueId)
            .filter(|&id| matches!(function.value(id).op, Op::Phi { .. }))
            .collect();
        for &id in &phis {
            qualifies[id as usize] = true;
        }
        let load = |id: ValueId, bits: u16| {
            tree.var(id).is_none()
                && matches!(function.value(id).op, Op::Load { .. })
                && function.value(id).bits == bits
        };
        // The load an operand reads, as the text prints it: the memory
        // word of big-endian code is a swap of the load.
        let memory_load = |id: ValueId, bits: u16| {
            let swapped = emit::whole_byte_swap(function, id);
            tree.var(id).is_none()
                && match (swapped, big_endian) {
                    (Some(inner), true) => load(inner, bits),
                    (None, false) => load(id, bits),
                    _ => false,
                }
        };
        loop {
            let mut changed = false;
            for &id in operations.iter().chain(&phis) {
                if !qualifies[id as usize] {
                    continue;
                }
                let mut keep = true;
                if let Some((op, _, args)) = operation(function, id) {
                    keep = args.len() == op.operand_count()
                        && args.iter().all(|&arg| {
                            if op == PowerFloatOp::SingleToDouble {
                                memory_load(arg, 32)
                            } else {
                                qualifies[arg as usize] && produces(function, arg)
                                    || memory_load(arg, 64)
                            }
                        });
                    if keep && op == PowerFloatOp::DoubleToSingle {
                        keep = only_stored(function, &readers, id, big_endian);
                    }
                    if !keep {
                        plan.printable[id as usize] = false;
                    }
                    // The reader of a result that is not a floating-point
                    // value is not ours to prove.
                    if keep && produces_float(op) {
                        keep = readers_ok(
                            &readers[id as usize],
                            outside[id as usize],
                            &qualifies,
                            &live,
                            &plan,
                            function,
                        );
                    }
                } else if let Op::Phi { inputs, .. } = &function.value(id).op {
                    keep = inputs
                        .iter()
                        .all(|&(_, input)| qualifies[input as usize] && produces(function, input))
                        && readers_ok(
                            &readers[id as usize],
                            outside[id as usize],
                            &qualifies,
                            &live,
                            &plan,
                            function,
                        );
                }
                if !keep {
                    qualifies[id as usize] = false;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        // Lanes: single forms and widened singles are floats.
        for &id in &operations {
            let (op, single, args) = operation(function, id)?;
            if !(qualifies[id as usize] && produces_float(op)) {
                continue;
            }
            let lane = |args: &[ValueId], index: usize| {
                args.get(index)
                    .and_then(|&arg| plan.lanes[arg as usize])
                    .unwrap_or(Lane::Double)
            };
            plan.lanes[id as usize] = Some(match op {
                PowerFloatOp::SingleToDouble | PowerFloatOp::RoundToSingle => Lane::Float,
                _ if single => Lane::Float,
                PowerFloatOp::Select => lane(args, 1),
                _ => Lane::Double,
            });
        }
        for &id in &phis {
            if qualifies[id as usize] {
                plan.lanes[id as usize] = Some(Lane::Double);
            }
        }
        plan.returns = f1_is_float
            && !f1_returns.is_empty()
            && f1_returns.iter().all(|&value| plan.lane(value).is_some());
        plan.type_locals(function, tree);
        Some(plan)
    }

    /// The locals that only floating-point values are assigned to.
    fn type_locals(&mut self, function: &Function, tree: &Tree) {
        let _ = function;
        let mut lanes: Vec<Option<Lane>> = vec![None; tree.vars.len()];
        let mut poisoned = vec![false; tree.vars.len()];
        fn walk(nodes: &[Node], plan: &Plan, lanes: &mut [Option<Lane>], poisoned: &mut [bool]) {
            for node in nodes {
                match node {
                    Node::Stmt(Stmt::Assign { var, value })
                    | Node::Stmt(Stmt::Copy { var, source: value }) => {
                        let var = *var as usize;
                        match plan.lanes[*value as usize] {
                            Some(lane) => {
                                lanes[var] = Some(match (lanes[var], lane) {
                                    (Some(Lane::Float), Lane::Float) | (None, Lane::Float) => {
                                        Lane::Float
                                    }
                                    _ => Lane::Double,
                                });
                            }
                            None => poisoned[var] = true,
                        }
                    }
                    Node::Stmt(Stmt::Move { dst, src }) => {
                        poisoned[*dst as usize] = true;
                        poisoned[*src as usize] = true;
                    }
                    Node::If { then_, else_, .. } => {
                        walk(then_, plan, lanes, poisoned);
                        walk(else_, plan, lanes, poisoned);
                    }
                    Node::While { prelude, body, .. } => {
                        walk(prelude, plan, lanes, poisoned);
                        walk(body, plan, lanes, poisoned);
                    }
                    Node::DoWhile { body, .. } | Node::Loop { body, .. } => {
                        walk(body, plan, lanes, poisoned)
                    }
                    Node::Switch { cases, default, .. } => {
                        for case in cases {
                            walk(&case.body, plan, lanes, poisoned);
                        }
                        if let Some(default) = default {
                            walk(default, plan, lanes, poisoned);
                        }
                    }
                    _ => {}
                }
            }
        }
        walk(&tree.nodes, self, &mut lanes, &mut poisoned);
        for (var, lane) in lanes.into_iter().enumerate() {
            if !poisoned[var] {
                self.locals[var] = lane;
            }
        }
    }

    /// The lane a value prints as, when it prints as a floating-point
    /// expression.
    pub(super) fn lane(&self, id: ValueId) -> Option<Lane> {
        self.lanes.get(id as usize).copied().flatten()
    }

    /// Whether a `PowerFloat` operation prints as an expression of its
    /// operands.
    pub(super) fn printable(&self, id: ValueId) -> bool {
        self.printable.get(id as usize).copied().unwrap_or(false)
    }

    /// Whether the function returns a floating-point value in F1.
    pub(super) fn returns_float(&self) -> bool {
        self.returns
    }

    /// The type of a local that holds only floating-point values.
    pub(super) fn local(&self, var: VarIx) -> Option<&'static str> {
        self.locals
            .get(var as usize)
            .copied()
            .flatten()
            .map(Lane::ty)
    }
}

/// Whether a value is a floating-point value or join (its qualification is
/// the caller's).
fn produces(function: &Function, id: ValueId) -> bool {
    match &function.value(id).op {
        Op::Phi { .. } => true,
        _ => operation(function, id).is_some_and(|(op, _, _)| produces_float(op)),
    }
}

/// Whether every reader of a value is an operation that prints as an
/// expression, or a join that qualifies, and no terminator reads it.
fn readers_ok(
    readers: &[ValueId],
    read_outside: bool,
    qualifies: &[bool],
    live: &[bool],
    plan: &Plan,
    function: &Function,
) -> bool {
    !read_outside
        && readers.iter().all(|&reader| {
            if let Op::Phi { .. } = function.value(reader).op {
                qualifies[reader as usize] || !live[reader as usize]
            } else if operation(function, reader).is_some() {
                plan.printable[reader as usize] && qualifies[reader as usize]
            } else if let Op::FloatCmp { compare, .. } = function.value(reader).op {
                // The relation shows the operands of its compare.
                plan.printable[compare as usize] && qualifies[compare as usize]
            } else {
                false
            }
        })
}

/// Whether a narrowed double is only stored: through the byte swap of
/// big-endian memory, or directly in little-endian memory.
fn only_stored(
    function: &Function,
    readers: &[Vec<ValueId>],
    id: ValueId,
    big_endian: bool,
) -> bool {
    let stores = |value: ValueId, readers: &[ValueId]| {
        !readers.is_empty()
            && readers.iter().all(
                |&reader| matches!(function.value(reader).op, Op::Store { v, .. } if v == value),
            )
    };
    match readers[id as usize].as_slice() {
        [swap] if big_endian => {
            emit::whole_byte_swap(function, *swap) == Some(id)
                && stores(*swap, &readers[*swap as usize])
        }
        _ if !big_endian => stores(id, &readers[id as usize]),
        _ => false,
    }
}
