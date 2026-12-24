//! Loops as source code writes them (the source-structure layer,
//! `PassSet::SOURCE_STRUCTURE`, docs/pseudocode-semantics.md "Source
//! structure").
//!
//! A compiler that rotates `while (c) body` tests `c` once before the loop
//! and again at its end: `if (c) do body while (c);`. The layout prints that
//! shape as it is, a guard and a `do`/`while`. Where the guard's test prints
//! the same text as the loop's own test, and nothing runs between the guard
//! and the loop, the two are one `while (c) body`: at entry the loop's test
//! reads what the guard read, and after each pass it reads what the
//! `do`/`while` read. Two shapes are rewritten:
//!
//! * `if (c) { do body while (c); }`, with nothing else in the arm that
//!   holds the loop and nothing in the other arm, becomes `while (c) body`;
//! * `if (!c) T; do body while (c); R`, where `T` never falls through and
//!   is the same code as `R`, everything after the loop in its list, becomes
//!   `while (c) body; R`. `T` is then a copy of the code the loop leaves to
//!   (a copied tail, or a jump to it).
//!
//! The tests are compared as the text prints them: the same variable, or
//! the same operation of the same width on operands that compare the same,
//! a load at the same address included (the text reads memory again at each
//! test, as the guard and the `do`/`while` did). A comparison and its
//! inverse are opposite tests, and a comparison with its operands swapped
//! (`y > x` for `x < y`) is the same test. Nothing else is rewritten.

use super::dom::NONE;
use super::emit::{Cond, Node, Stmt};
use super::hir::{Function, Op, Pred, ValueId};

/// Operations compared below one test.
const MAX_DEPTH: u32 = 24;
/// Nested node lists visited.
const MAX_NESTING: usize = 256;

/// How two tests relate when both are evaluated in the same state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Relation {
    Same,
    Opposite,
    Unknown,
}

pub(super) struct Tests<'a> {
    pub(super) function: &'a Function,
    pub(super) var_of: &'a [u32],
}

impl Tests<'_> {
    pub(super) fn var(&self, value: ValueId) -> u32 {
        self.var_of.get(value as usize).copied().unwrap_or(NONE)
    }

    /// Whether two values print as the same expression of the same
    /// variables and constants.
    fn same_value(&self, a: ValueId, b: ValueId, depth: u32) -> bool {
        if a == b {
            return true;
        }
        if depth > MAX_DEPTH {
            return false;
        }
        let (var_a, var_b) = (self.var(a), self.var(b));
        if var_a != NONE || var_b != NONE {
            return var_a == var_b;
        }
        let (x, y) = (self.function.value(a), self.function.value(b));
        if x.bits != y.bits {
            return false;
        }
        let same = |p: ValueId, q: ValueId| self.same_value(p, q, depth + 1);
        match (&x.op, &y.op) {
            (Op::Const(p), Op::Const(q)) => {
                let mask = if x.bits >= 128 {
                    u128::MAX
                } else {
                    (1u128 << x.bits) - 1
                };
                p.get() & mask == q.get() & mask
            }
            (Op::LiveIn(p), Op::LiveIn(q)) => p == q,
            (Op::SlotAddr(p), Op::SlotAddr(q)) => p == q,
            (Op::Bin(o, p1, p2), Op::Bin(q, q1, q2)) => o == q && same(*p1, *q1) && same(*p2, *q2),
            (Op::Not(p), Op::Not(q)) | (Op::Neg(p), Op::Neg(q)) => same(*p, *q),
            (Op::Ext { signed: s, v: p }, Op::Ext { signed: t, v: q }) => s == t && same(*p, *q),
            (Op::Extract { lo: l, v: p }, Op::Extract { lo: m, v: q }) => l == m && same(*p, *q),
            (
                Op::Cmp {
                    pred: p,
                    a: p1,
                    b: p2,
                },
                Op::Cmp {
                    pred: q,
                    a: q1,
                    b: q2,
                },
            ) => p == q && same(*p1, *q1) && same(*p2, *q2),
            (Op::Load { addr: p, .. }, Op::Load { addr: q, .. }) => same(*p, *q),
            _ => false,
        }
    }

    /// How the tests `a` and `b` relate.
    fn relation(&self, a: Cond, b: Cond) -> Relation {
        if self.same_value(a.value, b.value, 0) {
            return if a.negate == b.negate {
                Relation::Same
            } else {
                Relation::Opposite
            };
        }
        // `x < y` and `x >= y`, or `y > x`: one comparison, its inverse or
        // its operands swapped, printed in place.
        if self.var(a.value) == NONE && self.var(b.value) == NONE {
            let (x, y) = (self.function.value(a.value), self.function.value(b.value));
            if let (
                Op::Cmp {
                    pred: p,
                    a: p1,
                    b: p2,
                },
                Op::Cmp {
                    pred: q,
                    a: q1,
                    b: q2,
                },
            ) = (&x.op, &y.op)
            {
                let straight = self.same_value(*p1, *q1, 1) && self.same_value(*p2, *q2, 1);
                let crossed = self.same_value(*p1, *q2, 1) && self.same_value(*p2, *q1, 1);
                let equal = (straight && p == q) || (crossed && *p == swapped(*q));
                let inverted =
                    (straight && inverse(*p) == *q) || (crossed && inverse(*p) == swapped(*q));
                let same_polarity = a.negate == b.negate;
                if equal {
                    return if same_polarity {
                        Relation::Same
                    } else {
                        Relation::Opposite
                    };
                }
                if inverted {
                    return if same_polarity {
                        Relation::Opposite
                    } else {
                        Relation::Same
                    };
                }
            }
        }
        Relation::Unknown
    }

    /// Whether two node lists are the same code: the same nodes, and edge
    /// copies of values that print the same into the same variables.
    pub(super) fn same_code(&self, a: &[&Node], b: &[&Node]) -> bool {
        a.len() == b.len()
            && a.iter().zip(b).all(|(x, y)| match (x, y) {
                (
                    Node::Stmt(Stmt::Copy { var: p, source: x }),
                    Node::Stmt(Stmt::Copy { var: q, source: y }),
                ) => p == q && self.same_value(*x, *y, 0),
                (x, y) => x == y,
            })
    }
}

/// The comparison with its operands swapped: `x < y` is `y > x`.
fn swapped(pred: Pred) -> Pred {
    match pred {
        Pred::Eq => Pred::Eq,
        Pred::Ne => Pred::Ne,
        Pred::Ult => Pred::Ugt,
        Pred::Ugt => Pred::Ult,
        Pred::Ule => Pred::Uge,
        Pred::Uge => Pred::Ule,
        Pred::Slt => Pred::Sgt,
        Pred::Sgt => Pred::Slt,
        Pred::Sle => Pred::Sge,
        Pred::Sge => Pred::Sle,
    }
}

/// The comparison that holds exactly when `pred` does not.
pub(super) fn inverse(pred: Pred) -> Pred {
    match pred {
        Pred::Eq => Pred::Ne,
        Pred::Ne => Pred::Eq,
        Pred::Ult => Pred::Uge,
        Pred::Uge => Pred::Ult,
        Pred::Ule => Pred::Ugt,
        Pred::Ugt => Pred::Ule,
        Pred::Slt => Pred::Sge,
        Pred::Sge => Pred::Slt,
        Pred::Sle => Pred::Sgt,
        Pred::Sgt => Pred::Sle,
    }
}

/// A node that prints nothing and does nothing the tests could read: a label
/// no jump names, or a memory join.
pub(super) fn silent(node: &Node, label_used: &[bool]) -> bool {
    match node {
        Node::Label(block) => !label_used.get(*block as usize).copied().unwrap_or(true),
        Node::Stmt(Stmt::MemJoin { .. }) => true,
        _ => false,
    }
}

fn shown<'n>(nodes: &'n [Node], label_used: &[bool]) -> Vec<&'n Node> {
    nodes
        .iter()
        .filter(|node| !silent(node, label_used))
        .collect()
}

/// Whether no node of the list prints anything.
fn none_shown(nodes: &[Node], label_used: &[bool]) -> bool {
    nodes.iter().all(|node| silent(node, label_used))
}

/// Whether control never runs past the end of the list.
pub(super) fn ends_explicitly(nodes: &[&Node]) -> bool {
    ends_with(nodes.last().copied())
}

/// Whether control never runs past `last`, the last node of a list.
fn ends_with(last: Option<&Node>) -> bool {
    match last {
        Some(
            Node::Exit { .. } | Node::Break { .. } | Node::Continue { .. } | Node::Goto { .. },
        ) => true,
        Some(Node::If { then_, else_, .. }) => ends_with(then_.last()) && ends_with(else_.last()),
        _ => false,
    }
}

/// Whether the list names a label some jump uses.
fn names_used_label(nodes: &[Node], label_used: &[bool]) -> bool {
    nodes.iter().any(|node| match node {
        Node::Label(block) => label_used.get(*block as usize).copied().unwrap_or(true),
        Node::If { then_, else_, .. } => {
            names_used_label(then_, label_used) || names_used_label(else_, label_used)
        }
        Node::While { prelude, body, .. } => {
            names_used_label(prelude, label_used) || names_used_label(body, label_used)
        }
        Node::DoWhile { body, .. } | Node::Loop { body, .. } => names_used_label(body, label_used),
        Node::Switch { cases, default, .. } => {
            cases
                .iter()
                .any(|case| names_used_label(&case.body, label_used))
                || default
                    .as_ref()
                    .is_some_and(|body| names_used_label(body, label_used))
        }
        _ => false,
    })
}

/// Rewrite every rotated loop of the tree as a `while`; returns how many.
pub(crate) fn unrotate(
    function: &Function,
    var_of: &[u32],
    nodes: &mut Vec<Node>,
    label_used: &[bool],
) -> u32 {
    let tests = Tests { function, var_of };
    let mut count = 0;
    visit(&tests, nodes, label_used, 0, &mut count);
    count
}

fn visit(
    tests: &Tests<'_>,
    nodes: &mut Vec<Node>,
    label_used: &[bool],
    depth: usize,
    count: &mut u32,
) {
    if depth > MAX_NESTING {
        return;
    }
    for node in nodes.iter_mut() {
        match node {
            Node::If { then_, else_, .. } => {
                visit(tests, then_, label_used, depth + 1, count);
                visit(tests, else_, label_used, depth + 1, count);
            }
            Node::While { prelude, body, .. } => {
                visit(tests, prelude, label_used, depth + 1, count);
                visit(tests, body, label_used, depth + 1, count);
            }
            Node::DoWhile { body, .. } | Node::Loop { body, .. } => {
                visit(tests, body, label_used, depth + 1, count);
            }
            Node::Switch { cases, default, .. } => {
                for case in cases {
                    visit(tests, &mut case.body, label_used, depth + 1, count);
                }
                if let Some(default) = default {
                    visit(tests, default, label_used, depth + 1, count);
                }
            }
            _ => {}
        }
    }
    let mut index = 0;
    while index < nodes.len() {
        if wrapped(tests, nodes, index, label_used) || guarded(tests, nodes, index, label_used) {
            *count += 1;
        }
        index += 1;
    }
}

/// The loop of an arm that holds nothing else: its index.
fn only_loop(arm: &[Node], label_used: &[bool]) -> Option<usize> {
    let mut found = None;
    for (index, node) in arm.iter().enumerate() {
        if silent(node, label_used) {
            continue;
        }
        if found.is_some() || !matches!(node, Node::DoWhile { .. }) {
            return None;
        }
        found = Some(index);
    }
    found
}

/// The silent nodes of a list, in order.
fn silent_nodes(nodes: &[Node], label_used: &[bool]) -> Vec<Node> {
    nodes
        .iter()
        .filter(|node| silent(node, label_used))
        .cloned()
        .collect()
}

/// `if (c) { do body while (c); }` at `index`: becomes `while (c) body`.
fn wrapped(tests: &Tests<'_>, nodes: &mut Vec<Node>, index: usize, label_used: &[bool]) -> bool {
    let Node::If {
        cond, then_, else_, ..
    } = &nodes[index]
    else {
        return false;
    };
    let (arm, other, at, wanted) =
        match (only_loop(then_, label_used), only_loop(else_, label_used)) {
            (Some(at), None) if none_shown(else_, label_used) => (then_, else_, at, Relation::Same),
            (None, Some(at)) if none_shown(then_, label_used) => {
                (else_, then_, at, Relation::Opposite)
            }
            _ => return false,
        };
    let Node::DoWhile {
        latch,
        body,
        cond: test,
    } = &arm[at]
    else {
        return false;
    };
    if tests.relation(*cond, *test) != wanted {
        return false;
    }
    // The silent nodes of both arms print nothing: they stand where the
    // `if` stood, before the loop.
    let mut replacement = silent_nodes(other, label_used);
    replacement.extend(silent_nodes(arm, label_used));
    replacement.push(Node::While {
        header: *latch,
        prelude: Vec::new(),
        cond: *test,
        body: body.clone(),
    });
    nodes.splice(index..=index, replacement);
    true
}

/// `if (!c) T; do body while (c); R` at `index`, `T` the same code as `R`:
/// becomes `while (c) body; R`.
fn guarded(tests: &Tests<'_>, nodes: &mut Vec<Node>, index: usize, label_used: &[bool]) -> bool {
    let Node::If {
        cond, then_, else_, ..
    } = &nodes[index]
    else {
        return false;
    };
    // The arm the guard leaves by, and the test that leads there.
    let (left, leave) = match (none_shown(then_, label_used), none_shown(else_, label_used)) {
        (false, true) => (then_, *cond),
        (true, false) => (
            else_,
            Cond {
                value: cond.value,
                negate: !cond.negate,
            },
        ),
        _ => return false,
    };
    let left_shown = shown(left, label_used);
    if !ends_explicitly(&left_shown) || names_used_label(left, label_used) {
        return false;
    }
    // Nothing but silent nodes between the guard and the loop.
    let mut at = index + 1;
    while at < nodes.len() && silent(&nodes[at], label_used) {
        at += 1;
    }
    let Some(Node::DoWhile { cond: test, .. }) = nodes.get(at) else {
        return false;
    };
    if tests.relation(leave, *test) != Relation::Opposite {
        return false;
    }
    let after = &nodes[at + 1..];
    let rest = shown(after, label_used);
    // `T` is `R` itself, or a jump to the label `R` starts with.
    let first = after
        .iter()
        .find(|node| !matches!(node, Node::Stmt(Stmt::MemJoin { .. })));
    let same = tests.same_code(&left_shown, &rest)
        || matches!(
            (left_shown.as_slice(), first),
            ([Node::Goto { target, .. }], Some(Node::Label(label))) if target == label
        );
    if rest.is_empty() || !same {
        return false;
    }
    let mut kept = silent_nodes(then_, label_used);
    kept.extend(silent_nodes(else_, label_used));
    let Node::DoWhile { latch, body, cond } = nodes[at].clone() else {
        return false;
    };
    nodes[at] = Node::While {
        header: latch,
        prelude: Vec::new(),
        cond,
        body,
    };
    nodes.splice(index..=index, kept);
    true
}

/// A value the text holds at a point, as a symbol plus a constant: the
/// constant alone (`base` none), an entry value the text prints by name
/// plus a constant, or the value some variable held at a point plus a
/// constant (`rdi + 0x80`, `v1 + 0x30`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Affine {
    base: Option<Symbol>,
    offset: u128,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Symbol {
    /// An entry value printed by name; it never changes.
    Entry(ValueId),
    /// What a variable held while its version was this number.
    Held(u32, u32),
}

/// What the text holds at a point: the value of each variable as far as
/// it is known, and the version of each variable's unknown value, which
/// changes wherever the variable may change. Versions come from one
/// counter, so no two points that may hold different values share one.
#[derive(Debug, Clone, Default)]
struct Known {
    values: std::collections::HashMap<u32, Affine>,
    versions: std::collections::HashMap<u32, u32>,
}

impl Known {
    /// What `var` holds: its known value, or its unknown value as a
    /// symbol of its version.
    fn read(&mut self, var: u32, fresh: &mut u32) -> Affine {
        if let Some(value) = self.values.get(&var) {
            return *value;
        }
        let version = *self.versions.entry(var).or_insert_with(|| {
            *fresh += 1;
            *fresh
        });
        Affine {
            base: Some(Symbol::Held(var, version)),
            offset: 0,
        }
    }

    /// `var` now holds `value` (or something unknown).
    fn set(&mut self, var: u32, value: Option<Affine>, fresh: &mut u32) {
        *fresh += 1;
        self.versions.insert(var, *fresh);
        match value {
            Some(value) => {
                self.values.insert(var, value);
            }
            None => {
                self.values.remove(&var);
            }
        }
    }

    /// Nothing is known any more: every variable may hold anything.
    fn clear(&mut self, fresh: &mut u32) {
        self.values.clear();
        // A variable without a version yet takes a new one when it is
        // read after this point.
        for version in self.versions.values_mut() {
            *fresh += 1;
            *version = *fresh;
        }
    }
}

/// Operations evaluated below one test of `entry_tests`: each has at most
/// two operands, so at most `1 << MAX_EVAL_DEPTH` values are evaluated.
const MAX_EVAL_DEPTH: u32 = 8;

/// The value `value` prints as where the variables hold `known`: a
/// variable by what it holds, a constant, an entry value printed by name,
/// or an integer operation of such operands printed in place, as far as
/// it is a symbol plus a constant. Anything else (a load, a call's result
/// read in place) is not known.
fn evaluate(
    tests: &Tests<'_>,
    value: ValueId,
    known: &mut Known,
    fresh: &mut u32,
    depth: u32,
) -> Option<Affine> {
    if depth > MAX_EVAL_DEPTH {
        return None;
    }
    let var = tests.var(value);
    if var != NONE {
        return Some(known.read(var, fresh));
    }
    let node = tests.function.value(value);
    if node.class != super::hir::Class::Int || node.bits == 0 || node.bits > 64 {
        return None;
    }
    let bits = node.bits;
    let all = super::eval::mask(bits);
    let constant = |offset: u128| Affine {
        base: None,
        offset: offset & all,
    };
    let operand = |id: ValueId, known: &mut Known, fresh: &mut u32| {
        if tests.function.value(id).bits != bits {
            return None;
        }
        evaluate(tests, id, known, fresh, depth + 1)
    };
    use crate::ir::BinaryOp;
    match &node.op {
        Op::Const(value) => Some(constant(value.get())),
        Op::LiveIn(_) => Some(Affine {
            base: Some(Symbol::Entry(value)),
            offset: 0,
        }),
        Op::Bin(op @ (BinaryOp::Add | BinaryOp::Subtract), left, right) => {
            let (left, right) = (
                operand(*left, known, fresh)?,
                operand(*right, known, fresh)?,
            );
            let add = matches!(op, BinaryOp::Add);
            match (left.base, right.base) {
                // A symbol plus or minus a constant.
                (_, None) => Some(Affine {
                    base: left.base,
                    offset: super::eval::binary(*op, left.offset, right.offset, bits),
                }),
                (None, Some(_)) if add => Some(Affine {
                    base: right.base,
                    offset: (left.offset.wrapping_add(right.offset)) & all,
                }),
                // The same symbol taken from itself.
                (Some(a), Some(b)) if !add && a == b => {
                    Some(constant(left.offset.wrapping_sub(right.offset)))
                }
                _ => None,
            }
        }
        Op::Bin(op @ (BinaryOp::And | BinaryOp::Or | BinaryOp::Xor), left, right) => {
            let (left, right) = (
                operand(*left, known, fresh)?,
                operand(*right, known, fresh)?,
            );
            (left.base.is_none() && right.base.is_none())
                .then(|| constant(super::eval::binary(*op, left.offset, right.offset, bits)))
        }
        Op::Not(inner) => {
            let inner = operand(*inner, known, fresh)?;
            inner.base.is_none().then(|| constant(!inner.offset))
        }
        Op::Neg(inner) => {
            let inner = operand(*inner, known, fresh)?;
            inner
                .base
                .is_none()
                .then(|| constant(inner.offset.wrapping_neg()))
        }
        Op::Cmp { pred, a, b } if bits == 1 => {
            let width = tests.function.value(*a).bits;
            if width == 0 || width > 64 || tests.function.value(*b).bits != width {
                return None;
            }
            let left = evaluate(tests, *a, known, fresh, depth + 1)?;
            let right = evaluate(tests, *b, known, fresh, depth + 1)?;
            let holds = match (left.base, right.base) {
                (None, None) => super::eval::compare(*pred, left.offset, right.offset, width),
                // One symbol plus two constants: equal exactly when the
                // constants are, whatever the symbol holds (the sums wrap
                // alike). An order depends on the symbol.
                (Some(x), Some(y)) if x == y && matches!(pred, Pred::Eq | Pred::Ne) => {
                    super::eval::compare(*pred, left.offset, right.offset, width)
                }
                _ => return None,
            };
            Some(constant(u128::from(holds)))
        }
        Op::Ext { signed, v } => {
            let width = tests.function.value(*v).bits;
            if width == 0 || width >= bits {
                return None;
            }
            let inner = evaluate(tests, *v, known, fresh, depth + 1)?;
            if inner.base.is_some() {
                return None;
            }
            let sign = 1u128 << (width - 1);
            Some(constant(if *signed && inner.offset & sign != 0 {
                inner.offset | !super::eval::mask(width)
            } else {
                inner.offset
            }))
        }
        _ => None,
    }
}

/// Every variable `nodes` may assign, at any depth.
fn assigned(nodes: &[Node], into: &mut Vec<u32>, tests: &Tests<'_>) {
    for node in nodes {
        match node {
            Node::Stmt(Stmt::Copy { var, .. } | Stmt::Assign { var, .. }) => into.push(*var),
            Node::Stmt(Stmt::Move { dst, .. }) => into.push(*dst),
            Node::Stmt(Stmt::Effect { binds, .. }) => {
                into.extend(binds.iter().map(|&bind| tests.var(bind)));
            }
            Node::If { then_, else_, .. } => {
                assigned(then_, into, tests);
                assigned(else_, into, tests);
            }
            Node::While { prelude, body, .. } => {
                assigned(prelude, into, tests);
                assigned(body, into, tests);
            }
            Node::DoWhile { body, .. } | Node::Loop { body, .. } => assigned(body, into, tests),
            Node::Switch { cases, default, .. } => {
                for case in cases {
                    assigned(&case.body, into, tests);
                }
                if let Some(default) = default {
                    assigned(default, into, tests);
                }
            }
            _ => {}
        }
    }
}

/// `known` without what `nodes` may assign.
fn forget(known: &mut Known, nodes: &[Node], walk: &Walk<'_>, fresh: &mut u32) {
    if known.values.is_empty() && known.versions.is_empty() {
        return;
    }
    let mut vars = Vec::new();
    assigned(nodes, &mut vars, walk.tests);
    for var in vars {
        if var != NONE && walk.follows(var) {
            known.set(var, None, fresh);
        }
    }
}

/// Rewrite every `do body while (c);` whose test holds where the loop is
/// entered as `while (c) body`; returns how many.
///
/// A compiler that proves a loop's test holds on entry (a counted loop
/// from a constant start to a constant bound, a walk from `p` to `p + n`)
/// tests it only at the end: `for (i = 1; i < 32; i++)` is `i = 1; do {
/// ... } while (i < 32);`. The two loops run the same when the first test
/// holds: `while` tests once more, before the first pass, where `do` does
/// not test, and that test holds. The test is evaluated as the text prints
/// it, with each variable it reads holding what the text last assigned it
/// before the loop, in the same list or in the lists that enclose it
/// through the `if`s it stands in: a constant, or a symbol plus a constant
/// (an entry value, or what another variable held then). Two values of one
/// symbol are equal exactly when their constants are; an order between
/// them is not known. Only that exact case is rewritten: the test reads
/// nothing but such values (no load, no call), and no label a jump names
/// stands between the assignments and the loop, nor anything else that
/// may assign the variables. Unoptimized code is not rewritten (`do` there
/// is a source `do`), which the caller decides.
pub(crate) fn entry_tests(
    function: &Function,
    var_of: &[u32],
    nodes: &mut Vec<Node>,
    label_used: &[bool],
) -> u32 {
    if !has_do_while(nodes, 0) {
        return 0;
    }
    let tests = Tests { function, var_of };
    // Only the variables a loop's test reads, and those the values
    // assigned to them read, are followed.
    let mut relevant = vec![
        false;
        var_of
            .iter()
            .filter(|&&var| var != NONE)
            .max()
            .map_or(0, |&var| var as usize + 1)
    ];
    let mut sources = Vec::new();
    // A missed read would let us ignore a write to that variable and
    // mistake two different values for the same symbol. Finish both
    // read walks before changing any loop.
    if relevant_reads(&tests, nodes, &mut relevant, &mut sources, 0).is_none() {
        return 0;
    }
    loop {
        let mut grew = false;
        for &(var, source) in &sources {
            if relevant.get(var as usize).copied().unwrap_or(false) {
                let mut budget = MAX_EVAL_WALK;
                let Some(marked) = mark_reads(&tests, source, &mut relevant, &mut budget) else {
                    return 0;
                };
                grew |= marked;
            }
        }
        if !grew {
            break;
        }
    }
    let mut count = 0;
    let mut fresh = 0;
    let walk = Walk {
        tests: &tests,
        label_used,
        relevant: &relevant,
    };
    entry_visit(&walk, nodes, Known::default(), &mut fresh, 0, &mut count);
    count
}

/// Whether `nodes` hold a `do`/`while` loop at any depth.
pub(super) fn has_do_while(nodes: &[Node], depth: usize) -> bool {
    depth <= MAX_NESTING
        && nodes.iter().any(|node| match node {
            Node::DoWhile { .. } => true,
            Node::If { then_, else_, .. } => {
                has_do_while(then_, depth + 1) || has_do_while(else_, depth + 1)
            }
            Node::While { body, .. } | Node::Loop { body, .. } => has_do_while(body, depth + 1),
            Node::Switch { cases, default, .. } => {
                cases.iter().any(|case| has_do_while(&case.body, depth + 1))
                    || default
                        .as_ref()
                        .is_some_and(|body| has_do_while(body, depth + 1))
            }
            _ => false,
        })
}

/// What a value an assignment stores reads: a value, or a variable a move
/// copies.
#[derive(Clone, Copy)]
enum Source {
    Value(ValueId),
    Var(u32),
}

/// Mark the variables `source` reads, through operations printed in
/// place. Return whether any were new, or `None` on an incomplete walk.
fn mark_reads(
    tests: &Tests<'_>,
    source: Source,
    relevant: &mut [bool],
    budget: &mut u32,
) -> Option<bool> {
    let mut mark = |var: u32| {
        relevant
            .get_mut(var as usize)
            .is_some_and(|slot| !std::mem::replace(slot, true))
    };
    let value = match source {
        Source::Var(var) => return Some(mark(var)),
        Source::Value(value) => value,
    };
    *budget = budget.checked_sub(1)?;
    let var = tests.var(value);
    if var != NONE {
        return Some(mark(var));
    }
    let mut operands = Vec::new();
    tests
        .function
        .value(value)
        .op
        .for_each_operand(|operand| operands.push(operand));
    let mut grew = false;
    for operand in operands {
        grew |= mark_reads(tests, Source::Value(operand), relevant, budget)?;
    }
    Some(grew)
}

/// Values `mark_reads` walks for one assignment or test.
const MAX_EVAL_WALK: u32 = 256;

/// Mark the variables the test of each `do`/`while` reads, and list every
/// assignment with what it reads. Stop if any read walk is incomplete.
fn relevant_reads(
    tests: &Tests<'_>,
    nodes: &[Node],
    relevant: &mut [bool],
    sources: &mut Vec<(u32, Source)>,
    depth: usize,
) -> Option<()> {
    if depth > MAX_NESTING {
        return None;
    }
    for node in nodes {
        match node {
            Node::Stmt(Stmt::Copy { var, source: value } | Stmt::Assign { var, value }) => {
                sources.push((*var, Source::Value(*value)));
            }
            Node::Stmt(Stmt::Move { dst, src }) => sources.push((*dst, Source::Var(*src))),
            Node::If { then_, else_, .. } => {
                relevant_reads(tests, then_, relevant, sources, depth + 1)?;
                relevant_reads(tests, else_, relevant, sources, depth + 1)?;
            }
            Node::DoWhile { body, cond, .. } => {
                let mut budget = MAX_EVAL_WALK;
                mark_reads(tests, Source::Value(cond.value), relevant, &mut budget)?;
                relevant_reads(tests, body, relevant, sources, depth + 1)?;
            }
            Node::While { prelude, body, .. } => {
                relevant_reads(tests, prelude, relevant, sources, depth + 1)?;
                relevant_reads(tests, body, relevant, sources, depth + 1)?;
            }
            Node::Loop { body, .. } => {
                relevant_reads(tests, body, relevant, sources, depth + 1)?;
            }
            Node::Switch { cases, default, .. } => {
                for case in cases {
                    relevant_reads(tests, &case.body, relevant, sources, depth + 1)?;
                }
                if let Some(default) = default {
                    relevant_reads(tests, default, relevant, sources, depth + 1)?;
                }
            }
            _ => {}
        }
    }
    Some(())
}

/// What `entry_visit` reads throughout.
struct Walk<'a> {
    tests: &'a Tests<'a>,
    label_used: &'a [bool],
    /// The variables a loop's test may read, directly or through the
    /// values assigned to them: no other is followed.
    relevant: &'a [bool],
}

impl Walk<'_> {
    fn follows(&self, var: u32) -> bool {
        self.relevant.get(var as usize).copied().unwrap_or(false)
    }
}

fn entry_visit(
    walk: &Walk<'_>,
    nodes: &mut [Node],
    mut known: Known,
    fresh: &mut u32,
    depth: usize,
    count: &mut u32,
) {
    if depth > MAX_NESTING {
        return;
    }
    let (tests, label_used) = (walk.tests, walk.label_used);
    for node in nodes.iter_mut() {
        // A construct holding a label some jump names may be left with
        // the values that jump brought: nothing is known after it.
        let entered = !matches!(node, Node::Stmt(_) | Node::Label(_))
            && names_used_label(std::slice::from_ref(node), label_used);
        match node {
            Node::Stmt(Stmt::Copy { var, source: value } | Stmt::Assign { var, value }) => {
                if walk.follows(*var) {
                    let held = evaluate(tests, *value, &mut known, fresh, 0);
                    known.set(*var, held, fresh);
                }
            }
            Node::Stmt(Stmt::Move { dst, src }) => {
                if walk.follows(*dst) {
                    let held = known.read(*src, fresh);
                    known.set(*dst, Some(held), fresh);
                }
            }
            Node::Stmt(Stmt::Effect { binds, .. }) => {
                for &bind in binds.iter() {
                    let var = tests.var(bind);
                    if var != NONE && walk.follows(var) {
                        known.set(var, None, fresh);
                    }
                }
            }
            Node::Stmt(Stmt::MemJoin { .. } | Stmt::HiddenSave { .. }) => {}
            Node::Label(block) => {
                // Control may come here from a jump, with other values.
                if label_used.get(*block as usize).copied().unwrap_or(true) {
                    known.clear(fresh);
                }
            }
            Node::If { then_, else_, .. } => {
                let inner = known.clone();
                entry_visit(walk, then_, inner, fresh, depth + 1, count);
                let inner = known.clone();
                entry_visit(walk, else_, inner, fresh, depth + 1, count);
                forget(&mut known, then_, walk, fresh);
                forget(&mut known, else_, walk, fresh);
            }
            Node::DoWhile { latch, body, cond } => {
                let holds =
                    evaluate(tests, cond.value, &mut known, fresh, 0).is_some_and(|value| {
                        value.base.is_none() && (value.offset & 1 == 1) != cond.negate
                    });
                let mut inner = known.clone();
                forget(&mut inner, body, walk, fresh);
                entry_visit(walk, body, inner, fresh, depth + 1, count);
                forget(&mut known, body, walk, fresh);
                if holds {
                    *node = Node::While {
                        header: *latch,
                        prelude: Vec::new(),
                        cond: *cond,
                        body: std::mem::take(body),
                    };
                    *count += 1;
                }
            }
            Node::While { prelude, body, .. } => {
                let mut inner = known.clone();
                forget(&mut inner, prelude, walk, fresh);
                forget(&mut inner, body, walk, fresh);
                entry_visit(walk, body, inner, fresh, depth + 1, count);
                forget(&mut known, prelude, walk, fresh);
                forget(&mut known, body, walk, fresh);
            }
            Node::Loop { body, .. } => {
                let mut inner = known.clone();
                forget(&mut inner, body, walk, fresh);
                entry_visit(walk, body, inner, fresh, depth + 1, count);
                forget(&mut known, body, walk, fresh);
            }
            Node::Switch { cases, default, .. } => {
                for case in cases.iter_mut() {
                    let mut inner = known.clone();
                    inner.clear(fresh);
                    entry_visit(walk, &mut case.body, inner, fresh, depth + 1, count);
                }
                if let Some(default) = default {
                    let mut inner = known.clone();
                    inner.clear(fresh);
                    entry_visit(walk, default, inner, fresh, depth + 1, count);
                }
                known.clear(fresh);
            }
            Node::Landing { .. } => known.clear(fresh),
            Node::Break { .. } | Node::Continue { .. } | Node::Goto { .. } | Node::Exit { .. } => {}
        }
        if entered {
            known.clear(fresh);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decompile::hir::{CallSite, Class, RetLoc, Target};
    use crate::decompile::rules::tests::Sketch;
    use crate::ir::BinaryOp;

    fn copy(var: u32, source: ValueId) -> Node {
        Node::Stmt(Stmt::Copy { var, source })
    }

    fn post_test(value: ValueId) -> Node {
        Node::DoWhile {
            latch: 1,
            body: vec![Node::Break { block: 1 }],
            cond: Cond {
                value,
                negate: false,
            },
        }
    }

    // A balanced tree reaches the read limit before the depth limit.
    // Seven levels expand to 255 visits including the constant leaves.
    fn many_zeroes(s: &mut Sketch) -> ValueId {
        let mut value = s.k(0, 32);
        for _ in 0..7 {
            value = s.bin(BinaryOp::Add, value, value, 32);
        }
        value
    }

    #[test]
    fn an_unvisited_assignment_operand_can_change_before_the_loop() {
        let mut s = Sketch::new();
        let counter = s.int(32);
        let saved = s.int(32);
        let limit = s.int(32);
        let zero = s.k(0, 32);
        let one = s.k(1, 32);
        let zeros = many_zeroes(&mut s);
        let snapshot = s.bin(BinaryOp::Add, zeros, counter, 32);
        let equal = s.cmp(Pred::Eq, saved, limit);
        let f = s.returning(equal);
        let mut vars = vec![NONE; f.values.len()];
        vars[counter as usize] = 0;
        vars[saved as usize] = 1;
        vars[limit as usize] = 2;
        // Both copies read the counter last, just beyond the walk limit.
        // Missing those reads makes the counter appear unchanged. In fact
        // saved == 0 and limit == 1, so a pre-test skips the first pass.
        let mut nodes = vec![
            copy(0, zero),
            copy(1, snapshot),
            copy(0, one),
            copy(2, snapshot),
            post_test(equal),
        ];
        assert_eq!(entry_tests(&f, &vars, &mut nodes, &[]), 0);
        assert!(matches!(nodes.last(), Some(Node::DoWhile { .. })));
    }

    #[test]
    fn an_incomplete_read_walk_of_the_condition_keeps_the_post_test() {
        let mut s = Sketch::new();
        let zeros = many_zeroes(&mut s);
        let one = s.k(1, 32);
        let less = s.cmp(Pred::Ult, zeros, one);
        let mut nodes = vec![post_test(less)];
        assert_eq!(entry_tests(&s.returning(less), &[], &mut nodes, &[]), 0);
    }

    #[test]
    fn a_jump_or_an_intervening_write_invalidates_the_counter() {
        let mut s = Sketch::new();
        let counter = s.int(32);
        let zero = s.k(0, 32);
        let one = s.k(1, 32);
        let less = s.cmp(Pred::Ult, counter, one);
        let condition = s.int(1);
        let mem = s.memory();
        let call = s.place(
            Op::Call(Box::new(CallSite {
                target: Target::Direct { address: 0x2000 },
                convention: None,
                args: vec![],
                mem,
                link_address: None,
                assumption: None,
            })),
            0,
            Class::Tuple,
        );
        let result = s.op(
            Op::CallResult {
                call,
                loc: RetLoc::Integer(0),
            },
            32,
        );
        let f = s.returning(less);
        let mut vars = vec![NONE; f.values.len()];
        vars[counter as usize] = 0;
        vars[result as usize] = 0;
        let mut control = vec![copy(0, zero), Node::Label(0), post_test(less)];
        assert_eq!(entry_tests(&f, &vars, &mut control, &[false]), 1);
        for middle in [
            Node::Label(0),
            Node::If {
                block: 0,
                cond: Cond {
                    value: condition,
                    negate: false,
                },
                then_: vec![copy(0, one)],
                else_: vec![],
            },
            Node::Stmt(Stmt::Effect {
                value: call,
                binds: vec![result],
            }),
        ] {
            let mut nodes = vec![copy(0, zero), middle, post_test(less)];
            assert_eq!(entry_tests(&f, &vars, &mut nodes, &[true]), 0, "{nodes:?}");
        }
        let mut outer = vec![
            copy(0, zero),
            Node::Loop {
                header: 0,
                body: vec![post_test(less), copy(0, one)],
            },
        ];
        assert_eq!(entry_tests(&f, &vars, &mut outer, &[]), 0);
    }

    #[test]
    fn entry_tests_respect_signedness_wrap_and_memory_reads() {
        let mut s = Sketch::new();
        let max = s.k(u32::MAX.into(), 32);
        let one = s.k(1, 32);
        let zero = s.k(0, 32);
        let wrapped = s.bin(BinaryOp::Add, max, one, 32);
        let addr = s.int(64);
        let mem = s.memory();
        let load = s.op(Op::Load { mem, addr }, 32);
        for (cond, expected) in [
            (s.cmp(Pred::Slt, max, zero), 1),
            (s.cmp(Pred::Ult, max, zero), 0),
            (s.cmp(Pred::Ne, wrapped, zero), 0),
            (s.cmp(Pred::Eq, load, load), 0),
        ] {
            let mut nodes = vec![post_test(cond)];
            assert_eq!(entry_tests(&s.function, &[], &mut nodes, &[]), expected);
        }
    }
}
