//! A loop's guard folded into its `while` (the source-conditions layer).
//!
//! A compiler that rotates `i = 0; while (i < n) body` tests at entry what
//! it knows there: `if (n != 0) { i = 0; do body while (i < n); }`. The
//! guard is the loop's own first test when, with the values the text
//! assigns between the two, the test holds exactly when the guard lets
//! control in. The loop is then `while (c) body` and the guard is dropped,
//! provided that the path around the loop did what the assignments before
//! it and the code after it do: `if (n == 0) return 0; sum = 0; i = 0; do
//! ... while (i < n); return sum;` returns 0 either way.
//!
//! What the guard skipped may be run ahead of the test only when nothing
//! can tell: the assignments between the guard and the loop call nothing
//! and read no memory but what was read before the guard, and a variable
//! they leave different is read nowhere else or has no value before them.
//! The assignments right before the guard say what its variables hold.
//!
//! A pass that ends with a test and then steps, `if (n == 0) break; x = x >>
//! 1;`, where only the next pass reads `x`, may step it first, as code that
//! ends with the test did: `do { ...; x = x >> 1; } while (n != 0);`.

use std::cell::RefCell;
use std::collections::HashMap;

use super::dom::NONE;
use super::emit::{self, Cond, Node, Stmt};
use super::hir::{BlockId, Function, Op, Terminator, ValueId};
use super::loop_exits::{jumps, leaving_test};
use super::structure_loops::{Tests, ends_explicitly, silent};
use crate::ir::BinaryOp;
use terms::{Shape, Term, Terms};

mod terms;

/// Operations followed below one value.
const MAX_DEPTH: u32 = 24;
/// Terms made for one guard.
const MAX_TERMS: usize = 512;
/// Nested node lists visited.
const MAX_NESTING: usize = 256;
/// The count of a variable set before any statement.
const FROM_START: u32 = u32::MAX;

/// What the variables hold, where that differs from what they held at the
/// guard.
type State = HashMap<u32, Term>;

/// By variable, how many statements and tests of the function read it, and
/// how many set it: `FROM_START` where it has a value before them.
struct Counts {
    reads: Vec<u32>,
    sets: Vec<u32>,
}

/// The last walk of `each_read` that met each value, and each variable.
#[derive(Default)]
struct Met {
    walk: u32,
    values: Vec<u32>,
    vars: Vec<u32>,
    pending: Vec<ValueId>,
}

struct Guards<'a> {
    tests: Tests<'a>,
    label_used: &'a [bool],
    /// Counted for the first loop that needs it, before a second visit.
    counts: Option<Counts>,
    needs_counts: bool,
    met: RefCell<Met>,
    terms: Terms,
}

/// Fold the guard of every rotated loop it is the first test of; returns
/// how many.
pub(super) fn fold(
    function: &Function,
    var_of: &[u32],
    nodes: &mut Vec<Node>,
    label_used: &[bool],
) -> u32 {
    let steps = ends_with_steps(nodes, 0);
    if !steps && !super::structure_loops::has_do_while(nodes, 0) {
        return 0;
    }
    let mut guards = Guards {
        tests: Tests { function, var_of },
        label_used,
        counts: None,
        needs_counts: false,
        met: RefCell::default(),
        terms: Terms::default(),
    };
    if steps {
        let counts = guards.count(nodes);
        guards.step_first(nodes, &counts, false, 0);
    }
    let mut folded = guards.visit(nodes, 0);
    if guards.needs_counts {
        guards.counts = Some(guards.count(nodes));
        folded += guards.visit(nodes, 0);
    }
    folded
}

/// The nodes of a list that print and run, labels left out.
fn running(nodes: &[Node]) -> Vec<&Node> {
    nodes
        .iter()
        .filter(|node| {
            !matches!(
                node,
                Node::Label(_) | Node::Stmt(Stmt::MemJoin { .. } | Stmt::HiddenSave { .. })
            )
        })
        .collect()
}

/// The variable an assignment sets.
fn target(node: &Node) -> Option<u32> {
    match node {
        Node::Stmt(
            Stmt::Assign { var, .. } | Stmt::Copy { var, .. } | Stmt::Move { dst: var, .. },
        ) => Some(*var),
        _ => None,
    }
}

fn assigns(node: &Node) -> bool {
    target(node).is_some()
}

/// Whether some loop's pass ends with assignments after an `if`.
fn ends_with_steps(nodes: &[Node], depth: usize) -> bool {
    depth <= MAX_NESTING
        && nodes.iter().any(|node| match node {
            Node::Loop { body, .. } => {
                let shown = running(body);
                let steps = shown.iter().rev().take_while(|node| assigns(node)).count();
                let test = shown.iter().rev().nth(steps);
                steps > 0 && matches!(test, Some(Node::If { .. }))
                    || ends_with_steps(body, depth + 1)
            }
            Node::While { body, .. } | Node::DoWhile { body, .. } => {
                ends_with_steps(body, depth + 1)
            }
            Node::If { then_, else_, .. } => {
                ends_with_steps(then_, depth + 1) || ends_with_steps(else_, depth + 1)
            }
            Node::Switch { cases, default, .. } => cases
                .iter()
                .map(|case| &case.body)
                .chain(default)
                .any(|body| ends_with_steps(body, depth + 1)),
            _ => false,
        })
}

impl Guards<'_> {
    fn vars(&self) -> usize {
        let vars = self.tests.var_of.iter().filter(|&&var| var != NONE).max();
        vars.map_or(0, |&var| var as usize + 1)
    }

    fn count(&self, nodes: &[Node]) -> Counts {
        let mut reads = vec![0; self.vars()];
        let mut sets = reads.clone();
        let add = |counts: &mut Vec<u32>, var: u32| {
            if let Some(count) = counts.get_mut(var as usize) {
                *count += 1;
            }
        };
        self.each_read(nodes, &mut |var| add(&mut reads, var));
        self.each_set(nodes, &mut |var| add(&mut sets, var));
        for (value, &var) in self.tests.function.values.iter().zip(self.tests.var_of) {
            if var != NONE && matches!(value.op, Op::LiveIn(_) | Op::Unknown { .. }) {
                sets[var as usize] = FROM_START;
            }
        }
        Counts { reads, sets }
    }

    /// Whether a node prints nothing: an unused label, a memory join, or
    /// the save of a register the text does not show.
    fn silent(&self, node: &Node) -> bool {
        matches!(node, Node::Stmt(Stmt::HiddenSave { .. })) || silent(node, self.label_used)
    }

    fn visit(&mut self, nodes: &mut Vec<Node>, depth: usize) -> u32 {
        if depth > MAX_NESTING {
            return 0;
        }
        let mut count = 0;
        for node in nodes.iter_mut() {
            match node {
                Node::If { then_, else_, .. } => {
                    count += self.visit(then_, depth + 1) + self.visit(else_, depth + 1);
                }
                Node::While { body, .. } | Node::DoWhile { body, .. } | Node::Loop { body, .. } => {
                    count += self.visit(body, depth + 1)
                }
                Node::Switch { cases, default, .. } => {
                    for case in cases {
                        count += self.visit(&mut case.body, depth + 1);
                    }
                    if let Some(default) = default {
                        count += self.visit(default, depth + 1);
                    }
                }
                _ => {}
            }
        }
        let mut index = 0;
        while index < nodes.len() {
            count += u32::from(self.inside(nodes, index) || self.after(nodes, index));
            index += 1;
        }
        count
    }

    /// Step before the last test of each loop where nothing can tell.
    fn step_first(&mut self, nodes: &mut [Node], counts: &Counts, repeats: bool, depth: usize) {
        if depth > MAX_NESTING {
            return;
        }
        for index in 0..nodes.len() {
            let inner = repeats
                || matches!(
                    nodes[index],
                    Node::While { .. } | Node::DoWhile { .. } | Node::Loop { .. }
                );
            super::structure_merge::for_each_list(&mut nodes[index], |_, list| {
                self.step_first(list, counts, inner, depth + 1);
            });
            if let Some((at, latch, cond)) = self.last_steps(nodes, index, counts, repeats)
                && let Node::Loop { body, .. } = &mut nodes[index]
            {
                body.remove(at);
                let body = std::mem::take(body);
                nodes[index] = Node::DoWhile { latch, body, cond };
            }
        }
    }

    /// The last test of the loop at `index` and where it stands, if the code
    /// goes back right after it and all it skips is assignments that call
    /// nothing and read no memory, to variables that neither it nor anything
    /// outside the loop reads.
    fn last_steps(
        &mut self,
        nodes: &[Node],
        index: usize,
        counts: &Counts,
        repeats: bool,
    ) -> Option<(usize, BlockId, Cond)> {
        let Node::Loop { header, body } = &nodes[index] else {
            return None;
        };
        let at = body
            .iter()
            .rposition(|node| !assigns(node) && !self.silent(node))?;
        let steps = running(&body[at + 1..]);
        let (latch, cond) = leaving_test(&body[at], self.label_used)?;
        let first = body.iter().position(|node| !self.silent(node))?;
        if steps.is_empty()
            || jumps(body, false) > 0
            || leaving_test(&body[first], self.label_used).is_some()
            || !self.goes_back(latch, *header)
        {
            return None;
        }
        self.terms = Terms::default();
        self.run(&steps, &State::new(), 0)?;
        // A pass of a loop around this one may start with what it left.
        let again = repeats || self.label_used.contains(&true);
        let before = self.leading_up(nodes, index);
        let set: Vec<u32> = before.into_iter().filter_map(target).collect();
        steps
            .iter()
            .all(|step| {
                let Some(var) = target(step) else {
                    return false;
                };
                let (mut inside, mut tested) = (0, false);
                self.each_read(std::slice::from_ref(&nodes[index]), &mut |read| {
                    inside += u32::from(read == var);
                });
                self.each_read(std::slice::from_ref(&body[at]), &mut |read| {
                    tested |= read == var;
                });
                !tested && counts.reads[var as usize] == inside && (!again || set.contains(&var))
            })
            .then_some((at, latch, cond))
    }

    /// Whether `block` ends with a branch to `header`, with no code between.
    fn goes_back(&self, block: BlockId, header: BlockId) -> bool {
        let blocks = &self.tests.function.blocks;
        let back = |next: BlockId| {
            let block = &blocks[next as usize];
            next == header
                || block.insn_count == 0
                    && matches!(block.term, Terminator::Jump(to) if to == header)
        };
        matches!(blocks[block as usize].term, Terminator::Branch { then_, else_, .. }
            if back(then_) || back(else_))
    }

    /// The loop a list starts with after assignments only, and whether a
    /// jump may enter before it.
    fn leading_loop(&self, nodes: &[Node]) -> Option<usize> {
        let at = nodes
            .iter()
            .position(|node| !assigns(node) && !self.silent(node))?;
        matches!(nodes[at], Node::DoWhile { .. }).then_some(at)
    }

    /// The assignments right before the node at `index`.
    fn leading_up<'n>(&self, nodes: &'n [Node], index: usize) -> Vec<&'n Node> {
        let from = nodes[..index]
            .iter()
            .rposition(|node| !assigns(node) && !self.silent(node))
            .map_or(0, |at| at + 1);
        running(&nodes[from..index])
    }

    /// `if (n != 0) { i = 0; do body while (i < n); }`.
    fn inside(&mut self, nodes: &mut Vec<Node>, index: usize) -> bool {
        let Node::If {
            cond, then_, else_, ..
        } = &nodes[index]
        else {
            return false;
        };
        let (arm, other, enters) = match (self.leading_loop(then_), self.leading_loop(else_)) {
            (Some(at), None) => ((then_, at), else_, true),
            (None, Some(at)) => ((else_, at), then_, false),
            _ => return false,
        };
        let (arm, at) = arm;
        let plain = |nodes: &[Node]| nodes.iter().all(|node| assigns(node) || self.silent(node));
        // Control goes on after both arms, or after neither.
        let leaves = |nodes: &[Node]| ends_explicitly(&running(nodes));
        if !(plain(&arm[at + 1..]) && plain(other) || leaves(&arm[at + 1..]) && leaves(other)) {
            return false;
        }
        let (cond, after) = (*cond, running(&arm[at + 1..]));
        let (known, other) = (self.leading_up(nodes, index), other.clone());
        let around = running(&other);
        let Some(early) = self.same(&known, cond, enters, &arm[..at], &arm[at], &around, &after)
        else {
            return false;
        };
        let mut replacement: Vec<Node> = other
            .iter()
            .filter(|node| self.silent(node))
            .cloned()
            .collect();
        replacement.extend(arm.iter().cloned());
        let at = index + replacement.len() - arm.len() + at;
        nodes.splice(index..=index, replacement);
        pre_tested(nodes, at, early);
        true
    }

    /// `if (n == 0) return 0; i = 0; do body while (i < n); return sum;`.
    fn after(&mut self, nodes: &mut Vec<Node>, index: usize) -> bool {
        let Node::If {
            cond, then_, else_, ..
        } = &nodes[index]
        else {
            return false;
        };
        let plain = |nodes: &[Node]| nodes.iter().all(|node| assigns(node) || self.silent(node));
        let (left, entry, enters) = match (plain(then_), plain(else_)) {
            (false, true) => (then_, else_, false),
            (true, false) => (else_, then_, true),
            _ => return false,
        };
        let mut around: Vec<&Node> = left.iter().filter(|node| !self.silent(node)).collect();
        if !ends_explicitly(&around) || around.iter().any(|node| matches!(node, Node::Label(_))) {
            return false;
        }
        let Some(at) = self
            .leading_loop(&nodes[index + 1..])
            .map(|at| index + 1 + at)
        else {
            return false;
        };
        let mut after = running(&nodes[at + 1..]);
        // A jump to what follows the loop.
        let mut follow = nodes[at + 1..]
            .iter()
            .take_while(|node| matches!(node, Node::Label(_)) || self.silent(node));
        if let Some(Node::Goto { target, .. }) = around.last()
            && follow.any(|node| matches!(node, Node::Label(label) if label == target))
        {
            around.pop();
            after.clear();
        }
        let cond = *cond;
        let before = [entry, &nodes[index + 1..at]].concat();
        let (looped, known) = (&nodes[at], self.leading_up(nodes, index));
        let Some(early) = self.same(&known, cond, enters, &before, looped, &around, &after) else {
            return false;
        };
        let silent = left.iter().filter(|node| self.silent(node));
        let kept: Vec<Node> = silent.chain(entry).cloned().collect();
        pre_tested(nodes, at, early);
        nodes.splice(index..=index, kept);
        true
    }

    /// Whether the test of `looped`, after the assignments `known` before the
    /// guard and `before` after it, holds
    /// exactly when the guard `cond` lets control in, and `around`, which
    /// the guard runs otherwise, does what `before` and `after` do. Returns
    /// the assignments of `around` to run ahead of the loop as well: those
    /// to variables that every pass of the loop sets before it reads them.
    #[allow(clippy::too_many_arguments)]
    fn same(
        &mut self,
        known: &[&Node],
        cond: Cond,
        enters: bool,
        before: &[Node],
        looped: &Node,
        around: &[&Node],
        after: &[&Node],
    ) -> Option<Vec<Node>> {
        self.terms = Terms::default();
        let Node::DoWhile {
            body, cond: test, ..
        } = looped
        else {
            return None;
        };
        let mut start = State::new();
        for (index, node) in (0..).zip(known) {
            let term = match self.assigned(node, &start) {
                Some(term) => term,
                None => {
                    let bits = self.width(node)?;
                    self.terms.make(Shape::Opaque(index), bits)
                }
            };
            start.insert(target(node)?, term);
        }
        let mut guard = self.test(cond, &start)?;
        if !enters {
            guard = self.terms.not(guard);
        }
        let mut before = running(before);
        let safe = self.terms.len() as Term;
        let mut entry = self.run(&before, &start, safe)?;
        let leading = |nodes: &[&Node]| nodes.iter().take_while(|node| assigns(node)).count();
        let (skipped, next) = (leading(around), leading(after));
        let left = self.run(&around[..skipped], &start, safe)?;
        let early: Vec<&Node> = around[..skipped]
            .iter()
            .copied()
            .filter(|node| {
                target(node).is_some_and(|var| {
                    !before.iter().any(|node| target(node) == Some(var))
                        && self.sets_first(body, var)
                })
            })
            .collect();
        entry = self.run(&early, &entry, safe)?;
        before.extend(&early);
        if self.test(*test, &entry) != Some(guard) {
            return None;
        }
        let right = self.run(&after[..next], &entry, safe)?;
        let skips = self.terms.not(guard);
        if !self.same_rest(&around[skipped..], &left, &after[next..], &right, skips) {
            return None;
        }
        for &var in left.keys().chain(right.keys()) {
            if self.holds_same(var, &left, &right, skips) {
                continue;
            }
            let Some(counts) = &self.counts else {
                self.needs_counts = true;
                return None;
            };
            let mut inside = 0;
            let mut count = |node: &Node| {
                self.each_read(std::slice::from_ref(node), &mut |read| {
                    inside += u32::from(read == var);
                });
            };
            let set = before.iter().position(|node| target(node) == Some(var));
            if let Some(set) = set {
                before[set + 1..].iter().for_each(|node| count(node));
                count(looped);
            }
            around[..skipped].iter().for_each(|node| count(node));
            after[..next].iter().for_each(|node| count(node));
            let mut sets = 0;
            for node in before.iter().copied().chain([looped]) {
                self.each_set(std::slice::from_ref(node), &mut |set| {
                    sets += u32::from(set == var);
                });
            }
            let unset = !left.contains_key(&var) && counts.sets.get(var as usize) == Some(&sets);
            if !unset && counts.reads.get(var as usize).copied().unwrap_or(0) != inside {
                return None;
            }
        }
        Some(early.into_iter().cloned().collect())
    }

    /// Whether `var` is equal in two states when `skips` holds.
    fn holds_same(&mut self, var: u32, left: &State, right: &State, skips: Term) -> bool {
        let (left, right) = (left.get(&var).copied(), right.get(&var).copied());
        if left == right {
            return true;
        }
        let Some(bits) = left.or(right).map(|term| self.terms.bits(term)) else {
            return false;
        };
        let mut held = |term: Option<Term>| {
            let term = term.unwrap_or_else(|| self.terms.make(Shape::Var(var), bits));
            self.terms.given(skips, term)
        };
        held(left) == held(right)
    }

    /// Whether `body` always assigns `var`, and before it reads it.
    fn sets_first(&self, body: &[Node], var: u32) -> bool {
        for node in body {
            let mut read = false;
            self.each_read(std::slice::from_ref(node), &mut |other| {
                read |= other == var
            });
            if read {
                return false;
            }
            match node {
                Node::Stmt(Stmt::Effect { binds, .. })
                    if binds.iter().any(|&bind| self.tests.var(bind) == var) =>
                {
                    return true;
                }
                Node::Stmt(_) if target(node) == Some(var) => return true,
                Node::Stmt(_) => {}
                Node::Label(_) if self.silent(node) => {}
                _ => return false,
            }
        }
        false
    }

    /// Whether two lists do the same after these states: the same code, or
    /// two returns of one value after it.
    fn same_rest(
        &mut self,
        a: &[&Node],
        left: &State,
        b: &[&Node],
        right: &State,
        skips: Term,
    ) -> bool {
        if self.tests.same_code(a, b) {
            return true;
        }
        if let (Some((x, a)), Some((y, b))) = (a.split_last(), b.split_last())
            && let (Node::Break { .. }, Node::Break { .. })
            | (Node::Continue { .. }, Node::Continue { .. }) = (x, y)
        {
            return self.tests.same_code(a, b);
        }
        let (Some((Node::Exit { block: x }, a)), Some((Node::Exit { block: y }, b))) =
            (a.split_last(), b.split_last())
        else {
            return false;
        };
        let (Some(x), Some(y)) = (self.shown_return(*x), self.shown_return(*y)) else {
            return false;
        };
        self.tests.same_code(a, b)
            && match (x, y) {
                (None, None) => true,
                (Some(x), Some(y)) => {
                    let (x, y) = (self.value(x, left, 0), self.value(y, right, 0));
                    x.zip(y).is_some_and(|(x, y)| {
                        self.terms.given(skips, x) == self.terms.given(skips, y)
                    })
                }
                _ => false,
            }
    }

    /// The value the `return` that ends `block` shows, if it is one.
    fn shown_return(&self, block: u32) -> Option<Option<ValueId>> {
        let function = self.tests.function;
        let Terminator::Return { values, target, .. } = &function.blocks[block as usize].term
        else {
            return None;
        };
        let plain = emit::pac_lr_return_target(function, *target).is_none()
            && super::m68k_results::left_at(function, values).is_empty();
        plain.then(|| emit::returned(function, values))
    }

    /// What an assignment sets its variable to.
    fn assigned(&mut self, node: &Node, state: &State) -> Option<Term> {
        match node {
            Node::Stmt(Stmt::Assign { value, .. }) => self.operation(*value, state, 0),
            Node::Stmt(Stmt::Copy { source, .. }) => self.value(*source, state, 0),
            Node::Stmt(Stmt::Move { src, .. }) => {
                let bits = self.width(node)?;
                Some(self.read(*src, bits, state))
            }
            _ => None,
        }
    }

    /// How wide the value of an assignment is.
    fn width(&self, node: &Node) -> Option<u16> {
        let value = match node {
            Node::Stmt(Stmt::Assign { value, .. } | Stmt::Copy { source: value, .. }) => *value,
            Node::Stmt(Stmt::Move { src, .. }) => {
                self.tests.var_of.iter().position(|var| var == src)? as ValueId
            }
            _ => return None,
        };
        Some(self.tests.function.value(value).bits)
    }

    /// The state after `nodes`, which only assign values that read no
    /// memory but by the terms before `safe`.
    fn run(&mut self, nodes: &[&Node], state: &State, safe: Term) -> Option<State> {
        let mut state = state.clone();
        for node in nodes {
            let term = self.assigned(node, &state)?;
            if self.reads_memory(term, safe, 0) {
                return None;
            }
            state.insert(target(node)?, term);
        }
        Some(state)
    }

    fn reads_memory(&self, term: Term, safe: Term, depth: u32) -> bool {
        let below = |term| self.reads_memory(term, safe, depth + 1);
        term >= safe
            && (depth > MAX_DEPTH
                || match self.terms.shape(term) {
                    Shape::Load(_) => true,
                    Shape::Not(a) | Shape::Ext(_, a) | Shape::Extract(_, a) => below(a),
                    Shape::Bin(_, a, b) | Shape::Eq(a, b) | Shape::Ult(a, b) | Shape::Slt(a, b) => {
                        below(a) || below(b)
                    }
                    _ => false,
                })
    }

    fn read(&mut self, var: u32, bits: u16, state: &State) -> Term {
        match state.get(&var) {
            Some(&term) => term,
            None => self.terms.make(Shape::Var(var), bits),
        }
    }

    fn test(&mut self, cond: Cond, state: &State) -> Option<Term> {
        let term = self.value(cond.value, state, 0)?;
        Some(if cond.negate {
            self.terms.not(term)
        } else {
            term
        })
    }

    /// What `value` prints as an operand.
    fn value(&mut self, value: ValueId, state: &State, depth: u32) -> Option<Term> {
        let var = self.tests.var(value);
        if var != NONE {
            let bits = self.tests.function.value(value).bits;
            return Some(self.read(var, bits, state));
        }
        self.operation(value, state, depth)
    }

    /// What the operation of `value` computes.
    fn operation(&mut self, value: ValueId, state: &State, depth: u32) -> Option<Term> {
        if depth > MAX_DEPTH || self.terms.len() > MAX_TERMS {
            return None;
        }
        let node = self.tests.function.value(value);
        let bits = node.bits;
        if node.class != super::hir::Class::Int || bits == 0 || bits > 64 {
            return None;
        }
        let depth = depth + 1;
        Some(match node.op {
            Op::Const(ref value) => self.terms.constant(value.get(), bits),
            Op::LiveIn(var) => self.terms.make(Shape::Entry(var), bits),
            Op::SlotAddr(slot) => self.terms.make(Shape::Slot(slot), bits),
            Op::Bin(op, a, b) => {
                let (a, b) = (self.value(a, state, depth)?, self.value(b, state, depth)?);
                self.terms.binary(op, a, b)
            }
            Op::Not(v) => {
                let v = self.value(v, state, depth)?;
                self.terms.not(v)
            }
            Op::Neg(v) => {
                let v = self.value(v, state, depth)?;
                let zero = self.terms.constant(0, bits);
                self.terms.binary(BinaryOp::Subtract, zero, v)
            }
            Op::Ext { signed, v } => {
                let v = self.value(v, state, depth)?;
                self.terms.extend(signed, v, bits)
            }
            Op::Extract { lo, v } => {
                let v = self.value(v, state, depth)?;
                self.terms.extract(lo, v, bits)
            }
            Op::Cmp { pred, a, b } => {
                let (a, b) = (self.value(a, state, depth)?, self.value(b, state, depth)?);
                self.terms.compare(pred, a, b)
            }
            Op::Load { addr, .. } => {
                let addr = self.value(addr, state, depth)?;
                self.terms.make(Shape::Load(addr), bits)
            }
            _ => return None,
        })
    }

    /// Call `visit` with the variable of every assignment and result.
    fn each_set(&self, nodes: &[Node], visit: &mut dyn FnMut(u32)) {
        for node in nodes {
            match node {
                Node::Stmt(Stmt::Effect { binds, .. }) => {
                    binds.iter().for_each(|&bind| visit(self.tests.var(bind)));
                }
                Node::If { then_, else_, .. } => {
                    self.each_set(then_, visit);
                    self.each_set(else_, visit);
                }
                Node::While { prelude, body, .. } => {
                    self.each_set(prelude, visit);
                    self.each_set(body, visit);
                }
                Node::DoWhile { body, .. } | Node::Loop { body, .. } => self.each_set(body, visit),
                Node::Switch { cases, default, .. } => {
                    let bodies = cases.iter().map(|case| &case.body).chain(default);
                    bodies.for_each(|body| self.each_set(body, visit));
                }
                _ => target(node).into_iter().for_each(&mut *visit),
            }
        }
    }

    /// Call `visit` with each variable a statement, test or exit of
    /// `nodes` reads, once for each of them.
    fn each_read(&self, nodes: &[Node], visit: &mut dyn FnMut(u32)) {
        for node in nodes {
            match node {
                Node::If { then_, else_, .. } => {
                    self.each_read(then_, visit);
                    self.each_read(else_, visit);
                }
                Node::While { prelude, body, .. } => {
                    self.each_read(prelude, visit);
                    self.each_read(body, visit);
                }
                Node::DoWhile { body, .. } | Node::Loop { body, .. } => self.each_read(body, visit),
                Node::Switch { cases, default, .. } => {
                    let bodies = cases.iter().map(|case| &case.body).chain(default);
                    bodies.for_each(|body| self.each_read(body, visit));
                }
                Node::Stmt(Stmt::Move { src, .. }) => visit(*src),
                _ => {}
            }
            let function = self.tests.function;
            let mut met = self.met.borrow_mut();
            let Met {
                walk,
                values,
                vars,
                pending,
            } = &mut *met;
            if values.is_empty() {
                values.resize(function.values.len(), 0);
                vars.resize(self.vars(), 0);
            }
            *walk += 1;
            // Earlier writes to memory are statements of their own.
            let operands = |value: ValueId, pending: &mut Vec<ValueId>| {
                let op = &function.value(value).op;
                let memory = op.memory();
                op.for_each_operand(|operand| {
                    if Some(operand) != memory {
                        pending.push(operand);
                    }
                });
            };
            match node {
                Node::Stmt(Stmt::Assign { value, .. } | Stmt::Effect { value, .. }) => {
                    operands(*value, pending);
                }
                Node::Stmt(Stmt::Copy { source: value, .. })
                | Node::Switch { sel: value, .. }
                | Node::If {
                    cond: Cond { value, .. },
                    ..
                }
                | Node::While {
                    cond: Cond { value, .. },
                    ..
                }
                | Node::DoWhile {
                    cond: Cond { value, .. },
                    ..
                } => pending.push(*value),
                Node::Exit { block } => match self.shown_return(*block) {
                    Some(value) => pending.extend(value),
                    None => function.blocks[*block as usize]
                        .term
                        .for_each_operand(|operand| pending.push(operand)),
                },
                _ => {}
            }
            while let Some(value) = pending.pop() {
                if std::mem::replace(&mut values[value as usize], *walk) == *walk {
                    continue;
                }
                let var = self.tests.var(value);
                if var == NONE {
                    operands(value, pending);
                } else if std::mem::replace(&mut vars[var as usize], *walk) != *walk {
                    visit(var);
                }
            }
        }
    }
}

/// Make the `do`/`while` at `at` the `while` with the same test, after the
/// assignments `early`.
fn pre_tested(nodes: &mut Vec<Node>, at: usize, early: Vec<Node>) {
    if let Node::DoWhile { latch, body, cond } = &mut nodes[at] {
        nodes[at] = Node::While {
            header: *latch,
            prelude: Vec::new(),
            cond: *cond,
            body: std::mem::take(body),
        };
    }
    nodes.splice(at..at, early);
}
