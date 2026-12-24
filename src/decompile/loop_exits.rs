//! Loops with their test where the source has it.
//!
//! The layout prints what a loop does on its way out inside the loop. When
//! the loop is left at one place only, that code runs once, after the last
//! pass, so it can stand after the loop:
//!
//! * `while (true) { if (c) { s; break; } body }` becomes
//!   `while (true) { if (c) break; body } s;`, which prints as
//!   `while (!c) body s;`;
//! * the same for an arm that ends in a `return`, when nothing else leaves
//!   the loop for the code after it;
//! * `while (true) { body; if (c) break; }` becomes `do body while (!c);`
//!   when no `continue` would then skip the test's old place.
//!
//! Of two ways out, the one that tests the counter the pass just stepped is
//! the loop's own: `while (!*p) { p++; if (p == end) return 1; } return 0;` is
//! `do { if (*p) return 0; p++; } while (p != end); return 1;`.

use super::emit::{Cond, Node, Stmt};
use super::hir::{BlockId, Function, Op};

/// Nested node lists visited.
const MAX_NESTING: usize = 256;
/// Most statements moved from after a loop to its other way out.
const MAX_MOVED: usize = 4;

pub(super) fn run(function: &Function, nodes: &mut Vec<Node>, label_used: &[bool]) {
    visit(function, nodes, label_used, 0);
}

fn visit(function: &Function, nodes: &mut Vec<Node>, label_used: &[bool], depth: usize) {
    if depth > MAX_NESTING {
        return;
    }
    let mut index = 0;
    while index < nodes.len() {
        super::structure_merge::for_each_list(&mut nodes[index], |_, list| {
            visit(function, list, label_used, depth + 1);
        });
        let counted = tests_counter(function, &nodes[index], label_used);
        if counted {
            untested(&mut nodes[index]);
            move_rest(nodes, index, label_used);
        }
        if let Node::Loop { body, .. } = &mut nodes[index] {
            let after = exit_code(body, counted, label_used);
            if let Some((latch, cond)) = last_test(body, counted, label_used) {
                nodes[index] = Node::DoWhile {
                    latch,
                    body: std::mem::take(body),
                    cond,
                };
            }
            if let Some(after) = after {
                nodes.splice(index + 1..index + 1, after);
            }
        }
        index += 1;
    }
}

fn silent(node: &Node, label_used: &[bool]) -> bool {
    match node {
        Node::Label(block) => !label_used.get(*block as usize).copied().unwrap_or(true),
        Node::Stmt(Stmt::MemJoin { .. }) => true,
        _ => false,
    }
}

/// Whether a loop ends with `v = ...; if (test of v) leave;` and has another
/// way out.
fn tests_counter(function: &Function, node: &Node, label_used: &[bool]) -> bool {
    let (Node::Loop { body, .. } | Node::While { body, .. }) = node else {
        return false;
    };
    let mut shown = body.iter().rev().filter(|node| !silent(node, label_used));
    let (
        Some(Node::If {
            cond, then_, else_, ..
        }),
        Some(Node::Stmt(Stmt::Assign { value, .. })),
    ) = (shown.next(), shown.next())
    else {
        return false;
    };
    let leaves = |arm: &[Node]| matches!(arm.last(), Some(Node::Break { .. } | Node::Exit { .. }));
    let empty = |arm: &[Node]| arm.iter().all(|node| silent(node, label_used));
    ((leaves(then_) && empty(else_)) || (leaves(else_) && empty(then_)))
        && jumps(body, false) == 0
        && matches!(function.value(cond.value).op, Op::Cmp { a, b, .. } if a == *value || b == *value)
}

/// Write the test of a `while` as the first statement of its body.
fn untested(node: &mut Node) {
    if let Node::While {
        header,
        prelude,
        cond,
        body,
    } = node
    {
        let mut whole = std::mem::take(prelude);
        whole.push(Node::If {
            block: *header,
            cond: Cond {
                negate: !cond.negate,
                ..*cond
            },
            then_: vec![Node::Break { block: *header }],
            else_: Vec::new(),
        });
        whole.append(body);
        *node = Node::Loop {
            header: *header,
            body: whole,
        };
    }
}

/// Where the loop's last test returns and one `break` leaves for the code
/// after the loop, move that code to the `break`, if it is short and returns.
fn move_rest(nodes: &mut Vec<Node>, index: usize, label_used: &[bool]) {
    let (head, rest) = nodes.split_at_mut(index + 1);
    let Some(Node::Loop { body, .. }) = head.last_mut() else {
        return;
    };
    let last = body.iter().rposition(|node| !silent(node, label_used));
    // The tests a pass starts with, which print as one: `if (a || b)`.
    let tests = body
        .iter()
        .filter(|node| !silent(node, label_used))
        .take_while(|node| leaving_test(node, label_used).is_some())
        .count();
    let straight = rest.len() <= MAX_MOVED + 1
        && matches!(rest.last(), Some(Node::Exit { .. }))
        && rest[..rest.len() - 1]
            .iter()
            .all(|node| matches!(node, Node::Stmt(_)) || silent(node, label_used));
    let breaks = jumps(body, true);
    if !straight || breaks != tests.max(1) {
        return;
    }
    let first = &mut body[..last.unwrap_or(0)];
    if jumps(first, true) == breaks {
        for _ in 0..breaks {
            replace_break(first, &mut rest.to_vec());
        }
        nodes.truncate(index + 1);
    }
}

/// Put `code` where the loop's one `break` is.
fn replace_break(nodes: &mut [Node], code: &mut Vec<Node>) {
    for node in nodes {
        if let Node::If { then_, else_, .. } = node {
            for arm in [then_, else_] {
                if matches!(arm.last(), Some(Node::Break { .. })) {
                    arm.pop();
                    arm.append(code);
                    return;
                }
                replace_break(arm, code);
            }
        }
    }
}

/// Take what the loop's only way out, or its `counted` last test, runs
/// before it leaves.
fn exit_code(body: &mut [Node], counted: bool, label_used: &[bool]) -> Option<Vec<Node>> {
    let shown = |node: &&mut Node| !silent(node, label_used);
    let breaks = jumps(body, true);
    // The loop's test: the first or the last thing it does.
    let count = body.iter().filter(|node| !silent(node, label_used)).count();
    for (position, node) in body.iter_mut().filter(shown).enumerate() {
        let Node::If { then_, else_, .. } = node else {
            continue;
        };
        for arm in [then_, else_] {
            let left = match arm.last() {
                Some(Node::Break { .. }) => breaks == 1,
                Some(Node::Exit { .. } | Node::Goto { .. }) => {
                    breaks == 0 && ((position == 0 && !counted) || position + 1 == count)
                }
                _ => false,
            };
            if !left || jumps(arm, false) > 0 {
                continue;
            }
            let keep = match arm.pop() {
                Some(Node::Break { block }) => block,
                Some(Node::Exit { block }) => {
                    arm.push(Node::Exit { block });
                    block
                }
                Some(Node::Goto { block, target }) => {
                    arm.push(Node::Goto { block, target });
                    block
                }
                _ => return None,
            };
            let code = std::mem::replace(arm, vec![Node::Break { block: keep }]);
            return (!code.is_empty()).then_some(code);
        }
    }
    None
}

/// The block and the condition to go on of an `if` that only leaves the
/// loop.
pub(super) fn leaving_test(node: &Node, label_used: &[bool]) -> Option<(BlockId, Cond)> {
    let Node::If {
        block,
        cond,
        then_,
        else_,
    } = node
    else {
        return None;
    };
    let leaves = |arm: &[Node]| matches!(arm, [Node::Break { .. }]);
    let empty = |arm: &[Node]| arm.iter().all(|node| silent(node, label_used));
    let negate = match (leaves(then_), leaves(else_)) {
        (true, false) if empty(else_) => !cond.negate,
        (false, true) if empty(then_) => cond.negate,
        _ => return None,
    };
    let value = cond.value;
    Some((*block, Cond { value, negate }))
}

/// Drop the test a loop ends with, unless it also starts with one and the
/// last is not `counted`.
fn last_test(body: &mut Vec<Node>, counted: bool, label_used: &[bool]) -> Option<(BlockId, Cond)> {
    let shown = |node: &Node| !silent(node, label_used);
    let first = body.iter().position(shown)?;
    let last = body.iter().rposition(shown)?;
    let tested = !counted && leaving_test(&body[first], label_used).is_some();
    if first == last || tested || jumps(body, false) > 0 {
        return None;
    }
    let test = leaving_test(&body[last], label_used)?;
    body.remove(last);
    Some(test)
}

/// How many `break`s (or `continue`s) in `nodes` belong to the loop that
/// holds them.
pub(super) fn jumps(nodes: &[Node], breaks: bool) -> usize {
    nodes
        .iter()
        .map(|node| match node {
            Node::Break { .. } => usize::from(breaks),
            Node::Continue { .. } => usize::from(!breaks),
            Node::If { then_, else_, .. } => jumps(then_, breaks) + jumps(else_, breaks),
            // A `break` in a `switch` leaves the `switch`.
            Node::Switch { cases, default, .. } if !breaks => {
                cases
                    .iter()
                    .map(|case| jumps(&case.body, breaks))
                    .sum::<usize>()
                    + default.as_ref().map_or(0, |body| jumps(body, breaks))
            }
            _ => 0,
        })
        .sum()
}
