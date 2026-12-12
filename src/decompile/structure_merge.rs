//! Shared tails printed once (the readable-structure layer,
//! `PassSet::READABLE_STRUCTURE`, docs/pseudocode-semantics.md "Shared
//! tails").
//!
//! The layout copies a short tail that ends the function wherever it is
//! reached (`emit::Builder::duplicate`). Under the readable-structure layer
//! every copied block starts with its label, which no jump names yet. When
//! two or more places of the tree hold the same node list from a block's
//! label to the end of their sequence, and that list never falls through,
//! the copies run the same statements from the same state: every copy is
//! the same blocks with the same values and variables. One copy is kept
//! (the least nested, then the first) and its label is named; every other
//! copy is replaced by `goto` to it. The text then holds the tail once, as
//! Ghidra prints a shared exit, and the jump runs exactly what the copy did.
//!
//! A copy is not replaced when it holds a label some jump names, the
//! landing of an indirect jump, or a `break` or `continue` that leaves it
//! (whose meaning depends on where it stands), or when it is the arm of one
//! of two consecutive `if`s the text prints as one `if (a || b)`.

use super::emit::{Node, Stmt};
use super::hir::BlockId;

/// Set on the block of the label the layout puts at the start of each
/// copied block (`emit::Builder::duplicate_to`, `copy_region`), so that it
/// is told from the label of the block where it is laid out once. Cleared
/// (or the label dropped) before anything else reads the tree.
pub(crate) const COPY_MARK: BlockId = 1 << 31;

/// Printed lines a shared tail must hold for its copies to be replaced by
/// jumps: a shorter one costs about as many lines as the `goto` and the
/// label do.
const MIN_MERGED_COST: u32 = 4;
/// Jumps of the layout above which a function's tails are not merged.
const MAX_LAYOUT_GOTOS: u32 = 16;
/// Lines each `goto` of a merge must save: a jump the reader follows is
/// worth several lines read twice.
const MIN_SAVING_PER_GOTO: i64 = 6;
/// Lines each `goto` of a merge must save under `PassSet::MERGED_EXITS`
/// (before `fold_forward_jumps` eliminates forward exit jumps).
const MERGED_EXITS_SAVING_PER_GOTO: i64 = 3;
/// Merges made per function.
const MAX_MERGES: u32 = 256;
/// Sites compared per function and round.
const MAX_SITES: usize = 4_096;

/// Where a node list stands in the tree: the index of each enclosing node
/// and which of its lists holds the next step.
type Path = Vec<(usize, usize)>;

struct Site {
    path: Path,
    index: usize,
    block: BlockId,
    depth: usize,
    from: BlockId,
    cost: u32,
    /// The copy may be replaced by a jump; when false it may still be kept.
    replaceable: bool,
    /// The label is named already: this copy is the one kept.
    named: bool,
    /// The copy may be the one kept: not a copy of a block whose label a
    /// jump of the layout names elsewhere, nor an arm printed once for two
    /// tests (which must stay equal to the other).
    keepable: bool,
    /// Position in the order the text prints the tree.
    order: usize,
}

/// Replace repeated copies of tails by jumps to one of them; returns the
/// number of jumps made. `copied` marks the blocks the layout copied:
/// their unnamed labels are removed afterwards, as the layout before the
/// layer had none.
#[cfg(test)]
pub(crate) fn merge_tails(
    nodes: &mut Vec<Node>,
    label_used: &mut [bool],
    tail: &[bool],
    copied: &[bool],
) -> u32 {
    merge_tails_with_options(nodes, label_used, tail, copied, false)
}

/// As `merge_tails`; with `merged_exits` (`PassSet::MERGED_EXITS`), repeated
/// 4-to-7 line exit epilogues (such as repeated drop/free blocks before a
/// shared exit) are also merged so `fold_forward_jumps` can collapse the
/// preceding checks into a single structured condition.
pub(crate) fn merge_tails_with_options(
    nodes: &mut Vec<Node>,
    label_used: &mut [bool],
    tail: &[bool],
    copied: &[bool],
    merged_exits: bool,
) -> u32 {
    // A copy's label: dropped where a jump of the layout names the block
    // (that label stands where the block is laid out), kept unnamed
    // otherwise.
    unmark_copies(nodes, label_used);
    let mut merged = 0;
    // A function whose layout needs many jumps already reads as a graph of
    // labels; more of them would not make it shorter to read.
    let mut layout_jumps = vec![0u32; label_used.len()];
    count_gotos(nodes, &mut layout_jumps);
    if layout_jumps.iter().sum::<u32>() > MAX_LAYOUT_GOTOS {
        drop_marks(nodes);
        strip_unused_labels(nodes, label_used, copied);
        return 0;
    }
    while merged < MAX_MERGES {
        let mut sites = Vec::new();
        let mut order = 0;
        collect(
            nodes,
            &mut Vec::new(),
            0,
            NO_BLOCK,
            false,
            label_used,
            &mut sites,
            &mut order,
        );
        let Some((keep, replaced)) = best_group(nodes, &sites, merged_exits) else {
            break;
        };
        let block = sites[keep].block;
        // Every other replaced copy becomes a jump to the kept one; later
        // positions in a list first, so earlier indexes stay valid.
        let mut targets: Vec<&Site> = replaced.iter().map(|&at| &sites[at]).collect();
        targets.sort_by(|a, b| b.order.cmp(&a.order));
        for site in targets {
            let list = list_at_mut(nodes, &site.path);
            list.truncate(site.index);
            list.push(Node::Goto {
                block: site.from,
                target: block,
            });
            merged += 1;
        }
        label_used[block as usize] = true;
        // The kept label is the only one of its block that stays.
        let keep_path = sites[keep].path.clone();
        let keep_index = sites[keep].index;
        remove_labels(
            nodes,
            &mut Vec::new(),
            block,
            Some((&keep_path, keep_index)),
        );
    }
    let _ = tail;
    drop_marks(nodes);
    strip_unused_labels(nodes, label_used, copied);
    merged
}

/// Jumps to the label that follows: `if (c) { X; goto L; } R; L:` runs
/// `X` then `L` when `c` holds and `R` then `L` otherwise, which is
/// `if (c) { X; } else { R; } L:`; with `X` empty it is `if (!c) { R; }`.
/// An `else` arm `Y` that runs on takes `R` after it: `if (c) { X; } else
/// { Y; R; }` (and the same with the arms exchanged).
/// Each such jump is dropped, innermost lists first and from the label
/// backwards, so that a chain of them becomes `if ... else if ...`. A label
/// no jump names any more, and that no indirect jump of the function can
/// reach (`kept`), is no longer named. Returns the jumps dropped.
#[cfg(test)]
pub(crate) fn fold_forward_jumps(
    nodes: &mut Vec<Node>,
    label_used: &mut [bool],
    kept: &[bool],
) -> u32 {
    fold_forward_jumps_with_options(nodes, label_used, kept, false)
}

/// As `fold_forward_jumps`; with `guard_named_labels` (`PassSet::MERGED_EXITS`),
/// folding never pulls an intervening named label inside a newly formed `if`
/// arm, and unused labels are cleared between rounds so outer chains can fold
/// once an inner label disappears.
pub(crate) fn fold_forward_jumps_with_options(
    nodes: &mut Vec<Node>,
    label_used: &mut [bool],
    kept: &[bool],
    guard_named_labels: bool,
) -> u32 {
    let mut folded = 0;
    for _ in 0..MAX_FOLD_ROUNDS {
        let before = folded;
        fold_list(nodes, label_used, 0, &mut folded, guard_named_labels);
        drop_jumps_to_next(nodes, None, label_used, 0, &mut folded);
        let mut shared = 0;
        fold_shared_jumps(nodes, 0, &mut shared);
        folded += shared;
        while folded < u32::MAX && inline_single_jump(nodes, label_used, kept) {
            folded += 1;
        }
        if guard_named_labels && folded > before {
            let mut named = vec![false; label_used.len()];
            goto_targets(nodes, &mut named);
            for (block, used) in label_used.iter_mut().enumerate() {
                if *used && !named[block] && !kept.get(block).copied().unwrap_or(true) {
                    *used = false;
                }
            }
        }
        if folded == before && shared == 0 {
            break;
        }
    }
    if folded > 0 {
        let mut named = vec![false; label_used.len()];
        goto_targets(nodes, &mut named);
        for (block, used) in label_used.iter_mut().enumerate() {
            if *used && !named[block] && !kept.get(block).copied().unwrap_or(true) {
                *used = false;
            }
        }
    }
    folded
}

fn fold_list(
    list: &mut Vec<Node>,
    label_used: &[bool],
    depth: usize,
    folded: &mut u32,
    guard_named_labels: bool,
) {
    if depth > MAX_FOLD_DEPTH {
        return;
    }
    for node in list.iter_mut() {
        for_each_list(node, |_, inner| {
            fold_list(inner, label_used, depth + 1, folded, guard_named_labels)
        });
    }
    let mut label_at = list.len();
    while label_at > 0 {
        label_at -= 1;
        let Node::Label(label) = list[label_at] else {
            continue;
        };
        if !label_used.get(label as usize).copied().unwrap_or(false) {
            continue;
        }
        // From the label backwards: each `if` one of whose arms ends in a
        // jump to it. The other arm then runs on into what stands between
        // the `if` and the label, which moves to its end.
        let mut at = label_at;
        while at > 0 {
            at -= 1;
            if guard_named_labels
                && let Node::Label(other) = list[at]
                && label_used.get(other as usize).copied().unwrap_or(false)
            {
                break;
            }
            let Node::If { then_, else_, .. } = &list[at] else {
                continue;
            };
            let jumps = |arm: &[Node]| matches!(arm.last(), Some(Node::Goto { target, .. }) if *target == label);
            let in_then = jumps(then_);
            // `if (a) { P; if (c) goto L; Q; } else { E; } R; L:` with `Q`
            // never falling through is `if (a) { P; if (!c) { Q; } } else
            // { E; R; } L:`: falling out of the first arm reaches `L`.
            if !in_then && let Some((inner, in_then)) = nested_jump(then_, label) {
                let rest: Vec<Node> = list.drain(at + 1..label_at).collect();
                let Node::If {
                    then_: ref mut arm,
                    ref mut else_,
                    ..
                } = list[at]
                else {
                    unreachable!("an `if` stands here");
                };
                let after: Vec<Node> = arm.drain(inner + 1..).collect();
                let Node::If {
                    block,
                    cond,
                    then_: inner_then,
                    else_: inner_else,
                } = arm.remove(inner)
                else {
                    unreachable!("an `if` stands here");
                };
                let mut tail = if in_then { inner_else } else { inner_then };
                tail.extend(after);
                arm.push(Node::If {
                    block,
                    cond: super::emit::Cond {
                        value: cond.value,
                        negate: cond.negate != in_then,
                    },
                    then_: tail,
                    else_: Vec::new(),
                });
                else_.extend(rest);
                *folded += 1;
                label_at = at + 1;
                continue;
            }
            // Both arms jumping is the jumps' own business
            // (`drop_jumps_to_next` once nothing stands between).
            if in_then == jumps(else_) {
                continue;
            }
            let rest: Vec<Node> = list.drain(at + 1..label_at).collect();
            let Node::If {
                block,
                cond,
                mut then_,
                mut else_,
            } = list.remove(at)
            else {
                unreachable!("an `if` stands here");
            };
            if in_then {
                then_.pop();
                else_.extend(rest);
            } else {
                else_.pop();
                then_.extend(rest);
            }
            let (negate, then_, else_) = if !shown(&then_) {
                (!cond.negate, else_, then_)
            } else {
                (cond.negate, then_, else_)
            };
            list.insert(
                at,
                Node::If {
                    block,
                    cond: super::emit::Cond {
                        value: cond.value,
                        negate,
                    },
                    then_,
                    else_,
                },
            );
            *folded += 1;
            label_at = at + 1;
        }
        label_at = label_at.min(list.len());
    }
}

/// `if (c) J; S; J` where `J` is one jump (`break`, `continue`, `goto L`
/// or an exit) and `S` one statement is `if (!c) S; J`: either way `J`
/// runs after `S` exactly when `c` is false. Returns the `goto`s dropped.
fn fold_shared_jumps(list: &mut Vec<Node>, depth: usize, dropped: &mut u32) {
    if depth > MAX_FOLD_DEPTH {
        return;
    }
    for node in list.iter_mut() {
        for_each_list(node, |_, inner| {
            fold_shared_jumps(inner, depth + 1, dropped)
        });
    }
    let jump = |node: &Node| {
        matches!(
            node,
            Node::Break { .. } | Node::Continue { .. } | Node::Goto { .. } | Node::Exit { .. }
        )
    };
    let same = |a: &Node, b: &Node| match (a, b) {
        (Node::Break { .. }, Node::Break { .. })
        | (Node::Continue { .. }, Node::Continue { .. }) => true,
        (Node::Goto { target: p, .. }, Node::Goto { target: q, .. }) => p == q,
        (Node::Exit { block: p }, Node::Exit { block: q }) => p == q,
        _ => false,
    };
    let quiet = |node: &Node| {
        matches!(
            node,
            Node::Label(_) | Node::Stmt(Stmt::MemJoin { .. } | Stmt::HiddenSave { .. })
        )
    };
    // The shown nodes of the list's end: `if (c) J`, `S`, `J`.
    let shown_at: Vec<usize> = (0..list.len()).filter(|&at| !quiet(&list[at])).collect();
    let [.., test, statement, last] = shown_at[..] else {
        return;
    };
    let Node::If { then_, else_, .. } = &list[test] else {
        return;
    };
    let arm: Vec<&Node> = then_.iter().filter(|node| !quiet(node)).collect();
    if !else_.iter().all(quiet)
        || arm.len() != 1
        || !jump(arm[0])
        || !same(arm[0], &list[last])
        || !matches!(list[statement], Node::Stmt(_))
        // No label may stand between the test and the jump: nothing else
        // enters there.
        || list[test + 1..last]
            .iter()
            .any(|node| matches!(node, Node::Label(_)))
    {
        return;
    }
    let moved: Vec<Node> = list.drain(test + 1..last).collect();
    let Node::If { block, cond, .. } = list.remove(test) else {
        unreachable!("an `if` stands here");
    };
    if matches!(list[test], Node::Goto { .. }) {
        *dropped += 1;
    }
    list.insert(
        test,
        Node::If {
            block,
            cond: super::emit::Cond {
                value: cond.value,
                negate: !cond.negate,
            },
            then_: moved,
            else_: Vec::new(),
        },
    );
}

/// Where in `arm` stands an `if` one of whose arms is only `goto label;`,
/// and whether that arm is the `then` arm, when what runs after the test
/// otherwise (the other arm and the rest of `arm`) never falls through.
fn nested_jump(arm: &[Node], label: BlockId) -> Option<(usize, bool)> {
    // The arm dropped holds nothing but the jump and memory joins (no label
    // another jump names, no hidden save that runs).
    let only_jump = |nodes: &[Node]| {
        let jump: Vec<&Node> = nodes
            .iter()
            .filter(|node| !matches!(node, Node::Stmt(Stmt::MemJoin { .. })))
            .collect();
        matches!(jump[..], [Node::Goto { target, .. }] if *target == label)
    };
    arm.iter().enumerate().find_map(|(at, node)| {
        let Node::If { then_, else_, .. } = node else {
            return None;
        };
        let (in_then, other) = if only_jump(then_) {
            (true, else_)
        } else if only_jump(else_) {
            (false, then_)
        } else {
            return None;
        };
        let mut tail: Vec<Node> = other.clone();
        tail.extend(arm[at + 1..].iter().cloned());
        (shown(&tail) && never_falls_through(&tail)).then_some((at, in_then))
    })
}

/// Rounds of `fold_list` and `drop_jumps_to_next`, each of which can make
/// work for the other.
const MAX_FOLD_ROUNDS: usize = 4;

/// The label control reaches by falling off the end of `list`, when that
/// is a named label: `next` is the one after the construct holding it.
fn label_after(
    list: &[Node],
    from: usize,
    next: Option<BlockId>,
    label_used: &[bool],
) -> Option<BlockId> {
    for node in &list[from..] {
        match node {
            Node::Label(block) if label_used.get(*block as usize).copied().unwrap_or(false) => {
                return Some(*block);
            }
            Node::Label(_) | Node::Stmt(Stmt::MemJoin { .. } | Stmt::HiddenSave { .. }) => {}
            _ => return None,
        }
    }
    next
}

/// A `goto` that is the last thing its list runs, to the label control
/// reaches anyway when the list ends, does nothing: it is dropped. `next`
/// is the named label falling off the end of `list` reaches; a loop body
/// and a switch case go elsewhere, so theirs is none.
fn drop_jumps_to_next(
    list: &mut Vec<Node>,
    next: Option<BlockId>,
    label_used: &[bool],
    depth: usize,
    dropped: &mut u32,
) {
    if depth > MAX_FOLD_DEPTH {
        return;
    }
    for index in 0..list.len() {
        let after = label_after(list, index + 1, next, label_used);
        match &mut list[index] {
            Node::If { then_, else_, .. } => {
                drop_jumps_to_next(then_, after, label_used, depth + 1, dropped);
                drop_jumps_to_next(else_, after, label_used, depth + 1, dropped);
            }
            node => for_each_list(node, |_, inner| {
                drop_jumps_to_next(inner, None, label_used, depth + 1, dropped)
            }),
        }
    }
    let last = list.iter().rposition(|node| {
        !matches!(
            node,
            Node::Label(_) | Node::Stmt(Stmt::MemJoin { .. } | Stmt::HiddenSave { .. })
        )
    });
    if let Some(at) = last
        && let Node::Goto { target, .. } = list[at]
        && Some(target) == label_after(list, at + 1, next, label_used)
        // An arm left empty would print as `if (c) {}`: kept as it is.
        && shown(&list[..at])
    {
        list.remove(at);
        *dropped += 1;
    }
}

/// Rounds of `hoist_tails` over one list.
const MAX_HOIST_ROUNDS: u32 = 64;
/// Printed lines a tail must hold to move out of an `if` whose other way
/// is the rest of the sequence: a shorter one (a lone `return;`) reads as
/// well as a guard clause.
const MIN_HOISTED_REST_COST: u32 = 2;

/// Copies of one tail that end both ways out of an `if`, printed once
/// after it (the use-types layer, `PassSet::USE_TYPES`):
///
/// * `if (c) { X; T } else { Z; T }` is `if (c) { X } else { Z } T`;
/// * `if (c) { X; T } Y; T` where `T` never falls through is `if (c) { X }
///   else { Y } T`: the rest runs exactly when `c` is false, as the arm
///   never falls out of its `if`.
///
/// The two copies are the same code (`same_code`: the same blocks with the
/// same values and variables), so either runs the same statements from
/// the same state, and each path runs what it ran before, in the same
/// order. No jump is added. The copy that goes holds no label a jump
/// names, and the statements moved into the `else` arm hold none either.
/// Lists are rewritten innermost first. Returns the copies removed.
pub(crate) fn hoist_tails(nodes: &mut Vec<Node>, label_used: &[bool]) -> u32 {
    let mut hoisted = 0;
    hoist_list(nodes, label_used, 0, &mut hoisted);
    hoisted
}

fn hoist_list(list: &mut Vec<Node>, label_used: &[bool], depth: usize, hoisted: &mut u32) {
    if depth > MAX_FOLD_DEPTH {
        return;
    }
    for node in list.iter_mut() {
        for_each_list(node, |_, inner| {
            hoist_list(inner, label_used, depth + 1, hoisted)
        });
    }
    for _ in 0..MAX_HOIST_ROUNDS {
        let mut changed = false;
        let mut at = list.len();
        while at > 0 {
            at -= 1;
            if hoist_at(list, at, label_used) {
                *hoisted += 1;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

/// Whether a node prints nothing and changes no state the text shows: a
/// label (a place) or a memory join (a name for the memory there).
fn quiet(node: &Node) -> bool {
    matches!(node, Node::Label(_) | Node::Stmt(Stmt::MemJoin { .. }))
}

/// Where the longest common tail of two lists starts in each: the same
/// nodes, one by one, from the end, with quiet nodes left out of the
/// comparison. Each start takes the quiet nodes just before it, so that a
/// copy's labels go with it. `None` when no printed node is common.
fn common_tail(a: &[Node], b: &[Node]) -> Option<(usize, usize)> {
    let (mut i, mut j) = (a.len(), b.len());
    let mut start = None;
    loop {
        let mut x = i;
        while x > 0 && quiet(&a[x - 1]) {
            x -= 1;
        }
        let mut y = j;
        while y > 0 && quiet(&b[y - 1]) {
            y -= 1;
        }
        if x == 0 || y == 0 || !same_code(&a[x - 1..x], &b[y - 1..y]) {
            break;
        }
        i = x - 1;
        j = y - 1;
        start = Some((i, j));
    }
    let (mut i, mut j) = start?;
    while i > 0 && quiet(&a[i - 1]) {
        i -= 1;
    }
    while j > 0 && quiet(&b[j - 1]) {
        j -= 1;
    }
    Some((i, j))
}

/// `hoist_tails` at the `if` that stands at `at`, when it is one.
fn hoist_at(list: &mut Vec<Node>, at: usize, label_used: &[bool]) -> bool {
    let Node::If { then_, else_, .. } = &list[at] else {
        return false;
    };
    if shown(else_) {
        // Both arms end with the tail.
        let Some((i, j)) = common_tail(then_, else_) else {
            return false;
        };
        if cost(&then_[i..]) == 0
            || names_labels(&then_[i..], label_used)
            || (!shown(&then_[..i]) && !shown(&else_[..j]))
        {
            return false;
        }
        let Node::If {
            block,
            cond,
            mut then_,
            mut else_,
        } = list.remove(at)
        else {
            unreachable!("an `if` stands here");
        };
        then_.truncate(i);
        let tail: Vec<Node> = else_.drain(j..).collect();
        list.insert(at, oriented(block, cond, then_, else_));
        list.splice(at + 1..at + 1, tail);
        return true;
    }
    // The arm ends with the tail, and so does the rest of the sequence.
    let rest = &list[at + 1..];
    let Some((i, j)) = common_tail(then_, rest) else {
        return false;
    };
    let tail = &rest[j..];
    // An edge copy before an exit prints on the exit's line.
    let copies = tail
        .iter()
        .filter(|node| matches!(node, Node::Stmt(Stmt::Copy { .. })))
        .count() as u32;
    if cost(tail).saturating_sub(copies) < MIN_HOISTED_REST_COST
        || !never_falls_through(tail)
        || names_labels(&then_[i..], label_used)
        || names_labels(&rest[..j], label_used)
        || (!shown(&then_[..i]) && !shown(&rest[..j]))
    {
        return false;
    }
    let moved: Vec<Node> = list.drain(at + 1..at + 1 + j).collect();
    let Node::If {
        block,
        cond,
        mut then_,
        mut else_,
    } = list.remove(at)
    else {
        unreachable!("an `if` stands here");
    };
    then_.truncate(i);
    else_.extend(moved);
    list.insert(at, oriented(block, cond, then_, else_));
    true
}

/// `if (c) { then_ } else { else_ }`, as `if (!c) { else_ }` when the
/// `then` arm prints nothing.
fn oriented(block: BlockId, cond: super::emit::Cond, then_: Vec<Node>, else_: Vec<Node>) -> Node {
    if !shown(&then_) && shown(&else_) {
        let mut arm = then_;
        arm.extend(else_);
        return Node::If {
            block,
            cond: super::emit::Cond {
                value: cond.value,
                negate: !cond.negate,
            },
            then_: arm,
            else_: Vec::new(),
        };
    }
    Node::If {
        block,
        cond,
        then_,
        else_,
    }
}

/// Whether a list prints a statement, a test or a jump.
fn shown(nodes: &[Node]) -> bool {
    nodes.iter().any(|node| {
        !matches!(
            node,
            Node::Label(_) | Node::Stmt(Stmt::MemJoin { .. } | Stmt::HiddenSave { .. })
        )
    })
}

/// A labelled tail reached only by one `goto` moves to that `goto`: `goto
/// L; ... X; return; L: R` where nothing falls into `L` (what stands
/// before it never falls through), `R` runs to the end of its sequence and
/// never falls through, and no `break` or `continue` in `R` leaves it, is
/// `R; ... X; return;`. The jump and the label go; `R` runs exactly where
/// the jump led. Returns whether one moved.
fn inline_single_jump(nodes: &mut Vec<Node>, label_used: &[bool], kept: &[bool]) -> bool {
    let mut count = vec![0u32; label_used.len()];
    count_gotos(nodes, &mut count);
    let mut found = None;
    find_inlinable(nodes, &mut Vec::new(), label_used, kept, &count, &mut found);
    let Some((path, at, label)) = found else {
        return false;
    };
    let moved: Vec<Node> = list_at_mut(nodes, &path).drain(at..).collect();
    let Some((goto_path, goto_at)) = find_goto(nodes, &mut Vec::new(), label) else {
        // Not reachable: the one jump was counted. Put the tail back.
        list_at_mut(nodes, &path).extend(moved);
        return false;
    };
    let list = list_at_mut(nodes, &goto_path);
    list.splice(goto_at..=goto_at, moved);
    true
}

fn count_gotos(nodes: &mut [Node], count: &mut [u32]) {
    for node in nodes.iter_mut() {
        if let Node::Goto { target, .. } = node
            && let Some(slot) = count.get_mut(*target as usize)
        {
            *slot += 1;
        }
        for_each_list(node, |_, inner| count_gotos(inner, count));
    }
}

fn find_inlinable(
    list: &[Node],
    path: &mut Path,
    label_used: &[bool],
    kept: &[bool],
    count: &[u32],
    found: &mut Option<(Path, usize, BlockId)>,
) {
    if found.is_some() || path.len() > MAX_FOLD_DEPTH {
        return;
    }
    for (index, node) in list.iter().enumerate() {
        if let Node::Label(label) = node
            && index > 0
            && label_used.get(*label as usize).copied().unwrap_or(false)
            && !kept.get(*label as usize).copied().unwrap_or(true)
            && count.get(*label as usize) == Some(&1)
            && never_falls_through(&list[..index])
            && never_falls_through(&list[index..])
            && !escapes(&list[index..], 0)
            && !jumps_to(&list[index..], *label)
        {
            *found = Some((path.clone(), index, *label));
            return;
        }
        match node {
            Node::If { then_, else_, .. } => {
                for (slot, arm) in [then_, else_].into_iter().enumerate() {
                    path.push((index, slot));
                    find_inlinable(arm, path, label_used, kept, count, found);
                    path.pop();
                }
            }
            Node::While { prelude, body, .. } => {
                for (slot, arm) in [prelude, body].into_iter().enumerate() {
                    path.push((index, slot));
                    find_inlinable(arm, path, label_used, kept, count, found);
                    path.pop();
                }
            }
            Node::DoWhile { body, .. } | Node::Loop { body, .. } => {
                path.push((index, 0));
                find_inlinable(body, path, label_used, kept, count, found);
                path.pop();
            }
            _ => {}
        }
        if found.is_some() {
            return;
        }
    }
}

/// Whether a list holds a `goto` to `label`.
fn jumps_to(nodes: &[Node], label: BlockId) -> bool {
    nodes.iter().any(|node| match node {
        Node::Goto { target, .. } => *target == label,
        Node::If { then_, else_, .. } => jumps_to(then_, label) || jumps_to(else_, label),
        Node::While { prelude, body, .. } => jumps_to(prelude, label) || jumps_to(body, label),
        Node::DoWhile { body, .. } | Node::Loop { body, .. } => jumps_to(body, label),
        Node::Switch { cases, default, .. } => {
            cases.iter().any(|case| jumps_to(&case.body, label))
                || default.as_ref().is_some_and(|body| jumps_to(body, label))
        }
        _ => false,
    })
}

/// Where the `goto` to `label` stands.
fn find_goto(list: &[Node], path: &mut Path, label: BlockId) -> Option<(Path, usize)> {
    for (index, node) in list.iter().enumerate() {
        if matches!(node, Node::Goto { target, .. } if *target == label) {
            return Some((path.clone(), index));
        }
        let lists: Vec<(usize, &[Node])> = match node {
            Node::If { then_, else_, .. } => vec![(0, then_), (1, else_)],
            Node::While { prelude, body, .. } => vec![(0, prelude), (1, body)],
            Node::DoWhile { body, .. } | Node::Loop { body, .. } => vec![(0, body)],
            Node::Switch { cases, default, .. } => {
                let mut lists: Vec<(usize, &[Node])> = cases
                    .iter()
                    .enumerate()
                    .map(|(slot, case)| (slot, case.body.as_slice()))
                    .collect();
                if let Some(body) = default {
                    lists.push((cases.len(), body.as_slice()));
                }
                lists
            }
            _ => Vec::new(),
        };
        for (slot, inner) in lists {
            path.push((index, slot));
            if let Some(found) = find_goto(inner, path, label) {
                return Some(found);
            }
            path.pop();
        }
    }
    None
}

/// Deepest list `fold_forward_jumps` rewrites.
const MAX_FOLD_DEPTH: usize = 64;

/// Mark the targets of every `goto` of the tree.
fn goto_targets(nodes: &mut [Node], named: &mut [bool]) {
    for node in nodes.iter_mut() {
        if let Node::Goto { target, .. } = node
            && let Some(slot) = named.get_mut(*target as usize)
        {
            *slot = true;
        }
        for_each_list(node, |_, inner| goto_targets(inner, named));
    }
}

const NO_BLOCK: BlockId = BlockId::MAX;

#[allow(clippy::too_many_arguments)]
fn collect(
    list: &[Node],
    path: &mut Path,
    depth: usize,
    from: BlockId,
    shared_arm: bool,
    label_used: &[bool],
    sites: &mut Vec<Site>,
    order: &mut usize,
) {
    if sites.len() >= MAX_SITES {
        return;
    }
    let chained = chained_ifs(list);
    let mut from = from;
    for (index, node) in list.iter().enumerate() {
        *order += 1;
        match node {
            Node::Label(label) => {
                let marked = *label & COPY_MARK != 0;
                let block = *label & !COPY_MARK;
                let named = !marked && label_used.get(block as usize).copied().unwrap_or(true);
                let rest = &list[index..];
                // A named label is where jumps already go: copies of what
                // follows it may jump there too, and it stays.
                if never_falls_through(rest)
                    && !escapes(rest, 0)
                    && (named || !names_labels(rest, label_used))
                {
                    let cost = cost(rest);
                    if cost >= MIN_MERGED_COST {
                        sites.push(Site {
                            path: path.clone(),
                            index,
                            block,
                            depth,
                            from: if from == NO_BLOCK { block } else { from },
                            cost,
                            replaceable: !shared_arm && !named,
                            keepable: !marked && !shared_arm,
                            named,
                            order: *order,
                        });
                    }
                }
                from = block;
            }
            Node::If {
                block,
                then_,
                else_,
                ..
            } => {
                let shared = shared_arm || chained[index];
                for (slot, arm) in [then_, else_].into_iter().enumerate() {
                    path.push((index, slot));
                    collect(
                        arm,
                        path,
                        depth + 1,
                        *block,
                        shared,
                        label_used,
                        sites,
                        order,
                    );
                    path.pop();
                }
                from = *block;
            }
            Node::While {
                header,
                prelude,
                body,
                ..
            } => {
                for (slot, arm) in [prelude, body].into_iter().enumerate() {
                    path.push((index, slot));
                    collect(
                        arm,
                        path,
                        depth + 1,
                        *header,
                        shared_arm,
                        label_used,
                        sites,
                        order,
                    );
                    path.pop();
                }
                from = *header;
            }
            Node::DoWhile { latch, body, .. } => {
                path.push((index, 0));
                collect(
                    body,
                    path,
                    depth + 1,
                    *latch,
                    shared_arm,
                    label_used,
                    sites,
                    order,
                );
                path.pop();
                from = *latch;
            }
            Node::Loop { header, body } => {
                path.push((index, 0));
                collect(
                    body,
                    path,
                    depth + 1,
                    *header,
                    shared_arm,
                    label_used,
                    sites,
                    order,
                );
                path.pop();
                from = *header;
            }
            Node::Switch {
                block,
                cases,
                default,
                ..
            } => {
                for (slot, case) in cases.iter().enumerate() {
                    path.push((index, slot));
                    collect(
                        &case.body,
                        path,
                        depth + 1,
                        *block,
                        shared_arm,
                        label_used,
                        sites,
                        order,
                    );
                    path.pop();
                }
                if let Some(body) = default {
                    path.push((index, cases.len()));
                    collect(
                        body,
                        path,
                        depth + 1,
                        *block,
                        shared_arm,
                        label_used,
                        sites,
                        order,
                    );
                    path.pop();
                }
                from = *block;
            }
            _ => {}
        }
    }
}

/// The `if`s of a list whose `then` arm equals that of the next `if`
/// (with nothing printed between and no `else`): the text prints the two
/// as one `if (a || b)`, so their arms are printed once already.
fn chained_ifs(list: &[Node]) -> Vec<bool> {
    let mut chained = vec![false; list.len()];
    let quiet = |node: &Node| {
        matches!(
            node,
            Node::Label(_) | Node::Stmt(Stmt::MemJoin { .. } | Stmt::HiddenSave { .. })
        )
    };
    for index in 0..list.len() {
        let Node::If { then_, else_, .. } = &list[index] else {
            continue;
        };
        if !else_.iter().all(quiet) {
            continue;
        }
        let mut next = index + 1;
        while next < list.len() && quiet(&list[next]) {
            next += 1;
        }
        if let Some(Node::If {
            then_: other,
            else_: other_else,
            ..
        }) = list.get(next)
            && other_else.iter().all(quiet)
            && flat(then_)
            && same_arm(then_, other)
        {
            chained[index] = true;
            chained[next] = true;
        }
    }
    chained
}

/// Whether an arm holds only statements and jumps, the arms the text can
/// print once for two tests (`emit_text`'s `same_arm`).
fn flat(arm: &[Node]) -> bool {
    arm.iter().all(|node| {
        matches!(
            node,
            Node::Label(_)
                | Node::Stmt(_)
                | Node::Exit { .. }
                | Node::Break { .. }
                | Node::Continue { .. }
                | Node::Goto { .. }
        )
    })
}

/// Two arms equal once the labels no jump names are left out.
fn same_arm(a: &[Node], b: &[Node]) -> bool {
    let shown = |nodes: &[Node]| -> Vec<Node> {
        nodes
            .iter()
            .filter(|node| !matches!(node, Node::Label(_)))
            .cloned()
            .collect()
    };
    shown(a) == shown(b)
}

/// The site whose copies save the most lines, and the copies to replace.
fn best_group(nodes: &[Node], sites: &[Site], merged_exits: bool) -> Option<(usize, Vec<usize>)> {
    let mut best: Option<(i64, usize, Vec<usize>)> = None;
    let mut grouped = vec![false; sites.len()];
    for first in 0..sites.len() {
        if grouped[first] {
            continue;
        }
        let rest = &list_at(nodes, &sites[first].path)[sites[first].index..];
        let mut group = vec![first];
        for other in first + 1..sites.len() {
            if grouped[other] || sites[other].block != sites[first].block {
                continue;
            }
            let other_rest = &list_at(nodes, &sites[other].path)[sites[other].index..];
            if same_code(&other_rest[1..], &rest[1..]) {
                group.push(other);
            }
        }
        for &member in &group {
            grouped[member] = true;
        }
        if group.len() < 2 {
            continue;
        }
        // Keep the copy jumps already name, else the least nested copy,
        // then the first printed.
        let Some(&keep) = group
            .iter()
            .filter(|&&at| sites[at].keepable)
            .min_by_key(|&&at| (!sites[at].named, sites[at].depth, sites[at].order))
        else {
            continue;
        };
        let replaced: Vec<usize> = group
            .iter()
            .copied()
            .filter(|&at| at != keep && sites[at].replaceable)
            .filter(|&at| !inside(&sites[keep], &sites[at]) && !inside(&sites[at], &sites[keep]))
            .collect();
        // No two replaced copies may hold one another.
        let mut disjoint = Vec::new();
        for at in replaced {
            if disjoint.iter().all(|&other: &usize| {
                !inside(&sites[at], &sites[other]) && !inside(&sites[other], &sites[at])
            }) {
                disjoint.push(at);
            }
        }
        if disjoint.is_empty() {
            continue;
        }
        let cost = i64::from(sites[first].cost);
        // Each replaced copy becomes one line; a new label is one more.
        let label = i64::from(!sites[keep].named);
        let saving = disjoint.len() as i64 * (cost - 1) - label;
        let single_preceding_nested = merged_exits
            && cost >= 5
            && disjoint.len() == 1
            && sites[disjoint[0]].depth > sites[keep].depth
            && sites[disjoint[0]].order < sites[keep].order;
        let too_small = if merged_exits {
            saving <= 0
                || (label > 0 && disjoint.len() < 2 && !single_preceding_nested)
                || cost < i64::from(MIN_MERGED_COST)
                || saving + label < MERGED_EXITS_SAVING_PER_GOTO * disjoint.len() as i64
        } else {
            saving <= 0
                || (label > 0 && disjoint.len() < 2)
                || cost < i64::from(MIN_MERGED_COST)
                || saving < MIN_SAVING_PER_GOTO * disjoint.len() as i64
        };
        if too_small {
            continue;
        }
        if best
            .as_ref()
            .is_none_or(|(best_saving, ..)| saving > *best_saving)
        {
            best = Some((saving, keep, disjoint));
        }
    }
    best.map(|(_, keep, replaced)| (keep, replaced))
}

/// Whether two node lists run the same: equal once the labels and memory
/// joins are left out (a label only names a place; a memory join prints
/// nothing and changes no state, it only names the memory there).
fn same_code(a: &[Node], b: &[Node]) -> bool {
    let kept = |node: &&Node| !matches!(node, Node::Label(_) | Node::Stmt(Stmt::MemJoin { .. }));
    let mut a = a.iter().filter(kept);
    let mut b = b.iter().filter(kept);
    loop {
        match (a.next(), b.next()) {
            (None, None) => return true,
            (Some(x), Some(y)) => {
                let same = match (x, y) {
                    (
                        Node::If {
                            block: p,
                            cond: c,
                            then_: t,
                            else_: e,
                        },
                        Node::If {
                            block: q,
                            cond: d,
                            then_: u,
                            else_: f,
                        },
                    ) => p == q && c == d && same_code(t, u) && same_code(e, f),
                    (
                        Node::While {
                            header: p,
                            prelude: r,
                            cond: c,
                            body: t,
                        },
                        Node::While {
                            header: q,
                            prelude: s,
                            cond: d,
                            body: u,
                        },
                    ) => p == q && c == d && same_code(r, s) && same_code(t, u),
                    (
                        Node::DoWhile {
                            latch: p,
                            body: t,
                            cond: c,
                        },
                        Node::DoWhile {
                            latch: q,
                            body: u,
                            cond: d,
                        },
                    ) => p == q && c == d && same_code(t, u),
                    (Node::Loop { header: p, body: t }, Node::Loop { header: q, body: u }) => {
                        p == q && same_code(t, u)
                    }
                    (x, y) => x == y,
                };
                if !same {
                    return false;
                }
            }
            _ => return false,
        }
    }
}

/// Whether the copy of `inner` lies within the copy of `outer`: its list
/// is a list of a node at or after the start of `outer`, or the same list
/// from a later index.
fn inside(inner: &Site, outer: &Site) -> bool {
    let depth = outer.path.len();
    if inner.path.len() < depth || inner.path[..depth] != outer.path[..] {
        return false;
    }
    match inner.path.get(depth) {
        None => inner.index >= outer.index,
        Some(&(index, _)) => index >= outer.index,
    }
}

fn list_at<'a>(nodes: &'a [Node], path: &[(usize, usize)]) -> &'a [Node] {
    let mut list = nodes;
    for &(index, slot) in path {
        list = match &list[index] {
            Node::If { then_, else_, .. } => {
                if slot == 0 {
                    then_
                } else {
                    else_
                }
            }
            Node::While { prelude, body, .. } => {
                if slot == 0 {
                    prelude
                } else {
                    body
                }
            }
            Node::DoWhile { body, .. } | Node::Loop { body, .. } => body,
            Node::Switch { cases, default, .. } => match cases.get(slot) {
                Some(case) => &case.body,
                None => default.as_deref().expect("a path names the default"),
            },
            _ => unreachable!("a path names a node with lists"),
        };
    }
    list
}

fn list_at_mut<'a>(nodes: &'a mut Vec<Node>, path: &[(usize, usize)]) -> &'a mut Vec<Node> {
    let mut list = nodes;
    for &(index, slot) in path {
        list = match &mut list[index] {
            Node::If { then_, else_, .. } => {
                if slot == 0 {
                    then_
                } else {
                    else_
                }
            }
            Node::While { prelude, body, .. } => {
                if slot == 0 {
                    prelude
                } else {
                    body
                }
            }
            Node::DoWhile { body, .. } | Node::Loop { body, .. } => body,
            Node::Switch { cases, default, .. } => {
                if slot < cases.len() {
                    &mut cases[slot].body
                } else {
                    default.as_mut().expect("a path names the default")
                }
            }
            _ => unreachable!("a path names a node with lists"),
        };
    }
    list
}

/// Remove every `Label(block)` but the one at `keep`.
fn remove_labels(
    list: &mut Vec<Node>,
    path: &mut Path,
    block: BlockId,
    keep: Option<(&Path, usize)>,
) {
    for (index, node) in list.iter_mut().enumerate() {
        for_each_list(node, |slot, inner| {
            path.push((index, slot));
            remove_labels(inner, path, block, keep);
            path.pop();
        });
    }
    let here = keep
        .filter(|(keep_path, _)| **keep_path == *path)
        .map(|(_, at)| at);
    let mut index = 0;
    list.retain(|node| {
        let at = index;
        index += 1;
        !matches!(node, Node::Label(label) if *label == block && here != Some(at))
    });
}

fn unmark_copies(list: &mut Vec<Node>, label_used: &[bool]) {
    for node in list.iter_mut() {
        for_each_list(node, |_, inner| unmark_copies(inner, label_used));
    }
    // A copy of a block whose label a jump of the layout names keeps its
    // mark: it may become a jump to that label, never the kept copy, and
    // the marks left are removed after the merges.
    for node in list.iter_mut() {
        if let Node::Label(block) = node
            && *block & COPY_MARK != 0
            && !label_used
                .get((*block & !COPY_MARK) as usize)
                .copied()
                .unwrap_or(true)
        {
            *block &= !COPY_MARK;
        }
    }
}

/// Remove the labels still marked as copies.
fn drop_marks(list: &mut Vec<Node>) {
    for node in list.iter_mut() {
        for_each_list(node, drop_marks_in);
    }
    list.retain(|node| !matches!(node, Node::Label(block) if *block & COPY_MARK != 0));
}

fn drop_marks_in(_: usize, list: &mut Vec<Node>) {
    drop_marks(list);
}

/// Remove the labels of copied blocks that no jump names.
fn strip_unused_labels(list: &mut Vec<Node>, label_used: &[bool], copied: &[bool]) {
    for node in list.iter_mut() {
        for_each_list(node, |_, inner| {
            strip_unused_labels(inner, label_used, copied)
        });
    }
    list.retain(|node| match node {
        Node::Label(block) => {
            let slot = *block as usize;
            label_used.get(slot).copied().unwrap_or(true)
                || !copied.get(slot).copied().unwrap_or(false)
        }
        _ => true,
    });
}

fn for_each_list(node: &mut Node, mut visit: impl FnMut(usize, &mut Vec<Node>)) {
    match node {
        Node::If { then_, else_, .. } => {
            visit(0, then_);
            visit(1, else_);
        }
        Node::While { prelude, body, .. } => {
            visit(0, prelude);
            visit(1, body);
        }
        Node::DoWhile { body, .. } | Node::Loop { body, .. } => visit(0, body),
        Node::Switch { cases, default, .. } => {
            let count = cases.len();
            for (slot, case) in cases.iter_mut().enumerate() {
                visit(slot, &mut case.body);
            }
            if let Some(body) = default {
                visit(count, body);
            }
        }
        _ => {}
    }
}

/// Whether control never runs past the end of a node list (as
/// `emit::never_falls_through`).
fn never_falls_through(nodes: &[Node]) -> bool {
    let last = nodes.iter().rev().find(|node| {
        !matches!(
            node,
            Node::Stmt(Stmt::MemJoin { .. } | Stmt::HiddenSave { .. })
        )
    });
    match last {
        Some(Node::Exit { .. } | Node::Goto { .. }) => true,
        Some(Node::If { then_, else_, .. }) => {
            never_falls_through(then_) && never_falls_through(else_)
        }
        Some(Node::Loop { body, .. }) => !breaks(body),
        _ => false,
    }
}

/// Whether a `while (true)` body holds a `break` of its own loop.
fn breaks(nodes: &[Node]) -> bool {
    nodes.iter().any(|node| match node {
        Node::Break { .. } => true,
        Node::If { then_, else_, .. } => breaks(then_) || breaks(else_),
        _ => false,
    })
}

/// Whether a list holds a `break` or `continue` that leaves it (`loops` is
/// the number of loops of the list that enclose the node), or the landing
/// of an indirect jump.
fn escapes(nodes: &[Node], loops: usize) -> bool {
    nodes.iter().any(|node| match node {
        Node::Break { .. } | Node::Continue { .. } => loops == 0,
        Node::Landing { .. } | Node::Switch { .. } => true,
        Node::If { then_, else_, .. } => escapes(then_, loops) || escapes(else_, loops),
        Node::While { prelude, body, .. } => {
            escapes(prelude, loops + 1) || escapes(body, loops + 1)
        }
        Node::DoWhile { body, .. } | Node::Loop { body, .. } => escapes(body, loops + 1),
        _ => false,
    })
}

/// Whether a list holds a label some jump names.
fn names_labels(nodes: &[Node], label_used: &[bool]) -> bool {
    nodes.iter().any(|node| match node {
        Node::Label(block) => {
            *block & COPY_MARK == 0 && label_used.get(*block as usize).copied().unwrap_or(true)
        }
        Node::If { then_, else_, .. } => {
            names_labels(then_, label_used) || names_labels(else_, label_used)
        }
        Node::While { prelude, body, .. } => {
            names_labels(prelude, label_used) || names_labels(body, label_used)
        }
        Node::DoWhile { body, .. } | Node::Loop { body, .. } => names_labels(body, label_used),
        _ => false,
    })
}

/// About the lines a list prints.
fn cost(nodes: &[Node]) -> u32 {
    nodes
        .iter()
        .map(|node| match node {
            Node::Label(_) | Node::Stmt(Stmt::MemJoin { .. } | Stmt::HiddenSave { .. }) => 0,
            Node::If { then_, else_, .. } => {
                let else_cost = cost(else_);
                1 + cost(then_) + if else_cost > 0 { 1 + else_cost } else { 0 }
            }
            Node::While { prelude, body, .. } => 2 + cost(prelude) + cost(body),
            Node::DoWhile { body, .. } | Node::Loop { body, .. } => 2 + cost(body),
            _ => 1,
        })
        .sum()
}

#[cfg(test)]
#[path = "structure_merge_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "structure_chain_tests.rs"]
mod chain_tests;
