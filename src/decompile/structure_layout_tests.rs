//! Tests of the layout choices that keep `goto` out of the text: the
//! two-test condition laid out as one `if`, the meeting point of a
//! branch's arms inside one loop iteration, and copies of a longer return
//! tail reached from places that share no `if`.
//!
//! Each program is written by hand with the control flow named in its
//! comment. Every expectation is checked three ways: the statement tree
//! runs as the IR does on six seeds (`check_traces`), the printed text runs
//! as the IR does on eight seeds (`structure_check::check`), and the text
//! has the shape the comment states. None of the expected shapes is taken
//! from the emitter's output.

use crate::decompile::emit::tests::{check_citations, check_traces, run, side, text};
use crate::decompile::pipeline::Output;
use crate::decompile::ssa_build::tests::{
    absolute, add, block, branch, compare, constant, function, read, store, write,
};
use crate::decompile::structure_check::{TextCheck, check};
use crate::ir::{BinaryOp, Effect, FunctionIr, Value};

fn ret() -> Effect {
    Effect::Return { stack_pop_bytes: 0 }
}

fn masked(root: &str, mask: u64) -> Effect {
    write(
        root,
        Value::Binary {
            op: BinaryOp::And,
            left: Box::new(read(root)),
            right: Box::new(constant(mask)),
            bits: 64,
        },
    )
}

fn decrement(root: &str) -> Effect {
    write(root, add(read(root), constant(u64::MAX)))
}

/// Run as a PE x86-64 image; the tree and the text must both run as the
/// IR does, and every instruction must be cited. Returns the text.
fn checked(name: &str, ir: &FunctionIr) -> (Output, String) {
    let output = run(ir, Some(side("pe", "x86_64")));
    assert_eq!(check_traces(name, ir, &output), 6, "{name}: tree seeds");
    match check(ir, &output, 1..9) {
        TextCheck::Passed { compared } => assert_eq!(compared, 8, "{name}: text seeds"),
        other => panic!("{name}: {other:?}\n{}", text(&output)),
    }
    check_citations(name, &output);
    let printed = text(&output);
    (output, printed)
}

/// ```c
/// rcx &= 7; rdx &= 7;
/// if (rcx < 4 || rdx < 4) {          // 0 and 4 both go to 0x20
///     rax = 1;                       // 0x20
///     while (rcx != 0) rcx--;        // 0x30, 0x32: a loop in the arm
/// } else {
///     rax = 2;                       // 6
/// }
/// rax += rcx; 48 stores; return;     // 0x40
/// ```
/// The arm both tests lead to holds a loop, which no region copy may take,
/// so before two-test conditions it was reached by a `goto`.
fn either_test_enters_a_loop() -> FunctionIr {
    function(vec![
        block(
            0,
            &[0x20, 4],
            vec![
                masked("rcx", 7),
                masked("rdx", 7),
                compare(read("rcx"), constant(4)),
                branch(0x20, Some("b")),
            ],
        ),
        block(
            4,
            &[0x20, 6],
            vec![compare(read("rdx"), constant(4)), branch(0x20, Some("b"))],
        ),
        block(
            6,
            &[0x40],
            vec![write("rax", constant(2)), branch(0x40, None)],
        ),
        block(
            0x20,
            &[0x30],
            vec![write("rax", constant(1)), branch(0x30, None)],
        ),
        block(
            0x30,
            &[0x40, 0x32],
            vec![compare(read("rcx"), constant(0)), branch(0x40, Some("e"))],
        ),
        block(0x32, &[0x30], vec![decrement("rcx"), branch(0x30, None)]),
        block(0x40, &[], long_return()),
    ])
}

/// `rax += rcx;`, 48 stores of `rax`, return: far longer than any tail
/// that is copied, so the arms before it must meet there.
fn long_return() -> Vec<Effect> {
    let mut effects = vec![write("rax", add(read("rax"), read("rcx")))];
    for slot in 0..48u64 {
        effects.push(store(absolute(0xa000 + slot * 8), read("rax")));
    }
    effects.push(ret());
    effects
}

#[test]
fn two_tests_that_lead_to_one_region_print_as_one_condition() {
    let ir = either_test_enters_a_loop();
    let (output, printed) = checked("either_test_enters_a_loop", &ir);
    assert!(!printed.contains("goto"), "{printed}");
    assert!(printed.contains(" || "), "{printed}");
    // The loop is printed once, under the joined condition.
    assert_eq!(printed.matches("while").count(), 1, "{printed}");
    let stats = output.emitted.as_ref().unwrap().stats.tree;
    assert_eq!(stats.gotos, 0);
}

/// The same program where the edges into the shared region carry
/// different values to the join after it: `rbx` is 3 when the first test
/// leads there and 5 when the second does. The two arms differ, so they
/// must not print as one condition, and the text must still run as the IR
/// does.
#[test]
fn two_tests_whose_edges_differ_are_not_joined() {
    let ir = function(vec![
        block(
            0,
            &[0x20, 5],
            vec![
                masked("rcx", 7),
                masked("rdx", 7),
                write("rbx", constant(3)),
                compare(read("rcx"), constant(4)),
                branch(0x20, Some("b")),
            ],
        ),
        block(
            5,
            &[0x20, 8],
            vec![
                write("rbx", constant(5)),
                compare(read("rdx"), constant(4)),
                branch(0x20, Some("b")),
            ],
        ),
        block(
            8,
            &[0x40],
            vec![write("rax", constant(2)), branch(0x40, None)],
        ),
        block(
            0x20,
            &[0x30],
            vec![write("rax", constant(1)), branch(0x30, None)],
        ),
        block(
            0x30,
            &[0x40, 0x32],
            vec![compare(read("rcx"), constant(0)), branch(0x40, Some("e"))],
        ),
        block(0x32, &[0x30], vec![decrement("rcx"), branch(0x30, None)]),
        block(
            0x40,
            &[],
            vec![
                write("rax", add(read("rax"), read("rbx"))),
                write("rax", add(read("rax"), read("rcx"))),
                ret(),
            ],
        ),
    ]);
    let (_, printed) = checked("either_test_with_different_edges", &ir);
    // `rbx` is 3 on one edge into the loop's arm and 5 on the other: the
    // arms differ and must not print as one condition.
    assert!(!printed.contains(" || "), "{printed}");
}

/// ```c
/// rcx &= 7; rdx &= 1; rbx = 0;
/// while (true) {                       // 0x10
///     if (rcx == 0) break;
///     if (rcx == 3) {                  // 0x12
///         if (rdx == 0) break;         // 0x20
///         rax += 1;                    // 0x22
///     } else if (rcx == 5) {           // 0x14
///         if (rdx == 0) break;         // 0x16
///     }
///     store * 20; rcx--;               // 0x30: where the arms meet
/// }
/// rax = rbx; return;                   // 0x50
/// ```
/// The block where the arms meet inside the iteration is too long to
/// copy, and every arm that does not reach it leaves the loop.
fn arms_meet_inside_the_iteration() -> FunctionIr {
    let mut join = Vec::new();
    for slot in 0..70u64 {
        join.push(store(absolute(0x8000 + slot * 8), read("rcx")));
    }
    join.push(decrement("rcx"));
    join.push(branch(0x10, None));
    let join_block = block(0x100, &[0x10], join);
    function(vec![
        block(
            0,
            &[0x10],
            vec![
                masked("rcx", 7),
                masked("rdx", 1),
                write("rbx", constant(0)),
                write("rax", constant(0)),
                branch(0x10, None),
            ],
        ),
        block(
            0x10,
            &[0x200, 0x12],
            vec![compare(read("rcx"), constant(0)), branch(0x200, Some("e"))],
        ),
        block(
            0x12,
            &[0x20, 0x14],
            vec![compare(read("rcx"), constant(3)), branch(0x20, Some("e"))],
        ),
        block(
            0x14,
            &[0x100, 0x16],
            vec![compare(read("rcx"), constant(5)), branch(0x100, Some("ne"))],
        ),
        block(
            0x16,
            &[0x200, 0x18],
            vec![compare(read("rdx"), constant(0)), branch(0x200, Some("e"))],
        ),
        block(0x18, &[0x100], vec![branch(0x100, None)]),
        block(
            0x20,
            &[0x200, 0x22],
            vec![compare(read("rdx"), constant(0)), branch(0x200, Some("e"))],
        ),
        block(
            0x22,
            &[0x100],
            vec![
                write("rax", add(read("rax"), constant(1))),
                branch(0x100, None),
            ],
        ),
        join_block,
        block(
            0x200,
            &[],
            vec![write("rax", add(read("rax"), read("rbx"))), ret()],
        ),
    ])
}

#[test]
fn arms_that_leave_the_loop_meet_the_others_inside_the_iteration() {
    let ir = arms_meet_inside_the_iteration();
    let (_, printed) = checked("arms_meet_inside_the_iteration", &ir);
    assert!(!printed.contains("goto"), "{printed}");
    assert!(printed.contains("break;"), "{printed}");
    // The long join is printed once: each of its stores once.
    assert_eq!(printed.matches("0x8000 =").count(), 1, "{printed}");
}

/// ```c
/// if (rcx == 0) { rax = 1; goto cleanup; }     // 0 -> 0x40
/// *0x7000 = rdx;                                // 2
/// if (rdx == 0) { rax = 2; goto cleanup; }     // 2 -> 0x50
/// rax = 0; return;                              // 5
/// cleanup: 12 stores; return;                   // 0x60
/// ```
/// The cleanup is reached from two places that share no `if` and only
/// returns: printed again at each, it needs no `goto`. It is longer than
/// the eight lines every tail may have.
fn shared_cleanup() -> FunctionIr {
    let mut cleanup = Vec::new();
    for slot in 0..12u64 {
        cleanup.push(store(absolute(0x9000 + slot * 8), read("rax")));
    }
    cleanup.push(ret());
    function(vec![
        block(
            0,
            &[0x40, 2],
            vec![compare(read("rcx"), constant(0)), branch(0x40, Some("e"))],
        ),
        block(
            2,
            &[0x50, 5],
            vec![
                store(absolute(0x7000), read("rdx")),
                compare(read("rdx"), constant(0)),
                branch(0x50, Some("e")),
            ],
        ),
        block(5, &[], vec![write("rax", constant(0)), ret()]),
        block(
            0x40,
            &[0x60],
            vec![write("rax", constant(1)), branch(0x60, None)],
        ),
        block(
            0x50,
            &[0x60],
            vec![write("rax", constant(2)), branch(0x60, None)],
        ),
        block(0x60, &[], cleanup),
    ])
}

#[test]
fn a_longer_return_tail_reached_from_unrelated_places_is_copied() {
    let ir = shared_cleanup();
    let (output, printed) = checked("shared_cleanup", &ir);
    assert!(!printed.contains("goto"), "{printed}");
    // Two copies of the cleanup: each of its stores twice.
    assert_eq!(printed.matches("0x9000 =").count(), 2, "{printed}");
    assert!(output.emitted.as_ref().unwrap().stats.tree.duplicated_tails >= 1);
}

/// A cleanup where the arms of a branch meet stays one block after the
/// `if` even when it is long: the nest of `if`s around it needs no copy.
/// ```c
/// if (rcx == 0) rax = 1; else rax = 2;   // 0: both arms meet at 0x60
/// cleanup: 12 stores; return;
/// ```
#[test]
fn a_longer_tail_where_arms_meet_is_not_copied() {
    let mut cleanup = Vec::new();
    for slot in 0..12u64 {
        cleanup.push(store(absolute(0x9000 + slot * 8), read("rax")));
    }
    cleanup.push(ret());
    let ir = function(vec![
        block(
            0,
            &[0x40, 2],
            vec![compare(read("rcx"), constant(0)), branch(0x40, Some("e"))],
        ),
        block(
            2,
            &[0x60],
            vec![write("rax", constant(2)), branch(0x60, None)],
        ),
        block(
            0x40,
            &[0x60],
            vec![write("rax", constant(1)), branch(0x60, None)],
        ),
        block(0x60, &[], cleanup),
    ]);
    let (_, printed) = checked("joined_cleanup", &ir);
    assert!(!printed.contains("goto"), "{printed}");
    assert_eq!(printed.matches("0x9000 =").count(), 1, "{printed}");
}

fn count_nodes(nodes: &[crate::decompile::emit::Node]) -> usize {
    use crate::decompile::emit::Node;
    nodes
        .iter()
        .map(|node| {
            1 + match node {
                Node::If { then_, else_, .. } => count_nodes(then_) + count_nodes(else_),
                Node::While { prelude, body, .. } => count_nodes(prelude) + count_nodes(body),
                Node::DoWhile { body, .. } | Node::Loop { body, .. } => count_nodes(body),
                Node::Switch { cases, default, .. } => {
                    cases
                        .iter()
                        .map(|case| count_nodes(&case.body))
                        .sum::<usize>()
                        + default.as_ref().map_or(0, |body| count_nodes(body))
                }
                _ => 0,
            }
        })
        .sum()
}

fn nested_compounds(levels: u64) -> FunctionIr {
    let r = 0x100000;
    let mut blocks = Vec::new();
    for i in 0..levels {
        let b = 0x1000 * i;
        blocks.push(block(
            b,
            &[b + 0x1000, b + 2],
            vec![
                compare(read("rcx"), constant(i)),
                branch(b + 0x1000, Some("e")),
            ],
        ));
        blocks.push(block(
            b + 2,
            &[b + 0x1000, b + 4],
            vec![
                compare(read("rdx"), constant(i)),
                branch(b + 0x1000, Some("e")),
            ],
        ));
        blocks.push(block(
            b + 4,
            &[r],
            vec![write("rax", constant(i)), branch(r, None)],
        ));
    }
    blocks.push(block(
        0x1000 * levels,
        &[r],
        vec![write("rax", constant(99)), branch(r, None)],
    ));
    blocks.push(block(r, &[], long_return()));
    function(blocks)
}

/// ```c
/// if (rcx == 0 || rdx == 0) {
///     if (rcx == 1 || rdx == 1) {
///         ...                          // `levels` nested conditions
///             rax = 99;
///         ...
///     } else rax = 1;
/// } else rax = 0;
/// rax += rcx; 48 stores; return;
/// ```
/// Each two-test condition lays its shared arm out twice in the tree, so
/// nested ones double the tree at every level: 2^levels copies of the
/// innermost arm unless the copies are bounded.
#[test]
fn nested_two_test_conditions_keep_the_tree_bounded() {
    // Few levels: the conditions are joined and the text runs as the IR.
    let (_, printed) = checked("nested_compounds_4", &nested_compounds(4));
    assert_eq!(printed.matches(" || ").count(), 4, "{printed}");
    // 40 levels: 2^40 copies without a bound. Each level is three blocks
    // of at most four nodes, the return about fifty: far below the bound.
    let ir = nested_compounds(40);
    let (output, _) = checked("nested_compounds_40", &ir);
    let tree = &output.emitted.as_ref().unwrap().tree;
    let nodes = count_nodes(&tree.nodes);
    assert!(nodes <= 4_096, "{nodes} tree nodes");
}

/// As `checked`, under the readable twin of the native profile.
fn checked_readable(name: &str, ir: &FunctionIr) -> (Output, String) {
    use crate::decompile::profile::{native, with_readable};
    checked_profile(name, ir, with_readable(native()))
}

/// As `checked_readable`, with the readable-structure layer, whose passes
/// fold jumps after the layout.
fn checked_structured(name: &str, ir: &FunctionIr) -> (Output, String) {
    use crate::decompile::profile::{native, with_readable, with_readable_structure};
    checked_profile(name, ir, with_readable_structure(with_readable(native())))
}

fn checked_profile(
    name: &str,
    ir: &FunctionIr,
    profile: &'static crate::decompile::profile::SemanticProfile,
) -> (Output, String) {
    let output =
        crate::decompile::emit::tests::run_profile(ir, Some(side("pe", "x86_64")), profile);
    assert_eq!(check_traces(name, ir, &output), 6, "{name}: tree seeds");
    match check(ir, &output, 1..9) {
        TextCheck::Passed { compared } => assert_eq!(compared, 8, "{name}: text seeds"),
        other => panic!("{name}: {other:?}\n{}", text(&output)),
    }
    check_citations(name, &output);
    let printed = text(&output);
    (output, printed)
}

/// ```c
/// rcx &= 7; rdx &= 7;
/// if (rcx < 4) goto L30;            // 0: the second entry of the cycle
/// rax = 2;                          // 4
/// L20: if (rdx < 1) return;         // 0x20: the cycle's only exit leaves
/// rdx--;                            // 0x22
/// L30: rax += 1; goto L20;          // 0x30
/// ```
/// A cycle with two entries whose only exit returns: no block before it
/// had a post-dominator, and no natural loop covers it. The readable layer
/// lays it out as a loop entered once, the second entry copied up to the
/// header; the earlier profiles keep their `goto`.
fn two_entry_cycle() -> FunctionIr {
    function(vec![
        block(
            0,
            &[0x30, 4],
            vec![
                masked("rcx", 7),
                masked("rdx", 7),
                compare(read("rcx"), constant(4)),
                branch(0x30, Some("b")),
            ],
        ),
        block(
            4,
            &[0x20],
            vec![write("rax", constant(2)), branch(0x20, None)],
        ),
        block(
            0x20,
            &[0x40, 0x22],
            vec![compare(read("rdx"), constant(1)), branch(0x40, Some("b"))],
        ),
        block(0x22, &[0x30], vec![decrement("rdx"), branch(0x30, None)]),
        block(
            0x30,
            &[0x20],
            vec![
                write("rax", add(read("rax"), constant(1))),
                branch(0x20, None),
            ],
        ),
        block(0x40, &[], vec![ret()]),
    ])
}

#[test]
fn a_cycle_with_two_entries_is_a_loop_under_the_readable_layer() {
    let ir = two_entry_cycle();
    let (_, before) = checked("two_entry_cycle", &ir);
    assert!(before.contains("goto"), "{before}");
    let (output, printed) = checked_readable("two_entry_cycle_readable", &ir);
    assert!(!printed.contains("goto"), "{printed}");
    assert!(printed.contains("while"), "{printed}");
    let tree = &output.emitted.as_ref().unwrap().tree;
    assert_eq!(tree.stats.gotos, 0);
    assert!(tree.goto_causes.is_empty());
}

/// ```c
/// rcx &= 7; rdx &= 7;
/// if (rcx < 4) rax = 1; else rax = 2;   // 0, 4, 6: a diamond
/// L20: if (rdx < 1) return;             // 0x20: a cycle entered at 0x20
/// rdx--; if (rdx < 3) goto L30;         // 0x22
/// rax += 2;                             // 0x25
/// L30: rax += 1; goto L20;              // 0x30, entered from 0x22 and 0x25
/// ```
/// The cycle's only exit returns, so before the readable layer the
/// diamond's arms had no meeting point and each jumped to 0x20.
fn diamond_before_a_sealed_cycle() -> FunctionIr {
    function(vec![
        block(
            0,
            &[6, 4],
            vec![
                masked("rcx", 7),
                masked("rdx", 7),
                compare(read("rcx"), constant(4)),
                branch(6, Some("b")),
            ],
        ),
        block(
            4,
            &[0x20],
            vec![write("rax", constant(2)), branch(0x20, None)],
        ),
        block(
            6,
            &[0x20],
            vec![write("rax", constant(1)), branch(0x20, None)],
        ),
        block(
            0x20,
            &[0x40, 0x22],
            vec![compare(read("rdx"), constant(1)), branch(0x40, Some("b"))],
        ),
        block(
            0x22,
            &[0x30, 0x25],
            vec![
                decrement("rdx"),
                compare(read("rdx"), constant(3)),
                branch(0x30, Some("b")),
            ],
        ),
        block(
            0x25,
            &[0x30],
            vec![
                write("rax", add(read("rax"), constant(2))),
                branch(0x30, None),
            ],
        ),
        block(
            0x30,
            &[0x20],
            vec![
                write("rax", add(read("rax"), constant(1))),
                branch(0x20, None),
            ],
        ),
        block(0x40, &[], vec![ret()]),
    ])
}

#[test]
fn arms_in_front_of_a_cycle_that_only_returns_meet_under_the_readable_layer() {
    let ir = diamond_before_a_sealed_cycle();
    let (_, printed) = checked_readable("diamond_before_a_sealed_cycle", &ir);
    assert!(!printed.contains("goto"), "{printed}");
    assert!(printed.contains("else"), "{printed}");
}

/// Control-only AArch64 IR: each block `(start, kind, successors)` is one
/// four-byte instruction that ends in a conditional branch on `w0` to the
/// first successor (`C`), a jump (`J`), nothing (`F`) or a return (`R`). A
/// branch or a block without control falls through to its last successor,
/// wherever that is: the instruction's size reaches it.
fn control_only(spec: &[(u64, char, &[u64])]) -> FunctionIr {
    use crate::decompile::ssa_build::tests::{instruction, read_bits};
    use crate::ir::{Aarch64Condition, IrBlock, LiftStatus};
    let blocks = spec
        .iter()
        .map(|&(start, kind, successors)| {
            let mut last = instruction(start, LiftStatus::Exact, Vec::new());
            last.size = 4;
            if matches!(kind, 'C' | 'F') {
                last.size = (successors[successors.len() - 1] - start) as u32;
            }
            last.effects = match kind {
                'C' => vec![Effect::Aarch64Branch {
                    target: successors[0],
                    condition: Aarch64Condition::Zero {
                        value: read_bits("x0", 32),
                        negate: false,
                    },
                }],
                'J' => vec![branch(successors[0], None)],
                'R' => vec![ret()],
                _ => Vec::new(),
            };
            IrBlock {
                start,
                successors: successors.to_vec(),
                instructions: vec![last],
            }
        })
        .collect();
    function(blocks)
}

/// Issue #4: a copied region whose branch's post-dominator lies behind it.
///
/// ```text
/// 0x00 -> 0x04             0x10: if (w0 == 0) goto 0x30; else 0x14
/// 0x04: if (w0 == 0)       0x14: if (w0 == 0) goto 0x30; else 0x18  (loop)
///         goto 0x30;       0x18: if (w0 == 0) goto 0x38; else 0x1c
///       else goto 0x38     0x1c: goto 0x14
/// 0x30: (falls to 0x34)    0x38: goto 0x34
/// 0x34: if (w0 == 0) goto 0x10; else return (0x40)
/// ```
/// This is the control flow of the function the sweep of issue #4 stopped
/// on, reduced while the defect remained (the reduction kept no other
/// instruction). Inside the loop at 0x14, the jump from 0x18 to 0x38 is laid
/// out as a copy of the short region 0x38, 0x34, 0x10. Every path from the
/// branch at 0x10 meets again at 0x34, its post-dominator, which the copy
/// has already laid out; both arms leave the copy before they get there
/// (0x30 is where the loop exits, 0x14 continues it). The copy went on from
/// 0x34 anyway, met the branch at 0x10 again and recursed until the stack
/// overflowed, which aborted the sweep and the one-call decompilation of
/// such a function alike.
#[test]
fn a_region_copy_that_returns_to_its_own_blocks_stops() {
    let ir = control_only(&[
        (0x00, 'J', &[0x04]),
        (0x04, 'C', &[0x30, 0x38]),
        (0x10, 'C', &[0x30, 0x14]),
        (0x14, 'C', &[0x30, 0x18]),
        (0x18, 'C', &[0x38, 0x1c]),
        (0x1c, 'J', &[0x14]),
        (0x30, 'F', &[0x34]),
        (0x34, 'C', &[0x10, 0x40]),
        (0x38, 'J', &[0x34]),
        (0x40, 'R', &[]),
    ]);
    let cycles = || crate::decompile::emit::COPY_CYCLES.with(std::cell::Cell::get);
    // Under the profile below the source-structure layer, whose readable
    // structure is the one layout that copies regions.
    let before = cycles();
    let output = crate::decompile::emit::tests::run_profile(
        &ir,
        Some(side("macho", "aarch64")),
        crate::decompile::profile::before_source_structure(),
    );
    // The copy stopped where it came back to its own blocks ...
    assert_eq!(cycles(), before + 1);
    // ... and the tree was made without the readable-structure layer, as for
    // any layout that layer rejects: not the flat listing, and it runs as
    // the IR does.
    assert!(output.fallback.is_none(), "{:?}", output.fallback);
    assert!(output.emitted.is_some());
    assert_eq!(
        check_traces("a_region_copy_that_returns_to_its_own_blocks", &ir, &output),
        6
    );
    check_citations("a_region_copy_that_returns_to_its_own_blocks", &output);
    // Today's profile lays the function out under the source-structure
    // layer first, which copies the same region: the copy stops there too,
    // and then once more in the layout without that layer.
    let before = cycles();
    let output = crate::decompile::emit::tests::run_profile(
        &ir,
        Some(side("macho", "aarch64")),
        crate::decompile::profile::current(),
    );
    assert_eq!(cycles(), before + 2);
    assert!(output.fallback.is_none(), "{:?}", output.fallback);
    assert!(output.emitted.is_some());
    assert_eq!(
        check_traces("a_region_copy_that_returns_to_its_own_blocks", &ir, &output),
        6
    );
}

/// ```c
/// if (rcx < 4 || rdx < 4) {          // 0 and 4 both go to 0x20
///     rax = 1; rbx = 3;
///     if (rcx >= 2) {
///         if (rdx >= 2) goto out;    // 0x26
///         rbx = 5;                   // 0x30
///     }
///     do rax += 2; while (--rbx);    // 0x40, entered from 0x20 and 0x30
/// } else {
///     rax = 2;                       // 6
/// }
/// out:                               // 0x60
/// if (rsi < 4 || rdi < 4) {          // 0x60 and 0x64 both go to 0x80
///     rax += 1; while (rsi != 0) rsi--;
/// } else {
///     rax += 4;                      // 0x66
/// }
/// rax += rcx; 48 stores; return;     // 0xa0
/// ```
/// A jump into the first loop stands in the region the first two tests
/// share, beside the label it names; the second two tests share a plain
/// region.
fn one_condition_repeats_a_label(delphi: bool) -> FunctionIr {
    let mut ir = function(vec![
        block(
            0,
            &[0x20, 4],
            vec![
                masked("rcx", 7),
                masked("rdx", 7),
                compare(read("rcx"), constant(4)),
                branch(0x20, Some("b")),
            ],
        ),
        block(
            4,
            &[0x20, 6],
            vec![compare(read("rdx"), constant(4)), branch(0x20, Some("b"))],
        ),
        block(
            6,
            &[0x60],
            vec![write("rax", constant(2)), branch(0x60, None)],
        ),
        block(
            0x20,
            &[0x40, 0x24],
            vec![
                write("rax", constant(1)),
                write("rbx", constant(3)),
                compare(read("rcx"), constant(2)),
                branch(0x40, Some("b")),
            ],
        ),
        block(
            0x24,
            &[0x30, 0x26],
            vec![compare(read("rdx"), constant(2)), branch(0x30, Some("b"))],
        ),
        block(0x26, &[0x60], vec![branch(0x60, None)]),
        block(
            0x30,
            &[0x40],
            vec![write("rbx", constant(5)), branch(0x40, None)],
        ),
        block(
            0x40,
            &[0x40, 0x44],
            vec![
                write("rax", add(read("rax"), constant(2))),
                decrement("rbx"),
                compare(read("rbx"), constant(0)),
                branch(0x40, Some("ne")),
            ],
        ),
        block(0x44, &[0x60], vec![branch(0x60, None)]),
        block(
            0x60,
            &[0x80, 0x64],
            vec![
                masked("rsi", 7),
                masked("rdi", 7),
                compare(read("rsi"), constant(4)),
                branch(0x80, Some("b")),
            ],
        ),
        block(
            0x64,
            &[0x80, 0x66],
            vec![compare(read("rdi"), constant(4)), branch(0x80, Some("b"))],
        ),
        block(
            0x66,
            &[0xa0],
            vec![
                write("rax", add(read("rax"), constant(4))),
                branch(0xa0, None),
            ],
        ),
        block(
            0x80,
            &[0x90],
            vec![
                write("rax", add(read("rax"), constant(1))),
                branch(0x90, None),
            ],
        ),
        block(
            0x90,
            &[0xa0, 0x92],
            vec![compare(read("rsi"), constant(0)), branch(0xa0, Some("e"))],
        ),
        block(0x92, &[0x90], vec![decrement("rsi"), branch(0x90, None)]),
        block(0xa0, &[], long_return()),
    ]);
    ir.delphi = delphi.then_some(0);
    ir
}

/// Every label a `goto` names stands in the text exactly once.
fn assert_labels_stand_once(printed: &str) {
    let mut jumps = 0;
    for part in printed.split("goto ").skip(1) {
        let label = part.split(';').next().unwrap();
        let lines = printed
            .lines()
            .filter(|line| line.trim() == format!("{label}:"));
        assert_eq!(lines.count(), 1, "{label}: {printed}");
        jumps += 1;
    }
    assert!(jumps > 0, "{printed}");
}

/// In a Delphi function a condition stays joined when every jump to the
/// label comes from the shared region: that region prints once, and the
/// label with it.
#[test]
fn a_label_named_only_in_its_own_region_keeps_the_condition() {
    let ir = one_condition_repeats_a_label(true);
    let (_, printed) = checked_readable("one_condition_repeats_a_label", &ir);
    assert_eq!(printed.matches(" || ").count(), 2, "{printed}");
    assert_labels_stand_once(&printed);
}

/// In any other function such a label takes every joined condition apart.
#[test]
fn a_repeated_label_takes_every_condition_apart_outside_delphi() {
    let ir = one_condition_repeats_a_label(false);
    let (_, printed) = checked_readable("one_condition_repeats_a_label", &ir);
    assert!(!printed.contains(" || "), "{printed}");
    assert_labels_stand_once(&printed);
}

/// A copied block's label, marked past every block of the function, is no
/// label a `goto` names, however often it stands in the tree.
#[test]
fn the_labels_of_copied_blocks_are_not_repeated_labels() {
    use crate::decompile::emit::{Node, repeated_labels};
    let copy = 1 | crate::decompile::structure_merge::COPY_MARK;
    let nodes = [2, copy, 1, copy, 2, 1].map(Node::Label);
    let repeated = repeated_labels(&nodes, &[false, true, false]);
    assert_eq!(repeated.into_iter().collect::<Vec<_>>(), [1]);
}

/// ```c
/// if (rcx != 0) { b[0] = rdx; if (rdx < 4) goto body; }    // 0, 3
/// if (rsi != 0) { b[1] = rdi; if (rdi < 4) goto body; }    // 7, 10
/// if (r8 != 0) { b[2] = r9; if (r9 < 4) goto body; }       // 14, 17
/// goto out;
/// body: rbx = 3;                 // 21
/// do rax += 2; while (--rbx);    // 0x20
/// out: rax += rcx; 48 stores; return;    // 0x30
/// ```
/// A chain of links whose second test does something first, as a call
/// would, so that no two tests make one condition of the layout.
/// Without `stores` the second tests do nothing else.
fn chain_of_three_links(delphi: bool, stores: bool) -> FunctionIr {
    let first = |start: u64, root: &str, to| {
        block(
            start,
            &[to, start + 3],
            vec![
                masked(root, 7),
                compare(read(root), constant(0)),
                branch(to, Some("e")),
            ],
        )
    };
    let second = |start: u64, root: &str, slot: u64, to, flag| {
        block(
            start,
            &[to, start + 4],
            vec![
                masked(root, 7),
                if stores {
                    store(absolute(0xb000 + slot * 8), read(root))
                } else {
                    masked(root, 7)
                },
                compare(read(root), constant(4)),
                branch(to, Some(flag)),
            ],
        )
    };
    let mut ir = function(vec![
        first(0, "rcx", 7),
        second(3, "rdx", 0, 21, "b"),
        first(7, "rsi", 14),
        second(10, "rdi", 1, 21, "b"),
        first(14, "r8", 0x30),
        second(17, "r9", 2, 0x30, "ae"),
        block(
            21,
            &[0x20],
            vec![write("rbx", constant(3)), branch(0x20, None)],
        ),
        block(
            0x20,
            &[0x20, 0x24],
            vec![
                write("rax", add(read("rax"), constant(2))),
                decrement("rbx"),
                compare(read("rbx"), constant(0)),
                branch(0x20, Some("ne")),
            ],
        ),
        block(0x24, &[0x30], vec![branch(0x30, None)]),
        block(0x30, &[], long_return()),
    ]);
    ir.delphi = delphi.then_some(0);
    ir
}

#[test]
fn a_chain_of_links_prints_without_jumps_between_them() {
    let (_, other) = checked_structured("chain_of_three_links", &chain_of_three_links(false, true));
    let (_, printed) =
        checked_structured("chain_of_three_links", &chain_of_three_links(true, true));
    // The two jumps to the next link go; the others are as they were.
    let jumps = |text: &str| text.matches("goto ").count();
    assert_eq!(jumps(&printed) + 2, jumps(&other), "{printed}\n{other}");
}

/// Links that only test print as one condition over the one body they
/// share, and no label is left that nothing jumps to.
#[test]
fn a_chain_of_plain_links_is_one_condition() {
    let ir = chain_of_three_links(true, false);
    let (_, printed) = checked_structured("chain_of_three_links", &ir);
    assert_eq!(printed.matches(" = 3;").count(), 1, "{printed}");
    assert_eq!(printed.matches(" || ").count(), 3, "{printed}");
    assert_eq!(printed.matches(" && ").count(), 2, "{printed}");
    for line in printed.lines() {
        if let Some(label) = line.trim().strip_suffix(':') {
            assert!(printed.contains(&format!("goto {label};")), "{printed}");
        }
    }
}

/// Only a label that stands on two lines counts, wherever it is indented.
#[test]
fn a_label_on_two_lines_is_found() {
    use crate::decompile::emit_text::label_printed_twice;
    let twice = ["  L_10:", "goto L_10;", "    L_10:"];
    assert!(label_printed_twice(twice.into_iter()));
    let once = [
        "L_10:",
        "goto L_10;",
        "goto L_10;",
        "L_10_from_8:",
        "default:",
        "default:",
    ];
    assert!(!label_printed_twice(once.into_iter()));
}

/// Branches as the `and`s and `or`s of Delphi code leave them, made from
/// `seed`: a block tests a register and jumps ahead, or just jumps, and
/// about half of them add their own power of two to `rax` first. With `cycle`, one block near
/// the end counts `rbx` down and jumps back.
fn tangle(seed: u64, blocks: usize, cycle: bool) -> FunctionIr {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut random = |below: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 20) as usize % below
    };
    let last = blocks - 1;
    let back = (cycle && blocks > 4).then(|| (last - 1, 1 + random(last - 2)));
    // Three of four tests jump to one of two places, as shared bodies are.
    let shared = [last / 2 + 1, last];
    // The statements of each block: a test, a jump, or a count.
    let kinds: Vec<(usize, usize, bool)> = (0..last)
        .map(|at| {
            let near = shared[random(2)];
            let target = if random(4) > 0 && near > at {
                near
            } else {
                at + 1 + random(last - at)
            };
            (
                usize::from(at > 0 && random(5) == 0),
                target,
                random(2) == 0,
            )
        })
        .collect();
    let size = |at: usize| match back {
        _ if at == 0 => 6,
        Some((from, _)) if from == at => 4,
        _ if kinds[at].0 == 1 => 2,
        _ if kinds[at].2 => 3,
        _ => 2,
    };
    let mut starts = vec![0u64];
    for at in 0..last {
        starts.push(starts[at] + size(at));
    }
    let mut out = Vec::new();
    for at in 0..last {
        let (jumps, target, marked) = kinds[at];
        let mark = write("rax", add(read("rax"), constant(1 << at)));
        let mut effects = Vec::new();
        if at == 0 {
            effects.extend([
                masked("rcx", 7),
                masked("rdx", 7),
                write("rbx", constant(3)),
            ]);
        }
        let mut next = vec![starts[at + 1]];
        if let Some((from, to)) = back
            && from == at
        {
            effects.extend([
                mark,
                decrement("rbx"),
                compare(read("rbx"), constant(0)),
                branch(starts[to], Some("ne")),
            ]);
            next.insert(0, starts[to]);
        } else if jumps == 1 {
            effects.extend([mark, branch(starts[target], None)]);
            next = vec![starts[target]];
        } else {
            let register = ["rcx", "rdx"][random(2)];
            let test = ["b", "e", "ne", "ae"][random(4)];
            if at > 0 && marked {
                effects.push(mark);
            }
            effects.extend([
                compare(read(register), constant(1 + random(6) as u64)),
                branch(starts[target], Some(test)),
            ]);
            if at == 0 {
                effects.insert(3, mark_first());
            }
            if target != at + 1 {
                next.insert(0, starts[target]);
            }
        }
        out.push(block(starts[at], &next, effects));
    }
    out.push(block(starts[last], &[], long_return()));
    let mut ir = function(out);
    ir.delphi = Some(0);
    ir
}

fn mark_first() -> Effect {
    write("rax", constant(1))
}

/// Whatever the jumps are, the printed text runs what the code runs: the
/// passes that move code to the jumps that lead to it lose and add nothing.
#[test]
fn tangled_delphi_branches_print_what_they_run() {
    for seed in 1..=240 {
        let (blocks, cycle) = (5 + seed as usize % 9, seed % 3 == 0);
        let name = format!("tangle {seed}");
        let (_, printed) = checked_structured(&name, &tangle(seed, blocks, cycle));
        for line in printed.lines() {
            if let Some(label) = line.trim().strip_suffix(':')
                && label.starts_with("L_")
            {
                assert!(
                    printed.contains(&format!("goto {label};")),
                    "{name}: {label} is idle\n{printed}"
                );
            }
        }
    }
}

/// ```c
/// if (rcx != 0 && rdx == 3) goto L; // 0, 5
/// if (rdx != 5) goto out;           // 7
/// L: *0x9000 = 7;                   // 9
/// out:                              // 10
/// ```
/// Merged tests never leave an empty arm before an `else`: the condition
/// is negated instead.
#[test]
fn merged_tests_with_an_empty_arm_are_negated() {
    for (first, second, third) in [("e", "e", "ne"), ("ne", "e", "ne"), ("e", "ne", "e")] {
        let mut ir = function(vec![
            block(
                0,
                &[7, 5],
                vec![
                    masked("rcx", 1),
                    masked("rdx", 7),
                    write("rax", constant(1)),
                    compare(read("rcx"), constant(0)),
                    branch(7, Some(first)),
                ],
            ),
            block(
                5,
                &[9, 7],
                vec![compare(read("rdx"), constant(3)), branch(9, Some(second))],
            ),
            block(
                7,
                &[10, 9],
                vec![compare(read("rdx"), constant(5)), branch(10, Some(third))],
            ),
            block(9, &[10], vec![store(absolute(0x9000), constant(7))]),
            block(10, &[], long_return()),
        ]);
        ir.delphi = Some(0);
        let (_, printed) = checked_structured("empty_arm", &ir);
        assert!(!printed.contains("goto"), "{printed}");
        assert!(!printed.contains("{\n    } else"), "{printed}");
    }
}
