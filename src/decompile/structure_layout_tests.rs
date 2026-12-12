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
    use crate::decompile::profile::{before_source_structure, current, without_merged_exits};
    // Neither arm reaches the join inside this copy. The layout now
    // rejects it before recursion would hit the copy-path guard.
    let cycles = || crate::decompile::emit::COPY_CYCLES.with(std::cell::Cell::get);
    for profile in [
        without_merged_exits(before_source_structure()),
        without_merged_exits(current()),
        before_source_structure(),
        current(),
    ] {
        let before = cycles();
        let output = crate::decompile::emit::tests::run_profile(
            &ir,
            Some(side("macho", "aarch64")),
            profile,
        );
        assert_eq!(cycles(), before);
        assert!(output.fallback.is_none(), "{:?}", output.fallback);
        assert!(output.emitted.is_some());
        assert_eq!(check_traces("cyclic region", &ir, &output), 6);
        check_citations("cyclic region", &output);
    }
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
    let readable = crate::decompile::profile::with_readable(crate::decompile::profile::native());
    let output =
        crate::decompile::emit::tests::run_profile(ir, Some(side("pe", "x86_64")), readable);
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

/// As `checked`, under the x86-SIMD profile with readable structure enabled.
fn checked_x86_simd(name: &str, ir: &FunctionIr) -> (Output, String) {
    let profile = crate::decompile::profile::with_readable_declarations(
        crate::decompile::profile::with_readable_structure(
            crate::decompile::profile::with_readable(crate::decompile::profile::x86_simd()),
        ),
    );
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
/// rcx &= 7; rdx = (rdx & 7) + 1;
/// if (rcx == 0) {
///     rax = 1;
/// } else {
///     if (rdx < 3) { rax = 2; goto L_tail; }
///     if (rdx < 6) { rax = 3; goto L_tail; }
///     rax = rdx;
///     goto join;
///     L_tail:
///     do { rax += 1; rdx -= 1; } while (rdx != 0);
/// }
/// join: 48 stores; return;
/// ```
/// The multi-entry loop `L_tail` is strictly dominated by the `else` arm and
/// exits to the long branch join. With `clean_loops` it stays inside the
/// `else` arm before the join rather than spilling after `return;`, its header
/// label stands before `do {` rather than inside the body, and nothing follows
/// the `return`.
#[test]
fn arm_dominated_multi_entry_loop_stays_before_the_branch_join() {
    let ir = function(vec![
        block(
            0,
            &[0x10, 5],
            vec![
                masked("rcx", 7),
                masked("rdx", 7),
                write("rdx", add(read("rdx"), constant(1))),
                compare(read("rcx"), constant(0)),
                branch(0x10, Some("e")),
            ],
        ),
        block(
            0x10,
            &[0x64],
            vec![write("rax", constant(1)), branch(0x64, None)],
        ),
        block(
            5,
            &[0x24, 7],
            vec![compare(read("rdx"), constant(3)), branch(0x24, Some("b"))],
        ),
        block(
            0x24,
            &[0x60],
            vec![write("rax", constant(2)), branch(0x60, None)],
        ),
        block(
            7,
            &[0x34, 9],
            vec![compare(read("rdx"), constant(6)), branch(0x34, Some("b"))],
        ),
        block(
            0x34,
            &[0x60],
            vec![write("rax", constant(3)), branch(0x60, None)],
        ),
        block(
            9,
            &[0x64],
            vec![write("rax", read("rdx")), branch(0x64, None)],
        ),
        block(
            0x60,
            &[0x60, 0x64],
            vec![
                write("rax", add(read("rax"), constant(1))),
                decrement("rdx"),
                compare(read("rdx"), constant(0)),
                branch(0x60, Some("ne")),
            ],
        ),
        block(0x64, &[], long_return()),
    ]);
    let (_, printed) = checked_x86_simd("arm_dominated_multi_entry_loop", &ir);
    assert!(!printed.contains("__unknown_continuation"), "{printed}");
    let loop_pos = printed
        .find("while (true) {")
        .or_else(|| printed.find("do {"))
        .unwrap_or_else(|| panic!("loop in output:\n{printed}"));
    let join_pos = printed.find("0xa000 =").expect("join stores in output");
    assert!(
        loop_pos < join_pos,
        "loop spilled after branch join:\n{printed}"
    );
    let label_pos = printed.find("L_60:").expect("loop label in output");
    assert!(
        label_pos < loop_pos,
        "loop header label must stand before the loop:\n{printed}"
    );
    assert!(!printed.contains("do {\n    L_"), "{printed}");
    assert!(!printed.contains("do {\n        L_"), "{printed}");
    assert!(!printed.contains("while (true) {\n    L_"), "{printed}");
    assert!(!printed.contains("while (true) {\n        L_"), "{printed}");
    let ret_pos = printed.find("return ").expect("return in output");
    let after_ret = &printed[ret_pos..];
    assert!(
        !after_ret.contains("do {") && !after_ret.contains("while") && !after_ret.contains("L_"),
        "code emitted after return:\n{printed}"
    );
}

#[test]
fn clean_loops_preserves_ir_semantics_on_random_programs() {
    use crate::decompile::dom::tests::Rng;
    use crate::decompile::ssa_build::tests::Generator;

    let profile = crate::decompile::profile::with_readable_declarations(
        crate::decompile::profile::with_readable_structure(
            crate::decompile::profile::with_readable(crate::decompile::profile::x86_simd()),
        ),
    );
    let mut generator = Generator {
        rng: Rng(0x51a0_7e57),
    };
    let mut compared = 0;
    for round in 0..200 {
        let ir = generator.function();
        let format = if round % 2 == 0 { "pe" } else { "elf" };
        let output =
            crate::decompile::emit::tests::run_profile(&ir, Some(side(format, "x86_64")), profile);
        let name = format!("clean_loops random {round}");
        assert!(
            check_traces(&name, &ir, &output) >= 1 || output.emitted.is_none(),
            "{name}"
        );
        if let TextCheck::Passed { compared: n } = check(&ir, &output, 1..5) {
            compared += n;
        } else if let TextCheck::Failed(err) = check(&ir, &output, 1..5) {
            panic!("{name}: {err}\n{}", text(&output));
        }
        let printed = text(&output);
        for line_pair in printed.lines().collect::<Vec<_>>().windows(2) {
            let a = line_pair[0].trim();
            let b = line_pair[1].trim();
            assert!(
                !((a == "do {" || a == "while (true) {")
                    && b.starts_with("L_")
                    && b.ends_with(':')),
                "{name}: loop header label inside loop:\n{printed}"
            );
        }
    }
    assert!(compared >= 400, "only {compared} runs compared");
}

#[test]
fn copied_region_does_not_jump_to_an_unreached_outer_postdominator() {
    // Nested loops where a copied branch R inside the inner loop exits both
    // arms via `region_stops` (`continue` to inner header 0x20 and `break` to
    // inner exit 0x50). Another exit path from the inner loop (0x2c to 0x54,
    // too long to inline as a loop-exit stub) also meets 0x50 at the outer
    // latch M (0x60 to 0x10), making M the plain post-dominator of R even
    // though neither arm of R reaches M inside the copied region. `region_join`
    // must require M to be reached before `region_stops` instead of letting
    // `copy_region` jump out to M and recurse through the outer loop.
    let mut long_exit_stub = Vec::new();
    for slot in 0..10u64 {
        long_exit_stub.push(store(absolute(0x8800 + slot * 8), read("rdx")));
    }
    long_exit_stub.push(branch(0x60, None));
    let ir = function(vec![
        block(0, &[0x10], vec![branch(0x10, None)]),
        // Outer loop header (fallthrough 0x12 is inner loop header).
        block(
            0x10,
            &[0x90, 0x12],
            vec![compare(read("r8"), constant(0)), branch(0x90, Some("e"))],
        ),
        // Inner loop header (`while (rcx != 0)`, fallthrough 0x14).
        block(
            0x12,
            &[0x33, 0x14],
            vec![compare(read("rcx"), constant(0)), branch(0x33, Some("e"))],
        ),
        // Split inside inner loop so 0x30 (R) has two predecessors and is
        // copied via `copy_region`, while 0x2c can take a second exit 0x54.
        block(
            0x14,
            &[0x2c, 0x16],
            vec![compare(read("rdx"), constant(0)), branch(0x2c, Some("e"))],
        ),
        block(
            0x16,
            &[0x30],
            vec![store(absolute(0x7000), read("rdx")), branch(0x30, None)],
        ),
        block(
            0x2c,
            &[0x54, 0x2e],
            vec![compare(read("r10"), constant(0)), branch(0x54, Some("e"))],
        ),
        block(0x2e, &[0x30], vec![branch(0x30, None)]),
        // Shared region R: both arms leave via `region_stops` (0x12 or 0x33).
        block(
            0x30,
            &[0x12, 0x33],
            vec![
                decrement("rcx"),
                compare(read("r9"), constant(0)),
                branch(0x12, Some("e")),
            ],
        ),
        // Inner exit 1.
        block(
            0x33,
            &[0x60],
            vec![store(absolute(0x7008), constant(1)), branch(0x60, None)],
        ),
        // Inner exit 2 (long stub so `exits_meet` leaves `ctx.exit = 0x33`).
        block(0x54, &[0x60], long_exit_stub),
        // Outer loop latch M = ipdom(0x30), loops back to outer header 0x10.
        block(
            0x60,
            &[0x10],
            vec![
                store(absolute(0x7010), read("r8")),
                decrement("r8"),
                branch(0x10, None),
            ],
        ),
        block(0x90, &[], vec![write("rax", read("rcx")), ret()]),
    ]);
    let (_, printed) = checked("copied_region_unreached_outer_postdominator", &ir);
    assert!(!printed.contains("__unknown_continuation"), "{printed}");
}
