use super::*;
use crate::decompile::emit::Cond;

fn effect(value: u32) -> Node {
    Node::Stmt(Stmt::Effect {
        value,
        binds: Vec::new(),
    })
}

/// The copy of block 5's tail: seven effects and its exit, long enough
/// for each jump to save six lines.
fn tail_copy() -> Vec<Node> {
    let mut copy = vec![Node::Label(5)];
    copy.extend((1..=7).map(effect));
    copy.push(Node::Exit { block: 5 });
    copy
}

fn branch(block: u32, value: u32, then_: Vec<Node>) -> Node {
    Node::If {
        block,
        cond: Cond {
            value,
            negate: false,
        },
        then_,
        else_: Vec::new(),
    }
}

#[test]
fn repeated_tail_copies_become_jumps_to_the_least_nested_one() {
    let mut nodes = vec![
        Node::Label(0),
        branch(0, 10, tail_copy()),
        effect(20),
        branch(1, 11, tail_copy()),
        effect(21),
    ];
    nodes.extend(tail_copy());
    let mut used = vec![false; 8];
    let copied = vec![false; 8];
    let merged = merge_tails(&mut nodes, &mut used, &[false; 8], &copied);
    assert_eq!(merged, 2);
    assert!(used[5]);
    // The top-level copy is kept with its label; both arms jump to it.
    assert_eq!(
        nodes[1],
        branch(
            0,
            10,
            vec![Node::Goto {
                block: 0,
                target: 5
            }]
        )
    );
    assert_eq!(
        nodes[3],
        branch(
            1,
            11,
            vec![Node::Goto {
                block: 1,
                target: 5
            }]
        )
    );
    assert_eq!(&nodes[5..], &tail_copy()[..]);
}

#[test]
fn short_tails_and_copies_that_fall_through_stay() {
    let short = vec![Node::Label(5), effect(1), Node::Exit { block: 5 }];
    let mut nodes = vec![branch(0, 10, short.clone()), branch(1, 11, short.clone())];
    nodes.extend(short);
    let mut used = vec![false; 8];
    let before = nodes.clone();
    assert_eq!(
        merge_tails(&mut nodes, &mut used, &[false; 8], &[false; 8]),
        0
    );
    assert_eq!(nodes, before);
    // Without its exit the copy falls through: no jump may replace it.
    let open = vec![Node::Label(5), effect(1), effect(2), effect(3)];
    let mut nodes = vec![branch(0, 10, open.clone()), branch(1, 11, open)];
    assert_eq!(
        merge_tails(&mut nodes, &mut used, &[false; 8], &[false; 8]),
        0
    );
}

#[test]
fn arms_printed_as_one_condition_are_not_replaced() {
    // `if (a) T; if (b) T;` prints as `if (a || b) T;`.
    let mut nodes = vec![branch(0, 10, tail_copy()), branch(1, 11, tail_copy())];
    let mut used = vec![false; 8];
    assert_eq!(
        merge_tails(&mut nodes, &mut used, &[false; 8], &[false; 8]),
        0
    );
}

#[test]
fn jumps_to_the_following_label_become_else_arms() {
    // if (a) { X; goto L; } if (!b) goto L; Y; L: T
    let mut nodes = vec![
        branch(
            0,
            10,
            vec![
                effect(1),
                Node::Goto {
                    block: 0,
                    target: 5,
                },
            ],
        ),
        branch(
            1,
            11,
            vec![Node::Goto {
                block: 1,
                target: 5,
            }],
        ),
        effect(2),
        Node::Label(5),
        Node::Exit { block: 5 },
    ];
    let mut used = vec![false; 8];
    used[5] = true;
    assert_eq!(fold_forward_jumps(&mut nodes, &mut used, &[false; 8]), 2);
    // if (a) { X; } else { if (b) { Y; } } T, and L names nothing.
    let inner = Node::If {
        block: 1,
        cond: Cond {
            value: 11,
            negate: true,
        },
        then_: vec![effect(2)],
        else_: Vec::new(),
    };
    assert_eq!(
        nodes,
        vec![
            Node::If {
                block: 0,
                cond: Cond {
                    value: 10,
                    negate: false,
                },
                then_: vec![effect(1)],
                else_: vec![inner],
            },
            Node::Label(5),
            Node::Exit { block: 5 },
        ]
    );
    assert!(!used[5]);
    // A label an indirect jump may reach stays named.
    let mut nodes = vec![
        branch(
            1,
            11,
            vec![Node::Goto {
                block: 1,
                target: 5,
            }],
        ),
        effect(2),
        Node::Label(5),
        Node::Exit { block: 5 },
    ];
    used[5] = true;
    let mut kept = [false; 8];
    kept[5] = true;
    assert_eq!(fold_forward_jumps(&mut nodes, &mut used, &kept), 1);
    assert!(used[5]);
}

#[test]
fn a_jump_out_of_a_nested_arm_takes_the_rest_as_else() {
    // if (a) { X; if (c) goto L; Y; return; } R; L: T
    let mut nodes = vec![
        branch(
            0,
            10,
            vec![
                effect(1),
                branch(
                    1,
                    11,
                    vec![Node::Goto {
                        block: 1,
                        target: 5,
                    }],
                ),
                effect(2),
                Node::Exit { block: 2 },
            ],
        ),
        effect(3),
        Node::Label(5),
        Node::Exit { block: 5 },
    ];
    let mut used = vec![false; 8];
    used[5] = true;
    assert_eq!(fold_forward_jumps(&mut nodes, &mut used, &[false; 8]), 1);
    // if (a) { X; if (!c) { Y; return; } } else { R; } T
    let expected = Node::If {
        block: 0,
        cond: Cond {
            value: 10,
            negate: false,
        },
        then_: vec![
            effect(1),
            Node::If {
                block: 1,
                cond: Cond {
                    value: 11,
                    negate: true,
                },
                then_: vec![effect(2), Node::Exit { block: 2 }],
                else_: Vec::new(),
            },
        ],
        else_: vec![effect(3)],
    };
    assert_eq!(
        nodes,
        vec![expected, Node::Label(5), Node::Exit { block: 5 }]
    );
    assert!(!used[5]);
}

#[test]
fn a_tail_one_jump_reaches_moves_to_the_jump() {
    // if (a) { if (b) goto L; } return; L: Y; return;
    let mut nodes = vec![
        branch(
            0,
            10,
            vec![branch(
                1,
                11,
                vec![Node::Goto {
                    block: 1,
                    target: 5,
                }],
            )],
        ),
        Node::Exit { block: 0 },
        Node::Label(5),
        effect(2),
        Node::Exit { block: 5 },
    ];
    let mut used = vec![false; 8];
    used[5] = true;
    assert_eq!(fold_forward_jumps(&mut nodes, &mut used, &[false; 8]), 1);
    assert_eq!(
        nodes,
        vec![
            branch(
                0,
                10,
                vec![branch(
                    1,
                    11,
                    vec![Node::Label(5), effect(2), Node::Exit { block: 5 }]
                )]
            ),
            Node::Exit { block: 0 },
        ]
    );
    assert!(!used[5]);
}

fn if_else(block: u32, value: u32, negate: bool, then_: Vec<Node>, else_: Vec<Node>) -> Node {
    Node::If {
        block,
        cond: Cond { value, negate },
        then_,
        else_,
    }
}

/// The copy of block 6's tail: a test, a call and the exit.
fn short_tail() -> Vec<Node> {
    vec![
        Node::Label(6 | COPY_MARK),
        branch(6, 30, vec![effect(31)]),
        effect(32),
        Node::Exit { block: 7 },
    ]
}

#[test]
fn a_diamond_whose_arms_end_alike_rejoins_without_a_jump() {
    // if (c) { X; T } else { Z; T } is if (c) { X } else { Z } T.
    let mut then_ = vec![effect(1)];
    then_.extend(short_tail());
    let mut else_ = vec![effect(2)];
    else_.extend(short_tail());
    let mut nodes = vec![if_else(0, 10, false, then_, else_)];
    assert_eq!(hoist_tails(&mut nodes, &[false; 8]), 1);
    let mut expected = vec![if_else(0, 10, false, vec![effect(1)], vec![effect(2)])];
    expected.extend(short_tail());
    assert_eq!(nodes, expected);
}

#[test]
fn guards_whose_arms_end_with_the_rest_become_an_else_if_chain() {
    // if (a) { A; T } if (!b) { T } B; T  (sub_1801209a0) is
    // if (a) { A } else if (b) { B } T.
    let mut first = vec![effect(1)];
    first.extend(short_tail());
    let mut nodes = vec![
        effect(0),
        branch(0, 10, first),
        if_else(1, 11, true, short_tail(), Vec::new()),
        effect(2),
    ];
    nodes.extend(short_tail());
    assert_eq!(hoist_tails(&mut nodes, &[false; 8]), 2);
    let mut expected = vec![
        effect(0),
        if_else(
            0,
            10,
            false,
            vec![effect(1)],
            vec![if_else(1, 11, false, vec![effect(2)], Vec::new())],
        ),
    ];
    expected.extend(short_tail());
    assert_eq!(nodes, expected);
}

#[test]
fn tails_stay_where_moving_them_would_change_what_runs() {
    // The rest falls through: after the `if` it would also run after X.
    let open = vec![effect(5), effect(6)];
    let mut arm = vec![effect(1)];
    arm.extend(open.clone());
    let mut nodes = vec![branch(0, 10, arm), effect(2)];
    nodes.extend(open);
    let before = nodes.clone();
    assert_eq!(hoist_tails(&mut nodes, &[false; 8]), 0);
    assert_eq!(nodes, before);
    // The copy that would go holds a label a jump names.
    let mut named = vec![effect(1), Node::Label(6)];
    named.extend(short_tail()[1..].iter().cloned());
    let mut nodes = vec![branch(0, 10, named), effect(2)];
    nodes.extend(short_tail());
    let mut used = [false; 8];
    used[6] = true;
    let before = nodes.clone();
    assert_eq!(hoist_tails(&mut nodes, &used), 0);
    assert_eq!(nodes, before);
    // A lone exit reads as well as the guard clause it is.
    let mut nodes = vec![
        branch(0, 10, vec![effect(1), Node::Exit { block: 7 }]),
        effect(2),
        Node::Exit { block: 7 },
    ];
    let before = nodes.clone();
    assert_eq!(hoist_tails(&mut nodes, &[false; 8]), 0);
    assert_eq!(nodes, before);
    // Different code at the end of each arm.
    let mut nodes = vec![if_else(
        0,
        10,
        false,
        vec![effect(1), Node::Exit { block: 7 }],
        vec![effect(2), Node::Exit { block: 8 }],
    )];
    let before = nodes.clone();
    assert_eq!(hoist_tails(&mut nodes, &[false; 8]), 0);
    assert_eq!(nodes, before);
}

/// One step of a tree laid out as straight code.
enum Step {
    Effect(u32),
    Label(u32),
    Goto(u32),
    /// Skip to the mark unless the condition holds.
    Unless(u32, bool, usize),
    Skip(usize),
    Mark(usize),
    /// Back to the mark at the top of a loop.
    Back(usize),
    Exit(u32),
}

fn flatten(nodes: &[Node], steps: &mut Vec<Step>, marks: &mut usize) {
    for node in nodes {
        match node {
            Node::Stmt(Stmt::Effect { value, .. }) => steps.push(Step::Effect(*value)),
            Node::Label(block) => steps.push(Step::Label(*block)),
            Node::Goto { target, .. } => steps.push(Step::Goto(*target)),
            Node::Exit { block } => steps.push(Step::Exit(*block)),
            Node::If {
                cond, then_, else_, ..
            } => {
                let (other, end) = (*marks, *marks + 1);
                *marks += 2;
                steps.push(Step::Unless(cond.value, cond.negate, other));
                flatten(then_, steps, marks);
                steps.push(Step::Skip(end));
                steps.push(Step::Mark(other));
                flatten(else_, steps, marks);
                steps.push(Step::Mark(end));
            }
            Node::Loop { body, .. } => {
                let top = *marks;
                *marks += 1;
                steps.push(Step::Mark(top));
                flatten(body, steps, marks);
                steps.push(Step::Back(top));
            }
            other => panic!("{other:?}"),
        }
    }
}

/// The effects and the exit the tree runs when condition 10 is `outer` and
/// condition 11 is `inner`.
fn trace(nodes: &[Node], outer: bool, inner: bool) -> Vec<u32> {
    let mut steps = Vec::new();
    flatten(nodes, &mut steps, &mut 0);
    let label = |block: u32| {
        let mut found = steps
            .iter()
            .enumerate()
            .filter(|(_, step)| matches!(step, Step::Label(at) if *at == block));
        let (at, _) = found.next().unwrap();
        assert!(found.next().is_none(), "label {block} stands twice");
        at
    };
    let mark = |id: usize| {
        let mark = |step: &Step| matches!(step, Step::Mark(at) if *at == id);
        steps.iter().position(mark).unwrap()
    };
    let (mut at, mut ran) = (0, Vec::new());
    while let Some(step) = steps.get(at) {
        at += 1;
        match step {
            Step::Effect(value) => ran.push(*value),
            Step::Label(_) | Step::Mark(_) => {}
            Step::Goto(block) => at = label(*block),
            Step::Skip(id) => at = mark(*id),
            Step::Back(id) => at = mark(*id),
            Step::Unless(value, negate, id) => {
                let holds = if *value == 10 { outer } else { inner };
                if holds == *negate {
                    at = mark(*id);
                }
            }
            Step::Exit(block) => {
                ran.push(100 + block);
                break;
            }
        }
    }
    ran
}

/// `if (a) { L: 1 } else { 2; if (b) { body } else { goto L; } } 3; exit`,
/// with the arms of either `if` exchanged on request.
fn sibling(swap_outer: bool, swap_inner: bool, body: Vec<Node>) -> Vec<Node> {
    let pair = |block, value, swap: bool, yes: Vec<Node>, no: Vec<Node>| {
        let (then_, else_) = if swap { (no, yes) } else { (yes, no) };
        Node::If {
            block,
            cond: Cond {
                value,
                negate: swap,
            },
            then_,
            else_,
        }
    };
    // Label 6 is named by no jump and prints nothing.
    let jump = Node::Goto {
        block: 1,
        target: 5,
    };
    let inner = pair(1, 11, swap_inner, body, vec![Node::Label(6), jump]);
    let rest = vec![Node::Label(5), effect(1)];
    vec![
        pair(0, 10, swap_outer, rest, vec![effect(2), inner]),
        effect(3),
        Node::Exit { block: 7 },
    ]
}

#[test]
fn a_jump_into_the_sibling_arm_falls_through_to_it() {
    for (swap_outer, swap_inner) in [(false, false), (false, true), (true, false), (true, true)] {
        let body = vec![effect(4), Node::Exit { block: 4 }];
        let before = sibling(swap_outer, swap_inner, body);
        let mut nodes = before.clone();
        let mut used = vec![false; 8];
        used[5] = true;
        assert_eq!(fold_delphi_chains(&mut nodes, &mut used, &[false; 8]), 1);
        assert!(!used[5]);
        assert!(!format!("{nodes:?}").contains("Goto"), "{nodes:?}");
        for (outer, inner) in [(false, false), (false, true), (true, false), (true, true)] {
            assert_eq!(
                trace(&nodes, outer, inner),
                trace(&before, outer, inner),
                "{swap_outer} {swap_inner} {outer} {inner}: {nodes:?}"
            );
        }
    }
}

/// A body that runs on goes past the `if`; with the other arm moved there
/// it would run that arm too.
#[test]
fn a_jump_beside_a_body_that_runs_on_stays() {
    for (swap_outer, swap_inner) in [(false, false), (false, true), (true, false), (true, true)] {
        let before = sibling(swap_outer, swap_inner, vec![effect(4)]);
        let mut nodes = before.clone();
        let mut used = vec![false; 8];
        used[5] = true;
        assert_eq!(fold_delphi_chains(&mut nodes, &mut used, &[false; 8]), 0);
        assert_eq!(nodes, before);
        assert!(used[5]);
    }
}

/// `goto 7; while (true) { 7: 1; exit }`: the label at the loop's top
/// moves in front of the loop, and the `goto` before it goes.
#[test]
fn a_label_at_a_loop_top_moves_in_front_of_the_loop() {
    let before = vec![
        Node::Goto {
            block: 0,
            target: 7,
        },
        Node::Loop {
            header: 1,
            body: vec![Node::Label(7), effect(1), Node::Exit { block: 2 }],
        },
    ];
    let mut nodes = before.clone();
    let mut used = vec![false; 8];
    used[7] = true;
    assert_eq!(lift_loop_labels(&mut nodes, &used, &[false; 8]), 1);
    assert_eq!(
        nodes,
        vec![
            Node::Goto {
                block: 0,
                target: 7
            },
            Node::Label(7),
            Node::Loop {
                header: 1,
                body: vec![effect(1), Node::Exit { block: 2 }],
            },
        ]
    );
    assert_eq!(fold_delphi_chains(&mut nodes, &mut used, &[false; 8]), 1);
    assert!(!format!("{nodes:?}").contains("Goto"), "{nodes:?}");
    assert_eq!(trace(&nodes, false, false), trace(&before, false, false));
    assert_eq!(trace(&nodes, true, true), trace(&before, true, true));
}

/// A `do` loop lifts its top label the same way.
#[test]
fn a_label_at_a_do_loop_top_moves_in_front_of_the_loop() {
    let mut nodes = vec![
        Node::Goto {
            block: 0,
            target: 7,
        },
        Node::DoWhile {
            latch: 1,
            body: vec![Node::Label(7), effect(1)],
            cond: Cond {
                value: 10,
                negate: false,
            },
        },
    ];
    let mut used = vec![false; 8];
    used[7] = true;
    assert_eq!(lift_loop_labels(&mut nodes, &used, &[false; 8]), 1);
    assert!(matches!(nodes[1], Node::Label(7)), "{nodes:?}");
    assert!(
        matches!(&nodes[2], Node::DoWhile { body, .. } if *body == [effect(1)]),
        "{nodes:?}"
    );
}

/// A jump from inside the body to the label still runs the body from
/// its top: the label is only moved in front of the loop.
#[test]
fn a_goto_from_inside_the_body_still_reaches_the_lifted_label() {
    let before = vec![Node::Loop {
        header: 1,
        body: vec![
            Node::Label(7),
            effect(1),
            Node::If {
                block: 2,
                cond: Cond {
                    value: 11,
                    negate: false,
                },
                then_: vec![Node::Goto {
                    block: 3,
                    target: 7,
                }],
                else_: vec![effect(2), Node::Exit { block: 4 }],
            },
        ],
    }];
    let mut nodes = before.clone();
    let mut used = vec![false; 8];
    used[7] = true;
    assert_eq!(lift_loop_labels(&mut nodes, &used, &[false; 8]), 1);
    assert!(matches!(nodes[0], Node::Label(7)), "{nodes:?}");
    assert!(format!("{nodes:?}").contains("Goto { block: 3, target: 7 }"));
    // Only the path that never jumps back is run: the loop would not end
    // on the other one.
    for outer in [false, true] {
        assert_eq!(trace(&nodes, outer, false), trace(&before, outer, false));
    }
}

/// A `while` runs its test first, so its label stays in the body.
#[test]
fn a_while_loop_keeps_its_label() {
    let before = vec![
        Node::Goto {
            block: 0,
            target: 7,
        },
        Node::While {
            header: 1,
            prelude: Vec::new(),
            cond: Cond {
                value: 10,
                negate: false,
            },
            body: vec![Node::Label(7), effect(1)],
        },
    ];
    let mut nodes = before.clone();
    let mut used = vec![false; 8];
    used[7] = true;
    assert_eq!(lift_loop_labels(&mut nodes, &used, &[false; 8]), 0);
    assert_eq!(nodes, before);
}

/// A label that stands in the tree twice, or that an indirect jump may
/// reach (`kept`), or that is past the end of `label_used`, stays put.
#[test]
fn a_repeated_kept_or_copied_label_keeps_its_place() {
    let looped = || Node::Loop {
        header: 1,
        body: vec![Node::Label(7), effect(1), Node::Exit { block: 2 }],
    };
    let repeated = vec![
        Node::Goto {
            block: 0,
            target: 7,
        },
        looped(),
        Node::Label(7),
        effect(3),
    ];
    let mut used = vec![false; 8];
    used[7] = true;
    let mut nodes = repeated.clone();
    assert_eq!(lift_loop_labels(&mut nodes, &used, &[false; 8]), 0);
    assert_eq!(nodes, repeated);

    let plain = vec![
        Node::Goto {
            block: 0,
            target: 7,
        },
        looped(),
    ];
    let mut kept = vec![false; 8];
    kept[7] = true;
    let mut nodes = plain.clone();
    assert_eq!(lift_loop_labels(&mut nodes, &used, &kept), 0);
    assert_eq!(nodes, plain);

    // Block 9 is past the end of `label_used`: a copy's label.
    let copied = vec![Node::Loop {
        header: 1,
        body: vec![Node::Label(9), effect(1)],
    }];
    let mut nodes = copied.clone();
    assert_eq!(lift_loop_labels(&mut nodes, &used, &[false; 8]), 0);
    assert_eq!(nodes, copied);
}

/// A `goto` right before its own label goes in Delphi (the label stays).
#[test]
fn a_goto_right_before_its_label_is_dropped() {
    let mut nodes = vec![
        Node::Goto {
            block: 0,
            target: 7,
        },
        Node::Label(7),
        effect(1),
    ];
    let mut used = vec![false; 8];
    used[7] = true;
    assert_eq!(fold_delphi_chains(&mut nodes, &mut used, &[true; 8]), 1);
    assert_eq!(nodes, vec![Node::Label(7), effect(1)]);
    // Alone in its list, it would leave an empty arm: it stays.
    let mut alone = vec![
        Node::Goto {
            block: 0,
            target: 7,
        },
        Node::Label(7),
    ];
    assert_eq!(fold_delphi_chains(&mut alone, &mut used, &[true; 8]), 0);
    assert_eq!(alone.len(), 2);
}

/// `if (a) { 1; if (b) goto L; 2; } else { goto L; } BEFORE; L: 3; AFTER`.
fn shared_arm(swap: bool, before: Vec<Node>, after: Vec<Node>) -> Vec<Node> {
    let jump = |block| Node::Goto { block, target: 5 };
    let first = vec![
        effect(1),
        if_else(1, 11, false, vec![jump(1)], Vec::new()),
        effect(2),
    ];
    let other = vec![Node::Label(6), jump(0)];
    let (then_, else_) = if swap { (other, first) } else { (first, other) };
    let mut nodes = vec![if_else(0, 10, swap, then_, else_)];
    nodes.extend(before);
    nodes.extend([Node::Label(5), effect(3)]);
    nodes.extend(after);
    nodes
}

/// Code only this run of `if`s jumps to moves into the arm that is one
/// jump to it.
#[test]
fn shared_code_moves_into_the_arm_that_only_jumps_to_it() {
    for swap in [false, true] {
        let exit = |block| vec![Node::Exit { block }];
        let before = shared_arm(swap, exit(3), exit(7));
        let mut nodes = before.clone();
        let mut used = vec![false; 8];
        used[5] = true;
        assert_eq!(settle_shared_arms(&mut nodes, &mut used, &[false; 8]), 1);
        assert_eq!(jumps_in(&nodes, 5), 1);
        assert!(used[5], "one jump still names it");
        for (outer, inner) in [(false, false), (false, true), (true, false), (true, true)] {
            assert_eq!(trace(&nodes, outer, inner), trace(&before, outer, inner));
        }
    }
}

/// Code that something falls into, that falls out, that an indirect jump
/// reaches, or that a jump elsewhere names, stays where it is.
#[test]
fn shared_code_that_other_ways_reach_or_leave_stays() {
    let exit = |block| vec![Node::Exit { block }];
    let elsewhere = vec![
        branch(2, 12, vec![Node::Exit { block: 3 }]),
        effect(4),
        Node::Goto {
            block: 2,
            target: 5,
        },
    ];
    let mut kept = [false; 8];
    kept[5] = true;
    for (nodes, kept) in [
        (shared_arm(false, vec![effect(4)], exit(7)), [false; 8]),
        (shared_arm(false, exit(3), Vec::new()), [false; 8]),
        (shared_arm(false, exit(3), exit(7)), kept),
        (shared_arm(false, elsewhere, exit(7)), [false; 8]),
    ] {
        let mut after = nodes.clone();
        let mut used = vec![false; 8];
        used[5] = true;
        assert_eq!(settle_shared_arms(&mut after, &mut used, &kept), 0);
        assert_eq!(after, nodes);
    }
}

/// Folds `before` and checks that every way through it runs the same.
fn folds_alike(before: &[Node], jumped: &[usize]) {
    let mut nodes = before.to_vec();
    let mut used = vec![false; 8];
    for &label in jumped {
        used[label] = true;
    }
    fold_delphi_chains(&mut nodes, &mut used, &[false; 8]);
    for (outer, inner) in [(false, false), (false, true), (true, false), (true, true)] {
        assert_eq!(
            trace(&nodes, outer, inner),
            trace(before, outer, inner),
            "{outer} {inner}: {nodes:?}"
        );
    }
}

/// `if (b) goto M; if (a) { L: 1 } else { 2; goto L; M: } 3`: the jump to
/// `M` leaves the arm and must not run on into `L`.
#[test]
fn a_named_label_after_the_last_jump_stays_out_of_the_shared_code() {
    let jump = |block, target| Node::Goto { block, target };
    folds_alike(
        &[
            branch(2, 11, vec![jump(2, 6)]),
            if_else(
                0,
                10,
                false,
                vec![Node::Label(5), effect(1)],
                vec![effect(2), jump(0, 5), Node::Label(6)],
            ),
            effect(3),
            Node::Exit { block: 7 },
        ],
        &[5, 6],
    );
}

/// `... else { 2; if (b) { M: goto L } else { 4; return } }`: without its
/// jump the inner arm prints nothing, and `M` still is that arm's.
#[test]
fn a_named_label_before_a_dropped_jump_keeps_its_arm() {
    let jump = |block, target| Node::Goto { block, target };
    let inner = if_else(
        1,
        11,
        false,
        vec![Node::Label(6), jump(1, 5)],
        vec![effect(4), Node::Exit { block: 3 }],
    );
    folds_alike(
        &[
            branch(2, 11, vec![jump(2, 6)]),
            if_else(
                0,
                10,
                false,
                vec![Node::Label(5), effect(1)],
                vec![effect(2), inner],
            ),
            effect(3),
            Node::Exit { block: 7 },
        ],
        &[5, 6],
    );
}
