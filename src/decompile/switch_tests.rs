//! Switch statements from jump tables: recognition, layout, text and the
//! tree evaluator. Expected values are computed by hand from the fixture.

use crate::decompile::emit::tests::{check_citations, run, side, text};
use crate::decompile::emit_text::case_labels;
use crate::decompile::eval::{self, Exit, Machine, V};
use crate::decompile::pipeline::{GraphSideInfo, Output};
use crate::decompile::ssa_build::tests::{
    add, based, block, branch, compare, constant, function, read, slice, store, write,
};
use crate::ir::{
    BinaryOp, ControlTarget, Effect, EffectiveAddress, EffectiveAddressParts, FunctionIr, IrBlock,
    Location, Value,
};
use crate::jump_table::{IndexRemapEvidence, JumpTableEntry, JumpTableEvidence, SelectorProof};
use crate::ssa::Variable;

const TABLE: u64 = 0x5000;

fn and(left: Value, right: Value) -> Value {
    Value::Binary {
        op: BinaryOp::And,
        left: Box::new(left),
        right: Box::new(right),
        bits: 64,
    }
}

/// `jmp [TABLE + index * 8]`.
fn dispatch(index: &str) -> Effect {
    Effect::Branch {
        target: ControlTarget::Indirect {
            value: Value::Read {
                location: Box::new(Location::Memory {
                    address: EffectiveAddress::from(EffectiveAddressParts {
                        segment: None,
                        linear_bits: None,
                        base: None,
                        index: Some(slice(index, 0, 64)),
                        index_signed: false,
                        scale: 8,
                        displacement: TABLE as i64,
                        address_bits: 64,
                        absolute: None,
                    }),
                    bits: 64,
                }),
            },
        },
        condition: None,
    }
}

fn ret() -> Effect {
    Effect::Return { stack_pop_bytes: 0 }
}

/// Evidence for a table of 8-byte absolute destinations at `TABLE`.
pub(crate) fn evidence(targets: &[u64]) -> JumpTableEvidence {
    JumpTableEvidence {
        encoding: "absolute64".to_owned(),
        selector: "rcx".to_owned(),
        guard_address: 0,
        alternate_guard_address: None,
        extra_guard_addresses: Vec::new(),
        index_remap: None,
        selector_proof: None,
        reentry_guards: Vec::new(),
        default_address: Some(0x100),
        table_address: TABLE,
        table_file_offset: TABLE,
        target_base: None,
        entries: targets
            .iter()
            .enumerate()
            .map(|(index, &target)| JumpTableEntry {
                index: index as u32,
                entry_address: TABLE + 8 * index as u64,
                file_offset: TABLE + 8 * index as u64,
                bytes: target
                    .to_le_bytes()
                    .iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect(),
                target_address: target,
            })
            .collect(),
        assumptions: Vec::new(),
    }
}

pub(crate) fn pe_side(jump: u64, table: JumpTableEvidence) -> GraphSideInfo {
    GraphSideInfo {
        jump_tables: vec![(jump, table)],
        ..side("pe", "x86_64")
    }
}

/// ```text
/// 0x00: rcx &= 3; if (rcx > 3) goto 0x100      (never taken)
/// 0x03: jmp [0x5000 + rcx * 8]                 0 -> 0x10, 1 -> 0x20, 2 -> 0x10, 3 -> 0x30
/// 0x10: rax = 1; return
/// 0x20: [0x6000] = 2; goto 0x30
/// 0x30: rax = rcx + 7; return
/// 0x100: rax = 0; return
/// ```
pub(crate) fn table_dispatch() -> FunctionIr {
    function(vec![
        block(
            0,
            &[0x100, 3],
            vec![
                write("rcx", and(read("rcx"), constant(3))),
                compare(read("rcx"), constant(3)),
                branch(0x100, Some("a")),
            ],
        ),
        block(3, &[0x10, 0x20, 0x30], vec![dispatch("rcx")]),
        block(0x10, &[], vec![write("rax", constant(1)), ret()]),
        block(
            0x20,
            &[0x30],
            vec![
                store(
                    EffectiveAddress::from(EffectiveAddressParts {
                        absolute: Some(0x6000),
                        ..based("rcx", 0).into_parts()
                    }),
                    constant(2),
                ),
                branch(0x30, None),
            ],
        ),
        block(
            0x30,
            &[],
            vec![
                write(
                    "rax",
                    Value::Binary {
                        op: BinaryOp::Add,
                        left: Box::new(read("rcx")),
                        right: Box::new(constant(7)),
                        bits: 64,
                    },
                ),
                ret(),
            ],
        ),
        block(0x100, &[], vec![write("rax", constant(0)), ret()]),
    ])
}

pub(crate) fn table_side() -> GraphSideInfo {
    pe_side(3, evidence(&[0x10, 0x20, 0x10, 0x30]))
}

/// Run the tree on seeds 1 to 8 and compare each with the IR trace, both
/// with the table as image memory. Returns the trees' traces.
fn traces(ir: &FunctionIr, output: &Output) -> Vec<(u64, eval::TreeTrace)> {
    let emitted = output.emitted.as_ref().expect("the emitter ran");
    let function = output.ssa.hir().expect("native HIR");
    (1..=8)
        .map(|seed| {
            let expected = eval::run_ir_with_image(ir, seed, 64, &emitted.tree.image).unwrap();
            let actual =
                eval::run_tree(function, &emitted.tree, &emitted.calls, seed, 10_000).unwrap();
            eval::check_refines_tree(&expected, &actual)
                .unwrap_or_else(|error| panic!("seed {seed}: {error}\n{}", text(output)));
            (seed, actual)
        })
        .collect()
}

#[test]
fn a_guarded_jump_table_is_a_switch_whose_cases_list_the_table_entries() {
    let ir = table_dispatch();
    let output = run(&ir, Some(table_side()));
    let text = text(&output);
    check_citations("table_dispatch", &output);
    assert!(text.contains("switch ("), "{text}");
    // Entries 0 and 2 share a destination, 1 and 3 have their own; the
    // destinations are laid out in address order 0x10, 0x20, 0x30.
    let first = text.find("case 0: case 2:").expect("entries 0 and 2");
    let second = text.find("case 1:").expect("entry 1");
    let third = text.find("case 3:").expect("entry 3");
    assert!(first < second && second < third, "{text}");
    // 0x20 continues in 0x30, the next case: it falls into it.
    assert!(!text[second..third].contains("break"), "{text}");
    assert!(!text.contains("goto"), "{text}");
    assert!(!text.contains("__jump_indirect"), "{text}");
    // The guard proves the dispatch goes nowhere else: complete.
    assert_eq!(
        output.decompilation.status,
        crate::decompile::DecompilationStatus::Complete,
        "{text}\n{:?}",
        output.decompilation.unknowns
    );
}

#[test]
fn remapped_switch_reads_both_spans_and_keeps_repeated_case_labels() {
    let map = TABLE - 4;
    let mut ir = table_dispatch();
    ir.blocks[1] = block(
        3,
        &[0x10, 0x20, 0x30],
        vec![
            write(
                "r8",
                Value::Extend {
                    value: Box::new(Value::Read {
                        location: Box::new(Location::Memory {
                            address: based("rcx", map as i64),
                            bits: 8,
                        }),
                    }),
                    bits: 64,
                    signed: false,
                },
            ),
            dispatch("r8"),
        ],
    );
    let mut proof = evidence(&[0x10, 0x20, 0x10, 0x30]);
    proof.index_remap = Some(IndexRemapEvidence {
        address: map,
        file_offset: map,
        bytes: "00010002".into(),
    });
    for (entry, slot) in proof.entries.iter_mut().zip([0, 1, 0, 2]) {
        entry.entry_address = TABLE + slot * 8;
        entry.file_offset = entry.entry_address;
    }
    let output = run(&ir, Some(pe_side(4, proof.clone())));
    let source = text(&output);
    assert!(
        source.contains("switch (") && source.contains("case 0: case 2:"),
        "{source}"
    );
    assert!(!source.contains("__jump_indirect"), "{source}");
    let tree = &output.emitted.as_ref().unwrap().tree;
    for (address, byte) in (map..TABLE).zip([0, 1, 0, 2]) {
        assert!(tree.image.contains(&(address, byte)));
    }
    traces(&ir, &output);

    proof.entries[2].bytes = "2000000000000000".into();
    let conflicted = run(&ir, Some(pe_side(4, proof)));
    assert!(text(&conflicted).contains("__jump_indirect"));
}

#[test]
fn rounded_switch_checks_each_original_selector_before_rendering_cases() {
    let mut ir = table_dispatch();
    ir.blocks[1] = block(
        3,
        &[0x10, 0x20, 0x30],
        vec![
            write(
                "r8",
                Value::Binary {
                    op: BinaryOp::ShiftRight,
                    left: Box::new(and(add(read("rcx"), constant(1)), constant(!1))),
                    right: Box::new(constant(1)),
                    bits: 64,
                },
            ),
            dispatch("r8"),
        ],
    );
    let mut proof = evidence(&[0x10, 0x20, 0x30]);
    proof.selector_proof = Some(SelectorProof::RoundedUnsigned {
        compare_address: 1,
        source: "rcx".into(),
        input_upper_bound: 3,
        addend: 1,
        mask: !1,
        shift: 1,
        calculation_addresses: vec![3],
    });
    // CLI and MCP can transport the mask without losing low bits in a JSON number.
    let mut serialized = serde_json::to_value(&proof).unwrap();
    assert_eq!(serialized["selector_proof"]["mask"], "0xfffffffffffffffe");
    let roundtrip: JumpTableEvidence = serde_json::from_value(serialized.clone()).unwrap();
    assert_eq!(roundtrip.selector_proof, proof.selector_proof);
    serialized["selector_proof"]["mask"] = serde_json::Value::from(!1_u64);
    let roundtrip: JumpTableEvidence = serde_json::from_value(serialized).unwrap();
    assert_eq!(roundtrip.selector_proof, proof.selector_proof);
    let output = run(&ir, Some(pe_side(4, proof.clone())));
    let source = text(&output);
    assert!(
        source.contains("switch (") && source.contains("case 1: case 2:"),
        "{source}"
    );
    assert!(!source.contains("__jump_indirect"), "{source}");
    traces(&ir, &output);

    let Some(SelectorProof::RoundedUnsigned { addend, .. }) = &mut proof.selector_proof else {
        unreachable!()
    };
    *addend = 0;
    let mismatched = run(&ir, Some(pe_side(4, proof)));
    assert!(text(&mismatched).contains("__jump_indirect"));
}

#[test]
fn the_tree_of_a_switch_runs_each_case_as_computed_by_hand() {
    let ir = table_dispatch();
    let output = run(&ir, Some(table_side()));
    let rcx = Variable::Register { root: "rcx".into() };
    let rax = Variable::Register { root: "rax".into() };
    let mut seen = [false; 4];
    for (seed, trace) in traces(&ir, &output) {
        let Some(V::Int(Some(entry))) = Some(Machine::new(seed).variable(&rcx)) else {
            panic!("seed {seed}: rcx has an initial value");
        };
        let index = (entry & 3) as usize;
        seen[index] = true;
        // By hand: entries 0 and 2 return 1; entry 1 stores 2 at 0x6000 and
        // returns 1 + 7; entry 3 returns 3 + 7.
        let expected: u128 = match index {
            0 | 2 => 1,
            1 => 8,
            _ => 10,
        };
        assert!(
            matches!(trace.exit, Exit::Return { .. }),
            "{:?}",
            trace.exit
        );
        let returned = trace
            .observed
            .iter()
            .find(|(variable, _)| *variable == rax)
            .map(|(_, value)| value.clone());
        assert_eq!(returned, Some(V::Int(Some(expected))), "seed {seed}");
        let stores = trace
            .events
            .iter()
            .filter(|event| {
                matches!(
                    event,
                    eval::Event::Store {
                        address: 0x6000,
                        ..
                    }
                )
            })
            .count();
        assert_eq!(stores, usize::from(index == 1), "seed {seed}");
    }
    // The seeds reach more than one case.
    assert!(
        seen.iter().filter(|&&reached| reached).count() >= 2,
        "{seen:?}"
    );
}

#[test]
fn a_table_whose_bytes_disagree_with_its_destinations_stays_an_indirect_jump() {
    let ir = table_dispatch();
    let mut table = evidence(&[0x10, 0x20, 0x10, 0x30]);
    // Entry 3's bytes name 0x10, its recorded destination 0x30.
    table.entries[3].bytes = "1000000000000000".to_owned();
    let output = run(&ir, Some(pe_side(3, table)));
    let text = text(&output);
    assert!(!text.contains("switch ("), "{text}");
    assert!(text.contains("__jump_indirect"), "{text}");
}

#[test]
fn a_guard_that_admits_more_values_than_the_table_lists_is_no_switch() {
    let ir = table_dispatch();
    // Three entries, but the guard lets 0 ..= 3 through.
    let output = run(&ir, Some(pe_side(3, evidence(&[0x10, 0x20, 0x10]))));
    let text = text(&output);
    assert!(!text.contains("switch ("), "{text}");
}

/// The dispatch inside a loop: each case goes back to the loop header,
/// one leaves the loop.
///
/// ```text
/// 0x00: rax = 0
/// 0x10: rcx = [0x7000]; rcx &= 1; if (rcx > 1) goto 0x40
/// 0x13: jmp [0x5000 + rcx * 8]            0 -> 0x20, 1 -> 0x30
/// 0x20: rax += 1; [0x7000] = rax; goto 0x10
/// 0x30: return
/// 0x40: return
/// ```
pub(crate) fn looped_dispatch() -> FunctionIr {
    let mut blocks = vec![
        block(
            0,
            &[0x10],
            vec![write("rax", constant(0)), branch(0x10, None)],
        ),
        block(
            0x10,
            &[0x40, 0x14],
            vec![
                write(
                    "rcx",
                    crate::decompile::ssa_build::tests::load(EffectiveAddress::from(
                        EffectiveAddressParts {
                            absolute: Some(0x7000),
                            ..based("rcx", 0).into_parts()
                        },
                    )),
                ),
                write("rcx", and(read("rcx"), constant(1))),
                compare(read("rcx"), constant(1)),
                branch(0x40, Some("a")),
            ],
        ),
        block(0x14, &[0x20, 0x30], vec![dispatch("rcx")]),
        block(
            0x20,
            &[0x10],
            vec![
                write(
                    "rax",
                    Value::Binary {
                        op: BinaryOp::Add,
                        left: Box::new(read("rax")),
                        right: Box::new(constant(1)),
                        bits: 64,
                    },
                ),
                store(
                    EffectiveAddress::from(EffectiveAddressParts {
                        absolute: Some(0x7000),
                        ..based("rcx", 0).into_parts()
                    }),
                    read("rax"),
                ),
                branch(0x10, None),
            ],
        ),
        block(0x30, &[], vec![ret()]),
        block(0x40, &[], vec![ret()]),
    ];
    blocks.sort_by_key(|block: &IrBlock| block.start);
    function(blocks)
}

#[test]
fn a_switch_inside_a_loop_continues_the_loop_and_keeps_the_trace() {
    let ir = looped_dispatch();
    let output = run(&ir, Some(pe_side(0x14, evidence(&[0x20, 0x30]))));
    let text = text(&output);
    check_citations("looped_dispatch", &output);
    assert!(text.contains("switch ("), "{text}");
    assert!(
        text.contains("case 0:") && text.contains("case 1:"),
        "{text}"
    );
    assert!(!text.contains("__jump_indirect"), "{text}");
    traces(&ir, &output);
}

/// A guard that does send values elsewhere, and a table entry that goes
/// where the guard does.
///
/// ```text
/// 0x00: rcx &= 7; if (rcx > 2) goto 0x100      (taken for 3 ..= 7)
/// 0x03: jmp [0x5000 + rcx * 8]                 0 -> 0x10, 1 -> 0x100, 2 -> 0x20
/// 0x10: rax = 1; return
/// 0x20: rax = rcx + 5; return
/// 0x100: rax = 0; return
/// ```
pub(crate) fn defaulted_dispatch() -> FunctionIr {
    function(vec![
        block(
            0,
            &[0x100, 3],
            vec![
                write("rcx", and(read("rcx"), constant(7))),
                compare(read("rcx"), constant(2)),
                branch(0x100, Some("a")),
            ],
        ),
        block(3, &[0x10, 0x20, 0x100], vec![dispatch("rcx")]),
        block(0x10, &[], vec![write("rax", constant(1)), ret()]),
        block(
            0x20,
            &[],
            vec![
                write(
                    "rax",
                    Value::Binary {
                        op: BinaryOp::Add,
                        left: Box::new(read("rcx")),
                        right: Box::new(constant(5)),
                        bits: 64,
                    },
                ),
                ret(),
            ],
        ),
        block(0x100, &[], vec![write("rax", constant(0)), ret()]),
    ])
}

#[test]
fn the_default_of_a_folded_guard_takes_values_past_the_table_and_entries_that_go_there() {
    let ir = defaulted_dispatch();
    let output = run(&ir, Some(pe_side(3, evidence(&[0x10, 0x100, 0x20]))));
    let text = text(&output);
    check_citations("defaulted_dispatch", &output);
    assert!(text.contains("switch ("), "{text}");
    assert!(text.contains("default:"), "{text}");
    // Entry 1 goes where the guard sends 3 ..= 7: it is the default's, and
    // no case lists it.
    assert!(
        text.contains("case 0:") && text.contains("case 2:"),
        "{text}"
    );
    assert!(!text.contains("case 1:"), "{text}");
    assert!(!text.contains("__jump_indirect"), "{text}");
    let rcx = Variable::Register { root: "rcx".into() };
    let rax = Variable::Register { root: "rax".into() };
    let mut reached = [false; 8];
    let emitted = output.emitted.as_ref().expect("the emitter ran");
    let function = output.ssa.hir().expect("native HIR");
    for seed in 1..=64 {
        let Some(V::Int(Some(entry))) = Some(Machine::new(seed).variable(&rcx)) else {
            panic!("seed {seed}: rcx has an initial value");
        };
        let index = (entry & 7) as usize;
        reached[index] = true;
        let expected = eval::run_ir_with_image(&ir, seed, 64, &emitted.tree.image).unwrap();
        let actual = eval::run_tree(function, &emitted.tree, &emitted.calls, seed, 10_000).unwrap();
        eval::check_refines_tree(&expected, &actual)
            .unwrap_or_else(|error| panic!("seed {seed}: {error}\n{text}"));
        // By hand: 0 returns 1, 2 returns 2 + 5, 1 and 3 ..= 7 return 0.
        let value: u128 = match index {
            0 => 1,
            2 => 7,
            _ => 0,
        };
        let returned = actual
            .observed
            .iter()
            .find(|(variable, _)| *variable == rax)
            .map(|(_, value)| value.clone());
        assert_eq!(returned, Some(V::Int(Some(value))), "seed {seed}\n{text}");
    }
    // The seeds reach a case, the entry that goes to the default, and a
    // value past the table.
    assert!(reached[0] || reached[2], "{reached:?}");
    assert!(reached[1], "{reached:?}");
    assert!(reached[3..].iter().any(|&seen| seen), "{reached:?}");
}

/// The shape of a C `switch` without `default`: the guard skips to where the
/// cases meet. With `phi`, the cases set RAX, which the join reads, so the
/// guard's arm copies 0 into the join's variable; without, the cases store
/// and nothing is copied on the guard's arm.
///
/// ```text
/// 0x00: [rax = 0]; rcx &= 3; if (rcx > 1) goto 0x100
/// 0x0n: jmp [0x5000 + rcx * 8]          0 -> 0x10, 1 -> 0x20
/// 0x10: rax = 1  or  [0x7000] = 1; goto 0x100
/// 0x20: rax = 2  or  [0x7008] = 2; goto 0x100
/// 0x100: [0x6000] = rax; ... [0x6078] = rax; return
/// ```
pub(crate) fn joined_dispatch(phi: bool) -> (FunctionIr, u64) {
    let mut guard = Vec::new();
    if phi {
        guard.push(write("rax", constant(0)));
    }
    guard.extend([
        write("rcx", and(read("rcx"), constant(3))),
        compare(read("rcx"), constant(1)),
        branch(0x100, Some("a")),
    ]);
    let jump = guard.len() as u64;
    let case = |value: u64| {
        if phi {
            write("rax", constant(value))
        } else {
            store(
                EffectiveAddress::from(EffectiveAddressParts {
                    absolute: Some(0x7000 + 8 * (value - 1)),
                    ..based("rcx", 0).into_parts()
                }),
                constant(value),
            )
        }
    };
    let ir = function(vec![
        block(0, &[0x100, jump], guard),
        block(jump, &[0x10, 0x20], vec![dispatch("rcx")]),
        block(0x10, &[0x100], vec![case(1), branch(0x100, None)]),
        block(0x20, &[0x100], vec![case(2), branch(0x100, None)]),
        block(0x100, &[], join_tail()),
    ]);
    (ir, jump)
}

/// `[0x6000] = rax; [0x6008] = rax; ... [0x6078] = rax; return`: sixteen
/// stores, too long to be copied into each case.
fn join_tail() -> Vec<Effect> {
    let mut effects: Vec<Effect> = (0..16)
        .map(|index| {
            store(
                EffectiveAddress::from(EffectiveAddressParts {
                    absolute: Some(0x6000 + 8 * index),
                    ..based("rcx", 0).into_parts()
                }),
                read("rax"),
            )
        })
        .collect();
    effects.push(ret());
    effects
}

#[test]
fn a_guard_that_skips_to_the_join_prints_no_empty_default() {
    let rcx = Variable::Register { root: "rcx".into() };
    let rax = Variable::Register { root: "rax".into() };
    for phi in [true, false] {
        let (ir, jump) = joined_dispatch(phi);
        let output = run(&ir, Some(pe_side(jump, evidence(&[0x10, 0x20]))));
        let text = text(&output);
        check_citations("joined_dispatch", &output);
        assert!(text.contains("switch ("), "{text}");
        assert!(!text.contains("__jump_indirect"), "{text}");
        // C11 6.8.1: a label, `default:` included, labels a statement; one
        // right before `}` labels none, and the text does not compile.
        let lines: Vec<&str> = text.lines().map(str::trim).collect();
        for pair in lines.windows(2) {
            assert!(
                !((pair[0] == "default:" || pair[0].starts_with("case ")) && pair[1] == "}"),
                "{text}"
            );
        }
        let emitted = output.emitted.as_ref().expect("the emitter ran");
        let function = output.ssa.hir().expect("native HIR");
        for seed in 1..=16 {
            let machine = Machine::new(seed);
            let (Some(V::Int(Some(entry))), Some(V::Int(Some(initial)))) =
                (Some(machine.variable(&rcx)), Some(machine.variable(&rax)))
            else {
                panic!("seed {seed}: rcx and rax have initial values");
            };
            let expected = eval::run_ir_with_image(&ir, seed, 64, &emitted.tree.image).unwrap();
            let actual =
                eval::run_tree(function, &emitted.tree, &emitted.calls, seed, 10_000).unwrap();
            eval::check_refines_tree(&expected, &actual).unwrap_or_else(|error| {
                panic!(
                    "seed {seed}: {error}
{text}"
                )
            });
            let stored = |address: u64| {
                actual.events.iter().find_map(|event| match event {
                    eval::Event::Store {
                        address: at, value, ..
                    } if *at == address => Some(*value),
                    _ => None,
                })
            };
            // By hand. With the variable: rcx & 3 is 0 -> 1 at 0x6000, 1 ->
            // 2, 2 or 3 -> 0. Without: 0 -> 1 at 0x7000, 1 -> 2 at 0x7008,
            // and 0x6000 receives the entry RAX on every path.
            let index = entry & 3;
            if phi {
                let value = [1, 2, 0, 0][index as usize];
                assert_eq!(
                    stored(0x6000),
                    Some(Some(value)),
                    "seed {seed}
{text}"
                );
            } else {
                assert_eq!(
                    stored(0x6000),
                    Some(Some(initial)),
                    "seed {seed}
{text}"
                );
                assert_eq!(
                    stored(0x7000),
                    (index == 0).then_some(Some(1)),
                    "seed {seed}
{text}"
                );
                assert_eq!(
                    stored(0x7008),
                    (index == 1).then_some(Some(2)),
                    "seed {seed}
{text}"
                );
            }
        }
    }
}

#[test]
fn a_signed_guard_is_no_switch() {
    // `if ((int64_t)rcx > 2) goto 0x100` lets every negative value through
    // to the dispatch, which the three entries do not cover.
    let mut ir = defaulted_dispatch();
    let Effect::Branch { condition, .. } = &mut ir.blocks[0].instructions[2].effects[0] else {
        panic!("the guard's branch");
    };
    *condition = Some("g".to_owned());
    let output = run(&ir, Some(pe_side(3, evidence(&[0x10, 0x100, 0x20]))));
    let text = text(&output);
    assert!(!text.contains("switch ("), "{text}");
    assert!(text.contains("__jump_indirect"), "{text}");
}

#[test]
fn case_labels_merge_runs_of_three_or_more_values() {
    // By hand: 0, 1, 2 is a run of three; 5 stands alone; 7, 8 is a run of
    // two, printed one by one.
    assert_eq!(
        case_labels(&[8, 0, 2, 1, 5, 7]),
        "case 0 ... 2: case 5: case 7: case 8:"
    );
    assert_eq!(case_labels(&[3]), "case 3:");
    assert_eq!(case_labels(&[16, 17, 18, 19]), "case 0x10 ... 0x13:");
}

/// The unguarded dispatch of the tests below: three rows, no guard, and
/// the table's assumption.
fn unguarded_dispatch(
    assumption: &str,
    profile: &'static super::super::profile::SemanticProfile,
) -> Output {
    let dests: [u64; 3] = [0x10, 0x20, 0x20];
    let mut ev = evidence(&dests);
    ev.default_address = None;
    ev.assumptions.push(assumption.to_owned());
    let mut ir = defaulted_dispatch();
    // Replace block 0 with a direct unconditional jump into the dispatch block
    // (removing the guard comparison so there is no `default` branch).
    let dispatch_start = ir.blocks[1].start;
    ir.blocks[0] = block(
        0,
        &[dispatch_start],
        vec![Effect::Branch {
            target: crate::ir::ControlTarget::Direct {
                address: dispatch_start,
            },
            condition: None,
        }],
    );
    ir.blocks[1].successors.retain(|&s| s != 0x100);
    ir.blocks.retain(|b| b.start != 0x100);
    crate::decompile::emit::tests::run_profile(&ir, Some(pe_side(3, ev)), profile)
}

#[test]
fn only_historical_profiles_accept_an_assumed_extent_as_exhaustive() {
    use crate::decompile::DecompilationStatus;
    use crate::decompile::profile;
    let note = "no guard bounds the selector";
    let current = unguarded_dispatch(note, profile::current());
    assert_eq!(current.decompilation.status, DecompilationStatus::Partial);
    let output = unguarded_dispatch(note, profile::before_strict_tables());
    let text = text(&output);
    assert!(text.contains("switch ("), "expected switch in:\n{text}");
    assert_eq!(
        output.decompilation.status,
        DecompilationStatus::Complete,
        "expected Complete for exhaustive unguarded switch, got unknowns: {:?}",
        output.decompilation.unknowns
    );
}

/// A table whose rows no bound ends (sweep v151) may miss cases: its
/// dispatch never makes the function complete.
#[test]
fn an_unguarded_table_without_a_bound_on_its_rows_is_not_exhaustive() {
    use crate::decompile::DecompilationStatus;
    let output = unguarded_dispatch(
        &format!(
            "{}: they stop at the first destination inside an instruction",
            crate::jump_table::UNBOUNDED_ROWS
        ),
        crate::decompile::profile::current(),
    );
    assert_ne!(
        output.decompilation.status,
        DecompilationStatus::Complete,
        "{}",
        text(&output)
    );
}

/// A copy of a dispatch whose selector is a constant reads one fixed row of
/// its table: under the static-jump-targets layer (profile bit 61) that row
/// is its value, and the jump goes to its destination.
#[test]
fn a_dispatch_with_a_constant_selector_jumps_where_its_row_says() {
    use crate::decompile::emit::tests::run_profile;
    use crate::decompile::profile::{before_static_jump_targets, current};
    // 0x00: rcx = 2; 0x01: jmp [0x5000 + rcx * 8]; row 2 leads to 0x10.
    let ir = function(vec![
        block(0, &[1], vec![write("rcx", constant(2))]),
        block(1, &[0x10, 0x20, 0x30], vec![dispatch("rcx")]),
        block(0x10, &[], vec![write("rax", constant(1)), ret()]),
        block(0x20, &[], vec![write("rax", constant(2)), ret()]),
        block(0x30, &[], vec![write("rax", constant(3)), ret()]),
    ]);
    let mut table = evidence(&[0x10, 0x20, 0x10, 0x30]);
    table.default_address = None;
    let now = text(&run_profile(
        &ir,
        Some(pe_side(1, table.clone())),
        current(),
    ));
    assert!(!now.contains("__jump_indirect"), "{now}");
    assert!(now.contains("return 1;"), "{now}");
    assert!(!now.contains("return 2;"), "{now}");
    let before = text(&run_profile(
        &ir,
        Some(pe_side(1, table.clone())),
        before_static_jump_targets(),
    ));
    assert!(before.contains("__jump_indirect"), "{before}");
    // A row the table's recovery did not read is not folded.
    table.entries.truncate(2);
    let unread = text(&run_profile(&ir, Some(pe_side(1, table)), current()));
    assert!(unread.contains("__jump_indirect"), "{unread}");
}

/// The variable an unoptimized function keeps in its frame: the 64 bits at
/// `rsp - 0x18`.
fn frame_variable() -> Value {
    Value::Read {
        location: Box::new(Location::Memory {
            address: based("rsp", -0x18),
            bits: 64,
        }),
    }
}

/// `table_dispatch` as unoptimized code writes it: the guard compares the
/// variable read from memory and the dispatch reads it again.
///
/// ```text
/// 0x00: rdx = [rsp - 0x18]; if (rdx > 3) goto 0x100
/// 0x04: rax = [rsp - 0x18]; jmp [0x5000 + rax * 8]
/// ```
fn reloaded_dispatch() -> FunctionIr {
    let mut ir = table_dispatch();
    ir.blocks[0] = block(
        0,
        &[0x100, 3],
        vec![
            write("rdx", frame_variable()),
            compare(read("rdx"), constant(3)),
            branch(0x100, Some("a")),
        ],
    );
    ir.blocks[1] = block(
        3,
        &[0x10, 0x20, 0x30],
        vec![write("rax", frame_variable()), dispatch("rax")],
    );
    ir
}

/// The table of `table_side` behind the jump at 4, the second instruction
/// of the dispatch block.
fn reloaded_side() -> GraphSideInfo {
    pe_side(4, evidence(&[0x10, 0x20, 0x10, 0x30]))
}

#[test]
fn a_selector_read_again_from_the_compared_memory_is_a_switch_under_its_layer() {
    use crate::decompile::emit::tests::run_profile;
    use crate::decompile::profile;
    let ir = reloaded_dispatch();
    let layer = profile::with_unoptimized_switches(profile::native());
    assert!(layer.has_unoptimized_switches() && !profile::native().has_unoptimized_switches());
    // Without the layer the text stays as it was.
    let before = text(&run_profile(&ir, Some(reloaded_side()), profile::native()));
    assert!(before.contains("__jump_indirect"), "{before}");
    assert!(!before.contains("switch ("), "{before}");
    let output = run_profile(&ir, Some(reloaded_side()), layer);
    let source = text(&output);
    check_citations("reloaded_dispatch", &output);
    assert!(source.contains("switch ("), "{source}");
    assert!(source.contains("case 0: case 2:"), "{source}");
    assert!(!source.contains("__jump_indirect"), "{source}");
    // The tree runs each case as the IR does.
    traces(&ir, &output);

    // A store to the variable between the guard and the dispatch: the
    // second read may see another value, so there is no switch.
    let mut stored = reloaded_dispatch();
    stored.blocks[1] = block(
        3,
        &[0x10, 0x20, 0x30],
        vec![
            store(based("rsp", -0x18), read("rsi")),
            write("rax", frame_variable()),
            dispatch("rax"),
        ],
    );
    let source = text(&run_profile(
        &stored,
        Some(pe_side(5, evidence(&[0x10, 0x20, 0x10, 0x30]))),
        layer,
    ));
    assert!(!source.contains("switch ("), "{source}");
    assert!(source.contains("__jump_indirect"), "{source}");
    // A read of another variable is no selector either.
    let mut other = reloaded_dispatch();
    other.blocks[1] = block(
        3,
        &[0x10, 0x20, 0x30],
        vec![
            write(
                "rax",
                Value::Read {
                    location: Box::new(Location::Memory {
                        address: based("rsp", -0x20),
                        bits: 64,
                    }),
                },
            ),
            dispatch("rax"),
        ],
    );
    let source = text(&run_profile(&other, Some(reloaded_side()), layer));
    assert!(!source.contains("switch ("), "{source}");
}

/// Clang's unoptimized form: the guard's block stores the selector to a
/// frame slot, tests the register, and the dispatch reads the slot.
///
/// ```text
/// 0x00: [rsp - 0x18] = rcx; if (rcx > 3) goto 0x100
/// 0x03: rax = [rsp - 0x18]; jmp [0x5000 + rax * 8]
/// ```
#[test]
fn a_selector_read_from_the_slot_the_guard_stored_it_to_is_a_switch_under_its_layer() {
    use crate::decompile::emit::tests::run_profile;
    use crate::decompile::profile;
    let mut ir = table_dispatch();
    ir.blocks[0] = block(
        0,
        &[0x100, 3],
        vec![
            store(based("rsp", -0x18), read("rcx")),
            compare(read("rcx"), constant(3)),
            branch(0x100, Some("a")),
        ],
    );
    ir.blocks[1] = block(
        3,
        &[0x10, 0x20, 0x30],
        vec![write("rax", frame_variable()), dispatch("rax")],
    );
    let layer = profile::with_unoptimized_switches(profile::native());
    let before = text(&run_profile(&ir, Some(reloaded_side()), profile::native()));
    assert!(before.contains("__jump_indirect"), "{before}");
    let output = run_profile(&ir, Some(reloaded_side()), layer);
    let source = text(&output);
    assert!(source.contains("switch ("), "{source}");
    assert!(source.contains("case 0: case 2:"), "{source}");
    assert!(!source.contains("__jump_indirect"), "{source}");
    traces(&ir, &output);
    // Another register stored: the slot does not hold the selector.
    ir.blocks[0].instructions[0].effects[0] = store(based("rsp", -0x18), read("rdx"));
    let source = text(&run_profile(&ir, Some(reloaded_side()), layer));
    assert!(!source.contains("switch ("), "{source}");
}
