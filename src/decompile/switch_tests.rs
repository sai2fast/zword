//! Switch statements from jump tables: recognition, layout, text and the
//! tree evaluator. Expected values are computed by hand from the fixture.

use crate::decompile::emit::tests::{check_citations, run, side, text};
use crate::decompile::emit_text::case_labels;
use crate::decompile::eval::{self, Exit, Machine, V};
use crate::decompile::pipeline::{GraphSideInfo, Output};
use crate::decompile::ssa_build::tests::{
    absolute, add, based, block, branch, compare, constant, function, read, read_bits, slice,
    store, write,
};
use crate::ir::{
    BinaryOp, ControlTarget, Effect, EffectiveAddress, EffectiveAddressParts, FlagRule, FunctionIr,
    IrBlock, Location, Value,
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

/// A guard and a jump that hand values to the join both can go to.
///
/// ```text
/// 0x00: rcx &= 7; [guard]; if (rcx > 2) goto 0x100      (taken for 3 ..= 7)
/// 0x0n: [jump]; jmp [0x5000 + rcx * 8]                  by the rows
/// 0x10: rax = 1; rbx = 2; goto 0x100
/// 0x20: [0x6010] = 2; return
/// 0x100: rdi = rdx; [0x6000] = rax; [0x6008] = rbx; return
/// ```
fn two_ways_to_the_default(guard: &[Effect], jump: &[Effect]) -> (FunctionIr, u64) {
    let mut first = vec![write("rcx", and(read("rcx"), constant(7)))];
    first.extend_from_slice(guard);
    first.extend([compare(read("rcx"), constant(2)), branch(0x100, Some("a"))]);
    let start = first.len() as u64;
    let mut second = jump.to_vec();
    second.push(dispatch("rcx"));
    let end = start + jump.len() as u64;
    let ir = function(vec![
        block(0, &[0x100, start], first),
        block(start, &[0x10, 0x20, 0x100], second),
        block(
            0x10,
            &[0x100],
            vec![
                write("rax", constant(1)),
                write("rbx", constant(2)),
                branch(0x100, None),
            ],
        ),
        block(0x20, &[], vec![store(absolute(0x6010), constant(2)), ret()]),
        block(
            0x100,
            &[],
            vec![
                write("rdi", read("rdx")),
                store(absolute(0x6000), read("rax")),
                store(absolute(0x6008), read("rbx")),
                ret(),
            ],
        ),
    ]);
    (ir, end)
}

/// The tree of [`two_ways_to_the_default`] with `keeps` in its switch, and
/// the number of 64 seeds on which it does what the code does. The seeds
/// reach each of the eight selectors.
fn with_default_rows(
    (ir, jump): &(FunctionIr, u64),
    targets: &[u64],
    keeps: bool,
) -> (crate::decompile::emit::Tree, usize) {
    use crate::decompile::emit;
    use crate::decompile::limits::Budget;
    let output = run(ir, Some(pe_side(*jump, evidence(targets))));
    let function = output.ssa.hir().expect("native HIR");
    let calls = &output.emitted.as_ref().expect("the emitter ran").calls;
    let mut switches = crate::decompile::switch::recover(function, &[(*jump, evidence(targets))]);
    assert_eq!(switches.len(), 1);
    for switch in switches.values_mut() {
        switch.keeps_default_rows = keeps;
    }
    let budget = Budget::new(1_000_000);
    let tree = emit::build(function, calls, None, &switches, budget).unwrap();
    let rcx = Variable::Register { root: "rcx".into() };
    let mut reached = [false; 8];
    let right = (1..=64).filter(|&seed| {
        if let V::Int(Some(entry)) = Machine::new(seed).variable(&rcx) {
            reached[(entry & 7) as usize] = true;
        }
        let expected = eval::run_ir_with_image(ir, seed, 64, &tree.image).unwrap();
        eval::run_tree(function, &tree, calls, seed, 10_000)
            .is_ok_and(|actual| eval::check_refines_tree(&expected, &actual).is_ok())
    });
    let right = right.count();
    assert_eq!(reached, [true; 8]);
    (tree, right)
}

/// Entry 1 goes where the guard goes, but the code between the guard and the
/// jump wrote a register the default reads. The guard's edge has the old
/// value and the jump's edge the new one, so entry 1 is not `default`.
#[test]
fn an_entry_at_the_default_with_other_values_is_a_case_of_its_own() {
    let rax = |value: Value| write("rax", value);
    let rbx = |value: Value| write("rbx", value);
    let rdi = |by: u64| add(read("rdi"), constant(by));
    for (guard, jump) in [
        // Another constant, or a constant over an entry value.
        (vec![rax(constant(7))], vec![rax(constant(9))]),
        (vec![rax(read("rdi"))], vec![rax(constant(9))]),
        // Sums that differ in one part.
        (vec![rax(rdi(8))], vec![rax(rdi(9))]),
        (vec![rax(rdi(8))], vec![rax(add(read("rsi"), constant(8)))]),
        // One of two registers differs, the first or the second.
        (
            vec![rax(constant(7)), rbx(constant(8))],
            vec![rax(constant(9))],
        ),
        (
            vec![rax(constant(7)), rbx(constant(8))],
            vec![rbx(constant(9))],
        ),
    ] {
        let code = two_ways_to_the_default(&guard, &jump);
        let (_, right) = with_default_rows(&code, &[0x10, 0x100, 0x20], false);
        assert!(right < 64, "{guard:?} {jump:?}");
        let (tree, right) = with_default_rows(&code, &[0x10, 0x100, 0x20], true);
        assert_eq!(right, 64, "{guard:?} {jump:?}\n{:#?}", tree.nodes);
        assert_eq!(tree.stats.switches, 1);
    }
}

/// The tree stays as it is when both edges have the same values, when the
/// value that differs is not read, and when no entry goes to the default.
#[test]
fn an_entry_at_the_default_with_the_same_values_stays_in_the_default() {
    let to_default: &[u64] = &[0x10, 0x100, 0x20];
    let rax = |value: Value| vec![write("rax", value)];
    for (guard, jump, targets) in [
        (rax(constant(7)), vec![], to_default),
        // One value the code computes before the guard.
        (rax(and(read("rdi"), read("rsi"))), vec![], to_default),
        (rax(constant(7)), rax(constant(7)), to_default),
        (
            rax(add(read("rdi"), constant(8))),
            rax(add(read("rdi"), constant(8))),
            to_default,
        ),
        // The default copies this one to a register nothing reads.
        (
            vec![write("rdx", constant(7))],
            vec![write("rdx", constant(9))],
            to_default,
        ),
        (rax(constant(7)), rax(constant(9)), &[0x10, 0x20, 0x20][..]),
    ] {
        let mut code = two_ways_to_the_default(&guard, &jump);
        if !targets.contains(&0x100) {
            code.0.blocks[1].successors.retain(|&to| to != 0x100);
        }
        let (before, right) = with_default_rows(&code, targets, false);
        assert_eq!(right, 64, "{guard:?} {jump:?}");
        let (after, right) = with_default_rows(&code, targets, true);
        assert_eq!(right, 64, "{guard:?} {jump:?}");
        assert_eq!(
            format!("{:?}", before.nodes),
            format!("{:?}", after.nodes),
            "{guard:?} {jump:?}"
        );
    }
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

/// A dispatch that computes the address of its jump in the selector's own
/// register, and paths that return what the register holds: the selector
/// behind the guard, the address behind entry 1.
///
/// ```text
/// 0x00: rax = rdi & 3; if (rax > 3) goto 0x100      (never taken)
/// 0x03: rax = [0x5000 + rax * 8]; jmp rax           0, 2 -> 0x10, 1 -> 0x20, 3 -> 0x30
/// 0x10: rax = 1; goto 0x100
/// 0x20: [0x6000] = 2; goto 0x100
/// 0x30: rax = 3; goto 0x100
/// 0x100: return
/// ```
fn dispatch_over_its_selector() -> FunctionIr {
    let Effect::Branch {
        target: ControlTarget::Indirect { value: row },
        ..
    } = dispatch("rax")
    else {
        unreachable!("an indirect jump");
    };
    let leave = |effect| vec![effect, branch(0x100, None)];
    let absolute = EffectiveAddress::from(EffectiveAddressParts {
        absolute: Some(0x6000),
        ..based("rcx", 0).into_parts()
    });
    function(vec![
        block(
            0,
            &[0x100, 3],
            vec![
                write("rax", and(read("rdi"), constant(3))),
                compare(read("rax"), constant(3)),
                branch(0x100, Some("a")),
            ],
        ),
        block(
            3,
            &[0x10, 0x20, 0x30],
            vec![
                write("rax", row),
                Effect::Branch {
                    target: ControlTarget::Indirect { value: read("rax") },
                    condition: None,
                },
            ],
        ),
        block(0x10, &[0x100], leave(write("rax", constant(1)))),
        block(0x20, &[0x100], leave(store(absolute, constant(2)))),
        block(0x30, &[0x100], leave(write("rax", constant(3)))),
        block(0x100, &[], vec![ret()]),
    ])
}

/// The jump reads the address alone, so the address could take over the
/// variable of the selector, and `switch` then tested the address. A profile
/// of 0.2.5 keeps that text; with semantic bit 89 the selector is read at the
/// jump.
#[test]
fn the_address_of_a_jump_does_not_take_over_the_variable_its_switch_tests() {
    use crate::decompile::emit::tests::run_profile;
    use crate::decompile::profile;
    let ir = dispatch_over_its_selector();
    let shown = |profile| run_profile(&ir, Some(reloaded_side()), profile);
    // The seeds on which the tree does what the code does.
    let right = |output: &Output| {
        let emitted = output.emitted.as_ref().expect("the emitter ran");
        let function = output.ssa.hir().expect("native HIR");
        let runs = |seed: &u64| {
            let expected = eval::run_ir_with_image(&ir, *seed, 64, &emitted.tree.image).unwrap();
            eval::run_tree(function, &emitted.tree, &emitted.calls, *seed, 10_000)
                .is_ok_and(|actual| eval::check_refines_tree(&expected, &actual).is_ok())
        };
        (1..=8).filter(runs).count()
    };
    let old = shown(profile::before_outputs_026());
    let new = shown(profile::current());
    for output in [&old, &new] {
        let source = text(output);
        assert_eq!(source.matches("switch (").count(), 1, "{source}");
        assert!(source.contains("case 0: case 2:"), "{source}");
    }
    assert!(right(&old) < 8, "{}", text(&old));
    assert_eq!(right(&new), 8, "{}", text(&new));
    check_citations("dispatch_over_its_selector", &new);
}

/// `mfence` between the comparison and the second read: another thread may
/// have written the variable, so the value that passed the guard is not
/// known to be the one the jump uses. `sfence` orders no load.
#[test]
fn a_selector_read_again_behind_a_fence_is_not_the_compared_one() {
    use crate::decompile::emit::tests::run_profile;
    use crate::decompile::profile;
    let shown = |bytes: &str| {
        let mut ir = reloaded_dispatch();
        ir.blocks[1] = block(
            3,
            &[0x10, 0x20, 0x30],
            vec![Effect::Nop, write("rax", frame_variable()), dispatch("rax")],
        );
        ir.blocks[1].instructions[0].bytes = bytes.into();
        let side = pe_side(5, evidence(&[0x10, 0x20, 0x10, 0x30]));
        text(&run_profile(&ir, Some(side), profile::current()))
    };
    let source = shown("0faef8");
    assert!(source.contains("switch ("), "{source}");
    assert!(source.contains("__sfence();"), "{source}");
    let source = shown("0faef0");
    assert!(!source.contains("switch ("), "{source}");
    assert!(source.contains("__jump_indirect"), "{source}");
}

/// The same dispatch with a table the x86-64 reader names. The reader's guard
/// bounds that table, so without the layer no other rule may take it.
#[test]
fn a_table_is_read_by_its_rows_under_the_layer_only() {
    use crate::decompile::emit::tests::run_profile;
    use crate::decompile::profile;
    let mut ir = reloaded_dispatch();
    let row = Value::Read {
        location: Box::new(Location::Memory {
            address: EffectiveAddress::from(EffectiveAddressParts {
                segment: None,
                linear_bits: None,
                base: None,
                index: Some(slice("rax", 0, 64)),
                index_signed: false,
                scale: 4,
                displacement: TABLE as i64,
                address_bits: 64,
                absolute: None,
            }),
            bits: 32,
        }),
    };
    ir.blocks[1] = block(
        3,
        &[0x10, 0x20, 0x30],
        vec![
            write("rax", frame_variable()),
            Effect::Branch {
                target: ControlTarget::Indirect {
                    value: Value::Extend {
                        value: Box::new(row),
                        signed: false,
                        bits: 64,
                    },
                },
                condition: None,
            },
        ],
    );
    let mut table = rip_relative_evidence(&[0x10, 0x20, 0x10, 0x30]);
    for (name, profile, is_switch) in [
        ("native", profile::native(), false),
        (
            "before the layer",
            profile::before_unoptimized_switches(),
            false,
        ),
        (
            "with the layer",
            profile::with_unoptimized_switches(profile::native()),
            true,
        ),
        // The guarded rows layer reads the row number, and here nothing
        // shows that the memory still holds the value the guard compared.
        (
            "with the guarded rows",
            profile::with_unguarded_tables(),
            false,
        ),
    ] {
        let source = text(&run_profile(&ir, Some(pe_side(4, table.clone())), profile));
        assert_eq!(source.contains("switch ("), is_switch, "{name}: {source}");
        assert_eq!(
            source.contains("__jump_indirect"),
            !is_switch,
            "{name}: {source}"
        );
    }
    // Without a default the rows are all the index can name.
    table.default_address = None;
    let unguarded = |table, profile| {
        let side = Some(pe_side(4, table));
        text(&run_profile(&ir, side, profile))
    };
    let layer = profile::with_unguarded_tables();
    let source = unguarded(table.clone(), layer);
    assert!(source.contains("switch ("), "{source}");
    let source = unguarded(table.clone(), profile::native());
    assert!(source.contains("__jump_indirect"), "{source}");
    // The masked reader's tables have other encodings and their own rule.
    table.encoding = "x86_64_base_relative_i32".to_owned();
    let source = unguarded(table, layer);
    assert!(source.contains("__jump_indirect"), "{source}");
}

/// ```text
/// 0x00: if (ecx > high) goto 0x100
/// 0x03: rax = sext(dword [0x5000 + rcx * 4]) + base; jmp rax
/// ```
///
/// with the ELF x86-64 reader's table of `targets`: the guard compares
/// `bits` bits of `root` from `low_bit`, the dispatch indexes with the whole of RCX.
fn guarded_rows((root, low_bit, bits): (&str, u8, u8), high: u64) -> FunctionIr {
    let mut ir = table_dispatch();
    let row = Value::Read {
        location: Box::new(Location::Memory {
            address: EffectiveAddress::from(EffectiveAddressParts {
                segment: None,
                linear_bits: None,
                base: None,
                index: Some(slice("rcx", 0, 64)),
                index_signed: false,
                scale: 4,
                displacement: TABLE as i64,
                address_bits: 64,
                absolute: None,
            }),
            bits: 32,
        }),
    };
    let compared = Value::Read {
        location: Box::new(Location::Register {
            slice: slice(root, low_bit, bits),
        }),
    };
    let bits = u16::from(bits);
    let guard = Effect::Flags {
        op: BinaryOp::Subtract,
        rule: FlagRule::X86Subtract,
        left: compared,
        right: Value::Constant { value: high, bits },
        bits,
    };
    // The write fills the block up to the dispatch at 3.
    ir.blocks[0] = block(
        0,
        &[0x100, 3],
        vec![guard, write("rbx", read("rcx")), branch(0x100, Some("a"))],
    );
    ir.blocks[1] = block(
        3,
        &[0x10, 0x20, 0x30],
        vec![Effect::Branch {
            target: ControlTarget::Indirect {
                value: Value::Extend {
                    value: Box::new(row),
                    signed: false,
                    bits: 64,
                },
            },
            condition: None,
        }],
    );
    ir
}

/// The ELF x86-64 reader's evidence for a table of 4-byte rows at `TABLE`.
fn rip_relative_evidence(targets: &[u64]) -> JumpTableEvidence {
    let mut table = evidence(targets);
    table.encoding = "x86_64_rip_relative_i32".to_owned();
    for (i, e) in table.entries.iter_mut().enumerate() {
        e.entry_address = TABLE + 4 * i as u64;
        e.file_offset = e.entry_address;
        e.bytes.truncate(8);
    }
    table
}

/// An ELF x86-64 graph of one jump with `table` as its evidence: what a
/// profile is chosen by, not code to decompile.
fn x86_graph_with_table(table: JumpTableEvidence) -> crate::analysis::FunctionGraph {
    let mut graph = clamped_graph("absolute64", 0xaa11_03f0);
    graph.architecture = "x86_64".to_owned();
    graph.format = "elf".to_owned();
    let jump = graph
        .blocks
        .iter_mut()
        .flat_map(|block| &mut block.instructions)
        .find(|instruction| instruction.jump_table.is_some())
        .expect("the clamped graph has a table");
    jump.jump_table = Some(Box::new(table));
    graph
}

/// The rule is for graphs of ELF x86-64 code from 0.2.7 on; the readers of the
/// other formats do not say what it takes from theirs.
#[test]
fn only_elf_x64_graphs_of_0_2_7_show_a_row_number_as_the_selector() {
    use crate::decompile::profile;
    let mut graph = x86_graph_with_table(rip_relative_evidence(&[0x10, 0x20]));
    let current = profile::for_graph(profile::current(), &graph);
    assert!(current.has_outputs_027() && current.has_unguarded_tables());
    assert!(profile::callee_reader(current).has_unguarded_tables());
    let released = profile::for_graph(profile::before_outputs_027(), &graph);
    assert!(!released.has_unguarded_tables());
    for format in ["pe", "macho"] {
        graph.format = format.to_owned();
        let other = profile::for_graph(profile::current(), &graph);
        assert!(other.has_outputs_027(), "{format}");
        assert!(!other.has_unguarded_tables(), "{format}");
    }
}

/// Distances and addresses name the row. A table in another encoding, or with a
/// second table between the index and the row, does not.
#[test]
fn tables_of_distances_and_of_addresses_name_their_rows() {
    let mut table = evidence(&[0x10, 0x20]);
    for (encoding, named) in [
        ("x86_64_rip_relative_i32", true),
        ("absolute64", false),
        ("x86_64_absolute_u64", true),
    ] {
        table.encoding = encoding.to_owned();
        assert_eq!(
            crate::decompile::switch::names_rows(&table),
            named,
            "{encoding}"
        );
    }
    table.index_remap = Some(IndexRemapEvidence {
        address: TABLE,
        file_offset: 0,
        bytes: "0001".to_owned(),
    });
    assert!(!crate::decompile::switch::names_rows(&table));
}

fn guarded_rows_text(ir: &FunctionIr, layer: bool) -> String {
    guarded_rows_text_at(3, ir, layer)
}

/// The text of `ir`, whose dispatch is the instruction at `jump`. With a
/// table of addresses in place of the one of distances it is the same but
/// for the jump itself.
fn guarded_rows_text_at(jump: u64, ir: &FunctionIr, layer: bool) -> String {
    use crate::decompile::emit::tests::run_profile;
    use crate::decompile::profile;
    let targets = [0x10, 0x20, 0x10, 0x30];
    let profile = if layer {
        profile::with_unguarded_tables()
    } else {
        profile::native()
    };
    let run = |ir: &FunctionIr, table| text(&run_profile(ir, Some(pe_side(jump, table)), profile));
    let distances = run(ir, rip_relative_evidence(&targets));
    let mut table = evidence(&targets);
    table.encoding = "x86_64_absolute_u64".to_owned();
    let addresses = run(&through_addresses(jump, ir), table);
    let shown = |text: &str| -> Vec<String> {
        let lines = text
            .lines()
            .filter(|line| !line.contains("__jump_indirect"));
        lines.map(str::to_owned).collect()
    };
    assert_eq!(shown(&distances), shown(&addresses));
    assert_eq!(
        distances.contains("__jump_indirect"),
        addresses.contains("__jump_indirect"),
        "{addresses}"
    );
    distances
}

/// `ir` with `jmp [0x5000 + rcx * 8]` as its dispatch, the instruction at
/// `jump`.
fn through_addresses(jump: u64, ir: &FunctionIr) -> FunctionIr {
    let mut ir = ir.clone();
    let block = ir.blocks.iter_mut().find(|block| block.start == jump);
    block.expect("the dispatch").instructions[0].effects = vec![dispatch("rcx")];
    ir
}

/// The guard compares ECX and the dispatch indexes with RCX: the compared
/// value says nothing about the upper half, so only the row number itself
/// can be the selector.
#[test]
fn a_guard_on_the_low_half_of_the_row_number_gives_a_switch_under_its_layer() {
    let ir = guarded_rows(("rcx", 0, 32), 3);
    let source = guarded_rows_text(&ir, true);
    assert!(source.contains("switch ("), "{source}");
    for case in ["case 0:", "case 1:", "case 2:", "case 3:"] {
        assert!(source.contains(case), "{case}\n{source}");
    }
    assert!(!source.contains("__jump_indirect"), "{source}");
    // The values above the rows leave at the guard, which stays.
    assert!(source.contains("if ("), "{source}");
    let source = guarded_rows_text(&ir, false);
    assert!(!source.contains("switch ("), "{source}");
    assert!(source.contains("__jump_indirect"), "{source}");
}

/// Each form differs in one thing from the accepted one above: what the
/// guard lets through is then not shown to be the rows of the table.
#[test]
fn a_guard_that_does_not_admit_exactly_the_rows_leaves_the_jump() {
    let half = ("rcx", 0, 32);
    let mut second_way_in = guarded_rows(half, 3);
    second_way_in.blocks[3] = block(0x20, &[3], vec![branch(3, None)]);
    let mut changed = guarded_rows(half, 3);
    changed.blocks[0].instructions[1].effects = vec![write("rcx", add(read("rcx"), constant(1)))];
    for (name, ir) in [
        ("one value more", guarded_rows(half, 4)),
        ("one value fewer", guarded_rows(half, 2)),
        ("another register", guarded_rows(("rdx", 0, 32), 3)),
        ("the upper half", guarded_rows(("rcx", 32, 32), 3)),
        ("one byte", guarded_rows(("rcx", 0, 8), 3)),
        ("a second way in", second_way_in),
        ("a row changed after the guard", changed),
    ] {
        let source = guarded_rows_text(&ir, true);
        assert!(!source.contains("switch ("), "{name}: {source}");
        assert!(source.contains("__jump_indirect"), "{name}: {source}");
    }
}

/// ```text
/// 0x00: if (edi == 0) goto 0x40
/// 0x02: rcx = near; goto 0x50
/// 0x40: rcx = far
/// 0x50: if (cx > high) goto 0x100              cx: the low `bits` bits of rcx
/// 0x52: rax = zext(dword [0x5000 + rcx * 4]); jmp rax
/// 0x20: goto 0x50 when `again`, with rcx as it is
/// ```
///
/// The compilers' form of a selector narrower than a doubleword: each way
/// into the guard widens its own value, so the row number is a join.
fn joined_rows(bits: u8, high: u64, [near, far]: [Value; 2], again: bool) -> FunctionIr {
    let mut ir = guarded_rows(("rcx", 0, bits), high);
    let guard = ir.blocks[0].instructions[0].effects.clone();
    let dispatch = ir.blocks[1].instructions[0].effects.clone();
    ir.blocks[0] = block(
        0,
        &[0x40, 2],
        vec![compare(read("rdi"), constant(0)), branch(0x40, Some("e"))],
    );
    ir.blocks[1] = block(2, &[0x50], vec![write("rcx", near), branch(0x50, None)]);
    ir.blocks.push(block(
        0x40,
        &[0x50],
        vec![write("rcx", far), branch(0x50, None)],
    ));
    ir.blocks.push(block(
        0x50,
        &[0x100, 0x52],
        [guard, vec![branch(0x100, Some("a"))]].concat(),
    ));
    ir.blocks.push(block(0x52, &[0x10, 0x20, 0x30], dispatch));
    if again {
        let round = ir.blocks.iter_mut().find(|block| block.start == 0x20);
        *round.expect("the fixture's block") = block(0x20, &[0x50], vec![branch(0x50, None)]);
    }
    ir.blocks.sort_by_key(|block| block.start);
    ir
}

fn extended(value: Value, signed: bool) -> Value {
    Value::Extend {
        value: Box::new(value),
        signed,
        bits: 64,
    }
}

/// A load of `bits` bits through `root`.
fn narrow_load(root: &str, bits: u16) -> Value {
    Value::Read {
        location: Box::new(Location::Memory {
            address: based(root, 0),
            bits,
        }),
    }
}

/// The guard compares one or two bytes of a row number whose other bits the
/// code cleared on every way into it: what the guard lets through is the
/// whole row number.
#[test]
fn a_guard_on_the_low_bytes_of_a_widened_row_number_gives_a_switch_under_its_layer() {
    let low = |bits: u8| extended(read_bits("rsi", bits), false);
    let loaded = |bits: u16| extended(narrow_load("rdx", bits), false);
    // `mov ecx, ecx` on the way back around the loop.
    let mut copied = joined_rows(16, 3, [low(16), loaded(16)], true);
    let round = copied.blocks.iter_mut().find(|block| block.start == 0x20);
    *round.expect("the fixture's block") = block(
        0x20,
        &[0x50],
        vec![
            write("rcx", extended(read_bits("rcx", 32), false)),
            branch(0x50, None),
        ],
    );
    for (name, ir) in [
        ("a row copied around a loop", copied),
        ("a word", joined_rows(16, 3, [low(16), loaded(16)], false)),
        ("a byte", joined_rows(8, 3, [low(8), loaded(8)], false)),
        (
            "two loads",
            joined_rows(
                16,
                3,
                [loaded(16), extended(narrow_load("rsi", 16), false)],
                false,
            ),
        ),
        (
            "a byte under a word's guard",
            joined_rows(16, 3, [low(8), loaded(16)], false),
        ),
        (
            "a row kept around a loop",
            joined_rows(8, 3, [low(8), loaded(8)], true),
        ),
        (
            "a constant that fits",
            joined_rows(16, 3, [low(16), constant(0xffff)], false),
        ),
    ] {
        let source = guarded_rows_text_at(0x52, &ir, true);
        for part in [
            "switch (", "case 0:", "case 1:", "case 2:", "case 3:", "if (",
        ] {
            assert!(source.contains(part), "{name}: {part}\n{source}");
        }
        assert!(!source.contains("__jump_indirect"), "{name}: {source}");
        let source = guarded_rows_text_at(0x52, &ir, false);
        assert!(!source.contains("switch ("), "{name}: {source}");
        assert!(source.contains("__jump_indirect"), "{name}: {source}");
    }
}

/// A join and its inputs count against one limit of operations, so a file
/// with many ways into a guard costs no more than one with few.
#[test]
fn a_row_number_joined_from_too_many_ways_leaves_the_jump() {
    let ways = |count: u64| {
        let near = extended(read_bits("rsi", 16), false);
        let far = extended(narrow_load("rdx", 16), false);
        let mut ir = joined_rows(16, 3, [near.clone(), far], false);
        // The two ways of the fixture, and a chain of branches for the rest.
        ir.blocks[0].successors[1] = 0x1000;
        for step in 0..count - 2 {
            let start = 0x1000 + step * 0x10;
            let next = if step == count - 3 { 2 } else { start + 0x10 };
            let way = 0x8000 + start;
            ir.blocks.push(block(
                start,
                &[way, next],
                vec![
                    compare(read("rdi"), constant(step + 1)),
                    branch(way, Some("e")),
                    branch(next, None),
                ],
            ));
            ir.blocks.push(block(
                way,
                &[0x50],
                vec![write("rcx", near.clone()), branch(0x50, None)],
            ));
        }
        ir.blocks.sort_by_key(|block| block.start);
        guarded_rows_text_at(0x52, &ir, true)
    };
    let source = ways(63);
    assert!(source.contains("case 3:"), "{source}");
    let source = ways(64);
    assert!(source.contains("__jump_indirect"), "{source}");
}

/// Each form differs in one thing from an accepted one above: the row
/// number may then have bits the guard does not compare, or the guard does
/// not let through exactly the rows.
#[test]
fn a_guard_on_the_low_bytes_of_an_unproved_row_number_leaves_the_jump() {
    let low = |bits: u8| extended(read_bits("rsi", bits), false);
    let loaded = |bits: u16| extended(narrow_load("rdx", bits), false);
    let ways = |far: Value| [low(16), far];
    for (name, ir) in [
        (
            "sign extension",
            joined_rows(16, 3, ways(extended(narrow_load("rdx", 16), true)), false),
        ),
        (
            "unknown upper bits",
            joined_rows(16, 3, ways(read("rdx")), false),
        ),
        (
            "unknown upper bits first",
            joined_rows(16, 3, [read("rdx"), low(16)], false),
        ),
        ("a wider value", joined_rows(16, 3, ways(loaded(32)), false)),
        (
            "a word under a byte's guard",
            joined_rows(8, 3, [low(8), loaded(16)], false),
        ),
        (
            "arithmetic",
            joined_rows(16, 3, ways(add(loaded(16), constant(1))), false),
        ),
        (
            "a constant that does not fit",
            joined_rows(16, 3, ways(constant(0x1_0001)), false),
        ),
        (
            "one value more",
            joined_rows(16, 4, ways(loaded(16)), false),
        ),
        (
            "one value fewer",
            joined_rows(16, 2, ways(loaded(16)), false),
        ),
    ] {
        let source = guarded_rows_text_at(0x52, &ir, true);
        assert!(!source.contains("switch ("), "{name}: {source}");
        assert!(source.contains("__jump_indirect"), "{name}: {source}");
    }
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

/// ```text
/// 0x00: rcx &= mask                            (no guard)
/// 0x01: jmp [0x5000 + rcx * 8]                 0 -> 0x10, 1 -> 0x20, 2 -> 0x10, 3 -> 0x30
/// 0x10: rax = 1; return
/// 0x20: [0x6000] = 2; goto 0x30
/// 0x30: rax = rcx + 7; return
/// ```
fn masked_dispatch(mask: u64) -> FunctionIr {
    let mut ir = table_dispatch();
    ir.blocks[0] = block(
        0,
        &[0x10, 0x20, 0x30],
        vec![
            write("rcx", and(read("rcx"), constant(mask))),
            dispatch("rcx"),
        ],
    );
    ir.blocks.remove(1);
    ir.blocks.retain(|block| block.start != 0x100);
    ir
}

/// The evidence the masked x86-64 reader records: the AND is the guard and
/// there is no default.
fn masked_evidence() -> JumpTableEvidence {
    JumpTableEvidence {
        encoding: "x86_64_absolute_u64".to_owned(),
        default_address: None,
        ..evidence(&[0x10, 0x20, 0x10, 0x30])
    }
}

/// A table whose selector is masked to its low two bits has a row for each
/// of the four values the mask leaves: the dispatch is a switch on the
/// masked value with those four labels and no default, complete, and it
/// runs as the IR does.
#[test]
fn a_masked_jump_table_is_a_switch_on_the_mask_without_a_default() {
    let ir = masked_dispatch(3);
    let output = run(&ir, Some(pe_side(1, masked_evidence())));
    let text = text(&output);
    check_citations("masked_dispatch", &output);
    assert!(text.contains("switch ("), "{text}");
    assert!(text.contains("case 0: case 2:"), "{text}");
    assert!(
        text.contains("case 1:") && text.contains("case 3:"),
        "{text}"
    );
    assert!(!text.contains("default:"), "{text}");
    assert!(!text.contains("__jump_indirect"), "{text}");
    assert_eq!(
        output.decompilation.status,
        crate::decompile::DecompilationStatus::Complete,
        "{text}\n{:?}",
        output.decompilation.unknowns
    );
    traces(&ir, &output);
}

/// The mask must leave exactly the rows' values: with `rcx & 7` eight values
/// reach a four-row table, and evidence of another encoding (not the x86-64
/// reader's) without a default is no masked table either. The jump stays.
#[test]
fn a_masked_switch_needs_the_rows_of_every_value_the_mask_leaves() {
    let wide = run(&masked_dispatch(7), Some(pe_side(1, masked_evidence())));
    assert!(text(&wide).contains("__jump_indirect"), "{}", text(&wide));
    let other = JumpTableEvidence {
        default_address: None,
        ..evidence(&[0x10, 0x20, 0x10, 0x30])
    };
    let foreign = run(&masked_dispatch(3), Some(pe_side(1, other)));
    assert!(
        text(&foreign).contains("__jump_indirect"),
        "{}",
        text(&foreign)
    );
}

/// A64 code of a hardened arm64e jump table behind a guard:
///
/// ```text
/// 0x1000: cmp w0, #2; b.hi 0x1044
/// 0x1008: mov w16, w0 (or `copy`); cmp x16, #2; csel x16, x16, xzr, ls
///         adrp x17, 0x2000; add x17, x17, #0
///         ldrsw x16, [x17, x16, lsl #2]; 0x1020: adr x17, 0x1020
///         add x16, x17, x16; br x16      rows 0xc, 0x14, 0x1c
/// 0x102c: mov w0, #10; ret
/// 0x1034: mov w0, #20; ret
/// 0x103c: mov w0, #30; ret
/// 0x1044: mov w0, #0; ret
/// ```
fn clamped_graph(encoding: &str, copy: u32) -> crate::analysis::FunctionGraph {
    use crate::analysis::{AnalysisStatus, Block, InstructionRecord};
    const RET: u32 = 0xd65f_03c0;
    let record = |address: u64, word: u32, flow: &str, successors: &[u64]| InstructionRecord {
        address,
        size: 4,
        bytes: crate::analysis::RecordBytes::from_hex(&format!("{:08x}", word.swap_bytes()))
            .unwrap(),
        text: String::new(),
        flow: flow.to_owned().into(),
        successors: successors.into(),
        thumb_it: None,
        jump_table: None,
        go_call: None,
        pe_import: None,
        xbe_kernel_import: None,
    };
    let straight = |start: u64, words: &[u32]| {
        let mut instructions = Vec::new();
        for (index, &word) in words.iter().enumerate() {
            let address = start + 4 * index as u64;
            let last = index + 1 == words.len();
            let next = [address + 4];
            instructions.push(record(
                address,
                word,
                if last && word == RET {
                    "return"
                } else {
                    "next"
                },
                if last { &[] } else { &next },
            ));
        }
        instructions
    };
    let rows = [0xc_i32, 0x14, 0x1c];
    let evidence = JumpTableEvidence {
        encoding: encoding.to_owned(),
        selector: "x16".to_owned(),
        guard_address: 0x1010,
        alternate_guard_address: None,
        index_remap: None,
        selector_proof: None,
        reentry_guards: Vec::new(),
        default_address: None,
        table_address: 0x2000,
        table_file_offset: 0x2000,
        target_base: Some(0x1020),
        entries: rows
            .iter()
            .enumerate()
            .map(|(index, &row)| JumpTableEntry {
                index: index as u32,
                entry_address: 0x2000 + 4 * index as u64,
                file_offset: 0x2000 + 4 * index as u64,
                bytes: crate::analysis::hex(&row.to_le_bytes()),
                target_address: 0x1020 + row as u64,
            })
            .collect(),
        assumptions: Vec::new(),
    };
    let mut dispatch = straight(
        0x1008,
        &[
            copy,
            0xf100_0a1f,
            0x9a9f_9210,
            0xb000_0011,
            0x9100_0231,
            0xb8b0_7a30,
            0x1000_0011,
            0x8b10_0230,
            0xd61f_0200,
        ],
    );
    let jump = dispatch.last_mut().unwrap();
    jump.flow = "indirect_branch".to_owned().into();
    jump.successors = [0x102c, 0x1034, 0x103c].as_slice().into();
    jump.jump_table = Some(Box::new(evidence));
    let mut guard = straight(0x1000, &[0x7100_081f, 0x5400_0208]);
    guard[1].flow = "conditional_branch".to_owned().into();
    guard[1].successors = [0x1044, 0x1008].as_slice().into();
    let mut graph = crate::decompile::macho_cleanup::tests::fixture();
    graph.format = "macho".to_owned();
    graph.architecture = "aarch64".to_owned();
    graph.entry = 0x1000;
    graph.status = AnalysisStatus::Complete;
    graph.exception_cleanup = None;
    graph.warnings = Vec::new();
    graph.call_targets = Vec::new();
    graph.limits.max_instructions = 64;
    let block = |instructions: Vec<InstructionRecord>, successors: &[u64]| Block {
        start: instructions[0].address,
        instructions,
        successors: successors.into(),
    };
    graph.blocks = vec![
        block(guard, &[0x1044, 0x1008]),
        block(dispatch, &[0x102c, 0x1034, 0x103c]),
        block(straight(0x102c, &[0x5280_0140, RET]), &[]),
        block(straight(0x1034, &[0x5280_0280, RET]), &[]),
        block(straight(0x103c, &[0x5280_03c0, RET]), &[]),
        block(straight(0x1044, &[0x5280_0000, RET]), &[]),
    ];
    graph.instruction_count = graph.blocks.iter().map(|b| b.instructions.len()).sum();
    graph
}

/// The guarded readers record Clang's hardened dispatch with the guard's
/// default (`cmp w0, #2; b.hi 0x1044`). Under the guarded clamp layer
/// (bit 73) the clamp after the guard is evaluated for each value the
/// guard admits, so the table is a switch with three cases and the
/// function is complete; the profile below the layer keeps the indirect
/// jump, as do the graphs a table without a default selects nothing for.
#[test]
fn a_guarded_table_with_a_clamped_row_is_a_switch_under_bit_73() {
    use crate::decompile::pipeline::{Context, run_with};
    use crate::decompile::profile;
    const MOV_W16_W0: u32 = 0x2a00_03f0;
    const MOV_X16_X0: u32 = 0xaa00_03f0;
    let guarded = |copy| {
        let mut graph = clamped_graph("aarch64_pc_relative_i32", copy);
        let jump = graph.blocks[1].instructions.last_mut().unwrap();
        jump.jump_table.as_mut().unwrap().default_address = Some(0x1044);
        graph
    };
    let graph = guarded(MOV_W16_W0);
    let selected = profile::for_graph(profile::current(), &graph);
    assert!(selected.has_guarded_clamps());
    let output = run_with(
        &graph,
        &Context::for_profile(profile::current()),
        &crate::decompile::calls::NoCallees,
    );
    let printed = output.decompilation.text();
    assert!(printed.contains("switch ("), "{printed}");
    for case in ["case 0:", "case 1:", "case 2:"] {
        assert!(printed.contains(case), "{case}\n{printed}");
    }
    assert!(!printed.contains("__jump_indirect"), "{printed}");
    assert_eq!(
        output.decompilation.status,
        crate::decompile::DecompilationStatus::Complete,
        "{printed}\n{:?}",
        output.decompilation.unknowns
    );
    let before = run_with(
        &graph,
        &Context::for_profile(profile::before_guarded_clamps()),
        &crate::decompile::calls::NoCallees,
    );
    let printed = before.decompilation.text();
    assert!(printed.contains("__jump_indirect"), "{printed}");
    assert!(!printed.contains("switch ("), "{printed}");
    // A row of the whole of X0 behind a guard of W0 has no switch: a value
    // above 2^32 passes the guard and takes row 0.
    let wide = run_with(
        &guarded(MOV_X16_X0),
        &Context::for_profile(profile::current()),
        &crate::decompile::calls::NoCallees,
    );
    let printed = wide.decompilation.text();
    assert!(printed.contains("__jump_indirect"), "{printed}");
    // No default, no layer.
    let unguarded = clamped_graph("aarch64_pc_relative_i32", MOV_W16_W0);
    assert!(!profile::for_graph(profile::current(), &unguarded).has_guarded_clamps());
}

/// Row 2 of the AArch64 table leads where the guard leads, and returns X1,
/// which the code before the jump sets to 9. New results print it as a case;
/// results of 0.2.6 keep their text. With another register written there
/// (X2), both ways return the caller's X1 and the text is the same.
#[test]
fn an_aarch64_row_at_the_default_with_another_value_is_a_case() {
    use crate::decompile::pipeline::{Context, run_with};
    use crate::decompile::{calls::NoCallees, profile};
    const MOV_W16_W0: u32 = 0x2a00_03f0;
    const MOV_X1_9: u32 = 0xd280_0121;
    const MOV_X2_9: u32 = 0xd280_0122;
    for (encoding, default) in [
        ("aarch64_pc_relative_i32", Some(0x1044)),
        (crate::aarch64_jump_table::CLAMPED_ENCODING, None),
    ] {
        let run = |write: u32, profile| {
            let hex = |word: u32| {
                crate::analysis::RecordBytes::from_hex(&format!("{:08x}", word.swap_bytes()))
                    .unwrap()
            };
            let mut graph = clamped_graph(encoding, MOV_W16_W0);
            // It takes the place of `add x17, x17, #0`.
            graph.blocks[1].instructions[4].bytes = hex(write);
            graph.blocks[5].instructions[0].bytes = hex(0xaa01_03e0);
            graph.blocks[1].successors = [0x102c, 0x1034, 0x1044].as_slice().into();
            let jump = graph.blocks[1].instructions.last_mut().unwrap();
            jump.successors = [0x102c, 0x1034, 0x1044].as_slice().into();
            let table = jump.jump_table.as_mut().unwrap();
            table.default_address = default;
            table.entries[2].target_address = 0x1044;
            table.entries[2].bytes = crate::analysis::hex(&0x24_i32.to_le_bytes());
            let output = run_with(&graph, &Context::for_profile(profile), &NoCallees);
            output.decompilation.text()
        };
        let released = run(MOV_X1_9, profile::before_outputs_027());
        assert!(released.contains("switch ("), "{released}");
        assert!(!released.contains("case 2:"), "{released}");
        let fresh = run(MOV_X1_9, profile::current());
        assert!(fresh.contains("case 2:"), "{fresh}");
        assert!(fresh.contains("return 9;"), "{fresh}");
        assert!(!fresh.contains("__jump_indirect"), "{fresh}");
        let released = run(MOV_X2_9, profile::before_outputs_027());
        let fresh = run(MOV_X2_9, profile::current());
        assert_eq!(released, fresh);
    }
}

/// The same in code of an x86-64 ELF file, analyzed from its bytes: the
/// default returns EAX, 7 for the guard and 9 for the jump.
#[test]
fn an_x86_64_entry_at_the_default_with_another_value_is_a_case() {
    use crate::decompile::pipeline::{Context, run_with};
    use crate::decompile::{calls::NoCallees, profile};
    // The table lies at 0x1040, behind the function.
    #[rustfmt::skip]
    let code = |set: &[u8; 5]| {
        [
            &[
                0xb8, 0x07, 0x00, 0x00, 0x00,             // 0x1000 mov eax,0x7
                0x83, 0xff, 0x03,                         // 0x1005 cmp edi,0x3
                0x77, 0x2d,                               // 0x1008 ja 1037
            ],
            &set[..],                                     // 0x100a
            &[
                0x48, 0x8d, 0x0d, 0x2a, 0x00, 0x00, 0x00, // 0x100f lea rcx,[rip+0x2a]
                0x89, 0xff,                               // 0x1016 mov edi,edi
                0x48, 0x63, 0x14, 0xb9,                   // 0x1018 movsxd rdx,[rcx+rdi*4]
                0x48, 0x01, 0xca,                         // 0x101c add rdx,rcx
                0xff, 0xe2,                               // 0x101f jmp rdx
                0xb8, 0x01, 0x00, 0x00, 0x00, 0xc3,       // 0x1021 mov eax,0x1; ret
                0xb8, 0x02, 0x00, 0x00, 0x00, 0xc3,       // 0x1027 mov eax,0x2; ret
                0xb8, 0x03, 0x00, 0x00, 0x00, 0xc3,       // 0x102d mov eax,0x3; ret
                0x90, 0x90, 0x90, 0x90, 0xc3,             // 0x1037 ret
                0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90,
                0xf7, 0xff, 0xff, 0xff,                   // 0x1040 1037 - 1040
                0xe1, 0xff, 0xff, 0xff,                   // 0x1044 1021 - 1040
                0xe7, 0xff, 0xff, 0xff,                   // 0x1048 1027 - 1040
                0xed, 0xff, 0xff, 0xff,                   // 0x104c 102d - 1040
            ],
        ]
        .concat()
    };
    const NINE: &[u8; 5] = &[0xb8, 0x09, 0x00, 0x00, 0x00]; // mov eax,0x9
    const UNREAD: &[u8; 5] = &[0xba, 0x09, 0x00, 0x00, 0x00]; // mov edx,0x9
    let run = |set, profile| {
        let code = code(set);
        let image = crate::decompile::float_look::tests::program(&code, 62, &[(0x1000, 0x38)]);
        let limits = crate::analysis::Limits {
            max_instructions: 256,
            max_blocks: 64,
        };
        let graph = crate::analysis::analyze_function(&image, 0x1000, limits).unwrap();
        let output = run_with(&graph, &Context::for_profile(profile), &NoCallees);
        output.decompilation.text()
    };
    let released = profile::before_outputs_027();
    let wrong = run(NINE, released);
    assert!(wrong.contains("switch ("), "{wrong}");
    assert!(!wrong.contains("case 0:"), "{wrong}");
    assert!(!wrong.contains("= 9;"), "{wrong}");
    let right = run(NINE, profile::current());
    assert!(right.contains("case 0:"), "{right}");
    assert!(right.contains("9;"), "{right}");
    assert!(right.contains("return 7;"), "{right}");
    // EDX is not read there, so nothing is lost.
    let same = run(UNREAD, profile::current());
    assert!(!same.contains("case 0:"), "{same}");
    assert_eq!(same, run(UNREAD, released));
}

/// A clamped table (`cmp x16, #2; csel x16, x16, xzr, ls`) behind a guard
/// that admits 0 to 2 is a switch with those three cases: the clamp is
/// evaluated for each admitted value. The same evidence under the guarded
/// readers' encoding, which has no clamp to evaluate and no default, stays
/// an indirect jump, as every earlier graph's does; and so does a table
/// whose row is the whole of X0 where the guard compared only W0 (a value
/// above 2^32 passes the guard and takes row 0, which no case shows).
#[test]
fn a_clamped_arm64e_table_behind_a_guard_is_a_switch() {
    use crate::decompile::pipeline::{Context, run_with};
    const MOV_W16_W0: u32 = 0x2a00_03f0;
    const MOV_X16_X0: u32 = 0xaa00_03f0;
    let clamped = clamped_graph(crate::aarch64_jump_table::CLAMPED_ENCODING, MOV_W16_W0);
    let output = run_with(
        &clamped,
        &Context::for_profile(crate::decompile::profile::current()),
        &crate::decompile::calls::NoCallees,
    );
    let printed = output.decompilation.text();
    assert!(printed.contains("switch ("), "{printed}");
    for case in ["case 0:", "case 1:", "case 2:"] {
        assert!(printed.contains(case), "{case}\n{printed}");
    }
    assert!(!printed.contains("__jump_indirect"), "{printed}");
    assert_eq!(
        output.decompilation.status,
        crate::decompile::DecompilationStatus::Complete,
        "{printed}\n{:?}",
        output.decompilation.unknowns
    );
    for graph in [
        clamped_graph("aarch64_pc_relative_i32", MOV_W16_W0),
        clamped_graph(crate::aarch64_jump_table::CLAMPED_ENCODING, MOV_X16_X0),
    ] {
        let output = run_with(
            &graph,
            &Context::for_profile(crate::decompile::profile::current()),
            &crate::decompile::calls::NoCallees,
        );
        let printed = output.decompilation.text();
        assert!(printed.contains("__jump_indirect"), "{printed}");
        assert!(!printed.contains("switch ("), "{printed}");
    }
}
