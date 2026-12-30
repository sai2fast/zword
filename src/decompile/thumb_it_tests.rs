//! Thumb code under an `IT` block (`arm32_ir::predicated`, semantic profile
//! bit 89 of ARM32 graphs) through the pipeline, over
//! `tests/fixtures/thumb_it`. Expected values come from `forms.S` and the Arm
//! ARM, never from zword's output.

use super::arm32_predicated_tests::{decompile, graph_in};
use crate::decompile::DecompilationStatus;
use crate::decompile::emit::tests::{check_citations, check_traces};
use crate::decompile::eval::{self, Event, Exit};
use crate::decompile::profile;
use crate::ir::{Effect, FunctionIr, IrBlock, Location, RegisterSlice, Value};

const FORMS: &[u8] = include_bytes!("../../tests/fixtures/thumb_it/forms.elf");

/// The register forms: results and flags as values under the condition.
const REGISTERS: [&str; 11] = [
    "r_uxth", "r_sxtb", "r_ubfx", "r_crc", "r_crc16", "r_teq", "r_mvns", "r_adc", "r_tst",
    "r_adds", "r_umull",
];
/// The memory forms, behind a branch on the condition.
const MEMORY: [&str; 10] = [
    "m_ldr",
    "m_ldr_null",
    "m_str",
    "m_strh_post",
    "m_ite",
    "m_itte",
    "m_itet",
    "m_flags",
    "m_strd",
    "m_two",
];
/// Returns in the last slot.
const RETURNS: [&str; 3] = ["t_bx", "t_store_bx", "t_pop"];

/// The register forms that 0.2.7 has whole already.
const WHOLE_IN_027: [&str; 5] = ["r_crc", "r_crc16", "r_teq", "r_tst", "r_adds"];

type Stores = Vec<(u32, u16, u32)>;
/// The stores of a function given R0 to R3, read off `forms.S`.
type Oracle = fn(u32, u32, u32, u32) -> (bool, Stores);

/// Every function is whole, its text says what its IR does on every seed and
/// cites every instruction.
fn assert_whole(names: &[&str]) {
    for &name in names {
        let graph = graph_in(FORMS, name);
        let (ir, output) = decompile(&graph, profile::current());
        let text = output.decompilation.text();
        assert!(output.profile.has_thumb_predicated_effects(), "{name}");
        assert_eq!(
            output.decompilation.status,
            DecompilationStatus::Complete,
            "{name}: {text}"
        );
        assert!(
            !text.contains("__opaque") && !text.contains("unknown_"),
            "{name}: {text}"
        );
        assert_eq!(check_traces(name, &ir, &output), 6, "{name}");
        check_citations(name, &output);
        let instructions: usize = graph
            .blocks
            .iter()
            .map(|block| block.instructions.len())
            .sum();
        // A split adds blocks, not instructions of its own to count.
        assert_eq!(
            ir.exact_count + ir.partial_count + ir.opaque_count,
            instructions,
            "{name}"
        );
    }
}

/// `ir` with `r1 = 0` in front of its first instruction.
fn with_r1_zero(ir: &FunctionIr) -> FunctionIr {
    let mut ir = ir.clone();
    let entry = ir
        .blocks
        .iter_mut()
        .find(|block| block.start == ir.entry)
        .unwrap();
    let mut zero = entry.instructions[0].clone();
    zero.effects = vec![Effect::Write {
        destination: Location::Register {
            slice: RegisterSlice {
                root: "arm_r1".into(),
                low_bit: 0,
                bits: 32,
            },
        },
        value: Value::Constant { value: 0, bits: 32 },
        zero_extend_upper: false,
    }];
    entry.instructions.insert(0, zero);
    ir
}

/// The IR stores what `oracle` says on every seed, and both outcomes of the
/// condition occur.
fn assert_stores(rows: &[(&str, Oracle)]) {
    for &(name, oracle) in rows {
        let (ir, _) = decompile(&graph_in(FORMS, name), profile::current());
        let zeroed = with_r1_zero(&ir);
        let mut held = [0; 2];
        for run in 0..128 {
            // No seed starts with a register of 0.
            let (seed, ir) = (run / 2, if run % 2 == 0 { &ir } else { &zeroed });
            let register = |n: u32| eval::initial_register(seed, &format!("arm_r{n}")) as u32;
            let a = if run % 2 == 0 { register(1) } else { 0 };
            let (holds, expected) = oracle(register(0), a, register(2), register(3));
            held[usize::from(holds)] += 1;
            let trace = eval::run_ir(ir, seed, 64).unwrap();
            assert!(matches!(trace.exit, Exit::Return { .. }), "{name} {seed}");
            let stores: Stores = trace
                .events
                .iter()
                .map(|event| match event {
                    Event::Store {
                        address,
                        bits,
                        value,
                    } => (*address as u32, *bits, value.unwrap() as u32),
                    other => panic!("{name} {seed}: {other:?}"),
                })
                .collect();
            assert_eq!(stores, expected, "{name} seed {seed}");
        }
        assert!(held.iter().all(|&count| count > 0), "{name}: {held:?}");
    }
}

#[test]
fn register_forms_are_whole() {
    assert_whole(&REGISTERS);
}

#[test]
fn register_forms_compute_the_values_of_the_arm_arm() {
    assert_stores(&[
        ("r_uxth", |p, a, b, c| {
            let holds = a != 0;
            (holds, vec![(p, 32, if holds { b & 0xffff } else { c })])
        }),
        ("r_sxtb", |p, a, b, c| {
            let holds = (a as i32) < b as i32;
            let value = if holds { b as i8 as u32 } else { c };
            (holds, vec![(p, 32, value)])
        }),
        ("r_ubfx", |p, a, b, c| {
            let holds = (a as i32) < 0;
            let value = if holds { b >> 4 & 0x1ff } else { c };
            (holds, vec![(p, 32, value)])
        }),
        ("r_crc", |p, a, b, _| {
            let holds = a >> 31 != 0;
            let value = a << 1 ^ if holds { b << 3 } else { 0 };
            (holds, vec![(p, 32, value)])
        }),
        ("r_crc16", |p, a, b, _| {
            let holds = a & 1 != 0;
            let value = a >> 1 ^ if holds { b } else { 0 };
            (holds, vec![(p, 16, value & 0xffff)])
        }),
        // A failed TEQ leaves the flags of the compare, which are "equal".
        ("r_teq", |p, a, b, c| {
            let equal = a == 0 || b == c;
            (a != 0, vec![(p, 32, if equal { 1 } else { 2 })])
        }),
        ("r_adc", |p, a, b, c| {
            let holds = a >= b;
            let sum = c.wrapping_add(b).wrapping_add(1);
            (holds, vec![(p, 32, if holds { sum } else { c })])
        }),
        ("r_tst", |p, a, b, c| {
            let equal = a == 0 || b & c == 0;
            (a != 0, vec![(p, 32, if equal { 1 } else { 2 })])
        }),
        ("r_adds", |p, a, b, c| {
            let holds = a != 0;
            let (sum, less) = if holds {
                (c.wrapping_add(b), b.wrapping_sub(1))
            } else {
                (c, b)
            };
            let flag = if holds { 2 } else { 1 };
            let at = |offset| p.wrapping_add(offset);
            (
                holds,
                vec![(p, 32, sum), (at(4), 32, less), (at(8), 32, flag)],
            )
        }),
        ("r_umull", |p, a, b, c| {
            let holds = a != 0;
            let product = u64::from(b) * u64::from(c);
            let (low, high) = if holds {
                (product as u32, (product >> 32) as u32)
            } else {
                (b, c)
            };
            (holds, vec![(p, 32, low), (p.wrapping_add(4), 32, high)])
        }),
        // MVNS writes N: `movmi` reads it, or that of the compare.
        ("r_mvns", |p, a, b, c| {
            let holds = a != 0;
            let value = if holds { !b } else { c };
            let negative = holds && (!b as i32) < 0;
            let second = if negative { 5 } else { b };
            (holds, vec![(p, 32, value), (p.wrapping_add(4), 32, second)])
        }),
    ]);
}

#[test]
fn memory_forms_are_whole() {
    assert_whole(&MEMORY);
}

/// A failed condition writes no memory and moves no base.
#[test]
fn memory_forms_run_only_under_their_condition() {
    assert_stores(&[
        ("m_ldr", |p, a, b, c| {
            let holds = a != 0;
            let value = if holds { b } else { c };
            (holds, vec![(p, 32, b), (p.wrapping_add(8), 32, value)])
        }),
        ("m_str", |p, a, b, _| {
            let holds = a != 0;
            let store = holds.then_some((p.wrapping_add(4), 32, b));
            (holds, store.into_iter().collect())
        }),
        ("m_strh_post", |p, a, b, c| {
            let holds = a >= b;
            let mut stores = Vec::new();
            if holds {
                stores.push((p, 16, c & 0xffff));
            }
            stores.push((p.wrapping_add(if holds { 12 } else { 4 }), 32, b));
            (holds, stores)
        }),
        ("m_ite", |p, a, b, c| {
            let holds = a as i32 > b as i32;
            let store = if holds {
                (p, 32, c)
            } else {
                (p.wrapping_add(4), 32, b)
            };
            (holds, vec![store])
        }),
        ("m_itte", |p, a, b, c| {
            let holds = a > b;
            let (store, value) = if holds {
                ((p, 32, c), c.wrapping_add(1))
            } else {
                ((p.wrapping_add(4), 32, b), c)
            };
            (holds, vec![store, (p.wrapping_add(8), 32, value)])
        }),
        ("m_itet", |p, a, b, c| {
            let holds = a as i32 >= b as i32;
            let stores = if holds {
                vec![(p, 32, c), (p.wrapping_add(8), 32, a)]
            } else {
                vec![(p.wrapping_add(4), 8, b & 0xff)]
            };
            (holds, stores)
        }),
        // The last slot is on the flags the slot before it wrote.
        ("m_flags", |p, a, b, c| {
            let mut stores = Vec::new();
            if a != 0 && b != c {
                stores.push((p, 32, b));
            }
            stores.push((p.wrapping_add(4), 32, c));
            (a != 0, stores)
        }),
        ("m_two", |p, a, b, c| {
            let holds = (a as i32) < b as i32;
            let at = |offset| p.wrapping_add(offset);
            let stores = if holds {
                vec![(p, 32, c), (at(4), 32, a), (at(12), 32, c.wrapping_add(1))]
            } else {
                vec![(at(8), 32, b), (at(12), 32, c)]
            };
            (holds, stores)
        }),
        ("m_strd", |p, a, b, c| {
            let holds = a != 0;
            let stores = if holds {
                vec![(p.wrapping_add(8), 32, b), (p.wrapping_add(12), 32, c)]
            } else {
                Vec::new()
            };
            (holds, stores)
        }),
    ]);
}

/// A load stands behind a branch: a select would read memory at the null
/// pointer of `m_ldr_null`.
#[test]
fn a_load_in_a_slot_is_behind_a_branch() {
    for name in ["m_ldr", "m_ldr_null", "m_vfp"] {
        let (ir, output) = decompile(&graph_in(FORMS, name), profile::current());
        let text = output.decompilation.text();
        assert!(ir.blocks.len() >= 3, "{name}: {text}");
        assert_eq!((ir.partial_count, ir.opaque_count), (0, 0), "{name}");
        assert!(!text.contains("__select"), "{name}: {text}");
        assert_eq!(check_traces(name, &ir, &output), 6, "{name}");
    }
}

/// A call under a condition is one, on the path where the condition holds.
#[test]
fn a_call_in_a_slot_is_behind_a_branch() {
    let (ir, output) = decompile(&graph_in(FORMS, "c_bl"), profile::current());
    let text = output.decompilation.text();
    let call = "if (arm_r1 != 0) sub_10088(";
    assert!(text.contains(call) && !text.contains("__opaque"), "{text}");
    // As with every call without its callee, the summary is what is open.
    assert_eq!((ir.partial_count, ir.opaque_count), (1, 0), "{text}");
    assert_eq!(check_traces("c_bl", &ir, &output), 6);
    let calls = |ir: &FunctionIr| {
        let trace = eval::run_ir(ir, 1, 64).unwrap();
        let is_call = |event: &&Event| matches!(event, Event::Call { .. });
        trace.events.iter().filter(is_call).count()
    };
    assert_eq!((calls(&ir), calls(&with_r1_zero(&ir))), (1, 0), "{text}");
}

/// Slots on one condition and its inverse ask it once, also in two blocks.
#[test]
fn slots_on_one_condition_share_a_branch() {
    for name in ["m_ite", "m_itte", "m_itet", "m_two"] {
        let (ir, _) = decompile(&graph_in(FORMS, name), profile::current());
        let branches = ir
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .flat_map(|instruction| &instruction.effects)
            .filter(|effect| matches!(effect, Effect::Arm32Branch { .. }))
            .count();
        assert_eq!(branches, 1, "{name}");
    }
}

#[test]
fn returns_in_the_last_slot_are_whole() {
    assert_whole(&RETURNS);
}

#[test]
fn a_return_in_a_slot_ends_only_its_own_path() {
    assert_stores(&[
        ("t_bx", |p, a, b, _| {
            let holds = a == 0;
            let store = (!holds).then_some((p, 32, b));
            (holds, store.into_iter().collect())
        }),
        ("t_store_bx", |p, a, b, c| {
            let holds = (a as i32) < b as i32;
            let store = if holds {
                (p, 32, c)
            } else {
                (p.wrapping_add(4), 32, b)
            };
            (holds, vec![store])
        }),
    ]);
}

/// The equal return that the graph names may be the whole of another function,
/// which a jump there would call.
#[test]
fn a_return_behind_a_store_in_a_slot_is_no_jump() {
    let (ir, _) = decompile(&graph_in(FORMS, "t_store_bx"), profile::current());
    let effects = |block: &IrBlock| -> Vec<Effect> {
        let instructions = block.instructions.iter();
        instructions.flat_map(|one| one.effects.clone()).collect()
    };
    let is_jump = |effect: &Effect| matches!(effect, Effect::Branch { .. });
    assert!(!ir.blocks.iter().flat_map(effects).any(|one| is_jump(&one)));
    let own = ir.blocks.iter().find(|block| {
        matches!(
            effects(block)[..],
            [Effect::Write { .. }, Effect::Arm32Return { .. }]
        )
    });
    assert!(own.unwrap().successors.is_empty());
}

/// Nothing of that other function is left in this one.
#[test]
fn a_return_borrowed_from_another_function_goes() {
    assert_whole(&["t_far"]);
    let graph = graph_in(FORMS, "t_far");
    // cmp r1, #0; itt ne; strne r2, [r0]; bxne lr; str r3, [r0]; bx r2
    let borrowed = graph.entry + 12;
    assert!(graph.blocks.iter().any(|block| block.start == borrowed));
    let (ir, _) = decompile(&graph, profile::current());
    assert!(ir.blocks.iter().all(|block| block.start != borrowed));
}

/// GCC sets bit 0 of a label's address for `goto *p`, and the code there is
/// this function's.
#[test]
fn a_branch_to_a_label_is_no_tail_call_of_a_whole_text() {
    for (name, whole) in [("b_label", false), ("b_label_far", false), ("b_bit", true)] {
        let (ir, output) = decompile(&graph_in(FORMS, name), profile::current());
        let text = output.decompilation.text();
        assert_eq!(ir.partial_count, usize::from(!whole), "{name}: {text}");
        let status = output.decompilation.status;
        let complete = status == DecompilationStatus::Complete;
        assert_eq!(complete, whole, "{name}: {text}");
    }
}

/// `bx r2` with the return address and the stack of the entry is a tail call,
/// as in A32 code, also behind a return under a condition.
#[test]
fn a_branch_through_a_register_is_a_tail_call_only_from_the_entry_frame() {
    for name in ["b_tail", "b_guarded"] {
        let graph = graph_in(FORMS, name);
        let (ir, output) = decompile(&graph, profile::current());
        let text = output.decompilation.text();
        assert!(text.contains("/* tail call */"), "{name}: {text}");
        assert!(!text.contains("__opaque"), "{name}: {text}");
        let status = output.decompilation.status;
        assert_eq!(status, DecompilationStatus::Complete, "{name}: {text}");
        assert_eq!(check_traces(name, &ir, &output), 6, "{name}");
        check_citations(name, &output);
        let (_, before) = decompile(&graph, profile::arm32_outputs_027());
        let status = before.decompilation.status;
        assert_eq!(status, DecompilationStatus::Partial, "{name}");
    }
    let (_, output) = decompile(&graph_in(FORMS, "b_frame"), profile::current());
    let text = output.decompilation.text();
    assert!(!text.contains("tail call"), "{text}");
    let status = output.decompilation.status;
    assert_eq!(status, DecompilationStatus::Partial, "{text}");
}

/// A text of 0.2.7 keeps its profile, without bit 89, and its words: ARM32
/// graphs took no such bit then.
#[test]
fn the_profile_of_027_keeps_its_partial_text() {
    let mut found = Vec::new();
    for name in REGISTERS.iter().chain(&MEMORY).chain(&RETURNS) {
        let graph = graph_in(FORMS, name);
        let (_, now) = decompile(&graph, profile::current());
        let (_, before) = decompile(&graph, profile::arm32_outputs_027());
        assert_eq!(now.profile.id ^ before.profile.id, 1 << 89, "{name}");
        assert!(!before.profile.has_thumb_predicated_effects(), "{name}");
        let whole = before.decompilation.status == DecompilationStatus::Complete;
        if whole {
            found.push(*name);
            assert_eq!(now.decompilation.text(), before.decompilation.text());
        }
    }
    assert_eq!(found, WHOLE_IN_027);
    // What the release prints for it.
    let (_, before) = decompile(&graph_in(FORMS, "m_str"), profile::arm32_outputs_027());
    let text = before.decompilation.text();
    let line = r#"__opaque("Thumb IT predicated instruction effects are unsupported", memory);"#;
    assert!(text.contains(line) && !text.contains("if ("), "{text}");
}
