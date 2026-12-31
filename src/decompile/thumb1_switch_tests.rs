//! The `switch` of ARMv6-M code (`gba_flow::infer_all`, and semantic profile bit
//! 89 of ARM32 graphs) through the pipeline, over
//! `tests/fixtures/thumb1_switch`. Expected values come from `switch.S`, never
//! from zword's output.

use super::arm32_predicated_tests::{decompile, graph_in};
use crate::analysis::{
    AnalysisProfile, AnalysisStatus, FunctionGraph, Limits, analyze_function_with_profile,
};
use crate::arm32::ArmMode;
use crate::decompile::DecompilationStatus;
use crate::decompile::calls::NoCallees;
use crate::decompile::emit::tests::{check_citations, check_traces};
use crate::decompile::eval::{self, Exit};
use crate::decompile::pipeline::{GraphSideInfo, build_options, native};
use crate::decompile::profile;
use crate::image::Image;
use crate::ir::{BinaryOp, Effect, FunctionIr, Location, RegisterSlice, Value};
use crate::jump_table::JumpTableEvidence;
use crate::raw_firmware::{RawFirmwareView, ViewSegment};

const SWITCH: &[u8] = include_bytes!("../../tests/fixtures/thumb1_switch/switch.elf");

/// The functions with a `switch`, the form of its table and its first case.
const SWITCHES: [(&str, &str, u32); 8] = [
    ("s_uqi", "thumb1_case_uqi", 0),
    ("s_sqi", "thumb1_case_sqi", 0),
    ("s_uhi", "thumb1_case_uhi", 0),
    ("s_shi", "thumb1_case_shi", 0),
    ("s_si", "thumb1_case_si", 0),
    ("s_biased", "thumb1_case_uqi", 97),
    ("s_pc", "thumb_absolute_u32", 0),
    ("s_pc_sum", "thumb_absolute_u32", 0),
];

/// What each function returns for its first case plus `x`.
fn returned(x: u32) -> u32 {
    match x {
        0 | 3 => 0x10,
        1 => 0x11,
        2 => 0x12,
        _ => 0x7f,
    }
}

fn table(graph: &FunctionGraph) -> Option<&JumpTableEvidence> {
    let mut tables = graph
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter_map(|record| record.jump_table.as_deref());
    let table = tables.next();
    assert!(tables.next().is_none());
    table
}

/// `ir` with R0 set to `value` in front of its first instruction.
fn with_r0(ir: &FunctionIr, value: Value) -> FunctionIr {
    let mut ir = ir.clone();
    let entry = ir
        .blocks
        .iter_mut()
        .find(|block| block.start == ir.entry)
        .unwrap();
    let mut set = entry.instructions[0].clone();
    set.effects = vec![Effect::Write {
        destination: Location::Register { slice: r0() },
        value,
        zero_extend_upper: false,
    }];
    entry.instructions.insert(0, set);
    ir
}

fn r0() -> RegisterSlice {
    RegisterSlice {
        root: "arm_r0".into(),
        low_bit: 0,
        bits: 32,
    }
}

fn constant(value: u32) -> Value {
    Value::Constant {
        value: value.into(),
        bits: 32,
    }
}

fn binary(op: BinaryOp, left: Value, right: Value) -> Value {
    Value::Binary {
        op,
        left: Box::new(left),
        right: Box::new(right),
        bits: 32,
    }
}

#[test]
fn every_form_of_table_is_read() {
    for (name, encoding, _) in SWITCHES {
        let graph = graph_in(SWITCH, name);
        assert_eq!(graph.status, AnalysisStatus::Complete, "{name}");
        assert!(graph.warnings.is_empty(), "{name}: {:?}", graph.warnings);
        // The routine is no callee: it does not come back behind the call.
        assert!(graph.call_targets.is_empty(), "{name}");
        let table = table(&graph).unwrap_or_else(|| panic!("{name}: no table"));
        assert_eq!(table.encoding, encoding, "{name}");
        let targets = table
            .entries
            .iter()
            .map(|entry| entry.target_address)
            .collect::<Vec<_>>();
        // Each case is two instructions of two bytes.
        let first = targets[0];
        assert_eq!(targets, [first, first + 4, first + 8, first], "{name}");
    }
}

#[test]
fn every_form_is_a_switch_with_the_cases_of_the_source() {
    for (name, _, base) in SWITCHES {
        let graph = graph_in(SWITCH, name);
        let (ir, output) = decompile(&graph, profile::current());
        let text = output.decompilation.text();
        let status = output.decompilation.status;
        assert_eq!(status, DecompilationStatus::Complete, "{name}: {text}");
        assert!(text.contains("switch ("), "{name}: {text}");
        assert!(
            !text.contains("__opaque") && !text.contains("__jump_indirect"),
            "{name}: {text}"
        );
        assert_eq!((ir.partial_count, ir.opaque_count), (0, 0), "{name}");
        assert_eq!(check_traces(name, &ir, &output), 6, "{name}");
        check_citations(name, &output);
        let image = &output.emitted.as_ref().unwrap().tree.image;
        for x in (0..8).chain([0x7fff_ffff, u32::MAX - base]) {
            let ir = with_r0(&ir, constant(base + x));
            let trace = eval::run_ir_with_image(&ir, 1, 64, image).unwrap();
            assert!(matches!(trace.exit, Exit::Return { .. }), "{name} {x}");
            let value = trace.machine.register("arm_r0");
            assert_eq!(value, Some(returned(x).into()), "{name} {x}");
        }
        // No seed is as small as a case: with these the text takes each.
        let small = binary(
            BinaryOp::And,
            Value::Read {
                location: Box::new(Location::Register { slice: r0() }),
            },
            constant(7),
        );
        let ir = with_r0(&ir, binary(BinaryOp::Add, small, constant(base)));
        let output = native(
            ir.clone(),
            GraphSideInfo::for_semantics(&graph, output.profile, &NoCallees),
            output.profile,
            &build_options(output.profile),
            &NoCallees,
        );
        assert!(output.decompilation.text().contains("switch ("), "{name}");
        assert_eq!(check_traces(name, &ir, &output), 6, "{name}");
    }
}

/// GCC writes `bl` where `b` does not reach the end of a long function, which
/// saved LR: the code there gives back a frame that no callee can have made.
#[test]
fn a_jump_further_than_b_reaches_is_no_call() {
    for (name, inputs) in [("far_switch", 0..8), ("far_if", 3..5)] {
        let graph = graph_in(SWITCH, name);
        assert_eq!(graph.status, AnalysisStatus::Complete, "{name}");
        assert!(graph.call_targets.is_empty(), "{name}");
        let (ir, output) = decompile(&graph, profile::current());
        let text = output.decompilation.text();
        let status = output.decompilation.status;
        assert_eq!(status, DecompilationStatus::Complete, "{name}: {text}");
        assert_eq!(text.matches("sub_").count(), 1, "{name}: {text}");
        assert_eq!(check_traces(name, &ir, &output), 6, "{name}");
        let image = &output.emitted.as_ref().unwrap().tree.image;
        for x in inputs {
            let trace = eval::run_ir_with_image(&with_r0(&ir, constant(x)), 1, 64, image).unwrap();
            let value = trace.machine.register("arm_r0");
            let expected = if name == "far_if" && x < 4 {
                0x10
            } else {
                returned(x)
            };
            assert_eq!(value, Some(expected.into()), "{name} {x}");
        }

        // The profile of 0.2.7 has no such jump and says so.
        let (_, before) = decompile(&graph, profile::arm32_outputs_027());
        let status = before.decompilation.status;
        assert_eq!(status, DecompilationStatus::Partial, "{name}");
    }
}

/// The routine is known by its code: a raw view of the same bytes has no names.
#[test]
fn a_raw_view_has_the_same_switches() {
    let elf = Image::open_snapshot_bytes("switch.elf".as_ref(), SWITCH.into()).unwrap();
    let code = elf
        .info
        .segments
        .iter()
        .find(|segment| segment.executable)
        .unwrap();
    let path = std::env::temp_dir().join(format!("zword-thumb1-switch-{}", std::process::id()));
    std::fs::write(&path, SWITCH).unwrap();
    let view = RawFirmwareView {
        version: 1,
        parent_binary_id: "0".repeat(64),
        label: "raw".to_owned(),
        architecture: "arm".to_owned(),
        entry: Some(code.address),
        entry_mode: Some(ArmMode::Thumb),
        base: Some(code.address),
        base_state: "user_supplied".to_owned(),
        base_confidence: "user".to_owned(),
        layout_state: "inferred_layout".to_owned(),
        segments: vec![ViewSegment {
            name: "code".to_owned(),
            address: code.address,
            file_offset: code.file_offset,
            file_size: code.file_size,
            memory_size: code.memory_size,
            executable: true,
            writable: false,
        }],
        entries: Vec::new(),
        abi: None,
        platform: None,
        container: None,
    };
    let raw = Image::open_raw_firmware(&path, &view).unwrap();
    let names = SWITCHES.iter().map(|(name, ..)| *name);
    for name in names.chain(["far_switch"]) {
        let graph = graph_in(SWITCH, name);
        let limits = Limits {
            max_instructions: 4096,
            max_blocks: 512,
        };
        let profile = AnalysisProfile::Current;
        let mode = Some(ArmMode::Thumb);
        let seen = analyze_function_with_profile(&raw, graph.entry, limits, profile, mode).unwrap();
        assert_eq!(seen.status, AnalysisStatus::Complete, "{name}");
        let evidence = |graph| serde_json::to_value(table(graph).unwrap()).unwrap();
        assert_eq!(evidence(&seen), evidence(&graph), "{name}");
        let (_, output) = decompile(&seen, profile::current());
        let text = output.decompilation.text();
        assert!(text.contains("switch ("), "{name}: {text}");
    }
    std::fs::remove_file(&path).unwrap();
}

/// Without a check of R0 as it is at the call, nothing says how long the table
/// is.
#[test]
fn a_table_without_a_check_of_its_selector_is_not_read() {
    for name in ["n_unbounded", "n_other", "n_uxtb", "n_blx"] {
        let graph = graph_in(SWITCH, name);
        assert!(table(&graph).is_none(), "{name}");
        assert_eq!(graph.status, AnalysisStatus::Partial, "{name}");
        let (_, output) = decompile(&graph, profile::current());
        let text = output.decompilation.text();
        assert!(!text.contains("switch ("), "{name}: {text}");
        assert!(text.contains("__unknown_continuation()"), "{name}: {text}");
        let status = output.decompilation.status;
        assert_eq!(status, DecompilationStatus::Partial, "{name}: {text}");
    }
}

#[test]
fn a_call_of_another_function_comes_back() {
    for (name, callee) in [("n_call", "s_uqi"), ("n_far", "far_switch")] {
        let graph = graph_in(SWITCH, name);
        assert_eq!(graph.status, AnalysisStatus::Complete, "{name}");
        assert_eq!(graph.call_targets, [graph_in(SWITCH, callee).entry]);
    }
}

/// A text of 0.2.7 keeps its profile, without bit 89, and leaves the jump open.
#[test]
fn the_profile_of_027_does_not_lift_the_jump() {
    for (name, ..) in SWITCHES {
        let graph = graph_in(SWITCH, name);
        let (ir, before) = decompile(&graph, profile::arm32_outputs_027());
        assert!(!before.profile.has_thumb_predicated_effects(), "{name}");
        assert_eq!(ir.opaque_count, 1, "{name}");
        let text = before.decompilation.text();
        assert!(!text.contains("switch ("), "{name}: {text}");
        let status = before.decompilation.status;
        assert_eq!(status, DecompilationStatus::Partial, "{name}: {text}");
    }
}
