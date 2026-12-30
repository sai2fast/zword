//! Tests of tables of distances whose row number stays in a register over a
//! call before the dispatch, from code to text.

use super::super::values::MAX_WORK;
use super::calls_forms as forms;
use super::forms::{Form, patched};
use super::forms_tests::{is_a_switch, is_no_table, text};
use super::tests::facts_of;
use super::tests::{RODATA, TEXT, analyzed, build_elf_of, image_of, rows, targets};
use super::{OPEN_ROWS, Reading};
use crate::analysis::{AnalysisProfile, FunctionGraph};
use crate::image::Image;

/// An address no function covers.
const NOWHERE: u64 = 0x40_8000;

/// A `nop` as long as the call of a form, in place of it.
const NO_CALL: &[u8] = &[0x0f, 0x1f, 0x44, 0x00, 0x00];

const RBX_KEPT: &str =
    "rbx keeps its value across a call, as the System V AMD64 calling convention requires";

const R12_KEPT: &str =
    "r12 keeps its value across a call, as the System V AMD64 calling convention requires";

/// The cases of the third table of `SWITCH_IN_THE_LATER_ROW`.
const LATER: &[u64] = &[0x40_1071, 0x40_1078];

/// The image of `form`, with a row behind its cases that leads nowhere.
fn elf(form: &Form) -> Vec<u8> {
    let mut table = rows(RODATA, form.cases);
    table.extend(rows(RODATA, &[NOWHERE]));
    build_elf_of(form.code, &[(TEXT, form.size)], &table)
}

/// The image of `form` and its graph without the table.
fn unread(name: &str, form: &Form) -> anyhow::Result<(Image, FunctionGraph)> {
    let image = elf(form);
    let (graph, table) = analyzed(&image, form.jump, AnalysisProfile::PreOutputs027, name)?;
    assert!(table.is_none(), "{name}, 0.2.6");
    Ok((image_of(&image, name)?, graph))
}

/// The jumps whose tables are read from `graph` with this much work, and what
/// that took.
fn read_with(image: &Image, graph: &FunctionGraph, work: usize) -> (Vec<u64>, usize) {
    let mut reading = Reading::new();
    reading.left = Some(work);
    let found = reading.first(8).read(image, graph, &facts_of(image, graph));
    let jumps = found.iter().map(|table| table.jump_address).collect();
    (jumps, work - reading.left.unwrap_or(0))
}

/// Has the instruction at `address` recorded as a call of Go code.
fn mark_go_call(graph: &mut FunctionGraph, address: u64) {
    let call = graph
        .blocks
        .iter_mut()
        .flat_map(|block| &mut block.instructions)
        .find(|record| record.address == address)
        .expect("the instruction");
    call.go_call = Some(Box::new(crate::analysis::GoCallEvidence {
        layout: crate::go_pclntab::GoPclnLayout::Go120,
        caller_entry: TEXT,
        caller_table_entry_file_offset: 0,
        callee: None,
        stack_callee: None,
        abi: None,
    }));
}

/// The guard bounds the index where the convention keeps its register, and the
/// evidence says that this is taken for granted. The base can be kept too.
#[test]
fn a_guard_before_a_call_proves_the_rows() -> anyhow::Result<()> {
    is_a_switch("index", &forms::INDEX_KEPT, &[RBX_KEPT])?;
    is_a_switch("both", &forms::BASE_AND_INDEX_KEPT, &[R12_KEPT, RBX_KEPT])?;
    // Without the call nothing is taken for granted.
    let code = &patched(&forms::INDEX_KEPT, 0x40_1008, NO_CALL);
    let free = &Form {
        code,
        ..forms::INDEX_KEPT
    };
    is_a_switch("free", free, &[])?;
    for (profile, name) in [
        (AnalysisProfile::PreOutputs027, "of-026"),
        (AnalysisProfile::PreOutputs026, "of-025"),
        (AnalysisProfile::PreUnguardedTables, "of-v186"),
    ] {
        let form = &forms::INDEX_KEPT;
        let (_, table) = analyzed(&elf(form), form.jump, profile, name)?;
        assert!(table.is_none(), "{name}");
    }
    Ok(())
}

/// A call may change any other register, and the stack slot that holds the
/// index: it can be a field of an object the callee has the address of.
#[test]
fn an_index_a_call_may_change_has_no_bound() -> anyhow::Result<()> {
    is_no_table("esi", &forms::CHANGED_BY_CALL)?;
    is_no_table("slot", &forms::SPILLED_OVER_CALL)?;
    is_no_table("changed", &forms::CHANGED_AFTER_CALL)
}

/// A comparison of more values than the table has rows does not give it fewer.
#[test]
fn a_wider_guard_before_a_call_refuses_the_table() -> anyhow::Result<()> {
    let form = &forms::INDEX_KEPT;
    let code = &patched(form, 0x40_1005, &[5]);
    is_no_table("wider", &Form { code, ..*form })
}

/// Go code keeps no register over a call.
#[test]
fn go_calls_keep_no_index() -> anyhow::Result<()> {
    let form = &forms::INDEX_KEPT;
    let (image, mut graph) = unread("go", form)?;
    assert_eq!(read_with(&image, &graph, MAX_WORK).0, [form.jump]);
    mark_go_call(&mut graph, 0x40_1008);
    assert!(read_with(&image, &graph, MAX_WORK).0.is_empty());
    Ok(())
}

/// With less work than the table takes it is not read.
#[test]
fn the_second_walk_is_paid_from_the_same_bound() -> anyhow::Result<()> {
    let form = &forms::INDEX_KEPT;
    let (image, graph) = unread("work", form)?;
    let (found, spent) = read_with(&image, &graph, MAX_WORK);
    assert_eq!(found, [form.jump]);
    for less in 0..spent {
        let found = read_with(&image, &graph, less).0;
        assert!(found.is_empty(), "{less}");
    }
    Ok(())
}

/// A case can come back behind the call with an index no guard bounds. The
/// table then has the rows up to its end, whose number nothing proves, as it
/// has without the call.
#[test]
fn a_case_that_comes_back_behind_the_call_takes_the_proof_away() -> anyhow::Result<()> {
    let form = &forms::BACK_BEHIND_CALL;
    is_a_switch("back", form, &[OPEN_ROWS])?;
    let code = &patched(form, 0x40_1008, NO_CALL);
    is_a_switch("free", &Form { code, ..*form }, &[OPEN_ROWS])
}

/// The guard proves four rows as long as the case of another table that comes
/// back behind it is not known. With it the table has five. It is not lost for
/// having been read with four, and what the fifth row leads to is read too.
#[test]
fn a_table_gets_the_rows_that_a_later_path_needs() -> anyhow::Result<()> {
    for (name, form, tables) in [
        ("another", &forms::BACK_FROM_ANOTHER_TABLE, 2),
        ("later", &forms::SWITCH_IN_THE_LATER_ROW, 3),
    ] {
        let mut data = rows(RODATA, form.cases);
        data.extend(rows(RODATA, &[NOWHERE]));
        data.resize(0x20, 0);
        data.extend(rows(RODATA + 0x20, &[0x40_103c, 0x40_1038]));
        data.extend(rows(RODATA + 0x20, &[NOWHERE]));
        data.resize(0x30, 0);
        data.extend(rows(RODATA + 0x30, LATER));
        let free = patched(form, 0x40_100c, NO_CALL);
        for (code, call) in [(form.code, "call"), (&free, "none")] {
            let image = build_elf_of(code, &[(TEXT, form.size)], &data);
            let label = format!("{name}-{call}");
            let (graph, table) = analyzed(&image, form.jump, AnalysisProfile::Current, &label)?;
            let table = table.unwrap_or_else(|| panic!("{label}: no table"));
            assert_eq!(targets(&table), form.cases, "{label}");
            assert_eq!(table.assumptions, [OPEN_ROWS], "{label}");
            let (text, _) = text(&graph);
            assert_eq!(text.matches("switch (").count(), tables, "{text}");
            assert!(!text.contains("__jump_indirect"), "{text}");
        }
    }
    Ok(())
}
