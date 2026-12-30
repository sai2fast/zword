//! Tests of the forms the unguarded reader reads and of the jumps that leave
//! a function, from code to text.

use super::forms::{self, Form, long_neighbour, patched};
use super::tests::{
    CASES, RODATA, ROOMY, TEXT, analyzed, analyzed_within, build_elf_of, image_of, masked_code,
    rows, targets,
};
use super::{OPEN_ROWS, RELOADED_SELECTOR, SAVED_BASE};
use crate::analysis::{AnalysisProfile, FunctionGraph, Limits};
use crate::decompile::{DecompilationStatus, pipeline};
use crate::jump_table::JumpTableEvidence;
use crate::x86_code_scan::lea_targets;

/// An address no function covers: the row that ends a table.
const NOWHERE: u64 = 0x40_8000;

fn read(
    name: &str,
    form: &Form,
    rodata: &[u8],
) -> anyhow::Result<(FunctionGraph, Option<JumpTableEvidence>)> {
    let image = build_elf_of(form.code, &[(TEXT, form.size)], rodata);
    analyzed(&image, form.jump, AnalysisProfile::Current, name)
}

/// The function of `form` with a table of its cases and a row behind them
/// that leads nowhere.
pub(super) fn read_cases(
    name: &str,
    form: &Form,
) -> anyhow::Result<(FunctionGraph, Option<JumpTableEvidence>)> {
    let mut table = rows(RODATA, form.cases);
    table.extend(rows(RODATA, &[NOWHERE]));
    read(name, form, &table)
}

pub(super) fn text(graph: &FunctionGraph) -> (String, DecompilationStatus) {
    let document = pipeline::run(graph, &pipeline::Context::current()).decompilation;
    (document.text(), document.status)
}

/// The table is read with its four cases, with exactly these assumptions, and
/// shown as a switch. Without an assumption the function is complete.
pub(super) fn is_a_switch(name: &str, form: &Form, assumptions: &[&str]) -> anyhow::Result<()> {
    let (graph, table) = read_cases(name, form)?;
    let table = table.unwrap_or_else(|| panic!("{name}: no table"));
    assert_eq!(targets(&table), form.cases, "{name}");
    assert_eq!(table.assumptions, assumptions, "{name}");
    let (text, status) = text(&graph);
    assert!(text.contains("switch ("), "{name}: {text}");
    assert!(!text.contains("__jump_indirect"), "{name}: {text}");
    let complete = status == DecompilationStatus::Complete;
    assert_eq!(complete, assumptions.is_empty(), "{name}: {text}");
    Ok(())
}

pub(super) fn is_no_table(name: &str, form: &Form) -> anyhow::Result<()> {
    let (graph, table) = read_cases(name, form)?;
    assert!(table.is_none(), "{name}");
    let (text, status) = text(&graph);
    assert!(text.contains("__jump_indirect("), "{name}: {text}");
    assert_eq!(status, DecompilationStatus::Partial, "{name}: {text}");
    Ok(())
}

/// [`is_no_table`] of `form` with `bytes` in place of as many at `at`.
fn is_no_table_with(name: &str, form: &Form, at: u64, bytes: &[u8]) -> anyhow::Result<()> {
    let code = &patched(form, at, bytes);
    is_no_table(name, &Form { code, ..*form })
}

/// What bounds the selector is no guard of it, so the table is read to where it
/// seems to end, and the evidence says so.
fn is_an_open_table(name: &str, form: &Form) -> anyhow::Result<()> {
    is_a_switch(name, form, &[OPEN_ROWS])
}

/// Unoptimized code compares the selector and reads it again from its stack
/// slot; optimized code puts other instructions between the comparison and
/// the branch. Another slot is another value.
#[test]
fn a_guard_of_a_copy_of_the_index_proves_the_rows() -> anyhow::Result<()> {
    // The general reader reads this one and words its own assumption.
    let slot = "the frame slot the guard's block stored the selector to holds it when the dispatch \
                reloads it";
    is_a_switch("spilled", &forms::SPILLED, &[slot])?;
    is_a_switch("apart", &forms::APART, &[])?;
    // `mov rax, [rbp-0x18]` in place of the reload from `[rbp-0x10]`.
    is_no_table_with("elsewhere", &forms::SPILLED, 0x40_1011, &[0xe8])?;
    // A store through another pointer may change the slot.
    is_no_table("stored over", &forms::SPILLED_AND_STORED_OVER)?;
    // `mov ax, di` keeps the upper bits of `rax`.
    is_no_table("low half copied", &forms::LOW_HALF_COPIED)?;
    // `test` sets the flags the branch reads.
    is_an_open_table("other flags", &forms::FLAGS_OF_ANOTHER_TEST)
}

/// A guard proves how many rows there are, not that they are read right: a row
/// that leads into an instruction refuses the table.
#[test]
fn a_guarded_row_into_an_instruction_refuses_the_table() -> anyhow::Result<()> {
    let form = &forms::APART;
    for row in 0..form.cases.len() {
        let mut cases = form.cases.to_vec();
        cases[row] += 1;
        let (_, table) = read("inside", form, &rows(RODATA, &cases))?;
        assert!(table.is_none(), "row {row}");
    }
    Ok(())
}

/// The guard bounds what the index is computed from: `x >> 12`, or `x + 4`
/// for the four values below zero.
#[test]
fn a_guard_before_the_index_is_computed_proves_the_rows() -> anyhow::Result<()> {
    is_a_switch("shifted", &forms::SHIFTED, &[])?;
    is_a_switch("from below zero", &forms::FROM_BELOW_ZERO, &[])?;
    // The comparison lets one row more pass, or the added number is one more.
    is_no_table_with("shifted, more rows", &forms::SHIFTED, 0x40_1003, &[0x4f])?;
    is_no_table_with("not from zero", &forms::FROM_BELOW_ZERO, 0x40_1007, &[5])?;
    // The rows are at the other end of what the comparison lets pass.
    is_no_table("high values", &forms::ONLY_HIGH_VALUES)?;
    is_no_table("high values shifted", &forms::SHIFTED_FROM_HIGH_VALUES)?;
    // The comparison reads the low byte and the index has 32 bits.
    is_no_table("byte", &forms::ONLY_ITS_BYTE_COMPARED)?;
    is_no_table("byte shifted", &forms::SHIFTED_BEHIND_ITS_BYTE)?;
    is_no_table("byte added to", &forms::ADDED_BEHIND_ITS_BYTE)
}

/// A 32-bit guard bounds a 64-bit index only where every instruction that
/// sets the index clears its upper half.
#[test]
fn a_guard_of_half_the_index_needs_the_other_half_clear() -> anyhow::Result<()> {
    is_a_switch("cleared", &forms::HALF_CLEARED, &[])?;
    let kept =
        "rbx keeps its value across a call, as the System V AMD64 calling convention requires";
    is_a_switch(
        "cleared over a call",
        &forms::HALF_CLEARED_OVER_CALL,
        &[kept],
    )?;
    // The register is cleared through a copy of another one, in either
    // encoding of the move between them.
    is_a_switch("in a copy", &forms::HALF_CLEARED_IN_A_COPY, &[])?;
    is_a_switch(
        "in a copy, other encoding",
        &forms::HALF_CLEARED_IN_A_COPY_LOADED,
        &[],
    )?;
    // The guard names a copy; the call must keep what it was copied from.
    is_a_switch("copied", &forms::COPIED_BEHIND_CALL, &[kept])?;
    is_a_switch(
        "copied from two",
        &forms::COPIED_FROM_TWO_BEHIND_CALL,
        &[&kept.replace("rbx", "r12"), kept],
    )?;
    is_no_table("half", &forms::HALF)?;
    // `mov rbx, rdi`, and `xor ebx, ebx` on one of the two paths behind it, in
    // place of `mov ebx, edi`.
    let one_path = [0x48, 0x89, 0xfb, 0x85, 0xf6, 0x74, 0x02, 0x31, 0xdb];
    is_no_table_with(
        "cleared on one path",
        &forms::HALF_CLEARED_OVER_CALL,
        0x40_1001,
        &one_path,
    )?;
    // The call overwrites the register that was cleared before it.
    is_no_table("cleared before a call", &forms::HALF_CLEARED_BEFORE_CALL)?;
    // `movzx ebx, dil; nop; cmp bl, 3`: a guard of the low byte needs all
    // above it clear, which `movzx ebx, di` leaves open.
    let form = &forms::HALF_CLEARED;
    let mut byte = [
        0x40, 0x0f, 0xb6, 0xdf, 0x90, 0x90, 0x90, 0x90, 0x90, 0x80, 0xfb, 0x03,
    ];
    let code = &patched(form, 0x40_1001, &byte);
    is_a_switch("byte cleared", &Form { code, ..*form }, &[])?;
    byte[2] = 0xb7;
    is_no_table_with("16 bits cleared, byte", form, 0x40_1001, &byte)
}

/// The prologue lies between an early exit and the dispatch a loop comes
/// back to.
#[test]
fn a_guard_before_the_prologue_proves_the_rows() -> anyhow::Result<()> {
    is_a_switch("prologue", &forms::PROLOGUE_BETWEEN, &[])?;
    // `ja` lets five values pass and `jae` behind it four.
    is_a_switch("two branches", &forms::TWO_BRANCHES_ON_ONE_COMPARE, &[])?;
    // A conditional move on the same comparison keeps no value out.
    is_no_table("conditional move", &forms::MOVE_ON_ONE_COMPARE)?;
    // `ja` lets the values up to 253 pass and `jb` behind it 253 alone.
    is_no_table("both sides", &forms::GUARDS_OF_BOTH_SIDES)
}

/// A guard bounds the selector only where no way leads around it: from the
/// entry of the function, from a call into it, or over an instruction that
/// loads the selector again.
#[test]
fn a_way_around_the_guard_proves_no_rows() -> anyhow::Result<()> {
    is_no_table("entered at the dispatch", &forms::ENTERED_AT_DISPATCH)?;
    is_no_table("entry passes", &forms::ENTRY_PASSES_THE_GUARD)?;
    is_no_table("one path", &forms::GUARD_ON_ONE_PATH)?;
    is_an_open_table("called behind", &forms::CALLED_BEHIND_THE_GUARD)?;
    is_an_open_table("reloaded", &forms::RELOADED_ON_ONE_PATH)
}

/// The guard compares memory and the dispatch reads it again, unless a
/// store between them may have changed it.
#[test]
fn a_guard_of_memory_proves_the_rows_of_its_reload() -> anyhow::Result<()> {
    is_a_switch("loaded", &forms::LOADED, &[RELOADED_SELECTOR])?;
    is_no_table_with("loaded, more rows", &forms::LOADED, 0x40_1002, &[4])?;
    is_no_table("changed", &forms::LOADED_CHANGED)
}

/// The dispatch reads the index from memory a second time, after the value
/// the guard compared was read from there into a register.
#[test]
fn an_index_read_a_second_time_is_taken_for_the_compared_one() -> anyhow::Result<()> {
    is_a_switch("twice", &forms::LOADED_TWICE, &[RELOADED_SELECTOR])?;
    is_a_switch("once", &forms::LOADED_ONCE, &[])?;
    is_a_switch(
        "twice and shifted",
        &forms::LOADED_TWICE_AND_SHIFTED,
        &[RELOADED_SELECTOR],
    )?;
    is_a_switch(
        "stored and loaded",
        &forms::LOADED_BEHIND_STORE,
        &[RELOADED_SELECTOR],
    )?;
    is_a_switch(
        "slot twice",
        &forms::SLOT_LOADED_TWICE,
        &[RELOADED_SELECTOR],
    )?;
    // What the function itself put into its slot.
    is_a_switch("slot once", &forms::SLOT_LOADED_ONCE, &[])
}

#[test]
fn the_sum_of_row_and_base_may_be_a_lea() -> anyhow::Result<()> {
    is_a_switch("lea", &forms::SUM_BY_LEA, &[])
}

/// The table's address is followed through a stack slot and past a path
/// that leaves its register undefined; two addresses are none, nor is one
/// that a path overwrites.
#[test]
fn a_table_base_is_followed_over_all_paths() -> anyhow::Result<()> {
    is_a_switch("slot", &forms::BASE_IN_SLOT, &[SAVED_BASE])?;
    is_a_switch("slot, call", &forms::BASE_IN_SLOT_OVER_CALL, &[SAVED_BASE])?;
    is_a_switch("lost", &forms::BASE_LOST_BEHIND_CALL, &[SAVED_BASE])?;
    is_a_switch("stack slot", &forms::BASE_IN_STACK_SLOT, &[SAVED_BASE])?;
    is_no_table("two bases", &forms::TWO_BASES_IN_SLOT)?;
    // One of them is stored before a call, which leaves the slot as it is.
    is_no_table("two bases, call", &forms::TWO_BASES_IN_STACK_SLOT)?;
    is_no_table("overwritten", &forms::BASE_OVERWRITTEN)?;
    // The other path loads the register from memory the code does not set.
    is_no_table("loaded", &forms::BASE_LOADED_ON_ONE_PATH)
}

/// The compiler puts a copy of a loop's dispatch before the loop, where the
/// state is known.
#[test]
fn a_dispatch_of_a_constant_row_is_a_switch() -> anyhow::Result<()> {
    is_a_switch("constant", &forms::CONSTANT_ROW, &[OPEN_ROWS])
}

/// A case goes back to the dispatch behind its guard, after a guard of its
/// own: the table read with the first guard alone is refuted by that path
/// and read again with both.
#[test]
fn a_case_that_enters_behind_the_guard_leaves_the_table() -> anyhow::Result<()> {
    is_a_switch("entered", &forms::ENTERED_BEHIND_GUARD, &[])
}

/// The function jumps into its neighbour, whose dispatch has its cases
/// there: each table is checked against the function its jump lies in.
#[test]
fn a_dispatch_in_a_neighbour_keeps_its_cases() -> anyhow::Result<()> {
    let form = &forms::INTO_NEIGHBOUR;
    let neighbour = TEXT + form.size;
    let mut rodata = rows(RODATA, form.cases);
    rodata.extend(rows(RODATA, &[NOWHERE]));
    rodata.resize(0x20, 0);
    let cases = [0x40_1047, 0x40_104d];
    rodata.extend(rows(RODATA + 0x20, &[cases[0], cases[1], NOWHERE]));
    let size = form.code.len() as u64 - form.size;
    let image = build_elf_of(form.code, &[(TEXT, form.size), (neighbour, size)], &rodata);
    for (jump, cases) in [(form.jump, form.cases), (0x40_1045, &cases[..])] {
        let (_, table) = analyzed(&image, jump, AnalysisProfile::Current, "neighbour")?;
        let table = table.unwrap_or_else(|| panic!("{jump:#x}: no table"));
        assert_eq!(targets(&table), cases, "{jump:#x}");
    }
    Ok(())
}

/// A case jumps to a function so long that the traversal of both reaches the
/// limit. The table is read without following that jump. Where a branch of the
/// function leads there as well, the limit is reached without that jump too.
#[test]
fn a_table_is_kept_when_only_a_neighbour_reaches_the_limit() -> anyhow::Result<()> {
    for (form, found) in [
        (&forms::CASE_LEAVES_FOR_LONG_FUNCTION, true),
        (&forms::CASE_AND_BRANCH_LEAVE, false),
    ] {
        let code = [form.code, &long_neighbour()].concat();
        let size = code.len() as u64 - form.size;
        let functions = [(TEXT, form.size), (TEXT + form.size, size)];
        let image = build_elf_of(&code, &functions, &rows(RODATA, form.cases));
        // `analyzed` stops at 256 instructions.
        let (graph, table) = analyzed(&image, form.jump, AnalysisProfile::Current, "limit")?;
        assert_eq!(table.is_some(), found, "{:?}", graph.warnings);
    }
    Ok(())
}

/// The limit can hide that a branch of the function itself leads to where one
/// of its jumps leaves. Without that jump's path the branch shows, and the
/// table is not read: the short function may be a part of this one.
#[test]
fn a_branch_behind_the_limit_keeps_a_jump_from_leaving() -> anyhow::Result<()> {
    let form = &forms::LATE_BRANCH_INTO_A_NEIGHBOUR;
    let (branch, short, long) = (0x40_1021, 0x40_1024, 0x40_102a);
    let into_short = form.code[..].to_vec();
    let mut past_it = into_short.clone();
    let at = (branch - TEXT) as usize;
    past_it[at..at + 2].fill(0x90);
    for (mut code, found) in [(into_short, false), (past_it, true)] {
        // `analyzed` stops at 256 instructions.
        code.splice(code.len() - 1.., long_neighbour());
        let functions = [(TEXT, short - TEXT), (short, long - short), (long, 301)];
        let image = build_elf_of(&code, &functions, &rows(RODATA, form.cases));
        let (graph, table) = analyzed(&image, form.jump, AnalysisProfile::Current, "late")?;
        assert_eq!(table.is_some(), found, "{:?}", graph.warnings);
    }
    Ok(())
}

/// The limit can hide a second long function behind the first: the table is
/// read once the graph ends at the jumps to both.
#[test]
fn a_table_is_kept_when_two_neighbours_reach_the_limit() -> anyhow::Result<()> {
    let form = &forms::LATE_BRANCH_INTO_A_NEIGHBOUR;
    let (short, first, second) = (0x40_1024, 0x40_102a, 0x40_102a + 301);
    let mut code = form.code.to_vec();
    // `jmp second` in place of the comparison and the branch behind it.
    code[0x1f] = 0xe9;
    code[0x20..0x24].copy_from_slice(&((second - short) as u32).to_le_bytes());
    code.pop();
    code.extend([long_neighbour(), long_neighbour()].concat());
    let functions = [
        (TEXT, short - TEXT),
        (short, first - short),
        (first, 301),
        (second, 301),
    ];
    let image = build_elf_of(&code, &functions, &rows(RODATA, form.cases));
    let (graph, table) = analyzed(&image, form.jump, AnalysisProfile::Current, "two")?;
    assert!(table.is_some(), "{:?}", graph.warnings);
    Ok(())
}

/// The jumps of a graph share one bound on the work of tracing values, so
/// that a crafted function cannot multiply it by its jumps.
#[test]
fn the_work_of_all_jumps_together_is_bounded() -> anyhow::Result<()> {
    let (graph, table) = read_cases("work", &forms::APART)?;
    assert!(table.is_some());
    let block = graph.blocks.iter().find(|block| block.start == TEXT);
    let mut reading = super::Reading::new();
    // The bound is on the work, whatever the image.
    let image = build_elf_of(forms::APART.code, &[(TEXT, forms::APART.size)], &[]);
    let image = image_of(&image, "work bound")?;
    let mut pass = super::Pass::new(&image, &mut reading);
    let mut reads = 0;
    while pass
        .predecessors(&graph, block.expect("the entry"))
        .is_some()
    {
        reads += 1;
        assert!(reads <= super::super::values::MAX_WORK);
    }
    assert!(pass.spend(0).is_none());
    Ok(())
}

/// [`forms::APART`] twice with one table, the second dispatch behind a
/// branch: two jumps of one function that only this module reads.
const TWO_JUMPS: Form = Form {
    code: &[
        0x85, 0xf6, // 0x401000 test esi,esi
        0x75, 0x36, // 0x401002 jne 40103a
        0x83, 0xff, 0x03, // 0x401004 cmp edi,0x3
        0x89, 0xf8, // 0x401007 mov eax,edi
        0x4c, 0x8d, 0x46, 0x08, // 0x401009 lea r8,[rsi+0x8]
        0x77, 0x10, // 0x40100d ja 40101f
        0x48, 0x8d, 0x0d, 0xea, 0x0f, 0x00, 0x00, // 0x40100f lea rcx,[rip+0xfea]
        0x48, 0x63, 0x14, 0x81, // 0x401016 movsxd rdx,[rcx+rax*4]
        0x48, 0x01, 0xca, // 0x40101a add rdx,rcx
        0xff, 0xe2, // 0x40101d jmp rdx
        0x31, 0xc0, // 0x40101f xor eax,eax
        0xc3, // 0x401021 ret
        0xb8, 0x00, 0x00, 0x00, 0x00, // 0x401022 mov eax,0x0
        0xc3, // 0x401027 ret
        0xb8, 0x01, 0x00, 0x00, 0x00, // 0x401028 mov eax,0x1
        0xc3, // 0x40102d ret
        0xb8, 0x02, 0x00, 0x00, 0x00, // 0x40102e mov eax,0x2
        0xc3, // 0x401033 ret
        0xb8, 0x03, 0x00, 0x00, 0x00, // 0x401034 mov eax,0x3
        0xc3, // 0x401039 ret
        0x83, 0xff, 0x03, // 0x40103a cmp edi,0x3
        0x89, 0xf8, // 0x40103d mov eax,edi
        0x4c, 0x8d, 0x46, 0x08, // 0x40103f lea r8,[rsi+0x8]
        0x77, 0xda, // 0x401043 ja 40101f
        0x48, 0x8d, 0x0d, 0xb4, 0x0f, 0x00, 0x00, // 0x401045 lea rcx,[rip+0xfb4]
        0x48, 0x63, 0x14, 0x81, // 0x40104c movsxd rdx,[rcx+rax*4]
        0x48, 0x01, 0xca, // 0x401050 add rdx,rcx
        0xff, 0xe2, // 0x401053 jmp rdx
    ],
    size: 0x55,
    jump: 0x40101d,
    cases: &[0x401022, 0x401028, 0x40102e, 0x401034],
};

/// The jumps whose tables `reading` gives for the graph of `form`, through
/// the call that serves every form, and the work that took.
pub(super) fn jumps_read(
    form: &Form,
    reading: &mut super::Reading,
) -> anyhow::Result<(Vec<u64>, usize)> {
    let mut table = rows(RODATA, form.cases);
    table.extend(rows(RODATA, &[NOWHERE]));
    let bytes = build_elf_of(form.code, &[(TEXT, form.size)], &table);
    let (graph, _) = analyzed_within(&bytes, form.jump, AnalysisProfile::Current, "read", ROOMY)?;
    let image = image_of(&bytes, "read again")?;
    let before = reading.left;
    let found = crate::jump_table::infer_all(
        &image,
        &graph,
        false,
        crate::jump_table::PeSwitchProfile::Original,
        true.into(),
        crate::jump_table::DispatchForms {
            unoptimized: false,
            masked: false,
            shifted: false,
            legacy_shifted_immediates: false,
            clamped: false,
            unguarded: true,
            macho: false,
            checked_rows: true,
        },
        reading,
    );
    let spent = before.unwrap_or(0) - reading.left.unwrap_or(0);
    Ok((
        found.iter().map(|table| table.jump_address).collect(),
        spent,
    ))
}

/// The jumps of a function share one bound on their work: two that fit it
/// each alone are not both read where it holds only one of them.
#[test]
fn the_jumps_of_a_function_share_one_bound() -> anyhow::Result<()> {
    let both = [0x40101d, 0x401053];
    let (found, spent) = jumps_read(&TWO_JUMPS, super::Reading::new().first(8))?;
    assert_eq!(found, both);
    for jump in both {
        let mut one = super::Reading::new();
        one.left = Some(spent - 1);
        assert_eq!(jumps_read(&TWO_JUMPS, one.of([jump]))?.0, [jump]);
    }
    let mut less = super::Reading {
        left: Some(spent - 1),
        ..super::Reading::new()
    };
    assert_eq!(jumps_read(&TWO_JUMPS, less.first(8))?.0, both[..1]);
    Ok(())
}

/// No more tables are read than wanted: each holds an entry for every row,
/// and a file can have thousands of jumps through one large table.
#[test]
fn no_more_tables_are_read_than_wanted() -> anyhow::Result<()> {
    let mut one = super::Reading::new();
    assert_eq!(jumps_read(&TWO_JUMPS, one.first(1))?.0, [0x40101d]);
    assert!(
        jumps_read(&TWO_JUMPS, super::Reading::new().of([]))?
            .0
            .is_empty()
    );
    Ok(())
}

/// Every row of a table is work, counted before the row is read: once for
/// its entry, and before that for a masked table, whose rows show whether
/// they lead to code.
#[test]
fn the_rows_of_a_table_are_counted_as_work() -> anyhow::Result<()> {
    let guarded = |bound: u8| {
        let mut code = forms::APART.code.to_vec();
        code[2] = bound;
        Form {
            code: code.leak(),
            cases: forms::APART
                .cases
                .repeat((usize::from(bound) + 1) / 4)
                .leak(),
            ..forms::APART
        }
    };
    let masked = |mask: u8| Form {
        code: masked_code([0x83, 0xe0, mask]).leak(),
        size: 0x2d,
        jump: 0x401013,
        cases: CASES.repeat((usize::from(mask) + 1) / 4).leak(),
    };
    for (few, many, rows) in [
        (guarded(0x03), guarded(0x7f), 124),
        (masked(0x03), masked(0x3f), 2 * 60),
    ] {
        let work = |form: &Form| -> anyhow::Result<usize> {
            let (found, spent) = jumps_read(form, super::Reading::new().first(8))?;
            assert_eq!(found, [form.jump]);
            Ok(spent)
        };
        assert_eq!(work(&many)? - work(&few)?, rows);
    }
    Ok(())
}

/// Whatever step uses up the work, the table is refused: what was not
/// checked for want of work is not taken as checked.
#[test]
fn a_table_is_refused_wherever_its_work_ends() -> anyhow::Result<()> {
    let masked = Form {
        code: masked_code([0x83, 0xe0, 0x03]).leak(),
        size: 0x2d,
        jump: 0x401013,
        cases: &CASES,
    };
    for form in [&masked, &forms::APART, &forms::FLAGS_OF_ANOTHER_TEST] {
        let (found, spent) = jumps_read(form, super::Reading::new().first(8))?;
        assert_eq!(found, [form.jump]);
        for left in 0..spent {
            let mut less = super::Reading {
                left: Some(left),
                ..super::Reading::new()
            };
            let (found, _) = jumps_read(form, less.first(8))?;
            assert!(found.is_empty(), "{:#x}: {left} of {spent}", form.jump);
        }
    }
    Ok(())
}

/// Behind the teardown of its frame a function jumps to another one, however
/// it came by the pointer. Without a teardown, a row of a table may be a case.
#[test]
fn a_jump_behind_the_teardown_of_the_frame_is_a_tail_call() -> anyhow::Result<()> {
    for (name, form) in [
        ("row of functions", &forms::ROW_OF_FUNCTIONS),
        ("call result", &forms::CALL_RESULT),
        ("fixed function", &forms::FIXED_FUNCTION),
        ("pushed on one path", &forms::PUSHED_ON_ONE_PATH),
    ] {
        let (graph, _) = read(name, form, &[0; 16])?;
        let (text, status) = text(&graph);
        assert!(text.contains("/* tail call */"), "{name}: {text}");
        assert!(!text.contains("__jump_indirect"), "{name}: {text}");
        assert_eq!(status, DecompilationStatus::Complete, "{name}: {text}");
    }
    for (name, form) in [
        ("no teardown", &forms::ROW_WITHOUT_TEARDOWN),
        ("row and base", &forms::ROW_AND_BASE),
        ("half a pointer", &forms::ROW_OF_HALVES),
        ("address no code has", &forms::ADDRESS_NO_CODE_HAS),
        ("address in the function", &forms::ADDRESS_IN_ITSELF),
        ("table at half a pointer", &forms::TABLE_AT_HALF_A_POINTER),
    ] {
        let (graph, _) = read(name, form, &[0; 16])?;
        stays_a_jump(name, &graph);
    }
    Ok(())
}

/// A function that ends in such a jump says the same of itself in its own run
/// and when a caller reads it, or what its callers show would depend on
/// which came first.
#[test]
fn a_function_ending_in_a_tail_call_answers_its_callers_alike() -> anyhow::Result<()> {
    use crate::decompile::{
        calls::CalleeSource, library_types::BodyReturn, pipeline::signature_both_ways,
        return_uses::UnreadResult,
    };
    /// No caller of the function reads its result, so it returns nothing.
    struct Unread;
    impl CalleeSource for Unread {
        fn unread_result(&self, address: u64) -> Option<std::sync::Arc<UnreadResult>> {
            (address == TEXT).then(|| {
                std::sync::Arc::new(UnreadResult {
                    calls: vec![TEXT + 0x1000],
                    jumps: Vec::new(),
                    float_handed_on: false,
                    reached_calls: Default::default(),
                    vector: None,
                    handed_on: Vec::new(),
                    entered_above: false,
                    entered_from: None,
                    past_switch: false,
                    jumps_in_own_row: Default::default(),
                })
            })
        }
    }
    let (graph, _) = read("row of functions", &forms::ROW_OF_FUNCTIONS, &[0; 16])?;
    let (text, status) = text(&graph);
    assert!(text.contains("/* tail call */"), "{text}");
    assert_eq!(status, DecompilationStatus::Complete, "{text}");
    let answer = signature_both_ways(&graph, &Unread);
    let returns = answer.map(|answer| answer.returns);
    assert_eq!(returns, Some(BodyReturn::Void));
    Ok(())
}

fn stays_a_jump(name: &str, graph: &FunctionGraph) {
    let (text, status) = text(graph);
    assert!(text.contains("__jump_indirect("), "{name}: {text}");
    assert!(!text.contains("/* tail call */"), "{name}: {text}");
    assert_ne!(status, DecompilationStatus::Complete, "{name}: {text}");
}

/// The rows of a table of pointers.
fn pointers(targets: &[u64]) -> Vec<u8> {
    targets.iter().flat_map(|row| row.to_le_bytes()).collect()
}

/// A function whose frame belongs to one path only tears it down in front of
/// its switch as well. The rows are then its own cases.
#[test]
fn a_row_that_may_be_a_case_is_no_tail_call() -> anyhow::Result<()> {
    for (name, form) in [
        ("one table", &forms::ROW_OF_CASES),
        ("two paths", &forms::ROW_OF_CASES_ON_TWO_PATHS),
        ("selected", &forms::ROW_OF_CASES_SELECTED),
        ("in a loop", &forms::ROW_OF_CASES_FOUND_IN_A_LOOP),
    ] {
        let (graph, _) = read(name, form, &pointers(form.cases))?;
        stays_a_jump(name, &graph);
    }
    Ok(())
}

/// The addresses the image stores tell a table of functions from one of
/// cases: only a function whose own code is stored nowhere has no cases there.
#[test]
fn a_row_is_a_function_when_no_case_is_stored() -> anyhow::Result<()> {
    let form = &forms::ROW_OF_FUNCTIONS;
    let inside = form.jump;
    let behind = TEXT + form.size;
    let mut apart = vec![0; 3];
    apart.extend(pointers(&[inside]));
    for (name, rodata, is_call) in [
        ("other function", pointers(&[behind, behind]), true),
        ("the function itself", pointers(&[behind, TEXT]), true),
        ("one case", pointers(&[behind, inside]), false),
        ("case apart from the table", apart, false),
    ] {
        let (graph, _) = read(name, form, &rodata)?;
        if is_call {
            let (text, status) = text(&graph);
            assert!(text.contains("/* tail call */"), "{name}: {text}");
            assert_eq!(status, DecompilationStatus::Complete, "{name}: {text}");
        } else {
            stays_a_jump(name, &graph);
        }
    }
    // The code itself takes the address of a case and may store it.
    let (graph, _) = read("own address", &forms::ROW_BESIDE_OWN_ADDRESS, &[0; 16])?;
    stays_a_jump("own address", &graph);
    // Loaded at another address than linked for, without the relocations
    // that would name what the data holds then.
    let mut moved = build_elf_of(form.code, &[(TEXT, form.size)], &[0; 16]);
    moved[16] = 3; // ET_DYN
    let (graph, _) = analyzed(&moved, form.jump, AnalysisProfile::Current, "moved")?;
    stays_a_jump("moved", &graph);
    Ok(())
}

/// The dynamic section of a file loaded where it was linked can hold packed
/// relocations, and a packed one names a stored address no search finds.
#[test]
fn a_row_is_no_function_beside_packed_relocations() -> anyhow::Result<()> {
    const DT_FLAGS: u64 = 30;
    const DT_RELR: u64 = 36;
    let form = &forms::ROW_OF_FUNCTIONS;
    for (tag, is_call) in [(DT_FLAGS, true), (DT_RELR, false)] {
        // The section of one entry and its end is all the data there is.
        let data = pointers(&[tag, 0, 0, 0]);
        let mut elf = build_elf_of(form.code, &[(TEXT, form.size)], &data);
        // A third program header: the second one again as PT_DYNAMIC.
        elf.copy_within(120..176, 176);
        elf[176] = 2;
        elf[56] = 3;
        let (graph, _) = analyzed(&elf, form.jump, AnalysisProfile::Current, "packed")?;
        if is_call {
            let (text, status) = text(&graph);
            assert!(text.contains("/* tail call */"), "tag {tag}: {text}");
            assert_eq!(status, DecompilationStatus::Complete, "tag {tag}: {text}");
        } else {
            stays_a_jump("packed relocations", &graph);
        }
    }
    Ok(())
}

/// `ROW_OF_FUNCTIONS` in an image the loader moves, whose dynamic section
/// holds `tags` and names one relocation row and the symbol 1.
fn relocated(tags: &[u64], row: &[u64], symbol: &[u64]) -> Vec<u8> {
    const DYNAMIC: u64 = RODATA + 0x40;
    let form = &forms::ROW_OF_FUNCTIONS;
    let mut data = pointers(&[TEXT + form.size; 8]);
    data.extend(pointers(tags));
    let size = 8 * tags.len() as u64;
    data.resize((RELOCATION - RODATA) as usize, 0);
    data.extend(pointers(row));
    data.resize((SYMBOLS - RODATA) as usize + 24, 0);
    data.extend(pointers(symbol));
    let mut elf = build_elf_of(form.code, &[(TEXT, form.size)], &data);
    elf[16] = 3; // ET_DYN
    // A third program header: PT_DYNAMIC, a part of the second one.
    elf.copy_within(120..176, 176);
    elf[176] = 2;
    elf[56] = 3;
    let offset = 0x2000 + DYNAMIC - RODATA;
    let fields = [offset, DYNAMIC, DYNAMIC, size, size];
    elf[184..224].copy_from_slice(&pointers(&fields));
    elf
}

const RELOCATION: u64 = RODATA + 0x100;
const SYMBOLS: u64 = RODATA + 0x140;
const RELA: u64 = 7;
const JMPREL: u64 = 23;

/// The tags of a dynamic section with one relocation row in `table`.
fn one_row_in(table: u64) -> [u64; 10] {
    let size = if table == RELA { 8 } else { 2 };
    [table, RELOCATION, size, 24, 20, 7, 6, SYMBOLS, 0, 0]
}

/// The loader stores the address of a symbol where a relocation names one, and
/// a symbol can lie inside a function. Only what the relocations of a moved
/// image name is stored in it.
#[test]
fn a_row_is_no_function_where_the_loader_stores_a_case() -> anyhow::Result<()> {
    let form = &forms::ROW_OF_FUNCTIONS;
    let inside = form.jump;
    let behind = TEXT + form.size;
    // The table, the type, the symbol and its value, and the addend.
    for (name, table, kind, symbol, value, addend, is_call) in [
        ("relative, behind", RELA, 8, 0, 0, behind, true),
        ("relative, a case", RELA, 8, 0, 0, inside, false),
        ("relative, with a symbol", RELA, 8, 1, behind, inside, false),
        ("wide relative, behind", RELA, 38, 0, 0, behind, true),
        ("wide relative, a case", RELA, 38, 0, 0, inside, false),
        ("symbol behind", RELA, 1, 1, behind, 0, true),
        ("symbol in it", RELA, 1, 1, inside, 0, false),
        ("beside a symbol", RELA, 1, 1, TEXT, inside - TEXT, false),
        ("got slot", RELA, 6, 1, inside, 0, false),
        ("plt slot", JMPREL, 7, 1, inside, 0, false),
        ("plt slot of a function", JMPREL, 7, 1, behind, 0, true),
        ("symbol of another file", RELA, 6, 1, 0, 0, true),
        ("thread offset", RELA, 18, 1, behind, 0, true),
        ("unknown type", RELA, 99, 1, behind, 0, false),
    ] {
        let row = [RODATA, symbol << 32 | kind, addend];
        let elf = relocated(&one_row_in(table), &row, &[0x12 << 32, value, 0]);
        let (graph, _) = analyzed(&elf, form.jump, AnalysisProfile::Current, "loader")?;
        if is_call {
            let (text, _) = text(&graph);
            assert!(text.contains("/* tail call */"), "{name}: {text}");
        } else {
            stays_a_jump(name, &graph);
        }
    }
    Ok(())
}

/// Tables of another layout, more rows than may be read and symbols too far
/// apart leave no answer.
#[test]
fn relocations_that_are_not_read_leave_no_answer() -> anyhow::Result<()> {
    let known = one_row_in(JMPREL);
    let changed = |at: usize, value: u64| {
        let mut tags = known;
        tags[at] = value;
        tags
    };
    let read = |tags: &[u64], symbol: u64, limit: u64| -> anyhow::Result<_> {
        let elf = relocated(tags, &[RODATA, symbol << 32 | 7, 0], &[0, TEXT, 0]);
        Ok(opened("relocated", &elf)?.elf_loader_addresses(limit))
    };
    assert_eq!(read(&known, 1, 1)?, Some(vec![TEXT]));
    assert_eq!(read(&known, 1, 0)?, None);
    assert_eq!(read(&known, 1 << 24, 1)?, None);
    // DT_PLTREL says the rows are of DT_REL.
    assert_eq!(read(&changed(5, 17), 1, 1)?, None);
    // The size, the symbols and the table are missing or elsewhere.
    assert_eq!(read(&changed(2, 30), 1, 1)?, None);
    assert_eq!(read(&changed(6, 30), 1, 1)?, None);
    assert_eq!(read(&changed(1, 0x10_0000), 1, 1)?, None);
    // DT_REL itself, rows of another size, and a table named twice.
    for (tag, value, other) in [(17, 0, true), (9, 16, true), (9, 24, false), (2, 0, true)] {
        let mut tags = vec![tag, value];
        tags.extend(known);
        assert_eq!(read(&tags, 1, 1)?.is_none(), other, "tag {tag}");
    }
    Ok(())
}

/// The decompiler reads in the warnings where the jumps into other functions
/// are. Where they fill the list, none makes room for what the stored
/// addresses say about another jump, which then stays one.
#[test]
fn a_full_list_keeps_the_jumps_into_other_functions() -> anyhow::Result<()> {
    const JUMPS: usize = 130;
    const KEPT: usize = 128;
    let form = &forms::ROW_OF_FUNCTIONS;
    for (jumps, is_call) in [(KEPT - 2, true), (JUMPS, false)] {
        let before = 7 * jumps as u64;
        let size = before + form.size;
        let mut code = Vec::new();
        for jump in 1..=jumps as u64 {
            code.extend([0x74, 0x05, 0xe9]); // je over a jmp past the function
            code.extend(((size - 7 * jump) as u32).to_le_bytes());
        }
        code.extend(form.code);
        // The lea of the table, which has not moved with it.
        let table = before as usize + 0xc;
        code[table..table + 4].copy_from_slice(&(0xff0 - before as u32).to_le_bytes());
        let functions = [(TEXT, size), (TEXT + size, 1)];
        let data = pointers(&[TEXT + size; 2]);
        let elf = build_elf_of(&code, &functions, &data);
        let limits = Limits {
            max_instructions: 1024,
            max_blocks: 512,
        };
        let jump = form.jump + before;
        let profile = AnalysisProfile::Current;
        let (graph, _) = analyzed_within(&elf, jump, profile, "full", limits)?;
        let kept = |prefix: &str| {
            let warnings = graph.warnings.iter();
            warnings.filter(|text| text.starts_with(prefix)).count()
        };
        assert_eq!(kept("tail jump: "), jumps.min(KEPT), "{:?}", graph.warnings);
        assert_eq!(
            kept(crate::stored_code::NO_STORED_CASE_WARNING_PREFIX),
            usize::from(is_call)
        );
        let (text, _) = text(&graph);
        assert_eq!(!text.contains("__jump_indirect("), is_call, "{text}");
        // Sweep v186 keeps the graph without the warning.
        let earlier = AnalysisProfile::PreUnguardedTables;
        let (graph, _) = analyzed_within(&elf, jump, earlier, "full-earlier", limits)?;
        let says =
            |text: &String| text.starts_with(crate::stored_code::NO_STORED_CASE_WARNING_PREFIX);
        assert!(!graph.warnings.iter().any(says), "{:?}", graph.warnings);
    }
    Ok(())
}

fn opened(name: &str, elf: &[u8]) -> anyhow::Result<crate::image::Image> {
    let path = std::env::temp_dir().join(format!("zword-{name}-{}", std::process::id()));
    std::fs::write(&path, elf)?;
    let image = crate::image::Image::open(&path);
    std::fs::remove_file(&path)?;
    image
}

/// The addresses code names are kept once each, however often it names them,
/// and code that names more than the limit has no answer.
#[test]
fn an_address_named_many_times_is_kept_once() -> anyhow::Result<()> {
    const TIMES: u64 = 500;
    let named = [RODATA, RODATA + 8, RODATA + 32];
    let mut code = Vec::new();
    for time in 0..TIMES {
        let after = TEXT + 7 * (time + 1);
        let target = named[(time % 3) as usize];
        code.extend([0x48, 0x8d, 0x05]); // lea rax, [rip + target]
        code.extend(((target - after) as u32).to_le_bytes());
    }
    let size = code.len() as u64;
    let image = opened("named", &build_elf_of(&code, &[(TEXT, size)], &[0; 64]))?;
    let targets = lea_targets(&image, named.len()).unwrap();
    assert_eq!(targets, named);
    assert!(targets.capacity() < TIMES as usize / 2);
    assert_eq!(lea_targets(&image, named.len() - 1), None);
    Ok(())
}

/// A file with more data than the search may read has no answer, not the
/// answer that no case is stored.
#[test]
fn a_search_that_stops_early_finds_nothing_out() -> anyhow::Result<()> {
    let form = &forms::ROW_OF_FUNCTIONS;
    let data = pointers(&[TEXT + form.size]);
    let elf = build_elf_of(form.code, &[(TEXT, form.size)], &data);
    let image = opened("stored-code", &elf)?;
    let all = (form.code.len() + data.len()) as u64;
    assert!(crate::stored_code::scan(&image, all).is_some());
    assert!(crate::stored_code::scan(&image, all - 1).is_none());
    Ok(())
}

/// A dispatch that five guards lead to, behind `loads` loads whose places are
/// all kept while the selector is followed: the work grows with their square.
fn long_dispatch(loads: usize) -> Form<'static> {
    let ways = 5;
    let put = |code: &mut Vec<u8>, opcode: &[u8], to: usize| {
        code.extend(opcode);
        let next = code.len() + 4;
        code.extend((to as i32 - next as i32).to_le_bytes());
    };
    let guards = usize::from(ways) * 9 + 1;
    let dispatch = guards + usize::from(ways) * 10;
    let mut code = Vec::new();
    for way in 0..ways {
        code.extend([0x83, 0xfe, way]); // cmp esi,way
        put(&mut code, &[0x0f, 0x84], guards + usize::from(way) * 10); // je the guard
    }
    code.push(0xc3); // ret
    for _ in 0..ways {
        code.extend([0x83, 0xff, 0x03]); // cmp edi,0x3
        put(&mut code, &[0x0f, 0x86], dispatch); // jbe the dispatch
        code.push(0xc3); // ret
    }
    let places = [0x42, 0x43, 0x46] // rdx, rbx, rsi
        .into_iter()
        .flat_map(|base| (0..=u8::MAX).map(move |at| (base, at)));
    for (base, at) in places.take(loads) {
        code.extend([0x4c, 0x8b, base, at]); // mov r8,[base+at]
    }
    code.extend([0x89, 0xf8]); // mov eax,edi
    put(&mut code, &[0x48, 0x8d, 0x0d], 0x1000); // lea rcx,[the table]
    code.extend([0x48, 0x63, 0x14, 0x81]); // movsxd rdx,[rcx+rax*4]
    code.extend([0x48, 0x01, 0xca]); // add rdx,rcx
    let jump = TEXT + code.len() as u64;
    code.extend([0xff, 0xe2]); // jmp rdx
    let cases: Vec<u64> = (0..4)
        .map(|case| {
            let at = TEXT + code.len() as u64;
            code.extend([0xb8, case, 0, 0, 0, 0xc3]); // mov eax,case; ret
            at
        })
        .collect();
    Form {
        size: code.len() as u64,
        code: code.leak(),
        jump,
        cases: cases.leak(),
    }
}

/// All graphs of a function share one bound on the work. A table whose work
/// is used up before it is confirmed on the last graph is given up, though
/// one graph alone would have shown it, and a warning says so.
#[test]
fn work_used_up_over_the_graphs_of_a_function_leaves_a_warning() -> anyhow::Result<()> {
    let stopped = |graph: &FunctionGraph| {
        graph
            .warnings
            .iter()
            .any(|warning| warning.starts_with("jump-table recovery stopped: "))
    };
    let read = |name: &str, form: &Form| {
        let mut table = rows(RODATA, form.cases);
        table.extend(rows(RODATA, &[NOWHERE]));
        let bytes = build_elf_of(form.code, &[(TEXT, form.size)], &table);
        analyzed_within(&bytes, form.jump, AnalysisProfile::Current, name, ROOMY)
    };
    let (graph, table) = read("short", &long_dispatch(64))?;
    assert!(table.is_some());
    assert!(!stopped(&graph));

    let form = long_dispatch(768);
    let (found, spent) = jumps_read(&form, super::Reading::new().first(8))?;
    assert_eq!(found, [form.jump]);
    assert!(
        spent < super::super::values::MAX_WORK && super::super::values::MAX_WORK < 2 * spent,
        "{spent}"
    );
    let (graph, table) = read("long", &form)?;
    assert!(table.is_none());
    assert!(stopped(&graph), "{:?}", graph.warnings);
    Ok(())
}

/// A stored address inside a compiler-split part may be a case of any
/// function, as the part does not say whose it is, but only of a jump that has
/// the stack pointer where the part has it there.
#[test]
fn a_row_is_no_function_beside_a_stored_address_in_a_split_part() -> anyhow::Result<()> {
    use crate::discovery::unwind_row_tests::elf_with_rows;
    // Behind the unwind data that starts at RODATA, in the same segment.
    const STORED: usize = 0x23f0;
    let form = &forms::ROW_OF_FUNCTIONS;
    let part = TEXT + 0x20;
    let mut code = form.code.to_vec();
    code.resize(0x20, 0x90);
    code.extend([0x90, 0xc9, 0xc3]); // nop; leave; ret
    let rows: [(u64, u64, &[u8]); 2] = [
        (TEXT, TEXT + form.size, &[]),
        // DW_CFA_def_cfa rbp+16: the row starts with the frame in place.
        // DW_CFA_advance_loc 2, DW_CFA_def_cfa rsp+8: behind the `leave`.
        (part, part + 3, &[0x0c, 6, 16, 0x42, 0x0c, 7, 8]),
    ];
    let elf = elf_with_rows(&code, &rows, &[], None);
    assert_eq!(elf[STORED..STORED + 8], [0; 8]);
    for (name, address, is_call) in [
        ("nothing stored", 0, true),
        ("behind the part", part + 3, true),
        ("in the part, with its frame", part + 1, true),
        ("in the part, without a frame", part + 2, false),
    ] {
        let mut elf = elf.clone();
        elf[STORED..STORED + 8].copy_from_slice(&address.to_le_bytes());
        let (graph, _) = analyzed(&elf, form.jump, AnalysisProfile::Current, name)?;
        let warned = graph
            .warnings
            .iter()
            .any(|warning| warning.starts_with(crate::stored_code::NO_STORED_CASE_WARNING_PREFIX));
        assert_eq!(warned, is_call, "{name}: {:?}", graph.warnings);
        if is_call {
            let (text, _) = text(&graph);
            assert!(text.contains("/* tail call */"), "{name}: {text}");
        } else {
            stays_a_jump(name, &graph);
        }
    }
    Ok(())
}
