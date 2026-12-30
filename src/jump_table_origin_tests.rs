//! Tests of dispatches whose jump or table base takes a value made elsewhere,
//! from code to text.

use super::forms::{Form, patched};
use super::forms_tests::{is_a_switch, is_no_table, read_cases, text};
use super::tests::{RODATA, TEXT, analyzed, build_elf_of, facts_of, image_of, rows};
use super::{OPEN_ROWS, Reading, SAVED_BASE, SAVED_DESTINATION, origin_forms as forms};
use crate::analysis::{AnalysisProfile, FunctionGraph};
use crate::jump_table::JumpTableEvidence;

const KEPT: &str =
    "r12 keeps its value across a call, as the System V AMD64 calling convention requires";

/// Other bytes at an address of a form, and what they are.
type Patch<'a> = (&'a str, u64, &'a [u8]);

fn is_a_switch_with(form: &Form, patches: &[Patch], assumptions: &[&str]) -> anyhow::Result<()> {
    for &(name, at, bytes) in patches {
        let code = &patched(form, at, bytes);
        is_a_switch(name, &Form { code, ..*form }, assumptions)?;
    }
    Ok(())
}

fn is_no_table_with(form: &Form, patches: &[Patch]) -> anyhow::Result<()> {
    for &(name, at, bytes) in patches {
        let code = &patched(form, at, bytes);
        is_no_table(name, &Form { code, ..*form })?;
    }
    Ok(())
}

/// A row of the table leads back to the jump, and only the graph with the rows
/// in it shows that way.
#[test]
fn a_case_brings_the_address_back_to_the_jump() -> anyhow::Result<()> {
    let slot = &[SAVED_DESTINATION];
    is_a_switch("again", &forms::ENTERED_AGAIN, slot)?;
    is_a_switch("notrack", &forms::ENTERED_AGAIN_NOTRACK, slot)?;
    is_a_switch("kept", &forms::ENTERED_AGAIN_KEPT, &[KEPT])?;
    let copied = &forms::ENTERED_AGAIN_UNCHANGED;
    is_a_switch("copied", copied, &[])?;
    // The other encoding of `mov rsi, rdx`.
    is_a_switch_with(copied, &[("other", 0x40_101c, &[0x48, 0x8b, 0xf2])], &[])
}

/// The jump goes where a stack slot says.
#[test]
fn a_jump_through_a_stack_slot_takes_the_sum_stored_there() -> anyhow::Result<()> {
    let assumptions = &[SAVED_DESTINATION, OPEN_ROWS];
    is_a_switch("slot", &forms::IN_SLOT, assumptions)?;
    is_a_switch("notrack", &forms::IN_SLOT_NOTRACK, assumptions)?;
    // The FS and GS segments start elsewhere.
    is_no_table_with(
        &forms::IN_SLOT_NOTRACK,
        &[("fs", 0x40_1040, &[0x64]), ("gs", 0x40_1040, &[0x65])],
    )?;
    is_no_table("stack pointer", &forms::IN_STACK_SLOT)?;
    // Also without the call, which may write below the frame.
    let call = ("no call", 0x40_102b, &[0x90; 5][..]);
    is_no_table_with(&forms::IN_STACK_SLOT, &[call])?;
    // jmp [rbp+rcx*8-0x20]
    let code = &patched(&forms::IN_SLOT, 0x40_103f, &[0xff, 0x64, 0xcd, 0xe0]);
    let jump = 0x40_103f;
    is_no_table(
        "indexed",
        &Form {
            code,
            jump,
            ..forms::IN_SLOT
        },
    )?;
    is_no_table_with(
        &forms::IN_SLOT,
        &[
            // mov [rbp-0x20], rcx
            ("stored again", 0x40_1038, &[0x48, 0x89, 0x4d, 0xe0]),
            ("lea rdi, [rbp-0x20]", 0x40_1038, &[0x48, 0x8d, 0x7d, 0xe0]),
            // jmp [rbp-0x18] and jmp [rbp-0x1c]
            ("other slot", 0x40_1042, &[0xe8]),
            ("half", 0x40_1042, &[0xe4]),
            // jmp [rcx-0x20]
            ("no slot", 0x40_1041, &[0x61]),
        ],
    )
}

/// Every path must bring the one sum.
#[test]
fn a_path_with_another_address_refuses_the_table() -> anyhow::Result<()> {
    is_no_table("one path", &forms::SUM_ON_ONE_PATH)?;
    is_no_table("two sums", &forms::TWO_SUMS)?;
    let entry = &forms::ENTRY_AGAIN;
    is_no_table("from the entry", entry)?;
    is_a_switch_with(entry, &[("no other path", 0x40_1002, &[0x90; 2])], &[])?;
    is_no_table("way back called", &forms::ENTERED_BY_CALL)?;
    is_no_table("called behind the sum", &forms::CALLED_BEHIND_SUM)?;
    let nops = [0x90; 4];
    is_no_table_with(
        &forms::ENTERED_AGAIN,
        &[
            ("left by the call", 0x40_1040, &nops),
            // mov esi, [rbp-0x48]; nop
            ("half read", 0x40_1040, &[0x8b, 0x75, 0xb8, 0x90]),
            // mov rsi, [rdi-0x48]
            ("no slot", 0x40_1040, &[0x48, 0x8b, 0x77, 0xb8]),
            ("not saved", 0x40_102f, &nops),
            // inc rsi
            ("changed", 0x40_1044, &[0x48, 0xff, 0xc6]),
            // mov esi, esi
            ("half", 0x40_1044, &[0x89, 0xf6]),
            // mov rsi, [rsp+0x18] and mov [rsp+0x18], rsi over the call
            (
                "stack pointer",
                0x40_102f,
                &[
                    0x48, 0x89, 0x74, 0x24, 0x18, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0x90, 0xe8,
                    0x2d, 0, 0, 0, 0x48, 0x8b, 0x74, 0x24, 0x18,
                ],
            ),
        ],
    )?;
    // xor esi, esi and mov esi, esi between the sum and the jump.
    is_no_table_with(
        &forms::ENTERED_AGAIN_NOTRACK,
        &[
            ("set behind the sum", 0x40_101d, &[0x31, 0xf6]),
            ("halved behind the sum", 0x40_101d, &[0x89, 0xf6]),
        ],
    )?;
    // pop r12 in place of the change of the selector's register.
    is_no_table_with(
        &forms::ENTERED_AGAIN_KEPT,
        &[("no longer kept", 0x40_102c, &[0x41, 0x5c])],
    )
}

/// Nothing changes the base, the row or their sum between the steps of a
/// dispatch in one block.
#[test]
fn a_register_set_between_the_steps_refuses_the_table() -> anyhow::Result<()> {
    let form = &forms::IN_ONE_BLOCK;
    is_a_switch("steps", form, &[])?;
    let (base, row, sum) = (0x40_100a, 0x40_1011, 0x40_1017);
    is_no_table_with(
        form,
        &[
            ("xor ecx, ecx before the row", base, &[0x31, 0xc9]),
            ("xor edx, edx before the sum", row, &[0x31, 0xd2]),
            ("xor ecx, ecx before the sum", row, &[0x31, 0xc9]),
            ("xor edx, edx behind the sum", sum, &[0x31, 0xd2]),
        ],
    )?;
    is_a_switch_with(
        form,
        &[
            ("xor edx, edx before the row", base, &[0x31, 0xd2]),
            ("xor esi, esi before the sum", row, &[0x31, 0xf6]),
            ("xor ecx, ecx behind the sum", sum, &[0x31, 0xc9]),
        ],
        &[],
    )
}

/// The slot is not followed where a pointer to it may exist, or something
/// writes to it.
#[test]
fn a_slot_that_other_code_can_reach_refuses_the_table() -> anyhow::Result<()> {
    let form = &forms::ENTERED_AGAIN;
    let (saved, elsewhere) = (0x40_1033, 0x40_1050);
    is_no_table_with(
        form,
        &[
            ("lea rdi, [rbp-0x48]", saved, &[0x48, 0x8d, 0x7d, 0xb8]),
            ("lea rdi, [rbp-0x41]", saved, &[0x48, 0x8d, 0x7d, 0xbf]),
            // Also where no path to the jump leads through it.
            ("lea rdi, [rbp-0x44]", elsewhere, &[0x48, 0x8d, 0x7d, 0xbc]),
            ("lea rdi, [rbp+rcx]", saved, &[0x48, 0x8d, 0x7c, 0x0d, 0xe8]),
            (
                "lea rdi, [rsp+0x18]",
                saved,
                &[0x48, 0x8d, 0x7c, 0x24, 0x18],
            ),
            ("mov rdi, rbp", saved, &[0x48, 0x89, 0xef]),
            ("mov rdi, rbp, other", saved, &[0x48, 0x8b, 0xfd]),
            ("mov rdi, rsp", saved, &[0x48, 0x89, 0xe7]),
            ("push rsp", elsewhere, &[0x54]),
            ("mov [rdi], rbp", saved, &[0x48, 0x89, 0x2f]),
            ("mov [rbp-0x48], eax", saved, &[0x89, 0x45, 0xb8]),
            ("mov [rbp-0x44], eax", saved, &[0x89, 0x45, 0xbc]),
            ("mov [rbp-0x4c], rax", saved, &[0x48, 0x89, 0x45, 0xb4]),
            ("mov [rbp-0x41], al", saved, &[0x88, 0x45, 0xbf]),
            ("mov [rsp+0x18], eax", saved, &[0x89, 0x44, 0x24, 0x18]),
            ("mov [rbp+rcx], eax", saved, &[0x89, 0x44, 0x0d, 0xe8]),
            ("mov rbp, rdi", saved, &[0x48, 0x89, 0xfd]),
            ("lea rdi, [rax+rbp]", saved, &[0x48, 0x8d, 0x3c, 0x28]),
            ("mov [rax+rbp], ecx", saved, &[0x89, 0x0c, 0x28]),
            // The same slot, named before the frame is made.
            (
                "lea rdi, [rsp-0x50]",
                0x40_1000,
                &[0x48, 0x8d, 0x7c, 0x24, 0xb0],
            ),
            // In a case that goes on to another one.
            ("sub rsp, 8 elsewhere", 0x40_1063, &[0x48, 0x83, 0xec, 0x08]),
            // In a case that goes on to another one.
            ("mov rbp, rdi elsewhere", 0x40_1063, &[0x48, 0x89, 0xfd]),
            ("sub rsp, 8", saved, &[0x48, 0x83, 0xec, 0x08]),
            // sub rsp, 0x38: the slot lies below the stack pointer.
            ("below", 0x40_1010, &[0x38]),
        ],
    )?;
    let slot = &[SAVED_DESTINATION];
    is_a_switch_with(
        form,
        &[
            ("lea rdi, [rbp-0x40]", saved, &[0x48, 0x8d, 0x7d, 0xc0]),
            ("lea rdi, [rbp-0x49]", saved, &[0x48, 0x8d, 0x7d, 0xb7]),
            (
                "lea rdi, [rsp+0x20]",
                saved,
                &[0x48, 0x8d, 0x7c, 0x24, 0x20],
            ),
            ("mov [rbp-0x40], eax", saved, &[0x89, 0x45, 0xc0]),
            ("mov [rbp-0x4c], eax", saved, &[0x89, 0x45, 0xb4]),
            ("mov [rsp], eax", saved, &[0x89, 0x04, 0x24]),
            ("mov [rdi], eax", saved, &[0x89, 0x07]),
            // Where the function is left.
            ("mov rbp, rdi", elsewhere, &[0x48, 0x89, 0xfd]),
        ],
        slot,
    )?;
    // A case that goes back to the entry, and one that goes back behind it.
    let twice = &forms::FRAME_SET_AGAIN;
    is_no_table("frame set again", twice)?;
    is_a_switch_with(twice, &[("frame kept", 0x40_102a, &[0xde])], slot)?;
    // Without `mov rbp, rsp` the register holds what the caller left there.
    is_no_table_with(form, &[("no frame", 0x40_1009, &[0x90; 3])])
}

/// The block of the jump copies the table's address from a stack slot or a
/// register that other blocks set.
#[test]
fn a_base_copied_in_front_of_the_row_is_followed() -> anyhow::Result<()> {
    let saved = &[SAVED_BASE];
    let slot = &forms::BASE_FROM_SLOT;
    is_a_switch("slot", slot, saved)?;
    is_a_switch("stack slot", &forms::BASE_FROM_STACK_SLOT, saved)?;
    is_a_switch("over a call", &forms::BASE_FROM_SLOT_OVER_CALL, saved)?;
    is_a_switch("copied", &forms::BASE_COPIED, &[])?;
    // The other encoding of `mov rcx, rax`.
    let other = ("other", 0x40_1016, &[0x48, 0x8b, 0xc8][..]);
    is_a_switch_with(&forms::BASE_COPIED, &[other], &[])?;
    let call = &forms::BASE_FROM_STACK_SLOT_OVER_CALL;
    is_no_table("stack slot over a call", call)?;
    let nops = [0x90; 4];
    // sub esp, 8
    let half = (
        "half of the stack pointer",
        0x40_1009,
        &[0x83, 0xec, 0x08][..],
    );
    is_no_table_with(&forms::BASE_FROM_STACK_SLOT, &[half])?;
    let grows = &forms::BASE_BEFORE_THE_STACK_GROWS;
    is_no_table("the stack grows", grows)?;
    is_a_switch_with(grows, &[("it does not", 0x40_1015, &nops)], saved)?;
    is_no_table_with(
        slot,
        &[
            ("two tables", 0x40_1023, &[0xdd]),
            ("two tables, other way", 0x40_1014, &[0xec]),
            // Behind the frame, where no longer the caller's is saved.
            ("push rbp", 0x40_1009, &[0x55]),
            ("one path", 0x40_1018, &nops),
            ("half", 0x40_1027, &[0x89, 0x45, 0xe0, 0x90]),
            ("lea rdi, [rbp-0x20]", 0x40_1009, &[0x48, 0x8d, 0x7d, 0xe0]),
            // mov rcx, [rdi-0x20]
            ("no slot", 0x40_102b, &[0x48, 0x8b, 0x4f, 0xe0]),
        ],
    )
}

/// The switch shows the selector as it was when the sum was made, though the
/// code changes its register before the jump takes the sum again.
#[test]
fn the_switch_shows_the_selector_the_row_was_read_with() -> anyhow::Result<()> {
    let again = &forms::ENTERED_AGAIN;
    // Case 2 returns the changed register: mov eax, ebx.
    let code = &patched(again, 0x40_1058, &[0x89, 0xd8, 0x90, 0x90, 0x90]);
    let used = &Form { code, ..*again };
    for (name, form, index) in [
        ("again", again, "rdi & 3"),
        ("changed one used", used, "rdi & 3"),
        ("slot", &forms::IN_SLOT, "var_18"),
    ] {
        let (graph, _) = read_cases(name, form)?;
        let (text, _) = text(&graph);
        let selector = text
            .split_once("switch (")
            .and_then(|(_, rest)| rest.split_once(')'))
            .unwrap_or_else(|| panic!("{name}: {text}"))
            .0;
        let set: Vec<_> = text
            .lines()
            .filter_map(|line| line.split_once(" = "))
            .filter(|(to, _)| to.split_whitespace().last() == Some(selector))
            .collect();
        assert!(
            matches!(set[..], [(_, from)] if from.contains(index)),
            "{name}: {set:?} {text}"
        );
    }
    Ok(())
}

/// A sum of the same table in another block belongs to no jump.
#[test]
fn a_sum_in_another_block_does_not_hide_the_selector() -> anyhow::Result<()> {
    let form = &forms::IN_SLOT_BESIDE_ANOTHER_BLOCK;
    is_a_switch("another block", form, &[SAVED_DESTINATION, OPEN_ROWS])
}

/// Two sums of the block fit the table and the text cannot tell which of them
/// the slot holds: the rows stay, the jump is shown as it is.
#[test]
fn a_second_sum_in_the_block_leaves_the_jump_without_a_switch() -> anyhow::Result<()> {
    let form = &forms::IN_SLOT_BESIDE_ANOTHER;
    let (graph, table) = read_cases("beside", form)?;
    assert_eq!(table.map(|table| table.entries.len()), Some(4));
    let (text, _) = text(&graph);
    assert!(text.contains("__jump_indirect("), "{text}");
    assert!(!text.contains("switch ("), "{text}");
    Ok(())
}

/// How the selector was computed does not matter to the dispatch.
#[test]
fn a_long_computation_of_the_selector_does_not_hide_it() -> anyhow::Result<()> {
    let form = &forms::IN_SLOT_LONG_SELECTOR;
    is_a_switch("long selector", form, &[SAVED_DESTINATION, OPEN_ROWS])
}

/// The switch is on the sum that takes in the instruction the evidence names.
/// A sum the text understands is not taken for one it does not.
#[test]
fn a_sum_without_the_instruction_of_the_evidence_gives_no_switch() -> anyhow::Result<()> {
    let (mut graph, _) = read_cases("named", &forms::IN_SLOT)?;
    assert!(text(&graph).0.contains("switch ("));
    // mov ebx, esi
    evidence(&mut graph).guard_address = 0x40_1009;
    let (text, _) = text(&graph);
    assert!(text.contains("__jump_indirect("), "{text}");
    assert!(!text.contains("switch ("), "{text}");
    Ok(())
}

/// Within one block only a table whose jump read its address from a stack
/// slot is taken for the sum of the block.
#[test]
fn a_dispatch_in_one_block_needs_the_statement_about_the_slot() -> anyhow::Result<()> {
    let mut code = forms::FRAME_SET_AGAIN.code.to_vec();
    // The case goes back behind the frame.
    code[0x2a] = 0xde;
    let form = Form {
        code: &code,
        ..forms::FRAME_SET_AGAIN
    };
    let (mut graph, _) = read_cases("one block", &form)?;
    assert!(text(&graph).0.contains("switch ("));
    evidence(&mut graph).assumptions.clear();
    let (text, _) = text(&graph);
    assert!(text.contains("__jump_indirect("), "{text}");
    assert!(!text.contains("switch ("), "{text}");
    Ok(())
}

fn evidence(graph: &mut FunctionGraph) -> &mut JumpTableEvidence {
    let mut records = graph.blocks.iter_mut().flat_map(|b| &mut b.instructions);
    let table = records.find_map(|record| record.jump_table.as_mut());
    table.expect("a table")
}

/// A block on the way that nothing in the graph leads to: what enters it is
/// not known.
#[test]
fn a_block_without_a_way_in_refuses_the_table() -> anyhow::Result<()> {
    let form = &forms::IN_SLOT;
    let (mut graph, table) = read_cases("way in", form)?;
    assert!(table.is_some());
    let mut rodata = rows(RODATA, form.cases);
    rodata.extend(rows(RODATA, &[0x40_8000]));
    let image = image_of(
        &build_elf_of(form.code, &[(TEXT, form.size)], &rodata),
        "way in",
    )?;
    let read = |graph: &FunctionGraph| {
        let facts = facts_of(&image, graph);
        Reading::new().first(1).read(&image, graph, &facts).len()
    };
    assert_eq!(read(&graph), 1);
    // The row that leads back to the jump is gone, its block is not.
    for block in &mut graph.blocks {
        block.successors.retain(|next| *next != form.cases[1]);
    }
    assert_eq!(read(&graph), 0);
    Ok(())
}

/// Results of earlier releases keep the jumps they left open.
#[test]
fn an_older_profile_reads_none_of_these_tables() -> anyhow::Result<()> {
    for (name, form) in [
        ("again", &forms::ENTERED_AGAIN),
        ("slot", &forms::IN_SLOT),
        ("base", &forms::BASE_FROM_SLOT),
    ] {
        assert!(read_cases(name, form)?.1.is_some(), "{name}");
        let mut rodata = rows(RODATA, form.cases);
        rodata.extend(rows(RODATA, &[0x40_8000]));
        let image = build_elf_of(form.code, &[(TEXT, form.size)], &rodata);
        let old = AnalysisProfile::PreOutputs027;
        assert!(
            analyzed(&image, form.jump, old, name)?.1.is_none(),
            "{name}"
        );
    }
    Ok(())
}
