//! Tests of guards that compare the stack slot from which the index was loaded
//! before, from code to text.

use super::forms::{Form, patched};
use super::forms_tests::{is_a_switch, is_no_table, jumps_read, read_cases, text};
use super::guard_copy_forms::{FRAME, STACK};
use super::tests::{RODATA, TEXT, analyzed, build_elf_of, rows};
use super::{INDEX_FROM_SLOT, OPEN_ROWS, Reading};
use crate::analysis::AnalysisProfile;

/// Places of [`FRAME`] for other instructions.
const BEFORE_LOAD: u64 = 0x40_1009;
const LOAD: u64 = 0x40_100b;
const ONE_PATH: u64 = 0x40_101b;
const BOTH_PATHS: u64 = 0x40_1027;
const GUARD: u64 = 0x40_1032;
const BEHIND_GUARD: u64 = 0x40_1038;
const IN_CASE: u64 = 0x40_1060;

/// What a value kept in RBX over a call takes for granted.
const RBX_KEPT: &str =
    "rbx keeps its value across a call, as the System V AMD64 calling convention requires";

/// Other bytes at an address of a form, and what they are.
type Patch<'a> = (&'a str, u64, &'a [u8]);

fn accepts(form: &Form, patches: &[Patch]) -> anyhow::Result<()> {
    for &(name, at, bytes) in patches {
        let code = &patched(form, at, bytes);
        is_a_switch(name, &Form { code, ..*form }, &[INDEX_FROM_SLOT])?;
    }
    Ok(())
}

fn refuses(form: &Form, patches: &[Patch]) -> anyhow::Result<()> {
    for &(name, at, bytes) in patches {
        let code = &patched(form, at, bytes);
        is_no_table(name, &Form { code, ..*form })?;
    }
    Ok(())
}

#[test]
fn a_guard_of_the_slot_the_index_was_loaded_from_proves_the_rows() -> anyhow::Result<()> {
    is_a_switch("frame", &FRAME, &[INDEX_FROM_SLOT])?;
    is_a_switch("stack", &STACK, &[INDEX_FROM_SLOT])?;
    // The switch is on what the guard compares.
    let (graph, _) = read_cases("text", &FRAME)?;
    let (text, _) = text(&graph);
    assert!(text.contains("case 3:"), "{text}");
    assert!(!text.contains("case 4:"), "{text}");
    // One row more than the table has leads nowhere.
    refuses(&FRAME, &[("more rows", GUARD, &[0x83, 0x7d, 0x18, 0x04])])
}

/// x86 has two encodings of a move between registers.
#[test]
fn the_index_is_followed_through_both_encodings_of_a_move() -> anyhow::Result<()> {
    accepts(&FRAME, &[("mov rcx, rax", 0x40_103c, &[0x48, 0x8b, 0xc8])])?;
    accepts(&STACK, &[("mov rbx, rax", 0x40_100d, &[0x48, 0x8b, 0xd8])])
}

#[test]
fn a_write_to_the_slot_on_one_path_refuses_the_table() -> anyhow::Result<()> {
    // The write and `cmp edi, 2` in place of `test edi, 2`.
    let on_both = |at| [0x89, 0x45, at, 0x83, 0xff, 0x02];
    refuses(
        &FRAME,
        &[
            ("mov [rbp+0x18], eax", ONE_PATH, &[0x89, 0x45, 0x18]),
            ("on both", BOTH_PATHS, &on_both(0x18)),
        ],
    )?;
    accepts(
        &FRAME,
        &[
            ("mov [rbp+0x20], eax", ONE_PATH, &[0x89, 0x45, 0x20]),
            ("on both", BOTH_PATHS, &on_both(0x20)),
        ],
    )
}

#[test]
fn a_write_to_a_part_of_the_slot_refuses_the_table() -> anyhow::Result<()> {
    refuses(
        &FRAME,
        &[
            ("mov [rbp+0x16], eax", ONE_PATH, &[0x89, 0x45, 0x16]),
            ("mov [rbp+0x1b], al", ONE_PATH, &[0x88, 0x45, 0x1b]),
            ("movups [rbp+0x10]", ONE_PATH, &[0x0f, 0x11, 0x45, 0x10]),
            // It may write any slot.
            (
                "mov [rbp+rax*4+0x18], eax",
                ONE_PATH,
                &[0x89, 0x44, 0x85, 0x18],
            ),
        ],
    )?;
    accepts(
        &FRAME,
        &[
            ("mov [rbp+0x14], eax", ONE_PATH, &[0x89, 0x45, 0x14]),
            ("mov [rbp+0x20], al", ONE_PATH, &[0x88, 0x45, 0x20]),
            ("movups [rbp+0x20]", ONE_PATH, &[0x0f, 0x11, 0x45, 0x20]),
            (
                "mov [rdi+rax*4+0x18], eax",
                ONE_PATH,
                &[0x89, 0x44, 0x87, 0x18],
            ),
        ],
    )
}

/// The rows lead to a case that writes the slot and goes back to the guard,
/// which only the graph with the rows in it shows.
#[test]
fn a_case_that_writes_the_slot_refuses_the_table() -> anyhow::Result<()> {
    refuses(
        &FRAME,
        &[
            ("mov [rbp+0x18], eax", IN_CASE, &[0x89, 0x45, 0x18]),
            // The slot is loaded again behind the write, the index is older.
            (
                "mov esi, [rbp+0x18] behind it",
                IN_CASE,
                &[0x89, 0x45, 0x18, 0x8b, 0x75, 0x18],
            ),
        ],
    )?;
    accepts(
        &FRAME,
        &[
            ("mov [rbp+0x20], eax", IN_CASE, &[0x89, 0x45, 0x20]),
            (
                "mov esi, [rbp+0x18] behind it",
                IN_CASE,
                &[0x89, 0x45, 0x20, 0x8b, 0x75, 0x18],
            ),
        ],
    )
}

/// A write through a pointer can change the slot only when the function made
/// a pointer to it.
#[test]
fn a_slot_whose_address_is_taken_refuses_the_table() -> anyhow::Result<()> {
    let lea = |at| [0x48, 0x8d, 0x45, at, 0xe8, 0x58, 0x00, 0x00, 0x00];
    refuses(
        &FRAME,
        &[
            ("lea rax, [rbp+0x18]; call g", ONE_PATH, &lea(0x18)),
            // The slot may be a field of what the pointer is to.
            ("lea rax, [rbp+0x10]; call g", ONE_PATH, &lea(0x10)),
        ],
    )?;
    // mov rdi, rbp; mov [rdi+0x18], eax
    let copied = [0x48, 0x89, 0xef, 0x89, 0x47, 0x18];
    // mov rdi, rbx; mov [rdi+0x18], eax
    let other = [0x48, 0x89, 0xdf, 0x89, 0x47, 0x18];
    refuses(
        &FRAME,
        &[("the frame pointer is copied", ONE_PATH, &copied)],
    )?;
    accepts(
        &FRAME,
        &[
            ("lea rax, [rbp+0x20]; call g", ONE_PATH, &lea(0x20)),
            ("another pointer", ONE_PATH, &other),
        ],
    )
}

/// The slot that holds the index may be a field too. Here it lies above the
/// compared one.
#[test]
fn a_pointer_below_the_slot_of_the_index_refuses_the_table() -> anyhow::Result<()> {
    let form = |pointer: u8| {
        // mov [rbp+0x28], rsi and mov rax, [rbp+0x28]
        let code = patched(&FRAME, 0x40_100f, &[0x48, 0x89, 0x75, 0x28]);
        let load = [0x48, 0x8b, 0x45, 0x28];
        let code = patched(
            &Form {
                code: &code,
                ..FRAME
            },
            BEHIND_GUARD,
            &load,
        );
        // lea rax, [rbp+pointer]; call g
        let call = [0x48, 0x8d, 0x45, pointer, 0xe8, 0x58, 0x00, 0x00, 0x00];
        patched(
            &Form {
                code: &code,
                ..FRAME
            },
            ONE_PATH,
            &call,
        )
    };
    let code = &form(0x20);
    is_no_table("below", &Form { code, ..FRAME })?;
    let code = &form(0x30);
    is_a_switch("above", &Form { code, ..FRAME }, &[INDEX_FROM_SLOT])?;
    // RBX has the index already where the guard is.
    let before = |pointer| {
        // je 401026
        let code = patched(
            &Form {
                code: &form(pointer),
                ..FRAME
            },
            0x40_101a,
            &[0x0b],
        );
        // mov rbx, [rbp+0x28]; cmp edi, 2
        let load = [0x48, 0x8b, 0x5d, 0x28, 0x83, 0xff, 0x02];
        let code = patched(
            &Form {
                code: &code,
                ..FRAME
            },
            0x40_1026,
            &load,
        );
        // mov rax, rbx
        let copy = [0x48, 0x89, 0xd8, 0x90];
        patched(
            &Form {
                code: &code,
                ..FRAME
            },
            BEHIND_GUARD,
            &copy,
        )
    };
    let code = &before(0x20);
    is_no_table("below, read before", &Form { code, ..FRAME })?;
    let code = &before(0x30);
    is_a_switch(
        "above, read before",
        &Form { code, ..FRAME },
        &[INDEX_FROM_SLOT],
    )?;
    // The slot is written and read behind the guard.
    let behind = |pointer| {
        // mov rbx, rsi
        let code = patched(
            &Form {
                code: &form(pointer),
                ..FRAME
            },
            0x40_100f,
            &[0x48, 0x89, 0xf3, 0x90],
        );
        // mov [rbp+0x28], rbx; mov rcx, [rbp+0x28]
        let copy = [0x48, 0x89, 0x5d, 0x28, 0x48, 0x8b, 0x4d, 0x28];
        patched(
            &Form {
                code: &code,
                ..FRAME
            },
            BEHIND_GUARD,
            &copy,
        )
    };
    let code = &behind(0x20);
    is_no_table("below, behind the guard", &Form { code, ..FRAME })?;
    let code = &behind(0x30);
    is_a_switch(
        "above, behind the guard",
        &Form { code, ..FRAME },
        &[RBX_KEPT, INDEX_FROM_SLOT],
    )
}

#[test]
fn an_index_of_two_origins_refuses_the_table() -> anyhow::Result<()> {
    refuses(
        &FRAME,
        &[
            ("mov [rbp-0x20], rcx", ONE_PATH, &[0x48, 0x89, 0x4d, 0xe0]),
            // Another load of the same slot.
            (
                "mov ecx, [rbp+0x18]; mov [rbp-0x20], rcx",
                ONE_PATH,
                &[0x8b, 0x4d, 0x18, 0x48, 0x89, 0x4d, 0xe0],
            ),
        ],
    )?;
    accepts(
        &FRAME,
        &[
            ("mov [rbp-0x28], rcx", ONE_PATH, &[0x48, 0x89, 0x4d, 0xd8]),
            (
                "mov ecx, [rbp+0x18]; mov [rbp-0x28], rcx",
                ONE_PATH,
                &[0x8b, 0x4d, 0x18, 0x48, 0x89, 0x4d, 0xd8],
            ),
        ],
    )
}

/// The guard has the unsigned value of 32 bits, so the index must be that
/// value extended with zeroes.
#[test]
fn a_load_that_is_not_zero_extended_from_32_bits_refuses_the_table() -> anyhow::Result<()> {
    refuses(
        &FRAME,
        &[
            ("movsxd rsi, [rbp+0x18]", LOAD, &[0x48, 0x63, 0x75, 0x18]),
            ("mov rsi, [rbp+0x18]", LOAD, &[0x48, 0x8b, 0x75, 0x18]),
            ("movzx esi, byte", LOAD, &[0x0f, 0xb6, 0x75, 0x18]),
            ("mov esi, [rbp+0x1c]", LOAD, &[0x8b, 0x75, 0x1c, 0x90]),
            ("mov esi, [rbp+rax+0x18]", LOAD, &[0x8b, 0x74, 0x05, 0x18]),
            ("mov esi, fs:[rbp+0x18]", LOAD, &[0x64, 0x8b, 0x75, 0x18]),
        ],
    )?;
    accepts(
        &FRAME,
        &[("mov esi, [rbp+0x18]", LOAD, &[0x90, 0x8b, 0x75, 0x18])],
    )
}

#[test]
fn a_guard_of_another_width_or_side_refuses_the_table() -> anyhow::Result<()> {
    let before = GUARD - 1;
    refuses(
        &FRAME,
        &[
            ("cmp byte", GUARD, &[0x80, 0x7d, 0x18, 0x03]),
            ("cmp word", before, &[0x66, 0x83, 0x7d, 0x18, 0x03]),
            ("cmp qword", before, &[0x48, 0x83, 0x7d, 0x18, 0x03]),
            ("cmp [rbp+0x1c]", GUARD, &[0x83, 0x7d, 0x1c, 0x03]),
            ("jb", GUARD + 4, &[0x72]),
            // Four values pass, the highest ones.
            ("cmp -4; jb", GUARD, &[0x83, 0x7d, 0x18, 0xfc, 0x72]),
            // It writes the slot, and the case brings that to the guard.
            ("sub", GUARD, &[0x83, 0x6d, 0x18, 0x03]),
        ],
    )?;
    accepts(
        &FRAME,
        &[
            // cmp dword [rbp+0x18], 4; jae
            ("jae", GUARD, &[0x83, 0x7d, 0x18, 0x04, 0x73]),
        ],
    )?;
    // A signed comparison lets negative values pass and is no guard: the
    // table is read to where it seems to end.
    let code = &patched(&FRAME, GUARD + 4, &[0x7f]);
    is_a_switch("jg", &Form { code, ..FRAME }, &[OPEN_ROWS])
}

#[test]
fn a_call_refuses_a_slot_named_from_the_stack_pointer() -> anyhow::Result<()> {
    // call g
    refuses(
        &STACK,
        &[("call", 0x40_1014, &[0xe8, 0x3f, 0x00, 0x00, 0x00])],
    )?;
    // mov [rsp+0x10], eax
    accepts(&STACK, &[("no call", 0x40_1014, &[0x89, 0x44, 0x24, 0x10])])?;
    accepts(
        &FRAME,
        &[("call", ONE_PATH, &[0xe8, 0x5c, 0x00, 0x00, 0x00])],
    )
}

/// The index waits in RBX, and in R8, which a call may change.
#[test]
fn a_register_keeps_the_index_over_a_call_if_the_callee_must() -> anyhow::Result<()> {
    let call = [0xe8, 0x5c, 0x00, 0x00, 0x00];
    let form = |to: [u8; 4], from: [u8; 4]| {
        let code = patched(&FRAME, 0x40_100f, &to);
        let code = patched(
            &Form {
                code: &code,
                ..FRAME
            },
            BEHIND_GUARD,
            &from,
        );
        patched(
            &Form {
                code: &code,
                ..FRAME
            },
            ONE_PATH,
            &call,
        )
    };
    // mov rbx, rsi and mov rax, rbx
    let code = &form([0x48, 0x89, 0xf3, 0x90], [0x48, 0x89, 0xd8, 0x90]);
    is_a_switch("rbx", &Form { code, ..FRAME }, &[RBX_KEPT, INDEX_FROM_SLOT])?;
    // mov r8, rsi and mov rax, r8
    let code = &form([0x49, 0x89, 0xf0, 0x90], [0x4c, 0x89, 0xc0, 0x90]);
    is_no_table("r8", &Form { code, ..FRAME })
}

/// Every way to the jump passes the load and then the guard.
#[test]
fn a_way_around_the_load_or_the_guard_refuses_the_table() -> anyhow::Result<()> {
    refuses(
        &FRAME,
        &[
            // je to the block of the guard
            ("around the load", BEFORE_LOAD, &[0x74, 0x1c]),
            // je to the block behind the guard
            ("around the guard", BEFORE_LOAD, &[0x74, 0x2d]),
            // ja to the block behind the guard
            ("both edges", GUARD + 4, &[0x77, 0x00]),
            // jmp from the default to the block behind the guard
            ("from the default", 0x40_1051, &[0xeb, 0xe5]),
            // call of the block behind the guard
            ("called", ONE_PATH, &[0xe8, 0x18, 0x00, 0x00, 0x00]),
            // call of the instruction behind the load
            ("behind the load", ONE_PATH, &[0xe8, 0xef, 0xff, 0xff, 0xff]),
            // call of the branch behind the comparison
            ("branch called", ONE_PATH, &[0xe8, 0x16, 0x00, 0x00, 0x00]),
            // call of the block of the guard
            ("guard called", ONE_PATH, &[0xe8, 0x07, 0x00, 0x00, 0x00]),
        ],
    )?;
    // je to the default
    accepts(&FRAME, &[("around both", BEFORE_LOAD, &[0x74, 0x46])])
}

/// What was not checked for want of work is not taken as checked.
#[test]
fn a_guarded_copy_is_refused_wherever_the_work_ends() -> anyhow::Result<()> {
    for form in [&FRAME, &STACK] {
        let (found, spent) = jumps_read(form, Reading::new().first(8))?;
        assert_eq!(found, [form.jump]);
        for left in 0..spent {
            let mut less = Reading {
                left: Some(left),
                ..Reading::new()
            };
            let (found, _) = jumps_read(form, less.first(8))?;
            assert!(found.is_empty(), "{:#x}: {left} of {spent}", form.jump);
        }
    }
    Ok(())
}

#[test]
fn an_older_profile_reads_no_table_by_a_guarded_copy() -> anyhow::Result<()> {
    for (name, form) in [("frame", &FRAME), ("stack", &STACK)] {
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
