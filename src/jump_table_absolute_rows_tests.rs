//! Tests of dispatches through a table of addresses, from code to text.

use super::super::super::values::MAX_WORK;
use super::super::forms::{Form, patched};
use super::super::guard_copy_forms::STACK;
use super::super::tests::{TEXT, analyzed, build_elf_of, facts_of, image_of, targets};
use super::super::{OPEN_ROWS, RELOADED_SELECTOR, Reading};
use super::forms;
use crate::analysis::{AnalysisProfile, FunctionGraph};
use crate::decompile::{DecompilationStatus, pipeline, profile};
use crate::image::Image;
use crate::jump_table::JumpTableEvidence;

/// An address no function covers.
pub(in super::super) const NOWHERE: u64 = 0x40_8000;

/// A `nop` as long as the call of a form, in place of it.
pub(in super::super) const NO_CALL: &[u8] = &[0x0f, 0x1f, 0x44, 0x00, 0x00];

pub(in super::super) const RBX_KEPT: &str =
    "rbx keeps its value across a call, as the System V AMD64 calling convention requires";

/// An image of `form` whose table has these rows and one behind them that
/// leads nowhere.
fn elf(form: &Form, rows: &[u64]) -> Vec<u8> {
    let rows = rows.iter().chain(&[NOWHERE]);
    let rodata: Vec<u8> = rows.flat_map(|row| row.to_le_bytes()).collect();
    build_elf_of(form.code, &[(TEXT, form.size)], &rodata)
}

fn read(name: &str, form: &Form) -> anyhow::Result<(FunctionGraph, Option<JumpTableEvidence>)> {
    analyzed(
        &elf(form, form.cases),
        form.jump,
        AnalysisProfile::Current,
        name,
    )
}

fn text(graph: &FunctionGraph) -> (String, DecompilationStatus) {
    let document = pipeline::run(graph, &pipeline::Context::current()).decompilation;
    (document.text(), document.status)
}

/// Under the profiles before 0.2.7 the graph ends at the jump, and the text
/// of 0.2.6 prints it as it is.
pub(in super::super) fn earlier_profiles_end_at_the_jump(
    name: &str,
    image: &[u8],
    jump: u64,
) -> anyhow::Result<()> {
    for (profile, release) in [
        (AnalysisProfile::PreOutputs027, "026"),
        (AnalysisProfile::PreOutputs026, "025"),
        (AnalysisProfile::PreOutputs025, "024"),
        (AnalysisProfile::PreUnguardedTables, "v186"),
    ] {
        let name = format!("{name}-{release}");
        let (graph, table) = analyzed(image, jump, profile, &name)?;
        assert!(table.is_none(), "{name}: {table:?}");
        let block = graph
            .blocks
            .iter()
            .find(|block| {
                block
                    .instructions
                    .last()
                    .is_some_and(|last| last.address == jump)
            })
            .unwrap_or_else(|| panic!("{name}: no block ends at the jump"));
        assert!(
            block.successors.is_empty(),
            "{name}: {:?}",
            block.successors
        );
        let context = pipeline::Context::for_profile(profile::before_outputs_027());
        let shown = pipeline::run(&graph, &context).decompilation;
        let text = shown.text();
        assert_eq!(shown.status, DecompilationStatus::Partial, "{name}: {text}");
        assert!(text.contains("__jump_indirect("), "{name}: {text}");
        assert!(!text.contains("switch ("), "{name}: {text}");
    }
    Ok(())
}

/// The table is read with its cases and exactly these assumptions, and shown
/// as a switch with a label for every row.
pub(in super::super) fn is_a_switch(
    name: &str,
    form: &Form,
    assumptions: &[&str],
) -> anyhow::Result<()> {
    let (graph, table) = read(name, form)?;
    let table = table.unwrap_or_else(|| panic!("{name}: no table"));
    assert_eq!(targets(&table), form.cases, "{name}");
    assert_eq!(table.assumptions, assumptions, "{name}");
    assert_eq!(table.encoding, "x86_64_absolute_u64", "{name}");
    let (text, status) = text(&graph);
    assert!(text.contains("switch ("), "{name}: {text}");
    for case in 0..form.cases.len() {
        assert!(text.contains(&format!("case {case}:")), "{name}: {text}");
    }
    assert!(!text.contains("__jump_indirect"), "{name}: {text}");
    let complete = status == DecompilationStatus::Complete;
    assert_eq!(complete, assumptions.is_empty(), "{name}: {text}");
    Ok(())
}

pub(in super::super) fn is_no_table(name: &str, form: &Form) -> anyhow::Result<()> {
    let (graph, table) = read(name, form)?;
    assert!(table.is_none(), "{name}: {table:?}");
    let (text, _) = text(&graph);
    assert!(text.contains("__jump_indirect("), "{name}: {text}");
    Ok(())
}

/// `form` with each of `patches`, some bytes in place of as many at an
/// address, handed to `check`.
pub(in super::super) fn with(
    form: &Form,
    patches: &[(u64, &[u8])],
    check: impl Fn(&Form) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    let mut code = form.code.to_vec();
    for &(at, bytes) in patches {
        code = patched(
            &Form {
                code: &code,
                ..*form
            },
            at,
            bytes,
        );
    }
    check(&Form {
        code: &code,
        ..*form
    })
}

/// A call keeps the registers its convention preserves, so the value the
/// guard bounded is still the index behind it, in the register that was
/// compared or in a copy made before or after the call.
#[test]
fn a_guard_bounds_an_index_a_call_keeps() -> anyhow::Result<()> {
    let kept = &[RBX_KEPT];
    is_a_switch("kept", &forms::KEPT_OVER_CALL, kept)?;
    is_a_switch("behind", &forms::COPIED_BEHIND_CALL, kept)?;
    is_a_switch("before", &forms::COPIED_BEFORE_CALL, kept)?;
    is_a_switch("notrack", &forms::NOTRACK, kept)?;
    // The other encodings of `mov eax, ebx` and `mov ebx, edi`.
    with(
        &forms::COPIED_BEHIND_CALL,
        &[(0x40_100d, &[0x8b, 0xc3])],
        |form| is_a_switch("behind, 8b", form, kept),
    )?;
    with(
        &forms::COPIED_BEFORE_CALL,
        &[(0x40_1006, &[0x8b, 0xdf])],
        |form| is_a_switch("before, 8b", form, kept),
    )?;
    // An indirect call: `call rsi; nop dword [rax]`.
    let indirect: &[u8] = &[0xff, 0xd6, 0x0f, 0x1f, 0x00];
    with(&forms::KEPT_OVER_CALL, &[(0x40_1008, indirect)], |form| {
        is_a_switch("indirect", form, kept)
    })?;
    // Without a call nothing is taken for granted.
    with(&forms::KEPT_OVER_CALL, &[(0x40_1008, NO_CALL)], |form| {
        is_a_switch("no call", form, &[])
    })
}

/// The guard may bound what the index is computed from, before the call or
/// behind it. The evidence names the register that carries the value, not
/// another that lives over the call as well.
#[test]
fn a_guard_bounds_what_the_index_is_computed_from() -> anyhow::Result<()> {
    is_a_switch("computed behind", &forms::COMPUTED_BEHIND_CALL, &[RBX_KEPT])?;
    is_a_switch("computed before", &forms::COMPUTED_BEFORE_CALL, &[RBX_KEPT])
}

/// What a call may write is not the compared value behind it: a register the
/// callee may use, a stack slot and other memory. The same code without the
/// call is a switch.
#[test]
fn an_index_a_call_may_write_has_no_bound() -> anyhow::Result<()> {
    let caller_saved = &forms::INDEX_IN_CALLER_SAVED;
    let copied_by_8b: (u64, &[u8]) = (0x40_100d, &[0x8b, 0xc1]);
    is_no_table("caller-saved", caller_saved)?;
    with(caller_saved, &[copied_by_8b], |form| {
        is_no_table("caller-saved, 8b", form)
    })?;
    with(caller_saved, &[(0x40_1008, NO_CALL)], |form| {
        is_a_switch("caller-saved, no call", form, &[])
    })?;
    with(
        caller_saved,
        &[(0x40_1008, NO_CALL), copied_by_8b],
        |form| is_a_switch("caller-saved, 8b, no call", form, &[]),
    )?;
    // `syscall; nop dword [rax]`: the kernel has a convention of its own.
    let syscall: &[u8] = &[0x0f, 0x05, 0x0f, 0x1f, 0x00];
    with(&forms::KEPT_OVER_CALL, &[(0x40_1008, syscall)], |form| {
        is_no_table("syscall", form)
    })?;

    let spilled = &forms::SPILLED_OVER_CALL;
    is_no_table("spilled", spilled)?;
    with(spilled, &[(0x40_1011, NO_CALL)], |form| {
        is_a_switch("spilled, no call", form, &[])
    })?;
    // The lowest slot, where arguments of the call would lie.
    let lowest: [(u64, &[u8]); 2] = [(0x40_1010, &[0]), (0x40_101a, &[0])];
    with(spilled, &lowest, |form| is_no_table("argument area", form))?;
    with(
        spilled,
        &[lowest[0], lowest[1], (0x40_1011, NO_CALL)],
        |form| is_a_switch("argument area, no call", form, &[]),
    )?;
    is_no_table("address taken", &forms::ADDRESS_TAKEN)?;
    with(&forms::ADDRESS_TAKEN, &[(0x40_1016, NO_CALL)], |form| {
        is_a_switch("address taken, no call", form, &[])
    })?;
    is_no_table("frame slot", &forms::FRAME_SLOT_OVER_CALL)?;
    with(
        &forms::FRAME_SLOT_OVER_CALL,
        &[(0x40_1013, NO_CALL)],
        |form| is_a_switch("frame slot, no call", form, &[]),
    )?;
    is_no_table("memory", &forms::MEMORY_OVER_CALL)?;
    with(&forms::MEMORY_OVER_CALL, &[(0x40_1009, NO_CALL)], |form| {
        is_a_switch("memory, no call", form, &[RELOADED_SELECTOR])
    })
}

/// An index written behind the guard, on one way or on all, is another value.
/// Where the guard ends the block before the jump, a table that its own end
/// bounds is refused too: the comparison says that the index is something
/// else. Farther away it is not seen, and the evidence says that nothing
/// bounds the index.
#[test]
fn an_index_written_behind_the_guard_has_no_bound() -> anyhow::Result<()> {
    let kept = &[RBX_KEPT];
    // `mov ebx, eax` and `mov ebx, ebx`, each in both encodings.
    is_no_table("behind the call", &forms::WRITTEN_BEHIND_CALL)?;
    for (written, same) in [([0x89, 0xc3], [0x89, 0xdb]), ([0x8b, 0xd8], [0x8b, 0xdb])] {
        if written[0] != 0x89 {
            with(
                &forms::WRITTEN_BEHIND_CALL,
                &[(0x40_100d, &written)],
                |form| is_no_table("behind the call, 8b", form),
            )?;
        }
        with(&forms::WRITTEN_BEHIND_CALL, &[(0x40_100d, &same)], |form| {
            is_a_switch("the same value", form, kept)
        })?;
    }
    let open = &[OPEN_ROWS];
    is_a_switch("one path", &forms::WRITTEN_ON_ONE_PATH, open)?;
    with(
        &forms::WRITTEN_ON_ONE_PATH,
        &[(0x40_100c, &[0x8b, 0xde])],
        |form| is_a_switch("one path, 8b", form, open),
    )?;
    for same in [[0x89, 0xdb], [0x8b, 0xdb]] {
        with(&forms::WRITTEN_ON_ONE_PATH, &[(0x40_100c, &same)], |form| {
            is_a_switch("the same value on one path", form, kept)
        })?;
    }
    // `cmp ecx, 4` bounds another register.
    with(&forms::KEPT_OVER_CALL, &[(0x40_1004, &[0xf9])], |form| {
        is_no_table("another register", form)
    })
}

/// Every way in needs a guard to prove the rows, and the highest bound counts. A case that
/// comes back behind the guard brings an index of its own; one that comes
/// back to the guard does not.
#[test]
fn every_way_to_the_jump_needs_a_guard() -> anyhow::Result<()> {
    is_a_switch("two guards", &forms::TWO_GUARDS, &[RBX_KEPT])?;
    is_a_switch("one unguarded", &forms::ONE_WAY_UNGUARDED, &[OPEN_ROWS])?;
    is_a_switch("back to the guard", &forms::LOOP_TO_GUARD, &[RBX_KEPT])?;
    is_no_table("back behind the guard", &forms::ENTERED_BEHIND_GUARD)
}

/// The comparison reads the low half of the index. The index is bounded only
/// where the instruction that sets it clears the rest, also when the whole
/// register is copied behind the call.
#[test]
fn the_upper_half_of_the_index_must_be_clear() -> anyhow::Result<()> {
    let whole = &forms::WHOLE_INDEX_OVER_CALL;
    is_a_switch("whole", whole, &[RBX_KEPT])?;
    let copied_by_8b: (u64, &[u8]) = (0x40_100d, &[0x48, 0x8b, 0xc3]);
    with(whole, &[copied_by_8b], |form| {
        is_a_switch("whole, 8b", form, &[RBX_KEPT])
    })?;
    // `mov bl, bh` in place of `mov ebx, edi`.
    let partial: (u64, &[u8]) = (0x40_1001, &[0x88]);
    with(whole, &[partial], |form| is_no_table("open half", form))?;
    with(whole, &[partial, copied_by_8b], |form| {
        is_no_table("open half, 8b", form)
    })
}

/// The row may be loaded in front of the jump, with nothing between that
/// changes the loaded address.
#[test]
fn a_loaded_row_stays_what_it_was() -> anyhow::Result<()> {
    let loaded = &forms::ROW_LOADED_FIRST;
    is_a_switch("loaded", loaded, &[RBX_KEPT])?;
    // `mov rax, rdi` in place of `mov rdi, rax`, and the latter by 8b.
    for (bytes, written) in [
        ([0x48, 0x89, 0xf8], true),
        ([0x48, 0x8b, 0xc7], true),
        ([0x48, 0x8b, 0xf8], false),
    ] {
        with(loaded, &[(0x40_1015, &bytes)], |form| {
            if written {
                is_no_table("written", form)
            } else {
                is_a_switch("copied", form, &[RBX_KEPT])
            }
        })?;
    }
    // No row leads behind the load, where the address is another one.
    let mut cases = loaded.cases.to_vec();
    cases[1] = 0x40_1015;
    let image = elf(loaded, &cases);
    let (_, table) = analyzed(&image, loaded.jump, AnalysisProfile::Current, "behind")?;
    assert!(table.is_none(), "{table:?}");
    is_no_table("call between", &forms::CALL_BEHIND_ROW_LOAD)?;
    with(
        &forms::CALL_BEHIND_ROW_LOAD,
        &[(0x40_1010, NO_CALL)],
        |form| is_a_switch("no call between", form, &[]),
    )
}

/// Rows of 8 bytes at a fixed address, and no others: `[rbx*4 + table]`,
/// `[rcx + rbx*8 + table]` and `gs:[rbx*8 + table]` name other places.
#[test]
fn a_row_has_eight_bytes_at_a_fixed_address() -> anyhow::Result<()> {
    with(&forms::KEPT_OVER_CALL, &[(0x40_100f, &[0x9d])], |form| {
        is_no_table("four bytes", form)
    })?;
    with(
        &forms::KEPT_OVER_CALL,
        &[(0x40_100e, &[0xa4, 0xd9])],
        |form| is_no_table("base", form),
    )?;
    with(&forms::NOTRACK, &[(0x40_100d, &[0x65])], |form| {
        is_no_table("gs", form)
    })?;
    // `jmp far [rbx*8 + table]`, asked of the reader itself: a function with
    // no other jump is passed over before.
    let jumps = |form: &Form| -> anyhow::Result<Vec<u64>> {
        let (image, graph) = unread("far", form)?;
        Ok(read_with(&image, &graph, MAX_WORK).0)
    };
    assert_eq!(jumps(&forms::KEPT_OVER_CALL)?, [forms::KEPT_OVER_CALL.jump]);
    with(&forms::KEPT_OVER_CALL, &[(0x40_100e, &[0x2c])], |form| {
        assert!(jumps(form)?.is_empty());
        Ok(())
    })?;
    // `add rax, [rbx*8 + table]`.
    with(&forms::ROW_LOADED_FIRST, &[(0x40_100e, &[0x03])], |form| {
        is_no_table("added", form)
    })?;
    // `mov rax, [rbx*8 + table]` with `gs`, over the unused copy behind it.
    let gs: &[u8] = &[
        0x65, 0x48, 0x8b, 0x04, 0xdd, 0x00, 0x20, 0x40, 0x00, 0x66, 0x90,
    ];
    with(&forms::ROW_LOADED_FIRST, &[(0x40_100d, gs)], |form| {
        is_no_table("loaded from gs", form)
    })?;
    with(
        &forms::ROW_LOADED_FIRST,
        &[(0x40_1015, &[0x0f, 0x1f, 0x00])],
        |form| is_a_switch("loaded", form, &[RBX_KEPT]),
    )
}

/// Rows are cases: each leads to an instruction of the function. And the
/// loaded program cannot change them.
#[test]
fn a_table_has_only_cases_and_cannot_change() -> anyhow::Result<()> {
    let form = &forms::KEPT_OVER_CALL;
    let callee = TEXT + form.size;
    for row in 0..form.cases.len() {
        for wrong in [callee, NOWHERE, form.cases[row] + 1, form.jump + 1] {
            let mut cases = form.cases.to_vec();
            cases[row] = wrong;
            let image = elf(form, &cases);
            let (_, table) = analyzed(&image, form.jump, AnalysisProfile::Current, "row")?;
            assert!(table.is_none(), "row {row} to {wrong:#x}");
        }
    }
    let mut image = elf(form, form.cases);
    // The flags of the second program header: readable and writable.
    let flags = 64 + 56 + 4;
    assert_eq!(image[flags], 4);
    image[flags] = 6;
    let (_, table) = analyzed(&image, form.jump, AnalysisProfile::Current, "writable")?;
    assert!(table.is_none());
    Ok(())
}

/// A table may lie in the code of its function. No row of it leads into the
/// table, also where an instruction would start there.
#[test]
fn no_case_lies_in_the_table() -> anyhow::Result<()> {
    let form = &forms::KEPT_OVER_CALL;
    let table = (TEXT + form.code.len() as u64).next_multiple_of(8);
    let place = u32::try_from(table)?.to_le_bytes();
    let read_to = |last: u64| -> anyhow::Result<Vec<u64>> {
        let mut code = patched(form, 0x40_1010, &place);
        code.resize(usize::try_from(table - TEXT)?, 0x90);
        let cases = form.cases[..3].iter().chain([&last]);
        code.extend(cases.flat_map(|row| row.to_le_bytes()));
        let bytes = build_elf_of(&code, &[(TEXT, code.len() as u64)], &[0]);
        let (graph, _) = analyzed(&bytes, form.jump, AnalysisProfile::PreOutputs027, "inside")?;
        Ok(read_with(&image_of(&bytes, "inside")?, &graph, MAX_WORK).0)
    };
    assert_eq!(read_to(form.cases[3])?, [form.jump]);
    for at in table..table + 4 * 8 {
        assert!(read_to(at)?.is_empty(), "{at:#x}");
    }
    Ok(())
}

/// The guard compares the slot from which the index was loaded before. Only
/// the readers of distances record what that takes for granted, so a table of
/// addresses needs an index read from the slot behind the guard.
#[test]
fn an_index_loaded_before_from_the_compared_slot_has_no_bound() -> anyhow::Result<()> {
    let form = &Form {
        jump: 0x40_1024,
        ..STACK
    };
    // `jmp qword ptr [rbx*8 + 0x402000]` and a `nop` behind it.
    let jump: (u64, &[u8]) = (
        0x40_1024,
        &[
            0xff, 0x24, 0xdd, 0x00, 0x20, 0x40, 0x00, 0x0f, 0x1f, 0x44, 0x00, 0x00,
        ],
    );
    // `nop dword [rax + 0]` or `mov ebx, [rsp + 0x18]` before the jump.
    let before: (u64, &[u8]) = (0x40_1020, &[0x0f, 0x1f, 0x40, 0x00]);
    let behind: (u64, &[u8]) = (0x40_1020, &[0x8b, 0x5c, 0x24, 0x18]);
    with(form, &[before, jump], |form| is_no_table("before", form))?;
    with(form, &[behind, jump], |form| {
        is_a_switch("behind", form, &[RELOADED_SELECTOR])
    })
}

/// The jumps whose tables are read from `graph` with this much work, and what
/// that took.
pub(in super::super) fn read_with(
    image: &Image,
    graph: &FunctionGraph,
    work: usize,
) -> (Vec<u64>, usize) {
    let mut reading = Reading::new();
    reading.left = Some(work);
    let found = reading.first(8).read(image, graph, &facts_of(image, graph));
    let jumps = found.iter().map(|table| table.jump_address).collect();
    (jumps, work - reading.left.unwrap_or(0))
}

/// The image of `form` and the graph the reader first sees, without a table.
pub(super) fn unread(name: &str, form: &Form) -> anyhow::Result<(Image, FunctionGraph)> {
    let bytes = elf(form, form.cases);
    let (graph, _) = analyzed(&bytes, form.jump, AnalysisProfile::PreOutputs027, name)?;
    Ok((image_of(&bytes, name)?, graph))
}

/// A dispatch with this many calls behind its guard, and instructions between
/// the row load and the jump.
fn long_dispatch(calls: usize, between: usize) -> Form<'static> {
    // push rbx; mov ebx, edi; cmp ebx, 4; jae out
    let mut code = vec![0x53, 0x89, 0xfb, 0x83, 0xfb, 0x04, 0x0f, 0x83];
    // The calls, the row load, the instructions behind it and `jmp rax`.
    let out = calls * 5 + 8 + between + 2;
    code.extend((out as u32).to_le_bytes());
    let end = code.len() + out + 4 + 4 * 3;
    for _ in 0..calls {
        code.push(0xe8);
        code.extend((end as i32 - code.len() as i32 - 4).to_le_bytes());
    }
    code.extend([0x48, 0x8b, 0x04, 0xdd, 0x00, 0x20, 0x40, 0x00]);
    code.extend(vec![0x90; between]);
    let jump = TEXT + code.len() as u64;
    code.extend([0xff, 0xe0]);
    code.extend([0x90, 0x90, 0x5b, 0xc3]);
    // Four cases of `nop; pop rbx; ret`.
    let first = TEXT + code.len() as u64;
    code.extend([0x90, 0x5b, 0xc3].repeat(4));
    assert_eq!(code.len(), end);
    code.push(0xc3);
    Form {
        code: code.leak(),
        size: end as u64,
        jump,
        cases: vec![first, first + 3, first + 6, first + 9].leak(),
    }
}

/// All of it counts against the one bound of the function: with less work
/// than the table takes it is not read, and every instruction and every call
/// adds to that work.
#[test]
fn the_work_for_a_table_of_addresses_is_bounded() -> anyhow::Result<()> {
    let work = |calls, between| -> anyhow::Result<usize> {
        let name = format!("work-{calls}-{between}");
        let form = long_dispatch(calls, between);
        is_a_switch(&name, &form, &[RBX_KEPT])?;
        let (image, graph) = unread(&name, &form)?;
        let (found, spent) = read_with(&image, &graph, MAX_WORK);
        assert_eq!(found, [form.jump], "{name}");
        for less in 0..spent {
            assert!(
                read_with(&image, &graph, less).0.is_empty(),
                "{name}: {less}"
            );
        }
        Ok(spent)
    };
    let one = work(1, 0)?;
    // The reader of tables of distances comes first: it looks at the stack
    // frame, and for the sum the jump goes to. This one looks at them for the
    // load, as part of the way in, and for a Go call. Every four bytes of the
    // function count for the starts in it.
    assert_eq!(work(1, 20)? - one, 2 * 20 + 3 * 20 + 20 / 4);
    // For the stack frame, as part of the way in, for a Go call, and for the
    // one value it keeps.
    assert_eq!(work(21, 0)? - one, 20 + 3 * 20 + 20 * 5 / 4);
    Ok(())
}

/// Go code keeps no register over a call.
#[test]
fn go_calls_keep_no_index() -> anyhow::Result<()> {
    let form = &forms::KEPT_OVER_CALL;
    let (image, mut graph) = unread("go", form)?;
    let (free_image, mut free) = unread(
        "go-free",
        &Form {
            code: &patched(form, 0x40_1008, NO_CALL),
            ..*form
        },
    )?;
    assert_eq!(read_with(&image, &graph, MAX_WORK).0, [form.jump]);
    // The call, and in the other function an instruction ahead of the guard
    // that stands for one.
    mark_go_call(&mut graph, 0x40_1008);
    mark_go_call(&mut free, TEXT);
    assert!(read_with(&image, &graph, MAX_WORK).0.is_empty());
    // No call lies between this guard and its jump.
    assert_eq!(read_with(&free_image, &free, MAX_WORK).0, [form.jump]);
    Ok(())
}

/// Has the instruction at `address` recorded as a call of Go code.
pub(in super::super) fn mark_go_call(graph: &mut FunctionGraph, address: u64) {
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

/// Results of earlier releases keep the jump they left open.
#[test]
fn earlier_profiles_leave_the_jump_open() -> anyhow::Result<()> {
    let form = &forms::KEPT_OVER_CALL;
    let image = elf(form, form.cases);
    earlier_profiles_end_at_the_jump("of", &image, form.jump)?;
    let (_, table) = analyzed(&image, form.jump, AnalysisProfile::Current, "of-now")?;
    assert!(table.is_some());
    Ok(())
}
