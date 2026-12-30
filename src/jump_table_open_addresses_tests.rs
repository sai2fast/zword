//! Tests of tables of addresses that a mask bounds or that nothing does.

use super::super::forms::Form;
use super::super::tests::{TEXT, analyzed, build_elf_of, targets};
use super::super::{MASK_ROWS, OPEN_ROWS};
use super::tests::{
    NO_CALL, NOWHERE, RBX_KEPT, earlier_profiles_end_at_the_jump, is_a_switch, is_no_table,
    mark_go_call, with,
};
use super::{forms, open_forms as open};
use crate::analysis::AnalysisProfile;
use crate::x86_code_scan::{absolute_operands, lea_targets};

/// Another function than the one of the forms: the `ret` behind it.
fn callee(form: &Form) -> u64 {
    TEXT + form.size
}

/// The targets of the table that the jump at `jump` of `form` reads when the
/// data at 0x402000 is `rows`, and what it takes for granted.
fn read_at(
    name: &str,
    form: &Form,
    jump: u64,
    rows: &[u64],
) -> anyhow::Result<Option<(Vec<u64>, Vec<String>)>> {
    let rodata: Vec<u8> = rows.iter().flat_map(|row| row.to_le_bytes()).collect();
    let image = build_elf_of(form.code, &[(TEXT, form.size)], &rodata);
    let (_, table) = analyzed(&image, jump, AnalysisProfile::Current, name)?;
    Ok(table.map(|table| (targets(&table), table.assumptions)))
}

/// The rows of a table without a check go on to the first that leaves the
/// function or the next address a `lea` names. The evidence says so.
#[test]
fn a_table_without_a_check_ends_where_the_function_does() -> anyhow::Result<()> {
    is_a_switch("open", &open::OPEN, &[OPEN_ROWS])?;
    let form = &open::OPEN;
    let [a, b, c, d] = *form.cases else {
        unreachable!()
    };
    let read = |name: &str, rows: &[u64]| {
        let read = read_at(name, form, form.jump, rows)?;
        anyhow::Ok(read.map(|(rows, _)| rows))
    };
    let other = callee(form);
    assert_eq!(read("two", &[a, b, other])?, Some(vec![a, b]));
    assert_eq!(read("one", &[a, other])?, None);
    // The segment ends where one reading of the image does.
    let segment = [vec![a, b, c, d], vec![NOWHERE; 508]].concat();
    assert_eq!(read("segment", &segment)?, Some(vec![a, b, c, d]));
    // The data ends with the table: nothing says where it does.
    assert_eq!(read("no end", &[a, b, c, d])?, None);
    assert_eq!(read("no instruction", &[a, b + 1, other])?, None);
    // More rows than a table without a check is read for.
    let most = super::super::MAX_OPEN_ROWS;
    let long = |rows: usize| [vec![a; rows], vec![other]].concat();
    assert_eq!(
        read("most", &long(most - 1))?.map(|rows| rows.len()),
        Some(most - 1)
    );
    assert_eq!(read("too many", &long(most))?, None);
    Ok(())
}

/// A guard of the low byte or the low 16 bits proves the rows where every
/// instruction that sets the index, in whatever block, extends no more than
/// those with zeroes.
#[test]
fn a_narrow_guard_needs_the_rest_of_the_index_clear() -> anyhow::Result<()> {
    let form = &open::NARROW_GUARD;
    // `movzx ebx, di` in place of `movzx ebx, dil`, `cmp bx, 4` in place of
    // `nop; cmp bl, 4`, and `mov ebx, edi` behind a `nop`.
    let wider: (u64, &[u8]) = (0x40_1003, &[0xb7]);
    let guard: (u64, &[u8]) = (0x40_100d, &[0x66, 0x83]);
    let whole: (u64, &[u8]) = (0x40_1001, &[0x66, 0x90, 0x89, 0xfb]);
    let kept = &[RBX_KEPT];
    // A guard that proves nothing speaks against a table that only its own
    // end bounds.
    is_a_switch("byte", form, kept)?;
    with(form, &[wider], |form| is_no_table("16 bits, byte", form))?;
    with(form, &[guard], |form| {
        is_a_switch("byte, 16 bits", form, kept)
    })?;
    with(form, &[wider, guard], |form| {
        is_a_switch("16 bits", form, kept)
    })?;
    with(form, &[whole], |form| is_no_table("32 bits, byte", form))?;
    // `mov bh, dl` and `mov bx, si` behind the `movzx` set bits above the
    // compared ones again.
    let second: (u64, &[u8]) = (0x40_1009, &[0x88, 0xd7, 0x66, 0x90]);
    with(form, &[second], |form| is_no_table("second byte set", form))?;
    let low: (u64, &[u8]) = (0x40_1009, &[0x66, 0x89, 0xf3, 0x90]);
    with(form, &[low], |form| is_no_table("low 16 bits set", form))?;
    // `cmp bh, 4` compares eight bits too, but not the low ones.
    let high: (u64, &[u8]) = (0x40_100e, &[0x80, 0xff]);
    with(form, &[high], |form| is_no_table("second byte", form))
}

/// The next address a `lea` names ends the table where rows of the function
/// follow. The `lea` one row further leaves that row in the table.
#[test]
fn a_lea_ends_the_table() -> anyhow::Result<()> {
    let form = &open::LEA_BEHIND;
    let mut rows = form.cases.to_vec();
    rows.extend([form.cases[0], form.cases[1], NOWHERE]);
    let ends_behind = |form: &Form, count: usize| {
        let (read, assumed) = read_at("lea", form, form.jump, &rows)?.expect("the table");
        assert_eq!(read, rows[..count]);
        assert_eq!(assumed, [OPEN_ROWS]);
        Ok(())
    };
    ends_behind(form, 4)?;
    with(form, &[(0x40_1005, &[0x1f])], |form| ends_behind(form, 5))
}

/// The operand of another dispatch names an address in front of its table
/// when the lowest index is taken off it. Such an address between the rows
/// neither ends the table nor belongs to it, so there is none. Behind the
/// table it changes nothing.
#[test]
fn an_operand_between_the_rows_refuses_the_table() -> anyhow::Result<()> {
    let form = &open::TWO_OPEN;
    let second = form.jump + 7;
    let apart: Vec<u64> = [&form.cases[..4], &[NOWHERE], &form.cases[4..], &[NOWHERE]].concat();
    let joined: Vec<u64> = [form.cases, &[NOWHERE]].concat();
    // The second table one row behind the first: `jmp [rax*8 + 0x402028]`.
    with(form, &[(0x40_1010, &[0x28])], |form| {
        // The rows behind the first end can be those of a table whose
        // address lies in front of it.
        assert_eq!(read_at("apart", form, form.jump, &apart)?, None);
        // The table behind it starts where no row of the function ends.
        let (rows, assumed) = read_at("apart, second", form, second, &apart)?.expect("a table");
        assert_eq!(
            (rows.as_slice(), assumed),
            (&form.cases[4..], vec![OPEN_ROWS.to_owned()])
        );
        Ok(())
    })?;
    // Right behind it, and inside its rows.
    assert_eq!(read_at("joined", form, form.jump, &joined)?, None);
    for place in [0x10, 0x08] {
        with(form, &[(0x40_1010, &[place])], |form| {
            assert_eq!(
                read_at("joined", form, form.jump, &joined)?,
                None,
                "{place:#x}"
            );
            Ok(())
        })?;
    }
    // Of the same table, and where the rows have ended.
    for place in [0x00, 0x40] {
        with(form, &[(0x40_1010, &[place])], |form| {
            let read = read_at("same", form, form.jump, &joined)?;
            assert_eq!(read.expect("a table").0, form.cases, "{place:#x}");
            Ok(())
        })?;
    }
    // A number that can be such an address counts as well.
    is_no_table("a number", &open::NAMES_AN_ADDRESS)?;
    with(&open::NAMES_AN_ADDRESS, &[(0x40_1003, &[0x20])], |form| {
        is_a_switch("a number behind", form, &[OPEN_ROWS])
    })
}

/// Rows of the function behind the first that leaves it can be the real ones
/// of a table whose address the compiler moved to the front. Its own start is
/// no such row: a table of functions can hold it.
#[test]
fn rows_behind_the_end_refuse_the_table() -> anyhow::Result<()> {
    let form = &open::OPEN;
    let [a, b, c, d] = *form.cases else {
        unreachable!()
    };
    let other = callee(form);
    let read = |rows: &[u64]| read_at("behind", form, form.jump, rows);
    assert_eq!(read(&[a, b, other, c, d, other])?, None);
    assert_eq!(read(&[a, b, NOWHERE, NOWHERE, c])?, None);
    assert!(read(&[a, b, other, other, other])?.is_some());
    assert!(read(&[a, b, other, TEXT, other])?.is_some());
    Ok(())
}

/// The named address lies behind the start of a table whose lowest index is
/// negative. A row of the function in front of it refuses the table, as the
/// switch would leave that case out. A mask leaves no index negative.
#[test]
fn a_row_in_front_refuses_an_open_table() -> anyhow::Result<()> {
    let [a, b, c, d] = *open::OPEN.cases else {
        unreachable!()
    };
    // `jmp [rax*8 + 0x402010]`.
    with(&open::OPEN, &[(0x40_1005, &[0x10])], |form| {
        let other = callee(form);
        let read = |rows: &[u64]| read_at("front", form, form.jump, rows);
        assert_eq!(read(&[a, b, c, d, other])?, None);
        assert_eq!(read(&[other, b, c, d, other])?, None);
        for front in [other, NOWHERE, 0] {
            let (rows, _) = read(&[a, front, c, d, other])?.expect("a table");
            assert_eq!(rows, [c, d], "{front:#x}");
        }
        Ok(())
    })?;
    let form = &open::MASKED;
    with(form, &[(0x40_1006, &[0x10])], |form| {
        let rows = [&form.cases[..2], form.cases].concat();
        let read = read_at("front, masked", form, form.jump, &rows)?;
        assert_eq!(read, Some((form.cases.to_vec(), Vec::new())));
        Ok(())
    })
}

/// A row to the start of the function is the function in a table of
/// functions.
#[test]
fn a_row_to_the_function_itself_refuses_an_open_table() -> anyhow::Result<()> {
    let form = &open::OPEN;
    let mut cases = form.cases.to_vec();
    for row in 0..cases.len() {
        let case = std::mem::replace(&mut cases[row], TEXT);
        is_no_table(
            "itself",
            &Form {
                cases: &cases,
                ..*form
            },
        )?;
        cases[row] = case;
    }
    Ok(())
}

/// A mask admits exactly its rows, which need no end. Every one must be a
/// case. A name between them says that their number is not proved.
#[test]
fn a_mask_bounds_a_table_of_addresses() -> anyhow::Result<()> {
    let form = &open::MASKED;
    is_a_switch("masked", form, &[])?;
    let rows = form.cases;
    let read = |form: &Form, rows: &[u64]| read_at("masked", form, form.jump, rows);
    assert_eq!(read(form, rows)?, Some((rows.to_vec(), Vec::new())));
    let mut more = rows.to_vec();
    more.push(rows[0]);
    assert_eq!(read(form, &more)?, Some((rows.to_vec(), Vec::new())));
    for row in 0..rows.len() {
        let mut wrong = rows.to_vec();
        wrong[row] = callee(form);
        assert_eq!(read(form, &wrong)?, None, "row {row}");
    }
    // `and edi, 5` leaves numbers out, and `and edi, -4` bounds nothing.
    for mask in [5, 0xfc] {
        with(form, &[(0x40_1002, &[mask])], |form| {
            is_no_table("another mask", form)
        })?;
    }
    // `mov eax, 0x402010` in the first case.
    with(form, &[(0x40_100b, &0x40_2010_u32.to_le_bytes())], |form| {
        let (read, assumed) = read(form, rows)?.expect("the table");
        assert_eq!(
            (read.as_slice(), assumed),
            (rows, vec![MASK_ROWS.to_owned()])
        );
        Ok(())
    })
}

/// A masked index is followed over a call in a register the convention
/// keeps. In another one it is any value behind the call.
#[test]
fn a_masked_index_is_followed_over_a_call() -> anyhow::Result<()> {
    let form = &forms::MASKED_OVER_CALL;
    let free: (u64, &[u8]) = (0x40_1006, NO_CALL);
    is_a_switch("kept", form, &[RBX_KEPT])?;
    with(form, &[free], |form| is_a_switch("no call", form, &[]))?;
    // The same in ecx: `mov ecx, edi; and ecx, 3` and `jmp [rcx*8 + ...]`.
    let caller_saved: [(u64, &[u8]); 3] = [
        (0x40_1001, &[0x89, 0xf9]),
        (0x40_1003, &[0x83, 0xe1]),
        (0x40_100b, &[0xff, 0x24, 0xcd]),
    ];
    with(form, &caller_saved, |form| is_no_table("ecx", form))?;
    let [first, second, third] = caller_saved;
    with(form, &[first, second, third, free], |form| {
        is_a_switch("ecx, no call", form, &[])
    })?;
    // A case may come back to the mask, but not to the call behind it: the
    // index is another one there.
    for (at, read) in [(0x40_1003, true), (0x40_1006, false)] {
        let mut rows = form.cases.to_vec();
        rows[1] = at;
        let table = read_at("back", form, form.jump, &rows)?;
        assert_eq!(table.is_some(), read, "{at:#x}");
    }
    // Go code keeps none.
    let (image, mut graph) = super::tests::unread("masked-go", form)?;
    let read = |graph: &_| super::tests::read_with(&image, graph, 1 << 20).0;
    assert_eq!(read(&graph), [form.jump]);
    mark_go_call(&mut graph, 0x40_1006);
    assert!(read(&graph).is_empty());
    Ok(())
}

/// The addresses in data that operands and numbers of the code name, without
/// those of a `lea`, which has a list of its own.
#[test]
fn operands_that_name_data_are_listed() -> anyhow::Result<()> {
    let named = |form: &Form| {
        let bytes = build_elf_of(form.code, &[(TEXT, form.size)], &[0; 0x40]);
        super::super::tests::image_of(&bytes, "operands")
    };
    let list = |form: &Form| anyhow::Ok(absolute_operands(&named(form)?, 8).unwrap());
    assert_eq!(list(&open::TWO_OPEN)?, [0x40_2000, 0x40_2020]);
    assert_eq!(list(&open::NAMES_AN_ADDRESS)?, [0x40_2000, 0x40_2010]);
    assert_eq!(list(&open::LEA_BEHIND)?, [0x40_2000]);
    assert_eq!(
        lea_targets(&named(&open::LEA_BEHIND)?, 8).unwrap(),
        [0x40_2020]
    );
    assert!(lea_targets(&named(&open::TWO_OPEN)?, 8).unwrap().is_empty());
    assert_eq!(absolute_operands(&named(&open::TWO_OPEN)?, 1), None);
    // `mov rsi, [rip + 0x1017]` in place of the `lea`.
    with(&open::LEA_BEHIND, &[(0x40_1003, &[0x8b])], |form| {
        assert_eq!(list(form)?, [0x40_2000, 0x40_2020]);
        Ok(())
    })
}

/// Results of earlier releases keep the jumps they left open.
#[test]
fn earlier_profiles_leave_these_jumps_open() -> anyhow::Result<()> {
    for form in [&open::OPEN, &open::MASKED] {
        let rows = form.cases.iter().chain(&[NOWHERE]);
        let rodata: Vec<u8> = rows.flat_map(|row| row.to_le_bytes()).collect();
        let image = build_elf_of(form.code, &[(TEXT, form.size)], &rodata);
        earlier_profiles_end_at_the_jump("open", &image, form.jump)?;
    }
    Ok(())
}
