//! Tests of tables of addresses whose address a `lea` in the same block sets,
//! as Go does it.

use super::super::forms::Form;
use super::super::tests::{ROOMY, TEXT, analyzed, analyzed_within, build_elf_of, targets};
use super::tests::{earlier_profiles_end_at_the_jump, is_a_switch, is_no_table};
use crate::analysis::AnalysisProfile;

const TABLE: u64 = 0x40_2000;
/// `and ecx, 7`
const MASK: &[u8] = &[0x83, 0xe1, 0x07];
/// `jmp [rdx + rcx*8]`
const JUMP: &[u8] = &[0xff, 0x24, 0xca];

/// `head; lea rdx, [table]; between; jump`, and so many cases
/// `mov eax, number; ret`.
struct Code {
    code: Vec<u8>,
    jump: u64,
    cases: Vec<u64>,
}

fn dispatch_to(table: u64, [head, between, jump]: [&[u8]; 3], cases: u32) -> Code {
    let mut code = head.to_vec();
    let behind = TEXT + code.len() as u64 + 7;
    code.extend([0x48, 0x8d, 0x15]);
    code.extend((table.wrapping_sub(behind) as u32).to_le_bytes());
    code.extend(between);
    let at = TEXT + code.len() as u64;
    code.extend(jump);
    let mut starts = Vec::new();
    for case in 0..cases {
        starts.push(TEXT + code.len() as u64);
        code.push(0xb8);
        code.extend(case.to_le_bytes());
        code.push(0xc3);
    }
    Code {
        code,
        jump: at,
        cases: starts,
    }
}

fn dispatch(parts: [&[u8]; 3], cases: u32) -> Code {
    dispatch_to(TABLE, parts, cases)
}

impl Code {
    /// The function of the form is all of the code but a `ret` behind it.
    fn checked(&self, check: impl Fn(&Form) -> anyhow::Result<()>) -> anyhow::Result<()> {
        let code = [&self.code[..], &[0xc3]].concat();
        check(&Form {
            code: &code,
            size: self.code.len() as u64,
            jump: self.jump,
            cases: &self.cases,
        })
    }

    fn is_a_switch(&self, name: &str) -> anyhow::Result<()> {
        self.checked(|form| is_a_switch(name, form, &[]))
    }

    fn is_no_table(&self, name: &str) -> anyhow::Result<()> {
        self.checked(|form| is_no_table(name, form))
    }

    fn image(&self, rows: &[u64]) -> Vec<u8> {
        let rodata: Vec<u8> = rows.iter().flat_map(|row| row.to_le_bytes()).collect();
        let code = [&self.code[..], &[0xc3]].concat();
        build_elf_of(&code, &[(TEXT, self.code.len() as u64)], &rodata)
    }

    /// The rows read when the data at the table is `rows`.
    fn rows_of(&self, rows: &[u64]) -> anyhow::Result<Option<Vec<u64>>> {
        let image = self.image(rows);
        let current = AnalysisProfile::Current;
        let (_, table) = analyzed_within(&image, self.jump, current, "rows", ROOMY)?;
        Ok(table.map(|table| {
            assert!(table.assumptions.is_empty(), "{:?}", table.assumptions);
            targets(&table)
        }))
    }
}

#[test]
fn a_mask_proves_the_rows_behind_a_lea() -> anyhow::Result<()> {
    for (mask, rows) in [(7, 8), (15, 16), (63, 64)] {
        let head = [0x83, 0xe1, mask];
        let form = dispatch([&head, &[], JUMP], rows);
        assert_eq!(form.rows_of(&form.cases)?.as_ref(), Some(&form.cases));
        assert_eq!(form.rows_of(&form.cases[1..])?, None, "one row less");
    }
    dispatch([MASK, &[], JUMP], 8).is_a_switch("eight rows")?;
    // The mask behind the `lea`, another register between them, and the
    // table's address in two parts.
    dispatch([&[], MASK, JUMP], 8).is_a_switch("the lea first")?;
    dispatch([MASK, &[0x31, 0xc0], JUMP], 8).is_a_switch("xor eax, eax between")?;
    let apart = &[0xff, 0x64, 0xca, 0x10];
    dispatch_to(TABLE - 16, [MASK, &[], apart], 8).is_a_switch("sixteen on")?;
    // `mov rax, [rdx + rcx*8]; jmp rax`, and over the base itself.
    dispatch([MASK, &[0x48, 0x8b, 0x04, 0xca], &[0xff, 0xe0]], 8).is_a_switch("loaded")?;
    dispatch([MASK, &[0x48, 0x8b, 0x14, 0xca], &[0xff, 0xe2]], 8).is_a_switch("into the base")
}

/// `cmp rcx, 7; ja` to the last case.
#[test]
fn a_guard_proves_the_rows_behind_a_lea() -> anyhow::Result<()> {
    let guard = [0x48, 0x83, 0xf9, 0x07, 0x77, 10 + 7 * 6];
    let form = dispatch([&guard, &[], JUMP], 8);
    assert_eq!(form.rows_of(&form.cases)?.as_ref(), Some(&form.cases));
    // `test edi, edi; je` to the second of two such guards.
    let mut two = vec![0x85, 0xff, 0x74, 8];
    two.extend([0x48, 0x83, 0xf9, 0x07, 0x77, 18 + 7 * 6, 0xeb, 6]);
    two.extend(guard);
    dispatch([&two, &[], JUMP], 8).is_a_switch("a guard on each way")?;
    two[15] = 0x08;
    dispatch([&two, &[], JUMP], 8).is_no_table("nine rows on one way")?;
    // `cmp ecx, 7` says nothing about the upper half of `rcx`.
    dispatch([&guard[1..], &[], JUMP], 8).is_no_table("half of the index")
}

#[test]
fn an_index_the_mask_does_not_bound_leaves_the_jump() -> anyhow::Result<()> {
    let heads: [(&str, &[u8]); 7] = [
        ("no mask", &[]),
        ("and eax, 7", &[0x83, 0xe0, 0x07]),
        // Of a part of the index.
        ("and cl, 7", &[0x80, 0xe1, 0x07]),
        ("and cx, 7", &[0x66, 0x83, 0xe1, 0x07]),
        // Numbers without a row, and no bound.
        ("and ecx, 5", &[0x83, 0xe1, 0x05]),
        ("and ecx, -8", &[0x83, 0xe1, 0xf8]),
        ("and ecx, eax", &[0x21, 0xc1]),
    ];
    for (name, head) in heads {
        dispatch([head, &[], JUMP], 8).is_no_table(name)?;
    }
    // Changed behind the mask.
    let changes: [(&str, &[u8]); 4] = [
        ("inc ecx", &[0xff, 0xc1]),
        ("mov cl, al", &[0x88, 0xc1]),
        ("mov ch, al", &[0x88, 0xc5]),
        ("shl ecx, 1", &[0xd1, 0xe1]),
    ];
    for (name, change) in changes {
        dispatch([MASK, change, JUMP], 8).is_no_table(name)?;
    }
    Ok(())
}

#[test]
fn a_base_the_lea_does_not_set_leaves_the_jump() -> anyhow::Result<()> {
    let changes: [(&str, &[u8]); 5] = [
        ("add rdx, 8", &[0x48, 0x83, 0xc2, 0x08]),
        ("mov dl, 0", &[0xb2, 0x00]),
        ("mov dh, 0", &[0xb6, 0x00]),
        ("mov edx, eax", &[0x89, 0xc2]),
        // A call names no register it changes.
        ("call rax", &[0xff, 0xd0]),
    ];
    for (name, change) in changes {
        dispatch([&[], &[change, MASK].concat(), JUMP], 8).is_no_table(name)?;
    }
    // `xchg rdx, rax`: a table of functions the caller hands over, then.
    let swapped = dispatch([MASK, &[0x48, 0x92], JUMP], 8);
    assert_eq!(swapped.rows_of(&swapped.cases)?, None);
    // `lea rdx, [rcx + table]` behind the other one, and with `rsi` as base.
    let sum: &[u8] = &[0x48, 0x8d, 0x91, 0x00, 0x20, 0x40, 0x00];
    dispatch([MASK, sum, JUMP], 8).is_no_table("a sum")?;
    let other = dispatch([MASK, &[], &[0xff, 0x24, 0xce]], 8);
    assert_eq!(other.rows_of(&other.cases)?, None);
    // `[rdx + rdx*8]`, with `and edx, 7` in front of the `lea` and behind it.
    let (mask, both): (&[u8], &[u8]) = (&[0x83, 0xe2, 0x07], &[0xff, 0x24, 0xd2]);
    for parts in [[mask, &[], both], [&[], mask, both]] {
        let form = dispatch(parts, 8);
        assert_eq!(form.rows_of(&form.cases)?, None, "the base as index");
    }
    // `[rdx + rcx*4]`, `[edx + ecx*8]`.
    dispatch([MASK, &[], &[0xff, 0x24, 0x8a]], 8).is_no_table("four bytes")?;
    dispatch([MASK, &[], &[0x67, 0xff, 0x24, 0xca]], 8).is_no_table("a short address")
}

#[test]
fn a_table_shorter_than_its_mask_leaves_the_jump() -> anyhow::Result<()> {
    let form = dispatch([MASK, &[], JUMP], 8);
    let rows = &form.cases;
    assert_eq!(form.rows_of(rows)?.as_ref(), Some(rows));
    // What follows the table is not looked at.
    let more = [&rows[..], &rows[..1]].concat();
    assert_eq!(form.rows_of(&more)?.as_ref(), Some(rows));
    assert_eq!(form.rows_of(&rows[..7])?, None, "the data ends");
    // The `ret` of another function, a word that is no address, and one into
    // an instruction of the next case, in each row.
    let other = TEXT + form.code.len() as u64;
    for row in 0..8 {
        for word in [other, 0, 7, rows[(row + 1) % 8] + 1] {
            let mut wrong = rows.clone();
            wrong[row] = word;
            assert_eq!(form.rows_of(&wrong)?, None, "{word:#x} in row {row}");
        }
    }
    // Other data starts in the table: `mov eax, 0x402020` in the first case.
    let mut named = dispatch([MASK, &[], JUMP], 8);
    let first = (named.cases[0] - TEXT) as usize;
    named.code[first + 1..first + 5].copy_from_slice(&0x40_2020_u32.to_le_bytes());
    named.is_no_table("other data")
}

/// `lea` counts from the code on around the last address, and the jump adds
/// to what it names.
#[test]
fn a_table_at_the_last_address_leaves_the_jump() -> anyhow::Result<()> {
    let sixteen_on: &[u8] = &[0xff, 0x64, 0xca, 0x10];
    for table in [u64::MAX, u64::MAX - 7, u64::MAX - 63, 0, 7] {
        for jump in [JUMP, sixteen_on, &[0xff, 0x64, 0xca, 0x80]] {
            dispatch_to(table, [MASK, &[], jump], 8).is_no_table(&format!("{table:#x}"))?;
        }
    }
    // Guards read their rows on another way.
    let guard = [0x48, 0x83, 0xf9, 0x07, 0x77, 10 + 7 * 6];
    dispatch_to(u64::MAX - 7, [&guard, &[], JUMP], 8).is_no_table("a guard")
}

/// In an image the loader moves, relocations say what the slots hold.
#[test]
fn a_moved_image_leaves_the_jump() -> anyhow::Result<()> {
    let form = dispatch([MASK, &[], JUMP], 8);
    let mut image = form.image(&form.cases);
    let read = |image: &[u8]| {
        let (_, table) = analyzed(image, form.jump, AnalysisProfile::Current, "moved")?;
        anyhow::Ok(table.is_some())
    };
    assert!(read(&image)?);
    // ET_DYN in place of ET_EXEC.
    assert_eq!(image[16], 2);
    image[16] = 3;
    assert!(!read(&image)?);
    Ok(())
}

#[test]
fn earlier_profiles_leave_a_table_behind_a_lea() -> anyhow::Result<()> {
    let form = dispatch([MASK, &[], JUMP], 8);
    let image = form.image(&form.cases);
    earlier_profiles_end_at_the_jump("lea", &image, form.jump)
}
