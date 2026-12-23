//! Tests of the 16-bit switch forms, on programs built around one switch.

use super::*;
use crate::analysis::Limits;
use crate::mz::tests::{open, program};

/// Where the switch tables of these programs start.
const TABLE: usize = 0x40;

/// Offsets of the three case bodies.
const CASES: [u16; 3] = [0x30, 0x32, 0x34];

/// A program of one segment: `code`, a `ret` at 0x2e for the default, three
/// two-byte case bodies from 0x30, and `rows` at [`TABLE`].
fn switch_program(code: &[u8], rows: &[u16]) -> Vec<u8> {
    let mut image = vec![0x90; 0x60];
    image[..code.len()].copy_from_slice(code);
    image[0x2e] = 0xc3;
    for case in CASES {
        // inc ax; ret
        let case = usize::from(case);
        image[case..case + 2].copy_from_slice(&[0x40, 0xc3]);
    }
    for (index, row) in rows.iter().enumerate() {
        let at = TABLE + index * 2;
        image[at..at + 2].copy_from_slice(&row.to_le_bytes());
    }

    program(&image, &[], (0, 0))
}

/// The recovered switch of the entry function, and whether its graph is
/// complete.
fn recovered(file: &[u8]) -> (Option<JumpTableEvidence>, bool) {
    let image = open(file).unwrap();
    let limits = Limits {
        max_instructions: 1000,
        max_blocks: 100,
    };
    let graph = crate::analysis::analyze_function(&image, 0x1000_0000, limits).unwrap();
    let table = graph
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .find_map(|record| record.jump_table.as_deref().cloned());

    (
        table,
        graph.status == crate::analysis::AnalysisStatus::Complete,
    )
}

/// The pseudocode of the entry function.
fn pseudocode(file: &[u8]) -> String {
    let limits = Limits {
        max_instructions: 1000,
        max_blocks: 100,
    };
    let graph =
        crate::analysis::analyze_function(&open(file).unwrap(), 0x1000_0000, limits).unwrap();
    let context = crate::decompile::pipeline::Context::current();

    crate::decompile::pipeline::run(&graph, &context)
        .decompilation
        .lines
        .iter()
        .map(|line| line.text.as_str())
        .collect::<Vec<_>>()
        .join("\n")
}

/// The target addresses of a table.
fn destinations(table: &JumpTableEvidence) -> Vec<u64> {
    table
        .entries
        .iter()
        .map(|entry| entry.target_address)
        .collect()
}

/// `cmp bx, 2; ja 0x2e; shl bx, 1; jmp cs:[bx + 0x40]`.
const DENSE_SHORT: [u8; 12] = [
    0x83, 0xfb, 0x02, 0x77, 0x29, 0xd1, 0xe3, 0x2e, 0xff, 0xa7, 0x40, 0x00,
];

/// `cmp bx, 2; jbe +3; jmp 0x2e; shl bx, 1; jmp cs:[bx + 0x40]`.
const DENSE_NEAR: [u8; 15] = [
    0x83, 0xfb, 0x02, 0x76, 0x03, 0xe9, 0x26, 0x00, 0xd1, 0xe3, 0x2e, 0xff, 0xa7, 0x40, 0x00,
];

/// `cmp bx, 2; jbe +3; jmp short 0x2e; nop; shl bx, 1; jmp cs:[bx + 0x40]`.
const DENSE_PADDED: [u8; 15] = [
    0x83, 0xfb, 0x02, 0x76, 0x03, 0xeb, 0x27, 0x90, 0xd1, 0xe3, 0x2e, 0xff, 0xa7, 0x40, 0x00,
];

/// `mov cx, 3; mov bx, 0x40; mov ax, cs:[bx]; cmp ax, [bp-6]; je +7;
/// add bx, 2; loop -13; jmp short 0x2e; jmp cs:[bx + 6]`.
const SPARSE: [u8; 25] = [
    0xb9, 0x03, 0x00, 0xbb, 0x40, 0x00, 0x2e, 0x8b, 0x07, 0x3b, 0x46, 0xfa, 0x74, 0x07, 0x83, 0xc3,
    0x02, 0xe2, 0xf3, 0xeb, 0x19, 0x2e, 0xff, 0x67, 0x06,
];

#[test]
fn dense_switches_resolve_with_every_guard() {
    for code in [&DENSE_SHORT[..], &DENSE_NEAR, &DENSE_PADDED] {
        let (table, complete) = recovered(&switch_program(code, &CASES));
        let table = table.expect("a table");

        assert!(complete);
        assert_eq!(table.encoding, DENSE_ENCODING);
        assert_eq!(table.table_address, 0x1000_0040);
        assert_eq!(table.default_address, Some(0x1000_002e));
        assert_eq!(
            destinations(&table),
            [0x1000_0030, 0x1000_0032, 0x1000_0034]
        );
    }
}

#[test]
fn a_sparse_switch_resolves_with_its_case_values() {
    let rows = [7, 0x20, 0x41, CASES[0], CASES[1], CASES[2]];
    let (table, complete) = recovered(&switch_program(&SPARSE, &rows));
    let table = table.expect("a table");

    assert!(complete);
    assert_eq!(table.encoding, SPARSE_ENCODING);
    assert_eq!(table.table_address, 0x1000_0046);
    assert_eq!(table.index_remap.as_ref().unwrap().bytes, "070020004100");
    assert_eq!(
        destinations(&table),
        [0x1000_0030, 0x1000_0032, 0x1000_0034]
    );
}

#[test]
fn unproven_switches_stay_unresolved() {
    let unresolved = |code: &[u8], rows: &[u16]| {
        assert!(recovered(&switch_program(code, rows)).0.is_none());
    };

    // No guard: the length is unknown.
    unresolved(&DENSE_SHORT[5..], &CASES);
    // A row that leaves the segment, and one that enters the dispatch.
    unresolved(&DENSE_SHORT, &[CASES[0], CASES[1], 0x4000]);
    unresolved(&DENSE_SHORT, &[CASES[0], CASES[1], 0x0005]);
    // A table that runs past the segment.
    let mut far = DENSE_SHORT;
    far[10] = 0x5e;
    unresolved(&far, &CASES);
    // Targets that do not follow the case values.
    let mut apart = SPARSE;
    apart[24] = 0x08;
    unresolved(
        &apart,
        &[7, 0x20, 0x41, CASES[0], CASES[1], CASES[2], CASES[0]],
    );
}

#[test]
fn a_loop_entered_past_its_setup_stays_unresolved() {
    // test ax, ax; je into the loop, with another bx and cx.
    let mut code = vec![0x85, 0xc0, 0x74, 0x06];
    code.extend_from_slice(&SPARSE);
    code[4 + 20] = 0x15;
    let rows = [7, 0x20, 0x41, CASES[0], CASES[1], CASES[2]];

    assert!(recovered(&switch_program(&code, &rows)).0.is_none());
}

#[test]
fn discovery_follows_the_cases() {
    // The second case calls 0x50, which nothing else reaches.
    let mut file = switch_program(&DENSE_SHORT, &[CASES[0], 0x38, CASES[2]]);
    let image = file.len() - 0x60;
    file[image + 0x38..image + 0x3c].copy_from_slice(&[0xe8, 0x15, 0x00, 0xc3]);
    file[image + 0x50] = 0xc3;
    let found = crate::discovery::discover(
        &open(&file).unwrap(),
        crate::discovery::DiscoveryLimits::default(),
    );
    let starts: Vec<_> = found.candidates.iter().map(|found| found.address).collect();

    assert_eq!(starts, [0x1000_0000, 0x1000_0050]);
}

#[test]
fn a_table_may_end_in_the_next_segment_s_first_paragraph() {
    // The far call makes paragraph 4 a segment base, and the table of the
    // segment before it ends 6 bytes later.
    let mut image = vec![0x90; 0x60];
    image[..12].copy_from_slice(&DENSE_SHORT);
    image[0x2e] = 0xc3;
    // call far 4:0010; ret
    image[0x30..0x36].copy_from_slice(&[0x9a, 0x10, 0x00, 0x04, 0x00, 0xc3]);
    for (index, row) in [0x30_u16, 0x2e, 0x35].iter().enumerate() {
        image[TABLE + index * 2..][..2].copy_from_slice(&row.to_le_bytes());
    }
    image[0x50] = 0xcb;
    let (table, _) = recovered(&program(&image, &[(0, 0x33)], (0, 0)));

    assert_eq!(
        destinations(&table.expect("a table")),
        [0x1000_0030, 0x1000_002e, 0x1000_0035]
    );
}

#[test]
fn a_dense_switch_is_printed_as_one() {
    for code in [&DENSE_SHORT[..], &DENSE_NEAR] {
        let text = pseudocode(&switch_program(code, &CASES));

        assert!(text.contains("switch ("), "{text}");
        assert!(text.contains("case 2:"), "{text}");
        assert!(!text.contains("__jump_indirect"), "{text}");
    }
}

#[test]
fn a_sparse_switch_keeps_its_cases_without_a_switch() {
    let rows = [7, 0x20, 0x41, CASES[0], CASES[1], CASES[2]];
    let text = pseudocode(&switch_program(&SPARSE, &rows));

    assert!(text.contains("__jump_indirect"), "{text}");
    assert!(text.contains("L_10000032"), "{text}");
}
