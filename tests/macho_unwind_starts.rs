//! Function starts from the compact unwind index of a Mach-O arm64 image,
//! on a synthetic image laid out by hand from `<mach-o/loader.h>` and
//! `<mach-o/compact_unwind_encoding.h>`. Expected values are the values
//! written into the fixture.

mod common;
#[path = "objc_builder.rs"]
mod objc_builder;

use objc_builder::*;
use zword::discovery::{self, CandidateConfidence, CandidateEvidence, DiscoveryLimits};
use zword::image::Image;
use zword::{store, sweep};

const CODE: u32 = S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS;
const RET: u32 = 0xd65f_03c0;
const FUNCTIONS: [u64; 3] = [0x1000, 0x1010, 0x1020];
const TEXT_END: u64 = 0x1100;
const UNWIND: u64 = 0x1800;
/// `UNWIND_ARM64_MODE_FRAMELESS`: a function row with no LSDA.
const FRAMELESS: u32 = 0x0200_0000;

/// Three functions that return at once. Nothing calls them, the image has
/// no `LC_FUNCTION_STARTS` and no symbol table, and the compact unwind
/// index has one regular second-level page with a row for each.
fn fixture() -> MachO {
    let mut m = MachO::new(CPU_TYPE_ARM64);
    m.section("__TEXT", "__text", 0x1000, TEXT_END - 0x1000, CODE);
    for function in FUNCTIONS {
        m.u32(BASE + function, RET);
    }
    // Header (28 bytes), two first-level rows, then the page.
    const INDEX: u32 = 28;
    const PAGE: u32 = INDEX + 2 * 12;
    let rows = FUNCTIONS.len() as u32;
    m.section(
        "__TEXT",
        "__unwind_info",
        UNWIND,
        u64::from(PAGE + 8 + rows * 8),
        0,
    );
    let unwind = BASE + UNWIND;
    let header = [
        1,     // version
        INDEX, // common encodings: none
        0, INDEX, // personalities: none
        0, INDEX, // first-level index
        2,
    ];
    for (index, value) in header.into_iter().enumerate() {
        m.u32(unwind + index as u64 * 4, value);
    }
    // The page's first function, its offset and its (empty) LSDA index;
    // then the sentinel row that ends the page's functions.
    let first_level = [FUNCTIONS[0] as u32, PAGE, PAGE, TEXT_END as u32, 0, PAGE];
    for (index, value) in first_level.into_iter().enumerate() {
        m.u32(unwind + u64::from(INDEX) + index as u64 * 4, value);
    }
    let page = unwind + u64::from(PAGE);
    m.u32(page, 2); // UNWIND_SECOND_LEVEL_REGULAR
    m.u16(page + 4, 8);
    m.u16(page + 6, rows as u16);
    for (index, function) in FUNCTIONS.into_iter().enumerate() {
        m.u32(page + 8 + index as u64 * 8, function as u32);
        m.u32(page + 12 + index as u64 * 8, FRAMELESS);
    }
    m
}

/// A sweep's discovery starts a function at every function-entry row of
/// the compact unwind index. The discovery that the function index and the
/// code index read takes no such start: those indexes keep their candidates.
#[test]
fn sweep_discovery_starts_functions_at_the_rows_of_the_compact_unwind_index() {
    let scratch = common::Scratch::new("macho-unwind-starts");
    let source = scratch.file("unwind.macho", &fixture().finish());
    let image = Image::open(&source).unwrap();
    let index = discovery::discover(&image, DiscoveryLimits::default());
    assert!(
        index
            .candidates
            .iter()
            .all(|candidate| !candidate.evidence.contains(&CandidateEvidence::UnwindTable)),
        "{:?}",
        index.candidates
    );
    let root = scratch.path().join("store");
    let binary = store::snapshot_input(&source, &root, 1 << 20)
        .unwrap()
        .binary_id;
    let prepared = sweep::prepare_sweep(&root, &binary, DiscoveryLimits::default()).unwrap();
    assert!(
        !prepared
            .discovery_warnings
            .iter()
            .any(|warning| warning.contains("compact unwind")),
        "{:?}",
        prepared.discovery_warnings
    );
    let page = sweep::read_sweep_page(&root, &binary, &prepared.sweep_id, 0, 64).unwrap();
    assert_eq!(page.entries.len(), prepared.candidate_count);
    for function in FUNCTIONS {
        let address = BASE + function;
        let candidate = page
            .entries
            .iter()
            .map(|entry| &entry.candidate)
            .find(|candidate| candidate.address == address)
            .unwrap_or_else(|| panic!("{address:#x} is no candidate"));
        assert_eq!(
            candidate.confidence,
            CandidateConfidence::UnwindTable,
            "{address:#x}"
        );
        assert_eq!(
            candidate.evidence,
            [CandidateEvidence::UnwindTable],
            "{address:#x}"
        );
    }
}
