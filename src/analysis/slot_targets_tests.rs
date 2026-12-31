// Calls through rebased pointer slots and constant `BR`s, on an authored
// Mach-O arm64e image with chained fixups.
use super::*;
use crate::analysis::AnalysisProfile;
use crate::macho_fixups::format;

#[path = "../../tests/fixtures/macho_fixups/builder.rs"]
mod fixture;

const BASE: u64 = 0x1_0000_0000;
const CALLER: u64 = BASE + fixture::CODE;
const CALLEE: u64 = CALLER + 0x40;
const SLOT: u64 = BASE + fixture::DATA;
/// An authenticated rebase of `ARM64E_USERLAND24` to the callee: IA key,
/// diversity 0, the slot's address as the modifier.
const AUTH_REBASE: u64 = 1 << 63 | 1 << 48 | (CALLEE - BASE);

#[test]
fn the_encodings_decode_as_the_architecture_defines_them() {
    // adrp x16, 0xa1000 at 0xa1cc4; add x16, x16, #0xd04.
    assert_eq!(adrp(0x9000_0010, 0xa1cc4), Some((16, 0xa1000)));
    assert_eq!(add_immediate(0x9134_1210), Some((16, 16, 0xd04)));
    // add x0, x0, #1, lsl #12
    assert_eq!(add_immediate(0x9140_0400), Some((0, 0, 0x1000)));
    // ldr x16, [x17]; ldr x8, [x8, #0x10]
    assert_eq!(load_unsigned(0xf940_0230), Some((16, 17, 0)));
    assert_eq!(load_unsigned(0xf940_0908), Some((8, 8, 0x10)));
    // cbnz x16 reads it; mov x16, x0 writes it; str x16, [sp] reads it;
    // str x0, [x16], #8 writes it back; ldp x15, x16, [sp] writes it.
    assert!(!may_write(0xb500_0050, 16));
    assert!(may_write(0xaa00_03f0, 16));
    assert!(!may_write(0xf900_03f0, 16));
    assert!(may_write(0xf800_8600, 16));
    assert!(may_write(0xa940_43ef, 16));
    // add x0, x1, x2 does not name x16.
    assert!(!may_write(0x8b02_0020, 16));
}

/// The caller (at `CALLER`): `adrp x17, slot; add x17, x17, #0; ldr x16,
/// [x17]; blraa x16, x17; add x0, x9, x8; ret`. The callee (at `CALLEE`):
/// `adrp x16, page; add x16, x16, #0x80; br x16`, and at `CALLER + 0x80`
/// `mov x9, #1; ret`. The slot, in `__DATA_CONST,__auth_ptr`, holds `raw`.
fn image_bytes(raw: u64, blraa: u32) -> Vec<u8> {
    let starts = fixture::SegmentStarts {
        page_size: 0x4000,
        pointer_format: format::ARM64E_USERLAND24,
        segment_offset: fixture::DATA,
        max_valid_pointer: 0,
        page_count: 1,
        page_starts: vec![0],
    };
    let blob = fixture::chained(
        &[None, Some(starts), None],
        1,
        &[fixture::Import::Plain(2, false, 1)],
        0,
        b"\0_unused\0",
    );
    let code: [(u64, u32); 11] = [
        (0x00, 0xf000_0011), // adrp x17, +3 pages (the slot's page)
        (0x04, 0x9100_0231), // add x17, x17, #0
        (0x08, 0xf940_0230), // ldr x16, [x17]
        (0x0c, blraa),       // blraa x16, x17
        (0x10, 0x8b08_0120), // add x0, x9, x8
        (0x14, 0xd65f_03c0), // ret
        (0x40, 0x9000_0010), // adrp x16, this page
        (0x44, 0x9102_0210), // add x16, x16, #0x80
        (0x48, 0xd61f_0200), // br x16
        (0x80, 0xd280_0029), // mov x9, #1
        (0x84, 0xd65f_03c0), // ret
    ];
    let mut slots = vec![fixture::slot64(fixture::DATA, raw)];
    for (offset, word) in code {
        slots.push(fixture::slot32(fixture::CODE + offset, word));
    }
    let mut bytes = fixture::image(
        fixture::CPU_TYPE_ARM64,
        fixture::ARM64E_PAC00,
        BASE,
        fixture::Fixups::Chained(blob),
        &slots,
    );
    let old_section = b"__const\0\0\0\0\0\0\0\0\0__DATA_CONST\0\0\0\0";
    let section_offset = bytes
        .windows(old_section.len())
        .position(|window| window == old_section)
        .unwrap();
    bytes[section_offset..section_offset + b"__auth_ptr".len()].copy_from_slice(b"__auth_ptr");
    bytes
}

fn graph_of(bytes: &[u8], entry: u64, profile: AnalysisProfile) -> FunctionGraph {
    let root = crate::strings::fixtures::Scratch::new("slot-targets");
    let binary_id = crate::strings::import_fixture(&root.0, bytes);
    let snapshot = crate::store::open_snapshot(&root.0, &binary_id).unwrap();
    let image = Image::open(&snapshot).unwrap();
    crate::analysis::analyze_function_with_profile(
        &image,
        entry,
        crate::callee_effects::SUMMARY_LIMITS,
        profile,
        None,
    )
    .unwrap()
}

const BLRAA_X16_X17: u32 = 0xd73f_0a11;

fn patch_words(bytes: &mut [u8], offset: u64, words: &[u32]) {
    let start = (fixture::CODE + offset) as usize;
    for (chunk, word) in bytes[start..].as_chunks_mut::<4>().0.iter_mut().zip(words) {
        chunk.copy_from_slice(&word.to_le_bytes());
    }
}

#[test]
fn preview_conversions_use_the_current_macho_profile() {
    let mut bytes = image_bytes(AUTH_REBASE, BLRAA_X16_X17);
    patch_words(
        &mut bytes,
        0x40,
        &[
            0x4e61_d820, // scvtf v0.2d, v1.2d
            0x3d80_0000, // str q0, [x0]
            0x6ea2_d420, // fabd v0.4s, v1.4s, v2.4s
            0x3d80_0400, // str q0, [x0, #16]
            0xd65f_03c0, // ret
        ],
    );
    let root = crate::strings::fixtures::Scratch::new("preview-conversions");
    let source = root.0.join("conversions.macho");
    std::fs::write(&source, &bytes).unwrap();
    let result = crate::native_preview::preview_native_function(
        &source,
        &root.0.join("store"),
        bytes.len() as u64,
        CALLEE,
        Default::default(),
    )
    .unwrap();
    let text = result
        .lines
        .iter()
        .map(|line| line.line.text.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(text.contains("lane_bits64_convert_from_signed"), "{text}");
    assert!(text.contains("lane_bits32_absolute_difference"), "{text}");
    assert!(!text.contains("__opaque"), "{text}");
}

fn check_branch_proof_rejected(bytes: &[u8], jump: u64) {
    use crate::analysis::AnalysisStatus;

    // The old plans must still produce the original graph and its pins.
    for profile in [
        AnalysisProfile::PreDylinkerTables,
        AnalysisProfile::PreBranchProofs,
    ] {
        let saved = graph_of(bytes, CALLEE, profile);
        assert_eq!(saved.status, AnalysisStatus::Complete);
        assert!(
            saved
                .warnings
                .iter()
                .any(|warning| warning.starts_with(&format!(
                    "{}jump at 0x{jump:x} to 0x{:x}:",
                    crate::analysis::REGISTER_BRANCH_WARNING_PREFIX,
                    CALLER + 0x80
                ))),
            "{:?}",
            saved.warnings
        );
    }
    let current = graph_of(bytes, CALLEE, AnalysisProfile::Current);
    assert_eq!(current.status, AnalysisStatus::Partial);
    assert!(
        current
            .warnings
            .contains(&format!("unresolved indirect branch at 0x{jump:x}"))
    );
    assert!(
        !current
            .warnings
            .iter()
            .any(|warning| warning.starts_with(crate::analysis::REGISTER_BRANCH_WARNING_PREFIX))
    );
    assert!(
        current
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .find(|record| record.address == jump)
            .unwrap()
            .successors
            .is_empty()
    );
}

#[test]
fn a_callers_register_target_is_private_to_its_own_traversal() {
    use crate::analysis::{callee_keeps, register_branches};
    let _targets = register_branches::enter();
    assert!(register_branches::insert(CALLER, CALLEE));
    for (profile, shared) in [
        (AnalysisProfile::PreBranchProofs, Some(CALLEE)),
        (AnalysisProfile::Current, None),
    ] {
        let _profile = callee_keeps::enter(Some(callee_keeps::Setting {
            profile,
            system_summaries: true,
            auth_slots: true,
            dylinker_tables: true,
        }));
        assert_eq!(register_branches::target::<true>(CALLER), Some(CALLEE));
        assert_eq!(register_branches::target::<false>(CALLER), shared);
    }
}

#[test]
fn a_branch_proof_cannot_use_a_back_edge_to_cross_the_function_entry() {
    let mut bytes = image_bytes(AUTH_REBASE, BLRAA_X16_X17);
    patch_words(
        &mut bytes,
        0x40,
        &[
            0xb500_0040, // cbnz x0, +8
            0xd61f_0200, // br x16 (unknown on first visit)
            0x9000_0010, // adrp x16, this page
            0x9102_0210, // add x16, x16, #0x80
            0xd280_0000, // mov x0, #0
            0x17ff_fffb, // b entry
        ],
    );
    check_branch_proof_rejected(&bytes, CALLEE + 4);
}

#[test]
fn a_branch_proof_must_survive_the_edges_it_adds() {
    let mut bytes = image_bytes(AUTH_REBASE, BLRAA_X16_X17);
    patch_words(
        &mut bytes,
        0x80,
        &[
            0xd280_0010, // mov x16, #0
            0x17ff_fff1, // b +0x48 (back to br x16, past the write)
        ],
    );
    check_branch_proof_rejected(&bytes, CALLEE + 8);
}

/// Under `Current` (sweeps from v168) the callee's `BR` goes to the address
/// its ADRP and ADD form, and its graph is complete; under `PreAuthSlots`
/// (v164 to v167) the jump stays unresolved.
#[test]
fn a_br_to_the_address_an_adrp_and_add_form_is_followed_under_current() {
    let bytes = image_bytes(AUTH_REBASE, BLRAA_X16_X17);
    let current = graph_of(&bytes, CALLEE, AnalysisProfile::Current);
    assert_eq!(current.status, crate::analysis::AnalysisStatus::Complete);
    let jump = CALLEE + 8;
    let target = CALLER + 0x80;
    assert!(
        current
            .warnings
            .iter()
            .any(|warning| warning.starts_with(&format!(
                "{}jump at 0x{jump:x} to 0x{target:x}:",
                crate::analysis::REGISTER_BRANCH_WARNING_PREFIX
            ))),
        "{:?}",
        current.warnings
    );
    let before = graph_of(&bytes, CALLEE, AnalysisProfile::PreAuthSlots);
    assert!(
        before
            .warnings
            .contains(&format!("unresolved indirect branch at 0x{jump:x}")),
        "{:?}",
        before.warnings
    );
}

/// Under `Current` the caller's `BLRAA` through the slot, which its chained
/// fixup rebases to the callee signed with the IA key and the slot's
/// address, is recorded as a call of the callee, with the callee's summary:
/// it writes X16 and X9 and keeps X8. Under `PreAuthSlots` nothing is recorded, and
/// a slot whose signature the call does not check (`BLRAB`) or that is not
/// signed is not resolved.
#[test]
fn a_call_through_a_rebased_auth_slot_is_a_call_of_its_target_under_current() {
    let bytes = image_bytes(AUTH_REBASE, BLRAA_X16_X17);
    let current = graph_of(&bytes, CALLER, AnalysisProfile::Current);
    let call = CALLER + 0xc;
    assert!(
        current.warnings.contains(&format!(
            "{}call at 0x{call:x} to 0x{CALLEE:x}: slot 0x{SLOT:x} of __auth_ptr, which its \
             chained fixup rebases there",
            crate::analysis::SLOT_CALL_WARNING_PREFIX
        )),
        "{:?}",
        current.warnings
    );
    let parsed = |prefix| {
        current
            .warnings
            .iter()
            .flat_map(|warning| crate::callee_effects::parse_warning(prefix, warning))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        parsed(crate::callee_effects::CALLEE_WRITES_WARNING_PREFIX),
        [(CALLEE, vec!["x16".to_owned(), "x9".to_owned()])]
    );
    assert!(
        parsed(crate::callee_effects::CALLEE_PRESERVES_WARNING_PREFIX)
            .iter()
            .any(|(callee, kept)| *callee == CALLEE && kept.iter().any(|name| name == "x8")),
        "{:?}",
        current.warnings
    );
    let slot_call = |graph: &FunctionGraph| {
        graph.warnings.iter().any(|warning| {
            warning.starts_with(crate::analysis::SLOT_CALL_WARNING_PREFIX)
                || warning.starts_with(crate::callee_effects::CALLEE_WRITES_WARNING_PREFIX)
        })
    };
    assert!(!slot_call(&graph_of(
        &bytes,
        CALLER,
        AnalysisProfile::PreAuthSlots
    )));
    // BLRAB checks the IB key, which the loader did not sign with.
    let blrab = image_bytes(AUTH_REBASE, 0xd73f_0e11);
    assert!(!slot_call(&graph_of(
        &blrab,
        CALLER,
        AnalysisProfile::Current
    )));
    // A plain rebase is not what BLRAA checks.
    let plain = image_bytes(CALLEE - BASE, BLRAA_X16_X17);
    assert!(!slot_call(&graph_of(
        &plain,
        CALLER,
        AnalysisProfile::Current
    )));
}

#[test]
fn slot_calls_require_a_read_only_rebase() {
    let mut got = image_bytes(AUTH_REBASE, BLRAA_X16_X17);
    let section = got
        .windows(10)
        .position(|name| name == b"__auth_ptr")
        .unwrap();
    got[section..section + 10].copy_from_slice(b"__got\0\0\0\0\0");
    // The same __got slot is eligible in __DATA_CONST.
    let proven = graph_of(&got, CALLER, AnalysisProfile::Current);
    assert_eq!(
        crate::decompile::profile::slot_calls_of(&proven),
        [(CALLER + 12, CALLEE)]
    );
    // Rename both the segment and its section's segment field. The fixture
    // already gives this segment read and write permissions.
    for start in [section - 72 + 8, section + 16] {
        assert_eq!(&got[start..start + 12], b"__DATA_CONST");
        got[start + 6..start + 12].fill(0);
    }
    // Authenticated bind of import 0, with the same key and diversity.
    let bind = image_bytes(1 << 63 | 1 << 62 | 1 << 48, BLRAA_X16_X17);
    for (bytes, section, target) in [
        (
            &got,
            ("__DATA", "__got"),
            FixupTarget::Rebase {
                target: CALLEE,
                high8: 0,
            },
        ),
        (
            &bind,
            ("__DATA_CONST", "__auth_ptr"),
            FixupTarget::Bind {
                import: 0,
                addend: 0,
            },
        ),
    ] {
        let root = crate::strings::fixtures::Scratch::new("slot-fixup");
        let binary_id = crate::strings::import_fixture(&root.0, bytes);
        let snapshot = crate::store::open_snapshot(&root.0, &binary_id).unwrap();
        let image = Image::open(&snapshot).unwrap();
        let table = image.macho_fixups().unwrap();
        assert_eq!(table.status, FixupStatus::Complete);
        assert_eq!(table.section_of(SLOT), Some(section));
        assert_eq!(table.at(SLOT).unwrap().target, target);
        assert!(slot_calls(&image, &proven).is_empty());
    }
}

#[test]
fn slot_calls_require_the_slot_address_as_modifier_and_a_straight_line_load() {
    let wrong_register = image_bytes(AUTH_REBASE, 0xd73f_0a0f); // blraa x16, x15
    let mut offset = image_bytes(AUTH_REBASE, BLRAA_X16_X17);
    // Load the very same slot but authenticate with its address minus 8.
    patch_words(
        &mut offset,
        0,
        &[
            0xd000_0011, // adrp x17, +2 pages
            0x913f_e231, // add x17, x17, #0xff8
            0xf940_0630, // ldr x16, [x17, #8]
        ],
    );
    let mut reentry = image_bytes(AUTH_REBASE, BLRAA_X16_X17);
    // A second path into the load bypasses the address calculation.
    patch_words(&mut reentry, 0x10, &[0xb5ff_ffc0]); // cbnz x0, -8
    for bytes in [wrong_register, offset, reentry] {
        let graph = graph_of(&bytes, CALLER, AnalysisProfile::Current);
        assert!(graph.blocks.iter().flat_map(|b| &b.instructions).any(|r| {
            r.address == CALLER + 12 && r.flow == "indirect_call" && !r.successors.is_empty()
        }));
        assert!(crate::decompile::profile::slot_calls_of(&graph).is_empty());
    }
}

/// Under semantic profile bit 68, which the caller's graph selects, its
/// call through the slot is a direct call of the callee, with the callee's
/// summary: the X8 the caller adds after the call is the one it had before
/// it. Below the bit the text keeps the authenticated indirect call.
#[test]
fn the_slot_call_layer_prints_a_direct_call_of_the_slot_target() {
    use crate::decompile::calls::NoCallees;
    use crate::decompile::{pipeline, profile};
    let bytes = image_bytes(AUTH_REBASE, BLRAA_X16_X17);
    let graph = graph_of(&bytes, CALLER, AnalysisProfile::Current);
    assert_eq!(profile::slot_calls_of(&graph), [(CALLER + 0xc, CALLEE)]);
    let current = pipeline::run_with(&graph, &pipeline::Context::current(), &NoCallees);
    assert!(current.profile.has_slot_calls());
    let text = current.decompilation.text();
    assert!(text.contains("sub_100001040("), "{text}");
    assert!(!text.contains("pointer_auth"), "{text}");
    assert!(!text.contains("unknown_x8"), "{text}");
    let below = profile::without_slot_calls(profile::current());
    let before = pipeline::run_with(&graph, &pipeline::Context::for_profile(below), &NoCallees);
    assert!(!before.profile.has_slot_calls());
    let text = before.decompilation.text();
    assert!(text.contains("pointer_auth"), "{text}");
    assert!(!text.contains("sub_100001040("), "{text}");
    // A graph without the evidence keeps the profile below the bit.
    let earlier = graph_of(&bytes, CALLER, AnalysisProfile::PreAuthSlots);
    assert!(profile::slot_calls_of(&earlier).is_empty());
    assert!(!profile::for_graph(profile::current(), &earlier).has_slot_calls());
}
