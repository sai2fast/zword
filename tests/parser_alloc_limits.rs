//! Crafted inputs for the parser security review of 2026-12-02 whose effect
//! is memory: each test measures the peak of live heap bytes while a parser
//! runs on a scaled-down trigger, with a counting global allocator. The
//! inputs are sized so that the unfixed code used tens to a few hundred
//! megabytes here (not the gigabytes of the review's full-size triggers).

// With `--features mimalloc`, `zword` itself installs a `#[global_allocator]`,
// so this binary cannot install its counting allocator; every test here
// depends on those counters to check peak live heap bytes.
#![cfg(not(feature = "mimalloc"))]
// The counting global allocator below wraps `System`; this test binary is
// the only code it affects (the package denies unsafe code elsewhere).
#![allow(unsafe_code)]

#[path = "dyld_builder/mod.rs"]
mod dyld_builder;

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use dyld_builder::*;
use zword::dyld_slide::{SlideInfo, SlideStatus};
use zword::{dyld_objc, dyld_reader::DyldFiles, dyld_symbols};

struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every method passes the caller's pointer and layout on to the system
// allocator unchanged. Around that it only does atomic arithmetic on byte
// counts, which neither allocates nor unwinds: `LIVE` counts the bytes of live
// blocks, so the sums fit.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller guarantees a layout of nonzero size.
        let pointer = unsafe { System.alloc(layout) };
        if !pointer.is_null() {
            let live = LIVE.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            PEAK.fetch_max(live, Ordering::Relaxed);
        }
        pointer
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
        // SAFETY: the caller guarantees that `pointer` is a live block of this
        // allocator with this layout, and all its blocks are the system's.
        unsafe { System.dealloc(pointer, layout) }
    }
    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: as for `dealloc`, and the caller guarantees that `new_size`
        // is valid for the layout's alignment.
        let new = unsafe { System.realloc(pointer, layout, new_size) };
        if !new.is_null() {
            if new_size >= layout.size() {
                let grown = new_size - layout.size();
                let live = LIVE.fetch_add(grown, Ordering::Relaxed) + grown;
                PEAK.fetch_max(live, Ordering::Relaxed);
            } else {
                LIVE.fetch_sub(layout.size() - new_size, Ordering::Relaxed);
            }
        }
        new
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// One measurement at a time: the counters are process-wide.
static MEASURING: Mutex<()> = Mutex::new(());

/// Run `work`; its result and the most heap bytes live above the level at
/// the start.
fn peak_of<T>(work: impl FnOnce() -> T) -> (T, usize) {
    let _guard = MEASURING
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let before = LIVE.load(Ordering::Relaxed);
    PEAK.store(before, Ordering::Relaxed);
    let result = work();
    let peak = PEAK.load(Ordering::Relaxed).saturating_sub(before);
    (result, peak)
}

const MIB: usize = 1 << 20;

fn uleb_bytes(value: u64) -> Vec<u8> {
    let mut out = Vec::new();
    uleb(value, &mut out);
    out
}

/// H7: one 16,000-byte edge, then a chain of nodes that each name the next
/// node 255 times through empty edges. Every child got its own copy of the
/// 16 KiB name before the walk checked whether the node had been seen; the
/// copies of 254 children a level stayed queued (160 MB for the 40 levels
/// here, tens of gigabytes for a 32 MiB trie).
#[test]
fn trie_children_under_a_long_edge_do_not_copy_the_name() {
    let levels = 40usize;
    let level_bytes = 2 + 255 * 4;
    let mut trie = vec![0u8, 1];
    trie.extend(vec![b'a'; 16_000]);
    trie.push(0);
    let first = trie.len() + 3;
    trie.extend([
        0x80 | (first & 0x7f) as u8,
        0x80 | ((first >> 7) & 0x7f) as u8,
        (first >> 14) as u8,
    ]);
    assert_eq!(trie.len(), first);
    for level in 0..levels {
        let next = first + (level + 1) * level_bytes;
        trie.extend([0, 255]);
        for _ in 0..255 {
            trie.push(0);
            trie.extend([
                0x80 | (next & 0x7f) as u8,
                0x80 | ((next >> 7) & 0x7f) as u8,
                (next >> 14) as u8,
            ]);
        }
    }
    // The last level's target: a terminal with a regular export.
    let info = regular_export(0x10);
    trie.extend(uleb_bytes(info.len() as u64));
    trie.extend(&info);
    trie.push(0);

    let (walk, peak) = peak_of(|| dyld_symbols::walk_export_trie(&trie, 0x1000, &[], 1 << 20));
    assert!(
        peak < 4 * MIB,
        "a {}-byte trie held {} MiB while it was walked",
        trie.len(),
        peak / MIB
    );
    // The shared nodes are reported, and the one export is still found.
    assert!(!walk.complete);
    assert!(
        walk.issues
            .iter()
            .any(|issue| issue.contains("reached twice"))
    );
    assert_eq!(walk.exports.len(), 1);
    assert_eq!(walk.exports[0].name.len(), 16_000);
}

/// H7: 255 terminals under one 16,000-byte edge are 4 MB of names from an
/// 18 KB trie. Names are bounded by 32 times the trie plus 1 MiB; the walk
/// stops there and says so.
#[test]
fn trie_export_names_stop_at_the_name_budget() {
    let info = regular_export(0x10);
    let mut trie = vec![0u8, 1];
    trie.extend(vec![b'a'; 16_000]);
    trie.push(0);
    let hub = trie.len() + 3;
    trie.extend([
        0x80 | (hub & 0x7f) as u8,
        0x80 | ((hub >> 7) & 0x7f) as u8,
        (hub >> 14) as u8,
    ]);
    let leaves = hub + 2 + 255 * 5;
    let leaf_bytes = 1 + info.len() + 1;
    trie.extend([0, 255]);
    for child in 0..255usize {
        let leaf = leaves + child * leaf_bytes;
        trie.extend([1 + child as u8, 0]);
        trie.extend([
            0x80 | (leaf & 0x7f) as u8,
            0x80 | ((leaf >> 7) & 0x7f) as u8,
            (leaf >> 14) as u8,
        ]);
    }
    assert_eq!(trie.len(), leaves);
    for _ in 0..255 {
        trie.push(info.len() as u8);
        trie.extend(&info);
        trie.push(0);
    }
    let budget = 32 * trie.len() + MIB;
    let (walk, peak) = peak_of(|| dyld_symbols::walk_export_trie(&trie, 0x1000, &[], 1 << 20));
    assert!(!walk.complete);
    assert!(
        walk.issues
            .iter()
            .any(|issue| issue.contains("export names exceed")),
        "{:?}",
        walk.issues
    );
    assert_eq!(walk.exports.len(), budget / 16_001);
    assert!(peak < 8 * MIB, "{} MiB", peak / MIB);

    // A trie of short names is far inside the budget.
    let small = export_trie(&[("_a", regular_export(1)), ("_b", regular_export(2))]);
    let walk = dyld_symbols::walk_export_trie(&small, 0x1000, &[], 16);
    assert!(walk.complete, "{:?}", walk.issues);
    assert_eq!(walk.exports.len(), 2);
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "zword-parser-alloc-{name}-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// H5: an `__objc_selrefs` section header declaring millions of slots. One
/// vector entry per declared slot was pushed before the page was taken
/// (3 million slots here: 24 MB for a one-row page; the declared maximum
/// of 2^60 slots aborted the process).
#[test]
fn selector_references_page_before_collecting() {
    let dir = scratch("selrefs");
    let path = build(&Spec::new(Arch::Arm64, Slide::V2)).write(&dir, "cache");
    let files = DyldFiles::open(&path).unwrap();
    let mut layout = (*files.layout(1).unwrap()).clone();
    let section = layout
        .sections
        .iter_mut()
        .find(|section| section.name == "__objc_selrefs")
        .unwrap();
    section.size = 8 * 3_000_000;
    let ((rows, total), peak) =
        peak_of(|| dyld_objc::selector_references(&files, &layout, 0, 1).unwrap());
    assert_eq!(total, 3_000_000, "the total is the declared count");
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].slot, SELREFS);
    assert_eq!(rows[0].selector.as_deref(), Some("doThing"));
    assert!(peak < 2 * MIB, "a one-row page held {} MiB", peak / MIB);

    // An offset past the declared slots is an empty page, not an error.
    let (rows, total) = dyld_objc::selector_references(&files, &layout, 3_000_000, 8).unwrap();
    assert!(rows.is_empty());
    assert_eq!(total, 3_000_000);
    let _ = std::fs::remove_dir_all(dir);
}

/// H5 at the size a section header can declare. Not run against the
/// unfixed code: it allocated until the process was killed.
#[test]
fn selector_references_at_the_declared_maximum() {
    let dir = scratch("selrefs-max");
    let path = build(&Spec::new(Arch::Arm64, Slide::V2)).write(&dir, "cache");
    let files = DyldFiles::open(&path).unwrap();
    let mut layout = (*files.layout(1).unwrap()).clone();
    let section = layout
        .sections
        .iter_mut()
        .find(|section| section.name == "__objc_selrefs")
        .unwrap();
    section.size = 0x7fff_ffff_ffff_fff8;
    let ((rows, total), peak) =
        peak_of(|| dyld_objc::selector_references(&files, &layout, 0, 1).unwrap());
    assert_eq!(total, 0x0fff_ffff_ffff_ffff);
    assert_eq!(rows.len(), 1);
    assert!(peak < 2 * MIB);
    let _ = std::fs::remove_dir_all(dir);
}

/// M8: method entries with no implementation are examined and not kept, so
/// they never counted toward the caller's limit (the review's case: 2^18
/// class records sharing 4,096 lists of 65,536 entries). Every entry
/// examined is a step now. The builder's list is overwritten with 399
/// zeroed entries and walked with a budget of 100 steps: the walk stops
/// there and says a limit was reached. With the cache reader's own limit
/// (2^20 names: 16.8 million steps) the list is read whole.
#[test]
fn method_entries_that_are_not_kept_count_toward_the_step_budget() {
    let dir = scratch("methods");
    let mut built = build(&Spec::new(Arch::Arm64, Slide::V2));
    let main = &mut built.files[0].1;
    let at = (METHOD_LIST - B) as usize;
    // The builder's list header: small entries with direct selectors.
    assert_eq!(main[at..at + 8], [12, 0, 0, 0xC0, 1, 0, 0, 0]);
    // 24-byte pointer entries, all zero: selector 0, implementation 0.
    let end = (T1 + 0x3000 - B) as usize;
    let entries = (end - (at + 8)) / 24;
    assert_eq!(entries, 399);
    main[at..end].fill(0);
    main[at..at + 4].copy_from_slice(&24u32.to_le_bytes());
    main[at + 4..at + 8].copy_from_slice(&(entries as u32).to_le_bytes());
    let path = built.write(&dir, "cache");
    let files = DyldFiles::open(&path).unwrap();
    let layout = files.layout(1).unwrap();

    let (names, reason) = dyld_objc::method_names_with_budget(&files, &layout, 1, 100).unwrap();
    assert!(names.is_empty());
    let reason = reason.expect("the walk is partial");
    assert!(
        reason.contains("limit was reached") && reason.contains("100 of 100"),
        "{reason}"
    );
    assert_eq!(dyld_objc::method_step_budget(1 << 20), (1 << 24) + 1024);
    let (names, reason) = dyld_objc::method_names(&files, &layout, 1 << 20).unwrap();
    assert!(names.is_empty());
    assert_eq!(reason, None);
    let _ = std::fs::remove_dir_all(dir);
}

/// H10: a v2 extras table of zeros (no end bit) over a page whose slots
/// form one chain. Every extras entry walked the whole chain again and
/// pushed its 512 fixups; duplicates were dropped only after the loop
/// (4,000 entries here: 2 million fixups; the table may hold 2^25).
#[test]
fn slide_extras_that_restart_one_chain_fail_the_page() {
    for version in [2u32, 4] {
        let extras = 4000u32;
        let mut info = Vec::new();
        for field in [version, 4096, 40, 1, 42, extras] {
            info.extend(field.to_le_bytes());
        }
        let (mask, link): (u64, u64) = if version == 2 {
            (0x00ff_ff00_0000_0000, 2 << 40)
        } else {
            (0xc000_0000, 1 << 30)
        };
        info.extend(mask.to_le_bytes());
        info.extend(0_u64.to_le_bytes());
        // One page that uses extras from index 0; extras all zero.
        info.extend(0x8000_u16.to_le_bytes());
        info.extend(vec![0u8; extras as usize * 2]);
        let parsed = SlideInfo::parse(&info).unwrap();
        // Every slot links to the next one; the last ends the chain.
        let mut page = vec![0_u8; 4096];
        let (width, slots) = if version == 2 { (8, 512) } else { (4, 1024) };
        for slot in 0..slots - 1 {
            page[slot * width..slot * width + width].copy_from_slice(&link.to_le_bytes()[..width]);
        }
        let (decoded, peak) = peak_of(|| parsed.decode_page(0, &page, 8));
        assert_eq!(decoded.status, SlideStatus::Failed, "v{version}");
        assert!(
            decoded
                .issue
                .as_deref()
                .is_some_and(|issue| issue.contains("overlap")),
            "v{version}: {:?}",
            decoded.issue
        );
        assert!(decoded.fixups.len() <= 1024);
        assert!(peak < MIB, "v{version}: {} KiB", peak >> 10);
    }
}

/// Security review L1: a v2 delta mask that covers the high bits gives a
/// delta near 2^64; `offset + width` wrapped past the page check (a panic
/// in a checked build, an out-of-range slice in the shipping one). The
/// chain is now reported as leaving the page.
#[test]
fn slide_chain_delta_near_the_address_space_leaves_the_page() {
    let mut info = Vec::new();
    for field in [2_u32, 4096, 40, 1, 42, 0] {
        info.extend(field.to_le_bytes());
    }
    info.extend(0xffff_ffff_ffff_fffc_u64.to_le_bytes());
    info.extend(0_u64.to_le_bytes());
    info.extend(2_u16.to_le_bytes()); // the chain starts at byte 8
    let mut read = |_: u64, bytes: &mut [u8]| -> anyhow::Result<()> {
        bytes.fill(0xff);
        Ok(())
    };
    let (fixups, problems) =
        zword::dyld_cache::decode_slide_pages(&info, 0x1_8000_0000, 0..1, &mut read, 1 << 20);
    assert!(fixups.len() <= 1, "{} fixups", fixups.len());
    assert!(
        problems
            .iter()
            .any(|problem| problem.contains("leaves the page") || problem.contains("delta mask")),
        "{problems:?}"
    );
}
