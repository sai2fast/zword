//! A PE x64 exception directory at the scale of a large program, and the
//! hostile directories next to it, with time and memory observed.
//!
//! Every reader up to sweep v124 left a directory of more than 65,536 rows
//! "not indexed", so every function of a browser, a game engine or any other
//! large Windows program came back partial. The images are generated here,
//! so every expected answer follows from their construction. This file
//! holds one default test: the allocator's counters are process-wide, and a
//! second concurrent test would be counted.

mod common;

use std::time::{Duration, Instant};

use common::{Scratch, allocation_peaks};
use zword::{
    analysis::{AnalysisStatus, FunctionGraph, Limits, analyze_function},
    image::Image,
};

// With `--features mimalloc`, `zword` installs its own `#[global_allocator]`.
#[cfg(not(feature = "mimalloc"))]
#[global_allocator]
static ALLOCATOR: common::CountingAllocator = common::CountingAllocator;

const BASE: u64 = 0x1_4000_0000;
const TEXT: u32 = 0x1000;
/// `xor eax, eax; ret`, padded with `int3` to 16 bytes.
const FUNCTION_BYTES: u32 = 16;
/// Every row with this ordinal remainder declares a language handler.
const HANDLER_EVERY: u32 = 1000;
const LIMITS: Limits = Limits {
    max_instructions: 64,
    max_blocks: 16,
};
/// What each case may take in a debug build on a loaded machine. Building
/// the index of 200,000 rows takes well under a second in a release build.
const CASE_TIME: Duration = Duration::from_secs(60);
const NOT_INDEXED: &str = "the exception directory is not indexed";

fn put16(bytes: &mut [u8], at: usize, value: u16) {
    bytes[at..at + 2].copy_from_slice(&value.to_le_bytes());
}

fn put32(bytes: &mut [u8], at: usize, value: u32) {
    bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

/// Where the parts of a generated image are.
struct Layout {
    rows: u32,
    /// File offset of the exception directory.
    pdata_offset: usize,
    /// File offset of the exception directory's size field in the headers.
    directory_size_field: usize,
}

impl Layout {
    fn entry(&self, ordinal: u32) -> u64 {
        BASE + u64::from(TEXT + ordinal * FUNCTION_BYTES)
    }
}

/// A PE32+ x64 image of `rows` functions with one `RUNTIME_FUNCTION` row
/// each: `.text`, `.rdata` (unwind records) and `.pdata`.
///
/// Function `i` is 16 bytes at `TEXT + 16 * i`. All but every thousandth
/// share one unwind record without a handler. Every thousandth has a record
/// of its own that declares a language handler: function 1, which returns
/// `ExceptionContinueSearch` (`mov eax, 1; ret`).
fn image(rows: u32) -> (Vec<u8>, Layout) {
    const OPTIONAL: usize = 0x98;
    const SECTION_TABLE: usize = OPTIONAL + 240;
    let align = |value: u32| value.next_multiple_of(0x1000);
    let text_size = align(rows * FUNCTION_BYTES);
    let handler_rows = rows.div_ceil(HANDLER_EVERY);
    let rdata = TEXT + text_size;
    let rdata_size = align(8 + handler_rows * 8);
    let pdata = rdata + rdata_size;
    let pdata_size = align(rows * 12);
    // (name, RVA, size, characteristics)
    let sections = [
        (".text", TEXT, text_size, 0x6000_0020_u32),
        (".rdata", rdata, rdata_size, 0x4000_0040),
        (".pdata", pdata, pdata_size, 0x4000_0040),
    ];
    let mut offsets = Vec::new();
    let mut offset = 0x400_u32;
    for (_, _, size, _) in sections {
        offsets.push(offset);
        offset += size;
    }
    let mut bytes = vec![0_u8; offset as usize];
    bytes[..2].copy_from_slice(b"MZ");
    put32(&mut bytes, 0x3c, 0x80);
    bytes[0x80..0x84].copy_from_slice(b"PE\0\0");
    put16(&mut bytes, 0x84, 0x8664);
    put16(&mut bytes, 0x86, sections.len() as u16);
    put16(&mut bytes, 0x94, 240);
    put16(&mut bytes, 0x96, 0x2022); // executable, large address aware, DLL
    put16(&mut bytes, OPTIONAL, 0x20b);
    bytes[OPTIONAL + 24..OPTIONAL + 32].copy_from_slice(&BASE.to_le_bytes());
    put32(&mut bytes, OPTIONAL + 32, 0x1000);
    put32(&mut bytes, OPTIONAL + 36, 0x200);
    put32(&mut bytes, OPTIONAL + 56, pdata + pdata_size);
    put32(&mut bytes, OPTIONAL + 60, 0x400);
    put32(&mut bytes, OPTIONAL + 108, 16);
    for (index, ((name, rva, size, flags), offset)) in
        sections.into_iter().zip(&offsets).enumerate()
    {
        let header = SECTION_TABLE + 40 * index;
        bytes[header..header + name.len()].copy_from_slice(name.as_bytes());
        put32(&mut bytes, header + 8, size);
        put32(&mut bytes, header + 12, rva);
        put32(&mut bytes, header + 16, size);
        put32(&mut bytes, header + 20, *offset);
        put32(&mut bytes, header + 36, flags);
    }
    let directory = OPTIONAL + 112 + 8 * 3;
    put32(&mut bytes, directory, pdata);
    put32(&mut bytes, directory + 4, rows * 12);

    let (text_offset, rdata_offset, pdata_offset) = (
        offsets[0] as usize,
        offsets[1] as usize,
        offsets[2] as usize,
    );
    for ordinal in 0..rows as usize {
        let at = text_offset + ordinal * FUNCTION_BYTES as usize;
        bytes[at..at + 16].fill(0xcc);
        bytes[at..at + 3].copy_from_slice(&[0x31, 0xc0, 0xc3]);
    }
    // Function 1 is the language handler.
    let handler = text_offset + FUNCTION_BYTES as usize;
    bytes[handler..handler + 6].copy_from_slice(&[0xb8, 1, 0, 0, 0, 0xc3]);
    // Version 1, no flags, no prologue, no unwind codes.
    bytes[rdata_offset] = 1;
    for handler_row in 0..handler_rows as usize {
        let at = rdata_offset + 8 + handler_row * 8;
        // Version 1 with UNW_FLAG_EHANDLER, then the handler's RVA.
        bytes[at] = 1 | (1 << 3);
        put32(&mut bytes, at + 4, TEXT + FUNCTION_BYTES);
    }
    for ordinal in 0..rows {
        let at = pdata_offset + ordinal as usize * 12;
        let start = TEXT + ordinal * FUNCTION_BYTES;
        put32(&mut bytes, at, start);
        // Function 1, the handler, is six bytes; the others are three.
        put32(&mut bytes, at + 4, start + if ordinal == 1 { 6 } else { 3 });
        let unwind = if ordinal % HANDLER_EVERY == 0 {
            rdata + 8 + ordinal / HANDLER_EVERY * 8
        } else {
            rdata
        };
        put32(&mut bytes, at + 8, unwind);
    }
    (
        bytes,
        Layout {
            rows,
            pdata_offset,
            directory_size_field: directory + 4,
        },
    )
}

fn not_indexed(graph: &FunctionGraph) -> Option<&str> {
    graph
        .warnings
        .iter()
        .map(String::as_str)
        .find(|warning| warning.contains(NOT_INDEXED))
}

/// Opens the image and analyzes its first, a middle and its last function
/// without a handler, and its last function with one. Returns the graphs
/// and what the case took, the first of which builds the index.
fn analyze(scratch: &Scratch, name: &str, bytes: &[u8], layout: &Layout) -> Vec<FunctionGraph> {
    let path = scratch.file(name, bytes);
    let started = Instant::now();
    let image = Image::open(&path).expect("opening the generated image");
    let last_handler = (layout.rows - 1) / HANDLER_EVERY * HANDLER_EVERY;
    let graphs = [2, layout.rows / 2 + 1, layout.rows - 1, last_handler]
        .into_iter()
        .map(|ordinal| {
            analyze_function(&image, layout.entry(ordinal), LIMITS).expect("analyzing a function")
        })
        .collect();
    let elapsed = started.elapsed();
    assert!(
        elapsed < CASE_TIME,
        "{name}: {elapsed:?} for one index and four functions"
    );
    graphs
}

/// Every function is read from its own row: none is partial because of the
/// directory, the three without a handler are complete with no word about
/// exception metadata, and the one with a handler names that handler.
fn assert_indexed(name: &str, graphs: &[FunctionGraph]) {
    for graph in graphs {
        assert_eq!(
            not_indexed(graph),
            None,
            "{name}: 0x{:x} is partial for the whole directory",
            graph.entry
        );
    }
    for graph in &graphs[..3] {
        assert_eq!(
            graph.status,
            AnalysisStatus::Complete,
            "{name}: 0x{:x}: {:?}",
            graph.entry,
            graph.warnings
        );
        assert!(
            !graph
                .warnings
                .iter()
                .any(|warning| warning.contains("exception") || warning.contains("handler")),
            "{name}: 0x{:x} has no handler: {:?}",
            graph.entry,
            graph.warnings
        );
    }
    let handler = format!("0x{:x}", BASE + u64::from(TEXT + FUNCTION_BYTES));
    assert!(
        graphs[3].warnings.iter().any(|warning| warning
            .starts_with("Windows language handler provenance: ")
            && warning.contains(&handler)),
        "{name}: 0x{:x} declares the handler at {handler}: {:?}",
        graphs[3].entry,
        graphs[3].warnings
    );
}

/// Every function is partial and says the directory is not indexed, with
/// `reason`. Nothing is called complete that the directory could cover.
fn assert_refused(name: &str, graphs: &[FunctionGraph], reason: &str) {
    for graph in graphs {
        assert_eq!(graph.status, AnalysisStatus::Partial, "{name}");
        let warning = not_indexed(graph).unwrap_or_else(|| {
            panic!(
                "{name}: 0x{:x} does not say the directory is not indexed: {:?}",
                graph.entry, graph.warnings
            )
        });
        assert!(
            warning.contains(reason),
            "{name}: expected {reason:?} in {warning:?}"
        );
    }
}

/// The live heap high-water mark, in bytes, when the counting allocator is installed.
fn peak() -> Option<usize> {
    if cfg!(not(feature = "mimalloc")) {
        Some(allocation_peaks().expect("the counting allocator").1)
    } else {
        None
    }
}

#[test]
fn a_large_exception_directory_is_indexed_in_bounded_time_and_memory() {
    let scratch = Scratch::new("pe-exception-rows");

    // Hostile directories first, while the high-water mark is still low:
    // each must be refused without holding memory in proportion to what it
    // claims. The image has 70,000 real rows and is 2.2 MB.
    let (small, small_layout) = image(70_000);
    let small_bytes = small.len();
    let before_hostile = peak();

    // A size field that claims 357 million rows (4 GiB of directory).
    let mut claims = small.clone();
    put32(&mut claims, small_layout.directory_size_field, 0xffff_fff0);
    let graphs = analyze(&scratch, "claims-4g.dll", &claims, &small_layout);
    assert_refused(
        "claims-4g",
        &graphs,
        "invalid or oversized PE exception directory",
    );

    // A size field under the row ceiling that claims more rows (three
    // million) than the image has bytes of code (1.1 million).
    put32(
        &mut claims,
        small_layout.directory_size_field,
        3_000_000 * 12,
    );
    let graphs = analyze(&scratch, "claims-3m.dll", &claims, &small_layout);
    assert_refused(
        "claims-3m",
        &graphs,
        "PE exception directory has more rows than the image has executable bytes",
    );

    // A directory that runs 12 KiB past the end of its section and of the file.
    put32(
        &mut claims,
        small_layout.directory_size_field,
        (70_000 + 1024) * 12,
    );
    let graphs = analyze(&scratch, "past-section.dll", &claims, &small_layout);
    assert_refused(
        "past-section",
        &graphs,
        "PE exception directory lacks original file bytes",
    );
    drop(claims);

    // One row that starts inside the row before it. Which of two overlapping
    // rows the system's lookup finds for an address depends on where its
    // binary search lands, so no row of such a directory is trusted.
    let mut overlapping = small.clone();
    let row = small_layout.pdata_offset + 40_000 * 12;
    put32(&mut overlapping, row, TEXT + 39_999 * FUNCTION_BYTES + 1);
    let graphs = analyze(&scratch, "overlapping.dll", &overlapping, &small_layout);
    assert_refused(
        "overlapping",
        &graphs,
        "overlapping or empty PE exception owners",
    );
    drop(overlapping);

    // Rows whose end is not after their start, as Clang-built browsers have
    // by the hundred. The system's lookup never takes such a row, so the
    // other rows answer as before and the code at its start has no row. A
    // row that starts where an empty row does may or may not be found, so
    // its function is partial and says so.
    let mut empty = small.clone();
    let row = |ordinal: usize| small_layout.pdata_offset + ordinal * 12;
    let start = |ordinal: u32| TEXT + ordinal * FUNCTION_BYTES;
    put32(&mut empty, row(40_000) + 4, start(40_000) - 5);
    put32(&mut empty, row(41_001), start(41_000));
    put32(&mut empty, row(41_001) + 4, start(41_000) - 5);
    let path = scratch.file("empty-rows.dll", &empty);
    drop(empty);
    let opened = Image::open(&path).expect("opening the generated image");
    let graph = |ordinal: u32| {
        analyze_function(&opened, small_layout.entry(ordinal), LIMITS).expect("analyzing")
    };
    for ordinal in [2, 39_999, 40_000, 40_001, 41_001, 69_999] {
        let graph = graph(ordinal);
        assert_eq!(
            (graph.status.clone(), graph.warnings.as_slice()),
            (AnalysisStatus::Complete, [].as_slice()),
            "function {ordinal} beside an empty row"
        );
    }
    let shared = graph(41_000);
    assert_eq!(shared.status, AnalysisStatus::Partial);
    assert!(
        shared.warnings.iter().any(|warning| warning.contains(
            "PE exception row shares its start with an empty row, so whether the system finds it is not known"
        )),
        "{:?}",
        shared.warnings
    );
    assert_eq!(not_indexed(&shared), None);
    let handled = graph(42_000);
    assert!(
        handled
            .warnings
            .iter()
            .any(|warning| warning.starts_with("Windows language handler provenance: ")),
        "{:?}",
        handled.warnings
    );
    drop(opened);

    // The three hostile claims and the overlap are refused within a few
    // copies of the 2.2 MB image (the test's own copies included), not in
    // proportion to the 4 GiB or 36 MB they claim.
    if let (Some(before), Some(after)) = (before_hostile, peak()) {
        let hostile = after - before;
        assert!(
            hostile < 8 * small_bytes,
            "refusing hostile directories held {hostile} bytes"
        );
    }

    // 70,000 rows in address order: indexed.
    let graphs = analyze(&scratch, "rows-70000.dll", &small, &small_layout);
    assert_indexed("70,000 rows", &graphs);
    let ordered: Vec<_> = graphs
        .iter()
        .map(|graph| (graph.entry, graph.status.clone(), graph.warnings.clone()))
        .collect();

    // The same rows in reverse order: the loader sorts the directory when it
    // maps the image, so the index does too, and every answer is the same.
    let mut reversed = small.clone();
    let directory = small_layout.pdata_offset..small_layout.pdata_offset + 70_000 * 12;
    let rows: Vec<[u8; 12]> = small[directory.clone()]
        .chunks_exact(12)
        .rev()
        .map(|row| row.try_into().unwrap())
        .collect();
    reversed[directory].copy_from_slice(rows.as_flattened());
    drop(small);
    let graphs = analyze(&scratch, "rows-reversed.dll", &reversed, &small_layout);
    drop(reversed);
    assert_indexed("70,000 rows in reverse order", &graphs);
    assert_eq!(
        graphs
            .iter()
            .map(|graph| (graph.entry, graph.status.clone(), graph.warnings.clone()))
            .collect::<Vec<_>>(),
        ordered,
        "row order in the file changes no answer"
    );

    // 200,000 rows: indexed, and within a stated memory bound. The image is
    // 5.6 MB; the test holds one copy while it is written out.
    let (large, large_layout) = image(200_000);
    let path_bytes = large.len();
    let before_large = peak();
    let graphs = analyze(&scratch, "rows-200000.dll", &large, &large_layout);
    drop(large);
    assert_indexed("200,000 rows", &graphs);
    // The index of N rows holds the directory (12 N bytes), one slice per
    // row while it sorts them (16 N), two ordered maps of every row's range
    // (about 2 x 24 N, one of them kept for the image's lifetime), the
    // sorted unwind record addresses (8 N) and the file windows that hold
    // the unwind records. 256 bytes a row is more than twice that.
    if let (Some(before), Some(after)) = (before_large, peak()) {
        let held = after.saturating_sub(before);
        assert!(
            held < 200_000 * 256,
            "indexing 200,000 rows of a {path_bytes} byte image held {held} bytes"
        );
    }
}
