//! Discovery, the sweep plan and the reference index at the scale of a large
//! binary, with memory observed through a counting allocator.
//!
//! The synthetic image is generated here, so every expected count follows
//! from its construction. This file holds one default test: the allocator's
//! counters are process-wide, and a second concurrent test would be counted.

mod common;

use std::{path::PathBuf, time::Instant};

use anyhow::Result;
use common::{Scratch, allocation_peaks, corpus};
use zword::{
    discovery::{self, DiscoveryLimits, DiscoveryStatus},
    image::Image,
    references::code_index::{self, CodeReferenceKind},
    store,
    sweep::{self, SweepStatus},
};

// With `--features mimalloc`, `zword` installs its own `#[global_allocator]`.
#[cfg(not(feature = "mimalloc"))]
#[global_allocator]
static ALLOCATOR: common::CountingAllocator = common::CountingAllocator;

/// More functions than any profile before v46 could plan (20,000), more
/// than Borer indexes in the largest benchmark binary (34,261), and more
/// direct calls than the sweep-derived reference index keeps (262,144).
const FUNCTIONS: u64 = 300_000;
const FUNCTION_BYTES: u64 = 16;
const BASE: u64 = 0x1000;

/// `FUNCTIONS` functions of 16 bytes. Each one calls the next and returns:
/// `E8 0B 00 00 00` is a near call to the next instruction plus 11, which is
/// the next function; `C3` returns; `CC` pads. The last one only returns.
fn chain() -> Vec<u8> {
    let mut code = vec![0xcc_u8; (FUNCTIONS * FUNCTION_BYTES) as usize];
    for function in 0..FUNCTIONS as usize {
        let at = function * FUNCTION_BYTES as usize;
        if function + 1 < FUNCTIONS as usize {
            code[at..at + 6].copy_from_slice(&[0xe8, 0x0b, 0, 0, 0, 0xc3]);
        } else {
            code[at] = 0xc3;
        }
    }
    code
}

#[test]
fn a_hundred_thousand_functions_are_covered_in_bounded_memory() -> Result<()> {
    let scratch = Scratch::new("scale");
    let root = scratch.0.join("store");
    let code = chain();
    // The builder lays out the headers and leaves the code bytes zero.
    let mut image_bytes = corpus::elf_sectionless(true, false, 62, &code);
    let code_offset = image_bytes.len() - code.len();
    image_bytes[code_offset..].copy_from_slice(&code);
    let code_bytes = code.len() as u64;
    drop(code);
    let source = scratch.file("chain.elf", &image_bytes);
    drop(image_bytes);
    let snapshot = store::snapshot_input(&source, &root, 1 << 30)?;
    let binary = snapshot.binary_id;
    let before = if cfg!(not(feature = "mimalloc")) {
        Some(
            allocation_peaks()
                .expect("the counting allocator is installed")
                .1,
        )
    } else {
        None
    };

    // The limits of every profile before v46 stop at 20,000 candidates and
    // say so; they never return a silently shortened list.
    let image = Image::open(&store::open_snapshot(&root, &binary)?)?;
    let legacy = discovery::discover(&image, DiscoveryLimits::LEGACY_MAXIMUM);
    assert_eq!(legacy.candidates.len(), 20_000);
    assert_eq!(legacy.status, DiscoveryStatus::Partial);
    assert!(
        legacy
            .limits_reached
            .contains(&discovery::DiscoveryLimitReached::Candidates),
        "{:?}",
        legacy.limits_reached
    );
    drop((legacy, image));

    // The default plan covers every function.
    let started = Instant::now();
    let prepared = sweep::prepare_sweep(&root, &binary, DiscoveryLimits::default())?;
    let prepare_time = started.elapsed();
    assert_eq!(prepared.candidate_count as u64, FUNCTIONS);
    assert_eq!(prepared.pending as u64, FUNCTIONS);
    assert_eq!(prepared.status, SweepStatus::Pending);
    assert!(
        !prepared
            .discovery_warnings
            .iter()
            .any(|warning| warning.contains("limit") || warning.contains("budget")),
        "{:?}",
        prepared.discovery_warnings
    );
    // Each function decodes its call and its return: 6 of 16 bytes, and the
    // last one a single byte. The 10 padding bytes of each stay unexplored.
    assert_eq!(prepared.decoded_instructions as u64, 2 * FUNCTIONS - 1);
    assert_eq!(prepared.decoded_bytes as u64, 6 * (FUNCTIONS - 1) + 1);
    assert_eq!(
        prepared.unexplored_bytes,
        code_bytes - (6 * (FUNCTIONS - 1) + 1)
    );
    assert_eq!(prepared.unexplored_range_count as u64, FUNCTIONS);

    // Pages anywhere in the plan, including its last row, read one chunk.
    for index in [0, 511, 512, 19_999, 20_000, FUNCTIONS - 1] {
        let page = sweep::read_sweep_page(&root, &binary, &prepared.sweep_id, index as usize, 1)?;
        let candidate = &page.entries[0].candidate;
        assert_eq!(candidate.address, BASE + index * FUNCTION_BYTES);
        let extent = candidate.extent.expect("every function was decoded");
        // The body ends after its RET; the padding belongs to no function.
        let body = if index + 1 < FUNCTIONS { 6 } else { 1 };
        assert_eq!(extent.end, candidate.address + body);
        assert_eq!(page.next_offset.is_some(), index + 1 < FUNCTIONS);
    }
    let ranges = sweep::read_sweep_ranges(
        &root,
        &binary,
        &prepared.sweep_id,
        (FUNCTIONS - 1) as usize,
        1,
    )?;
    let last = BASE + (FUNCTIONS - 1) * FUNCTION_BYTES;
    assert_eq!(
        (ranges.ranges[0].start, ranges.ranges[0].end),
        (last + 1, last + 16)
    );

    // A slice near the end of the plan runs like one at its start.
    let progress = sweep::run_sweep_slice(&root, &binary, &prepared.sweep_id, 8)?;
    assert_eq!(progress.processed_this_call, Some(8));
    assert_eq!(progress.pending as u64, FUNCTIONS - 8);
    assert_eq!(progress.failed, 0);

    // The reference index holds exactly one call into every function but
    // the first, and none of them needed the semantic sweep.
    let started = Instant::now();
    let index = code_index::build_or_open(&root, &binary)?;
    let index_time = started.elapsed();
    let coverage = &index.metadata.coverage;
    assert_eq!(coverage.function_count, FUNCTIONS);
    assert_eq!(coverage.call_references, FUNCTIONS - 1);
    assert_eq!(coverage.references, FUNCTIONS - 1);
    assert_eq!(coverage.indirect_sites, 0);
    assert!(!coverage.budget_limited);
    // The sweep-derived index (src/references.rs) adds whole graphs in
    // address order and drops every graph after 262,144 references or
    // 1,000,000 instructions. That budget is why it returned no reference
    // to 0x6b5870 in python3.12, whose only caller is in the last tenth of
    // the code. The targets below include callers past that budget.
    for function in [1, 4096, 4097, 65_536, 262_144, 262_145, FUNCTIONS - 1] {
        let target = BASE + function * FUNCTION_BYTES;
        let page = code_index::references_to(&root, &binary, &index.index_id, target, None, 0, 4)?;
        assert_eq!(page.total, 1);
        let reference = &page.references[0];
        assert_eq!(reference.kind, CodeReferenceKind::Call);
        assert_eq!(reference.source, target - FUNCTION_BYTES);
        assert_eq!(
            reference.function.map(|function| function.entry),
            Some(target - FUNCTION_BYTES)
        );
        // The body is the call and the RET, or the RET alone in the last
        // function. The byte after it is padding.
        let body = if function + 1 < FUNCTIONS { 6 } else { 1 };
        let containing =
            code_index::function_containing(&root, &binary, &index.index_id, target + body - 1)?;
        assert_eq!(containing.map(|function| function.entry), Some(target));
        assert!(
            code_index::function_containing(&root, &binary, &index.index_id, target + body)?
                .is_none()
        );
    }
    assert!(
        code_index::references_to(&root, &binary, &index.index_id, BASE, None, 0, 4)?
            .references
            .is_empty()
    );

    // Memory: the heap high-water mark of everything above. The candidate
    // rows dominate it (a map and a vector of 300,000 candidates, about 300
    // bytes each). The decoded-instruction sets add three bits per code
    // byte and the reference index one sort run.
    if let Some(before) = before {
        let (largest, peak) = allocation_peaks().expect("the counting allocator is installed");
        let used = peak.saturating_sub(before);
        eprintln!(
            "scale: {FUNCTIONS} functions, {code_bytes} code bytes, prepare {prepare_time:?}, \
             index {index_time:?} ({} bytes), heap high-water {used} bytes, largest request {largest} bytes",
            index.file_bytes
        );
        assert!(
            used <= 160 * 1024 * 1024,
            "the live heap grew by {used} bytes for {FUNCTIONS} functions"
        );
        assert!(
            largest <= 32 * 1024 * 1024,
            "a single allocation of {largest} bytes was requested"
        );
    }
    Ok(())
}

/// Report discovery and index measurements for real binaries. Set
/// `ZWORD_REAL_ARTIFACT` to one path; run one process per binary so the
/// process peak belongs to it. `ZWORD_REAL_MODE` selects `graphs` (every
/// function analyzed, with its noreturn evidence), `legacy` (v45
/// limits), `discover` (v46 default limits) or `index` (reference index).
/// `ZWORD_XREF_TARGETS` is a comma-separated list of hex addresses whose
/// references are printed, and `ZWORD_FUNCTIONS_OUT` a file that receives
/// every indexed function entry.
#[test]
#[ignore = "real-artifact measurement harness driven by environment variables"]
fn real_artifact_report() -> Result<()> {
    let Some(path) = std::env::var_os("ZWORD_REAL_ARTIFACT").map(PathBuf::from) else {
        return Ok(());
    };
    let mode = std::env::var("ZWORD_REAL_MODE").unwrap_or_else(|_| "index".into());
    let name = path
        .file_name()
        .unwrap_or_default()
        .to_string_lossy()
        .into_owned();
    let scratch = Scratch::new("real");
    let root = scratch.0.join("store");
    let started = Instant::now();
    let snapshot = store::snapshot_input(&path, &root, 1 << 32)?;
    let import_time = started.elapsed();
    let binary = snapshot.binary_id;
    let report = |label: &str, found: &discovery::Discovery, time: std::time::Duration| {
        let unexplored: u64 = found
            .unexplored_ranges
            .iter()
            .map(|range| range.end - range.start)
            .sum();
        println!(
            "REPORT {name} mode={label} status={:?} candidates={} decoded_instructions={} \
             decoded_bytes={} unexplored_ranges={} unexplored_bytes={unexplored} \
             limits_reached={:?} time_ms={:.1} import_ms={:.1}",
            found.status,
            found.candidates.len(),
            found.decoded_instructions,
            found.decoded_bytes,
            found.unexplored_ranges.len(),
            found.limits_reached,
            time.as_secs_f64() * 1e3,
            import_time.as_secs_f64() * 1e3,
        );
    };
    match mode.as_str() {
        // Where the sweep-derived reference index (src/references.rs) stops:
        // it adds whole graphs in candidate order until 1,000,000
        // instructions or 262,144 references, then drops every later graph.
        "graph-budget" => {
            use zword::analysis::{Limits, analyze_function};
            let image = Image::open(&store::open_snapshot(&root, &binary)?)?;
            let found = discovery::discover(&image, DiscoveryLimits::LEGACY_MAXIMUM);
            let limits = Limits {
                max_instructions: 8192,
                max_blocks: 2048,
            };
            let (mut instructions, mut transfers, mut stopped) = (0_usize, 0_usize, None);
            for (index, candidate) in found.candidates.iter().enumerate() {
                let Ok(graph) = analyze_function(&image, candidate.address, limits) else {
                    continue;
                };
                let direct = graph
                    .blocks
                    .iter()
                    .flat_map(|block| &block.instructions)
                    .filter(|row| {
                        matches!(row.flow.as_str(), "call" | "branch" | "conditional_branch")
                    })
                    .count();
                if stopped.is_none()
                    && (instructions + graph.instruction_count > 1_000_000
                        || transfers + direct > 262_144)
                {
                    stopped = Some((index, candidate.address, instructions, transfers));
                }
                instructions += graph.instruction_count;
                transfers += direct;
            }
            println!(
                "REPORT {name} mode=graph-budget candidates={} graph_instructions={instructions}                  direct_transfers={transfers} budget_stop={stopped:x?}",
                found.candidates.len()
            );
        }
        // The cost a first function analysis pays for image-wide evidence.
        "analyze" => {
            use zword::analysis::{Limits, analyze_function};
            let limits = Limits {
                max_instructions: 8192,
                max_blocks: 2048,
            };
            let started = Instant::now();
            let image = Image::open(&store::open_snapshot(&root, &binary)?)?;
            let open_time = started.elapsed();
            let entry = image.info.entry.unwrap_or_default();
            let mut times = Vec::new();
            for _ in 0..3 {
                let started = Instant::now();
                let graph = analyze_function(&image, entry, limits);
                times.push((
                    started.elapsed().as_secs_f64() * 1e3,
                    graph.map(|graph| graph.instruction_count).unwrap_or(0),
                ));
            }
            println!(
                "REPORT {name} mode=analyze entry={entry:x} open_ms={:.2} first_second_third_ms={times:.2?}",
                open_time.as_secs_f64() * 1e3
            );
        }
        // Every discovered function analyzed under the current profile, one
        // line each in `ZWORD_FUNCTIONS_OUT`: entry, instruction count, bytes
        // covered by its blocks, status, boundary confidence, then each call
        // whose fallthrough was removed as `address:kind`. The kind is what
        // the evidence rests on: `name`, `stub`, `proof` (a callee that
        // makes no call) or `proof+site` (a callee proof and a dead call
        // site). Used to compare function bodies with another tool.
        "graphs" => {
            use zword::analysis::{Limits, NORETURN_WARNING_PREFIX, analyze_function};
            let image = Image::open(&store::open_snapshot(&root, &binary)?)?;
            let found = discovery::discover(&image, DiscoveryLimits::default());
            let limits = Limits {
                max_instructions: 8192,
                max_blocks: 2048,
            };
            let started = Instant::now();
            let (mut text, mut failed, mut sites, mut tables) = (String::new(), 0, 0, 0);
            for candidate in &found.candidates {
                let Ok(graph) = analyze_function(&image, candidate.address, limits) else {
                    failed += 1;
                    continue;
                };
                let bytes: u64 = graph
                    .extents()
                    .iter()
                    .map(|range| range.end - range.start)
                    .sum();
                text.push_str(&format!(
                    "{:x} {} {bytes} {:?} {:?}",
                    graph.entry, graph.instruction_count, graph.status, graph.boundary_confidence
                ));
                tables += graph
                    .blocks
                    .iter()
                    .flat_map(|block| &block.instructions)
                    .filter(|record| record.jump_table.is_some())
                    .count();
                for call in graph.noreturn_calls() {
                    let at = format!("call at 0x{call:x} ");
                    let kind = graph
                        .warnings
                        .iter()
                        .filter_map(|warning| warning.strip_prefix(NORETURN_WARNING_PREFIX))
                        .find(|evidence| evidence.starts_with(&at))
                        .map_or("dropped", |evidence| {
                            if evidence.contains("import stub") || evidence.contains("import slot")
                            {
                                "stub"
                            } else if !evidence.contains("none of the") {
                                "name"
                            } else if evidence.contains(", and ") {
                                "proof+site"
                            } else {
                                "proof"
                            }
                        });
                    sites += 1;
                    text.push_str(&format!(" {call:x}:{kind}"));
                }
                text.push('\n');
            }
            println!(
                "REPORT {name} mode=graphs functions={} failed={failed} noreturn_sites={sites} \
                 jump_tables={tables} analyze_ms={:.1}",
                found.candidates.len(),
                started.elapsed().as_secs_f64() * 1e3
            );
            if let Some(out) = std::env::var_os("ZWORD_FUNCTIONS_OUT") {
                std::fs::write(out, text)?;
            }
        }
        "legacy" | "discover" => {
            let limits = if mode == "legacy" {
                DiscoveryLimits::LEGACY_MAXIMUM
            } else {
                DiscoveryLimits::default()
            };
            let image = Image::open(&store::open_snapshot(&root, &binary)?)?;
            let started = Instant::now();
            let found = discovery::discover(&image, limits);
            report(&mode, &found, started.elapsed());
        }
        _ => {
            let started = Instant::now();
            let index = code_index::build_or_open(&root, &binary)?;
            let build_time = started.elapsed();
            let coverage = &index.metadata.coverage;
            println!(
                "REPORT {name} mode=index status={:?} functions={} references={} calls={} \
                 jumps={} slots={} data={} indirect_sites={} unmapped={} intra_branches={} \
                 unexplored_bytes={} limits_reached={:?} index_bytes={} build_ms={:.1} import_ms={:.1}",
                index.metadata.status,
                coverage.function_count,
                coverage.references,
                coverage.call_references,
                coverage.jump_references,
                coverage.slot_references,
                coverage.data_references,
                coverage.indirect_sites,
                coverage.unmapped_targets,
                coverage.intra_function_branches,
                coverage.unexplored_bytes,
                coverage.limits_reached,
                index.file_bytes,
                build_time.as_secs_f64() * 1e3,
                import_time.as_secs_f64() * 1e3,
            );
            if let Some(out) = std::env::var_os("ZWORD_FUNCTIONS_OUT") {
                let mut text = String::new();
                let mut offset = 0;
                loop {
                    let page = code_index::functions(&root, &binary, &index.index_id, offset, 256)?;
                    for function in &page.functions {
                        text.push_str(&format!("{:x}\n", function.entry));
                    }
                    match page.next_offset {
                        Some(next) => offset = next,
                        None => break,
                    }
                }
                std::fs::write(out, text)?;
            }
            if let Ok(targets) = std::env::var("ZWORD_XREF_TARGETS") {
                for target in targets.split(',').filter(|target| !target.is_empty()) {
                    let target = u64::from_str_radix(target.trim_start_matches("0x"), 16)?;
                    let started = Instant::now();
                    let mut sources = Vec::new();
                    let mut offset = 0;
                    loop {
                        let page = code_index::references_to(
                            &root,
                            &binary,
                            &index.index_id,
                            target,
                            None,
                            offset,
                            256,
                        )?;
                        sources.extend(page.references.iter().map(|row| {
                            format!(
                                "{:x}:{}",
                                row.source,
                                serde_json::to_string(&row.kind).unwrap()
                            )
                        }));
                        match page.next_offset {
                            Some(next) => offset = next,
                            None => break,
                        }
                    }
                    println!(
                        "XREF {name} {target:x} query_ms={:.3} {}",
                        started.elapsed().as_secs_f64() * 1e3,
                        sources.join(" ")
                    );
                }
            }
        }
    }
    if let Some(peak) = common::process_peak_bytes() {
        println!("REPORT {name} mode={mode} process_peak_bytes={peak}");
    }
    Ok(())
}
