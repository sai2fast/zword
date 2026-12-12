//! The in-engine run-to-completion sweep against the sequential slice loop.

use std::{
    collections::BTreeMap,
    env, fs,
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result};
use zword::{
    discovery::DiscoveryLimits,
    store,
    sweep::{
        self, ResultIntegrity, SweepKind, SweepRunOptions, SweepRunReport, SweepStatus,
        SweepStopReason,
    },
};

const BASE: u64 = 0x1000;
const LEAVES: usize = 100;
static NEXT: AtomicUsize = AtomicUsize::new(0);

fn create_store_root(root: &Path, recursive: bool) -> Result<()> {
    let mut builder = fs::DirBuilder::new();
    builder.recursive(recursive);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(root)?;
    #[cfg(windows)]
    {
        zword::windows_path_trust::windows_profile::admit_or_protect_empty_confidential_directory(
            root,
        )?;
        zword::windows_path_trust::windows_profile::verify_confidential_directory(root)?;
    }
    Ok(())
}

/// An x86-64 ELF whose entry calls `leaves` functions and returns. The
/// encodings are from the Intel SDM: `E8 rel32` is a near call relative to
/// the next instruction, `B8 imm32` moves into EAX, `C3` returns, and `CC`
/// is the INT3 padding between functions.
fn fixture(leaves: usize) -> Vec<u8> {
    let entry_len = leaves * 5 + 1;
    let mut code = Vec::new();
    for leaf in 0..leaves {
        let next = (leaf * 5 + 5) as i32;
        let target = (entry_len + leaf * 8) as i32;
        code.push(0xe8);
        code.extend_from_slice(&(target - next).to_le_bytes());
    }
    code.push(0xc3);
    for leaf in 0..leaves {
        code.push(0xb8);
        code.extend_from_slice(&(leaf as u32).to_le_bytes());
        code.extend_from_slice(&[0xc3, 0xcc, 0xcc]);
    }
    let mut elf = vec![0; 0x100 + code.len()];
    elf[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
    elf[16..18].copy_from_slice(&2_u16.to_le_bytes()); // ET_EXEC
    elf[18..20].copy_from_slice(&62_u16.to_le_bytes()); // EM_X86_64
    elf[20..24].copy_from_slice(&1_u32.to_le_bytes());
    elf[24..32].copy_from_slice(&BASE.to_le_bytes());
    elf[32..40].copy_from_slice(&64_u64.to_le_bytes());
    elf[52..54].copy_from_slice(&64_u16.to_le_bytes());
    elf[54..56].copy_from_slice(&56_u16.to_le_bytes());
    elf[56..58].copy_from_slice(&1_u16.to_le_bytes());
    elf[64..68].copy_from_slice(&1_u32.to_le_bytes()); // PT_LOAD
    elf[68..72].copy_from_slice(&5_u32.to_le_bytes()); // PF_R | PF_X
    elf[72..80].copy_from_slice(&0x100_u64.to_le_bytes());
    elf[80..88].copy_from_slice(&BASE.to_le_bytes());
    elf[96..104].copy_from_slice(&(code.len() as u64).to_le_bytes());
    elf[104..112].copy_from_slice(&(code.len() as u64).to_le_bytes());
    elf[0x100..].copy_from_slice(&code);
    elf
}

struct Plan {
    root: PathBuf,
    binary: String,
    sweep: String,
    snapshot: PathBuf,
    candidates: usize,
}

impl Plan {
    fn create(leaves: usize) -> Result<Self> {
        let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let serial = NEXT.fetch_add(1, Ordering::Relaxed);
        #[cfg(windows)]
        let parent = PathBuf::from(env::var_os("LOCALAPPDATA").context("LOCALAPPDATA")?);
        #[cfg(not(windows))]
        let parent = env::temp_dir();
        let root = parent
            .canonicalize()
            .context("resolving the scratch parent")?
            .join(format!(
                "zword-complete-{}-{now}-{serial}",
                std::process::id()
            ));
        create_store_root(&root, false)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(fs::metadata(&root)?.permissions().mode() & 0o077, 0);
        }
        let source = root.join("fixture.elf");
        fs::write(&source, fixture(leaves))?;
        let snapshot = store::snapshot_input(&source, &root, 1 << 16)?;
        let prepared =
            sweep::prepare_sweep(&root, &snapshot.binary_id, DiscoveryLimits::default())?;
        // The entry point and each call target are the candidates.
        assert_eq!(prepared.candidate_count, leaves + 1);
        assert_eq!(prepared.pending, leaves + 1);
        Ok(Self {
            root,
            binary: snapshot.binary_id,
            sweep: prepared.sweep_id,
            snapshot: snapshot.path,
            candidates: leaves + 1,
        })
    }

    fn slice_loop(&self) -> Result<sweep::SweepProgress> {
        loop {
            let progress = sweep::run_sweep_slice(
                &self.root,
                &self.binary,
                &self.sweep,
                sweep::MAX_SWEEP_SLICE_CANDIDATES,
            )?;
            if progress.pending == 0 {
                return Ok(progress);
            }
        }
    }

    fn complete(&self, options: &SweepRunOptions) -> Result<SweepRunReport> {
        sweep::run_sweep_to_completion(&self.root, &self.binary, &self.sweep, options, &mut |_| {})
    }

    /// Every candidate with its result row, serialized as agents read it.
    fn rows(&self) -> Result<Vec<String>> {
        let mut rows = Vec::new();
        let mut offset = Some(0);
        while let Some(start) = offset {
            let page = sweep::read_sweep_page(
                &self.root,
                &self.binary,
                &self.sweep,
                start,
                sweep::MAX_SWEEP_PAGE_ENTRIES,
            )?;
            for entry in page.entries {
                rows.push(serde_json::to_string(&entry)?);
            }
            offset = page.next_offset;
        }
        assert_eq!(rows.len(), self.candidates);
        Ok(rows)
    }

    fn pending_rows(&self) -> Result<usize> {
        Ok(self
            .rows()?
            .iter()
            .filter(|row| row.ends_with("\"result\":null}"))
            .count())
    }

    /// The name and bytes of every graph and semantic pack in the store. A
    /// pack held in a batch container is listed under the name and with the
    /// bytes of its own pack file, so stores that group the same packs into
    /// different containers compare equal.
    fn packs(&self) -> Result<BTreeMap<PathBuf, Vec<u8>>> {
        let mut packs = BTreeMap::new();
        for pack in store::stored_packs(&self.root, &self.binary, 4096)? {
            let (root, binary, id) = (&self.root, &self.binary, &pack.artifact_id);
            let (kind, bytes) = if pack.graph {
                let bytes = store::export_function_pack(root, binary, pack.address, id, 1 << 24)?;
                ("manifest", bytes)
            } else {
                let bytes = zword::decomp_store::export_decompilation_pack(
                    root,
                    binary,
                    pack.address,
                    id,
                    1 << 24,
                )?;
                ("decompilation", bytes)
            };
            let name = format!("{:016x}/{kind}-{id}.pack", pack.address);
            packs.insert(PathBuf::from(name), bytes);
        }
        Ok(packs)
    }

    fn assert_verified(&self) -> Result<()> {
        let mut offset = Some(0);
        while let Some(start) = offset {
            let page = sweep::read_sweep_integrity(
                &self.root,
                &self.binary,
                &self.sweep,
                SweepKind::Native,
                start,
                sweep::MAX_SWEEP_PAGE_ENTRIES,
            )?;
            for entry in &page.entries {
                assert_eq!(
                    entry.integrity,
                    ResultIntegrity::Verified,
                    "{}",
                    entry.index
                );
            }
            offset = page.next_offset;
        }
        Ok(())
    }

    /// No claim survives a returned run, so any process can resume.
    fn assert_claims_released(&self) -> Result<()> {
        let claims = self
            .root
            .join("sweeps")
            .join(&self.binary)
            .join(&self.sweep)
            .join("claims");
        for entry in fs::read_dir(claims)? {
            let path = entry?.path();
            let claim = fs::OpenOptions::new().read(true).write(true).open(&path)?;
            assert!(claim.try_lock().is_ok(), "{} is still held", path.display());
        }
        Ok(())
    }
}

impl Drop for Plan {
    fn drop(&mut self) {
        if let Ok(metadata) = self.snapshot.metadata() {
            let mut permissions = metadata.permissions();
            #[allow(clippy::permissions_set_readonly_false)]
            permissions.set_readonly(false);
            let _ = fs::set_permissions(&self.snapshot, permissions);
        }
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn baseline(leaves: usize) -> Result<(Plan, Vec<String>, BTreeMap<PathBuf, Vec<u8>>)> {
    let plan = Plan::create(leaves)?;
    let progress = plan.slice_loop()?;
    let (rows, packs) = (plan.rows()?, plan.packs()?);
    // Each leaf is one block that loads a constant and returns, and the
    // entry is a straight line of direct calls ending in RET, so every
    // control-flow graph is complete and nothing fails or is unsupported.
    assert_eq!((progress.failed, progress.unsupported), (0, 0));
    for (index, row) in rows.iter().enumerate() {
        assert!(row.contains("\"graph_status\":\"complete\""), "{row}");
        assert!(row.contains("\"error\":null"), "{row}");
        // A leaf also decompiles completely. The entry's calls may exceed
        // a rendering bound, so its row status is not asserted.
        if index != 0 {
            assert!(row.contains("\"status\":\"complete\""), "{row}");
        }
    }
    assert!(progress.complete >= leaves);
    Ok((plan, rows, packs))
}

/// Every `<version>+<suffix>` name in `bytes`, as the version found.
fn versions_before(bytes: &[u8], suffix: &str) -> Vec<String> {
    let mut found = Vec::new();
    let mut from = 0;
    while let Some(at) = bytes[from..]
        .windows(suffix.len())
        .position(|window| window == suffix.as_bytes())
    {
        let end = from + at;
        let start = bytes[..end]
            .iter()
            // A package version: digits and dots, and a pre-release tag
            // such as `-dev`.
            .rposition(|byte| !(byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'-')))
            .map_or(0, |index| index + 1);
        found.push(String::from_utf8_lossy(&bytes[start..end]).into_owned());
        from = end + suffix.len();
    }
    found
}

/// A real build names what it stores after the package version: the sweep
/// profile, the graph analyzer and the analyzer version of a decompilation
/// manifest. The library's unit tests derive those names under the version
/// their recorded artifact IDs were made with (`identity_version!` in
/// `src/lib.rs`); this test links the library as a release does, so it
/// fails if that test-only version ever reaches a real build, or if a real
/// build stops following the package version.
#[test]
fn a_real_build_names_its_artifacts_after_the_package_version() -> Result<()> {
    const PACKAGE: &str = env!("CARGO_PKG_VERSION");
    let (plan, _rows, packs) = baseline(4)?;
    let mut stored = Vec::new();
    let mut pending = vec![plan.root.clone()];
    while let Some(directory) = pending.pop() {
        for entry in fs::read_dir(&directory)? {
            let path = entry?.path();
            if path.is_dir() {
                pending.push(path);
            } else {
                stored.push(fs::read(&path)?);
            }
        }
    }
    let profiles: Vec<String> = stored
        .iter()
        .flat_map(|bytes| versions_before(bytes, "+image-sweep-v"))
        .collect();
    assert!(!profiles.is_empty(), "no sweep profile name in the store");
    assert!(
        profiles.iter().all(|version| version == PACKAGE),
        "{profiles:?}"
    );
    let analyzers: Vec<String> = packs
        .values()
        .flat_map(|bytes| versions_before(bytes, "+reachable-disassembly-"))
        .collect();
    assert!(!analyzers.is_empty(), "no graph analyzer name in the packs");
    assert!(
        analyzers.iter().all(|version| version == PACKAGE),
        "{analyzers:?}"
    );
    let manifests: Vec<String> = packs
        .iter()
        .filter(|(name, _)| name.to_string_lossy().contains("decompilation-"))
        .flat_map(|(_, bytes)| {
            let marker = b"\"analyzer_version\":\"";
            let at = bytes
                .windows(marker.len())
                .position(|window| window == marker)?;
            let rest = &bytes[at + marker.len()..];
            let end = rest.iter().position(|byte| *byte == b'"')?;
            Some(String::from_utf8_lossy(&rest[..end]).into_owned())
        })
        .collect();
    assert!(
        !manifests.is_empty(),
        "no decompilation manifest in the packs"
    );
    assert!(
        manifests.iter().all(|version| version == PACKAGE),
        "{manifests:?}"
    );
    Ok(())
}

#[test]
fn any_worker_count_matches_the_sequential_slice_loop() -> Result<()> {
    let (reference, rows, packs) = baseline(LEAVES)?;
    for workers in [1, 4, sweep::default_sweep_workers()] {
        let plan = Plan::create(LEAVES)?;
        assert_eq!(
            (&plan.binary, &plan.sweep),
            (&reference.binary, &reference.sweep)
        );
        let mut updates = Vec::new();
        let report = sweep::run_sweep_to_completion(
            &plan.root,
            &plan.binary,
            &plan.sweep,
            &SweepRunOptions {
                workers: Some(workers),
                progress_interval: Duration::ZERO,
                ..SweepRunOptions::default()
            },
            &mut |update| updates.push((update.published, update.progress.pending)),
        )?;
        assert_eq!(report.stop_reason, SweepStopReason::Finished, "{workers}");
        assert_eq!(report.workers, workers);
        assert_eq!(report.published, LEAVES + 1);
        assert_eq!(report.progress.pending, 0);
        assert_eq!(
            (report.progress.failed, report.progress.unsupported),
            (0, 0)
        );
        assert_eq!(report.progress.processed_this_call, Some(LEAVES + 1));
        assert_eq!(
            (
                report.panicked,
                report.deadline_expired,
                report.retries_exhausted
            ),
            (0, 0, 0)
        );
        // Result rows, artifact IDs, and artifact bytes are identical.
        assert_eq!(plan.rows()?, rows, "{workers} workers");
        assert_eq!(plan.packs()?, packs, "{workers} workers");
        plan.assert_verified()?;
        plan.assert_claims_released()?;
        // Progress only grows and its last report is the final state.
        assert!(updates.windows(2).all(|pair| pair[0].0 <= pair[1].0));
        assert!(
            updates
                .iter()
                .all(|(published, pending)| published + pending == LEAVES + 1)
        );
        assert_eq!(updates.last(), Some(&(LEAVES + 1, 0)));

        // A finished sweep claims nothing and publishes nothing.
        let again = plan.complete(&SweepRunOptions::default())?;
        assert_eq!(
            (again.stop_reason, again.published),
            (SweepStopReason::Finished, 0)
        );
        assert_eq!(plan.rows()?, rows);
    }
    Ok(())
}

#[test]
fn cancellation_leaves_a_store_any_caller_can_resume() -> Result<()> {
    const RESUME_SLICE: usize = 7;
    // With two workers the initial claim window covers four chunks. Workers
    // can finish that entire queue while the coordinator publishes the first
    // result. Keep more than a resume slice beyond the initial window so the
    // callback always cancels with useful work still pending.
    let leaves = 4 * sweep::MAX_SWEEP_SLICE_CANDIDATES + RESUME_SLICE;
    let (_reference, rows, packs) = baseline(leaves)?;

    // A flag set before the run starts stops it before any claim.
    let plan = Plan::create(leaves)?;
    let cancel = Arc::new(AtomicBool::new(true));
    let options = SweepRunOptions {
        workers: Some(2),
        progress_interval: Duration::ZERO,
        cancel: Some(Arc::clone(&cancel)),
        ..SweepRunOptions::default()
    };
    let report = plan.complete(&options)?;
    assert_eq!(
        (report.stop_reason, report.published),
        (SweepStopReason::Cancelled, 0)
    );
    assert_eq!(report.progress.status, SweepStatus::Pending);
    assert_eq!(plan.pending_rows()?, plan.candidates);

    // Cancel from the first progress report, after the first publication.
    cancel.store(false, Ordering::SeqCst);
    let report = sweep::run_sweep_to_completion(
        &plan.root,
        &plan.binary,
        &plan.sweep,
        &options,
        &mut |_| cancel.store(true, Ordering::SeqCst),
    )?;
    assert_eq!(report.stop_reason, SweepStopReason::Cancelled);
    assert!(report.published > 0 && report.progress.pending > RESUME_SLICE);
    assert_eq!(report.progress.pending, plan.candidates - report.published);
    assert_eq!(report.progress.status, SweepStatus::InProgress);
    assert_eq!(plan.pending_rows()?, report.progress.pending);
    plan.assert_claims_released()?;
    // Every row published before the stop is already the final row.
    for (row, expected) in plan.rows()?.iter().zip(&rows) {
        assert!(row.ends_with("\"result\":null}") || row == expected);
    }

    // The plain slice API resumes one slice, then a second run finishes.
    let slice = sweep::run_sweep_slice(&plan.root, &plan.binary, &plan.sweep, RESUME_SLICE)?;
    assert_eq!(slice.processed_this_call, Some(RESUME_SLICE));
    cancel.store(false, Ordering::SeqCst);
    let finished = plan.complete(&options)?;
    assert_eq!(finished.stop_reason, SweepStopReason::Finished);
    assert_eq!(finished.published, report.progress.pending - RESUME_SLICE);
    assert_eq!(plan.rows()?, rows);
    assert_eq!(plan.packs()?, packs);
    plan.assert_verified()
}

#[test]
fn candidate_and_time_budgets_stop_early_and_resume() -> Result<()> {
    let (_reference, rows, _) = baseline(LEAVES)?;
    let plan = Plan::create(LEAVES)?;
    let out_of_time = plan.complete(&SweepRunOptions {
        time_budget: Some(Duration::ZERO),
        ..SweepRunOptions::default()
    })?;
    assert_eq!(
        (out_of_time.stop_reason, out_of_time.published),
        (SweepStopReason::TimeBudget, 0)
    );

    let budget = SweepRunOptions {
        workers: Some(3),
        max_candidates: Some(40),
        ..SweepRunOptions::default()
    };
    let first = plan.complete(&budget)?;
    assert_eq!(
        (first.stop_reason, first.published),
        (SweepStopReason::CandidateBudget, 40)
    );
    assert_eq!(first.progress.pending, LEAVES + 1 - 40);
    plan.assert_claims_released()?;
    let second = plan.complete(&budget)?;
    assert_eq!(
        (second.stop_reason, second.published),
        (SweepStopReason::CandidateBudget, 40)
    );
    let last = plan.complete(&budget)?;
    assert_eq!(
        (last.stop_reason, last.published),
        (SweepStopReason::Finished, 21)
    );
    assert_eq!(plan.rows()?, rows);

    // A budget used up by the last candidate leaves nothing pending, and
    // only `finished` may describe a sweep with nothing pending.
    let exact = Plan::create(LEAVES)?;
    let report = exact.complete(&SweepRunOptions {
        max_candidates: Some(LEAVES + 1),
        ..SweepRunOptions::default()
    })?;
    assert_eq!(
        (
            report.stop_reason,
            report.published,
            report.progress.pending
        ),
        (SweepStopReason::Finished, LEAVES + 1, 0)
    );
    assert_eq!(exact.rows()?, rows);

    assert!(
        plan.complete(&SweepRunOptions {
            max_candidates: Some(0),
            ..SweepRunOptions::default()
        })
        .is_err()
    );
    Ok(())
}

#[test]
fn a_run_shares_one_sweep_with_concurrent_slice_callers() -> Result<()> {
    let (_reference, rows, packs) = baseline(LEAVES)?;
    let plan = Plan::create(LEAVES)?;
    let (root, binary, sweep_id): (&Path, &str, &str) = (&plan.root, &plan.binary, &plan.sweep);
    let (run, slices) = thread::scope(|scope| {
        let slices = scope.spawn(move || -> Result<usize> {
            let mut published = 0;
            loop {
                let progress = sweep::run_sweep_slice(root, binary, sweep_id, 5)?;
                published += progress.processed_this_call.unwrap_or(0);
                if progress.pending == 0 {
                    return Ok(published);
                }
                thread::yield_now();
            }
        });
        let run = plan.complete(&SweepRunOptions {
            workers: Some(2),
            foreign_claim_wait: Duration::from_secs(30),
            ..SweepRunOptions::default()
        });
        (run, slices.join().expect("slice thread"))
    });
    let (run, slices) = (run?, slices?);
    // Each candidate was published exactly once, by one of the two owners.
    assert_eq!(run.published + slices, LEAVES + 1);
    assert_eq!(run.stop_reason, SweepStopReason::Finished);
    assert_eq!(run.progress.pending, 0);
    assert_eq!(plan.rows()?, rows);
    assert_eq!(plan.packs()?, packs);
    plan.assert_verified()
}

/// A harness for timing one real artifact in its own process, so an outside
/// tool can read the process's CPU time and peak memory. It does nothing
/// unless `ZWORD_SWEEP_BENCH_STORE` names a store directory.
///
/// `ZWORD_SWEEP_BENCH_MODE` selects one step:
/// - `prepare`: snapshot `ZWORD_SWEEP_BENCH_INPUT` into a fresh store and
///   discover candidates. Prints the binary and sweep IDs.
/// - `slices`: the sequential loop of 32-candidate slices.
/// - `run`: run to completion with `ZWORD_SWEEP_BENCH_WORKERS` workers
///   (unset selects the default).
/// - `rows`: only digest the stored result rows.
///
/// Every step prints one JSON line with the wall time of the sweep itself
/// and a SHA-256 over every candidate row, for comparing stores.
#[test]
#[ignore = "real-artifact timing harness driven by environment variables"]
fn real_artifact_sweep_harness() -> Result<()> {
    use sha2::{Digest, Sha256};
    use std::time::Instant;

    let Some(root) = env::var_os("ZWORD_SWEEP_BENCH_STORE").map(PathBuf::from) else {
        return Ok(());
    };
    let mode = env::var("ZWORD_SWEEP_BENCH_MODE")?;
    let ids = root.join("bench-ids.txt");
    if mode == "prepare" {
        let input = PathBuf::from(env::var_os("ZWORD_SWEEP_BENCH_INPUT").context("input")?);
        create_store_root(&root, true)?;
        let started = Instant::now();
        let snapshot = store::snapshot_input(&input, &root, store::default_max_input_bytes())?;
        let prepared =
            sweep::prepare_sweep(&root, &snapshot.binary_id, DiscoveryLimits::default())?;
        fs::write(
            &ids,
            format!("{} {}", snapshot.binary_id, prepared.sweep_id),
        )?;
        println!(
            "{{\"mode\":\"prepare\",\"wall_ms\":{},\"binary_id\":\"{}\",\"sweep_id\":\"{}\",\"candidates\":{},\"discovery_status\":{}}}",
            started.elapsed().as_millis(),
            snapshot.binary_id,
            prepared.sweep_id,
            prepared.candidate_count,
            serde_json::to_string(&prepared.discovery_status)?,
        );
        return Ok(());
    }
    let ids = fs::read_to_string(&ids)?;
    let (binary, sweep_id) = ids.split_once(' ').context("bench ids")?;
    let started = Instant::now();
    let (calls, workers, stop) = match mode.as_str() {
        "slices" => {
            let mut calls = 0;
            loop {
                calls += 1;
                let progress = sweep::run_sweep_slice(
                    &root,
                    binary,
                    sweep_id,
                    sweep::MAX_SWEEP_SLICE_CANDIDATES,
                )?;
                if progress.pending == 0 {
                    break;
                }
            }
            (calls, 1, "finished".to_owned())
        }
        "run" => {
            let workers = env::var("ZWORD_SWEEP_BENCH_WORKERS")
                .ok()
                .map(|workers| workers.parse())
                .transpose()?;
            let report = sweep::run_sweep_to_completion(
                &root,
                binary,
                sweep_id,
                &SweepRunOptions {
                    workers,
                    ..SweepRunOptions::default()
                },
                &mut |_| {},
            )?;
            (
                1,
                report.workers,
                serde_json::to_string(&report.stop_reason)?,
            )
        }
        "rows" => (0, 0, "none".to_owned()),
        other => anyhow::bail!("unknown bench mode {other}"),
    };
    let wall = started.elapsed();
    let progress = sweep::sweep_progress(&root, binary, sweep_id)?;
    let mut digest = Sha256::new();
    let mut offset = Some(0);
    while let Some(start) = offset {
        let page = sweep::read_sweep_page(
            &root,
            binary,
            sweep_id,
            start,
            sweep::MAX_SWEEP_PAGE_ENTRIES,
        )?;
        for entry in page.entries {
            digest.update(serde_json::to_vec(&entry)?);
            digest.update(b"\n");
        }
        offset = page.next_offset;
    }
    println!(
        "{{\"mode\":\"{mode}\",\"workers\":{workers},\"calls\":{calls},\"wall_ms\":{},\"stop\":{},\"candidates\":{},\"pending\":{},\"complete\":{},\"partial\":{},\"unsupported\":{},\"failed\":{},\"rows_sha256\":\"{:x}\"}}",
        wall.as_millis(),
        serde_json::to_string(&stop)?,
        progress.candidate_count,
        progress.pending,
        progress.complete,
        progress.partial,
        progress.unsupported,
        progress.failed,
        digest.finalize(),
    );
    Ok(())
}
