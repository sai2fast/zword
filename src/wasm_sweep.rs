//! Bounded, resumable pseudocode sweeps of the core Wasm function index space.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

use crate::fast_hash::sha256_hex;
use crate::store::{is_redirect, object_directory, validate_binary_id};
use crate::sweep::{SweepResultStatus, SweepStatus, publish_json, read_json_for_store};
use crate::sweep_results::{
    self, BatchRecord, Isolated, checked_directory as child_directory, claim_group,
    claim_grouped_batch, is_transient, isolate_batch, open_checked_lock,
    transient_candidate_member, transient_member,
};
use crate::wasm::WasmStatus;
use crate::wasm_pseudocode::Profile;
use crate::wasm_store::{
    SharedWasmInput, WasmPseudocodeArtifact, build_pseudocode_batch_with_snapshot,
    sweep_inventory_with_snapshot,
};

pub const MAX_SWEEP_SLICE_FUNCTIONS: usize = sweep_results::MAX_BATCH_ROWS;
pub const MAX_SWEEP_WORKERS: usize = 64;
const RUN_CHUNK_FUNCTIONS: usize = sweep_results::MAX_RUN_ROWS;
const WORKER_STACK_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_SWEEP_PAGE_ENTRIES: usize = 128;
const MAX_SWEEP_FUNCTIONS: usize = 1_000_000;
const MAX_PLAN_BYTES: u64 = 4096;

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    binary_id: String,
    profile: String,
    function_count: usize,
    imported_function_count: usize,
}

impl Plan {
    fn id(&self) -> Result<String> {
        Ok(sha256_hex(&serde_json::to_vec(self)?))
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            self.imported_function_count <= self.function_count
                && self.function_count <= MAX_SWEEP_FUNCTIONS,
            "Wasm sweep requires a bounded inventory of at most {MAX_SWEEP_FUNCTIONS} functions"
        );
        Ok(())
    }
}

#[derive(Debug, Serialize)]
pub struct Progress {
    pub binary_id: String,
    pub sweep_id: String,
    pub status: SweepStatus,
    pub function_count: usize,
    pub imported_function_count: usize,
    pub pending: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub processed_this_call: Option<usize>,
    pub complete: usize,
    pub partial: usize,
    pub unsupported: usize,
    pub failed: usize,
}

#[derive(Debug, Serialize)]
pub struct Page {
    pub binary_id: String,
    pub sweep_id: String,
    pub offset: usize,
    pub entries: Vec<Entry>,
    pub next_offset: Option<usize>,
}

#[derive(Debug, Serialize)]
pub struct Entry {
    pub function_index: u32,
    pub imported: bool,
    pub result: Option<FunctionResult>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct FunctionResult {
    pub status: SweepResultStatus,
    pub artifact_id: Option<String>,
    pub error: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StoredResult {
    sweep_id: String,
    result: FunctionResult,
}

impl BatchRecord for StoredResult {
    fn status(&self) -> SweepResultStatus {
        self.result.status
    }
}

/// Prepare a plan for a caller-verified snapshot of a core WebAssembly module.
pub fn prepare_with_snapshot(root: &Path, binary_id: &str, path: &Path) -> Result<Progress> {
    validate_binary_id(binary_id)?;
    let (function_count, imported_function_count) =
        sweep_inventory_with_snapshot(root, binary_id, path)?;
    let plan = Plan {
        binary_id: binary_id.to_owned(),
        profile: Profile::CURRENT.plan_name().to_owned(),
        function_count,
        imported_function_count,
    };
    plan.validate()?;
    let sweep_id = plan.id()?;
    let directory = sweep_directory(root, binary_id, &sweep_id, true)?;
    child_directory(&directory, "claims", true)?;
    child_directory(&directory, "results", true)?;
    let manifest = directory.join("plan.json");
    if !manifest.try_exists()? {
        let prepare = open_checked_lock(&directory.join("prepare.lock"))?;
        prepare.lock()?;
        if !manifest.try_exists()? {
            publish_json(&manifest, &plan, MAX_PLAN_BYTES)?;
        }
    }
    Runner::open(root, binary_id, &sweep_id)?.progress()
}

/// Keep a validated immutable plan while independent workers share disk results.
pub struct Runner {
    root: PathBuf,
    plan: Plan,
    sweep_id: String,
    directory: PathBuf,
}

impl Runner {
    pub fn open(root: &Path, binary_id: &str, sweep_id: &str) -> Result<Self> {
        let directory = sweep_directory(root, binary_id, sweep_id, false)?;
        let manifest = directory.join("plan.json");
        let metadata = fs::symlink_metadata(&manifest)?;
        ensure!(
            !is_redirect(&metadata) && metadata.is_file(),
            "invalid Wasm sweep plan file"
        );
        let plan: Plan = read_json_for_store(root, &manifest, MAX_PLAN_BYTES)?;
        plan.validate()?;
        ensure!(
            plan.id()? == sweep_id && plan.binary_id == binary_id,
            "Wasm sweep plan digest or binary ID mismatch"
        );
        Ok(Self {
            root: root.to_owned(),
            plan,
            sweep_id: sweep_id.to_owned(),
            directory,
        })
    }

    pub fn progress(&self) -> Result<Progress> {
        let results = child_directory(&self.directory, "results", false)?;
        Ok(self.summarize(&self.statuses(&results)?, None))
    }

    /// Resolve an already verified snapshot only when there are acquired claims.
    ///
    /// A function whose build panics is recorded as failed with a `panic: `
    /// diagnostic and the rest of the slice is published. A transient store
    /// or I/O error records no row until `MAX_TRANSIENT_ATTEMPTS` attempts,
    /// counted in the claim file, have ended that way; the row then fails
    /// with a `retries_exhausted: ` diagnostic. `processed_this_call` counts
    /// published rows.
    pub fn run_with_snapshot(
        &self,
        max_functions: usize,
        open: impl FnOnce() -> Result<PathBuf>,
    ) -> Result<Progress> {
        ensure!(
            (1..=MAX_SWEEP_SLICE_FUNCTIONS).contains(&max_functions),
            "Wasm sweep slice budget must be 1..={MAX_SWEEP_SLICE_FUNCTIONS}"
        );
        let profile = Profile::from_plan(&self.plan.profile)
            .context("unsupported Wasm sweep profile; prepare the current profile")?;
        let results = child_directory(&self.directory, "results", true)?;
        let claims_dir = child_directory(&self.directory, "claims", true)?;
        let claimed = claim_grouped_batch(
            &claims_dir,
            self.plan.imported_function_count,
            RUN_CHUNK_FUNCTIONS,
            max_functions,
            || self.statuses(&results),
        )?;
        let mut processed = claimed.claims.len();
        if processed != 0 {
            let path = open()?;
            let indices: Vec<_> = claimed
                .claims
                .iter()
                .map(|(index, _)| *index as u32)
                .collect();
            // A panic in one function becomes that row's failure only.
            let artifacts = isolate_batch(&indices, |indices| {
                build_pseudocode_batch_with_snapshot(
                    &self.root,
                    &self.plan.binary_id,
                    indices,
                    &path,
                    profile,
                )
            })?;
            let failed = |diagnostic| FunctionResult {
                status: SweepResultStatus::Failed,
                artifact_id: None,
                error: Some(diagnostic),
            };
            let mut rows = Vec::with_capacity(processed);
            for ((index, claim), artifact) in claimed.claims.iter().zip(artifacts) {
                let result = match artifact {
                    Isolated::Panicked(diagnostic) => failed(diagnostic),
                    // A store or I/O error may not repeat. Leave the row
                    // pending until its bounded attempts are used.
                    Isolated::Built(Err(error)) if is_transient(&error) => {
                        match transient_member(claim, &error) {
                            Some(diagnostic) => failed(diagnostic),
                            None => continue,
                        }
                    }
                    Isolated::Built(artifact) => self.function_result(*index, artifact)?,
                };
                rows.push((
                    *index,
                    StoredResult {
                        sweep_id: self.sweep_id.clone(),
                        result,
                    },
                ));
            }
            processed = rows.len();
            if processed != 0 {
                publish_result_rows(&results, &rows)?;
            }
        }
        drop(claimed);
        Ok(self.summarize(&self.statuses(&results)?, Some(processed)))
    }

    /// Run a full resumable WebAssembly sweep to completion across `workers`
    /// threads, verifying the snapshot once and publishing compact 256-function
    /// `.wasmpack` and contiguous `.zrun` files.
    pub fn run_to_completion_with_snapshot(
        &self,
        workers: usize,
        open: impl FnOnce() -> Result<PathBuf>,
    ) -> Result<Progress> {
        ensure!(
            (1..=MAX_SWEEP_WORKERS).contains(&workers),
            "Wasm sweep workers must be 1..={MAX_SWEEP_WORKERS}"
        );
        let profile = Profile::from_plan(&self.plan.profile)
            .context("unsupported Wasm sweep profile; prepare the current profile")?;
        let results = child_directory(&self.directory, "results", true)?;
        let claims_dir = child_directory(&self.directory, "claims", true)?;
        let initial_statuses = self.statuses(&results)?;
        let first_body = self.plan.imported_function_count;
        let local_count = self.plan.function_count.saturating_sub(first_body);
        let groups: Vec<usize> = (0..local_count.div_ceil(RUN_CHUNK_FUNCTIONS))
            .filter(|&group| {
                let start = first_body + group * RUN_CHUNK_FUNCTIONS;
                let end = (start + RUN_CHUNK_FUNCTIONS).min(self.plan.function_count);
                initial_statuses[start..end]
                    .iter()
                    .any(|status| status.is_none())
            })
            .collect();
        if groups.is_empty() {
            return Ok(self.summarize(&initial_statuses, Some(0)));
        }
        let path = open()?;
        let shared = SharedWasmInput::open(&self.root, &self.plan.binary_id, &path)?;
        let next_group = AtomicUsize::new(0);
        let total_processed = AtomicUsize::new(0);
        let first_error: Mutex<Option<anyhow::Error>> = Mutex::new(None);
        let worker_count = workers.min(groups.len()).max(1);

        std::thread::scope(|scope| {
            for worker in 0..worker_count {
                let spawn_result = std::thread::Builder::new()
                    .name(format!("wasm-sweep-{worker}"))
                    .stack_size(WORKER_STACK_BYTES)
                    .spawn_scoped(scope, || {
                        while let Some(&group) = {
                            if first_error.lock().is_ok_and(|err| err.is_some()) {
                                None
                            } else {
                                let idx = next_group.fetch_add(1, Ordering::Relaxed);
                                groups.get(idx)
                            }
                        } {
                            match self.run_group(
                                group,
                                &claims_dir,
                                &results,
                                &shared,
                                &path,
                                profile,
                            ) {
                                Ok(count) => {
                                    total_processed.fetch_add(count, Ordering::Relaxed);
                                }
                                Err(error) => {
                                    if let Ok(mut slot) = first_error.lock()
                                        && slot.is_none()
                                    {
                                        *slot = Some(error);
                                    }
                                    break;
                                }
                            }
                        }
                    });
                if let Err(error) = spawn_result {
                    if let Ok(mut slot) = first_error.lock()
                        && slot.is_none()
                    {
                        *slot =
                            Some(anyhow::Error::from(error).context("spawning Wasm sweep worker"));
                    }
                    break;
                }
            }
        });
        if let Some(error) = first_error.into_inner().ok().flatten() {
            return Err(error);
        }
        Ok(self.summarize(
            &self.statuses(&results)?,
            Some(total_processed.load(Ordering::Relaxed)),
        ))
    }

    fn run_group(
        &self,
        group: usize,
        claims_dir: &Path,
        results: &Path,
        shared: &SharedWasmInput,
        path: &Path,
        profile: Profile,
    ) -> Result<usize> {
        let first_body = self.plan.imported_function_count;
        let start = first_body + group * RUN_CHUNK_FUNCTIONS;
        let end = (start + RUN_CHUNK_FUNCTIONS).min(self.plan.function_count);
        let Some(claimed) = claim_group(claims_dir, group, start, end, || self.statuses(results))?
        else {
            return Ok(0);
        };
        let count = claimed.len();
        let fn_indices: Vec<u32> = (0..count).map(|pos| claimed.index_at(pos) as u32).collect();
        let artifacts = isolate_batch(&fn_indices, |batch| {
            shared.build_chunk(&self.root, &self.plan.binary_id, batch, path, profile)
        })?;
        let failed = |diagnostic| FunctionResult {
            status: SweepResultStatus::Failed,
            artifact_id: None,
            error: Some(diagnostic),
        };
        let mut rows = Vec::with_capacity(count);
        for (pos, artifact) in artifacts.into_iter().enumerate() {
            let index = claimed.index_at(pos);
            let result = match artifact {
                Isolated::Panicked(diagnostic) => failed(diagnostic),
                Isolated::Built(Err(error)) if is_transient(&error) => {
                    match transient_candidate_member(
                        claims_dir,
                        index,
                        claimed.claim_file(pos),
                        &error,
                    ) {
                        Some(diagnostic) => failed(diagnostic),
                        None => continue,
                    }
                }
                Isolated::Built(artifact) => self.function_result(index, artifact)?,
            };
            rows.push((
                index,
                StoredResult {
                    sweep_id: self.sweep_id.clone(),
                    result,
                },
            ));
        }
        let processed = rows.len();
        if processed != 0 {
            publish_result_rows(results, &rows)?;
        }
        drop(claimed);
        Ok(processed)
    }

    fn function_result(
        &self,
        index: usize,
        artifact: Result<WasmPseudocodeArtifact>,
    ) -> Result<FunctionResult> {
        let artifact = match artifact {
            Ok(artifact) => artifact,
            Err(error) => {
                return Ok(FunctionResult {
                    status: SweepResultStatus::Failed,
                    artifact_id: None,
                    error: Some(bounded_message(&format!("{error:#}"))),
                });
            }
        };
        ensure!(
            artifact.metadata.binary_id == self.plan.binary_id
                && artifact.metadata.index as usize == index,
            "unexpected Wasm pseudocode artifact for function {index}"
        );
        validate_binary_id(&artifact.artifact_id)?;
        let status = match artifact.metadata.status {
            WasmStatus::Complete => SweepResultStatus::Complete,
            WasmStatus::Partial => SweepResultStatus::Partial,
            WasmStatus::Unsupported => SweepResultStatus::Unsupported,
            WasmStatus::Failed => SweepResultStatus::Failed,
        };
        Ok(FunctionResult {
            status,
            artifact_id: Some(artifact.artifact_id),
            error: artifact
                .metadata
                .diagnostic
                .map(|d| bounded_message(&d.message)),
        })
    }

    fn statuses(&self, results: &Path) -> Result<Vec<Option<SweepResultStatus>>> {
        sweep_results::scan_batch_statuses_for_store(
            &self.root,
            results,
            self.plan.function_count,
            self.plan.imported_function_count,
        )
    }

    fn summarize(
        &self,
        statuses: &[Option<SweepResultStatus>],
        processed_this_call: Option<usize>,
    ) -> Progress {
        let plan = &self.plan;
        let mut progress = Progress {
            binary_id: plan.binary_id.clone(),
            sweep_id: self.sweep_id.clone(),
            status: SweepStatus::Pending,
            function_count: plan.function_count,
            imported_function_count: plan.imported_function_count,
            pending: 0,
            processed_this_call,
            complete: 0,
            partial: 0,
            unsupported: plan.imported_function_count,
            failed: 0,
        };
        for status in &statuses[plan.imported_function_count..] {
            match status {
                None => progress.pending += 1,
                Some(SweepResultStatus::Complete) => progress.complete += 1,
                Some(SweepResultStatus::Partial) => progress.partial += 1,
                Some(SweepResultStatus::Unsupported) => progress.unsupported += 1,
                Some(SweepResultStatus::Failed) => progress.failed += 1,
            }
        }
        progress.status = if progress.pending > 0 {
            if progress.pending + plan.imported_function_count == plan.function_count {
                SweepStatus::Pending
            } else {
                SweepStatus::InProgress
            }
        } else if progress.complete == plan.function_count {
            SweepStatus::Complete
        } else if progress.unsupported == plan.function_count {
            SweepStatus::Unsupported
        } else if progress.failed == plan.function_count {
            SweepStatus::Failed
        } else {
            SweepStatus::Partial
        };
        progress
    }
}

pub(crate) fn read_integrity(
    root: &Path,
    binary_id: &str,
    sweep_id: &str,
    offset: usize,
    limit: usize,
) -> Result<sweep_results::IntegrityPage> {
    let runner = Runner::open(root, binary_id, sweep_id)?;
    let plan = &runner.plan;
    let first_body = plan.imported_function_count;
    let results = child_directory(&runner.directory, "results", false)?;
    let index =
        sweep_results::scan_batches_for_store(root, &results, plan.function_count, first_body)?;
    index.integrity_page(
        &results,
        binary_id,
        sweep_id,
        first_body,
        offset,
        limit,
        |_row, saved: &StoredResult| validate_result_row(sweep_id, saved),
    )
}

fn validate_result_row(sweep_id: &str, row: &StoredResult) -> Result<()> {
    ensure!(
        row.sweep_id == sweep_id,
        "Wasm sweep result belongs to another plan"
    );
    if let Some(artifact_id) = &row.result.artifact_id {
        validate_binary_id(artifact_id)?;
    } else {
        ensure!(
            row.result.status == SweepResultStatus::Failed,
            "Wasm sweep function result lacks an artifact ID"
        );
    }
    Ok(())
}

pub fn read_page(
    root: &Path,
    binary_id: &str,
    sweep_id: &str,
    offset: usize,
    limit: usize,
) -> Result<Page> {
    ensure!(
        (1..=MAX_SWEEP_PAGE_ENTRIES).contains(&limit),
        "Wasm sweep page limit must be 1..={MAX_SWEEP_PAGE_ENTRIES}"
    );
    let runner = Runner::open(root, binary_id, sweep_id)?;
    let plan = &runner.plan;
    ensure!(
        offset <= plan.function_count,
        "Wasm sweep offset exceeds function count"
    );
    let end = (offset + limit).min(plan.function_count);
    let mut entries: Vec<_> = (offset..end)
        .map(|index| {
            let imported = index < plan.imported_function_count;
            Entry {
                function_index: index as u32,
                imported,
                result: imported.then(|| FunctionResult {
                    status: SweepResultStatus::Unsupported,
                    artifact_id: None,
                    error: Some("imported function has no local body".to_owned()),
                }),
            }
        })
        .collect();
    let results = child_directory(&runner.directory, "results", false)?;
    let index = sweep_results::scan_batches_for_store(
        root,
        &results,
        plan.function_count,
        plan.imported_function_count,
    )?;
    index.visit_records(&results, offset..end, |index, row: StoredResult| {
        validate_result_row(sweep_id, &row)?;
        entries[index - offset].result = Some(row.result);
        Ok(())
    })?;
    Ok(Page {
        binary_id: binary_id.to_owned(),
        sweep_id: sweep_id.to_owned(),
        offset,
        entries,
        next_offset: (end < plan.function_count).then_some(end),
    })
}

fn publish_result_rows(results: &Path, rows: &[(usize, StoredResult)]) -> Result<()> {
    let contiguous = rows
        .windows(2)
        .all(|pair| pair[0].0.checked_add(1) == Some(pair[1].0));
    if contiguous {
        for chunk in rows.chunks(RUN_CHUNK_FUNCTIONS) {
            let staged = sweep_results::stage_publication_chunk(results, chunk)?;
            staged.sync()?;
            staged.publish()?;
        }
    } else {
        for chunk in rows.chunks(sweep_results::MAX_BATCH_ROWS) {
            sweep_results::publish_batch(results, chunk)?;
        }
    }
    Ok(())
}

fn sweep_directory(root: &Path, binary_id: &str, sweep_id: &str, create: bool) -> Result<PathBuf> {
    validate_binary_id(binary_id)?;
    validate_binary_id(sweep_id).context("invalid Wasm sweep ID")?;
    let object = object_directory(root, binary_id, false)?;
    let sweeps = child_directory(&object, "wasm-sweeps", create)?;
    child_directory(&sweeps, sweep_id, create)
}

fn bounded_message(message: &str) -> String {
    message.chars().take(512).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::{Materialization, snapshot_input};
    use std::io::Write;

    struct TestRoot {
        path: PathBuf,
        cleanup: bool,
    }

    impl TestRoot {
        fn new() -> Self {
            #[cfg(windows)]
            {
                static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                let sequence = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let path =
                    PathBuf::from(std::env::var_os("LOCALAPPDATA").expect("LOCALAPPDATA")).join(
                        format!("zword-wasm-sweep-{}-{sequence}", std::process::id()),
                    );
                Self {
                    path,
                    cleanup: true,
                }
            }
            #[cfg(not(windows))]
            {
                Self {
                    path: std::env::temp_dir(),
                    cleanup: false,
                }
            }
        }
    }

    impl Drop for TestRoot {
        fn drop(&mut self) {
            if self.cleanup {
                let _ = fs::remove_dir_all(&self.path);
            }
        }
    }

    fn test_materialization() -> Result<(TestRoot, Materialization)> {
        let root = TestRoot::new();
        let materialization = Materialization::new(&root.path)?;
        Ok((root, materialization))
    }

    #[cfg(windows)]
    #[test]
    fn local_wasm_plan_with_public_acl_is_refused() -> Result<()> {
        let (_test_root, scratch) = test_materialization()?;
        let root = scratch.directory();
        let binary_id = "d".repeat(64);
        object_directory(root, &binary_id, true)?;
        ensure!(
            crate::store::trust::origin(root) == crate::store::trust::Origin::Local,
            "test store was not local"
        );
        let plan = Plan {
            binary_id: binary_id.clone(),
            profile: Profile::CURRENT.plan_name().to_owned(),
            function_count: 0,
            imported_function_count: 0,
        };
        let sweep_id = plan.id()?;
        let directory = sweep_directory(root, &binary_id, &sweep_id, true)?;
        let manifest = directory.join("plan.json");
        publish_json(&manifest, &plan, MAX_PLAN_BYTES)?;
        Runner::open(root, &binary_id, &sweep_id)?;
        let changed = std::process::Command::new("icacls")
            .arg(&manifest)
            .arg("/grant")
            .arg("*S-1-1-0:(M)")
            .output()?;
        ensure!(
            changed.status.success(),
            "icacls could not change Wasm plan ACL"
        );
        let refused = Runner::open(root, &binary_id, &sweep_id)
            .err()
            .context("a public Local Wasm plan was admitted")?;
        ensure!(
            refused
                .downcast_ref::<crate::store::trust::UnsafeLocalCache>()
                .is_some(),
            "unexpected Local Wasm plan refusal: {refused:#}"
        );
        Ok(())
    }

    #[test]
    fn resumes_claimed_bodies_and_authenticates_committed_pages() {
        let (_test_root, scratch) = test_materialization().unwrap();
        let root = scratch.directory();
        let source = root.join("fixture.wasm");
        // One imported function followed by two local () -> () bodies.
        let module = [
            0, 97, 115, 109, 1, 0, 0, 0, 1, 4, 1, 0x60, 0, 0, 2, 7, 1, 1, b'm', 1, b'f', 0, 0, 3,
            3, 2, 0, 0, 10, 7, 2, 2, 0, 0x0b, 2, 0, 0x0b,
        ];
        fs::write(&source, module).unwrap();
        let snapshot = snapshot_input(&source, root, 1024).unwrap();
        let binary_id = &snapshot.binary_id;
        let prepared = prepare_with_snapshot(root, binary_id, &snapshot.path).unwrap();
        let sweep_id = &prepared.sweep_id;
        assert_eq!(
            (
                prepared.function_count,
                prepared.pending,
                prepared.unsupported
            ),
            (3, 2, 1)
        );
        assert_eq!(prepared.status, SweepStatus::Pending);

        let runner = Runner::open(root, binary_id, sweep_id).unwrap();
        let locked = open_checked_lock(&runner.directory.join("claims/1.lock")).unwrap();
        locked.lock().unwrap();
        let first = runner
            .run_with_snapshot(2, || Ok(snapshot.path.clone()))
            .unwrap();
        assert_eq!(
            (first.pending, first.complete, first.processed_this_call),
            (1, 1, Some(1))
        );
        let blocked = runner
            .run_with_snapshot(2, || panic!("only pending body is locked"))
            .unwrap();
        assert_eq!(blocked.processed_this_call, Some(0));
        drop(locked);

        let page = read_page(root, binary_id, sweep_id, 0, 2).unwrap();
        assert_eq!(page.next_offset, Some(2));
        assert!(page.entries[0].imported);
        assert_eq!(
            page.entries[0].result.as_ref().unwrap().status,
            SweepResultStatus::Unsupported
        );
        assert!(page.entries[1].result.is_none());

        let resumed = Runner::open(root, binary_id, sweep_id).unwrap();
        let final_progress = resumed
            .run_with_snapshot(1, || Ok(snapshot.path.clone()))
            .unwrap();
        assert_eq!(final_progress.status, SweepStatus::Partial);
        assert_eq!(
            (final_progress.complete, final_progress.unsupported),
            (2, 1)
        );
        let page = read_page(root, binary_id, sweep_id, 0, 3).unwrap();
        assert_eq!(page.next_offset, None);
        for entry in &page.entries[1..] {
            let artifact_id = entry.result.as_ref().unwrap().artifact_id.as_ref().unwrap();
            let targeted = crate::wasm_store::build_pseudocode_with_snapshot(
                root,
                binary_id,
                entry.function_index,
                &snapshot.path,
            )
            .unwrap();
            assert_eq!(&targeted.artifact_id, artifact_id);
        }

        #[cfg(windows)]
        {
            let mut permissions = fs::metadata(&snapshot.path).unwrap().permissions();
            permissions.set_readonly(false);
            fs::set_permissions(&snapshot.path, permissions).unwrap();
        }
        fs::remove_file(&snapshot.path).unwrap();
        let done = resumed
            .run_with_snapshot(2, || panic!("completed sweep needs no snapshot"))
            .unwrap();
        assert_eq!(done.processed_this_call, Some(0));
        let results = runner.directory.join("results");
        for entry in fs::read_dir(results).unwrap() {
            fs::OpenOptions::new()
                .append(true)
                .open(entry.unwrap().path())
                .unwrap()
                .write_all(b" ")
                .unwrap();
        }
        let error = read_page(root, binary_id, sweep_id, 1, 2).unwrap_err();
        assert!(format!("{error:#}").contains("digest mismatch"));
    }

    #[test]
    fn one_panicking_body_does_not_rescan_the_module_per_member() {
        use crate::wasm::tests::{PANIC_AT, SCANS};
        let (_test_root, scratch) = test_materialization().unwrap();
        let root = scratch.directory();
        let source = root.join("fixture.wasm");
        // One imported function followed by `bodies` local () -> () bodies.
        let bodies = 8u8;
        let mut module = vec![0, 97, 115, 109, 1, 0, 0, 0, 1, 4, 1, 0x60, 0, 0];
        module.extend([2, 7, 1, 1, b'm', 1, b'f', 0, 0]);
        module.extend([3, 1 + bodies, bodies]);
        module.extend(std::iter::repeat_n(0, usize::from(bodies)));
        module.extend([10, 1 + 3 * bodies, bodies]);
        for _ in 0..bodies {
            module.extend([2, 0, 0x0b]);
        }
        fs::write(&source, &module).unwrap();
        let snapshot = snapshot_input(&source, root, 1024).unwrap();
        let binary_id = &snapshot.binary_id;
        let prepared = prepare_with_snapshot(root, binary_id, &snapshot.path).unwrap();
        let runner = Runner::open(root, binary_id, &prepared.sweep_id).unwrap();
        PANIC_AT.with(|at| at.set(Some(3)));
        SCANS.with(|scans| scans.set(0));
        let progress = runner.run_with_snapshot(usize::from(bodies), || Ok(snapshot.path.clone()));
        let scans = SCANS.with(|scans| scans.get());
        PANIC_AT.with(|at| at.set(None));
        eprintln!("module scans: {scans}");
        let progress = progress.unwrap();
        assert_eq!(
            (progress.complete, progress.failed),
            (usize::from(bodies) - 1, 1)
        );
        let page = read_page(root, binary_id, &prepared.sweep_id, 3, 1).unwrap();
        let result = page.entries[0].result.as_ref().unwrap();
        assert_eq!(result.status, SweepResultStatus::Failed);
        assert!(
            result
                .error
                .as_deref()
                .unwrap()
                .starts_with("panic: injected panic in function 3 at ")
        );
        assert_eq!(scans, 1, "module scans for one slice with one panic");
    }

    fn write_leb_u32(out: &mut Vec<u8>, mut value: u32) {
        loop {
            let mut byte = (value & 0x7f) as u8;
            value >>= 7;
            if value != 0 {
                byte |= 0x80;
            }
            out.push(byte);
            if value == 0 {
                break;
            }
        }
    }

    #[test]
    fn full_parallel_wasm_sweep_uses_compact_packs_and_serves_offline_pages() -> Result<()> {
        let (_test_root, scratch) = test_materialization()?;
        let root = scratch.directory();
        let source = root.join("synthetic-300.wasm");

        let count = 300u32;
        let mut func_sec = Vec::new();
        write_leb_u32(&mut func_sec, count);
        func_sec.extend(std::iter::repeat_n(0u8, count as usize));

        // Each body: (i32) -> i32 doing `local.get 0; i32.const 1; i32.add; end`
        let body = [0u8, 0x20, 0, 0x41, 1, 0x6a, 0x0b];
        let mut code_sec = Vec::new();
        write_leb_u32(&mut code_sec, count);
        for _ in 0..count {
            write_leb_u32(&mut code_sec, body.len() as u32);
            code_sec.extend_from_slice(&body);
        }

        let mut module = vec![
            0, 97, 115, 109, 1, 0, 0, 0, // header
            1, 6, 1, 0x60, 1, 0x7f, 1, 0x7f, // type 0: (i32) -> i32
            3,
        ];
        write_leb_u32(&mut module, func_sec.len() as u32);
        module.extend_from_slice(&func_sec);
        module.push(10);
        write_leb_u32(&mut module, code_sec.len() as u32);
        module.extend_from_slice(&code_sec);

        fs::write(&source, &module)?;
        let snapshot = snapshot_input(&source, root, 1024 * 1024)?;
        let binary_id = &snapshot.binary_id;

        let prepared = prepare_with_snapshot(root, binary_id, &snapshot.path)?;
        assert_eq!(prepared.function_count, 300);
        assert_eq!(prepared.pending, 300);

        let runner = Runner::open(root, binary_id, &prepared.sweep_id)?;
        let done = runner.run_to_completion_with_snapshot(4, || Ok(snapshot.path.clone()))?;
        assert_eq!(done.complete, 300);
        assert_eq!(done.pending, 0);
        assert_eq!(done.failed, 0);
        assert_eq!(done.processed_this_call, Some(300));

        // Verify compact storage: 2 `.wasmpack` files, 2 result files, 0 loose `.bin` files.
        let obj_dir = object_directory(root, binary_id, false)?;
        let loose_count = fs::read_dir(&obj_dir)?
            .filter_map(|e| e.ok())
            .filter(|e| {
                e.file_name()
                    .to_string_lossy()
                    .starts_with("wasm-pseudocode-function-")
            })
            .count();
        assert_eq!(
            loose_count, 0,
            "expected zero loose per-function Wasm files"
        );
        let packs_dir = obj_dir.join("wasm-sweep-packs");
        let pack_files: Vec<PathBuf> = fs::read_dir(&packs_dir)?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .collect();
        assert_eq!(
            pack_files.len(),
            2,
            "300 functions with deterministic 256-function groups should produce 2 .wasmpack files"
        );
        let results_dir =
            sweep_directory(root, binary_id, &prepared.sweep_id, false)?.join("results");
        assert_eq!(fs::read_dir(&results_dir)?.count(), 2);

        // Remove snapshot and verify offline pinned reads, expression folding, and integrity.
        #[cfg(windows)]
        {
            let mut perms = fs::metadata(&snapshot.path)?.permissions();
            perms.set_readonly(false);
            fs::set_permissions(&snapshot.path, perms)?;
        }
        fs::remove_file(&snapshot.path)?;
        let p0 = read_page(root, binary_id, &prepared.sweep_id, 0, 32)?;
        let p_last = read_page(root, binary_id, &prepared.sweep_id, 299, 1)?;
        let first_id = p0.entries[0]
            .result
            .as_ref()
            .unwrap()
            .artifact_id
            .as_ref()
            .unwrap();
        let last_id = p_last.entries[0]
            .result
            .as_ref()
            .unwrap()
            .artifact_id
            .as_ref()
            .unwrap();
        let doc0 = crate::wasm_store::pseudocode_page(root, binary_id, 0, first_id, 0, 16)?;
        assert!(
            doc0.lines
                .iter()
                .any(|l| l.text == "return (local[0] + 1);"),
            "{:?}",
            doc0.lines
        );
        let doc_last = crate::wasm_store::pseudocode_page(root, binary_id, 299, last_id, 0, 16)?;
        assert!(
            doc_last
                .lines
                .iter()
                .any(|l| l.text == "return (local[0] + 1);")
        );

        let integ = read_integrity(root, binary_id, &prepared.sweep_id, 0, 64)?;
        assert!(
            integ
                .entries
                .iter()
                .all(|e| e.integrity == sweep_results::ResultIntegrity::Verified)
        );

        // Tampering with a `.wasmpack` byte must be rejected on read.
        let target_pack = pack_files
            .iter()
            .find(|p| p.file_name().unwrap().to_string_lossy().contains("pack-0-"))
            .expect("first pack");
        let mut bytes = fs::read(target_pack)?;
        bytes[0] ^= 0xff;
        fs::write(target_pack, bytes)?;
        assert!(crate::wasm_store::pseudocode_page(root, binary_id, 0, first_id, 0, 16).is_err());
        Ok(())
    }

    #[test]
    fn concurrent_all_with_different_workers_and_partial_slices_produce_zero_duplicates()
    -> Result<()> {
        let (_test_root, scratch) = test_materialization()?;
        let root = scratch.directory().to_path_buf();
        let source = root.join("synthetic-600.wasm");

        let count = 600u32;
        let mut func_sec = Vec::new();
        write_leb_u32(&mut func_sec, count);
        func_sec.extend(std::iter::repeat_n(0u8, count as usize));
        let body = [0u8, 0x20, 0, 0x41, 1, 0x6a, 0x0b];
        let mut code_sec = Vec::new();
        write_leb_u32(&mut code_sec, count);
        for _ in 0..count {
            write_leb_u32(&mut code_sec, body.len() as u32);
            code_sec.extend_from_slice(&body);
        }
        let mut module = vec![
            0, 97, 115, 109, 1, 0, 0, 0, 1, 6, 1, 0x60, 1, 0x7f, 1, 0x7f, 3,
        ];
        write_leb_u32(&mut module, func_sec.len() as u32);
        module.extend_from_slice(&func_sec);
        module.push(10);
        write_leb_u32(&mut module, code_sec.len() as u32);
        module.extend_from_slice(&code_sec);

        fs::write(&source, &module)?;
        let snapshot = snapshot_input(&source, &root, 1024 * 1024)?;
        let binary_id = snapshot.binary_id.clone();
        let snap_path = snapshot.path.clone();

        let prepared = prepare_with_snapshot(&root, &binary_id, &snap_path)?;
        assert_eq!(prepared.function_count, 600);
        let sweep_id = prepared.sweep_id.clone();
        let barrier = std::sync::Barrier::new(3);

        std::thread::scope(|scope| -> Result<()> {
            let h1 = scope.spawn(|| -> Result<Progress> {
                let runner = Runner::open(&root, &binary_id, &sweep_id)?;
                barrier.wait();
                runner.run_to_completion_with_snapshot(4, || Ok(snap_path.clone()))
            });
            let h2 = scope.spawn(|| -> Result<Progress> {
                let runner = Runner::open(&root, &binary_id, &sweep_id)?;
                barrier.wait();
                runner.run_to_completion_with_snapshot(1, || Ok(snap_path.clone()))
            });
            let h3 = scope.spawn(|| -> Result<()> {
                let runner = Runner::open(&root, &binary_id, &sweep_id)?;
                barrier.wait();
                loop {
                    let progress = runner.run_with_snapshot(16, || Ok(snap_path.clone()))?;
                    if progress.pending == 0 || progress.processed_this_call == Some(0) {
                        break;
                    }
                }
                Ok(())
            });
            h1.join().expect("wasm --all 4 worker thread")?;
            h2.join().expect("wasm --all 1 worker thread")?;
            h3.join().expect("wasm partial slice thread")?;
            Ok(())
        })?;

        let runner = Runner::open(&root, &binary_id, &sweep_id)?;
        let done = runner.run_to_completion_with_snapshot(2, || Ok(snap_path.clone()))?;
        assert_eq!(done.complete, 600);
        assert_eq!(done.pending, 0);
        assert_eq!(done.failed, 0);

        let mut offset = 0;
        let mut verified = 0;
        while offset < 600 {
            let page = read_integrity(&root, &binary_id, &sweep_id, offset, 128)?;
            assert!(
                page.entries
                    .iter()
                    .all(|e| e.integrity == sweep_results::ResultIntegrity::Verified)
            );
            verified += page.entries.len();
            match page.next_offset {
                Some(next) => offset = next,
                None => break,
            }
        }
        assert_eq!(verified, 600);
        Ok(())
    }
}
