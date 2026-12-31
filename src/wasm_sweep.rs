//! Bounded, resumable pseudocode sweeps of the core Wasm function index space.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::store::{is_redirect, object_directory, validate_binary_id};
use crate::sweep::{SweepResultStatus, SweepStatus, publish_json, read_json_for_store};
use crate::sweep_results::{
    self, BatchRecord, Isolated, checked_directory as child_directory, claim_batch, is_transient,
    isolate_batch, open_checked_lock, transient_member,
};
use crate::wasm::WasmStatus;
use crate::wasm_pseudocode::Profile;
use crate::wasm_store::{
    WasmPseudocodeArtifact, build_pseudocode_batch_with_snapshot, sweep_inventory_with_snapshot,
};

pub const MAX_SWEEP_SLICE_FUNCTIONS: usize = sweep_results::MAX_BATCH_ROWS;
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
        Ok(format!("{:x}", Sha256::digest(serde_json::to_vec(self)?)))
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
        let claims = claim_batch(
            &claims_dir,
            self.plan.imported_function_count,
            max_functions,
            || self.statuses(&results),
        )?;
        let mut processed = claims.len();
        if processed != 0 {
            let path = open()?;
            let indices: Vec<_> = claims.iter().map(|(index, _)| *index as u32).collect();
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
            for ((index, claim), artifact) in claims.iter().zip(artifacts) {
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
                sweep_results::publish_batch(&results, &rows)?;
            }
        }
        drop(claims);
        Ok(self.summarize(&self.statuses(&results)?, Some(processed)))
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
        #[allow(clippy::permissions_set_readonly_false)]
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
}
