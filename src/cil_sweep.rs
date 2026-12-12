//! Bounded, resumable pseudocode sweeps of the managed PE MethodDef table.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};

use crate::cil_pseudocode_store::{
    CilPseudocodeArtifact, Profile, SharedCilInput, build_pseudocode_batch_with_snapshot,
    sweep_inventory_with_snapshot,
};
use crate::fast_hash::sha256_hex;
use crate::store::{is_redirect, object_directory, validate_binary_id};
use crate::sweep::{SweepResultStatus, SweepStatus, publish_json, read_json_for_store};
use crate::sweep_results::{
    self, BatchRecord, Isolated, checked_directory, claim_group, claim_grouped_batch, is_transient,
    isolate_batch, open_checked_lock, transient_candidate_member, transient_member,
};

pub const MAX_SWEEP_SLICE_METHODS: usize = sweep_results::MAX_BATCH_ROWS;
pub const MAX_SWEEP_WORKERS: usize = 64;
const RUN_CHUNK_METHODS: usize = sweep_results::MAX_RUN_ROWS;
const WORKER_STACK_BYTES: usize = 16 * 1024 * 1024;
pub const MAX_SWEEP_PAGE_ENTRIES: usize = 128;
const MAX_SWEEP_METHODS: usize = 1_000_000;
const MAX_PLAN_BYTES: u64 = 4096;

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Plan {
    binary_id: String,
    profile: String,
    method_count: usize,
}

impl Plan {
    fn id(&self) -> Result<String> {
        Ok(sha256_hex(&serde_json::to_vec(self)?))
    }

    fn validate(&self) -> Result<Profile> {
        ensure!(
            self.method_count <= MAX_SWEEP_METHODS,
            "CIL sweep requires a bounded inventory of at most {MAX_SWEEP_METHODS} MethodDefs"
        );
        Profile::from_name(&self.profile)
    }
}

#[derive(Debug, Serialize)]
pub struct Progress {
    pub binary_id: String,
    pub sweep_id: String,
    pub status: SweepStatus,
    pub method_count: usize,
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
    pub token: u32,
    pub result: Option<MethodResult>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MethodStatus {
    Complete,
    Partial,
    Unsupported,
    Failed,
    Absent,
}

impl MethodStatus {
    fn from_artifact(status: &str) -> Result<Self> {
        match status {
            "complete" => Ok(Self::Complete),
            "partial" => Ok(Self::Partial),
            "unsupported" => Ok(Self::Unsupported),
            "failed" => Ok(Self::Failed),
            "absent" => Ok(Self::Absent),
            _ => bail!("invalid CIL pseudocode artifact status"),
        }
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MethodResult {
    pub status: MethodStatus,
    pub artifact_id: Option<String>,
    pub error: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StoredResult {
    sweep_id: String,
    token: u32,
    result: MethodResult,
}

impl BatchRecord for StoredResult {
    fn status(&self) -> SweepResultStatus {
        match self.result.status {
            MethodStatus::Complete => SweepResultStatus::Complete,
            MethodStatus::Partial => SweepResultStatus::Partial,
            // Absent bodies retain their own status in the row. Batch filenames
            // and progress counts classify them as unsupported.
            MethodStatus::Unsupported | MethodStatus::Absent => SweepResultStatus::Unsupported,
            MethodStatus::Failed => SweepResultStatus::Failed,
        }
    }
}

/// Prepare a plan for a caller-verified snapshot of a managed PE.
pub fn prepare_with_snapshot(root: &Path, binary_id: &str, path: &Path) -> Result<Progress> {
    validate_binary_id(binary_id)?;
    let plan = Plan {
        binary_id: binary_id.to_owned(),
        profile: Profile::CURRENT.name().to_owned(),
        method_count: sweep_inventory_with_snapshot(root, binary_id, path)?,
    };
    plan.validate()?;
    let sweep_id = plan.id()?;
    let directory = sweep_directory(root, binary_id, &sweep_id, true)?;
    checked_directory(&directory, "claims", true)?;
    checked_directory(&directory, "results", true)?;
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
    profile: Profile,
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
            "invalid CIL sweep plan file"
        );
        let plan: Plan = read_json_for_store(root, &manifest, MAX_PLAN_BYTES)?;
        let profile = plan.validate()?;
        ensure!(
            plan.id()? == sweep_id && plan.binary_id == binary_id,
            "CIL sweep plan digest or binary ID mismatch"
        );
        Ok(Self {
            root: root.to_owned(),
            plan,
            profile,
            sweep_id: sweep_id.to_owned(),
            directory,
        })
    }

    pub fn progress(&self) -> Result<Progress> {
        let results = checked_directory(&self.directory, "results", false)?;
        Ok(self.summarize(&self.statuses(&results)?, None))
    }

    /// Resolve the verified snapshot only after acquiring claims for pending rows.
    ///
    /// A MethodDef whose build panics is recorded as failed with a
    /// `panic: ` diagnostic and the rest of the slice is published. A
    /// transient store or I/O error records no row until
    /// `MAX_TRANSIENT_ATTEMPTS` attempts, counted in the claim file, have
    /// ended that way; the row then fails with a `retries_exhausted: `
    /// diagnostic. `processed_this_call` counts published rows.
    pub fn run_with_snapshot(
        &self,
        max_methods: usize,
        open: impl FnOnce() -> Result<PathBuf>,
    ) -> Result<Progress> {
        ensure!(
            (1..=MAX_SWEEP_SLICE_METHODS).contains(&max_methods),
            "CIL sweep slice budget must be 1..={MAX_SWEEP_SLICE_METHODS}"
        );
        let results = checked_directory(&self.directory, "results", true)?;
        let claims_dir = checked_directory(&self.directory, "claims", true)?;
        let claimed = claim_grouped_batch(&claims_dir, 0, RUN_CHUNK_METHODS, max_methods, || {
            self.statuses(&results)
        })?;
        let mut processed = claimed.claims.len();
        if processed != 0 {
            let path = open()?;
            let tokens: Vec<_> = claimed
                .claims
                .iter()
                .map(|(index, _)| method_token(*index))
                .collect();
            // A panic in one MethodDef becomes that row's failure only.
            let artifacts = isolate_batch(&tokens, |tokens| {
                build_pseudocode_batch_with_snapshot(
                    &self.root,
                    &self.plan.binary_id,
                    tokens,
                    &path,
                    self.profile,
                )
            })?;
            let failed = |diagnostic| MethodResult {
                status: MethodStatus::Failed,
                artifact_id: None,
                error: Some(diagnostic),
            };
            let mut rows = Vec::with_capacity(processed);
            for (((index, claim), token), artifact) in
                claimed.claims.iter().zip(tokens).zip(artifacts)
            {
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
                    Isolated::Built(artifact) => self.method_result(token, artifact)?,
                };
                rows.push((
                    *index,
                    StoredResult {
                        sweep_id: self.sweep_id.clone(),
                        token,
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

    /// Run a full resumable CIL sweep to completion across `workers` threads,
    /// sharing one verified snapshot and parsed metadata instance and writing
    /// compact 256-method `.cilpack` and contiguous `.zrun` files.
    pub fn run_to_completion_with_snapshot(
        &self,
        workers: usize,
        open: impl FnOnce() -> Result<PathBuf>,
    ) -> Result<Progress> {
        ensure!(
            (1..=MAX_SWEEP_WORKERS).contains(&workers),
            "CIL sweep workers must be 1..={MAX_SWEEP_WORKERS}"
        );
        let results = checked_directory(&self.directory, "results", true)?;
        let claims_dir = checked_directory(&self.directory, "claims", true)?;
        let initial_statuses = self.statuses(&results)?;
        let method_count = self.plan.method_count;
        let groups: Vec<usize> = (0..method_count.div_ceil(RUN_CHUNK_METHODS))
            .filter(|&group| {
                let start = group * RUN_CHUNK_METHODS;
                let end = (start + RUN_CHUNK_METHODS).min(method_count);
                initial_statuses[start..end]
                    .iter()
                    .any(|status| status.is_none())
            })
            .collect();
        if groups.is_empty() {
            return Ok(self.summarize(&initial_statuses, Some(0)));
        }
        let path = open()?;
        let shared = SharedCilInput::open(&self.root, &self.plan.binary_id, &path, self.profile)?;
        let parsed = shared.parse_metadata();
        let next_group = AtomicUsize::new(0);
        let total_processed = AtomicUsize::new(0);
        let first_error: Mutex<Option<anyhow::Error>> = Mutex::new(None);
        let worker_count = workers.min(groups.len()).max(1);

        std::thread::scope(|scope| {
            for worker in 0..worker_count {
                let spawn_result = std::thread::Builder::new()
                    .name(format!("cil-sweep-{worker}"))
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
                            match self.run_group(group, &claims_dir, &results, &shared, &parsed) {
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
                            Some(anyhow::Error::from(error).context("spawning CIL sweep worker"));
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
        shared: &SharedCilInput,
        parsed: &Isolated<Option<Result<crate::clr::PseudocodeInput<'_>>>>,
    ) -> Result<usize> {
        let start = group * RUN_CHUNK_METHODS;
        let end = (start + RUN_CHUNK_METHODS).min(self.plan.method_count);
        let Some(claimed) = claim_group(claims_dir, group, start, end, || self.statuses(results))?
        else {
            return Ok(0);
        };
        let count = claimed.len();
        let tokens: Vec<u32> = (0..count)
            .map(|pos| method_token(claimed.index_at(pos)))
            .collect();
        let artifacts = isolate_batch(&tokens, |tokens| {
            shared.build_chunk(
                &self.root,
                &self.plan.binary_id,
                tokens,
                parsed,
                self.profile,
            )
        })?;
        let failed = |diagnostic| MethodResult {
            status: MethodStatus::Failed,
            artifact_id: None,
            error: Some(diagnostic),
        };
        let mut rows = Vec::with_capacity(count);
        for (pos, (token, artifact)) in tokens.into_iter().zip(artifacts).enumerate() {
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
                Isolated::Built(artifact) => self.method_result(token, artifact)?,
            };
            rows.push((
                index,
                StoredResult {
                    sweep_id: self.sweep_id.clone(),
                    token,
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

    fn method_result(
        &self,
        token: u32,
        artifact: Result<CilPseudocodeArtifact>,
    ) -> Result<MethodResult> {
        let artifact = match artifact {
            Ok(artifact) => artifact,
            Err(error) => {
                return Ok(MethodResult {
                    status: MethodStatus::Failed,
                    artifact_id: None,
                    error: Some(bounded_message(&format!("{error:#}"))),
                });
            }
        };
        ensure!(
            artifact.metadata.binary_id == self.plan.binary_id
                && artifact.metadata.token == token
                && artifact.metadata.schema_version == self.profile.schema_version(),
            "unexpected CIL pseudocode artifact for MethodDef {token:#010x}"
        );
        validate_binary_id(&artifact.artifact_id)?;
        Ok(MethodResult {
            status: MethodStatus::from_artifact(&artifact.metadata.status)?,
            artifact_id: Some(artifact.artifact_id),
            error: artifact
                .metadata
                .diagnostics
                .first()
                .map(|d| bounded_message(d)),
        })
    }

    fn statuses(&self, results: &Path) -> Result<Vec<Option<SweepResultStatus>>> {
        sweep_results::scan_batch_statuses_for_store(&self.root, results, self.plan.method_count, 0)
    }

    fn summarize(
        &self,
        statuses: &[Option<SweepResultStatus>],
        processed_this_call: Option<usize>,
    ) -> Progress {
        let method_count = self.plan.method_count;
        let mut progress = Progress {
            binary_id: self.plan.binary_id.clone(),
            sweep_id: self.sweep_id.clone(),
            status: SweepStatus::Pending,
            method_count,
            pending: 0,
            processed_this_call,
            complete: 0,
            partial: 0,
            unsupported: 0,
            failed: 0,
        };
        for status in statuses {
            match status {
                None => progress.pending += 1,
                Some(SweepResultStatus::Complete) => progress.complete += 1,
                Some(SweepResultStatus::Partial) => progress.partial += 1,
                Some(SweepResultStatus::Unsupported) => progress.unsupported += 1,
                Some(SweepResultStatus::Failed) => progress.failed += 1,
            }
        }
        progress.status = match progress.pending {
            0 if progress.complete == method_count => SweepStatus::Complete,
            0 if progress.unsupported == method_count => SweepStatus::Unsupported,
            0 if progress.failed == method_count => SweepStatus::Failed,
            0 => SweepStatus::Partial,
            pending if pending == method_count => SweepStatus::Pending,
            _ => SweepStatus::InProgress,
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

    let first_body = 0;
    let results = checked_directory(&runner.directory, "results", false)?;
    let index = sweep_results::scan_batches_for_store(
        root,
        &results,
        runner.plan.method_count,
        first_body,
    )?;
    index.integrity_page(
        &results,
        binary_id,
        sweep_id,
        first_body,
        offset,
        limit,
        |row, saved: &StoredResult| validate_result_row(sweep_id, method_token(row), saved),
    )
}

fn validate_result_row(sweep_id: &str, token: u32, row: &StoredResult) -> Result<()> {
    ensure!(
        row.sweep_id == sweep_id && row.token == token,
        "CIL sweep result MethodDef or plan mismatch"
    );
    if let Some(artifact_id) = &row.result.artifact_id {
        validate_binary_id(artifact_id)?;
    } else {
        ensure!(
            row.result.status == MethodStatus::Failed && row.result.error.is_some(),
            "CIL sweep MethodDef result lacks an artifact ID or failure diagnostic"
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
        "CIL sweep page limit must be 1..={MAX_SWEEP_PAGE_ENTRIES}"
    );
    let runner = Runner::open(root, binary_id, sweep_id)?;
    let method_count = runner.plan.method_count;
    ensure!(
        offset <= method_count,
        "CIL sweep offset exceeds MethodDef count"
    );
    let end = (offset + limit).min(method_count);
    let mut entries: Vec<_> = (offset..end)
        .map(|index| Entry {
            token: method_token(index),
            result: None,
        })
        .collect();
    let results = checked_directory(&runner.directory, "results", false)?;
    let index = sweep_results::scan_batches_for_store(root, &results, method_count, 0)?;
    index.visit_records(&results, offset..end, |index, row: StoredResult| {
        let entry = &mut entries[index - offset];
        validate_result_row(sweep_id, entry.token, &row)?;
        entry.result = Some(row.result);
        Ok(())
    })?;
    Ok(Page {
        binary_id: binary_id.to_owned(),
        sweep_id: sweep_id.to_owned(),
        offset,
        entries,
        next_offset: (end < method_count).then_some(end),
    })
}

fn publish_result_rows(results: &Path, rows: &[(usize, StoredResult)]) -> Result<()> {
    let contiguous = rows
        .windows(2)
        .all(|pair| pair[0].0.checked_add(1) == Some(pair[1].0));
    if contiguous {
        for chunk in rows.chunks(RUN_CHUNK_METHODS) {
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

fn method_token(index: usize) -> u32 {
    0x0600_0001 + index as u32
}

fn sweep_directory(root: &Path, binary_id: &str, sweep_id: &str, create: bool) -> Result<PathBuf> {
    validate_binary_id(binary_id)?;
    validate_binary_id(sweep_id).context("invalid CIL sweep ID")?;
    let object = object_directory(root, binary_id, false)?;
    let sweeps = checked_directory(&object, "cil-sweeps", create)?;
    checked_directory(&sweeps, sweep_id, create)
}

fn bounded_message(message: &str) -> String {
    message.chars().take(512).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        cil_pseudocode_store,
        store::{Materialization, default_max_input_bytes, snapshot_input},
    };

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
                let path = PathBuf::from(std::env::var_os("LOCALAPPDATA").expect("LOCALAPPDATA"))
                    .join(format!("zword-cil-sweep-{}-{sequence}", std::process::id()));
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
    fn local_plan_with_public_file_acl_is_refused() -> Result<()> {
        let (_test_root, scratch) = test_materialization()?;
        let root = scratch.directory();
        let binary_id = "a".repeat(64);
        object_directory(root, &binary_id, true)?;
        ensure!(
            crate::store::trust::origin(root) == crate::store::trust::Origin::Local,
            "test store was not local"
        );
        let plan = Plan {
            binary_id: binary_id.clone(),
            profile: Profile::CURRENT.name().to_owned(),
            method_count: 0,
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
        ensure!(changed.status.success(), "icacls could not change plan ACL");
        let refused = Runner::open(root, &binary_id, &sweep_id)
            .err()
            .context("a public Local CIL plan was admitted")?;
        ensure!(
            refused
                .downcast_ref::<crate::store::trust::UnsafeLocalCache>()
                .is_some(),
            "unexpected Local plan refusal: {refused:#}"
        );
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn public_nonempty_result_directory_refuses_cil_publication() -> Result<()> {
        let (_test_root, scratch) = test_materialization()?;
        let root = scratch.directory();
        let binary_id = "e".repeat(64);
        object_directory(root, &binary_id, true)?;
        let plan = Plan {
            binary_id: binary_id.clone(),
            profile: Profile::CURRENT.name().to_owned(),
            method_count: 0,
        };
        let sweep_id = plan.id()?;
        let directory = sweep_directory(root, &binary_id, &sweep_id, true)?;
        checked_directory(&directory, "claims", true)?;
        let results = checked_directory(&directory, "results", true)?;
        publish_json(&directory.join("plan.json"), &plan, MAX_PLAN_BYTES)?;
        let runner = Runner::open(root, &binary_id, &sweep_id)?;
        fs::write(results.join("existing"), b"occupied")?;
        let changed = std::process::Command::new("icacls")
            .arg(&results)
            .arg("/grant")
            .arg("*S-1-1-0:(OI)(CI)(R)")
            .output()?;
        ensure!(
            changed.status.success(),
            "icacls could not change result ACL"
        );
        let refused = runner
            .run_with_snapshot(1, || panic!("no CIL methods need a source"))
            .err()
            .context("a public result directory admitted a CIL sweep write")?;
        ensure!(
            format!("{refused:#}").contains("confidential directory")
                || format!("{refused:#}").contains("access list"),
            "unexpected result-directory refusal: {refused:#}"
        );
        Ok(())
    }

    #[test]
    fn legacy_plan_resumes_with_legacy_artifacts() -> Result<()> {
        let (_test_root, scratch) = test_materialization()?;
        let root = scratch.directory();
        let source = root.join("source");
        fs::write(&source, b"not a PE")?;
        let snapshot = snapshot_input(&source, root, default_max_input_bytes())?;
        let binary_id = &snapshot.binary_id;
        let plan = format!(
            r#"{{"binary_id":"{binary_id}","profile":"cil_pseudocode-v1","method_count":2}}"#
        );
        let sweep_id = sha256_hex(plan.as_bytes());
        let directory = sweep_directory(root, binary_id, &sweep_id, true)?;
        checked_directory(&directory, "claims", true)?;
        checked_directory(&directory, "results", true)?;
        fs::write(directory.join("plan.json"), plan)?;

        let runner = Runner::open(root, binary_id, &sweep_id)?;
        assert_eq!(
            runner
                .run_with_snapshot(1, || Ok(snapshot.path.clone()))?
                .pending,
            1
        );
        let current = cil_pseudocode_store::build_with_snapshot(
            root,
            binary_id,
            method_token(1),
            &snapshot.path,
        )?;
        assert_eq!(current.metadata.schema_version, 4);
        let runner = Runner::open(root, binary_id, &sweep_id)?;
        let progress = runner.run_with_snapshot(1, || Ok(snapshot.path.clone()))?;
        assert_eq!((progress.unsupported, progress.pending), (2, 0));
        fs::remove_file(&snapshot.path)?;

        let page = read_page(root, binary_id, &sweep_id, 0, 2)?;
        for entry in page.entries {
            let result = entry.result.unwrap();
            assert_eq!(result.status, MethodStatus::Unsupported);
            let artifact_id = result.artifact_id.unwrap();
            assert_ne!(artifact_id, current.artifact_id);
            let artifact =
                cil_pseudocode_store::page(root, binary_id, entry.token, &artifact_id, 0, 1)?;
            assert_eq!(artifact.artifact.metadata.schema_version, 1);
        }
        let artifact = cil_pseudocode_store::page(
            root,
            binary_id,
            method_token(1),
            &current.artifact_id,
            0,
            1,
        )?;
        assert_eq!(artifact.artifact.metadata.schema_version, 4);
        Ok(())
    }

    #[test]
    fn retries_uncommitted_claims_and_checks_paged_token_identity() {
        let (_test_root, scratch) = test_materialization().unwrap();
        let root = scratch.directory();
        let binary_id = "0".repeat(64);
        object_directory(root, &binary_id, true).unwrap();
        let plan = Plan {
            binary_id: binary_id.clone(),
            profile: Profile::V1.name().to_owned(),
            method_count: 2,
        };
        let sweep_id = plan.id().unwrap();
        let directory = sweep_directory(root, &binary_id, &sweep_id, true).unwrap();
        let claims = checked_directory(&directory, "claims", true).unwrap();
        let results = checked_directory(&directory, "results", true).unwrap();
        publish_json(&directory.join("plan.json"), &plan, MAX_PLAN_BYTES).unwrap();
        let runner = Runner::open(root, &binary_id, &sweep_id).unwrap();
        assert!(
            runner
                .run_with_snapshot(2, || bail!("snapshot temporarily unavailable"))
                .is_err()
        );
        let locked = claim_grouped_batch(&claims, 0, RUN_CHUNK_METHODS, 2, || {
            runner.statuses(&results)
        })
        .unwrap();
        assert_eq!(locked.claims.len(), 2);
        let skipped = runner
            .run_with_snapshot(2, || panic!("all pending rows are locked"))
            .unwrap();
        assert_eq!(skipped.processed_this_call, Some(0));
        drop(locked);

        let failed = |token| StoredResult {
            sweep_id: sweep_id.clone(),
            token,
            result: MethodResult {
                status: MethodStatus::Failed,
                artifact_id: None,
                error: Some("fixture diagnostic".to_owned()),
            },
        };
        sweep_results::publish_batch(
            &results,
            &[(0, failed(0x0600_0001)), (1, failed(0x0600_0001))],
        )
        .unwrap();
        let progress = runner
            .run_with_snapshot(2, || panic!("all rows are committed"))
            .unwrap();
        assert_eq!((progress.failed, progress.pending), (2, 0));
        assert_eq!(progress.status, SweepStatus::Failed);
        let page = read_page(root, &binary_id, &sweep_id, 0, 1).unwrap();
        assert_eq!(page.entries[0].token, 0x0600_0001);
        assert_eq!(page.next_offset, Some(1));
        let error = read_page(root, &binary_id, &sweep_id, 1, 1).unwrap_err();
        assert!(error.to_string().contains("MethodDef or plan mismatch"));
    }

    /// Build a minimal valid PE32 managed assembly with `method_count` tiny
    /// methods (`ldc.i4.1; ret`) so full parallel sweep, `.cilpack` batching,
    /// offline reads, and integrity checks run without any external fixture.
    fn synthetic_managed_pe(method_count: usize) -> Vec<u8> {
        const TEXT_RVA: u32 = 0x2000;
        const TEXT_OFF: usize = 0x200;
        // Tiny method body at RVA 0x2080: header = (2 << 2) | 2 = 0x0a, ldc.i4.1 (0x17), ret (0x2a).
        const BODY_REL: usize = 0x80;
        const META_REL: usize = 0x100;

        let strings = b"\0Test\0Demo\0Run\0";
        let blobs = [0u8, 3, 0x00, 0x00, 0x08]; // static int32 ()
        // #~ stream: valid tables TypeDef (bit 2) and MethodDef (bit 6).
        let mut tables = Vec::new();
        tables.extend_from_slice(&0u32.to_le_bytes()); // Reserved
        tables.push(2); // MajorVersion
        tables.push(0); // MinorVersion
        tables.push(0); // HeapSizes (all 2-byte indices)
        tables.push(1); // Reserved
        let valid_mask: u64 = (1 << 2) | (1 << 6);
        tables.extend_from_slice(&valid_mask.to_le_bytes());
        tables.extend_from_slice(&0u64.to_le_bytes()); // Sorted
        tables.extend_from_slice(&1u32.to_le_bytes()); // TypeDef rows = 1
        tables.extend_from_slice(&(method_count as u32).to_le_bytes()); // MethodDef rows
        // TypeDef #1 (14 bytes): flags=0, name=6("Demo"), ns=1("Test"), extends=0, field_list=1, method_list=1
        tables.extend_from_slice(&[0, 0, 0, 0, 6, 0, 1, 0, 0, 0, 1, 0, 1, 0]);
        // MethodDef rows (14 bytes each): rva, impl=0, flags=0x10(static), name=11("Run"), sig=1, param=1
        let body_rva = TEXT_RVA + BODY_REL as u32;
        for _ in 0..method_count {
            tables.extend_from_slice(&body_rva.to_le_bytes());
            tables.extend_from_slice(&0u16.to_le_bytes());
            tables.extend_from_slice(&0x0010u16.to_le_bytes());
            tables.extend_from_slice(&11u16.to_le_bytes());
            tables.extend_from_slice(&1u16.to_le_bytes());
            tables.extend_from_slice(&1u16.to_le_bytes());
        }
        while tables.len() % 4 != 0 {
            tables.push(0);
        }
        let mut strings_padded = strings.to_vec();
        while strings_padded.len() % 4 != 0 {
            strings_padded.push(0);
        }
        let mut blobs_padded = blobs.to_vec();
        while blobs_padded.len() % 4 != 0 {
            blobs_padded.push(0);
        }

        // BSJB metadata root
        let version = b"v4.0.30319\0\0"; // 12 bytes
        let mut meta = Vec::new();
        meta.extend_from_slice(&0x424a_5342u32.to_le_bytes()); // BSJB
        meta.extend_from_slice(&1u16.to_le_bytes());
        meta.extend_from_slice(&1u16.to_le_bytes());
        meta.extend_from_slice(&0u32.to_le_bytes());
        meta.extend_from_slice(&(version.len() as u32).to_le_bytes());
        meta.extend_from_slice(version);
        meta.extend_from_slice(&0u16.to_le_bytes()); // Flags
        meta.extend_from_slice(&3u16.to_le_bytes()); // 3 streams: #~, #Strings, #Blob
        let hdr_tables = meta.len();
        meta.extend_from_slice(&[0u8; 8]);
        meta.extend_from_slice(b"#~\0\0");
        let hdr_strings = meta.len();
        meta.extend_from_slice(&[0u8; 8]);
        meta.extend_from_slice(b"#Strings\0\0\0\0");
        let hdr_blobs = meta.len();
        meta.extend_from_slice(&[0u8; 8]);
        meta.extend_from_slice(b"#Blob\0\0\0");

        let off_tables = meta.len() as u32;
        meta.extend_from_slice(&tables);
        let off_strings = meta.len() as u32;
        meta.extend_from_slice(&strings_padded);
        let off_blobs = meta.len() as u32;
        meta.extend_from_slice(&blobs_padded);

        meta[hdr_tables..hdr_tables + 4].copy_from_slice(&off_tables.to_le_bytes());
        meta[hdr_tables + 4..hdr_tables + 8].copy_from_slice(&(tables.len() as u32).to_le_bytes());
        meta[hdr_strings..hdr_strings + 4].copy_from_slice(&off_strings.to_le_bytes());
        meta[hdr_strings + 4..hdr_strings + 8]
            .copy_from_slice(&(strings_padded.len() as u32).to_le_bytes());
        meta[hdr_blobs..hdr_blobs + 4].copy_from_slice(&off_blobs.to_le_bytes());
        meta[hdr_blobs + 4..hdr_blobs + 8]
            .copy_from_slice(&(blobs_padded.len() as u32).to_le_bytes());

        let text_len = (META_REL + meta.len()).next_multiple_of(0x200);
        let mut pe = vec![0u8; TEXT_OFF + text_len];
        // DOS header
        pe[0..2].copy_from_slice(b"MZ");
        pe[0x3c..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        // PE signature + COFF header at 0x80
        let pe_off = 0x80usize;
        pe[pe_off..pe_off + 4].copy_from_slice(b"PE\0\0");
        pe[pe_off + 4..pe_off + 6].copy_from_slice(&0x014cu16.to_le_bytes()); // i386
        pe[pe_off + 6..pe_off + 8].copy_from_slice(&1u16.to_le_bytes()); // 1 section
        let opt_size = 224u16; // PE32 optional header
        pe[pe_off + 20..pe_off + 22].copy_from_slice(&opt_size.to_le_bytes());
        pe[pe_off + 22..pe_off + 24].copy_from_slice(&0x2102u16.to_le_bytes());
        // PE32 optional header at pe_off + 24
        let opt = pe_off + 24;
        pe[opt..opt + 2].copy_from_slice(&0x010bu16.to_le_bytes()); // PE32
        pe[opt + 56..opt + 60]
            .copy_from_slice(&((TEXT_RVA + text_len as u32) + 0x1000).to_le_bytes());
        pe[opt + 60..opt + 64].copy_from_slice(&(TEXT_OFF as u32).to_le_bytes());
        pe[opt + 92..opt + 96].copy_from_slice(&16u32.to_le_bytes()); // NumberOfRvaAndSizes
        // DataDirectory[14] (COM Descriptor / CLI header) at opt + 96 + 14*8 = opt + 208
        pe[opt + 208..opt + 212].copy_from_slice(&TEXT_RVA.to_le_bytes());
        pe[opt + 212..opt + 216].copy_from_slice(&72u32.to_le_bytes());
        // Section header .text at opt + 224
        let sec = opt + opt_size as usize;
        pe[sec..sec + 5].copy_from_slice(b".text");
        pe[sec + 8..sec + 12].copy_from_slice(&(text_len as u32).to_le_bytes());
        pe[sec + 12..sec + 16].copy_from_slice(&TEXT_RVA.to_le_bytes());
        pe[sec + 16..sec + 20].copy_from_slice(&(text_len as u32).to_le_bytes());
        pe[sec + 20..sec + 24].copy_from_slice(&(TEXT_OFF as u32).to_le_bytes());
        pe[sec + 36..sec + 40].copy_from_slice(&0x6000_0020u32.to_le_bytes());
        // CLI header (72 bytes) at TEXT_OFF
        pe[TEXT_OFF..TEXT_OFF + 4].copy_from_slice(&72u32.to_le_bytes()); // cb
        pe[TEXT_OFF + 4..TEXT_OFF + 6].copy_from_slice(&2u16.to_le_bytes()); // MajorRuntimeVersion
        pe[TEXT_OFF + 6..TEXT_OFF + 8].copy_from_slice(&5u16.to_le_bytes()); // MinorRuntimeVersion
        pe[TEXT_OFF + 8..TEXT_OFF + 12]
            .copy_from_slice(&(TEXT_RVA + META_REL as u32).to_le_bytes());
        pe[TEXT_OFF + 12..TEXT_OFF + 16].copy_from_slice(&(meta.len() as u32).to_le_bytes());
        pe[TEXT_OFF + 16..TEXT_OFF + 20].copy_from_slice(&1u32.to_le_bytes()); // ILONLY
        // Tiny method body at TEXT_OFF + BODY_REL
        pe[TEXT_OFF + BODY_REL..TEXT_OFF + BODY_REL + 3].copy_from_slice(&[0x0a, 0x17, 0x2a]);
        // Metadata root at TEXT_OFF + META_REL
        pe[TEXT_OFF + META_REL..TEXT_OFF + META_REL + meta.len()].copy_from_slice(&meta);
        pe
    }

    #[test]
    fn full_parallel_cil_sweep_uses_compact_packs_and_serves_offline_pages() -> Result<()> {
        let (_test_root, scratch) = test_materialization()?;
        let root = scratch.directory();
        let source = root.join("synthetic-400.dll");
        fs::write(&source, synthetic_managed_pe(400))?;
        let snapshot = snapshot_input(&source, root, default_max_input_bytes())?;
        let binary_id = &snapshot.binary_id;

        let prepared = prepare_with_snapshot(root, binary_id, &snapshot.path)?;
        assert_eq!(prepared.method_count, 400);
        assert_eq!(prepared.pending, 400);

        let runner = Runner::open(root, binary_id, &prepared.sweep_id)?;
        let done = runner.run_to_completion_with_snapshot(4, || Ok(snapshot.path.clone()))?;
        assert_eq!(done.complete, 400);
        assert_eq!(done.pending, 0);
        assert_eq!(done.failed, 0);
        assert_eq!(done.processed_this_call, Some(400));

        // Verify compact storage: at most 2 `.cilpack` files, at most 2 result
        // files, and zero loose per-method `.bin`/`.id`/`.lock` files.
        let obj_dir = object_directory(root, binary_id, false)?;
        let loose_count = fs::read_dir(&obj_dir)?
            .filter_map(|e| e.ok())
            .filter(|e| {
                e.file_name()
                    .to_string_lossy()
                    .starts_with("cil-pseudocode-")
            })
            .count();
        assert_eq!(loose_count, 0, "expected zero loose per-method CIL files");
        let packs_dir = obj_dir.join("cil-sweep-packs-v4");
        let pack_files: Vec<PathBuf> = fs::read_dir(&packs_dir)?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .collect();
        assert_eq!(
            pack_files.len(),
            2,
            "400 methods should fit in 2 .cilpack files"
        );
        let results_dir =
            sweep_directory(root, binary_id, &prepared.sweep_id, false)?.join("results");
        let result_count = fs::read_dir(&results_dir)?.count();
        assert_eq!(
            result_count, 2,
            "400 methods should fit in 2 contiguous result files"
        );

        // Remove snapshot and verify offline pinned page reads & integrity.
        fs::remove_file(&snapshot.path)?;
        let page0 = read_page(root, binary_id, &prepared.sweep_id, 0, 128)?;
        let page3 = read_page(root, binary_id, &prepared.sweep_id, 399, 1)?;
        assert_eq!(page0.entries.len(), 128);
        let first_id = page0.entries[0]
            .result
            .as_ref()
            .unwrap()
            .artifact_id
            .as_ref()
            .unwrap();
        let last_id = page3.entries[0]
            .result
            .as_ref()
            .unwrap()
            .artifact_id
            .as_ref()
            .unwrap();
        let first_doc =
            cil_pseudocode_store::page(root, binary_id, method_token(0), first_id, 0, 8)?;
        assert_eq!(first_doc.artifact.metadata.schema_version, 4);
        assert_eq!(first_doc.lines.len(), 2);
        assert!(first_doc.lines[0].text.contains("cil.ldc.i4.1(1)"));
        assert!(first_doc.lines[1].text.contains("return s0"));
        let last_doc =
            cil_pseudocode_store::page(root, binary_id, method_token(399), last_id, 0, 8)?;
        assert_eq!(last_doc.lines.len(), 2);

        let integrity = read_integrity(root, binary_id, &prepared.sweep_id, 0, 64)?;
        assert_eq!(integrity.entries.len(), 64);
        assert!(
            integrity
                .entries
                .iter()
                .all(|e| e.integrity == sweep_results::ResultIntegrity::Verified)
        );

        // Tampering with a `.cilpack` byte must be rejected on read.
        let target_pack = pack_files
            .iter()
            .find(|p| {
                p.file_name()
                    .unwrap()
                    .to_string_lossy()
                    .contains("06000001")
            })
            .expect("first pack");
        let mut bytes = fs::read(target_pack)?;
        bytes[0] ^= 0xff;
        fs::write(target_pack, bytes)?;
        assert!(
            cil_pseudocode_store::page(root, binary_id, method_token(0), first_id, 0, 8).is_err()
        );
        Ok(())
    }

    #[test]
    fn concurrent_all_and_partial_slices_produce_zero_duplicates() -> Result<()> {
        let (_test_root, scratch) = test_materialization()?;
        let root = scratch.directory().to_path_buf();
        let source = root.join("synthetic-600.dll");
        fs::write(&source, synthetic_managed_pe(600))?;
        let snapshot = snapshot_input(&source, &root, default_max_input_bytes())?;
        let binary_id = snapshot.binary_id.clone();
        let snap_path = snapshot.path.clone();

        let prepared = prepare_with_snapshot(&root, &binary_id, &snap_path)?;
        assert_eq!(prepared.method_count, 600);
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
                runner.run_to_completion_with_snapshot(2, || Ok(snap_path.clone()))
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
            h1.join().expect("cil --all 4 worker thread")?;
            h2.join().expect("cil --all 2 worker thread")?;
            h3.join().expect("cil partial slice thread")?;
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

    #[test]
    fn transient_retry_counters_are_isolated_per_candidate_under_exclusive_group() -> Result<()> {
        let (_test_root, scratch) = test_materialization()?;
        let claims_dir = checked_directory(scratch.directory(), "claims", true)?;
        let err = anyhow::Error::from(std::io::Error::new(
            std::io::ErrorKind::Interrupted,
            "simulated transient I/O error",
        ));
        // More than MAX_TRANSIENT_ATTEMPTS distinct candidates each taking one
        // transient failure must all stay retryable.
        for index in 0..(sweep_results::MAX_TRANSIENT_ATTEMPTS as usize + 2) {
            assert!(
                transient_candidate_member(&claims_dir, index, None, &err).is_none(),
                "candidate {index} should not exhaust retries on its first attempt"
            );
        }
        // Only candidate 0 reaches MAX_TRANSIENT_ATTEMPTS.
        for _ in 2..sweep_results::MAX_TRANSIENT_ATTEMPTS {
            assert!(transient_candidate_member(&claims_dir, 0, None, &err).is_none());
        }
        let exhausted = transient_candidate_member(&claims_dir, 0, None, &err)
            .expect("candidate 0 should exhaust retries at MAX_TRANSIENT_ATTEMPTS");
        assert!(exhausted.starts_with("retries_exhausted: "), "{exhausted}");
        // Candidate 1 must remain unaffected by candidate 0's retries.
        assert!(transient_candidate_member(&claims_dir, 1, None, &err).is_none());
        Ok(())
    }
}
