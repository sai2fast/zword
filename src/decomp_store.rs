use std::collections::VecDeque;
use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, ensure};
use base64::{
    Engine,
    engine::general_purpose::{STANDARD, URL_SAFE_NO_PAD},
};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use sha2_fast::{Digest, Sha256};

use crate::fast_hash::{encode_sha256_hex, sha256_bytes, sha256_hex};

use crate::analysis::{AnalysisStatus, BoundaryConfidence};
use crate::batch_pack;
use crate::decompile::pipeline::{Output, SsaDocument};
use crate::decompile::profile::{self, ProfileId, SemanticProfile};
use crate::decompile::{
    ConfidenceSummary, Coverage, DECOMPILATION_SCHEMA_VERSION, Decompilation, DecompilationStatus,
    SourceLine, Unknown,
};
use crate::decompile::{go_recovery, hir, macho_cleanup};
use crate::io_stats::{self, Op};
use crate::ir::ARM32_CONTROL_IR_SCHEMA_VERSION;
use crate::ir::ARM32_IR_SCHEMA_VERSION;
use crate::ir::ARM32_PARALLEL_IR_SCHEMA_VERSION;
use crate::ir::ARM32_TRANSFERS_IR_SCHEMA_VERSION;
use crate::ir::ARM32_WIDE_IR_SCHEMA_VERSION;
use crate::ir::I386_SEGMENT_IR_SCHEMA_VERSION;
use crate::ir::THUMB_IT_IR_SCHEMA_VERSION;
use crate::ir::{
    AARCH64_ARITHMETIC_IR_SCHEMA_VERSION, AARCH64_MULTI_VECTOR_IR_SCHEMA_VERSION,
    AARCH64_PACKED_FP_IR_SCHEMA_VERSION, AARCH64_ROUNDING_IR_SCHEMA_VERSION,
    AARCH64_SCALAR_FP_IR_SCHEMA_VERSION, AARCH64_VECTOR_IR_SCHEMA_VERSION,
    BITFIELD_IR_SCHEMA_VERSION, FunctionIr, GO_CALL_IR_SCHEMA_VERSION,
    I386_GO_CALL_IR_SCHEMA_VERSION, I386_INTEGER_IR_SCHEMA_VERSION, I386_IR_SCHEMA_VERSION,
    IR_SCHEMA_VERSION, LEGACY_IR_SCHEMA_VERSION, PACKED_INTEGER_IR_SCHEMA_VERSION,
    PE_IMPORT_IR_SCHEMA_VERSION, PREVIOUS_IR_SCHEMA_VERSION, RETURN_IR_SCHEMA_VERSION,
    VECTOR_IR_SCHEMA_VERSION, WIDE_INTEGER_IR_SCHEMA_VERSION, supports_schema,
};
use crate::line_codec;
use crate::semantic_pack;
use crate::ssa::{FunctionSsa, SSA_SCHEMA_VERSION, SsaStatus};

const STORE_VERSION: u32 = 1;
/// Compact sweep storage version: derived IR/SSA/HIR documents record no
/// discarded JSON byte sizes or `documents_sha256`, `callees` carries its own
/// SHA-256 (omitted when empty), and pseudocode chunks use layout 5
/// (`LINE_ENCODING_DERIVED_TOKENS`) with tokens derived on demand.
const STORE_VERSION_V2: u32 = 2;
// Bump when semantic generation changes without a schema or package version change.
pub const SEMANTIC_PROFILE: ProfileId = 35;

pub(crate) const fn semantic_profile_for_ir(ir_version: u32) -> ProfileId {
    match ir_version {
        LEGACY_IR_SCHEMA_VERSION => 10,
        PREVIOUS_IR_SCHEMA_VERSION => 11,
        BITFIELD_IR_SCHEMA_VERSION => 12,
        RETURN_IR_SCHEMA_VERSION => 13,
        VECTOR_IR_SCHEMA_VERSION => 14,
        WIDE_INTEGER_IR_SCHEMA_VERSION => 15,
        GO_CALL_IR_SCHEMA_VERSION => 16,
        PE_IMPORT_IR_SCHEMA_VERSION => 17,
        AARCH64_VECTOR_IR_SCHEMA_VERSION => 18,
        AARCH64_MULTI_VECTOR_IR_SCHEMA_VERSION => 19,
        PACKED_INTEGER_IR_SCHEMA_VERSION => 20,
        I386_IR_SCHEMA_VERSION => 21,
        I386_INTEGER_IR_SCHEMA_VERSION => 22,
        I386_GO_CALL_IR_SCHEMA_VERSION => 23,
        I386_SEGMENT_IR_SCHEMA_VERSION => 24,
        ARM32_IR_SCHEMA_VERSION => 25,
        ARM32_CONTROL_IR_SCHEMA_VERSION => 26,
        THUMB_IT_IR_SCHEMA_VERSION => 27,
        ARM32_TRANSFERS_IR_SCHEMA_VERSION => 28,
        ARM32_WIDE_IR_SCHEMA_VERSION => 29,
        ARM32_PARALLEL_IR_SCHEMA_VERSION => 30,
        AARCH64_SCALAR_FP_IR_SCHEMA_VERSION => 31,
        AARCH64_ROUNDING_IR_SCHEMA_VERSION => 32,
        AARCH64_ARITHMETIC_IR_SCHEMA_VERSION => 33,
        AARCH64_PACKED_FP_IR_SCHEMA_VERSION => 34,
        _ => SEMANTIC_PROFILE,
    }
}
const ANALYZER_VERSION: &str = identity_version!();
pub const MAX_DECOMPILATION_PAGE_LINES: usize = 128;
const MAX_CHUNK_BYTES: usize = 256 * 1024;
/// Upper bound for a single oversized pseudocode line (stored in its own
/// one-line chunk so large generated functions do not fail the whole sweep).
const MAX_SINGLE_LINE_BYTES: usize = 4 * 1024 * 1024;
const MAX_MANIFEST_BYTES: usize = 2 * 1024 * 1024;
static PACK_MANIFESTS: semantic_pack::ManifestCache<Manifest> =
    semantic_pack::ManifestCache::new(MAX_MANIFEST_BYTES);
static LINE_CHUNKS: semantic_pack::ManifestCache<Vec<CachedLine>> =
    semantic_pack::ManifestCache::new(2 * 1024 * 1024);
const MAX_BLOB_BYTES: u64 = 256 * 1024 * 1024;
const MAX_GO_RECOVERY_DOCUMENT_BYTES: u64 = 256 * 1024;
const MAX_MACHO_CLEANUP_DOCUMENT_BYTES: u64 = 2 * 1024 * 1024;
pub const MAX_SEMANTIC_PAGE_BYTES: usize = 64 * 1024;
/// The write buffer of a document that is only digested.
const DIGEST_BUFFER_BYTES: usize = 8 * 1024;
pub const DEFAULT_SEMANTIC_PAGE_BYTES: usize = 16 * 1024;
// Part of the on-disk format, independent of the limit on caller requests.
const DOCUMENT_STORAGE_PAGE_BYTES: usize = 64 * 1024;
const LEGACY_DOCUMENT_CACHE_SIZE: usize = 16;
type DocumentPageDigests = Arc<[[u8; 32]]>;
static LEGACY_DOCUMENT_PAGES: Mutex<VecDeque<(String, u64, DocumentPageDigests)>> =
    Mutex::new(VecDeque::new());
const MAX_LINES: usize = 32_768;
/// The most bytes of callee answers one pack may store.
const MAX_CALLEE_LOG_BYTES: u64 = 4 * 1024 * 1024;
static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SemanticBlob {
    /// Empty for a derived document: the manifest's `documents_sha256`
    /// covers it.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub sha256: String,
    pub bytes: u64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    page_hashes: Vec<String>,
    /// The document is not stored. A reader derives it again from the
    /// pinned graph under the manifest's profile and checks it against
    /// `sha256` and `bytes`. Only native profiles write this field, so the
    /// manifests of legacy profiles keep their bytes and IDs.
    #[serde(default, skip_serializing_if = "is_false")]
    derived: bool,
    #[serde(skip)]
    pack_offset: u64,
}

fn is_false(value: &bool) -> bool {
    !*value
}

/// The sink of one pack payload: a pack file, or a batch container entry
/// that files each part under a column.
pub(crate) trait PackSink: Write {
    fn write_column(&mut self, column: u8, bytes: &[u8]) -> io::Result<()> {
        let _ = column;
        self.write_all(bytes)
    }

    fn write_owned_column(&mut self, column: u8, bytes: Vec<u8>) -> io::Result<()> {
        self.write_column(column, &bytes)
    }
}

impl<W: Write> PackSink for BufWriter<W> {}

impl PackSink for batch_pack::EntryEncoder {
    fn write_column(&mut self, column: u8, bytes: &[u8]) -> io::Result<()> {
        batch_pack::EntryEncoder::write_column(self, column, bytes)
    }

    fn write_owned_column(&mut self, column: u8, bytes: Vec<u8>) -> io::Result<()> {
        batch_pack::EntryEncoder::write_owned_column(self, column, bytes)
    }
}

impl<S: PackSink + ?Sized> PackSink for &mut S {
    fn write_column(&mut self, column: u8, bytes: &[u8]) -> io::Result<()> {
        (**self).write_column(column, bytes)
    }

    fn write_owned_column(&mut self, column: u8, bytes: Vec<u8>) -> io::Result<()> {
        (**self).write_owned_column(column, bytes)
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct LineChunk {
    offset: usize,
    line_count: usize,
    blob: SemanticBlob,
}

struct CachedLine {
    source: SourceLine,
    encoded_bytes: OnceLock<usize>,
}

impl CachedLine {
    fn encoded_bytes(&self) -> Result<usize> {
        if let Some(&bytes) = self.encoded_bytes.get() {
            return Ok(bytes);
        }
        let mut counter = LimitedWriter::new(io::sink(), u64::MAX);
        serde_json::to_writer(&mut counter, &self.source)?;
        Ok(*self.encoded_bytes.get_or_init(|| counter.bytes as usize))
    }
}

#[derive(Debug, Serialize, Deserialize)]
struct Manifest {
    store_version: u32,
    analyzer_version: String,
    #[serde(default)]
    semantic_profile: ProfileId,
    binary_id: String,
    address: u64,
    graph_artifact_id: String,
    schema_version: u32,
    ir_schema_version: u32,
    ssa_schema_version: u32,
    status: DecompilationStatus,
    ir_status: AnalysisStatus,
    ssa_status: SsaStatus,
    boundary_confidence: BoundaryConfidence,
    coverage: Coverage,
    line_count: usize,
    unknown_count: usize,
    omitted_unknowns: usize,
    ir: SemanticBlob,
    ssa: SemanticBlob,
    diagnostics: SemanticBlob,
    chunks: Vec<LineChunk>,
    // Blobs and fields of the native pipeline. All are optional and absent
    // from legacy manifests, whose bytes and artifact IDs do not change.
    // Present blobs follow the line chunks in the pack, in this order.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    hir: Option<SemanticBlob>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    origins: Option<SemanticBlob>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    types: Option<SemanticBlob>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    names: Option<SemanticBlob>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    summary: Option<SemanticBlob>,
    /// Content-addressed inputs outside the function, by role.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    dependencies: Option<std::collections::BTreeMap<String, String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    confidence: Option<ConfidenceSummary>,
    /// The SHA-256 of the derived documents' bytes, concatenated in slot
    /// order (IR, `ssa` slot, HIR). Their blobs record only their sizes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    documents_sha256: Option<String>,
    /// How the line chunks are encoded: absent for JSON arrays of lines,
    /// 1 for the compact encoding of `line_codec`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    line_encoding: Option<u32>,
    /// Independently authenticated from the ordinary function documents.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    go_recovery: Option<SemanticBlob>,
    /// Independently authenticated machine effects of detached Mach-O cleanup.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    macho_cleanup: Option<SemanticBlob>,
    /// The names and prototypes the pipeline run received from its callee
    /// source, in the encoding of [`CalleeLog`], stored after every other
    /// blob. Derived documents are derived with these answers, so they need
    /// nothing outside the pinned graph and this pack. `documents_sha256`
    /// covers these bytes, then the derived documents; the blob records its
    /// size only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    callees: Option<SemanticBlob>,
    /// The types known prototypes gave (`decompile::library_types`), with
    /// their sources. Absent from profiles without library types, whose
    /// manifests keep their bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    library_types: Option<crate::decompile::library_types::LibraryTypes>,
    /// True for compact_manifest v2 batch entries whose empty `b"[]"`
    /// diagnostics blob was omitted from the `.zwb` payload (reconstructed
    /// directly on read without changing the manifest JSON or artifact ID).
    #[serde(skip)]
    diagnostics_omitted_from_payload: bool,
}

const EMPTY_JSON_ARRAY_SHA256: &str =
    "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945";

/// What a manifest records about the document in its `ssa` slot.
struct SsaHeader {
    entry: u64,
    source_schema_version: u32,
    schema_version: u32,
    status: SsaStatus,
}

#[derive(Debug, Clone, Serialize)]
pub struct SavedDecompilation {
    pub binary_id: String,
    pub address: u64,
    pub artifact_id: String,
    pub graph_artifact_id: String,
    pub store_version: u32,
    pub analyzer_version: String,
    pub schema_version: u32,
    pub ir_schema_version: u32,
    pub ssa_schema_version: u32,
    pub status: DecompilationStatus,
    pub ir_status: AnalysisStatus,
    pub ssa_status: SsaStatus,
    pub boundary_confidence: BoundaryConfidence,
    pub coverage: Coverage,
    pub line_count: usize,
    pub unknown_count: usize,
    pub omitted_unknowns: usize,
    /// What the output assumes: the second status axis of the native
    /// pipeline. Absent from legacy artifacts.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub confidence: Option<ConfidenceSummary>,
    /// Whether this artifact records a separate Go panic recovery document.
    #[serde(skip_serializing_if = "is_false")]
    pub go_recovery_available: bool,
    /// Whether this artifact records a separate Mach-O cleanup document.
    #[serde(skip_serializing_if = "is_false")]
    pub macho_cleanup_available: bool,
    /// Each printed library type and its source (`library_types`); all of
    /// them are inferred.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub library_types: Option<crate::decompile::library_types::LibraryTypes>,
}

#[derive(Debug, Serialize)]
pub struct DecompilationPage {
    #[serde(flatten)]
    pub artifact: SavedDecompilation,
    pub offset: usize,
    pub lines: Vec<SourceLine>,
    pub next_offset: Option<usize>,
}

#[derive(Debug, Serialize)]
pub struct DiagnosticPage {
    pub binary_id: String,
    pub address: u64,
    pub artifact_id: String,
    pub offset: usize,
    pub unknown_count: usize,
    pub omitted_unknowns: usize,
    pub unknowns: Vec<Unknown>,
    pub next_offset: Option<usize>,
}

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SemanticDocument {
    Ir,
    Ssa,
    /// HIR after the native pipeline's passes, when the artifact has one.
    Hir,
    /// IR and SSA for the authenticated detached Go recovery epilogue.
    GoRecovery,
    /// Machine effects of detached cleanup paths from a Mach-O exception table.
    MachoCleanup,
}

impl std::str::FromStr for SemanticDocument {
    type Err = &'static str;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "ir" => Ok(Self::Ir),
            "ssa" => Ok(Self::Ssa),
            "hir" => Ok(Self::Hir),
            "go_recovery" => Ok(Self::GoRecovery),
            "macho_cleanup" => Ok(Self::MachoCleanup),
            _ => Err("document must be ir, ssa, hir, go_recovery or macho_cleanup"),
        }
    }
}

#[derive(Debug, Serialize)]
pub struct SemanticDocumentPage {
    pub binary_id: String,
    pub address: u64,
    pub artifact_id: String,
    pub document: SemanticDocument,
    /// The document's schema; for the HIR document, the semantic profile id
    /// (`ProfileId`, a decimal number in JSON like every persisted id).
    pub schema_version: u64,
    pub document_sha256: String,
    pub document_bytes: u64,
    pub offset: u64,
    pub page_bytes: usize,
    pub data_base64: String,
    pub next_offset: Option<u64>,
}

impl Manifest {
    /// The blobs the pack stores, in pack order. Derived documents are not
    /// stored.
    fn blobs(&self) -> impl Iterator<Item = &SemanticBlob> {
        [&self.ir, &self.ssa, &self.diagnostics]
            .into_iter()
            .chain(self.chunks.iter().map(|chunk| &chunk.blob))
            .chain(self.optional_blobs())
            .filter(|blob| !blob.derived)
            .chain(&self.callees)
    }

    /// The stored blobs that carry their own digest: all but the callee
    /// answers, which `documents_sha256` covers.
    fn hashed_blobs(&self) -> impl Iterator<Item = &SemanticBlob> {
        self.blobs().filter(|blob| !blob.sha256.is_empty())
    }

    /// The derived documents with their kind, in slot order: the order of
    /// the bytes `documents_sha256` covers.
    fn derived_documents(&self) -> impl Iterator<Item = (SemanticDocument, &SemanticBlob)> {
        [
            (SemanticDocument::Ir, Some(&self.ir)),
            (SemanticDocument::Ssa, Some(&self.ssa)),
            (SemanticDocument::Hir, self.hir.as_ref()),
        ]
        .into_iter()
        .filter_map(|(kind, blob)| blob.filter(|blob| blob.derived).map(|blob| (kind, blob)))
    }

    fn optional_blobs(&self) -> impl Iterator<Item = &SemanticBlob> {
        [
            &self.hir,
            &self.origins,
            &self.types,
            &self.names,
            &self.summary,
            &self.go_recovery,
            &self.macho_cleanup,
        ]
        .into_iter()
        .flatten()
    }

    fn index_pack(&mut self, payload_bytes: u64) -> Result<()> {
        let mut offset = 0u64;
        let omit_diagnostics = self.diagnostics_omitted_from_payload;
        for blob in [
            Some(&mut self.ir),
            Some(&mut self.ssa),
            (!omit_diagnostics).then_some(&mut self.diagnostics),
        ]
        .into_iter()
        .flatten()
        .chain(self.chunks.iter_mut().map(|chunk| &mut chunk.blob))
        .chain(
            [
                &mut self.hir,
                &mut self.origins,
                &mut self.types,
                &mut self.names,
                &mut self.summary,
                &mut self.go_recovery,
                &mut self.macho_cleanup,
            ]
            .into_iter()
            .flatten(),
        )
        .filter(|blob| !blob.derived)
        .chain(&mut self.callees)
        {
            blob.pack_offset = offset;
            offset = offset
                .checked_add(blob.bytes)
                .context("semantic pack range overflow")?;
        }
        ensure!(
            offset == payload_bytes,
            "semantic pack payload size does not match the manifest"
        );
        Ok(())
    }

    fn matches_profile(&self, profile: &SemanticProfile) -> bool {
        let schemas = (self.ssa_schema_version, self.schema_version);
        supports_schema(profile.ir_schema)
            && self.analyzer_version == ANALYZER_VERSION
            && self.semantic_profile == profile.id
            && self.ir_schema_version == profile.ir_schema
            // A native profile's names and prototypes of callees come from
            // the name rules the digest names.
            && (profile.is_legacy()
                || self
                    .dependencies
                    .as_ref()
                    .and_then(|dependencies| dependencies.get(CALLEE_SOURCES))
                    .map(String::as_str)
                    == Some(crate::decompile::callees::source_digest_for_profile(profile.id)))
            && (schemas == (profile.ssa_schema, profile.decompilation_schema)
                // A native profile's resource fallback is the legacy SSA
                // and renderer under the native profile's identifier.
                || (!profile.is_legacy()
                    && schemas == (SSA_SCHEMA_VERSION, if profile.has_call_site_evidence() {
                        profile::CALL_SITE_DECOMPILATION_SCHEMA_VERSION
                    } else {
                        DECOMPILATION_SCHEMA_VERSION
                    })))
    }

    fn summary(&self, artifact_id: &str) -> SavedDecompilation {
        SavedDecompilation {
            binary_id: self.binary_id.clone(),
            address: self.address,
            artifact_id: artifact_id.to_owned(),
            graph_artifact_id: self.graph_artifact_id.clone(),
            store_version: self.store_version,
            analyzer_version: self.analyzer_version.clone(),
            schema_version: self.schema_version,
            ir_schema_version: self.ir_schema_version,
            ssa_schema_version: self.ssa_schema_version,
            status: self.status,
            ir_status: self.ir_status,
            ssa_status: self.ssa_status,
            boundary_confidence: self.boundary_confidence,
            coverage: self.coverage.clone(),
            line_count: self.line_count,
            unknown_count: self.unknown_count,
            omitted_unknowns: self.omitted_unknowns,
            confidence: self.confidence.clone(),
            go_recovery_available: self.go_recovery.is_some(),
            macho_cleanup_available: self.macho_cleanup.is_some(),
            library_types: self.library_types.clone(),
        }
    }
}

pub fn save_decompilation(
    root: &Path,
    binary_id: &str,
    graph_artifact_id: &str,
    ir: &FunctionIr,
    ssa: &FunctionSsa,
    decomp: &Decompilation,
) -> Result<SavedDecompilation> {
    let published = stage_decompilation(root, binary_id, graph_artifact_id, ir, ssa, decomp)?
        .publish_pack(root)?;
    sync_directory(&published.directory)?;
    published.finish()
}

pub(crate) struct StagedDecompilation {
    temporary: TempFile,
    publication: PublishedDecompilation,
}

pub(crate) struct PublishedDecompilation {
    directory: PathBuf,
    artifact_id: String,
    manifest_digest: [u8; 32],
    manifest: Manifest,
}

impl StagedDecompilation {
    pub(crate) fn publish_pack(self, root: &Path) -> Result<PublishedDecompilation> {
        let Self {
            temporary,
            publication,
        } = self;
        let destination = pack_path(&publication.directory, &publication.artifact_id);
        match io_stats::timed(Op::Link, || fs::hard_link(&temporary.0, &destination)) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                let intact = || -> Result<()> {
                    let (mut storage, existing) = read_manifest(
                        root,
                        &publication.manifest.binary_id,
                        publication.manifest.address,
                        &publication.artifact_id,
                    )?;
                    verify_blobs(&mut storage, &existing)
                };
                match intact() {
                    Ok(()) => {}
                    Err(error) if is_transient(&error) => return Err(error),
                    // The pack at this ID is damaged. The staged pack has the
                    // same ID and was written from the result: it replaces it.
                    Err(damage) => {
                        let replacement = temporary_path(&publication.directory)?;
                        fs::hard_link(&temporary.0, &replacement)?;
                        let replacement = TempFile(replacement);
                        batch_pack::replace_busy(
                            || fs::rename(&replacement.0, &destination),
                            || intact().is_ok(),
                            batch_pack::REPLACE_BUSY_ATTEMPTS,
                            batch_pack::REPLACE_BUSY_PAUSE,
                        )
                        .map_err(anyhow::Error::from)
                        .with_context(|| {
                            format!(
                                "replacing the damaged pack {} ({damage:#})",
                                destination.display()
                            )
                        })?;
                        record_repair(
                            &destination,
                            Some(&publication.artifact_id),
                            format!("replaced a damaged pack: {damage:#}"),
                        );
                    }
                }
            }
            Err(error) => {
                return Err(error).with_context(|| format!("publishing {}", destination.display()));
            }
        }
        #[cfg(windows)]
        {
            let file = File::open(&destination)?;
            crate::windows_path_trust::windows_profile::verify_private_file(&file)?;
        }
        Ok(publication)
    }
}

impl PublishedDecompilation {
    /// Complete publication after syncing the function directory.
    pub(crate) fn finish(self) -> Result<SavedDecompilation> {
        let profile = manifest_profile(&self.manifest);
        if self.manifest.matches_profile(profile) {
            // The lookup hint can be rebuilt if its name is lost in a system crash.
            let path = cache_path(&self.directory, &self.manifest.graph_artifact_id, profile);
            publish_cache_entry(&self.directory, &path, &self.manifest_digest)?;
        }
        Ok(self.manifest.summary(&self.artifact_id))
    }
}

/// The native profile whose rules wrote a manifest's output: the profile it
/// claims, or for a bit-52 artifact the recorded-answers
/// twin that keeps that build's rules (`callees::rendering_profile`).
fn stored_profile(manifest: &Manifest) -> Option<&'static SemanticProfile> {
    let callee_sources = manifest
        .dependencies
        .as_ref()
        .and_then(|dependencies| dependencies.get(CALLEE_SOURCES))
        .map(String::as_str);
    profile::profile(manifest.semantic_profile)
        .map(|profile| crate::decompile::callees::rendering_profile(profile, callee_sources))
}

/// The profile a manifest claims. A legacy manifest is matched through its
/// IR schema, exactly as before the profile table existed.
fn manifest_profile(manifest: &Manifest) -> &'static SemanticProfile {
    match profile::profile(manifest.semantic_profile) {
        Some(profile) if !profile.is_legacy() => profile,
        _ => profile::legacy_for_ir(manifest.ir_schema_version),
    }
}

/// Save the semantic artifacts of one pipeline run.
pub fn save_output(
    root: &Path,
    binary_id: &str,
    graph_artifact_id: &str,
    output: &Output,
) -> Result<SavedDecompilation> {
    if let (true, SsaDocument::Legacy(ssa)) = (output.profile.is_legacy(), &output.ssa) {
        ensure!(
            output.go_recovery.is_none(),
            "Go recovery document does not match the semantic profile"
        );
        ensure!(
            output.macho_cleanup.is_none(),
            "Mach-O cleanup document does not match the semantic profile"
        );
        return save_decompilation(
            root,
            binary_id,
            graph_artifact_id,
            &output.ir,
            ssa,
            &output.decompilation,
        );
    }
    let published = stage_output(root, binary_id, graph_artifact_id, output)?.publish_pack(root)?;
    sync_directory(&published.directory)?;
    published.finish()
}

/// Save the semantic artifacts of one pipeline run of a sweep: a native
/// profile records the IR, SSA-slot, and HIR documents by digest only and
/// stores its lines in the compact encoding (see [`derives_documents`]).
pub(crate) fn save_output_for_sweep(
    root: &Path,
    binary_id: &str,
    graph_artifact_id: &str,
    output: &Output,
    callees: Option<&CalleeLog>,
) -> Result<SavedDecompilation> {
    if output.profile.is_legacy() {
        return save_output(root, binary_id, graph_artifact_id, output);
    }
    let published = stage_output_for_sweep(root, binary_id, graph_artifact_id, output, callees)?
        .publish_pack(root)?;
    sync_directory(&published.directory)?;
    published.finish()
}

/// Stage the semantic artifacts of one pipeline run without publishing them.
pub(crate) fn stage_output(
    root: &Path,
    binary_id: &str,
    graph_artifact_id: &str,
    output: &Output,
) -> Result<StagedDecompilation> {
    stage_output_as(root, binary_id, graph_artifact_id, output, false, None)
}

/// [`stage_output`] for a sweep, as [`save_output_for_sweep`] stores it.
/// `callees` holds the answers the pipeline run received from its callee
/// source; a native profile stores them so that its documents are derived
/// from the pinned graph alone.
pub(crate) fn stage_output_for_sweep(
    root: &Path,
    binary_id: &str,
    graph_artifact_id: &str,
    output: &Output,
    callees: Option<&CalleeLog>,
) -> Result<StagedDecompilation> {
    stage_output_as(root, binary_id, graph_artifact_id, output, true, callees)
}

fn stage_output_as(
    root: &Path,
    binary_id: &str,
    graph_artifact_id: &str,
    output: &Output,
    sweep: bool,
    callees: Option<&CalleeLog>,
) -> Result<StagedDecompilation> {
    if let (true, SsaDocument::Legacy(ssa)) = (output.profile.is_legacy(), &output.ssa) {
        ensure!(
            output.macho_cleanup.is_none(),
            "Mach-O cleanup document does not match the semantic profile"
        );
        return stage_decompilation(
            root,
            binary_id,
            graph_artifact_id,
            &output.ir,
            ssa,
            &output.decompilation,
        );
    }
    with_output_parts(output, sweep, callees, |parts| match parts {
        OutputParts::Legacy(parts) => stage_parts(root, binary_id, graph_artifact_id, parts),
        OutputParts::Provenance(parts) => stage_parts(root, binary_id, graph_artifact_id, parts),
        OutputParts::Pruned(parts) => stage_parts(root, binary_id, graph_artifact_id, parts),
    })
}

/// The documents a pipeline run stores, by the kind of its `ssa` slot.
enum OutputParts<'p, 'a> {
    Legacy(&'p SemanticParts<'a, FunctionSsa>),
    /// A profile that runs the emitter stores the provenance document in
    /// place of the SSA values, which the pinned graph reproduces.
    Provenance(&'p SemanticParts<'a, Option<Box<crate::decompile::provenance::Provenance>>>),
    Pruned(&'p SemanticParts<'a, crate::decompile::pipeline::PrunedSsa>),
}

/// `sweep` selects the storage of sweep output: a native profile then
/// derives its documents (see [`derives_documents`]).
fn with_output_parts<T>(
    output: &Output,
    sweep: bool,
    callees: Option<&CalleeLog>,
    f: impl FnOnce(OutputParts<'_, '_>) -> T,
) -> T {
    let header = SsaHeader {
        entry: output.ssa.entry(),
        source_schema_version: output.ssa.source_schema_version(),
        schema_version: output.ssa.schema_version(),
        status: output.ssa.status(),
    };
    let (ir, decomp, hir) = (&output.ir, &output.decompilation, output.hir.as_ref());
    let semantic_profile = output.profile.id;
    let go_recovery = output.go_recovery.as_deref();
    let macho_cleanup = output.macho_cleanup.as_deref();
    let derive = sweep && derives_documents(semantic_profile);
    match &output.ssa {
        SsaDocument::Legacy(ssa) => f(OutputParts::Legacy(&SemanticParts {
            semantic_profile: if output.profile.is_legacy() {
                semantic_profile_for_ir(ir.schema_version)
            } else {
                semantic_profile
            },
            ir,
            ssa_document: ssa,
            ssa: header,
            decomp,
            hir: if output.profile.is_legacy() {
                None
            } else {
                hir
            },
            go_recovery,
            macho_cleanup,
            derive: derive && !output.profile.is_legacy(),
            callees,
        })),
        SsaDocument::Pruned(_) if output.provenance.is_some() => {
            f(OutputParts::Provenance(&SemanticParts {
                semantic_profile,
                ir,
                ssa_document: &output.provenance,
                ssa: header,
                decomp,
                hir,
                go_recovery,
                macho_cleanup,
                derive,
                callees,
            }))
        }
        SsaDocument::Pruned(ssa) => f(OutputParts::Pruned(&SemanticParts {
            semantic_profile,
            ir,
            ssa_document: ssa.as_ref(),
            ssa: header,
            decomp,
            hir,
            go_recovery,
            macho_cleanup,
            derive,
            callees,
        })),
    }
}

pub(crate) fn stage_decompilation(
    root: &Path,
    binary_id: &str,
    graph_artifact_id: &str,
    ir: &FunctionIr,
    ssa: &FunctionSsa,
    decomp: &Decompilation,
) -> Result<StagedDecompilation> {
    let header = SsaHeader {
        entry: ssa.entry,
        source_schema_version: ssa.source_schema_version,
        schema_version: ssa.schema_version,
        status: ssa.status,
    };
    let parts = SemanticParts {
        semantic_profile: semantic_profile_for_ir(ir.schema_version),
        ir,
        ssa_document: ssa,
        ssa: header,
        decomp,
        hir: None,
        go_recovery: None,
        macho_cleanup: None,
        derive: false,
        callees: None,
    };
    stage_parts(root, binary_id, graph_artifact_id, &parts)
}

/// The documents of one semantic pack. `ssa_document` fills the manifest's
/// `ssa` slot. Stored HIR and detached semantic documents follow the line chunks.
pub(crate) struct SemanticParts<'a, S: Serialize + ?Sized> {
    semantic_profile: ProfileId,
    ir: &'a FunctionIr,
    ssa_document: &'a S,
    ssa: SsaHeader,
    decomp: &'a Decompilation,
    hir: Option<&'a hir::Function>,
    go_recovery: Option<&'a go_recovery::GoRecoveryDocument>,
    macho_cleanup: Option<&'a macho_cleanup::MachoCleanupDocument>,
    /// Record the IR, SSA-slot, and HIR documents by digest and size only and
    /// store the lines in the compact encoding. Set for the native profiles
    /// of sweep output; artifacts saved one at a time store everything.
    derive: bool,
    /// The callee answers of the run, stored with derived documents.
    callees: Option<&'a CalleeLog>,
}

/// Write one semantic pack file.
fn stage_parts<S: Serialize + ?Sized>(
    root: &Path,
    binary_id: &str,
    graph_artifact_id: &str,
    parts: &SemanticParts<'_, S>,
) -> Result<StagedDecompilation> {
    validate_semantic_inputs(graph_artifact_id, parts)?;
    let directory = function_dir(root, binary_id, parts.decomp.entry)?;
    // Not through a link planted in place of `functions` or of this
    // function's directory in a received store.
    io_stats::timed(Op::Mkdir, || {
        crate::store::ensure_store_directory(root, &directory)
    })?;
    let (temporary, file) = temporary_file(&directory)?;
    let mut pack = BufWriter::with_capacity(MAX_SEMANTIC_PAGE_BYTES, file);
    let encoded =
        encode_decompilation(&mut pack, binary_id, graph_artifact_id, parts, true, false)?;
    // This process rendered the artifact, so its ID authenticates the pack.
    crate::store::trust::attest(&encoded.artifact_id);
    semantic_pack::append_manifest(&mut pack, encoded.payload_bytes, &encoded.manifest_bytes)?;
    let file = pack.into_inner().map_err(|error| error.into_error())?;
    io_stats::timed(Op::FileSync, || file.sync_all())?;
    drop(file);
    Ok(StagedDecompilation {
        temporary,
        publication: PublishedDecompilation {
            directory,
            artifact_id: encoded.artifact_id,
            manifest_digest: encoded.manifest_digest,
            manifest: encoded.manifest,
        },
    })
}

/// Encode the semantic artifacts of one pipeline run of a sweep for a batch
/// container. The bytes, and so the artifact ID, are those
/// [`stage_output_for_sweep`] writes.
#[cfg(test)]
pub(crate) fn stage_output_batch(
    root: &Path,
    binary_id: &str,
    graph_artifact_id: &str,
    output: &Output,
    callees: Option<&CalleeLog>,
) -> Result<(SavedDecompilation, Option<batch_pack::Staged>)> {
    stage_output_in_batch(root, binary_id, graph_artifact_id, output, callees, true)
}

pub(crate) fn stage_output_in_batch(
    root: &Path,
    binary_id: &str,
    graph_artifact_id: &str,
    output: &Output,
    callees: Option<&CalleeLog>,
    check_published: bool,
) -> Result<(SavedDecompilation, Option<batch_pack::Staged>)> {
    with_output_parts(output, true, callees, |parts| match parts {
        OutputParts::Legacy(parts) => {
            stage_parts_batch(root, binary_id, graph_artifact_id, parts, check_published)
        }
        OutputParts::Provenance(parts) => {
            stage_parts_batch(root, binary_id, graph_artifact_id, parts, check_published)
        }
        OutputParts::Pruned(parts) => {
            stage_parts_batch(root, binary_id, graph_artifact_id, parts, check_published)
        }
    })
}

fn stage_parts_batch<S: Serialize + ?Sized>(
    root: &Path,
    binary_id: &str,
    graph_artifact_id: &str,
    parts: &SemanticParts<'_, S>,
    check_published: bool,
) -> Result<(SavedDecompilation, Option<batch_pack::Staged>)> {
    validate_semantic_inputs(graph_artifact_id, parts)?;
    let entry = parts.decomp.entry;
    let directory = check_published
        .then(|| function_dir(root, binary_id, entry))
        .transpose()?;
    let pre_encoded_lt = match &parts.decomp.library_types {
        Some(lt) => {
            let mut buf = Vec::new();
            crate::decompile::library_types::binary_codec::encode_library_types(lt, &mut buf);
            (buf.len() <= MAX_MANIFEST_BYTES).then_some(buf)
        }
        None => None,
    };
    let can_compact = compact_manifest::can_encode_parts(parts, pre_encoded_lt.as_deref());
    let omit_empty_diagnostics = can_compact && parts.decomp.unknowns.is_empty();
    let mut encoder = batch_pack::EntryEncoder::new();
    let encoded = encode_decompilation(
        &mut encoder,
        binary_id,
        graph_artifact_id,
        parts,
        false,
        omit_empty_diagnostics,
    )?;
    crate::store::trust::attest(&encoded.artifact_id);
    let summary = encoded.manifest.summary(&encoded.artifact_id);
    // An artifact file with this ID is read before any container. Publish
    // nothing that a damaged file would shadow.
    if let Some(directory) = directory
        && let Some((mut storage, existing)) =
            read_function_dir_manifest(root, &directory, binary_id, entry, &encoded.artifact_id)?
    {
        verify_blobs(&mut storage, &existing)?;
        return Ok((summary, None));
    }
    let staged = if let Some(recipe) =
        compact_manifest::encode_with_library_types(&encoded.manifest, pre_encoded_lt.as_deref())
    {
        encoder.finish_derived(
            entry,
            batch_pack::Kind::Semantic,
            encoded.manifest_digest,
            &recipe,
        )
    } else {
        ensure!(
            !omit_empty_diagnostics,
            "compact manifest failed after omitting empty diagnostics"
        );
        let mut manifest_bytes = Vec::new();
        serde_json::to_writer(
            LimitedWriter::new(&mut manifest_bytes, MAX_MANIFEST_BYTES as u64),
            &encoded.manifest,
        )?;
        encoder.finish(entry, batch_pack::Kind::Semantic, manifest_bytes)?
    };
    Ok((summary, Some(staged)))
}

fn validate_semantic_inputs<S: Serialize + ?Sized>(
    graph_artifact_id: &str,
    parts: &SemanticParts<'_, S>,
) -> Result<()> {
    let SemanticParts {
        ir, ssa, decomp, ..
    } = parts;
    validate_digest(graph_artifact_id)?;
    ensure!(
        ir.entry == ssa.entry
            && ir.entry == decomp.entry
            && decomp.ir_schema_version == ir.schema_version
            && ssa.source_schema_version == ir.schema_version
            && decomp.ssa_schema_version == ssa.schema_version,
        "semantic artifact inputs describe different functions or schema versions"
    );
    if let Some(document) = parts.go_recovery {
        ensure!(
            profile::has_go_recovery_profile(parts.semantic_profile)
                && document.owner_entry == ir.entry
                && document.schema_version == go_recovery::SCHEMA_VERSION
                && document.status == AnalysisStatus::Partial,
            "Go recovery document does not match the function or semantic profile"
        );
    }
    if let Some(document) = parts.macho_cleanup {
        ensure!(
            profile::macho_cleanup_schema(parts.semantic_profile) == Some(document.schema_version)
                && document.owner_entry == ir.entry
                && document.status == AnalysisStatus::Partial,
            "Mach-O cleanup document does not match the function or semantic profile"
        );
    }
    ensure!(
        decomp.lines.len() <= MAX_LINES,
        "pseudocode exceeds the storage limit of {MAX_LINES} lines"
    );
    Ok(())
}

struct EncodedDecompilation {
    manifest: Manifest,
    manifest_bytes: Vec<u8>,
    manifest_digest: [u8; 32],
    artifact_id: String,
    payload_bytes: u64,
}

/// True when sweep output of a profile stores what an agent reads and
/// derives the rest: the IR, SSA-slot, and HIR documents are recorded by
/// digest only and the line chunks use the compact encoding. Every native
/// profile does; no legacy profile does, so legacy artifacts keep their
/// bytes and IDs.
fn derives_documents(semantic_profile: ProfileId) -> bool {
    profile::profile(semantic_profile).is_some_and(|profile| !profile.is_legacy())
}

/// True when a derived sweep entry uses Semantic Store v2: no discarded JSON
/// hashing of IR/SSA/HIR, `callees` hashed directly (omitted when empty), and
/// `line_codec` v5 (`LINE_ENCODING_DERIVED_TOKENS`) with on-demand tokens.
fn uses_compact_store_v2(
    semantic_profile: ProfileId,
    derive: bool,
    has_go_recovery: bool,
    has_macho_cleanup: bool,
) -> bool {
    derive
        && !has_go_recovery
        && !has_macho_cleanup
        && profile::profile(semantic_profile)
            .is_some_and(|profile| !profile.is_legacy() && profile.has_extended_abi_arity())
}

/// Write the semantic blobs to `pack` and build the manifest that indexes them.
fn encode_decompilation<S: Serialize + ?Sized>(
    mut pack: &mut impl PackSink,
    binary_id: &str,
    graph_artifact_id: &str,
    parts: &SemanticParts<'_, S>,
    keep_manifest_bytes: bool,
    omit_empty_diagnostics: bool,
) -> Result<EncodedDecompilation> {
    let SemanticParts {
        semantic_profile,
        ir,
        ssa_document,
        ssa,
        decomp,
        hir,
        go_recovery,
        macho_cleanup,
        derive,
        callees,
    } = parts;
    let semantic_profile = *semantic_profile;
    let derive = *derive;
    let v2 = uses_compact_store_v2(
        semantic_profile,
        derive,
        go_recovery.is_some(),
        macho_cleanup.is_some(),
    );
    // In v1, one digest covers the callee answers and the derived JSON documents
    // in slot order. In v2, derived documents skip discarded JSON serialization
    // completely and integrity binds through `callees.sha256` and chunk digests.
    let mut documents = (derive && !v2).then(DerivedDocuments::new);
    let callee_bytes = match (callees, v2, &mut documents) {
        (Some(callees), true, _) => {
            if callees.is_empty_for_v2() {
                None
            } else {
                Some(callees.encode_v2(decomp.entry)?)
            }
        }
        (Some(callees), false, Some(documents)) => {
            let bytes = callees.encode(decomp.entry)?;
            documents.add_callees(&bytes);
            Some(bytes)
        }
        _ => None,
    };
    let (ir_blob, ssa_blob) = if v2 {
        (
            SemanticBlob {
                sha256: String::new(),
                bytes: 0,
                page_hashes: Vec::new(),
                derived: true,
                pack_offset: 0,
            },
            SemanticBlob {
                sha256: String::new(),
                bytes: 0,
                page_hashes: Vec::new(),
                derived: true,
                pack_offset: 0,
            },
        )
    } else if let Some(documents) = &mut documents {
        (documents.write(ir)?, documents.write(ssa_document)?)
    } else {
        (
            write_json_blob(&mut pack, ir)?,
            write_json_blob(&mut pack, ssa_document)?,
        )
    };
    let diagnostics_omitted_from_payload = omit_empty_diagnostics && decomp.unknowns.is_empty();
    let diagnostics = if decomp.unknowns.is_empty() {
        if !diagnostics_omitted_from_payload {
            pack.write_all(b"[]")?;
        }
        SemanticBlob {
            sha256: EMPTY_JSON_ARRAY_SHA256.to_owned(),
            bytes: 2,
            page_hashes: Vec::new(),
            derived: false,
            pack_offset: 0,
        }
    } else {
        encode_json_blob(&mut pack, &decomp.unknowns, MAX_CHUNK_BYTES as u64, false)?
    };
    let mut chunks = Vec::new();
    if derive && compact_chunks_are_line_limited(&decomp.lines) {
        for (index, lines) in decomp
            .lines
            .chunks(MAX_DECOMPILATION_PAGE_LINES)
            .enumerate()
        {
            save_compact_chunk(
                &mut pack,
                lines,
                &mut chunks,
                index * MAX_DECOMPILATION_PAGE_LINES,
                v2,
            )?;
        }
    } else {
        // The JSON chunk of the legacy encoding; the compact encoding stores
        // the lines themselves and only measures their JSON.
        let mut encoded = Vec::new();
        let mut encoded_len = 0;
        let mut line_bytes = Vec::new();
        let mut offset = 0;
        let mut line_count = 0;
        // Chunks are cut by the size of their JSON lines in either encoding, so
        // a page served from any chunk fits the page byte limit.
        let mut save = |pack: &mut _, encoded: &mut Vec<u8>, offset, line_count| {
            if derive {
                save_compact_chunk(
                    pack,
                    &decomp.lines[offset..offset + line_count],
                    &mut chunks,
                    offset,
                    v2,
                )
            } else {
                save_chunk(pack, encoded, &mut chunks, offset, line_count)
            }
        };
        for line in &decomp.lines {
            let line_len = if derive {
                let mut counter =
                    LimitedWriter::new(io::sink(), (MAX_SINGLE_LINE_BYTES - 2) as u64);
                serde_json::to_writer(&mut counter, line)
                    .context("encoding pseudocode line within storage limit")?;
                counter.bytes as usize
            } else {
                line_bytes.clear();
                serde_json::to_writer(
                    LimitedWriter::new(&mut line_bytes, (MAX_SINGLE_LINE_BYTES - 2) as u64),
                    line,
                )
                .context("encoding pseudocode line within storage limit")?;
                line_bytes.len()
            };
            if line_count > 0
                && (encoded_len + line_len + 2 > MAX_CHUNK_BYTES
                    || line_count == MAX_DECOMPILATION_PAGE_LINES)
            {
                save(&mut pack, &mut encoded, offset, line_count)?;
                offset += line_count;
                line_count = 0;
                encoded_len = 0;
            }
            encoded_len += 1 + line_len;
            if !derive {
                encoded.push(if line_count == 0 { b'[' } else { b',' });
                encoded.extend_from_slice(&line_bytes);
            }
            line_count += 1;
        }
        if line_count > 0 {
            save(&mut pack, &mut encoded, offset, line_count)?;
        }
    }
    let hir_blob = match (hir, v2, &mut documents) {
        (Some(_), true, _) => Some(SemanticBlob {
            sha256: String::new(),
            bytes: 0,
            page_hashes: Vec::new(),
            derived: true,
            pack_offset: 0,
        }),
        (Some(hir), false, Some(documents)) => Some(documents.write(hir)?),
        (Some(hir), false, None) => Some(write_json_blob(&mut pack, hir)?),
        (None, _, _) => None,
    };
    let go_recovery_blob = go_recovery
        .map(|document| encode_json_blob(&mut pack, document, MAX_GO_RECOVERY_DOCUMENT_BYTES, true))
        .transpose()
        .context("storing the bounded Go recovery document")?;
    let macho_cleanup_blob = macho_cleanup
        .map(|document| {
            encode_json_blob(&mut pack, document, MAX_MACHO_CLEANUP_DOCUMENT_BYTES, true)
        })
        .transpose()
        .context("storing the bounded Mach-O cleanup document")?;
    let callees_blob = match callee_bytes {
        Some(bytes) => {
            let length = bytes.len() as u64;
            let sha256 = if v2 {
                sha256_hex(&bytes)
            } else {
                String::new()
            };
            pack.write_owned_column(batch_pack::COLUMN_EXTRA, bytes)?;
            Some(SemanticBlob {
                sha256,
                bytes: length,
                page_hashes: Vec::new(),
                derived: false,
                pack_offset: 0,
            })
        }
        None => None,
    };
    let documents_sha256 = documents.map(DerivedDocuments::finish);
    let manifest = Manifest {
        store_version: if v2 { STORE_VERSION_V2 } else { STORE_VERSION },
        analyzer_version: ANALYZER_VERSION.to_owned(),
        semantic_profile,
        binary_id: binary_id.to_owned(),
        address: decomp.entry,
        graph_artifact_id: graph_artifact_id.to_owned(),
        schema_version: decomp.schema_version,
        ir_schema_version: ir.schema_version,
        ssa_schema_version: ssa.schema_version,
        status: decomp.status,
        ir_status: ir.status,
        ssa_status: ssa.status,
        boundary_confidence: decomp.boundary_confidence,
        coverage: decomp.coverage.clone(),
        line_count: decomp.lines.len(),
        unknown_count: decomp.unknowns.len(),
        omitted_unknowns: decomp.omitted_unknowns,
        ir: ir_blob,
        ssa: ssa_blob,
        diagnostics,
        chunks,
        hir: hir_blob,
        origins: None,
        types: None,
        names: None,
        summary: None,
        dependencies: native_dependencies(semantic_profile),
        confidence: decomp.confidence.clone(),
        documents_sha256,
        line_encoding: if v2 {
            Some(line_codec::LINE_ENCODING_DERIVED_TOKENS)
        } else {
            derive.then_some(line_codec::LINE_ENCODING)
        },
        go_recovery: go_recovery_blob,
        macho_cleanup: macho_cleanup_blob,
        callees: callees_blob,
        library_types: decomp.library_types.clone(),
        diagnostics_omitted_from_payload,
    };
    let (manifest_bytes, manifest_digest) = if keep_manifest_bytes {
        let mut manifest_bytes = Vec::new();
        serde_json::to_writer(
            LimitedWriter::new(&mut manifest_bytes, MAX_MANIFEST_BYTES as u64),
            &manifest,
        )?;
        let manifest_digest = sha256_bytes(&manifest_bytes);
        (manifest_bytes, manifest_digest)
    } else {
        (Vec::new(), hash_manifest(&manifest)?)
    };
    let artifact_id = encode_sha256_hex(&manifest_digest);
    let payload_bytes = manifest.blobs().map(|blob| blob.bytes).sum();
    Ok(EncodedDecompilation {
        manifest,
        manifest_bytes,
        manifest_digest,
        artifact_id,
        payload_bytes,
    })
}

/// Open the semantic result the legacy profile of the current IR schema
/// indexed for a pinned graph. A damaged cache entry is reported as an
/// error. New artifacts are generated under `profile::current()`: look
/// those up with `cached_decompilation_for_profile`.
pub fn cached_decompilation(
    root: &Path,
    binary_id: &str,
    address: u64,
    graph_artifact_id: &str,
) -> Result<Option<SavedDecompilation>> {
    cached_decompilation_for_schema(
        root,
        binary_id,
        address,
        graph_artifact_id,
        IR_SCHEMA_VERSION,
    )
}

pub(crate) fn cached_decompilation_for_schema(
    root: &Path,
    binary_id: &str,
    address: u64,
    graph_artifact_id: &str,
    ir_version: u32,
) -> Result<Option<SavedDecompilation>> {
    cached_decompilation_for_profile(
        root,
        binary_id,
        address,
        graph_artifact_id,
        profile::legacy_for_ir(ir_version),
    )
}

/// Open the semantic result a profile indexed for a pinned graph.
pub fn cached_decompilation_for_profile(
    root: &Path,
    binary_id: &str,
    address: u64,
    graph_artifact_id: &str,
    profile: &SemanticProfile,
) -> Result<Option<SavedDecompilation>> {
    validate_digest(graph_artifact_id)?;
    let directory = function_dir(root, binary_id, address)?;
    let index_path = cache_path(&directory, graph_artifact_id, profile);
    let batch = || cached_batch_decompilation(root, binary_id, address, graph_artifact_id, profile);
    let artifact_id = match read_cache_entry(root, &index_path) {
        Ok(Some(artifact_id)) => artifact_id,
        Ok(None) => return batch(),
        Err(error) if error.is::<crate::store::trust::UnsafeLocalCache>() => return batch(),
        Err(error) => {
            repair_cache_hint(&index_path, None, error)?;
            return batch();
        }
    };
    // Under the recompute policy a hint of a store this installation did
    // not produce is no result: the caller renders from the input again.
    if !crate::store::trust::admits(root, &artifact_id) {
        return Ok(None);
    }
    let verified = (|| {
        let (mut storage, manifest) = read_manifest(root, binary_id, address, &artifact_id)?;
        ensure!(
            manifest.graph_artifact_id == graph_artifact_id && manifest.matches_profile(profile),
            "cached decompilation does not match the requested graph or semantic profile"
        );
        verify_blobs(&mut storage, &manifest)?;
        Ok(manifest.summary(&artifact_id))
    })();
    match verified {
        Ok(summary) => Ok(Some(summary)),
        Err(error) if error.is::<crate::store::trust::UnsafeLocalCache>() => batch(),
        Err(error) => {
            repair_cache_hint(&index_path, Some(&artifact_id), error)?;
            batch()
        }
    }
}

/// A lookup hint whose pack could not be served: what was dropped and why.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CacheRepair {
    /// The hint that was removed, or the pack that was replaced.
    pub path: PathBuf,
    /// The artifact it named, when it could be read.
    pub artifact_id: Option<String>,
    pub reason: String,
}

const MAX_RECORDED_REPAIRS: usize = 64;
static CACHE_REPAIRS: Mutex<Vec<CacheRepair>> = Mutex::new(Vec::new());

/// The cache entries this process repaired since the last call, the last
/// 64 at most. A caller that reports a result also reports these.
pub fn take_cache_repairs() -> Vec<CacheRepair> {
    CACHE_REPAIRS
        .lock()
        .map(|mut repairs| std::mem::take(&mut *repairs))
        .unwrap_or_default()
}

/// An error that says nothing about the stored bytes: the file could not
/// be opened or read just now (a sharing violation, an interrupted read).
/// A missing file, invalid data and every check of the content are not.
fn is_transient(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| {
        cause.downcast_ref::<io::Error>().is_some_and(|error| {
            !matches!(
                error.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::InvalidData | io::ErrorKind::UnexpectedEof
            )
        })
    })
}

/// A hint that names a missing, damaged or unrelated artifact is a cache
/// miss, not a lasting failure: drop every form of the hint so that the
/// caller renders again and publishes a fresh one. Publishing over a
/// damaged pack replaces it ([`StagedDecompilation::publish_pack`]). A
/// transient error is returned unchanged and nothing is removed.
fn repair_cache_hint(
    index_path: &Path,
    artifact_id: Option<&str>,
    error: anyhow::Error,
) -> Result<()> {
    if is_transient(&error) {
        return Err(error);
    }
    #[cfg(windows)]
    let names = [
        index_path.to_owned(),
        index_path.with_extension("link"),
        index_path.with_extension("packref"),
    ];
    #[cfg(not(windows))]
    let names = [index_path.to_owned(), index_path.with_extension("link")];
    for name in names {
        match fs::remove_file(&name) {
            Ok(()) => {}
            Err(removal) if removal.kind() == io::ErrorKind::NotFound => {}
            Err(removal) => {
                return Err(error.context(format!(
                    "the damaged cache entry {} could not be removed: {removal}",
                    name.display()
                )));
            }
        }
    }
    record_repair(
        index_path,
        artifact_id,
        format!("dropped a lookup hint: {error:#}"),
    );
    Ok(())
}

/// Keep the latest repairs: a log nobody takes holds the last 64.
fn record_repair(path: &Path, artifact_id: Option<&str>, reason: String) {
    if let Ok(mut repairs) = CACHE_REPAIRS.lock() {
        if repairs.len() >= MAX_RECORDED_REPAIRS {
            repairs.remove(0);
        }
        repairs.push(CacheRepair {
            path: path.to_owned(),
            artifact_id: artifact_id.map(str::to_owned),
            reason,
        });
    }
}

/// Find a verified semantic pack for this graph and profile among the batch
/// containers. Sweep output carries no per-function lookup hint.
fn cached_batch_decompilation(
    root: &Path,
    binary_id: &str,
    address: u64,
    graph_artifact_id: &str,
    profile: &SemanticProfile,
) -> Result<Option<SavedDecompilation>> {
    let directory = batch_pack::directory(root, binary_id)?;
    for located in batch_pack::find(&directory, address, batch_pack::Kind::Semantic, None)? {
        // An unreadable or unrelated entry is skipped: the caller can render again.
        let Ok((mut storage, manifest, artifact_id)) =
            open_batch_manifest(&located, binary_id, address, false)
        else {
            continue;
        };
        if manifest.graph_artifact_id == graph_artifact_id
            && manifest.matches_profile(profile)
            && crate::store::trust::admits(root, &artifact_id)
            && verify_blobs(&mut storage, &manifest).is_ok()
        {
            return Ok(Some(manifest.summary(&artifact_id)));
        }
    }
    Ok(None)
}

fn open_batch_manifest(
    located: &batch_pack::Located,
    binary_id: &str,
    address: u64,
    paged: bool,
) -> Result<(BlobStorage, Arc<Manifest>, String)> {
    let payload_bytes = located.payload_bytes();
    if located.is_derived() {
        let (artifact_id, recipe, payload) =
            located.open_derived(MAX_MANIFEST_BYTES as u64, paged)?;
        let manifest =
            PACK_MANIFESTS.get_or_decode(&artifact_id, payload_bytes, recipe, |recipe| {
                let mut manifest =
                    compact_manifest::decode(recipe, binary_id, address, &artifact_id)?;
                manifest.index_pack(payload_bytes)?;
                Ok(manifest)
            })?;
        validate_manifest_identity(&manifest, binary_id, address)?;
        return Ok((BlobStorage::Batch(Box::new(payload)), manifest, artifact_id));
    }
    let (bytes, payload) = located.open(MAX_MANIFEST_BYTES as u64, paged)?;
    let artifact_id = sha256_hex(&bytes);
    let manifest = PACK_MANIFESTS.get_or_decode(&artifact_id, payload_bytes, bytes, |bytes| {
        let mut manifest = decode_manifest(bytes, &artifact_id, binary_id, address)?;
        manifest.index_pack(payload_bytes)?;
        Ok(manifest)
    })?;
    validate_manifest_identity(&manifest, binary_id, address)?;
    Ok((BlobStorage::Batch(Box::new(payload)), manifest, artifact_id))
}

fn cache_path(directory: &Path, graph_artifact_id: &str, profile: &SemanticProfile) -> PathBuf {
    let (id, ir_version) = (profile.id, profile.ir_schema);
    let (ssa_version, schema_version) = (profile.ssa_schema, profile.decompilation_schema);
    // A native profile's output also depends on the callee name rules: the
    // name carries the first 16 hex digits of their digest.
    let callees = if profile.is_legacy() {
        String::new()
    } else {
        let digest = crate::decompile::callees::source_digest_for_profile(profile.id);
        let hex = digest.strip_prefix("sha256:").unwrap_or(digest);
        format!("-{}", &hex[..hex.len().min(16)])
    };
    directory.join(format!(
        "semantic-cache-{STORE_VERSION}-{ANALYZER_VERSION}-{id}-{ir_version}-{ssa_version}-{schema_version}-{graph_artifact_id}{callees}.ref"
    ))
}

/// The dependency role of the callee name rules' digest.
const CALLEE_SOURCES: &str = "callee_sources";

/// Content-addressed inputs outside the function that a profile's output
/// depends on: for a native profile, the callee name rules.
fn native_dependencies(
    semantic_profile: ProfileId,
) -> Option<std::collections::BTreeMap<String, String>> {
    profile::profile(semantic_profile)
        .filter(|profile| !profile.is_legacy())
        .map(|profile| {
            std::collections::BTreeMap::from([(
                CALLEE_SOURCES.to_owned(),
                crate::decompile::callees::source_digest_for_profile(profile.id).to_owned(),
            )])
        })
}

fn read_cache_entry(root: &Path, path: &Path) -> Result<Option<String>> {
    match File::open(path) {
        Ok(pointer) => {
            crate::store::trust::admit_local_cached_file(root, path, &pointer)?;
            let mut artifact_id = String::with_capacity(64);
            pointer.take(65).read_to_string(&mut artifact_id)?;
            return Ok(Some(artifact_id));
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(error).with_context(|| format!("opening {}", path.display())),
    }
    let link = path.with_extension("link");
    match fs::read_link(&link) {
        Ok(target) => {
            #[cfg(windows)]
            if crate::store::trust::origin(root) == crate::store::trust::Origin::Local {
                return Err(crate::store::trust::UnsafeLocalCache.into());
            }
            // Read the link as metadata. Only the canonical, verified pack path
            // constructed from the extracted ID is ever opened.
            let encoded = target
                .to_str()
                .and_then(|name| name.strip_prefix("id-"))
                .filter(|encoded| encoded.len() == 43)
                .context("invalid semantic cache link target")?;
            let mut digest = [0_u8; 32];
            let decoded = URL_SAFE_NO_PAD.decode_slice(encoded, &mut digest)?;
            ensure!(
                decoded == digest.len(),
                "invalid semantic cache digest size"
            );
            Ok(Some(encode_sha256_hex(&digest)))
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            #[cfg(windows)]
            return read_windows_pack_hint(Some(root), &path.with_extension("packref"));
            #[cfg(not(windows))]
            return Ok(None);
        }
        Err(error) => Err(error).with_context(|| format!("reading {}", link.display())),
    }
}

fn publish_cache_entry(directory: &Path, path: &Path, digest: &[u8; 32]) -> Result<()> {
    #[cfg(unix)]
    if !path.try_exists()? {
        // Keep writing regular hints at addresses that already have one.
        let link = path.with_extension("link");
        // The compact digest fits inline on common Unix filesystems.
        // Readers never follow the link.
        let target = format!("id-{}", URL_SAFE_NO_PAD.encode(digest));
        match io_stats::timed(Op::Symlink, || std::os::unix::fs::symlink(&target, &link)) {
            Ok(()) => return Ok(()),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                if fs::read_link(&link).is_ok_and(|current| current == Path::new(&target)) {
                    return Ok(());
                }
                let temporary = temporary_path(directory)?;
                std::os::unix::fs::symlink(&target, &temporary)?;
                let temporary = TempFile(temporary);
                fs::rename(&temporary.0, &link)?;
                return Ok(());
            }
            // Filesystems without symlink support can use the regular hint.
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::Unsupported | io::ErrorKind::PermissionDenied
                ) => {}
            Err(error) => {
                return Err(error).with_context(|| format!("creating {}", link.display()));
            }
        }
    }
    #[cfg(windows)]
    if !path.try_exists()?
        && path
            .with_extension("link")
            .symlink_metadata()
            .is_err_and(|error| error.kind() == io::ErrorKind::NotFound)
        && publish_windows_pack_hint(directory, &path.with_extension("packref"), digest)?
    {
        return Ok(());
    }
    let (temporary, mut file) = temporary_file(directory)?;
    file.write_all(encode_sha256_hex(digest).as_bytes())?;
    io_stats::timed(Op::FileSync, || file.sync_all())?;
    drop(file);
    io_stats::timed(Op::Rename, || fs::rename(&temporary.0, path))?;
    Ok(())
}

#[cfg(windows)]
fn read_windows_pack_hint(root: Option<&Path>, path: &Path) -> Result<Option<String>> {
    use std::os::windows::fs::OpenOptionsExt;

    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
    let mut file = match fs::OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)
    {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error).with_context(|| format!("opening {}", path.display())),
    };
    if let Some(root) = root {
        crate::store::trust::admit_local_cached_file(root, path, &file)?;
    }
    let metadata = file.metadata()?;
    ensure!(
        metadata.is_file() && !crate::store::is_redirect(&metadata),
        "invalid semantic pack hint {}",
        path.display()
    );
    // The alias supplies only the ID. The caller opens the canonical pack and
    // checks its manifest, requested profile, and payload as for a regular hint.
    let (_, bytes) = semantic_pack::read_manifest(&mut file, MAX_MANIFEST_BYTES as u64)
        .with_context(|| format!("reading {}", path.display()))?;
    let artifact_id = sha256_hex(&bytes);
    let directory = path.parent().context("missing pack hint directory")?;
    let canonical = pack_path(directory, &artifact_id);
    // Keep the established fallback to a loose manifest at the same ID.
    match fs::symlink_metadata(&canonical) {
        Ok(metadata) => ensure!(
            metadata.is_file() && !crate::store::is_redirect(&metadata),
            "semantic pack hint SHA-256 {artifact_id} has no regular canonical pack"
        ),
        Err(error) if error.kind() == io::ErrorKind::NotFound => ensure!(
            content_path(directory, "decompilation", &artifact_id).try_exists()?,
            "semantic pack hint SHA-256 {artifact_id} has no canonical artifact"
        ),
        Err(error) => {
            return Err(error).with_context(|| format!("opening {}", canonical.display()));
        }
    }
    Ok(Some(artifact_id))
}

#[cfg(windows)]
fn publish_windows_pack_hint(directory: &Path, hint: &Path, digest: &[u8; 32]) -> Result<bool> {
    let artifact_id = encode_sha256_hex(digest);
    let pack = pack_path(directory, &artifact_id);
    // The pack has already been flushed. Publishing another name needs no
    // additional payload write, and a missing hint can be rebuilt.
    match io_stats::timed(Op::Link, || fs::hard_link(&pack, hint)) {
        Ok(()) => Ok(true),
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
            if read_windows_pack_hint(None, hint)
                .is_ok_and(|current| current.as_ref() == Some(&artifact_id))
            {
                return Ok(true);
            }
            let path = temporary_path(directory)?;
            fs::hard_link(&pack, &path)?;
            let temporary = TempFile(path);
            fs::rename(&temporary.0, hint)?;
            Ok(true)
        }
        Err(error)
            if matches!(
                error.kind(),
                io::ErrorKind::Unsupported | io::ErrorKind::PermissionDenied
            ) =>
        {
            Ok(false)
        }
        Err(error) => Err(error).with_context(|| format!("creating {}", hint.display())),
    }
}

fn verify_blobs(storage: &mut BlobStorage, manifest: &Manifest) -> Result<()> {
    let mut scratch = [0u8; 64 * 1024];
    for blob in manifest.hashed_blobs() {
        if manifest.diagnostics_omitted_from_payload && std::ptr::eq(blob, &manifest.diagnostics) {
            ensure!(
                blob.bytes == 2
                    && blob.sha256 == EMPTY_JSON_ARRAY_SHA256
                    && manifest.unknown_count == 0,
                "omitted diagnostics blob is inconsistent"
            );
            continue;
        }
        let mut source = storage.seek_blob(blob, 0)?;
        let mut hasher = Sha256::new();
        let mut remaining = blob.bytes;
        while remaining > 0 {
            let bytes = remaining.min(scratch.len() as u64) as usize;
            source.read_exact(&mut scratch[..bytes])?;
            hasher.update(&scratch[..bytes]);
            remaining -= bytes as u64;
        }
        ensure!(
            encode_sha256_hex(&hasher.finalize()) == blob.sha256,
            "SHA-256 verification failed for semantic blob {}",
            blob.sha256
        );
    }
    Ok(())
}

/// The semantic profile a stored decompilation was made under.
#[cfg(test)]
pub(crate) fn stored_semantic_profile(
    root: &Path,
    binary_id: &str,
    address: u64,
    artifact_id: &str,
) -> Result<ProfileId> {
    Ok(read_manifest(root, binary_id, address, artifact_id)?
        .1
        .semantic_profile)
}

pub fn read_decompilation_page(
    root: &Path,
    binary_id: &str,
    address: u64,
    artifact_id: &str,
    offset: usize,
    limit: usize,
) -> Result<DecompilationPage> {
    read_decompilation_page_with_tokens(root, binary_id, address, artifact_id, offset, limit, true)
}

/// Read a verified page and optionally omit token spans from the returned lines.
/// The full stored representation still determines each page boundary.
pub fn read_decompilation_page_with_tokens(
    root: &Path,
    binary_id: &str,
    address: u64,
    artifact_id: &str,
    offset: usize,
    limit: usize,
    include_tokens: bool,
) -> Result<DecompilationPage> {
    read_decompilation_page_bounded(
        root,
        binary_id,
        address,
        artifact_id,
        offset,
        limit,
        include_tokens,
        None,
    )?
    .context("pseudocode page unexpectedly skipped without a chunk budget")
}

/// Read a verified page unless its starting chunk is a single-line chunk whose
/// stored size already exceeds `max_first_chunk_bytes`. Used by MCP pagination
/// to stop joining before reading a multi-megabyte single-line chunk.
#[allow(clippy::too_many_arguments)]
pub fn read_decompilation_page_if_within_chunk_budget(
    root: &Path,
    binary_id: &str,
    address: u64,
    artifact_id: &str,
    offset: usize,
    limit: usize,
    include_tokens: bool,
    max_first_chunk_bytes: usize,
) -> Result<Option<DecompilationPage>> {
    read_decompilation_page_bounded(
        root,
        binary_id,
        address,
        artifact_id,
        offset,
        limit,
        include_tokens,
        Some(max_first_chunk_bytes),
    )
}

#[allow(clippy::too_many_arguments)]
fn read_decompilation_page_bounded(
    root: &Path,
    binary_id: &str,
    address: u64,
    artifact_id: &str,
    offset: usize,
    limit: usize,
    include_tokens: bool,
    max_first_chunk_bytes: Option<usize>,
) -> Result<Option<DecompilationPage>> {
    ensure!(
        (1..=MAX_DECOMPILATION_PAGE_LINES).contains(&limit),
        "line page limit must be between 1 and {MAX_DECOMPILATION_PAGE_LINES}"
    );
    let (mut storage, manifest) = read_manifest(root, binary_id, address, artifact_id)?;
    ensure!(
        offset <= manifest.line_count,
        "line offset is beyond the end of the artifact"
    );

    let derived_tokens = if include_tokens
        && manifest.line_encoding == Some(line_codec::LINE_ENCODING_DERIVED_TOKENS)
    {
        Some(derive_decompilation_lines(
            root,
            &mut storage,
            &manifest,
            artifact_id,
        )?)
    } else {
        None
    };

    let mut lines = Vec::with_capacity(limit.min(manifest.line_count - offset));
    let mut encoded_bytes: usize = 2;
    let chunk_index = manifest
        .chunks
        .partition_point(|chunk| chunk.offset + chunk.line_count <= offset);
    if let Some(cap) = max_first_chunk_bytes
        && let Some(first_chunk) = manifest.chunks.get(chunk_index)
        && first_chunk.line_count == 1
        && first_chunk.blob.bytes as usize > cap
    {
        return Ok(None);
    }
    'chunks: for chunk in &manifest.chunks[chunk_index..] {
        if !lines.is_empty()
            && chunk.line_count == 1
            && encoded_bytes.saturating_add(chunk.blob.bytes as usize) > MAX_CHUNK_BYTES
        {
            break 'chunks;
        }
        let decoded = storage.read_line_chunk(&chunk.blob, manifest.line_encoding)?;
        ensure!(
            decoded.len() == chunk.line_count,
            "pseudocode chunk has an unexpected line count"
        );
        let skip = offset.saturating_sub(chunk.offset);
        for (idx_in_chunk, line) in decoded.iter().enumerate().skip(skip) {
            if lines.len() == limit {
                break 'chunks;
            }
            let source = &line.source;
            if let Some(derived_all) = &derived_tokens {
                let global_index = chunk.offset + idx_in_chunk;
                let derived = derived_all
                    .get(global_index)
                    .context("derived pseudocode line count does not match stored chunk")?;
                ensure!(
                    derived.text == source.text
                        && derived.source == source.source
                        && derived.call_sites == source.call_sites
                        && derived.stack_accesses == source.stack_accesses,
                    "derived pseudocode line does not match stored chunk"
                );
                let mut counter = LimitedWriter::new(io::sink(), u64::MAX);
                serde_json::to_writer(&mut counter, derived)?;
                let line_bytes = counter.bytes as usize + usize::from(!lines.is_empty());
                if !lines.is_empty() && encoded_bytes + line_bytes > MAX_CHUNK_BYTES {
                    break 'chunks;
                }
                encoded_bytes += line_bytes;
                lines.push(derived.clone());
            } else {
                let line_bytes = line.encoded_bytes()? + usize::from(!lines.is_empty());
                if !lines.is_empty() && encoded_bytes + line_bytes > MAX_CHUNK_BYTES {
                    break 'chunks;
                }
                encoded_bytes += line_bytes;
                lines.push(if include_tokens {
                    source.clone()
                } else {
                    SourceLine {
                        text: source.text.clone(),
                        source: source.source.clone(),
                        call_sites: source.call_sites.clone(),
                        stack_accesses: source.stack_accesses.clone(),
                        tokens: Vec::new(),
                    }
                });
            }
        }
        if lines.len() == limit {
            break;
        }
    }
    let end = offset + lines.len();
    ensure!(
        end > offset || end == manifest.line_count,
        "pseudocode line exceeds page byte limit"
    );
    Ok(Some(DecompilationPage {
        artifact: manifest.summary(artifact_id),
        offset,
        lines,
        next_offset: (end < manifest.line_count).then_some(end),
    }))
}

/// Stream text for a whole export from one verified manifest and one read of
/// each verified chunk. The caller's graph pin must match before any text is
/// handed to the export. Paging's JSON size accounting belongs to the
/// interactive page reader.
pub(crate) fn visit_pseudocode_lines(
    root: &Path,
    binary_id: &str,
    address: u64,
    artifact_id: &str,
    graph_artifact_id: Option<&str>,
    visit: impl FnMut(&str) -> Result<()>,
) -> Result<SavedDecompilation> {
    let (storage, manifest) = read_manifest(root, binary_id, address, artifact_id)?;
    visit_verified_lines(storage, &manifest, artifact_id, graph_artifact_id, visit)
}

pub(crate) fn visit_capsule_lines(
    located: &batch_pack::Located,
    binary_id: &str,
    address: u64,
    artifact_id: &str,
    graph_artifact_id: Option<&str>,
    visit: impl FnMut(&str) -> Result<()>,
) -> Result<SavedDecompilation> {
    let (storage, manifest, pin) = open_batch_manifest(located, binary_id, address, false)?;
    ensure!(pin == artifact_id, "capsule semantic pin does not match");
    visit_verified_lines(storage, &manifest, artifact_id, graph_artifact_id, visit)
}

fn visit_verified_lines(
    mut storage: BlobStorage,
    manifest: &Manifest,
    artifact_id: &str,
    graph_artifact_id: Option<&str>,
    mut visit: impl FnMut(&str) -> Result<()>,
) -> Result<SavedDecompilation> {
    ensure!(
        graph_artifact_id == Some(manifest.graph_artifact_id.as_str()),
        "decompilation graph does not match the sweep result"
    );
    for chunk in &manifest.chunks {
        let decoded = storage.read_line_chunk(&chunk.blob, manifest.line_encoding)?;
        ensure!(
            decoded.len() == chunk.line_count,
            "pseudocode chunk has an unexpected line count"
        );
        for line in decoded.iter() {
            visit(&line.source.text)?;
        }
    }
    Ok(manifest.summary(artifact_id))
}

enum BlobStorage {
    Pack(File),
    Loose {
        root: PathBuf,
        directory: PathBuf,
    },
    /// A pack held in a batch container.
    Batch(Box<batch_pack::PayloadReader>),
}

impl BlobStorage {
    fn seek_blob<'a>(&'a mut self, blob: &SemanticBlob, position: u64) -> Result<BlobFile<'a>> {
        ensure!(
            position <= blob.bytes,
            "semantic blob position is past its end"
        );
        // A stored offset is never added to anything unchecked.
        let packed = blob
            .pack_offset
            .checked_add(position)
            .context("semantic blob offset overflows")?;
        let (mut file, offset) = match self {
            Self::Pack(file) => (BlobFile::Pack(file), packed),
            Self::Batch(reader) => (BlobFile::Batch(reader), packed),
            Self::Loose { root, directory } => {
                let path = content_path(directory, "semantic", &blob.sha256);
                let metadata = fs::symlink_metadata(&path)
                    .with_context(|| format!("opening {}", path.display()))?;
                ensure!(
                    metadata.file_type().is_file() && metadata.len() == blob.bytes,
                    "unexpected file or size for {}",
                    path.display()
                );
                let file = File::open(&path)?;
                crate::store::trust::admit_local_cached_file(root, &path, &file)?;
                (BlobFile::Loose(file), position)
            }
        };
        file.seek_to(offset)?;
        Ok(file)
    }

    fn read_blob_json<T: DeserializeOwned>(&mut self, blob: &SemanticBlob) -> Result<T> {
        let bytes = self.read_blob(blob)?;
        decode_hashed_json(&bytes, &blob.sha256)
    }

    fn read_line_chunk(
        &mut self,
        blob: &SemanticBlob,
        encoding: Option<u32>,
    ) -> Result<Arc<Vec<CachedLine>>> {
        let bytes = self.read_blob(blob)?;
        decode_line_chunk(blob, encoding, bytes)
    }

    fn read_blob(&mut self, blob: &SemanticBlob) -> Result<Vec<u8>> {
        // The size comes from the manifest. Memory grows with the bytes
        // actually read, so a manifest that claims 256 MiB over a small
        // file costs what the file holds, not what it claims.
        const FIRST_READ: u64 = 1024 * 1024;
        let mut bytes = Vec::with_capacity(blob.bytes.min(FIRST_READ) as usize);
        self.seek_blob(blob, 0)?
            .take(blob.bytes)
            .read_to_end(&mut bytes)?;
        ensure!(
            bytes.len() as u64 == blob.bytes,
            "semantic blob is shorter than its manifest says"
        );
        Ok(bytes)
    }
}

/// Decode the verified bytes of one line chunk, through the shared cache.
/// The cache key names the encoding as well as the digest: the same bytes
/// read under another encoding are decoded under that one, never answered
/// with lines an earlier read decoded from them as JSON.
fn decode_line_chunk(
    blob: &SemanticBlob,
    encoding: Option<u32>,
    bytes: Vec<u8>,
) -> Result<Arc<Vec<CachedLine>>> {
    let key = match encoding {
        None => std::borrow::Cow::Borrowed(blob.sha256.as_str()),
        Some(encoding) => std::borrow::Cow::Owned(format!("{}/{encoding}", blob.sha256)),
    };
    LINE_CHUNKS.get_or_decode(&key, blob.bytes, bytes, |bytes| {
        let lines: Vec<SourceLine> = match encoding {
            None => decode_hashed_json(bytes, &blob.sha256)?,
            Some(encoding) => {
                ensure!(
                    sha256_hex(bytes) == blob.sha256,
                    "SHA-256 verification failed for pseudocode chunk {}",
                    blob.sha256
                );
                line_codec::decode_with_encoding(bytes, encoding, MAX_DECOMPILATION_PAGE_LINES)?
            }
        };
        Ok(lines
            .into_iter()
            .map(|source| CachedLine {
                source,
                encoded_bytes: OnceLock::new(),
            })
            .collect())
    })
}

enum BlobFile<'a> {
    Pack(&'a mut File),
    Loose(File),
    Batch(&'a mut batch_pack::PayloadReader),
}

impl BlobFile<'_> {
    fn seek_to(&mut self, offset: u64) -> io::Result<u64> {
        match self {
            Self::Pack(file) => file.seek(SeekFrom::Start(offset)),
            Self::Loose(file) => file.seek(SeekFrom::Start(offset)),
            Self::Batch(reader) => reader.seek(SeekFrom::Start(offset)),
        }
    }
}

impl Read for BlobFile<'_> {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Pack(file) => file.read(bytes),
            Self::Loose(file) => file.read(bytes),
            Self::Batch(reader) => reader.read(bytes),
        }
    }
}

fn read_manifest(
    root: &Path,
    binary_id: &str,
    address: u64,
    artifact_id: &str,
) -> Result<(BlobStorage, Arc<Manifest>)> {
    validate_digest(artifact_id)?;
    // Every pinned read of a semantic artifact comes through here.
    crate::store::trust::require(root, artifact_id, "decompilation")?;
    let directory = function_dir(root, binary_id, address)?;
    // An artifact's own files are read first. Sweep output has none and is
    // read from the batch container that holds it.
    if let Some(found) =
        read_function_dir_manifest(root, &directory, binary_id, address, artifact_id)?
    {
        return Ok(found);
    }
    let packs = batch_pack::directory(root, binary_id)?;
    let located = batch_pack::find(
        &packs,
        address,
        batch_pack::Kind::Semantic,
        Some(artifact_id),
    )?
    .into_iter()
    .next()
    // The error an absent artifact has always had: its file was not found.
    .ok_or_else(|| io::Error::from(io::ErrorKind::NotFound))
    .with_context(|| {
        format!(
            "opening {}",
            content_path(&directory, "decompilation", artifact_id).display()
        )
    })?;
    let (storage, manifest, found) = open_batch_manifest(&located, binary_id, address, true)?;
    ensure!(
        found == artifact_id,
        "batch container manifest failed SHA-256 verification"
    );
    Ok((storage, manifest))
}

/// Open the pack file or the loose manifest of one artifact, if either exists.
fn read_function_dir_manifest(
    root: &Path,
    directory: &Path,
    binary_id: &str,
    address: u64,
    artifact_id: &str,
) -> Result<Option<(BlobStorage, Arc<Manifest>)>> {
    let path = pack_path(directory, artifact_id);
    match fs::symlink_metadata(&path) {
        Ok(metadata) => {
            ensure!(
                metadata.file_type().is_file(),
                "expected regular pack {}",
                path.display()
            );
            let mut file =
                File::open(&path).with_context(|| format!("opening {}", path.display()))?;
            crate::store::trust::admit_local_cached_file(root, &path, &file)?;
            let (payload_bytes, bytes) =
                semantic_pack::read_manifest(&mut file, MAX_MANIFEST_BYTES as u64)
                    .with_context(|| format!("reading {}", path.display()))?;
            let manifest =
                PACK_MANIFESTS.get_or_decode(artifact_id, payload_bytes, bytes, |bytes| {
                    let mut manifest = decode_manifest(bytes, artifact_id, binary_id, address)?;
                    manifest.index_pack(payload_bytes)?;
                    Ok(manifest)
                })?;
            validate_manifest_identity(&manifest, binary_id, address)?;
            Ok(Some((BlobStorage::Pack(file), manifest)))
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            let path = content_path(directory, "decompilation", artifact_id);
            let file = match File::open(&path) {
                Ok(file) => file,
                Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
                Err(error) => {
                    return Err(error).with_context(|| format!("opening {}", path.display()));
                }
            };
            crate::store::trust::admit_local_cached_file(root, &path, &file)?;
            let mut bytes = Vec::new();
            file.take(MAX_MANIFEST_BYTES as u64 + 1)
                .read_to_end(&mut bytes)?;
            ensure!(
                bytes.len() <= MAX_MANIFEST_BYTES,
                "unexpected size for {}",
                path.display()
            );
            Ok(Some((
                BlobStorage::Loose {
                    root: root.to_owned(),
                    directory: directory.to_owned(),
                },
                Arc::new(decode_manifest(&bytes, artifact_id, binary_id, address)?),
            )))
        }
        Err(error) => Err(error).with_context(|| format!("opening {}", path.display())),
    }
}

fn validate_manifest_identity(manifest: &Manifest, binary_id: &str, address: u64) -> Result<()> {
    ensure!(
        matches!(manifest.store_version, STORE_VERSION | STORE_VERSION_V2)
            && manifest.binary_id == binary_id
            && manifest.address == address,
        "decompilation manifest does not match the requested binary, address, or storage version"
    );
    Ok(())
}

fn decode_manifest(
    bytes: &[u8],
    artifact_id: &str,
    binary_id: &str,
    address: u64,
) -> Result<Manifest> {
    let manifest: Manifest = decode_hashed_json(bytes, artifact_id)?;
    validate_manifest(&manifest, binary_id, address)?;
    Ok(manifest)
}

fn validate_manifest(manifest: &Manifest, binary_id: &str, address: u64) -> Result<()> {
    validate_manifest_identity(manifest, binary_id, address)?;
    validate_digest(&manifest.graph_artifact_id)?;
    let v2 = manifest.store_version == STORE_VERSION_V2;
    let derived = manifest.derived_documents().count();
    if v2 {
        ensure!(
            derived > 0 && manifest.documents_sha256.is_none(),
            "compact v2 semantic manifest must carry derived documents without documents_sha256"
        );
    } else {
        // Derived documents carry no digest of their own; one digest of the
        // manifest covers them, and only then.
        ensure!(
            (derived > 0) == manifest.documents_sha256.is_some(),
            "derived documents and their digest must appear together"
        );
        if let Some(digest) = &manifest.documents_sha256 {
            validate_digest(digest)?;
        }
    }
    for blob in [&manifest.ir, &manifest.ssa, &manifest.diagnostics]
        .into_iter()
        .chain(manifest.optional_blobs())
    {
        if blob.derived {
            ensure!(blob.sha256.is_empty(), "a derived document has a digest");
            if v2 {
                ensure!(
                    blob.bytes == 0,
                    "a v2 derived document must record zero stored bytes"
                );
            } else {
                ensure!(
                    blob.bytes > 0 && blob.bytes <= MAX_BLOB_BYTES,
                    "invalid semantic blob size"
                );
            }
        } else {
            validate_digest(&blob.sha256)?;
            ensure!(
                blob.bytes > 0 && blob.bytes <= MAX_BLOB_BYTES,
                "invalid semantic blob size"
            );
        }
        if !blob.page_hashes.is_empty() {
            ensure!(
                blob.page_hashes.len() as u64
                    == blob.bytes.div_ceil(DOCUMENT_STORAGE_PAGE_BYTES as u64)
                    && !blob.derived,
                "invalid semantic blob page index"
            );
        }
    }
    // Only documents are derived; diagnostics and pseudocode are stored.
    ensure!(
        !manifest.diagnostics.derived
            && manifest.chunks.iter().all(|chunk| !chunk.blob.derived)
            && [
                &manifest.origins,
                &manifest.types,
                &manifest.names,
                &manifest.summary
            ]
            .into_iter()
            .flatten()
            .all(|blob| !blob.derived),
        "a stored semantic blob is marked derived"
    );
    if v2 {
        ensure!(
            manifest.line_encoding == Some(line_codec::LINE_ENCODING_DERIVED_TOKENS),
            "compact v2 semantic manifest requires derived-token line encoding"
        );
    } else {
        ensure!(
            manifest
                .line_encoding
                .is_none_or(|encoding| encoding == line_codec::LINE_ENCODING),
            "unsupported pseudocode line encoding"
        );
    }
    if let Some(blob) = &manifest.go_recovery {
        ensure!(
            profile::has_go_recovery_profile(manifest.semantic_profile)
                && !blob.derived
                && (1..=MAX_GO_RECOVERY_DOCUMENT_BYTES).contains(&blob.bytes)
                && !blob.page_hashes.is_empty(),
            "invalid Go recovery document blob or semantic profile"
        );
        for digest in &blob.page_hashes {
            validate_digest(digest)?;
        }
    }
    if let Some(blob) = &manifest.macho_cleanup {
        ensure!(
            profile::has_macho_cleanup_profile(manifest.semantic_profile)
                && !blob.derived
                && (1..=MAX_MACHO_CLEANUP_DOCUMENT_BYTES).contains(&blob.bytes)
                && !blob.page_hashes.is_empty(),
            "invalid Mach-O cleanup document blob or semantic profile"
        );
        for digest in &blob.page_hashes {
            validate_digest(digest)?;
        }
    }
    // Callee answers belong to derived documents. In v1 `documents_sha256`
    // covers them; in v2 `callees.sha256` covers them directly.
    if let Some(callees) = &manifest.callees {
        if v2 {
            validate_digest(&callees.sha256)?;
            ensure!(
                callees.page_hashes.is_empty()
                    && !callees.derived
                    && (1..=MAX_CALLEE_LOG_BYTES).contains(&callees.bytes),
                "invalid callee answer blob"
            );
        } else {
            ensure!(
                manifest.documents_sha256.is_some()
                    && callees.sha256.is_empty()
                    && callees.page_hashes.is_empty()
                    && !callees.derived
                    && (1..=MAX_CALLEE_LOG_BYTES).contains(&callees.bytes),
                "invalid callee answer blob"
            );
        }
    }
    ensure!(
        manifest.diagnostics.bytes <= MAX_CHUNK_BYTES as u64,
        "invalid diagnostic blob size"
    );
    ensure!(
        manifest.line_count <= MAX_LINES,
        "invalid pseudocode line count"
    );
    let mut line_count: usize = 0;
    for chunk in &manifest.chunks {
        validate_digest(&chunk.blob.sha256)?;
        let max_bytes = if chunk.line_count == 1 {
            MAX_SINGLE_LINE_BYTES as u64
        } else {
            MAX_CHUNK_BYTES as u64
        };
        ensure!(
            chunk.offset == line_count
                && (1..=MAX_DECOMPILATION_PAGE_LINES).contains(&chunk.line_count)
                && (1..=max_bytes).contains(&chunk.blob.bytes),
            "invalid pseudocode chunk index"
        );
        line_count = line_count
            .checked_add(chunk.line_count)
            .context("pseudocode chunk line count overflows")?;
    }
    ensure!(
        line_count == manifest.line_count,
        "pseudocode line count does not match its index"
    );
    Ok(())
}

/// Read exact bytes from a pinned semantic JSON document. New documents verify
/// only the intersecting storage pages. Older documents have one whole-file
/// digest. The first read streams the document, then caches its verified index.
pub fn read_semantic_document_page(
    root: &Path,
    binary_id: &str,
    address: u64,
    artifact_id: &str,
    document: SemanticDocument,
    offset: u64,
    limit: usize,
) -> Result<SemanticDocumentPage> {
    ensure!(
        (1..=MAX_SEMANTIC_PAGE_BYTES).contains(&limit),
        "semantic document limit must be between 1 and {MAX_SEMANTIC_PAGE_BYTES} bytes"
    );
    let (mut storage, manifest) = read_manifest(root, binary_id, address, artifact_id)?;
    let (blob, schema_version) = match document {
        SemanticDocument::Ir => (&manifest.ir, u64::from(manifest.ir_schema_version)),
        SemanticDocument::Ssa => (&manifest.ssa, u64::from(manifest.ssa_schema_version)),
        SemanticDocument::Hir => (
            manifest
                .hir
                .as_ref()
                .context("this decompilation artifact has no HIR document")?,
            manifest.semantic_profile,
        ),
        SemanticDocument::GoRecovery => (
            manifest
                .go_recovery
                .as_ref()
                .context("this decompilation artifact has no Go recovery document")?,
            u64::from(go_recovery::SCHEMA_VERSION),
        ),
        SemanticDocument::MachoCleanup => (
            manifest
                .macho_cleanup
                .as_ref()
                .context("this decompilation artifact has no Mach-O cleanup document")?,
            u64::from(
                profile::macho_cleanup_schema(manifest.semantic_profile)
                    .context("unsupported Mach-O cleanup document profile")?,
            ),
        ),
    };
    let (buffer, document_sha256, document_bytes) = if blob.derived {
        let (whole, digest) =
            derive_document(root, &mut storage, &manifest, artifact_id, document, false)?;
        let total = whole.len() as u64;
        ensure!(
            offset <= total,
            "semantic document offset is beyond the artifact"
        );
        let end = offset.saturating_add(limit as u64).min(total);
        (whole[offset as usize..end as usize].to_vec(), digest, total)
    } else {
        ensure!(
            offset <= blob.bytes,
            "semantic document offset is beyond the artifact"
        );
        let end = offset.saturating_add(limit as u64).min(blob.bytes);
        (
            read_blob_range(&mut storage, blob, offset, end)?,
            blob.sha256.clone(),
            blob.bytes,
        )
    };
    let end = offset.saturating_add(buffer.len() as u64);
    Ok(SemanticDocumentPage {
        binary_id: manifest.binary_id.clone(),
        address,
        artifact_id: artifact_id.to_owned(),
        document,
        schema_version,
        document_sha256,
        document_bytes,
        offset,
        page_bytes: buffer.len(),
        data_base64: STANDARD.encode(&buffer),
        next_offset: (end < document_bytes).then_some(end),
    })
}

/// Read the native emitter's verified origin table for optional control-flow
/// evidence. A size cap keeps one pseudocode page from loading an unbounded
/// semantic document. Legacy and non-emitter profiles have no such table.
pub(crate) fn read_provenance_for_evidence(
    root: &Path,
    binary_id: &str,
    address: u64,
    artifact_id: &str,
    max_bytes: u64,
) -> Result<Option<crate::decompile::provenance::Provenance>> {
    let (mut storage, manifest) = read_manifest(root, binary_id, address, artifact_id)?;
    let Some(profile) = stored_profile(&manifest) else {
        return Ok(None);
    };
    if !profile.passes.contains(profile::PassSet::EMIT)
        || manifest.ssa_schema_version != profile.ssa_schema
        || (manifest.ssa.bytes > 0 && manifest.ssa.bytes > max_bytes)
    {
        return Ok(None);
    }
    let bytes = if manifest.ssa.derived {
        let derived = derive_document(
            root,
            &mut storage,
            &manifest,
            artifact_id,
            SemanticDocument::Ssa,
            false,
        )?
        .0;
        if derived.len() as u64 > max_bytes {
            return Ok(None);
        }
        derived.to_vec()
    } else {
        let bytes = storage.read_blob(&manifest.ssa)?;
        ensure!(
            sha256_hex(&bytes) == manifest.ssa.sha256,
            "SHA-256 verification failed for saved provenance"
        );
        bytes
    };
    // A native profile may fall back before emission and store ordinary SSA
    // under the same slot. Its verified JSON then has no origin table.
    let Ok(provenance) =
        serde_json::from_slice::<Option<Box<crate::decompile::provenance::Provenance>>>(&bytes)
    else {
        return Ok(None);
    };
    if let Some(provenance) = provenance.as_ref() {
        ensure!(
            provenance.entry == address && provenance.schema_version == manifest.ssa_schema_version,
            "provenance does not match the pinned decompilation"
        );
    }
    Ok(provenance.map(|provenance| *provenance))
}

/// Semantic profiles whose output may still change in place before the
/// first release (see CHANGELOG): a newer build cannot reproduce the
/// derived documents an earlier build of them recorded.
const UNFROZEN_PROFILES: [ProfileId; 4] = [
    profile::NATIVE_HIR_PROFILE,
    profile::AARCH64_PAC_LR_PROFILE,
    profile::MIPS_I_PROFILE,
    profile::MIPS_O32_PROFILE,
];

/// An artifact of a semantic profile that is not yet frozen, written by an
/// earlier build of it: its derived IR, SSA and HIR documents cannot be
/// reproduced by this build. Reported with status `stale`; sweeping or
/// decompiling the function again rewrites it. Its printed text and stored
/// documents are still served.
#[derive(Debug)]
pub struct StaleArtifact {
    pub semantic_profile: ProfileId,
    pub reason: String,
}

impl std::fmt::Display for StaleArtifact {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            out,
            "stale artifact: {}; semantic profile {} is not yet frozen and this artifact was \
             written by an earlier build, so this build cannot derive its IR, SSA or HIR \
             documents: run the sweep (or decompile) again to rewrite it",
            self.reason, self.semantic_profile
        )
    }
}

impl std::error::Error for StaleArtifact {}

/// `error` as `StaleArtifact` when the artifact's profile is not frozen,
/// otherwise unchanged: for a frozen profile a mismatch is a defect.
fn stale_unless_frozen(semantic_profile: ProfileId, error: anyhow::Error) -> anyhow::Error {
    if UNFROZEN_PROFILES.contains(&semantic_profile) {
        StaleArtifact {
            semantic_profile,
            reason: format!("{error:#}"),
        }
        .into()
    } else {
        error
    }
}

/// Derived documents kept for paged reads of the same artifact: the store
/// root, the manifest's documents digest they were verified against, the
/// document, its own SHA-256, and its bytes.
type DerivedDocument = (PathBuf, String, SemanticDocument, String, Arc<Vec<u8>>);
static DERIVED_DOCUMENTS: Mutex<VecDeque<DerivedDocument>> = Mutex::new(VecDeque::new());
const MAX_DERIVED_DOCUMENTS: usize = 6;
const MAX_CACHED_DERIVED_BYTES: usize = 32 * 1024 * 1024;

type DerivedLinesEntry = (PathBuf, String, usize, Arc<Vec<SourceLine>>);
static DERIVED_LINES: Mutex<VecDeque<DerivedLinesEntry>> = Mutex::new(VecDeque::new());
const MAX_DERIVED_LINES: usize = 8;
const MAX_CACHED_DERIVED_LINES_BYTES: usize = 32 * 1024 * 1024;

/// Conservative heap-byte estimate for a cached `Vec<SourceLine>` so
/// `DERIVED_LINES` stays bounded under `MAX_CACHED_DERIVED_LINES_BYTES`.
fn estimate_source_lines_bytes(lines: &[SourceLine]) -> usize {
    let mut total = lines
        .len()
        .saturating_mul(std::mem::size_of::<SourceLine>());
    for line in lines {
        total = total.saturating_add(line.text.capacity());
        if let Some(src) = &line.source {
            total = total.saturating_add(src.bytes.capacity());
        }
        total = total.saturating_add(
            line.tokens
                .capacity()
                .saturating_mul(std::mem::size_of::<crate::decompile::Token>()),
        );
        total = total.saturating_add(
            line.stack_accesses
                .capacity()
                .saturating_mul(std::mem::size_of::<crate::decompile::StackAccess>()),
        );
        total = total.saturating_add(
            line.call_sites
                .capacity()
                .saturating_mul(std::mem::size_of::<crate::decompile::CallSiteEvidence>()),
        );
        for site in &line.call_sites {
            total = total.saturating_add(site.source.bytes.capacity());
        }
    }
    total
}

fn cache_derived_lines_entry(
    cache: &mut VecDeque<DerivedLinesEntry>,
    root: &Path,
    artifact_id: &str,
    lines: &Arc<Vec<SourceLine>>,
    entry_bytes: usize,
) {
    if entry_bytes > MAX_CACHED_DERIVED_LINES_BYTES {
        return;
    }
    cache.retain(|(cached_root, cached_id, _, _)| cached_root != root || cached_id != artifact_id);
    let mut total_bytes: usize = cache
        .iter()
        .fold(0_usize, |acc, (_, _, bytes, _)| acc.saturating_add(*bytes));
    while cache.len() >= MAX_DERIVED_LINES
        || total_bytes.saturating_add(entry_bytes) > MAX_CACHED_DERIVED_LINES_BYTES
    {
        let Some((_, _, evicted, _)) = cache.pop_front() else {
            break;
        };
        total_bytes = total_bytes.saturating_sub(evicted);
    }
    cache.push_back((
        root.to_owned(),
        artifact_id.to_owned(),
        entry_bytes,
        Arc::clone(lines),
    ));
}

/// Drop the derived documents and derived token lines kept in memory.
pub(crate) fn clear_derived_documents() {
    if let Ok(mut cache) = DERIVED_DOCUMENTS.lock() {
        cache.clear();
    }
    if let Ok(mut cache) = DERIVED_LINES.lock() {
        cache.clear();
    }
}

/// Replay a Semantic Store v2 artifact from its pinned graph and verified
/// recorded `CalleeLog`, checking that the replayed output reproduces the
/// exact stored diagnostics digest and every stored v5 pseudocode chunk.
fn replay_v2_verified(
    root: &Path,
    storage: &mut BlobStorage,
    manifest: &Manifest,
) -> Result<Output> {
    let profile = stored_profile(manifest)
        .filter(|profile| !profile.is_legacy())
        .context("a derived document needs the native profile that recorded it")?;
    let (graph, _) = crate::store::load_function_graph(
        root,
        &manifest.binary_id,
        manifest.address,
        Some(&manifest.graph_artifact_id),
        1 << 20,
        1 << 16,
    )
    .context("loading the pinned graph to derive a semantic document")?;
    let context = crate::decompile::pipeline::Context::for_profile(profile);
    let log = match &manifest.callees {
        Some(blob) => {
            let bytes = storage.read_blob(blob)?;
            ensure!(
                sha256_hex(&bytes) == blob.sha256,
                "SHA-256 verification failed for recorded callee answers"
            );
            match CalleeLog::decode_for(&bytes, manifest.address, profile) {
                Ok(log) => {
                    ensure!(
                        log.preserved_tags_match(profile.preserved_rules()),
                        "recorded callee answers hold preserved registers of another layer"
                    );
                    ensure!(
                        log.declared_starts_match(profile.has_static_jump_targets())
                            && log.imports_match(profile.has_strict_tables()),
                        "recorded callee answers hold starts or imports of another layer"
                    );
                    log
                }
                Err(error) if callee_log::other_version(&bytes) => {
                    return Err(stale_unless_frozen(
                        manifest.semantic_profile,
                        error.context("decoding the recorded callee answers"),
                    ));
                }
                Err(error) => return Err(error.context("decoding the recorded callee answers")),
            }
        }
        None => CalleeLog::default(),
    };
    let output = crate::decompile::pipeline::run_owned_with(graph, &context, &log);
    if output.decompilation.lines.len() != manifest.line_count
        || output.decompilation.unknowns.len() != manifest.unknown_count
    {
        return Err(stale_unless_frozen(
            manifest.semantic_profile,
            anyhow::anyhow!(
                "replayed output from graph {} disagrees with recorded line or diagnostic counts",
                manifest.graph_artifact_id
            ),
        ));
    }
    let diag_sha = if output.decompilation.unknowns.is_empty() {
        EMPTY_JSON_ARRAY_SHA256.to_owned()
    } else {
        sha256_hex(&serde_json::to_vec(&output.decompilation.unknowns)?)
    };
    if diag_sha != manifest.diagnostics.sha256 {
        return Err(stale_unless_frozen(
            manifest.semantic_profile,
            anyhow::anyhow!(
                "replayed diagnostics from graph {} do not match their recorded SHA-256",
                manifest.graph_artifact_id
            ),
        ));
    }
    for chunk in &manifest.chunks {
        let slice = output
            .decompilation
            .lines
            .get(chunk.offset..chunk.offset + chunk.line_count)
            .context("recorded chunk range exceeds replayed lines")?;
        let parts = line_codec::encode_without_tokens(slice)?;
        let mut hasher = Sha256::new();
        let mut bytes = 0_u64;
        for part in &parts {
            hasher.update(part);
            bytes += part.len() as u64;
        }
        if bytes != chunk.blob.bytes || encode_sha256_hex(&hasher.finalize()) != chunk.blob.sha256 {
            return Err(stale_unless_frozen(
                manifest.semantic_profile,
                anyhow::anyhow!(
                    "replayed pseudocode chunk at offset {} from graph {} does not match recorded SHA-256",
                    chunk.offset,
                    manifest.graph_artifact_id
                ),
            ));
        }
    }
    Ok(output)
}

/// Derive full [`SourceLine`]s (including tokens) on demand for a
/// `LINE_ENCODING_DERIVED_TOKENS` artifact.
fn derive_decompilation_lines(
    root: &Path,
    storage: &mut BlobStorage,
    manifest: &Manifest,
    artifact_id: &str,
) -> Result<Arc<Vec<SourceLine>>> {
    if let Ok(mut cache) = DERIVED_LINES.lock()
        && let Some(pos) = cache.iter().position(|(cached_root, cached_id, _, _)| {
            cached_root == root && cached_id == artifact_id
        })
    {
        if let Some(entry) = cache.remove(pos) {
            let lines = Arc::clone(&entry.3);
            cache.push_back(entry);
            return Ok(lines);
        }
    }
    let output = replay_v2_verified(root, storage, manifest)?;
    let entry_bytes = estimate_source_lines_bytes(&output.decompilation.lines);
    let lines = Arc::new(output.decompilation.lines);
    if let Ok(mut cache) = DERIVED_LINES.lock() {
        cache_derived_lines_entry(&mut cache, root, artifact_id, &lines, entry_bytes);
    }
    Ok(lines)
}

/// Run the pipeline of the manifest's profile on its pinned graph again and
/// return one derived document with its SHA-256. The callee names and
/// prototypes are the answers the pack recorded, so nothing outside the
/// pinned graph and this pack is read; a pack without them (written before
/// they were recorded) asks the binary's tables. Every derived document of
/// the run is checked against its recorded size, and the recorded answers
/// and the documents together against `documents_sha256` (or, for v2,
/// against `callees.sha256` and the stored pseudocode chunks and diagnostics).
fn derive_document(
    root: &Path,
    storage: &mut BlobStorage,
    manifest: &Manifest,
    artifact_id: &str,
    document: SemanticDocument,
    fresh: bool,
) -> Result<(Arc<Vec<u8>>, String)> {
    let cache_key = if manifest.store_version == STORE_VERSION_V2 {
        artifact_id
    } else {
        manifest
            .documents_sha256
            .as_deref()
            .context("the artifact records no derived documents")?
    };
    let same = |entry: &DerivedDocument| {
        entry.0 == root && entry.1 == cache_key && entry.2 as u8 == document as u8
    };
    let cached = DERIVED_DOCUMENTS.lock().ok().and_then(|cache| {
        cache
            .iter()
            .find(|entry| same(entry))
            .map(|(_, _, _, sha, bytes)| (Arc::clone(bytes), sha.clone()))
    });
    if let Some(hit) = cached.filter(|_| !fresh) {
        return Ok(hit);
    }
    fn bytes_of<S: Serialize + ?Sized>(
        parts: &SemanticParts<'_, S>,
        document: SemanticDocument,
    ) -> Result<Vec<u8>> {
        Ok(match document {
            SemanticDocument::Ir => serde_json::to_vec(parts.ir)?,
            SemanticDocument::Ssa => serde_json::to_vec(parts.ssa_document)?,
            SemanticDocument::Hir => serde_json::to_vec(
                parts
                    .hir
                    .context("the derived run produced no HIR document")?,
            )?,
            SemanticDocument::GoRecovery => anyhow::bail!("Go recovery is a stored document"),
            SemanticDocument::MachoCleanup => anyhow::bail!("Mach-O cleanup is a stored document"),
        })
    }
    let documents = if manifest.store_version == STORE_VERSION_V2 {
        let output = replay_v2_verified(root, storage, manifest)?;
        let mut docs = Vec::new();
        for (kind, _) in manifest.derived_documents() {
            let bytes = with_output_parts(&output, true, None, |parts| match parts {
                OutputParts::Legacy(parts) => bytes_of(parts, kind),
                OutputParts::Provenance(parts) => bytes_of(parts, kind),
                OutputParts::Pruned(parts) => bytes_of(parts, kind),
            })?;
            docs.push((kind, bytes));
        }
        docs
    } else {
        let digest = cache_key;
        let profile = stored_profile(manifest)
            .filter(|profile| !profile.is_legacy())
            .context("a derived document needs the native profile that recorded it")?;
        let (graph, _) = crate::store::load_function_graph(
            root,
            &manifest.binary_id,
            manifest.address,
            Some(&manifest.graph_artifact_id),
            1 << 20,
            1 << 16,
        )
        .context("loading the pinned graph to derive a semantic document")?;
        let mut hasher = Sha256::new();
        // The stored detached documents are independent of the ordinary IR,
        // SSA and HIR. Rebuild only those documents with the recorded answers.
        // Under every twin offset and layer of the recorded profile: the
        // ordinary documents were written under all of them.
        let ordinary = profile::ordinary_with_layers(profile);
        let context = crate::decompile::pipeline::Context::for_profile(ordinary);
        let output = match &manifest.callees {
            Some(blob) => {
                let bytes = storage.read_blob(blob)?;
                hasher.update(&bytes);
                let log = match CalleeLog::decode_for(&bytes, manifest.address, profile) {
                    Ok(log) => {
                        ensure!(
                            log.preserved_tags_match(profile.preserved_rules()),
                            "recorded callee answers hold preserved registers of another layer"
                        );
                        ensure!(
                            log.declared_starts_match(profile.has_static_jump_targets())
                                && log.imports_match(profile.has_strict_tables()),
                            "recorded callee answers hold starts or imports of another layer"
                        );
                        log
                    }
                    Err(error) if callee_log::other_version(&bytes) => {
                        return Err(stale_unless_frozen(
                            manifest.semantic_profile,
                            error.context("decoding the recorded callee answers"),
                        ));
                    }
                    Err(error) => {
                        return Err(error.context("decoding the recorded callee answers"));
                    }
                };
                crate::decompile::pipeline::run_owned_with(graph, &context, &log)
            }
            None => {
                let callees =
                    crate::decompile::callees::for_binary(root, &manifest.binary_id, None);
                crate::decompile::pipeline::run_owned_with(graph, &context, callees.as_ref())
            }
        };
        let mut docs = Vec::new();
        for (kind, blob) in manifest.derived_documents() {
            let bytes = with_output_parts(&output, true, None, |parts| match parts {
                OutputParts::Legacy(parts) => bytes_of(parts, kind),
                OutputParts::Provenance(parts) => bytes_of(parts, kind),
                OutputParts::Pruned(parts) => bytes_of(parts, kind),
            })?;
            if bytes.len() as u64 != blob.bytes {
                return Err(stale_unless_frozen(
                    manifest.semantic_profile,
                    anyhow::anyhow!(
                        "the derived {} document has {} bytes where {} are recorded: the store \
                         or the decompiler changed since the artifact was written",
                        document_name(kind),
                        bytes.len(),
                        blob.bytes
                    ),
                ));
            }
            hasher.update(&bytes);
            docs.push((kind, bytes));
        }
        if encode_sha256_hex(&hasher.finalize()) != digest {
            return Err(stale_unless_frozen(
                manifest.semantic_profile,
                anyhow::anyhow!(
                    "the documents derived from graph {} do not match their recorded SHA-256 \
                     {digest}: the store or the decompiler changed since the artifact was written",
                    manifest.graph_artifact_id
                ),
            ));
        }
        docs
    };
    let mut found = None;
    if let Ok(mut cache) = DERIVED_DOCUMENTS.lock() {
        for (kind, bytes) in documents {
            let sha = sha256_hex(&bytes);
            let bytes = Arc::new(bytes);
            if kind as u8 == document as u8 {
                found = Some((Arc::clone(&bytes), sha.clone()));
            }
            if bytes.len() > MAX_CACHED_DERIVED_BYTES {
                continue;
            }
            // Bounded by count and by the bytes held together.
            while cache.len() >= MAX_DERIVED_DOCUMENTS
                || cache.iter().map(|entry| entry.4.len()).sum::<usize>() + bytes.len()
                    > MAX_CACHED_DERIVED_BYTES
            {
                cache.pop_front();
            }
            cache.push_back((root.to_owned(), cache_key.to_owned(), kind, sha, bytes));
        }
    }
    found.context("the requested document is not derived")
}

fn document_name(document: SemanticDocument) -> &'static str {
    match document {
        SemanticDocument::Ir => "IR",
        SemanticDocument::Ssa => "SSA",
        SemanticDocument::Hir => "HIR",
        SemanticDocument::GoRecovery => "Go recovery",
        SemanticDocument::MachoCleanup => "Mach-O cleanup",
    }
}

fn read_blob_range(
    storage: &mut BlobStorage,
    blob: &SemanticBlob,
    offset: u64,
    end: u64,
) -> Result<Vec<u8>> {
    let mut result = Vec::with_capacity((end - offset) as usize);
    if end == offset {
        storage.seek_blob(blob, offset)?;
        return Ok(result);
    }
    let page_size = DOCUMENT_STORAGE_PAGE_BYTES as u64;
    let relevant_start = offset / page_size;
    let relevant_end = end.div_ceil(page_size);
    let legacy_pages = if blob.page_hashes.is_empty() {
        legacy_page_digests(blob)
    } else {
        None
    };
    let indexed = !blob.page_hashes.is_empty() || legacy_pages.is_some();
    let mut whole_digest = Sha256::new();
    let mut measured_pages = Vec::new();
    let pages = if indexed {
        relevant_start..relevant_end
    } else {
        0..blob.bytes.div_ceil(page_size)
    };
    let mut file = storage.seek_blob(blob, pages.start * page_size)?;
    let mut scratch = vec![0; DOCUMENT_STORAGE_PAGE_BYTES];
    for page in pages {
        let page_start = page * page_size;
        let page_end = (page_start + page_size).min(blob.bytes);
        let bytes = &mut scratch[..(page_end - page_start) as usize];
        file.read_exact(bytes)?;
        let digest = sha256_bytes(bytes);
        if let Some(legacy_pages) = &legacy_pages {
            ensure!(
                digest[..] == legacy_pages[page as usize],
                "SHA-256 verification failed for semantic document page {page}"
            );
        } else if indexed {
            ensure!(
                encode_sha256_hex(&digest) == blob.page_hashes[page as usize],
                "SHA-256 verification failed for semantic document page {page}"
            );
        } else {
            whole_digest.update(&*bytes);
            measured_pages.push(digest);
        }
        let from = offset.max(page_start);
        let to = end.min(page_end);
        if from < to {
            result.extend_from_slice(
                &bytes[(from - page_start) as usize..(to - page_start) as usize],
            );
        }
    }
    if !indexed {
        ensure!(
            encode_sha256_hex(&whole_digest.finalize()) == blob.sha256,
            "SHA-256 verification failed for semantic document"
        );
        remember_legacy_pages(blob, measured_pages.into());
    }
    Ok(result)
}

fn legacy_page_digests(blob: &SemanticBlob) -> Option<DocumentPageDigests> {
    let mut entries = LEGACY_DOCUMENT_PAGES.lock().ok()?;
    let index = entries
        .iter()
        .position(|(key, bytes, _)| *key == blob.sha256 && *bytes == blob.bytes)?;
    let entry = entries.remove(index)?;
    let result = Arc::clone(&entry.2);
    entries.push_front(entry);
    Some(result)
}

fn remember_legacy_pages(blob: &SemanticBlob, pages: DocumentPageDigests) {
    if let Ok(mut entries) = LEGACY_DOCUMENT_PAGES.lock() {
        if entries
            .iter()
            .any(|(key, bytes, _)| *key == blob.sha256 && *bytes == blob.bytes)
        {
            return;
        }
        if entries.len() >= LEGACY_DOCUMENT_CACHE_SIZE {
            entries.pop_back();
        }
        entries.push_front((blob.sha256.clone(), blob.bytes, pages));
    }
}

pub fn read_decompilation_diagnostics(
    root: &Path,
    binary_id: &str,
    address: u64,
    artifact_id: &str,
) -> Result<Vec<Unknown>> {
    let (mut storage, manifest) = read_manifest(root, binary_id, address, artifact_id)?;
    read_diagnostics(&mut storage, &manifest)
}

pub fn read_diagnostic_page(
    root: &Path,
    binary_id: &str,
    address: u64,
    artifact_id: &str,
    offset: usize,
    limit: usize,
) -> Result<DiagnosticPage> {
    ensure!(
        (1..=MAX_DECOMPILATION_PAGE_LINES).contains(&limit),
        "diagnostic limit must be between 1 and {MAX_DECOMPILATION_PAGE_LINES}"
    );
    let (mut storage, manifest) = read_manifest(root, binary_id, address, artifact_id)?;
    ensure!(
        offset <= manifest.unknown_count,
        "diagnostic offset is beyond the artifact"
    );
    let end = offset.saturating_add(limit).min(manifest.unknown_count);
    let unknowns = read_diagnostics(&mut storage, &manifest)?
        .into_iter()
        .skip(offset)
        .take(end - offset)
        .collect();
    Ok(DiagnosticPage {
        binary_id: manifest.binary_id.clone(),
        address,
        artifact_id: artifact_id.to_owned(),
        offset,
        unknown_count: manifest.unknown_count,
        omitted_unknowns: manifest.omitted_unknowns,
        unknowns,
        next_offset: (end < manifest.unknown_count).then_some(end),
    })
}

fn read_diagnostics(storage: &mut BlobStorage, manifest: &Manifest) -> Result<Vec<Unknown>> {
    if manifest.diagnostics_omitted_from_payload {
        ensure!(
            manifest.unknown_count == 0
                && manifest.diagnostics.bytes == 2
                && manifest.diagnostics.sha256 == EMPTY_JSON_ARRAY_SHA256,
            "unexpected decompilation diagnostic count"
        );
        return Ok(Vec::new());
    }
    let unknowns: Vec<Unknown> = storage.read_blob_json(&manifest.diagnostics)?;
    ensure!(
        unknowns.len() == manifest.unknown_count,
        "unexpected decompilation diagnostic count"
    );
    Ok(unknowns)
}

/// Return a pinned decompilation as the bytes of its own pack file: the
/// semantic blobs, the manifest, and the footer. The result is the same for
/// an artifact stored in a pack file and for one stored in a batch
/// container, so it can compare stores that use different layouts.
pub fn export_decompilation_pack(
    root: &Path,
    binary_id: &str,
    address: u64,
    artifact_id: &str,
    max_bytes: u64,
) -> Result<Vec<u8>> {
    let (mut storage, manifest) = read_manifest(root, binary_id, address, artifact_id)?;
    ensure!(
        !matches!(storage, BlobStorage::Loose { .. }),
        "stored decompilation predates semantic packs"
    );
    let encoded = serde_json::to_vec(&*manifest)?;
    ensure!(
        sha256_hex(&encoded) == artifact_id,
        "SHA-256 verification failed for semantic manifest {artifact_id}"
    );
    let payload_bytes: u64 = manifest.blobs().map(|blob| blob.bytes).sum();
    ensure!(
        payload_bytes.saturating_add(encoded.len() as u64) <= max_bytes,
        "stored decompilation pack exceeds {max_bytes} bytes"
    );
    let mut pack = Vec::new();
    for blob in manifest.blobs() {
        let start = pack.len();
        if manifest.diagnostics_omitted_from_payload && std::ptr::eq(blob, &manifest.diagnostics) {
            pack.extend_from_slice(b"[]");
        } else {
            pack.resize(start + blob.bytes as usize, 0);
            storage.seek_blob(blob, 0)?.read_exact(&mut pack[start..])?;
        }
        // The callee answers carry no digest of their own; deriving the
        // documents checks them against `documents_sha256` below.
        ensure!(
            blob.sha256.is_empty() || sha256_hex(&pack[start..]) == blob.sha256,
            "SHA-256 verification failed for semantic blob {}",
            blob.sha256
        );
    }
    if manifest.callees.is_some() {
        let (document, _) = manifest
            .derived_documents()
            .next()
            .context("recorded callee answers without a derived document")?;
        // Derived afresh: the stored answers this export returns are checked.
        derive_document(root, &mut storage, &manifest, artifact_id, document, true)?;
    }
    semantic_pack::append_manifest(&mut pack, payload_bytes, &encoded)?;
    Ok(pack)
}

fn function_dir(root: &Path, binary_id: &str, address: u64) -> Result<PathBuf> {
    validate_digest(binary_id)?;
    crate::store::function_dir(root, binary_id, address)
}

fn validate_digest(digest: &str) -> Result<()> {
    ensure!(
        digest.len() == 64
            && digest
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)),
        "artifact identifiers must be lowercase hexadecimal SHA-256 digests"
    );
    Ok(())
}

fn content_path(directory: &Path, prefix: &str, digest: &str) -> PathBuf {
    directory.join(format!("{prefix}-{digest}.json"))
}

fn pack_path(directory: &Path, digest: &str) -> PathBuf {
    directory.join(format!("decompilation-{digest}.pack"))
}

fn decode_hashed_json<T: DeserializeOwned>(bytes: &[u8], digest: &str) -> Result<T> {
    ensure!(
        sha256_hex(bytes) == digest,
        "SHA-256 verification failed for semantic JSON {digest}"
    );
    serde_json::from_slice(bytes).with_context(|| format!("decoding semantic JSON {digest}"))
}

fn save_chunk(
    pack: &mut impl Write,
    bytes: &mut Vec<u8>,
    chunks: &mut Vec<LineChunk>,
    offset: usize,
    line_count: usize,
) -> Result<()> {
    bytes.push(b']');
    let max_bytes = if line_count == 1 {
        MAX_SINGLE_LINE_BYTES
    } else {
        MAX_CHUNK_BYTES
    };
    ensure!(
        bytes.len() <= max_bytes,
        "serialized artifact exceeds storage limit"
    );
    pack.write_all(bytes)?;
    let blob = SemanticBlob {
        sha256: sha256_hex(bytes.as_slice()),
        bytes: bytes.len() as u64,
        page_hashes: Vec::new(),
        derived: false,
        pack_offset: 0,
    };
    chunks.push(LineChunk {
        offset,
        line_count,
        blob,
    });
    bytes.clear();
    Ok(())
}

fn write_json_blob<T: Serialize>(pack: &mut impl Write, value: &T) -> Result<SemanticBlob> {
    encode_json_blob(pack, value, MAX_BLOB_BYTES, true)
}

thread_local! {
    // Reused per-worker buffer for streaming SHA-256 serialization of derived
    // documents and semantic manifests without per-function heap allocations.
    static DIGEST_SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn take_digest_scratch() -> Vec<u8> {
    let mut buf = DIGEST_SCRATCH.with(|slot| std::mem::take(&mut *slot.borrow_mut()));
    buf.clear();
    if buf.capacity() < DIGEST_BUFFER_BYTES {
        buf.reserve(DIGEST_BUFFER_BYTES);
    }
    buf
}

fn return_digest_scratch(mut buf: Vec<u8>) {
    buf.clear();
    if buf.capacity() <= DIGEST_BUFFER_BYTES * 4 {
        DIGEST_SCRATCH.with(|slot| *slot.borrow_mut() = buf);
    }
}

/// Buffered streaming writer into a `Sha256` with a strict byte bound and
/// thread-local scratch buffer reuse.
struct ScratchSha256Writer {
    hash: Sha256,
    buf: Vec<u8>,
    flushed_bytes: u64,
    limit: u64,
    /// Maximum `buf.len()` allowed before flushing or hitting `limit`.
    buf_limit: usize,
}

impl ScratchSha256Writer {
    fn new(limit: u64) -> Self {
        let buf_limit = DIGEST_BUFFER_BYTES.min(limit.min(usize::MAX as u64) as usize);
        Self {
            hash: Sha256::new(),
            buf: take_digest_scratch(),
            flushed_bytes: 0,
            limit,
            buf_limit,
        }
    }

    fn update_buf_limit(&mut self) {
        let remaining = self.limit.saturating_sub(self.flushed_bytes);
        self.buf_limit = DIGEST_BUFFER_BYTES.min(remaining.min(usize::MAX as u64) as usize);
    }

    fn flush_buf(&mut self) {
        if !self.buf.is_empty() {
            self.hash.update(&self.buf);
            self.flushed_bytes = self.flushed_bytes.saturating_add(self.buf.len() as u64);
            self.buf.clear();
            self.update_buf_limit();
        }
    }

    fn take_document_bytes(&mut self) -> u64 {
        self.flush_buf();
        let bytes = std::mem::take(&mut self.flushed_bytes);
        self.update_buf_limit();
        bytes
    }

    #[cold]
    #[inline(never)]
    fn write_slow(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.flush_buf();
        let next = self.flushed_bytes.saturating_add(bytes.len() as u64);
        if next > self.limit {
            return Err(io::Error::other(
                "serialized artifact exceeds storage limit",
            ));
        }
        if bytes.len() >= DIGEST_BUFFER_BYTES {
            self.hash.update(bytes);
            self.flushed_bytes = next;
            self.update_buf_limit();
        } else {
            self.buf.extend_from_slice(bytes);
        }
        Ok(())
    }

    fn finish(mut self) -> [u8; 32] {
        self.flush_buf();
        let digest = std::mem::take(&mut self.hash).finalize().into();
        let buf = std::mem::take(&mut self.buf);
        return_digest_scratch(buf);
        digest
    }
}

impl Drop for ScratchSha256Writer {
    fn drop(&mut self) {
        if self.buf.capacity() > 0 {
            let buf = std::mem::take(&mut self.buf);
            return_digest_scratch(buf);
        }
    }
}

impl Write for ScratchSha256Writer {
    #[inline]
    fn write_all(&mut self, bytes: &[u8]) -> io::Result<()> {
        if bytes.len() <= self.buf_limit - self.buf.len() {
            self.buf.extend_from_slice(bytes);
            return Ok(());
        }
        self.write_slow(bytes)
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.write_all(bytes)?;
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.flush_buf();
        Ok(())
    }
}

fn hash_manifest(manifest: &Manifest) -> Result<[u8; 32]> {
    let mut writer = ScratchSha256Writer::new(MAX_MANIFEST_BYTES as u64);
    serde_json::to_writer(&mut writer, manifest)?;
    Ok(writer.finish())
}

/// Hash derived documents in slot order while keeping each length bounded.
struct DerivedDocuments {
    writer: ScratchSha256Writer,
}

impl DerivedDocuments {
    fn new() -> Self {
        Self {
            writer: ScratchSha256Writer::new(MAX_BLOB_BYTES),
        }
    }

    fn add_callees(&mut self, encoded: &[u8]) {
        self.writer.flush_buf();
        self.writer.hash.update(encoded);
    }

    fn write<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<SemanticBlob> {
        serde_json::to_writer(&mut self.writer, value)?;
        // Count and hash all buffered bytes before resetting the next document's limit.
        let bytes = self.writer.take_document_bytes();
        ensure!(bytes > 0, "a derived document is empty");
        Ok(SemanticBlob {
            sha256: String::new(),
            bytes,
            page_hashes: Vec::new(),
            derived: true,
            pack_offset: 0,
        })
    }

    fn finish(self) -> String {
        encode_sha256_hex(&self.writer.finish())
    }
}

/// Compact binary encoding of a native semantic [`Manifest`] stored inside a
/// derived `batch_pack` entry (`FLAG_DERIVED`).
///
/// Rebuilding the [`Manifest`] and verifying the SHA-256 of its canonical JSON
/// against the entry's pinned `artifact_id` preserves byte-for-byte artifact
/// identity while replacing ~3 KiB of JSON per function with ~120 bytes of
/// binary data. Version 2 stores `graph_artifact_id` as 32 raw bytes (matching
/// `ZWDBAT04` `COLUMN_MANIFEST` derived IDs), encodes `library_types` in binary,
/// and allows omitting the 2-byte `b"[]"` diagnostics payload via
/// `FLAG_DIAGNOSTICS_OMITTED`. Version 1 remains fully readable.
mod compact_manifest {
    use anyhow::{Context, Result, bail, ensure};

    use super::{
        EMPTY_JSON_ARRAY_SHA256, LineChunk, MAX_DECOMPILATION_PAGE_LINES, MAX_LINES,
        MAX_MANIFEST_BYTES, Manifest, STORE_VERSION_V2, SemanticBlob, SemanticParts,
        UNFROZEN_PROFILES, encode_sha256_hex, hash_manifest, native_dependencies,
        validate_manifest,
    };
    use crate::analysis::{AnalysisStatus, BoundaryConfidence};
    use crate::decompile::confidence::Confidence;
    use crate::decompile::library_types::binary_codec as library_types_codec;
    use crate::decompile::{ConfidenceSummary, Coverage, DecompilationStatus};
    use crate::ssa::SsaStatus;

    const VERSION_V1: u8 = 1;
    const VERSION: u8 = 2;

    const FLAG_HAS_HIR: u16 = 1 << 0;
    const FLAG_HAS_CONFIDENCE: u16 = 1 << 1;
    const FLAG_HAS_DOCUMENTS_SHA256: u16 = 1 << 2;
    const FLAG_HAS_LINE_ENCODING: u16 = 1 << 3;
    const FLAG_HAS_GO_RECOVERY: u16 = 1 << 4;
    const FLAG_HAS_MACHO_CLEANUP: u16 = 1 << 5;
    const FLAG_HAS_CALLEES: u16 = 1 << 6;
    const FLAG_HAS_LIBRARY_TYPES: u16 = 1 << 7;
    const FLAG_EMPTY_DIAGNOSTICS: u16 = 1 << 8;
    const FLAG_IR_DERIVED: u16 = 1 << 9;
    const FLAG_SSA_DERIVED: u16 = 1 << 10;
    const FLAG_HIR_DERIVED: u16 = 1 << 11;
    const FLAG_CANONICAL_CHUNKS: u16 = 1 << 12;
    const FLAG_OUTPUT_LIMITED: u16 = 1 << 13;
    const FLAG_DIAGNOSTICS_OMITTED: u16 = 1 << 14;
    const ALL_FLAGS_V1: u16 = (1 << 14) - 1;
    const FLAG_IMPORT_BASES: u16 = 1 << 15;
    const ALL_FLAGS_V2: u16 = u16::MAX;

    fn push_varint(out: &mut Vec<u8>, mut value: u64) {
        loop {
            let byte = (value & 0x7f) as u8;
            value >>= 7;
            if value == 0 {
                out.push(byte);
                return;
            }
            out.push(byte | 0x80);
        }
    }

    fn parse_hex32(text: &str) -> Option<[u8; 32]> {
        let bytes = text.as_bytes();
        if bytes.len() != 64 {
            return None;
        }
        let nibble = |b: u8| match b {
            b'0'..=b'9' => Some(b - b'0'),
            b'a'..=b'f' => Some(b - b'a' + 10),
            _ => None,
        };
        let mut out = [0_u8; 32];
        for (slot, pair) in out.iter_mut().zip(bytes.chunks_exact(2)) {
            *slot = (nibble(pair[0])? << 4) | nibble(pair[1])?;
        }
        Some(out)
    }

    fn encode_blob(
        out: &mut Vec<u8>,
        blob: &SemanticBlob,
        allow_empty_hash: bool,
        omit_derived_len: bool,
    ) -> Option<()> {
        if !blob.page_hashes.is_empty() {
            return None;
        }
        if blob.derived {
            if !blob.sha256.is_empty() {
                return None;
            }
            if omit_derived_len {
                if blob.bytes != 0 {
                    return None;
                }
            } else {
                push_varint(out, blob.bytes);
            }
            return Some(());
        }
        if blob.sha256.is_empty() {
            if !allow_empty_hash {
                return None;
            }
            push_varint(out, blob.bytes);
            return Some(());
        }
        out.extend_from_slice(&parse_hex32(&blob.sha256)?);
        push_varint(out, blob.bytes);
        Some(())
    }

    fn canonical_chunks(line_count: usize, chunks: &[LineChunk]) -> bool {
        if line_count == 0 {
            return chunks.is_empty();
        }
        let expected_chunks = line_count.div_ceil(MAX_DECOMPILATION_PAGE_LINES);
        if chunks.len() != expected_chunks {
            return false;
        }
        for (index, chunk) in chunks.iter().enumerate() {
            let offset = index * MAX_DECOMPILATION_PAGE_LINES;
            let expected_len = (line_count - offset).min(MAX_DECOMPILATION_PAGE_LINES);
            if chunk.offset != offset || chunk.line_count != expected_len {
                return false;
            }
        }
        true
    }

    pub(super) fn can_encode_parts<S: serde::Serialize + ?Sized>(
        parts: &SemanticParts<'_, S>,
        pre_encoded_lt: Option<&[u8]>,
    ) -> bool {
        parts.derive
            && !UNFROZEN_PROFILES.contains(&parts.semantic_profile)
            && parts.go_recovery.is_none()
            && parts.macho_cleanup.is_none()
            && (parts.decomp.library_types.is_none() || pre_encoded_lt.is_some())
    }

    #[cfg(test)]
    pub(super) fn encode(manifest: &Manifest) -> Option<Vec<u8>> {
        encode_with_library_types(manifest, None)
    }

    pub(super) fn encode_with_library_types(
        manifest: &Manifest,
        pre_encoded_lt: Option<&[u8]>,
    ) -> Option<Vec<u8>> {
        if manifest.origins.is_some()
            || manifest.types.is_some()
            || manifest.names.is_some()
            || manifest.summary.is_some()
            || UNFROZEN_PROFILES.contains(&manifest.semantic_profile)
            || manifest.analyzer_version.len() > 128
            || manifest.dependencies != native_dependencies(manifest.semantic_profile)
        {
            return None;
        }
        let graph_id_raw = parse_hex32(&manifest.graph_artifact_id)?;
        if manifest.diagnostics.derived || !manifest.diagnostics.page_hashes.is_empty() {
            return None;
        }
        let empty_diagnostics = manifest.diagnostics.bytes == 2
            && manifest.diagnostics.sha256 == EMPTY_JSON_ARRAY_SHA256;
        if manifest.diagnostics_omitted_from_payload && !empty_diagnostics {
            return None;
        }
        let canonical = canonical_chunks(manifest.line_count, &manifest.chunks);

        let mut flags = 0_u16;
        if manifest.hir.is_some() {
            flags |= FLAG_HAS_HIR;
        }
        if let Some(conf) = &manifest.confidence {
            flags |= FLAG_HAS_CONFIDENCE;
            if conf.import_abi_table_bases != 0 {
                flags |= FLAG_IMPORT_BASES;
            }
        }
        if manifest.documents_sha256.is_some() {
            flags |= FLAG_HAS_DOCUMENTS_SHA256;
        }
        if manifest.line_encoding.is_some() {
            flags |= FLAG_HAS_LINE_ENCODING;
        }
        if manifest.go_recovery.is_some() {
            flags |= FLAG_HAS_GO_RECOVERY;
        }
        if manifest.macho_cleanup.is_some() {
            flags |= FLAG_HAS_MACHO_CLEANUP;
        }
        if manifest.callees.is_some() {
            flags |= FLAG_HAS_CALLEES;
        }
        if manifest.library_types.is_some() {
            flags |= FLAG_HAS_LIBRARY_TYPES;
        }
        if empty_diagnostics {
            flags |= FLAG_EMPTY_DIAGNOSTICS;
            if manifest.diagnostics_omitted_from_payload {
                flags |= FLAG_DIAGNOSTICS_OMITTED;
            }
        }
        if manifest.ir.derived {
            flags |= FLAG_IR_DERIVED;
        }
        if manifest.ssa.derived {
            flags |= FLAG_SSA_DERIVED;
        }
        if manifest.hir.as_ref().is_some_and(|blob| blob.derived) {
            flags |= FLAG_HIR_DERIVED;
        }
        if canonical {
            flags |= FLAG_CANONICAL_CHUNKS;
        }
        if manifest.coverage.output_limited {
            flags |= FLAG_OUTPUT_LIMITED;
        }

        let mut out = Vec::with_capacity(160 + manifest.chunks.len() * 36);
        out.push(VERSION);
        push_varint(&mut out, u64::from(flags));
        push_varint(&mut out, u64::from(manifest.store_version));
        out.push(manifest.analyzer_version.len() as u8);
        out.extend_from_slice(manifest.analyzer_version.as_bytes());
        push_varint(&mut out, u64::from(manifest.semantic_profile));
        push_varint(&mut out, u64::from(manifest.schema_version));
        push_varint(&mut out, u64::from(manifest.ir_schema_version));
        push_varint(&mut out, u64::from(manifest.ssa_schema_version));

        let status_byte = match manifest.status {
            DecompilationStatus::Complete => 0,
            DecompilationStatus::Partial => 1,
            DecompilationStatus::Unsupported => 2,
            DecompilationStatus::Failed => 3,
        } | match manifest.ir_status {
            AnalysisStatus::Complete => 0,
            AnalysisStatus::Partial => 1 << 2,
        } | match manifest.ssa_status {
            SsaStatus::Complete => 0,
            SsaStatus::Partial => 1 << 4,
            SsaStatus::Unsupported => 2 << 4,
            SsaStatus::Failed => 3 << 4,
        } | match manifest.boundary_confidence {
            BoundaryConfidence::Unknown => 0,
            BoundaryConfidence::Inferred => 1 << 6,
            BoundaryConfidence::Verified => 2 << 6,
        };
        out.push(status_byte);
        // 32 raw bytes match the adjacent Kind::Graph derived entry in ZWDBAT04.
        out.extend_from_slice(&graph_id_raw);

        let cov = &manifest.coverage;
        push_varint(&mut out, cov.blocks as u64);
        push_varint(&mut out, cov.recorded_instructions as u64);
        push_varint(&mut out, cov.rendered_instructions as u64);
        push_varint(&mut out, cov.rendered_exact as u64);
        push_varint(&mut out, cov.rendered_partial as u64);
        push_varint(&mut out, cov.rendered_opaque as u64);
        push_varint(&mut out, cov.structured_diamonds as u64);
        push_varint(&mut out, cov.structured_loops as u64);
        push_varint(&mut out, cov.stack_accesses as u64);

        push_varint(&mut out, manifest.line_count as u64);
        push_varint(&mut out, manifest.unknown_count as u64);
        push_varint(&mut out, manifest.omitted_unknowns as u64);

        let omit_derived_len = manifest.store_version == STORE_VERSION_V2;
        encode_blob(&mut out, &manifest.ir, false, omit_derived_len)?;
        encode_blob(&mut out, &manifest.ssa, false, omit_derived_len)?;
        if !empty_diagnostics {
            encode_blob(&mut out, &manifest.diagnostics, false, false)?;
        }

        push_varint(&mut out, manifest.chunks.len() as u64);
        for chunk in &manifest.chunks {
            if chunk.blob.derived {
                return None;
            }
            if !canonical {
                push_varint(&mut out, chunk.offset as u64);
                push_varint(&mut out, chunk.line_count as u64);
            }
            encode_blob(&mut out, &chunk.blob, false, false)?;
        }

        if let Some(hir) = &manifest.hir {
            encode_blob(&mut out, hir, false, omit_derived_len)?;
        }
        if let Some(conf) = &manifest.confidence {
            if conf.import_abi_table_bases != 0 {
                push_varint(&mut out, u64::from(conf.import_abi_table_bases));
            }
            push_varint(&mut out, u64::from(conf.abi_assumed_calls));
            push_varint(&mut out, u64::from(conf.prototype_calls));
            push_varint(&mut out, u64::from(conf.documented_arc_signature_calls));
            push_varint(&mut out, u64::from(conf.summary_calls));
            push_varint(&mut out, u64::from(conf.heuristic_arity_calls));
            push_varint(&mut out, u64::from(conf.alias_assumptions));
            push_varint(&mut out, u64::from(conf.live_unknown_values));
            push_varint(&mut out, u64::from(conf.unstructured_edges));
            out.push(match conf.min {
                Confidence::Low => 0,
                Confidence::Medium => 1,
                Confidence::High => 2,
            });
        }
        if let Some(doc_hash) = &manifest.documents_sha256 {
            out.extend_from_slice(&parse_hex32(doc_hash)?);
        }
        if let Some(encoding) = manifest.line_encoding {
            push_varint(&mut out, u64::from(encoding));
        }
        if let Some(go_recovery) = &manifest.go_recovery {
            if go_recovery.derived {
                return None;
            }
            encode_blob(&mut out, go_recovery, false, false)?;
        }
        if let Some(macho_cleanup) = &manifest.macho_cleanup {
            if macho_cleanup.derived {
                return None;
            }
            encode_blob(&mut out, macho_cleanup, false, false)?;
        }
        if let Some(callees) = &manifest.callees {
            if callees.derived {
                return None;
            }
            if omit_derived_len {
                if callees.sha256.is_empty() {
                    return None;
                }
                encode_blob(&mut out, callees, false, false)?;
            } else {
                if !callees.sha256.is_empty() {
                    return None;
                }
                encode_blob(&mut out, callees, true, false)?;
            }
        }
        if let Some(library_types) = &manifest.library_types {
            if let Some(encoded) = pre_encoded_lt {
                if encoded.len() > MAX_MANIFEST_BYTES {
                    return None;
                }
                push_varint(&mut out, encoded.len() as u64);
                out.extend_from_slice(encoded);
            } else {
                let mut encoded = Vec::new();
                library_types_codec::encode_library_types(library_types, &mut encoded);
                if encoded.len() > MAX_MANIFEST_BYTES {
                    return None;
                }
                push_varint(&mut out, encoded.len() as u64);
                out.extend_from_slice(&encoded);
            }
        }
        Some(out)
    }

    struct Cursor<'a>(&'a [u8]);

    impl<'a> Cursor<'a> {
        fn take(&mut self, count: usize) -> Result<&'a [u8]> {
            ensure!(
                self.0.len() >= count,
                "compact semantic manifest is truncated"
            );
            let (head, tail) = self.0.split_at(count);
            self.0 = tail;
            Ok(head)
        }

        fn byte(&mut self) -> Result<u8> {
            Ok(self.take(1)?[0])
        }

        fn varint(&mut self) -> Result<u64> {
            let mut value = 0_u64;
            for shift in (0..64).step_by(7) {
                let byte = self.byte()?;
                let bits = u64::from(byte & 0x7f);
                ensure!(
                    shift < 63 || bits <= 1,
                    "compact semantic manifest varint overflows"
                );
                value |= bits << shift;
                if byte & 0x80 == 0 {
                    ensure!(
                        byte != 0 || shift == 0,
                        "compact semantic manifest varint is not minimal"
                    );
                    return Ok(value);
                }
            }
            bail!("compact semantic manifest varint is too long")
        }

        fn varint_u32(&mut self) -> Result<u32> {
            u32::try_from(self.varint()?).context("compact semantic manifest u32 overflow")
        }

        fn varint_usize(&mut self) -> Result<usize> {
            usize::try_from(self.varint()?).context("compact semantic manifest usize overflow")
        }

        fn hash32(&mut self) -> Result<String> {
            let raw: [u8; 32] = self.take(32)?.try_into().expect("32-byte digest");
            Ok(encode_sha256_hex(&raw))
        }

        fn blob(&mut self, derived: bool, omit_derived_len: bool) -> Result<SemanticBlob> {
            let sha256 = if derived {
                String::new()
            } else {
                self.hash32()?
            };
            let bytes = if derived && omit_derived_len {
                0
            } else {
                self.varint()?
            };
            Ok(SemanticBlob {
                sha256,
                bytes,
                page_hashes: Vec::new(),
                derived,
                pack_offset: 0,
            })
        }
    }

    pub(super) fn decode(
        recipe: &[u8],
        binary_id: &str,
        address: u64,
        artifact_id: &str,
    ) -> Result<Manifest> {
        let mut cursor = Cursor(recipe);
        let version = cursor.byte()?;
        let allowed_flags = match version {
            VERSION_V1 => ALL_FLAGS_V1,
            VERSION => ALL_FLAGS_V2,
            _ => bail!("unsupported compact semantic manifest version"),
        };
        let flags_raw = cursor.varint()?;
        ensure!(
            flags_raw <= u64::from(allowed_flags),
            "compact semantic manifest has unknown flags"
        );
        let flags = flags_raw as u16;
        ensure!(
            flags & FLAG_HIR_DERIVED == 0 || flags & FLAG_HAS_HIR != 0,
            "compact semantic manifest marks absent HIR as derived"
        );
        ensure!(
            flags & FLAG_DIAGNOSTICS_OMITTED == 0 || flags & FLAG_EMPTY_DIAGNOSTICS != 0,
            "compact semantic manifest omits non-empty diagnostics"
        );
        let store_version = cursor.varint_u32()?;
        let version_len = usize::from(cursor.byte()?);
        ensure!(
            version_len <= 128,
            "compact semantic manifest analyzer version is too long"
        );
        let analyzer_version = std::str::from_utf8(cursor.take(version_len)?)
            .context("compact semantic manifest analyzer version is not UTF-8")?
            .to_owned();
        let semantic_profile = cursor.varint()?;
        let schema_version = cursor.varint_u32()?;
        let ir_schema_version = cursor.varint_u32()?;
        let ssa_schema_version = cursor.varint_u32()?;

        let status_byte = cursor.byte()?;
        let status = match status_byte & 3 {
            0 => DecompilationStatus::Complete,
            1 => DecompilationStatus::Partial,
            2 => DecompilationStatus::Unsupported,
            _ => DecompilationStatus::Failed,
        };
        let ir_status = match (status_byte >> 2) & 3 {
            0 => AnalysisStatus::Complete,
            1 => AnalysisStatus::Partial,
            _ => bail!("invalid compact semantic manifest IR status"),
        };
        let ssa_status = match (status_byte >> 4) & 3 {
            0 => SsaStatus::Complete,
            1 => SsaStatus::Partial,
            2 => SsaStatus::Unsupported,
            _ => SsaStatus::Failed,
        };
        let boundary_confidence = match (status_byte >> 6) & 3 {
            0 => BoundaryConfidence::Unknown,
            1 => BoundaryConfidence::Inferred,
            2 => BoundaryConfidence::Verified,
            _ => bail!("invalid compact semantic manifest boundary confidence"),
        };

        let graph_artifact_id = if version == VERSION_V1 {
            let id = std::str::from_utf8(cursor.take(64)?)
                .context("compact semantic manifest graph ID is not UTF-8")?
                .to_owned();
            super::validate_digest(&id)?;
            id
        } else {
            cursor.hash32()?
        };

        let coverage = Coverage {
            blocks: cursor.varint_usize()?,
            recorded_instructions: cursor.varint_usize()?,
            rendered_instructions: cursor.varint_usize()?,
            rendered_exact: cursor.varint_usize()?,
            rendered_partial: cursor.varint_usize()?,
            rendered_opaque: cursor.varint_usize()?,
            structured_diamonds: cursor.varint_usize()?,
            structured_loops: cursor.varint_usize()?,
            stack_accesses: cursor.varint_usize()?,
            output_limited: flags & FLAG_OUTPUT_LIMITED != 0,
        };

        let line_count = cursor.varint_usize()?;
        let unknown_count = cursor.varint_usize()?;
        let omitted_unknowns = cursor.varint_usize()?;

        let omit_derived_len = store_version == STORE_VERSION_V2;
        let ir = cursor.blob(flags & FLAG_IR_DERIVED != 0, omit_derived_len)?;
        let ssa = cursor.blob(flags & FLAG_SSA_DERIVED != 0, omit_derived_len)?;
        let diagnostics = if flags & FLAG_EMPTY_DIAGNOSTICS != 0 {
            SemanticBlob {
                sha256: EMPTY_JSON_ARRAY_SHA256.to_owned(),
                bytes: 2,
                page_hashes: Vec::new(),
                derived: false,
                pack_offset: 0,
            }
        } else {
            cursor.blob(false, false)?
        };

        let chunk_count = cursor.varint_usize()?;
        ensure!(
            chunk_count <= MAX_LINES && cursor.0.len() / 33 >= chunk_count,
            "compact semantic manifest chunk count exceeds bounds"
        );
        let canonical = flags & FLAG_CANONICAL_CHUNKS != 0;
        let mut chunks = Vec::new();
        chunks
            .try_reserve_exact(chunk_count)
            .context("allocating compact semantic manifest chunks")?;
        for index in 0..chunk_count {
            let (offset, count) = if canonical {
                let offset = index * MAX_DECOMPILATION_PAGE_LINES;
                ensure!(
                    offset < line_count,
                    "compact semantic manifest canonical chunk exceeds line count"
                );
                let count = (line_count - offset).min(MAX_DECOMPILATION_PAGE_LINES);
                (offset, count)
            } else {
                (cursor.varint_usize()?, cursor.varint_usize()?)
            };
            let blob = cursor.blob(false, false)?;
            chunks.push(LineChunk {
                offset,
                line_count: count,
                blob,
            });
        }

        let hir = if flags & FLAG_HAS_HIR != 0 {
            Some(cursor.blob(flags & FLAG_HIR_DERIVED != 0, omit_derived_len)?)
        } else {
            None
        };
        let import_abi_table_bases = if flags & FLAG_IMPORT_BASES != 0 {
            let count = cursor.varint_u32()?;
            ensure!(
                count > 0
                    && flags & FLAG_HAS_CONFIDENCE != 0
                    && status != DecompilationStatus::Complete
                    && crate::decompile::profile::profile(semantic_profile)
                        .is_some_and(|p| p.has_strict_tables()),
                "invalid import ABI table count"
            );
            count
        } else {
            0
        };
        let confidence = if flags & FLAG_HAS_CONFIDENCE != 0 {
            Some(ConfidenceSummary {
                import_abi_table_bases,
                abi_assumed_calls: cursor.varint_u32()?,
                prototype_calls: cursor.varint_u32()?,
                documented_arc_signature_calls: cursor.varint_u32()?,
                summary_calls: cursor.varint_u32()?,
                heuristic_arity_calls: cursor.varint_u32()?,
                alias_assumptions: cursor.varint_u32()?,
                live_unknown_values: cursor.varint_u32()?,
                unstructured_edges: cursor.varint_u32()?,
                min: match cursor.byte()? {
                    0 => Confidence::Low,
                    1 => Confidence::Medium,
                    2 => Confidence::High,
                    _ => bail!("invalid compact semantic manifest confidence level"),
                },
            })
        } else {
            None
        };
        let documents_sha256 = if flags & FLAG_HAS_DOCUMENTS_SHA256 != 0 {
            Some(cursor.hash32()?)
        } else {
            None
        };
        let line_encoding = if flags & FLAG_HAS_LINE_ENCODING != 0 {
            Some(cursor.varint_u32()?)
        } else {
            None
        };
        let go_recovery = if flags & FLAG_HAS_GO_RECOVERY != 0 {
            Some(cursor.blob(false, false)?)
        } else {
            None
        };
        let macho_cleanup = if flags & FLAG_HAS_MACHO_CLEANUP != 0 {
            Some(cursor.blob(false, false)?)
        } else {
            None
        };
        let callees = if flags & FLAG_HAS_CALLEES != 0 {
            if omit_derived_len {
                Some(cursor.blob(false, false)?)
            } else {
                Some(SemanticBlob {
                    sha256: String::new(),
                    bytes: cursor.varint()?,
                    page_hashes: Vec::new(),
                    derived: false,
                    pack_offset: 0,
                })
            }
        } else {
            None
        };
        let library_types = if flags & FLAG_HAS_LIBRARY_TYPES != 0 {
            let len = cursor.varint_usize()?;
            ensure!(
                len <= MAX_MANIFEST_BYTES,
                "compact semantic manifest library types exceed limit"
            );
            let raw = cursor.take(len)?;
            Some(if version == VERSION_V1 {
                serde_json::from_slice(raw)
                    .context("decoding compact semantic manifest library types")?
            } else {
                library_types_codec::decode_library_types(raw)
                    .context("decoding compact semantic manifest binary library types")?
            })
        } else {
            None
        };
        ensure!(
            cursor.0.is_empty(),
            "compact semantic manifest has trailing bytes"
        );

        let mut manifest = Manifest {
            store_version,
            analyzer_version,
            semantic_profile,
            binary_id: binary_id.to_owned(),
            address,
            graph_artifact_id,
            schema_version,
            ir_schema_version,
            ssa_schema_version,
            status,
            ir_status,
            ssa_status,
            boundary_confidence,
            coverage,
            line_count,
            unknown_count,
            omitted_unknowns,
            ir,
            ssa,
            diagnostics,
            chunks,
            hir,
            origins: None,
            types: None,
            names: None,
            summary: None,
            dependencies: native_dependencies(semantic_profile),
            confidence,
            documents_sha256,
            line_encoding,
            go_recovery,
            macho_cleanup,
            callees,
            library_types,
            diagnostics_omitted_from_payload: flags & FLAG_DIAGNOSTICS_OMITTED != 0,
        };
        let mut actual = encode_sha256_hex(&hash_manifest(&manifest)?);
        // The recorded-answers variant wrote its bit-52 artifacts under another
        // callee digest than the profile has now: the one its recorded
        // answers took (`callees::recorded_answers_digest_on_float_results`).
        // Such an artifact proves that digest by its identifier.
        if actual != artifact_id
            && let Some(digest) = crate::decompile::profile::profile(semantic_profile)
                .and_then(crate::decompile::callees::recorded_answers_digest_on_float_results)
        {
            manifest.dependencies = Some(std::collections::BTreeMap::from([(
                super::CALLEE_SOURCES.to_owned(),
                digest.to_owned(),
            )]));
            actual = encode_sha256_hex(&hash_manifest(&manifest)?);
        }
        ensure!(
            actual == artifact_id,
            "SHA-256 verification failed for semantic manifest {artifact_id}"
        );
        validate_manifest(&manifest, binary_id, address)?;
        Ok(manifest)
    }
}

/// Prove that the old JSON sizing pass would cut every compact chunk only
/// at the line limit. A failed bound leaves all byte cuts to that same pass.
fn compact_chunks_are_line_limited(lines: &[SourceLine]) -> bool {
    // Field names, punctuation and the two source-span integers together
    // take at most 128 bytes per line. JSON can escape a string byte into
    // at most six. Each stack record fits 160 and each numeric token tuple
    // fits 96 bytes, including its comma in the array.
    const LINE_OVERHEAD: usize = 128;
    const STACK_ACCESS_BYTES: usize = 160;
    const TOKEN_BYTES: usize = 96;
    for chunk in lines.chunks(MAX_DECOMPILATION_PAGE_LINES) {
        let mut bytes = 1usize;
        for SourceLine {
            text,
            source,
            call_sites,
            stack_accesses,
            tokens,
        } in chunk
        {
            let source_bytes = source.as_ref().map_or(
                0,
                |crate::decompile::SourceSpan {
                     address: _,
                     size: _,
                     bytes,
                 }| bytes.len(),
            );
            let line = LINE_OVERHEAD
                .saturating_add(text.len().saturating_add(source_bytes).saturating_mul(6))
                .saturating_add(stack_accesses.len().saturating_mul(STACK_ACCESS_BYTES))
                .saturating_add(tokens.len().saturating_mul(TOKEN_BYTES))
                .saturating_add(call_sites.iter().fold(0usize, |total, site| {
                    total.saturating_add(128 + site.source.bytes.len().saturating_mul(6))
                }));
            // The JSON sizing loop charges one delimiter per line and a
            // closing bracket when deciding whether another line fits.
            bytes = bytes.saturating_add(line.saturating_add(1));
            if bytes > MAX_CHUNK_BYTES {
                return false;
            }
        }
    }
    true
}

/// Store lines in the compact encoding, each part under its column.
fn save_compact_chunk(
    pack: &mut impl PackSink,
    lines: &[SourceLine],
    chunks: &mut Vec<LineChunk>,
    offset: usize,
    omit_tokens: bool,
) -> Result<()> {
    let parts = if omit_tokens {
        line_codec::encode_without_tokens(lines)?
    } else {
        line_codec::encode(lines)?
    };
    let mut hasher = Sha256::new();
    let mut bytes = 0_u64;
    for (part, column) in parts.into_iter().zip(line_codec::COLUMNS) {
        hasher.update(&part);
        bytes += part.len() as u64;
        pack.write_owned_column(column, part)?;
    }
    let max_bytes = if lines.len() == 1 {
        MAX_SINGLE_LINE_BYTES as u64
    } else {
        MAX_CHUNK_BYTES as u64
    };
    ensure!(
        bytes <= max_bytes,
        "serialized artifact exceeds storage limit"
    );
    chunks.push(LineChunk {
        offset,
        line_count: lines.len(),
        blob: SemanticBlob {
            sha256: encode_sha256_hex(&hasher.finalize()),
            bytes,
            page_hashes: Vec::new(),
            derived: false,
            pack_offset: 0,
        },
    });
    Ok(())
}

#[derive(Default)]
struct PageHashes {
    hashes: Vec<String>,
    page_digest: Sha256,
    used: usize,
}

impl PageHashes {
    fn finish_page(&mut self) {
        let digest = std::mem::take(&mut self.page_digest).finalize();
        self.hashes.push(encode_sha256_hex(&digest));
        self.used = 0;
    }

    fn update(&mut self, mut input: &[u8]) {
        while !input.is_empty() {
            let count = input.len().min(DOCUMENT_STORAGE_PAGE_BYTES - self.used);
            self.page_digest.update(&input[..count]);
            self.used += count;
            input = &input[count..];
            if self.used == DOCUMENT_STORAGE_PAGE_BYTES {
                self.finish_page();
            }
        }
    }
}

struct LimitedWriter<W> {
    inner: W,
    bytes: u64,
    limit: u64,
}

impl<W: Write> LimitedWriter<W> {
    fn new(inner: W, limit: u64) -> Self {
        Self {
            inner,
            bytes: 0,
            limit,
        }
    }
}

impl<W: Write> Write for LimitedWriter<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() as u64 > self.limit - self.bytes {
            return Err(io::Error::other(
                "serialized artifact exceeds storage limit",
            ));
        }
        let written = self.inner.write(bytes)?;
        self.bytes += written as u64;
        Ok(written)
    }

    /// The serializer writes every token through this: one limit check
    /// per call instead of one per partial write.
    fn write_all(&mut self, bytes: &[u8]) -> io::Result<()> {
        if bytes.len() as u64 > self.limit - self.bytes {
            return Err(io::Error::other(
                "serialized artifact exceeds storage limit",
            ));
        }
        self.inner.write_all(bytes)?;
        self.bytes += bytes.len() as u64;
        Ok(())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

struct HashingWriter<W> {
    target: W,
    hasher: Sha256,
    index: Option<PageHashes>,
}

impl<W: Write> Write for HashingWriter<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let written = self.target.write(bytes)?;
        let written_bytes = &bytes[..written];
        self.hasher.update(written_bytes);
        if let Some(index) = &mut self.index {
            index.update(written_bytes);
        }
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.target.flush()
    }
}

struct TempFile(PathBuf);

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = io_stats::timed(Op::Remove, || fs::remove_file(&self.0));
    }
}

fn temporary_path(directory: &Path) -> Result<PathBuf> {
    let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let serial = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
    Ok(directory.join(format!(
        ".semantics-{}-{now}-{serial}.tmp",
        std::process::id()
    )))
}

fn temporary_file(directory: &Path) -> Result<(TempFile, File)> {
    let path = temporary_path(directory)?;
    #[cfg(windows)]
    let file = io_stats::timed(Op::Create, || {
        crate::windows_path_trust::windows_profile::create_private_generated_file(&path)
    })?;
    #[cfg(not(windows))]
    let file = io_stats::timed(Op::Create, || {
        crate::store::private_file_options().open(&path)
    })?;
    Ok((TempFile(path), file))
}

fn encode_json_blob<T: Serialize>(
    pack: &mut impl Write,
    value: &T,
    limit: u64,
    index_pages: bool,
) -> Result<SemanticBlob> {
    let output = HashingWriter {
        target: LimitedWriter::new(pack, limit),
        hasher: Sha256::new(),
        index: index_pages.then(PageHashes::default),
    };
    let capacity = if index_pages {
        MAX_SEMANTIC_PAGE_BYTES
    } else {
        8 * 1024
    };
    // Batch serializer fragments before counting bytes or updating the digests.
    let mut writer = BufWriter::with_capacity(capacity, output);
    serde_json::to_writer(&mut writer, value)?;
    let output = writer.into_inner().map_err(|error| error.into_error())?;
    let page_hashes = output.index.map_or_else(Vec::new, |mut index| {
        if index.used > 0 {
            index.finish_page();
        }
        index.hashes
    });
    Ok(SemanticBlob {
        sha256: encode_sha256_hex(&output.hasher.finalize()),
        bytes: output.target.bytes,
        page_hashes,
        derived: false,
        pack_offset: 0,
    })
}

#[cfg(unix)]
fn sync_directory(directory: &Path) -> Result<()> {
    io_stats::timed(Op::DirSync, || {
        File::open(directory).and_then(|directory| directory.sync_all())
    })?;
    Ok(())
}

#[cfg(not(unix))]
fn sync_directory(_directory: &Path) -> Result<()> {
    Ok(())
}

/// The answers one pipeline run received from its callee source.
///
/// Call recovery asks for the names and prototypes of callees through
/// [`CalleeSource`]. A sweep answers from the tables of the pinned binary,
/// which a reader of a stored artifact may no longer have: the input and its
/// snapshot can be gone. The sweep therefore records every answer that named
/// something, and a reader that derives a document replays them. The
/// pipeline is deterministic, so the replayed run asks the same questions; a
/// question the log does not hold was answered with nothing.
///
/// Encoding (LEB128 varints, strings as length and UTF-8 bytes):
///
/// ```text
/// version          3
/// function names   count; per name: address as a zigzag delta from the
///                  previous one (the first from the function entry), name
/// slot names       the same, for pointer slots
/// starts           count; per start: address delta, what starts there
///                  (0 a function, 1 a Go function, 2 a split-off fragment;
///                  3, profile bit 61 only, no start of a name but one the
///                  image's unwind table declares)
/// objc selectors   as the names, for Objective-C selector-reference slots
/// objc classes     as the names, for Objective-C class-reference slots
/// address protos   count; per prototype: address delta, parameters,
///                  variadic, database row
/// slot protos      the same, for pointer slots
/// import protos    count; per prototype: library, name presence and name,
///                  ordinal presence and ordinal, parameters, variadic, row
/// argument reads   count; per function: address delta, mask of the
///                  argument registers it reads
/// ```
mod callee_log {
    use std::cell::RefCell;
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::Arc;

    use anyhow::{Context, Result, bail, ensure};

    use crate::decompile::callee_reads::CalleeArity;
    use crate::decompile::calls::{
        Callee, CalleeSource, MsvcX64Helper, ObjcArcRegister, Pe32ImportThunk, Prototype, Start,
    };
    use crate::decompile::library_types::BodySignature;
    use crate::decompile::literals::{ImportPointer, LiteralSource, StringWindow};
    use crate::decompile::names::AddressName;
    use crate::decompile::pair_results::SecondResult;
    use crate::decompile::return_uses::UnreadResult;
    use crate::ir::CallConvention;

    /// Version 2 added the starts (`CalleeSource::start`), version 3 the
    /// Objective-C selector and class references
    /// (`CalleeSource::objc_selector`, `CalleeSource::objc_class_ref`),
    /// version 4 the argument reads (`CalleeSource::argument_reads`),
    /// followed by an optional section of inferred names
    /// (`CalleeSource::inferred_name`), present only when not empty. An
    /// older log lacks answers its run did not ask for and is refused; a
    /// log of another version comes from another build (`other_version`),
    /// whose artifact the reader reports as stale.
    const VERSION: u8 = 4;
    // Logs that actually answer the new query use version 5. Historical
    // logs retain version 4 and their exact byte representation.
    const DARWIN_STACK_CHECK_VERSION: u8 = 5;
    // Logs that record `CalleeSource::callee_arity` answers use version 6
    // (or 7 when paired with Darwin stack-check answers), so older builds
    // report `other_version` / stale instead of failing on trailing bytes.
    const CALLEE_ARITY_VERSION: u8 = 6;
    const DARWIN_STACK_CHECK_ARITY_VERSION: u8 = 7;
    // Logs that record `body_signatures` or `unread_results` in binary
    // encoding (instead of JSON) use version 8 (or 9 with Darwin stack-check).
    const BINARY_SIG_VERSION: u8 = 8;
    const DARWIN_STACK_CHECK_BINARY_SIG_VERSION: u8 = 9;
    // Logs that also record render-layer answers (`function_start`,
    // `address_name`, `constant_literals`) for offline Semantic Store v2 token
    // replay use version 10 (or 11 with Darwin stack-check).
    const RENDER_ANSWERS_VERSION: u8 = 10;
    const DARWIN_STACK_CHECK_RENDER_ANSWERS_VERSION: u8 = 11;
    // Logs that hold an answer section added after version 10 (the
    // Microsoft x64 run-time routines, the PE32 import thunks, the import
    // pointers and read-only values of the use-types layer) use version 12
    // (or 13 with Darwin stack-check answers): the version-10 layout, in
    // which the render section is optional. A build that knows none of
    // those sections reports such a log as another version's
    // (`other_version`). Logs of versions 6 to 11 that hold the routines or
    // the thunks, written before version 12, stay readable.
    const LATE_SECTIONS_VERSION: u8 = 12;
    const DARWIN_STACK_CHECK_LATE_SECTIONS_VERSION: u8 = 13;
    // Logs that hold a shown-arity answer (`CalleeSource::shown_arity`, the
    // shown-arity layer) use version 14 (or 15 with Darwin stack-check
    // answers): the version-12 layout, whose arity table also takes the
    // shown-arity tags (`shown_arity_tag`). A build that knows none of them
    // reports such a log as another version's (`other_version`).
    const SHOWN_ARITY_VERSION: u8 = 14;
    const DARWIN_STACK_CHECK_SHOWN_ARITY_VERSION: u8 = 15;
    // Logs that hold a proved callee-preserved register mask
    // (`CalleeSource::callee_preserved`, profile bit 57) use version 16 (or 17
    // with Darwin stack-check answers): the version-14 layout with the
    // optional `callee_preserved` section appended to `Extension`.
    const CALLEE_PRESERVED_VERSION: u8 = 16;
    const DARWIN_STACK_CHECK_CALLEE_PRESERVED_VERSION: u8 = 17;
    // Sections after preserved masks hold second-register and closed-body answers.
    const CALL_EVIDENCE_VERSION: u8 = 18;
    const DARWIN_STACK_CHECK_CALL_EVIDENCE_VERSION: u8 = 19;
    const IMPORT_STUBS_VERSION: u8 = 20;
    const DARWIN_STACK_CHECK_IMPORT_STUBS_VERSION: u8 = 21;
    // Same layout. The arity table distinguishes Go input areas from
    // register reads of the same callee under the same ABI.
    const GO_INPUTS_VERSION: u8 = 22;
    const DARWIN_STACK_CHECK_GO_INPUTS_VERSION: u8 = 23;
    const GO_AMD64_INPUTS: u8 = 41;
    const GO_ARM64_INPUTS: u8 = 42;
    const GO_SPILLS_VERSION: u8 = 24;
    const DARWIN_STACK_CHECK_GO_SPILLS_VERSION: u8 = 25;
    const GO_AMD64_SPILLS: u8 = 43;
    const GO_AREA_VERSION: u8 = 26;
    const DARWIN_STACK_CHECK_GO_AREA_VERSION: u8 = 27;
    const GO_AMD64_AREA: u8 = 44;
    const GO_GROUPS_VERSION: u8 = 28;
    const DARWIN_STACK_CHECK_GO_GROUPS_VERSION: u8 = 29;
    const GO_AMD64_GROUPS: u8 = 45;
    const GO_FRAME_VERSION: u8 = 30;
    const DARWIN_STACK_CHECK_GO_FRAME_VERSION: u8 = 31;
    const GO_AMD64_FRAME: u8 = 46;
    const MAX_CONVENTION_TAG: u8 = 35;
    /// The last shown-arity tag (`shown_arity_tag`).
    const MAX_SHOWN_ARITY_TAG: u8 = 38;
    /// Maximum reconstructed `StringWindow` length (`literals::MAX_STRING_BYTES + 2` is 4098).
    const MAX_STRING_WINDOW_LEN: u32 = 8192;

    /// Stable 6-bit wire tag (`1..=35`, with `0` reserved for legacy untagged
    /// logs) so `callee_arities` keeps answers separate when multiple calling
    /// conventions coexist in one image (for example Go and SysV, or i386
    /// fastcall and thiscall).
    fn convention_tag(convention: CallConvention) -> u8 {
        match convention {
            CallConvention::SysvAmd64 => 1,
            CallConvention::MicrosoftX64 => 2,
            CallConvention::Aapcs64 => 3,
            CallConvention::MipsO32 => 4,
            CallConvention::RiscvLp64 => 5,
            CallConvention::Ppc64ElfV2 => 6,
            CallConvention::Ppc64ElfV1 => 7,
            CallConvention::Ppc32Sysv => 8,
            CallConvention::Sparc32 => 9,
            CallConvention::Sparc64 => 10,
            CallConvention::AvrGcc => 11,
            CallConvention::XtensaCall0 => 12,
            CallConvention::XtensaWindowed => 13,
            CallConvention::XtensaCall4 => 14,
            CallConvention::XtensaCall8 => 15,
            CallConvention::XtensaCall12 => 16,
            CallConvention::Mips32O32 => 17,
            CallConvention::Mips32O32Be => 18,
            CallConvention::MipsN32 => 19,
            CallConvention::MipsN32Be => 20,
            CallConvention::MipsN64 => 21,
            CallConvention::MipsN64Be => 22,
            CallConvention::GoInternalAmd64 => 23,
            CallConvention::GoInternalArm64 => 24,
            CallConvention::GoStackI386 => 25,
            CallConvention::GoUnresolved => 26,
            CallConvention::GoMorestackAmd64 => 27,
            CallConvention::GoMorestackArm64 => 28,
            CallConvention::GoWriteBarrierAmd64 => 29,
            CallConvention::GoWriteBarrierArm64 => 30,
            CallConvention::Aapcs32 => 39,
            CallConvention::Aapcs32Vfp => 40,
            CallConvention::I386(call) => match call.kind {
                crate::ir::I386Kind::Cdecl => 31,
                crate::ir::I386Kind::Stdcall => 32,
                crate::ir::I386Kind::Fastcall => 33,
                crate::ir::I386Kind::Thiscall => 34,
                crate::ir::I386Kind::StackProbe => 35,
            },
        }
    }

    /// The arity-table tag of a shown-arity answer under `convention`
    /// (36 to 38 for C, 41 and 42 for Go input metadata).
    fn shown_arity_tag(convention: CallConvention) -> Option<u8> {
        match convention {
            CallConvention::SysvAmd64 => Some(36),
            CallConvention::MicrosoftX64 => Some(37),
            CallConvention::Aapcs64 => Some(38),
            CallConvention::GoInternalAmd64 => Some(GO_AMD64_INPUTS),
            CallConvention::GoInternalArm64 => Some(GO_ARM64_INPUTS),
            _ => None,
        }
    }

    /// Whether `bytes` is a callee log of another version than this
    /// build's.
    pub(crate) fn other_version(bytes: &[u8]) -> bool {
        bytes.first().is_some_and(|&version| {
            !matches!(
                version,
                VERSION
                    | DARWIN_STACK_CHECK_VERSION
                    | CALLEE_ARITY_VERSION
                    | DARWIN_STACK_CHECK_ARITY_VERSION
                    | BINARY_SIG_VERSION
                    | DARWIN_STACK_CHECK_BINARY_SIG_VERSION
                    | RENDER_ANSWERS_VERSION
                    | DARWIN_STACK_CHECK_RENDER_ANSWERS_VERSION
                    | LATE_SECTIONS_VERSION
                    | DARWIN_STACK_CHECK_LATE_SECTIONS_VERSION
                    | SHOWN_ARITY_VERSION
                    | DARWIN_STACK_CHECK_SHOWN_ARITY_VERSION
                    | CALLEE_PRESERVED_VERSION
                    | DARWIN_STACK_CHECK_CALLEE_PRESERVED_VERSION
                    | CALL_EVIDENCE_VERSION
                    | DARWIN_STACK_CHECK_CALL_EVIDENCE_VERSION
                    | IMPORT_STUBS_VERSION
                    | DARWIN_STACK_CHECK_IMPORT_STUBS_VERSION
                    | GO_INPUTS_VERSION
                    | DARWIN_STACK_CHECK_GO_INPUTS_VERSION
                    | GO_SPILLS_VERSION
                    | DARWIN_STACK_CHECK_GO_SPILLS_VERSION
                    | GO_AREA_VERSION
                    | DARWIN_STACK_CHECK_GO_AREA_VERSION
                    | GO_GROUPS_VERSION
                    | DARWIN_STACK_CHECK_GO_GROUPS_VERSION
                    | GO_FRAME_VERSION
                    | DARWIN_STACK_CHECK_GO_FRAME_VERSION
            )
        })
    }
    /// The longest name or library one entry may hold.
    const MAX_STRING_BYTES: u64 = 64 * 1024;

    type ImportKey = (String, Option<String>, Option<u16>);

    #[derive(Debug, Default, Clone, PartialEq, Eq)]
    pub(crate) struct CalleeLog {
        darwin_stack_checks: BTreeMap<u64, ()>,
        names: BTreeMap<u64, String>,
        slot_names: BTreeMap<u64, String>,
        starts: BTreeMap<u64, StartAnswer>,
        objc_selectors: BTreeMap<u64, String>,
        objc_classes: BTreeMap<u64, String>,
        address_prototypes: BTreeMap<u64, Prototype>,
        slot_prototypes: BTreeMap<u64, Prototype>,
        import_prototypes: BTreeMap<ImportKey, Prototype>,
        argument_reads: BTreeMap<u64, u32>,
        /// `CalleeSource::inferred_name` answers. Encoded after the argument
        /// reads only when there is one, so a log without any keeps its
        /// encoding byte for byte.
        inferred_names: BTreeMap<u64, String>,
        /// The answers of callee-names v7 (`CalleeSource::defined_name`,
        /// `name_evidence`, `data_slot_name`, `delay_thunk`,
        /// `delay_target`): encoded after the inferred names, which are
        /// then written even when empty, only when there is one, so a log
        /// without any keeps its encoding byte for byte.
        extension: Extension,
        /// Render-layer answers (`function_start`, `address_name`,
        /// `constant_literals`). Encoded only by [`Self::encode_v2`] so legacy
        /// v1 artifacts keep identical `CalleeLog` bytes.
        render: RenderAnswers,
    }

    /// Compact representation of a recorded [`StringWindow`]: stores only the
    /// prefix through its terminating NUL (UTF-8 or UTF-16) and pads with zeros
    /// to `total_len` on replay so callers see identical byte counts and NUL
    /// positions without storing trailing adjacent `.rdata` bytes.
    #[derive(Debug, Default, Clone, PartialEq, Eq)]
    struct RecordedStringWindow {
        prefix: Vec<u8>,
        total_len: u32,
        previous: Option<u8>,
        pure: bool,
        wide: bool,
        /// Byte used to pad `prefix` up to `total_len` (`0x00` or `0x01`).
        fill_byte: u8,
    }

    impl RecordedStringWindow {
        fn from_window(address: u64, window: &StringWindow, is_layer: bool) -> Self {
            let total_len = u32::try_from(window.bytes.len()).unwrap_or(u32::MAX);
            // `layer_string_window` is called only by `literals::resolve_layered`,
            // where a rejected window only affects `bytes.len()` and `(!wide && bytes.contains(&0))`.
            // Collapsing rejected windows avoids recording multi-KiB non-string `.rodata` slices.
            if is_layer && crate::decompile::literals::string_literal(window, address).is_none() {
                let has_nul = !window.wide && window.bytes.contains(&0);
                if has_nul && !window.pure && !window.bytes.is_empty() {
                    return Self {
                        prefix: Vec::new(),
                        total_len,
                        previous: window.previous,
                        pure: window.pure,
                        wide: window.wide,
                        fill_byte: 0x00,
                    };
                }
                if !has_nul {
                    return Self {
                        prefix: Vec::new(),
                        total_len,
                        previous: window.previous,
                        pure: window.pure,
                        wide: window.wide,
                        fill_byte: 0x01,
                    };
                }
            }
            let prefix_len = if window.bytes.len() <= 4 {
                window.bytes.len()
            } else if window.wide
                && !window.pure
                && address.is_multiple_of(2)
                && window.bytes.get(1) == Some(&0)
            {
                window
                    .bytes
                    .chunks_exact(2)
                    .position(|pair| pair == [0, 0])
                    .map_or(window.bytes.len(), |idx| idx * 2 + 2)
            } else {
                window
                    .bytes
                    .iter()
                    .position(|&byte| byte == 0)
                    .map_or(window.bytes.len(), |pos| pos + 1)
            };
            Self {
                prefix: window.bytes[..prefix_len].to_vec(),
                total_len,
                previous: window.previous,
                pure: window.pure,
                wide: window.wide,
                fill_byte: 0x00,
            }
        }

        fn to_window(&self) -> StringWindow {
            let total = self.total_len as usize;
            let mut bytes = Vec::with_capacity(total);
            bytes.extend_from_slice(&self.prefix);
            if bytes.len() < total {
                bytes.resize(total, self.fill_byte);
            }
            StringWindow {
                bytes,
                previous: self.previous,
                pure: self.pure,
                wide: self.wide,
            }
        }
    }

    #[derive(Debug, Default, Clone, PartialEq, Eq)]
    struct RenderAnswers {
        has_literal_source: bool,
        function_starts: BTreeMap<u64, (String, bool)>,
        address_names: BTreeMap<u64, AddressName>,
        data_symbols: BTreeMap<u64, (u64, String)>,
        string_windows: BTreeMap<(u64, u32, bool), RecordedStringWindow>,
        /// `LiteralSource::import_pointer` answers (version 12 on).
        import_pointers: BTreeMap<u64, ImportPointer>,
        /// `LiteralSource::read_only_value` answers by address and width
        /// (version 12 on).
        read_only_values: BTreeMap<(u64, u16), u64>,
        /// The callees `CalleeSource::returns_void` answered true for, by
        /// kind (version 12 on).
        void_addresses: BTreeSet<u64>,
        // Only positive answers need storage. Empty sets allocate nothing.
        import_stubs: BTreeSet<u64>,
        void_slots: BTreeSet<u64>,
        void_imports: BTreeSet<ImportKey>,
        /// `CalleeSource::local_plt_target` answers (version 12 on).
        plt_targets: BTreeMap<u64, u64>,
        /// `CalleeSource::string_at` answers (version 12 on).
        strings: BTreeMap<u64, (String, bool)>,
        /// `CalleeSource::data_name` answers (version 12 on).
        data_names: BTreeMap<u64, String>,
    }

    impl RenderAnswers {
        const FLAG_LITERAL_SOURCE: u64 = 1 << 0;
        const FLAG_FUNCTION_STARTS: u64 = 1 << 1;
        const FLAG_ADDRESS_NAMES: u64 = 1 << 2;
        const FLAG_DATA_SYMBOLS: u64 = 1 << 3;
        const FLAG_STRING_WINDOWS: u64 = 1 << 4;
        const ALL_FLAGS: u64 = (1 << 5) - 1;
        const FLAG_IMPORT_POINTERS: u64 = 1 << 5;
        const FLAG_READ_ONLY_VALUES: u64 = 1 << 6;
        const FLAG_VOID_ADDRESSES: u64 = 1 << 7;
        const FLAG_VOID_SLOTS: u64 = 1 << 8;
        const FLAG_VOID_IMPORTS: u64 = 1 << 9;
        const FLAG_PLT_TARGETS: u64 = 1 << 10;
        const FLAG_STRINGS: u64 = 1 << 11;
        const FLAG_DATA_NAMES: u64 = 1 << 12;
        const FLAG_IMPORT_STUBS: u64 = 1 << 13;
        const ALL_LATE_FLAGS: u64 = (1 << 14) - 1;

        fn is_empty(&self) -> bool {
            !self.has_literal_source
                && self.function_starts.is_empty()
                && self.address_names.is_empty()
                && self.data_symbols.is_empty()
                && self.string_windows.is_empty()
                && !self.has_late_answers()
        }

        /// Whether the answers need version 12.
        fn has_late_answers(&self) -> bool {
            !self.import_pointers.is_empty()
                || !self.read_only_values.is_empty()
                || !self.import_stubs.is_empty()
                || !self.void_addresses.is_empty()
                || !self.void_slots.is_empty()
                || !self.void_imports.is_empty()
                || !self.plt_targets.is_empty()
                || !self.strings.is_empty()
                || !self.data_names.is_empty()
        }

        fn encode(&self, out: &mut Vec<u8>, entry: u64) {
            let mut flags = 0_u64;
            if self.has_literal_source {
                flags |= Self::FLAG_LITERAL_SOURCE;
            }
            if !self.function_starts.is_empty() {
                flags |= Self::FLAG_FUNCTION_STARTS;
            }
            if !self.address_names.is_empty() {
                flags |= Self::FLAG_ADDRESS_NAMES;
            }
            if !self.data_symbols.is_empty() {
                flags |= Self::FLAG_DATA_SYMBOLS;
            }
            if !self.string_windows.is_empty() {
                flags |= Self::FLAG_STRING_WINDOWS;
            }
            if !self.import_pointers.is_empty() {
                flags |= Self::FLAG_IMPORT_POINTERS;
            }
            if !self.read_only_values.is_empty() {
                flags |= Self::FLAG_READ_ONLY_VALUES;
            }
            for (empty, flag) in [
                (self.import_stubs.is_empty(), Self::FLAG_IMPORT_STUBS),
                (self.void_addresses.is_empty(), Self::FLAG_VOID_ADDRESSES),
                (self.void_slots.is_empty(), Self::FLAG_VOID_SLOTS),
                (self.void_imports.is_empty(), Self::FLAG_VOID_IMPORTS),
                (self.plt_targets.is_empty(), Self::FLAG_PLT_TARGETS),
                (self.strings.is_empty(), Self::FLAG_STRINGS),
                (self.data_names.is_empty(), Self::FLAG_DATA_NAMES),
            ] {
                if !empty {
                    flags |= flag;
                }
            }
            push_varint(out, flags);
            if !self.function_starts.is_empty() {
                push_varint(out, self.function_starts.len() as u64);
                let mut previous = entry;
                for (&address, (name, inferred)) in &self.function_starts {
                    push_varint(out, zigzag(address.wrapping_sub(previous) as i64));
                    out.push(u8::from(*inferred));
                    push_str(out, name);
                    previous = address;
                }
            }
            if !self.address_names.is_empty() {
                push_varint(out, self.address_names.len() as u64);
                let mut previous = entry;
                for (&address, name) in &self.address_names {
                    push_varint(out, zigzag(address.wrapping_sub(previous) as i64));
                    match name {
                        AddressName::Data => out.push(0),
                        AddressName::Landing => out.push(1),
                        AddressName::ImportThunk(thunk) => {
                            out.push(2);
                            push_str(out, thunk);
                        }
                        AddressName::CfString(bytes) => {
                            out.push(3);
                            push_varint(out, bytes.len() as u64);
                            out.extend_from_slice(bytes);
                        }
                    }
                    previous = address;
                }
            }
            if !self.data_symbols.is_empty() {
                push_varint(out, self.data_symbols.len() as u64);
                let mut previous = entry;
                for (&address, (start, name)) in &self.data_symbols {
                    push_varint(out, zigzag(address.wrapping_sub(previous) as i64));
                    push_varint(out, zigzag(start.wrapping_sub(address) as i64));
                    push_str(out, name);
                    previous = address;
                }
            }
            if !self.string_windows.is_empty() {
                push_varint(out, self.string_windows.len() as u64);
                let mut previous = entry;
                for (&(address, max, is_layer), window) in &self.string_windows {
                    push_varint(out, zigzag(address.wrapping_sub(previous) as i64));
                    push_varint(out, u64::from(max));
                    let mut meta = u8::from(is_layer);
                    if window.pure {
                        meta |= 1 << 1;
                    }
                    if window.wide {
                        meta |= 1 << 2;
                    }
                    if window.previous.is_some() {
                        meta |= 1 << 3;
                    }
                    if window.fill_byte != 0 {
                        meta |= 1 << 4;
                    }
                    out.push(meta);
                    if let Some(prev_byte) = window.previous {
                        out.push(prev_byte);
                    }
                    push_varint(out, u64::from(window.total_len));
                    push_varint(out, window.prefix.len() as u64);
                    out.extend_from_slice(&window.prefix);
                    previous = address;
                }
            }
            if !self.import_pointers.is_empty() {
                push_varint(out, self.import_pointers.len() as u64);
                let mut previous = entry;
                for (&slot, import) in &self.import_pointers {
                    push_varint(out, zigzag(slot.wrapping_sub(previous) as i64));
                    push_str(out, &import.name);
                    push_str(out, &import.raw);
                    match &import.library {
                        Some(library) => {
                            out.push(1);
                            push_str(out, library);
                        }
                        None => out.push(0),
                    }
                    previous = slot;
                }
            }
            if !self.read_only_values.is_empty() {
                push_varint(out, self.read_only_values.len() as u64);
                let mut previous = entry;
                for (&(address, bits), &value) in &self.read_only_values {
                    push_varint(out, zigzag(address.wrapping_sub(previous) as i64));
                    // 8, 16, 32 or 64 bits as 0 to 3.
                    out.push(bits.trailing_zeros() as u8 - 3);
                    push_varint(out, value);
                    previous = address;
                }
            }
            for set in [&self.void_addresses, &self.void_slots, &self.import_stubs] {
                if !set.is_empty() {
                    push_varint(out, set.len() as u64);
                    let mut previous = entry;
                    for &address in set {
                        push_varint(out, zigzag(address.wrapping_sub(previous) as i64));
                        previous = address;
                    }
                }
            }
            if !self.void_imports.is_empty() {
                push_varint(out, self.void_imports.len() as u64);
                for (library, name, ordinal) in &self.void_imports {
                    push_str(out, library);
                    match name {
                        Some(name) => {
                            out.push(1);
                            push_str(out, name);
                        }
                        None => out.push(0),
                    }
                    match ordinal {
                        Some(ordinal) => {
                            out.push(1);
                            push_varint(out, u64::from(*ordinal));
                        }
                        None => out.push(0),
                    }
                }
            }
            if !self.plt_targets.is_empty() {
                push_varint(out, self.plt_targets.len() as u64);
                let mut previous = entry;
                for (&stub, &target) in &self.plt_targets {
                    push_varint(out, zigzag(stub.wrapping_sub(previous) as i64));
                    push_varint(out, zigzag(target.wrapping_sub(stub) as i64));
                    previous = stub;
                }
            }
            if !self.strings.is_empty() {
                push_varint(out, self.strings.len() as u64);
                let mut previous = entry;
                for (&address, (text, wide)) in &self.strings {
                    push_varint(out, zigzag(address.wrapping_sub(previous) as i64));
                    out.push(u8::from(*wide));
                    push_str(out, text);
                    previous = address;
                }
            }
            if !self.data_names.is_empty() {
                push_names(out, &self.data_names, entry);
            }
        }

        fn decode(input: &mut Reader<'_>, entry: u64, late: bool) -> Result<Self> {
            let flags = input.varint()?;
            let all = if late {
                Self::ALL_LATE_FLAGS
            } else {
                Self::ALL_FLAGS
            };
            ensure!(
                flags != 0 && (flags & !all) == 0,
                "callee render answers have invalid section flags"
            );
            let has_literal_source = (flags & Self::FLAG_LITERAL_SOURCE) != 0;
            let function_starts = if (flags & Self::FLAG_FUNCTION_STARTS) != 0 {
                let map = read_keyed(input, entry, |input| {
                    let inferred = match input.byte()? {
                        0 => false,
                        1 => true,
                        _ => bail!("invalid function_start inferred flag"),
                    };
                    let name = input.string()?;
                    Ok((name, inferred))
                })?;
                ensure!(!map.is_empty(), "empty function_starts section");
                map
            } else {
                BTreeMap::new()
            };
            let address_names = if (flags & Self::FLAG_ADDRESS_NAMES) != 0 {
                let map = read_keyed(input, entry, |input| match input.byte()? {
                    0 => Ok(AddressName::Data),
                    1 => Ok(AddressName::Landing),
                    2 => Ok(AddressName::ImportThunk(input.string()?)),
                    3 => {
                        let len = input.varint()?;
                        ensure!(len <= MAX_STRING_BYTES, "CFString bytes exceed limit");
                        Ok(AddressName::CfString(input.take(len)?.to_vec()))
                    }
                    _ => bail!("invalid AddressName tag"),
                })?;
                ensure!(!map.is_empty(), "empty address_names section");
                map
            } else {
                BTreeMap::new()
            };
            let data_symbols = if (flags & Self::FLAG_DATA_SYMBOLS) != 0 {
                let count = input.count()?;
                ensure!(count > 0, "empty data_symbols section");
                let mut map = BTreeMap::new();
                let mut previous = entry;
                for index in 0..count {
                    let address = previous.wrapping_add(unzigzag(input.varint()?) as u64);
                    ensure!(
                        index == 0 || address > previous,
                        "data_symbols are not in address order"
                    );
                    let start = address.wrapping_add(unzigzag(input.varint()?) as u64);
                    let name = input.string()?;
                    map.insert(address, (start, name));
                    previous = address;
                }
                map
            } else {
                BTreeMap::new()
            };
            let string_windows = if (flags & Self::FLAG_STRING_WINDOWS) != 0 {
                let count = input.count()?;
                ensure!(count > 0, "empty string_windows section");
                let mut map = BTreeMap::new();
                let mut previous = entry;
                let mut previous_key: Option<(u64, u32, bool)> = None;
                for _ in 0..count {
                    let address = previous.wrapping_add(unzigzag(input.varint()?) as u64);
                    let max =
                        u32::try_from(input.varint()?).context("string_window max is too large")?;
                    let meta = input.byte()?;
                    ensure!(meta & !0x1f == 0, "string_window has unknown metadata bits");
                    let is_layer = meta & 1 != 0;
                    let pure = meta & (1 << 1) != 0;
                    let wide = meta & (1 << 2) != 0;
                    let fill_byte = u8::from(meta & (1 << 4) != 0);
                    let previous_byte = if meta & (1 << 3) != 0 {
                        Some(input.byte()?)
                    } else {
                        None
                    };
                    let key = (address, max, is_layer);
                    ensure!(
                        previous_key.is_none_or(|prev| key > prev),
                        "string_windows are not in canonical order"
                    );
                    let total_len = u32::try_from(input.varint()?)
                        .context("string_window total_len is too large")?;
                    ensure!(
                        total_len <= MAX_STRING_WINDOW_LEN,
                        "string_window total_len exceeds limit"
                    );
                    let prefix_len = input.varint()?;
                    ensure!(
                        prefix_len <= u64::from(total_len),
                        "string_window prefix exceeds total_len"
                    );
                    let prefix = input.take(prefix_len)?.to_vec();
                    map.insert(
                        key,
                        RecordedStringWindow {
                            prefix,
                            total_len,
                            previous: previous_byte,
                            pure,
                            wide,
                            fill_byte,
                        },
                    );
                    previous = address;
                    previous_key = Some(key);
                }
                map
            } else {
                BTreeMap::new()
            };
            let import_pointers = if (flags & Self::FLAG_IMPORT_POINTERS) != 0 {
                let map = read_keyed(input, entry, |input| {
                    let name = input.string()?;
                    let raw = input.string()?;
                    let library = match input.byte()? {
                        0 => None,
                        1 => Some(input.string()?),
                        _ => bail!("invalid import pointer library flag"),
                    };
                    Ok(ImportPointer { name, raw, library })
                })?;
                ensure!(!map.is_empty(), "empty import_pointers section");
                map
            } else {
                BTreeMap::new()
            };
            let read_only_values = if (flags & Self::FLAG_READ_ONLY_VALUES) != 0 {
                let count = input.count()?;
                ensure!(count > 0, "empty read_only_values section");
                let mut map = BTreeMap::new();
                let mut previous = entry;
                let mut previous_key: Option<(u64, u16)> = None;
                for _ in 0..count {
                    let address = previous.wrapping_add(unzigzag(input.varint()?) as u64);
                    let width = input.byte()?;
                    ensure!(width <= 3, "invalid read_only_value width");
                    let bits = 8_u16 << width;
                    let value = input.varint()?;
                    ensure!(
                        bits == 64 || value >> bits == 0,
                        "read_only_value exceeds its width"
                    );
                    let key = (address, bits);
                    ensure!(
                        previous_key.is_none_or(|prev| key > prev),
                        "read_only_values are not in canonical order"
                    );
                    map.insert(key, value);
                    previous = address;
                    previous_key = Some(key);
                }
                map
            } else {
                BTreeMap::new()
            };
            let void_addresses = Self::read_set(input, entry, flags & Self::FLAG_VOID_ADDRESSES)?;
            let void_slots = Self::read_set(input, entry, flags & Self::FLAG_VOID_SLOTS)?;
            let import_stubs = Self::read_set(input, entry, flags & Self::FLAG_IMPORT_STUBS)?;
            let void_imports = if (flags & Self::FLAG_VOID_IMPORTS) != 0 {
                let count = input.count()?;
                ensure!(count > 0, "empty void_imports section");
                let mut set = BTreeSet::new();
                let mut previous: Option<ImportKey> = None;
                for _ in 0..count {
                    let library = input.string()?;
                    let name = input.option(Reader::string)?;
                    let ordinal = input.option(|input| {
                        u16::try_from(input.varint()?).context("import ordinal is too large")
                    })?;
                    let key = (library, name, ordinal);
                    ensure!(
                        previous.as_ref().is_none_or(|previous| *previous < key),
                        "void_imports are not in import order"
                    );
                    previous = Some(key.clone());
                    set.insert(key);
                }
                set
            } else {
                BTreeSet::new()
            };
            let plt_targets = if (flags & Self::FLAG_PLT_TARGETS) != 0 {
                let map = read_keyed(input, entry, |input| Ok(unzigzag(input.varint()?)))?;
                ensure!(!map.is_empty(), "empty plt_targets section");
                map.into_iter()
                    .map(|(stub, delta)| (stub, stub.wrapping_add(delta as u64)))
                    .collect()
            } else {
                BTreeMap::new()
            };
            let strings = if (flags & Self::FLAG_STRINGS) != 0 {
                let map = read_keyed(input, entry, |input| {
                    let wide = match input.byte()? {
                        0 => false,
                        1 => true,
                        _ => bail!("invalid string_at wide flag"),
                    };
                    Ok((input.string()?, wide))
                })?;
                ensure!(!map.is_empty(), "empty strings section");
                map
            } else {
                BTreeMap::new()
            };
            let data_names = if (flags & Self::FLAG_DATA_NAMES) != 0 {
                let map = read_keyed(input, entry, Reader::string)?;
                ensure!(!map.is_empty(), "empty data_names section");
                map
            } else {
                BTreeMap::new()
            };
            Ok(Self {
                has_literal_source,
                function_starts,
                address_names,
                data_symbols,
                string_windows,
                import_pointers,
                read_only_values,
                void_addresses,
                import_stubs,
                void_slots,
                void_imports,
                plt_targets,
                strings,
                data_names,
            })
        }

        /// A set of addresses, present when `flag` is set.
        fn read_set(input: &mut Reader<'_>, entry: u64, flag: u64) -> Result<BTreeSet<u64>> {
            if flag == 0 {
                return Ok(BTreeSet::new());
            }
            let map = read_keyed(input, entry, |_| Ok(()))?;
            ensure!(!map.is_empty(), "empty address set section");
            Ok(map.into_keys().collect())
        }
    }

    #[derive(Debug, Default, Clone, PartialEq, Eq)]
    struct Extension {
        defined_names: BTreeMap<u64, String>,
        name_evidence: BTreeMap<u64, String>,
        data_slot_names: BTreeMap<u64, String>,
        /// Entry to (tail merge, row).
        delay_thunks: BTreeMap<u64, (u64, u64)>,
        /// Row to (tail merge, import name).
        delay_targets: BTreeMap<u64, (u64, String)>,
        objc_arc_registers: BTreeMap<u64, ObjcArcRegister>,
        /// Control Flow Guard dispatches a semantic row 81 run was told of
        /// (`CalleeSource::guard_dispatch_start` as 0, `guard_dispatch_slot`
        /// as 1): encoded after the ARC section, which is then written even
        /// when empty, only when there is one.
        guard_dispatch: BTreeMap<u64, u8>,
        /// `CalleeSource::resource_note` answers, by query (semantic row
        /// 82). Encoded after the ARC registers, which are then written
        /// even when empty, only when there is one.
        resource_notes: BTreeMap<u64, String>,
        /// `CalleeSource::body_signature` answers (the callee-types layer),
        /// by callee entry. Encoded in binary in v8/v9 (JSON in v4..=v7).
        body_signatures: BTreeMap<u64, Arc<BodySignature>>,
        /// `CalleeSource::unread_result` answers (the return-types layer),
        /// by function entry. Encoded in binary in v8/v9 (JSON in v4..=v7).
        unread_results: BTreeMap<u64, Arc<UnreadResult>>,
        /// `CalleeSource::callee_arity` answers (`PassSet::CALLEE_ARITY` and
        /// `PassSet::EXTENDED_ABI_ARITY`), keyed by `(callee address, convention_tag)`.
        /// `convention_tag == 0` is reserved for legacy untagged logs. Encoded
        /// after unread results, which are then written even when empty, only
        /// when there is one.
        callee_arities: BTreeMap<(u64, u8), CalleeArity>,
        /// `CalleeSource::slot_local_target` answers (ELF RELRO / GOT slots
        /// bound to a local executable function), by slot address. Encoded
        /// after `callee_arities`, which is then written even when empty, only
        /// when there is one.
        slot_local_targets: BTreeMap<u64, u64>,
        /// `CalleeSource::msvc_x64_helper` answers (the use-types layer), by
        /// address, each as its code (`MsvcX64Helper::code`). Encoded after
        /// `slot_local_targets`, which is then written even when empty, only
        /// when there is one.
        msvc_x64_helpers: BTreeMap<u64, MsvcX64Helper>,
        /// `CalleeSource::pe32_import_thunk` answers (semantic row 84), by
        /// thunk address: the slot, the library, the name and the ordinal.
        /// Encoded after `msvc_x64_helpers`, which is then written even when
        /// empty, only when there is one.
        pe32_thunks: BTreeMap<u64, Pe32ImportThunk>,
        /// Proved callee-preserved register bitmasks (`(address, abi_wire_tag) -> mask`,
        /// non-zero masks only), recorded under `PassSet::CALLEE_PRESERVED_REGS`.
        callee_preserved: BTreeMap<(u64, u8), u64>,
        /// `CalleeSource::second_result` answers (the pair-results layer),
        /// by function entry, as JSON. Encoded after the run-time routines,
        /// which are then written even when empty, only when there is one.
        second_results: BTreeMap<u64, String>,
        /// `CalleeSource::closed_argument_reads` answers (the valid-C
        /// layer), by callee entry. Encoded after the second results, which
        /// are then written even when empty, only when there is one.
        closed_argument_reads: BTreeMap<u64, u32>,
    }

    impl Extension {
        fn go_tag(&self) -> Option<u8> {
            self.callee_arities
                .keys()
                .map(|&(_, tag)| tag)
                .filter(|&tag| tag >= GO_AMD64_INPUTS)
                .max()
        }

        fn has_call_evidence(&self) -> bool {
            !self.second_results.is_empty()
                || !self.closed_argument_reads.is_empty()
                || self
                    .unread_results
                    .values()
                    .any(|r| r.vector.is_some() || !r.handed_on.is_empty())
                || self
                    .callee_arities
                    .keys()
                    .any(|&(_, tag)| tag > MAX_SHOWN_ARITY_TAG)
        }

        /// Whether the arity table holds a shown-arity answer.
        fn has_shown_arity(&self) -> bool {
            self.callee_arities
                .keys()
                .any(|&(_, tag)| tag > MAX_CONVENTION_TAG)
        }

        fn is_empty(&self) -> bool {
            self.defined_names.is_empty()
                && self.name_evidence.is_empty()
                && self.data_slot_names.is_empty()
                && self.delay_thunks.is_empty()
                && self.delay_targets.is_empty()
                && self.objc_arc_registers.is_empty()
                && self.guard_dispatch.is_empty()
                && self.resource_notes.is_empty()
                && self.body_signatures.is_empty()
                && self.unread_results.is_empty()
                && self.callee_arities.is_empty()
                && self.slot_local_targets.is_empty()
                && self.msvc_x64_helpers.is_empty()
                && self.pe32_thunks.is_empty()
                && self.callee_preserved.is_empty()
                && self.second_results.is_empty()
                && self.closed_argument_reads.is_empty()
        }

        fn encode(&self, out: &mut Vec<u8>, entry: u64) {
            push_names(out, &self.defined_names, entry);
            push_names(out, &self.name_evidence, entry);
            push_names(out, &self.data_slot_names, entry);
            push_varint(out, self.delay_thunks.len() as u64);
            let mut previous = entry;
            for (&thunk, &(merge, row)) in &self.delay_thunks {
                push_varint(out, zigzag(thunk.wrapping_sub(previous) as i64));
                push_varint(out, zigzag(merge.wrapping_sub(entry) as i64));
                push_varint(out, zigzag(row.wrapping_sub(entry) as i64));
                previous = thunk;
            }
            push_varint(out, self.delay_targets.len() as u64);
            let mut previous = entry;
            for (&row, (merge, name)) in &self.delay_targets {
                push_varint(out, zigzag(row.wrapping_sub(previous) as i64));
                push_varint(out, zigzag(merge.wrapping_sub(entry) as i64));
                push_str(out, name);
                previous = row;
            }
            let closed = !self.closed_argument_reads.is_empty();
            let second = !self.second_results.is_empty() || closed;
            let has_preserved = !self.callee_preserved.is_empty() || second;
            let has_thunks = !self.pe32_thunks.is_empty() || has_preserved;
            let has_helpers = !self.msvc_x64_helpers.is_empty() || has_thunks;
            let has_slot_local = !self.slot_local_targets.is_empty() || has_helpers;
            let has_arities = !self.callee_arities.is_empty() || has_slot_local;
            let later = !self.unread_results.is_empty() || has_arities;
            if !self.objc_arc_registers.is_empty()
                || !self.guard_dispatch.is_empty()
                || !self.resource_notes.is_empty()
                || !self.body_signatures.is_empty()
                || later
            {
                push_varint(out, self.objc_arc_registers.len() as u64);
                let mut previous = entry;
                for (&target, &answer) in &self.objc_arc_registers {
                    push_varint(out, zigzag(target.wrapping_sub(previous) as i64));
                    out.push(answer.index | (u8::from(answer.retain) << 7));
                    previous = target;
                }
            }
            if !self.guard_dispatch.is_empty()
                || !self.resource_notes.is_empty()
                || !self.body_signatures.is_empty()
                || later
            {
                push_varint(out, self.guard_dispatch.len() as u64);
                let mut previous = entry;
                for (&address, &kind) in &self.guard_dispatch {
                    push_varint(out, zigzag(address.wrapping_sub(previous) as i64));
                    out.push(kind);
                    previous = address;
                }
            }
            if !self.resource_notes.is_empty() || !self.body_signatures.is_empty() || later {
                push_names(out, &self.resource_notes, 0);
            }
            if !self.body_signatures.is_empty() || later {
                push_varint(out, self.body_signatures.len() as u64);
                let mut previous = entry;
                let mut scratch = Vec::new();
                for (&address, signature) in &self.body_signatures {
                    push_varint(out, zigzag(address.wrapping_sub(previous) as i64));
                    scratch.clear();
                    crate::decompile::library_types::binary_codec::encode_body_signature(
                        signature,
                        &mut scratch,
                    );
                    push_varint(out, scratch.len() as u64);
                    out.extend_from_slice(&scratch);
                    previous = address;
                }
            }
            if later {
                push_varint(out, self.unread_results.len() as u64);
                let mut previous = entry;
                let mut scratch = Vec::new();
                for (&address, unread) in &self.unread_results {
                    push_varint(out, zigzag(address.wrapping_sub(previous) as i64));
                    scratch.clear();
                    encode_unread_result_binary(unread, address, &mut scratch);
                    push_varint(out, scratch.len() as u64);
                    out.extend_from_slice(&scratch);
                    previous = address;
                }
            }
            if has_arities {
                push_varint(out, self.callee_arities.len() as u64);
                let mut previous = entry;
                for (&(address, conv_tag), &arity) in &self.callee_arities {
                    push_varint(out, zigzag(address.wrapping_sub(previous) as i64));
                    let flags = u8::from(arity.exact)
                        | (u8::from(arity.exact_extended) << 1)
                        | (conv_tag << 2);
                    out.push(flags);
                    push_varint(out, u64::from(arity.reads));
                    previous = address;
                }
            }
            if has_slot_local {
                push_varint(out, self.slot_local_targets.len() as u64);
                let mut previous = entry;
                for (&slot, &target) in &self.slot_local_targets {
                    push_varint(out, zigzag(slot.wrapping_sub(previous) as i64));
                    push_varint(out, zigzag(target.wrapping_sub(entry) as i64));
                    previous = slot;
                }
            }
            if has_helpers {
                push_varint(out, self.msvc_x64_helpers.len() as u64);
                let mut previous = entry;
                for (&address, &helper) in &self.msvc_x64_helpers {
                    push_varint(out, zigzag(address.wrapping_sub(previous) as i64));
                    out.push(helper.code());
                    previous = address;
                }
            }
            if has_thunks {
                push_varint(out, self.pe32_thunks.len() as u64);
                let mut previous = entry;
                for (&thunk, answer) in &self.pe32_thunks {
                    push_varint(out, zigzag(thunk.wrapping_sub(previous) as i64));
                    push_varint(out, zigzag(answer.slot.wrapping_sub(entry) as i64));
                    push_str(out, &answer.library);
                    // Bit 0: a name follows; bit 1: an ordinal follows.
                    let flags =
                        u8::from(answer.name.is_some()) | (u8::from(answer.ordinal.is_some()) << 1);
                    out.push(flags);
                    if let Some(name) = &answer.name {
                        push_str(out, name);
                    }
                    if let Some(ordinal) = answer.ordinal {
                        push_varint(out, u64::from(ordinal));
                    }
                    previous = thunk;
                }
            }
            if has_preserved {
                push_varint(out, self.callee_preserved.len() as u64);
                let mut previous = entry;
                for (&(address, abi_tag), &mask) in &self.callee_preserved {
                    push_varint(out, zigzag(address.wrapping_sub(previous) as i64));
                    out.push(abi_tag);
                    push_varint(out, mask);
                    previous = address;
                }
            }
            if second {
                push_names(out, &self.second_results, entry);
            }
            if closed {
                push_varint(out, self.closed_argument_reads.len() as u64);
                let mut previous = entry;
                for (&address, &mask) in &self.closed_argument_reads {
                    push_varint(out, zigzag(address.wrapping_sub(previous) as i64));
                    push_varint(out, u64::from(mask));
                    previous = address;
                }
            }
        }

        fn decode(
            input: &mut Reader<'_>,
            entry: u64,
            binary_sigs: bool,
            shown_arity: bool,
            allow_preserved: bool,
            allow_call_evidence: bool,
        ) -> Result<Self> {
            let defined_names = read_keyed(input, entry, Reader::string)?;
            let name_evidence = read_keyed(input, entry, Reader::string)?;
            let data_slot_names = read_keyed(input, entry, Reader::string)?;
            let delay_thunks = read_keyed(input, entry, |input| {
                let merge = entry.wrapping_add(unzigzag(input.varint()?) as u64);
                let row = entry.wrapping_add(unzigzag(input.varint()?) as u64);
                Ok((merge, row))
            })?;
            let delay_targets = read_keyed(input, entry, |input| {
                let merge = entry.wrapping_add(unzigzag(input.varint()?) as u64);
                Ok((merge, input.string()?))
            })?;
            let objc_arc_registers = if input.0.is_empty() {
                BTreeMap::new()
            } else {
                let answers = read_keyed(input, entry, |input| {
                    let byte = input.byte()?;
                    let index = byte & 0x7f;
                    ensure!(
                        matches!(index, 0..=15 | 19..=28),
                        "callee answer has an invalid Objective-C ARC register"
                    );
                    Ok(ObjcArcRegister {
                        index,
                        retain: byte & 0x80 != 0,
                    })
                })?;
                // Empty only when resource notes follow: one encoding.
                ensure!(
                    !answers.is_empty() || !input.0.is_empty(),
                    "callee answers have an empty ARC section"
                );
                answers
            };
            let guard_dispatch = if input.0.is_empty() {
                BTreeMap::new()
            } else {
                let answers = read_keyed(input, entry, |input| {
                    let kind = input.byte()?;
                    ensure!(
                        kind <= 1,
                        "callee answer has an invalid guard dispatch kind"
                    );
                    Ok(kind)
                })?;
                // Empty only when resource notes follow: one encoding.
                ensure!(
                    !answers.is_empty() || !input.0.is_empty(),
                    "callee answers have an empty guard dispatch section"
                );
                answers
            };
            let resource_notes = if input.0.is_empty() {
                BTreeMap::new()
            } else {
                let notes = read_keyed(input, 0, Reader::string)?;
                // Empty only when callee signatures follow: one encoding.
                ensure!(
                    !notes.is_empty() || !input.0.is_empty(),
                    "callee answers have an empty resource section"
                );
                notes
            };
            let body_signatures = if input.0.is_empty() {
                BTreeMap::new()
            } else {
                let signatures = read_keyed(input, entry, |input| {
                    let sig = if binary_sigs {
                        let len = input.varint()?;
                        ensure!(
                            len <= MAX_STRING_BYTES,
                            "callee answer body signature is too long"
                        );
                        let raw = input.take(len)?;
                        crate::decompile::library_types::binary_codec::decode_body_signature(raw)
                            .context("callee answer has an invalid binary callee signature")?
                    } else {
                        let json = input.string()?;
                        serde_json::from_str::<BodySignature>(&json)
                            .context("callee answer has an invalid callee signature")?
                    };
                    Ok(Arc::new(sig))
                })?;
                // Empty only when unread results follow: one encoding.
                ensure!(
                    !signatures.is_empty() || !input.0.is_empty(),
                    "callee answers have an empty callee signature section"
                );
                signatures
            };
            let unread_results = if input.0.is_empty() {
                BTreeMap::new()
            } else {
                let count = input.count()?;
                let mut answers = BTreeMap::new();
                let mut previous = entry;
                for index in 0..count {
                    let address = previous.wrapping_add(unzigzag(input.varint()?) as u64);
                    ensure!(
                        index == 0 || address > previous,
                        "callee answers are not in address order"
                    );
                    let unread = if binary_sigs {
                        let len = input.varint()?;
                        ensure!(
                            len <= MAX_STRING_BYTES,
                            "callee answer unread result is too long"
                        );
                        let raw = input.take(len)?;
                        decode_unread_result_binary(raw, address, allow_call_evidence)
                            .context("callee answer has an invalid binary unread result")?
                    } else {
                        let json = input.string()?;
                        serde_json::from_str::<UnreadResult>(&json)
                            .context("callee answer has an invalid unread result")?
                    };
                    answers.insert(address, Arc::new(unread));
                    previous = address;
                }
                ensure!(
                    !answers.is_empty() || !input.0.is_empty(),
                    "callee answers have an empty unread result section"
                );
                answers
            };
            let callee_arities = if input.0.is_empty() {
                BTreeMap::new()
            } else {
                let count = input.count()?;
                let mut answers = BTreeMap::new();
                let mut previous = entry;
                let mut previous_key: Option<(u64, u8)> = None;
                for _ in 0..count {
                    let address = previous.wrapping_add(unzigzag(input.varint()?) as u64);
                    let flags = input.byte()?;
                    let conv_tag = flags >> 2;
                    let max_tag = if allow_call_evidence {
                        GO_AMD64_FRAME
                    } else if shown_arity {
                        MAX_SHOWN_ARITY_TAG
                    } else {
                        MAX_CONVENTION_TAG
                    };
                    ensure!(
                        conv_tag <= max_tag,
                        "callee answer has invalid arity convention tag"
                    );
                    let key = (address, conv_tag);
                    ensure!(
                        previous_key.is_none_or(|prev| key > prev),
                        "callee arity answers are not in canonical order"
                    );
                    let reads =
                        u32::try_from(input.varint()?).context("callee arity mask is too large")?;
                    ensure!(
                        match conv_tag {
                            GO_AMD64_FRAME =>
                                flags & 3 == 3
                                    && crate::go_pclntab::GoFrame::decode(reads).is_some(),
                            GO_AMD64_GROUPS =>
                                flags & 3 == 3
                                    && crate::go_pclntab::GoGroups::from_mask(reads).is_some(),
                            GO_AMD64_AREA => flags & 3 == 3 && (1..=9).contains(&reads),
                            GO_AMD64_SPILLS =>
                                flags & 3 == 3
                                    && (1..=0x1ff).contains(&reads)
                                    && (reads + 1).is_power_of_two(),
                            GO_AMD64_INPUTS | GO_ARM64_INPUTS => reads == 0 && flags & 3 == 3,
                            _ => true,
                        },
                        "invalid Go input area answer"
                    );
                    answers.insert(
                        key,
                        CalleeArity {
                            reads,
                            exact: flags & 1 != 0,
                            exact_extended: flags & 2 != 0,
                        },
                    );
                    previous = address;
                    previous_key = Some(key);
                }
                ensure!(
                    !answers.is_empty() || !input.0.is_empty(),
                    "callee answers have an empty callee arity section"
                );
                answers
            };
            let slot_local_targets = if input.0.is_empty() {
                BTreeMap::new()
            } else {
                let answers = read_keyed(input, entry, |input| {
                    Ok(entry.wrapping_add(unzigzag(input.varint()?) as u64))
                })?;
                // Empty only when the run-time routines follow: one encoding.
                ensure!(
                    !answers.is_empty() || !input.0.is_empty(),
                    "callee answers have an empty slot local target section"
                );
                answers
            };
            let msvc_x64_helpers = if input.0.is_empty() {
                BTreeMap::new()
            } else {
                let answers = read_keyed(input, entry, |input| {
                    let code = input.byte()?;
                    MsvcX64Helper::of_code(code)
                        .context("callee answer has an unknown run-time routine")
                })?;
                // Empty only when the PE32 import thunks follow: one encoding.
                ensure!(
                    !answers.is_empty() || !input.0.is_empty(),
                    "callee answers have an empty run-time routine section"
                );
                answers
            };
            let pe32_thunks = if input.0.is_empty() {
                BTreeMap::new()
            } else {
                let answers = read_keyed(input, entry, |input| {
                    let slot = entry.wrapping_add(unzigzag(input.varint()?) as u64);
                    let library = input.string()?;
                    let flags = input.byte()?;
                    ensure!(flags <= 0b11, "callee answer has invalid thunk flags");
                    let name = (flags & 1 != 0).then(|| input.string()).transpose()?;
                    let ordinal = (flags & 2 != 0)
                        .then(|| {
                            u16::try_from(input.varint()?)
                                .context("callee answer thunk ordinal is too large")
                        })
                        .transpose()?;
                    Ok(Pe32ImportThunk {
                        slot,
                        library,
                        name,
                        ordinal,
                    })
                })?;
                ensure!(
                    !answers.is_empty() || (allow_preserved && !input.0.is_empty()),
                    "callee answers have an empty PE32 import thunk section"
                );
                answers
            };
            let callee_preserved = if input.0.is_empty() {
                BTreeMap::new()
            } else {
                ensure!(
                    allow_preserved,
                    "callee answers hold preserved registers under an earlier version"
                );
                let count = input.count()?;
                let mut answers = BTreeMap::new();
                let mut previous = entry;
                let mut previous_key: Option<(u64, u8)> = None;
                for _ in 0..count {
                    let address = previous.wrapping_add(unzigzag(input.varint()?) as u64);
                    let abi_tag = input.byte()?;
                    let abi = crate::callee_effects::PreservedAbi::from_wire_tag(abi_tag)
                        .context("callee answer has an invalid preserved-register ABI tag")?;
                    let key = (address, abi_tag);
                    ensure!(
                        previous_key.is_none_or(|prev| key > prev),
                        "callee preserved answers are not in canonical order"
                    );
                    let mask = input.varint()?;
                    ensure!(
                        mask != 0 && (mask & !abi.valid_mask()) == 0,
                        "callee answer has an invalid preserved-register mask"
                    );
                    answers.insert(key, mask);
                    previous = address;
                    previous_key = Some(key);
                }
                ensure!(
                    !answers.is_empty() || (allow_call_evidence && !input.0.is_empty()),
                    "callee answers have an empty preserved-register section"
                );
                answers
            };
            let second_results = if input.0.is_empty() {
                BTreeMap::new()
            } else {
                ensure!(
                    allow_call_evidence,
                    "call evidence in an earlier callee log"
                );
                let answers = read_keyed(input, entry, |input| {
                    let json = input.string()?;
                    serde_json::from_str::<SecondResult>(&json)
                        .context("callee answer has an invalid second result")?;
                    Ok(json)
                })?;
                // Empty only when closed argument reads follow: one encoding.
                ensure!(
                    !answers.is_empty() || !input.0.is_empty(),
                    "callee answers have an empty second result section"
                );
                answers
            };
            let closed_argument_reads = if input.0.is_empty() {
                BTreeMap::new()
            } else {
                let answers = read_keyed(input, entry, |input| {
                    u32::try_from(input.varint()?).context("argument read mask is too large")
                })?;
                ensure!(
                    !answers.is_empty(),
                    "callee answers have an empty closed argument read section"
                );
                answers
            };
            let extension = Self {
                defined_names,
                name_evidence,
                data_slot_names,
                delay_thunks,
                delay_targets,
                objc_arc_registers,
                guard_dispatch,
                resource_notes,
                body_signatures,
                unread_results,
                callee_arities,
                slot_local_targets,
                msvc_x64_helpers,
                pe32_thunks,
                callee_preserved,
                second_results,
                closed_argument_reads,
            };
            ensure!(
                !extension.is_empty(),
                "callee answers have an empty section"
            );
            Ok(extension)
        }
    }

    fn push_varint(out: &mut Vec<u8>, mut value: u64) {
        loop {
            let byte = (value & 0x7f) as u8;
            value >>= 7;
            if value == 0 {
                out.push(byte);
                return;
            }
            out.push(byte | 0x80);
        }
    }

    fn push_str(out: &mut Vec<u8>, text: &str) {
        push_varint(out, text.len() as u64);
        out.extend_from_slice(text.as_bytes());
    }

    fn push_prototype(out: &mut Vec<u8>, prototype: &Prototype) {
        out.push(prototype.parameters);
        out.push(u8::from(prototype.variadic));
        push_varint(out, u64::from(prototype.row));
    }

    /// What a log holds at an address of its starts section.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum StartAnswer {
        /// The `CalleeSource::start` answer.
        Start(Start),
        /// No `CalleeSource::start` answer, and a start the image's unwind
        /// table declares (`CalleeSource::declared_start`, profile bit 61).
        Declared,
    }

    fn start_code(start: StartAnswer) -> u8 {
        match start {
            StartAnswer::Start(Start::Function) => 0,
            StartAnswer::Start(Start::Go) => 1,
            StartAnswer::Start(Start::Fragment) => 2,
            StartAnswer::Declared => 3,
        }
    }

    fn push_starts(out: &mut Vec<u8>, starts: &BTreeMap<u64, StartAnswer>, base: u64) {
        push_varint(out, starts.len() as u64);
        let mut previous = base;
        for (&address, &start) in starts {
            push_varint(out, zigzag(address.wrapping_sub(previous) as i64));
            out.push(start_code(start));
            previous = address;
        }
    }

    fn zigzag(value: i64) -> u64 {
        ((value << 1) ^ (value >> 63)) as u64
    }

    fn unzigzag(value: u64) -> i64 {
        ((value >> 1) as i64) ^ -((value & 1) as i64)
    }

    struct Reader<'a>(&'a [u8]);

    impl<'a> Reader<'a> {
        fn take(&mut self, count: u64) -> Result<&'a [u8]> {
            ensure!(self.0.len() as u64 >= count, "callee answers are truncated");
            let (head, tail) = self.0.split_at(count as usize);
            self.0 = tail;
            Ok(head)
        }

        fn byte(&mut self) -> Result<u8> {
            Ok(self.take(1)?[0])
        }

        fn varint(&mut self) -> Result<u64> {
            let mut value = 0_u64;
            for shift in (0..64).step_by(7) {
                let byte = self.byte()?;
                let bits = u64::from(byte & 0x7f);
                ensure!(shift < 63 || bits <= 1, "callee answer varint overflows");
                value |= bits << shift;
                if byte & 0x80 == 0 {
                    ensure!(
                        byte != 0 || shift == 0,
                        "callee answer varint is not minimal"
                    );
                    return Ok(value);
                }
            }
            bail!("callee answer varint is too long")
        }

        /// A count of entries, each of which takes at least one byte.
        fn count(&mut self) -> Result<usize> {
            let count = self.varint()?;
            ensure!(
                count <= self.0.len() as u64,
                "callee answers declare too many entries"
            );
            Ok(count as usize)
        }

        fn string(&mut self) -> Result<String> {
            let length = self.varint()?;
            ensure!(length <= MAX_STRING_BYTES, "callee answer name is too long");
            String::from_utf8(self.take(length)?.to_vec()).context("callee answer is not UTF-8")
        }

        fn prototype(&mut self) -> Result<Prototype> {
            let parameters = self.byte()?;
            let variadic = match self.byte()? {
                0 => false,
                1 => true,
                _ => bail!("callee answer has an invalid variadic flag"),
            };
            let row = u32::try_from(self.varint()?).context("prototype row is too large")?;
            Ok(Prototype {
                parameters,
                variadic,
                row,
            })
        }

        fn start(&mut self) -> Result<StartAnswer> {
            Ok(match self.byte()? {
                0 => StartAnswer::Start(Start::Function),
                1 => StartAnswer::Start(Start::Go),
                2 => StartAnswer::Start(Start::Fragment),
                3 => StartAnswer::Declared,
                _ => bail!("callee answer has an invalid start kind"),
            })
        }

        fn option<T>(&mut self, read: impl FnOnce(&mut Self) -> Result<T>) -> Result<Option<T>> {
            match self.byte()? {
                0 => Ok(None),
                1 => read(self).map(Some),
                _ => bail!("callee answer has an invalid presence flag"),
            }
        }
    }

    fn push_names(out: &mut Vec<u8>, names: &BTreeMap<u64, String>, base: u64) {
        push_varint(out, names.len() as u64);
        let mut previous = base;
        for (&address, name) in names {
            push_varint(out, zigzag(address.wrapping_sub(previous) as i64));
            push_str(out, name);
            previous = address;
        }
    }

    fn push_prototypes(out: &mut Vec<u8>, prototypes: &BTreeMap<u64, Prototype>, base: u64) {
        push_varint(out, prototypes.len() as u64);
        let mut previous = base;
        for (&address, prototype) in prototypes {
            push_varint(out, zigzag(address.wrapping_sub(previous) as i64));
            push_prototype(out, prototype);
            previous = address;
        }
    }

    /// Entries keyed by address, in strictly increasing order, so that every
    /// log has exactly one encoding.
    fn read_keyed<'a, T>(
        input: &mut Reader<'a>,
        base: u64,
        mut read: impl FnMut(&mut Reader<'a>) -> Result<T>,
    ) -> Result<BTreeMap<u64, T>> {
        let count = input.count()?;
        let mut entries = BTreeMap::new();
        let mut previous = base;
        for index in 0..count {
            let address = previous.wrapping_add(unzigzag(input.varint()?) as u64);
            ensure!(
                index == 0 || address > previous,
                "callee answers are not in address order"
            );
            entries.insert(address, read(input)?);
            previous = address;
        }
        Ok(entries)
    }

    fn encode_unread_result_binary(unread: &UnreadResult, base: u64, out: &mut Vec<u8>) {
        let UnreadResult {
            calls,
            jumps,
            float_handed_on,
            vector,
            handed_on,
        } = unread;
        out.push(
            u8::from(*float_handed_on)
                | (u8::from(vector.is_some()) << 1)
                | (u8::from(!handed_on.is_empty()) << 2),
        );
        if let Some(slot) = vector {
            push_varint(out, *slot);
        }
        if !handed_on.is_empty() {
            push_varint(out, handed_on.len() as u64);
            for &address in handed_on {
                push_varint(out, zigzag(address.wrapping_sub(base) as i64));
            }
        }
        push_varint(out, calls.len() as u64);
        let mut previous = base;
        for &address in calls {
            push_varint(out, zigzag(address.wrapping_sub(previous) as i64));
            previous = address;
        }
        push_varint(out, jumps.len() as u64);
        let mut previous = base;
        for &address in jumps {
            push_varint(out, zigzag(address.wrapping_sub(previous) as i64));
            previous = address;
        }
    }

    fn decode_unread_result_binary(
        bytes: &[u8],
        base: u64,
        extended: bool,
    ) -> Result<UnreadResult> {
        let mut input = Reader(bytes);
        let flags = input.byte()?;
        ensure!(
            flags <= if extended { 7 } else { 1 },
            "invalid binary unread result float flag"
        );
        let float_handed_on = flags & 1 != 0;
        let vector = if flags & 2 != 0 {
            Some(input.varint()?)
        } else {
            None
        };
        // These addresses outlive the encoded slice. Reserve only the validated count.
        let mut handed_on = Vec::new();
        if flags & 4 != 0 {
            let count = input.count()?;
            ensure!(count > 0, "empty handed-on result section");
            handed_on.try_reserve_exact(count)?;
            for _ in 0..count {
                handed_on.push(base.wrapping_add(unzigzag(input.varint()?) as u64));
            }
        }
        let call_count = input.count()?;
        let mut calls = Vec::new();
        calls
            .try_reserve_exact(call_count)
            .context("allocating binary unread result calls")?;
        let mut previous = base;
        for _ in 0..call_count {
            let address = previous.wrapping_add(unzigzag(input.varint()?) as u64);
            calls.push(address);
            previous = address;
        }
        let jump_count = input.count()?;
        let mut jumps = Vec::new();
        jumps
            .try_reserve_exact(jump_count)
            .context("allocating binary unread result jumps")?;
        let mut previous = base;
        for _ in 0..jump_count {
            let address = previous.wrapping_add(unzigzag(input.varint()?) as u64);
            jumps.push(address);
            previous = address;
        }
        ensure!(
            input.0.is_empty(),
            "binary unread result has trailing bytes"
        );
        Ok(UnreadResult {
            calls,
            jumps,
            float_handed_on,
            vector,
            handed_on,
        })
    }

    impl CalleeLog {
        /// Whether every recorded preserved-register answer carries a tag of
        /// the rules `rules` records (`SemanticProfile::preserved_rules`):
        /// a log of one layer never holds another's answers.
        pub(crate) fn preserved_tags_match(
            &self,
            rules: Option<crate::callee_effects::PreservedRules>,
        ) -> bool {
            self.extension.callee_preserved.keys().all(|&(_, tag)| {
                crate::callee_effects::PreservedAbi::from_wire_tag(tag)
                    .is_some_and(|abi| Some(abi.rules()) == rules)
            })
        }

        /// Import answers are only requested by the strict table layer.
        pub(crate) fn imports_match(&self, strict_tables: bool) -> bool {
            strict_tables || self.render.import_stubs.is_empty()
        }

        pub(crate) fn go_inputs_match(
            &self,
            profile: &crate::decompile::profile::SemanticProfile,
        ) -> bool {
            if profile.has_frame_provenance() {
                return true;
            }
            // Only the provenance layer can record a physical prefix
            // without a multiword trace, including a single register.
            if profile.has_go_frames() {
                return !self
                    .extension
                    .callee_arities
                    .iter()
                    .any(|(&(_, tag), a)| tag == GO_AMD64_FRAME && a.reads == 1);
            }
            match self.extension.go_tag() {
                None => true,
                Some(GO_AMD64_FRAME) => false,
                Some(GO_AMD64_GROUPS) => profile.has_input_proofs(),
                Some(GO_AMD64_AREA) => profile.has_go_tail_inputs(),
                Some(GO_AMD64_SPILLS) => profile.has_go_spills(),
                Some(_) => profile.has_go_inputs(),
            }
        }

        /// Whether a declared start (code 3) appears only in a log of a
        /// profile that asks for it (bit 61).
        pub(crate) fn declared_starts_match(&self, static_jump_targets: bool) -> bool {
            static_jump_targets || !self.has_declared_starts()
        }

        fn has_declared_starts(&self) -> bool {
            self.starts
                .values()
                .any(|start| *start == StartAnswer::Declared)
        }

        pub(crate) fn is_empty(&self) -> bool {
            let Self {
                darwin_stack_checks,
                names,
                slot_names,
                starts,
                objc_selectors,
                objc_classes,
                address_prototypes,
                slot_prototypes,
                import_prototypes,
                argument_reads,
                inferred_names,
                extension,
                render: _,
            } = self;
            darwin_stack_checks.is_empty()
                && names.is_empty()
                && slot_names.is_empty()
                && starts.is_empty()
                && objc_selectors.is_empty()
                && objc_classes.is_empty()
                && address_prototypes.is_empty()
                && slot_prototypes.is_empty()
                && import_prototypes.is_empty()
                && argument_reads.is_empty()
                && inferred_names.is_empty()
                && extension.is_empty()
        }

        pub(crate) fn is_empty_for_v2(&self) -> bool {
            self.is_empty() && self.render.is_empty()
        }

        fn encode_core(&self, out: &mut Vec<u8>, entry: u64) {
            push_names(out, &self.names, entry);
            push_names(out, &self.slot_names, entry);
            push_starts(out, &self.starts, entry);
            push_names(out, &self.objc_selectors, entry);
            push_names(out, &self.objc_classes, entry);
            push_prototypes(out, &self.address_prototypes, entry);
            push_prototypes(out, &self.slot_prototypes, entry);
            push_varint(out, self.import_prototypes.len() as u64);
            for ((library, name, ordinal), prototype) in &self.import_prototypes {
                push_str(out, library);
                match name {
                    Some(name) => {
                        out.push(1);
                        push_str(out, name);
                    }
                    None => out.push(0),
                }
                match ordinal {
                    Some(ordinal) => {
                        out.push(1);
                        push_varint(out, u64::from(*ordinal));
                    }
                    None => out.push(0),
                }
                push_prototype(out, prototype);
            }
            push_varint(out, self.argument_reads.len() as u64);
            let mut previous = entry;
            for (&address, &mask) in &self.argument_reads {
                push_varint(out, zigzag(address.wrapping_sub(previous) as i64));
                push_varint(out, u64::from(mask));
                previous = address;
            }
        }

        fn encode_header(&self, version: u8, entry: u64) -> Vec<u8> {
            if self.darwin_stack_checks.is_empty() {
                vec![version]
            } else {
                let mut answers = vec![version];
                push_varint(&mut answers, self.darwin_stack_checks.len() as u64);
                let mut previous = entry;
                for &slot in self.darwin_stack_checks.keys() {
                    push_varint(&mut answers, zigzag(slot.wrapping_sub(previous) as i64));
                    previous = slot;
                }
                answers
            }
        }

        /// Whether the log holds a section added after version 10, which
        /// only version 12 carries; a declared start (start code 3) counts
        /// as one, so that no earlier layout ever holds it.
        fn has_late_sections(&self) -> bool {
            self.has_declared_starts()
                || self.extension.has_call_evidence()
                || !self.extension.msvc_x64_helpers.is_empty()
                || !self.extension.pe32_thunks.is_empty()
                || !self.extension.callee_preserved.is_empty()
                || self.render.has_late_answers()
                || self.extension.has_shown_arity()
        }

        pub(crate) fn encode(&self, entry: u64) -> Result<Vec<u8>> {
            if self.has_late_sections() {
                return self.encode_layout10(entry, true);
            }
            let has_binary_sigs = !self.extension.body_signatures.is_empty()
                || !self.extension.unread_results.is_empty();
            let has_arities = !self.extension.callee_arities.is_empty()
                || !self.extension.slot_local_targets.is_empty()
                || !self.extension.msvc_x64_helpers.is_empty()
                || !self.extension.pe32_thunks.is_empty();
            let version = if self.darwin_stack_checks.is_empty() {
                if has_binary_sigs {
                    BINARY_SIG_VERSION
                } else if has_arities {
                    CALLEE_ARITY_VERSION
                } else {
                    VERSION
                }
            } else if has_binary_sigs {
                DARWIN_STACK_CHECK_BINARY_SIG_VERSION
            } else if has_arities {
                DARWIN_STACK_CHECK_ARITY_VERSION
            } else {
                DARWIN_STACK_CHECK_VERSION
            };
            let mut out = self.encode_header(version, entry);
            self.encode_core(&mut out, entry);
            if !self.inferred_names.is_empty() || !self.extension.is_empty() {
                push_names(&mut out, &self.inferred_names, entry);
            }
            if !self.extension.is_empty() {
                self.extension.encode(&mut out, entry);
            }
            ensure!(
                out.len() as u64 <= super::MAX_CALLEE_LOG_BYTES,
                "serialized artifact exceeds storage limit"
            );
            Ok(out)
        }

        /// Encode for Semantic Store v2, including `render` answers when
        /// non-empty so offline replay reproduces every rendered token and
        /// line without touching `input.bin`.
        pub(crate) fn encode_v2(&self, entry: u64) -> Result<Vec<u8>> {
            if self.has_late_sections() {
                return self.encode_layout10(entry, true);
            }
            if self.render.is_empty() {
                return self.encode(entry);
            }
            self.encode_layout10(entry, false)
        }

        /// The version-10 layout: version 10 (11), or with `late` version 12
        /// (13), where the render section is written only when not empty.
        fn encode_layout10(&self, entry: u64, late: bool) -> Result<Vec<u8>> {
            let preserved = late && !self.extension.callee_preserved.is_empty();
            let shown = late && self.extension.has_shown_arity();
            let go = self.extension.go_tag();
            let version = match (late, self.darwin_stack_checks.is_empty()) {
                (true, true) if go == Some(GO_AMD64_FRAME) => GO_FRAME_VERSION,
                (true, false) if go == Some(GO_AMD64_FRAME) => DARWIN_STACK_CHECK_GO_FRAME_VERSION,
                (true, true) if go == Some(GO_AMD64_GROUPS) => GO_GROUPS_VERSION,
                (true, false) if go == Some(GO_AMD64_GROUPS) => {
                    DARWIN_STACK_CHECK_GO_GROUPS_VERSION
                }
                (true, true) if go == Some(GO_AMD64_AREA) => GO_AREA_VERSION,
                (true, false) if go == Some(GO_AMD64_AREA) => DARWIN_STACK_CHECK_GO_AREA_VERSION,
                (true, true) if go == Some(GO_AMD64_SPILLS) => GO_SPILLS_VERSION,
                (true, false) if go == Some(GO_AMD64_SPILLS) => {
                    DARWIN_STACK_CHECK_GO_SPILLS_VERSION
                }
                (true, true) if go.is_some() => GO_INPUTS_VERSION,
                (true, false) if go.is_some() => DARWIN_STACK_CHECK_GO_INPUTS_VERSION,
                (true, true) if !self.render.import_stubs.is_empty() => IMPORT_STUBS_VERSION,
                (true, false) if !self.render.import_stubs.is_empty() => {
                    DARWIN_STACK_CHECK_IMPORT_STUBS_VERSION
                }
                (true, true) if self.extension.has_call_evidence() => CALL_EVIDENCE_VERSION,
                (true, false) if self.extension.has_call_evidence() => {
                    DARWIN_STACK_CHECK_CALL_EVIDENCE_VERSION
                }
                (false, true) => RENDER_ANSWERS_VERSION,
                (false, false) => DARWIN_STACK_CHECK_RENDER_ANSWERS_VERSION,
                (true, true) if preserved => CALLEE_PRESERVED_VERSION,
                (true, false) if preserved => DARWIN_STACK_CHECK_CALLEE_PRESERVED_VERSION,
                (true, true) if shown => SHOWN_ARITY_VERSION,
                (true, false) if shown => DARWIN_STACK_CHECK_SHOWN_ARITY_VERSION,
                (true, true) => LATE_SECTIONS_VERSION,
                (true, false) => DARWIN_STACK_CHECK_LATE_SECTIONS_VERSION,
            };
            let mut out = self.encode_header(version, entry);
            self.encode_core(&mut out, entry);
            let render = !self.render.is_empty();
            let mut section_flags = if render { 0x04_u8 } else { 0 };
            if !self.inferred_names.is_empty() {
                section_flags |= 0x01;
            }
            if !self.extension.is_empty() {
                section_flags |= 0x02;
            }
            out.push(section_flags);
            if !self.inferred_names.is_empty() {
                push_names(&mut out, &self.inferred_names, entry);
            }
            if !self.extension.is_empty() {
                let mut ext = Vec::new();
                self.extension.encode(&mut ext, entry);
                push_varint(&mut out, ext.len() as u64);
                out.extend_from_slice(&ext);
            }
            if render {
                self.render.encode(&mut out, entry);
            }
            ensure!(
                out.len() as u64 <= super::MAX_CALLEE_LOG_BYTES,
                "serialized artifact exceeds storage limit"
            );
            Ok(out)
        }

        pub(super) fn decode_for(
            bytes: &[u8],
            entry: u64,
            profile: &crate::decompile::profile::SemanticProfile,
        ) -> Result<Self> {
            let log = Self::decode(bytes, entry)?;
            ensure!(
                log.go_inputs_match(profile),
                "recorded Go inputs belong to another layer"
            );
            Ok(log)
        }

        pub(crate) fn decode(bytes: &[u8], entry: u64) -> Result<Self> {
            let mut input = Reader(bytes);
            let version = input.byte()?;
            let frame = matches!(
                version,
                GO_FRAME_VERSION | DARWIN_STACK_CHECK_GO_FRAME_VERSION
            );
            let groups = matches!(
                version,
                GO_GROUPS_VERSION | DARWIN_STACK_CHECK_GO_GROUPS_VERSION
            );
            let area = matches!(
                version,
                GO_AREA_VERSION | DARWIN_STACK_CHECK_GO_AREA_VERSION
            );
            let spills = matches!(
                version,
                GO_SPILLS_VERSION | DARWIN_STACK_CHECK_GO_SPILLS_VERSION
            );
            let go_inputs = frame
                || groups
                || area
                || spills
                || matches!(
                    version,
                    GO_INPUTS_VERSION | DARWIN_STACK_CHECK_GO_INPUTS_VERSION
                );
            let imports = matches!(
                version,
                IMPORT_STUBS_VERSION | DARWIN_STACK_CHECK_IMPORT_STUBS_VERSION
            );
            let allow_call_evidence = go_inputs
                || imports
                || matches!(
                    version,
                    CALL_EVIDENCE_VERSION | DARWIN_STACK_CHECK_CALL_EVIDENCE_VERSION
                );
            let allow_preserved = allow_call_evidence
                || matches!(
                    version,
                    CALLEE_PRESERVED_VERSION | DARWIN_STACK_CHECK_CALLEE_PRESERVED_VERSION
                );
            let shown_arity = allow_preserved
                || matches!(
                    version,
                    SHOWN_ARITY_VERSION | DARWIN_STACK_CHECK_SHOWN_ARITY_VERSION
                );
            let late = shown_arity
                || matches!(
                    version,
                    LATE_SECTIONS_VERSION | DARWIN_STACK_CHECK_LATE_SECTIONS_VERSION
                );
            let has_render = late
                || matches!(
                    version,
                    RENDER_ANSWERS_VERSION | DARWIN_STACK_CHECK_RENDER_ANSWERS_VERSION
                );
            let binary_sigs = has_render
                || matches!(
                    version,
                    BINARY_SIG_VERSION | DARWIN_STACK_CHECK_BINARY_SIG_VERSION
                );
            let darwin_stack_checks = match version {
                VERSION
                | CALLEE_ARITY_VERSION
                | BINARY_SIG_VERSION
                | RENDER_ANSWERS_VERSION
                | LATE_SECTIONS_VERSION
                | SHOWN_ARITY_VERSION
                | CALLEE_PRESERVED_VERSION
                | CALL_EVIDENCE_VERSION
                | IMPORT_STUBS_VERSION
                | GO_INPUTS_VERSION
                | GO_AREA_VERSION
                | GO_GROUPS_VERSION
                | GO_FRAME_VERSION
                | GO_SPILLS_VERSION => BTreeMap::new(),
                DARWIN_STACK_CHECK_VERSION
                | DARWIN_STACK_CHECK_ARITY_VERSION
                | DARWIN_STACK_CHECK_BINARY_SIG_VERSION
                | DARWIN_STACK_CHECK_RENDER_ANSWERS_VERSION
                | DARWIN_STACK_CHECK_LATE_SECTIONS_VERSION
                | DARWIN_STACK_CHECK_SHOWN_ARITY_VERSION
                | DARWIN_STACK_CHECK_CALLEE_PRESERVED_VERSION
                | DARWIN_STACK_CHECK_CALL_EVIDENCE_VERSION
                | DARWIN_STACK_CHECK_IMPORT_STUBS_VERSION
                | DARWIN_STACK_CHECK_GO_INPUTS_VERSION
                | DARWIN_STACK_CHECK_GO_AREA_VERSION
                | DARWIN_STACK_CHECK_GO_GROUPS_VERSION
                | DARWIN_STACK_CHECK_GO_FRAME_VERSION
                | DARWIN_STACK_CHECK_GO_SPILLS_VERSION => {
                    let slots = read_keyed(&mut input, entry, |_| Ok(()))?;
                    ensure!(!slots.is_empty(), "empty Darwin stack-check answers");
                    slots
                }
                _ => bail!("unsupported callee answer version"),
            };
            let names = read_keyed(&mut input, entry, Reader::string)?;
            let slot_names = read_keyed(&mut input, entry, Reader::string)?;
            let starts = read_keyed(&mut input, entry, Reader::start)?;
            let objc_selectors = read_keyed(&mut input, entry, Reader::string)?;
            let objc_classes = read_keyed(&mut input, entry, Reader::string)?;
            let address_prototypes = read_keyed(&mut input, entry, Reader::prototype)?;
            let slot_prototypes = read_keyed(&mut input, entry, Reader::prototype)?;
            let count = input.count()?;
            let mut import_prototypes = BTreeMap::new();
            let mut previous: Option<ImportKey> = None;
            for _ in 0..count {
                let library = input.string()?;
                let name = input.option(Reader::string)?;
                let ordinal = input.option(|input| {
                    u16::try_from(input.varint()?).context("import ordinal is too large")
                })?;
                let key = (library, name, ordinal);
                ensure!(
                    previous.as_ref().is_none_or(|previous| *previous < key),
                    "callee answers are not in import order"
                );
                previous = Some(key.clone());
                import_prototypes.insert(key, input.prototype()?);
            }
            let argument_reads = read_keyed(&mut input, entry, |input| {
                u32::try_from(input.varint()?).context("argument read mask is too large")
            })?;
            let (inferred_names, extension, render) = if has_render {
                let section_flags = input.byte()?;
                // Version 10 always holds render answers; version 12 may not.
                ensure!(
                    (late || (section_flags & 0x04) != 0) && (section_flags & !0x07) == 0,
                    "callee answers have invalid v10 section flags"
                );
                let inferred_names = if (section_flags & 0x01) != 0 {
                    let names = read_keyed(&mut input, entry, Reader::string)?;
                    ensure!(!names.is_empty(), "callee answers have an empty section");
                    names
                } else {
                    BTreeMap::new()
                };
                let extension = if (section_flags & 0x02) != 0 {
                    let ext_len = input.varint()?;
                    ensure!(
                        ext_len > 0 && ext_len <= super::MAX_CALLEE_LOG_BYTES,
                        "callee answers extension length is invalid"
                    );
                    let mut ext_reader = Reader(input.take(ext_len)?);
                    let ext = Extension::decode(
                        &mut ext_reader,
                        entry,
                        true,
                        shown_arity,
                        allow_preserved,
                        allow_call_evidence,
                    )?;
                    ensure!(
                        ext_reader.0.is_empty(),
                        "callee answers extension has trailing bytes"
                    );
                    ensure!(!ext.is_empty(), "callee answers have empty extension");
                    ext
                } else {
                    Extension::default()
                };
                let render = if (section_flags & 0x04) != 0 {
                    RenderAnswers::decode(&mut input, entry, late)?
                } else {
                    RenderAnswers::default()
                };
                (inferred_names, extension, render)
            } else {
                let inferred_names = if input.0.is_empty() {
                    BTreeMap::new()
                } else {
                    let names = read_keyed(&mut input, entry, Reader::string)?;
                    // Present only when not empty or followed by the extension:
                    // one encoding per log.
                    ensure!(
                        !names.is_empty() || !input.0.is_empty(),
                        "callee answers have an empty section"
                    );
                    names
                };
                let extension = if input.0.is_empty() {
                    Extension::default()
                } else {
                    Extension::decode(&mut input, entry, binary_sigs, false, false, false)?
                };
                (inferred_names, extension, RenderAnswers::default())
            };
            ensure!(input.0.is_empty(), "callee answers have trailing bytes");
            if matches!(
                version,
                CALLEE_ARITY_VERSION | DARWIN_STACK_CHECK_ARITY_VERSION
            ) {
                ensure!(
                    !extension.callee_arities.is_empty()
                        || !extension.slot_local_targets.is_empty()
                        || !extension.msvc_x64_helpers.is_empty()
                        || !extension.pe32_thunks.is_empty(),
                    "callee answers declare arity version with empty arity tables"
                );
            }
            // The last nonempty section determines the canonical version.
            let go = extension.go_tag();
            ensure!(
                go_inputs == go.is_some()
                    && spills == (go == Some(GO_AMD64_SPILLS))
                    && area == (go == Some(GO_AMD64_AREA))
                    && groups == (go == Some(GO_AMD64_GROUPS))
                    && frame == (go == Some(GO_AMD64_FRAME)),
                "Go input answers disagree with the journal version"
            );
            ensure!(
                go_inputs || imports != render.import_stubs.is_empty(),
                "import stub answers disagree with the journal version"
            );
            ensure!(
                allow_call_evidence == (imports || extension.has_call_evidence()),
                "callee answers declare a call evidence version without call evidence"
            );
            ensure!(
                allow_preserved == (allow_call_evidence || !extension.callee_preserved.is_empty()),
                "callee answers declare preserved-register version without preserved-register answers"
            );
            if !allow_preserved {
                ensure!(
                    shown_arity == extension.has_shown_arity(),
                    "callee answers declare shown-arity version without shown-arity answers"
                );
            }
            if matches!(
                version,
                BINARY_SIG_VERSION | DARWIN_STACK_CHECK_BINARY_SIG_VERSION
            ) {
                ensure!(
                    !extension.body_signatures.is_empty() || !extension.unread_results.is_empty(),
                    "callee answers declare binary signature version with empty signature tables"
                );
            }
            let log = Self {
                darwin_stack_checks,
                names,
                slot_names,
                starts,
                objc_selectors,
                objc_classes,
                address_prototypes,
                slot_prototypes,
                import_prototypes,
                argument_reads,
                inferred_names,
                extension,
                render,
            };
            // One encoding per log: version 12 only for a late section.
            ensure!(
                !late || log.has_late_sections(),
                "callee answers declare version 12 without a late section"
            );
            ensure!(
                late || !log.has_declared_starts(),
                "callee answers hold a declared start before version 12"
            );
            Ok(log)
        }
    }

    /// Replays the recorded answers. A question the log does not hold was
    /// answered with nothing when the log was recorded.
    impl CalleeSource for CalleeLog {
        fn darwin_stack_check_slot(&self, slot: u64) -> bool {
            self.darwin_stack_checks.contains_key(&slot)
        }

        fn name(&self, address: u64) -> Option<String> {
            self.names.get(&address).cloned()
        }

        fn slot_name(&self, slot: u64) -> Option<String> {
            self.slot_names.get(&slot).cloned()
        }

        fn slot_local_target(&self, slot: u64) -> Option<u64> {
            self.extension.slot_local_targets.get(&slot).copied()
        }

        fn pe32_import_thunk(&self, address: u64) -> Option<Pe32ImportThunk> {
            self.extension.pe32_thunks.get(&address).cloned()
        }

        fn msvc_x64_helper(&self, address: u64) -> Option<MsvcX64Helper> {
            self.extension.msvc_x64_helpers.get(&address).copied()
        }

        fn inferred_name(&self, address: u64) -> Option<String> {
            self.inferred_names.get(&address).cloned()
        }

        fn defined_name(&self, address: u64) -> Option<String> {
            self.extension.defined_names.get(&address).cloned()
        }

        fn name_evidence(&self, address: u64) -> Option<String> {
            self.extension.name_evidence.get(&address).cloned()
        }

        fn data_slot_name(&self, slot: u64) -> Option<String> {
            self.extension.data_slot_names.get(&slot).cloned()
        }

        fn delay_thunk(&self, entry: u64) -> Option<(u64, u64)> {
            self.extension.delay_thunks.get(&entry).copied()
        }

        fn delay_target(&self, merge: u64, row: u64) -> Option<String> {
            self.extension
                .delay_targets
                .get(&row)
                .filter(|(recorded, _)| *recorded == merge)
                .map(|(_, name)| name.clone())
        }

        fn objc_arc_register(&self, address: u64) -> Option<ObjcArcRegister> {
            self.extension.objc_arc_registers.get(&address).copied()
        }

        fn guard_dispatch_start(&self, address: u64) -> bool {
            self.extension.guard_dispatch.get(&address) == Some(&0)
        }

        fn guard_dispatch_slot(&self, slot: u64) -> bool {
            self.extension.guard_dispatch.get(&slot) == Some(&1)
        }

        /// The recorded answer alone: not derived from the recorded name,
        /// which the source that answered may have overridden.
        fn start(&self, address: u64) -> Option<Start> {
            match self.starts.get(&address) {
                Some(&StartAnswer::Start(start)) => Some(start),
                Some(StartAnswer::Declared) | None => None,
            }
        }

        fn is_import_stub(&self, address: u64) -> bool {
            self.render.import_stubs.contains(&address)
        }

        fn declared_start(&self, address: u64) -> bool {
            self.starts.get(&address) == Some(&StartAnswer::Declared)
        }

        fn objc_selector(&self, slot: u64) -> Option<String> {
            self.objc_selectors.get(&slot).cloned()
        }

        fn objc_class_ref(&self, slot: u64) -> Option<String> {
            self.objc_classes.get(&slot).cloned()
        }

        fn prototype(&self, callee: &Callee<'_>) -> Option<Prototype> {
            match *callee {
                Callee::Import {
                    library,
                    name,
                    ordinal,
                } => self
                    .import_prototypes
                    .get(&(library.to_owned(), name.map(str::to_owned), ordinal))
                    .copied(),
                Callee::Address(address) => self.address_prototypes.get(&address).copied(),
                Callee::Slot(slot) => self.slot_prototypes.get(&slot).copied(),
            }
        }

        fn argument_reads(&self, address: u64, _convention: CallConvention) -> Option<u32> {
            self.argument_reads.get(&address).copied()
        }

        fn callee_arity(&self, address: u64, convention: CallConvention) -> Option<CalleeArity> {
            let tag = convention_tag(convention);
            self.extension
                .callee_arities
                .get(&(address, tag))
                .or_else(|| self.extension.callee_arities.get(&(address, 0)))
                .copied()
        }

        fn shown_arity(&self, address: u64, convention: CallConvention) -> Option<CalleeArity> {
            match shown_arity_tag(convention) {
                Some(tag) => self.extension.callee_arities.get(&(address, tag)).copied(),
                None => self.callee_arity(address, convention),
            }
        }

        /// A log holds the answers of the one profile it was recorded under:
        /// a strict profile's log (its own callee digest) holds the strict
        /// answers under the same tags.
        fn strict_shown_arity(
            &self,
            address: u64,
            convention: CallConvention,
        ) -> Option<CalleeArity> {
            self.shown_arity(address, convention)
        }

        fn go_spilled_inputs(&self, address: u64) -> Option<u8> {
            let answer = self
                .extension
                .callee_arities
                .get(&(address, GO_AMD64_SPILLS))?;
            u8::try_from(answer.reads.count_ones()).ok()
        }

        fn go_area_words(&self, address: u64) -> Option<u8> {
            let answer = self
                .extension
                .callee_arities
                .get(&(address, GO_AMD64_AREA))?;
            u8::try_from(answer.reads).ok()
        }

        fn go_frame(&self, address: u64) -> Option<crate::go_pclntab::GoFrame> {
            let answer = self
                .extension
                .callee_arities
                .get(&(address, GO_AMD64_FRAME))?;
            crate::go_pclntab::GoFrame::decode(answer.reads)
        }

        fn go_input_groups(&self, address: u64) -> Option<crate::go_pclntab::GoGroups> {
            let answer = self
                .extension
                .callee_arities
                .get(&(address, GO_AMD64_GROUPS))?;
            crate::go_pclntab::GoGroups::from_mask(answer.reads)
        }

        fn closed_argument_reads(&self, address: u64, _convention: CallConvention) -> Option<u32> {
            self.extension.closed_argument_reads.get(&address).copied()
        }

        fn resource_note(&self, query: u64) -> Option<String> {
            self.extension.resource_notes.get(&query).cloned()
        }

        /// A log is recorded under one profile: the answer is that run's.
        fn body_signature(
            &self,
            address: u64,
            _profile: &'static crate::decompile::profile::SemanticProfile,
        ) -> Option<Arc<BodySignature>> {
            self.extension.body_signatures.get(&address).map(Arc::clone)
        }

        fn unread_result(&self, address: u64) -> Option<Arc<UnreadResult>> {
            self.extension.unread_results.get(&address).map(Arc::clone)
        }

        fn second_result(&self, address: u64) -> Option<Arc<SecondResult>> {
            let json = self.extension.second_results.get(&address)?;
            serde_json::from_str(json).ok().map(Arc::new)
        }

        fn function_start(&self, address: u64) -> Option<(String, bool)> {
            self.render.function_starts.get(&address).cloned()
        }

        fn returns_void(&self, callee: &Callee<'_>) -> bool {
            match *callee {
                Callee::Address(address) => self.render.void_addresses.contains(&address),
                Callee::Slot(slot) => self.render.void_slots.contains(&slot),
                Callee::Import {
                    library,
                    name,
                    ordinal,
                } => holds_import(&self.render.void_imports, library, name, ordinal),
            }
        }

        fn local_plt_target(&self, address: u64) -> Option<u64> {
            self.render.plt_targets.get(&address).copied()
        }

        fn callee_preserved(
            &self,
            address: u64,
            abi: crate::callee_effects::PreservedAbi,
            wanted: u64,
        ) -> u64 {
            self.extension
                .callee_preserved
                .get(&(address, abi.wire_tag()))
                .copied()
                .unwrap_or(0)
                & wanted
        }

        fn string_at(&self, address: u64) -> Option<(String, bool)> {
            self.render.strings.get(&address).cloned()
        }

        fn data_name(&self, address: u64) -> Option<String> {
            self.render.data_names.get(&address).cloned()
        }

        fn constant_literals(&self) -> Option<&dyn LiteralSource> {
            self.render
                .has_literal_source
                .then_some(self as &dyn LiteralSource)
        }

        fn address_name(&self, address: u64) -> Option<AddressName> {
            self.render.address_names.get(&address).cloned()
        }
    }

    impl LiteralSource for CalleeLog {
        fn string_window(&self, address: u64, max: usize) -> Option<StringWindow> {
            let max = u32::try_from(max).unwrap_or(u32::MAX);
            self.render
                .string_windows
                .get(&(address, max, false))
                .map(RecordedStringWindow::to_window)
        }

        fn layer_string_window(&self, address: u64, max: usize) -> Option<StringWindow> {
            let max = u32::try_from(max).unwrap_or(u32::MAX);
            self.render
                .string_windows
                .get(&(address, max, true))
                .map(RecordedStringWindow::to_window)
        }

        fn data_symbol(&self, address: u64) -> Option<(u64, String)> {
            self.render.data_symbols.get(&address).cloned()
        }

        fn import_pointer(&self, slot: u64) -> Option<&ImportPointer> {
            self.render.import_pointers.get(&slot)
        }

        fn read_only_value(&self, address: u64, bits: u16) -> Option<u128> {
            self.render
                .read_only_values
                .get(&(address, bits))
                .map(|&value| u128::from(value))
        }
    }

    /// Whether an import is in a set of them, without copying its names:
    /// the set is ordered by library first, so the walk stops past it.
    fn holds_import(
        imports: &BTreeSet<ImportKey>,
        library: &str,
        name: Option<&str>,
        ordinal: Option<u16>,
    ) -> bool {
        imports
            .iter()
            .skip_while(|(held, ..)| held.as_str() < library)
            .take_while(|(held, ..)| held == library)
            .any(|(_, held_name, held_ordinal)| {
                held_name.as_deref() == name && *held_ordinal == ordinal
            })
    }

    /// A callee source that records the answers of another.
    pub(crate) struct Recording<'a> {
        inner: &'a dyn CalleeSource,
        /// Whether the run also gives and keeps the answers recorded runs
        /// lost before the `recorded-answers/v1` digest
        /// (`callees::records_every_answer`). Under an earlier profile they
        /// stay unanswered, so a sweep under an earlier key prints what it
        /// printed.
        every_answer: bool,
        log: RefCell<CalleeLog>,
    }

    impl<'a> Recording<'a> {
        fn record_groups(
            &self,
            address: u64,
            groups: crate::go_pclntab::GoGroups,
        ) -> crate::go_pclntab::GoGroups {
            self.log.borrow_mut().extension.callee_arities.insert(
                (address, GO_AMD64_GROUPS),
                CalleeArity {
                    reads: u32::from(groups.mask()),
                    exact: true,
                    exact_extended: true,
                },
            );
            groups
        }

        // Each profile asks just one frame question. Alignment changes
        // the proof, while the recorded register count has the same domain.
        fn record_frame(
            &self,
            address: u64,
            frame: crate::go_pclntab::GoFrame,
        ) -> crate::go_pclntab::GoFrame {
            use crate::go_pclntab::GoFrame;
            let (GoFrame::Spills(n) | GoFrame::Stack(n)) = frame;
            self.log.borrow_mut().extension.callee_arities.insert(
                (address, GO_AMD64_FRAME),
                CalleeArity {
                    reads: u32::from(n),
                    exact: true,
                    exact_extended: true,
                },
            );
            frame
        }

        /// A recording that gives and keeps every answer.
        #[cfg(test)]
        pub(crate) fn new(inner: &'a dyn CalleeSource) -> Self {
            Self::with_every_answer(inner, true)
        }

        /// A recording for a run under `profile`.
        pub(crate) fn for_profile(
            inner: &'a dyn CalleeSource,
            profile: &crate::decompile::profile::SemanticProfile,
        ) -> Self {
            Self::with_every_answer(
                inner,
                crate::decompile::callees::records_every_answer(profile),
            )
        }

        fn with_every_answer(inner: &'a dyn CalleeSource, every_answer: bool) -> Self {
            Self {
                inner,
                every_answer,
                log: RefCell::default(),
            }
        }

        pub(crate) fn into_log(self) -> CalleeLog {
            self.log.into_inner()
        }

        /// Keep a shown-arity answer under its tag. A log is recorded under
        /// one profile, so the plain and the strict answers never meet in
        /// one log.
        fn record_shown_arity(
            &self,
            address: u64,
            convention: CallConvention,
            answer: Option<CalleeArity>,
        ) {
            if let Some(arity) = answer {
                let tag = shown_arity_tag(convention).unwrap_or(convention_tag(convention));
                self.log
                    .borrow_mut()
                    .extension
                    .callee_arities
                    .insert((address, tag), arity);
            }
        }
    }

    impl LiteralSource for Recording<'_> {
        fn string_window(&self, address: u64, max: usize) -> Option<StringWindow> {
            let answer = self
                .inner
                .constant_literals()?
                .string_window(address, max)?;
            let max_u32 = u32::try_from(max).unwrap_or(u32::MAX);
            self.log.borrow_mut().render.string_windows.insert(
                (address, max_u32, false),
                RecordedStringWindow::from_window(address, &answer, false),
            );
            Some(answer)
        }

        fn layer_string_window(&self, address: u64, max: usize) -> Option<StringWindow> {
            let answer = self
                .inner
                .constant_literals()?
                .layer_string_window(address, max)?;
            let max_u32 = u32::try_from(max).unwrap_or(u32::MAX);
            self.log.borrow_mut().render.string_windows.insert(
                (address, max_u32, true),
                RecordedStringWindow::from_window(address, &answer, true),
            );
            Some(answer)
        }

        fn data_symbol(&self, address: u64) -> Option<(u64, String)> {
            let answer = self.inner.constant_literals()?.data_symbol(address)?;
            self.log
                .borrow_mut()
                .render
                .data_symbols
                .insert(address, answer.clone());
            Some(answer)
        }

        fn import_pointer(&self, slot: u64) -> Option<&ImportPointer> {
            if !self.every_answer {
                return None;
            }
            let answer = self.inner.constant_literals()?.import_pointer(slot)?;
            // Cloned into the log, which outlives the source it records.
            self.log
                .borrow_mut()
                .render
                .import_pointers
                .insert(slot, answer.clone());
            Some(answer)
        }

        fn read_only_value(&self, address: u64, bits: u16) -> Option<u128> {
            if !self.every_answer {
                return None;
            }
            let answer = self
                .inner
                .constant_literals()?
                .read_only_value(address, bits)?;
            // The answer is at most `bits` (64 at most) wide: a wider one, or
            // a width outside 8 to 64, is not recorded and not given, so a
            // replay answers as the run did.
            let recorded = u64::try_from(answer).ok().filter(|_| {
                matches!(bits, 8 | 16 | 32 | 64) && (bits == 64 || answer >> bits == 0)
            })?;
            self.log
                .borrow_mut()
                .render
                .read_only_values
                .insert((address, bits), recorded);
            Some(answer)
        }
    }

    impl CalleeSource for Recording<'_> {
        fn returns_void(&self, callee: &Callee<'_>) -> bool {
            let answer = self.every_answer && self.inner.returns_void(callee);
            if answer {
                let mut log = self.log.borrow_mut();
                let render = &mut log.render;
                match *callee {
                    Callee::Address(address) => {
                        render.void_addresses.insert(address);
                    }
                    Callee::Slot(slot) => {
                        render.void_slots.insert(slot);
                    }
                    Callee::Import {
                        library,
                        name,
                        ordinal,
                    } => {
                        // Each call of an import asks again: the names are
                        // copied the first time only.
                        if !holds_import(&render.void_imports, library, name, ordinal) {
                            render.void_imports.insert((
                                library.to_owned(),
                                name.map(str::to_owned),
                                ordinal,
                            ));
                        }
                    }
                }
            }
            answer
        }

        fn local_plt_target(&self, address: u64) -> Option<u64> {
            if !self.every_answer {
                return None;
            }
            let answer = self.inner.local_plt_target(address);
            if let Some(target) = answer {
                self.log
                    .borrow_mut()
                    .render
                    .plt_targets
                    .insert(address, target);
            }
            answer
        }

        fn is_import_stub(&self, address: u64) -> bool {
            let imported = self.inner.is_import_stub(address);
            if imported {
                self.log.borrow_mut().render.import_stubs.insert(address);
            }
            imported
        }

        fn callee_preserved(
            &self,
            address: u64,
            abi: crate::callee_effects::PreservedAbi,
            wanted: u64,
        ) -> u64 {
            let mask = self.inner.callee_preserved(address, abi, wanted) & abi.valid_mask();
            if mask != 0 {
                *self
                    .log
                    .borrow_mut()
                    .extension
                    .callee_preserved
                    .entry((address, abi.wire_tag()))
                    .or_insert(0) |= mask;
            }
            mask
        }

        fn string_at(&self, address: u64) -> Option<(String, bool)> {
            if !self.every_answer {
                return None;
            }
            let answer = self.inner.string_at(address);
            if let Some(found) = &answer {
                self.log
                    .borrow_mut()
                    .render
                    .strings
                    .insert(address, found.clone());
            }
            answer
        }

        fn data_name(&self, address: u64) -> Option<String> {
            if !self.every_answer {
                return None;
            }
            let answer = self.inner.data_name(address);
            if let Some(name) = &answer {
                self.log
                    .borrow_mut()
                    .render
                    .data_names
                    .insert(address, name.clone());
            }
            answer
        }

        fn constant_literals(&self) -> Option<&dyn LiteralSource> {
            if self.inner.constant_literals().is_some() {
                self.log.borrow_mut().render.has_literal_source = true;
                Some(self)
            } else {
                None
            }
        }

        fn function_start(&self, address: u64) -> Option<(String, bool)> {
            let answer = self.inner.function_start(address);
            if let Some(found) = &answer {
                self.log
                    .borrow_mut()
                    .render
                    .function_starts
                    .insert(address, found.clone());
            }
            answer
        }

        fn address_name(&self, address: u64) -> Option<AddressName> {
            let answer = self.inner.address_name(address);
            if let Some(found) = &answer {
                self.log
                    .borrow_mut()
                    .render
                    .address_names
                    .insert(address, found.clone());
            }
            answer
        }

        fn guard_dispatch_start(&self, address: u64) -> bool {
            let answer = self.inner.guard_dispatch_start(address);
            if answer {
                self.log
                    .borrow_mut()
                    .extension
                    .guard_dispatch
                    .insert(address, 0);
            }
            answer
        }

        fn guard_dispatch_slot(&self, slot: u64) -> bool {
            let answer = self.inner.guard_dispatch_slot(slot);
            if answer {
                self.log
                    .borrow_mut()
                    .extension
                    .guard_dispatch
                    .insert(slot, 1);
            }
            answer
        }

        fn darwin_stack_check_slot(&self, slot: u64) -> bool {
            let proven = self.inner.darwin_stack_check_slot(slot);
            if proven {
                self.log.borrow_mut().darwin_stack_checks.insert(slot, ());
            }
            proven
        }

        fn name(&self, address: u64) -> Option<String> {
            let answer = self.inner.name(address);
            if let Some(name) = &answer {
                self.log.borrow_mut().names.insert(address, name.clone());
            }
            answer
        }

        fn slot_name(&self, slot: u64) -> Option<String> {
            let answer = self.inner.slot_name(slot);
            if let Some(name) = &answer {
                self.log.borrow_mut().slot_names.insert(slot, name.clone());
            }
            answer
        }

        fn slot_local_target(&self, slot: u64) -> Option<u64> {
            let answer = self.inner.slot_local_target(slot);
            if let Some(target) = answer {
                self.log
                    .borrow_mut()
                    .extension
                    .slot_local_targets
                    .insert(slot, target);
            }
            answer
        }

        fn pe32_import_thunk(&self, address: u64) -> Option<Pe32ImportThunk> {
            let answer = self.inner.pe32_import_thunk(address);
            if let Some(thunk) = &answer {
                self.log
                    .borrow_mut()
                    .extension
                    .pe32_thunks
                    .insert(address, thunk.clone());
            }
            answer
        }

        fn msvc_x64_helper(&self, address: u64) -> Option<MsvcX64Helper> {
            let answer = self.inner.msvc_x64_helper(address);
            if let Some(helper) = answer {
                self.log
                    .borrow_mut()
                    .extension
                    .msvc_x64_helpers
                    .insert(address, helper);
            }
            answer
        }

        fn inferred_name(&self, address: u64) -> Option<String> {
            let answer = self.inner.inferred_name(address);
            if let Some(name) = &answer {
                self.log
                    .borrow_mut()
                    .inferred_names
                    .insert(address, name.clone());
            }
            answer
        }

        fn defined_name(&self, address: u64) -> Option<String> {
            let answer = self.inner.defined_name(address);
            if let Some(name) = &answer {
                self.log
                    .borrow_mut()
                    .extension
                    .defined_names
                    .insert(address, name.clone());
            }
            answer
        }

        fn name_evidence(&self, address: u64) -> Option<String> {
            let answer = self.inner.name_evidence(address);
            if let Some(evidence) = &answer {
                self.log
                    .borrow_mut()
                    .extension
                    .name_evidence
                    .insert(address, evidence.clone());
            }
            answer
        }

        fn data_slot_name(&self, slot: u64) -> Option<String> {
            let answer = self.inner.data_slot_name(slot);
            if let Some(name) = &answer {
                self.log
                    .borrow_mut()
                    .extension
                    .data_slot_names
                    .insert(slot, name.clone());
            }
            answer
        }

        fn delay_thunk(&self, entry: u64) -> Option<(u64, u64)> {
            let answer = self.inner.delay_thunk(entry);
            if let Some(thunk) = answer {
                self.log
                    .borrow_mut()
                    .extension
                    .delay_thunks
                    .insert(entry, thunk);
            }
            answer
        }

        fn delay_target(&self, merge: u64, row: u64) -> Option<String> {
            let answer = self.inner.delay_target(merge, row);
            if let Some(name) = &answer {
                self.log
                    .borrow_mut()
                    .extension
                    .delay_targets
                    .insert(row, (merge, name.clone()));
            }
            answer
        }

        fn objc_arc_register(&self, address: u64) -> Option<ObjcArcRegister> {
            let answer = self.inner.objc_arc_register(address);
            if let Some(answer) = answer {
                self.log
                    .borrow_mut()
                    .extension
                    .objc_arc_registers
                    .insert(address, answer);
            }
            answer
        }

        fn start(&self, address: u64) -> Option<Start> {
            let answer = self.inner.start(address);
            if let Some(start) = answer {
                self.log
                    .borrow_mut()
                    .starts
                    .insert(address, StartAnswer::Start(start));
            }
            answer
        }

        /// Asked only where `start` answered nothing
        /// (`structure_tail::DeclaredStarts`), so the two never meet at
        /// one address.
        fn declared_start(&self, address: u64) -> bool {
            let answer = self.inner.declared_start(address);
            if answer {
                self.log
                    .borrow_mut()
                    .starts
                    .entry(address)
                    .or_insert(StartAnswer::Declared);
            }
            answer
        }

        fn objc_selector(&self, slot: u64) -> Option<String> {
            let answer = self.inner.objc_selector(slot);
            if let Some(selector) = &answer {
                self.log
                    .borrow_mut()
                    .objc_selectors
                    .insert(slot, selector.clone());
            }
            answer
        }

        fn objc_class_ref(&self, slot: u64) -> Option<String> {
            let answer = self.inner.objc_class_ref(slot);
            if let Some(class) = &answer {
                self.log
                    .borrow_mut()
                    .objc_classes
                    .insert(slot, class.clone());
            }
            answer
        }

        fn prototype(&self, callee: &Callee<'_>) -> Option<Prototype> {
            let answer = self.inner.prototype(callee);
            if let Some(prototype) = answer {
                let mut log = self.log.borrow_mut();
                match *callee {
                    Callee::Import {
                        library,
                        name,
                        ordinal,
                    } => {
                        log.import_prototypes.insert(
                            (library.to_owned(), name.map(str::to_owned), ordinal),
                            prototype,
                        );
                    }
                    Callee::Address(address) => {
                        log.address_prototypes.insert(address, prototype);
                    }
                    Callee::Slot(slot) => {
                        log.slot_prototypes.insert(slot, prototype);
                    }
                }
            }
            answer
        }

        fn argument_reads(&self, address: u64, convention: CallConvention) -> Option<u32> {
            let answer = self.inner.argument_reads(address, convention);
            if let Some(mask) = answer {
                self.log.borrow_mut().argument_reads.insert(address, mask);
            }
            answer
        }

        fn callee_arity(&self, address: u64, convention: CallConvention) -> Option<CalleeArity> {
            let answer = self.inner.callee_arity(address, convention);
            if let Some(arity) = answer {
                self.log
                    .borrow_mut()
                    .extension
                    .callee_arities
                    .insert((address, convention_tag(convention)), arity);
            }
            answer
        }

        fn shown_arity(&self, address: u64, convention: CallConvention) -> Option<CalleeArity> {
            let answer = self.inner.shown_arity(address, convention);
            self.record_shown_arity(address, convention, answer);
            answer
        }

        fn strict_shown_arity(
            &self,
            address: u64,
            convention: CallConvention,
        ) -> Option<CalleeArity> {
            let answer = self.inner.strict_shown_arity(address, convention);
            self.record_shown_arity(address, convention, answer);
            answer
        }

        fn input_arity(&self, address: u64, convention: CallConvention) -> Option<CalleeArity> {
            // A recording belongs to one profile and its own callee digest.
            let answer = self.inner.input_arity(address, convention);
            self.record_shown_arity(address, convention, answer);
            answer
        }

        fn go_spilled_inputs(&self, address: u64) -> Option<u8> {
            let n = self
                .inner
                .go_spilled_inputs(address)
                .filter(|n| (1..=9).contains(n))?;
            let answer = CalleeArity {
                reads: (1 << n) - 1,
                exact: true,
                exact_extended: true,
            };
            self.log
                .borrow_mut()
                .extension
                .callee_arities
                .insert((address, GO_AMD64_SPILLS), answer);
            Some(n)
        }

        fn go_area_words(&self, address: u64) -> Option<u8> {
            let n = self
                .inner
                .go_area_words(address)
                .filter(|n| (1..=9).contains(n))?;
            // This tag stores an area size, never a body read mask.
            self.log.borrow_mut().extension.callee_arities.insert(
                (address, GO_AMD64_AREA),
                CalleeArity {
                    reads: u32::from(n),
                    exact: true,
                    exact_extended: true,
                },
            );
            Some(n)
        }

        fn go_frame(&self, address: u64) -> Option<crate::go_pclntab::GoFrame> {
            Some(self.record_frame(address, self.inner.go_frame(address)?))
        }

        fn go_frame_with_padding(&self, address: u64) -> Option<crate::go_pclntab::GoFrame> {
            Some(self.record_frame(address, self.inner.go_frame_with_padding(address)?))
        }

        fn go_frame_with_aligned_restart(
            &self,
            address: u64,
        ) -> Option<crate::go_pclntab::GoFrame> {
            Some(self.record_frame(address, self.inner.go_frame_with_aligned_restart(address)?))
        }

        fn go_frame_with_flat_traces(&self, address: u64) -> Option<crate::go_pclntab::GoFrame> {
            Some(self.record_frame(address, self.inner.go_frame_with_flat_traces(address)?))
        }

        fn go_frame_with_provenance(&self, address: u64) -> Option<crate::go_pclntab::GoFrame> {
            Some(self.record_frame(address, self.inner.go_frame_with_provenance(address)?))
        }

        fn go_input_groups(&self, address: u64) -> Option<crate::go_pclntab::GoGroups> {
            Some(self.record_groups(address, self.inner.go_input_groups(address)?))
        }

        fn go_flat_groups(&self, address: u64) -> Option<crate::go_pclntab::GoGroups> {
            Some(self.record_groups(address, self.inner.go_flat_groups(address)?))
        }

        fn go_bounded_groups(&self, address: u64) -> Option<crate::go_pclntab::GoGroups> {
            Some(self.record_groups(address, self.inner.go_bounded_groups(address)?))
        }

        fn go_bounded_frame(&self, address: u64) -> Option<crate::go_pclntab::GoFrame> {
            Some(self.record_frame(address, self.inner.go_bounded_frame(address)?))
        }

        fn closed_argument_reads(&self, address: u64, convention: CallConvention) -> Option<u32> {
            let answer = self.inner.closed_argument_reads(address, convention);
            if let Some(mask) = answer {
                self.log
                    .borrow_mut()
                    .extension
                    .closed_argument_reads
                    .insert(address, mask);
            }
            answer
        }

        fn resource_note(&self, query: u64) -> Option<String> {
            let answer = self.inner.resource_note(query);
            if let Some(note) = &answer {
                self.log
                    .borrow_mut()
                    .extension
                    .resource_notes
                    .insert(query, note.clone());
            }
            answer
        }

        /// The callee's own signature, as its text gave it to this run.
        fn body_signature(
            &self,
            address: u64,
            profile: &'static crate::decompile::profile::SemanticProfile,
        ) -> Option<Arc<BodySignature>> {
            let answer = self.inner.body_signature(address, profile);
            if let Some(signature) = &answer {
                self.log
                    .borrow_mut()
                    .extension
                    .body_signatures
                    .insert(address, Arc::clone(signature));
            }
            answer
        }

        /// The callers' evidence, as this run's caller index gave it.
        fn unread_result(&self, address: u64) -> Option<Arc<UnreadResult>> {
            let answer = self.inner.unread_result(address);
            if let Some(unread) = &answer {
                self.log
                    .borrow_mut()
                    .extension
                    .unread_results
                    .insert(address, Arc::clone(unread));
            }
            answer
        }

        /// The callers' second-register evidence, as this run's indexes
        /// gave it.
        fn second_result(&self, address: u64) -> Option<Arc<SecondResult>> {
            let answer = self.inner.second_result(address);
            if let Some(second) = &answer
                && let Ok(json) = serde_json::to_string(&**second)
            {
                self.log
                    .borrow_mut()
                    .extension
                    .second_results
                    .insert(address, json);
            }
            answer
        }
    }
}

pub(crate) use callee_log::{CalleeLog, Recording};

/// Everything one stored artifact holds, for comparing builds: the manifest,
/// every stored blob in hex, every pseudocode line page, and every semantic
/// document as served. `scripts/prototypes/compare_artifacts.py` reads it.
#[cfg(test)]
pub(crate) fn artifact_contents(
    root: &Path,
    binary_id: &str,
    address: u64,
    artifact_id: &str,
) -> Result<serde_json::Value> {
    let (mut storage, manifest) = read_manifest(root, binary_id, address, artifact_id)?;
    let mut blobs = Vec::new();
    for blob in manifest.blobs() {
        let bytes = if manifest.diagnostics_omitted_from_payload
            && std::ptr::eq(blob, &manifest.diagnostics)
        {
            b"[]".to_vec()
        } else {
            let mut bytes = vec![0u8; usize::try_from(blob.bytes)?];
            storage.seek_blob(blob, 0)?.read_exact(&mut bytes)?;
            bytes
        };
        blobs.push(
            bytes
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>(),
        );
    }
    let mut pages = Vec::new();
    let mut offset = Some(0);
    while let Some(at) = offset {
        let page = read_decompilation_page(
            root,
            binary_id,
            address,
            artifact_id,
            at,
            MAX_DECOMPILATION_PAGE_LINES,
        )?;
        offset = page.next_offset;
        pages.push(serde_json::to_value(page)?);
    }
    let mut documents = serde_json::Map::new();
    for (name, document) in [
        ("ir", SemanticDocument::Ir),
        ("ssa", SemanticDocument::Ssa),
        ("hir", SemanticDocument::Hir),
        ("go_recovery", SemanticDocument::GoRecovery),
        ("macho_cleanup", SemanticDocument::MachoCleanup),
    ] {
        let mut served = Vec::new();
        let mut offset = Some(0);
        while let Some(at) = offset {
            match read_semantic_document_page(
                root,
                binary_id,
                address,
                artifact_id,
                document,
                at,
                MAX_SEMANTIC_PAGE_BYTES,
            ) {
                Ok(page) => {
                    offset = page.next_offset;
                    served.push(serde_json::to_value(page)?);
                }
                Err(error) => {
                    served.push(serde_json::json!({ "error": format!("{error:#}") }));
                    offset = None;
                }
            }
        }
        documents.insert(name.to_owned(), serde_json::Value::Array(served));
    }
    Ok(serde_json::json!({
        "artifact_id": artifact_id,
        "manifest": serde_json::to_value(&*manifest)?,
        "blobs": blobs,
        "pages": pages,
        "documents": documents,
    }))
}

#[cfg(test)]
mod callee_log_tests {
    /// The void results, local PLT targets, strings and data names a run
    /// asks for are recorded and replayed, so a sweep prints what the direct
    /// decompile prints; they take version 12.
    #[test]
    fn void_plt_string_and_data_answers_round_trip() -> anyhow::Result<()> {
        struct Source;
        impl CalleeSource for Source {
            fn returns_void(&self, callee: &Callee<'_>) -> bool {
                match *callee {
                    Callee::Address(address) => address == 0x401100,
                    Callee::Slot(slot) => slot == 0x403000,
                    Callee::Import { name, .. } => name == Some("free"),
                }
            }
            fn local_plt_target(&self, address: u64) -> Option<u64> {
                (address == 0x400f00).then_some(0x401200)
            }
            fn string_at(&self, address: u64) -> Option<(String, bool)> {
                (address == 0x402000).then(|| ("%d items\n".to_owned(), false))
            }
            fn data_name(&self, address: u64) -> Option<String> {
                (address == 0x404000).then(|| "g_table".to_owned())
            }
        }
        let free = Callee::Import {
            library: "libc.so.6",
            name: Some("free"),
            ordinal: None,
        };
        let recording = Recording::new(&Source);
        assert!(recording.returns_void(&Callee::Address(0x401100)));
        assert!(!recording.returns_void(&Callee::Address(0x401000)));
        assert!(recording.returns_void(&Callee::Slot(0x403000)));
        assert!(recording.returns_void(&free));
        assert_eq!(recording.local_plt_target(0x400f00), Some(0x401200));
        assert_eq!(recording.string_at(0x402000), Source.string_at(0x402000));
        assert_eq!(recording.data_name(0x404000), Source.data_name(0x404000));
        assert_eq!(recording.data_name(0x404008), None);
        let log = recording.into_log();
        let bytes = log.encode_v2(0x401000)?;
        assert_eq!(bytes[0], 12);
        let replay = CalleeLog::decode(&bytes, 0x401000)?;
        assert_eq!(replay, log);
        for callee in [
            Callee::Address(0x401100),
            Callee::Address(0x401000),
            Callee::Slot(0x403000),
            Callee::Slot(0x403008),
            free,
        ] {
            assert_eq!(replay.returns_void(&callee), Source.returns_void(&callee));
        }
        assert_eq!(replay.local_plt_target(0x400f00), Some(0x401200));
        assert_eq!(replay.local_plt_target(0x400f10), None);
        assert_eq!(replay.string_at(0x402000), Source.string_at(0x402000));
        assert_eq!(replay.data_name(0x404000), Source.data_name(0x404000));
        // A damaged log is refused, not misread.
        assert!(CalleeLog::decode(&bytes[..bytes.len() - 1], 0x401000).is_err());
        Ok(())
    }

    #[test]
    fn callee_preserved_answers_round_trip() -> anyhow::Result<()> {
        use crate::callee_effects::PreservedAbi;
        struct Source;
        impl CalleeSource for Source {
            fn callee_preserved(&self, address: u64, abi: PreservedAbi, wanted: u64) -> u64 {
                let full = match (address, abi) {
                    (0x402000, PreservedAbi::SysvAmd64) => 0x0000_0030_0000_00e0,
                    (0x403000, PreservedAbi::ElfAapcs64) => 0x0000_8000_0000_8010,
                    _ => 0,
                };
                full & wanted
            }
        }
        let recording = Recording::new(&Source);
        assert_eq!(
            recording.callee_preserved(0x402000, PreservedAbi::SysvAmd64, u64::MAX),
            0x0000_0030_0000_00e0
        );
        assert_eq!(
            recording.callee_preserved(0x403000, PreservedAbi::ElfAapcs64, u64::MAX),
            0x0000_8000_0000_8010
        );
        // Zero mask is not recorded.
        assert_eq!(
            recording.callee_preserved(0x404000, PreservedAbi::MicrosoftX64, u64::MAX),
            0
        );
        let log = recording.into_log();
        let bytes = log.encode_v2(0x401000)?;
        assert_eq!(bytes[0], 16);
        let replay = CalleeLog::decode(&bytes, 0x401000)?;
        assert_eq!(replay, log);
        assert_eq!(
            replay.callee_preserved(0x402000, PreservedAbi::SysvAmd64, u64::MAX),
            0x0000_0030_0000_00e0
        );
        assert_eq!(
            replay.callee_preserved(0x403000, PreservedAbi::ElfAapcs64, u64::MAX),
            0x0000_8000_0000_8010
        );
        assert_eq!(
            replay.callee_preserved(0x404000, PreservedAbi::MicrosoftX64, u64::MAX),
            0
        );
        // One canonical version: declaring version 14 with a preserved section fails.
        let mut wrong_ver = bytes.clone();
        wrong_ver[0] = 14;
        assert!(CalleeLog::decode(&wrong_ver, 0x401000).is_err());
        Ok(())
    }

    /// A log holds the preserved-register answers of its own layer only:
    /// tags 1 to 4 under bit 57, 5 to 10 under bit 58, 11 to 16 under 52.
    #[test]
    fn preserved_answers_of_another_layer_do_not_match_the_profile() -> anyhow::Result<()> {
        use crate::callee_effects::{PreservedAbi, PreservedRules};
        struct Source;
        impl CalleeSource for Source {
            fn callee_preserved(&self, _: u64, _: PreservedAbi, wanted: u64) -> u64 {
                wanted
            }
        }
        let log_of = |abi: PreservedAbi| {
            let recording = Recording::new(&Source);
            recording.callee_preserved(0x402000, abi, 1);
            recording.into_log()
        };
        for (abi, rules) in [
            (PreservedAbi::SysvAmd64, PreservedRules::LowestBlock),
            (PreservedAbi::SysvAmd64CalleeSaved, PreservedRules::Entry),
            (PreservedAbi::MicrosoftX64FromEntry, PreservedRules::Entry),
            (
                PreservedAbi::SysvAmd64CalleeSavedStrict,
                PreservedRules::Strict,
            ),
        ] {
            let log = CalleeLog::decode(&log_of(abi).encode_v2(0x401000)?, 0x401000)?;
            for other in [
                PreservedRules::LowestBlock,
                PreservedRules::Entry,
                PreservedRules::Strict,
            ] {
                assert_eq!(log.preserved_tags_match(Some(other)), other == rules);
            }
            assert!(!log.preserved_tags_match(None));
        }
        assert!(CalleeLog::default().preserved_tags_match(None));
        let current = crate::decompile::profile::current();
        assert_eq!(current.preserved_rules(), Some(PreservedRules::Strict));
        Ok(())
    }

    /// A sweep under a profile before the recorded-answers layer (bit 53),
    /// the use-types one (bit 52) among them, neither gives nor keeps those
    /// answers, so it prints what it printed under its key; a run under the
    /// current profile, or under a legacy plan with bit 52 and
    /// the recorded-answers digest (`callees::rendering_profile`), gives and
    /// keeps them.
    #[test]
    fn only_runs_under_the_recorded_answers_digest_give_the_late_answers() -> anyhow::Result<()> {
        struct Source;
        impl CalleeSource for Source {
            fn returns_void(&self, _callee: &Callee<'_>) -> bool {
                true
            }
            fn local_plt_target(&self, _address: u64) -> Option<u64> {
                Some(0x401200)
            }
            fn string_at(&self, _address: u64) -> Option<(String, bool)> {
                Some(("%d items\n".to_owned(), false))
            }
            fn data_name(&self, _address: u64) -> Option<String> {
                Some("g_table".to_owned())
            }
        }
        use crate::decompile::{callees, profile};
        // The recorded-answers layer, under the shown-arity layer today.
        let current = profile::before_shown_arity();
        let float_results = profile::before_recorded_answers();
        let mba_add = profile::without_aapcs64_float_results(float_results);
        for earlier in [float_results, mba_add] {
            // A use-types plan, or an earlier one, renders under its own profile.
            let rendering = callees::rendering_profile(
                earlier,
                Some(callees::source_digest_for_profile(earlier.id)),
            );
            assert_eq!(rendering, earlier);
            let recording = Recording::for_profile(&Source, rendering);
            assert!(!recording.returns_void(&Callee::Address(0x401100)));
            assert_eq!(recording.local_plt_target(0x400f00), None);
            assert_eq!(recording.string_at(0x402000), None);
            assert_eq!(recording.data_name(0x404000), None);
            assert_ne!(recording.into_log().encode_v2(0x401000)?[0], 12);
        }
        // A recorded-answers plan: bit 52 with the digest that build gave it.
        let digest = callees::recorded_answers_digest_on_float_results(float_results)
            .context("bit 52 has the recorded-answers digest")?;
        assert_eq!(digest, callees::source_digest_for_profile(current.id));
        let resumed = callees::rendering_profile(float_results, Some(digest));
        assert_eq!(resumed, current);
        for profile in [current, resumed] {
            let recording = Recording::for_profile(&Source, profile);
            assert!(recording.returns_void(&Callee::Address(0x401100)));
            assert_eq!(recording.local_plt_target(0x400f00), Some(0x401200));
            assert_eq!(recording.string_at(0x402000), Source.string_at(0x402000));
            assert_eq!(recording.data_name(0x404000), Source.data_name(0x404000));
            assert_eq!(recording.into_log().encode_v2(0x401000)?[0], 12);
        }
        Ok(())
    }

    /// Row 84's PE32 import thunk answers replay from the log, after the
    /// run-time routines, written empty when none were asked; a log with
    /// either section takes version 12, which a reader of an older version
    /// refuses instead of misreading.
    #[test]
    fn pe32_thunk_answers_round_trip_after_the_run_time_routines() -> anyhow::Result<()> {
        use crate::decompile::calls::{MsvcX64Helper, Pe32ImportThunk};
        struct Thunks;
        impl CalleeSource for Thunks {
            fn pe32_import_thunk(&self, address: u64) -> Option<Pe32ImportThunk> {
                match address {
                    0x401040 => Some(Pe32ImportThunk {
                        slot: 0x402064,
                        library: "KERNEL32.dll".to_owned(),
                        name: Some("CloseHandle".to_owned()),
                        ordinal: None,
                    }),
                    0x401050 => Some(Pe32ImportThunk {
                        slot: 0x402068,
                        library: "WS2_32.dll".to_owned(),
                        name: None,
                        ordinal: Some(115),
                    }),
                    _ => None,
                }
            }
            fn msvc_x64_helper(&self, address: u64) -> Option<MsvcX64Helper> {
                (address == 0x401200).then_some(MsvcX64Helper::StackProbe)
            }
        }
        let recording = Recording::new(&Thunks);
        for address in [0x401050, 0x401040] {
            assert!(recording.pe32_import_thunk(address).is_some());
        }
        assert!(recording.pe32_import_thunk(0x401000).is_none());
        let log = recording.into_log();
        let bytes = log.encode(0x401000)?;
        // A section added after version 10 takes version 12, which
        // a build that knows none of them reports as another version's.
        assert_eq!(bytes[0], 12);
        assert_eq!(log.encode_v2(0x401000)?, bytes);
        let replay = CalleeLog::decode(&bytes, 0x401000)?;
        assert_eq!(replay, log);
        for address in [0x401040, 0x401050, 0x401000] {
            assert_eq!(
                replay.pe32_import_thunk(address),
                Thunks.pe32_import_thunk(address)
            );
        }
        assert!(CalleeLog::decode(&bytes[..bytes.len() - 1], 0x401000).is_err());
        // With a run-time routine too, both sections replay.
        let both = Recording::new(&Thunks);
        let _ = both.msvc_x64_helper(0x401200);
        let _ = both.pe32_import_thunk(0x401040);
        let both = both.into_log();
        let replay = CalleeLog::decode(&both.encode(0x401000)?, 0x401000)?;
        assert_eq!(replay, both);
        assert_eq!(
            replay.msvc_x64_helper(0x401200),
            Some(MsvcX64Helper::StackProbe)
        );
        // A log of run-time routines alone is encoded as before the thunks.
        let helpers = Recording::new(&Thunks);
        let _ = helpers.msvc_x64_helper(0x401200);
        let helpers = helpers.into_log().encode(0x401000)?;
        assert_eq!(helpers.last(), Some(&MsvcX64Helper::StackProbe.code()));
        Ok(())
    }

    /// The use-types layer's run-time routine answers replay from the log,
    /// after every earlier optional section; a log without them keeps its
    /// bytes.
    #[test]
    fn msvc_x64_helper_answers_round_trip_and_leave_other_logs_alone() -> anyhow::Result<()> {
        use crate::decompile::calls::MsvcX64Helper;
        struct Helpers;
        impl CalleeSource for Helpers {
            fn msvc_x64_helper(&self, address: u64) -> Option<MsvcX64Helper> {
                match address {
                    0x1400019f0 => Some(MsvcX64Helper::CookieCheck),
                    0x140027338 => Some(MsvcX64Helper::GsHandlerCheckCommon),
                    0x140027440 => Some(MsvcX64Helper::StackProbe),
                    _ => None,
                }
            }
        }
        let recording = Recording::new(&Helpers);
        for address in [0x140027440, 0x1400019f0, 0x140027338] {
            assert!(recording.msvc_x64_helper(address).is_some());
        }
        assert!(recording.msvc_x64_helper(0x140001000).is_none());
        let log = recording.into_log();
        let bytes = log.encode(0x140007570)?;
        let replay = CalleeLog::decode(&bytes, 0x140007570)?;
        assert_eq!(replay, log);
        for address in [0x140027440, 0x1400019f0, 0x140027338, 0x140001000] {
            assert_eq!(
                replay.msvc_x64_helper(address),
                Helpers.msvc_x64_helper(address)
            );
        }
        // The last entry ends with the probe's code; a truncated section
        // and an unknown code are refused.
        assert_eq!(bytes.last(), Some(&MsvcX64Helper::StackProbe.code()));
        assert!(CalleeLog::decode(&bytes[..bytes.len() - 1], 0x140007570).is_err());
        let mut invalid = bytes.clone();
        *invalid.last_mut().unwrap() = 0x7f;
        assert!(CalleeLog::decode(&invalid, 0x140007570).is_err());
        // A log a run without such answers wrote keeps its encoding.
        let empty = Recording::new(&Helpers);
        let _ = empty.msvc_x64_helper(0x4000);
        let plain = Recording::new(&crate::decompile::calls::NoCallees);
        assert_eq!(empty.into_log().encode(0)?, plain.into_log().encode(0)?);
        Ok(())
    }

    use super::*;
    use crate::decompile::calls::{Callee, CalleeSource, ObjcArcRegister, Prototype, Start};

    #[test]
    fn arc_callee_answers_round_trip_with_the_pinned_graph() -> Result<()> {
        struct ArcCallees;
        impl CalleeSource for ArcCallees {
            fn objc_arc_register(&self, address: u64) -> Option<ObjcArcRegister> {
                match address {
                    0x4088 => Some(ObjcArcRegister {
                        index: 22,
                        retain: false,
                    }),
                    0x4138 => Some(ObjcArcRegister {
                        index: 2,
                        retain: true,
                    }),
                    _ => None,
                }
            }
        }
        let recording = Recording::new(&ArcCallees);
        let targets = [0x4088, 0x4138, 0x4000];
        let answers = targets.map(|target| recording.objc_arc_register(target));
        let log = recording.into_log();
        let bytes = log.encode(0x139c)?;
        let replay = CalleeLog::decode(&bytes, 0x139c)?;
        assert_eq!(replay, log);
        assert_eq!(
            targets.map(|target| replay.objc_arc_register(target)),
            answers
        );
        let mut invalid = bytes;
        *invalid.last_mut().unwrap() = 16;
        assert!(CalleeLog::decode(&invalid, 0x139c).is_err());
        Ok(())
    }

    /// The callee-types layer's signatures replay from the log, after the
    /// resource notes written empty; an invalid one is refused.
    #[test]
    fn callee_signatures_round_trip_after_an_empty_resource_section() -> Result<()> {
        use crate::decompile::library_types::BodySignature;
        use std::sync::Arc;
        const JSON: &str = r#"{"name":"sub_7000","params":[{"spelling":"const char *","canon":"char","c_type":"char","bytes":8,"class":{"pointer":{"type":{"spelling":"char","canon":"char","c_type":"char","bytes":1,"class":"signed"}}}},null],"returns":{"typed":{"spelling":"size_t","canon":"size_t","c_type":"size_t","bytes":8,"class":"unsigned"}}}"#;
        struct Bodies(BodySignature);
        impl CalleeSource for Bodies {
            fn body_signature(
                &self,
                address: u64,
                _profile: &'static profile::SemanticProfile,
            ) -> Option<Arc<BodySignature>> {
                (address == 0x7000).then(|| Arc::new(self.0.clone()))
            }
        }
        let signature: BodySignature = serde_json::from_str(JSON)?;
        let source = Bodies(signature.clone());
        let recording = Recording::new(&source);
        let current = profile::current();
        assert!(recording.body_signature(0x6000, current).is_none());
        assert_eq!(
            recording.body_signature(0x7000, current).as_deref(),
            Some(&signature)
        );
        let log = recording.into_log();
        let bytes = log.encode(0x1000)?;
        let replay = CalleeLog::decode(&bytes, 0x1000)?;
        assert_eq!(replay, log);
        assert_eq!(
            replay.body_signature(0x7000, current).as_deref(),
            Some(&signature)
        );
        assert!(replay.body_signature(0x6000, current).is_none());
        let mut invalid = bytes.clone();
        // v8 binary signatures end in UTF-8 string bytes (`"size_t"`); an invalid
        // UTF-8 byte or a truncated payload must be rejected.
        *invalid.last_mut().unwrap() = 0xff;
        assert!(CalleeLog::decode(&invalid, 0x1000).is_err());
        assert!(CalleeLog::decode(&bytes[..bytes.len() - 1], 0x1000).is_err());
        Ok(())
    }

    /// Row 81's Control Flow Guard answers replay from the log; a log
    /// without them keeps its bytes.
    #[test]
    fn guard_dispatch_answers_round_trip_and_leave_other_logs_alone() -> Result<()> {
        struct Guards;
        impl CalleeSource for Guards {
            fn guard_dispatch_start(&self, address: u64) -> bool {
                address == 0x102b2d30
            }
            fn guard_dispatch_slot(&self, slot: u64) -> bool {
                slot == 0x10001000
            }
        }
        let recording = Recording::new(&Guards);
        assert!(recording.guard_dispatch_start(0x102b2d30));
        assert!(!recording.guard_dispatch_start(0x10001000));
        assert!(recording.guard_dispatch_slot(0x10001000));
        let log = recording.into_log();
        let bytes = log.encode(0x10040000)?;
        let replay = CalleeLog::decode(&bytes, 0x10040000)?;
        assert_eq!(replay, log);
        assert!(replay.guard_dispatch_start(0x102b2d30) && !replay.guard_dispatch_slot(0x102b2d30));
        assert!(replay.guard_dispatch_slot(0x10001000) && !replay.guard_dispatch_start(0x10001000));
        let mut invalid = bytes.clone();
        *invalid.last_mut().unwrap() = 2;
        assert!(CalleeLog::decode(&invalid, 0x10040000).is_err());
        // A log a run without guard answers wrote keeps its encoding.
        let recording = Recording::new(&Guards);
        let _ = recording.guard_dispatch_start(0x4000);
        assert_eq!(
            recording.into_log().encode(0)?,
            vec![4, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        );
        Ok(())
    }

    #[test]
    fn callee_arity_answers_use_dedicated_versions_and_keep_legacy_v4_intact() -> Result<()> {
        use crate::decompile::callee_reads::CalleeArity;
        use crate::ir::CallConvention;
        struct Arities {
            darwin_check: bool,
        }
        impl CalleeSource for Arities {
            fn darwin_stack_check_slot(&self, slot: u64) -> bool {
                self.darwin_check && slot == 0x2000
            }
            fn callee_arity(
                &self,
                address: u64,
                _convention: CallConvention,
            ) -> Option<CalleeArity> {
                (address == 0x3000).then_some(CalleeArity {
                    reads: 0b11,
                    exact: true,
                    exact_extended: true,
                })
            }
        }
        let rec_v6 = Recording::new(&Arities {
            darwin_check: false,
        });
        assert_eq!(
            rec_v6.callee_arity(0x3000, CallConvention::SysvAmd64),
            Some(CalleeArity {
                reads: 0b11,
                exact: true,
                exact_extended: true,
            })
        );
        let log_v6 = rec_v6.into_log();
        let bytes_v6 = log_v6.encode(0x1000)?;
        assert_eq!(bytes_v6[0], 6);
        assert!(!callee_log::other_version(&bytes_v6));
        let replay_v6 = CalleeLog::decode(&bytes_v6, 0x1000)?;
        assert_eq!(replay_v6, log_v6);
        assert_eq!(
            replay_v6.callee_arity(0x3000, CallConvention::SysvAmd64),
            Some(CalleeArity {
                reads: 0b11,
                exact: true,
                exact_extended: true,
            })
        );

        let rec_v7 = Recording::new(&Arities { darwin_check: true });
        assert!(rec_v7.darwin_stack_check_slot(0x2000));
        assert!(
            rec_v7
                .callee_arity(0x3000, CallConvention::SysvAmd64)
                .is_some()
        );
        let log_v7 = rec_v7.into_log();
        let bytes_v7 = log_v7.encode(0x1000)?;
        assert_eq!(bytes_v7[0], 7);
        assert!(!callee_log::other_version(&bytes_v7));
        assert_eq!(CalleeLog::decode(&bytes_v7, 0x1000)?, log_v7);

        // Legacy v4/v5 logs still decode cleanly.
        let mut legacy_v4 = bytes_v6;
        legacy_v4[0] = 4;
        assert_eq!(CalleeLog::decode(&legacy_v4, 0x1000)?, log_v6);

        // v6/v7 with empty arity tables must be rejected.
        let empty_v4 = CalleeLog::default().encode(0x1000)?;
        assert_eq!(empty_v4[0], 4);
        let mut empty_v6 = empty_v4.clone();
        empty_v6[0] = 6;
        assert!(
            CalleeLog::decode(&empty_v6, 0x1000).is_err(),
            "v6 log with empty arity tables must be rejected"
        );
        let empty_v7 = Recording::new(&Arities { darwin_check: true });
        assert!(empty_v7.darwin_stack_check_slot(0x2000));
        let mut bytes_v5 = empty_v7.into_log().encode(0x1000)?;
        assert_eq!(bytes_v5[0], 5);
        bytes_v5[0] = 7;
        assert!(
            CalleeLog::decode(&bytes_v5, 0x1000).is_err(),
            "v7 log with empty arity tables must be rejected"
        );

        // Multiple calling conventions for the same callee address stay
        // distinct across encode/decode.
        struct MultiConv;
        impl CalleeSource for MultiConv {
            fn callee_arity(
                &self,
                address: u64,
                convention: CallConvention,
            ) -> Option<CalleeArity> {
                if address != 0x3000 {
                    return None;
                }
                match convention {
                    CallConvention::SysvAmd64 => Some(CalleeArity {
                        reads: 0b01,
                        exact: true,
                        exact_extended: true,
                    }),
                    CallConvention::GoInternalAmd64 => Some(CalleeArity {
                        reads: 0b111,
                        exact: false,
                        exact_extended: true,
                    }),
                    _ => None,
                }
            }
        }
        let rec_multi = Recording::new(&MultiConv);
        let _ = rec_multi.callee_arity(0x3000, CallConvention::SysvAmd64);
        let _ = rec_multi.callee_arity(0x3000, CallConvention::GoInternalAmd64);
        let log_multi = rec_multi.into_log();
        let bytes_multi = log_multi.encode(0x1000)?;
        let replay_multi = CalleeLog::decode(&bytes_multi, 0x1000)?;
        assert_eq!(
            replay_multi.callee_arity(0x3000, CallConvention::SysvAmd64),
            Some(CalleeArity {
                reads: 0b01,
                exact: true,
                exact_extended: true,
            })
        );
        assert_eq!(
            replay_multi.callee_arity(0x3000, CallConvention::GoInternalAmd64),
            Some(CalleeArity {
                reads: 0b111,
                exact: false,
                exact_extended: true,
            })
        );
        assert_eq!(
            replay_multi.callee_arity(0x3000, CallConvention::MicrosoftX64),
            None
        );
        Ok(())
    }

    /// A table of answers written out by hand.
    struct Table;

    const PUTS: Prototype = Prototype {
        parameters: 1,
        variadic: false,
        row: 7,
    };
    const PRINTF: Prototype = Prototype {
        parameters: 1,
        variadic: true,
        row: 300_000,
    };

    impl CalleeSource for Table {
        fn name(&self, address: u64) -> Option<String> {
            match address {
                0x1000 => Some("main".to_owned()),
                0x0ff0 => Some("helper::run".to_owned()),
                _ => None,
            }
        }

        fn slot_name(&self, slot: u64) -> Option<String> {
            (slot == 0x9000).then(|| "puts".to_owned())
        }

        fn start(&self, address: u64) -> Option<Start> {
            match address {
                0x1000 => Some(Start::Function),
                0x0ff0 => Some(Start::Go),
                0x2000 => Some(Start::Fragment),
                _ => None,
            }
        }

        fn objc_selector(&self, slot: u64) -> Option<String> {
            (slot == 0x9010).then(|| "initWithFrame:".to_owned())
        }

        fn objc_class_ref(&self, slot: u64) -> Option<String> {
            (slot == 0x9018).then(|| "NSView".to_owned())
        }

        fn prototype(&self, callee: &Callee<'_>) -> Option<Prototype> {
            match *callee {
                Callee::Address(0x1000) => Some(PUTS),
                Callee::Slot(0x9000) => Some(PUTS),
                Callee::Import {
                    library: "msvcrt.dll",
                    name: Some("printf"),
                    ordinal: None,
                } => Some(PRINTF),
                Callee::Import {
                    library: "ws2_32.dll",
                    name: None,
                    ordinal: Some(23),
                } => Some(PUTS),
                _ => None,
            }
        }

        fn argument_reads(
            &self,
            address: u64,
            _convention: crate::ir::CallConvention,
        ) -> Option<u32> {
            match address {
                0x1000 => Some(0b101),
                0x2000 => Some(0),
                _ => None,
            }
        }
    }

    fn ask(source: &dyn CalleeSource) -> Vec<String> {
        let mut answers = Vec::new();
        for address in [0x1000, 0x0ff0, 0x1234, 0x2000, 0x1000] {
            answers.push(format!("{:?}", source.name(address)));
            answers.push(format!("{:?}", source.start(address)));
            answers.push(format!("{:?}", source.prototype(&Callee::Address(address))));
            answers.push(format!(
                "{:?}",
                source.argument_reads(address, crate::ir::CallConvention::MicrosoftX64)
            ));
        }
        for slot in [0x9000, 0x9008, 0x9010, 0x9018] {
            answers.push(format!("{:?}", source.objc_selector(slot)));
            answers.push(format!("{:?}", source.objc_class_ref(slot)));
            answers.push(format!("{:?}", source.slot_name(slot)));
            answers.push(format!("{:?}", source.prototype(&Callee::Slot(slot))));
        }
        for (library, name, ordinal) in [
            ("msvcrt.dll", Some("printf"), None),
            ("msvcrt.dll", Some("puts"), None),
            ("ws2_32.dll", None, Some(23)),
            ("ws2_32.dll", None, Some(24)),
        ] {
            answers.push(format!(
                "{:?}",
                source.prototype(&Callee::Import {
                    library,
                    name,
                    ordinal,
                })
            ));
        }
        answers
    }

    /// The recorded answers replay what the source said, and nothing for a
    /// question that was answered with nothing, after a round trip through
    /// their stored encoding.
    #[test]
    fn recorded_callee_answers_replay_after_storage() {
        let recording = Recording::new(&Table);
        let expected = ask(&recording);
        assert_eq!(expected, ask(&Table));
        let log = recording.into_log();
        let bytes = log.encode(0x1000).unwrap();
        let decoded = CalleeLog::decode(&bytes, 0x1000).unwrap();
        assert_eq!(decoded, log);
        assert_eq!(ask(&decoded), expected);
        // Version 4, two names: 0x0ff0 (zigzag(-16) = 31) then 0x1000 (+16 = 32).
        assert_eq!(&bytes[..3], &[4, 2, 31]);
        // The starts: 0x0ff0 a Go function, 0x1000 a function and 0x2000 a
        // fragment (delta 0x1000, zigzag 0x2000 = [0x80, 0x40]), after the
        // version, the names (count; 31, "helper::run"; 32, "main") and the
        // slot name (count; delta 0x8000, zigzag 0x10000 = three bytes;
        // "puts").
        let starts = 1 + (1 + (1 + 1 + 11) + (1 + 1 + 4)) + (1 + 3 + (1 + 4));
        assert_eq!(
            &bytes[starts..starts + 8],
            &[3, 31, 1, 32, 0, 0x80, 0x40, 2]
        );
        // Then the selector at slot 0x9010 (delta 0x8010 from the entry,
        // zigzag 0x10020 = [0xa0, 0x80, 0x04]) and the class at 0x9018
        // (delta 0x8018, zigzag 0x10030 = [0xb0, 0x80, 0x04]).
        let objc = starts + 8;
        assert_eq!(&bytes[objc..objc + 5], &[1, 0xa0, 0x80, 0x04, 14]);
        assert_eq!(&bytes[objc + 5..objc + 5 + 14], b"initWithFrame:");
        let class = objc + 5 + 14;
        assert_eq!(&bytes[class..class + 5], &[1, 0xb0, 0x80, 0x04, 6]);
        assert_eq!(&bytes[class + 5..class + 11], b"NSView");
        // The argument reads close the log: two functions, 0x1000 (delta 0
        // from the entry) reads the first and third registers (0b101), and
        // 0x2000 (delta 0x1000, zigzag 0x2000 = [0x80, 0x40]) reads none.
        assert_eq!(&bytes[bytes.len() - 6..], &[2, 0, 5, 0x80, 0x40, 0]);
        // Version 1, 2 and 3 logs, written before the starts, the
        // Objective-C references or the argument reads were recorded, are
        // refused.
        for version in [1, 2, 3] {
            let mut older = bytes.clone();
            older[0] = version;
            assert!(CalleeLog::decode(&older, 0x1000).is_err());
        }
        // Another entry spells other deltas, not other answers.
        let elsewhere = log.encode(0x400000).unwrap();
        assert_eq!(CalleeLog::decode(&elsewhere, 0x400000).unwrap(), log);
        // An empty log is one version byte and nine empty sections.
        assert_eq!(
            CalleeLog::default().encode(0).unwrap(),
            [4, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        );
    }

    /// An inferred name (a vtable slot's) is a tenth section, after the
    /// argument reads, written only when there is one: a log without any
    /// keeps its bytes.
    #[test]
    fn inferred_callee_names_replay_and_leave_other_logs_unchanged() {
        struct Inferred;
        impl CalleeSource for Inferred {
            fn inferred_name(&self, address: u64) -> Option<String> {
                (address == 0x1010).then(|| "vtable_5000::vfunc_1".to_owned())
            }
        }
        let recording = Recording::new(&Inferred);
        assert_eq!(recording.inferred_name(0x1020), None);
        assert_eq!(
            recording.inferred_name(0x1010).as_deref(),
            Some("vtable_5000::vfunc_1")
        );
        let log = recording.into_log();
        let bytes = log.encode(0x1000).unwrap();
        // Nine empty sections, then one name at delta 0x10 (zigzag 0x20).
        let mut expected = vec![4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0x20, 20];
        expected.extend_from_slice(b"vtable_5000::vfunc_1");
        assert_eq!(bytes, expected);
        let decoded = CalleeLog::decode(&bytes, 0x1000).unwrap();
        assert_eq!(decoded, log);
        assert_eq!(
            decoded.inferred_name(0x1010).as_deref(),
            Some("vtable_5000::vfunc_1")
        );
        assert_eq!(decoded.name(0x1010), None);
        // A present but empty section has a second encoding: refused.
        assert!(CalleeLog::decode(&[4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], 0).is_err());
    }

    #[test]
    fn callee_names_v7_answers_follow_an_empty_inferred_section() {
        struct V7;
        impl CalleeSource for V7 {
            fn defined_name(&self, address: u64) -> Option<String> {
                (address == 0x1000).then(|| "RtlInitUnicodeString".to_owned())
            }
            fn name_evidence(&self, address: u64) -> Option<String> {
                (address == 0x1040).then(|| "libid:msvc_atexit".to_owned())
            }
            fn data_slot_name(&self, slot: u64) -> Option<String> {
                (slot == 0x9000).then(|| "obstack_alloc_failed_handler".to_owned())
            }
            fn delay_thunk(&self, entry: u64) -> Option<(u64, u64)> {
                (entry == 0x1000).then_some((0x2000, 0x9010))
            }
            fn delay_target(&self, merge: u64, row: u64) -> Option<String> {
                (merge == 0x2000 && row == 0x9010).then(|| "GetOpenFileNameW".to_owned())
            }
        }
        let recording = Recording::new(&V7);
        assert!(recording.defined_name(0x1000).is_some());
        assert!(recording.name_evidence(0x1040).is_some());
        assert!(recording.data_slot_name(0x9000).is_some());
        assert_eq!(recording.delay_thunk(0x1000), Some((0x2000, 0x9010)));
        assert!(recording.delay_target(0x2000, 0x9010).is_some());
        assert_eq!(recording.delay_target(0x2008, 0x9010), None);
        let log = recording.into_log();
        let bytes = log.encode(0x1000).unwrap();
        // Nine empty sections, the inferred names written empty, then the
        // extension.
        assert_eq!(bytes[..11], [4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        let decoded = CalleeLog::decode(&bytes, 0x1000).unwrap();
        assert_eq!(decoded, log);
        assert_eq!(
            decoded.defined_name(0x1000).as_deref(),
            Some("RtlInitUnicodeString")
        );
        assert_eq!(
            decoded.name_evidence(0x1040).as_deref(),
            Some("libid:msvc_atexit")
        );
        assert_eq!(
            decoded.data_slot_name(0x9000).as_deref(),
            Some("obstack_alloc_failed_handler")
        );
        assert_eq!(decoded.delay_thunk(0x1000), Some((0x2000, 0x9010)));
        assert_eq!(
            decoded.delay_target(0x2000, 0x9010).as_deref(),
            Some("GetOpenFileNameW")
        );
        // The merge is part of the answer.
        assert_eq!(decoded.delay_target(0x2008, 0x9010), None);
        // A log without any v7 answer keeps its encoding.
        assert_eq!(
            CalleeLog::default().encode(0).unwrap(),
            vec![4, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        );
    }

    #[test]
    fn damaged_callee_answers_are_rejected_without_panicking() {
        let recording = Recording::new(&Table);
        ask(&recording);
        let bytes = recording.into_log().encode(0x1000).unwrap();
        for cut in 0..bytes.len() {
            assert!(CalleeLog::decode(&bytes[..cut], 0x1000).is_err());
        }
        for at in 0..bytes.len() {
            for value in [0, 1, 0x7f, 0x80, 0xff] {
                let mut damaged = bytes.clone();
                damaged[at] = value;
                let _ = CalleeLog::decode(&damaged, 0x1000);
            }
        }
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(CalleeLog::decode(&trailing, 0x1000).is_err());
        // Two names at the same address are not one log's encoding.
        assert!(
            CalleeLog::decode(&[4, 2, 0, 1, b'a', 0, 1, b'b', 0, 0, 0, 0, 0, 0, 0, 0], 0).is_err()
        );
        // An unknown start kind is refused.
        assert!(CalleeLog::decode(&[4, 0, 0, 1, 0, 3, 0, 0, 0, 0, 0, 0], 0).is_err());
        assert!(CalleeLog::decode(&[4, 0, 0, 1, 0, 2, 0, 0, 0, 0, 0, 0], 0).is_ok());
        // An argument read mask wider than 32 bits is refused.
        assert!(
            CalleeLog::decode(
                &[
                    4, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0x80, 0x80, 0x80, 0x80, 0x10
                ],
                0
            )
            .is_err()
        );
        // A count beyond the bytes that follow fails before allocating.
        assert!(CalleeLog::decode(&[4, 0xff, 0xff, 0xff, 0xff, 0x0f], 0).is_err());
    }

    /// A batch 4 build wrote version 3 logs (no argument reads); this build
    /// refuses them, and a profile-36 artifact holding one is reported as
    /// stale (re-run the sweep), not as a generic error. A frozen profile
    /// would keep the error: there a mismatch is a defect.
    #[test]
    fn a_callee_log_of_another_build_makes_an_unfrozen_artifact_stale() {
        let recording = Recording::new(&Table);
        ask(&recording);
        let mut bytes = recording.into_log().encode(0x1000).unwrap();
        assert!(!super::callee_log::other_version(&bytes));
        bytes[0] = 3;
        assert!(super::callee_log::other_version(&bytes));
        let error = CalleeLog::decode(&bytes, 0x1000).unwrap_err();
        let stale = super::stale_unless_frozen(36, error);
        let stale = stale
            .downcast_ref::<super::StaleArtifact>()
            .expect("a stale artifact");
        assert_eq!(stale.semantic_profile, 36);
        assert!(
            stale
                .to_string()
                .contains("run the sweep (or decompile) again"),
            "{stale}"
        );
        let error = CalleeLog::decode(&bytes, 0x1000).unwrap_err();
        assert!(
            super::stale_unless_frozen(35, error)
                .downcast_ref::<super::StaleArtifact>()
                .is_none()
        );
    }
}

#[cfg(test)]
mod tests {
    use std::fs::OpenOptions;
    use std::sync::Barrier;
    use std::thread;

    use super::*;
    use crate::decompile::{self, SourceSpan};
    use crate::ir::IR_SCHEMA_VERSION;
    use crate::ssa;

    const BINARY_ID: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const GRAPH_ID: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    const ENTRY: u64 = 0x401000;

    struct TestStore(PathBuf);

    impl TestStore {
        fn new() -> Result<Self> {
            let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
            let id = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
            #[cfg(windows)]
            let base = PathBuf::from(std::env::var_os("LOCALAPPDATA").context("LOCALAPPDATA")?);
            #[cfg(not(windows))]
            let base = std::env::temp_dir();
            let path = base.join(format!(
                "zword-semantics-test-{}-{now}-{id}",
                std::process::id()
            ));
            crate::store::private_directory_builder(false).create(&path)?;
            #[cfg(windows)]
            crate::windows_path_trust::windows_profile::admit_or_protect_empty_confidential_directory(
                &path,
            )?;
            Ok(Self(path))
        }
    }

    impl Drop for TestStore {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn semantic_fixture() -> (FunctionIr, FunctionSsa, Decompilation) {
        let ir = FunctionIr {
            schema_version: IR_SCHEMA_VERSION,
            source_schema_version: 1,
            entry: ENTRY,
            status: AnalysisStatus::Partial,
            boundary_confidence: BoundaryConfidence::Inferred,
            blocks: Vec::new(),
            exact_count: 0,
            partial_count: 0,
            opaque_count: 0,
            lift_coverage: Vec::new(),
        };
        let ssa = ssa::build_ssa(&ir);
        let mut result = decompile::render(&ir, &ssa);
        result.lines.extend((0..260).map(|index| SourceLine {
            text: format!("line {index}"),
            source: Some(SourceSpan {
                address: ENTRY + index,
                bytes: "90".to_owned(),
                size: 1,
            }),
            call_sites: Vec::new(),
            stack_accesses: Vec::new(),
            tokens: Vec::new(),
        }));
        (ir, ssa, result)
    }

    fn change_pack_byte(path: &Path, offset: u64) -> Result<()> {
        let mut file = OpenOptions::new().read(true).write(true).open(path)?;
        let mut byte = [0];
        file.seek(SeekFrom::Start(offset))?;
        file.read_exact(&mut byte)?;
        file.seek(SeekFrom::Start(offset))?;
        file.write_all(&[byte[0] ^ 1])?;
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn semantic_stage_file_is_private_before_pseudocode_bytes() -> Result<()> {
        let root = TestStore::new()?;
        let directory = function_dir(&root.0, BINARY_ID, ENTRY)?;
        crate::store::ensure_store_directory(&root.0, &directory)?;
        let (temporary, mut file) = temporary_file(&directory)?;
        crate::windows_path_trust::windows_profile::verify_private_file(&file)?;
        file.write_all(b"private pseudocode")?;
        file.sync_all()?;
        assert_eq!(fs::read(&temporary.0)?, b"private pseudocode");
        drop(file);
        drop(temporary);
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn semantic_stage_refuses_public_function_directory() -> Result<()> {
        let root = TestStore::new()?;
        let directory = function_dir(&root.0, BINARY_ID, ENTRY)?;
        crate::store::ensure_store_directory(&root.0, &directory)?;
        fs::write(directory.join("existing"), b"fixture")?;
        let grant = std::process::Command::new("icacls")
            .arg(&directory)
            .arg("/grant")
            .arg("*S-1-1-0:(OI)(CI)(R)")
            .output()?;
        ensure!(
            grant.status.success(),
            "icacls failed: {}",
            String::from_utf8_lossy(&grant.stderr)
        );
        let (ir, ssa, result) = semantic_fixture();
        assert!(save_decompilation(&root.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result).is_err());
        assert_eq!(fs::read_dir(&directory)?.count(), 1);
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn public_semantic_pack_is_not_served_as_local_cache() -> Result<()> {
        let root = TestStore::new()?;
        let (ir, ssa, result) = semantic_fixture();
        let saved = save_decompilation(&root.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        let directory = function_dir(&root.0, BINARY_ID, ENTRY)?;
        let pack = pack_path(&directory, &saved.artifact_id);
        let grant = std::process::Command::new("icacls")
            .arg(&pack)
            .arg("/grant")
            .arg("*S-1-1-0:(R)")
            .output()?;
        ensure!(
            grant.status.success(),
            "icacls failed: {}",
            String::from_utf8_lossy(&grant.stderr)
        );
        assert!(cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?.is_none());
        let refused = read_decompilation_page(&root.0, BINARY_ID, ENTRY, &saved.artifact_id, 0, 1)
            .unwrap_err();
        assert!(
            refused.is::<crate::store::trust::UnsafeLocalCache>(),
            "{refused:#}"
        );
        Ok(())
    }

    #[test]
    fn durable_lookup_requires_matching_graph_and_profile() -> Result<()> {
        let root = TestStore::new()?;
        let (ir, ssa, mut result) = semantic_fixture();
        let other_graph = "c".repeat(64);
        assert!(cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?.is_none());

        result.schema_version += 1;
        let incompatible = save_decompilation(&root.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        assert!(cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?.is_none());
        assert_eq!(
            read_decompilation_page(&root.0, BINARY_ID, ENTRY, &incompatible.artifact_id, 0, 1)?
                .lines
                .len(),
            1
        );

        result.schema_version -= 1;
        let saved = save_decompilation(&root.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        let cached = cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?
            .context("expected durable cache hit")?;
        assert_eq!(cached.artifact_id, saved.artifact_id);
        assert!(cached_decompilation(&root.0, BINARY_ID, ENTRY, &other_graph)?.is_none());

        let directory = function_dir(&root.0, BINARY_ID, ENTRY)?;
        remove_cache_hint(&directory, GRAPH_ID)?;
        fs::write(
            cache_path(
                &directory,
                &other_graph,
                profile::legacy_for_ir(IR_SCHEMA_VERSION),
            ),
            &saved.artifact_id,
        )?;
        // A hint naming another graph's or profile's artifact is no hit:
        // it is dropped as a repaired entry, and the lookup is a miss.
        let other_hint = cache_path(
            &directory,
            &other_graph,
            profile::legacy_for_ir(IR_SCHEMA_VERSION),
        );
        assert!(cached_decompilation(&root.0, BINARY_ID, ENTRY, &other_graph)?.is_none());
        assert!(!other_hint.exists());
        let hint = cache_path(
            &directory,
            GRAPH_ID,
            profile::legacy_for_ir(IR_SCHEMA_VERSION),
        );
        fs::write(&hint, incompatible.artifact_id)?;
        assert!(cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?.is_none());
        assert!(!hint.exists());
        Ok(())
    }

    /// Security review M1: a link planted in place of `functions` or of a
    /// function directory must not receive a semantic pack.
    #[test]
    fn semantic_writers_do_not_follow_links_planted_below_the_object_directory() -> Result<()> {
        let (ir, ssa, result) = semantic_fixture();
        for planted in ["functions", "function"] {
            let root = TestStore::new()?;
            let outside = TestStore::new()?;
            let directory = function_dir(&root.0, BINARY_ID, ENTRY)?;
            let link = match planted {
                "functions" => directory.parent().context("function directory")?.to_owned(),
                _ => directory.clone(),
            };
            crate::store::private_directory_builder(true)
                .create(link.parent().context("link parent")?)?;
            assert!(
                crate::store::test_links::plant(&outside.0, &link),
                "this host could not create a directory link"
            );
            let refusal = save_decompilation(&root.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)
                .err()
                .with_context(|| format!("{planted}: the writer went through the link"))?;
            assert!(
                format!("{refusal:#}").contains("redirected"),
                "{planted}: {refusal:#}"
            );
            assert_eq!(
                fs::read_dir(&outside.0)?.count(),
                0,
                "{planted}: entries were created behind the link"
            );
        }
        Ok(())
    }

    /// Security review H1(b): pseudocode of a store this installation did
    /// not produce is served with its provenance by default and not at all
    /// under the recompute policy, where only what this process rendered is.
    #[test]
    fn decompilations_of_a_received_store_are_labelled_or_recomputed() -> Result<()> {
        use crate::store::trust;
        let (ir, ssa, mut result) = semantic_fixture();
        // The store as it arrives: already filled when first opened here.
        let received = TestStore::new()?;
        crate::store::private_directory_builder(false).create(received.0.join("objects"))?;
        let planted = save_decompilation(&received.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        assert_eq!(trust::origin(&received.0), trust::Origin::Unknown);
        assert!(!trust::provenance(&received.0).authenticated);
        let served = cached_decompilation(&received.0, BINARY_ID, ENTRY, GRAPH_ID)?
            .context("the default policy serves and labels")?;
        assert_eq!(served.artifact_id, planted.artifact_id);

        let _policy = trust::tests::recompute_policy();
        assert!(
            cached_decompilation(&received.0, BINARY_ID, ENTRY, GRAPH_ID)?.is_none(),
            "unauthenticated pseudocode was served as a cache hit"
        );
        let refusal =
            read_decompilation_page(&received.0, BINARY_ID, ENTRY, &planted.artifact_id, 0, 1)
                .err()
                .context("unauthenticated pseudocode was read by its pin")?;
        assert!(
            refusal
                .downcast_ref::<trust::UnauthenticatedCache>()
                .is_some(),
            "{refusal:#}"
        );
        // Rendered again by this process (another result, so another ID).
        result.lines[0].text.push_str(" /* rendered here */");
        let rendered = save_decompilation(&received.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        assert_ne!(rendered.artifact_id, planted.artifact_id);
        let page =
            read_decompilation_page(&received.0, BINARY_ID, ENTRY, &rendered.artifact_id, 0, 1)?;
        assert!(page.lines[0].text.ends_with("/* rendered here */"));
        let cached = cached_decompilation(&received.0, BINARY_ID, ENTRY, GRAPH_ID)?
            .context("what this process rendered is served")?;
        assert_eq!(cached.artifact_id, rendered.artifact_id);
        assert!(
            read_decompilation_page(&received.0, BINARY_ID, ENTRY, &planted.artifact_id, 0, 1)
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn rebuilds_missing_cache_hint_without_losing_pinned_artifact() -> Result<()> {
        let root = TestStore::new()?;
        let (ir, ssa, result) = semantic_fixture();
        let saved = save_decompilation(&root.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        let directory = function_dir(&root.0, BINARY_ID, ENTRY)?;
        remove_cache_hint(&directory, GRAPH_ID)?;
        assert!(cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?.is_none());
        let page = read_decompilation_page(&root.0, BINARY_ID, ENTRY, &saved.artifact_id, 0, 1)?;
        assert_eq!(page.lines[0].text, "line 0");

        let resaved = save_decompilation(&root.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        assert_eq!(resaved.artifact_id, saved.artifact_id);
        assert_eq!(
            cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?
                .context("expected recovered cache hit")?
                .artifact_id,
            saved.artifact_id
        );
        Ok(())
    }

    fn remove_cache_hint(directory: &Path, graph_id: &str) -> Result<()> {
        let path = cache_path(
            directory,
            graph_id,
            profile::legacy_for_ir(IR_SCHEMA_VERSION),
        );
        #[cfg(windows)]
        match fs::remove_file(path.with_extension("packref")) {
            Ok(()) => return Ok(()),
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
        match fs::remove_file(path.with_extension("link")) {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(fs::remove_file(path)?),
            Err(error) => Err(error.into()),
        }
    }

    #[cfg(windows)]
    #[test]
    fn pack_hint_resolves_only_verified_canonical_content() -> Result<()> {
        let root = TestStore::new()?;
        let (ir, ssa, result) = semantic_fixture();
        let saved = save_decompilation(&root.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        let directory = function_dir(&root.0, BINARY_ID, ENTRY)?;
        let pointer = cache_path(
            &directory,
            GRAPH_ID,
            profile::legacy_for_ir(IR_SCHEMA_VERSION),
        );
        let hint = pointer.with_extension("packref");
        let canonical = pack_path(&directory, &saved.artifact_id);

        assert!(hint.is_file());
        assert!(!pointer.exists());
        // The hint is a second name of the pack: with the canonical name
        // gone it still opens, but names no canonical artifact. It is a miss
        // and dropped (WINDOWS-FILETYPE-QUEUE #12).
        let backup = canonical.with_extension("backup");
        fs::rename(&canonical, &backup)?;
        assert!(cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?.is_none());
        assert!(!hint.exists());
        fs::rename(&backup, &canonical)?;

        fs::write(&hint, b"invalid hint")?;
        assert!(cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?.is_none());
        assert!(!hint.exists());
        fs::write(&pointer, &saved.artifact_id)?;
        assert_eq!(
            cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?
                .context("expected regular cache hint")?
                .artifact_id,
            saved.artifact_id
        );
        fs::write(&pointer, "f".repeat(64))?;
        assert!(cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?.is_none());
        assert!(!pointer.exists());

        save_decompilation(&root.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        assert_eq!(
            cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?
                .context("expected rebuilt pack hint")?
                .artifact_id,
            saved.artifact_id
        );
        fs::write(&pointer, &saved.artifact_id)?;
        save_decompilation(&root.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        assert_eq!(fs::read_to_string(&pointer)?, saved.artifact_id);

        change_pack_byte(&canonical, 0)?;
        assert!(cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?.is_none());
        assert!(!pointer.exists() && !hint.exists());
        Ok(())
    }

    #[cfg(windows)]
    #[test]
    fn pack_hint_falls_back_when_hardlinks_are_denied() -> Result<()> {
        let root = TestStore::new()?;
        let pointer = root.0.join("cache.ref");
        let hint = pointer.with_extension("packref");
        let digest = sha256_bytes(b"directory is not a hardlink source");

        assert!(publish_windows_pack_hint(&root.0, &hint, &digest).is_err());
        assert!(!hint.exists());
        // Native Windows denies hardlinks to directories. Use a directory as
        // the source to exercise the permission fallback without changing ACLs.
        let digest_hex = crate::store::trust::hex(&digest);
        fs::create_dir(pack_path(&root.0, &digest_hex))?;
        publish_cache_entry(&root.0, &pointer, &digest)?;
        assert_eq!(fs::read_to_string(pointer)?, digest_hex);
        assert!(!hint.exists());
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn cache_link_rejects_paths_and_an_old_regular_hint_still_resolves() -> Result<()> {
        use std::os::unix::fs::symlink;

        let root = TestStore::new()?;
        let (ir, ssa, result) = semantic_fixture();
        let saved = save_decompilation(&root.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        let directory = function_dir(&root.0, BINARY_ID, ENTRY)?;
        let hint = cache_path(
            &directory,
            GRAPH_ID,
            profile::legacy_for_ir(IR_SCHEMA_VERSION),
        );
        let link = hint.with_extension("link");
        remove_cache_hint(&directory, GRAPH_ID)?;
        symlink(pack_path(&directory, &saved.artifact_id), &link)?;
        // A link to a path is no hint: dropped, and a miss.
        assert!(cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?.is_none());
        assert!(link.symlink_metadata().is_err());
        fs::write(&hint, &saved.artifact_id)?;
        assert_eq!(
            cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?
                .context("expected legacy cache hit")?
                .artifact_id,
            saved.artifact_id
        );
        fs::remove_file(&hint)?;
        save_decompilation(&root.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        assert_eq!(
            cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?
                .context("expected repaired cache hit")?
                .artifact_id,
            saved.artifact_id
        );
        Ok(())
    }

    #[test]
    fn durable_lookup_rejects_corrupted_manifest_and_blobs() -> Result<()> {
        let root = TestStore::new()?;
        let (ir, ssa, result) = semantic_fixture();
        let saved = save_decompilation(&root.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        let directory = function_dir(&root.0, BINARY_ID, ENTRY)?;
        let path = pack_path(&directory, &saved.artifact_id);
        let (_, manifest) = read_manifest(&root.0, BINARY_ID, ENTRY, &saved.artifact_id)?;
        let manifest_start = manifest.blobs().map(|blob| blob.bytes).sum();
        let chunk_start = manifest.chunks[0].blob.pack_offset;
        let read_lines =
            || read_decompilation_page(&root.0, BINARY_ID, ENTRY, &saved.artifact_id, 0, 1);
        let read_ir = || {
            read_semantic_document_page(
                &root.0,
                BINARY_ID,
                ENTRY,
                &saved.artifact_id,
                SemanticDocument::Ir,
                0,
                1,
            )
        };
        assert_eq!(read_lines()?.lines.len(), 1);
        assert_eq!(read_ir()?.page_bytes, 1);
        for offset in [manifest_start, chunk_start] {
            change_pack_byte(&path, offset)?;
            assert!(read_lines().is_err());
            // Same-size corruption fails verification: the hint is dropped
            // and the lookup is a miss, so the caller renders again.
            assert!(cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?.is_none());
            let repairs = repairs_under(&root.0);
            assert!(
                repairs
                    .iter()
                    .any(|repair| repair.reason.contains("SHA-256")),
                "{repairs:?}"
            );
            // Publishing the same result verifies the colliding pack and
            // replaces it, as damaged, with the one just written.
            let resaved = save_decompilation(&root.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
            assert_eq!(resaved.artifact_id, saved.artifact_id);
            assert!(repairs_under(&root.0).iter().any(|repair| {
                repair.path == path && repair.reason.starts_with("replaced a damaged pack")
            }));
            assert_eq!(read_lines()?.lines.len(), 1);
            assert_eq!(
                cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?
                    .context("the repaired entry is a hit")?
                    .artifact_id,
                saved.artifact_id
            );
        }
        change_pack_byte(&path, manifest.ir.pack_offset)?;
        assert!(read_ir().is_err());
        change_pack_byte(&path, manifest.ir.pack_offset)?;
        let initial = fs::read(&path)?;
        let mut inserted = initial.clone();
        inserted.insert(usize::try_from(manifest_start)?, 0);
        fs::write(&path, inserted)?;
        let error = read_ir().expect_err("the cached index must match the current payload length");
        assert!(error.to_string().contains("payload size"));
        fs::write(&path, initial)?;
        assert_eq!(read_lines()?.lines.len(), 1);
        assert_eq!(read_ir()?.page_bytes, 1);
        let file = OpenOptions::new().write(true).open(&path)?;
        file.set_len(file.metadata()?.len() - 1)?;
        drop(file);
        assert!(cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?.is_none());
        Ok(())
    }

    /// Take the repairs recorded below `root`, leaving those of other
    /// tests of this process.
    fn repairs_under(root: &Path) -> Vec<CacheRepair> {
        let mut repairs = CACHE_REPAIRS.lock().unwrap();
        let (ours, others) = std::mem::take(&mut *repairs)
            .into_iter()
            .partition(|repair| repair.path.starts_with(root));
        *repairs = others;
        ours
    }
    /// WINDOWS-FILETYPE-QUEUE #12: a store copied by a tool that stops at
    /// MAX_PATH lost one pack. The hint that names it is a cache miss, is
    /// dropped and reported, and the next save makes the entry whole. The
    /// store root is deep enough that every path in it passes 260 UTF-16
    /// units, which the standard library opens through `\\?\` paths.
    #[test]
    fn a_hint_whose_pack_is_missing_is_a_repaired_miss_under_a_long_root() -> Result<()> {
        let store = TestStore::new()?;
        let mut root = store.0.clone();
        while root.as_os_str().len() < 200 {
            root.push("deep-directory-name-for-a-long-store-path");
        }
        crate::store::private_directory_builder(true).create(&root)?;
        let (ir, ssa, result) = semantic_fixture();
        let saved = save_decompilation(&root, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        let directory = function_dir(&root, BINARY_ID, ENTRY)?;
        let pack = pack_path(&directory, &saved.artifact_id);
        let hint = cache_path(
            &directory,
            GRAPH_ID,
            profile::legacy_for_ir(IR_SCHEMA_VERSION),
        );
        assert!(pack.as_os_str().len() > 260 && hint.as_os_str().len() > 260);
        assert!(cached_decompilation(&root, BINARY_ID, ENTRY, GRAPH_ID)?.is_some());

        fs::remove_file(&pack)?;
        assert!(cached_decompilation(&root, BINARY_ID, ENTRY, GRAPH_ID)?.is_none());
        // Other tests of this process repair their own stores meanwhile.
        let ours = |repairs: Vec<CacheRepair>| -> Vec<CacheRepair> {
            repairs
                .into_iter()
                .filter(|repair| repair.path == hint)
                .collect()
        };
        let repairs = ours(repairs_under(&root));
        assert_eq!(repairs.len(), 1, "{repairs:?}");
        assert!(repairs[0].reason.starts_with("dropped a lookup hint"));
        // A second lookup is an ordinary miss: nothing is left to repair.
        assert!(cached_decompilation(&root, BINARY_ID, ENTRY, GRAPH_ID)?.is_none());
        assert!(ours(repairs_under(&root)).is_empty());

        let resaved = save_decompilation(&root, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        assert_eq!(resaved.artifact_id, saved.artifact_id);
        assert_eq!(
            cached_decompilation(&root, BINARY_ID, ENTRY, GRAPH_ID)?
                .context("the rebuilt entry is a hit")?
                .artifact_id,
            saved.artifact_id
        );
        Ok(())
    }

    /// A read that fails for a reason that says nothing about the bytes
    /// (here a directory where the pack should be) is an error and removes
    /// nothing.
    #[test]
    fn a_transient_failure_keeps_the_hint() -> Result<()> {
        let root = TestStore::new()?;
        let (ir, ssa, result) = semantic_fixture();
        let saved = save_decompilation(&root.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        let directory = function_dir(&root.0, BINARY_ID, ENTRY)?;
        let hint = cache_path(
            &directory,
            GRAPH_ID,
            profile::legacy_for_ir(IR_SCHEMA_VERSION),
        );
        let error = io::Error::from(io::ErrorKind::PermissionDenied);
        assert!(is_transient(&anyhow::Error::from(error)));
        assert!(!is_transient(&anyhow::anyhow!(
            "SHA-256 verification failed"
        )));
        assert!(!is_transient(&anyhow::Error::from(io::Error::from(
            io::ErrorKind::NotFound
        ))));
        let error = repair_cache_hint(
            &hint,
            Some(&saved.artifact_id),
            io::Error::from(io::ErrorKind::PermissionDenied).into(),
        )
        .expect_err("a transient error is returned");
        assert!(error.downcast_ref::<io::Error>().is_some());
        assert!(cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?.is_some());
        Ok(())
    }
    #[test]
    fn buffered_json_blob_enforces_the_limit_on_the_final_batch() -> Result<()> {
        let value = vec![0; DOCUMENT_STORAGE_PAGE_BYTES / 2];
        let expected = serde_json::to_vec(&value)?;
        let limit = expected.len() as u64;
        let mut encoded = Vec::new();
        let blob = encode_json_blob(&mut encoded, &value, limit, true)?;
        assert_eq!(encoded, expected);
        assert_eq!(blob.bytes, limit);
        assert_eq!(blob.sha256, sha256_hex(&expected));
        let expected_hashes: Vec<_> = expected
            .chunks(DOCUMENT_STORAGE_PAGE_BYTES)
            .map(sha256_hex)
            .collect();
        assert_eq!(blob.page_hashes, expected_hashes);

        encoded.clear();
        let error = encode_json_blob(&mut encoded, &value, limit - 1, true).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("serialized artifact exceeds storage limit")
        );
        assert_eq!(encoded, expected[..DOCUMENT_STORAGE_PAGE_BYTES]);
        Ok(())
    }

    #[test]
    fn document_ranges_verify_intersecting_pages_and_legacy_whole_hashes() -> Result<()> {
        let root = TestStore::new()?;
        let value = "δ".repeat(MAX_SEMANTIC_PAGE_BYTES);
        let mut encoded = Vec::new();
        let mut blob = write_json_blob(&mut encoded, &value)?;
        let mut storage = BlobStorage::Loose {
            root: root.0.clone(),
            directory: root.0.clone(),
        };
        let boundary = MAX_SEMANTIC_PAGE_BYTES as u64;
        assert_eq!(blob.page_hashes.len(), 3);
        let from = boundary - 1;
        let end = boundary + 5;
        let path = content_path(&root.0, "semantic", &blob.sha256);
        fs::write(&path, &encoded)?;
        assert_eq!(
            read_blob_range(&mut storage, &blob, from, end)?,
            encoded[from as usize..end as usize]
        );
        let mut corrupted = encoded.clone();
        corrupted[2 * MAX_SEMANTIC_PAGE_BYTES] ^= 1;
        fs::write(&path, corrupted)?;
        assert_eq!(
            read_blob_range(&mut storage, &blob, from, end)?,
            encoded[from as usize..end as usize]
        );
        assert!(read_blob_range(&mut storage, &blob, 2 * boundary, 2 * boundary + 1).is_err());
        blob.page_hashes.clear();
        assert!(read_blob_range(&mut storage, &blob, from, end).is_err());
        fs::write(&path, &encoded)?;
        assert_eq!(
            read_blob_range(&mut storage, &blob, from, end)?,
            encoded[from as usize..end as usize]
        );
        let mut corrupted = encoded.clone();
        corrupted[2 * MAX_SEMANTIC_PAGE_BYTES] ^= 1;
        fs::write(path, corrupted)?;
        assert_eq!(
            read_blob_range(&mut storage, &blob, from, end)?,
            encoded[from as usize..end as usize]
        );
        assert!(read_blob_range(&mut storage, &blob, 2 * boundary, 2 * boundary + 1).is_err());
        Ok(())
    }

    #[test]
    fn packed_ranges_seek_relative_to_the_blob_and_verify_only_requested_pages() -> Result<()> {
        let root = TestStore::new()?;
        let path = root.0.join("payload.pack");
        let (mut encoded, prefix) = (b"first document".to_vec(), 14u64);
        let value = "δ".repeat(MAX_SEMANTIC_PAGE_BYTES);
        let mut blob = write_json_blob(&mut encoded, &value)?;
        blob.pack_offset = prefix;
        fs::write(&path, &encoded)?;
        let mut storage = BlobStorage::Pack(File::open(&path)?);
        let boundary = MAX_SEMANTIC_PAGE_BYTES as u64;
        let (from, end) = (boundary - 1, boundary + 5);
        let expected = &encoded[(prefix + from) as usize..(prefix + end) as usize];
        assert_eq!(read_blob_range(&mut storage, &blob, from, end)?, expected);
        change_pack_byte(&path, prefix + 2 * boundary)?;
        assert_eq!(read_blob_range(&mut storage, &blob, from, end)?, expected);
        assert!(read_blob_range(&mut storage, &blob, 2 * boundary, 2 * boundary + 1).is_err());
        Ok(())
    }

    #[test]
    fn loose_artifacts_remain_readable_and_never_mask_a_corrupt_pack() -> Result<()> {
        let root = TestStore::new()?;
        let (ir, ssa, result) = semantic_fixture();
        let saved = save_decompilation(&root.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        let directory = function_dir(&root.0, BINARY_ID, ENTRY)?;
        let path = pack_path(&directory, &saved.artifact_id);
        let (mut storage, manifest) = read_manifest(&root.0, BINARY_ID, ENTRY, &saved.artifact_id)?;
        for blob in manifest.blobs() {
            let mut bytes = vec![0; blob.bytes as usize];
            storage.seek_blob(blob, 0)?.read_exact(&mut bytes)?;
            fs::write(content_path(&directory, "semantic", &blob.sha256), bytes)?;
        }
        drop(storage);
        fs::write(
            content_path(&directory, "decompilation", &saved.artifact_id),
            serde_json::to_vec(manifest.as_ref())?,
        )?;
        change_pack_byte(&path, manifest.chunks[0].blob.pack_offset)?;
        // The loose copy does not mask the damaged pack: the hint is a miss.
        assert!(cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?.is_none());
        fs::remove_file(&path)?;
        fs::write(
            cache_path(
                &directory,
                GRAPH_ID,
                profile::legacy_for_ir(IR_SCHEMA_VERSION),
            ),
            &saved.artifact_id,
        )?;
        assert_eq!(
            cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?
                .context("missing legacy cache hit")?
                .artifact_id,
            saved.artifact_id
        );
        let page = read_decompilation_page(&root.0, BINARY_ID, ENTRY, &saved.artifact_id, 0, 1)?;
        assert_eq!(page.lines[0].text, "line 0");
        Ok(())
    }

    #[test]
    fn pages_stay_pinned_and_preserve_provenance() -> Result<()> {
        let root = TestStore::new()?;
        let (ir, ssa, mut result) = semantic_fixture();
        result.unknowns = vec![
            Unknown {
                address: Some(ENTRY),
                reason: "unresolved effect".to_owned(),
            },
            Unknown {
                address: Some(ENTRY + 1),
                reason: "unresolved edge".to_owned(),
            },
        ];
        let first = save_decompilation(&root.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        assert_eq!(first.line_count, 260);
        assert_eq!(first.status, result.status);
        assert_eq!(first.graph_artifact_id, GRAPH_ID);

        result.lines[0].text = "replacement".to_owned();
        result.unknowns[1].reason = "revised".to_owned();
        let second = save_decompilation(&root.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        assert_ne!(first.artifact_id, second.artifact_id);

        let page = read_decompilation_page(&root.0, BINARY_ID, ENTRY, &first.artifact_id, 0, 1)?;
        assert_eq!(page.lines[0].text, "line 0");
        assert_eq!(page.next_offset, Some(1));

        let mut next = Some(126);
        let mut observed = 126;
        while let Some(offset) = next {
            let page =
                read_decompilation_page(&root.0, BINARY_ID, ENTRY, &first.artifact_id, offset, 17)?;
            assert_eq!(page.artifact.artifact_id, first.artifact_id);
            for line in page.lines {
                assert_eq!(line.text, format!("line {observed}"));
                let source = line.source.context("missing source provenance")?;
                assert_eq!(source.address, ENTRY + observed);
                assert_eq!(source.size, 1);
                assert_eq!(source.bytes, "90");
                observed += 1;
            }
            next = page.next_offset;
        }
        assert_eq!(observed, 260);
        let unknowns =
            read_decompilation_diagnostics(&root.0, BINARY_ID, ENTRY, &first.artifact_id)?;
        assert_eq!(unknowns.len(), result.unknowns.len());
        let page = read_diagnostic_page(&root.0, BINARY_ID, ENTRY, &first.artifact_id, 0, 1)?;
        assert_eq!(page.next_offset, Some(1));
        let page = read_diagnostic_page(&root.0, BINARY_ID, ENTRY, &first.artifact_id, 1, 1)?;
        assert_eq!(page.unknowns[0].address, Some(ENTRY + 1));
        assert_eq!(page.unknowns[0].reason, "unresolved edge");
        assert_eq!(page.next_offset, None);
        let document = read_semantic_document_page(
            &root.0,
            BINARY_ID,
            ENTRY,
            &first.artifact_id,
            SemanticDocument::Ir,
            0,
            MAX_SEMANTIC_PAGE_BYTES,
        )?;
        let bytes = STANDARD.decode(document.data_base64)?;
        assert_eq!(bytes, serde_json::to_vec(&ir)?);
        assert_eq!(document.document_sha256, sha256_hex(&bytes));
        assert_eq!(document.next_offset, None);
        assert!(
            read_decompilation_page(&root.0, BINARY_ID, ENTRY, &first.artifact_id, 261, 1).is_err()
        );
        assert!(
            read_decompilation_page(
                &root.0,
                BINARY_ID,
                ENTRY,
                &first.artifact_id,
                0,
                MAX_DECOMPILATION_PAGE_LINES + 1,
            )
            .is_err()
        );

        let (mut storage, manifest) = read_manifest(&root.0, BINARY_ID, ENTRY, &first.artifact_id)?;
        let stored_ir: FunctionIr = storage.read_blob_json(&manifest.ir)?;
        assert_eq!(stored_ir.entry, ir.entry);
        let stored_ssa: FunctionSsa = storage.read_blob_json(&manifest.ssa)?;
        assert_eq!(stored_ssa.status, ssa.status);
        drop(storage);
        let directory = function_dir(&root.0, BINARY_ID, ENTRY)?;
        let path = pack_path(&directory, &first.artifact_id);
        change_pack_byte(&path, manifest.chunks[0].blob.pack_offset)?;
        let error = read_decompilation_page(&root.0, BINARY_ID, ENTRY, &first.artifact_id, 0, 1)
            .expect_err("corrupt pseudocode chunk must fail");
        assert!(error.to_string().contains("SHA-256"));
        Ok(())
    }

    #[test]
    fn compact_chunk_bound_preserves_json_cuts_and_rejects_unknown_sizes() -> Result<()> {
        use crate::decompile::SourceSpan;
        use crate::decompile::origin::Basis;
        use crate::decompile::tokens::{EntityRef, Token, TokenKind};
        use crate::decompile::{StackAccess, StackAccessKind, StackRegister};

        let line = SourceLine {
            text: "\0\\\"é".to_owned(),
            source: Some(SourceSpan {
                address: u64::MAX,
                size: u32::MAX,
                bytes: "\0\\\"é".to_owned(),
            }),
            call_sites: Vec::new(),
            stack_accesses: vec![StackAccess {
                kind: StackAccessKind::Write,
                width_bits: u16::MAX,
                entry_register: StackRegister::MipsR29,
                displacement: i64::MIN,
                base_definition: u32::MAX,
            }],
            tokens: vec![Token {
                start: u32::MAX,
                len: u16::MAX,
                kind: TokenKind::Unknown,
                origin: u32::MAX,
                basis: Basis::Unknown,
                origin_truncated: true,
                entity: Some(EntityRef::Address { address: u64::MAX }),
                assumption: Some(u32::MAX),
            }],
        };
        let mut lines = vec![line; MAX_DECOMPILATION_PAGE_LINES + 1];
        assert!(compact_chunks_are_line_limited(&lines));

        // The original count-only writer would accept each whole group with
        // room for delimiters, so its only split is the same line-count cut.
        for chunk in lines.chunks(MAX_DECOMPILATION_PAGE_LINES) {
            let json = serde_json::to_vec(chunk)?;
            assert!(json.len() <= MAX_CHUNK_BYTES);
        }

        lines.truncate(2);
        lines[0].text = "x".repeat(MAX_CHUNK_BYTES / 6);
        assert!(!compact_chunks_are_line_limited(&lines));
        assert!(serde_json::to_vec(&lines)?.len() <= MAX_CHUNK_BYTES);
        lines[0].text = "\0".repeat(MAX_CHUNK_BYTES / 6);
        assert!(!compact_chunks_are_line_limited(&lines));
        assert!(serde_json::to_vec(&lines[0])?.len() > MAX_CHUNK_BYTES - 2);
        Ok(())
    }

    #[test]
    fn page_byte_limit_preserves_follow_up_lines() -> Result<()> {
        let root = TestStore::new()?;
        let (ir, ssa, mut result) = semantic_fixture();
        result.lines.truncate(2);
        for line in &mut result.lines {
            line.text = "x".repeat(MAX_CHUNK_BYTES * 2 / 3);
        }
        let saved = save_decompilation(&root.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        let first = read_decompilation_page(&root.0, BINARY_ID, ENTRY, &saved.artifact_id, 0, 2)?;
        assert_eq!(first.lines.len(), 1);
        assert_eq!(first.next_offset, Some(1));
        let second = read_decompilation_page(&root.0, BINARY_ID, ENTRY, &saved.artifact_id, 1, 2)?;
        assert_eq!(second.lines.len(), 1);
        assert_eq!(second.next_offset, None);
        assert_eq!(second.lines[0].text, result.lines[1].text);
        Ok(())
    }

    #[test]
    fn oversized_single_pseudocode_line_saves_and_pages_in_isolation() -> Result<()> {
        let root = TestStore::new()?;
        let (ir, ssa, mut result) = semantic_fixture();
        result.lines.truncate(3);
        result.lines[0].text = "short prefix".to_owned();
        result.lines[1].text = "y".repeat(MAX_CHUNK_BYTES + 32_768);
        result.lines[2].text = "short suffix".to_owned();
        let saved = save_decompilation(&root.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        let p0 = read_decompilation_page(&root.0, BINARY_ID, ENTRY, &saved.artifact_id, 0, 10)?;
        assert_eq!(p0.lines.len(), 1);
        assert_eq!(p0.lines[0].text, "short prefix");
        assert_eq!(p0.next_offset, Some(1));
        let p1 = read_decompilation_page(&root.0, BINARY_ID, ENTRY, &saved.artifact_id, 1, 10)?;
        assert_eq!(p1.lines.len(), 1);
        assert_eq!(p1.lines[0].text.len(), MAX_CHUNK_BYTES + 32_768);
        assert_eq!(p1.next_offset, Some(2));
        let p2 = read_decompilation_page(&root.0, BINARY_ID, ENTRY, &saved.artifact_id, 2, 10)?;
        assert_eq!(p2.lines.len(), 1);
        assert_eq!(p2.lines[0].text, "short suffix");
        assert_eq!(p2.next_offset, None);
        Ok(())
    }

    #[test]
    fn callee_log_records_and_replays_callee_arity() -> Result<()> {
        use crate::decompile::callee_reads::CalleeArity;
        use crate::decompile::calls::CalleeSource;
        use crate::ir::CallConvention;

        struct AritySource;
        impl CalleeSource for AritySource {
            fn callee_arity(
                &self,
                address: u64,
                _convention: CallConvention,
            ) -> Option<CalleeArity> {
                match address {
                    0x2000 => Some(CalleeArity {
                        reads: 0,
                        exact: false,
                        exact_extended: true,
                    }),
                    0x3000 => Some(CalleeArity {
                        reads: 0b11,
                        exact: true,
                        exact_extended: true,
                    }),
                    _ => None,
                }
            }
        }

        let recording = Recording::new(&AritySource);
        assert_eq!(
            recording.callee_arity(0x2000, CallConvention::SysvAmd64),
            Some(CalleeArity {
                reads: 0,
                exact: false,
                exact_extended: true,
            })
        );
        assert_eq!(
            recording.callee_arity(0x3000, CallConvention::SysvAmd64),
            Some(CalleeArity {
                reads: 0b11,
                exact: true,
                exact_extended: true,
            })
        );
        assert_eq!(
            recording.callee_arity(0x4000, CallConvention::SysvAmd64),
            None
        );

        let log = recording.into_log();
        let encoded = log.encode(ENTRY)?;
        let decoded = CalleeLog::decode(&encoded, ENTRY)?;
        assert_eq!(decoded, log);
        assert_eq!(
            decoded.callee_arity(0x2000, CallConvention::SysvAmd64),
            Some(CalleeArity {
                reads: 0,
                exact: false,
                exact_extended: true,
            })
        );
        assert_eq!(
            decoded.callee_arity(0x3000, CallConvention::SysvAmd64),
            Some(CalleeArity {
                reads: 0b11,
                exact: true,
                exact_extended: true,
            })
        );
        assert_eq!(
            decoded.callee_arity(0x4000, CallConvention::SysvAmd64),
            None
        );
        Ok(())
    }

    #[test]
    fn unrelated_plt_export_keeps_local_proofs_on_replay() -> Result<()> {
        use crate::callee_effects::PreservedAbi;
        use crate::decompile::callee_reads::CalleeArity;
        use crate::decompile::calls::CalleeSource;
        use crate::decompile::elf_plt_exports::{ElfPltExports, tests::listed_export};
        use crate::ir::CallConvention;
        struct Local;
        impl CalleeSource for Local {
            fn strict_shown_arity(&self, address: u64, _: CallConvention) -> Option<CalleeArity> {
                matches!(address, 0x8000 | 0x1090).then_some(CalleeArity {
                    reads: 1,
                    exact: true,
                    exact_extended: true,
                })
            }
            fn go_spilled_inputs(&self, address: u64) -> Option<u8> {
                (address == 0x9000).then_some(2)
            }
            fn local_plt_target(&self, address: u64) -> Option<u64> {
                (address == 0x1070).then_some(0x9000)
            }
            fn callee_preserved(&self, address: u64, _: PreservedAbi, wanted: u64) -> u64 {
                if address == 0x9000 { wanted & 0x60 } else { 0 }
            }
        }
        let check = |source: &dyn CalleeSource| {
            let names = ElfPltExports::for_graph(&listed_export(), source).unwrap();
            let abi = CallConvention::SysvAmd64;
            assert_eq!(
                names.strict_shown_arity(0x8000, abi),
                Local.strict_shown_arity(0x8000, abi)
            );
            // The local definition at 0x1090 has an exact mask. Its stub
            // may dispatch elsewhere and must not inherit that mask.
            assert_eq!(names.strict_shown_arity(0x1060, abi), None);
            assert_eq!(names.go_spilled_inputs(0x9000), Some(2));
            assert_eq!(names.local_plt_target(0x1070), Some(0x9000));
            assert_eq!(
                names.callee_preserved(0x9000, PreservedAbi::SysvAmd64, 0x30),
                0x20
            );
            assert_eq!(names.name(0x1060).as_deref(), Some("release"));
            assert_eq!(names.local_plt_target(0x1060), None);
            assert_eq!(
                names.callee_preserved(0x1060, PreservedAbi::SysvAmd64, 0x30),
                0
            );
        };
        let recording = Recording::new(&Local);
        check(&recording);
        let bytes = recording.into_log().encode_v2(ENTRY)?;
        check(&CalleeLog::decode(&bytes, ENTRY)?);
        Ok(())
    }

    #[test]
    fn go_padded_frame_replays_the_new_answer_only_for_its_recording() -> Result<()> {
        use crate::decompile::calls::CalleeSource;
        use crate::go_pclntab::GoFrame;
        struct Aligned;
        impl CalleeSource for Aligned {
            fn go_frame_with_padding(&self, addr: u64) -> Option<GoFrame> {
                (addr == ENTRY).then_some(GoFrame::Spills(2))
            }
        }
        assert_eq!(Aligned.go_frame(ENTRY), None);
        let recording = Recording::new(&Aligned);
        let expected = Some(GoFrame::Spills(2));
        assert_eq!(recording.go_frame_with_padding(ENTRY), expected);
        let bytes = recording.into_log().encode_v2(ENTRY)?;
        let replay = CalleeLog::decode(&bytes, ENTRY)?;
        assert_eq!(replay.go_frame_with_padding(ENTRY), expected);
        assert_eq!(replay.go_frame_with_padding(ENTRY + 1), None);
        assert!(CalleeLog::decode(&bytes[..bytes.len() - 1], ENTRY).is_err());
        struct Restart;
        impl CalleeSource for Restart {
            fn go_frame_with_aligned_restart(&self, addr: u64) -> Option<GoFrame> {
                (addr == ENTRY).then_some(GoFrame::Spills(5))
            }
        }
        let recording = Recording::new(&Restart);
        assert_eq!(recording.go_frame_with_padding(ENTRY), None);
        let expected = Some(GoFrame::Spills(5));
        assert_eq!(recording.go_frame_with_aligned_restart(ENTRY), expected);
        let bytes = recording.into_log().encode_v2(ENTRY)?;
        let replay = CalleeLog::decode(&bytes, ENTRY)?;
        assert_eq!(replay.go_frame_with_aligned_restart(ENTRY), expected);
        Ok(())
    }

    #[test]
    fn go_frame_prefix_is_scoped_to_its_producer() -> Result<()> {
        use crate::decompile::{calls::CalleeSource, profile};
        use crate::go_pclntab::GoFrame;
        struct Prefix(GoFrame);
        impl CalleeSource for Prefix {
            fn go_frame_with_provenance(&self, _: u64) -> Option<GoFrame> {
                Some(self.0)
            }
            fn darwin_stack_check_slot(&self, _: u64) -> bool {
                true
            }
        }
        for darwin in [false, true] {
            for frame in [
                GoFrame::Spills(1),
                GoFrame::Spills(2),
                GoFrame::Spills(9),
                GoFrame::Spills(10),
                GoFrame::Stack(80),
                GoFrame::Stack(120),
            ] {
                let source = Prefix(frame);
                let recording = Recording::new(&source);
                if darwin {
                    assert!(recording.darwin_stack_check_slot(ENTRY));
                }
                assert_eq!(recording.go_frame_with_provenance(ENTRY), Some(frame));
                let bytes = recording.into_log().encode_v2(ENTRY)?;
                assert_eq!(bytes[0], if darwin { 31 } else { 30 });
                let result = CalleeLog::decode_for(&bytes, ENTRY, profile::current());
                if frame == GoFrame::Spills(10) {
                    assert!(result.is_err());
                    continue;
                }
                let replay = result?;
                assert_eq!(replay.go_frame_with_provenance(ENTRY), Some(frame));
                let historic =
                    |id| CalleeLog::decode_for(&bytes, ENTRY, profile::profile(id).unwrap());
                assert_eq!(
                    historic(0xffff_ffff_ffff_b43d)?.go_frame_with_provenance(ENTRY),
                    Some(frame)
                );
                assert_eq!(
                    historic(0xffff_ffff_ffff_b3d9).is_ok(),
                    frame != GoFrame::Spills(1)
                );
            }
        }
        Ok(())
    }

    #[test]
    fn go_frame_log_separates_register_counts_from_stack_widths() -> Result<()> {
        use crate::decompile::{calls::CalleeSource, profile};
        use crate::go_pclntab::GoFrame;
        struct Evidence;
        impl CalleeSource for Evidence {
            fn go_frame(&self, addr: u64) -> Option<GoFrame> {
                Some(if addr == ENTRY {
                    GoFrame::Stack(80)
                } else {
                    GoFrame::Spills(4)
                })
            }
        }
        let recording = Recording::new(&Evidence);
        for addr in [ENTRY, ENTRY + 1] {
            assert_eq!(recording.go_frame(addr), Evidence.go_frame(addr));
        }
        let mut bytes = recording.into_log().encode_v2(ENTRY)?;
        let replay = CalleeLog::decode(&bytes, ENTRY)?;
        for addr in [ENTRY, ENTRY + 1] {
            assert_eq!(replay.go_frame(addr), Evidence.go_frame(addr));
        }
        assert!(replay.go_inputs_match(profile::current()));
        assert!(!replay.go_inputs_match(profile::profile(0xffff_ffff_ffff_b249).unwrap()));
        bytes[0] = 28;
        assert!(CalleeLog::decode(&bytes, ENTRY).is_err());
        Ok(())
    }

    #[test]
    fn go_trace_boundaries_require_the_matching_journal_and_profile() -> Result<()> {
        use crate::decompile::{calls::CalleeSource, profile};
        use crate::go_pclntab::GoGroups;
        struct Evidence;
        impl CalleeSource for Evidence {
            fn go_input_groups(&self, _: u64) -> Option<GoGroups> {
                GoGroups::from_mask(0b101)
            }
        }
        let recording = Recording::new(&Evidence);
        assert_eq!(recording.go_input_groups(ENTRY), GoGroups::from_mask(5));
        let mut bytes = recording.into_log().encode_v2(ENTRY)?;
        let replay = CalleeLog::decode(&bytes, ENTRY)?;
        assert_eq!(replay.go_input_groups(ENTRY), GoGroups::from_mask(5));
        assert!(replay.go_inputs_match(profile::current()));
        assert!(!replay.go_inputs_match(profile::profile(0xffff_ffff_ffff_b1e5).unwrap()));
        bytes[0] = 26;
        assert!(CalleeLog::decode(&bytes, ENTRY).is_err());
        Ok(())
    }

    #[test]
    fn go_tail_area_and_spill_prefix_replay_independently() -> Result<()> {
        use crate::decompile::{calls::CalleeSource, profile};
        struct Evidence;
        impl CalleeSource for Evidence {
            fn go_spilled_inputs(&self, _: u64) -> Option<u8> {
                Some(3)
            }
            fn go_area_words(&self, _: u64) -> Option<u8> {
                Some(7)
            }
        }
        let recording = Recording::new(&Evidence);
        assert_eq!(recording.go_spilled_inputs(ENTRY), Some(3));
        assert_eq!(recording.go_area_words(ENTRY), Some(7));
        let mut bytes = recording.into_log().encode_v2(ENTRY)?;
        let replay = CalleeLog::decode(&bytes, ENTRY)?;
        assert_eq!(replay.go_spilled_inputs(ENTRY), Some(3));
        assert_eq!(replay.go_area_words(ENTRY), Some(7));
        assert!(replay.go_inputs_match(profile::current()));
        assert!(!replay.go_inputs_match(profile::profile(0xffff_ffff_ffff_b181).unwrap()));
        bytes[0] = 24;
        assert!(CalleeLog::decode(&bytes, ENTRY).is_err());
        Ok(())
    }

    #[test]
    fn go_spilled_inputs_survive_offline_replay() -> Result<()> {
        use crate::decompile::calls::CalleeSource;
        struct Evidence;
        impl CalleeSource for Evidence {
            fn go_spilled_inputs(&self, _: u64) -> Option<u8> {
                Some(3)
            }
        }
        let recording = Recording::new(&Evidence);
        assert_eq!(recording.go_spilled_inputs(ENTRY), Some(3));
        let mut bytes = recording.into_log().encode_v2(ENTRY)?;
        let replay = CalleeLog::decode(&bytes, ENTRY)?;
        assert_eq!(replay.go_spilled_inputs(ENTRY), Some(3));
        assert!(
            !replay.go_inputs_match(
                crate::decompile::profile::profile(0xffff_ffff_ffff_b0b9).unwrap()
            )
        );
        bytes[0] = 22;
        assert!(CalleeLog::decode(&bytes, ENTRY).is_err());
        Ok(())
    }

    #[test]
    fn go_input_evidence_survives_an_independent_body_query() -> Result<()> {
        use crate::decompile::callee_reads::CalleeArity;
        use crate::decompile::calls::CalleeSource;
        use crate::ir::CallConvention;
        struct Evidence;
        impl CalleeSource for Evidence {
            fn callee_arity(&self, _: u64, _: CallConvention) -> Option<CalleeArity> {
                Some(CalleeArity {
                    reads: 1,
                    exact: false,
                    exact_extended: false,
                })
            }
            fn strict_shown_arity(&self, _: u64, _: CallConvention) -> Option<CalleeArity> {
                Some(CalleeArity {
                    reads: 0,
                    exact: true,
                    exact_extended: true,
                })
            }
        }
        for abi in [
            CallConvention::GoInternalAmd64,
            CallConvention::GoInternalArm64,
        ] {
            let recording = Recording::new(&Evidence);
            let area = recording.strict_shown_arity(ENTRY, abi);
            let body = recording.callee_arity(ENTRY, abi);
            let bytes = recording.into_log().encode_v2(ENTRY)?;
            let replay = CalleeLog::decode(&bytes, ENTRY)?;
            assert_eq!(replay.strict_shown_arity(ENTRY, abi), area);
            assert_eq!(replay.callee_arity(ENTRY, abi), body);
            assert!(!replay.go_inputs_match(crate::decompile::profile::before_argument_evidence()));
            let mut older = bytes;
            older[0] = 18;
            assert!(CalleeLog::decode(&older, ENTRY).is_err());
        }
        Ok(())
    }

    #[test]
    fn callee_log_keeps_shown_arity_answers_in_version_14() -> Result<()> {
        use crate::decompile::callee_reads::CalleeArity;
        use crate::decompile::calls::CalleeSource;
        use crate::ir::CallConvention;

        const ARCHIVED: CalleeArity = CalleeArity {
            reads: 0b111,
            exact: false,
            exact_extended: false,
        };
        const SHOWN: CalleeArity = CalleeArity {
            reads: 0,
            exact: true,
            exact_extended: true,
        };
        struct Both;
        impl CalleeSource for Both {
            fn callee_arity(&self, _: u64, _: CallConvention) -> Option<CalleeArity> {
                Some(ARCHIVED)
            }
            fn shown_arity(&self, _: u64, _: CallConvention) -> Option<CalleeArity> {
                Some(SHOWN)
            }
        }

        let recording = Recording::new(&Both);
        let _ = recording.callee_arity(0x2000, CallConvention::SysvAmd64);
        let _ = recording.shown_arity(0x2000, CallConvention::SysvAmd64);
        let _ = recording.shown_arity(0x3000, CallConvention::Aapcs64);
        let log = recording.into_log();
        let encoded = log.encode(ENTRY)?;
        assert_eq!(encoded[0], 14);
        let decoded = CalleeLog::decode(&encoded, ENTRY)?;
        assert_eq!(decoded, log);
        // Both answers for one callee and convention stay apart.
        assert_eq!(
            decoded.callee_arity(0x2000, CallConvention::SysvAmd64),
            Some(ARCHIVED)
        );
        assert_eq!(
            decoded.shown_arity(0x2000, CallConvention::SysvAmd64),
            Some(SHOWN)
        );
        assert_eq!(
            decoded.shown_arity(0x3000, CallConvention::Aapcs64),
            Some(SHOWN)
        );
        assert_eq!(decoded.shown_arity(0x3000, CallConvention::SysvAmd64), None);
        // One encoding per log: the same answers under version 12 are refused.
        let mut late = encoded.clone();
        late[0] = 12;
        assert!(CalleeLog::decode(&late, ENTRY).is_err());
        // A log without a shown-arity answer keeps its version.
        let recording = Recording::new(&Both);
        let _ = recording.callee_arity(0x2000, CallConvention::SysvAmd64);
        assert_eq!(recording.into_log().encode(ENTRY)?[0], 6);
        Ok(())
    }

    #[test]
    fn concurrent_writes_publish_the_same_artifact() -> Result<()> {
        let root = TestStore::new()?;
        let (ir, ssa, result) = semantic_fixture();
        let barrier = Barrier::new(4);
        thread::scope(|scope| -> Result<()> {
            let mut workers = Vec::new();
            for _ in 0..4 {
                let (root, ir, ssa, result, barrier) = (&root.0, &ir, &ssa, &result, &barrier);
                workers.push(scope.spawn(move || -> Result<_> {
                    barrier.wait();
                    let saved = save_decompilation(root, BINARY_ID, GRAPH_ID, ir, ssa, result)?;
                    let page =
                        read_decompilation_page(root, BINARY_ID, ENTRY, &saved.artifact_id, 0, 1)?;
                    assert_eq!(page.lines[0].text, "line 0");
                    Ok(saved.artifact_id)
                }));
            }
            let mut ids = Vec::new();
            for worker in workers {
                ids.push(worker.join().expect("semantic storage worker panicked")?);
            }
            assert!(ids.windows(2).all(|pair| pair[0] == pair[1]));
            Ok(())
        })?;

        let directory = function_dir(&root.0, BINARY_ID, ENTRY)?;
        for entry in fs::read_dir(directory)? {
            let name = entry?.file_name();
            assert!(!name.to_string_lossy().ends_with(".tmp"));
        }
        Ok(())
    }

    // Recorded by saving `semantic_fixture` on commit eb1c2e4, the last tree
    // before the semantic profile table and the optional manifest blobs.
    const GOLDEN_ARTIFACT: &str =
        "28aa2fd2dd0d938278b75798185327c832bccc762cd22df6eb2b31b4f0024961";
    const GOLDEN_PACK_SHA256: &str =
        "1ff35da86a9c4df82a3af4e7b6a5c2037f1ffbc277d808ddd357d0526d01fba1";
    const GOLDEN_PACK_BYTES: usize = 20_366;
    /// Pack offset and length of the IR, SSA, diagnostics and line chunks.
    const GOLDEN_BLOBS: [(u64, u64); 6] = [
        (0, 178),
        (178, 187),
        (365, 84),
        (449, 8979),
        (9428, 9089),
        (18517, 285),
    ];
    const GOLDEN_CACHE_NAME: &str = "semantic-cache-1-0.1.0-35-32-8-10-bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb.ref";
    const GOLDEN_MANIFEST: &str = r#"{"store_version":1,"analyzer_version":"0.1.0","semantic_profile":35,"binary_id":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","address":4198400,"graph_artifact_id":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","schema_version":10,"ir_schema_version":32,"ssa_schema_version":8,"status":"failed","ir_status":"partial","ssa_status":"failed","boundary_confidence":"inferred","coverage":{"blocks":0,"recorded_instructions":0,"rendered_instructions":0,"rendered_exact":0,"rendered_partial":0,"rendered_opaque":0,"structured_diamonds":0,"structured_loops":0,"stack_accesses":0,"output_limited":false},"line_count":260,"unknown_count":1,"omitted_unknowns":0,"ir":{"sha256":"b9b5d28e89fc79e0dc736e89ed73c665e936397c01f417921935dfd6960137dc","bytes":178,"page_hashes":["b9b5d28e89fc79e0dc736e89ed73c665e936397c01f417921935dfd6960137dc"]},"ssa":{"sha256":"3e270f584e18100e4e46a1006ee212640b0d388ced56eadac6ef6a9b183e8643","bytes":187,"page_hashes":["3e270f584e18100e4e46a1006ee212640b0d388ced56eadac6ef6a9b183e8643"]},"diagnostics":{"sha256":"ccb3cb187a84433eb7959a4714ccb043d0516e13f54d74a6a712f24d877a60cc","bytes":84},"chunks":[{"offset":0,"line_count":128,"blob":{"sha256":"41bb6be73a2a6e221297e7e795200c89815be8d33893e0a268ea6351cb15e496","bytes":8979}},{"offset":128,"line_count":128,"blob":{"sha256":"3f95385438cc61c6a4186caef8f3fdcad28298bb52d9c615f6b6ef8cae54a12b","bytes":9089}},{"offset":256,"line_count":4,"blob":{"sha256":"19ad0b222116adfb11f7299d26a01f4b1d9ee8c182374c15439f1f9a4346a2fc","bytes":285}}]}"#;

    fn pack_layout(root: &Path, artifact_id: &str) -> Result<(Vec<u8>, String, Vec<(u64, u64)>)> {
        let directory = function_dir(root, BINARY_ID, ENTRY)?;
        let pack = fs::read(pack_path(&directory, artifact_id))?;
        let (_storage, manifest) = read_manifest(root, BINARY_ID, ENTRY, artifact_id)?;
        let blobs = manifest
            .blobs()
            .map(|blob| (blob.pack_offset, blob.bytes))
            .collect();
        Ok((pack, serde_json::to_string(&*manifest)?, blobs))
    }

    #[test]
    fn legacy_manifest_pack_and_cache_name_match_the_recorded_baseline() -> Result<()> {
        let root = TestStore::new()?;
        let (ir, ssa, result) = semantic_fixture();
        let saved = save_decompilation(&root.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        let (pack, manifest, blobs) = pack_layout(&root.0, &saved.artifact_id)?;
        // Blob bytes and offsets do not depend on the package version.
        assert_eq!(blobs, GOLDEN_BLOBS);
        assert_eq!(pack.len(), GOLDEN_PACK_BYTES);
        // Unit tests name every artifact under the version the golden
        // values were recorded with (`identity_version!` in `src/lib.rs`).
        assert_eq!(ANALYZER_VERSION, crate::RECORDED_UNDER);
        let versioned = |text: &str| text.replace("0.1.0", ANALYZER_VERSION);
        assert_eq!(manifest, versioned(GOLDEN_MANIFEST));
        let directory = function_dir(&root.0, BINARY_ID, ENTRY)?;
        let cache_name = |profile: &SemanticProfile| {
            cache_path(&directory, GRAPH_ID, profile)
                .file_name()
                .and_then(|name| name.to_str())
                .map(str::to_owned)
        };
        assert_eq!(
            cache_name(profile::legacy_for_ir(IR_SCHEMA_VERSION)),
            Some(versioned(GOLDEN_CACHE_NAME))
        );
        if ANALYZER_VERSION == "0.1.0" {
            // The artifact ID is the SHA-256 of the manifest, which embeds
            // the package version the baseline was recorded with.
            assert_eq!(saved.artifact_id, GOLDEN_ARTIFACT);
            assert_eq!(sha256_hex(&pack), GOLDEN_PACK_SHA256);
        }
        // The pipeline's entry point writes the same bytes for a legacy run.
        let output = Output {
            profile: profile::legacy_for_ir(IR_SCHEMA_VERSION),
            ir,
            ssa: SsaDocument::Legacy(ssa),
            hir: None,
            decompilation: result,
            side: None,
            fallback: None,
            stats: None,
            simplify: None,
            emitted: None,
            provenance: None,
            go_recovery: None,
            macho_cleanup: None,
        };
        let other = TestStore::new()?;
        let through_pipeline = save_output(&other.0, BINARY_ID, GRAPH_ID, &output)?;
        assert_eq!(through_pipeline.artifact_id, saved.artifact_id);
        assert_eq!(pack_layout(&other.0, &saved.artifact_id)?.0, pack);
        assert_eq!(
            cached_decompilation(&other.0, BINARY_ID, ENTRY, GRAPH_ID)?
                .context("expected a cache hit")?
                .artifact_id,
            saved.artifact_id
        );
        // Every legacy profile keeps the cache name of its IR schema: the
        // profile is the IR schema plus three, with SSA 8 and pseudocode 10.
        for ir_schema in 7..=32 {
            assert_eq!(
                cache_name(profile::legacy_for_ir(ir_schema)),
                Some(format!(
                    "semantic-cache-1-{ANALYZER_VERSION}-{}-{ir_schema}-8-10-{GRAPH_ID}.ref",
                    ir_schema + 3
                ))
            );
        }
        Ok(())
    }

    /// A two-instruction function run through the native pipeline.
    fn native_output(work_budget: Option<u64>) -> Output {
        use crate::decompile::pipeline;
        use crate::decompile::ssa_build::BuildOptions;
        use crate::ir::{
            BinaryOp, Effect, InstructionIr, IrBlock, LiftStatus, Location, RegisterSlice, Value,
        };

        let register = |root: &str| Location::Register {
            slice: RegisterSlice {
                root: root.into(),
                low_bit: 0,
                bits: 64,
            },
        };
        let instruction = |address: u64, bytes: &str, effects: Vec<Effect>| InstructionIr {
            address,
            size: (bytes.len() / 2) as u32,
            bytes: bytes.into(),
            status: LiftStatus::Exact,
            effects,
            pe_import: None,
        };
        let ir = FunctionIr {
            schema_version: profile::native().ir_schema,
            source_schema_version: 1,
            entry: ENTRY,
            status: AnalysisStatus::Complete,
            boundary_confidence: BoundaryConfidence::Inferred,
            blocks: vec![IrBlock {
                start: ENTRY,
                successors: Vec::new(),
                instructions: vec![
                    // lea rax, [rdi + 1]
                    instruction(
                        ENTRY,
                        "488d4701",
                        vec![Effect::Write {
                            destination: register("rax"),
                            value: Value::Binary {
                                op: BinaryOp::Add,
                                left: Box::new(Value::Read {
                                    location: Box::new(register("rdi")),
                                }),
                                right: Box::new(Value::Constant { value: 1, bits: 64 }),
                                bits: 64,
                            },
                            zero_extend_upper: false,
                        }],
                    ),
                    instruction(ENTRY + 4, "c3", vec![Effect::Return { stack_pop_bytes: 0 }]),
                ],
            }],
            exact_count: 2,
            partial_count: 0,
            opaque_count: 0,
            lift_coverage: Vec::new(),
        };
        let options = BuildOptions {
            work_budget: work_budget.unwrap_or(BuildOptions::default().work_budget),
            ..BuildOptions::default()
        };
        pipeline::native(
            ir,
            None,
            profile::native(),
            &options,
            &crate::decompile::calls::NoCallees,
        )
    }

    fn read_whole_document(
        root: &Path,
        artifact_id: &str,
        document: SemanticDocument,
    ) -> Result<(u64, Vec<u8>)> {
        let mut bytes = Vec::new();
        let mut offset = 0;
        loop {
            let page = read_semantic_document_page(
                root,
                BINARY_ID,
                ENTRY,
                artifact_id,
                document,
                offset,
                MAX_SEMANTIC_PAGE_BYTES,
            )?;
            bytes.extend(STANDARD.decode(&page.data_base64)?);
            match page.next_offset {
                Some(next) => offset = next,
                None => return Ok((page.schema_version, bytes)),
            }
        }
    }

    #[test]
    fn go_recovery_document_is_directly_verified_in_a_derived_pack() -> Result<()> {
        use crate::decompile::pipeline;

        let root = TestStore::new()?;
        let graph = go_recovery::tests::fixture();
        let owner = graph.entry;
        let recovery_profile = profile::profile(profile::GO_PANIC_RECOVERY_PROFILE).unwrap();
        let context = pipeline::Context::for_profile(recovery_profile);
        let mut output = pipeline::run(&graph, &context);
        let expected = serde_json::to_vec(
            output
                .go_recovery
                .as_deref()
                .context("expected a Go recovery document")?,
        )?;
        output.profile = profile::native();
        assert!(save_output(&root.0, BINARY_ID, GRAPH_ID, &output).is_err());
        output.profile = recovery_profile;

        let log = CalleeLog::default();
        let saved = save_output_for_sweep(&root.0, BINARY_ID, GRAPH_ID, &output, Some(&log))?;
        assert!(saved.go_recovery_available);
        let (_, manifest) = read_manifest(&root.0, BINARY_ID, owner, &saved.artifact_id)?;
        assert!(manifest.ir.derived);
        let blob = manifest
            .go_recovery
            .as_ref()
            .context("expected a Go recovery blob")?;
        assert!(!blob.derived);
        assert_eq!(blob.sha256, sha256_hex(&expected));
        assert_eq!(
            manifest.callees.as_ref().unwrap().pack_offset,
            blob.pack_offset + blob.bytes
        );

        // The fixture has no graph on disk, so a derived page would fail here.
        let read = || {
            read_semantic_document_page(
                &root.0,
                BINARY_ID,
                owner,
                &saved.artifact_id,
                SemanticDocument::GoRecovery,
                0,
                MAX_SEMANTIC_PAGE_BYTES,
            )
        };
        let page = read()?;
        assert_eq!(page.schema_version, u64::from(go_recovery::SCHEMA_VERSION));
        assert_eq!(page.document_sha256, blob.sha256);
        assert_eq!(STANDARD.decode(page.data_base64)?, expected);
        assert!(page.next_offset.is_none());
        let directory = function_dir(&root.0, BINARY_ID, owner)?;
        change_pack_byte(
            &pack_path(&directory, &saved.artifact_id),
            blob.pack_offset + 1,
        )?;
        assert!(read().is_err());
        Ok(())
    }

    /// A Go panic recovery or Mach-O cleanup function swept under today's
    /// dispatcher keeps the v1 layout (`uses_compact_store_v2`), whose IR,
    /// SSA and HIR documents are derived again on read: every one of them
    /// derives to the bytes the sweep recorded.
    #[test]
    fn go_recovery_and_macho_cleanup_documents_derive_under_the_current_dispatcher() -> Result<()> {
        use crate::decompile::pipeline;

        // The cleanup fixture with `and x2, x0, x1; orr x3, x0, x1;
        // add x0, x2, x3` before its `ret`: an addition the mixed
        // Boolean-arithmetic layer folds, so the layers change its documents.
        let mut folded = crate::decompile::macho_cleanup::tests::fixture();
        let entry = folded.entry;
        let template = folded.blocks[0].instructions[0].clone();
        let mut instructions = Vec::new();
        for (index, bytes) in ["0200018a", "030001aa", "4000038b", "c0035fd6"]
            .iter()
            .enumerate()
        {
            let mut record = template.clone();
            record.address = entry + 4 * index as u64;
            record.bytes = crate::analysis::RecordBytes::from_hex(*bytes).unwrap();
            record.flow = if index == 3 { "return" } else { "next" }.into();
            record.successors = if index == 3 {
                smallvec::SmallVec::new()
            } else {
                smallvec::smallvec![record.address + 4]
            };
            instructions.push(record);
        }
        folded.instruction_count += instructions.len() - folded.blocks[0].instructions.len();
        folded.blocks[0].instructions = instructions;
        for graph in [
            go_recovery::tests::fixture(),
            crate::decompile::macho_cleanup::tests::fixture(),
            folded,
        ] {
            let root = TestStore::new()?;
            let owner = graph.entry;
            let graph_id = crate::store::save_function(&root.0, BINARY_ID, &graph)?.artifact_id;
            let output = pipeline::run(&graph, &pipeline::Context::current());
            assert!(output.go_recovery.is_some() || output.macho_cleanup.is_some());
            let saved = save_output_for_sweep(
                &root.0,
                BINARY_ID,
                &graph_id,
                &output,
                Some(&CalleeLog::default()),
            )?;
            let (_, manifest) = read_manifest(&root.0, BINARY_ID, owner, &saved.artifact_id)?;
            assert!(manifest.ir.derived);
            let documents = [
                SemanticDocument::Ir,
                SemanticDocument::Ssa,
                SemanticDocument::Hir,
            ];
            for document in documents.into_iter().filter(|document| {
                !matches!(document, SemanticDocument::Hir) || manifest.hir.is_some()
            }) {
                let mut offset = 0;
                loop {
                    let page = read_semantic_document_page(
                        &root.0,
                        BINARY_ID,
                        owner,
                        &saved.artifact_id,
                        document,
                        offset,
                        MAX_SEMANTIC_PAGE_BYTES,
                    )
                    .with_context(|| format!("{document:?} of {owner:#x}"))?;
                    match page.next_offset {
                        Some(next) => offset = next,
                        None => break,
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn macho_cleanup_document_has_verified_pages_in_standalone_and_batch_packs() -> Result<()> {
        verify_macho_cleanup_layouts(profile::MACHO_CLEANUP_PROFILE)?;
        verify_macho_cleanup_layouts(profile::MACHO_CLEANUP_MEMORY_PROFILE)?;
        verify_macho_cleanup_layouts(profile::MACHO_CLEANUP_BRANCH_PROFILE)
    }

    fn verify_macho_cleanup_layouts(profile_id: ProfileId) -> Result<()> {
        use crate::decompile::pipeline;

        let graph = if profile_id == profile::MACHO_CLEANUP_BRANCH_PROFILE {
            macho_cleanup::tests::conditional_fixture()
        } else {
            macho_cleanup::tests::fixture()
        };
        let owner = graph.entry;
        let cleanup_profile = profile::profile(profile_id).unwrap();
        let schema = profile::macho_cleanup_schema(profile_id).unwrap();
        let mut output = pipeline::run(&graph, &pipeline::Context::for_profile(cleanup_profile));
        let expected = serde_json::to_vec(
            output
                .macho_cleanup
                .as_deref()
                .context("expected a Mach-O cleanup document")?,
        )?;
        let expected_digest = sha256_hex(&expected);

        let files = TestStore::new()?;
        output.profile = profile::native();
        assert!(save_output(&files.0, BINARY_ID, GRAPH_ID, &output).is_err());
        output.profile = cleanup_profile;
        let separate = save_output(&files.0, BINARY_ID, GRAPH_ID, &output)?;
        let log = CalleeLog::default();
        let sweep = save_output_for_sweep(&files.0, BINARY_ID, GRAPH_ID, &output, Some(&log))?;

        let containers = TestStore::new()?;
        let (batch, staged) =
            stage_output_batch(&containers.0, BINARY_ID, GRAPH_ID, &output, Some(&log))?;
        let mut writer = batch_pack::BatchWriter::new(&containers.0, BINARY_ID)?;
        writer.append(staged.context("expected a staged Mach-O cleanup pack")?)?;
        writer.commit()?;
        assert_eq!(batch.artifact_id, sweep.artifact_id);

        let read = |root: &Path, pin: &str, offset| {
            read_semantic_document_page(
                root,
                BINARY_ID,
                owner,
                pin,
                SemanticDocument::MachoCleanup,
                offset,
                128,
            )
        };
        // None of these stores contains the source graph or binary snapshot.
        // The detached document must be served independently of ordinary IR.
        for (root, saved) in [
            (&files.0, &separate),
            (&files.0, &sweep),
            (&containers.0, &batch),
        ] {
            assert!(saved.macho_cleanup_available);
            let mut offset = 0;
            let mut bytes = Vec::new();
            loop {
                let page = read(root, &saved.artifact_id, offset)?;
                assert_eq!(page.schema_version, u64::from(schema));
                assert_eq!(page.document_sha256, expected_digest);
                assert_eq!(page.document_bytes, expected.len() as u64);
                assert_eq!(page.offset, offset);
                bytes.extend(STANDARD.decode(&page.data_base64)?);
                let Some(next) = page.next_offset else {
                    break;
                };
                assert_eq!(next, bytes.len() as u64);
                offset = next;
            }
            assert_eq!(bytes, expected);
        }

        let (_, manifest) = read_manifest(&files.0, BINARY_ID, owner, &sweep.artifact_id)?;
        assert!(manifest.ir.derived);
        let blob = manifest
            .macho_cleanup
            .as_ref()
            .context("expected a stored Mach-O cleanup blob")?;
        assert!(!blob.derived);
        assert_eq!(
            manifest.callees.as_ref().unwrap().pack_offset,
            blob.pack_offset + blob.bytes
        );
        let directory = function_dir(&files.0, BINARY_ID, owner)?;
        change_pack_byte(
            &pack_path(&directory, &sweep.artifact_id),
            blob.pack_offset + 1,
        )?;
        assert!(read(&files.0, &sweep.artifact_id, 0).is_err());
        Ok(())
    }

    #[test]
    fn malformed_legacy_hint_does_not_hide_a_verified_go_recovery_artifact() -> Result<()> {
        use crate::decompile::pipeline;

        let root = TestStore::new()?;
        let graph = go_recovery::tests::fixture();
        let owner = graph.entry;
        let graph_id = crate::store::save_function(&root.0, BINARY_ID, &graph)?.artifact_id;
        let lookup = || pipeline::cached_current_for_pin(&root.0, BINARY_ID, owner, &graph_id);
        let directory = function_dir(&root.0, BINARY_ID, owner)?;
        crate::store::private_directory_builder(true).create(&directory)?;
        let legacy = cache_path(&directory, &graph_id, profile::native());
        fs::write(&legacy, b"damaged lookup")?;
        // A damaged hint is a miss and is dropped, not a lasting failure.
        assert!(lookup()?.is_none());
        assert!(!legacy.exists());
        fs::write(&legacy, b"damaged lookup")?;

        let output = pipeline::run(&graph, &pipeline::Context::current());
        assert!(output.profile.has_objc_arc_contracts());
        let current = save_output(&root.0, BINARY_ID, &graph_id, &output)?;
        let saved = lookup()?.context("expected a verified current cache hit")?;
        assert_eq!(saved.artifact_id, current.artifact_id);
        assert!(saved.go_recovery_available);

        let (_, manifest) = read_manifest(&root.0, BINARY_ID, owner, &current.artifact_id)?;
        let go_recovery = manifest
            .go_recovery
            .as_ref()
            .context("missing recovery blob")?;
        change_pack_byte(
            &pack_path(&directory, &current.artifact_id),
            go_recovery.pack_offset,
        )?;
        // A damaged current pack is a miss too: the caller renders again.
        assert!(lookup()?.is_none());
        Ok(())
    }

    #[test]
    fn dit_profile_supersedes_an_opaque_cache_and_reopens_both_pins() -> Result<()> {
        use crate::decompile::pipeline;

        let root = TestStore::new()?;
        let mut graph = go_recovery::tests::fixture();
        let entry = graph.entry;
        graph.exception_cleanup = None;
        graph.status = AnalysisStatus::Complete;
        graph.instruction_count = 2;
        let mut return_instruction = graph.blocks[0].instructions.pop().unwrap();
        return_instruction.address = entry + 4;
        graph.blocks[0].instructions = vec![
            crate::analysis::InstructionRecord {
                address: entry,
                size: 4,
                bytes: crate::analysis::RecordBytes::from_hex("a0423bd5").unwrap(),
                text: "mrs x0, dit".to_owned(),
                flow: "next".into(),
                successors: smallvec::smallvec![entry + 4],
                thumb_it: None,
                jump_table: None,
                go_call: None,
                pe_import: None,
                xbe_kernel_import: None,
            },
            return_instruction,
        ];
        let graph_id = crate::store::save_function(&root.0, BINARY_ID, &graph)?.artifact_id;
        let old = pipeline::run(&graph, &pipeline::Context::for_profile(profile::native()));
        assert_eq!(old.ir.opaque_count, 1);
        let previous = save_output(&root.0, BINARY_ID, &graph_id, &old)?;
        let lookup = || pipeline::cached_current_for_pin(&root.0, BINARY_ID, entry, &graph_id);
        assert!(lookup()?.is_none());

        let new = pipeline::run(&graph, &pipeline::Context::current());
        assert_eq!(
            profile::base_profile_id(new.profile.id),
            profile::SYSTEM_FLOAT_VALUES_PROFILE
        );
        assert!(new.profile.has_call_site_evidence());
        assert_eq!(new.ir.opaque_count, 0);
        assert!(new.decompilation.text().contains("dit"));
        let log = CalleeLog::default();
        let saved = save_output_for_sweep(&root.0, BINARY_ID, &graph_id, &new, Some(&log))?;
        assert_ne!(previous.artifact_id, saved.artifact_id);
        assert_eq!(lookup()?.unwrap().artifact_id, saved.artifact_id);
        for (artifact, expected) in [(&previous, &old.ir), (&saved, &new.ir)] {
            let page = read_semantic_document_page(
                &root.0,
                BINARY_ID,
                entry,
                &artifact.artifact_id,
                SemanticDocument::Ir,
                0,
                MAX_SEMANTIC_PAGE_BYTES,
            )?;
            assert_eq!(page.schema_version, u64::from(expected.schema_version));
            assert!(page.next_offset.is_none());
            assert_eq!(
                STANDARD.decode(page.data_base64)?,
                serde_json::to_vec(expected)?
            );
        }
        Ok(())
    }

    #[test]
    fn native_profile_artifacts_round_trip_under_their_own_cache_name() -> Result<()> {
        use crate::decompile::provenance::Provenance;

        let root = TestStore::new()?;
        let output = native_output(None);
        assert!(output.fallback.is_none());
        assert_eq!(output.decompilation.status, DecompilationStatus::Complete);
        let saved = save_output(&root.0, BINARY_ID, GRAPH_ID, &output)?;
        assert_eq!(
            (
                saved.schema_version,
                saved.ir_schema_version,
                saved.ssa_schema_version
            ),
            (11, 36, 9)
        );
        // Indexed under profile 39, beside and apart from profile 35.
        let native = profile::native();
        let hit = cached_decompilation_for_profile(&root.0, BINARY_ID, ENTRY, GRAPH_ID, native)?
            .context("expected a native cache hit")?;
        assert_eq!(hit.artifact_id, saved.artifact_id);
        assert!(cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?.is_none());
        let directory = function_dir(&root.0, BINARY_ID, ENTRY)?;
        assert_eq!(
            cache_path(&directory, GRAPH_ID, native)
                .file_name()
                .and_then(|name| name.to_str()),
            Some(
                format!(
                    "semantic-cache-1-{ANALYZER_VERSION}-39-36-9-11-{GRAPH_ID}-{}.ref",
                    &crate::decompile::callees::source_digest()["sha256:".len()..][..16]
                )
                .as_str()
            )
        );
        // The manifest names the callee name rules it was rendered under,
        // and a manifest under other rules does not match the profile.
        let (_, manifest) = read_manifest(&root.0, BINARY_ID, ENTRY, &saved.artifact_id)?;
        assert_eq!(
            manifest
                .dependencies
                .as_ref()
                .and_then(|dependencies| dependencies.get("callee_sources"))
                .map(String::as_str),
            Some(crate::decompile::callees::source_digest())
        );
        assert!(manifest.matches_profile(native));
        let mut other = serde_json::from_value::<Manifest>(serde_json::to_value(&*manifest)?)?;
        other.dependencies = Some(std::collections::BTreeMap::from([(
            "callee_sources".to_owned(),
            "sha256:0".to_owned(),
        )]));
        assert!(!other.matches_profile(native));
        other.dependencies = None;
        assert!(!other.matches_profile(native));
        let (ir, ssa, result) = semantic_fixture();
        let legacy = save_decompilation(&root.0, BINARY_ID, GRAPH_ID, &ir, &ssa, &result)?;
        let cached = |profile: &SemanticProfile| -> Result<Option<String>> {
            Ok(
                cached_decompilation_for_profile(&root.0, BINARY_ID, ENTRY, GRAPH_ID, profile)?
                    .map(|saved| saved.artifact_id),
            )
        };
        assert_eq!(
            cached(profile::legacy_for_ir(IR_SCHEMA_VERSION))?,
            Some(legacy.artifact_id)
        );
        assert_eq!(cached(native)?, Some(saved.artifact_id.clone()));

        // Lines come back with their text, source bytes and tokens.
        let page = read_decompilation_page(&root.0, BINARY_ID, ENTRY, &saved.artifact_id, 0, 64)?;
        assert_eq!(page.lines.len(), output.decompilation.lines.len());
        for (read, written) in page.lines.iter().zip(&output.decompilation.lines) {
            assert_eq!(read.text, written.text);
            assert_eq!(read.tokens, written.tokens);
        }
        // `lea rax, [rdi + 1]; ret` is one statement. Its source is the
        // lower of the two instructions it cites.
        let add = page
            .lines
            .iter()
            .find(|line| line.text == "    return rdi + 1;")
            .context("expected the addition")?;
        let source = add.source.as_ref().context("expected a source span")?;
        assert_eq!((source.address, source.bytes.as_str()), (ENTRY, "488d4701"));

        // The `ssa` slot holds the provenance document, schema 9: the
        // instruction table and the origin sets the tokens cite. It is
        // enough to resolve every token of the stored lines.
        let (schema, bytes) =
            read_whole_document(&root.0, &saved.artifact_id, SemanticDocument::Ssa)?;
        assert_eq!(schema, 9);
        let document: Provenance = serde_json::from_slice(&bytes)?;
        assert_eq!((document.schema_version, document.entry), (9, ENTRY));
        assert_eq!(
            Some(&document),
            output.provenance.as_deref(),
            "the stored document is the one the pipeline produced"
        );
        // Two instructions, both lowered (fate code 0).
        assert_eq!(document.instructions, [(ENTRY, 4, 0), (ENTRY + 4, 1, 0)]);
        assert_eq!(document.uncited(&page.lines), None);
        let cited = |text: &str| -> Result<Vec<u64>> {
            let token = add
                .tokens
                .iter()
                .find(|token| {
                    let start = token.start as usize;
                    add.text.get(start..start + usize::from(token.len)) == Some(text)
                })
                .with_context(|| format!("expected a token {text:?}"))?;
            Ok(document
                .members(token.origin)
                .iter()
                .map(|&instruction| document.instructions[instruction as usize].0)
                .collect())
        };
        // The sum and its constant come from the LEA, the return from the
        // RET; the register is the function's entry state and cites none.
        assert_eq!(cited("+")?, [ENTRY]);
        assert_eq!(cited("1")?, [ENTRY]);
        assert_eq!(cited("return")?, [ENTRY + 4]);
        assert!(cited("rdi")?.is_empty());
        // The SSA values are not stored: far fewer bytes than the function.
        let function = output.ssa.hir().context("expected pruned SSA")?;
        assert!(bytes.len() < serde_json::to_vec(function)?.len());
        // No pass has produced a separate HIR document yet.
        assert!(
            read_semantic_document_page(
                &root.0,
                BINARY_ID,
                ENTRY,
                &saved.artifact_id,
                SemanticDocument::Hir,
                0,
                16
            )
            .is_err()
        );
        assert!(matches!("hir".parse(), Ok(SemanticDocument::Hir)));
        assert!(matches!(
            "go_recovery".parse(),
            Ok(SemanticDocument::GoRecovery)
        ));
        assert!(matches!(
            "macho_cleanup".parse(),
            Ok(SemanticDocument::MachoCleanup)
        ));
        assert!("types".parse::<SemanticDocument>().is_err());
        Ok(())
    }

    #[test]
    fn optional_blobs_follow_the_line_chunks_in_the_pack() -> Result<()> {
        let root = TestStore::new()?;
        let without = native_output(None);
        let mut with = native_output(None);
        with.hir = with.ssa.hir().cloned();
        let plain = save_output(&root.0, BINARY_ID, GRAPH_ID, &without)?;
        let extended = save_output(&root.0, BINARY_ID, GRAPH_ID, &with)?;
        assert_ne!(plain.artifact_id, extended.artifact_id);
        let (_, plain_manifest, plain_blobs) = pack_layout(&root.0, &plain.artifact_id)?;
        let (_, extended_manifest, extended_blobs) = pack_layout(&root.0, &extended.artifact_id)?;
        // IR, SSA, diagnostics and line chunks keep their offsets; the HIR
        // blob starts where they end.
        assert_eq!(extended_blobs.len(), plain_blobs.len() + 1);
        assert_eq!(extended_blobs[..plain_blobs.len()], plain_blobs[..]);
        let (last_offset, last_bytes) = plain_blobs[plain_blobs.len() - 1];
        let expected = serde_json::to_vec(with.hir.as_ref().context("expected HIR")?)?;
        assert_eq!(
            extended_blobs[plain_blobs.len()],
            (last_offset + last_bytes, expected.len() as u64)
        );
        assert!(!plain_manifest.contains("\"hir\""));
        assert!(extended_manifest.contains("\"hir\":{\"sha256\""));
        for absent in ["origins", "types", "names", "summary"] {
            assert!(!extended_manifest.contains(&format!("\"{absent}\"")));
        }
        // The one dependency of a native profile: the callee name rules.
        for manifest in [&plain_manifest, &extended_manifest] {
            assert!(manifest.contains(&format!(
                "\"dependencies\":{{\"callee_sources\":\"{}\"}}",
                crate::decompile::callees::source_digest()
            )));
        }
        // The second status axis is in every manifest of the profile: the
        // fixture has no call and hides no register save.
        for manifest in [&plain_manifest, &extended_manifest] {
            assert!(manifest.contains(
                "\"confidence\":{\"abi_assumed_calls\":0,\"prototype_calls\":0,\
                 \"summary_calls\":0,\"heuristic_arity_calls\":0,\"alias_assumptions\":0,\
                 \"live_unknown_values\":0,\"unstructured_edges\":0,\"min\":\"high\"}"
            ));
        }
        let (schema, bytes) =
            read_whole_document(&root.0, &extended.artifact_id, SemanticDocument::Hir)?;
        assert_eq!(schema, 39);
        assert_eq!(bytes, expected);
        // The optional blob is verified like the others.
        let directory = function_dir(&root.0, BINARY_ID, ENTRY)?;
        let hint = cached_decompilation_for_profile(
            &root.0,
            BINARY_ID,
            ENTRY,
            GRAPH_ID,
            profile::native(),
        )?
        .context("expected a native cache hit")?;
        assert_eq!(hint.artifact_id, extended.artifact_id);
        change_pack_byte(
            &pack_path(&directory, &extended.artifact_id),
            last_offset + last_bytes + 1,
        )?;
        assert!(
            cached_decompilation_for_profile(
                &root.0,
                BINARY_ID,
                ENTRY,
                GRAPH_ID,
                profile::native()
            )?
            .is_none()
        );
        assert!(
            read_whole_document(&root.0, &extended.artifact_id, SemanticDocument::Hir).is_err()
        );
        Ok(())
    }

    #[test]
    fn manifests_and_cache_names_keep_u32_ids_and_take_wider_ones() -> Result<()> {
        use crate::decompile::pipeline;

        // A manifest written when the id was a `u32`, with the top bit of
        // that id set (`current()`'s then), reads back and writes the same
        // bytes.
        let current = profile::before_callee_types();
        let narrow = u32::try_from(current.id)?;
        assert!(narrow > i32::MAX as u32);
        let old = GOLDEN_MANIFEST.replace(
            "\"semantic_profile\":35,",
            &format!("\"semantic_profile\":{narrow},"),
        );
        let manifest: Manifest = serde_json::from_str(&old)?;
        assert_eq!(manifest.semantic_profile, current.id);
        assert_eq!(serde_json::to_string(&manifest)?, old);
        let manifest: Manifest = serde_json::from_str(GOLDEN_MANIFEST)?;
        assert_eq!(manifest.semantic_profile, 35);
        assert_eq!(serde_json::to_string(&manifest)?, GOLDEN_MANIFEST);

        // The cache name writes the id's digits, as before.
        let root = TestStore::new()?;
        let directory = function_dir(&root.0, BINARY_ID, ENTRY)?;
        let name = |profile: &SemanticProfile| {
            cache_path(&directory, GRAPH_ID, profile)
                .file_name()
                .and_then(|name| name.to_str())
                .map(str::to_owned)
                .unwrap()
        };
        assert!(name(current).contains(&format!("-{narrow}-{}-", current.ir_schema)));

        // A profile id above 32 bits (the callee-types layer, today's) is
        // saved, read back, and found again by its cache name.
        let graph = go_recovery::tests::fixture();
        let owner = graph.entry;
        let graph_id = crate::store::save_function(&root.0, BINARY_ID, &graph)?.artifact_id;
        let output = pipeline::run(&graph, &pipeline::Context::for_profile(current));
        let probe = profile::with_callee_types(output.profile);
        assert!(probe.id > u64::from(u32::MAX));
        assert_eq!(
            profile::with_loads_read_once(profile::with_mba_carry_add(
                profile::with_unoptimized_switches(profile::with_source_returns(
                    profile::with_source_structure(profile::with_valid_c(
                        profile::with_pair_results(profile::with_static_jump_targets(profile::with_indirect_tail_targets(
                profile::with_strict_callee_proofs(profile::with_callee_saved_table_bases(
                    profile::with_callee_preserved_regs(profile::with_unread_unknown_bits(
                        profile::with_strict_shown_arity(profile::with_shown_arity(
                            profile::with_recorded_answers(profile::with_aapcs64_float_results(
                                profile::with_mba_add(profile::with_use_types(
                                    profile::with_extended_abi_arity(profile::with_var_storage(
                                        profile::with_merged_exits(profile::with_sliced_strings(
                                            profile::with_callee_arity(profile::with_field_types(
                                                profile::with_return_types(profile::with_names(
                                                    profile::with_cast_types(
                                                        profile::with_array_types(probe)
                                                    )
                                                ))
                                            ))
                                        ))
                                    ))
                                ))
                            ))
                        )))))))))
                    ))
                ))
            )),
            pipeline::run(&graph, &pipeline::Context::for_profile(profile::before_strict_tables())).profile
        );
        let mut wide = pipeline::run(&graph, &pipeline::Context::for_profile(probe));
        // Store the HIR document too: its page reports the profile id.
        if wide.hir.is_none() {
            wide.hir = wide.ssa.hir().cloned();
        }
        assert!(wide.hir.is_some());
        assert_eq!(wide.profile, probe);
        // With no stored image there is no callee text to read: the same
        // text as its base profile.
        assert_eq!(wide.decompilation.text(), output.decompilation.text());
        let saved = save_output(&root.0, BINARY_ID, &graph_id, &wide)?;
        assert_eq!(
            stored_semantic_profile(&root.0, BINARY_ID, owner, &saved.artifact_id)?,
            probe.id
        );
        let (_storage, manifest) = read_manifest(&root.0, BINARY_ID, owner, &saved.artifact_id)?;
        assert!(
            serde_json::to_string(&*manifest)?
                .contains(&format!("\"semantic_profile\":{},", probe.id))
        );
        let cached = cached_decompilation_for_profile(&root.0, BINARY_ID, owner, &graph_id, probe)?
            .context("expected a cache hit under the wide profile")?;
        assert_eq!(cached.artifact_id, saved.artifact_id);
        let base = save_output(&root.0, BINARY_ID, &graph_id, &output)?;
        assert_ne!(base.artifact_id, saved.artifact_id);
        assert_eq!(
            stored_semantic_profile(&root.0, BINARY_ID, owner, &base.artifact_id)?,
            output.profile.id
        );
        let page = read_semantic_document_page(
            &root.0,
            BINARY_ID,
            owner,
            &saved.artifact_id,
            SemanticDocument::Hir,
            0,
            MAX_SEMANTIC_PAGE_BYTES,
        )?;
        assert_eq!(page.schema_version, probe.id);
        Ok(())
    }

    #[test]
    fn resource_fallback_is_cached_under_the_native_profile() -> Result<()> {
        let root = TestStore::new()?;
        let output = native_output(Some(1));
        assert!(output.fallback.is_some());
        assert!(output.ssa.legacy().is_some());
        let saved = save_output(&root.0, BINARY_ID, GRAPH_ID, &output)?;
        // The legacy SSA and renderer, under the current native profile.
        assert_eq!((saved.schema_version, saved.ssa_schema_version), (10, 8));
        let (_storage, manifest) = read_manifest(&root.0, BINARY_ID, ENTRY, &saved.artifact_id)?;
        assert_eq!(manifest.semantic_profile, profile::MIPS_O32_PROFILE);
        let cached = cached_decompilation_for_profile(
            &root.0,
            BINARY_ID,
            ENTRY,
            GRAPH_ID,
            profile::native(),
        )?
        .context("expected a native cache hit")?;
        assert_eq!(cached.artifact_id, saved.artifact_id);
        assert!(cached_decompilation(&root.0, BINARY_ID, ENTRY, GRAPH_ID)?.is_none());
        let unknowns =
            read_decompilation_diagnostics(&root.0, BINARY_ID, ENTRY, &saved.artifact_id)?;
        assert!(
            unknowns
                .iter()
                .any(|unknown| unknown.reason.starts_with("resource limit in "))
        );
        Ok(())
    }

    /// Artifact IDs of semantic profile 36 for the fixture functions, as
    /// a PE x86-64 image. A shipped profile's output is frozen: a change
    /// that moves any of these belongs under a new profile.
    const PROFILE_36_PINS: &[(&str, &str)] = &[
        (
            "straight_line_read_uses_last_definition",
            "d07f44a21ee7b9b29d47742194c3be0de011d94b2462eea9125709a8b35b14e1",
        ),
        (
            "arm32_return_restores_r0_in_the_same_instruction",
            "a35e753f7785ff926660ecf448551c6daf0484ecf3e86065e85d4cb364fdb525",
        ),
        (
            "xmm_writes_read_the_prior_root_only_when_preserving_lanes",
            "d2515aa6d70a8692c9f4df897f63db255c6bae5a02d43d383adae86dd0540e7c",
        ),
        (
            "instruction_effects_read_pre_instruction_state",
            "33a2d448fb7f6c48cfa4dea18c6fd9b82473137d393c613a1ea47d33891a1500",
        ),
        (
            "x86_bit_and_multiply_effects",
            "a4d3f95932e663ff2389961e33398010a03506e5bf1f522a4628d2e705994a6e",
        ),
        (
            "diamond_uses_predecessor_specific_phi_inputs",
            "695d80b6b47d79c3998a2238239e1ae161a026da7bec4747904e262a421220cc",
        ),
        (
            "opaque_barrier_clobbers_registers_and_memory",
            "5b04d909b703a4fcbbd0e1fd391a420e6cbedf5608d36a93b48e5fcf3370ea32",
        ),
        (
            "x86_call_clobbers_microsoft_x64_rdi",
            "670edaf298bbcec22188046c3665a5c1ffba3c9ac324d56fd2be08391d4f1710",
        ),
        (
            "x86_call_clobbers_sysv_amd64_rdi",
            "16ab5d431211a33d4830d3158e2e362c440f02afd63db7520d70e647f8e18f09",
        ),
        (
            "x86_call_clobbers_microsoft_x64_xmm6",
            "bbd318ead21dc3f7e5503a920ca65f59f024f0ea99fcd8e028912555b2e8454f",
        ),
        (
            "x86_call_clobbers_sysv_amd64_xmm6",
            "754adf66ea57dc42e8420fde234b2bf355a9da9c8260af156bcfc1f707c139cf",
        ),
        (
            "x86_call_clobbers_microsoft_x64_xmm5",
            "0ddcd75359bcdcb5a71c6846f3b99d4fd0ecc9b365d0878ab98e2c5c7cf660e0",
        ),
        (
            "aapcs64_call_and_vector_v7",
            "ecc45e39baf2265496797f5e47bec4447ba810433f909e34fbc975bd158cdb67",
        ),
        (
            "aapcs64_call_and_vector_v8",
            "d0298d0f27ea7c9dc1b6d39c2118c0fd0a5b03406396d30f6a49933654a5ef37",
        ),
        (
            "aapcs64_call_and_vector_v15",
            "44cc636e5e3d46ede4ee24b9218d443ab168bb85078f3e59bdc1264f2dff14a3",
        ),
        (
            "aapcs64_call_and_vector_v16",
            "cc387a5c3316f87851827842a7d110cdf8765e6fb09f1fd26a85cbcdd85baffe",
        ),
        (
            "go_call_0_go_internal_amd64",
            "70b9d522737da56eec4e0fcf178486c0282fc3040e483692a71943124803bb42",
        ),
        (
            "go_call_1_go_internal_arm64",
            "7a5b5e2174c62bd62d99f962eb21a2bae23cefa13447b19eb92ac5cdc6a6d990",
        ),
        (
            "go_call_2_go_unresolved",
            "cd32bf328063a87c32d038508af4ff7516c74014e6e60ca8d41bcfe6e2f08afc",
        ),
        (
            "go_call_3_go_unresolved",
            "0b90e8ff2d91799cb53f3152d7962094bc87ba73ce0af184c30eb0fd9963ff01",
        ),
        (
            "entry_loop_phi_includes_external_state_and_backedge",
            "5e2c2f846623cc1cc9fca8e6d5be4dfafc893470427ef2562a0b69e79d7373f1",
        ),
        (
            "bounded_opaque_clobbers_only_its_listed_state",
            "7ac87f2f6600b58fcab747b8a4e33efb4bbc83af011c2fa8b91162941c76e894",
        ),
        (
            "bounded_opaque_with_an_unbounded_effect",
            "61b2fcd53ee2eb7655283cd087d0e90215c3c241a63c29eed812449de0e28a71",
        ),
        (
            "bounded_instruction_keeps_its_modeled_writes",
            "83533fa7a2843a68989be64178372b078e3f29a1a18c693941b4917d80789673",
        ),
        (
            "x86_core_effects_bind_reads_and_ordered_outputs",
            "28d18dbc4ee299a5d21ee4c7ed12d044c3f67b4617e610ce4451ce82a549ea8b",
        ),
        (
            "counted_loop_with_store",
            "040615363105d4a205c58e811b043b85c8d8e86cea82eb6b25ef4f4b0a769777",
        ),
        (
            "diamond_with_dead_variable_and_call",
            "fedf6e8d6088127b0d2eb4c8c0c0f843dffe92d8a76211ed133e65a570448a8c",
        ),
        (
            "nested_loops_and_leaving_edge",
            "61b97e03e6cc81ea399ec66da27106eaa031c1e41755d54bfc028d1397d9b0f1",
        ),
        (
            "emit_diamond",
            "09fef1250aa091643b16d7178fc3b2032e3915c633f13d52c8279771621299a3",
        ),
        (
            "emit_while",
            "50d2f14bf91c3ef827c15ba9060efe9e0db8f35e4e299d71cda1413b06860f0d",
        ),
        (
            "emit_do_while",
            "c8d446b772c0e58f78113a93baddd3b5d3af8b8e377992d094a8dd6a264b7bed",
        ),
    ];

    #[test]
    fn profile_36_pins_the_artifact_of_every_fixture() -> Result<()> {
        use crate::decompile::emit::tests::{
            diamond, latch_tested_loop, run_profile, side, while_loop,
        };
        use crate::decompile::ssa_build::tests::{
            compare, constant, legacy_fixtures, read, shaped_fixtures,
        };

        let mut fixtures = legacy_fixtures();
        fixtures.extend(shaped_fixtures());
        fixtures.push(("emit_diamond".to_owned(), diamond()));
        fixtures.push(("emit_while".to_owned(), while_loop()));
        fixtures.push((
            "emit_do_while".to_owned(),
            latch_tested_loop(compare(read("rax"), constant(100)), "b"),
        ));
        let root = TestStore::new()?;
        let profile = profile::profile(profile::NATIVE_HIR_PROFILE).expect("frozen native profile");
        let compile =
            |ir: &crate::ir::FunctionIr| run_profile(ir, Some(side("pe", "x86_64")), profile);
        let mut actual = Vec::new();
        for (index, (name, ir)) in fixtures.iter().enumerate() {
            // Keep the fixtures on the historical profile and its IR schema.
            let mut ir = ir.clone();
            ir.schema_version = crate::ir::NATIVE_COVERAGE_IR_SCHEMA_VERSION;
            let ir = &ir;
            let output = compile(ir);
            assert_eq!(output.profile.id, profile::NATIVE_HIR_PROFILE);
            assert!(output.fallback.is_none(), "{name}: {:?}", output.fallback);
            // One graph identifier per fixture keeps their cache entries
            // apart; every fixture starts at address zero.
            let graph_id = format!("{:064x}", index + 1);
            let saved = save_output(&root.0, BINARY_ID, &graph_id, &output)?;
            // The same input gives the same artifact, and the cache finds it.
            let again = save_output(&root.0, BINARY_ID, &graph_id, &compile(ir))?;
            assert_eq!(saved.artifact_id, again.artifact_id, "{name}");
            let hit =
                cached_decompilation_for_profile(&root.0, BINARY_ID, ir.entry, &graph_id, profile)?
                    .with_context(|| format!("{name}: expected a cache hit"))?;
            assert_eq!(hit.artifact_id, saved.artifact_id, "{name}");
            actual.push((name.clone(), saved.artifact_id));
        }
        assert_eq!(actual.len(), 31);
        // `ZWORD_ARTIFACT_DUMP=<file>` writes every artifact's contents for
        // `scripts/prototypes/compare_artifacts.py`.
        if let Some(dump) = std::env::var_os("ZWORD_ARTIFACT_DUMP") {
            let mut artifacts = serde_json::Map::new();
            for (index, (name, id)) in actual.iter().enumerate() {
                let address = fixtures[index].1.entry;
                artifacts.insert(
                    name.clone(),
                    artifact_contents(&root.0, BINARY_ID, address, id)?,
                );
            }
            let report = serde_json::json!({
                "proto_db_digest": crate::decompile::protos::PROTO_DB_DIGEST,
                "callee_sources": crate::decompile::callees::source_digest_for_profile(profile.id),
                "artifacts": artifacts,
            });
            fs::write(dump, serde_json::to_vec_pretty(&report)?)?;
        }
        if ANALYZER_VERSION == "0.1.0" {
            // The artifact ID is the SHA-256 of the manifest, which embeds
            // the package version the pins were recorded with.
            let listing = actual
                .iter()
                .map(|(name, id)| format!("        (\"{name}\", \"{id}\"),"))
                .collect::<Vec<_>>()
                .join("\n");
            assert_eq!(
                actual.len(),
                PROFILE_36_PINS.len(),
                "the artifacts are:\n{listing}"
            );
            for ((name, id), (pinned_name, pinned_id)) in actual.iter().zip(PROFILE_36_PINS) {
                assert_eq!(
                    (name.as_str(), id.as_str()),
                    (*pinned_name, *pinned_id),
                    "profile 36 output moved; the artifacts are now:\n{listing}"
                );
            }
        }
        Ok(())
    }

    /// Bytes one manifest stores as a JSON chunk are not lines of the
    /// compact encoding: a manifest that declares encoding 1 for the same
    /// digest is decoded as encoding 1, and a JSON array fails there (its
    /// first byte, `[`, is not version 1), even right after a JSON read of
    /// the same bytes filled the shared cache.
    #[test]
    fn a_cached_json_chunk_is_not_served_under_the_compact_encoding() -> Result<()> {
        let lines: Vec<SourceLine> = serde_json::from_str(
            r#"[{"text":"cache key test 7f3a","source":null},{"text":"}","source":null}]"#,
        )?;
        let bytes = serde_json::to_vec(&lines)?;
        let blob = SemanticBlob {
            sha256: sha256_hex(&bytes),
            bytes: bytes.len() as u64,
            page_hashes: Vec::new(),
            derived: false,
            pack_offset: 0,
        };
        let json = decode_line_chunk(&blob, None, bytes.clone())?;
        assert_eq!(json.len(), 2);
        assert_eq!(json[0].source.text, "cache key test 7f3a");
        assert!(decode_line_chunk(&blob, Some(line_codec::LINE_ENCODING), bytes.clone()).is_err());
        // The JSON entry is still served to its own encoding.
        assert_eq!(decode_line_chunk(&blob, None, bytes)?.len(), 2);
        Ok(())
    }

    #[test]
    fn saved_call_evidence_survives_compaction_and_token_projection() -> Result<()> {
        let root = TestStore::new()?;
        let old = native_output(None);
        let historical = save_output(&root.0, BINARY_ID, GRAPH_ID, &old)?;
        let historical_sweep = save_output_for_sweep(&root.0, BINARY_ID, GRAPH_ID, &old, None)?;
        let original_lines = serde_json::to_value(&old.decompilation.lines)?;
        let mut current = old.clone();
        current.profile = profile::with_call_site_evidence(old.profile);
        current.decompilation.schema_version = current.profile.decompilation_schema;
        let line = current
            .decompilation
            .lines
            .iter_mut()
            .find(|line| line.source.is_some())
            .unwrap();
        let site = decompile::CallSiteEvidence {
            source: SourceSpan {
                address: ENTRY + 6,
                size: 2,
                bytes: "ffd0".to_owned(),
            },
            indirect: true,
            tail: false,
        };
        line.call_sites.push(site.clone());

        let standalone = save_output(&root.0, BINARY_ID, GRAPH_ID, &current)?;
        let compact = save_output_for_sweep(&root.0, BINARY_ID, GRAPH_ID, &current, None)?;
        assert_ne!(historical.artifact_id, standalone.artifact_id);
        assert_ne!(historical_sweep.artifact_id, compact.artifact_id);

        for saved in [historical, historical_sweep] {
            let page =
                read_decompilation_page(&root.0, BINARY_ID, ENTRY, &saved.artifact_id, 0, 64)?;
            assert_eq!(serde_json::to_value(page.lines)?, original_lines);
        }
        for saved in [standalone, compact] {
            let page = read_decompilation_page_with_tokens(
                &root.0,
                BINARY_ID,
                ENTRY,
                &saved.artifact_id,
                0,
                64,
                false,
            )?;
            let line = page
                .lines
                .iter()
                .find(|line| !line.call_sites.is_empty())
                .unwrap();
            assert_eq!(line.call_sites, [site.clone()]);
            assert_ne!(line.source.as_ref(), Some(&site.source));
            assert!(line.tokens.is_empty());
            assert_eq!(
                serde_json::to_value(&line.call_sites[0])?,
                serde_json::json!({"address": ENTRY + 6, "size": 2, "bytes": "ffd0",
                                   "indirect": true, "tail": false}),
            );
        }
        Ok(())
    }

    #[test]
    fn sweep_output_stores_lines_and_records_documents_by_digest() -> Result<()> {
        let root = TestStore::new()?;
        let output = native_output(None);
        let full = save_output(&root.0, BINARY_ID, GRAPH_ID, &output)?;
        let swept = save_output_for_sweep(&root.0, BINARY_ID, GRAPH_ID, &output, None)?;
        assert_ne!(full.artifact_id, swept.artifact_id);
        let (full_pack, _, full_blobs) = pack_layout(&root.0, &full.artifact_id)?;
        let (swept_pack, manifest, swept_blobs) = pack_layout(&root.0, &swept.artifact_id)?;
        // The documents are recorded with the size of the bytes the
        // pipeline produced and flagged derived; one digest covers their
        // bytes in slot order. Only diagnostics and line chunks are stored.
        let ir = serde_json::to_vec(&output.ir)?;
        let ssa = serde_json::to_vec(&output.provenance)?;
        for (name, bytes) in [("ir", &ir), ("ssa", &ssa)] {
            let expected = format!("\"{name}\":{{\"bytes\":{},\"derived\":true}}", bytes.len());
            assert!(manifest.contains(&expected), "{manifest}");
        }
        let both = [ir.as_slice(), ssa.as_slice()].concat();
        assert!(
            manifest.ends_with(&format!(
                ",\"documents_sha256\":\"{}\",\"line_encoding\":1}}",
                sha256_hex(&both)
            )),
            "{manifest}"
        );
        assert_eq!(full_blobs.len(), 2 + swept_blobs.len());
        assert!(swept_pack.len() < full_pack.len());
        // The lines read back exactly as the full artifact's.
        let full_page =
            read_decompilation_page(&root.0, BINARY_ID, ENTRY, &full.artifact_id, 0, 64)?;
        let swept_page =
            read_decompilation_page(&root.0, BINARY_ID, ENTRY, &swept.artifact_id, 0, 64)?;
        assert_eq!(
            serde_json::to_value(&swept_page.lines)?,
            serde_json::to_value(&full_page.lines)?
        );
        assert_eq!(
            read_decompilation_diagnostics(&root.0, BINARY_ID, ENTRY, &swept.artifact_id)?.len(),
            full.unknown_count
        );
        // A derived document needs its pinned graph, which this store does
        // not hold: the read fails and says why.
        let error = read_whole_document(&root.0, &swept.artifact_id, SemanticDocument::Ir)
            .expect_err("no graph to derive from");
        assert!(format!("{error:#}").contains("pinned graph"), "{error:#}");
        // A stored line chunk is still verified against its digest.
        let directory = function_dir(&root.0, BINARY_ID, ENTRY)?;
        let (chunk_offset, _) = swept_blobs[1];
        change_pack_byte(&pack_path(&directory, &swept.artifact_id), chunk_offset + 3)?;
        assert!(
            read_decompilation_page(&root.0, BINARY_ID, ENTRY, &swept.artifact_id, 0, 64).is_err()
        );
        // A manifest that marks a stored blob derived is refused.
        let tampered =
            manifest.replacen("\"diagnostics\":{", "\"diagnostics\":{\"derived\":true,", 1);
        let id = sha256_hex(tampered.as_bytes());
        assert!(decode_manifest(tampered.as_bytes(), &id, BINARY_ID, ENTRY).is_err());
        Ok(())
    }

    /// A sweep records what the callee source said starts where
    /// (`CalleeSource::start`), and a document derived from the store
    /// replays it: for a jump to a Go function's start (a tail call under
    /// Go's convention) and to a split-off cold fragment (followed as part
    /// of the function), the derived IR, SSA and HIR documents are the
    /// bytes the sweep produced. Another start answer derives other
    /// documents, so the recorded answers are what makes them agree.
    #[test]
    fn a_sweep_and_a_replay_from_the_store_agree_on_go_and_fragment_starts() -> Result<()> {
        use crate::decompile::calls::{CalleeSource, Start};
        use crate::decompile::pipeline;

        /// The name table of a binary: one function at the jump's target.
        struct Table(Start);

        impl CalleeSource for Table {
            fn name(&self, address: u64) -> Option<String> {
                (address == ENTRY + 0x10).then(|| "target".to_owned())
            }

            fn start(&self, address: u64) -> Option<Start> {
                (address == ENTRY + 0x10).then_some(self.0)
            }
        }

        // ENTRY: mov ecx, 7; jmp ENTRY+0x10 (e9 rel32 = 0x10 - 0x0a = 6);
        // int3 padding; ENTRY+0x10: lea eax, [rcx+1]; ret.
        let mut bytes = vec![0xb9, 7, 0, 0, 0, 0xe9, 6, 0, 0, 0];
        bytes.resize(0x10, 0xcc);
        bytes.extend([0x8d, 0x41, 0x01, 0xc3]);
        let graph = crate::analysis::test_x64_graph(&bytes, ENTRY, ENTRY);
        assert_eq!(graph.blocks.len(), 2, "the jump is followed in the graph");
        let mut derived = Vec::new();
        for start in [Start::Go, Start::Fragment] {
            let root = TestStore::new()?;
            let saved_graph = crate::store::save_function(&root.0, BINARY_ID, &graph)?;
            // The sweep's call: the native profile, the binary's table,
            // every answer recorded.
            let context = pipeline::Context::for_profile(profile::native());
            let table = Table(start);
            let recording = Recording::new(&table);
            let output = pipeline::run_owned_with(graph.clone(), &context, &recording);
            let log = recording.into_log();
            let side = output.side.as_ref().context("a native side")?;
            match start {
                Start::Go => {
                    assert_eq!(side.tail_targets, vec![ENTRY + 0x10]);
                    assert_eq!(side.go_tail_targets, vec![ENTRY + 0x10]);
                }
                _ => assert!(side.tail_targets.is_empty()),
            }
            let encoded = log.encode(ENTRY)?;
            assert_eq!(CalleeLog::decode(&encoded, ENTRY)?, log);
            assert_eq!(
                CalleeLog::decode(&encoded, ENTRY)?.start(ENTRY + 0x10),
                Some(start)
            );
            let swept = save_output_for_sweep(
                &root.0,
                BINARY_ID,
                &saved_graph.artifact_id,
                &output,
                Some(&log),
            )?;
            let expected = [
                (SemanticDocument::Ir, serde_json::to_vec(&output.ir)?),
                (
                    SemanticDocument::Ssa,
                    serde_json::to_vec(&output.provenance)?,
                ),
            ];
            let mut documents = Vec::new();
            for (document, bytes) in expected {
                batch_pack::clear_caches();
                let (_, read) = read_whole_document(&root.0, &swept.artifact_id, document)?;
                assert_eq!(read, bytes, "{start:?} {}", document_name(document));
                documents.push(read);
            }
            // Had the table called the start a function under the image's
            // convention (what `CalleeSource::start` says by default for a
            // named start), the function would be another.
            let replayed =
                pipeline::run_owned_with(graph.clone(), &context, &Table(Start::Function));
            assert_ne!(
                serde_json::to_vec(&replayed.provenance)?,
                documents[1],
                "{start:?}"
            );
            derived.push(documents);
        }
        // The two starts give different functions.
        assert_ne!(derived[0], derived[1]);
        Ok(())
    }

    /// A sweep asks the image whether its unwind table declares a start
    /// (`CalleeSource::declared_start`, profile bit 61) through the source
    /// that records its answers, and the log replays it: a stripped
    /// dispatcher's jump to such a start is then a tail call in the sweep
    /// and in a document derived from the store alike. Only a log of a
    /// profile with bit 61 may hold one.
    #[test]
    fn a_declared_start_is_recorded_and_replayed() -> Result<()> {
        use crate::decompile::calls::CalleeSource;

        /// A stripped image: no names, one start its unwind table declares.
        struct Unwind;

        impl CalleeSource for Unwind {
            fn declared_start(&self, address: u64) -> bool {
                address == ENTRY + 0x40
            }
        }

        let recording = Recording::new(&Unwind);
        assert_eq!(recording.start(ENTRY + 0x40), None);
        assert!(recording.declared_start(ENTRY + 0x40));
        assert!(!recording.declared_start(ENTRY + 0x80));
        let log = recording.into_log();
        let decoded = CalleeLog::decode(&log.encode(ENTRY)?, ENTRY)?;
        assert_eq!(decoded, log);
        assert!(decoded.declared_start(ENTRY + 0x40));
        assert!(!decoded.declared_start(ENTRY + 0x80));
        assert_eq!(decoded.start(ENTRY + 0x40), None);
        assert!(decoded.declared_starts_match(true));
        assert!(!decoded.declared_starts_match(false));
        Ok(())
    }

    /// Where a cold pinned page read spends its time. Run with
    /// `ZWORD_READ_BENCH=<store>,<binary>,<hex address>,<artifact> cargo
    /// test --release --lib read_path_timing -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn read_path_timing() -> Result<()> {
        use std::time::Instant;
        let Ok(spec) = std::env::var("ZWORD_READ_BENCH") else {
            return Ok(());
        };
        let parts: Vec<&str> = spec.split(',').collect();
        let (root, binary, id) = (PathBuf::from(parts[0]), parts[1], parts[3]);
        let address = u64::from_str_radix(parts[2].trim_start_matches("0x"), 16)?;
        let clear = || {
            batch_pack::clear_caches();
            PACK_MANIFESTS.clear();
            LINE_CHUNKS.clear();
        };
        let rounds = 400;
        let time = |label: &str, work: &mut dyn FnMut() -> Result<()>| -> Result<()> {
            work()?;
            let start = Instant::now();
            for _ in 0..rounds {
                work()?;
            }
            println!(
                "{label:40} {:8.1} us",
                start.elapsed().as_secs_f64() * 1e6 / f64::from(rounds)
            );
            Ok(())
        };
        time("whole page, cold", &mut || {
            clear();
            read_decompilation_page(&root, binary, address, id, 0, 128).map(|_| ())
        })?;
        time("manifest, cold", &mut || {
            clear();
            read_manifest(&root, binary, address, id).map(|_| ())
        })?;
        time("index lookup, cold", &mut || {
            clear();
            let packs = batch_pack::directory(&root, binary)?;
            batch_pack::find(&packs, address, batch_pack::Kind::Semantic, None).map(|_| ())
        })?;
        time("manifest and chunk bytes, cold", &mut || {
            clear();
            let (mut storage, manifest) = read_manifest(&root, binary, address, id)?;
            for chunk in &manifest.chunks {
                storage.read_blob(&chunk.blob)?;
            }
            Ok(())
        })?;
        let (mut storage, manifest) = read_manifest(&root, binary, address, id)?;
        let bytes = storage.read_blob(&manifest.chunks[0].blob)?;
        time("decode first chunk", &mut || {
            line_codec::decode(&bytes, MAX_DECOMPILATION_PAGE_LINES).map(|_| ())
        })?;
        time("page, warm caches", &mut || {
            read_decompilation_page(&root, binary, address, id, 0, 128).map(|_| ())
        })?;
        Ok(())
    }

    /// Storage breakdown of a swept store, by container column, with the
    /// bytes of every other file kind. Run with `ZWORD_DISK_STATS=<store>
    /// cargo test --release --lib disk_breakdown -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn disk_breakdown() -> Result<()> {
        use std::collections::BTreeMap;
        let Some(root) = std::env::var_os("ZWORD_DISK_STATS") else {
            return Ok(());
        };
        let root = PathBuf::from(root);
        let mut files: BTreeMap<String, (u64, u64)> = BTreeMap::new();
        let mut pending = vec![root.clone()];
        while let Some(directory) = pending.pop() {
            for entry in fs::read_dir(&directory)? {
                let entry = entry?;
                let path = entry.path();
                if entry.file_type()?.is_dir() {
                    pending.push(path);
                    continue;
                }
                let name = entry.file_name().to_string_lossy().into_owned();
                let kind = if name.ends_with(".zwb") {
                    "container".to_owned()
                } else if name.ends_with(".batch") || name.ends_with(".zbatch") {
                    "result batch".to_owned()
                } else if name.starts_with("inventory-") {
                    "sweep inventory".to_owned()
                } else {
                    name.clone()
                };
                let slot = files.entry(kind).or_default();
                slot.0 += 1;
                slot.1 += entry.metadata()?.len();
            }
        }
        println!("files:");
        for (kind, (count, bytes)) in &files {
            println!("  {kind:24} {count:8} {bytes:12}");
        }
        const NAMES: [&str; 11] = [
            "manifest",
            "general",
            "text",
            "structure",
            "origins",
            "values",
            "source",
            "bytes",
            "extra",
            "graph text",
            "graph struct",
        ];
        for prefix in fs::read_dir(root.join("objects"))? {
            for object in fs::read_dir(prefix?.path())? {
                let object = object?.path();
                let packs = batch_pack::directory_in(&object);
                let (columns, counts, index_bytes) = batch_pack::column_sizes(&packs)?;
                println!(
                    "binary {}: {} derived graphs, {} stored graphs, {} semantic packs, index and footers {index_bytes}",
                    object.file_name().unwrap().to_string_lossy(),
                    counts[0],
                    counts[1],
                    counts[2]
                );
                for (name, (raw, stored)) in NAMES.iter().zip(columns) {
                    println!("  column {name:10} raw {raw:12} stored {stored:12}");
                }
                if let Some(dump) = std::env::var_os("ZWORD_DUMP") {
                    for (container, columns) in batch_pack::column_streams(&packs)? {
                        for (name, bytes) in NAMES.iter().zip(columns) {
                            fs::write(
                                PathBuf::from(&dump).join(format!("{container}.{name}")),
                                bytes,
                            )?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn compact_manifest_test_graph() -> crate::analysis::FunctionGraph {
        use crate::analysis::{
            AnalysisStatus, Block, BoundaryConfidence, FunctionGraph, InstructionRecord, Limits,
        };
        FunctionGraph {
            schema_version: 1,
            stage: "disassembly".to_owned(),
            format: "elf".to_owned(),
            architecture: "x86_64".to_owned(),
            arm_mode: None,
            entry: ENTRY,
            limits: Limits {
                max_instructions: 64,
                max_blocks: 16,
            },
            status: AnalysisStatus::Complete,
            boundary_confidence: BoundaryConfidence::Verified,
            instruction_count: 3,
            blocks: vec![Block {
                start: ENTRY,
                instructions: vec![
                    InstructionRecord {
                        address: ENTRY,
                        size: 2,
                        bytes: crate::analysis::RecordBytes::from_hex("89f8").unwrap(),
                        text: "mov eax,edi".to_owned(),
                        flow: "next".into(),
                        successors: smallvec::smallvec![ENTRY + 2],
                        thumb_it: None,
                        jump_table: None,
                        go_call: None,
                        pe_import: None,
                        xbe_kernel_import: None,
                    },
                    InstructionRecord {
                        address: ENTRY + 2,
                        size: 3,
                        bytes: crate::analysis::RecordBytes::from_hex("83c001").unwrap(),
                        text: "add eax,1".to_owned(),
                        flow: "next".into(),
                        successors: smallvec::smallvec![ENTRY + 5],
                        thumb_it: None,
                        jump_table: None,
                        go_call: None,
                        pe_import: None,
                        xbe_kernel_import: None,
                    },
                    InstructionRecord {
                        address: ENTRY + 5,
                        size: 1,
                        bytes: crate::analysis::RecordBytes::from_hex("c3").unwrap(),
                        text: "ret".to_owned(),
                        flow: "return".into(),
                        successors: smallvec::SmallVec::new(),
                        thumb_it: None,
                        jump_table: None,
                        go_call: None,
                        pe_import: None,
                        xbe_kernel_import: None,
                    },
                ],
                successors: smallvec::SmallVec::new(),
            }],
            call_targets: Vec::new(),
            warnings: Vec::new(),
            exception_cleanup: None,
        }
    }

    #[test]
    fn compact_semantic_manifest_round_trips_identically_and_shrinks_column() -> Result<()> {
        use crate::decompile::pipeline;

        assert_eq!(
            sha256_hex(b"[]"),
            "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945"
        );
        let graph = compact_manifest_test_graph();
        let output = pipeline::run(&graph, &pipeline::Context::for_profile(profile::current()));
        let log = CalleeLog::default();

        let standalone = TestStore::new()?;
        let standalone_graph = crate::store::stage_function(
            &standalone.0,
            BINARY_ID,
            &graph,
            crate::analysis::AnalysisProfile::Current,
        )?
        .publish()?;
        let saved_file = save_output_for_sweep(
            &standalone.0,
            BINARY_ID,
            &standalone_graph.artifact_id,
            &output,
            Some(&log),
        )?;

        let containers = TestStore::new()?;
        let containers_graph = crate::store::stage_function(
            &containers.0,
            BINARY_ID,
            &graph,
            crate::analysis::AnalysisProfile::Current,
        )?
        .publish()?;
        assert_eq!(standalone_graph.artifact_id, containers_graph.artifact_id);
        let (saved_batch, staged) = stage_output_batch(
            &containers.0,
            BINARY_ID,
            &containers_graph.artifact_id,
            &output,
            Some(&log),
        )?;
        assert_eq!(saved_batch.artifact_id, saved_file.artifact_id);
        let mut writer = batch_pack::BatchWriter::new(&containers.0, BINARY_ID)?;
        writer.append(staged.context("expected staged compact semantic pack")?)?;
        writer.commit()?;

        let packs = batch_pack::directory(&containers.0, BINARY_ID)?;
        let located = batch_pack::find(
            &packs,
            graph.entry,
            batch_pack::Kind::Semantic,
            Some(&saved_batch.artifact_id),
        )?;
        assert_eq!(located.len(), 1);
        assert!(
            located[0].is_derived(),
            "native semantic batch entry should use compact derived manifest"
        );
        let (recipe, _) = located[0].open(MAX_MANIFEST_BYTES as u64, false)?;
        let (_, manifest) = read_manifest(
            &containers.0,
            BINARY_ID,
            graph.entry,
            &saved_batch.artifact_id,
        )?;
        let json_bytes = serde_json::to_vec(&*manifest)?;
        assert!(
            recipe.len() * 3 < json_bytes.len(),
            "expected compact semantic recipe ({} B) to be >3x smaller than JSON ({} B)",
            recipe.len(),
            json_bytes.len()
        );

        let batch_page = read_decompilation_page(
            &containers.0,
            BINARY_ID,
            graph.entry,
            &saved_batch.artifact_id,
            0,
            100,
        )?;
        let file_page = read_decompilation_page(
            &standalone.0,
            BINARY_ID,
            graph.entry,
            &saved_file.artifact_id,
            0,
            100,
        )?;
        assert_eq!(batch_page.lines.len(), file_page.lines.len());
        for (a, b) in batch_page.lines.iter().zip(&file_page.lines) {
            assert_eq!(a.text, b.text);
        }
        let cached = cached_decompilation_for_profile(
            &containers.0,
            BINARY_ID,
            graph.entry,
            &containers_graph.artifact_id,
            output.profile,
        )?
        .context("expected batch container lookup hit")?;
        assert_eq!(cached.artifact_id, saved_batch.artifact_id);
        Ok(())
    }

    #[test]
    fn legacy_json_semantic_batch_entry_remains_readable_alongside_derived() -> Result<()> {
        use crate::decompile::pipeline;

        let graph = compact_manifest_test_graph();
        let output = pipeline::run(&graph, &pipeline::Context::for_profile(profile::current()));
        let log = CalleeLog::default();

        // Manually construct a non-derived JSON semantic batch entry as older builds wrote.
        let containers = TestStore::new()?;
        let saved_graph = crate::store::stage_function(
            &containers.0,
            BINARY_ID,
            &graph,
            crate::analysis::AnalysisProfile::Current,
        )?
        .publish()?;
        let mut encoder = batch_pack::EntryEncoder::new();
        let encoded = with_output_parts(&output, true, Some(&log), |parts| match parts {
            OutputParts::Legacy(parts) => encode_decompilation(
                &mut encoder,
                BINARY_ID,
                &saved_graph.artifact_id,
                parts,
                true,
                false,
            ),
            OutputParts::Provenance(parts) => encode_decompilation(
                &mut encoder,
                BINARY_ID,
                &saved_graph.artifact_id,
                parts,
                true,
                false,
            ),
            OutputParts::Pruned(parts) => encode_decompilation(
                &mut encoder,
                BINARY_ID,
                &saved_graph.artifact_id,
                parts,
                true,
                false,
            ),
        })?;
        crate::store::trust::attest(&encoded.artifact_id);
        let legacy_staged = encoder.finish(
            graph.entry,
            batch_pack::Kind::Semantic,
            encoded.manifest_bytes,
        )?;
        let mut writer = batch_pack::BatchWriter::new(&containers.0, BINARY_ID)?;
        writer.append(legacy_staged)?;
        writer.commit()?;

        let packs = batch_pack::directory(&containers.0, BINARY_ID)?;
        let located = batch_pack::find(
            &packs,
            graph.entry,
            batch_pack::Kind::Semantic,
            Some(&encoded.artifact_id),
        )?;
        assert_eq!(located.len(), 1);
        assert!(!located[0].is_derived());
        let page = read_decompilation_page(
            &containers.0,
            BINARY_ID,
            graph.entry,
            &encoded.artifact_id,
            0,
            100,
        )?;
        assert_eq!(page.lines.len(), output.decompilation.lines.len());
        Ok(())
    }

    /// A compact artifact of the AAPCS64 floating-point results profile
    /// (bit 52) accepts the use-types digest, its own digest or the legacy
    /// recorded-answers digest. The recorded-answers twin (bit 53) renders
    /// and replays the last of these. Any other digest
    /// is refused.
    #[test]
    fn bit_52_artifacts_with_either_callee_digest_read_back() -> Result<()> {
        use crate::decompile::{callees, pipeline};

        let graph = compact_manifest_test_graph();
        let requested = profile::before_recorded_answers();
        let output = pipeline::run(&graph, &pipeline::Context::for_profile(requested));
        // The graph's row of the use-types profile.
        let float_results = output.profile;
        assert!(float_results.has_aapcs64_float_results() && !float_results.has_recorded_answers());
        let log = CalleeLog::default();
        let mut sink = batch_pack::EntryEncoder::new();
        let encoded = with_output_parts(&output, true, Some(&log), |parts| match parts {
            OutputParts::Legacy(parts) => {
                encode_decompilation(&mut sink, BINARY_ID, GRAPH_ID, parts, false, false)
            }
            OutputParts::Provenance(parts) => {
                encode_decompilation(&mut sink, BINARY_ID, GRAPH_ID, parts, false, false)
            }
            OutputParts::Pruned(parts) => {
                encode_decompilation(&mut sink, BINARY_ID, GRAPH_ID, parts, false, false)
            }
        })?;
        assert_eq!(encoded.manifest.semantic_profile, float_results.id);
        let recipe = compact_manifest::encode(&encoded.manifest)
            .context("expected native manifest to encode compactly")?;
        // use-types: bit 52's digest is again the use-types one it was written with.
        assert_eq!(
            callees::source_digest_for_profile(float_results.id),
            callees::source_digest_before_literal_answers(float_results.id)
        );
        let read = compact_manifest::decode(&recipe, BINARY_ID, graph.entry, &encoded.artifact_id)?;
        assert_eq!(stored_profile(&read), Some(float_results));
        // recorded-answers: the same recipe under the identifier that build's digest gave.
        let digest = callees::recorded_answers_digest_on_float_results(float_results)
            .context("bit 52 has the recorded-answers digest")?;
        let mut written = encoded.manifest;
        written.dependencies = Some(std::collections::BTreeMap::from([(
            CALLEE_SOURCES.to_owned(),
            digest.to_owned(),
        )]));
        let recorded_id = encode_sha256_hex(&hash_manifest(&written)?);
        let read = compact_manifest::decode(&recipe, BINARY_ID, graph.entry, &recorded_id)?;
        assert_eq!(read.dependencies, written.dependencies);
        assert_eq!(
            stored_profile(&read),
            Some(profile::with_recorded_answers(float_results))
        );
        // Any other digest proves nothing.
        written.dependencies = Some(std::collections::BTreeMap::from([(
            CALLEE_SOURCES.to_owned(),
            "sha256:00".to_owned(),
        )]));
        let other = encode_sha256_hex(&hash_manifest(&written)?);
        assert!(compact_manifest::decode(&recipe, BINARY_ID, graph.entry, &other).is_err());
        Ok(())
    }

    #[test]
    fn compact_semantic_manifest_rejects_corrupted_truncated_and_hostile_inputs() -> Result<()> {
        use crate::decompile::pipeline;

        let graph = compact_manifest_test_graph();
        let output = pipeline::run(&graph, &pipeline::Context::for_profile(profile::current()));
        let log = CalleeLog::default();
        let mut sink = batch_pack::EntryEncoder::new();
        let encoded = with_output_parts(&output, true, Some(&log), |parts| match parts {
            OutputParts::Legacy(parts) => {
                encode_decompilation(&mut sink, BINARY_ID, GRAPH_ID, parts, false, false)
            }
            OutputParts::Provenance(parts) => {
                encode_decompilation(&mut sink, BINARY_ID, GRAPH_ID, parts, false, false)
            }
            OutputParts::Pruned(parts) => {
                encode_decompilation(&mut sink, BINARY_ID, GRAPH_ID, parts, false, false)
            }
        })?;
        let recipe = compact_manifest::encode(&encoded.manifest)
            .context("expected native manifest to encode compactly")?;

        // Valid decode passes.
        assert!(
            compact_manifest::decode(&recipe, BINARY_ID, graph.entry, &encoded.artifact_id).is_ok()
        );
        // Wrong binary_id or wrong address fails SHA-256 verification.
        let other_binary = "f".repeat(64);
        assert!(
            compact_manifest::decode(&recipe, &other_binary, graph.entry, &encoded.artifact_id)
                .is_err()
        );
        assert!(
            compact_manifest::decode(&recipe, BINARY_ID, graph.entry + 4, &encoded.artifact_id)
                .is_err()
        );
        // Unsupported version rejected.
        let mut bad_version = recipe.clone();
        bad_version[0] = 99;
        assert!(
            compact_manifest::decode(&bad_version, BINARY_ID, graph.entry, &encoded.artifact_id)
                .is_err()
        );
        // Trailing byte rejected.
        let mut trailing = recipe.clone();
        trailing.push(0);
        assert!(
            compact_manifest::decode(&trailing, BINARY_ID, graph.entry, &encoded.artifact_id)
                .is_err()
        );
        // Truncated recipe rejected.
        assert!(
            compact_manifest::decode(
                &recipe[..recipe.len() / 2],
                BINARY_ID,
                graph.entry,
                &encoded.artifact_id,
            )
            .is_err()
        );
        // Single bit flip in recipe rejected.
        let mut flipped = recipe.clone();
        let last = flipped.len() - 1;
        flipped[last] ^= 1;
        assert!(
            compact_manifest::decode(&flipped, BINARY_ID, graph.entry, &encoded.artifact_id)
                .is_err()
        );

        // Non-minimal LEB128 varint rejected (e.g. store_version = 1 encoded as [0x81, 0x00]).
        let mut non_minimal = Vec::with_capacity(recipe.len() + 1);
        let mut pos = 1; // skip version byte
        while pos < recipe.len() && (recipe[pos] & 0x80) != 0 {
            pos += 1;
        }
        pos += 1; // end of flags varint, now at store_version
        non_minimal.extend_from_slice(&recipe[..pos]);
        non_minimal.push(recipe[pos] | 0x80);
        non_minimal.push(0x00);
        non_minimal.extend_from_slice(&recipe[pos + 1..]);
        assert!(
            compact_manifest::decode(&non_minimal, BINARY_ID, graph.entry, &encoded.artifact_id)
                .is_err()
        );

        // Forged compact manifests whose SHA-256 matches their attacker-chosen ID
        // must still be rejected by full structural validation.
        let encode_forged = |mutated: &Manifest| -> Result<Manifest> {
            let forged_id = encode_sha256_hex(&hash_manifest(mutated)?);
            let forged_recipe = compact_manifest::encode(mutated)
                .context("forged manifest unexpectedly refused by encoder")?;
            compact_manifest::decode(&forged_recipe, BINARY_ID, graph.entry, &forged_id)
        };
        // 1. Overlapping / non-monotonic chunk offsets.
        let mut bad_offset =
            serde_json::from_slice::<Manifest>(&serde_json::to_vec(&encoded.manifest)?)?;
        if !bad_offset.chunks.is_empty() {
            bad_offset.chunks[0].offset = 1;
            assert!(encode_forged(&bad_offset).is_err());
        }
        // 2. Chunk line_count sum disagrees with manifest.line_count.
        let mut bad_lines =
            serde_json::from_slice::<Manifest>(&serde_json::to_vec(&encoded.manifest)?)?;
        bad_lines.line_count += 5;
        assert!(encode_forged(&bad_lines).is_err());
        // 3. Oversized multi-line chunk blob (> MAX_CHUNK_BYTES).
        let mut bad_chunk_size =
            serde_json::from_slice::<Manifest>(&serde_json::to_vec(&encoded.manifest)?)?;
        if let Some(chunk) = bad_chunk_size.chunks.first_mut() {
            chunk.line_count = 2;
            bad_chunk_size.line_count = 2;
            chunk.blob.bytes = MAX_CHUNK_BYTES as u64 + 1;
            assert!(encode_forged(&bad_chunk_size).is_err());
        }
        // 4. Derived document invariants for v1 and v2.
        let mut bad_v1 =
            serde_json::from_slice::<Manifest>(&serde_json::to_vec(&encoded.manifest)?)?;
        bad_v1.store_version = STORE_VERSION;
        bad_v1.documents_sha256 = None;
        assert!(encode_forged(&bad_v1).is_err());
        let mut bad_v2 =
            serde_json::from_slice::<Manifest>(&serde_json::to_vec(&encoded.manifest)?)?;
        bad_v2.documents_sha256 = Some("a".repeat(64));
        assert!(encode_forged(&bad_v2).is_err());
        // 5. Unsupported line_encoding.
        let mut bad_encoding =
            serde_json::from_slice::<Manifest>(&serde_json::to_vec(&encoded.manifest)?)?;
        bad_encoding.line_encoding = Some(99);
        assert!(encode_forged(&bad_encoding).is_err());
        // 6. Unfrozen profiles fall back to JSON instead of compact_manifest.
        let mut unfrozen =
            serde_json::from_slice::<Manifest>(&serde_json::to_vec(&encoded.manifest)?)?;
        unfrozen.semantic_profile = UNFROZEN_PROFILES[0];
        unfrozen.dependencies = native_dependencies(unfrozen.semantic_profile);
        assert!(compact_manifest::encode(&unfrozen).is_none());
        // 7. Oversized derived manifest rejected by open_derived before 32 MiB allocation.
        let oversized_store = TestStore::new()?;
        let big_recipe = vec![0u8; 4096];
        let mut writer = batch_pack::BatchWriter::new(&oversized_store.0, BINARY_ID)?;
        writer.append(batch_pack::EntryEncoder::derived(
            graph.entry,
            batch_pack::Kind::Semantic,
            [0x11; 32],
            &big_recipe,
        ))?;
        writer.commit()?;
        let packs = batch_pack::directory(&oversized_store.0, BINARY_ID)?;
        let located = batch_pack::find(&packs, graph.entry, batch_pack::Kind::Semantic, None)?;
        assert!(located[0].open_derived(1024, true).is_err());
        Ok(())
    }

    #[test]
    fn callee_log_keeps_i386_calling_conventions_distinct() -> Result<()> {
        use crate::decompile::callee_reads::CalleeArity;
        use crate::decompile::calls::CalleeSource;
        use crate::ir::{CallConvention, I386Basis, I386Call, I386Kind};

        let i386 = |kind| {
            CallConvention::I386(I386Call {
                kind,
                callee_pops: 0,
                stack_words: Some(0),
                basis: I386Basis::CalleeCode,
            })
        };
        let fastcall = i386(I386Kind::Fastcall);
        let thiscall = i386(I386Kind::Thiscall);
        let cdecl = i386(I386Kind::Cdecl);
        let fast_arity = CalleeArity {
            reads: 0b11,
            exact: true,
            exact_extended: true,
        };
        let this_arity = CalleeArity {
            reads: 0b01,
            exact: true,
            exact_extended: true,
        };
        let cdecl_arity = CalleeArity {
            reads: 0,
            exact: true,
            exact_extended: true,
        };
        struct MultiI386(CalleeArity, CalleeArity, CalleeArity);
        impl CalleeSource for MultiI386 {
            fn callee_arity(
                &self,
                address: u64,
                convention: CallConvention,
            ) -> Option<CalleeArity> {
                if address != 0x401000 {
                    return None;
                }
                match convention {
                    CallConvention::I386(c) if c.kind == I386Kind::Fastcall => Some(self.0),
                    CallConvention::I386(c) if c.kind == I386Kind::Thiscall => Some(self.1),
                    CallConvention::I386(c) if c.kind == I386Kind::Cdecl => Some(self.2),
                    _ => None,
                }
            }
        }
        let source = MultiI386(fast_arity, this_arity, cdecl_arity);
        let recording = callee_log::Recording::new(&source);
        assert_eq!(recording.callee_arity(0x401000, fastcall), Some(fast_arity));
        assert_eq!(recording.callee_arity(0x401000, thiscall), Some(this_arity));
        assert_eq!(recording.callee_arity(0x401000, cdecl), Some(cdecl_arity));
        let encoded = recording.into_log().encode(0x401000)?;
        let decoded = callee_log::CalleeLog::decode(&encoded, 0x401000)?;
        assert_eq!(decoded.callee_arity(0x401000, fastcall), Some(fast_arity));
        assert_eq!(decoded.callee_arity(0x401000, thiscall), Some(this_arity));
        assert_eq!(decoded.callee_arity(0x401000, cdecl), Some(cdecl_arity));
        Ok(())
    }

    #[test]
    fn binary_library_types_and_omitted_empty_diagnostics_round_trip_and_reject_hostile()
    -> Result<()> {
        use crate::decompile::calls::CalleeSource;
        use crate::decompile::library_types::{
            BodyReturn, BodySignature, EntrySignature, LibraryTypes, NotRendered,
            NotRenderedReason, TypeConflict, TypeCounts, TypedName, binary_codec,
        };
        use crate::decompile::pipeline;
        use crate::decompile::return_uses::UnreadResult;

        let sample = LibraryTypes {
            basis: "inferred".to_owned(),
            variables: vec![TypedName {
                name: "v1".to_owned(),
                kind: "local".to_owned(),
                ty: "size_t".to_owned(),
                c_type: "unsigned long".to_owned(),
                source: "built_in_table".to_owned(),
                via: vec!["memcpy".to_owned()],
                role: "arg2".to_owned(),
            }],
            memory: vec![TypedName {
                name: "rsp - 0x10".to_owned(),
                kind: "stack_slot".to_owned(),
                ty: "uint32_t".to_owned(),
                c_type: "uint32_t".to_owned(),
                source: "inferred_from_use".to_owned(),
                via: vec![],
                role: "slot".to_owned(),
            }],
            conflicts: vec![TypeConflict {
                name: "v2".to_owned(),
                types: vec!["int".to_owned(), "void *".to_owned()],
                via: vec!["f1".to_owned(), "f2".to_owned()],
            }],
            not_rendered: vec![NotRendered {
                reason: NotRenderedReason::PointerArithmetic,
                groups: 2,
            }],
            entry: Some(EntrySignature {
                signature: "int main(int argc, char **argv)".to_owned(),
                entry: "main".to_owned(),
                application: "cli".to_owned(),
            }),
            returns: Some(TypedName {
                name: "ret".to_owned(),
                kind: "return".to_owned(),
                ty: "int".to_owned(),
                c_type: "int".to_owned(),
                source: "callee_body".to_owned(),
                via: vec!["sub_1000".to_owned()],
                role: "return".to_owned(),
            }),
            inferred: vec![],
            counts: TypeCounts {
                variables: 2,
                typed_variables: 1,
                parameters: 2,
                typed_parameters: 1,
                typed_memory: 1,
                conflicts: 1,
            },
            rounds: 3,
        };
        let mut buf = Vec::new();
        binary_codec::encode_library_types(&sample, &mut buf);
        assert!(buf.len() < serde_json::to_vec(&sample)?.len());
        assert_eq!(binary_codec::decode_library_types(&buf)?, sample);
        // Hostile: trailing byte, truncation, bad reason.
        let mut trailing = buf.clone();
        trailing.push(0);
        assert!(binary_codec::decode_library_types(&trailing).is_err());
        assert!(binary_codec::decode_library_types(&buf[..buf.len() / 2]).is_err());

        // CalleeLog v8 binary BodySignature + UnreadResult round-trip & hostile bounds.
        let sig = BodySignature {
            name: "helper".to_owned(),
            params: vec![None],
            returns: BodyReturn::Void,
        };
        let unread = UnreadResult {
            calls: vec![0x401010, 0x401050],
            jumps: vec![0x401090],
            float_handed_on: true,
            vector: None,
            handed_on: Vec::new(),
        };
        struct SigSource(BodySignature, UnreadResult);
        impl crate::decompile::calls::CalleeSource for SigSource {
            fn body_signature(
                &self,
                address: u64,
                _profile: &'static crate::decompile::profile::SemanticProfile,
            ) -> Option<Arc<BodySignature>> {
                (address == 0x402000).then(|| Arc::new(self.0.clone()))
            }

            fn unread_result(&self, address: u64) -> Option<Arc<UnreadResult>> {
                (address == 0x401000).then(|| Arc::new(self.1.clone()))
            }
        }
        let source = SigSource(sig.clone(), unread.clone());
        let recording = callee_log::Recording::new(&source);
        let current = profile::current();
        assert_eq!(
            recording.body_signature(0x402000, current).as_deref(),
            Some(&sig)
        );
        assert_eq!(recording.unread_result(0x401000).as_deref(), Some(&unread));
        let encoded = recording.into_log().encode(0x401000)?;
        assert_eq!(encoded[0], 8);
        let decoded = callee_log::CalleeLog::decode(&encoded, 0x401000)?;
        assert_eq!(
            decoded.body_signature(0x402000, current).as_deref(),
            Some(&sig)
        );
        assert_eq!(decoded.unread_result(0x401000).as_deref(), Some(&unread));

        let mut extended = source;
        extended.1.vector = Some(3);
        extended.1.handed_on = vec![0x400ff0, 0x401020];
        let recording = callee_log::Recording::new(&extended);
        assert_eq!(
            recording.unread_result(0x401000).as_deref(),
            Some(&extended.1)
        );
        let mut bytes = recording.into_log().encode(0x401000)?;
        assert_eq!(bytes[0], 18);
        let replay = callee_log::CalleeLog::decode(&bytes, 0x401000)?;
        assert_eq!(replay.unread_result(0x401000).as_deref(), Some(&extended.1));
        assert!(callee_log::CalleeLog::decode(&bytes[..bytes.len() - 1], 0x401000).is_err());
        bytes[0] = 8;
        assert!(callee_log::CalleeLog::decode(&bytes, 0x401000).is_err());
        // Hostile: binary SharedType exceeding nesting depth limit is rejected.
        let mut deep = vec![0u8, 1, 1]; // empty name, 1 param, Some
        for _ in 0..40 {
            deep.extend_from_slice(&[4 | (1 << 4) | (1 << 5), 8, 1, b'*']);
        }
        deep.extend_from_slice(&[3 | (1 << 4) | (1 << 5), 8, 1, b'p', 0]);
        assert!(binary_codec::decode_body_signature(&deep).is_err());

        // Omitted empty diagnostics in compact_manifest v2 still exports bit-identical pack.
        let root = TestStore::new()?;
        let graph = compact_manifest_test_graph();
        let saved_graph = crate::store::stage_function(
            &root.0,
            BINARY_ID,
            &graph,
            crate::analysis::AnalysisProfile::Current,
        )?
        .publish()?;
        let output = pipeline::run(&graph, &pipeline::Context::for_profile(profile::current()));
        let (saved, staged) = stage_output_batch(
            &root.0,
            BINARY_ID,
            &saved_graph.artifact_id,
            &output,
            Some(&CalleeLog::default()),
        )?;
        let staged = staged.context("expected staged batch entry")?;
        let mut writer = batch_pack::BatchWriter::new(&root.0, BINARY_ID)?;
        writer.append(staged)?;
        writer.commit()?;
        let exported = export_decompilation_pack(
            &root.0,
            BINARY_ID,
            graph.entry,
            &saved.artifact_id,
            1 << 20,
        )?;
        let standalone = TestStore::new()?;
        let saved_standalone = save_output_for_sweep(
            &standalone.0,
            BINARY_ID,
            &saved_graph.artifact_id,
            &output,
            Some(&CalleeLog::default()),
        )?;
        assert_eq!(saved.artifact_id, saved_standalone.artifact_id);
        let standalone_bytes = fs::read(pack_path(
            &function_dir(&standalone.0, BINARY_ID, graph.entry)?,
            &saved_standalone.artifact_id,
        ))?;
        assert_eq!(exported, standalone_bytes);
        assert!(
            read_decompilation_diagnostics(&root.0, BINARY_ID, graph.entry, &saved.artifact_id)?
                .is_empty()
        );
        Ok(())
    }

    #[test]
    fn semantic_store_v2_derives_tokens_and_documents_on_demand_and_catches_tampering() -> Result<()>
    {
        use crate::decompile::pipeline;

        let graph = compact_manifest_test_graph();
        let output = pipeline::run(&graph, &pipeline::Context::for_profile(profile::current()));

        // Store only the semantic v2 batch artifact WITHOUT the graph: include_tokens = false
        // reads cleanly from the container alone with zero derivation.
        let no_graph = TestStore::new()?;
        let (saved_no_graph, staged) = stage_output_batch(
            &no_graph.0,
            BINARY_ID,
            GRAPH_ID,
            &output,
            Some(&CalleeLog::default()),
        )?;
        let mut writer = batch_pack::BatchWriter::new(&no_graph.0, BINARY_ID)?;
        writer.append(staged.context("expected staged v2 entry")?)?;
        writer.commit()?;
        assert_eq!(saved_no_graph.store_version, STORE_VERSION_V2);
        let fast_page = read_decompilation_page_with_tokens(
            &no_graph.0,
            BINARY_ID,
            graph.entry,
            &saved_no_graph.artifact_id,
            0,
            100,
            false,
        )?;
        assert_eq!(fast_page.lines.len(), output.decompilation.lines.len());
        assert!(fast_page.lines.iter().all(|line| line.tokens.is_empty()));
        // Requesting tokens without a pinned graph fails cleanly.
        assert!(
            read_decompilation_page_with_tokens(
                &no_graph.0,
                BINARY_ID,
                graph.entry,
                &saved_no_graph.artifact_id,
                0,
                100,
                true,
            )
            .is_err()
        );

        // With the pinned graph stored, include_tokens = true and IR/SSA/HIR document reads
        // derive the exact same lines, tokens, and JSON documents as a full non-derived pack.
        let full_store = TestStore::new()?;
        let saved_graph = crate::store::stage_function(
            &full_store.0,
            BINARY_ID,
            &graph,
            crate::analysis::AnalysisProfile::Current,
        )?
        .publish()?;
        let full_saved = save_output(&full_store.0, BINARY_ID, &saved_graph.artifact_id, &output)?;
        let (v2_saved, staged) = stage_output_batch(
            &full_store.0,
            BINARY_ID,
            &saved_graph.artifact_id,
            &output,
            Some(&CalleeLog::default()),
        )?;
        let mut writer = batch_pack::BatchWriter::new(&full_store.0, BINARY_ID)?;
        writer.append(staged.context("expected staged v2 entry")?)?;
        writer.commit()?;

        let full_page = read_decompilation_page(
            &full_store.0,
            BINARY_ID,
            graph.entry,
            &full_saved.artifact_id,
            0,
            100,
        )?;
        let v2_page = read_decompilation_page(
            &full_store.0,
            BINARY_ID,
            graph.entry,
            &v2_saved.artifact_id,
            0,
            100,
        )?;
        assert_eq!(
            serde_json::to_value(&v2_page.lines)?,
            serde_json::to_value(&full_page.lines)?
        );
        assert!(v2_page.lines.iter().any(|line| !line.tokens.is_empty()));

        let mut docs = vec![SemanticDocument::Ir, SemanticDocument::Ssa];
        if output.hir.is_some() {
            docs.push(SemanticDocument::Hir);
        }
        for doc in docs {
            let full_doc = read_semantic_document_page(
                &full_store.0,
                BINARY_ID,
                graph.entry,
                &full_saved.artifact_id,
                doc,
                0,
                MAX_SEMANTIC_PAGE_BYTES,
            )?;
            let v2_doc = read_semantic_document_page(
                &full_store.0,
                BINARY_ID,
                graph.entry,
                &v2_saved.artifact_id,
                doc,
                0,
                MAX_SEMANTIC_PAGE_BYTES,
            )?;
            assert_eq!(v2_doc.document_sha256, full_doc.document_sha256);
            assert_eq!(v2_doc.document_bytes, full_doc.document_bytes);
            assert_eq!(v2_doc.data_base64, full_doc.data_base64);
        }
        Ok(())
    }

    #[test]
    fn callee_log_v10_render_answers_round_trip_and_reject_hostile() -> Result<()> {
        use crate::decompile::calls::CalleeSource;
        use crate::decompile::literals::{LiteralSource, StringWindow};
        use crate::decompile::names::AddressName;

        struct RenderSource;
        impl LiteralSource for RenderSource {
            fn string_window(&self, address: u64, max: usize) -> Option<StringWindow> {
                if address == 0x405000 && max == 256 {
                    let mut bytes = b"hello world\0".to_vec();
                    bytes.resize(256, 0xaa);
                    Some(StringWindow {
                        bytes,
                        previous: Some(0),
                        pure: false,
                        wide: false,
                    })
                } else {
                    None
                }
            }

            fn layer_string_window(&self, address: u64, max: usize) -> Option<StringWindow> {
                if address == 0x405200 && max == 256 {
                    let mut bytes = vec![b'A', 0, b'B', 0, 0, 0];
                    bytes.resize(256, 0xbb);
                    Some(StringWindow {
                        bytes,
                        previous: None,
                        pure: false,
                        wide: true,
                    })
                } else {
                    None
                }
            }

            fn data_symbol(&self, address: u64) -> Option<(u64, String)> {
                (address == 0x406004).then(|| (0x406000, "g_table".to_owned()))
            }
        }
        impl CalleeSource for RenderSource {
            fn constant_literals(&self) -> Option<&dyn LiteralSource> {
                Some(self)
            }
            fn function_start(&self, address: u64) -> Option<(String, bool)> {
                (address == 0x401000).then(|| ("entry_fn".to_owned(), false))
            }
            fn address_name(&self, address: u64) -> Option<AddressName> {
                match address {
                    0x407000 => Some(AddressName::Data),
                    0x407100 => Some(AddressName::Landing),
                    0x407200 => Some(AddressName::ImportThunk("puts".to_owned())),
                    0x407300 => Some(AddressName::CfString(b"cf_text".to_vec())),
                    _ => None,
                }
            }
        }

        let recording = Recording::new(&RenderSource);
        assert_eq!(
            recording.function_start(0x401000),
            Some(("entry_fn".to_owned(), false))
        );
        assert_eq!(recording.address_name(0x407000), Some(AddressName::Data));
        assert_eq!(recording.address_name(0x407100), Some(AddressName::Landing));
        assert_eq!(
            recording.address_name(0x407200),
            Some(AddressName::ImportThunk("puts".to_owned()))
        );
        assert_eq!(
            recording.address_name(0x407300),
            Some(AddressName::CfString(b"cf_text".to_vec()))
        );
        let lits = recording
            .constant_literals()
            .context("expected literal source")?;
        let utf8 = lits
            .string_window(0x405000, 256)
            .context("expected utf8 window")?;
        let wide = lits
            .layer_string_window(0x405200, 256)
            .context("expected wide window")?;
        assert_eq!(
            lits.data_symbol(0x406004),
            Some((0x406000, "g_table".to_owned()))
        );

        let log = recording.into_log();
        // Legacy encode() ignores render answers so v1 artifacts stay unchanged.
        assert!(log.is_empty());
        assert!(!log.is_empty_for_v2());
        let encoded_v1 = log.encode(0x401000)?;
        assert_eq!(encoded_v1[0], 4);

        let encoded_v2 = log.encode_v2(0x401000)?;
        assert_eq!(encoded_v2[0], 10);
        // UTF-8 and UTF-16 trailing padding beyond NUL is trimmed on disk.
        assert!(
            encoded_v2.len() < 160,
            "trimmed render answers should stay compact, got {} bytes",
            encoded_v2.len()
        );

        let decoded = CalleeLog::decode(&encoded_v2, 0x401000)?;
        assert_eq!(
            decoded.function_start(0x401000),
            Some(("entry_fn".to_owned(), false))
        );
        assert_eq!(decoded.address_name(0x407000), Some(AddressName::Data));
        assert_eq!(decoded.address_name(0x407100), Some(AddressName::Landing));
        assert_eq!(
            decoded.address_name(0x407200),
            Some(AddressName::ImportThunk("puts".to_owned()))
        );
        assert_eq!(
            decoded.address_name(0x407300),
            Some(AddressName::CfString(b"cf_text".to_vec()))
        );
        let dec_lits = decoded
            .constant_literals()
            .context("decoded literal source")?;
        let dec_utf8 = dec_lits
            .string_window(0x405000, 256)
            .context("decoded utf8")?;
        assert_eq!(dec_utf8.bytes.len(), utf8.bytes.len());
        assert_eq!(
            crate::decompile::literals::string_literal(&dec_utf8, 0x405000),
            crate::decompile::literals::string_literal(&utf8, 0x405000)
        );
        let dec_wide = dec_lits
            .layer_string_window(0x405200, 256)
            .context("decoded wide")?;
        assert_eq!(dec_wide.bytes.len(), wide.bytes.len());
        assert_eq!(
            crate::decompile::literals::string_literal(&dec_wide, 0x405200),
            crate::decompile::literals::string_literal(&wide, 0x405200)
        );
        assert_eq!(
            dec_lits.data_symbol(0x406004),
            Some((0x406000, "g_table".to_owned()))
        );

        // Hostile: invalid section flags (missing render bit 0x04) and truncated buffer.
        let mut bad_flags = encoded_v2.clone();
        // After version + 9 zero counts = index 10 is section_flags.
        bad_flags[10] = 0x00;
        assert!(CalleeLog::decode(&bad_flags, 0x401000).is_err());
        bad_flags[10] = 0x84;
        assert!(CalleeLog::decode(&bad_flags, 0x401000).is_err());
        for cut in 0..encoded_v2.len() {
            assert!(CalleeLog::decode(&encoded_v2[..cut], 0x401000).is_err());
        }
        Ok(())
    }

    #[test]
    fn derived_lines_cache_enforces_byte_bound_and_lru_eviction() {
        let mut cache: VecDeque<DerivedLinesEntry> = VecDeque::new();
        let root = Path::new("/tmp/store");
        let empty = Arc::new(Vec::new());
        // Single entry above 32 MiB is not cached.
        cache_derived_lines_entry(
            &mut cache,
            root,
            "oversized",
            &empty,
            MAX_CACHED_DERIVED_LINES_BYTES + 1,
        );
        assert!(cache.is_empty());

        // Three 12 MiB entries: inserting the third must evict the oldest so
        // total retained bytes stay <= 32 MiB.
        let chunk = 12 * 1024 * 1024;
        cache_derived_lines_entry(&mut cache, root, "a", &empty, chunk);
        cache_derived_lines_entry(&mut cache, root, "b", &empty, chunk);
        assert_eq!(cache.len(), 2);
        cache_derived_lines_entry(&mut cache, root, "c", &empty, chunk);
        assert_eq!(cache.len(), 2);
        let ids: Vec<&str> = cache.iter().map(|(_, id, _, _)| id.as_str()).collect();
        assert_eq!(ids, vec!["b", "c"]);
    }
}
