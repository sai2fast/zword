use std::{
    collections::VecDeque,
    fs::{self, File, OpenOptions},
    io::{self, BufReader, BufWriter, Cursor, ErrorKind, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

use anyhow::{Context, Result, bail, ensure};
use flate2::{Compression, read::DeflateDecoder, write::DeflateEncoder};
use serde::{Deserialize, Serialize};
use sha2_fast::{Digest, Sha256};

use crate::fast_hash::{copy_into_sha256, encode_sha256_hex, sha256_hex as digest};
use crate::semantic_pack;
use crate::sweep_results::{Isolated, checked_directory, isolate_member};

use crate::{
    store::{
        Materialization, is_redirect, object_directory, snapshot_input, trust, validate_binary_id,
    },
    wasm::{
        self, MAX_MODULE_BYTES, MAX_OPERATORS, MAX_PAGE_ITEMS, WasmDiagnostic, WasmFunction,
        WasmLocalGroup, WasmOperator, WasmPseudocodeLine, WasmStatus,
    },
};

const SCHEMA_VERSION: u32 = 1;
const SEMANTIC_FORMAT: &str = "wasm_operator_stack";
const PSEUDOCODE_FORMAT: &str = "wasm_pseudocode";
const CHUNK_OPERATORS: usize = 64;
const MAX_CHUNK_BYTES: u64 = 256 * 1024;
const MAX_MANIFEST_BYTES: u64 = 4 * 1024 * 1024;
const MAX_SHARED_PACKS: usize = 65_536;
const MAX_PACK_FUNCTIONS: usize = 256;
const MAX_PACK_INDEX_BYTES: u64 = 128 * 1024;
const PACK_BLOCK_FUNCTIONS: usize = 32;
const MAX_BLOCK_UNCOMPRESSED_BYTES: u64 = 128 * 1024 * 1024;
const MAX_BLOCK_COMPRESSED_BYTES: u64 =
    MAX_BLOCK_UNCOMPRESSED_BYTES + MAX_BLOCK_UNCOMPRESSED_BYTES / 1024 + 64;
const TRAILER_MAGIC: &[u8; 8] = b"ZWORDW01";
const TRAILER_BYTES: u64 = 16;
const MAX_CACHED_MANIFESTS: usize = 8;
const MAX_CACHED_MANIFEST_BYTES: u64 = 2 * 1024 * 1024;
static CACHED_MANIFESTS: Mutex<VecDeque<CachedManifest>> = Mutex::new(VecDeque::new());

#[derive(Debug, Serialize)]
pub struct WasmArtifact {
    pub artifact_id: String,
    #[serde(flatten)]
    pub metadata: WasmArtifactMetadata,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WasmArtifactMetadata {
    pub schema_version: u32,
    pub semantic_format: String,
    /// SHA-256 of the immutable input backing all operator source spans.
    pub binary_id: String,
    pub index: u32,
    pub status: WasmStatus,
    pub diagnostic: Option<WasmDiagnostic>,
    pub module_size: u64,
    /// Validation covers the selected body and the module metadata it references.
    pub function_body_validated: bool,
    pub operator_count: usize,
    pub function: Option<WasmFunction>,
    pub total_local_groups: u32,
    pub local_groups_preview: Vec<WasmLocalGroup>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unmodeled_operator_count: Option<usize>,
}

#[derive(Debug, Serialize, Deserialize)]
struct Manifest {
    metadata: WasmArtifactMetadata,
    chunks: Vec<Chunk>,
}

struct CachedManifest {
    path: PathBuf,
    file_size: u64,
    manifest_size: u64,
    manifest: Arc<Manifest>,
}

#[derive(Debug, Serialize, Deserialize)]
struct Chunk {
    offset: u64,
    length: u64,
    sha256: String,
}

#[derive(Debug, Serialize)]
pub struct WasmArtifactPage {
    pub artifact: WasmArtifact,
    pub operators: Vec<WasmOperator>,
    pub offset: usize,
    pub limit: usize,
    pub next_offset: Option<usize>,
}

pub type WasmPseudocodeArtifact = WasmArtifact;

#[derive(Debug, Serialize)]
pub struct WasmPseudocodePage {
    pub artifact: WasmPseudocodeArtifact,
    pub lines: Vec<WasmPseudocodeLine>,
    pub offset: usize,
    pub limit: usize,
    pub next_offset: Option<usize>,
}

pub fn build(path: &Path, root: &Path, index: u32) -> Result<WasmArtifact> {
    // Retain the complete byte evidence even when the analyzer size limit is hit.
    let snapshot = snapshot_input(path, root, crate::store::default_max_input_bytes())?;
    build_with_snapshot(root, &snapshot.binary_id, index, &snapshot.path)
}

/// Build against an already verified store snapshot, as returned by
/// `snapshot_input` or `open_snapshot`.
pub fn build_with_snapshot(
    root: &Path,
    binary_id: &str,
    index: u32,
    path: &Path,
) -> Result<WasmArtifact> {
    let snapshot = WasmSnapshot::open(root, binary_id, path)?;
    let writer = PackedWriter::new(root, binary_id, &snapshot)?;
    let artifact = writer.build(index, SEMANTIC_FORMAT, |emit| {
        let mut operator_count = 0;
        let result =
            wasm::visit_function(path, &snapshot.bytes, index, 0, MAX_OPERATORS, |operator| {
                emit(operator)?;
                operator_count += 1;
                Ok(())
            })?;
        Ok(WasmArtifactMetadata {
            schema_version: SCHEMA_VERSION,
            semantic_format: SEMANTIC_FORMAT.to_owned(),
            binary_id: binary_id.to_owned(),
            index,
            status: result.status,
            diagnostic: result.diagnostic,
            module_size: snapshot.module_size,
            function_body_validated: result.status == WasmStatus::Complete,
            operator_count,
            function: result.function,
            total_local_groups: result.total_local_groups,
            local_groups_preview: result.local_groups_preview,
            unmodeled_operator_count: None,
        })
    })?;
    writer.commit()?;
    Ok(artifact)
}

/// Build pseudocode against an already verified store snapshot.
pub fn build_pseudocode_with_snapshot(
    root: &Path,
    binary_id: &str,
    index: u32,
    path: &Path,
) -> Result<WasmPseudocodeArtifact> {
    let snapshot = WasmSnapshot::open(root, binary_id, path)?;
    let writer = PackedWriter::new(root, binary_id, &snapshot)?;
    let artifact = writer.pseudocode(index, |emit| {
        wasm::visit_pseudocode(
            path,
            &snapshot.bytes,
            index,
            crate::wasm_pseudocode::Profile::CURRENT,
            emit,
        )
    })?;
    writer.commit()?;
    Ok(artifact)
}

pub(crate) fn sweep_inventory_with_snapshot(
    root: &Path,
    binary_id: &str,
    path: &Path,
) -> Result<(usize, usize)> {
    let snapshot = WasmSnapshot::open(root, binary_id, path)?;
    wasm::sweep_inventory(path, &snapshot.bytes)
}

pub(crate) fn build_pseudocode_batch_with_snapshot(
    root: &Path,
    binary_id: &str,
    indices: &[u32],
    path: &Path,
    profile: crate::wasm_pseudocode::Profile,
) -> Result<Vec<Isolated<Result<WasmPseudocodeArtifact>>>> {
    let shared = SharedWasmInput::open(root, binary_id, path)?;
    shared.build_chunk(root, binary_id, indices, path, profile)
}

/// Verified WebAssembly snapshot shared across worker threads during a full sweep.
pub(crate) struct SharedWasmInput {
    snapshot: WasmSnapshot,
}

impl SharedWasmInput {
    pub(crate) fn open(root: &Path, binary_id: &str, path: &Path) -> Result<Self> {
        let snapshot = WasmSnapshot::open(root, binary_id, path)?;
        Ok(Self { snapshot })
    }

    pub(crate) fn build_chunk(
        &self,
        root: &Path,
        binary_id: &str,
        indices: &[u32],
        path: &Path,
        profile: crate::wasm_pseudocode::Profile,
    ) -> Result<Vec<Isolated<Result<WasmPseudocodeArtifact>>>> {
        ensure!(
            indices.len() <= MAX_PACK_FUNCTIONS,
            "WebAssembly pseudocode batch exceeds the {MAX_PACK_FUNCTIONS} function limit"
        );
        let prepared = wasm::prepare_pseudocode_batch(path, &self.snapshot.bytes, indices)?;
        let mut results = Vec::with_capacity(indices.len());
        let mut pack_records: Vec<(u32, String, Vec<u8>)> = Vec::new();
        for (&index, function) in indices.iter().zip(prepared) {
            let member = isolate_member(|| {
                encode_pseudocode_record(binary_id, self.snapshot.module_size, index, |emit| {
                    wasm::visit_prepared_pseudocode(&self.snapshot.bytes, function, profile, emit)
                })
            });
            match member {
                Isolated::Panicked(diagnostic) => results.push(Isolated::Panicked(diagnostic)),
                Isolated::Built(Err(error)) => results.push(Isolated::Built(Err(error))),
                Isolated::Built(Ok((artifact, uncompressed))) => {
                    pack_records.push((index, artifact.artifact_id.clone(), uncompressed));
                    results.push(Isolated::Built(Ok(artifact)));
                }
            }
        }
        if !pack_records.is_empty() {
            publish_shared_pack(root, &self.snapshot.directory, binary_id, &pack_records)?;
        }
        Ok(results)
    }
}

struct WasmSnapshot {
    directory: PathBuf,
    module_size: u64,
    bytes: Vec<u8>,
}

impl WasmSnapshot {
    fn open(root: &Path, binary_id: &str, path: &Path) -> Result<Self> {
        validate_binary_id(binary_id)?;
        let directory = object_directory(root, binary_id, false)?;
        let expected_directory = directory.canonicalize()?;
        let parent = path
            .parent()
            .context("snapshot path is missing its parent")?;
        let path_metadata = fs::symlink_metadata(path)?;
        ensure!(
            parent.canonicalize()? == expected_directory
                && !is_redirect(&path_metadata)
                && path_metadata.is_file(),
            "invalid WebAssembly snapshot path"
        );
        let input = File::open(path)?;
        let module_size = input.metadata()?.len();
        let mut bytes = Vec::new();
        let mut prefix = input.take(MAX_MODULE_BYTES + 1);
        prefix.read_to_end(&mut bytes)?;
        ensure!(
            bytes.len() as u64 == module_size.min(MAX_MODULE_BYTES + 1),
            "WebAssembly snapshot size changed while reading"
        );
        // The bytes analyzed under this identity must be the bytes it names.
        // A module past the analysis limit is hashed without being retained.
        let mut hasher = Sha256::new();
        hasher.update(&bytes);
        let mut rest = prefix.into_inner();
        let tail = copy_into_sha256(&mut rest, &mut hasher)?;
        let hashed = bytes.len() as u64 + tail;
        ensure!(
            hashed == module_size && encode_sha256_hex(&hasher.finalize()) == binary_id,
            "WebAssembly snapshot digest or size mismatch"
        );
        Ok(Self {
            directory,
            module_size,
            bytes,
        })
    }
}

struct PackedWriter<'a> {
    root: &'a Path,
    binary_id: &'a str,
    snapshot: &'a WasmSnapshot,
    staging: Materialization,
}

impl<'a> PackedWriter<'a> {
    fn new(root: &'a Path, binary_id: &'a str, snapshot: &'a WasmSnapshot) -> Result<Self> {
        Ok(Self {
            root,
            binary_id,
            snapshot,
            staging: Materialization::new(root)?,
        })
    }

    fn commit(&self) -> Result<()> {
        #[cfg(unix)]
        File::open(&self.snapshot.directory)?.sync_all()?;
        Ok(())
    }

    fn pseudocode(
        &self,
        index: u32,
        visit: impl FnOnce(
            &mut dyn FnMut(WasmPseudocodeLine) -> Result<()>,
        ) -> Result<wasm::WasmPseudocodeSummary>,
    ) -> Result<WasmPseudocodeArtifact> {
        self.build(index, PSEUDOCODE_FORMAT, |emit| {
            let mut operator_count = 0;
            let result = visit(&mut |line| {
                emit(line)?;
                operator_count += 1;
                Ok(())
            })?;
            Ok(WasmArtifactMetadata {
                schema_version: SCHEMA_VERSION,
                semantic_format: PSEUDOCODE_FORMAT.to_owned(),
                binary_id: self.binary_id.to_owned(),
                index,
                status: result.status,
                diagnostic: result.diagnostic,
                module_size: self.snapshot.module_size,
                function_body_validated: result.function_body_validated,
                operator_count,
                function: result.function,
                total_local_groups: result.total_local_groups,
                local_groups_preview: result.local_groups_preview,
                unmodeled_operator_count: Some(result.unmodeled_operator_count),
            })
        })
    }

    fn build<T: Serialize>(
        &self,
        index: u32,
        semantic_format: &str,
        visit: impl FnOnce(&mut dyn FnMut(T) -> Result<()>) -> Result<WasmArtifactMetadata>,
    ) -> Result<WasmArtifact> {
        let temporary = self.staging.directory().join(format!("artifact-{index}"));
        let mut output = BufWriter::new(
            OpenOptions::new()
                .create_new(true)
                .write(true)
                .open(&temporary)?,
        );
        let mut chunks = Vec::new();
        let mut records = Vec::with_capacity(CHUNK_OPERATORS);
        let mut position = 0;
        let metadata = visit(&mut |record| {
            records.push(record);
            if records.len() == CHUNK_OPERATORS {
                write_chunk(&mut output, &mut position, &mut chunks, &mut records)?;
            }
            Ok(())
        })?;
        write_chunk(&mut output, &mut position, &mut chunks, &mut records)?;

        let manifest = Manifest { metadata, chunks };
        let encoded = encode(&manifest, MAX_MANIFEST_BYTES)
            .context("encoding WebAssembly artifact manifest")?;
        let length = encoded.len() as u64;
        let artifact_id = digest(&encoded);
        output.write_all(&encoded)?;
        output.write_all(&length.to_le_bytes())?;
        output.write_all(TRAILER_MAGIC)?;
        output.flush()?;
        output.get_ref().sync_all()?;
        drop(output);

        let directory = &self.snapshot.directory;
        let destination = artifact_path(directory, index, &artifact_id, semantic_format);
        match fs::hard_link(&temporary, &destination) {
            Ok(()) => {}
            Err(error) if error.kind() == ErrorKind::AlreadyExists => {
                open_artifact(
                    self.root,
                    self.binary_id,
                    index,
                    &artifact_id,
                    semantic_format,
                )
                .context("checking concurrently published WebAssembly artifact")?;
            }
            Err(error) => return Err(error).context("publishing WebAssembly artifact"),
        }
        Ok(WasmArtifact {
            artifact_id,
            metadata: manifest.metadata,
        })
    }
}

fn write_chunk<T: Serialize>(
    output: &mut impl Write,
    position: &mut u64,
    chunks: &mut Vec<Chunk>,
    records: &mut Vec<T>,
) -> Result<()> {
    if records.is_empty() {
        return Ok(());
    }
    let bytes = encode(records, MAX_CHUNK_BYTES).context("encoding WebAssembly artifact chunk")?;
    let length = bytes.len() as u64;
    output.write_all(&bytes)?;
    chunks.push(Chunk {
        offset: *position,
        length,
        sha256: digest(&bytes),
    });
    *position += length;
    records.clear();
    Ok(())
}

fn encode(value: &impl Serialize, limit: u64) -> Result<Vec<u8>> {
    struct BoundedBuffer {
        bytes: Vec<u8>,
        limit: u64,
    }

    impl Write for BoundedBuffer {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            if bytes.len() as u64 > self.limit - self.bytes.len() as u64 {
                return Err(io::Error::other("WebAssembly artifact size limit exceeded"));
            }
            self.bytes.write(bytes)
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    let mut buffer = BoundedBuffer {
        bytes: Vec::new(),
        limit,
    };
    serde_json::to_writer(&mut buffer, value)?;
    Ok(buffer.bytes)
}

pub fn page(
    root: &Path,
    binary_id: &str,
    index: u32,
    artifact_id: &str,
    offset: usize,
    limit: usize,
) -> Result<WasmArtifactPage> {
    let limit = page_limit(limit)?;
    let (mut input, manifest) =
        open_artifact(root, binary_id, index, artifact_id, SEMANTIC_FORMAT)?;
    let (operators, next_offset) = read_records(
        &mut input,
        &manifest,
        offset,
        limit,
        |operator: &WasmOperator| operator.index,
    )?;
    Ok(WasmArtifactPage {
        artifact: WasmArtifact {
            artifact_id: artifact_id.to_owned(),
            metadata: manifest.metadata.clone(),
        },
        operators,
        offset,
        limit,
        next_offset,
    })
}

pub fn pseudocode_page(
    root: &Path,
    binary_id: &str,
    index: u32,
    artifact_id: &str,
    offset: usize,
    limit: usize,
) -> Result<WasmPseudocodePage> {
    let limit = page_limit(limit)?;
    let opened = match open_artifact(root, binary_id, index, artifact_id, PSEUDOCODE_FORMAT) {
        Ok((file, manifest)) => (ArtifactReader::File(file), manifest),
        Err(error) if is_not_found(&error) => {
            let directory = object_directory(root, binary_id, false)?;
            match open_shared_pseudocode_artifact(root, &directory, binary_id, index, artifact_id)?
            {
                Some((buffer, manifest)) => (
                    ArtifactReader::Buffer(Cursor::new(buffer)),
                    Arc::new(manifest),
                ),
                None => return Err(error),
            }
        }
        Err(error) => return Err(error),
    };
    let (mut input, manifest) = opened;
    let (lines, next_offset) = read_records(
        &mut input,
        &manifest,
        offset,
        limit,
        |line: &WasmPseudocodeLine| line.operator_index,
    )?;
    Ok(WasmPseudocodePage {
        artifact: WasmArtifact {
            artifact_id: artifact_id.to_owned(),
            metadata: manifest.metadata.clone(),
        },
        lines,
        offset,
        limit,
        next_offset,
    })
}

fn page_limit(limit: usize) -> Result<usize> {
    ensure!(limit != 0, "WebAssembly page limit must be positive");
    Ok(limit.min(MAX_PAGE_ITEMS))
}

fn read_records<T: serde::de::DeserializeOwned>(
    input: &mut (impl Read + Seek),
    manifest: &Manifest,
    offset: usize,
    limit: usize,
    record_index: impl Fn(&T) -> usize,
) -> Result<(Vec<T>, Option<usize>)> {
    let end = offset
        .saturating_add(limit)
        .min(manifest.metadata.operator_count);
    let mut page = Vec::new();
    if offset < end {
        for i in offset / CHUNK_OPERATORS..=(end - 1) / CHUNK_OPERATORS {
            let chunk = &manifest.chunks[i];
            let start = i * CHUNK_OPERATORS;
            let count = CHUNK_OPERATORS.min(manifest.metadata.operator_count - start);
            input.seek(SeekFrom::Start(chunk.offset))?;
            let mut bytes = vec![0; chunk.length as usize];
            input.read_exact(&mut bytes)?;
            ensure!(
                digest(&bytes) == chunk.sha256,
                "WebAssembly artifact chunk digest mismatch"
            );
            let records: Vec<T> = serde_json::from_slice(&bytes)?;
            ensure!(
                records.len() == count
                    && records
                        .iter()
                        .enumerate()
                        .all(|(j, record)| record_index(record) == start + j),
                "WebAssembly artifact chunk has inconsistent operator indices"
            );
            page.extend(
                records
                    .into_iter()
                    .skip(offset.saturating_sub(start))
                    .take(end - offset - page.len()),
            );
        }
    }
    let next_offset = (end < manifest.metadata.operator_count).then_some(end);
    Ok((page, next_offset))
}

fn open_artifact(
    root: &Path,
    binary_id: &str,
    index: u32,
    artifact_id: &str,
    semantic_format: &str,
) -> Result<(BufReader<File>, Arc<Manifest>)> {
    validate_binary_id(binary_id)?;
    validate_binary_id(artifact_id).context("invalid WebAssembly artifact ID")?;
    let directory = object_directory(root, binary_id, false)?;
    let path = artifact_path(&directory, index, artifact_id, semantic_format);
    let metadata = fs::symlink_metadata(&path).context("opening WebAssembly artifact")?;
    ensure!(
        !is_redirect(&metadata) && metadata.is_file(),
        "WebAssembly artifact is redirected or is not a file"
    );
    let opened = File::open(&path)?;
    trust::admit_local_cached_file(root, &path, &opened)?;
    let mut input = BufReader::new(opened);
    let size = input.get_ref().metadata()?.len();
    ensure!(size >= TRAILER_BYTES, "WebAssembly artifact is truncated");
    input.seek(SeekFrom::Start(size - TRAILER_BYTES))?;
    let mut trailer = [0; TRAILER_BYTES as usize];
    input.read_exact(&mut trailer)?;
    ensure!(
        &trailer[8..] == TRAILER_MAGIC,
        "invalid WebAssembly artifact trailer"
    );
    let length = u64::from_le_bytes(trailer[..8].try_into()?);
    ensure!(
        length != 0 && length <= MAX_MANIFEST_BYTES && length <= size - TRAILER_BYTES,
        "invalid WebAssembly artifact manifest size"
    );
    let manifest_start = size - TRAILER_BYTES - length;
    input.seek(SeekFrom::Start(manifest_start))?;
    let mut bytes = vec![0; length as usize];
    input.read_exact(&mut bytes)?;
    ensure!(
        digest(&bytes) == artifact_id,
        "WebAssembly artifact manifest digest mismatch"
    );
    // File times can stay the same after a write. Cache the parsed index
    // only after authenticating the current manifest and its file bounds.
    if let Ok(mut cache) = CACHED_MANIFESTS.lock()
        && let Some(index) = cache
            .iter()
            .position(|entry| entry.path == path && entry.file_size == size)
    {
        let entry = cache.remove(index).expect("cache position exists");
        let manifest = entry.manifest.clone();
        cache.push_back(entry);
        return Ok((input, manifest));
    }
    let manifest = validate_wasm_manifest(
        &bytes,
        manifest_start,
        binary_id,
        index,
        artifact_id,
        semantic_format,
    )?;
    let manifest = Arc::new(manifest);
    if length <= MAX_CACHED_MANIFEST_BYTES
        && let Ok(mut cache) = CACHED_MANIFESTS.lock()
    {
        cache.retain(|entry| entry.path != path);
        let mut retained: u64 = cache.iter().map(|entry| entry.manifest_size).sum();
        while cache.len() >= MAX_CACHED_MANIFESTS || retained + length > MAX_CACHED_MANIFEST_BYTES {
            let expired = cache.pop_front().expect("cache exceeds budget");
            retained -= expired.manifest_size;
        }
        cache.push_back(CachedManifest {
            path,
            file_size: size,
            manifest_size: length,
            manifest: manifest.clone(),
        });
    }
    Ok((input, manifest))
}

fn validate_wasm_manifest(
    bytes: &[u8],
    payload_bytes: u64,
    binary_id: &str,
    index: u32,
    artifact_id: &str,
    semantic_format: &str,
) -> Result<Manifest> {
    ensure!(
        digest(bytes) == artifact_id,
        "WebAssembly artifact manifest digest mismatch"
    );
    let manifest: Manifest = serde_json::from_slice(bytes)?;
    let metadata = &manifest.metadata;
    ensure!(
        metadata.schema_version == SCHEMA_VERSION
            && metadata.semantic_format == semantic_format
            && match metadata.unmodeled_operator_count {
                Some(count) => {
                    semantic_format == PSEUDOCODE_FORMAT && count <= metadata.operator_count
                }
                None => semantic_format == SEMANTIC_FORMAT,
            }
            && metadata.binary_id == binary_id
            && metadata.index == index
            && metadata.operator_count <= MAX_OPERATORS
            && manifest.chunks.len() == metadata.operator_count.div_ceil(CHUNK_OPERATORS),
        "WebAssembly artifact manifest identity or format mismatch"
    );
    let mut end = 0_u64;
    for chunk in &manifest.chunks {
        ensure!(
            chunk.offset == end && (1..=MAX_CHUNK_BYTES).contains(&chunk.length),
            "invalid WebAssembly artifact chunk bounds"
        );
        end = end
            .checked_add(chunk.length)
            .context("WebAssembly artifact size overflow")?;
    }
    ensure!(
        end == payload_bytes,
        "invalid WebAssembly artifact payload size"
    );
    Ok(manifest)
}

enum ArtifactReader {
    File(BufReader<File>),
    Buffer(Cursor<Vec<u8>>),
}

impl Read for ArtifactReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::File(file) => file.read(buf),
            Self::Buffer(cursor) => cursor.read(buf),
        }
    }
}

impl Seek for ArtifactReader {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        match self {
            Self::File(file) => file.seek(pos),
            Self::Buffer(cursor) => cursor.seek(pos),
        }
    }
}

fn is_not_found(error: &anyhow::Error) -> bool {
    error.chain().any(|cause| {
        cause
            .downcast_ref::<io::Error>()
            .is_some_and(|e| e.kind() == ErrorKind::NotFound)
    })
}

#[derive(Serialize, Deserialize)]
struct SharedPackIndex {
    blocks: Vec<SharedPackBlock>,
    entries: Vec<SharedPackEntry>,
}

#[derive(Serialize, Deserialize)]
struct SharedPackBlock {
    offset: u64,
    compressed_len: u64,
    uncompressed_len: u64,
    compressed_sha256: String,
}

#[derive(Serialize, Deserialize)]
struct SharedPackEntry {
    index: u32,
    artifact_id: String,
    block: usize,
    offset: usize,
    length: usize,
}

struct SharedPackRef {
    first_index: u32,
    last_index: u32,
    index_id: String,
    path: PathBuf,
}

fn shared_packs_dir(directory: &Path, create: bool) -> Result<Option<PathBuf>> {
    match checked_directory(directory, "wasm-sweep-packs", create) {
        Ok(path) => Ok(Some(path)),
        Err(error) if !create && is_not_found(&error) => Ok(None),
        Err(error) => Err(error),
    }
}

fn shared_packs(root: &Path, directory: &Path) -> Result<Vec<SharedPackRef>> {
    let Some(dir) = shared_packs_dir(directory, false)? else {
        return Ok(Vec::new());
    };
    trust::admit_local_cached_directory(root, &dir)?;
    let mut packs = Vec::new();
    for entry in fs::read_dir(&dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        let Some(rest) = name.strip_prefix("wasm-sweep-pack-") else {
            continue;
        };
        let Some(rest) = rest.strip_suffix(".wasmpack") else {
            bail!("invalid WebAssembly shared-pack filename");
        };
        let mut parts = rest.split('-');
        let (Some(first), Some(last), Some(id), None) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            bail!("invalid WebAssembly shared-pack filename");
        };
        validate_binary_id(id)?;
        let first_index: u32 = first.parse()?;
        let last_index: u32 = last.parse()?;
        ensure!(
            first_index <= last_index,
            "invalid WebAssembly shared-pack range"
        );
        packs.push(SharedPackRef {
            first_index,
            last_index,
            index_id: id.to_owned(),
            path: entry.path(),
        });
        ensure!(
            packs.len() <= MAX_SHARED_PACKS,
            "too many WebAssembly shared packs"
        );
    }
    packs.sort_unstable_by(|a, b| {
        a.first_index
            .cmp(&b.first_index)
            .then_with(|| a.path.cmp(&b.path))
    });
    Ok(packs)
}

fn read_pack_index(root: &Path, pack: &SharedPackRef) -> Result<(File, SharedPackIndex)> {
    let meta = fs::symlink_metadata(&pack.path)?;
    ensure!(
        !is_redirect(&meta) && meta.is_file(),
        "WebAssembly shared pack is redirected or is not a file"
    );
    let mut file = File::open(&pack.path)?;
    trust::admit_local_cached_file(root, &pack.path, &file)?;
    let (data_bytes, encoded_index) =
        semantic_pack::read_manifest(&mut file, MAX_PACK_INDEX_BYTES)?;
    ensure!(
        digest(&encoded_index) == pack.index_id,
        "WebAssembly shared-pack index digest mismatch"
    );
    let pack_index: SharedPackIndex = serde_json::from_slice(&encoded_index)?;
    ensure!(
        !pack_index.blocks.is_empty()
            && pack_index.blocks.len() <= MAX_PACK_FUNCTIONS
            && !pack_index.entries.is_empty()
            && pack_index.entries.len() <= MAX_PACK_FUNCTIONS,
        "invalid WebAssembly shared-pack entry count"
    );
    for block in &pack_index.blocks {
        validate_binary_id(&block.compressed_sha256)?;
        ensure!(
            block
                .offset
                .checked_add(block.compressed_len)
                .is_some_and(|end| end <= data_bytes)
                && block.compressed_len <= MAX_BLOCK_COMPRESSED_BYTES
                && block.uncompressed_len <= MAX_BLOCK_UNCOMPRESSED_BYTES,
            "invalid WebAssembly shared-pack bounds"
        );
    }
    for entry in &pack_index.entries {
        validate_binary_id(&entry.artifact_id)?;
        let block = pack_index
            .blocks
            .get(entry.block)
            .context("invalid WebAssembly shared-pack block index")?;
        ensure!(
            entry
                .offset
                .checked_add(entry.length)
                .is_some_and(|end| end as u64 <= block.uncompressed_len),
            "invalid WebAssembly shared-pack bounds"
        );
    }
    Ok((file, pack_index))
}

fn inflate_pack_block(
    file: &mut File,
    pack_index: &SharedPackIndex,
    block_index: usize,
) -> Result<Vec<u8>> {
    let block = pack_index
        .blocks
        .get(block_index)
        .context("invalid WebAssembly shared-pack block index")?;
    ensure!(
        block.compressed_len <= MAX_BLOCK_COMPRESSED_BYTES,
        "WebAssembly shared-pack compressed block exceeds size bound"
    );
    let compressed_len = usize::try_from(block.compressed_len)
        .context("WebAssembly shared-pack compressed block size overflow")?;
    file.seek(SeekFrom::Start(block.offset))?;
    let mut compressed = Vec::new();
    compressed
        .try_reserve_exact(compressed_len)
        .context("allocating WebAssembly shared-pack block buffer")?;
    compressed.resize(compressed_len, 0);
    file.read_exact(&mut compressed)?;
    ensure!(
        digest(&compressed) == block.compressed_sha256,
        "WebAssembly shared-pack block digest mismatch"
    );
    let initial_cap = compressed_len.min(64 * 1024);
    let mut inflated = Vec::with_capacity(initial_cap);
    let mut decoder = DeflateDecoder::new(compressed.as_slice());
    let limit = block
        .uncompressed_len
        .min(MAX_BLOCK_UNCOMPRESSED_BYTES)
        .saturating_add(1);
    decoder.by_ref().take(limit).read_to_end(&mut inflated)?;
    ensure!(
        inflated.len() as u64 == block.uncompressed_len,
        "WebAssembly shared-pack inflated size mismatch"
    );
    Ok(inflated)
}

fn verify_shared_pack(root: &Path, pack: &SharedPackRef) -> Result<()> {
    let (mut file, pack_index) = read_pack_index(root, pack)?;
    for block in &pack_index.blocks {
        file.seek(SeekFrom::Start(block.offset))?;
        let mut reader = (&mut file).take(block.compressed_len);
        let mut hasher = Sha256::new();
        let read = copy_into_sha256(&mut reader, &mut hasher)?;
        ensure!(
            read == block.compressed_len
                && encode_sha256_hex(&hasher.finalize()) == block.compressed_sha256,
            "WebAssembly shared-pack block digest mismatch"
        );
    }
    Ok(())
}

fn open_shared_pseudocode_artifact(
    root: &Path,
    directory: &Path,
    binary_id: &str,
    index: u32,
    artifact_id: &str,
) -> Result<Option<(Vec<u8>, Manifest)>> {
    validate_binary_id(artifact_id).context("invalid WebAssembly artifact ID")?;
    let packs = shared_packs(root, directory)?;
    for pack in packs
        .iter()
        .filter(|pack| pack.first_index <= index && index <= pack.last_index)
    {
        let (mut file, pack_index) = read_pack_index(root, pack)?;
        let Some(entry) = pack_index
            .entries
            .iter()
            .find(|entry| entry.index == index && entry.artifact_id == artifact_id)
        else {
            continue;
        };
        let inflated = inflate_pack_block(&mut file, &pack_index, entry.block)?;
        let record = inflated[entry.offset..entry.offset + entry.length].to_vec();
        let size = record.len() as u64;
        ensure!(size >= TRAILER_BYTES, "WebAssembly artifact is truncated");
        let trailer = &record[(size - TRAILER_BYTES) as usize..];
        ensure!(
            &trailer[8..] == TRAILER_MAGIC,
            "invalid WebAssembly artifact trailer"
        );
        let manifest_len = u64::from_le_bytes(trailer[..8].try_into()?);
        ensure!(
            manifest_len != 0
                && manifest_len <= MAX_MANIFEST_BYTES
                && manifest_len <= size - TRAILER_BYTES,
            "invalid WebAssembly artifact manifest size"
        );
        let manifest_start = size - TRAILER_BYTES - manifest_len;
        let manifest_bytes = &record[manifest_start as usize..(size - TRAILER_BYTES) as usize];
        let manifest = validate_wasm_manifest(
            manifest_bytes,
            manifest_start,
            binary_id,
            index,
            artifact_id,
            PSEUDOCODE_FORMAT,
        )?;
        return Ok(Some((record, manifest)));
    }
    Ok(None)
}

fn encode_pseudocode_record(
    binary_id: &str,
    module_size: u64,
    index: u32,
    visit: impl FnOnce(
        &mut dyn FnMut(WasmPseudocodeLine) -> Result<()>,
    ) -> Result<wasm::WasmPseudocodeSummary>,
) -> Result<(WasmPseudocodeArtifact, Vec<u8>)> {
    let mut record = Vec::new();
    let mut chunks = Vec::new();
    let mut records = Vec::with_capacity(CHUNK_OPERATORS);
    let mut position = 0u64;
    let mut operator_count = 0usize;
    let result = visit(&mut |line| {
        records.push(line);
        operator_count += 1;
        if records.len() == CHUNK_OPERATORS {
            write_chunk(&mut record, &mut position, &mut chunks, &mut records)?;
        }
        Ok(())
    })?;
    write_chunk(&mut record, &mut position, &mut chunks, &mut records)?;
    let metadata = WasmArtifactMetadata {
        schema_version: SCHEMA_VERSION,
        semantic_format: PSEUDOCODE_FORMAT.to_owned(),
        binary_id: binary_id.to_owned(),
        index,
        status: result.status,
        diagnostic: result.diagnostic,
        module_size,
        function_body_validated: result.function_body_validated,
        operator_count,
        function: result.function,
        total_local_groups: result.total_local_groups,
        local_groups_preview: result.local_groups_preview,
        unmodeled_operator_count: Some(result.unmodeled_operator_count),
    };
    let manifest = Manifest { metadata, chunks };
    let encoded =
        encode(&manifest, MAX_MANIFEST_BYTES).context("encoding WebAssembly artifact manifest")?;
    let length = encoded.len() as u64;
    let artifact_id = digest(&encoded);
    record.extend_from_slice(&encoded);
    record.extend_from_slice(&length.to_le_bytes());
    record.extend_from_slice(TRAILER_MAGIC);
    Ok((
        WasmArtifact {
            artifact_id,
            metadata: manifest.metadata,
        },
        record,
    ))
}

fn publish_standalone_pseudocode_record(
    root: &Path,
    directory: &Path,
    binary_id: &str,
    index: u32,
    artifact_id: &str,
    record: &[u8],
) -> Result<()> {
    let staging = Materialization::new(root)?;
    let temporary = staging.directory().join(format!("artifact-{index}"));
    let mut output = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&temporary)?;
    output.write_all(record)?;
    output.sync_all()?;
    drop(output);
    let destination = artifact_path(directory, index, artifact_id, PSEUDOCODE_FORMAT);
    match fs::hard_link(&temporary, &destination) {
        Ok(()) => {}
        Err(error) if error.kind() == ErrorKind::AlreadyExists => {
            open_artifact(root, binary_id, index, artifact_id, PSEUDOCODE_FORMAT)
                .context("checking concurrently published WebAssembly artifact")?;
        }
        Err(error) => return Err(error).context("publishing WebAssembly standalone artifact"),
    }
    #[cfg(unix)]
    if let Ok(dir_handle) = File::open(directory) {
        let _ = dir_handle.sync_all();
    }
    Ok(())
}

fn publish_shared_pack(
    root: &Path,
    directory: &Path,
    binary_id: &str,
    records: &[(u32, String, Vec<u8>)],
) -> Result<()> {
    publish_shared_pack_with_limit(
        root,
        directory,
        binary_id,
        records,
        MAX_BLOCK_UNCOMPRESSED_BYTES,
    )
}

fn publish_shared_pack_with_limit(
    root: &Path,
    directory: &Path,
    binary_id: &str,
    records: &[(u32, String, Vec<u8>)],
    max_block_bytes: u64,
) -> Result<()> {
    let mut packable: Vec<&(u32, String, Vec<u8>)> = Vec::with_capacity(records.len());
    for record in records {
        if record.2.len() as u64 > max_block_bytes {
            // An individual record larger than one deflate block budget falls
            // back to a standalone `.bin` artifact instead of publishing an
            // unreadable `.wasmpack`.
            publish_standalone_pseudocode_record(
                root, directory, binary_id, record.0, &record.1, &record.2,
            )?;
        } else {
            packable.push(record);
        }
    }
    if packable.is_empty() {
        return Ok(());
    }
    let Some(packs_dir) = shared_packs_dir(directory, true)? else {
        bail!("failed to create WebAssembly shared-pack directory");
    };
    let staging = Materialization::new(root)?;
    let temporary = staging.directory().join("wasm-pack");
    let mut output = BufWriter::with_capacity(
        64 * 1024,
        OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&temporary)?,
    );
    let mut blocks = Vec::with_capacity(packable.len().div_ceil(PACK_BLOCK_FUNCTIONS));
    let mut entries = Vec::with_capacity(packable.len());
    let mut first_index = u32::MAX;
    let mut last_index = 0u32;
    let mut file_offset = 0u64;
    let mut encoder = DeflateEncoder::new(Vec::new(), Compression::fast());
    let mut block_count = 0usize;
    let mut block_offset = 0usize;

    let flush_block = |encoder: DeflateEncoder<Vec<u8>>,
                       block_offset: usize,
                       output: &mut BufWriter<File>,
                       blocks: &mut Vec<SharedPackBlock>,
                       file_offset: &mut u64|
     -> Result<()> {
        let compressed = encoder.finish()?;
        let compressed_sha256 = digest(&compressed);
        output.write_all(&compressed)?;
        blocks.push(SharedPackBlock {
            offset: *file_offset,
            compressed_len: compressed.len() as u64,
            uncompressed_len: block_offset as u64,
            compressed_sha256,
        });
        *file_offset += compressed.len() as u64;
        Ok(())
    };

    for (index, artifact_id, uncompressed) in packable {
        if block_count > 0
            && (block_count == PACK_BLOCK_FUNCTIONS
                || (block_offset as u64).saturating_add(uncompressed.len() as u64)
                    > max_block_bytes)
        {
            let finished = std::mem::replace(
                &mut encoder,
                DeflateEncoder::new(Vec::new(), Compression::fast()),
            );
            flush_block(
                finished,
                block_offset,
                &mut output,
                &mut blocks,
                &mut file_offset,
            )?;
            block_count = 0;
            block_offset = 0;
        }
        let block_index = blocks.len();
        first_index = first_index.min(*index);
        last_index = last_index.max(*index);
        encoder.write_all(uncompressed)?;
        entries.push(SharedPackEntry {
            index: *index,
            artifact_id: artifact_id.clone(),
            block: block_index,
            offset: block_offset,
            length: uncompressed.len(),
        });
        block_offset += uncompressed.len();
        block_count += 1;
    }
    if block_count > 0 {
        flush_block(
            encoder,
            block_offset,
            &mut output,
            &mut blocks,
            &mut file_offset,
        )?;
    }

    let index = SharedPackIndex { blocks, entries };
    let encoded_index = serde_json::to_vec(&index)?;
    ensure!(
        encoded_index.len() as u64 <= MAX_PACK_INDEX_BYTES,
        "WebAssembly shared-pack index exceeds its size limit"
    );
    let index_id = digest(&encoded_index);
    semantic_pack::append_manifest(&mut output, file_offset, &encoded_index)?;
    output.flush()?;
    output.get_ref().sync_all()?;
    drop(output);

    let dest = packs_dir.join(format!(
        "wasm-sweep-pack-{first_index}-{last_index}-{index_id}.wasmpack"
    ));
    match fs::hard_link(&temporary, &dest) {
        Ok(()) => {}
        Err(error) if error.kind() == ErrorKind::AlreadyExists => {
            let existing = SharedPackRef {
                first_index,
                last_index,
                index_id,
                path: dest,
            };
            verify_shared_pack(root, &existing)
                .context("verifying existing WebAssembly shared pack after AlreadyExists")?;
        }
        Err(error) => return Err(error).context("publishing WebAssembly shared pack"),
    }
    if let Ok(dir_handle) = File::open(&packs_dir) {
        let _ = dir_handle.sync_all();
    }
    Ok(())
}

fn artifact_path(
    directory: &Path,
    index: u32,
    artifact_id: &str,
    semantic_format: &str,
) -> PathBuf {
    let prefix = if semantic_format == PSEUDOCODE_FORMAT {
        "wasm-pseudocode-function"
    } else {
        "wasm-function"
    };
    directory.join(format!("{prefix}-{index}-{artifact_id}.bin"))
}

#[cfg(test)]
mod tests {
    use super::*;

    // A module with one () -> () function and 150 nop instructions.
    fn module() -> Vec<u8> {
        let mut bytes = vec![
            0, 97, 115, 109, 1, 0, 0, 0, // module header
            1, 4, 1, 0x60, 0, 0, // function type
            3, 2, 1, 0, // function declaration
            10, 155, 1, 1, 152, 1, 0, // code section and body headers
        ];
        bytes.extend(std::iter::repeat_n(0x01, 150));
        bytes.push(0x0b);
        bytes
    }

    #[test]
    fn pinned_artifact_pages_across_chunks_and_detects_damage() -> Result<()> {
        let root = crate::store::trust::tests::scratch("wasm-store");
        let staging = Materialization::new(&root)?;
        let root = staging.directory();
        let path = root.join("module.wasm");
        let bytes = module();
        fs::write(&path, &bytes)?;
        let artifact = build(&path, root, 0)?;
        assert!(artifact.metadata.function_body_validated, "{artifact:?}");
        assert_eq!(artifact.metadata.operator_count, 151);
        assert_eq!(
            artifact.artifact_id,
            "5175ef77efd018992eb510355316604fb4c2b63dfecd13ac7751008525b5db8b"
        );
        assert_eq!(artifact.artifact_id, build(&path, root, 0)?.artifact_id);

        let binary_id = &artifact.metadata.binary_id;
        let artifact_id = &artifact.artifact_id;
        let directory = object_directory(root, binary_id, false)?;
        // Paging only depends on the pinned artifact, even when the module is unavailable.
        fs::remove_file(&path)?;
        let input = directory.join("input.bin");
        #[cfg(windows)]
        {
            // Windows requires writable attributes when deleting test files.
            let mut permissions = input.metadata()?.permissions();
            permissions.set_readonly(false);
            fs::set_permissions(&input, permissions)?;
        }
        fs::rename(&input, input.with_extension("away"))?;
        let page = page(root, binary_id, 0, artifact_id, 61, 66)?;
        assert_eq!(page.next_offset, Some(127));
        assert_eq!(page.operators.len(), 66);
        assert_eq!(page.operators[0].index, 61);
        assert_eq!(page.operators[65].index, 126);
        for record in &page.operators {
            assert_eq!(record.source.byte_size, 1);
            assert_eq!(bytes[record.source.byte_offset as usize], 0x01);
        }
        let mut artifact_file = OpenOptions::new().write(true).open(artifact_path(
            &directory,
            0,
            artifact_id,
            SEMANTIC_FORMAT,
        ))?;
        let original_stamp = artifact_file.metadata()?.modified()?;
        artifact_file.write_all(b"!")?;
        // Exercise a cache hit from an unchanged file stamp. Each requested
        // chunk must still be independently authenticated.
        artifact_file.set_times(fs::FileTimes::new().set_modified(original_stamp))?;
        assert!(super::page(root, binary_id, 0, artifact_id, 0, 1).is_err());
        assert_eq!(
            super::page(root, binary_id, 0, artifact_id, 128, 100)?.next_offset,
            None
        );

        // Corrupt the manifest while keeping the same file size and mtime.
        // The previously readable last page must now report the damage.
        artifact_file.seek(SeekFrom::End(-(TRAILER_BYTES as i64) - 1))?;
        artifact_file.write_all(b"!")?;
        artifact_file.set_times(fs::FileTimes::new().set_modified(original_stamp))?;
        let error = super::page(root, binary_id, 0, artifact_id, 128, 100).unwrap_err();
        assert!(error.to_string().contains("manifest digest mismatch"));

        assert!(super::page(root, binary_id, 1, artifact_id, 0, 1).is_err());
        Ok(())
    }

    #[test]
    fn failed_body_retains_validated_prefix_with_a_diagnostic() -> Result<()> {
        let root = crate::store::trust::tests::scratch("wasm-store");
        let staging = Materialization::new(&root)?;
        let root = staging.directory();
        let path = root.join("malformed.wasm");
        let mut bytes = module();
        bytes[95] = 0xff;
        fs::write(&path, bytes)?;
        let artifact = build(&path, root, 0)?;
        assert_eq!(artifact.metadata.status, WasmStatus::Failed);
        assert!(!artifact.metadata.function_body_validated);
        assert_eq!(artifact.metadata.operator_count, 70);
        assert_eq!(artifact.metadata.diagnostic.unwrap().byte_offset, Some(95));

        let binary_id = &artifact.metadata.binary_id;
        let snapshot = crate::store::open_snapshot(root, binary_id)?;
        let pseudocode = build_pseudocode_with_snapshot(root, binary_id, 0, &snapshot)?;
        assert_eq!(pseudocode.metadata.status, WasmStatus::Failed);
        assert!(!pseudocode.metadata.function_body_validated);
        assert_eq!(pseudocode.metadata.operator_count, 70);
        assert_eq!(
            pseudocode.metadata.diagnostic.unwrap().byte_offset,
            Some(95)
        );
        let page = pseudocode_page(root, binary_id, 0, &pseudocode.artifact_id, 68, 100)?;
        assert_eq!(page.lines.len(), 2);
        assert_eq!(page.lines[1].operator_index, 69);
        assert_eq!(page.next_offset, None);
        Ok(())
    }

    #[test]
    fn pseudocode_pages_survive_input_removal_and_authenticate_each_chunk() -> Result<()> {
        let root = crate::store::trust::tests::scratch("wasm-store");
        let staging = Materialization::new(&root)?;
        let root = staging.directory();
        let path = root.join("module.wasm");
        fs::write(&path, module())?;
        let snapshot = snapshot_input(&path, root, crate::store::default_max_input_bytes())?;
        let binary_id = &snapshot.binary_id;
        let (artifact, duplicate) = std::thread::scope(|scope| {
            let build = || build_pseudocode_with_snapshot(root, binary_id, 0, &snapshot.path);
            let first = scope.spawn(build);
            let second = scope.spawn(build);
            (first.join().unwrap(), second.join().unwrap())
        });
        let artifact = artifact?;
        let artifact_id = &artifact.artifact_id;
        assert_eq!(*artifact_id, duplicate?.artifact_id);
        assert!(artifact.metadata.function_body_validated);
        assert_eq!(artifact.metadata.operator_count, 151);
        let directory = object_directory(root, binary_id, false)?;
        let pseudocode_path = artifact_path(&directory, 0, artifact_id, PSEUDOCODE_FORMAT);
        assert!(page(root, binary_id, 0, artifact_id, 61, 66).is_err());
        fs::hard_link(
            &pseudocode_path,
            artifact_path(&directory, 0, artifact_id, SEMANTIC_FORMAT),
        )?;
        assert!(page(root, binary_id, 0, artifact_id, 61, 66).is_err());

        fs::remove_file(&path)?;
        #[cfg(windows)]
        {
            let mut permissions = snapshot.path.metadata()?.permissions();
            permissions.set_readonly(false);
            fs::set_permissions(&snapshot.path, permissions)?;
        }
        fs::rename(&snapshot.path, snapshot.path.with_extension("away"))?;
        let page = pseudocode_page(root, binary_id, 0, artifact_id, 61, 66)?;
        assert_eq!(page.next_offset, Some(127));
        assert_eq!(page.lines.len(), 66);
        assert_eq!(page.lines[0].operator_index, 61);
        assert_eq!(page.lines[65].operator_index, 126);
        assert_eq!(page.lines[0].bytes.as_deref(), Some("01"));
        assert!(pseudocode_page(root, binary_id, 1, artifact_id, 61, 66).is_err());

        let mut file = OpenOptions::new().write(true).open(pseudocode_path)?;
        file.write_all(b"!")?;
        assert!(pseudocode_page(root, binary_id, 0, artifact_id, 0, 1).is_err());
        let last_page = pseudocode_page(root, binary_id, 0, artifact_id, 128, 100)?;
        assert_eq!(last_page.lines.len(), 23);
        assert_eq!(last_page.next_offset, None);
        Ok(())
    }

    #[test]
    fn shared_pack_splits_blocks_by_byte_budget_and_falls_back_oversized_records() -> Result<()> {
        let root = crate::store::trust::tests::scratch("wasm-pack-budget");
        let staging = Materialization::new(&root)?;
        let root = staging.directory();
        let path = root.join("module.wasm");
        fs::write(&path, module())?;
        let snapshot = snapshot_input(&path, root, crate::store::default_max_input_bytes())?;
        let binary_id = &snapshot.binary_id;
        let directory = object_directory(root, binary_id, false)?;

        let make_record = |index: u32, text_len: usize| -> Result<(u32, String, Vec<u8>)> {
            let (artifact, record) = encode_pseudocode_record(binary_id, 16, index, |emit| {
                emit(WasmPseudocodeLine {
                    operator_index: 0,
                    source: wasm::WasmSpan {
                        byte_offset: 0,
                        byte_size: 1,
                    },
                    bytes: Some("01".into()),
                    indent: 0,
                    text: "x".repeat(text_len),
                    modeled: true,
                })?;
                Ok(wasm::WasmPseudocodeSummary {
                    status: WasmStatus::Complete,
                    diagnostic: None,
                    function_body_validated: true,
                    function: None,
                    total_local_groups: 0,
                    local_groups_preview: Vec::new(),
                    unmodeled_operator_count: 0,
                })
            })?;
            Ok((index, artifact.artifact_id, record))
        };

        let mut records = Vec::new();
        for idx in 0..5 {
            records.push(make_record(idx, 300)?);
        }
        let oversized = make_record(5, 3000)?;
        let small_len = records[0].2.len() as u64;
        let block_budget = small_len * 2 + 16;
        assert!(oversized.2.len() as u64 > block_budget);
        records.push(oversized);

        publish_shared_pack_with_limit(root, &directory, binary_id, &records, block_budget)?;

        let packs = shared_packs(root, &directory)?;
        assert_eq!(packs.len(), 1);
        let (_, pack_index) = read_pack_index(root, &packs[0])?;
        assert_eq!(pack_index.entries.len(), 5);
        assert!(
            pack_index.blocks.len() >= 3,
            "expected byte budget to split 5 records into at least 3 deflate blocks, got {}",
            pack_index.blocks.len()
        );
        assert!(
            pack_index
                .blocks
                .iter()
                .all(|b| b.uncompressed_len <= block_budget)
        );
        assert!(
            artifact_path(&directory, records[5].0, &records[5].1, PSEUDOCODE_FORMAT).is_file()
        );

        for (index, artifact_id, _) in &records {
            let p = pseudocode_page(root, binary_id, *index, artifact_id, 0, 4)?;
            assert_eq!(p.lines.len(), 1);
        }

        // AlreadyExists on an intact pack must succeed.
        publish_shared_pack_with_limit(root, &directory, binary_id, &records[..5], block_budget)?;

        // AlreadyExists on a corrupted pack must fail verification.
        let mut pack_bytes = fs::read(&packs[0].path)?;
        pack_bytes[0] ^= 0xff;
        fs::write(&packs[0].path, pack_bytes)?;
        let err = publish_shared_pack_with_limit(
            root,
            &directory,
            binary_id,
            &records[..5],
            block_budget,
        )
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("block digest mismatch"),
            "{err:#}"
        );
        Ok(())
    }

    #[test]
    fn shared_pack_rejects_forged_128mib_uncompressed_len_without_prealloc() -> Result<()> {
        let root = crate::store::trust::tests::scratch("wasm-pack-forged");
        let staging = Materialization::new(&root)?;
        let root = staging.directory();
        let path = root.join("module.wasm");
        fs::write(&path, module())?;
        let snapshot = snapshot_input(&path, root, crate::store::default_max_input_bytes())?;
        let binary_id = &snapshot.binary_id;
        let directory = object_directory(root, binary_id, false)?;
        let packs_dir = shared_packs_dir(&directory, true)?.expect("packs dir");

        let mut enc = DeflateEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(b"tinydata")?;
        let compressed = enc.finish()?;
        let pack_index = SharedPackIndex {
            blocks: vec![SharedPackBlock {
                offset: 0,
                compressed_len: compressed.len() as u64,
                uncompressed_len: MAX_BLOCK_UNCOMPRESSED_BYTES,
                compressed_sha256: digest(&compressed),
            }],
            entries: vec![SharedPackEntry {
                index: 0,
                artifact_id: digest(b"fake"),
                block: 0,
                offset: 0,
                length: 8,
            }],
        };
        let encoded_index = serde_json::to_vec(&pack_index)?;
        let index_id = digest(&encoded_index);
        let mut pack_bytes = compressed.clone();
        semantic_pack::append_manifest(&mut pack_bytes, compressed.len() as u64, &encoded_index)?;
        let pack_path = packs_dir.join(format!("wasm-sweep-pack-0-0-{index_id}.wasmpack"));
        fs::write(&pack_path, &pack_bytes)?;

        let pack_ref = SharedPackRef {
            first_index: 0,
            last_index: 0,
            index_id,
            path: pack_path,
        };
        let (mut file, parsed_index) = read_pack_index(root, &pack_ref)?;
        let err = inflate_pack_block(&mut file, &parsed_index, 0).unwrap_err();
        assert!(
            err.to_string().contains("inflated size mismatch"),
            "{err:#}"
        );
        Ok(())
    }

    #[test]
    fn shared_pack_rejects_oversized_compressed_len_before_allocation() -> Result<()> {
        let root = crate::store::trust::tests::scratch("wasm-pack-oversized-comp");
        let staging = Materialization::new(&root)?;
        let root = staging.directory();
        let path = root.join("module.wasm");
        fs::write(&path, module())?;
        let snapshot = snapshot_input(&path, root, crate::store::default_max_input_bytes())?;
        let binary_id = &snapshot.binary_id;
        let directory = object_directory(root, binary_id, false)?;
        let packs_dir = shared_packs_dir(&directory, true)?.expect("packs dir");

        let oversized_len = MAX_BLOCK_COMPRESSED_BYTES + 1;
        let pack_index = SharedPackIndex {
            blocks: vec![SharedPackBlock {
                offset: 0,
                compressed_len: oversized_len,
                uncompressed_len: 8,
                compressed_sha256: digest(b"unused"),
            }],
            entries: vec![SharedPackEntry {
                index: 0,
                artifact_id: digest(b"fake"),
                block: 0,
                offset: 0,
                length: 8,
            }],
        };
        let encoded_index = serde_json::to_vec(&pack_index)?;
        let index_id = digest(&encoded_index);
        let pack_path = packs_dir.join(format!("wasm-sweep-pack-0-0-{index_id}.wasmpack"));
        let mut file = File::create(&pack_path)?;
        file.seek(SeekFrom::Start(oversized_len))?;
        let mut trailer = Vec::new();
        semantic_pack::append_manifest(&mut trailer, oversized_len, &encoded_index)?;
        file.write_all(&trailer)?;
        file.sync_all()?;
        drop(file);

        let pack_ref = SharedPackRef {
            first_index: 0,
            last_index: 0,
            index_id,
            path: pack_path,
        };
        let err = read_pack_index(root, &pack_ref)
            .err()
            .context("expected oversized compressed_len rejection")?;
        assert!(
            format!("{err:#}").contains("invalid WebAssembly shared-pack bounds"),
            "{err:#}"
        );
        Ok(())
    }
}
