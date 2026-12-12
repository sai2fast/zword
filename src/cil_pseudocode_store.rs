//! Content-addressed CIL pseudocode for one MethodDef.

use std::{
    cell::{Cell, OnceCell, RefCell},
    fs::{self, File, OpenOptions},
    io::{self, BufWriter, Cursor, ErrorKind, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, bail, ensure};
use flate2::{Compression, read::DeflateDecoder, write::DeflateEncoder};
use serde::{Deserialize, Serialize};
use sha2_fast::{Digest, Sha256};

pub use crate::cil_pseudocode::CilPseudocodeLine;

use crate::{
    cil_pseudocode,
    cil_store::checked_file,
    clr::{self, CilStackSignature, ClrMethod, PseudocodeInput},
    fast_hash::{copy_into_sha256, encode_sha256_hex, sha256_hex as digest},
    semantic_pack,
    store::{
        Materialization, default_max_input_bytes, object_directory, trust, validate_binary_id,
    },
    sweep_results::{Isolated, checked_directory, isolate, isolate_member},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Profile {
    V1,
    V2,
    V3,
    V4,
}

impl Profile {
    pub(crate) const CURRENT: Self = Self::V4;

    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::V1 => "cil_pseudocode-v1",
            Self::V2 => "cil_pseudocode-v2",
            Self::V3 => "cil_pseudocode-v3",
            Self::V4 => "cil_pseudocode-v4",
        }
    }

    pub(crate) fn from_name(name: &str) -> Result<Self> {
        [Self::V1, Self::V2, Self::V3, Self::V4]
            .into_iter()
            .find(|profile| profile.name() == name)
            .context("unsupported CIL sweep profile")
    }

    pub(crate) fn schema_version(self) -> u32 {
        match self {
            Self::V1 => 1,
            Self::V2 => 2,
            Self::V3 => 3,
            Self::V4 => 4,
        }
    }

    fn coverage(self) -> &'static str {
        match self {
            Self::V1 => "inferred instruction-level CIL pseudocode v1 with bounded stack analysis",
            Self::V2 => "inferred instruction-level CIL pseudocode v2 with bounded stack analysis",
            Self::V3 => "inferred instruction-level CIL pseudocode v3 with bounded stack analysis",
            Self::V4 => {
                "inferred instruction-level CIL pseudocode v4 with bounded stack analysis and metadata symbol names"
            }
        }
    }

    fn stem(self, token: u32) -> String {
        format!("cil-pseudocode-v{}-{token:08x}", self.schema_version())
    }
}

const SEMANTIC_FORMAT: &str = "cil_pseudocode";
const MAX_INPUT_BYTES: u64 = 64 * 1024 * 1024;
const MAX_BODY_BYTES: usize = 1024 * 1024;
const MAX_LINES: usize = 16_384;
const MAX_ROW_BYTES: usize = 8 * 1024;
const MAX_MANIFEST_BYTES: u64 = 4 * 1024 * 1024;
const MAX_BATCH_METHODS: usize = 256;
const MAX_SHARED_PACKS: usize = 65_536;
const MAX_PACK_INDEX_BYTES: u64 = 128 * 1024;
const PACK_BLOCK_METHODS: usize = 32;
const MAX_BLOCK_UNCOMPRESSED_BYTES: u64 = 64 * 1024 * 1024;
const MAX_BLOCK_COMPRESSED_BYTES: u64 =
    MAX_BLOCK_UNCOMPRESSED_BYTES + MAX_BLOCK_UNCOMPRESSED_BYTES / 1024 + 64;
pub const MAX_PAGE: usize = 64;
/// Maximum encoded size of the page's line array.
pub const MAX_PAGE_BYTES: usize = 32 * 1024;

#[derive(Debug, Serialize)]
pub struct CilPseudocodeArtifact {
    pub artifact_id: String,
    #[serde(flatten)]
    pub metadata: CilPseudocodeMetadata,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct CilPseudocodeMetadata {
    pub schema_version: u32,
    pub semantic_format: String,
    pub binary_id: String,
    pub token: u32,
    pub input_size: u64,
    pub status: String,
    pub coverage: String,
    pub diagnostics: Vec<String>,
    pub source: Option<CilPseudocodeSource>,
    pub decoded_bytes: usize,
    pub line_count: usize,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct CilPseudocodeSource {
    pub method_name: Option<String>,
    pub method_rva: u32,
    pub method_file_offset: Option<usize>,
    pub body_status: String,
    pub code_file_offset: Option<usize>,
    pub code_size: Option<usize>,
    pub max_stack: Option<u16>,
    pub initializes_locals: Option<bool>,
    pub stack_shape: Option<CilPseudocodeStackShape>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct CilPseudocodeStackShape {
    pub argument_count: usize,
    pub local_count: usize,
    pub return_slots: usize,
}

impl CilPseudocodeSource {
    fn from_method(method: &ClrMethod, signature: Option<CilStackSignature>) -> Self {
        let body = method.body.as_ref();
        Self {
            method_name: method.name.clone(),
            method_rva: method.rva,
            method_file_offset: method.file_offset,
            body_status: method.body_status.to_owned(),
            code_file_offset: body.map(|body| body.code_file_offset),
            code_size: body.map(|body| body.code_size),
            max_stack: body.map(|body| body.max_stack),
            initializes_locals: body.map(|body| body.initializes_locals),
            stack_shape: signature.map(|signature| CilPseudocodeStackShape {
                argument_count: signature.argument_count,
                local_count: signature.local_count,
                return_slots: signature.return_slots,
            }),
        }
    }
}

#[derive(Debug, Serialize)]
pub struct CilPseudocodePage {
    pub artifact: CilPseudocodeArtifact,
    pub lines: Vec<CilPseudocodeLine>,
    /// Zero-based ordinal in the persisted instruction listing.
    pub offset: usize,
    pub limit: usize,
    pub next_offset: Option<usize>,
}

#[derive(Serialize, Deserialize)]
struct Manifest {
    metadata: CilPseudocodeMetadata,
    chunks: Vec<Chunk>,
}

#[derive(Serialize, Deserialize)]
struct Chunk {
    first_row: usize,
    row_count: usize,
    offset: u64,
    length: u64,
    sha256: String,
}

/// Render and publish from a verified snapshot. The completed pack is reusable
/// by concurrent writers and page readers after the original input is removed.
pub fn build_with_snapshot(
    root: &Path,
    binary_id: &str,
    token: u32,
    path: &Path,
) -> Result<CilPseudocodeArtifact> {
    validate_binary_id(binary_id)?;
    let directory = object_directory(root, binary_id, false)?;
    build_method(
        root,
        &directory,
        binary_id,
        token,
        Profile::CURRENT,
        |metadata| {
            let snapshot = VerifiedSnapshot::read(&directory, binary_id, path, true)?;
            Ok(snapshot.render(metadata, &OnceCell::new(), Profile::CURRENT))
        },
    )
}

pub(crate) fn sweep_inventory_with_snapshot(
    root: &Path,
    binary_id: &str,
    path: &Path,
) -> Result<usize> {
    validate_binary_id(binary_id)?;
    let directory = object_directory(root, binary_id, false)?;
    let snapshot = VerifiedSnapshot::read(&directory, binary_id, path, false)?;
    let bytes = snapshot
        .bytes
        .as_deref()
        .context("CIL sweep requires a loaded snapshot")?;
    clr::method_count(bytes).map_err(|error| {
        if clr::error_status(&error) == "unsupported" {
            io::Error::new(ErrorKind::Unsupported, error.to_string()).into()
        } else {
            error
        }
    })
}

pub(crate) fn build_pseudocode_batch_with_snapshot(
    root: &Path,
    binary_id: &str,
    tokens: &[u32],
    path: &Path,
    profile: Profile,
) -> Result<Vec<Isolated<Result<CilPseudocodeArtifact>>>> {
    ensure!(
        tokens.len() <= MAX_BATCH_METHODS,
        "CIL pseudocode batch exceeds the {MAX_BATCH_METHODS} method limit"
    );
    validate_binary_id(binary_id)?;
    let directory = object_directory(root, binary_id, false)?;
    let packs = shared_packs(root, &directory, profile)?;
    let cached = try_open_cached_batch(root, &directory, &packs, binary_id, tokens, profile)?;
    if cached.iter().all(Option::is_some) {
        return Ok(cached
            .into_iter()
            .map(|hit| Isolated::Built(Ok(hit.expect("all cached"))))
            .collect());
    }
    // Load and parse the assembly at most once for the batch. A transient
    // snapshot error leaves the entire slice retryable.
    let snapshot = VerifiedSnapshot::read(&directory, binary_id, path, false)?;
    build_misses_into_pack(
        root, &directory, binary_id, tokens, cached, &snapshot, None, profile,
    )
}

/// Verified CIL snapshot kept alive across worker threads during a full sweep.
pub(crate) struct SharedCilInput {
    snapshot: VerifiedSnapshot,
    initial_packs: Vec<SharedPackRef>,
}

impl SharedCilInput {
    pub(crate) fn open(
        root: &Path,
        binary_id: &str,
        path: &Path,
        profile: Profile,
    ) -> Result<Self> {
        validate_binary_id(binary_id)?;
        let directory = object_directory(root, binary_id, false)?;
        let snapshot = VerifiedSnapshot::read(&directory, binary_id, path, false)?;
        let initial_packs = shared_packs(root, &directory, profile)?;
        Ok(Self {
            snapshot,
            initial_packs,
        })
    }

    pub(crate) fn parse_metadata(&self) -> Isolated<Option<Result<PseudocodeInput<'_>>>> {
        isolate_member(|| self.snapshot.bytes.as_deref().map(PseudocodeInput::parse))
    }

    pub(crate) fn build_chunk(
        &self,
        root: &Path,
        binary_id: &str,
        tokens: &[u32],
        parsed: &Isolated<Option<Result<PseudocodeInput<'_>>>>,
        profile: Profile,
    ) -> Result<Vec<Isolated<Result<CilPseudocodeArtifact>>>> {
        ensure!(
            tokens.len() <= MAX_BATCH_METHODS,
            "CIL pseudocode batch exceeds the {MAX_BATCH_METHODS} method limit"
        );
        validate_binary_id(binary_id)?;
        let directory = object_directory(root, binary_id, false)?;
        let cached = try_open_cached_batch(
            root,
            &directory,
            &self.initial_packs,
            binary_id,
            tokens,
            profile,
        )?;
        if cached.iter().all(Option::is_some) {
            return Ok(cached
                .into_iter()
                .map(|hit| Isolated::Built(Ok(hit.expect("all cached"))))
                .collect());
        }
        let pre_parsed = match parsed {
            Isolated::Built(parsed) => parsed.as_ref(),
            Isolated::Panicked(diagnostic) => {
                return Ok(cached
                    .into_iter()
                    .map(|hit| match hit {
                        Some(artifact) => Isolated::Built(Ok(artifact)),
                        None => Isolated::Panicked(diagnostic.clone()),
                    })
                    .collect());
            }
        };
        build_misses_into_pack(
            root,
            &directory,
            binary_id,
            tokens,
            cached,
            &self.snapshot,
            pre_parsed,
            profile,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn build_misses_into_pack(
    root: &Path,
    directory: &Path,
    binary_id: &str,
    tokens: &[u32],
    cached: Vec<Option<CilPseudocodeArtifact>>,
    snapshot: &VerifiedSnapshot,
    pre_parsed: Option<&Result<PseudocodeInput<'_>>>,
    profile: Profile,
) -> Result<Vec<Isolated<Result<CilPseudocodeArtifact>>>> {
    let local_parsed = OnceCell::new();
    let shared_panic: RefCell<Option<String>> = RefCell::new(None);
    let mut results: Vec<Isolated<Result<CilPseudocodeArtifact>>> =
        Vec::with_capacity(tokens.len());
    let mut pack_records: Vec<(u32, String, Vec<u8>)> = Vec::new();
    for (&token, hit) in tokens.iter().zip(cached) {
        if let Some(artifact) = hit {
            results.push(Isolated::Built(Ok(artifact)));
            continue;
        }
        let repeated = Cell::new(false);
        let member = isolate_member(|| -> Result<(CilPseudocodeArtifact, Vec<u8>)> {
            let mut metadata = CilPseudocodeMetadata {
                schema_version: profile.schema_version(),
                semantic_format: SEMANTIC_FORMAT.to_owned(),
                binary_id: binary_id.to_owned(),
                token,
                input_size: 0,
                status: "unsupported".to_owned(),
                coverage: profile.coverage().to_owned(),
                diagnostics: Vec::new(),
                source: None,
                decoded_bytes: 0,
                line_count: 0,
            };
            let lines = if let Some(parsed) = pre_parsed {
                snapshot.render_with_parsed(&mut metadata, parsed, profile)
            } else {
                if snapshot.bytes.is_some() {
                    if shared_panic.borrow().is_none()
                        && let Err(diagnostic) = isolate(|| {
                            local_parsed.get_or_init(|| {
                                PseudocodeInput::parse(
                                    snapshot.bytes.as_deref().expect("bytes present"),
                                )
                            });
                        })
                    {
                        *shared_panic.borrow_mut() = Some(diagnostic);
                    }
                    if shared_panic.borrow().is_some() {
                        repeated.set(true);
                        bail!("CIL pseudocode shared input panicked");
                    }
                }
                snapshot.render(&mut metadata, &local_parsed, profile)
            };
            encode_method_record(metadata, &lines)
        });
        match member {
            Isolated::Built(_) if repeated.get() => results.push(Isolated::Panicked(
                shared_panic
                    .borrow()
                    .clone()
                    .expect("a repeated shared panic is recorded"),
            )),
            Isolated::Panicked(diagnostic) => results.push(Isolated::Panicked(diagnostic)),
            Isolated::Built(Err(error)) => results.push(Isolated::Built(Err(error))),
            Isolated::Built(Ok((artifact, uncompressed))) => {
                pack_records.push((token, artifact.artifact_id.clone(), uncompressed));
                results.push(Isolated::Built(Ok(artifact)));
            }
        }
    }
    if !pack_records.is_empty() {
        publish_shared_pack(root, directory, binary_id, profile, &pack_records)?;
    }
    Ok(results)
}

fn build_method(
    root: &Path,
    directory: &Path,
    binary_id: &str,
    token: u32,
    profile: Profile,
    analyze: impl FnOnce(&mut CilPseudocodeMetadata) -> Result<Vec<CilPseudocodeLine>>,
) -> Result<CilPseudocodeArtifact> {
    let stem = profile.stem(token);
    let lookup = directory.join(format!("{stem}.id"));
    let _lock = acquire_stem_lock(directory, &stem)?;
    match fs::symlink_metadata(&lookup) {
        Ok(_) => {
            let mut bytes = Vec::new();
            let lookup_file = checked_file(&lookup, OpenOptions::new().read(true))?;
            trust::admit_local_cached_file(root, &lookup, &lookup_file)?;
            lookup_file.take(65).read_to_end(&mut bytes)?;
            let artifact_id = String::from_utf8(bytes)?;
            let (_, manifest) =
                open_artifact(root, directory, binary_id, token, &artifact_id, profile)?;
            return Ok(CilPseudocodeArtifact {
                artifact_id,
                metadata: manifest.metadata,
            });
        }
        Err(error) if error.kind() == ErrorKind::NotFound => {}
        Err(error) => return Err(error).context("reading CIL pseudocode lookup"),
    }

    let mut metadata = CilPseudocodeMetadata {
        schema_version: profile.schema_version(),
        semantic_format: SEMANTIC_FORMAT.to_owned(),
        binary_id: binary_id.to_owned(),
        token,
        input_size: 0,
        status: "unsupported".to_owned(),
        coverage: profile.coverage().to_owned(),
        diagnostics: Vec::new(),
        source: None,
        decoded_bytes: 0,
        line_count: 0,
    };
    let lines = analyze(&mut metadata)?;
    publish(root, directory, &lookup, metadata, lines, profile)
}

struct VerifiedSnapshot {
    input_size: u64,
    bytes: Option<Vec<u8>>,
}

impl VerifiedSnapshot {
    fn read(directory: &Path, binary_id: &str, path: &Path, allow_large: bool) -> Result<Self> {
        let parent = path.parent().context("snapshot path has no parent")?;
        ensure!(
            parent.canonicalize()? == directory.canonicalize()?,
            "invalid CIL pseudocode snapshot path"
        );
        let input = checked_file(path, OpenOptions::new().read(true))?;
        let input_size = input.metadata()?.len();
        if !allow_large && input_size > MAX_INPUT_BYTES {
            return Err(io::Error::new(
                ErrorKind::Unsupported,
                "CIL assembly exceeds the 64 MiB pseudocode budget",
            )
            .into());
        }
        ensure!(
            input_size <= default_max_input_bytes(),
            "CIL pseudocode snapshot exceeds the store input limit"
        );
        if input_size > MAX_INPUT_BYTES {
            let mut reader = input.take(input_size + 1);
            let mut hasher = Sha256::new();
            copy_into_sha256(&mut reader, &mut hasher)?;
            ensure!(
                reader.limit() == 1 && encode_sha256_hex(&hasher.finalize()) == binary_id,
                "CIL pseudocode snapshot digest or size mismatch"
            );
            return Ok(Self {
                input_size,
                bytes: None,
            });
        }

        let mut bytes = Vec::with_capacity(input_size as usize);
        input.take(input_size + 1).read_to_end(&mut bytes)?;
        ensure!(
            bytes.len() as u64 == input_size && digest(&bytes) == binary_id,
            "CIL pseudocode snapshot digest or size mismatch"
        );
        Ok(Self {
            input_size,
            bytes: Some(bytes),
        })
    }

    fn render<'a>(
        &'a self,
        metadata: &mut CilPseudocodeMetadata,
        parsed: &OnceCell<Result<PseudocodeInput<'a>>>,
        profile: Profile,
    ) -> Vec<CilPseudocodeLine> {
        metadata.input_size = self.input_size;
        let Some(bytes) = self.bytes.as_deref() else {
            metadata
                .diagnostics
                .push("CIL input exceeds the 64 MiB pseudocode budget".into());
            return Vec::new();
        };
        let parsed = parsed.get_or_init(|| PseudocodeInput::parse(bytes));
        self.render_with_parsed(metadata, parsed, profile)
    }

    fn render_with_parsed(
        &self,
        metadata: &mut CilPseudocodeMetadata,
        parsed: &Result<PseudocodeInput<'_>>,
        profile: Profile,
    ) -> Vec<CilPseudocodeLine> {
        metadata.input_size = self.input_size;
        let Some(bytes) = self.bytes.as_deref() else {
            metadata
                .diagnostics
                .push("CIL input exceeds the 64 MiB pseudocode budget".into());
            return Vec::new();
        };
        match parsed {
            Ok(input) => match input.method(metadata.token) {
                Ok((method, signature)) => {
                    let context = (profile != Profile::V1).then_some(input);
                    return render(bytes, method, signature, metadata, context, profile);
                }
                Err(error) => record_error(metadata, &error),
            },
            Err(error) => record_error(metadata, error),
        }
        Vec::new()
    }
}

fn record_error(metadata: &mut CilPseudocodeMetadata, error: &anyhow::Error) {
    metadata.status = clr::error_status(error).to_owned();
    metadata.diagnostics.push(error.to_string());
}

fn render(
    bytes: &[u8],
    method: ClrMethod,
    signature: Option<CilStackSignature>,
    metadata: &mut CilPseudocodeMetadata,
    context: Option<&PseudocodeInput<'_>>,
    profile: Profile,
) -> Vec<CilPseudocodeLine> {
    metadata.source = Some(CilPseudocodeSource::from_method(&method, signature));
    if let Some(error) = method.body_error {
        metadata.diagnostics.push(error);
    }
    let Some(body) = method.body else {
        metadata.status = method.body_status.to_owned();
        if metadata.diagnostics.is_empty() {
            metadata
                .diagnostics
                .push(format!("MethodDef CIL body is {}", method.body_status));
        }
        return Vec::new();
    };
    if body.code_size > MAX_BODY_BYTES {
        metadata
            .diagnostics
            .push("CIL method body exceeds the 1 MiB pseudocode budget".into());
        return Vec::new();
    }
    let Some(code) = body
        .code_file_offset
        .checked_add(body.code_size)
        .and_then(|end| bytes.get(body.code_file_offset..end))
    else {
        metadata.status = "failed".to_owned();
        metadata
            .diagnostics
            .push("CIL code interval lies outside the snapshot".into());
        return Vec::new();
    };
    let analysis = cil_pseudocode::render(
        code,
        &body,
        signature,
        context,
        matches!(profile, Profile::V3 | Profile::V4),
        profile == Profile::V4,
    );
    metadata.status = analysis.status.to_string();
    if method.body_status == "partial" && metadata.status == "complete" {
        metadata.status = "partial".to_owned();
    }
    metadata.decoded_bytes = analysis.decoded_bytes;
    metadata.diagnostics.extend(analysis.diagnostics);
    analysis.lines
}

fn publish(
    root: &Path,
    directory: &Path,
    lookup: &Path,
    mut metadata: CilPseudocodeMetadata,
    lines: Vec<CilPseudocodeLine>,
    profile: Profile,
) -> Result<CilPseudocodeArtifact> {
    let staging = Materialization::new(root)?;
    let temporary = staging.directory().join("artifact");
    let mut output = BufWriter::new(
        OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&temporary)?,
    );
    let mut chunks = Vec::new();
    let mut payload_bytes = 0;
    let mut chunk = Vec::new();
    let mut row_count = 0;
    for line in &lines {
        let row = serde_json::to_vec(line)?;
        if metadata.line_count == MAX_LINES || row.len() > MAX_ROW_BYTES {
            if metadata.status == "complete" {
                metadata.status = "partial".to_owned();
            }
            metadata
                .diagnostics
                .insert(0, "CIL pseudocode persistence row budget reached".into());
            break;
        }
        if row_count == MAX_PAGE || chunk.len() + row.len() + 1 > MAX_PAGE_BYTES {
            chunks.push(write_chunk(
                &mut output,
                &chunk,
                payload_bytes,
                metadata.line_count - row_count,
                row_count,
            )?);
            payload_bytes += chunk.len() as u64;
            chunk.clear();
            row_count = 0;
        }
        chunk.extend_from_slice(&row);
        chunk.push(b'\n');
        row_count += 1;
        metadata.line_count += 1;
    }
    if row_count != 0 {
        chunks.push(write_chunk(
            &mut output,
            &chunk,
            payload_bytes,
            metadata.line_count - row_count,
            row_count,
        )?);
        payload_bytes += chunk.len() as u64;
    }
    if metadata.diagnostics.len() > 16 {
        metadata.diagnostics.truncate(15);
        metadata
            .diagnostics
            .push("Additional CIL pseudocode diagnostics omitted".into());
    }
    for diagnostic in &mut metadata.diagnostics {
        diagnostic.truncate(diagnostic.floor_char_boundary(512));
    }
    let manifest = Manifest { metadata, chunks };
    let encoded = serde_json::to_vec(&manifest)?;
    ensure!(
        encoded.len() as u64 <= MAX_MANIFEST_BYTES,
        "CIL pseudocode manifest exceeds its size limit"
    );
    let artifact_id = digest(&encoded);
    semantic_pack::append_manifest(&mut output, payload_bytes, &encoded)?;
    output.flush()?;
    output.get_ref().sync_all()?;
    drop(output);

    let metadata = manifest.metadata;
    let destination = artifact_path(directory, metadata.token, &artifact_id, profile);
    match fs::hard_link(&temporary, &destination) {
        Ok(()) => {}
        Err(error) if error.kind() == ErrorKind::AlreadyExists => {
            open_artifact(
                root,
                directory,
                &metadata.binary_id,
                metadata.token,
                &artifact_id,
                profile,
            )
            .context("checking existing CIL pseudocode artifact")?;
        }
        Err(error) => return Err(error).context("publishing CIL pseudocode artifact"),
    }
    let staged_id = staging.directory().join("id");
    let mut id_file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&staged_id)?;
    id_file.write_all(artifact_id.as_bytes())?;
    id_file.sync_all()?;
    drop(id_file);
    match fs::hard_link(&staged_id, lookup) {
        Ok(()) => {}
        Err(error) if error.kind() == ErrorKind::AlreadyExists => {
            verify_existing_lookup(
                root,
                directory,
                &metadata.binary_id,
                metadata.token,
                profile,
                lookup,
            )?;
        }
        Err(error) => return Err(error).context("publishing CIL pseudocode lookup"),
    }
    if let Ok(directory) = File::open(directory) {
        let _ = directory.sync_all();
    }
    Ok(CilPseudocodeArtifact {
        artifact_id,
        metadata,
    })
}

fn write_chunk(
    output: &mut impl Write,
    bytes: &[u8],
    offset: u64,
    first_row: usize,
    row_count: usize,
) -> Result<Chunk> {
    output.write_all(bytes)?;
    Ok(Chunk {
        first_row,
        row_count,
        offset,
        length: bytes.len() as u64,
        sha256: digest(bytes),
    })
}

pub fn page(
    root: &Path,
    binary_id: &str,
    token: u32,
    artifact_id: &str,
    offset: usize,
    limit: usize,
) -> Result<CilPseudocodePage> {
    ensure!(limit != 0, "CIL pseudocode page limit must be positive");
    validate_binary_id(binary_id)?;
    let directory = object_directory(root, binary_id, false)?;
    let mut opened = open_artifact(
        root,
        &directory,
        binary_id,
        token,
        artifact_id,
        Profile::CURRENT,
    )
    .map(|(file, manifest)| (ArtifactSource::File(file), manifest));
    for profile in [Profile::V3, Profile::V2, Profile::V1] {
        if !opened.as_ref().is_err_and(is_not_found) {
            break;
        }
        opened = open_artifact(root, &directory, binary_id, token, artifact_id, profile)
            .map(|(file, manifest)| (ArtifactSource::File(file), manifest));
    }
    if opened.as_ref().is_err_and(is_not_found) {
        for profile in [Profile::V4, Profile::V3, Profile::V2, Profile::V1] {
            if let Some(found) =
                open_shared_artifact(root, &directory, binary_id, token, artifact_id, profile)?
            {
                opened = Ok((ArtifactSource::Buffer(Cursor::new(found.0)), found.1));
                break;
            }
        }
    }
    let (mut input, manifest) = opened?;
    let limit = limit.min(MAX_PAGE);
    let end = offset
        .saturating_add(limit)
        .min(manifest.metadata.line_count);
    let mut lines = Vec::new();
    let mut encoded_bytes = 1;
    'chunks: for chunk in manifest
        .chunks
        .iter()
        .skip_while(|chunk| chunk.first_row + chunk.row_count <= offset)
    {
        if chunk.first_row >= end || offset >= end {
            break;
        }
        input.seek(SeekFrom::Start(chunk.offset))?;
        let mut encoded = vec![0; chunk.length as usize];
        input.read_exact(&mut encoded)?;
        ensure!(
            digest(&encoded) == chunk.sha256,
            "CIL pseudocode chunk digest mismatch"
        );
        let framed = encoded
            .strip_suffix(b"\n")
            .context("invalid CIL pseudocode chunk framing")?;
        let rows = framed.split(|byte| *byte == b'\n');
        ensure!(
            rows.clone().count() == chunk.row_count,
            "invalid CIL pseudocode chunk row count"
        );
        let start_row = offset.saturating_sub(chunk.first_row);
        let take_rows = end - chunk.first_row - start_row;
        for row in rows.skip(start_row).take(take_rows) {
            ensure!(
                (1..=MAX_ROW_BYTES).contains(&row.len()),
                "invalid CIL pseudocode row size"
            );
            encoded_bytes += row.len() + 1;
            if encoded_bytes > MAX_PAGE_BYTES {
                break 'chunks;
            }
            let line: CilPseudocodeLine = serde_json::from_slice(row)?;
            let code_file_offset = manifest
                .metadata
                .source
                .as_ref()
                .and_then(|source| source.code_file_offset)
                .context("CIL pseudocode rows have no source interval")?;
            ensure!(
                code_file_offset.checked_add(line.il_offset) == Some(line.file_offset)
                    && line.size != 0
                    && line
                        .il_offset
                        .checked_add(line.size)
                        .is_some_and(|end| end <= manifest.metadata.decoded_bytes),
                "invalid CIL pseudocode row coordinates"
            );
            lines.push(line);
        }
    }
    let next = offset.saturating_add(lines.len());
    let next_offset = (next < manifest.metadata.line_count).then_some(next);
    Ok(CilPseudocodePage {
        artifact: CilPseudocodeArtifact {
            artifact_id: artifact_id.to_owned(),
            metadata: manifest.metadata,
        },
        lines,
        offset,
        limit,
        next_offset,
    })
}

fn open_artifact(
    root: &Path,
    directory: &Path,
    binary_id: &str,
    token: u32,
    artifact_id: &str,
    profile: Profile,
) -> Result<(File, Manifest)> {
    validate_binary_id(artifact_id)?;
    let path = artifact_path(directory, token, artifact_id, profile);
    let mut input = checked_file(&path, OpenOptions::new().read(true))?;
    trust::admit_local_cached_file(root, &path, &input)?;
    let (payload_bytes, encoded) = semantic_pack::read_manifest(&mut input, MAX_MANIFEST_BYTES)?;
    let manifest = validate_manifest(
        &encoded,
        payload_bytes,
        binary_id,
        token,
        artifact_id,
        profile,
    )?;
    Ok((input, manifest))
}

fn validate_manifest(
    encoded: &[u8],
    payload_bytes: u64,
    binary_id: &str,
    token: u32,
    artifact_id: &str,
    profile: Profile,
) -> Result<Manifest> {
    ensure!(
        digest(encoded) == artifact_id,
        "CIL pseudocode manifest digest mismatch"
    );
    let manifest: Manifest = serde_json::from_slice(encoded)?;
    let metadata = &manifest.metadata;
    ensure!(
        metadata.schema_version == profile.schema_version()
            && metadata.semantic_format == SEMANTIC_FORMAT
            && metadata.coverage == profile.coverage()
            && metadata.binary_id == binary_id
            && metadata.token == token
            && matches!(
                metadata.status.as_str(),
                "complete" | "partial" | "unsupported" | "failed" | "absent"
            )
            && metadata.input_size <= default_max_input_bytes()
            && metadata.diagnostics.len() <= 16
            && metadata
                .diagnostics
                .iter()
                .all(|diagnostic| diagnostic.len() <= 512)
            && metadata.line_count <= MAX_LINES
            && metadata.line_count <= metadata.decoded_bytes,
        "invalid CIL pseudocode artifact metadata"
    );
    let interval = metadata
        .source
        .as_ref()
        .map(|source| (source.code_file_offset, source.code_size));
    match interval {
        Some((Some(start), Some(size))) => ensure!(
            start
                .checked_add(size)
                .is_some_and(|end| end as u64 <= metadata.input_size)
                && metadata.decoded_bytes <= size,
            "invalid CIL pseudocode source interval"
        ),
        None | Some((None, None)) => ensure!(
            metadata.decoded_bytes == 0,
            "CIL pseudocode has decoded bytes without a source interval"
        ),
        _ => anyhow::bail!("incomplete CIL pseudocode source interval"),
    }
    let mut expected_row = 0;
    let mut expected_offset = 0;
    for chunk in &manifest.chunks {
        validate_binary_id(&chunk.sha256)?;
        ensure!(
            chunk.first_row == expected_row
                && (1..=MAX_PAGE).contains(&chunk.row_count)
                && chunk.offset == expected_offset
                && (1..=MAX_PAGE_BYTES as u64).contains(&chunk.length),
            "invalid CIL pseudocode chunk bounds"
        );
        expected_row += chunk.row_count;
        expected_offset += chunk.length;
    }
    ensure!(
        expected_row == metadata.line_count && expected_offset == payload_bytes,
        "invalid CIL pseudocode payload size"
    );
    Ok(manifest)
}

enum ArtifactSource {
    File(File),
    Buffer(Cursor<Vec<u8>>),
}

impl Read for ArtifactSource {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::File(file) => file.read(buf),
            Self::Buffer(cursor) => cursor.read(buf),
        }
    }
}

impl Seek for ArtifactSource {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        match self {
            Self::File(file) => file.seek(pos),
            Self::Buffer(cursor) => cursor.seek(pos),
        }
    }
}

fn is_not_found(error: &anyhow::Error) -> bool {
    error
        .downcast_ref::<io::Error>()
        .is_some_and(|io_err| io_err.kind() == ErrorKind::NotFound)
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
    token: u32,
    artifact_id: String,
    block: usize,
    offset: usize,
    length: usize,
}

struct SharedPackRef {
    first_token: u32,
    last_token: u32,
    index_id: String,
    path: PathBuf,
}

fn shared_packs_dir(directory: &Path, profile: Profile, create: bool) -> Result<Option<PathBuf>> {
    let name = format!("cil-sweep-packs-v{}", profile.schema_version());
    match checked_directory(directory, &name, create) {
        Ok(path) => Ok(Some(path)),
        Err(error) if !create && is_not_found(&error) => Ok(None),
        Err(error) => Err(error),
    }
}

fn shared_packs(root: &Path, directory: &Path, profile: Profile) -> Result<Vec<SharedPackRef>> {
    let Some(dir) = shared_packs_dir(directory, profile, false)? else {
        return Ok(Vec::new());
    };
    trust::admit_local_cached_directory(root, &dir)?;
    let prefix = format!("cil-sweep-pack-v{}-", profile.schema_version());
    let mut packs = Vec::new();
    for entry in fs::read_dir(&dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        let Some(rest) = name.strip_prefix(&prefix) else {
            continue;
        };
        let Some(rest) = rest.strip_suffix(".cilpack") else {
            bail!("invalid CIL shared-pack filename");
        };
        let mut parts = rest.split('-');
        let (Some(first), Some(last), Some(id), None) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            bail!("invalid CIL shared-pack filename");
        };
        validate_binary_id(id)?;
        let first_token = u32::from_str_radix(first, 16)?;
        let last_token = u32::from_str_radix(last, 16)?;
        ensure!(first_token <= last_token, "invalid CIL shared-pack range");
        packs.push(SharedPackRef {
            first_token,
            last_token,
            index_id: id.to_owned(),
            path: entry.path(),
        });
        ensure!(packs.len() <= MAX_SHARED_PACKS, "too many CIL shared packs");
    }
    packs.sort_unstable_by(|a, b| {
        a.first_token
            .cmp(&b.first_token)
            .then_with(|| a.path.cmp(&b.path))
    });
    Ok(packs)
}

fn read_pack_index(root: &Path, pack: &SharedPackRef) -> Result<(File, SharedPackIndex)> {
    let mut file = checked_file(&pack.path, OpenOptions::new().read(true))?;
    trust::admit_local_cached_file(root, &pack.path, &file)?;
    let (data_bytes, encoded_index) =
        semantic_pack::read_manifest(&mut file, MAX_PACK_INDEX_BYTES)?;
    ensure!(
        digest(&encoded_index) == pack.index_id,
        "CIL shared-pack index digest mismatch"
    );
    let index: SharedPackIndex = serde_json::from_slice(&encoded_index)?;
    ensure!(
        !index.blocks.is_empty()
            && index.blocks.len() <= MAX_BATCH_METHODS
            && !index.entries.is_empty()
            && index.entries.len() <= MAX_BATCH_METHODS,
        "invalid CIL shared-pack entry count"
    );
    for block in &index.blocks {
        validate_binary_id(&block.compressed_sha256)?;
        ensure!(
            block
                .offset
                .checked_add(block.compressed_len)
                .is_some_and(|end| end <= data_bytes)
                && block.compressed_len <= MAX_BLOCK_COMPRESSED_BYTES
                && block.uncompressed_len <= MAX_BLOCK_UNCOMPRESSED_BYTES,
            "invalid CIL shared-pack block bounds"
        );
    }
    for entry in &index.entries {
        validate_binary_id(&entry.artifact_id)?;
        let block = index
            .blocks
            .get(entry.block)
            .context("invalid CIL shared-pack block index")?;
        ensure!(
            entry
                .offset
                .checked_add(entry.length)
                .is_some_and(|end| end as u64 <= block.uncompressed_len),
            "invalid CIL shared-pack entry bounds"
        );
    }
    Ok((file, index))
}

fn inflate_pack_block(
    file: &mut File,
    index: &SharedPackIndex,
    block_index: usize,
) -> Result<Vec<u8>> {
    let block = index
        .blocks
        .get(block_index)
        .context("invalid CIL shared-pack block index")?;
    ensure!(
        block.compressed_len <= MAX_BLOCK_COMPRESSED_BYTES,
        "CIL shared-pack compressed block exceeds size bound"
    );
    let compressed_len = usize::try_from(block.compressed_len)
        .context("CIL shared-pack compressed block size overflow")?;
    file.seek(SeekFrom::Start(block.offset))?;
    let mut compressed = Vec::new();
    compressed
        .try_reserve_exact(compressed_len)
        .context("allocating CIL shared-pack block buffer")?;
    compressed.resize(compressed_len, 0);
    file.read_exact(&mut compressed)?;
    ensure!(
        digest(&compressed) == block.compressed_sha256,
        "CIL shared-pack block digest mismatch"
    );
    let initial_cap = compressed_len.min(64 * 1024);
    let mut uncompressed = Vec::with_capacity(initial_cap);
    let mut decoder = DeflateDecoder::new(compressed.as_slice());
    let limit = block
        .uncompressed_len
        .min(MAX_BLOCK_UNCOMPRESSED_BYTES)
        .saturating_add(1);
    decoder
        .by_ref()
        .take(limit)
        .read_to_end(&mut uncompressed)?;
    ensure!(
        uncompressed.len() as u64 == block.uncompressed_len,
        "CIL shared-pack inflated size mismatch"
    );
    Ok(uncompressed)
}

fn inflate_pack_entry(
    file: &mut File,
    index: &SharedPackIndex,
    entry: &SharedPackEntry,
) -> Result<Vec<u8>> {
    let uncompressed = inflate_pack_block(file, index, entry.block)?;
    Ok(uncompressed[entry.offset..entry.offset + entry.length].to_vec())
}

fn verify_shared_pack(root: &Path, pack: &SharedPackRef) -> Result<()> {
    let (mut file, index) = read_pack_index(root, pack)?;
    for block in &index.blocks {
        file.seek(SeekFrom::Start(block.offset))?;
        let mut reader = (&mut file).take(block.compressed_len);
        let mut hasher = Sha256::new();
        let read = copy_into_sha256(&mut reader, &mut hasher)?;
        ensure!(
            read == block.compressed_len
                && encode_sha256_hex(&hasher.finalize()) == block.compressed_sha256,
            "CIL shared-pack block digest mismatch"
        );
    }
    Ok(())
}

fn open_shared_artifact(
    root: &Path,
    directory: &Path,
    binary_id: &str,
    token: u32,
    artifact_id: &str,
    profile: Profile,
) -> Result<Option<(Vec<u8>, Manifest)>> {
    validate_binary_id(artifact_id)?;
    let packs = shared_packs(root, directory, profile)?;
    for pack in packs
        .iter()
        .filter(|pack| pack.first_token <= token && token <= pack.last_token)
    {
        let (mut file, index) = read_pack_index(root, pack)?;
        let Some(entry) = index
            .entries
            .iter()
            .find(|entry| entry.token == token && entry.artifact_id == artifact_id)
        else {
            continue;
        };
        let uncompressed = inflate_pack_entry(&mut file, &index, entry)?;
        let (payload_bytes, encoded) =
            semantic_pack::read_manifest_slice(&uncompressed, MAX_MANIFEST_BYTES)?;
        let manifest = validate_manifest(
            encoded,
            payload_bytes,
            binary_id,
            token,
            artifact_id,
            profile,
        )?;
        return Ok(Some((uncompressed, manifest)));
    }
    Ok(None)
}

fn try_open_cached_batch(
    root: &Path,
    directory: &Path,
    packs: &[SharedPackRef],
    binary_id: &str,
    tokens: &[u32],
    profile: Profile,
) -> Result<Vec<Option<CilPseudocodeArtifact>>> {
    let mut hits: Vec<Option<CilPseudocodeArtifact>> = Vec::with_capacity(tokens.len());
    let mut missing: Vec<(usize, u32)> = Vec::new();
    for (slot, &token) in tokens.iter().enumerate() {
        let lookup = directory.join(format!("{}.id", profile.stem(token)));
        match fs::symlink_metadata(&lookup) {
            Ok(_) => {
                let mut bytes = Vec::new();
                let lookup_file = checked_file(&lookup, OpenOptions::new().read(true))?;
                trust::admit_local_cached_file(root, &lookup, &lookup_file)?;
                lookup_file.take(65).read_to_end(&mut bytes)?;
                let artifact_id = String::from_utf8(bytes)?;
                let (_, manifest) =
                    open_artifact(root, directory, binary_id, token, &artifact_id, profile)?;
                hits.push(Some(CilPseudocodeArtifact {
                    artifact_id,
                    metadata: manifest.metadata,
                }));
            }
            Err(error) if error.kind() == ErrorKind::NotFound => {
                hits.push(None);
                missing.push((slot, token));
            }
            Err(error) => return Err(error).context("reading CIL pseudocode lookup"),
        }
    }
    if missing.is_empty() || packs.is_empty() {
        return Ok(hits);
    }
    let min_token = missing.iter().map(|&(_, token)| token).min().unwrap_or(0);
    let max_token = missing.iter().map(|&(_, token)| token).max().unwrap_or(0);
    for pack in packs
        .iter()
        .filter(|pack| pack.first_token <= max_token && min_token <= pack.last_token)
    {
        if missing.is_empty() {
            break;
        }
        let (mut file, index) = read_pack_index(root, pack)?;
        // Group matched entries by deflate block so each block inflates at most once.
        let mut by_block: Vec<(usize, usize, usize)> = Vec::new();
        for &(slot, token) in &missing {
            if let Some(entry_idx) = index.entries.iter().position(|e| e.token == token) {
                by_block.push((index.entries[entry_idx].block, slot, entry_idx));
            }
        }
        if by_block.is_empty() {
            continue;
        }
        by_block.sort_unstable_by_key(|&(block_idx, _, _)| block_idx);
        let mut idx = 0;
        while idx < by_block.len() {
            let block_idx = by_block[idx].0;
            let uncompressed = inflate_pack_block(&mut file, &index, block_idx)?;
            while idx < by_block.len() && by_block[idx].0 == block_idx {
                let (_, slot, entry_idx) = by_block[idx];
                let entry = &index.entries[entry_idx];
                let record = &uncompressed[entry.offset..entry.offset + entry.length];
                let (payload_bytes, encoded) =
                    semantic_pack::read_manifest_slice(record, MAX_MANIFEST_BYTES)?;
                let manifest = validate_manifest(
                    encoded,
                    payload_bytes,
                    binary_id,
                    entry.token,
                    &entry.artifact_id,
                    profile,
                )?;
                hits[slot] = Some(CilPseudocodeArtifact {
                    artifact_id: entry.artifact_id.clone(),
                    metadata: manifest.metadata,
                });
                idx += 1;
            }
        }
        missing.retain(|&(slot, _)| hits[slot].is_none());
    }
    Ok(hits)
}

fn encode_method_record(
    mut metadata: CilPseudocodeMetadata,
    lines: &[CilPseudocodeLine],
) -> Result<(CilPseudocodeArtifact, Vec<u8>)> {
    let mut record = Vec::new();
    let mut chunks = Vec::new();
    let mut payload_bytes = 0u64;
    let mut chunk = Vec::new();
    let mut row_count = 0usize;
    for line in lines {
        let row = serde_json::to_vec(line)?;
        if metadata.line_count == MAX_LINES || row.len() > MAX_ROW_BYTES {
            if metadata.status == "complete" {
                metadata.status = "partial".to_owned();
            }
            metadata
                .diagnostics
                .insert(0, "CIL pseudocode persistence row budget reached".into());
            break;
        }
        if row_count == MAX_PAGE || chunk.len() + row.len() + 1 > MAX_PAGE_BYTES {
            chunks.push(write_chunk(
                &mut record,
                &chunk,
                payload_bytes,
                metadata.line_count - row_count,
                row_count,
            )?);
            payload_bytes += chunk.len() as u64;
            chunk.clear();
            row_count = 0;
        }
        chunk.extend_from_slice(&row);
        chunk.push(b'\n');
        row_count += 1;
        metadata.line_count += 1;
    }
    if row_count != 0 {
        chunks.push(write_chunk(
            &mut record,
            &chunk,
            payload_bytes,
            metadata.line_count - row_count,
            row_count,
        )?);
        payload_bytes += chunk.len() as u64;
    }
    if metadata.diagnostics.len() > 16 {
        metadata.diagnostics.truncate(15);
        metadata
            .diagnostics
            .push("Additional CIL pseudocode diagnostics omitted".into());
    }
    for diagnostic in &mut metadata.diagnostics {
        diagnostic.truncate(diagnostic.floor_char_boundary(512));
    }
    let manifest = Manifest { metadata, chunks };
    let encoded = serde_json::to_vec(&manifest)?;
    ensure!(
        encoded.len() as u64 <= MAX_MANIFEST_BYTES,
        "CIL pseudocode manifest exceeds its size limit"
    );
    let artifact_id = digest(&encoded);
    semantic_pack::append_manifest(&mut record, payload_bytes, &encoded)?;
    Ok((
        CilPseudocodeArtifact {
            artifact_id,
            metadata: manifest.metadata,
        },
        record,
    ))
}

fn publish_standalone_record(
    root: &Path,
    directory: &Path,
    binary_id: &str,
    profile: Profile,
    token: u32,
    artifact_id: &str,
    record: &[u8],
) -> Result<()> {
    let stem = profile.stem(token);
    let _lock = acquire_stem_lock(directory, &stem)?;
    let staging = Materialization::new(root)?;
    let temporary = staging.directory().join("artifact");
    let mut output = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&temporary)?;
    output.write_all(record)?;
    output.sync_all()?;
    drop(output);
    let destination = artifact_path(directory, token, artifact_id, profile);
    match fs::hard_link(&temporary, &destination) {
        Ok(()) => {}
        Err(error) if error.kind() == ErrorKind::AlreadyExists => {
            open_artifact(root, directory, binary_id, token, artifact_id, profile)
                .context("checking existing CIL pseudocode standalone artifact")?;
        }
        Err(error) => return Err(error).context("publishing CIL pseudocode standalone artifact"),
    }
    let lookup = directory.join(format!("{stem}.id"));
    let staged_id = staging.directory().join("id");
    let mut id_file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&staged_id)?;
    id_file.write_all(artifact_id.as_bytes())?;
    id_file.sync_all()?;
    drop(id_file);
    match fs::hard_link(&staged_id, &lookup) {
        Ok(()) => {}
        Err(error) if error.kind() == ErrorKind::AlreadyExists => {
            verify_existing_lookup(root, directory, binary_id, token, profile, &lookup)?;
        }
        Err(error) => return Err(error).context("publishing CIL pseudocode lookup"),
    }
    if let Ok(dir_handle) = File::open(directory) {
        let _ = dir_handle.sync_all();
    }
    Ok(())
}

fn acquire_stem_lock(directory: &Path, stem: &str) -> Result<File> {
    let lock_path = directory.join(format!("{stem}.lock"));
    let lock = match OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&lock_path)
    {
        Ok(lock) => lock,
        Err(error) if error.kind() == ErrorKind::AlreadyExists => {
            checked_file(&lock_path, OpenOptions::new().write(true))?
        }
        Err(error) => return Err(error).context("opening CIL pseudocode writer lock"),
    };
    lock.lock()?;
    Ok(lock)
}

fn verify_existing_lookup(
    root: &Path,
    directory: &Path,
    binary_id: &str,
    token: u32,
    profile: Profile,
    lookup: &Path,
) -> Result<()> {
    let mut bytes = Vec::new();
    let lookup_file = checked_file(lookup, OpenOptions::new().read(true))?;
    trust::admit_local_cached_file(root, lookup, &lookup_file)?;
    lookup_file.take(65).read_to_end(&mut bytes)?;
    let existing_id =
        String::from_utf8(bytes).context("reading existing CIL pseudocode lookup id")?;
    open_artifact(root, directory, binary_id, token, &existing_id, profile)
        .context("checking existing CIL pseudocode lookup target")?;
    Ok(())
}

fn publish_shared_pack(
    root: &Path,
    directory: &Path,
    binary_id: &str,
    profile: Profile,
    records: &[(u32, String, Vec<u8>)],
) -> Result<()> {
    publish_shared_pack_with_limit(
        root,
        directory,
        binary_id,
        profile,
        records,
        MAX_BLOCK_UNCOMPRESSED_BYTES,
    )
}

fn publish_shared_pack_with_limit(
    root: &Path,
    directory: &Path,
    binary_id: &str,
    profile: Profile,
    records: &[(u32, String, Vec<u8>)],
    max_block_bytes: u64,
) -> Result<()> {
    let mut packable: Vec<&(u32, String, Vec<u8>)> = Vec::with_capacity(records.len());
    for record in records {
        if record.2.len() as u64 > max_block_bytes {
            // An individual record larger than one deflate block budget falls
            // back to a standalone `.bin` artifact instead of publishing an
            // unreadable `.cilpack`.
            publish_standalone_record(
                root, directory, binary_id, profile, record.0, &record.1, &record.2,
            )?;
        } else {
            packable.push(record);
        }
    }
    if packable.is_empty() {
        return Ok(());
    }
    let Some(packs_dir) = shared_packs_dir(directory, profile, true)? else {
        bail!("failed to create CIL shared-pack directory");
    };
    let staging = Materialization::new(root)?;
    let temporary = staging.directory().join("cil-pack");
    let mut output = BufWriter::with_capacity(
        64 * 1024,
        OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&temporary)?,
    );
    let mut blocks = Vec::with_capacity(packable.len().div_ceil(PACK_BLOCK_METHODS));
    let mut entries = Vec::with_capacity(packable.len());
    let mut first_token = u32::MAX;
    let mut last_token = 0u32;
    let mut file_offset = 0u64;
    let mut encoder = DeflateEncoder::new(Vec::new(), Compression::default());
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

    for (token, artifact_id, uncompressed) in packable {
        if block_count > 0
            && (block_count == PACK_BLOCK_METHODS
                || (block_offset as u64).saturating_add(uncompressed.len() as u64)
                    > max_block_bytes)
        {
            let finished = std::mem::replace(
                &mut encoder,
                DeflateEncoder::new(Vec::new(), Compression::default()),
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
        first_token = first_token.min(*token);
        last_token = last_token.max(*token);
        encoder.write_all(uncompressed)?;
        entries.push(SharedPackEntry {
            token: *token,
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
        "CIL shared-pack index exceeds its size limit"
    );
    let index_id = digest(&encoded_index);
    semantic_pack::append_manifest(&mut output, file_offset, &encoded_index)?;
    output.flush()?;
    output.get_ref().sync_all()?;
    drop(output);

    let dest = packs_dir.join(format!(
        "cil-sweep-pack-v{}-{first_token:08x}-{last_token:08x}-{index_id}.cilpack",
        profile.schema_version()
    ));
    match fs::hard_link(&temporary, &dest) {
        Ok(()) => {}
        Err(error) if error.kind() == ErrorKind::AlreadyExists => {
            let existing = SharedPackRef {
                first_token,
                last_token,
                index_id,
                path: dest,
            };
            verify_shared_pack(root, &existing)
                .context("verifying existing CIL shared pack after AlreadyExists")?;
        }
        Err(error) => return Err(error).context("publishing CIL shared pack"),
    }
    if let Ok(dir_handle) = File::open(&packs_dir) {
        let _ = dir_handle.sync_all();
    }
    Ok(())
}

fn artifact_path(directory: &Path, token: u32, artifact_id: &str, profile: Profile) -> PathBuf {
    directory.join(format!("{}-{artifact_id}.bin", profile.stem(token)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::snapshot_input;

    #[test]
    fn batch_reuses_targeted_artifacts_and_only_reads_the_snapshot_for_misses() -> Result<()> {
        let scratch = Materialization::new(&crate::store::trust::tests::scratch("cil-pseudocode"))?;
        let root = scratch.directory();
        let source = root.join("source");
        fs::write(&source, b"not a PE")?;
        let snapshot = snapshot_input(&source, root, default_max_input_bytes())?;
        let binary_id = &snapshot.binary_id;
        let first = 0x0600_0001;
        let second = first + 1;
        let inventory_error =
            sweep_inventory_with_snapshot(root, binary_id, &snapshot.path).unwrap_err();
        assert_eq!(
            inventory_error.downcast_ref::<io::Error>().unwrap().kind(),
            ErrorKind::Unsupported
        );
        let targeted = build_with_snapshot(root, binary_id, first, &snapshot.path)?;
        let results = build_pseudocode_batch_with_snapshot(
            root,
            binary_id,
            &[second, first],
            &snapshot.path,
            Profile::CURRENT,
        )?
        .into_iter()
        .map(|member| match member {
            Isolated::Built(artifact) => artifact,
            Isolated::Panicked(diagnostic) => panic!("{diagnostic}"),
        })
        .collect::<Result<Vec<_>>>()?;
        assert_eq!(results[0].metadata.token, second);
        assert_eq!(results[0].metadata.status, "unsupported");
        assert_eq!(results[1].artifact_id, targeted.artifact_id);

        fs::remove_file(&snapshot.path)?;
        let cached = build_pseudocode_batch_with_snapshot(
            root,
            binary_id,
            &[first, second],
            &snapshot.path,
            Profile::CURRENT,
        )?
        .into_iter()
        .map(|member| match member {
            Isolated::Built(artifact) => artifact,
            Isolated::Panicked(diagnostic) => panic!("{diagnostic}"),
        })
        .collect::<Result<Vec<_>>>()?;
        assert_eq!(cached[0].artifact_id, results[1].artifact_id);
        assert_eq!(cached[1].artifact_id, results[0].artifact_id);
        assert!(
            build_pseudocode_batch_with_snapshot(
                root,
                binary_id,
                &[first, second + 1],
                &snapshot.path,
                Profile::CURRENT,
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn pages_reopen_without_snapshot_and_check_the_manifest_and_touched_chunks() -> Result<()> {
        let scratch = Materialization::new(&crate::store::trust::tests::scratch("cil-pseudocode"))?;
        let root = scratch.directory();
        let source = root.join("source");
        fs::write(&source, [0; MAX_PAGE + 1])?;
        let snapshot = snapshot_input(&source, root, default_max_input_bytes())?;
        let binary_id = &snapshot.binary_id;
        let token = 0x0600_0001;
        let directory = object_directory(root, binary_id, false)?;
        let count = MAX_PAGE + 1;
        let metadata = CilPseudocodeMetadata {
            schema_version: Profile::V1.schema_version(),
            semantic_format: SEMANTIC_FORMAT.into(),
            binary_id: binary_id.clone(),
            token,
            input_size: count as u64,
            status: "complete".into(),
            coverage: Profile::V1.coverage().into(),
            diagnostics: Vec::new(),
            source: Some(CilPseudocodeSource {
                method_name: Some("Example".into()),
                method_rva: 1,
                method_file_offset: Some(0),
                body_status: "complete".into(),
                code_file_offset: Some(0),
                code_size: Some(count),
                max_stack: Some(0),
                initializes_locals: Some(false),
                stack_shape: None,
            }),
            decoded_bytes: count,
            line_count: 0,
        };
        let lines = (0..count)
            .map(|offset| CilPseudocodeLine {
                il_offset: offset,
                file_offset: offset,
                size: 1,
                opcode: 0,
                mnemonic: "nop".into(),
                bytes_hex: "00".into(),
                text: "nop".repeat(600),
                stack_before: Some(0),
                stack_after: Some(0),
            })
            .collect();
        let artifact = publish(
            root,
            &directory,
            &directory.join("example.id"),
            metadata,
            lines,
            Profile::V1,
        )?;
        let id = artifact.artifact_id.as_str();
        let legacy = artifact_path(&directory, token, id, Profile::V1);
        let mislabeled = artifact_path(&directory, token, id, Profile::V2);
        fs::hard_link(&legacy, &mislabeled)?;
        let error = page(root, binary_id, token, id, 0, 1).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("invalid CIL pseudocode artifact metadata")
        );
        fs::remove_file(mislabeled)?;
        fs::remove_file(source)?;
        fs::remove_file(snapshot.path)?;
        let mut offset = 0;
        loop {
            let page = page(root, binary_id, token, id, offset, usize::MAX)?;
            assert!(!page.lines.is_empty());
            assert_eq!(
                page.artifact.metadata.source.unwrap().code_size,
                Some(count)
            );
            assert!(page.lines.len() < MAX_PAGE);
            assert!(serde_json::to_vec(&page.lines)?.len() <= MAX_PAGE_BYTES);
            for line in page.lines {
                assert_eq!(line.il_offset, offset);
                offset += 1;
            }
            match page.next_offset {
                Some(next) => assert_eq!(next, offset),
                None => break,
            }
        }
        assert_eq!(offset, count);
        assert!(
            page(root, binary_id, token, id, usize::MAX, 1)?
                .lines
                .is_empty()
        );
        assert!(page(root, binary_id, token + 1, id, 0, 1).is_err());

        let mut file = OpenOptions::new().read(true).write(true).open(legacy)?;
        let (manifest_offset, _) = semantic_pack::read_manifest(&mut file, MAX_MANIFEST_BYTES)?;
        file.seek(SeekFrom::Start(0))?;
        file.write_all(b"~")?;
        assert!(page(root, binary_id, token, id, 0, 1).is_err());
        assert_eq!(
            page(root, binary_id, token, id, count - 1, 1)?.lines.len(),
            1
        );

        file.seek(SeekFrom::Start(manifest_offset))?;
        file.write_all(b"~")?;
        assert!(page(root, binary_id, token, id, count - 1, 1).is_err());
        Ok(())
    }

    #[test]
    fn shared_pack_splits_blocks_by_byte_budget_and_falls_back_oversized_records() -> Result<()> {
        let scratch =
            Materialization::new(&crate::store::trust::tests::scratch("cil-pack-budget"))?;
        let root = scratch.directory();
        let source = root.join("source.dll");
        fs::write(&source, b"synthetic")?;
        let snapshot = snapshot_input(&source, root, default_max_input_bytes())?;
        let binary_id = &snapshot.binary_id;
        let directory = object_directory(root, binary_id, false)?;

        let make_record = |idx: u32, text_len: usize| -> Result<(u32, String, Vec<u8>)> {
            let token = 0x0600_0001 + idx;
            let metadata = CilPseudocodeMetadata {
                schema_version: Profile::V4.schema_version(),
                semantic_format: SEMANTIC_FORMAT.into(),
                binary_id: binary_id.clone(),
                token,
                input_size: 9,
                status: "complete".into(),
                coverage: Profile::V4.coverage().into(),
                diagnostics: Vec::new(),
                source: Some(CilPseudocodeSource {
                    method_name: Some(format!("M{idx}")),
                    method_rva: 1,
                    method_file_offset: Some(0),
                    body_status: "complete".into(),
                    code_file_offset: Some(0),
                    code_size: Some(1),
                    max_stack: Some(0),
                    initializes_locals: Some(false),
                    stack_shape: None,
                }),
                decoded_bytes: 1,
                line_count: 0,
            };
            let line = CilPseudocodeLine {
                il_offset: 0,
                file_offset: 0,
                size: 1,
                opcode: 0,
                mnemonic: "nop".into(),
                bytes_hex: "00".into(),
                text: "x".repeat(text_len),
                stack_before: Some(0),
                stack_after: Some(0),
            };
            let (artifact, record) = encode_method_record(metadata, &[line])?;
            Ok((token, artifact.artifact_id, record))
        };

        let mut records = Vec::new();
        for idx in 0..5 {
            records.push(make_record(idx, 400)?);
        }
        // Oversized record that exceeds our synthetic block byte budget.
        let oversized = make_record(5, 3000)?;
        let small_len = records[0].2.len() as u64;
        let block_budget = small_len * 2 + 16;
        assert!(oversized.2.len() as u64 > block_budget);
        records.push(oversized);

        publish_shared_pack_with_limit(
            root,
            &directory,
            binary_id,
            Profile::V4,
            &records,
            block_budget,
        )?;

        let packs = shared_packs(root, &directory, Profile::V4)?;
        assert_eq!(packs.len(), 1);
        let (_, index) = read_pack_index(root, &packs[0])?;
        assert_eq!(index.entries.len(), 5);
        assert!(
            index.blocks.len() >= 3,
            "expected byte budget to split 5 records into at least 3 deflate blocks, got {}",
            index.blocks.len()
        );
        assert!(
            index
                .blocks
                .iter()
                .all(|b| b.uncompressed_len <= block_budget)
        );
        // Oversized record must have fallen back to a standalone `.bin` artifact.
        assert!(artifact_path(&directory, records[5].0, &records[5].1, Profile::V4).is_file());

        // All 6 records (5 in `.cilpack` + 1 standalone) must read back cleanly.
        for (token, artifact_id, _) in &records {
            let p = page(root, binary_id, *token, artifact_id, 0, 4)?;
            assert_eq!(p.lines.len(), 1);
        }
        let tokens: Vec<u32> = records.iter().map(|r| r.0).collect();
        let cached =
            try_open_cached_batch(root, &directory, &packs, binary_id, &tokens, Profile::V4)?;
        assert!(cached.iter().all(Option::is_some));

        // Second identical publish hits AlreadyExists and succeeds on the intact pack.
        publish_shared_pack_with_limit(
            root,
            &directory,
            binary_id,
            Profile::V4,
            &records[..5],
            block_budget,
        )?;

        // Corrupting the existing pack must cause AlreadyExists verification to fail.
        let mut pack_bytes = fs::read(&packs[0].path)?;
        pack_bytes[0] ^= 0xff;
        fs::write(&packs[0].path, pack_bytes)?;
        let err = publish_shared_pack_with_limit(
            root,
            &directory,
            binary_id,
            Profile::V4,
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
    fn shared_pack_rejects_forged_64mib_uncompressed_len_without_prealloc() -> Result<()> {
        let scratch =
            Materialization::new(&crate::store::trust::tests::scratch("cil-pack-forged"))?;
        let root = scratch.directory();
        let source = root.join("source.dll");
        fs::write(&source, b"synthetic")?;
        let snapshot = snapshot_input(&source, root, default_max_input_bytes())?;
        let binary_id = &snapshot.binary_id;
        let directory = object_directory(root, binary_id, false)?;
        let packs_dir = shared_packs_dir(&directory, Profile::V4, true)?.expect("packs dir");

        let mut enc = DeflateEncoder::new(Vec::new(), Compression::fast());
        enc.write_all(b"tinydata")?;
        let compressed = enc.finish()?;
        let index = SharedPackIndex {
            blocks: vec![SharedPackBlock {
                offset: 0,
                compressed_len: compressed.len() as u64,
                uncompressed_len: MAX_BLOCK_UNCOMPRESSED_BYTES,
                compressed_sha256: digest(&compressed),
            }],
            entries: vec![SharedPackEntry {
                token: 0x0600_0001,
                artifact_id: digest(b"fake"),
                block: 0,
                offset: 0,
                length: 8,
            }],
        };
        let encoded_index = serde_json::to_vec(&index)?;
        let index_id = digest(&encoded_index);
        let mut pack_bytes = compressed.clone();
        semantic_pack::append_manifest(&mut pack_bytes, compressed.len() as u64, &encoded_index)?;
        let pack_path = packs_dir.join(format!(
            "cil-sweep-pack-v4-06000001-06000001-{index_id}.cilpack"
        ));
        fs::write(&pack_path, &pack_bytes)?;

        let pack_ref = SharedPackRef {
            first_token: 0x0600_0001,
            last_token: 0x0600_0001,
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
        let scratch = Materialization::new(&crate::store::trust::tests::scratch(
            "cil-pack-oversized-comp",
        ))?;
        let root = scratch.directory();
        let source = root.join("source.dll");
        fs::write(&source, b"synthetic")?;
        let snapshot = snapshot_input(&source, root, default_max_input_bytes())?;
        let binary_id = &snapshot.binary_id;
        let directory = object_directory(root, binary_id, false)?;
        let packs_dir = shared_packs_dir(&directory, Profile::V4, true)?.expect("packs dir");

        let oversized_len = MAX_BLOCK_COMPRESSED_BYTES + 1;
        let index = SharedPackIndex {
            blocks: vec![SharedPackBlock {
                offset: 0,
                compressed_len: oversized_len,
                uncompressed_len: 8,
                compressed_sha256: digest(b"unused"),
            }],
            entries: vec![SharedPackEntry {
                token: 0x0600_0001,
                artifact_id: digest(b"fake"),
                block: 0,
                offset: 0,
                length: 8,
            }],
        };
        let encoded_index = serde_json::to_vec(&index)?;
        let index_id = digest(&encoded_index);
        let pack_path = packs_dir.join(format!(
            "cil-sweep-pack-v4-06000001-06000001-{index_id}.cilpack"
        ));
        let mut file = File::create(&pack_path)?;
        // Sparse seek past MAX_BLOCK_COMPRESSED_BYTES so data_bytes >= oversized_len
        // without consuming disk blocks.
        file.seek(SeekFrom::Start(oversized_len))?;
        let mut trailer = Vec::new();
        semantic_pack::append_manifest(&mut trailer, oversized_len, &encoded_index)?;
        file.write_all(&trailer)?;
        file.sync_all()?;
        drop(file);

        let pack_ref = SharedPackRef {
            first_token: 0x0600_0001,
            last_token: 0x0600_0001,
            index_id,
            path: pack_path,
        };
        let err = read_pack_index(root, &pack_ref)
            .err()
            .context("expected oversized compressed_len rejection")?;
        assert!(
            format!("{err:#}").contains("invalid CIL shared-pack block bounds"),
            "{err:#}"
        );
        Ok(())
    }

    #[test]
    fn publish_standalone_record_rejects_corrupt_existing_lookup_id() -> Result<()> {
        let scratch = Materialization::new(&crate::store::trust::tests::scratch(
            "cil-standalone-lookup",
        ))?;
        let root = scratch.directory();
        let source = root.join("source.dll");
        fs::write(&source, b"synthetic")?;
        let snapshot = snapshot_input(&source, root, default_max_input_bytes())?;
        let binary_id = &snapshot.binary_id;
        let directory = object_directory(root, binary_id, false)?;
        let token = 0x0600_0001u32;
        let stem = Profile::V4.stem(token);

        let metadata = CilPseudocodeMetadata {
            schema_version: Profile::V4.schema_version(),
            semantic_format: SEMANTIC_FORMAT.into(),
            binary_id: binary_id.clone(),
            token,
            input_size: 9,
            status: "complete".into(),
            coverage: Profile::V4.coverage().into(),
            diagnostics: Vec::new(),
            source: Some(CilPseudocodeSource {
                method_name: Some("M0".into()),
                method_rva: 1,
                method_file_offset: Some(0),
                body_status: "complete".into(),
                code_file_offset: Some(0),
                code_size: Some(1),
                max_stack: Some(0),
                initializes_locals: Some(false),
                stack_shape: None,
            }),
            decoded_bytes: 1,
            line_count: 0,
        };
        let (artifact, record_bytes) = encode_method_record(metadata, &[])?;
        let artifact_id = artifact.artifact_id;

        // Pre-plant a corrupted `.id` lookup pointing at a nonexistent artifact.
        let lookup = directory.join(format!("{stem}.id"));
        fs::write(&lookup, digest(b"corrupt-target"))?;

        let err = publish_standalone_record(
            root,
            &directory,
            binary_id,
            Profile::V4,
            token,
            &artifact_id,
            &record_bytes,
        )
        .unwrap_err();
        assert!(
            format!("{err:#}").contains("checking existing CIL pseudocode lookup target"),
            "{err:#}"
        );
        // Lock file must have been created/acquired by publish_standalone_record.
        assert!(directory.join(format!("{stem}.lock")).exists());
        Ok(())
    }
}
