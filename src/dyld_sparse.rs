//! Bounded, content-verified range packs for a future sparse dyld view.
//!
//! This module does not change V1/V2 descriptors or readers. A manifest pins
//! one original cache source and maps its original file offsets into stored
//! range packs. The source digest is a provenance claim made when the ranges
//! are extracted; it cannot be reconstructed from a sparse set of ranges.
//! Pack digests are verified again into immutable memory before any read.

use std::collections::BTreeMap;
use std::error::Error;
use std::fmt;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use sha2_fast::{Digest as FastDigest, Sha256 as FastSha256};

use crate::store;

pub const MAGIC: &str = "ZWDSPK01";
pub const VERSION: u32 = 1;
pub const MAX_MANIFEST_BYTES: usize = 1024 * 1024;
pub const MAX_SOURCE_BYTES: u64 = 32 * 1024 * 1024 * 1024;
pub const MAX_PACK_BYTES: u64 = 16 * 1024 * 1024;
pub const MAX_TOTAL_PACK_BYTES: u64 = 256 * 1024 * 1024;
pub const MAX_RANGES: usize = 4096;
pub const MAX_PACKS: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceRole {
    Main,
    Subcache,
    Symbols,
}

/// One original cache file. `source_sha256` identifies the complete admitted
/// file, while `ranges` record which of its bytes are durable in packs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SparseManifest {
    pub magic: String,
    pub version: u32,
    pub source_index: u32,
    pub source_role: SourceRole,
    /// Lowercase 32-character hex UUID, when the source exposes one.
    pub source_uuid: Option<String>,
    pub source_size: u64,
    pub source_sha256: String,
    pub ranges: Vec<RangeRecord>,
}

/// Original-offset mapping into one immutable content-addressed pack.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RangeRecord {
    pub source_offset: u64,
    pub length: u64,
    pub pack_sha256: String,
    pub pack_offset: u64,
}

fn is_lower_hex(value: &str, len: usize) -> bool {
    value.len() == len
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

impl SparseManifest {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.magic == MAGIC && self.version == VERSION,
            "unsupported sparse manifest"
        );
        ensure!(
            self.source_size > 0 && self.source_size <= MAX_SOURCE_BYTES,
            "sparse source exceeds size limit"
        );
        ensure!(
            is_lower_hex(&self.source_sha256, 64),
            "noncanonical sparse source digest"
        );
        if let Some(uuid) = &self.source_uuid {
            ensure!(is_lower_hex(uuid, 32), "noncanonical sparse source UUID");
        }
        ensure!(
            !self.ranges.is_empty() && self.ranges.len() <= MAX_RANGES,
            "invalid sparse range count"
        );
        let mut previous_end = 0_u64;
        let mut packs = std::collections::BTreeSet::new();
        for range in &self.ranges {
            ensure!(range.length > 0, "empty sparse range");
            let end = range
                .source_offset
                .checked_add(range.length)
                .context("sparse source range overflow")?;
            ensure!(
                range.source_offset >= previous_end && end <= self.source_size,
                "overlapping or out-of-bounds sparse source range"
            );
            previous_end = end;
            ensure!(
                is_lower_hex(&range.pack_sha256, 64),
                "noncanonical sparse pack digest"
            );
            ensure!(
                range
                    .pack_offset
                    .checked_add(range.length)
                    .is_some_and(|end| end <= MAX_PACK_BYTES),
                "sparse pack range exceeds size limit"
            );
            packs.insert(&range.pack_sha256);
        }
        ensure!(packs.len() <= MAX_PACKS, "too many sparse packs");
        Ok(())
    }

    /// Canonical JSON bytes. The size and field order are fixed before a
    /// caller publishes these bytes as a content-addressed descriptor.
    pub fn encode(&self) -> Result<Vec<u8>> {
        self.validate()?;
        let encoded = serde_json::to_vec(self)?;
        ensure!(
            encoded.len() <= MAX_MANIFEST_BYTES,
            "sparse manifest exceeds size limit"
        );
        Ok(encoded)
    }

    pub fn decode(encoded: &[u8]) -> Result<Self> {
        ensure!(
            !encoded.is_empty() && encoded.len() <= MAX_MANIFEST_BYTES,
            "sparse manifest exceeds size limit"
        );
        let manifest: Self = serde_json::from_slice(encoded)?;
        manifest.validate()?;
        ensure!(
            manifest.encode()? == encoded,
            "noncanonical sparse manifest encoding"
        );
        Ok(manifest)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReadProvenance {
    pub source_index: u32,
    pub source_sha256: String,
    pub source_offset: u64,
    pub length: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SparseReadError {
    UnavailableRange {
        source_index: u32,
        offset: u64,
        length: u64,
    },
    OutsideSource {
        source_index: u32,
        offset: u64,
        length: u64,
    },
}

impl fmt::Display for SparseReadError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnavailableRange {
                source_index,
                offset,
                length,
            } => write!(
                formatter,
                "source {source_index} has no verified bytes at offset {offset} for {length} bytes"
            ),
            Self::OutsideSource {
                source_index,
                offset,
                length,
            } => write!(
                formatter,
                "read at offset {offset} for {length} bytes exceeds source {source_index}"
            ),
        }
    }
}

impl Error for SparseReadError {}

/// Find a typed sparse read failure through parser context and the `io::Error`
/// wrapper used by `Read`/`Seek` adapters. Callers can map a missing range to
/// partial evidence while preserving other I/O failures as errors.
pub fn sparse_read_error(error: &anyhow::Error) -> Option<&SparseReadError> {
    for cause in error.chain() {
        if let Some(sparse) = cause.downcast_ref::<SparseReadError>() {
            return Some(sparse);
        }
        if let Some(io) = cause.downcast_ref::<std::io::Error>()
            && let Some(sparse) = io
                .get_ref()
                .and_then(|inner| inner.downcast_ref::<SparseReadError>())
        {
            return Some(sparse);
        }
    }
    None
}

/// Verified, immutable packs. Reads retain original file coordinates and
/// never synthesize zeros for missing source ranges.
pub struct SparseSource {
    manifest: SparseManifest,
    packs: BTreeMap<String, Arc<[u8]>>,
    resident_pack_bytes: u64,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct SourceStamp {
    size: u64,
    modified: Option<std::time::SystemTime>,
    created: Option<std::time::SystemTime>,
    #[cfg(unix)]
    unix_identity: (u64, u64, i64, i64, i64, i64),
    #[cfg(windows)]
    windows_identity: (u32, u64, u64),
}

pub(crate) fn source_stamp(file: &File) -> Result<SourceStamp> {
    let metadata = file.metadata()?;
    ensure!(metadata.is_file(), "original source is not a regular file");
    #[cfg(unix)]
    let unix_identity = {
        use std::os::unix::fs::MetadataExt;
        (
            metadata.dev(),
            metadata.ino(),
            metadata.ctime(),
            metadata.ctime_nsec(),
            metadata.mtime(),
            metadata.mtime_nsec(),
        )
    };
    #[cfg(windows)]
    let windows_identity = {
        use std::os::windows::fs::MetadataExt;
        (
            metadata.file_attributes(),
            metadata.creation_time(),
            metadata.last_write_time(),
        )
    };
    Ok(SourceStamp {
        size: metadata.len(),
        modified: metadata.modified().ok(),
        created: metadata.created().ok(),
        #[cfg(unix)]
        unix_identity,
        #[cfg(windows)]
        windows_identity,
    })
}

impl SparseSource {
    pub fn open(root: &Path, manifest: SparseManifest) -> Result<Self> {
        Self::open_with(manifest, |id| {
            store::open_snapshot_with_max_bytes(root, id, Some(MAX_PACK_BYTES))
        })
    }

    /// Resolve pack objects through a caller's verified snapshot resolver.
    /// Every returned file is still bounded and rehashed into immutable
    /// memory, so a pathname swap cannot change the bytes served later.
    pub fn open_with(
        manifest: SparseManifest,
        resolve_pack: impl FnMut(&str) -> Result<std::path::PathBuf>,
    ) -> Result<Self> {
        Self::open_with_budget(manifest, MAX_TOTAL_PACK_BYTES, resolve_pack)
    }

    /// Cap resident pack bytes for one source by the remaining view budget.
    pub fn open_with_budget(
        manifest: SparseManifest,
        max_resident_bytes: u64,
        mut resolve_pack: impl FnMut(&str) -> Result<std::path::PathBuf>,
    ) -> Result<Self> {
        manifest.validate()?;
        // Check the serialized size even when a caller constructed the struct.
        manifest.encode()?;
        let mut packs: BTreeMap<String, Arc<[u8]>> = BTreeMap::new();
        let mut total = 0_u64;
        for range in &manifest.ranges {
            if packs.contains_key(&range.pack_sha256) {
                continue;
            }
            let path = resolve_pack(&range.pack_sha256)?;
            let file = File::open(&path).context("opening sparse range pack")?;
            let metadata = file.metadata()?;
            ensure!(metadata.is_file(), "sparse pack is not a regular file");
            ensure!(
                metadata.len() <= MAX_PACK_BYTES
                    && metadata.len() <= max_resident_bytes.saturating_sub(total),
                "sparse packs exceed memory limit"
            );
            let mut bytes = Vec::new();
            file.take(MAX_PACK_BYTES + 1).read_to_end(&mut bytes)?;
            ensure!(
                !bytes.is_empty() && bytes.len() as u64 <= MAX_PACK_BYTES,
                "sparse pack exceeds size limit"
            );
            ensure!(
                format!("{:x}", Sha256::digest(&bytes)) == range.pack_sha256,
                "sparse pack digest mismatch"
            );
            total = total
                .checked_add(bytes.len() as u64)
                .context("sparse pack total overflow")?;
            ensure!(
                total <= MAX_TOTAL_PACK_BYTES && total <= max_resident_bytes,
                "sparse packs exceed memory limit"
            );
            packs.insert(range.pack_sha256.clone(), Arc::from(bytes));
        }
        for range in &manifest.ranges {
            let pack = &packs[&range.pack_sha256];
            ensure!(
                range
                    .pack_offset
                    .checked_add(range.length)
                    .is_some_and(|end| end <= pack.len() as u64),
                "sparse range exceeds verified pack"
            );
        }
        Ok(Self {
            manifest,
            packs,
            resident_pack_bytes: total,
        })
    }

    /// Validate privately staged packs before any store object is published.
    /// The extractor can then compare them with its admitted original file.
    pub(crate) fn from_pack_bytes(
        manifest: SparseManifest,
        packs: BTreeMap<String, Arc<[u8]>>,
    ) -> Result<Self> {
        manifest.encode()?;
        let expected: std::collections::BTreeSet<_> = manifest
            .ranges
            .iter()
            .map(|range| range.pack_sha256.as_str())
            .collect();
        ensure!(
            packs.len() == expected.len(),
            "sparse pack set differs from manifest"
        );
        let mut total = 0_u64;
        for (id, bytes) in &packs {
            ensure!(expected.contains(id.as_str()), "unreferenced sparse pack");
            ensure!(
                !bytes.is_empty() && bytes.len() as u64 <= MAX_PACK_BYTES,
                "sparse pack exceeds size limit"
            );
            ensure!(
                format!("{:x}", Sha256::digest(bytes)) == *id,
                "sparse pack digest mismatch"
            );
            total = total
                .checked_add(bytes.len() as u64)
                .context("sparse pack total overflow")?;
            ensure!(
                total <= MAX_TOTAL_PACK_BYTES,
                "sparse packs exceed memory limit"
            );
        }
        for range in &manifest.ranges {
            ensure!(
                range
                    .pack_offset
                    .checked_add(range.length)
                    .is_some_and(|end| { end <= packs[&range.pack_sha256].len() as u64 }),
                "sparse range exceeds verified pack"
            );
        }
        Ok(Self {
            manifest,
            packs,
            resident_pack_bytes: total,
        })
    }

    pub fn manifest(&self) -> &SparseManifest {
        &self.manifest
    }

    pub fn resident_pack_bytes(&self) -> u64 {
        self.resident_pack_bytes
    }

    pub fn read_exact_at(
        &self,
        offset: u64,
        output: &mut [u8],
    ) -> std::result::Result<ReadProvenance, SparseReadError> {
        let length = output.len() as u64;
        let outside = || SparseReadError::OutsideSource {
            source_index: self.manifest.source_index,
            offset,
            length,
        };
        let end = offset.checked_add(length).ok_or_else(outside)?;
        if end > self.manifest.source_size {
            return Err(outside());
        }
        // Preflight coverage so a gap never leaves a partially modified buffer.
        let mut cursor = offset;
        let mut index = self
            .manifest
            .ranges
            .partition_point(|range| range.source_offset + range.length <= cursor);
        while cursor < end {
            let Some(range) = self.manifest.ranges.get(index) else {
                return Err(self.unavailable(cursor, end - cursor));
            };
            if range.source_offset > cursor {
                return Err(
                    self.unavailable(cursor, (range.source_offset - cursor).min(end - cursor))
                );
            }
            cursor = end.min(range.source_offset + range.length);
            index += 1;
        }
        cursor = offset;
        index = self
            .manifest
            .ranges
            .partition_point(|range| range.source_offset + range.length <= cursor);
        while cursor < end {
            let range = &self.manifest.ranges[index];
            let count = (end.min(range.source_offset + range.length) - cursor) as usize;
            let pack_offset = (range.pack_offset + cursor - range.source_offset) as usize;
            let output_offset = (cursor - offset) as usize;
            output[output_offset..output_offset + count]
                .copy_from_slice(&self.packs[&range.pack_sha256][pack_offset..pack_offset + count]);
            cursor += count as u64;
            index += 1;
        }
        Ok(ReadProvenance {
            source_index: self.manifest.source_index,
            source_sha256: self.manifest.source_sha256.clone(),
            source_offset: offset,
            length,
        })
    }

    fn unavailable(&self, offset: u64, length: u64) -> SparseReadError {
        SparseReadError::UnavailableRange {
            source_index: self.manifest.source_index,
            offset,
            length,
        }
    }

    /// Hash an admitted original file and compare every pinned byte. The
    /// returned full-source digest can be recorded when building a manifest;
    /// normal reopen needs only the durable verified packs.
    pub fn verified_original_digest(&self, source: &mut File) -> Result<String> {
        self.verified_original_digest_inner(source, || {})
    }

    fn verified_original_digest_inner(
        &self,
        source: &mut File,
        after_hash: impl FnOnce(),
    ) -> Result<String> {
        let stamp = source_stamp(source)?;
        ensure!(
            stamp.size == self.manifest.source_size,
            "original source size mismatch"
        );
        source.seek(SeekFrom::Start(0))?;
        let mut hasher = FastSha256::new();
        let mut remaining = self.manifest.source_size;
        let mut buffer = [0_u8; 64 * 1024];
        while remaining > 0 {
            let count = usize::try_from(remaining.min(buffer.len() as u64)).unwrap();
            source.read_exact(&mut buffer[..count])?;
            hasher.update(&buffer[..count]);
            remaining -= count as u64;
        }
        let digest: String = hasher
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        after_hash();
        ensure!(
            source_stamp(source)? == stamp,
            "original source identity changed"
        );
        for range in &self.manifest.ranges {
            let pack = &self.packs[&range.pack_sha256];
            source.seek(SeekFrom::Start(range.source_offset))?;
            let start = range.pack_offset as usize;
            let mut compared = 0_usize;
            while compared < range.length as usize {
                let count = buffer.len().min(range.length as usize - compared);
                source.read_exact(&mut buffer[..count])?;
                ensure!(
                    buffer[..count] == pack[start + compared..start + compared + count],
                    "sparse pack differs from original source"
                );
                compared += count;
            }
        }
        ensure!(
            source_stamp(source)? == stamp,
            "original source identity changed"
        );
        Ok(digest)
    }

    /// Check the original full-source identity and every pinned byte before
    /// a descriptor is published. A later reopen can omit this original.
    pub fn verify_original(&self, source: &mut File) -> Result<()> {
        ensure!(
            self.verified_original_digest(source)? == self.manifest.source_sha256,
            "original source digest mismatch"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_root() -> std::path::PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!(
            "zword-dyld-sparse-{}-{stamp}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&root).unwrap();
        root
    }

    fn fixture(root: &Path) -> (SparseManifest, std::path::PathBuf) {
        let source = root.join("original.cache");
        fs::write(&source, b"HEADER____gap____TEXT__tail").unwrap();
        let first = root.join("first.pack");
        let second = root.join("second.pack");
        fs::write(&first, b"HEADER").unwrap();
        fs::write(&second, b"TEXT").unwrap();
        let store_root = root.join("store");
        let one = store::snapshot_input(&first, &store_root, MAX_PACK_BYTES).unwrap();
        let two = store::snapshot_input(&second, &store_root, MAX_PACK_BYTES).unwrap();
        (
            SparseManifest {
                magic: MAGIC.to_owned(),
                version: VERSION,
                source_index: 61,
                source_role: SourceRole::Subcache,
                source_uuid: Some("0123456789abcdef0123456789abcdef".to_owned()),
                source_size: fs::metadata(&source).unwrap().len(),
                source_sha256: format!("{:x}", Sha256::digest(fs::read(&source).unwrap())),
                ranges: vec![
                    RangeRecord {
                        source_offset: 0,
                        length: 6,
                        pack_sha256: one.binary_id,
                        pack_offset: 0,
                    },
                    RangeRecord {
                        source_offset: 17,
                        length: 4,
                        pack_sha256: two.binary_id,
                        pack_offset: 0,
                    },
                ],
            },
            source,
        )
    }

    #[test]
    fn positional_reads_preserve_original_coordinates_and_reject_gaps() {
        let root = temp_root();
        let (manifest, original) = fixture(&root);
        let encoded = manifest.encode().unwrap();
        assert_eq!(SparseManifest::decode(&encoded).unwrap(), manifest);
        let source = SparseSource::open(&root.join("store"), manifest.clone()).unwrap();
        source
            .verify_original(&mut File::open(&original).unwrap())
            .unwrap();
        let mut bytes = [0; 4];
        let provenance = source.read_exact_at(17, &mut bytes).unwrap();
        assert_eq!(&bytes, b"TEXT");
        assert_eq!(provenance.source_index, 61);
        assert_eq!(provenance.source_offset, 17);
        assert_eq!(provenance.source_sha256, manifest.source_sha256);
        let mut untouched = [0xa5; 18];
        assert_eq!(
            source.read_exact_at(3, &mut untouched).unwrap_err(),
            SparseReadError::UnavailableRange {
                source_index: 61,
                offset: 6,
                length: 11
            }
        );
        assert_eq!(untouched, [0xa5; 18]);
        assert!(matches!(
            source.read_exact_at(manifest.source_size, &mut [0]),
            Err(SparseReadError::OutsideSource { .. })
        ));
        fs::remove_file(&original).unwrap();
        source.read_exact_at(0, &mut bytes).unwrap();
        assert_eq!(&bytes, b"HEAD");
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn same_size_pack_tamper_is_rejected_and_open_reader_is_immutable() {
        let root = temp_root();
        let (manifest, _) = fixture(&root);
        let store_root = root.join("store");
        let first = store::open_snapshot(&store_root, &manifest.ranges[0].pack_sha256).unwrap();
        let source = SparseSource::open(&store_root, manifest.clone()).unwrap();
        let mut permissions = fs::metadata(&first).unwrap().permissions();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            permissions.set_mode(permissions.mode() | 0o200);
        }
        #[cfg(windows)]
        #[allow(clippy::permissions_set_readonly_false)]
        permissions.set_readonly(false);
        fs::set_permissions(&first, permissions).unwrap();
        fs::write(&first, b"EVIL!!").unwrap();
        let mut bytes = [0; 6];
        source.read_exact_at(0, &mut bytes).unwrap();
        assert_eq!(&bytes, b"HEADER");
        assert!(SparseSource::open(&store_root, manifest).is_err());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn malformed_manifests_and_false_source_provenance_are_rejected() {
        let root = temp_root();
        let (mut manifest, original) = fixture(&root);
        let mut noncanonical = manifest.encode().unwrap();
        noncanonical.push(b' ');
        assert!(SparseManifest::decode(&noncanonical).is_err());
        manifest.ranges[1].source_offset = 3;
        assert!(manifest.encode().is_err());
        manifest.ranges[1].source_offset = 17;
        manifest.source_sha256 = "0".repeat(64);
        let source = SparseSource::open(&root.join("store"), manifest).unwrap();
        assert!(
            source
                .verify_original(&mut File::open(original).unwrap())
                .is_err()
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_valid_source_digest_does_not_excuse_a_wrong_range_mapping() {
        let root = temp_root();
        let (mut manifest, original) = fixture(&root);
        manifest.ranges[1].source_offset = 16;
        let source = SparseSource::open(&root.join("store"), manifest).unwrap();
        assert!(
            source
                .verify_original(&mut File::open(original).unwrap())
                .unwrap_err()
                .to_string()
                .contains("sparse pack differs from original source")
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn manifest_bounds_are_enforced_before_pack_open() {
        let root = temp_root();
        let (mut manifest, _) = fixture(&root);
        manifest.ranges[0].pack_offset = MAX_PACK_BYTES;
        assert!(manifest.encode().is_err());
        manifest.ranges[0].pack_offset = 0;
        manifest.source_uuid = Some("F".repeat(32));
        assert!(manifest.encode().is_err());
        manifest.source_uuid = None;
        manifest.ranges = (0..=MAX_RANGES)
            .map(|index| RangeRecord {
                source_offset: index as u64,
                length: 1,
                pack_sha256: "0".repeat(64),
                pack_offset: 0,
            })
            .collect();
        manifest.source_size = MAX_RANGES as u64 + 1;
        assert!(manifest.encode().is_err());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn nested_io_gap_error_remains_typed_for_partial_status() {
        let gap = SparseReadError::UnavailableRange {
            source_index: 61,
            offset: 4096,
            length: 8,
        };
        let error = anyhow::Error::new(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, gap))
            .context("reading selected cache image");
        assert_eq!(
            sparse_read_error(&error),
            Some(&SparseReadError::UnavailableRange {
                source_index: 61,
                offset: 4096,
                length: 8
            })
        );
    }

    #[test]
    fn same_size_original_mutation_during_verification_is_rejected() {
        let root = temp_root();
        let (manifest, original) = fixture(&root);
        let source = SparseSource::open(&root.join("store"), manifest).unwrap();
        let mut admitted = File::open(&original).unwrap();
        let error = source
            .verified_original_digest_inner(&mut admitted, || {
                fs::write(&original, b"LEADER____gap____TEXT__tail").unwrap();
            })
            .unwrap_err();
        let reason = error.to_string();
        assert!(
            reason.contains("original source identity changed")
                || reason.contains("sparse pack differs from original source"),
            "{error:#}"
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn a_pack_can_map_two_adjacent_original_ranges_without_cursor_state() {
        let root = temp_root();
        let pack = root.join("pack");
        fs::write(&pack, b"abcdef").unwrap();
        let snapshot = store::snapshot_input(&pack, &root.join("store"), MAX_PACK_BYTES).unwrap();
        let manifest = SparseManifest {
            magic: MAGIC.to_owned(),
            version: VERSION,
            source_index: 0,
            source_role: SourceRole::Main,
            source_uuid: None,
            source_size: 10,
            source_sha256: "1".repeat(64),
            ranges: vec![
                RangeRecord {
                    source_offset: 2,
                    length: 3,
                    pack_sha256: snapshot.binary_id.clone(),
                    pack_offset: 0,
                },
                RangeRecord {
                    source_offset: 5,
                    length: 3,
                    pack_sha256: snapshot.binary_id,
                    pack_offset: 3,
                },
            ],
        };
        let source = SparseSource::open(&root.join("store"), manifest).unwrap();
        let mut bytes = [0; 6];
        source.read_exact_at(2, &mut bytes).unwrap();
        assert_eq!(&bytes, b"abcdef");
        fs::remove_dir_all(root).unwrap();
    }
}
