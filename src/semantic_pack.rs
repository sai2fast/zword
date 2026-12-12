use std::collections::VecDeque;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, ensure};

pub(crate) const MAX_PACK_BYTES: u64 = 16 * 1024 * 1024 * 1024;
const SEMANTIC_MAGIC: [u8; 8] = *b"ZWDSEM01";
const GRAPH_MAGIC: [u8; 8] = *b"ZWDGRF01";
const FOOTER_BYTES: u64 = 16;
const MAX_CACHED_MANIFESTS: usize = 24;

pub(crate) struct ManifestCache<T> {
    state: Mutex<ManifestCacheState<T>>,
    max_encoded_bytes: usize,
}

struct ManifestCacheState<T> {
    entries: VecDeque<CachedManifest<T>>,
    encoded_bytes: usize,
}

struct CachedManifest<T> {
    artifact_id: String,
    payload_bytes: u64,
    encoded: Arc<Vec<u8>>,
    manifest: Arc<T>,
}

impl<T> ManifestCache<T> {
    pub(crate) const fn new(max_encoded_bytes: usize) -> Self {
        Self {
            state: Mutex::new(ManifestCacheState {
                entries: VecDeque::new(),
                encoded_bytes: 0,
            }),
            max_encoded_bytes,
        }
    }

    /// Drop every cached entry, for measurements of cold reads.
    #[cfg(test)]
    pub(crate) fn clear(&self) {
        if let Ok(mut state) = self.state.lock() {
            state.entries.clear();
            state.encoded_bytes = 0;
        }
    }

    /// The decoder must authenticate and validate the supplied manifest bytes.
    /// A hit still requires the same bytes and payload length from this open pack.
    pub(crate) fn get_or_decode(
        &self,
        artifact_id: &str,
        payload_bytes: u64,
        encoded: Vec<u8>,
        decode_verified: impl FnOnce(&[u8]) -> Result<T>,
    ) -> Result<Arc<T>> {
        let cacheable = encoded.len() <= self.max_encoded_bytes;
        let same_pack = |entry: &CachedManifest<T>| {
            entry.artifact_id == artifact_id && entry.payload_bytes == payload_bytes
        };
        if cacheable {
            let hit = self.state.lock().ok().and_then(|state| {
                state
                    .entries
                    .iter()
                    .find(|entry| same_pack(entry))
                    .map(|entry| (Arc::clone(&entry.encoded), Arc::clone(&entry.manifest)))
            });
            if let Some((bytes, manifest)) = hit
                && *bytes == encoded
            {
                return Ok(manifest);
            }
        }

        let manifest = Arc::new(decode_verified(&encoded)?);
        let mut evicted = Vec::new();
        if cacheable
            && let Ok(mut state) = self.state.lock()
            && !state.entries.iter().any(same_pack)
        {
            while state.entries.len() >= MAX_CACHED_MANIFESTS
                || state.encoded_bytes > self.max_encoded_bytes - encoded.len()
            {
                let entry = state
                    .entries
                    .pop_front()
                    .expect("cache budget requires an entry");
                state.encoded_bytes -= entry.encoded.len();
                evicted.push(entry);
            }
            state.encoded_bytes += encoded.len();
            state.entries.push_back(CachedManifest {
                artifact_id: artifact_id.to_owned(),
                payload_bytes,
                encoded: Arc::new(encoded),
                manifest: Arc::clone(&manifest),
            });
        }
        Ok(manifest)
    }
}

pub(crate) fn append_manifest(
    writer: &mut impl Write,
    payload_bytes: u64,
    manifest: &[u8],
) -> Result<()> {
    append_pack_manifest(
        writer,
        payload_bytes,
        manifest,
        SEMANTIC_MAGIC,
        "semantic pack",
    )
}

pub(crate) fn append_graph_manifest(
    writer: &mut impl Write,
    payload_bytes: u64,
    manifest: &[u8],
) -> Result<()> {
    append_pack_manifest(writer, payload_bytes, manifest, GRAPH_MAGIC, "graph pack")
}

fn append_pack_manifest(
    writer: &mut impl Write,
    payload_bytes: u64,
    manifest: &[u8],
    magic: [u8; 8],
    pack: &str,
) -> Result<()> {
    let manifest_bytes = u64::try_from(manifest.len())?;
    ensure!(manifest_bytes > 0, "{pack} manifest is empty");
    let pack_bytes = payload_bytes
        .checked_add(manifest_bytes)
        .and_then(|bytes| bytes.checked_add(FOOTER_BYTES))
        .with_context(|| format!("{pack} size overflow"))?;
    ensure!(pack_bytes <= MAX_PACK_BYTES, "{pack} exceeds size limit");

    writer
        .write_all(manifest)
        .with_context(|| format!("write {pack} manifest"))?;
    let mut footer = [0; FOOTER_BYTES as usize];
    footer[..8].copy_from_slice(&magic);
    footer[8..].copy_from_slice(&manifest_bytes.to_le_bytes());
    writer
        .write_all(&footer)
        .with_context(|| format!("write {pack} footer"))?;
    Ok(())
}

pub(crate) fn read_manifest(file: &mut File, max_manifest_bytes: u64) -> Result<(u64, Vec<u8>)> {
    read_pack_manifest(file, max_manifest_bytes, SEMANTIC_MAGIC, "semantic pack")
}

/// Read and verify the trailing semantic-pack manifest directly from an
/// in-memory byte slice without copying the manifest bytes.
pub(crate) fn read_manifest_slice(bytes: &[u8], max_manifest_bytes: u64) -> Result<(u64, &[u8])> {
    let pack_bytes = bytes.len() as u64;
    ensure!(
        pack_bytes <= MAX_PACK_BYTES,
        "semantic pack exceeds size limit"
    );
    let footer_offset = pack_bytes
        .checked_sub(FOOTER_BYTES)
        .context("semantic pack footer is truncated")?;
    let footer = &bytes[footer_offset as usize..];
    let (magic, encoded_length) = footer.split_at(8);
    ensure!(
        magic == SEMANTIC_MAGIC,
        "invalid semantic pack footer magic"
    );
    let manifest_bytes = u64::from_le_bytes(encoded_length.try_into()?);
    ensure!(
        (1..=max_manifest_bytes).contains(&manifest_bytes),
        "semantic pack manifest length is outside the allowed range"
    );
    let payload_bytes = footer_offset
        .checked_sub(manifest_bytes)
        .context("semantic pack manifest is truncated")?;
    let manifest = &bytes[payload_bytes as usize..footer_offset as usize];
    Ok((payload_bytes, manifest))
}

pub(crate) fn read_graph_manifest(
    file: &mut File,
    max_manifest_bytes: u64,
) -> Result<(u64, Vec<u8>)> {
    read_pack_manifest(file, max_manifest_bytes, GRAPH_MAGIC, "graph pack")
}

fn read_pack_manifest(
    file: &mut File,
    max_manifest_bytes: u64,
    expected_magic: [u8; 8],
    pack: &str,
) -> Result<(u64, Vec<u8>)> {
    let metadata = file.metadata().with_context(|| format!("stat {pack}"))?;
    ensure!(metadata.is_file(), "{pack} is not a regular file");
    let pack_bytes = metadata.len();
    ensure!(pack_bytes <= MAX_PACK_BYTES, "{pack} exceeds size limit");
    let footer_offset = pack_bytes
        .checked_sub(FOOTER_BYTES)
        .with_context(|| format!("{pack} footer is truncated"))?;
    file.seek(SeekFrom::Start(footer_offset))?;
    let mut footer = [0; FOOTER_BYTES as usize];
    file.read_exact(&mut footer)
        .with_context(|| format!("read {pack} footer"))?;
    let (magic, encoded_length) = footer.split_at(8);
    ensure!(magic == expected_magic, "invalid {pack} footer magic");
    let manifest_bytes = u64::from_le_bytes(encoded_length.try_into()?);
    ensure!(
        (1..=max_manifest_bytes).contains(&manifest_bytes),
        "{pack} manifest length is outside the allowed range"
    );
    let payload_bytes = footer_offset
        .checked_sub(manifest_bytes)
        .with_context(|| format!("{pack} manifest is truncated"))?;
    let manifest_len = usize::try_from(manifest_bytes)?;
    let mut manifest = Vec::new();
    manifest
        .try_reserve_exact(manifest_len)
        .with_context(|| format!("allocate {pack} manifest"))?;
    manifest.resize(manifest_len, 0);
    file.seek(SeekFrom::Start(payload_bytes))?;
    file.read_exact(&mut manifest)
        .with_context(|| format!("read {pack} manifest"))?;
    Ok((payload_bytes, manifest))
}

#[cfg(test)]
mod tests {
    use std::fs::{self, OpenOptions};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;

    #[test]
    fn cached_manifest_matches_current_bytes_and_payload_length() -> Result<()> {
        let cache = ManifestCache::new(12);
        let encoded = b"first".to_vec();
        let first = cache.get_or_decode("id", 7, encoded.clone(), |_| Ok(1))?;
        let hit = cache.get_or_decode("id", 7, encoded.clone(), |_| panic!("cache miss"))?;
        assert!(Arc::ptr_eq(&first, &hit));
        assert!(
            cache
                .get_or_decode("id", 7, b"other".to_vec(), |_| anyhow::bail!("wrong bytes"))
                .is_err()
        );
        assert!(
            cache
                .get_or_decode("id", 8, encoded.clone(), |_| anyhow::bail!("wrong length"))
                .is_err()
        );

        cache.get_or_decode("another id", 9, b"replacement".to_vec(), |_| Ok(2))?;
        let restored = cache.get_or_decode("id", 7, encoded, |_| Ok(1))?;
        assert!(!Arc::ptr_eq(&first, &restored));
        Ok(())
    }

    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

    struct TempPack(PathBuf);

    impl TempPack {
        fn new() -> Result<(Self, File)> {
            let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
            let id = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "zword-semantic-pack-test-{}-{now}-{id}",
                std::process::id()
            ));
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .open(&path)?;
            Ok((Self(path), file))
        }
    }

    impl Drop for TempPack {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    #[test]
    fn manifest_reader_rejects_invalid_footer_and_length() -> Result<()> {
        let (_temp, mut file) = TempPack::new()?;
        file.write_all(b"payload")?;
        assert!(read_manifest(&mut file, 16).is_err());
        file.seek(SeekFrom::End(0))?;
        append_manifest(&mut file, 7, b"{}")?;
        assert_eq!(read_manifest(&mut file, 2)?, (7, b"{}".to_vec()));
        assert!(read_manifest(&mut file, 1).is_err());

        file.seek(SeekFrom::End(-8))?;
        file.write_all(&0_u64.to_le_bytes())?;
        assert!(read_manifest(&mut file, 16).is_err());
        file.seek(SeekFrom::End(-8))?;
        file.write_all(&10_u64.to_le_bytes())?;
        assert!(read_manifest(&mut file, 16).is_err());
        file.seek(SeekFrom::End(-16))?;
        file.write_all(b"invalid!")?;
        file.write_all(&2_u64.to_le_bytes())?;
        assert!(read_manifest(&mut file, 16).is_err());
        Ok(())
    }

    #[test]
    fn graph_and_semantic_manifests_use_distinct_magic() -> Result<()> {
        let (_semantic_temp, mut semantic_file) = TempPack::new()?;
        append_manifest(&mut semantic_file, 0, b"{}")?;
        assert!(read_graph_manifest(&mut semantic_file, 2).is_err());

        let (_graph_temp, mut graph_file) = TempPack::new()?;
        graph_file.write_all(b"payload")?;
        append_graph_manifest(&mut graph_file, 7, b"{}")?;
        assert_eq!(
            read_graph_manifest(&mut graph_file, 2)?,
            (7, b"{}".to_vec())
        );
        assert!(read_manifest(&mut graph_file, 2).is_err());
        graph_file.seek(SeekFrom::End(-(FOOTER_BYTES as i64)))?;
        let mut footer = [0; FOOTER_BYTES as usize];
        graph_file.read_exact(&mut footer)?;
        assert_eq!(&footer, b"ZWDGRF01\x02\0\0\0\0\0\0\0");
        Ok(())
    }

    #[test]
    fn manifest_writer_checks_pack_size_before_writing() -> Result<()> {
        let mut bytes = Vec::new();
        for (payload_bytes, manifest) in [(MAX_PACK_BYTES, &b"{}"[..]), (u64::MAX, b"{}"), (0, b"")]
        {
            assert!(append_manifest(&mut bytes, payload_bytes, manifest).is_err());
            assert!(bytes.is_empty());
        }
        append_manifest(&mut bytes, MAX_PACK_BYTES - FOOTER_BYTES - 2, b"{}")?;
        assert_eq!(bytes, b"{}ZWDSEM01\x02\0\0\0\0\0\0\0");
        Ok(())
    }
}
