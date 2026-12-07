//! A small verified container for derived navigation indexes.
//!
//! Layout, all integers little-endian:
//!
//! | bytes            | content                                   |
//! |------------------|-------------------------------------------|
//! | 8                | magic                                     |
//! | 4                | section count `n`                         |
//! | 8 * n            | byte length of each section               |
//! | sum of lengths   | section bytes, in order                   |
//! | 32               | SHA-256 of every preceding byte           |
//!
//! The digest is the artifact ID. A file is derived from a verified input
//! snapshot and a fixed profile, so it is written without `fsync`: a torn or
//! modified file fails verification on the next read and is rebuilt.

use std::{
    fs::{self, File},
    io::{Read, Write},
    ops::Range,
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
};

use anyhow::{Context, Result, bail, ensure};
use sha2_fast::{Digest as FastDigest, Sha256 as FastSha256};

const DIGEST_BYTES: usize = 32;
const MAX_SECTIONS: usize = 16;

/// A file read in full and verified against its trailing digest.
pub(crate) struct Loaded {
    bytes: Vec<u8>,
    sections: Vec<Range<usize>>,
    /// Lowercase hexadecimal SHA-256 of the content.
    pub id: String,
}

impl Loaded {
    pub fn section(&self, index: usize) -> &[u8] {
        self.sections
            .get(index)
            .map_or(&[][..], |range| &self.bytes[range.clone()])
    }

    pub fn byte_len(&self) -> usize {
        self.bytes.len()
    }
}

/// Why a present file was not returned.
pub(crate) enum ReadOutcome {
    Loaded(Loaded),
    Absent,
    /// The file exists but is truncated, oversized, or fails its digest.
    Damaged(String),
}

/// Read and verify a container. `max_bytes` bounds the allocation.
pub(crate) fn read(path: &Path, magic: &[u8; 8], max_bytes: u64) -> Result<ReadOutcome> {
    read_with_admission(path, magic, max_bytes, |_| Ok(()))
}

pub(crate) fn read_with_admission(
    path: &Path,
    magic: &[u8; 8],
    max_bytes: u64,
    admission: impl FnOnce(&File) -> Result<()>,
) -> Result<ReadOutcome> {
    let mut file = match File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(ReadOutcome::Absent);
        }
        Err(error) => return Err(error).with_context(|| format!("opening {}", path.display())),
    };
    admission(&file)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Ok(ReadOutcome::Damaged("not a regular file".to_owned()));
    }
    let size = metadata.len();
    if size > max_bytes {
        return Ok(ReadOutcome::Damaged(format!(
            "file is {size} bytes, above the {max_bytes} byte read bound"
        )));
    }
    let mut bytes = Vec::with_capacity(size as usize);
    // The length is checked again after the read, so a file that grows
    // while it is read cannot exceed the bound.
    Read::by_ref(&mut file)
        .take(max_bytes + 1)
        .read_to_end(&mut bytes)?;
    Ok(match parse(bytes, magic, max_bytes) {
        Ok(loaded) => ReadOutcome::Loaded(loaded),
        Err(error) => ReadOutcome::Damaged(format!("{error:#}")),
    })
}

fn parse(bytes: Vec<u8>, magic: &[u8; 8], max_bytes: u64) -> Result<Loaded> {
    ensure!(bytes.len() as u64 <= max_bytes, "file grew past its bound");
    ensure!(
        bytes.len() >= magic.len() + 4 + DIGEST_BYTES,
        "file is truncated"
    );
    ensure!(&bytes[..8] == magic, "file has a different magic");
    let body = bytes.len() - DIGEST_BYTES;
    let digest = FastSha256::digest(&bytes[..body]);
    ensure!(
        digest[..] == bytes[body..],
        "content does not match its digest"
    );
    let count = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    ensure!(count <= MAX_SECTIONS, "too many sections");
    let mut at = 12 + 8 * count;
    ensure!(at <= body, "section table is truncated");
    let mut sections = Vec::with_capacity(count);
    for index in 0..count {
        let field = 12 + 8 * index;
        let length = u64::from_le_bytes(bytes[field..field + 8].try_into().unwrap());
        let length = usize::try_from(length).context("section length overflow")?;
        let end = at.checked_add(length).context("section length overflow")?;
        ensure!(end <= body, "section exceeds the file");
        sections.push(at..end);
        at = end;
    }
    ensure!(at == body, "file has bytes outside its sections");
    Ok(Loaded {
        id: digest.iter().map(|byte| format!("{byte:02x}")).collect(),
        bytes,
        sections,
    })
}

fn header(magic: &[u8; 8], sections: &[&[u8]]) -> Result<Vec<u8>> {
    if sections.len() > MAX_SECTIONS {
        bail!("too many sections");
    }
    let mut head = Vec::with_capacity(12 + 8 * sections.len());
    head.extend_from_slice(magic);
    head.extend_from_slice(&(sections.len() as u32).to_le_bytes());
    for section in sections {
        head.extend_from_slice(&(section.len() as u64).to_le_bytes());
    }
    Ok(head)
}

/// Assemble a generated index once for immediate queries and optional publication.
pub(crate) fn pack(magic: &[u8; 8], parts: &[&[u8]], max_bytes: u64) -> Result<Loaded> {
    let mut bytes = header(magic, parts)?;
    let total = parts
        .iter()
        .try_fold(bytes.len() + DIGEST_BYTES, |total, part| {
            total.checked_add(part.len()).context("index size overflow")
        })?;
    ensure!(total as u64 <= max_bytes, "index exceeds its byte bound");
    bytes.reserve_exact(total - bytes.len());
    let mut sections = Vec::with_capacity(parts.len());
    for part in parts {
        let start = bytes.len();
        bytes.extend_from_slice(part);
        sections.push(start..bytes.len());
    }
    let digest = FastSha256::digest(&bytes);
    bytes.extend_from_slice(&digest);
    Ok(Loaded {
        bytes,
        sections,
        id: digest.iter().map(|byte| format!("{byte:02x}")).collect(),
    })
}

pub(crate) fn publish_loaded(path: &Path, loaded: &Loaded) -> Result<()> {
    publish(path, |file| Ok(file.write_all(&loaded.bytes)?))
}

/// Publish a container by writing a sibling temporary file and renaming it
/// over `path`. Returns the content ID.
pub(crate) fn write(path: &Path, magic: &[u8; 8], sections: &[&[u8]]) -> Result<String> {
    let head = header(magic, sections)?;
    publish(path, |file| {
        let mut hasher = FastSha256::new();
        hasher.update(&head);
        file.write_all(&head)?;
        for section in sections {
            hasher.update(section);
            file.write_all(section)?;
        }
        let digest = hasher.finalize();
        file.write_all(&digest)?;
        Ok(digest.iter().map(|byte| format!("{byte:02x}")).collect())
    })
}

fn publish<T>(path: &Path, write: impl FnOnce(&mut File) -> Result<T>) -> Result<T> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let directory = path.parent().context("index path has no parent")?;
    fs::create_dir_all(directory)?;
    let temporary = directory.join(format!(
        ".{}.{}.{}.tmp",
        path.file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("index"),
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let result: Result<T> = (|| {
        let mut file = File::create(&temporary)?;
        let written = write(&mut file)?;
        file.flush()?;
        drop(file);
        fs::rename(&temporary, path)?;
        Ok(written)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result.with_context(|| format!("publishing {}", path.display()))
}

pub(crate) fn u32_at(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

pub(crate) fn u64_at(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    fn scratch(name: &str) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!(
            "zword-navfile-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&path).unwrap();
        path
    }

    #[test]
    fn round_trips_sections_and_rejects_every_single_byte_change() {
        let directory = scratch("roundtrip");
        let path = directory.join("index.bin");
        let magic = b"ZWTEST01";
        let id = write(&path, magic, &[b"alpha", b"", b"gamma-delta"]).unwrap();
        let ReadOutcome::Loaded(loaded) = read(&path, magic, 1 << 20).unwrap() else {
            panic!("a fresh file must load");
        };
        assert_eq!(loaded.id, id);
        assert_eq!(loaded.section(0), b"alpha");
        assert_eq!(loaded.section(1), b"");
        assert_eq!(loaded.section(2), b"gamma-delta");
        assert_eq!(loaded.section(3), b"");
        // 8 magic + 4 count + 3 * 8 lengths + 16 payload + 32 digest.
        assert_eq!(loaded.byte_len(), 8 + 4 + 24 + 16 + 32);
        // The ID is the SHA-256 of everything before the trailer.
        let original = fs::read(&path).unwrap();
        let body = &original[..original.len() - 32];
        assert_eq!(id, format!("{:x}", Sha256::digest(body)));

        for index in 0..original.len() {
            let mut damaged = original.clone();
            damaged[index] ^= 0x40;
            fs::write(&path, &damaged).unwrap();
            assert!(
                matches!(
                    read(&path, magic, 1 << 20).unwrap(),
                    ReadOutcome::Damaged(_)
                ),
                "a flipped bit at byte {index} must be detected"
            );
        }
        for length in [0, 11, original.len() - 1] {
            fs::write(&path, &original[..length]).unwrap();
            assert!(matches!(
                read(&path, magic, 1 << 20).unwrap(),
                ReadOutcome::Damaged(_)
            ));
        }
        fs::write(&path, &original).unwrap();
        assert!(matches!(
            read(&path, b"OTHERMAG", 1 << 20).unwrap(),
            ReadOutcome::Damaged(_)
        ));
        assert!(matches!(
            read(&path, magic, 16).unwrap(),
            ReadOutcome::Damaged(_)
        ));
        assert!(matches!(
            read(&directory.join("missing.bin"), magic, 16).unwrap(),
            ReadOutcome::Absent
        ));
        let _ = fs::remove_dir_all(directory);
    }
}
