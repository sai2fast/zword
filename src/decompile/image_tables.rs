//! Whole-image tables of the decompiler, kept in the store.
//!
//! Some layers of a decompilation ask questions about the whole image: who
//! calls a function (`return_uses::CallerIndex`), what the callers hand on
//! (`return_uses::call_pointers::Answers`), which routines are known library
//! code. Each answer is read from every byte of the image's code, so the
//! first new function a process decompiles used to pay for all of them, and
//! the next process paid again. A stored image keeps them beside its
//! function index: `objects/<aa>/<binary id>/tables/v1/<kind>-<key>.bin`.
//!
//! A file is a cache and no new fact, by the rules of the census of C++
//! names (`itanium_census_store`). Its name is a digest of the binary, the
//! kind, this format's version, the package version, the build's commit and
//! the callee source's digest, so another build names another file. It is
//! framed with its SHA-256 and published as the class model's files are
//! (`classes::persist`). A file that is missing, damaged or not of the
//! expected form is ignored, and the table is built from the image again.
//! Writing a table removes the one of its kind that another build wrote.

use crate::classes::persist;
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

/// Version of the bodies: bump when a field, the meaning of one, or what a
/// builder reads changes.
const VERSION: u32 = 1;
/// A larger table is not kept.
const MAX_BYTES: u64 = 512 * 1024 * 1024;
pub(crate) const LEAF: [&str; 2] = ["tables", "v1"];

/// Where the tables of one stored image are kept.
#[derive(Debug, Clone)]
pub(crate) struct TableStore {
    root: PathBuf,
    binary_id: String,
}

impl TableStore {
    pub(crate) fn new(root: &Path, binary_id: &str) -> Self {
        Self {
            root: root.to_owned(),
            binary_id: binary_id.to_ascii_lowercase(),
        }
    }

    fn path(&self, kind: &str, create: bool) -> Option<(PathBuf, PathBuf)> {
        let directory =
            persist::cache_directory(&self.root, &self.binary_id, LEAF, &["tmp"], create)
                .ok()??;
        let source = super::callees::source_digest_for_profile(super::profile::current().id);
        let mut hasher = Sha256::new();
        for part in [
            "zword-image-table",
            kind,
            &VERSION.to_string(),
            env!("CARGO_PKG_VERSION"),
            env!("ZWORD_BUILD_COMMIT"),
            &self.binary_id,
            source,
        ] {
            hasher.update((part.len() as u64).to_le_bytes());
            hasher.update(part.as_bytes());
        }
        let file = directory.join(format!("{kind}-{:x}.bin", hasher.finalize()));
        Some((directory, file))
    }

    /// The table of `kind` an earlier process kept, when `decode` accepts
    /// all of its body and it was built from inputs with this fingerprint.
    pub(crate) fn load<T>(
        &self,
        kind: &str,
        fingerprint: u64,
        decode: impl FnOnce(&mut Reader<'_>) -> Option<T>,
    ) -> Option<T> {
        // Under the recompute policy a store this installation did not
        // produce answers nothing.
        if crate::store::trust::cache_policy()
            == crate::store::trust::CachePolicy::RecomputeUnauthenticated
            && crate::store::trust::origin(&self.root) != crate::store::trust::Origin::Local
        {
            return None;
        }
        let (_, file) = self.path(kind, false)?;
        let body = persist::read_framed(&self.root, &file, MAX_BYTES).ok()??;
        let mut reader = Reader(&body);
        if reader.u64()? != fingerprint {
            return None;
        }
        let table = decode(&mut reader)?;
        reader.0.is_empty().then_some(table)
    }

    /// Keep a table for the next process. A store that cannot be written
    /// keeps nothing.
    pub(crate) fn save(&self, kind: &str, fingerprint: u64, encode: impl FnOnce(&mut Writer)) {
        let mut writer = Writer(Vec::new());
        writer.u64(fingerprint);
        encode(&mut writer);
        if writer.0.len() as u64 > MAX_BYTES {
            return;
        }
        let Some((directory, file)) = self.path(kind, true) else {
            return;
        };
        persist::sweep_staging(&directory);
        if persist::publish(&directory, &file, &writer.0).is_ok() {
            remove_replaced(&directory, &file, kind);
        }
    }
}

/// Remove the tables of `kind` that other builds wrote: this build never
/// reads them, and a caller index is tens of megabytes.
fn remove_replaced(directory: &Path, current: &Path, kind: &str) {
    for entry in std::fs::read_dir(directory).into_iter().flatten().flatten() {
        let name = entry.file_name();
        let replaced = name
            .to_str()
            .and_then(|name| {
                name.strip_prefix(kind)?
                    .strip_prefix('-')?
                    .strip_suffix(".bin")
            })
            .is_some_and(|key| key.len() == 64 && key.bytes().all(|byte| byte.is_ascii_hexdigit()));
        if replaced && current.file_name() != Some(&name) {
            let _ = std::fs::remove_file(entry.path());
        }
    }
}

/// The table of `kind`: kept by an earlier process, or built now and kept
/// for the next one. Without a store it is built.
pub(crate) fn kept<T>(
    store: Option<&TableStore>,
    kind: &str,
    fingerprint: u64,
    encode: impl FnOnce(&T, &mut Writer),
    decode: impl FnOnce(&mut Reader<'_>) -> Option<T>,
    build: impl FnOnce() -> T,
) -> T {
    let Some(store) = store else {
        return build();
    };
    if let Some(table) = store.load(kind, fingerprint, decode) {
        return table;
    }
    let table = build();
    store.save(kind, fingerprint, |writer| encode(&table, writer));
    table
}

/// Little-endian fields of a body, in order.
pub(crate) struct Writer(Vec<u8>);

impl Writer {
    pub(crate) fn u8(&mut self, value: u8) {
        self.0.push(value);
    }

    pub(crate) fn u32(&mut self, value: u32) {
        self.0.extend_from_slice(&value.to_le_bytes());
    }

    pub(crate) fn u64(&mut self, value: u64) {
        self.0.extend_from_slice(&value.to_le_bytes());
    }

    pub(crate) fn bytes(&mut self, bytes: &[u8]) {
        self.0.extend_from_slice(bytes);
    }

    pub(crate) fn text(&mut self, text: &str) {
        self.u64(text.len() as u64);
        self.bytes(text.as_bytes());
    }

    pub(crate) fn list<T>(&mut self, rows: &[T], mut row: impl FnMut(&mut Self, &T)) {
        self.u64(rows.len() as u64);
        for value in rows {
            row(self, value);
        }
    }
}

/// Reads what [`Writer`] wrote; every read past the end is `None`.
pub(crate) struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    pub(crate) fn array<const N: usize>(&mut self) -> Option<[u8; N]> {
        let (head, rest) = self.0.split_first_chunk::<N>()?;
        self.0 = rest;
        Some(*head)
    }

    pub(crate) fn u8(&mut self) -> Option<u8> {
        self.array::<1>().map(|[byte]| byte)
    }

    pub(crate) fn flag(&mut self) -> Option<bool> {
        match self.u8()? {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }

    pub(crate) fn u16(&mut self) -> Option<u16> {
        self.array().map(u16::from_le_bytes)
    }

    pub(crate) fn u32(&mut self) -> Option<u32> {
        self.array().map(u32::from_le_bytes)
    }

    pub(crate) fn u64(&mut self) -> Option<u64> {
        self.array().map(u64::from_le_bytes)
    }

    pub(crate) fn text(&mut self) -> Option<&'a str> {
        let length = usize::try_from(self.u64()?).ok()?;
        let (text, rest) = self.0.split_at_checked(length)?;
        self.0 = rest;
        std::str::from_utf8(text).ok()
    }

    /// A list of rows that take at least `least` bytes each, which bounds
    /// the allocation by the body's length.
    pub(crate) fn list<T>(
        &mut self,
        least: usize,
        mut row: impl FnMut(&mut Self) -> Option<T>,
    ) -> Option<Vec<T>> {
        let count = usize::try_from(self.u64()?).ok()?;
        if count > self.0.len() / least.max(1) {
            return None;
        }
        let mut rows = Vec::with_capacity(count);
        for _ in 0..count {
            rows.push(row(self)?);
        }
        Some(rows)
    }
}

/// Whether the rows ascend strictly by `key`, as binary searches rely on.
pub(crate) fn ascending<T, K: Ord>(rows: &[T], key: impl Fn(&T) -> K) -> bool {
    rows.windows(2).all(|pair| key(&pair[0]) < key(&pair[1]))
}

#[cfg(test)]
#[path = "image_tables_tests.rs"]
mod tests;
