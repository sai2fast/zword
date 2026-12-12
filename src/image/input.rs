use std::fs::File;
use std::io::{self, Cursor, ErrorKind, Read, Seek, SeekFrom};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};

use sha2_fast::{Digest, Sha256};

use crate::fast_hash::{encode_sha256_hex, sha256_bytes};

use crate::dyld_sparse::SparseSource;

/// Bytes per page of a [`PagedSnapshot`].
const PAGE_BYTES: usize = 4096;

/// Maximum resident pages kept in one shared [`PagedSnapshot`] cache
/// (32,768 * 4 KiB = 128 MiB), bounded by the snapshot's own page count.
pub(crate) const MAX_SHARED_SNAPSHOT_PAGES: usize = 32_768;

/// Shared resident page budget of a [`PagedSnapshot`] of `len` bytes across
/// `workers` sweep threads: up to 16 MiB (4,096 pages) per worker, capped at
/// 128 MiB and never more than the snapshot's own page count (at least 64
/// pages). This eliminates cross-worker thrashing and repeated SHA-256
/// page re-verification on large binaries while keeping RSS strictly bounded.
pub(crate) fn shared_page_budget(len: u64, workers: usize) -> usize {
    let file_pages = usize::try_from(len.div_ceil(PAGE_BYTES as u64)).unwrap_or(usize::MAX);
    let worker_cap = workers.max(1).saturating_mul(4096);
    file_pages
        .min(worker_cap)
        .min(MAX_SHARED_SNAPSHOT_PAGES)
        .max(64)
}

/// Pages of a [`PagedSnapshot`] of `len` bytes kept resident per sweep
/// worker: an eighth of the snapshot, at least 256 KiB and at most 1 MiB.
/// A worker reads around the function it analyzes and the callees and data
/// that function names, so what it needs at once grows with the image far
/// more slowly than the image does.
#[cfg(test)]
pub(crate) fn pages_per_worker(len: u64) -> usize {
    usize::try_from(len / PAGE_BYTES as u64 / 8)
        .unwrap_or(usize::MAX)
        .clamp(64, 256)
}

/// One image reader used by both native metadata parsers and mapped byte reads.
pub(crate) enum ImageInput {
    File(File),
    Owned(Cursor<Arc<[u8]>>),
    /// A verified snapshot paged from its file, and this reader's position.
    Paged(Arc<PagedSnapshot>, u64),
    /// Verified sparse source ranges and this reader's logical position.
    Sparse(Arc<SparseSource>, u64),
}

impl From<File> for ImageInput {
    fn from(file: File) -> Self {
        Self::File(file)
    }
}

fn unexpected_eof() -> io::Error {
    io::Error::new(ErrorKind::UnexpectedEof, "failed to fill whole buffer")
}

impl ImageInput {
    pub(crate) fn from_bytes(bytes: Arc<[u8]>) -> Self {
        Self::Owned(Cursor::new(bytes))
    }

    pub(crate) fn from_paged(snapshot: Arc<PagedSnapshot>) -> Self {
        Self::Paged(snapshot, 0)
    }

    pub(crate) fn from_sparse(source: Arc<SparseSource>) -> Self {
        Self::Sparse(source, 0)
    }

    pub(super) fn owned_bytes(&self) -> Option<&Arc<[u8]>> {
        match self {
            Self::File(_) | Self::Paged(..) | Self::Sparse(..) => None,
            Self::Owned(cursor) => Some(cursor.get_ref()),
        }
    }

    /// Whether this reader can reopen one standalone native image from the
    /// same verified bytes. A sparse cache needs all of its source handles.
    pub(crate) fn is_verified_capture(&self) -> bool {
        matches!(self, Self::Owned(_) | Self::Paged(..))
    }

    /// A reader at the start of the same verified capture: bytes that were
    /// checked against the binary ID and cannot change under the reader.
    /// `None` for a plain file.
    pub(crate) fn verified_capture(&self) -> Option<Self> {
        match self {
            Self::File(_) | Self::Sparse(..) => None,
            Self::Owned(cursor) => Some(Self::from_bytes(Arc::clone(cursor.get_ref()))),
            Self::Paged(snapshot, _) => Some(Self::from_paged(Arc::clone(snapshot))),
        }
    }

    /// The process-unique identity of a paged verified capture. Every reader
    /// with one identity reads the same bytes for as long as it lives: a
    /// page that no longer matches its digest fails the read.
    pub(crate) fn capture_id(&self) -> Option<u64> {
        match self {
            Self::File(_) | Self::Owned(_) | Self::Sparse(..) => None,
            Self::Paged(snapshot, _) => Some(snapshot.id),
        }
    }

    /// The image tables shared by every handle on a paged verified capture.
    pub(super) fn capture_tables(&self) -> Option<Arc<super::ImageTables>> {
        match self {
            Self::File(_) | Self::Owned(_) | Self::Sparse(..) => None,
            Self::Paged(snapshot, _) => Some(Arc::clone(&snapshot.tables)),
        }
    }

    /// A reader of the same paged verified capture that any thread may use.
    pub(crate) fn capture_reader(&self) -> Option<CaptureReader> {
        match self {
            Self::File(_) | Self::Owned(_) | Self::Sparse(..) => None,
            Self::Paged(snapshot, _) => Some(CaptureReader(Arc::clone(snapshot))),
        }
    }

    pub(crate) fn len(&self) -> io::Result<u64> {
        match self {
            Self::File(file) => Ok(file.metadata()?.len()),
            Self::Owned(cursor) => Ok(cursor.get_ref().len() as u64),
            Self::Paged(snapshot, _) => Ok(snapshot.len),
            Self::Sparse(source, _) => Ok(source.manifest().source_size),
        }
    }

    pub(crate) fn try_clone(&self) -> io::Result<Self> {
        match self {
            Self::File(file) => Ok(Self::File(file.try_clone()?)),
            Self::Owned(cursor) => Ok(Self::Owned(cursor.clone())),
            Self::Paged(snapshot, position) => Ok(Self::Paged(Arc::clone(snapshot), *position)),
            Self::Sparse(source, position) => Ok(Self::Sparse(Arc::clone(source), *position)),
        }
    }

    pub(crate) fn read_exact_at(&mut self, offset: u64, bytes: &mut [u8]) -> io::Result<()> {
        match self {
            Self::File(file) => {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::FileExt;
                    file.read_exact_at(bytes, offset)
                }
                #[cfg(not(unix))]
                {
                    file.seek(SeekFrom::Start(offset))?;
                    file.read_exact(bytes)
                }
            }
            Self::Owned(_) if bytes.is_empty() => Ok(()),
            Self::Owned(cursor) => {
                let source = usize::try_from(offset)
                    .ok()
                    .and_then(|start| start.checked_add(bytes.len()).map(|end| start..end))
                    .and_then(|range| cursor.get_ref().get(range))
                    .ok_or_else(unexpected_eof)?;
                bytes.copy_from_slice(source);
                Ok(())
            }
            Self::Paged(snapshot, _) => snapshot.read_exact_at(offset, bytes),
            Self::Sparse(_, _) if bytes.is_empty() => Ok(()),
            Self::Sparse(source, _) => source
                .read_exact_at(offset, bytes)
                .map(|_| ())
                .map_err(|error| io::Error::new(ErrorKind::Other, error)),
        }
    }
}

impl Read for ImageInput {
    fn read(&mut self, bytes: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::File(file) => file.read(bytes),
            Self::Owned(cursor) => cursor.read(bytes),
            Self::Paged(snapshot, position) => {
                let left = snapshot.len.saturating_sub(*position);
                let count = bytes.len().min(usize::try_from(left).unwrap_or(usize::MAX));
                snapshot.read_exact_at(*position, &mut bytes[..count])?;
                *position += count as u64;
                Ok(count)
            }
            Self::Sparse(source, position) => {
                let left = source.manifest().source_size.saturating_sub(*position);
                let count = bytes.len().min(usize::try_from(left).unwrap_or(usize::MAX));
                if count == 0 {
                    return Ok(0);
                }
                source
                    .read_exact_at(*position, &mut bytes[..count])
                    .map_err(|error| io::Error::new(ErrorKind::Other, error))?;
                *position += count as u64;
                Ok(count)
            }
        }
    }

    fn read_exact(&mut self, bytes: &mut [u8]) -> io::Result<()> {
        match self {
            Self::File(file) => file.read_exact(bytes),
            Self::Owned(cursor) => cursor.read_exact(bytes),
            Self::Paged(snapshot, position) => {
                // As a cursor does, a short read leaves the position at the end.
                let result = snapshot.read_exact_at(*position, bytes);
                *position = match result {
                    Ok(()) => *position + bytes.len() as u64,
                    Err(_) => (*position).max(snapshot.len),
                };
                result
            }
            Self::Sparse(source, position) => {
                if bytes.is_empty() {
                    return Ok(());
                }
                source
                    .read_exact_at(*position, bytes)
                    .map_err(|error| io::Error::new(ErrorKind::Other, error))?;
                *position += bytes.len() as u64;
                Ok(())
            }
        }
    }
}

impl Seek for ImageInput {
    fn seek(&mut self, position: SeekFrom) -> io::Result<u64> {
        match self {
            Self::File(file) => file.seek(position),
            Self::Owned(cursor) => cursor.seek(position),
            Self::Paged(snapshot, current) => {
                let target = match position {
                    SeekFrom::Start(offset) => Some(offset),
                    SeekFrom::End(delta) => snapshot.len.checked_add_signed(delta),
                    SeekFrom::Current(delta) => current.checked_add_signed(delta),
                };
                *current = target.ok_or_else(|| {
                    io::Error::new(
                        ErrorKind::InvalidInput,
                        "invalid seek to a negative or overflowing position",
                    )
                })?;
                Ok(*current)
            }
            Self::Sparse(source, current) => {
                let target = match position {
                    SeekFrom::Start(offset) => Some(offset),
                    SeekFrom::End(delta) => source.manifest().source_size.checked_add_signed(delta),
                    SeekFrom::Current(delta) => current.checked_add_signed(delta),
                };
                *current = target.ok_or_else(|| {
                    io::Error::new(
                        ErrorKind::InvalidInput,
                        "invalid seek to a negative or overflowing position",
                    )
                })?;
                Ok(*current)
            }
        }
    }
}

/// Positional reads of one paged verified capture, without a position of
/// its own: what a table shared by several threads keeps to read the bytes
/// it describes when they are asked for.
#[derive(Clone)]
pub(crate) struct CaptureReader(Arc<PagedSnapshot>);

impl CaptureReader {
    pub(crate) fn len(&self) -> u64 {
        self.0.len
    }

    pub(crate) fn read_exact_at(&self, offset: u64, bytes: &mut [u8]) -> io::Result<()> {
        self.0.read_exact_at(offset, bytes)
    }

    /// The cause the capture was marked as failed with, if it was.
    #[cfg(test)]
    pub(crate) fn failure(&self) -> Option<&str> {
        self.0.failure()
    }

    /// See [`PagedSnapshot::fail`].
    pub(crate) fn fail(&self, cause: String) {
        self.0.fail(cause);
    }
}

impl std::fmt::Debug for CaptureReader {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CaptureReader")
            .field("len", &self.0.len)
            .finish_non_exhaustive()
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    // A page slot only ever holds a whole verified page or nothing.
    mutex.lock().unwrap_or_else(|error| error.into_inner())
}

fn read_lock<T>(rw: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    rw.read().unwrap_or_else(|error| error.into_inner())
}

fn write_lock<T>(rw: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    rw.write().unwrap_or_else(|error| error.into_inner())
}

fn read_file_exact_at(file: &File, mut offset: u64, mut bytes: &mut [u8]) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        let _ = &mut offset;
        let _ = &mut bytes;
        file.read_exact_at(bytes, offset)
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        while !bytes.is_empty() {
            match file.seek_read(bytes, offset) {
                Ok(0) => return Err(unexpected_eof()),
                Ok(count) => {
                    offset += count as u64;
                    bytes = &mut bytes[count..];
                }
                Err(error) if error.kind() == ErrorKind::Interrupted => {}
                Err(error) => return Err(error),
            }
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (file, &mut offset, &mut bytes);
        Err(io::Error::new(
            ErrorKind::Unsupported,
            "positional file reads are unavailable on this platform",
        ))
    }
}

struct Page {
    bytes: RwLock<Option<Box<[u8]>>>,
    /// True while `bytes` holds a resident page; read in `evict` to skip empty
    /// slots with a single read-only load instead of atomic RMWs under the lock.
    present: AtomicBool,
    /// Read since the eviction hand last passed.
    used: AtomicBool,
}

/// A snapshot whose bytes were checked against its SHA-256 once and are then
/// read from the file a page at a time, on demand.
///
/// The capture pass records the SHA-256 of every page while it hashes the
/// whole file. A page read later is compared with that digest before any of
/// its bytes are served, so every byte a reader sees is one the capture pass
/// authenticated: a file that changes afterwards fails the read instead of
/// changing what an analysis observes. At most `budget` pages stay resident;
/// the others are dropped and read (and checked) again when next needed.
/// Readers on any number of threads share the pages.
pub(crate) struct PagedSnapshot {
    file: File,
    len: u64,
    digests: Box<[[u8; 32]]>,
    pages: Box<[Page]>,
    resident: AtomicUsize,
    budget: usize,
    hand: Mutex<usize>,
    id: u64,
    /// What handles on this capture read of the image once for all of them.
    tables: Arc<super::ImageTables>,
    /// Page reads that fail before the file is touched, for tests.
    #[cfg(test)]
    injected_failures: AtomicUsize,
}

/// Times one page is read before its capture is marked as failed.
const PAGE_READ_ATTEMPTS: u32 = 3;
/// Pause before the second read of a page; the third waits twice as long.
const PAGE_RETRY_PAUSE: std::time::Duration = std::time::Duration::from_millis(2);

static NEXT_CAPTURE_ID: AtomicU64 = AtomicU64::new(1);

impl PagedSnapshot {
    /// Read all `len` bytes of `file` once and keep it for paged reads when
    /// their SHA-256 is `sha256_hex` (lowercase). A file of another length or
    /// content is `InvalidData`. `budget_pages` bounds the resident pages and
    /// is at least one.
    pub(crate) fn capture(
        mut file: File,
        len: u64,
        sha256_hex: &str,
        budget_pages: usize,
    ) -> io::Result<Arc<Self>> {
        let changed = || {
            io::Error::new(
                ErrorKind::InvalidData,
                "snapshot does not have the recorded length and SHA-256",
            )
        };
        let count = usize::try_from(len.div_ceil(PAGE_BYTES as u64)).map_err(|_| changed())?;
        let mut digests = Vec::with_capacity(count);
        let mut whole = Sha256::new();
        let mut buffer = vec![0_u8; 16 * PAGE_BYTES];
        let mut total = 0_u64;
        file.seek(SeekFrom::Start(0))?;
        loop {
            // Fill the buffer so that page boundaries fall where reads will.
            let mut filled = 0;
            while filled < buffer.len() {
                match file.read(&mut buffer[filled..]) {
                    Ok(0) => break,
                    Ok(read) => filled += read,
                    Err(error) if error.kind() == ErrorKind::Interrupted => {}
                    Err(error) => return Err(error),
                }
            }
            if filled == 0 {
                break;
            }
            total += filled as u64;
            if total > len {
                return Err(changed());
            }
            whole.update(&buffer[..filled]);
            for page in buffer[..filled].chunks(PAGE_BYTES) {
                digests.push(sha256_bytes(page));
            }
            if filled < buffer.len() {
                break;
            }
        }
        let whole_digest: [u8; 32] = whole.finalize().into();
        if total != len || digests.len() != count || encode_sha256_hex(&whole_digest) != sha256_hex
        {
            return Err(changed());
        }
        Ok(Arc::new(Self {
            file,
            len,
            digests: digests.into_boxed_slice(),
            pages: (0..count)
                .map(|_| Page {
                    bytes: RwLock::new(None),
                    present: AtomicBool::new(false),
                    used: AtomicBool::new(false),
                })
                .collect(),
            resident: AtomicUsize::new(0),
            budget: budget_pages.max(1),
            hand: Mutex::new(0),
            id: NEXT_CAPTURE_ID.fetch_add(1, Ordering::Relaxed),
            tables: Arc::default(),
            #[cfg(test)]
            injected_failures: AtomicUsize::new(0),
        }))
    }

    /// Read and check one page. A read that fails is tried again a bounded
    /// number of times; one that still fails, or whose bytes are not the
    /// verified ones, marks the whole capture as failed (see
    /// [`PagedSnapshot::fail`]) before the error is returned.
    fn load(&self, index: usize) -> io::Result<Box<[u8]>> {
        let mut attempt = 1;
        loop {
            match self.read_page(index) {
                Ok(bytes) => return Ok(bytes),
                Err(_) if attempt < PAGE_READ_ATTEMPTS => {
                    std::thread::sleep(PAGE_RETRY_PAUSE * attempt);
                    attempt += 1;
                }
                Err(error) => {
                    self.fail(format!(
                        "the page at file offset {:#x} could not be read as verified: {error}",
                        index as u64 * PAGE_BYTES as u64
                    ));
                    return Err(error);
                }
            }
        }
    }

    fn read_page(&self, index: usize) -> io::Result<Box<[u8]>> {
        let start = index as u64 * PAGE_BYTES as u64;
        let size = (self.len - start).min(PAGE_BYTES as u64) as usize;
        let mut bytes = vec![0_u8; size].into_boxed_slice();
        crate::io_stats::count(crate::io_stats::Event::SnapshotPageLoad);
        #[cfg(test)]
        {
            let mut left = self.injected_failures.load(Ordering::Relaxed);
            while left > 0 {
                match self.injected_failures.compare_exchange_weak(
                    left,
                    left - 1,
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => return Err(io::Error::other("injected page read failure")),
                    Err(now) => left = now,
                }
            }
        }
        read_file_exact_at(&self.file, start, &mut bytes)?;
        if sha256_bytes(&bytes) != self.digests[index] {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                "snapshot file changed after its SHA-256 verification",
            ));
        }
        Ok(bytes)
    }

    /// Mark the capture as failed: a page could not be read back as the
    /// bytes that were verified, or a reader of the same snapshot by its path
    /// found it changed. The first cause is kept.
    ///
    /// Callers of a read may treat its error as "nothing there" (a missing
    /// table, an unnamed import) and may cache that answer. The mark is set
    /// before such an error is returned, so whoever is about to record a
    /// result computed from this capture asks [`super::Image::capture_failure`]
    /// after the work and records nothing once it is set: every result
    /// recorded before was computed from verified bytes alone. The mark is
    /// kept with the capture's shared tables and is never cleared: the file
    /// is no longer the input that was verified.
    pub(crate) fn fail(&self, cause: String) {
        let _ = self.tables.capture_failure.set(cause);
    }

    #[cfg(test)]
    pub(crate) fn failure(&self) -> Option<&str> {
        self.tables.capture_failure.get().map(String::as_str)
    }

    /// Make the next `count` page reads fail without touching the file.
    #[cfg(test)]
    pub(crate) fn inject_read_failures(&self, count: usize) {
        self.injected_failures.store(count, Ordering::Relaxed);
    }

    /// Drop every resident page, so that the next reads come from the file.
    #[cfg(test)]
    pub(crate) fn forget_resident_pages(&self) {
        for page in &self.pages {
            let mut slot = write_lock(&page.bytes);
            if slot.take().is_some() {
                page.present.store(false, Ordering::Relaxed);
                self.resident.fetch_sub(1, Ordering::Relaxed);
            }
        }
    }

    fn read_exact_at(&self, offset: u64, mut out: &mut [u8]) -> io::Result<()> {
        if out.is_empty() {
            return Ok(());
        }
        offset
            .checked_add(out.len() as u64)
            .filter(|end| *end <= self.len)
            .ok_or_else(unexpected_eof)?;
        let mut at = offset;
        while !out.is_empty() {
            let index = (at / PAGE_BYTES as u64) as usize;
            let within = (at % PAGE_BYTES as u64) as usize;
            let page = &self.pages[index];
            let take;
            let loaded;
            // Fast path: concurrent read-only hit with no exclusive lock and
            // no dirty cache-line write when `used` is already set.
            let guard = read_lock(&page.bytes);
            if let Some(bytes) = guard.as_ref() {
                take = (bytes.len() - within).min(out.len());
                let (head, tail) = std::mem::take(&mut out).split_at_mut(take);
                head.copy_from_slice(&bytes[within..within + take]);
                drop(guard);
                out = tail;
                loaded = false;
            } else {
                drop(guard);
                let mut slot = write_lock(&page.bytes);
                loaded = slot.is_none();
                let bytes = match &mut *slot {
                    Some(bytes) => bytes,
                    empty => {
                        let loaded_bytes = self.load(index)?;
                        page.present.store(true, Ordering::Release);
                        empty.insert(loaded_bytes)
                    }
                };
                take = (bytes.len() - within).min(out.len());
                let (head, tail) = std::mem::take(&mut out).split_at_mut(take);
                head.copy_from_slice(&bytes[within..within + take]);
                drop(slot);
                out = tail;
            }
            if !page.used.load(Ordering::Relaxed) {
                page.used.store(true, Ordering::Relaxed);
            }
            if loaded && self.resident.fetch_add(1, Ordering::Relaxed) >= self.budget {
                self.evict(index);
            }
            at += take as u64;
        }
        Ok(())
    }

    /// Drop pages that were not read since the hand last passed them, until
    /// the budget holds. `keep` is the page just read.
    fn evict(&self, keep: usize) {
        const EVICT_BATCH: usize = 32;
        if self.resident.load(Ordering::Relaxed) <= self.budget {
            return;
        }
        let mut hand = lock(&self.hand);
        if self.resident.load(Ordering::Relaxed) <= self.budget {
            return;
        }
        let batch = EVICT_BATCH.min(self.budget / 4);
        let target = self.budget.saturating_sub(batch).max(1);
        // One pass clears the use marks, the next finds every page unused.
        // Skipping empty slots with a read-only `present` load avoids RMW
        // cache-line churn under the global hand lock on > 128 MiB binaries.
        for _ in 0..2 * self.pages.len() {
            if self.resident.load(Ordering::Relaxed) <= target {
                break;
            }
            let index = *hand;
            *hand = (index + 1) % self.pages.len();
            let page = &self.pages[index];
            if index == keep || !page.present.load(Ordering::Relaxed) {
                continue;
            }
            if page.used.swap(false, Ordering::Relaxed) {
                continue;
            }
            // A page another reader holds right now is in use.
            if let Ok(mut slot) = page.bytes.try_write()
                && slot.take().is_some()
            {
                page.present.store(false, Ordering::Relaxed);
                self.resident.fetch_sub(1, Ordering::Relaxed);
            }
        }
    }

    #[cfg(test)]
    fn resident_pages(&self) -> usize {
        self.pages
            .iter()
            .filter(|page| read_lock(&page.bytes).is_some())
            .count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dyld_sparse::{
        MAGIC, RangeRecord, SourceRole, SparseManifest, SparseReadError, VERSION,
    };
    use crate::store;
    use std::io::Write;
    use std::path::PathBuf;

    #[test]
    fn owned_inputs_share_bytes_with_independent_positions_and_bounded_reads() -> io::Result<()> {
        let bytes: Arc<[u8]> = Arc::from(&b"abcdef"[..]);
        let mut reader = ImageInput::from_bytes(Arc::clone(&bytes));
        reader.seek(SeekFrom::Start(2))?;
        let mut worker_reader = reader.try_clone()?;
        let mut read = [0; 2];
        worker_reader.read_exact(&mut read)?;
        assert_eq!(&read, b"cd");
        assert_eq!(reader.stream_position()?, 2);
        reader.read_exact_at(3, &mut read)?;
        assert_eq!(&read, b"de");
        assert_eq!(reader.stream_position()?, 2);
        assert_eq!(reader.len()?, 6);
        assert_eq!(Arc::strong_count(&bytes), 3);
        for offset in [5, u64::MAX] {
            assert_eq!(
                reader.read_exact_at(offset, &mut read).unwrap_err().kind(),
                ErrorKind::UnexpectedEof
            );
        }
        Ok(())
    }

    #[test]
    fn sparse_inputs_keep_gaps_typed_and_clones_independent() -> anyhow::Result<()> {
        let root = std::env::temp_dir().join(format!(
            "zword-sparse-input-{}-{}",
            std::process::id(),
            SCRATCH_NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&root)?;
        let pack = root.join("pack");
        std::fs::write(&pack, b"HEADER")?;
        let stored = store::snapshot_input(&pack, &root.join("store"), 1024)?;
        let manifest = SparseManifest {
            magic: MAGIC.to_owned(),
            version: VERSION,
            source_index: 7,
            source_role: SourceRole::Main,
            source_uuid: None,
            source_size: 12,
            source_sha256: crate::fast_hash::sha256_hex(b"HEADERxxxxxx"),
            ranges: vec![RangeRecord {
                source_offset: 0,
                length: 6,
                pack_sha256: stored.binary_id,
                pack_offset: 0,
            }],
        };
        let source = Arc::new(SparseSource::open(&root.join("store"), manifest)?);
        let mut input = ImageInput::from_sparse(Arc::clone(&source));
        input.seek(SeekFrom::Start(2))?;
        let mut clone = input.try_clone()?;
        let mut bytes = [0; 2];
        clone.read_exact(&mut bytes)?;
        assert_eq!(&bytes, b"AD");
        assert_eq!(input.stream_position()?, 2);
        assert_eq!(clone.stream_position()?, 4);
        let mut untouched = [0xa5; 4];
        let error = input.read_exact_at(4, &mut untouched).unwrap_err();
        assert_eq!(untouched, [0xa5; 4]);
        assert!(matches!(
            error
                .get_ref()
                .and_then(|source| source.downcast_ref::<SparseReadError>()),
            Some(SparseReadError::UnavailableRange {
                source_index: 7,
                offset: 6,
                length: 2,
            })
        ));
        assert_eq!(input.stream_position()?, 2);
        assert!(!input.is_verified_capture());
        std::fs::remove_dir_all(root)?;
        Ok(())
    }

    struct Scratch(PathBuf);

    static SCRATCH_NEXT: AtomicU64 = AtomicU64::new(0);

    impl Scratch {
        fn new(name: &str, bytes: &[u8]) -> Self {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let path = std::env::temp_dir().join(format!(
                "zword-paged-{name}-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::write(&path, bytes).unwrap();
            Self(path)
        }

        fn capture(&self, bytes: &[u8], budget: usize) -> io::Result<Arc<PagedSnapshot>> {
            let digest = crate::fast_hash::sha256_hex(bytes);
            PagedSnapshot::capture(File::open(&self.0)?, bytes.len() as u64, &digest, budget)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn pattern(len: usize) -> Vec<u8> {
        (0..len)
            .map(|index| (index as u32).wrapping_mul(2_654_435_761).to_le_bytes()[3] ^ index as u8)
            .collect()
    }

    #[test]
    fn paged_reads_equal_the_file_within_the_page_budget() -> io::Result<()> {
        // Seven whole pages and a short one.
        let bytes = pattern(7 * PAGE_BYTES + 123);
        let scratch = Scratch::new("reads", &bytes);
        let snapshot = scratch.capture(&bytes, 2)?;
        let mut reader = ImageInput::from_paged(Arc::clone(&snapshot));
        assert_eq!(reader.len()?, bytes.len() as u64);
        assert!(reader.owned_bytes().is_none());
        assert_eq!(reader.capture_id(), Some(snapshot.id));
        let spans = [
            (0, 1),
            (PAGE_BYTES - 1, 2),
            (3 * PAGE_BYTES + 17, 2 * PAGE_BYTES + 5),
            (0, bytes.len()),
            (7 * PAGE_BYTES, 123),
            (bytes.len() - 1, 1),
            (5, 0),
        ];
        for _ in 0..3 {
            for (start, len) in spans {
                let mut read = vec![0; len];
                reader.read_exact_at(start as u64, &mut read)?;
                assert_eq!(read, bytes[start..start + len], "{start}+{len}");
                assert!(snapshot.resident_pages() <= 2 + 1, "{start}+{len}");
            }
        }
        // The whole file passed through two resident pages.
        assert!(snapshot.resident_pages() <= 2);
        for (start, len) in [(bytes.len(), 1), (bytes.len() - 1, 2), (usize::MAX, 1)] {
            let mut read = vec![0; len];
            assert_eq!(
                reader
                    .read_exact_at(start as u64, &mut read)
                    .unwrap_err()
                    .kind(),
                ErrorKind::UnexpectedEof
            );
        }
        Ok(())
    }

    #[test]
    fn the_resident_part_per_worker_is_an_eighth_within_its_bounds() {
        assert_eq!(pages_per_worker(0), 64);
        assert_eq!(pages_per_worker(440_264), 64);
        assert_eq!(pages_per_worker(2_818_208), 86);
        assert_eq!(pages_per_worker(8 * 1024 * 1024), 256);
        assert_eq!(pages_per_worker(u64::MAX), 256);
    }

    #[test]
    fn sparse_eviction_skips_empty_slots_and_preserves_present_invariant() -> io::Result<()> {
        let bytes = pattern(128 * PAGE_BYTES);
        let scratch = Scratch::new("sparse-evict", &bytes);
        let snapshot = scratch.capture(&bytes, 16)?;
        let mut reader = ImageInput::from_paged(Arc::clone(&snapshot));
        let mut buf = [0_u8; 64];
        for page_idx in (0..128).step_by(3) {
            let offset = (page_idx * PAGE_BYTES + 17) as u64;
            reader.read_exact_at(offset, &mut buf)?;
            assert_eq!(buf, bytes[offset as usize..offset as usize + 64]);
        }
        assert!(snapshot.resident_pages() <= 16);
        for page in &snapshot.pages {
            let has_bytes = read_lock(&page.bytes).is_some();
            assert_eq!(page.present.load(Ordering::Relaxed), has_bytes);
        }
        // Re-read an evicted page to ensure reload succeeds cleanly.
        reader.read_exact_at(17, &mut buf)?;
        assert_eq!(buf, bytes[17..81]);
        Ok(())
    }

    #[test]
    fn paged_readers_keep_their_own_positions() -> io::Result<()> {
        let bytes = pattern(2 * PAGE_BYTES + 10);
        let scratch = Scratch::new("positions", &bytes);
        let snapshot = scratch.capture(&bytes, 8)?;
        let mut reader = ImageInput::from_paged(snapshot);
        assert_eq!(reader.seek(SeekFrom::Start(PAGE_BYTES as u64 - 2))?, 4094);
        let mut clone = reader.try_clone()?;
        let mut read = [0; 4];
        clone.read_exact(&mut read)?;
        assert_eq!(read, bytes[4094..4098]);
        assert_eq!(clone.stream_position()?, 4098);
        assert_eq!(reader.stream_position()?, 4094);
        assert_eq!(reader.seek(SeekFrom::End(-10))?, 2 * PAGE_BYTES as u64);
        let mut tail = Vec::new();
        reader.read_to_end(&mut tail)?;
        assert_eq!(tail, bytes[2 * PAGE_BYTES..]);
        assert_eq!(reader.read(&mut read)?, 0);
        assert_eq!(reader.seek(SeekFrom::Current(-4))?, bytes.len() as u64 - 4);
        assert_eq!(
            reader.read_exact(&mut [0; 5]).unwrap_err().kind(),
            ErrorKind::UnexpectedEof
        );
        assert_eq!(
            reader
                .seek(SeekFrom::Current(-1 - bytes.len() as i64 * 2))
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
        // A fresh reader of the same capture starts at zero.
        let mut fresh = reader.verified_capture().expect("a verified capture");
        assert_eq!(fresh.stream_position()?, 0);
        assert_eq!(fresh.capture_id(), reader.capture_id());
        Ok(())
    }

    #[test]
    fn capture_rejects_other_content_and_other_lengths() -> io::Result<()> {
        let bytes = pattern(3 * PAGE_BYTES);
        let scratch = Scratch::new("reject", &bytes);
        let digest = crate::fast_hash::sha256_hex(&bytes);
        let capture = |len: u64, digest: &str| {
            PagedSnapshot::capture(File::open(&scratch.0).unwrap(), len, digest, 4)
                .map(drop)
                .map_err(|error| error.kind())
        };
        assert_eq!(capture(bytes.len() as u64, &digest), Ok(()));
        let other = crate::fast_hash::sha256_hex(b"other");
        assert_eq!(
            capture(bytes.len() as u64, &other),
            Err(ErrorKind::InvalidData)
        );
        assert_eq!(
            capture(bytes.len() as u64 - 1, &digest),
            Err(ErrorKind::InvalidData)
        );
        assert_eq!(
            capture(bytes.len() as u64 + 1, &digest),
            Err(ErrorKind::InvalidData)
        );
        // An empty snapshot has no page and reads nothing.
        let empty = Scratch::new("empty", b"");
        let snapshot = empty.capture(b"", 1)?;
        let mut reader = ImageInput::from_paged(snapshot);
        assert_eq!(reader.read(&mut [0; 4])?, 0);
        reader.read_exact_at(0, &mut [])?;
        Ok(())
    }

    #[test]
    fn a_file_changed_after_capture_fails_the_read_of_a_dropped_page() -> io::Result<()> {
        let bytes = pattern(4 * PAGE_BYTES);
        let scratch = Scratch::new("changed", &bytes);
        let snapshot = scratch.capture(&bytes, 1)?;
        let mut reader = ImageInput::from_paged(Arc::clone(&snapshot));
        let mut read = [0; 8];
        reader.read_exact_at(0, &mut read)?;
        assert_eq!(read, bytes[..8]);
        // Change one byte of page 2 in place, keeping the length.
        let mut file = std::fs::OpenOptions::new().write(true).open(&scratch.0)?;
        file.seek(SeekFrom::Start(2 * PAGE_BYTES as u64 + 9))?;
        file.write_all(&[bytes[2 * PAGE_BYTES + 9] ^ 1])?;
        file.sync_all()?;
        drop(file);
        // The resident page still serves the verified bytes.
        reader.read_exact_at(0, &mut read)?;
        assert_eq!(read, bytes[..8]);
        // Pages that still match are served; the changed one is refused,
        // and the refusal marks the capture as failed for good.
        reader.read_exact_at(PAGE_BYTES as u64, &mut read)?;
        assert_eq!(read, bytes[PAGE_BYTES..PAGE_BYTES + 8]);
        assert_eq!(snapshot.failure(), None);
        assert_eq!(
            reader
                .read_exact_at(2 * PAGE_BYTES as u64, &mut read)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidData
        );
        let cause = snapshot
            .failure()
            .expect("the capture is marked")
            .to_owned();
        assert!(cause.contains("file offset 0x2000"), "{cause}");
        assert!(
            cause.contains("changed after its SHA-256 verification"),
            "{cause}"
        );
        reader.read_exact_at(3 * PAGE_BYTES as u64, &mut read)?;
        assert_eq!(read, bytes[3 * PAGE_BYTES..3 * PAGE_BYTES + 8]);
        Ok(())
    }

    #[test]
    fn a_page_read_is_retried_before_the_capture_is_marked_as_failed() -> io::Result<()> {
        let bytes = pattern(3 * PAGE_BYTES);
        let scratch = Scratch::new("retry", &bytes);
        let snapshot = scratch.capture(&bytes, 8)?;
        let mut reader = ImageInput::from_paged(Arc::clone(&snapshot));
        let mut read = [0; 8];
        // One fewer failure than attempts: the read is answered, with the
        // verified bytes, and nothing is marked.
        snapshot.inject_read_failures(PAGE_READ_ATTEMPTS as usize - 1);
        reader.read_exact_at(0, &mut read)?;
        assert_eq!(read, bytes[..8]);
        assert_eq!(snapshot.failure(), None);
        // A read past the end is the caller's range, not a failed capture.
        assert_eq!(
            reader
                .read_exact_at(bytes.len() as u64, &mut read)
                .unwrap_err()
                .kind(),
            ErrorKind::UnexpectedEof
        );
        assert_eq!(snapshot.failure(), None);
        // As many failures as attempts: the read fails and the capture is
        // marked with the first cause, which later failures do not replace.
        snapshot.inject_read_failures(PAGE_READ_ATTEMPTS as usize);
        assert!(reader.read_exact_at(PAGE_BYTES as u64, &mut read).is_err());
        let cause = snapshot
            .failure()
            .expect("the capture is marked")
            .to_owned();
        assert!(cause.contains("file offset 0x1000"), "{cause}");
        assert!(cause.contains("injected page read failure"), "{cause}");
        snapshot.inject_read_failures(PAGE_READ_ATTEMPTS as usize);
        assert!(
            reader
                .read_exact_at(2 * PAGE_BYTES as u64, &mut read)
                .is_err()
        );
        assert_eq!(snapshot.failure(), Some(cause.as_str()));
        // Resident pages and pages that read well are still answered: the
        // mark is what stops their results from being recorded.
        reader.read_exact_at(0, &mut read)?;
        reader.read_exact_at(PAGE_BYTES as u64, &mut read)?;
        assert_eq!(read, bytes[PAGE_BYTES..PAGE_BYTES + 8]);
        Ok(())
    }

    #[test]
    fn threads_share_one_paged_snapshot() -> io::Result<()> {
        let bytes = Arc::new(pattern(64 * PAGE_BYTES + 77));
        let scratch = Scratch::new("threads", &bytes);
        let snapshot = scratch.capture(&bytes, 8)?;
        std::thread::scope(|scope| {
            for thread in 0..4_usize {
                let (snapshot, bytes) = (Arc::clone(&snapshot), Arc::clone(&bytes));
                scope.spawn(move || {
                    let mut reader = ImageInput::from_paged(snapshot);
                    let mut read = vec![0; 3 * PAGE_BYTES / 2];
                    for step in 0..400_usize {
                        let start = (step * 7919 + thread * 104_729) % (bytes.len() - read.len());
                        reader.read_exact_at(start as u64, &mut read).unwrap();
                        assert_eq!(read, bytes[start..start + read.len()]);
                    }
                });
            }
        });
        // Each reader may have loaded one page beyond the budget at the end.
        assert!(snapshot.resident_pages() <= 8 + 4);
        Ok(())
    }

    #[test]
    fn shared_page_budget_scales_with_workers_and_bounds_cache() -> io::Result<()> {
        assert_eq!(shared_page_budget(0, 1), 64);
        assert_eq!(shared_page_budget(64 * 1024 * 1024, 1), 4096);
        assert_eq!(shared_page_budget(64 * 1024 * 1024, 8), 16_384);
        assert_eq!(
            shared_page_budget(325 * 1024 * 1024, 8),
            MAX_SHARED_SNAPSHOT_PAGES
        );
        assert_eq!(shared_page_budget(u64::MAX, 64), MAX_SHARED_SNAPSHOT_PAGES);
        // Concurrent readers hitting a shared cache sized for the file keep all
        // pages resident after the first read without eviction.
        let bytes = Arc::new(pattern(32 * PAGE_BYTES + 19));
        let scratch = Scratch::new("shared-hit", &bytes);
        let budget = shared_page_budget(bytes.len() as u64, 4);
        let snapshot = scratch.capture(&bytes, budget)?;
        std::thread::scope(|scope| {
            for thread in 0..4_usize {
                let (snapshot, bytes) = (Arc::clone(&snapshot), Arc::clone(&bytes));
                scope.spawn(move || {
                    let mut reader = ImageInput::from_paged(snapshot);
                    let mut read = vec![0; PAGE_BYTES];
                    for step in 0..64_usize {
                        let page = (step + thread * 7) % 32;
                        let start = page * PAGE_BYTES;
                        reader.read_exact_at(start as u64, &mut read).unwrap();
                        assert_eq!(read, bytes[start..start + PAGE_BYTES]);
                    }
                });
            }
        });
        assert_eq!(snapshot.resident_pages(), 32);
        Ok(())
    }
}
