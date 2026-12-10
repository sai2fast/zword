//! Which candidates are being analyzed right now, kept on disk so that a
//! candidate whose analysis ends the process is not analyzed again.
//!
//! Isolation turns a panic into a failed row, but some failures cannot be
//! caught in the process: a stack overflow aborts it, and so does an
//! allocation failure or a fault in the operating system's code. Without a
//! record, the candidate stays pending, and every resumed sweep claims it
//! first and dies on it again.
//!
//! Each analysis therefore marks its candidate in a journal file before it
//! starts and clears the mark when it ends, whatever it returned. A journal
//! file belongs to one analysis at a time and is locked by its process for
//! as long as the process holds it, so the operating system releases the
//! lock when the process dies. A later runner of the same sweep finds the
//! journal files it can lock, which no live process holds, and treats a
//! candidate still marked in one as having ended its process: the candidate
//! is recorded as failed with [`ABORTED_DIAGNOSTIC_PREFIX`] and is not
//! analyzed. The row is published as every other row is, under its claim,
//! so the durable-store rules are unchanged: until the row is published the
//! journal file stays, and the next runner removes it once the row is there.
//!
//! The marks are written without a sync: they guard against the process
//! dying, not the machine, and the operating system keeps what a dead
//! process wrote. A process killed from outside while it analyzes (an
//! interrupt, `kill`) cannot be told apart from one its analysis ended, so
//! the candidates in flight at that moment are recorded the same way; the
//! diagnostic says the process ended during the analysis, not why.

use std::collections::BTreeSet;
use std::fs::{self, File, OpenOptions, TryLockError};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::Result;

use crate::sweep::SweepResultStatus;
use crate::sweep_results::ABORTED_DIAGNOSTIC_PREFIX;

/// Name prefix of a journal file in the sweep's `claims` directory.
const PREFIX: &str = "inflight-";
/// Name suffix of a journal file: not `.lock`, so that nothing that tidies
/// the claim files takes a journal for one.
const SUFFIX: &str = ".journal";
/// Name prefix of a journal file before it is locked and renamed into place.
const STAGING_PREFIX: &str = "staging-inflight-";
/// Bytes of one mark: the candidate index plus one, little-endian; zero
/// when no analysis runs.
const MARK_BYTES: usize = 8;

static NEXT_JOURNAL: AtomicU64 = AtomicU64::new(0);

/// The diagnostic of the failed row of a candidate whose analysis was
/// running when its process ended.
pub(crate) fn aborted_diagnostic() -> String {
    format!(
        "{ABORTED_DIAGNOSTIC_PREFIX}analysis aborted the process: the sweep process ended while \
         this candidate was being analyzed (a stack overflow, an abort, or the process being \
         killed), so it is not analyzed again"
    )
}

/// One locked journal file.
struct Journal {
    file: File,
    path: PathBuf,
}

impl Journal {
    /// Create a journal file and lock it before it gets a name a recovering
    /// runner looks at, so that no runner can mistake it for a dead one.
    fn create(claims: &Path) -> Option<Self> {
        let unique = format!(
            "{}-{}-{}",
            std::process::id(),
            NEXT_JOURNAL.fetch_add(1, Ordering::Relaxed),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |elapsed| elapsed.as_nanos())
        );
        let staging = claims.join(format!("{STAGING_PREFIX}{unique}{SUFFIX}"));
        let path = claims.join(format!("{PREFIX}{unique}{SUFFIX}"));
        // `create_new` refuses an existing name, a symbolic link included.
        let mut options = OpenOptions::new();
        options.read(true).write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let file = options.open(&staging).ok()?;
        if file.try_lock().is_err() || fs::rename(&staging, &path).is_err() {
            drop(file);
            let _ = fs::remove_file(&staging);
            return None;
        }
        Some(Self { file, path })
    }

    fn write(&self, mark: u64) -> bool {
        write_at(&self.file, &mark.to_le_bytes()).is_ok()
    }

    fn remove(self) {
        // Windows cannot remove a name whose file is open elsewhere without
        // sharing; this process opened it with sharing, so either order
        // works there, and Unix removes it before the lock is released.
        let _ = fs::remove_file(&self.path);
        drop(self.file);
    }
}

#[cfg(unix)]
fn write_at(file: &File, bytes: &[u8]) -> std::io::Result<()> {
    std::os::unix::fs::FileExt::write_all_at(file, bytes, 0)
}

#[cfg(windows)]
fn write_at(file: &File, mut bytes: &[u8]) -> std::io::Result<()> {
    let mut offset = 0;
    while !bytes.is_empty() {
        let written = std::os::windows::fs::FileExt::seek_write(file, bytes, offset)?;
        if written == 0 {
            return Err(std::io::ErrorKind::WriteZero.into());
        }
        bytes = &bytes[written..];
        offset += written as u64;
    }
    Ok(())
}

#[cfg(not(any(unix, windows)))]
fn write_at(mut file: &File, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::{Seek, SeekFrom, Write};
    file.seek(SeekFrom::Start(0))?;
    file.write_all(bytes)
}

/// The candidate a journal file marks, if any.
fn read_mark(mut file: &File) -> Option<usize> {
    let mut bytes = [0_u8; MARK_BYTES];
    file.read_exact(&mut bytes).ok()?;
    let mark = u64::from_le_bytes(bytes);
    usize::try_from(mark.checked_sub(1)?).ok()
}

/// The in-flight journal of one sweep runner.
pub(crate) struct InFlight {
    claims: PathBuf,
    /// Journal files of this process with no analysis running.
    idle: Mutex<Vec<Journal>>,
    /// Candidates found marked in the journal of a dead process.
    aborted: Mutex<BTreeSet<usize>>,
}

impl InFlight {
    pub(crate) fn new(claims: PathBuf) -> Self {
        Self {
            claims,
            idle: Mutex::new(Vec::new()),
            aborted: Mutex::new(BTreeSet::new()),
        }
    }

    /// Whether the candidate at `index` was being analyzed when an earlier
    /// process of this sweep ended.
    pub(crate) fn aborted(&self, index: usize) -> bool {
        self.aborted
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .contains(&index)
    }

    /// Mark `index` as being analyzed until the returned guard is dropped.
    /// `None` when no journal file can be written: the analysis then runs
    /// unrecorded, as it did before journals existed.
    pub(crate) fn begin(&self, index: usize) -> Option<Mark<'_>> {
        let journal = self
            .idle
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .pop()
            .or_else(|| Journal::create(&self.claims))?;
        if !journal.write(index as u64 + 1) {
            journal.remove();
            return None;
        }
        Some(Mark {
            owner: self,
            journal: Some(journal),
        })
    }

    /// Read the journals of dead processes. A candidate one still marks
    /// that has no row yet is recorded as aborted ([`Self::aborted`]); a
    /// journal that marks nothing, or a candidate that has its row, is
    /// removed. `statuses` gives every candidate's published status and is
    /// read only when some journal marks a candidate.
    pub(crate) fn recover(
        &self,
        statuses: impl FnOnce() -> Result<Vec<Option<SweepResultStatus>>>,
    ) -> Result<()> {
        let entries = match fs::read_dir(&self.claims) {
            Ok(entries) => entries,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(error) => return Err(error.into()),
        };
        // Only the dead journals that mark a candidate stay open (and
        // locked) until the statuses are read: an empty one, and a staging
        // file a process left before naming its journal, are removed as
        // soon as they are found, so orphans do not hold descriptors.
        let mut dead = Vec::new();
        for entry in entries.flatten() {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            let staging = name.starts_with(STAGING_PREFIX);
            if !(staging || name.starts_with(PREFIX)) || !name.ends_with(SUFFIX) {
                continue;
            }
            let path = entry.path();
            let mut options = OpenOptions::new();
            options.read(true).write(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                // A link in the claims folder is no journal of this store.
                options.custom_flags(libc::O_NOFOLLOW);
            }
            #[cfg(windows)]
            {
                use std::os::windows::fs::OpenOptionsExt;
                // Nor a reparse point: it is opened as itself and skipped,
                // as the rest of the store does.
                const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
                options.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
            }
            let Ok(file) = options.open(&path) else {
                continue;
            };
            #[cfg(windows)]
            if !file
                .metadata()
                .is_ok_and(|metadata| metadata.is_file() && !crate::store::is_redirect(&metadata))
            {
                continue;
            }
            match file.try_lock() {
                Ok(()) => {}
                // A live process holds it, this one included.
                Err(TryLockError::WouldBlock) => continue,
                Err(TryLockError::Error(_)) => continue,
            }
            let journal = Journal { file, path };
            match (staging, read_mark(&journal.file)) {
                // A creator still between creating and locking it fails to
                // name it, and runs without a journal.
                (true, _) | (false, None) => journal.remove(),
                (false, Some(mark)) => dead.push((journal, mark)),
            }
        }
        if dead.is_empty() {
            return Ok(());
        }
        let statuses = statuses()?;
        let mut aborted = self
            .aborted
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        for (journal, index) in dead {
            if statuses.get(index).is_some_and(Option::is_none) {
                aborted.insert(index);
                // Kept until the row is published; the lock is released.
                drop(journal.file);
            } else {
                journal.remove();
            }
        }
        Ok(())
    }
}

impl Drop for InFlight {
    fn drop(&mut self) {
        let idle = std::mem::take(
            self.idle
                .get_mut()
                .unwrap_or_else(|error| error.into_inner()),
        );
        for journal in idle {
            journal.remove();
        }
    }
}

/// A candidate marked as being analyzed. Dropping it clears the mark.
pub(crate) struct Mark<'a> {
    owner: &'a InFlight,
    journal: Option<Journal>,
}

impl Drop for Mark<'_> {
    fn drop(&mut self) {
        let Some(journal) = self.journal.take() else {
            return;
        };
        if journal.write(0) {
            self.owner
                .idle
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .push(journal);
        } else {
            journal.remove();
        }
    }
}

/// Leave in `claims` what a process that died while analyzing the
/// candidate at `index` leaves: a journal file that marks it and that no
/// process holds.
#[cfg(test)]
pub(crate) fn leave_dead_journal(claims: &Path, index: usize) {
    let journal = Journal::create(claims).expect("a journal file");
    assert!(journal.write(index as u64 + 1));
    drop(journal.file);
}

/// The journal files in `claims`.
#[cfg(test)]
pub(crate) fn journal_files(claims: &Path) -> Vec<PathBuf> {
    fs::read_dir(claims)
        .map(|entries| {
            entries
                .flatten()
                .filter(|entry| {
                    let name = entry.file_name();
                    let name = name.to_string_lossy();
                    name.contains(PREFIX)
                })
                .map(|entry| entry.path())
                .collect()
        })
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let directory = std::env::temp_dir().join(format!(
            "zword-in-flight-{name}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir_all(&directory).unwrap();
        directory
    }

    fn journals(directory: &Path) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(directory)
            .unwrap()
            .flatten()
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    /// A process that ended mid-analysis leaves a locked journal behind;
    /// that is simulated by marking a journal and forgetting it, so its
    /// file is neither cleared nor removed, and releasing its lock.
    fn abandon(in_flight: &InFlight, index: usize) {
        leave_dead_journal(&in_flight.claims, index);
    }

    #[test]
    fn a_finished_analysis_leaves_no_mark_and_no_file() {
        let directory = scratch("finished");
        let in_flight = InFlight::new(directory.clone());
        drop(in_flight.begin(3).unwrap());
        let other = InFlight::new(directory.clone());
        other
            .recover(|| panic!("no journal marks a candidate"))
            .unwrap();
        assert!(!other.aborted(3));
        drop(in_flight);
        assert!(
            journals(&directory).is_empty(),
            "{:?}",
            journals(&directory)
        );
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn a_live_journal_is_not_recovered() {
        let directory = scratch("live");
        let in_flight = InFlight::new(directory.clone());
        let mark = in_flight.begin(5).unwrap();
        let other = InFlight::new(directory.clone());
        other
            .recover(|| panic!("a live journal is not read"))
            .unwrap();
        assert!(!other.aborted(5));
        drop(mark);
        drop(in_flight);
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn a_dead_mark_is_aborted_until_its_row_is_published() {
        let directory = scratch("dead");
        let first = InFlight::new(directory.clone());
        abandon(&first, 2);
        drop(first);
        assert_eq!(journals(&directory).len(), 1);

        let second = InFlight::new(directory.clone());
        second.recover(|| Ok(vec![None; 4])).unwrap();
        assert!(second.aborted(2));
        assert!(!second.aborted(1));
        // Kept until the row is there.
        assert_eq!(journals(&directory).len(), 1);
        drop(second);

        let third = InFlight::new(directory.clone());
        let mut statuses = vec![None; 4];
        statuses[2] = Some(SweepResultStatus::Failed);
        third.recover(|| Ok(statuses)).unwrap();
        assert!(!third.aborted(2));
        assert!(
            journals(&directory).is_empty(),
            "{:?}",
            journals(&directory)
        );
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn a_mark_past_the_candidates_is_ignored_and_removed() {
        let directory = scratch("past");
        let first = InFlight::new(directory.clone());
        abandon(&first, 9);
        drop(first);
        let second = InFlight::new(directory.clone());
        second.recover(|| Ok(vec![None; 4])).unwrap();
        assert!(!second.aborted(9));
        assert!(journals(&directory).is_empty());
        fs::remove_dir_all(directory).unwrap();
    }

    /// A journal a process created but never marked, and a staging file it
    /// left before naming its journal, are removed by the next recovery.
    #[test]
    fn empty_journals_and_orphan_staging_files_are_removed() {
        let directory = scratch("orphans");
        let empty = Journal::create(&directory).expect("a journal file");
        drop(empty.file);
        fs::write(directory.join(format!("{STAGING_PREFIX}1-2-3{SUFFIX}")), []).unwrap();
        assert_eq!(journals(&directory).len(), 2);
        let recovering = InFlight::new(directory.clone());
        recovering.recover(|| Ok(Vec::new())).unwrap();
        assert!(journals(&directory).is_empty());
        fs::remove_dir_all(directory).unwrap();
    }

    #[test]
    fn the_diagnostic_is_classified_as_an_abort() {
        assert_eq!(
            crate::sweep::SweepFailureKind::of_diagnostic(&aborted_diagnostic()),
            crate::sweep::SweepFailureKind::Aborted
        );
        assert!(aborted_diagnostic().contains("analysis aborted the process"));
    }
}
