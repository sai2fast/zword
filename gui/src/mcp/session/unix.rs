// theme-lint: 0
use std::fs::{self, File, Metadata, OpenOptions};
use std::io;
use std::net::Shutdown;
use std::os::fd::{AsRawFd, OwnedFd};
use std::os::unix::fs::{FileTypeExt, MetadataExt, OpenOptionsExt};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::time::Duration;

use socket2::{Domain, SockAddr, Socket, Type};

use super::{
    DISCOVERY_LIMIT, HANDSHAKE_TIMEOUT, SessionEntry, Streams, authenticate, invalid, read_entry,
    session_directory, valid_session_id,
};

pub(super) const TRANSPORT: &str = "unix";

pub(super) fn endpoint(directory: &Path, id: &str) -> String {
    directory
        .join(format!("{id}.sock"))
        .to_string_lossy()
        .into_owned()
}

/// The longest socket path `bind` accepts: `sun_path` holds 104 bytes on
/// macOS and the BSDs and 108 on Linux, including the terminating NUL.
#[cfg(any(target_os = "linux", target_os = "android"))]
const SOCKET_PATH_MAX: usize = 107;
#[cfg(not(any(target_os = "linux", target_os = "android")))]
const SOCKET_PATH_MAX: usize = 103;

/// An engine cannot listen on a socket whose path is too long, and then
/// runs without a local session. Say so instead of listing nothing. The
/// length is the real path's (symbolic links resolved, as macOS's
/// `/tmp` and `/var` are), which is what the socket ends up at.
pub(super) fn endpoint_fits(directory: &Path) -> io::Result<()> {
    let length = endpoint(&real_path(directory), &"0".repeat(24)).len();
    if length > SOCKET_PATH_MAX {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "The Zword session folder {} is too long for a local socket ({length} bytes, limit {SOCKET_PATH_MAX}). \
                 Set ZWORD_STATE_DIR to a shorter absolute folder for the engine and the GUI.",
                directory.display()
            ),
        ));
    }
    Ok(())
}

/// `path` with symbolic links resolved: its nearest existing ancestor made
/// canonical, with the rest of `path` after it.
fn real_path(path: &Path) -> PathBuf {
    let mut rest = Vec::new();
    let mut existing = path;
    loop {
        if let Ok(real) = fs::canonicalize(existing) {
            return rest.iter().rev().fold(real, |path, name| path.join(name));
        }
        match (existing.parent(), existing.file_name()) {
            (Some(parent), Some(name)) => {
                rest.push(name.to_owned());
                existing = parent;
            }
            _ => return path.to_path_buf(),
        }
    }
}

/// Why an engine started from this window cannot open its local session,
/// when the session folder shows it. The engine says only that it could
/// not start one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LocalSessionProblem {
    /// One plain sentence.
    pub reason: String,
    /// The session folder.
    pub folder: PathBuf,
}

/// The session folder's problem, if it has one the GUI can see: a path
/// through a symbolic link (the engine refuses one), a socket path that is
/// too long, or a folder others can read.
pub(crate) fn local_session_problem() -> Option<LocalSessionProblem> {
    let folder = session_directory()?;
    problem_with(&folder).map(|reason| LocalSessionProblem { reason, folder })
}

fn problem_with(folder: &Path) -> Option<String> {
    let real = real_path(folder);
    if real != folder {
        return Some(format!(
            "The session folder is reached through a symbolic link, which the engine refuses. \
             Set ZWORD_STATE_DIR to a folder without one, such as {}.",
            real.parent().unwrap_or(&real).display()
        ));
    }
    if let Err(error) = endpoint_fits(folder) {
        return Some(
            error
                .to_string()
                .replace(&format!(" {}", folder.display()), ""),
        );
    }
    match fs::symlink_metadata(folder) {
        Ok(metadata) if !metadata.is_dir() || !private(&metadata) => Some(
            "The session folder is not private: Zword needs a folder that you own and no one else can read."
                .to_owned(),
        ),
        _ => None,
    }
}

/// Remove the session record (registry entry, credential, socket and
/// lease) of the engine `pid`, which this process started and which has
/// ended but is not reaped, or was reaped and its PID is not in use. The
/// engine removes its own when it exits by itself; a killed one cannot.
/// Only private records that name `pid` are touched. Returns how many.
pub(crate) fn remove_records_of(pid: u32) -> usize {
    let Some(directory) = session_directory() else {
        return 0;
    };
    remove_records_in(&directory, pid)
}

fn remove_records_in(directory: &Path, pid: u32) -> usize {
    if pid == 0 || check_directory(directory).is_err() {
        return 0;
    }
    let Ok(entries) = fs::read_dir(directory) else {
        return 0;
    };
    let mut removed = 0;
    for entry in entries.take(DISCOVERY_LIMIT).flatten() {
        let name = entry.file_name();
        let Some(id) = name.to_str().and_then(|name| name.strip_suffix(".json")) else {
            continue;
        };
        if !valid_session_id(id)
            || read_entry(directory, id).map(|entry| entry.pid).ok() != Some(pid)
        {
            continue;
        }
        for extension in ["json", "token", "tmp", "lck"] {
            let _ = fs::remove_file(directory.join(format!("{id}.{extension}")));
        }
        let socket = directory.join(format!("{id}.sock"));
        if fs::symlink_metadata(&socket).is_ok_and(|metadata| metadata.file_type().is_socket()) {
            let _ = fs::remove_file(socket);
        }
        removed += 1;
    }
    removed
}

/// Whether a process with this ID runs (or has ended and is not reaped).
pub(crate) fn process_is_running(pid: u32) -> bool {
    process_is_current_user(pid)
}

pub(super) fn local_path(path: &Path) -> bool {
    path.is_absolute()
}

pub(super) fn check_directory(path: &Path) -> io::Result<()> {
    let metadata = fs::symlink_metadata(path)?;
    if !metadata.is_dir() || !private(&metadata) {
        return Err(invalid("Zword session directory is not private."));
    }
    Ok(())
}

pub(super) fn open_private_file(path: &Path) -> io::Result<File> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() || !private(&metadata) || metadata.nlink() != 1 {
        return Err(invalid(
            "Zword session metadata is not a private regular file.",
        ));
    }
    Ok(file)
}

fn private(metadata: &Metadata) -> bool {
    // SAFETY: `geteuid` takes no pointers or preconditions and cannot fail.
    let uid = unsafe { libc::geteuid() };
    metadata.uid() == uid && metadata.mode() & 0o077 == 0
}

pub(super) fn process_is_current_user(pid: u32) -> bool {
    let Ok(pid) = i32::try_from(pid) else {
        return false;
    };
    // SAFETY: with signal 0 and a positive `pid`, `kill` sends no signal and
    // only checks process existence and permission.
    pid > 0 && unsafe { libc::kill(pid, 0) } == 0
}

pub(super) fn connect(entry: &SessionEntry) -> io::Result<Streams> {
    if !process_is_current_user(entry.pid) {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            "Zword session process is unavailable.",
        ));
    }
    let path = entry.directory.join(format!("{}.sock", entry.session_id));
    let metadata = fs::symlink_metadata(&path)?;
    if !metadata.file_type().is_socket() || !private(&metadata) {
        return Err(invalid(
            "Zword session endpoint is not a private Unix socket.",
        ));
    }
    let connection = Socket::new(Domain::UNIX, Type::STREAM, None)?;
    connection.connect_timeout(&SockAddr::unix(path)?, HANDSHAKE_TIMEOUT)?;
    let mut socket = UnixStream::from(OwnedFd::from(connection));
    check_peer(&socket, entry.pid)?;
    socket.set_read_timeout(Some(HANDSHAKE_TIMEOUT))?;
    socket.set_write_timeout(Some(HANDSHAKE_TIMEOUT))?;
    authenticate(&mut socket, entry)?;
    socket.set_read_timeout(None)?;
    socket.set_write_timeout(Some(Duration::from_secs(15)))?;
    let writer = socket.try_clone()?;
    let control = socket.try_clone()?;
    Ok(Streams {
        reader: Box::new(socket),
        writer: Box::new(writer),
        disconnect: Box::new(move || match control.shutdown(Shutdown::Both) {
            Err(error) if error.kind() == io::ErrorKind::NotConnected => Ok(()),
            result => result,
        }),
    })
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn check_peer(socket: &UnixStream, pid: u32) -> io::Result<()> {
    let mut peer = libc::ucred {
        pid: 0,
        uid: 0,
        gid: 0,
    };
    let mut size = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
    // SAFETY: `socket` owns a live Unix stream fd; `peer` and `size` are
    // initialized, exclusively borrowed locals matching `SO_PEERCRED`.
    let status = unsafe {
        libc::getsockopt(
            socket.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            std::ptr::from_mut(&mut peer).cast(),
            &mut size,
        )
    };
    if status != 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `geteuid` takes no pointers or preconditions and cannot fail.
    let euid = unsafe { libc::geteuid() };
    if peer.uid != euid || u32::try_from(peer.pid) != Ok(pid) {
        return Err(invalid(
            "Zword session socket peer did not match the registry.",
        ));
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn check_peer(socket: &UnixStream, _pid: u32) -> io::Result<()> {
    let mut uid = 0;
    let mut gid = 0;
    // SAFETY: `socket` owns a live Unix stream fd; `uid` and `gid` are
    // exclusively borrowed locals of the types `getpeereid` expects.
    if unsafe { libc::getpeereid(socket.as_raw_fd(), &mut uid, &mut gid) } != 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `geteuid` takes no pointers or preconditions and cannot fail.
    let euid = unsafe { libc::geteuid() };
    if uid != euid {
        return Err(invalid(
            "Zword session socket peer is owned by a different user.",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::os::unix::fs::{PermissionsExt, symlink};
    use std::os::unix::net::UnixListener;

    use super::*;

    #[test]
    fn long_session_folders_are_reported() {
        assert!(
            endpoint_fits(Path::new(
                "/Users/u/Library/Application Support/zword/sessions"
            ))
            .is_ok()
        );
        let deep = Path::new("/")
            .join("d".repeat(SOCKET_PATH_MAX))
            .join("sessions");
        let error = endpoint_fits(&deep).unwrap_err();
        assert!(error.to_string().contains("ZWORD_STATE_DIR"));
    }

    /// A private folder short enough for a socket (macOS's own temporary
    /// folder is too deep once its links are resolved).
    fn private_dir() -> tempfile::TempDir {
        let directory = tempfile::tempdir_in("/tmp").unwrap();
        fs::set_permissions(directory.path(), fs::Permissions::from_mode(0o700)).unwrap();
        directory
    }

    /// A registry entry for `pid` in `directory`, as the engine writes it:
    /// record, credential, socket and lease.
    fn write_record(directory: &Path, id: &str, pid: u32) -> UnixListener {
        let record = serde_json::json!({
            "protocol_version": 1,
            "session_id": id,
            "pid": pid,
            "transport": TRANSPORT,
            "endpoint": endpoint(directory, id),
            "token_path": directory.join(format!("{id}.token")),
            "started_unix_ms": 1,
            "clients": [],
            "open_binaries": [],
        });
        for (extension, bytes) in [
            ("json", serde_json::to_vec(&record).unwrap()),
            ("token", b"c".repeat(64)),
            ("lck", Vec::new()),
        ] {
            let path = directory.join(format!("{id}.{extension}"));
            fs::write(&path, bytes).unwrap();
            fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
        }
        UnixListener::bind(directory.join(format!("{id}.sock"))).unwrap()
    }

    #[test]
    fn a_dead_engines_record_is_removed_and_no_other() {
        let directory = private_dir();
        let dead = "d".repeat(24);
        let live = "e".repeat(24);
        let _dead = write_record(directory.path(), &dead, 4_000_001);
        let _live = write_record(directory.path(), &live, std::process::id());
        // A file that is not a record, with the dead ID in its name.
        fs::write(directory.path().join(format!("{dead}.note")), b"keep").unwrap();
        assert_eq!(remove_records_in(directory.path(), 4_000_001), 1);
        for extension in ["json", "token", "lck", "sock"] {
            assert!(
                !directory
                    .path()
                    .join(format!("{dead}.{extension}"))
                    .exists()
            );
            assert!(
                directory
                    .path()
                    .join(format!("{live}.{extension}"))
                    .exists()
            );
        }
        assert!(directory.path().join(format!("{dead}.note")).exists());
        assert_eq!(remove_records_in(directory.path(), 4_000_001), 0);
        // A folder others can read is not touched.
        fs::set_permissions(directory.path(), fs::Permissions::from_mode(0o755)).unwrap();
        assert_eq!(remove_records_in(directory.path(), std::process::id()), 0);
        assert!(directory.path().join(format!("{live}.json")).exists());
    }

    #[test]
    fn the_session_folder_problem_is_named() {
        let directory = private_dir();
        let real = fs::canonicalize(directory.path()).unwrap();
        let sessions = real.join("sessions");
        fs::create_dir(&sessions).unwrap();
        fs::set_permissions(&sessions, fs::Permissions::from_mode(0o700)).unwrap();
        assert_eq!(problem_with(&sessions), None);
        // Reached through a symbolic link: the engine refuses it.
        let link = real.join("link");
        symlink(&real, &link).unwrap();
        let reason = problem_with(&link.join("sessions")).unwrap();
        assert!(reason.contains("symbolic link"), "{reason}");
        assert!(reason.contains(&real.display().to_string()), "{reason}");
        // Not private.
        fs::set_permissions(&sessions, fs::Permissions::from_mode(0o755)).unwrap();
        assert!(problem_with(&sessions).unwrap().contains("not private"));
        // Too long, without the folder (shown on its own line).
        let deep = real.join("d".repeat(SOCKET_PATH_MAX)).join("sessions");
        let reason = problem_with(&deep).unwrap();
        assert!(reason.contains("too long"), "{reason}");
        assert!(!reason.contains(&real.display().to_string()), "{reason}");
    }

    /// The socket ends up at the real path, so that is what must fit.
    #[test]
    fn the_real_path_must_fit() {
        let directory = private_dir();
        let real = fs::canonicalize(directory.path()).unwrap();
        let link = real.join("l");
        let fits = endpoint(&link.join("sessions"), &"0".repeat(24)).len();
        if fits > SOCKET_PATH_MAX {
            eprintln!("skipped: the temporary folder is too deep");
            return;
        }
        let long = real.join("d".repeat(SOCKET_PATH_MAX + 1 - fits + 1));
        fs::create_dir(&long).unwrap();
        symlink(&long, &link).unwrap();
        assert_eq!(real_path(&link.join("sessions")), long.join("sessions"));
        assert!(endpoint_fits(&link.join("sessions")).is_err());
    }

    #[test]
    fn owner_socket_authenticates_and_disconnects() {
        let directory = tempfile::tempdir().unwrap();
        fs::set_permissions(directory.path(), fs::Permissions::from_mode(0o700)).unwrap();
        let id = "a".repeat(24);
        let path = directory.path().join(format!("{id}.sock"));
        let token_path = directory.path().join(format!("{id}.token"));
        let token = "b".repeat(64);
        fs::write(&token_path, &token).unwrap();
        fs::set_permissions(&token_path, fs::Permissions::from_mode(0o600)).unwrap();
        let alias = directory.path().join("linked.token");
        symlink(&token_path, &alias).unwrap();
        assert!(open_private_file(&alias).is_err());
        let listener = UnixListener::bind(&path).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            stream.set_read_timeout(Some(HANDSHAKE_TIMEOUT)).unwrap();
            let mut line = String::new();
            BufReader::new(&stream).read_line(&mut line).unwrap();
            assert_eq!(line, format!("ZWORD-SESSION-1 gui {token}\n"));
            stream.write_all(b"OK\n").unwrap();
            assert_eq!(stream.read(&mut [0; 1]).unwrap(), 0);
        });
        let entry = SessionEntry {
            session_id: id,
            pid: std::process::id(),
            started_unix_ms: 1,
            clients: Vec::new(),
            open_binaries: Vec::new(),
            directory: directory.path().to_path_buf(),
        };
        let streams = connect(&entry).unwrap();
        (streams.disconnect)().unwrap();
        server.join().unwrap();
    }
}
