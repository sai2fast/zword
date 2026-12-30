// theme-lint: 0
//! Owner-local session discovery and authenticated MCP transport.

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::Deserialize;

#[cfg(unix)]
#[allow(unsafe_code)]
mod unix;
#[cfg(windows)]
#[allow(unsafe_code)]
mod windows;
#[cfg(unix)]
use unix as platform;
#[cfg(unix)]
pub(crate) use unix::{local_session_problem, process_is_running, remove_records_of};
#[cfg(windows)]
use windows as platform;
#[cfg(windows)]
pub(crate) use windows::{check_staging_path, create_staging_dir, verify_staging_dir};

const REGISTRY_LIMIT: u64 = 64 * 1024;
const DISCOVERY_LIMIT: usize = 1024;
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);
const TOKEN_BYTES: usize = 64;

#[derive(Debug, Clone)]
pub struct SessionEntry {
    pub session_id: String,
    pub pid: u32,
    pub started_unix_ms: u64,
    pub clients: Vec<SessionClient>,
    pub open_binaries: Vec<String>,
    directory: PathBuf,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SessionClient {
    pub client_id: u64,
    pub name: String,
    pub role: SessionRole,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionRole {
    Gui,
    Agent,
}

impl SessionRole {
    pub fn label(self) -> &'static str {
        match self {
            Self::Gui => "GUI",
            Self::Agent => "Agent",
        }
    }
}

#[derive(Deserialize)]
struct SessionRecord {
    protocol_version: u32,
    session_id: String,
    pid: u32,
    transport: String,
    endpoint: String,
    token_path: PathBuf,
    started_unix_ms: u64,
    clients: Vec<SessionClient>,
    open_binaries: Vec<String>,
}

impl SessionEntry {
    /// An entry as discovery would return it, for tests elsewhere.
    #[cfg(test)]
    pub fn for_test(
        session_id: &str,
        clients: Vec<SessionClient>,
        open_binaries: Vec<String>,
    ) -> Self {
        Self {
            session_id: session_id.to_owned(),
            pid: 1,
            started_unix_ms: 0,
            clients,
            open_binaries,
            directory: PathBuf::new(),
        }
    }
}

pub fn discover_sessions() -> io::Result<Vec<SessionEntry>> {
    let Some(directory) = session_directory() else {
        return Ok(Vec::new());
    };
    discover(&directory).map_err(|error| DiscoveryError::from_io(&error, &directory).into())
}

/// Why sessions could not be listed, as the Agents sidebar shows it: a
/// header, a muted detail and the folder on its own line. It reaches the
/// window as text (one part per line, see `Display`) and is read back with
/// [`DiscoveryError::parse`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscoveryError {
    pub title: String,
    pub detail: String,
    /// The session folder, when the problem is with it.
    pub path: Option<String>,
}

impl DiscoveryError {
    fn from_io(error: &io::Error, directory: &Path) -> Self {
        let shown = directory.display().to_string();
        let raw = error.to_string();
        let (title, detail) = match error.kind() {
            // `endpoint_fits`: the message names the folder; it goes on its
            // own line instead.
            io::ErrorKind::InvalidInput => (
                "Session folder path is too long",
                raw.replace(&format!(" {shown}"), ""),
            ),
            io::ErrorKind::InvalidData => (
                "Session folder is not private",
                "Zword trusts only a session folder that you own and no one else can read."
                    .to_owned(),
            ),
            io::ErrorKind::PermissionDenied => ("Session folder cannot be read", raw),
            _ => ("Sessions could not be listed", raw),
        };
        Self {
            title: title.to_owned(),
            detail,
            path: Some(shown),
        }
    }

    /// Read back what `Display` wrote. A one-line message (from an older
    /// path, or any other error) becomes the detail under a plain title.
    pub fn parse(text: &str) -> Self {
        let lines: Vec<&str> = text
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .collect();
        match lines.as_slice() {
            [] => Self {
                title: "Sessions could not be listed".into(),
                detail: String::new(),
                path: None,
            },
            [only] => Self {
                title: "Sessions could not be listed".into(),
                detail: (*only).to_owned(),
                path: None,
            },
            [title, rest @ ..] => {
                let (path, detail) = match rest.split_last() {
                    Some((last, detail)) if looks_like_path(last) => {
                        (Some((*last).to_owned()), detail)
                    }
                    _ => (None, rest),
                };
                Self {
                    title: (*title).to_owned(),
                    detail: detail.join(" "),
                    path,
                }
            }
        }
    }
}

impl std::fmt::Display for DiscoveryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}\n{}", self.title, self.detail)?;
        if let Some(path) = &self.path {
            write!(f, "\n{path}")?;
        }
        Ok(())
    }
}

impl From<DiscoveryError> for io::Error {
    fn from(error: DiscoveryError) -> Self {
        io::Error::other(error.to_string())
    }
}

/// An absolute path: `/…`, `C:\…` or `\\server\…`.
fn looks_like_path(text: &str) -> bool {
    let bytes = text.as_bytes();
    text.starts_with('/')
        || text.starts_with(r"\\")
        || (bytes.len() > 2 && bytes[0].is_ascii_alphabetic() && &bytes[1..3] == br":\")
}

pub fn find_session(id: &str) -> io::Result<SessionEntry> {
    if !valid_session_id(id) {
        return Err(invalid("Invalid Zword session ID."));
    }
    let directory = session_directory().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::NotFound,
            "Zword state directory is unavailable.",
        )
    })?;
    platform::check_directory(&directory)?;
    let entry = read_entry(&directory, id)?;
    if !platform::process_is_current_user(entry.pid) {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            "Zword session process is unavailable.",
        ));
    }
    Ok(entry)
}

pub fn valid_session_id(id: &str) -> bool {
    lower_hex(id.as_bytes(), 24)
}

pub fn valid_binary_id(id: &str) -> bool {
    lower_hex(id.as_bytes(), 64)
}

fn session_directory() -> Option<PathBuf> {
    let absolute_env = |key| {
        std::env::var_os(key)
            .map(PathBuf::from)
            .filter(|path| platform::local_path(path))
    };
    let state = absolute_env("ZWORD_STATE_DIR").or_else(|| {
        #[cfg(windows)]
        let base = absolute_env("LOCALAPPDATA");
        #[cfg(target_os = "macos")]
        let base = absolute_env("HOME").map(|path| path.join("Library/Application Support"));
        #[cfg(all(unix, not(target_os = "macos")))]
        let base = absolute_env("XDG_STATE_HOME")
            .or_else(|| absolute_env("HOME").map(|path| path.join(".local/state")));
        base.map(|path| path.join("zword"))
    });
    state.map(|path| path.join("sessions"))
}

fn discover(directory: &Path) -> io::Result<Vec<SessionEntry>> {
    platform::endpoint_fits(directory)?;
    match platform::check_directory(directory) {
        Ok(()) => {}
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(error),
    }
    let mut entries = Vec::new();
    for entry in fs::read_dir(directory)?.take(DISCOVERY_LIMIT) {
        let Ok(entry) = entry else { continue };
        let name = entry.file_name();
        let Some(id) = name.to_str().and_then(|text| text.strip_suffix(".json")) else {
            continue;
        };
        if lower_hex(id.as_bytes(), 24)
            && let Ok(entry) = read_entry(directory, id)
            && platform::process_is_current_user(entry.pid)
        {
            entries.push(entry);
        }
    }
    entries.sort_unstable_by(|a, b| {
        b.started_unix_ms
            .cmp(&a.started_unix_ms)
            .then_with(|| a.session_id.cmp(&b.session_id))
    });
    Ok(entries)
}

fn read_entry(directory: &Path, id: &str) -> io::Result<SessionEntry> {
    let mut bytes = Vec::new();
    platform::open_private_file(&directory.join(format!("{id}.json")))?
        .take(REGISTRY_LIMIT + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > REGISTRY_LIMIT {
        return Err(invalid(
            "Zword session registry entry exceeds its size limit.",
        ));
    }
    parse_entry(directory, id, &bytes)
}

fn parse_entry(directory: &Path, id: &str, bytes: &[u8]) -> io::Result<SessionEntry> {
    let mut record: SessionRecord = serde_json::from_slice(bytes)
        .map_err(|_| invalid("Invalid Zword session registry entry."))?;
    if record.protocol_version != 1
        || record.session_id != id
        || record.pid == 0
        || record.transport != platform::TRANSPORT
        || record.endpoint != platform::endpoint(directory, id)
        || record.token_path != token_path(directory, id)
    {
        return Err(invalid(
            "Unexpected Zword session endpoint or credential location.",
        ));
    }
    record.clients.truncate(128);
    for client in &mut record.clients {
        client.name = super::text::label(&client.name);
    }
    record
        .open_binaries
        .retain(|binary| lower_hex(binary.as_bytes(), 64));
    record.open_binaries.truncate(128);
    Ok(SessionEntry {
        session_id: record.session_id,
        pid: record.pid,
        started_unix_ms: record.started_unix_ms,
        clients: record.clients,
        open_binaries: record.open_binaries,
        directory: directory.to_path_buf(),
    })
}

pub(crate) type Reader = Box<dyn Read + Send>;
pub(crate) type Writer = Box<dyn Write + Send>;
pub(crate) type Disconnect = Box<dyn Fn() -> io::Result<()> + Send + Sync>;

pub(crate) struct Streams {
    pub(crate) reader: Reader,
    pub(crate) writer: Writer,
    pub(crate) disconnect: Disconnect,
}

pub(crate) fn connect(entry: &SessionEntry) -> io::Result<Streams> {
    if !lower_hex(entry.session_id.as_bytes(), 24) {
        return Err(invalid("Invalid Zword session ID."));
    }
    platform::check_directory(&entry.directory)?;
    let current = read_entry(&entry.directory, &entry.session_id)?;
    if current.pid != entry.pid || current.started_unix_ms != entry.started_unix_ms {
        return Err(invalid("Zword session registry changed."));
    }
    platform::connect(&current)
}

fn token_path(directory: &Path, id: &str) -> PathBuf {
    directory.join(format!("{id}.token"))
}

fn authenticate(stream: &mut (impl Read + Write), entry: &SessionEntry) -> io::Result<()> {
    const HEADER: &[u8] = b"ZWORD-SESSION-1 gui ";
    let mut token_file: File =
        platform::open_private_file(&token_path(&entry.directory, &entry.session_id))?;
    let mut request = [b'\n'; HEADER.len() + TOKEN_BYTES + 1];
    request[..HEADER.len()].copy_from_slice(HEADER);
    let token = &mut request[HEADER.len()..HEADER.len() + TOKEN_BYTES];
    token_file.read_exact(token)?;
    if token_file.read(&mut [0; 1])? != 0 || !lower_hex(token, TOKEN_BYTES) {
        return Err(invalid("Invalid Zword session credential."));
    }
    stream.write_all(&request)?;
    stream.flush()?;
    let mut response = [0; 3];
    stream.read_exact(&mut response).map_err(|_| {
        io::Error::new(
            io::ErrorKind::PermissionDenied,
            "Zword session authentication did not complete.",
        )
    })?;
    if &response != b"OK\n" {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "Zword session authentication was refused.",
        ));
    }
    Ok(())
}

fn lower_hex(bytes: &[u8], length: usize) -> bool {
    bytes.len() == length
        && bytes
            .iter()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(b))
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn registry_rejects_redirected_endpoints_and_credentials() {
        let directory = std::env::temp_dir().join("zword-test/sessions");
        let id = "a".repeat(24);
        let safe = json!({
            "protocol_version": 1,
            "session_id": id,
            "pid": std::process::id(),
            "transport": platform::TRANSPORT,
            "endpoint": platform::endpoint(&directory, &id),
            "token_path": token_path(&directory, &id),
            "started_unix_ms": 1,
            "clients": [{ "client_id": 4, "name": "agent", "role": "agent" }],
            "open_binaries": ["b".repeat(64), "invalid"],
        });
        let parse = |record: serde_json::Value| {
            parse_entry(&directory, &id, &serde_json::to_vec(&record).unwrap())
        };
        let parsed = parse(safe.clone()).unwrap();
        assert_eq!(parsed.clients[0].role, SessionRole::Agent);
        assert_eq!(parsed.open_binaries.len(), 1);
        let mut untrusted = safe.clone();
        untrusted["clients"][0]["name"] = json!("left\n\u{202e}right");
        let entry = parse(untrusted).unwrap();
        assert_eq!(entry.clients[0].name, r"left\u{a}\u{202e}right");
        for (field, value) in [
            ("transport", json!("tcp")),
            (
                "endpoint",
                json!(r"\\another-host\pipe\zword-mcp-session-aaaaaaaaaaaaaaaaaaaaaaaa"),
            ),
            ("token_path", json!(directory.join("different.token"))),
            ("session_id", json!("b".repeat(24))),
            ("protocol_version", json!(2)),
        ] {
            let mut rejected = safe.clone();
            rejected[field] = value;
            assert!(parse(rejected).is_err(), "{field} redirected the session");
        }
    }

    #[test]
    fn discovery_errors_keep_the_folder_on_its_own_line() {
        let directory = Path::new("/private/tmp/zword/sessions");
        let long = io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "The Zword session folder {} is too long for a local socket (120 bytes, limit 103). \
                 Set ZWORD_STATE_DIR to a shorter absolute folder.",
                directory.display()
            ),
        );
        let error = DiscoveryError::from_io(&long, directory);
        assert_eq!(error.title, "Session folder path is too long");
        assert!(!error.detail.contains("/private"), "{}", error.detail);
        assert!(
            error
                .detail
                .starts_with("The Zword session folder is too long")
        );
        let text = io::Error::from(error.clone()).to_string();
        assert_eq!(DiscoveryError::parse(&text), error);
        assert_eq!(
            DiscoveryError::parse(&text).path.as_deref(),
            Some("/private/tmp/zword/sessions")
        );
        let private = DiscoveryError::from_io(
            &invalid("Zword session directory is not private."),
            directory,
        );
        assert_eq!(private.title, "Session folder is not private");
        assert_eq!(DiscoveryError::parse(&private.to_string()), private);
        // Any other one-line message is the detail under a plain title.
        let plain = DiscoveryError::parse("Permission denied (os error 13)");
        assert_eq!(plain.title, "Sessions could not be listed");
        assert_eq!(plain.detail, "Permission denied (os error 13)");
        assert_eq!(plain.path, None);
        assert!(looks_like_path(r"C:\Users\a\zword\sessions"));
        assert!(!looks_like_path("Set ZWORD_STATE_DIR."));
    }
}
