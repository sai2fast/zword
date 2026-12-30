// theme-lint: 0
use std::ffi::c_void;
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::windows::ffi::OsStrExt;
use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::path::{Component, Path, Prefix};
use std::ptr::{addr_of_mut, null, null_mut};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{
    ERROR_BROKEN_PIPE, ERROR_HANDLE_EOF, ERROR_IO_PENDING, ERROR_PIPE_BUSY, GENERIC_READ,
    GENERIC_WRITE, HANDLE, INVALID_HANDLE_VALUE, LocalFree, WAIT_TIMEOUT,
};
use windows_sys::Win32::Security::Authorization::{GetSecurityInfo, SE_FILE_OBJECT};
use windows_sys::Win32::Security::{
    ACCESS_ALLOWED_ACE, ACE_HEADER, ACL, DACL_SECURITY_INFORMATION, EqualSid, GetAce,
    GetSecurityDescriptorControl, GetTokenInformation, IsValidAcl, IsValidSid, IsWellKnownSid,
    OWNER_SECURITY_INFORMATION, PSECURITY_DESCRIPTOR, PSID, SE_DACL_PROTECTED, TOKEN_QUERY,
    TOKEN_USER, TokenUser, WinBuiltinAdministratorsSid, WinLocalSystemSid,
};
use windows_sys::Win32::Storage::FileSystem::{
    CreateFileW, FILE_ATTRIBUTE_REPARSE_POINT, FILE_FLAG_BACKUP_SEMANTICS,
    FILE_FLAG_OPEN_REPARSE_POINT, FILE_FLAG_OVERLAPPED, FILE_READ_ATTRIBUTES, OPEN_EXISTING,
    READ_CONTROL, ReadFile, SECURITY_IDENTIFICATION, SECURITY_SQOS_PRESENT, WriteFile,
};
use windows_sys::Win32::System::IO::{
    CancelIoEx, GetOverlappedResult, GetOverlappedResultEx, OVERLAPPED,
};
use windows_sys::Win32::System::Pipes::{GetNamedPipeServerProcessId, WaitNamedPipeW};
use windows_sys::Win32::System::Threading::{
    CreateEventW, GetCurrentProcess, INFINITE, OpenProcess, OpenProcessToken,
    PROCESS_QUERY_LIMITED_INFORMATION,
};

use super::{HANDSHAKE_TIMEOUT, SessionEntry, Streams, authenticate, invalid};

pub(super) const TRANSPORT: &str = "named_pipe";

pub(super) fn local_path(path: &Path) -> bool {
    path.is_absolute()
        && matches!(
            path.components().next(),
            Some(Component::Prefix(prefix)) if matches!(prefix.kind(), Prefix::Disk(_) | Prefix::VerbatimDisk(_)),
        )
}

/// Refuse shares, mapped network drives and redirects at any level of the
/// staging path. Check from the drive down before creating missing parents.
pub(crate) fn check_staging_path(path: &Path) -> io::Result<()> {
    use windows_sys::Win32::Storage::FileSystem::GetDriveTypeW;
    let refused = || invalid("Choose a local staging folder without links or junctions.");
    if !local_path(path) || path.components().any(|c| c == Component::ParentDir) {
        return Err(refused());
    }
    let mut ancestors = path.ancestors().collect::<Vec<_>>().into_iter().rev();
    let root = ancestors.next().ok_or_else(refused)?;
    let drive = root
        .as_os_str()
        .encode_wide()
        .chain([0])
        .collect::<Vec<_>>();
    // DRIVE_REMOVABLE, DRIVE_FIXED, DRIVE_RAMDISK
    if !matches!(unsafe { GetDriveTypeW(drive.as_ptr()) }, 2 | 3 | 6) {
        return Err(refused());
    }
    for part in ancestors {
        match std::fs::symlink_metadata(part) {
            Ok(m) if m.is_dir() && m.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT == 0 => {}
            Ok(_) => return Err(refused()),
            Err(e) if e.kind() == io::ErrorKind::NotFound => break,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

/// Grant only this user access, including to child files. Supply the
/// protected DACL at creation so no copy ever inherits broad permissions.
pub(crate) fn create_staging_dir(path: &Path) -> io::Result<()> {
    use windows_sys::Win32::Security::{
        ACL_REVISION, AddAccessAllowedAceEx, CONTAINER_INHERIT_ACE, InitializeAcl,
        InitializeSecurityDescriptor, OBJECT_INHERIT_ACE, SECURITY_ATTRIBUTES, SECURITY_DESCRIPTOR,
        SetSecurityDescriptorControl, SetSecurityDescriptorDacl,
    };
    use windows_sys::Win32::Storage::FileSystem::{CreateDirectoryW, FILE_ALL_ACCESS};
    const SECURITY_DESCRIPTOR_REVISION: u32 = 1;
    let user = User::read(unsafe { GetCurrentProcess() })?;
    let mut buffer = [0_u32; 64]; // ACL header and one ACE with a SID of at most 68 bytes
    let acl = buffer.as_mut_ptr().cast::<ACL>();
    let mut descriptor = SECURITY_DESCRIPTOR::default();
    let sd = addr_of_mut!(descriptor).cast();
    let attributes = SECURITY_ATTRIBUTES {
        nLength: std::mem::size_of::<SECURITY_ATTRIBUTES>() as u32,
        lpSecurityDescriptor: sd,
        bInheritHandle: 0,
    };
    let name = path
        .as_os_str()
        .encode_wide()
        .chain([0])
        .collect::<Vec<_>>();
    // The absolute descriptor, ACL and user token storage all outlive CreateDirectoryW.
    let created =
        unsafe { InitializeAcl(acl, std::mem::size_of_val(&buffer) as u32, ACL_REVISION) } != 0
            && unsafe {
                AddAccessAllowedAceEx(
                    acl,
                    ACL_REVISION,
                    OBJECT_INHERIT_ACE | CONTAINER_INHERIT_ACE,
                    FILE_ALL_ACCESS,
                    user.sid(),
                )
            } != 0
            && unsafe { InitializeSecurityDescriptor(sd, SECURITY_DESCRIPTOR_REVISION) } != 0
            && unsafe { SetSecurityDescriptorDacl(sd, 1, acl, 0) } != 0
            && unsafe { SetSecurityDescriptorControl(sd, SE_DACL_PROTECTED, SE_DACL_PROTECTED) }
                != 0
            && unsafe { CreateDirectoryW(name.as_ptr(), &attributes) } != 0;
    if !created {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

pub(crate) fn verify_staging_dir(path: &Path) -> io::Result<()> {
    check_staging_path(path)?;
    check_directory(path)
        .map_err(|_| invalid("The staging folder must be private to your Windows account."))
}

/// Named pipes do not depend on the registry path's length.
pub(super) fn endpoint_fits(_directory: &Path) -> io::Result<()> {
    Ok(())
}

pub(super) fn endpoint(_directory: &Path, id: &str) -> String {
    format!(r"\\.\pipe\zword-mcp-session-{id}")
}

pub(super) fn check_directory(path: &Path) -> io::Result<()> {
    let file = OpenOptions::new()
        .access_mode(READ_CONTROL | FILE_READ_ATTRIBUTES)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)?;
    check_file(&file, true)
}

pub(super) fn open_private_file(path: &Path) -> io::Result<File> {
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)?;
    check_file(&file, false)?;
    Ok(file)
}

fn check_file(file: &File, directory: bool) -> io::Result<()> {
    let metadata = file.metadata()?;
    if metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0
        || (directory && !metadata.is_dir())
        || (!directory && !metadata.is_file())
    {
        return Err(invalid(
            "Zword session metadata is not at its expected private file type.",
        ));
    }
    let user = User::read(unsafe { GetCurrentProcess() })?;
    let mut owner: PSID = null_mut();
    let mut dacl: *mut ACL = null_mut();
    let mut descriptor: PSECURITY_DESCRIPTOR = null_mut();
    let status = unsafe {
        GetSecurityInfo(
            file.as_raw_handle(),
            SE_FILE_OBJECT,
            OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
            &mut owner,
            null_mut(),
            &mut dacl,
            null_mut(),
            &mut descriptor,
        )
    };
    let descriptor = SecurityDescriptor(descriptor);
    if status != 0 {
        return Err(io::Error::from_raw_os_error(status as i32));
    }
    if descriptor.0.is_null() || dacl.is_null() || !trusted_sid(owner, user.sid()) {
        return Err(invalid(
            "Zword session metadata has an untrusted owner or access list.",
        ));
    }
    let mut control = 0;
    let mut revision = 0;
    if unsafe { GetSecurityDescriptorControl(descriptor.0, &mut control, &mut revision) } == 0 {
        return Err(io::Error::last_os_error());
    }
    if control & SE_DACL_PROTECTED == 0 || !private_acl(dacl, user.sid())? {
        return Err(invalid(
            "Zword session metadata is accessible outside the current user.",
        ));
    }
    Ok(())
}

fn private_acl(dacl: *const ACL, user: PSID) -> io::Result<bool> {
    if unsafe { IsValidAcl(dacl) } == 0 {
        return Ok(false);
    }
    // Zword creates ordinary allow ACEs for the current user, SYSTEM, and
    // Administrators. An unrecognized ACE is outside that contract.
    for index in 0..u32::from(unsafe { (*dacl).AceCount }) {
        let mut ace: *mut c_void = null_mut();
        if unsafe { GetAce(dacl, index, &mut ace) } == 0 {
            return Err(io::Error::last_os_error());
        }
        let header = unsafe { &*ace.cast::<ACE_HEADER>() };
        if header.AceType == 1 {
            // ACCESS_DENIED_ACE_TYPE
            continue;
        }
        if header.AceType != 0 // ACCESS_ALLOWED_ACE_TYPE
            || usize::from(header.AceSize) < std::mem::size_of::<ACCESS_ALLOWED_ACE>()
        {
            return Ok(false);
        }
        let sid = unsafe { addr_of_mut!((*ace.cast::<ACCESS_ALLOWED_ACE>()).SidStart).cast() };
        if !trusted_sid(sid, user) {
            return Ok(false);
        }
    }
    Ok(true)
}

fn trusted_sid(sid: PSID, current: PSID) -> bool {
    !sid.is_null()
        && unsafe { IsValidSid(sid) } != 0
        && (unsafe { EqualSid(sid, current) } != 0
            || unsafe { IsWellKnownSid(sid, WinLocalSystemSid) } != 0
            || unsafe { IsWellKnownSid(sid, WinBuiltinAdministratorsSid) } != 0)
}

struct SecurityDescriptor(PSECURITY_DESCRIPTOR);

impl Drop for SecurityDescriptor {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { LocalFree(self.0) };
        }
    }
}

struct User(Vec<usize>);

impl User {
    fn read(process: HANDLE) -> io::Result<Self> {
        let mut token = null_mut();
        if unsafe { OpenProcessToken(process, TOKEN_QUERY, &mut token) } == 0 {
            return Err(io::Error::last_os_error());
        }
        let token = unsafe { OwnedHandle::from_raw_handle(token) };
        let mut size = 0;
        unsafe { GetTokenInformation(token.as_raw_handle(), TokenUser, null_mut(), 0, &mut size) };
        if size < std::mem::size_of::<TOKEN_USER>() as u32 || size > 65536 {
            return Err(invalid("Invalid Zword session process token."));
        }
        let mut bytes = vec![0usize; (size as usize).div_ceil(std::mem::size_of::<usize>())];
        if unsafe {
            GetTokenInformation(
                token.as_raw_handle(),
                TokenUser,
                bytes.as_mut_ptr().cast(),
                size,
                &mut size,
            )
        } == 0
        {
            return Err(io::Error::last_os_error());
        }
        Ok(Self(bytes))
    }

    fn sid(&self) -> PSID {
        unsafe { (*self.0.as_ptr().cast::<TOKEN_USER>()).User.Sid }
    }
}

pub(super) fn process_is_current_user(pid: u32) -> bool {
    let process = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
    if process.is_null() {
        return false;
    }
    let process = unsafe { OwnedHandle::from_raw_handle(process) };
    let Ok(peer) = User::read(process.as_raw_handle()) else {
        return false;
    };
    let Ok(current) = User::read(unsafe { GetCurrentProcess() }) else {
        return false;
    };
    unsafe { EqualSid(peer.sid(), current.sid()) != 0 }
}

pub(super) fn connect(entry: &SessionEntry) -> io::Result<Streams> {
    let endpoint = endpoint(&entry.directory, &entry.session_id);
    let path = std::ffi::OsStr::new(&endpoint)
        .encode_wide()
        .chain([0])
        .collect::<Vec<_>>();
    let started = Instant::now();
    let handle = loop {
        let value = unsafe {
            CreateFileW(
                path.as_ptr(),
                GENERIC_READ | GENERIC_WRITE,
                0,
                null(),
                OPEN_EXISTING,
                FILE_FLAG_OVERLAPPED | SECURITY_SQOS_PRESENT | SECURITY_IDENTIFICATION,
                null_mut(),
            )
        };
        if value != INVALID_HANDLE_VALUE {
            break unsafe { OwnedHandle::from_raw_handle(value) };
        }
        let error = io::Error::last_os_error();
        let remaining = HANDSHAKE_TIMEOUT.saturating_sub(started.elapsed());
        if error.raw_os_error() != Some(ERROR_PIPE_BUSY as i32) || remaining.is_zero() {
            return Err(error);
        }
        if unsafe { WaitNamedPipeW(path.as_ptr(), millis(remaining)) } == 0 {
            return Err(io::Error::last_os_error());
        }
    };
    let mut pid = 0;
    if unsafe { GetNamedPipeServerProcessId(handle.as_raw_handle(), &mut pid) } == 0 {
        return Err(io::Error::last_os_error());
    }
    if pid != entry.pid || !process_is_current_user(pid) {
        return Err(invalid(
            "Zword session pipe peer did not match the registry.",
        ));
    }

    let pipe = Arc::new(Pipe {
        handle,
        closed: Mutex::new(false),
    });
    let mut handshake = PipeStream {
        pipe: pipe.clone(),
        timeout: Some(HANDSHAKE_TIMEOUT),
    };
    authenticate(&mut handshake, entry)?;
    Ok(Streams {
        reader: Box::new(PipeStream {
            pipe: pipe.clone(),
            timeout: None,
        }),
        writer: Box::new(PipeStream {
            pipe: pipe.clone(),
            timeout: Some(Duration::from_secs(15)),
        }),
        disconnect: Box::new(move || {
            pipe.disconnect();
            Ok(())
        }),
    })
}

struct Pipe {
    handle: OwnedHandle,
    closed: Mutex<bool>,
}

impl Pipe {
    fn disconnect(&self) {
        let mut closed = self.closed.lock().unwrap();
        if !*closed {
            *closed = true;
            // No new operations can be submitted after this lock is acquired.
            unsafe { CancelIoEx(self.handle.as_raw_handle(), null()) };
        }
    }
}

struct PipeStream {
    pipe: Arc<Pipe>,
    timeout: Option<Duration>,
}

impl PipeStream {
    fn transfer(&self, initiate: impl FnOnce(HANDLE, *mut OVERLAPPED) -> i32) -> io::Result<usize> {
        // Keep this operation's event and OVERLAPPED alive through completion
        // or cancellation. The caller also keeps its buffer alive in this scope.
        let event = unsafe { CreateEventW(null(), 1, 0, null()) };
        if event.is_null() {
            return Err(io::Error::last_os_error());
        }
        let event = unsafe { OwnedHandle::from_raw_handle(event) };
        let mut operation = OVERLAPPED {
            hEvent: event.as_raw_handle(),
            ..Default::default()
        };
        let handle = self.pipe.handle.as_raw_handle();
        {
            let closed = self.pipe.closed.lock().unwrap();
            if *closed {
                return Err(io::Error::new(
                    io::ErrorKind::NotConnected,
                    "Zword session detached.",
                ));
            }
            if initiate(handle, &mut operation) == 0 {
                let error = io::Error::last_os_error();
                if error.raw_os_error() != Some(ERROR_IO_PENDING as i32) {
                    return Err(error);
                }
            }
        }
        let mut transferred = 0;
        let wait = self.timeout.map_or(INFINITE, millis);
        if unsafe { GetOverlappedResultEx(handle, &operation, &mut transferred, wait, 0) } == 0 {
            let error = io::Error::last_os_error();
            if error.raw_os_error() == Some(WAIT_TIMEOUT as i32) {
                // Cancellation is asynchronous. Wait until the OS no longer
                // references our stack operation or the caller's buffer.
                unsafe { CancelIoEx(handle, &operation) };
                unsafe { GetOverlappedResult(handle, &operation, &mut transferred, 1) };
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "Zword session I/O timed out.",
                ));
            }
            return Err(error);
        }
        Ok(transferred as usize)
    }
}

impl Read for PipeStream {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        if buffer.is_empty() {
            return Ok(0);
        }
        let size = buffer.len().min(u32::MAX as usize) as u32;
        match self.transfer(|handle, operation| unsafe {
            ReadFile(handle, buffer.as_mut_ptr(), size, null_mut(), operation)
        }) {
            Err(error)
                if matches!(
                    error.raw_os_error().map(|code| code as u32),
                    Some(ERROR_BROKEN_PIPE | ERROR_HANDLE_EOF)
                ) =>
            {
                Ok(0)
            }
            result => result,
        }
    }
}

impl Write for PipeStream {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        if buffer.is_empty() {
            return Ok(0);
        }
        let size = buffer.len().min(u32::MAX as usize) as u32;
        self.transfer(|handle, operation| unsafe {
            WriteFile(handle, buffer.as_ptr(), size, null_mut(), operation)
        })
    }

    fn flush(&mut self) -> io::Result<()> {
        // The overlapped write already completed. FlushFileBuffers would
        // additionally wait for the peer to read, including an idle peer.
        Ok(())
    }
}

fn millis(duration: Duration) -> u32 {
    duration.as_millis().clamp(1, u128::from(INFINITE - 1)) as u32
}

#[cfg(test)]
mod tests {
    use std::time::{SystemTime, UNIX_EPOCH};

    use windows_sys::Win32::Foundation::ERROR_OPERATION_ABORTED;
    use windows_sys::Win32::Storage::FileSystem::PIPE_ACCESS_DUPLEX;
    use windows_sys::Win32::System::Pipes::{
        CreateNamedPipeW, PIPE_REJECT_REMOTE_CLIENTS, PIPE_TYPE_BYTE,
    };

    use super::*;

    #[test]
    fn overlapped_read_times_out_and_session_detach_releases_the_pipe() {
        let unique = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let name = format!(
            r"\\.\pipe\zword-gui-transport-test-{}-{unique}",
            std::process::id()
        );
        let path = std::ffi::OsStr::new(&name)
            .encode_wide()
            .chain([0])
            .collect::<Vec<_>>();
        let server = unsafe {
            CreateNamedPipeW(
                path.as_ptr(),
                PIPE_ACCESS_DUPLEX,
                PIPE_TYPE_BYTE | PIPE_REJECT_REMOTE_CLIENTS,
                1,
                4096,
                4096,
                0,
                null(),
            )
        };
        assert_ne!(
            server,
            INVALID_HANDLE_VALUE,
            "{}",
            io::Error::last_os_error()
        );
        let mut server = File::from(unsafe { OwnedHandle::from_raw_handle(server) });
        let client = unsafe {
            CreateFileW(
                path.as_ptr(),
                GENERIC_READ | GENERIC_WRITE,
                0,
                null(),
                OPEN_EXISTING,
                FILE_FLAG_OVERLAPPED,
                null_mut(),
            )
        };
        assert_ne!(
            client,
            INVALID_HANDLE_VALUE,
            "{}",
            io::Error::last_os_error()
        );
        let pipe = Arc::new(Pipe {
            handle: unsafe { OwnedHandle::from_raw_handle(client) },
            closed: Mutex::new(false),
        });
        let mut client = PipeStream {
            pipe: pipe.clone(),
            timeout: Some(Duration::from_millis(50)),
        };
        let mut buffer = [0; 3];
        assert_eq!(
            client.read(&mut buffer).unwrap_err().kind(),
            io::ErrorKind::TimedOut
        );
        server.write_all(b"OK\n").unwrap();
        client.read_exact(&mut buffer).unwrap();
        assert_eq!(&buffer, b"OK\n");

        let (result, finished) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            client.timeout = None;
            result.send(client.read(&mut buffer).unwrap_err()).unwrap();
        });
        pipe.disconnect();
        let error = finished.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(
            error.kind() == io::ErrorKind::NotConnected
                || error.raw_os_error() == Some(ERROR_OPERATION_ABORTED as i32)
        );
        worker.join().unwrap();
        drop(pipe);
        assert_eq!(server.read(&mut [0; 1]).unwrap(), 0);
    }
}
