use anyhow::{Context, Result, bail, ensure};
use std::sync::{Mutex, OnceLock};

pub mod principal;

/// The operator's extra trusted SIDs, fixed at the first use in a process:
/// the SIDs a binary installed at start-up, else those of the environment.
static OPERATOR_SIDS: OnceLock<std::result::Result<Vec<Vec<u8>>, String>> = OnceLock::new();

fn environment_sids() -> std::result::Result<Vec<Vec<u8>>, String> {
    match std::env::var(principal::TRUST_ENV) {
        Ok(text) => principal::parse_trusted_sids(&text)
            .map_err(|error| format!("{}: {error:#}", principal::TRUST_ENV)),
        Err(std::env::VarError::NotPresent) => Ok(Vec::new()),
        Err(std::env::VarError::NotUnicode(_)) => {
            Err(format!("{} is not Unicode text", principal::TRUST_ENV))
        }
    }
}

/// Fix the operator override for this process: the SIDs of the environment
/// variable and those given (the values of the start-up flag). Call it once
/// at start-up, before anything opens the store, and only with values the
/// operator gave on the command line. Returns the SIDs in effect.
///
/// This is the only way in besides the environment, and it works once: a
/// second call, or a call after the first trust check, fails. Nothing an
/// MCP client sends reaches it.
pub fn install_operator_trusted_sids(given: &[String]) -> Result<Vec<Vec<u8>>> {
    let mut sids = environment_sids().map_err(anyhow::Error::msg)?;
    for text in given {
        for sid in principal::parse_trusted_sids(text).context(principal::TRUST_FLAG)? {
            if !sids.contains(&sid) {
                sids.push(sid);
            }
        }
    }
    ensure!(sids.len() <= 32, "more than 32 trusted Windows SIDs");
    ensure!(
        OPERATOR_SIDS.set(Ok(sids.clone())).is_ok(),
        "the trusted Windows SIDs are already fixed for this process"
    );
    Ok(sids)
}

/// The operator override in effect. A value of the environment variable
/// that does not parse fails every check: it is never read as "none".
pub fn operator_trusted_sids() -> Result<&'static [Vec<u8>]> {
    match OPERATOR_SIDS.get_or_init(environment_sids) {
        Ok(sids) => Ok(sids),
        Err(message) => bail!("{message}"),
    }
}

/// Whether the Windows check refuses a folder because of its parents: the
/// start-up flag, else the environment. Fixed at the first use.
static STRICT: OnceLock<bool> = OnceLock::new();

thread_local! {
    static STRICT_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

fn environment_strict() -> bool {
    std::env::var_os(principal::STRICT_ENV)
        .is_some_and(|value| principal::strict_value(&value.to_string_lossy()))
}

/// Fix strict path trust for this process: on when the start-up flag was
/// given or the environment variable asks for it. Call it once at
/// start-up, before anything opens the store. Like the trusted SIDs, it
/// works once and nothing an MCP client sends reaches it. Returns the mode
/// in effect.
pub fn install_strict_path_trust(flag: bool) -> Result<bool> {
    let strict = flag || environment_strict();
    ensure!(
        STRICT.set(strict).is_ok(),
        "strict path trust is already fixed for this process"
    );
    Ok(strict)
}

/// Whether a parent folder that other accounts can change is refused
/// (strict), or noted once while Zword's own folders stay private (the
/// default). Windows only; the checks of other platforms do not read it.
pub fn strict_path_trust() -> bool {
    STRICT_OVERRIDE
        .with(std::cell::Cell::get)
        .unwrap_or_else(|| *STRICT.get_or_init(environment_strict))
}

/// Run `body` with strict path trust forced on or off for the calling
/// thread. For tests, which must exercise both modes in one process.
#[doc(hidden)]
pub fn with_strict_path_trust<T>(strict: bool, body: impl FnOnce() -> T) -> T {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            STRICT_OVERRIDE.with(|cell| cell.set(self.0));
        }
    }
    let _restore = Restore(STRICT_OVERRIDE.with(|cell| cell.replace(Some(strict))));
    body()
}

static IGNORED_NOTES: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// Queue a note for standard error (see [`take_ignored_notes`]).
pub fn push_note(note: String) {
    if let Ok(mut notes) = IGNORED_NOTES.lock()
        && notes.len() < 64
    {
        notes.push(note);
    }
}

/// Notes queued since the last call: one per orphaned access list entry
/// that was ignored (per SID, naming the outermost folder that carries it),
/// and one per process for parent folders that other accounts can change.
/// The binaries print them on standard error.
pub fn take_ignored_notes() -> Vec<String> {
    IGNORED_NOTES
        .lock()
        .map(|mut notes| std::mem::take(&mut *notes))
        .unwrap_or_default()
}

#[cfg(windows)]
#[allow(unsafe_code)]
pub mod windows_profile {
    use super::principal::{Account, Join, Refusal, Verdict};
    use super::*;
    use std::collections::HashMap;
    use std::ffi::{OsStr, OsString, c_void};
    use std::fs::{self, File, OpenOptions};
    use std::io::ErrorKind;
    use std::os::windows::ffi::{OsStrExt, OsStringExt};
    use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
    use std::os::windows::io::AsRawHandle;
    use std::path::{Component, Path, PathBuf, Prefix};
    use windows_sys::Win32::Foundation::{
        CloseHandle, ERROR_NO_MORE_FILES, ERROR_NONE_MAPPED, GENERIC_ALL, GENERIC_EXECUTE,
        GENERIC_READ, GENERIC_WRITE, GetLastError, HANDLE, LocalFree,
    };
    use windows_sys::Win32::NetworkManagement::NetManagement::{
        DSREG_JOIN_INFO, NetApiBufferFree, NetFreeAadJoinInformation, NetGetAadJoinInformation,
        NetGetJoinInformation, NetSetupDomainName, NetSetupUnjoined, NetSetupWorkgroupName,
    };
    use windows_sys::Win32::Security::Authorization::{
        GetSecurityInfo, SE_FILE_OBJECT, SetSecurityInfo,
    };
    use windows_sys::Win32::Security::{
        ACCESS_ALLOWED_ACE, ACE_HEADER, ACL, ACL_REVISION, AddAccessAllowedAce,
        AddAccessAllowedAceEx, CONTAINER_INHERIT_ACE, CreateWellKnownSid,
        DACL_SECURITY_INFORMATION, GetAce, GetLengthSid, GetTokenInformation, INHERIT_ONLY_ACE,
        InitializeAcl, InitializeSecurityDescriptor, IsValidAcl, IsValidSid, LookupAccountNameW,
        LookupAccountSidW, OBJECT_INHERIT_ACE, OWNER_SECURITY_INFORMATION,
        PROTECTED_DACL_SECURITY_INFORMATION, PSECURITY_DESCRIPTOR, PSID, SE_DACL_PROTECTED,
        SECURITY_ATTRIBUTES, SECURITY_DESCRIPTOR, SetSecurityDescriptorControl,
        SetSecurityDescriptorDacl, SidTypeDomain, TOKEN_QUERY, TOKEN_USER, TokenUser,
        WinBuiltinAdministratorsSid, WinCreatorOwnerRightsSid, WinCreatorOwnerSid,
        WinLocalSystemSid,
    };
    use windows_sys::Win32::Storage::FileSystem::{
        CreateDirectoryW, DELETE, FILE_ADD_FILE, FILE_ADD_SUBDIRECTORY, FILE_ALL_ACCESS,
        FILE_APPEND_DATA, FILE_ATTRIBUTE_DIRECTORY, FILE_ATTRIBUTE_REPARSE_POINT,
        FILE_DELETE_CHILD, FILE_EXECUTE, FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT,
        FILE_ID_BOTH_DIR_INFO, FILE_ID_INFO, FILE_LIST_DIRECTORY, FILE_READ_ATTRIBUTES,
        FILE_READ_DATA, FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE,
        FILE_WRITE_ATTRIBUTES, FILE_WRITE_DATA, FILE_WRITE_EA, FileIdBothDirectoryInfo,
        FileIdBothDirectoryRestartInfo, FileIdInfo, GetDriveTypeW, GetFileInformationByHandleEx,
        GetFinalPathNameByHandleW, GetVolumeInformationByHandleW, READ_CONTROL, WRITE_DAC,
        WRITE_OWNER,
    };
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};
    use windows_sys::Win32::System::WindowsProgramming::{
        DRIVE_FIXED, FS_PERSISTENT_ACLS, GetComputerNameW,
    };

    struct Token(HANDLE);

    impl Drop for Token {
        fn drop(&mut self) {
            unsafe { CloseHandle(self.0) };
        }
    }

    struct Descriptor(PSECURITY_DESCRIPTOR);

    impl Drop for Descriptor {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { LocalFree(self.0) };
            }
        }
    }

    fn copy_sid(sid: PSID) -> Result<Vec<u8>> {
        ensure!(
            !sid.is_null() && unsafe { IsValidSid(sid) } != 0,
            "invalid security identifier"
        );
        let len = unsafe { GetLengthSid(sid) } as usize;
        ensure!(
            (8..=68).contains(&len),
            "invalid security identifier length"
        );
        Ok(unsafe { std::slice::from_raw_parts(sid.cast::<u8>(), len) }.to_vec())
    }

    fn current_user_sid() -> Result<Vec<u8>> {
        let mut handle = std::ptr::null_mut();
        let process = unsafe { GetCurrentProcess() };
        ensure!(
            unsafe { OpenProcessToken(process, TOKEN_QUERY, &mut handle) } != 0,
            "cannot open current process token"
        );
        let token = Token(handle);
        let mut len = 0_u32;
        unsafe { GetTokenInformation(token.0, TokenUser, std::ptr::null_mut(), 0, &mut len) };
        ensure!(
            (std::mem::size_of::<TOKEN_USER>()..=4096).contains(&(len as usize)),
            "invalid current process user token"
        );
        let capacity = len;
        let mut data = vec![0_usize; (len as usize).div_ceil(std::mem::size_of::<usize>())];
        ensure!(
            unsafe {
                GetTokenInformation(token.0, TokenUser, data.as_mut_ptr().cast(), len, &mut len)
            } != 0,
            "cannot read current process user token"
        );
        ensure!(
            len <= capacity,
            "current process user token grew unexpectedly"
        );
        let user = unsafe { std::ptr::read(data.as_ptr().cast::<TOKEN_USER>()) };
        copy_sid(user.User.Sid)
    }

    fn well_known_sid(kind: i32) -> Result<Vec<u8>> {
        let mut sid = vec![0_usize; 68_usize.div_ceil(std::mem::size_of::<usize>())];
        let mut len = 68_u32;
        ensure!(
            unsafe {
                CreateWellKnownSid(
                    kind,
                    std::ptr::null_mut(),
                    sid.as_mut_ptr().cast(),
                    &mut len,
                )
            } != 0,
            "cannot construct a trusted Windows security identifier"
        );
        ensure!(len <= 68, "trusted security identifier grew unexpectedly");
        Ok(unsafe { std::slice::from_raw_parts(sid.as_ptr().cast::<u8>(), len as usize) }.to_vec())
    }

    fn trusted_installer_sid() -> Option<Vec<u8>> {
        let name: Vec<u16> = OsStr::new("NT SERVICE\\TrustedInstaller")
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let mut sid_len = 0_u32;
        let mut domain_len = 0_u32;
        let mut use_kind = 0_i32;
        unsafe {
            LookupAccountNameW(
                std::ptr::null(),
                name.as_ptr(),
                std::ptr::null_mut(),
                &mut sid_len,
                std::ptr::null_mut(),
                &mut domain_len,
                &mut use_kind,
            )
        };
        if sid_len == 0 || sid_len > 68 || domain_len > 1024 {
            return None;
        }
        let sid_capacity = sid_len;
        let mut sid = vec![0_usize; (sid_len as usize).div_ceil(std::mem::size_of::<usize>())];
        let mut domain = vec![0_u16; domain_len.max(1) as usize];
        if unsafe {
            LookupAccountNameW(
                std::ptr::null(),
                name.as_ptr(),
                sid.as_mut_ptr().cast(),
                &mut sid_len,
                domain.as_mut_ptr(),
                &mut domain_len,
                &mut use_kind,
            )
        } == 0
        {
            return None;
        }
        if sid_len > sid_capacity {
            return None;
        }
        Some(
            unsafe { std::slice::from_raw_parts(sid.as_ptr().cast::<u8>(), sid_len as usize) }
                .to_vec(),
        )
    }

    fn trusted_sids() -> Result<std::borrow::Cow<'static, [Vec<u8>]>> {
        // None of these can change while the process runs: its token's user
        // is fixed, the well-known and service SIDs are constants of the
        // system, and the operator's SIDs are fixed at their first use. A
        // list is kept only when every lookup answered, so a lookup that
        // failed is asked again by the next check, as before.
        static COMPLETE: OnceLock<Vec<Vec<u8>>> = OnceLock::new();
        if let Some(sids) = COMPLETE.get() {
            return Ok(std::borrow::Cow::Borrowed(sids.as_slice()));
        }
        let mut sids = vec![
            current_user_sid()?,
            well_known_sid(WinLocalSystemSid)?,
            well_known_sid(WinBuiltinAdministratorsSid)?,
        ];
        let installer = trusted_installer_sid();
        let complete = installer.is_some();
        if let Some(sid) = installer {
            sids.push(sid);
        }
        // The operator override: exact SIDs given at start-up. They come
        // after the first three, which alone are written into new access
        // lists.
        for sid in operator_trusted_sids()? {
            if !sids.contains(sid) {
                sids.push(sid.clone());
            }
        }
        if complete {
            return Ok(std::borrow::Cow::Borrowed(
                COMPLETE.get_or_init(|| sids).as_slice(),
            ));
        }
        Ok(std::borrow::Cow::Owned(sids))
    }

    fn cached_owner_rights_sid() -> Result<&'static [u8]> {
        static OWNER_RIGHTS: OnceLock<Vec<u8>> = OnceLock::new();
        if let Some(sid) = OWNER_RIGHTS.get() {
            return Ok(sid.as_slice());
        }
        let sid = well_known_sid(WinCreatorOwnerRightsSid)?;
        let _ = OWNER_RIGHTS.set(sid);
        OWNER_RIGHTS
            .get()
            .map(Vec::as_slice)
            .context("owner rights SID cache failed")
    }

    fn cached_creator_owner_sid() -> Result<&'static [u8]> {
        static CREATOR_OWNER: OnceLock<Vec<u8>> = OnceLock::new();
        if let Some(sid) = CREATOR_OWNER.get() {
            return Ok(sid.as_slice());
        }
        let sid = well_known_sid(WinCreatorOwnerSid)?;
        let _ = CREATOR_OWNER.set(sid);
        CREATOR_OWNER
            .get()
            .map(Vec::as_slice)
            .context("creator owner SID cache failed")
    }

    fn aligned_sid(sid: &[u8]) -> Vec<usize> {
        let mut aligned = vec![0_usize; sid.len().div_ceil(std::mem::size_of::<usize>()).max(1)];
        unsafe {
            std::ptr::copy_nonoverlapping(
                sid.as_ptr(),
                aligned.as_mut_ptr().cast::<u8>(),
                sid.len(),
            )
        };
        aligned
    }

    fn wide_text(buffer: &[u16], len: u32) -> String {
        String::from_utf16_lossy(&buffer[..(len as usize).min(buffer.len())])
    }

    /// What the local security authority says about a SID.
    fn lookup_account(sid: &[u8]) -> Account {
        let mut aligned = aligned_sid(sid);
        let mut name = [0_u16; 512];
        let mut domain = [0_u16; 512];
        let mut name_len = name.len() as u32;
        let mut domain_len = domain.len() as u32;
        let mut use_kind = 0_i32;
        let found = unsafe {
            LookupAccountSidW(
                std::ptr::null(),
                aligned.as_mut_ptr().cast(),
                name.as_mut_ptr(),
                &mut name_len,
                domain.as_mut_ptr(),
                &mut domain_len,
                &mut use_kind,
            )
        };
        if found == 0 {
            return match unsafe { GetLastError() } {
                ERROR_NONE_MAPPED => Account::NoneMapped,
                code => Account::LookupFailed(code),
            };
        }
        let name = wide_text(&name, name_len);
        let domain = wide_text(&domain, domain_len);
        Account::Named(if domain.is_empty() {
            name
        } else {
            format!("{domain}\\{name}")
        })
    }

    /// Whether accounts of a directory can log on here. Any query that
    /// fails answers `Unknown`, which refuses.
    fn join_state() -> Join {
        let mut name: *mut u16 = std::ptr::null_mut();
        let mut status = 0_i32;
        let code = unsafe { NetGetJoinInformation(std::ptr::null(), &mut name, &mut status) };
        if !name.is_null() {
            unsafe { NetApiBufferFree(name.cast()) };
        }
        if code != 0 {
            return Join::Unknown;
        }
        if status == NetSetupDomainName {
            return Join::Domain;
        }
        if status != NetSetupUnjoined && status != NetSetupWorkgroupName {
            return Join::Unknown;
        }
        // Entra: joined devices sign directory users in, and a registered
        // device is counted too, to stay on the safe side. A device in
        // neither state gets success and no information.
        let mut info: *mut DSREG_JOIN_INFO = std::ptr::null_mut();
        let result = unsafe { NetGetAadJoinInformation(std::ptr::null(), &mut info) };
        if !info.is_null() {
            unsafe { NetFreeAadJoinInformation(info) };
            return Join::Entra;
        }
        if result < 0 {
            return Join::Unknown;
        }
        Join::Standalone
    }

    /// The domain part of this computer's own account domain: the prefix
    /// of every local account's SID.
    fn machine_domain() -> Option<[u32; 3]> {
        let mut name = [0_u16; 64];
        let mut name_len = name.len() as u32 - 1;
        if unsafe { GetComputerNameW(name.as_mut_ptr(), &mut name_len) } == 0 {
            return None;
        }
        let mut sid = vec![0_usize; 68_usize.div_ceil(std::mem::size_of::<usize>())];
        let mut sid_len = 68_u32;
        let mut domain = [0_u16; 512];
        let mut domain_len = domain.len() as u32;
        let mut use_kind = 0_i32;
        if unsafe {
            LookupAccountNameW(
                std::ptr::null(),
                name.as_ptr(),
                sid.as_mut_ptr().cast(),
                &mut sid_len,
                domain.as_mut_ptr(),
                &mut domain_len,
                &mut use_kind,
            )
        } == 0
            || use_kind != SidTypeDomain
        {
            return None;
        }
        principal::domain_sid(&copy_sid(sid.as_mut_ptr().cast()).ok()?)
    }

    struct Machine {
        join: Join,
        machine_domain: Option<[u32; 3]>,
        user_domain: Option<[u32; 3]>,
    }

    /// Read once per process: a domain join needs a restart.
    fn machine() -> &'static Machine {
        static MACHINE: OnceLock<Machine> = OnceLock::new();
        MACHINE.get_or_init(|| Machine {
            join: join_state(),
            machine_domain: machine_domain(),
            user_domain: current_user_sid()
                .ok()
                .and_then(|sid| principal::account_sid(&sid))
                .map(|(domain, _)| domain),
        })
    }

    /// The account and the verdict for a SID that is not trusted. See
    /// `principal::classify` for the rule and why it is sound.
    fn judge(sid: &[u8]) -> (Account, Verdict) {
        static JUDGED: Mutex<Option<HashMap<Vec<u8>, (Account, Verdict)>>> = Mutex::new(None);
        if let Ok(judged) = JUDGED.lock()
            && let Some(known) = judged.as_ref().and_then(|map| map.get(sid))
        {
            return known.clone();
        }
        let account = lookup_account(sid);
        let machine = machine();
        let verdict = principal::classify(
            sid,
            &account,
            machine.join,
            machine.machine_domain,
            machine.user_domain,
        );
        if let Ok(mut judged) = JUDGED.lock() {
            let map = judged.get_or_insert_with(HashMap::new);
            if map.len() < 256 {
                map.insert(sid.to_vec(), (account.clone(), verdict));
            }
        }
        (account, verdict)
    }

    fn sid_text(sid: &[u8]) -> String {
        principal::format_sid(sid).unwrap_or_else(|| "an unreadable SID".to_owned())
    }

    /// The path of an open file or folder, as the user would type it.
    fn handle_path(file: &File) -> String {
        let mut buffer = vec![0_u16; 1024];
        let mut len = unsafe {
            GetFinalPathNameByHandleW(file.as_raw_handle().cast(), buffer.as_mut_ptr(), 1024, 0)
        };
        if len as usize > buffer.len() && len < 40_000 {
            buffer = vec![0_u16; len as usize + 1];
            len = unsafe {
                GetFinalPathNameByHandleW(
                    file.as_raw_handle().cast(),
                    buffer.as_mut_ptr(),
                    buffer.len() as u32,
                    0,
                )
            };
        }
        if len == 0 || len as usize > buffer.len() {
            return "(a path Windows could not name)".to_owned();
        }
        let text = wide_text(&buffer, len);
        match text.strip_prefix(r"\\?\UNC\") {
            Some(share) => format!(r"\\{share}"),
            None => text.strip_prefix(r"\\?\").unwrap_or(&text).to_owned(),
        }
    }

    fn note_ignored(file: &File, sid: &[u8]) {
        static NOTED: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());
        let Ok(mut noted) = NOTED.lock() else {
            return;
        };
        if noted.len() >= 64 || noted.iter().any(|known| known == sid) {
            return;
        }
        noted.push(sid.to_vec());
        if let Ok(mut notes) = IGNORED_NOTES.lock() {
            notes.push(principal::ignored_note(&handle_path(file), &sid_text(sid)));
        }
    }

    /// A refusal for an owner or an access list entry, as opposed to a
    /// security descriptor that could not be read or understood.
    #[derive(Debug)]
    struct Refused {
        message: String,
        who: String,
    }

    impl std::fmt::Display for Refused {
        fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            out.write_str(&self.message)
        }
    }

    impl std::error::Error for Refused {}

    fn refusal(
        file: &File,
        sid: &[u8],
        judged: (Account, Verdict),
        mask: Option<u32>,
        inherit_only: bool,
        rule: Rule,
    ) -> anyhow::Error {
        let refusal = Refusal {
            path: handle_path(file),
            sid: sid_text(sid),
            account: judged.0,
            mask,
            inherit_only,
            confidential: matches!(rule, Rule::ConfidentialDirectory | Rule::PrivateFile),
            verdict: judged.1,
            user_sid: current_user_sid()
                .map(|sid| sid_text(&sid))
                .unwrap_or_else(|_| "<your SID>".to_owned()),
        };
        anyhow::Error::new(Refused {
            message: refusal.message(),
            who: refusal.who(),
        })
    }

    /// The check of a folder that is not Zword's own: a parent of the
    /// store or of an output, or an output folder the user named.
    ///
    /// Strict: an owner or an entry that lets an untrusted principal
    /// replace items there is refused. Default: it is noted once per
    /// process and admitted. Such a principal can rename or replace the
    /// folder as a whole, not write inside a folder or file that Zword
    /// made private, and those are still checked without this allowance
    /// (`Rule::ConfidentialDirectory`, `Rule::PrivateFile`,
    /// `Rule::Executable`). A descriptor that cannot be read or understood
    /// is refused in both modes.
    fn container_acl(file: &File, rule: Rule, trusted: &[Vec<u8>], strict: bool) -> Result<()> {
        let Err(error) = trusted_acl(file, rule, trusted) else {
            return Ok(());
        };
        let container = matches!(
            rule,
            Rule::AncestorDirectory | Rule::OutputDirectory | Rule::FutureChildMutation
        );
        match error.downcast_ref::<Refused>() {
            Some(refused) if container && !strict => {
                static NOTED: std::sync::atomic::AtomicBool =
                    std::sync::atomic::AtomicBool::new(false);
                if !NOTED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    push_note(principal::parents_note(&handle_path(file), &refused.who));
                }
                Ok(())
            }
            _ => Err(error),
        }
    }

    fn trusted_sid(sid: PSID, trusted: &[Vec<u8>]) -> bool {
        copy_sid(sid).is_ok_and(|candidate| trusted.contains(&candidate))
    }

    #[derive(Clone, Copy)]
    enum Rule {
        AncestorDirectory,
        OutputDirectory,
        FutureChildMutation,
        ConfidentialDirectory,
        Executable,
        PrivateFile,
    }

    fn trusted_acl(file: &File, rule: Rule, trusted: &[Vec<u8>]) -> Result<()> {
        let mut owner: PSID = std::ptr::null_mut();
        let mut acl: *mut ACL = std::ptr::null_mut();
        let mut descriptor: PSECURITY_DESCRIPTOR = std::ptr::null_mut();
        let status = unsafe {
            GetSecurityInfo(
                file.as_raw_handle().cast(),
                SE_FILE_OBJECT,
                OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
                &mut owner,
                std::ptr::null_mut(),
                &mut acl,
                std::ptr::null_mut(),
                &mut descriptor,
            )
        };
        let _descriptor = Descriptor(descriptor);
        ensure!(
            status == 0,
            "cannot inspect Windows path permissions ({status})"
        );
        if !trusted_sid(owner, trusted) {
            // An owner can rewrite the access list at will. An untrusted
            // owner is refused even when orphaned: only entries of the
            // access list are ever ignored.
            let owner = copy_sid(owner).context("Windows path has an unreadable owner")?;
            return Err(refusal(file, &owner, judge(&owner), None, false, rule));
        }
        let owner_rights = cached_owner_rights_sid()?;
        let creator_owner = if matches!(
            rule,
            Rule::ConfidentialDirectory | Rule::FutureChildMutation
        ) {
            Some(cached_creator_owner_sid()?)
        } else {
            None
        };
        ensure!(
            !acl.is_null(),
            "Windows path has an unprotected access list"
        );
        ensure!(
            unsafe { IsValidAcl(acl) } != 0,
            "path has an invalid access list"
        );
        let acl_header = unsafe { std::ptr::read_unaligned(acl) };
        let acl_size = acl_header.AclSize as usize;
        ensure!(
            acl_size >= std::mem::size_of::<ACL>(),
            "Windows path has an invalid access list"
        );
        let replacement = DELETE
            | WRITE_DAC
            | WRITE_OWNER
            | FILE_WRITE_ATTRIBUTES
            | FILE_WRITE_EA
            | GENERIC_WRITE
            | GENERIC_ALL;
        let dangerous = match rule {
            Rule::AncestorDirectory => replacement | FILE_DELETE_CHILD | FILE_ADD_FILE,
            Rule::OutputDirectory | Rule::FutureChildMutation => {
                replacement | FILE_DELETE_CHILD | FILE_ADD_FILE | FILE_ADD_SUBDIRECTORY
            }
            Rule::ConfidentialDirectory => {
                replacement
                    | FILE_DELETE_CHILD
                    | FILE_ADD_FILE
                    | FILE_ADD_SUBDIRECTORY
                    | FILE_READ_DATA
                    | FILE_EXECUTE
                    | GENERIC_READ
                    | GENERIC_EXECUTE
            }
            Rule::Executable => {
                replacement
                    | FILE_WRITE_DATA
                    | FILE_APPEND_DATA
                    | FILE_WRITE_EA
                    | FILE_WRITE_ATTRIBUTES
            }
            Rule::PrivateFile => {
                replacement
                    | FILE_WRITE_DATA
                    | FILE_APPEND_DATA
                    | FILE_WRITE_EA
                    | FILE_WRITE_ATTRIBUTES
                    | FILE_READ_DATA
                    | FILE_EXECUTE
                    | GENERIC_READ
                    | GENERIC_EXECUTE
            }
        };
        let base = acl as usize;
        let end = base
            .checked_add(acl_size)
            .context("invalid access list size")?;
        for index in 0..acl_header.AceCount as u32 {
            let mut raw: *mut c_void = std::ptr::null_mut();
            ensure!(
                unsafe { GetAce(acl, index, &mut raw) } != 0,
                "cannot inspect Windows path access rule"
            );
            let address = raw as usize;
            ensure!(
                address >= base
                    && address
                        .checked_add(std::mem::size_of::<ACE_HEADER>())
                        .is_some_and(|v| v <= end),
                "Windows path has an invalid access rule"
            );
            let header = unsafe { std::ptr::read_unaligned(raw.cast::<ACE_HEADER>()) };
            let size = header.AceSize as usize;
            ensure!(
                size >= std::mem::size_of::<ACE_HEADER>()
                    && address.checked_add(size).is_some_and(|v| v <= end),
                "Windows path has an invalid access rule size"
            );
            if header.AceFlags as u32 & INHERIT_ONLY_ACE != 0
                && !matches!(
                    rule,
                    Rule::ConfidentialDirectory | Rule::FutureChildMutation
                )
            {
                continue;
            }
            match header.AceType {
                0 => {
                    ensure!(size >= 16, "Windows path has a truncated access rule");
                    let ace = unsafe { std::ptr::read_unaligned(raw.cast::<ACCESS_ALLOWED_ACE>()) };
                    if ace.Mask & dangerous == 0 {
                        continue;
                    }
                    let sid_bytes = unsafe { raw.cast::<u8>().add(8) };
                    let count_byte = unsafe { sid_bytes.add(1) };
                    let count = unsafe { *count_byte } as usize;
                    ensure!(
                        count <= 15 && 8 + 4 * count <= size - 8,
                        "Windows path has an invalid access rule principal"
                    );
                    let candidate = copy_sid(sid_bytes.cast())?;
                    let inherit_only = header.AceFlags as u32 & INHERIT_ONLY_ACE != 0;
                    if trusted.contains(&candidate)
                        || candidate.as_slice() == owner_rights
                        || (inherit_only && creator_owner == Some(candidate.as_slice()))
                    {
                        continue;
                    }
                    let judged = judge(&candidate);
                    if judged.1 == Verdict::Ignorable {
                        // An orphaned account SID no logon here can hold
                        // (principal::classify): the entry grants nothing
                        // to anyone. Said once on standard error.
                        note_ignored(file, &candidate);
                        continue;
                    }
                    return Err(refusal(
                        file,
                        &candidate,
                        judged,
                        Some(ace.Mask),
                        inherit_only,
                        rule,
                    ));
                }
                1 | 2 | 3 => {}
                _ => bail!("Windows path has an unsupported access rule"),
            }
        }
        Ok(())
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    struct Identity(u64, [u8; 16]);

    fn identity(file: &File) -> Result<Identity> {
        let mut info = FILE_ID_INFO::default();
        ensure!(
            unsafe {
                GetFileInformationByHandleEx(
                    file.as_raw_handle().cast(),
                    FileIdInfo,
                    (&mut info as *mut FILE_ID_INFO).cast(),
                    std::mem::size_of::<FILE_ID_INFO>() as u32,
                )
            } != 0,
            "cannot bind Windows path file identity"
        );
        Ok(Identity(info.VolumeSerialNumber, info.FileId.Identifier))
    }

    fn open(path: &Path, directory: bool, share: u32) -> Result<File> {
        let flags = FILE_FLAG_OPEN_REPARSE_POINT
            | if directory {
                FILE_FLAG_BACKUP_SEMANTICS
            } else {
                0
            };
        let access =
            READ_CONTROL | FILE_READ_ATTRIBUTES | if directory { 0 } else { FILE_READ_DATA };
        let mut options = OpenOptions::new();
        options
            .access_mode(access)
            .share_mode(share)
            .custom_flags(flags);
        let file = options
            .open(path)
            .with_context(|| format!("opening Windows path {}", path.display()))?;
        let metadata = file.metadata()?;
        ensure!(
            metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT == 0,
            "Windows path uses a reparse point"
        );
        ensure!(
            if directory {
                metadata.is_dir()
            } else {
                metadata.is_file()
            },
            "Windows path has the wrong file kind"
        );
        Ok(file)
    }

    struct Held {
        path: PathBuf,
        directory: bool,
        rule: Rule,
        share: u32,
        identity: Identity,
        _file: File,
    }

    pub struct Pin {
        held: Vec<Held>,
        trusted: std::borrow::Cow<'static, [Vec<u8>]>,
        /// The mode this pin was admitted under, kept for `verify`.
        strict: bool,
    }

    pub fn accepts_drive_type(kind: u32) -> bool {
        kind == DRIVE_FIXED
    }

    pub fn accepts_volume_flags(flags: u32) -> bool {
        flags & FS_PERSISTENT_ACLS != 0
    }

    fn ensure_fixed_drive(path: &Path) -> Result<()> {
        ensure!(path.is_absolute(), "path is not absolute");
        ensure!(
            path.components().all(|component| matches!(
                component,
                Component::Prefix(_) | Component::RootDir | Component::Normal(_)
            )),
            "path contains a noncanonical component"
        );
        let drive = match path.components().next() {
            Some(Component::Prefix(prefix)) => match prefix.kind() {
                Prefix::Disk(letter) | Prefix::VerbatimDisk(letter) => letter,
                _ => bail!("path must be on a fixed local Windows drive"),
            },
            _ => bail!("path must be on a fixed local Windows drive"),
        };
        let root = [u16::from(drive), u16::from(b':'), u16::from(b'\\'), 0];
        ensure!(
            accepts_drive_type(unsafe { GetDriveTypeW(root.as_ptr()) }),
            "path must be on a fixed local Windows drive"
        );
        Ok(())
    }

    fn ensure_acl_volume(file: &File) -> Result<()> {
        let mut flags = 0_u32;
        ensure!(
            unsafe {
                GetVolumeInformationByHandleW(
                    file.as_raw_handle().cast(),
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    &mut flags,
                    std::ptr::null_mut(),
                    0,
                )
            } != 0
                && accepts_volume_flags(flags),
            "path must be on a Windows volume with persistent ACLs"
        );
        Ok(())
    }

    impl Pin {
        /// Pin a program the debugger will launch, with every parent.
        /// Always strict: whoever can add or replace files beside a
        /// program can change what runs when it is launched.
        pub fn new(path: &Path) -> Result<Self> {
            ensure_fixed_drive(path).context("debug profile program")?;
            let trusted = trusted_sids()?;
            let mut held = Vec::new();
            let mut directories: Vec<&Path> = path.ancestors().skip(1).collect();
            directories.reverse();
            for directory in directories {
                let file = open(directory, true, FILE_SHARE_READ)?;
                if held.is_empty() {
                    ensure_acl_volume(&file)?;
                }
                trusted_acl(&file, Rule::AncestorDirectory, &trusted)
                    .with_context(|| format!("Windows path {}", directory.display()))?;
                held.push(Held {
                    path: directory.to_path_buf(),
                    directory: true,
                    rule: Rule::AncestorDirectory,
                    share: FILE_SHARE_READ,
                    identity: identity(&file)?,
                    _file: file,
                });
            }
            let file = open(path, false, FILE_SHARE_READ)?;
            trusted_acl(&file, Rule::Executable, &trusted)
                .with_context(|| format!("Windows path {}", path.display()))?;
            held.push(Held {
                path: path.to_path_buf(),
                directory: false,
                rule: Rule::Executable,
                share: FILE_SHARE_READ,
                identity: identity(&file)?,
                _file: file,
            });
            let pin = Self {
                held,
                trusted,
                strict: true,
            };
            pin.verify()?;
            Ok(pin)
        }

        pub fn verify(&self) -> Result<()> {
            for item in &self.held {
                let current = open(&item.path, item.directory, item.share)?;
                container_acl(&current, item.rule, &self.trusted, self.strict)?;
                ensure!(
                    identity(&current)? == item.identity,
                    "Windows path changed since admission"
                );
            }
            Ok(())
        }
    }

    pub fn preflight_output_directory(path: &Path) -> Result<(PathBuf, Pin)> {
        let path = if path.is_absolute() {
            path.to_path_buf()
        } else {
            std::env::current_dir()?.join(path)
        };
        ensure_fixed_drive(&path).context("generated output directory")?;
        let trusted = trusted_sids()?;
        let strict = strict_path_trust();
        let mut held: Vec<Held> = Vec::new();
        let mut directories: Vec<&Path> = path.ancestors().collect();
        directories.reverse();
        for directory in directories {
            match fs::symlink_metadata(directory) {
                Ok(_) => {}
                Err(error) if error.kind() == ErrorKind::NotFound => {
                    let parent = held
                        .last_mut()
                        .context("generated output drive root is missing")?;
                    container_acl(&parent._file, Rule::OutputDirectory, &trusted, strict)
                        .with_context(|| {
                            format!(
                                "generated output parent {} permits untrusted child creation",
                                parent.path.display()
                            )
                        })?;
                    parent.rule = Rule::OutputDirectory;
                    break;
                }
                Err(error) => return Err(error).context("inspecting generated output path"),
            }
            let rule = if directory == path {
                Rule::OutputDirectory
            } else {
                Rule::AncestorDirectory
            };
            let share = FILE_SHARE_READ | FILE_SHARE_WRITE;
            let file = open(directory, true, share)?;
            if held.is_empty() {
                ensure_acl_volume(&file)?;
            }
            container_acl(&file, rule, &trusted, strict)
                .with_context(|| format!("generated output path {}", directory.display()))?;
            held.push(Held {
                path: directory.to_path_buf(),
                directory: true,
                rule,
                share,
                identity: identity(&file)?,
                _file: file,
            });
        }
        let pin = Pin {
            held,
            trusted,
            strict,
        };
        pin.verify()?;
        Ok((path, pin))
    }

    pub struct OutputDirectoryPin {
        path: PathBuf,
        pin: Pin,
    }

    impl OutputDirectoryPin {
        pub fn new(path: &Path) -> Result<Self> {
            let path = std::fs::canonicalize(path)?;
            ensure_fixed_drive(&path).context("generated output directory")?;
            let trusted = trusted_sids()?;
            let strict = strict_path_trust();
            let mut held = Vec::new();
            let mut directories: Vec<&Path> = path.ancestors().collect();
            directories.reverse();
            for directory in directories {
                let rule = if directory == path {
                    Rule::OutputDirectory
                } else {
                    Rule::AncestorDirectory
                };
                let share = FILE_SHARE_READ | FILE_SHARE_WRITE;
                let file = open(directory, true, share)?;
                if held.is_empty() {
                    ensure_acl_volume(&file)?;
                }
                container_acl(&file, rule, &trusted, strict)
                    .with_context(|| format!("generated output path {}", directory.display()))?;
                held.push(Held {
                    path: directory.to_path_buf(),
                    directory: true,
                    rule,
                    share,
                    identity: identity(&file)?,
                    _file: file,
                });
            }
            let pin = Pin {
                held,
                trusted,
                strict,
            };
            pin.verify()?;
            Ok(Self { path, pin })
        }

        pub fn path(&self) -> &Path {
            &self.path
        }

        pub fn verify(&self) -> Result<()> {
            self.pin.verify()
        }
    }

    /// One name of a directory, as its listing gives it.
    pub struct ListedName {
        pub name: OsString,
        attributes: u32,
        reparse_tag: u32,
        /// The file index the volume gives the object under this name.
        pub file_index: u64,
    }

    impl ListedName {
        /// Whether a path-based listing would call this a regular file: not
        /// a directory and not a link to another name.
        pub fn is_file(&self) -> bool {
            const NAME_SURROGATE: u32 = 0x2000_0000;
            self.attributes & FILE_ATTRIBUTE_DIRECTORY == 0
                && !(self.is_reparse_point() && self.reparse_tag & NAME_SURROGATE != 0)
        }

        pub fn is_reparse_point(&self) -> bool {
            self.attributes & FILE_ATTRIBUTE_REPARSE_POINT != 0
        }
    }

    /// The identity of a directory on its volume.
    #[derive(Clone, Copy, PartialEq, Eq)]
    pub struct DirectoryIdentity(Identity);

    /// List `path`, which must be a directory and not a reparse point, from
    /// one open handle: its identity and every name with the file index of
    /// the object the name stands for. The listing opens none of the names.
    pub fn list_directory(path: &Path) -> Result<(DirectoryIdentity, Vec<ListedName>)> {
        let mut options = OpenOptions::new();
        options
            .access_mode(FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT);
        let directory = options.open(path)?;
        let metadata = directory.metadata()?;
        ensure!(
            metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT == 0 && metadata.is_dir(),
            "Windows path is not a plain directory"
        );
        let directory_identity = DirectoryIdentity(identity(&directory)?);
        // Aligned for the entries, which hold 64-bit fields.
        let mut buffer = vec![0_u64; 8192];
        let bytes = std::mem::size_of_val(buffer.as_slice());
        let header = std::mem::offset_of!(FILE_ID_BOTH_DIR_INFO, FileName);
        let mut names = Vec::new();
        let mut class = FileIdBothDirectoryRestartInfo;
        loop {
            let filled = unsafe {
                GetFileInformationByHandleEx(
                    directory.as_raw_handle().cast(),
                    class,
                    buffer.as_mut_ptr().cast(),
                    bytes as u32,
                )
            };
            if filled == 0 {
                let error = std::io::Error::last_os_error();
                if error.raw_os_error() == Some(ERROR_NO_MORE_FILES as i32) {
                    break;
                }
                return Err(error).context("listing a Windows directory");
            }
            class = FileIdBothDirectoryInfo;
            let base = buffer.as_ptr().cast::<u8>();
            let mut offset = 0_usize;
            loop {
                ensure!(
                    offset % 8 == 0 && offset.checked_add(header).is_some_and(|end| end <= bytes),
                    "Windows directory listing has an invalid entry"
                );
                let at = unsafe { base.add(offset) };
                let entry = unsafe { std::ptr::read_unaligned(at.cast::<FILE_ID_BOTH_DIR_INFO>()) };
                let name_bytes = entry.FileNameLength as usize;
                // The name is UTF-16 at an even offset of a buffer that is
                // aligned for 64-bit fields, so it is addressed in 16-bit
                // units from the buffer's start.
                ensure!(
                    name_bytes % 2 == 0
                        && (offset + header) % 2 == 0
                        && (offset + header)
                            .checked_add(name_bytes)
                            .is_some_and(|end| end <= bytes),
                    "Windows directory listing has an invalid name"
                );
                let first = unsafe { buffer.as_ptr().cast::<u16>().add((offset + header) / 2) };
                let name = unsafe { std::slice::from_raw_parts(first, name_bytes / 2) };
                if name != [u16::from(b'.')] && name != [u16::from(b'.'); 2] {
                    names.push(ListedName {
                        name: OsString::from_wide(name),
                        attributes: entry.FileAttributes,
                        reparse_tag: entry.EaSize,
                        file_index: entry.FileId as u64,
                    });
                }
                if entry.NextEntryOffset == 0 {
                    break;
                }
                offset = offset
                    .checked_add(entry.NextEntryOffset as usize)
                    .context("Windows directory listing has an invalid entry offset")?;
            }
        }
        Ok((directory_identity, names))
    }

    pub fn verify_private_file(file: &File) -> Result<()> {
        trusted_acl(file, Rule::PrivateFile, &trusted_sids()?)
    }

    /// An access list of full control for the user, SYSTEM and
    /// Administrators, inherited by everything below when `inherit`.
    fn private_acl(trusted: &[Vec<u8>], inherit: bool) -> Result<Vec<usize>> {
        let mut storage = vec![0_usize; 128];
        let acl = storage.as_mut_ptr().cast::<ACL>();
        let bytes = (storage.len() * std::mem::size_of::<usize>()) as u32;
        ensure!(
            unsafe { InitializeAcl(acl, bytes, ACL_REVISION) } != 0,
            "cannot initialize a private access list"
        );
        let flags = if inherit {
            OBJECT_INHERIT_ACE | CONTAINER_INHERIT_ACE
        } else {
            0
        };
        for sid in trusted.iter().take(3) {
            let mut aligned = aligned_sid(sid);
            ensure!(
                unsafe {
                    AddAccessAllowedAceEx(
                        acl,
                        ACL_REVISION,
                        flags,
                        FILE_ALL_ACCESS,
                        aligned.as_mut_ptr().cast(),
                    )
                } != 0,
                "cannot add a trusted principal to a private access list"
            );
        }
        Ok(storage)
    }

    /// `\\?\`-form, NUL-terminated text of a path, absolute first.
    fn verbatim_wide(path: &Path) -> std::io::Result<Vec<u16>> {
        let absolute = std::path::absolute(path)?;
        let text = absolute.as_os_str();
        let mut wide: Vec<u16> = if absolute
            .as_os_str()
            .as_encoded_bytes()
            .starts_with(br"\\?\")
        {
            Vec::new()
        } else if let Some(share) = absolute.to_str().and_then(|text| text.strip_prefix(r"\\")) {
            let mut wide: Vec<u16> = OsStr::new(r"\\?\UNC\").encode_wide().collect();
            wide.extend(OsStr::new(share).encode_wide());
            wide.push(0);
            return Ok(wide);
        } else {
            OsStr::new(r"\\?\").encode_wide().collect()
        };
        wide.extend(text.encode_wide());
        wide.push(0);
        Ok(wide)
    }

    /// Create one folder that is private from its first moment: owned by
    /// the caller, with an access list of the user, SYSTEM and
    /// Administrators only that inherits nothing from the parent. Unlike
    /// creating a folder and protecting it afterwards, there is no moment
    /// at which an entry inherited from the parent applies to it. Fails
    /// with `AlreadyExists` when the name is taken, like `create_dir`.
    pub fn create_private_directory(path: &Path) -> std::io::Result<()> {
        const SECURITY_DESCRIPTOR_REVISION: u32 = 1;
        let trusted = trusted_sids().map_err(std::io::Error::other)?;
        let mut acl = private_acl(&trusted, true).map_err(std::io::Error::other)?;
        let mut descriptor: SECURITY_DESCRIPTOR = unsafe { std::mem::zeroed() };
        let descriptor_pointer: PSECURITY_DESCRIPTOR = (&raw mut descriptor).cast();
        let initialized = unsafe {
            InitializeSecurityDescriptor(descriptor_pointer, SECURITY_DESCRIPTOR_REVISION)
        } != 0;
        let built = initialized
            && unsafe {
                SetSecurityDescriptorDacl(descriptor_pointer, 1, acl.as_mut_ptr().cast(), 0)
            } != 0
            && unsafe {
                SetSecurityDescriptorControl(
                    descriptor_pointer,
                    SE_DACL_PROTECTED,
                    SE_DACL_PROTECTED,
                )
            } != 0;
        if !built {
            return Err(std::io::Error::other(
                "cannot build a private security descriptor",
            ));
        }
        let attributes = SECURITY_ATTRIBUTES {
            nLength: std::mem::size_of::<SECURITY_ATTRIBUTES>() as u32,
            lpSecurityDescriptor: descriptor_pointer,
            bInheritHandle: 0,
        };
        let wide = verbatim_wide(path)?;
        if unsafe { CreateDirectoryW(wide.as_ptr(), &attributes) } == 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(())
    }

    /// The outermost parent of `path` whose owner or access list lets an
    /// untrusted principal rename or replace what is below it; `None` when
    /// every parent passes. The folder itself is not looked at.
    pub fn exposed_parent(path: &Path) -> Result<Option<PathBuf>> {
        ensure_fixed_drive(path).context("store folder")?;
        let trusted = trusted_sids()?;
        let mut parents: Vec<&Path> = path.ancestors().skip(1).collect();
        parents.reverse();
        for parent in parents {
            let share = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
            let file = open(parent, true, share)?;
            match trusted_acl(&file, Rule::AncestorDirectory, &trusted) {
                Ok(()) => {}
                Err(error) if error.is::<Refused>() => return Ok(Some(parent.to_path_buf())),
                Err(error) => return Err(error),
            }
        }
        Ok(None)
    }

    /// An open store folder with the identity it had when it was opened;
    /// from [`HeldFolder::open`], held so that it cannot be renamed or
    /// deleted.
    pub struct HeldFolder {
        file: File,
        identity: Identity,
    }

    impl HeldFolder {
        /// Open a folder (never through a reparse point) without sharing
        /// deletion: while the handle lives, Windows refuses to rename or
        /// delete the folder, and to rename a parent of it.
        pub fn open(path: &Path) -> Result<Self> {
            Self::open_with(path, true)
        }

        /// Open a folder (never through a reparse point) to read its
        /// identity, owner and access list, forbidding nothing.
        pub fn inspect(path: &Path) -> Result<Self> {
            Self::open_with(path, false)
        }

        fn open_with(path: &Path, hold: bool) -> Result<Self> {
            // Windows applies sharing modes only between handles that hold
            // read, write or delete access: a handle opened for attributes
            // alone forbids nothing. So a holding handle may list the
            // folder.
            let (access, share) = if hold {
                (FILE_READ_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE)
            } else {
                (0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
            };
            let mut options = OpenOptions::new();
            options
                .access_mode(READ_CONTROL | FILE_READ_ATTRIBUTES | access)
                .share_mode(share)
                .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS);
            let file = options.open(path).with_context(|| {
                format!(
                    "holding {} open (another program may be renaming or deleting it)",
                    path.display()
                )
            })?;
            let metadata = file.metadata()?;
            ensure!(
                metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT == 0,
                "Windows path uses a reparse point"
            );
            ensure!(metadata.is_dir(), "Windows path has the wrong file kind");
            let identity = identity(&file)?;
            Ok(Self { file, identity })
        }

        /// Volume serial number and 128-bit file ID.
        pub fn identity(&self) -> [u8; 24] {
            let mut bytes = [0; 24];
            bytes[..8].copy_from_slice(&self.identity.0.to_le_bytes());
            bytes[8..].copy_from_slice(&self.identity.1);
            bytes
        }

        /// Whether the owner and the access list are those of a folder
        /// only the user, SYSTEM and Administrators can read or change.
        pub fn verify_private(&self) -> Result<()> {
            trusted_acl(&self.file, Rule::ConfidentialDirectory, &trusted_sids()?)
        }

        /// The owner's SID, as text.
        pub fn owner(&self) -> Result<String> {
            let mut owner: PSID = std::ptr::null_mut();
            let mut descriptor: PSECURITY_DESCRIPTOR = std::ptr::null_mut();
            let status = unsafe {
                GetSecurityInfo(
                    self.file.as_raw_handle().cast(),
                    SE_FILE_OBJECT,
                    OWNER_SECURITY_INFORMATION,
                    &mut owner,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    &mut descriptor,
                )
            };
            let _descriptor = Descriptor(descriptor);
            ensure!(status == 0, "cannot read the folder's owner ({status})");
            Ok(sid_text(&copy_sid(owner)?))
        }
    }

    /// The identity of the folder now at `path`, opened without blocking
    /// anything.
    pub fn folder_identity(path: &Path) -> Result<[u8; 24]> {
        let share = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
        let file = open(path, true, share)?;
        let identity = identity(&file)?;
        let mut bytes = [0; 24];
        bytes[..8].copy_from_slice(&identity.0.to_le_bytes());
        bytes[8..].copy_from_slice(&identity.1);
        Ok(bytes)
    }

    pub fn verify_confidential_directory(path: &Path) -> Result<()> {
        preflight_confidential_directory(path)?;
        let pin = OutputDirectoryPin::new(path)?;
        let file = open(pin.path(), true, FILE_SHARE_READ | FILE_SHARE_WRITE)?;
        trusted_acl(&file, Rule::ConfidentialDirectory, &trusted_sids()?)
            .with_context(|| format!("confidential directory {}", pin.path().display()))?;
        pin.verify()
    }

    pub fn preflight_confidential_directory(path: &Path) -> Result<()> {
        let (path, pin) = preflight_output_directory(path)?;
        let nearest = pin
            .held
            .last()
            .context("confidential directory drive root is missing")?;
        if nearest.path != path {
            container_acl(
                &nearest._file,
                Rule::FutureChildMutation,
                &pin.trusted,
                pin.strict,
            )
            .with_context(|| format!("confidential directory parent {}", nearest.path.display()))?;
        }
        Ok(())
    }

    pub fn admit_or_protect_empty_confidential_directory(path: &Path) -> Result<()> {
        preflight_confidential_directory(path)?;
        let pin = OutputDirectoryPin::new(path)?;
        let trusted = trusted_sids()?;
        let current = open(pin.path(), true, FILE_SHARE_READ | FILE_SHARE_WRITE)?;
        let Err(untrusted) = trusted_acl(&current, Rule::ConfidentialDirectory, &trusted) else {
            return pin.verify();
        };
        if fs::read_dir(pin.path())?.next().is_some() {
            // Zword makes only an empty folder private. What this one
            // holds was written while others could reach it.
            return Err(untrusted.context(
                "nonempty confidential directory has a public ACL: the folder already holds items and its own owner or access list lets another principal in",
            ));
        }
        let mut options = OpenOptions::new();
        options
            .access_mode(READ_CONTROL | WRITE_DAC | FILE_READ_ATTRIBUTES)
            .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT);
        let mutator = options.open(pin.path())?;
        ensure!(
            identity(&mutator)? == identity(&current)?,
            "confidential directory changed during ACL repair"
        );
        ensure!(
            mutator.metadata()?.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT == 0,
            "confidential directory uses a reparse point"
        );
        ensure!(
            fs::read_dir(pin.path())?.next().is_none(),
            "confidential directory gained entries before ACL repair"
        );
        let mut storage = vec![0_usize; 128];
        let acl = storage.as_mut_ptr().cast::<ACL>();
        let bytes = (storage.len() * std::mem::size_of::<usize>()) as u32;
        ensure!(
            unsafe { InitializeAcl(acl, bytes, ACL_REVISION) } != 0,
            "cannot initialize private directory access list"
        );
        for sid in trusted.iter().take(3) {
            let mut aligned = vec![0_usize; sid.len().div_ceil(std::mem::size_of::<usize>())];
            unsafe {
                std::ptr::copy_nonoverlapping(
                    sid.as_ptr(),
                    aligned.as_mut_ptr().cast::<u8>(),
                    sid.len(),
                )
            };
            ensure!(
                unsafe {
                    AddAccessAllowedAceEx(
                        acl,
                        ACL_REVISION,
                        OBJECT_INHERIT_ACE | CONTAINER_INHERIT_ACE,
                        FILE_ALL_ACCESS,
                        aligned.as_mut_ptr().cast(),
                    )
                } != 0,
                "cannot add trusted directory principal"
            );
        }
        let status = unsafe {
            SetSecurityInfo(
                mutator.as_raw_handle().cast(),
                SE_FILE_OBJECT,
                DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                acl,
                std::ptr::null(),
            )
        };
        ensure!(
            status == 0,
            "cannot protect directory access list ({status})"
        );
        trusted_acl(&mutator, Rule::ConfidentialDirectory, &trusted)?;
        ensure!(
            fs::read_dir(pin.path())?.next().is_none(),
            "confidential directory gained entries during ACL repair"
        );
        pin.verify()
    }

    pub fn protect_empty_file(file: &File) -> Result<()> {
        ensure!(
            file.metadata()?.len() == 0,
            "cannot protect a generated file after payload bytes were written"
        );
        let trusted = trusted_sids()?;
        let mut storage = vec![0_usize; 128];
        let acl = storage.as_mut_ptr().cast::<ACL>();
        let bytes = (storage.len() * std::mem::size_of::<usize>()) as u32;
        ensure!(
            unsafe { InitializeAcl(acl, bytes, ACL_REVISION) } != 0,
            "cannot initialize private generated-file access list"
        );
        for sid in trusted.iter().take(3) {
            let mut aligned = vec![0_usize; sid.len().div_ceil(std::mem::size_of::<usize>())];
            unsafe {
                std::ptr::copy_nonoverlapping(
                    sid.as_ptr(),
                    aligned.as_mut_ptr().cast::<u8>(),
                    sid.len(),
                )
            };
            ensure!(
                unsafe {
                    AddAccessAllowedAce(
                        acl,
                        ACL_REVISION,
                        FILE_ALL_ACCESS,
                        aligned.as_mut_ptr().cast(),
                    )
                } != 0,
                "cannot add trusted generated-file principal"
            );
        }
        let status = unsafe {
            SetSecurityInfo(
                file.as_raw_handle().cast(),
                SE_FILE_OBJECT,
                DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                acl,
                std::ptr::null(),
            )
        };
        ensure!(
            status == 0,
            "cannot protect generated-file access list ({status})"
        );
        verify_private_file(file)
    }

    pub fn create_private_generated_file(path: &Path) -> Result<File> {
        let mut options = OpenOptions::new();
        options
            .write(true)
            .create_new(true)
            .access_mode(FILE_WRITE_DATA | FILE_READ_ATTRIBUTES | READ_CONTROL | WRITE_DAC)
            .share_mode(0)
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
        let created = options.open(path)?;
        let original = identity(&created)?;
        // Every file gets its own protected list, in a store folder too: an
        // inherited list would follow a later change of the folder's own
        // list, and the release verifier requires the explicit one.
        if let Err(error) = protect_empty_file(&created) {
            drop(created);
            let _ = std::fs::remove_file(path);
            return Err(error);
        }
        drop(created);
        let mut reopened = OpenOptions::new();
        reopened
            .write(true)
            .access_mode(
                FILE_WRITE_DATA | FILE_WRITE_ATTRIBUTES | FILE_READ_ATTRIBUTES | READ_CONTROL,
            )
            .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
        let file = reopened.open(path)?;
        ensure!(
            identity(&file)? == original,
            "generated temporary file changed before writing"
        );
        verify_private_file(&file)?;
        Ok(file)
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::io::Write;
        use windows_sys::Win32::Security::{WinCreatorOwnerRightsSid, WinWorldSid};

        /// A new folder with an access list of the user, SYSTEM and
        /// Administrators only, below ancestors that pass the check. The
        /// machine's `%LOCALAPPDATA%` is used when it passes; a folder at
        /// the drive root otherwise, so that these tests do not depend on
        /// what other software granted on the profile.
        struct OwnerOnly(PathBuf);

        impl OwnerOnly {
            fn new(name: &str) -> Result<Self> {
                let stamp = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)?
                    .as_nanos();
                let leaf = format!("zword-trust-test-{name}-{}-{stamp}", std::process::id());
                let user = sid_text(&current_user_sid()?);
                let mut bases = Vec::new();
                if let Some(local) = std::env::var_os("LOCALAPPDATA") {
                    bases.push(PathBuf::from(local));
                }
                let drive = std::env::var("SystemDrive").unwrap_or_else(|_| "C:".to_owned());
                bases.push(PathBuf::from(format!("{drive}\\")));
                let mut last = None;
                for base in bases {
                    let root = base.join(&leaf);
                    if fs::create_dir(&root).is_err() {
                        continue;
                    }
                    let made = Self(root);
                    made.icacls(&[
                        "/inheritance:r",
                        "/grant:r",
                        &format!("*{user}:(OI)(CI)F"),
                        "*S-1-5-18:(OI)(CI)F",
                        "*S-1-5-32-544:(OI)(CI)F",
                    ])?;
                    match OutputDirectoryPin::new(&made.0) {
                        Ok(_) => return Ok(made),
                        Err(error) => last = Some(error),
                    }
                }
                Err(last.unwrap_or_else(|| anyhow::anyhow!("no test folder could be created")))
            }

            fn icacls(&self, arguments: &[&str]) -> Result<()> {
                Self::icacls_on(&self.0, arguments)
            }

            fn icacls_on(path: &Path, arguments: &[&str]) -> Result<()> {
                let output = std::process::Command::new("icacls")
                    .arg(path)
                    .args(arguments)
                    .output()?;
                ensure!(
                    output.status.success(),
                    "icacls {arguments:?} failed: {}{}",
                    String::from_utf8_lossy(&output.stdout),
                    String::from_utf8_lossy(&output.stderr)
                );
                Ok(())
            }

            /// A child folder that inherits, with one more entry that
            /// everything below inherits. Written through .NET: icacls
            /// refuses a SID that maps to no account.
            fn child_with_entry(&self, name: &str, sid: &str, rights: &str) -> Result<PathBuf> {
                let child = self.0.join(name);
                fs::create_dir(&child)?;
                let output = std::process::Command::new("powershell")
                    .args(["-NoProfile", "-NonInteractive", "-Command", GRANT])
                    .env("ZWORD_TEST_FOLDER", &child)
                    .env("ZWORD_TEST_SID", sid)
                    .env("ZWORD_TEST_RIGHTS", rights)
                    // A PowerShell 7 parent leaves its module path to
                    // Windows PowerShell, which then cannot load its own
                    // modules.
                    .env_remove("PSModulePath")
                    .output()?;
                ensure!(
                    output.status.success(),
                    "granting {rights} to {sid} failed: {}",
                    String::from_utf8_lossy(&output.stderr)
                );
                Ok(child)
            }
        }

        const GRANT: &str = "$folder = New-Object System.IO.DirectoryInfo($env:ZWORD_TEST_FOLDER); $acl = $folder.GetAccessControl('Access'); $sid = New-Object System.Security.Principal.SecurityIdentifier($env:ZWORD_TEST_SID); $rule = New-Object System.Security.AccessControl.FileSystemAccessRule($sid, $env:ZWORD_TEST_RIGHTS, 'ContainerInherit,ObjectInherit', 'None', 'Allow'); $acl.AddAccessRule($rule); $folder.SetAccessControl($acl)";

        impl Drop for OwnerOnly {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }

        const MADE_UP: &str = "S-1-5-21-1111111111-2222222222-3333333333";

        #[test]
        fn a_listing_names_every_entry_with_the_file_index_of_its_object() -> Result<()> {
            let folder = OwnerOnly::new("listing")?;
            // Enough long names that the listing takes several reads.
            let names: Vec<String> = (0..700)
                .map(|index| format!("{index:04}-{}", "n".repeat(120)))
                .collect();
            for name in &names {
                fs::write(folder.0.join(name), b"")?;
            }
            fs::create_dir(folder.0.join("child"))?;
            let (first_identity, listed) = list_directory(&folder.0)?;
            assert_eq!(listed.len(), names.len() + 1);
            let mut seen: Vec<String> = listed
                .iter()
                .filter(|entry| entry.is_file())
                .map(|entry| entry.name.to_string_lossy().into_owned())
                .collect();
            seen.sort();
            assert_eq!(seen, names);
            let child = listed
                .iter()
                .find(|entry| entry.name == "child")
                .context("the child folder is listed")?;
            assert!(!child.is_file() && !child.is_reparse_point());
            for entry in listed.iter().filter(|entry| entry.is_file()).take(8) {
                let opened = File::open(folder.0.join(&entry.name))?;
                assert_eq!(
                    crate::store::trust::object_identity(&opened)?.inode,
                    entry.file_index
                );
            }

            // A name that stands for a new file has another file index, and
            // the same folder keeps its identity.
            let replaced = folder.0.join(&names[0]);
            let before = listed
                .iter()
                .find(|entry| entry.name == names[0].as_str())
                .context("the first file is listed")?
                .file_index;
            fs::remove_file(&replaced)?;
            fs::write(&replaced, b"")?;
            let (second_identity, listed) = list_directory(&folder.0)?;
            assert!(first_identity == second_identity);
            let after = listed
                .iter()
                .find(|entry| entry.name == names[0].as_str())
                .context("the replaced file is listed")?
                .file_index;
            assert_ne!(before, after);

            assert!(list_directory(&replaced).is_err());
            Ok(())
        }

        fn handle(path: &Path) -> Result<File> {
            open(path, true, FILE_SHARE_READ | FILE_SHARE_WRITE)
        }

        #[test]
        fn lookups_tell_live_accounts_from_orphans() -> Result<()> {
            assert_eq!(
                lookup_account(&principal::parse_sid(&format!("{MADE_UP}-1001"))?),
                Account::NoneMapped
            );
            assert!(matches!(
                lookup_account(&current_user_sid()?),
                Account::Named(_)
            ));
            assert!(matches!(
                lookup_account(&well_known_sid(WinWorldSid)?),
                Account::Named(_)
            ));
            // A capability SID maps to no account, yet tokens hold it.
            let capability = principal::parse_sid("S-1-15-3-1024-1-2-3-4-5-6-7-8")?;
            assert_eq!(judge(&capability).1, Verdict::NotAccountSid);
            assert_eq!(judge(&well_known_sid(WinWorldSid)?).1, Verdict::Live);
            Ok(())
        }

        #[test]
        fn orphaned_account_sid_entry_is_ignored_with_a_note_and_the_store_is_created() -> Result<()>
        {
            let root = OwnerOnly::new("orphan")?;
            let sid = format!("{MADE_UP}-1001");
            // The profile folder of the report: full control, inherited by
            // everything below, for a SID of another installation.
            let profile = root.child_with_entry("profile", &sid, "FullControl")?;
            let store = profile.join("zword").join("store");
            // Strict mode, which was the only mode when this test was
            // written: on a joined computer the parent is refused.
            let attempt = |record: &str| -> Result<()> {
                with_strict_path_trust(true, || attempt_store(&store, record))
            };
            fn attempt_store(store: &Path, record: &str) -> Result<()> {
                preflight_confidential_directory(store)?;
                fs::create_dir_all(store)?;
                admit_or_protect_empty_confidential_directory(store)?;
                verify_confidential_directory(store)?;
                let mut file = create_private_generated_file(&store.join(record))?;
                file.write_all(b"analysis")?;
                verify_private_file(&file)?;
                OutputDirectoryPin::new(store)?.verify()
            }
            let result = attempt("first");
            let facts = machine();
            if facts.join == Join::Standalone && facts.machine_domain.is_some() {
                result?;
                let notes = take_ignored_notes();
                let note = notes
                    .iter()
                    .find(|note| note.contains(&sid))
                    .context("no note for the ignored entry")?;
                assert!(
                    note.contains(&format!("\"{}\"", handle_path(&handle(&profile)?))),
                    "{note}"
                );
                assert!(
                    note.contains("ignored: no account on this computer has this SID"),
                    "{note}"
                );
                // Said once, not for every file below.
                attempt("second")?;
                assert!(!take_ignored_notes().iter().any(|note| note.contains(&sid)));
            } else {
                // A directory may hold the account: refused, with the way
                // forward.
                let message = format!("{:#}", result.expect_err("accepted on a joined computer"));
                assert!(message.contains(&sid), "{message}");
                assert!(message.contains("/remove"), "{message}");
            }
            Ok(())
        }

        #[test]
        fn live_principal_entry_is_refused_with_folder_sid_account_rights_and_commands()
        -> Result<()> {
            let root = OwnerOnly::new("live")?;
            let shared = root.child_with_entry("shared", "S-1-1-0", "Modify")?;
            let shown = handle_path(&handle(&shared)?);
            let user = sid_text(&current_user_sid()?);
            // Strict mode: the parent itself is the reason to refuse.
            for error in with_strict_path_trust(true, || {
                [
                    preflight_output_directory(&shared.join("out")).err(),
                    preflight_confidential_directory(&shared.join("zword").join("store")).err(),
                    OutputDirectoryPin::new(&shared).err(),
                ]
            }) {
                let message = format!(
                    "{:#}",
                    error.context("a world-writable folder was accepted")?
                );
                for needle in [
                    principal::REFUSAL_MARKER.to_owned(),
                    format!("\"{shown}\""),
                    "S-1-1-0 (account ".to_owned(),
                    "modify: read, write, create and delete (access mask 0x1301bf)".to_owned(),
                    format!("icacls \"{shown}\" /remove \"*S-1-1-0\""),
                    format!("\"*{user}:(OI)(CI)F\""),
                    "--trust-windows-sid S-1-1-0".to_owned(),
                ] {
                    assert!(
                        message.contains(&needle),
                        "missing {needle:?} in:\n{message}"
                    );
                }
            }
            Ok(())
        }

        #[test]
        fn orphans_a_token_could_hold_stay_refused() -> Result<()> {
            let root = OwnerOnly::new("holdable")?;
            // A capability SID, and a relative identifier of this
            // computer's own account domain that no account has yet.
            let mut cases = vec![(
                "S-1-15-3-1024-1-2-3-4-5-6-7-8".to_owned(),
                "not an account SID",
            )];
            if let Some([a, b, c]) = machine().machine_domain {
                cases.push((
                    format!("S-1-5-21-{a}-{b}-{c}-2999999"),
                    "own account domain",
                ));
            }
            for (index, (sid, reason)) in cases.iter().enumerate() {
                let folder = root.child_with_entry(&format!("case{index}"), sid, "FullControl")?;
                // Strict mode: in the default mode a parent is not refused.
                let error = with_strict_path_trust(true, || {
                    preflight_confidential_directory(&folder.join("store"))
                })
                .expect_err("an entry a token could hold was ignored");
                let message = format!("{error:#}");
                assert!(message.contains(sid), "{message}");
                assert!(
                    message.contains("no account on this computer has this SID"),
                    "{message}"
                );
                assert!(message.contains("full control"), "{message}");
                assert!(message.contains(reason), "{message}");
            }
            assert!(
                take_ignored_notes()
                    .iter()
                    .all(|note| { !cases.iter().any(|(sid, _)| note.contains(sid.as_str())) })
            );
            Ok(())
        }

        #[test]
        fn operator_trusted_sid_admits_exactly_that_principal() -> Result<()> {
            let root = OwnerOnly::new("override")?;
            let named = "S-1-15-3-1024-9-8-7-6-5-4-3-2";
            let folder = root.child_with_entry("named", named, "FullControl")?;
            let other =
                root.child_with_entry("other", "S-1-15-3-1024-1-1-1-1-1-1-1-1", "FullControl")?;
            let trusted = trusted_sids()?;
            assert!(trusted_acl(&handle(&folder)?, Rule::OutputDirectory, &trusted).is_err());
            let mut with_override = trusted.to_vec();
            with_override.extend(principal::parse_trusted_sids(named)?);
            trusted_acl(&handle(&folder)?, Rule::OutputDirectory, &with_override)?;
            trusted_acl(
                &handle(&folder)?,
                Rule::ConfidentialDirectory,
                &with_override,
            )?;
            // Nothing else is admitted by it.
            assert!(trusted_acl(&handle(&other)?, Rule::OutputDirectory, &with_override).is_err());
            // New access lists are still written for the first three only.
            assert_eq!(&with_override[..3], &trusted[..3]);
            Ok(())
        }

        #[test]
        fn untrusted_owner_is_refused_even_when_orphaned() -> Result<()> {
            let root = OwnerOnly::new("owner")?;
            let folder = root.0.join("owned");
            fs::create_dir(&folder)?;
            let stranger = vec![principal::parse_sid(&format!("{MADE_UP}-1001"))?];
            let message = format!(
                "{:#}",
                trusted_acl(&handle(&folder)?, Rule::AncestorDirectory, &stranger)
                    .expect_err("an untrusted owner was accepted")
            );
            assert!(message.contains("it is owned by"), "{message}");
            assert!(message.contains("/setowner"), "{message}");
            Ok(())
        }

        #[test]
        fn generated_file_handle_can_be_sealed_after_writing() -> Result<()> {
            let stamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos();
            let root =
                PathBuf::from(std::env::var_os("LOCALAPPDATA").context("LOCALAPPDATA")?).join(
                    format!("zword-generated-file-seal-{}-{stamp}", std::process::id()),
                );
            fs::create_dir(&root)?;
            admit_or_protect_empty_confidential_directory(&root)?;
            let path = root.join("input.bin");
            let mut file = create_private_generated_file(&path)?;
            file.write_all(b"original binary bytes")?;
            crate::snapshot_verify::seal_private(&file)?;
            verify_private_file(&file)?;
            drop(file);
            fs::remove_dir_all(root)?;
            Ok(())
        }

        #[test]
        fn owner_rights_ace_does_not_make_an_untrusted_owner_trusted() -> Result<()> {
            let trusted = trusted_sids()?;
            let owner_rights = well_known_sid(WinCreatorOwnerRightsSid)?;
            let everyone = well_known_sid(WinWorldSid)?;
            let current_user = current_user_sid()?;
            assert!(!trusted.contains(&owner_rights));
            assert!(!trusted.contains(&everyone));
            assert!(trusted.contains(&current_user));
            Ok(())
        }

        #[test]
        fn protected_empty_stage_removes_inherited_public_read_before_bytes() -> Result<()> {
            let stamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos();
            let root =
                PathBuf::from(std::env::var_os("LOCALAPPDATA").context("LOCALAPPDATA")?).join(
                    format!("zword-protected-stage-{}-{stamp}", std::process::id()),
                );
            fs::create_dir(&root)?;
            let grant = std::process::Command::new("icacls")
                .arg(&root)
                .arg("/grant")
                .arg("*S-1-1-0:(OI)(CI)(R)")
                .output()?;
            ensure!(
                grant.status.success(),
                "icacls failed: {}",
                String::from_utf8_lossy(&grant.stderr)
            );
            let path = root.join("empty.stage");
            let mut options = OpenOptions::new();
            options
                .write(true)
                .create_new(true)
                .access_mode(FILE_WRITE_DATA | FILE_READ_ATTRIBUTES | READ_CONTROL | WRITE_DAC)
                .share_mode(0)
                .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
            let file = options.open(&path)?;
            ensure!(
                verify_private_file(&file).is_err(),
                "public inherited ACL was missed"
            );
            protect_empty_file(&file)?;
            verify_private_file(&file)?;
            assert_eq!(file.metadata()?.len(), 0);
            drop(file);
            verify_private_file(&File::open(&path)?)?;
            fs::remove_dir_all(root)?;
            Ok(())
        }

        #[test]
        fn confidential_directory_rejects_inherited_public_read() -> Result<()> {
            let stamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos();
            let root = PathBuf::from(std::env::var_os("LOCALAPPDATA").context("LOCALAPPDATA")?)
                .join(format!(
                    "zword-confidential-directory-{}-{stamp}",
                    std::process::id()
                ));
            fs::create_dir(&root)?;
            let grant = std::process::Command::new("icacls")
                .arg(&root)
                .arg("/grant")
                .arg("*S-1-1-0:(OI)(CI)(R)")
                .output()?;
            ensure!(
                grant.status.success(),
                "icacls failed: {}",
                String::from_utf8_lossy(&grant.stderr)
            );
            let child = root.join("store");
            fs::create_dir(&child)?;
            ensure!(
                verify_confidential_directory(&child).is_err(),
                "public inherited directory read was admitted"
            );
            admit_or_protect_empty_confidential_directory(&child)?;
            verify_confidential_directory(&child)?;
            let record = child.join("record");
            fs::write(&record, b"private")?;
            verify_private_file(&File::open(&record)?)?;
            fs::remove_dir_all(root)?;
            Ok(())
        }

        #[test]
        fn local_appdata_empty_directory_can_be_made_private() -> Result<()> {
            let stamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos();
            let root =
                PathBuf::from(std::env::var_os("LOCALAPPDATA").context("LOCALAPPDATA")?).join(
                    format!("zword-private-directory-{}-{stamp}", std::process::id()),
                );
            fs::create_dir(&root)?;
            let result = admit_or_protect_empty_confidential_directory(&root)
                .and_then(|()| verify_confidential_directory(&root));
            fs::remove_dir_all(root)?;
            result
        }

        #[test]
        fn confidential_preflight_rejects_inherited_future_child_mutation() -> Result<()> {
            let stamp = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos();
            let parent = PathBuf::from(std::env::var_os("LOCALAPPDATA").context("LOCALAPPDATA")?)
                .join(format!("zword-future-child-{}-{stamp}", std::process::id()));
            fs::create_dir(&parent)?;
            let grant = std::process::Command::new("icacls")
                .arg(&parent)
                .arg("/grant")
                .arg("*S-1-1-0:(OI)(CI)(IO)(M)")
                .output()?;
            ensure!(
                grant.status.success(),
                "icacls failed: {}",
                String::from_utf8_lossy(&grant.stderr)
            );
            ensure!(
                with_strict_path_trust(true, || preflight_confidential_directory(
                    &parent.join("store")
                ))
                .is_err(),
                "future-child mutation ACE was admitted in strict mode"
            );
            // The default: the store is made private when it is created,
            // so what the parent would hand down never reaches it.
            let store = parent.join("store");
            with_strict_path_trust(false, || -> Result<()> {
                preflight_confidential_directory(&store)?;
                create_private_directory(&store)?;
                verify_confidential_directory(&store)
            })?;
            fs::remove_dir_all(parent)?;
            Ok(())
        }

        /// Authenticated Users, the group that holds modify rights on the
        /// root of every drive but the system drive of a stock Windows
        /// installation, inherited by everything below.
        const AUTHENTICATED_USERS: &str = "S-1-5-11";

        /// A folder shaped like a folder on such a drive, with a work
        /// folder in it that inherits the grant.
        fn stock_drive(root: &OwnerOnly) -> Result<PathBuf> {
            let drive = root.child_with_entry("drive", AUTHENTICATED_USERS, "Modify")?;
            let work = drive.join("work");
            fs::create_dir(&work)?;
            Ok(work)
        }

        fn confidential(path: &Path) -> Result<()> {
            trusted_acl(
                &handle(path)?,
                Rule::ConfidentialDirectory,
                &trusted_sids()?,
            )
        }

        #[test]
        fn store_below_a_broadly_writable_parent_works_by_default_and_is_owner_only() -> Result<()>
        {
            let root = OwnerOnly::new("default")?;
            let work = stock_drive(&root)?;
            // The work folder really carries the grant.
            let inherited = format!("{:#}", confidential(&work).expect_err("no inherited grant"));
            assert!(inherited.contains(AUTHENTICATED_USERS), "{inherited}");
            let store = work.join(".zword");
            with_strict_path_trust(false, || -> Result<()> {
                preflight_confidential_directory(&store)?;
                create_private_directory(&store)?;
                admit_or_protect_empty_confidential_directory(&store)?;
                verify_confidential_directory(&store)?;
                // Owner-only, with nothing inherited from the parent.
                confidential(&store)?;
                // What is made inside inherits from the store alone.
                let inner = store.join("functions");
                fs::create_dir(&inner)?;
                verify_confidential_directory(&inner)?;
                fs::write(inner.join("record"), b"analysis")?;
                verify_private_file(&File::open(inner.join("record"))?)?;
                let mut file = create_private_generated_file(&store.join("generated"))?;
                file.write_all(b"analysis")?;
                verify_private_file(&file)?;
                // An output folder the user named, and one to be made.
                OutputDirectoryPin::new(&work)?.verify()?;
                preflight_output_directory(&work.join("out"))?;
                Ok(())
            })
        }

        #[test]
        fn strict_mode_refuses_the_broadly_writable_parent_as_before() -> Result<()> {
            let root = OwnerOnly::new("strict")?;
            let work = stock_drive(&root)?;
            let shown = handle_path(&handle(work.parent().context("no parent")?)?);
            for error in with_strict_path_trust(true, || {
                [
                    preflight_confidential_directory(&work.join(".zword")).err(),
                    preflight_output_directory(&work.join("out")).err(),
                    OutputDirectoryPin::new(&work).err(),
                ]
            }) {
                let message = format!("{:#}", error.context("strict mode admitted the parent")?);
                assert!(message.contains(principal::REFUSAL_MARKER), "{message}");
                assert!(message.contains(&format!("\"{shown}\"")), "{message}");
                assert!(message.contains("S-1-5-11 (account "), "{message}");
            }
            Ok(())
        }

        #[test]
        fn store_whose_own_access_list_lets_another_account_write_is_refused() -> Result<()> {
            let root = OwnerOnly::new("own-acl")?;
            let work = stock_drive(&root)?;
            // Made the ordinary way, the folder inherits the grant.
            let store = work.join("store");
            fs::create_dir(&store)?;
            with_strict_path_trust(false, || -> Result<()> {
                ensure!(
                    verify_confidential_directory(&store).is_err(),
                    "a store that Authenticated Users can write was trusted"
                );
                // With items in it, it is refused and left as it is.
                fs::write(store.join("planted"), b"not ours")?;
                let message = format!(
                    "{:#}",
                    admit_or_protect_empty_confidential_directory(&store)
                        .expect_err("a nonempty store others can write was admitted")
                );
                assert!(
                    message.contains("nonempty confidential directory"),
                    "{message}"
                );
                assert!(message.contains(principal::REFUSAL_MARKER), "{message}");
                assert!(message.contains("S-1-5-11 (account "), "{message}");
                ensure!(verify_confidential_directory(&store).is_err());
                // Empty, it is made private first.
                let empty = work.join("empty");
                fs::create_dir(&empty)?;
                admit_or_protect_empty_confidential_directory(&empty)?;
                verify_confidential_directory(&empty)
            })
        }

        #[test]
        fn private_directory_is_private_from_creation_and_never_replaces_a_name() -> Result<()> {
            let root = OwnerOnly::new("create")?;
            let work = stock_drive(&root)?;
            let made = work.join("made");
            create_private_directory(&made)?;
            confidential(&made)?;
            assert_eq!(
                create_private_directory(&made)
                    .expect_err("an existing name was replaced")
                    .kind(),
                ErrorKind::AlreadyExists
            );
            // A path longer than the classic limit.
            let mut deep = made.clone();
            for _ in 0..6 {
                deep.push("d".repeat(48));
                create_private_directory(&deep)?;
            }
            assert!(deep.as_os_str().len() > 260);
            confidential(&deep)
        }

        /// The owner Windows gives a new object whose creator names none:
        /// the default owner of the process token. That is the user, or the
        /// Administrators group when the process runs as an elevated
        /// administrator, as it does on a hosted CI runner.
        fn default_owner_sid() -> Result<Vec<u8>> {
            use windows_sys::Win32::Security::{TOKEN_OWNER, TokenOwner};
            let mut handle = std::ptr::null_mut();
            let process = unsafe { GetCurrentProcess() };
            ensure!(
                unsafe { OpenProcessToken(process, TOKEN_QUERY, &mut handle) } != 0,
                "cannot open current process token"
            );
            let token = Token(handle);
            let mut len = 0_u32;
            unsafe { GetTokenInformation(token.0, TokenOwner, std::ptr::null_mut(), 0, &mut len) };
            ensure!(
                (std::mem::size_of::<TOKEN_OWNER>()..=4096).contains(&(len as usize)),
                "invalid current process owner token"
            );
            let capacity = len;
            let mut data = vec![0_usize; (len as usize).div_ceil(std::mem::size_of::<usize>())];
            ensure!(
                unsafe {
                    GetTokenInformation(
                        token.0,
                        TokenOwner,
                        data.as_mut_ptr().cast(),
                        len,
                        &mut len,
                    )
                } != 0,
                "cannot read current process owner token"
            );
            ensure!(
                len <= capacity,
                "current process owner token grew unexpectedly"
            );
            let owner = unsafe { std::ptr::read(data.as_ptr().cast::<TOKEN_OWNER>()) };
            copy_sid(owner.Owner)
        }

        #[test]
        fn held_store_folder_and_its_parent_cannot_be_renamed_or_deleted() -> Result<()> {
            let root = OwnerOnly::new("held")?;
            let work = stock_drive(&root)?;
            let store = work.join(".zword");
            create_private_directory(&store)?;
            let held = HeldFolder::open(&store)?;
            assert_eq!(held.identity(), folder_identity(&store)?);
            held.verify_private()?;
            // The folder names no owner when it is created, so Windows gives
            // it the token's default owner: one of the two principals the
            // private access list is written for.
            let owner = held.owner()?;
            assert_eq!(owner, sid_text(&default_owner_sid()?));
            assert!(
                [
                    sid_text(&current_user_sid()?),
                    sid_text(&well_known_sid(WinBuiltinAdministratorsSid)?),
                ]
                .contains(&owner),
                "{owner}"
            );
            assert!(fs::rename(&store, work.join("moved")).is_err());
            assert!(fs::remove_dir(&store).is_err());
            assert!(fs::rename(&work, work.with_file_name("moved")).is_err());
            // Files inside are not affected.
            fs::write(store.join("record"), b"analysis")?;
            fs::remove_file(store.join("record"))?;
            drop(held);
            // A handle that only inspects forbids nothing.
            let inspected = HeldFolder::inspect(&store)?;
            fs::rename(&store, work.join("moved"))?;
            assert_eq!(inspected.identity(), folder_identity(&work.join("moved"))?);
            assert_ne!(
                folder_identity(&work.join("moved"))?,
                folder_identity(&work)?
            );
            Ok(())
        }

        #[test]
        fn exposed_parent_names_the_outermost_folder_others_can_change() -> Result<()> {
            let root = OwnerOnly::new("exposed")?;
            let private = root.0.join("private");
            fs::create_dir(&private)?;
            assert_eq!(exposed_parent(&private.join("store"))?, None);
            let work = stock_drive(&root)?;
            assert_eq!(
                exposed_parent(&work.join(".zword"))?.as_deref(),
                work.parent()
            );
            Ok(())
        }

        #[test]
        fn debugger_program_pin_stays_strict_in_the_default_mode() -> Result<()> {
            let root = OwnerOnly::new("program")?;
            let work = stock_drive(&root)?;
            let program = work.join("program.exe");
            let mut file = create_private_generated_file(&program)?;
            file.write_all(b"MZ")?;
            drop(file);
            let message = format!(
                "{:#}",
                with_strict_path_trust(false, || Pin::new(&program))
                    .err()
                    .context("a program others can plant files beside was pinned")?
            );
            assert!(message.contains(principal::REFUSAL_MARKER), "{message}");
            // The same program below parents that pass is pinned.
            let private = root.0.join("program.exe");
            let mut file = create_private_generated_file(&private)?;
            file.write_all(b"MZ")?;
            drop(file);
            Pin::new(&private)?.verify()
        }

        /// A generated file outside a store keeps its own protected list:
        /// an entry granted later, with inheritance, on a folder above it
        /// does not reach it.
        #[test]
        fn a_generated_file_outside_a_store_ignores_later_grants_above_it() -> Result<()> {
            let root = OwnerOnly::new("generated")?;
            let output = root.0.join("output");
            fs::create_dir(&output)?;
            let path = output.join("patched.bin");
            let mut file = create_private_generated_file(&path)?;
            file.write_all(b"MZ")?;
            drop(file);
            root.icacls(&["/grant", "*S-1-1-0:(OI)(CI)R"])?;
            verify_private_file(&File::open(&path)?)
        }
    }
}

#[cfg(test)]
mod operator_tests {
    use super::*;

    #[test]
    fn operator_sids_are_fixed_once_per_process() {
        // Whatever fixed them first (this call, or an earlier check that
        // read the environment), a later installation is refused and
        // changes nothing.
        let _ = install_operator_trusted_sids(&[]);
        let before = operator_trusted_sids().map(<[_]>::to_vec).ok();
        let late = "S-1-5-21-1111111111-2222222222-3333333333-4242".to_owned();
        let error = install_operator_trusted_sids(std::slice::from_ref(&late))
            .expect_err("the override was changed after start-up");
        assert!(error.to_string().contains("already fixed"), "{error:#}");
        let after = operator_trusted_sids().map(<[_]>::to_vec).ok();
        assert_eq!(before, after);
        let late = principal::parse_sid(&late).unwrap();
        assert!(!after.unwrap_or_default().contains(&late));
    }

    #[test]
    fn a_flag_value_that_is_not_an_exact_sid_fails_start_up() {
        for bad in ["Everyone", "S-1-1-0", "*", "S-1-5-32-545"] {
            let error = install_operator_trusted_sids(&[bad.to_owned()])
                .expect_err("a broad or malformed value was installed");
            assert!(
                format!("{error:#}").contains(principal::TRUST_FLAG),
                "{error:#}"
            );
        }
    }
}
