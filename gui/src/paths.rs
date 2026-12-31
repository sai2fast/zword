// theme-lint: 0
//! Per-user directories of the desktop application on each platform.
//!
//! The GUI keeps two kinds of private state of its own: eframe's saved
//! settings and workspace, and the staging folders that hold the one copied
//! file each open imports. By default they follow the platform convention:
//!
//! - Windows: eframe's roaming `%APPDATA%\zword-gui\data`, staging in
//!   `%LOCALAPPDATA%\zword-gui\imports`.
//! - macOS: `~/Library/Application Support/zword-gui`, with staging in its
//!   `imports` folder.
//! - Other Unix: eframe's `$XDG_DATA_HOME/zword-gui`; staging in
//!   `$XDG_STATE_HOME/zword-gui/imports` (`~/.local/state` when unset).
//!
//! `--profile DIR` or `ZWORD_GUI_PROFILE_DIR` moves both into one absolute
//! directory, so tests and QA runs never read or change the user's profile.
//! The engine's own state (`ZWORD_STATE_DIR`) and store stay separate.

use std::io;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// The eframe application ID, which names the default profile folder.
pub const APP_ID: &str = "zword-gui";
/// Keep the user-facing title independent of the persistent application ID.
pub const TITLE: &str = concat!("Zword ", env!("CARGO_PKG_VERSION"), " preview");
/// eframe's settings file inside a profile, as in its default folder.
pub const SETTINGS_FILE: &str = "app.ron";
/// Environment override for the profile directory.
pub const PROFILE_ENV: &str = "ZWORD_GUI_PROFILE_DIR";

static PROFILE: OnceLock<Option<PathBuf>> = OnceLock::new();

/// Choose the profile directory for this process. The command line wins over
/// the environment. Returns the directory in use, or an error for a relative
/// path. Later calls keep the first choice.
pub fn init_profile(flag: Option<PathBuf>) -> Result<Option<PathBuf>, String> {
    let chosen = match flag {
        Some(path) => Some(path),
        None => std::env::var_os(PROFILE_ENV)
            .filter(|value| !value.is_empty())
            .map(PathBuf::from),
    };
    if let Some(path) = &chosen
        && !path.is_absolute()
    {
        return Err(format!(
            "the profile directory must be an absolute path: {}",
            path.display()
        ));
    }
    #[cfg(windows)]
    if let Some(path) = &chosen {
        crate::mcp::session::check_staging_path(path).map_err(|error| error.to_string())?;
    }
    let profile = PROFILE.get_or_init(|| chosen).clone();
    // A forced exit skips Rust destructors. Only visit this profile's own
    // imports, and never block the desktop while checking a previous run.
    let _ = std::thread::Builder::new()
        .name("zword-import-cleanup".into())
        .spawn(|| {
            if let Ok(folder) = staging_location()
                && std::fs::symlink_metadata(folder).is_ok()
                && let Ok(parent) = staging_parent()
            {
                crate::import_stage::reclaim_inactive(&parent);
            }
        });
    Ok(profile)
}

/// The explicit profile directory, if one was chosen.
pub fn profile_override() -> Option<&'static Path> {
    PROFILE.get().and_then(Option::as_deref)
}

/// The parent of the per-open staging directories.
pub fn staging_parent() -> io::Result<PathBuf> {
    let parent = staging_location()?;
    ensure_private_dir(&parent)?;
    parent.canonicalize()
}

fn staging_location() -> io::Result<PathBuf> {
    match profile_override() {
        Some(profile) => Ok(profile.join("imports")),
        None => default_staging_parent(),
    }
}

fn absolute_env(key: &str) -> Option<PathBuf> {
    std::env::var_os(key)
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())
}

fn unavailable(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::NotFound, format!("{what} is unavailable"))
}

#[cfg(windows)]
fn default_staging_parent() -> io::Result<PathBuf> {
    absolute_env("LOCALAPPDATA")
        .map(|base| platform_staging_parent(&base))
        .ok_or_else(|| unavailable("the local application data directory"))
}

#[cfg(target_os = "macos")]
fn default_staging_parent() -> io::Result<PathBuf> {
    absolute_env("HOME")
        .map(|home| platform_staging_parent(&home.join("Library").join("Application Support")))
        .ok_or_else(|| unavailable("the home directory"))
}

#[cfg(all(unix, not(target_os = "macos")))]
fn default_staging_parent() -> io::Result<PathBuf> {
    absolute_env("XDG_STATE_HOME")
        .or_else(|| absolute_env("HOME").map(|home| home.join(".local").join("state")))
        .map(|base| platform_staging_parent(&base))
        .ok_or_else(|| unavailable("the home directory"))
}

fn platform_staging_parent(base: &Path) -> PathBuf {
    base.join(APP_ID).join("imports")
}

/// Create a missing directory owner-only (0700 on Unix), with its missing
/// parents. An existing path is left as it is for its user to judge.
pub fn create_private_dir_if_missing(path: &Path) -> io::Result<()> {
    if std::fs::symlink_metadata(path).is_ok() {
        return Ok(());
    }
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    #[cfg_attr(not(unix), allow(unused_mut))]
    let mut builder = std::fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    match builder.create(path) {
        Err(error) if error.kind() != io::ErrorKind::AlreadyExists => Err(error),
        _ => Ok(()),
    }
}

/// Create `path` (and missing parents) and require the final directory to be
/// a real directory that only the current user can use.
#[cfg_attr(unix, allow(unsafe_code))]
pub fn ensure_private_dir(path: &Path) -> io::Result<()> {
    #[cfg(windows)]
    {
        use crate::mcp::session::{check_staging_path, create_staging_dir, verify_staging_dir};
        check_staging_path(path)?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        if let Err(error) = create_staging_dir(path)
            && error.kind() != io::ErrorKind::AlreadyExists
        {
            return Err(error);
        }
        verify_staging_dir(path)
    }
    #[cfg(unix)]
    {
        match std::fs::symlink_metadata(path) {
            Ok(_) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                create_private_dir_if_missing(path)?;
            }
            Err(error) => return Err(error),
        }
        let metadata = std::fs::symlink_metadata(path)?;
        if !metadata.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("{} is not a directory", path.display()),
            ));
        }
        use std::os::unix::fs::MetadataExt;
        // SAFETY: `geteuid` has no preconditions and cannot fail.
        let uid = unsafe { libc::geteuid() };
        if metadata.uid() != uid || metadata.mode() & 0o077 != 0 {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "{} must be a directory only you can access (chmod 700)",
                    path.display()
                ),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn private_directory_is_created_and_checked() {
        let scratch = tempfile::tempdir().unwrap();
        let leaf = scratch.path().join("profile").join("imports");
        ensure_private_dir(&leaf).unwrap();
        assert!(leaf.is_dir());
        // Idempotent.
        ensure_private_dir(&leaf).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                std::fs::metadata(&leaf).unwrap().permissions().mode() & 0o777,
                0o700
            );
            std::fs::set_permissions(&leaf, std::fs::Permissions::from_mode(0o755)).unwrap();
            assert!(ensure_private_dir(&leaf).is_err());
            let link = scratch.path().join("link");
            std::os::unix::fs::symlink(scratch.path(), &link).unwrap();
            assert!(ensure_private_dir(&link).is_err());
        }
        let file = scratch.path().join("file");
        std::fs::write(&file, b"x").unwrap();
        assert!(ensure_private_dir(&file).is_err());
    }

    #[test]
    fn missing_store_is_created_owner_only_and_existing_left_alone() {
        let scratch = tempfile::tempdir().unwrap();
        let store = scratch.path().join("a").join("store");
        create_private_dir_if_missing(&store).unwrap();
        assert!(store.is_dir());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode(&store), 0o700);
            let open = scratch.path().join("open");
            std::fs::create_dir(&open).unwrap();
            std::fs::set_permissions(&open, std::fs::Permissions::from_mode(0o755)).unwrap();
            create_private_dir_if_missing(&open).unwrap();
            assert_eq!(mode(&open), 0o755);
        }
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_staging_lives_in_application_support() {
        let parent = platform_staging_parent(Path::new("/Users/u/Library/Application Support"));
        assert_eq!(
            parent,
            Path::new("/Users/u/Library/Application Support/zword-gui/imports")
        );
    }
}
