//! Bounded structural detection of executable packers and runtimes.
//!
//! Only observed headers, section names (via lazy `object::read::ReadCache`),
//! and bounded head/tail magic cookies (at most 4 KiB at the start and 64 KiB
//! at the end of the file) are read so inspection stays O(1) even on
//! multi-hundred-megabyte binaries.

use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

use object::{Object as _, ObjectSection as _};
use serde::Serialize;

use crate::image::ImageInfo;

/// PyInstaller CArchive trailer cookie (`MEI\x0c\x0b\x0a\x0b\x0e`).
const PYINSTALLER_COOKIE: &[u8; 8] = b"MEI\x0c\x0b\x0a\x0b\x0e";
/// UPX pack-header magic (`UPX!`).
const UPX_MAGIC: &[u8; 4] = b"UPX!";
/// Bytes inspected from the start of the file for packer headers.
const HEAD_SCAN_BYTES: u64 = 4096;
/// Bytes inspected from the end of the file for trailers (covers PyInstaller
/// cookies placed ahead of trailing Authenticode signatures).
const TAIL_SCAN_BYTES: u64 = 64 * 1024;
/// Bytes inspected from the end of the file for a UPX trailer magic.
const UPX_TAIL_BYTES: usize = 4096;
/// Maximum number of section headers inspected via `object`.
const MAX_SECTIONS_INSPECTED: usize = 4096;

/// One observed packer or runtime indicator on a binary artifact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PackagingNote {
    /// Short identifier: `"upx"`, `"pyinstaller"`, `"dotnet"`, or `"go"`.
    pub kind: &'static str,
    /// Human-readable summary of the detected packaging or runtime.
    pub detail: String,
    /// Observed structural evidence backing the detection.
    pub evidence: String,
}

fn record_section_name(
    raw_name: &str,
    upx_evidence: &mut Option<String>,
    pyinstaller_evidence: &mut Option<String>,
    go_evidence: &mut Option<String>,
) {
    let trimmed = raw_name.trim_matches('\0');
    let upper = trimmed.to_ascii_uppercase();
    if upx_evidence.is_none() && (upper.starts_with("UPX") || upper.starts_with(".UPX")) {
        *upx_evidence = Some(format!("section `{trimmed}`"));
    }
    let lower = trimmed.to_ascii_lowercase();
    if pyinstaller_evidence.is_none() && matches!(lower.as_str(), "pydata" | ".pydata") {
        *pyinstaller_evidence = Some(format!("section `{trimmed}`"));
    }
    if go_evidence.is_none()
        && matches!(
            lower.as_str(),
            ".gopclntab" | "__gopclntab" | ".go.buildinfo" | "__go_buildinfo"
        )
    {
        *go_evidence = Some(format!("section `{trimmed}`"));
    }
}

/// Detect observed packers and runtimes on `path` using optional parsed image
/// metadata, lazy section headers, and bounded head/tail file reads.
pub fn detect(path: &Path, image: Option<&ImageInfo>) -> Vec<PackagingNote> {
    let mut notes = Vec::new();
    let mut upx_evidence: Option<String> = None;
    let mut pyinstaller_evidence: Option<String> = None;
    let mut go_evidence: Option<String> = None;

    if let Some(info) = image {
        if let Some(cli) = &info.cli_directory {
            notes.push(PackagingNote {
                kind: "dotnet",
                detail: ".NET / CLR managed assembly".to_owned(),
                evidence: format!(
                    "PE CLR header directory at RVA 0x{:x} ({} bytes)",
                    cli.rva, cli.size
                ),
            });
        }
        for segment in &info.segments {
            if let Some(name) = segment.name.as_deref() {
                record_section_name(
                    name,
                    &mut upx_evidence,
                    &mut pyinstaller_evidence,
                    &mut go_evidence,
                );
            }
        }
    }

    // Check section headers lazily (ELF sections like `.gopclntab` or
    // `pydata` do not appear as `PT_LOAD` segment names in `ImageInfo`).
    if (upx_evidence.is_none() || pyinstaller_evidence.is_none() || go_evidence.is_none())
        && let Ok(file) = File::open(path)
    {
        let cache = object::read::ReadCache::new(file);
        if let Ok(parsed) = object::File::parse(&cache) {
            for section in parsed.sections().take(MAX_SECTIONS_INSPECTED) {
                if let Ok(name) = section.name() {
                    record_section_name(
                        name,
                        &mut upx_evidence,
                        &mut pyinstaller_evidence,
                        &mut go_evidence,
                    );
                }
            }
        }
    }

    if let Ok((head, tail)) = read_head_and_tail(path) {
        if upx_evidence.is_none() {
            let tail_window = &tail[tail.len().saturating_sub(UPX_TAIL_BYTES)..];
            if contains_bytes(&head, UPX_MAGIC) {
                upx_evidence = Some("UPX! header magic in first 4 KiB".to_owned());
            } else if contains_bytes(tail_window, UPX_MAGIC) {
                upx_evidence = Some("UPX! trailer magic in last 4 KiB".to_owned());
            }
        }
        if pyinstaller_evidence.is_none() && contains_bytes(&tail, PYINSTALLER_COOKIE) {
            pyinstaller_evidence = Some("PyInstaller CArchive cookie in file trailer".to_owned());
        }
    }

    if let Some(evidence) = upx_evidence {
        notes.push(PackagingNote {
            kind: "upx",
            detail: "UPX-packed executable".to_owned(),
            evidence,
        });
    }
    if let Some(evidence) = pyinstaller_evidence {
        notes.push(PackagingNote {
            kind: "pyinstaller",
            detail: "PyInstaller frozen Python bundle".to_owned(),
            evidence,
        });
    }
    if let Some(evidence) = go_evidence {
        notes.push(PackagingNote {
            kind: "go",
            detail: "Go runtime binary".to_owned(),
            evidence,
        });
    }
    notes
}

fn read_head_and_tail(path: &Path) -> std::io::Result<(Vec<u8>, Vec<u8>)> {
    let mut file = File::open(path)?;
    let len = file.metadata()?.len();
    let head_len = len.min(HEAD_SCAN_BYTES) as usize;
    let mut head = vec![0_u8; head_len];
    file.read_exact(&mut head)?;

    let tail_len = len.min(TAIL_SCAN_BYTES) as usize;
    let tail_start = len.saturating_sub(tail_len as u64);
    let mut tail = vec![0_u8; tail_len];
    file.seek(SeekFrom::Start(tail_start))?;
    file.read_exact(&mut tail)?;
    Ok((head, tail))
}

fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty()
        && haystack
            .windows(needle.len())
            .any(|window| window == needle)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::{PeCliDirectory, Segment};
    use std::sync::atomic::{AtomicU64, Ordering};

    fn temp_file(bytes: &[u8]) -> std::path::PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("zword-packaging-{}-{id}.bin", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        path
    }

    fn stub_image(sections: &[&str], has_clr: bool) -> ImageInfo {
        ImageInfo {
            format: "pe".to_owned(),
            architecture: "x86_64".to_owned(),
            entry: Some(0x1000),
            segments: sections
                .iter()
                .map(|name| Segment {
                    name: Some((*name).to_owned()),
                    address: 0x1000,
                    memory_size: 0x1000,
                    file_offset: 0x400,
                    file_size: 0x1000,
                    readable: true,
                    writable: false,
                    executable: true,
                })
                .collect(),
            cli_directory: has_clr.then_some(PeCliDirectory {
                rva: 0x2008,
                size: 0x48,
            }),
            encryption: None,
            architecture_variant: None,
            armv7_macho_entry: None,
        }
    }

    #[test]
    fn detects_upx_pyinstaller_dotnet_and_go_and_leaves_plain_binary_empty() {
        let plain_path = temp_file(b"MZ\x90\x00plain binary payload without markers");
        let plain_info = stub_image(&[".text", ".rdata"], false);
        assert!(detect(&plain_path, Some(&plain_info)).is_empty());
        let _ = std::fs::remove_file(&plain_path);

        // UPX via section name + .NET via CLR header.
        let upx_dotnet_path = temp_file(b"MZ\x90\x00");
        let upx_dotnet_info = stub_image(&["UPX0", "UPX1"], true);
        let notes = detect(&upx_dotnet_path, Some(&upx_dotnet_info));
        let kinds: Vec<&str> = notes.iter().map(|n| n.kind).collect();
        assert_eq!(kinds, vec!["dotnet", "upx"]);
        let _ = std::fs::remove_file(&upx_dotnet_path);

        // PyInstaller via CArchive trailer cookie + UPX via header magic.
        let mut py_bytes = vec![0_u8; 8192];
        py_bytes[128..132].copy_from_slice(UPX_MAGIC);
        let cookie_at = py_bytes.len() - 40;
        py_bytes[cookie_at..cookie_at + 8].copy_from_slice(PYINSTALLER_COOKIE);
        let py_path = temp_file(&py_bytes);
        let py_notes = detect(&py_path, None);
        let py_kinds: Vec<&str> = py_notes.iter().map(|n| n.kind).collect();
        assert_eq!(py_kinds, vec!["upx", "pyinstaller"]);
        let _ = std::fs::remove_file(&py_path);

        // Go via .gopclntab section.
        let go_path = temp_file(b"\x7fELF");
        let go_info = stub_image(&[".text", ".gopclntab"], false);
        let go_notes = detect(&go_path, Some(&go_info));
        assert_eq!(go_notes.len(), 1);
        assert_eq!(go_notes[0].kind, "go");
        let _ = std::fs::remove_file(&go_path);
    }
}
