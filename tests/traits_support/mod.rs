//! Small programs built in memory for the tests of `zword traits`.
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;

/// A PE32+ image with an import table and optional further sections.
pub struct Pe {
    pub machine: u16,
    pub subsystem: u16,
    pub dll: bool,
    pub imports: Vec<(String, Vec<String>)>,
    /// Name, bytes and characteristics of further sections.
    pub sections: Vec<(String, Vec<u8>, u32)>,
    /// Bytes behind the last section.
    pub overlay: Vec<u8>,
    /// Data directories to set: index, section (0 is the import section), offset in it, size.
    pub directories: Vec<(usize, usize, u32, u32)>,
    /// The section the entry point is in, and the offset there.
    pub entry: (usize, u32),
}

impl Default for Pe {
    fn default() -> Self {
        Self {
            machine: 0x8664,
            subsystem: 2,
            dll: false,
            imports: Vec::new(),
            sections: Vec::new(),
            overlay: Vec::new(),
            directories: Vec::new(),
            entry: (0, 0),
        }
    }
}

const ALIGN: u32 = 0x1000;
const FILE_ALIGN: usize = 0x200;

impl Pe {
    pub fn importing(imports: &[(&str, &[&str])]) -> Self {
        Self {
            imports: imports
                .iter()
                .map(|(library, names)| {
                    (
                        (*library).to_owned(),
                        names.iter().map(|name| (*name).to_owned()).collect(),
                    )
                })
                .collect(),
            ..Self::default()
        }
    }

    pub fn section(mut self, name: &str, bytes: &[u8]) -> Self {
        self.sections
            .push((name.to_owned(), bytes.to_vec(), 0x4000_0040));
        self
    }

    pub fn code_section(mut self, name: &str, bytes: &[u8]) -> Self {
        self.sections
            .push((name.to_owned(), bytes.to_vec(), 0xe000_0060));
        self
    }

    pub fn overlay(mut self, bytes: &[u8]) -> Self {
        self.overlay = bytes.to_vec();
        self
    }

    pub fn build(&self) -> Vec<u8> {
        let imports = self.import_section(ALIGN);
        let mut sections = vec![(".idata".to_owned(), imports, 0xc000_0040)];
        sections.extend(self.sections.iter().cloned());
        let headers = (0x40 + 4 + 20 + 240 + 40 * sections.len()).next_multiple_of(FILE_ALIGN);
        let mut rvas = Vec::new();
        let mut rva = ALIGN;
        for (_, bytes, _) in &sections {
            rvas.push(rva);
            rva += (bytes.len().max(1) as u32).next_multiple_of(ALIGN);
        }
        let mut out = vec![0; 0x40];
        out[..2].copy_from_slice(b"MZ");
        out[0x3c..0x40].copy_from_slice(&0x40u32.to_le_bytes());
        out.extend(b"PE\0\0");
        out.extend(self.machine.to_le_bytes());
        out.extend((sections.len() as u16).to_le_bytes());
        out.extend([0; 12]);
        out.extend(240u16.to_le_bytes());
        out.extend((if self.dll { 0x2022u16 } else { 0x22 }).to_le_bytes());
        let optional = out.len();
        out.extend(vec![0; 240]);
        let mut put = |at: usize, bytes: &[u8]| {
            out[optional + at..optional + at + bytes.len()].copy_from_slice(bytes);
        };
        put(0, &0x20bu16.to_le_bytes());
        put(16, &(rvas[self.entry.0] + self.entry.1).to_le_bytes());
        put(24, &0x1_4000_0000u64.to_le_bytes());
        put(32, &ALIGN.to_le_bytes());
        put(36, &(FILE_ALIGN as u32).to_le_bytes());
        put(40, &6u16.to_le_bytes());
        put(48, &6u16.to_le_bytes());
        put(56, &rva.to_le_bytes());
        put(60, &(headers as u32).to_le_bytes());
        put(68, &self.subsystem.to_le_bytes());
        put(108, &16u32.to_le_bytes());
        if !self.imports.is_empty() {
            put(120, &rvas[0].to_le_bytes());
            put(124, &(20 * (self.imports.len() as u32 + 1)).to_le_bytes());
        }
        for (index, section, offset, size) in &self.directories {
            put(112 + 8 * index, &(rvas[*section] + offset).to_le_bytes());
            put(116 + 8 * index, &size.to_le_bytes());
        }
        let mut raw = headers;
        for ((name, bytes, flags), rva) in sections.iter().zip(&rvas) {
            let mut header = [0u8; 40];
            header[..name.len().min(8)].copy_from_slice(&name.as_bytes()[..name.len().min(8)]);
            let size = bytes.len().next_multiple_of(FILE_ALIGN);
            header[8..12].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
            header[12..16].copy_from_slice(&rva.to_le_bytes());
            header[16..20].copy_from_slice(&(size as u32).to_le_bytes());
            header[20..24].copy_from_slice(&(raw as u32).to_le_bytes());
            header[36..40].copy_from_slice(&flags.to_le_bytes());
            out.extend(header);
            raw += size;
        }
        out.resize(headers, 0);
        for (_, bytes, _) in &sections {
            out.extend(bytes);
            out.resize(out.len().next_multiple_of(FILE_ALIGN), 0);
        }
        out.extend(&self.overlay);
        out
    }

    fn import_section(&self, base: u32) -> Vec<u8> {
        let mut out = vec![0; 20 * (self.imports.len() + 1)];
        for (index, (library, names)) in self.imports.iter().enumerate() {
            let mut hints = Vec::new();
            for name in names {
                out.resize(out.len().next_multiple_of(2), 0);
                hints.push(u64::from(base) + out.len() as u64);
                out.extend([0, 0]);
                out.extend(name.as_bytes());
                out.push(0);
            }
            hints.push(0);
            out.resize(out.len().next_multiple_of(8), 0);
            let lookup = base + out.len() as u32;
            for _ in 0..2 {
                out.extend(hints.iter().flat_map(|hint| hint.to_le_bytes()));
            }
            let address = lookup + 8 * hints.len() as u32;
            let name = base + out.len() as u32;
            out.extend(library.as_bytes());
            out.push(0);
            let at = 20 * index;
            out[at..at + 4].copy_from_slice(&lookup.to_le_bytes());
            out[at + 12..at + 16].copy_from_slice(&name.to_le_bytes());
            out[at + 16..at + 20].copy_from_slice(&address.to_le_bytes());
        }
        out
    }
}

/// An ELF64 file with program headers only, needing these libraries.
pub fn elf(needed: &[&str]) -> Vec<u8> {
    let mut strings = vec![0u8];
    let mut entries: Vec<(u64, u64)> = Vec::new();
    for name in needed {
        entries.push((1, strings.len() as u64));
        strings.extend(name.as_bytes());
        strings.push(0);
    }
    let dynamic = 64 + 2 * 56;
    let table = dynamic + 16 * (entries.len() + 2);
    entries.push((5, 0x40_0000 + table as u64));
    entries.push((0, 0));
    let size = (table + strings.len()) as u64;
    let mut out = b"\x7fELF\x02\x01\x01".to_vec();
    out.resize(16, 0);
    out.extend(2u16.to_le_bytes());
    out.extend(62u16.to_le_bytes());
    out.extend(1u32.to_le_bytes());
    out.extend(0x40_0000u64.to_le_bytes());
    out.extend(64u64.to_le_bytes());
    out.extend([0; 12]);
    for value in [64u16, 56, 2, 0, 0, 0] {
        out.extend(value.to_le_bytes());
    }
    for (kind, offset, length) in [
        (1u32, 0u64, size),
        (2, dynamic as u64, 16 * entries.len() as u64),
    ] {
        out.extend(kind.to_le_bytes());
        out.extend(5u32.to_le_bytes());
        for value in [
            offset,
            0x40_0000 + offset,
            0x40_0000 + offset,
            length,
            length,
            0x1000,
        ] {
            out.extend(value.to_le_bytes());
        }
    }
    for (tag, value) in entries {
        out.extend(tag.to_le_bytes());
        out.extend(value.to_le_bytes());
    }
    out.extend(strings);
    out
}

/// A 64-bit Mach-O header that loads these libraries.
pub fn macho(libraries: &[&str]) -> Vec<u8> {
    let mut commands = Vec::new();
    for name in libraries {
        let length = (24 + name.len() + 1).next_multiple_of(8);
        let start = commands.len();
        for value in [0xcu32, length as u32, 24, 0, 0, 0] {
            commands.extend(value.to_le_bytes());
        }
        commands.extend(name.as_bytes());
        commands.resize(start + length, 0);
    }
    let mut out = Vec::new();
    for value in [
        0xfeed_facfu32,
        0x0100_000c,
        0,
        2,
        libraries.len() as u32,
        commands.len() as u32,
        0,
        0,
    ] {
        out.extend(value.to_le_bytes());
    }
    out.extend(commands);
    out
}

/// A new folder under the build's temporary folder, empty.
pub fn folder(name: &str) -> PathBuf {
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("traits")
        .join(name);
    let _ = std::fs::remove_dir_all(&folder);
    std::fs::create_dir_all(&folder).expect("test folder");
    folder
}

pub fn write(folder: &Path, name: &str, bytes: &[u8]) -> PathBuf {
    let path = folder.join(name);
    std::fs::create_dir_all(path.parent().expect("parent")).expect("test folder");
    std::fs::write(&path, bytes).expect("test file");
    path
}

/// What the command prints for one criterion.
pub fn traits(path: &Path, criterion: &str) -> Value {
    let output = Command::new(env!("CARGO_BIN_EXE_zword"))
        .arg("traits")
        .arg(path)
        .args(["--only", criterion])
        .output()
        .expect("running zword traits");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).expect("JSON")
}

/// The names found, after making sure that the criterion really looked.
pub fn names(path: &Path, criterion: &str) -> Vec<String> {
    let report = traits(path, criterion);
    assert_eq!(report["checked"][0], criterion, "{report}");
    report["findings"]
        .as_array()
        .expect("findings")
        .iter()
        .map(|finding| {
            assert!(
                finding["evidence"]
                    .as_array()
                    .is_some_and(|e| !e.is_empty()),
                "a finding without evidence: {finding}"
            );
            finding["name"].as_str().expect("name").to_owned()
        })
        .collect()
}
