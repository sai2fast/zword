//! What a program is made with and what it relies on: engine, runtime, packer,
//! protection, installer, media interfaces. Each answer names the bytes, the
//! import or the neighbouring file it rests on.
//!
//! One criterion is one file under `src/traits/` and one line in
//! [`CRITERIA`]. A criterion only reads; it never runs the program. Three
//! outcomes stay apart in the report: checked (with or without a finding),
//! not applicable to this kind of input, and not checked with the reason. A
//! criterion that could not look must return an error, never an empty answer.

use std::cell::{OnceCell, RefCell};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use object::{BigEndian as BIG, Object as _, ObjectSymbol as _};
use serde::Serialize;

use crate::pe_header::{self, PeHeaderReport};
use crate::pe_metadata;

mod cpu_features;
mod graphics;

/// Every criterion, in the order of the report.
pub const CRITERIA: &[Criterion] = &[graphics::CRITERION, cpu_features::CRITERION];

/// Most file bytes one search reads.
const MAX_SCAN: u64 = 1 << 30;
/// Most import records read of one PE.
const MAX_IMPORTS: usize = 16_384;
/// Most export records read of one PE.
const MAX_EXPORTS: usize = 1 << 18;
/// What a page of ordinary imports says when there is nothing more to say than
/// that delay-loaded ones have a table of their own.
const DELAY_LOAD_APART: &str = "delay-load imports are outside this page's coverage";
/// Most entries looked at in a folder.
const MAX_ENTRIES: usize = 16_384;
/// Most entries looked at below a folder.
const MAX_TREE: usize = 1 << 18;
/// Most findings one criterion reports.
const MAX_FINDINGS: usize = 256;
/// Largest ELF or Mach-O file whose symbols are read.
const MAX_SYMBOL_FILE: u64 = 1 << 29;
const CHUNK: usize = 1 << 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Pe,
    Elf,
    MachO,
    Zip,
    Folder,
    Other,
}

/// How sure a finding is. `Observed`: the format or an import says so.
/// `Inferred`: a characteristic text or name, which another program could
/// carry too.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Certainty {
    Observed,
    Inferred,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Evidence {
    /// What was seen, in the words of the input.
    pub what: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file_offset: Option<u64>,
    /// The neighbouring file, when it was not seen in the input itself.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
}

impl Evidence {
    pub fn at(what: impl Into<String>, file_offset: u64) -> Self {
        Self {
            what: what.into(),
            file_offset: Some(file_offset),
            path: None,
        }
    }

    pub fn in_file(what: impl Into<String>, path: &Path) -> Self {
        Self {
            what: what.into(),
            file_offset: None,
            path: Some(path.display().to_string()),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Finding {
    /// Filled in by [`examine`].
    pub criterion: &'static str,
    pub name: String,
    pub certainty: Certainty,
    /// Further facts, such as a version. Null when there are none.
    #[serde(skip_serializing_if = "serde_json::Value::is_null")]
    pub facts: serde_json::Value,
    pub evidence: Vec<Evidence>,
}

impl Finding {
    pub fn observed(name: impl Into<String>, evidence: Vec<Evidence>) -> Self {
        Self {
            criterion: "",
            name: name.into(),
            certainty: Certainty::Observed,
            facts: serde_json::Value::Null,
            evidence,
        }
    }

    pub fn inferred(name: impl Into<String>, evidence: Vec<Evidence>) -> Self {
        Self {
            certainty: Certainty::Inferred,
            ..Self::observed(name, evidence)
        }
    }

    pub fn with(mut self, facts: serde_json::Value) -> Self {
        self.facts = facts;
        self
    }
}

pub struct Criterion {
    pub id: &'static str,
    /// One line for `--list`.
    pub title: &'static str,
    pub kinds: &'static [Kind],
    pub run: fn(&Subject) -> Result<Vec<Finding>>,
}

/// A library the loader is told to bring in, with the names taken from it
/// (none where the format does not tie a name to a library).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Library {
    pub name: String,
    pub file_offset: u64,
    pub delay: bool,
    pub functions: Vec<(String, u64)>,
}

/// The input, read lazily; what several criteria need is read once.
pub struct Subject {
    path: PathBuf,
    kind: Kind,
    size: u64,
    file: Option<RefCell<File>>,
    pe: OnceCell<Option<PeHeaderReport>>,
    libraries: OnceCell<std::result::Result<Vec<Library>, String>>,
}

impl Subject {
    pub fn open(path: &Path) -> Result<Self> {
        let metadata =
            std::fs::metadata(path).with_context(|| format!("opening {}", path.display()))?;
        if metadata.is_dir() {
            return Ok(Self::new(path, Kind::Folder, 0, None));
        }
        ensure!(metadata.is_file(), "{} is not a file", path.display());
        let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let mut head = Vec::new();
        (&mut file).take(64).read_to_end(&mut head)?;
        let kind = match head.get(..4) {
            Some([b'M', b'Z', ..]) => {
                let at = head.get(60..64).map(le32).map_or(u64::MAX, u64::from);
                let mut mark = [0; 4];
                let pe = at < metadata.len()
                    && file.seek(SeekFrom::Start(at)).is_ok()
                    && file.read_exact(&mut mark).is_ok()
                    && mark == *b"PE\0\0";
                if pe { Kind::Pe } else { Kind::Other }
            }
            Some(b"\x7fELF") => Kind::Elf,
            Some([0xcf | 0xce, 0xfa, 0xed, 0xfe]) => Kind::MachO,
            // A universal file holds a small number of slices; a Java class
            // has the same magic and a version of 45 or more there.
            Some([0xca, 0xfe, 0xba, 0xbe]) if head.get(4..8).is_some_and(|n| be32(n) < 40) => {
                Kind::MachO
            }
            Some(b"PK\x03\x04" | b"PK\x05\x06") => Kind::Zip,
            _ => Kind::Other,
        };
        Ok(Self::new(path, kind, metadata.len(), Some(file)))
    }

    fn new(path: &Path, kind: Kind, size: u64, file: Option<File>) -> Self {
        Self {
            path: path.to_owned(),
            kind,
            size,
            file: file.map(RefCell::new),
            pe: OnceCell::new(),
            libraries: OnceCell::new(),
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn kind(&self) -> Kind {
        self.kind
    }

    pub fn size(&self) -> u64 {
        self.size
    }

    /// Exactly `length` bytes at a file offset, or `None` past the end.
    pub fn bytes(&self, offset: u64, length: usize) -> Result<Option<Vec<u8>>> {
        let Some(file) = &self.file else {
            bail!("a folder has no bytes");
        };
        if offset
            .checked_add(length as u64)
            .is_none_or(|end| end > self.size)
        {
            return Ok(None);
        }
        let mut file = file.borrow_mut();
        file.seek(SeekFrom::Start(offset))?;
        let mut bytes = vec![0; length];
        file.read_exact(&mut bytes)?;
        Ok(Some(bytes))
    }

    /// The first file offset of each needle, in one pass over the file.
    /// A file over the scan limit is an error unless every needle was found
    /// before it: an unread rest is not an absence.
    pub fn find(&self, needles: &[&[u8]]) -> Result<Vec<Option<u64>>> {
        self.find_in(0, self.size, needles)
    }

    /// As [`Subject::find`] within the file range `start..end`.
    pub fn find_in(&self, start: u64, end: u64, needles: &[&[u8]]) -> Result<Vec<Option<u64>>> {
        ensure!(
            needles.iter().all(|needle| !needle.is_empty()),
            "empty needle"
        );
        let end = end.min(self.size);
        let longest = needles.iter().map(|needle| needle.len()).max().unwrap_or(1);
        let mut by_first: Vec<Vec<usize>> = vec![Vec::new(); 256];
        for (index, needle) in needles.iter().enumerate() {
            by_first[usize::from(needle[0])].push(index);
        }
        let mut found = vec![None; needles.len()];
        let mut missing = needles.len();
        let mut at = start;
        while at < end && missing > 0 {
            ensure!(
                at - start < MAX_SCAN,
                "searched the first {MAX_SCAN} bytes of {}",
                end - start
            );
            // Neighbouring chunks overlap, so no hit is lost at a border.
            let length = usize::try_from(end - at)
                .unwrap_or(usize::MAX)
                .min(CHUNK + longest - 1);
            let Some(chunk) = self.bytes(at, length)? else {
                bail!("the file became shorter while it was read");
            };
            for (position, byte) in chunk.iter().enumerate().take(CHUNK) {
                for &index in &by_first[usize::from(*byte)] {
                    if found[index].is_none() && chunk[position..].starts_with(needles[index]) {
                        found[index] = Some(at + position as u64);
                        missing -= 1;
                    }
                }
            }
            at += CHUNK as u64;
        }
        Ok(found)
    }

    /// The PE headers, or `None` for any other kind.
    pub fn pe(&self) -> Result<Option<&PeHeaderReport>> {
        if self.kind != Kind::Pe {
            return Ok(None);
        }
        if self.pe.get().is_none() {
            let report = pe_header::read_light(&self.path)?;
            let _ = self.pe.set(Some(report));
        }
        Ok(self.pe.get().and_then(Option::as_ref))
    }

    /// The libraries the loader brings in, delay-loaded ones included. An
    /// import table that cannot be read in full is an error.
    pub fn libraries(&self) -> Result<&[Library]> {
        let read = self.libraries.get_or_init(|| {
            match self.kind {
                Kind::Pe => self.pe_libraries(),
                Kind::Elf => self.elf_libraries(),
                Kind::MachO => self.macho_libraries(),
                _ => Ok(Vec::new()),
            }
            .map_err(|error| format!("{error:#}"))
        });
        match read {
            Ok(libraries) => Ok(libraries),
            Err(message) => bail!("{message}"),
        }
    }

    /// Whether an import of this function (ignoring case) exists, and where.
    pub fn imports(&self, function: &str) -> Result<Option<(&Library, u64)>> {
        Ok(self.libraries()?.iter().find_map(|library| {
            library
                .functions
                .iter()
                .find(|(name, _)| name.eq_ignore_ascii_case(function))
                .map(|(_, offset)| (library, *offset))
        }))
    }

    /// The names a PE exports, with the file offset of each name. A table
    /// that cannot be read in full is an error.
    pub fn exports(&self) -> Result<Vec<(String, u64)>> {
        let mut names = Vec::new();
        let mut offset = (self.kind == Kind::Pe).then_some(0);
        while let Some(at) = offset {
            ensure!(at < MAX_EXPORTS, "more than {MAX_EXPORTS} exports");
            let page = pe_metadata::read_exports(&self.path, at, pe_metadata::MAX_PAGE)?;
            whole(page.status, page.diagnostic.as_deref(), "export table")?;
            names.extend(
                page.records
                    .into_iter()
                    .filter_map(|record| record.name)
                    .map(|name| (name.text, name.file_offset)),
            );
            offset = page.next_offset;
        }
        Ok(names)
    }

    /// The entries of the folder the input is in (or is), sorted by name.
    pub fn neighbours(&self) -> Result<Vec<PathBuf>> {
        let folder = if self.kind == Kind::Folder {
            self.path.as_path()
        } else {
            match self.path.parent() {
                Some(parent) if !parent.as_os_str().is_empty() => parent,
                _ => Path::new("."),
            }
        };
        entries(folder)
    }

    /// Every entry below the input folder, or the entries beside an input
    /// file. Links are listed and not followed.
    pub fn around(&self) -> Result<Vec<PathBuf>> {
        if self.kind != Kind::Folder {
            return self.neighbours();
        }
        let mut found = entries(&self.path)?;
        let mut at = 0;
        while let Some(path) = found.get(at) {
            let kind = std::fs::symlink_metadata(path)
                .with_context(|| format!("reading {}", path.display()))?;
            if kind.is_dir() {
                let below = entries(path)?;
                found.extend(below);
                ensure!(found.len() <= MAX_TREE, "more than {MAX_TREE} entries");
            }
            at += 1;
        }
        Ok(found)
    }

    fn pe_libraries(&self) -> Result<Vec<Library>> {
        let mut libraries: Vec<Library> = Vec::new();
        let mut add =
            |name: pe_metadata::PeString, delay, function: Option<pe_metadata::PeString>| {
                let place = libraries
                    .iter()
                    .position(|library| {
                        library.file_offset == name.file_offset && library.delay == delay
                    })
                    .unwrap_or_else(|| {
                        libraries.push(Library {
                            name: name.text,
                            file_offset: name.file_offset,
                            delay,
                            functions: Vec::new(),
                        });
                        libraries.len() - 1
                    });
                if let Some(function) = function {
                    libraries[place]
                        .functions
                        .push((function.text, function.file_offset));
                }
            };
        let mut offset = Some(0);
        while let Some(at) = offset {
            ensure!(at < MAX_IMPORTS, "more than {MAX_IMPORTS} imports");
            let page = pe_metadata::read_imports(&self.path, at, pe_metadata::MAX_PAGE)?;
            // The page says so of every image with delay-load imports. They
            // are read below.
            if page.diagnostic.as_deref() != Some(DELAY_LOAD_APART) {
                whole(page.status, page.diagnostic.as_deref(), "import table")?;
            }
            for record in page.records {
                add(record.library, false, record.name);
            }
            offset = page.next_offset;
        }
        let mut offset = Some(0);
        while let Some(at) = offset {
            ensure!(
                at < MAX_IMPORTS,
                "more than {MAX_IMPORTS} delay-load imports"
            );
            let page = pe_metadata::delay_imports(&self.path, at, pe_metadata::MAX_PAGE)?;
            whole(page.status, page.diagnostic.as_deref(), "delay-load table")?;
            for record in page.records {
                add(record.library, true, record.name);
            }
            offset = page.next_offset;
        }
        Ok(libraries)
    }

    /// `DT_NEEDED` through the program headers, so a file without section
    /// headers is read too.
    fn elf_libraries(&self) -> Result<Vec<Library>> {
        let head = self.need(0, 52, "ELF header")?;
        let wide = head[4] == 2;
        let big = head[5] == 2;
        let half = |b: &[u8], at: usize| {
            let v = [b[at], b[at + 1]];
            if big {
                u16::from_be_bytes(v)
            } else {
                u16::from_le_bytes(v)
            }
        };
        let word = |b: &[u8], at: usize| -> u64 {
            if wide {
                let v: [u8; 8] = b[at..at + 8].try_into().unwrap_or_default();
                if big {
                    u64::from_be_bytes(v)
                } else {
                    u64::from_le_bytes(v)
                }
            } else {
                u64::from(if big {
                    be32(&b[at..at + 4])
                } else {
                    le32(&b[at..at + 4])
                })
            }
        };
        let head = if wide {
            self.need(0, 64, "ELF header")?
        } else {
            head
        };
        let (table, size, count) = if wide {
            (word(&head, 32), half(&head, 54), half(&head, 56))
        } else {
            (word(&head, 28), half(&head, 42), half(&head, 44))
        };
        if count == 0 {
            return Ok(Vec::new());
        }
        ensure!(
            usize::from(size) >= if wide { 56 } else { 32 },
            "ELF program header size {size}"
        );
        let raw = self.need(
            table,
            usize::from(size) * usize::from(count),
            "ELF program headers",
        )?;
        let mut loads = Vec::new();
        let mut dynamic = None;
        for entry in raw.chunks_exact(usize::from(size)) {
            let kind = if big { be32(entry) } else { le32(entry) };
            let (offset, address, length) = if wide {
                (word(entry, 8), word(entry, 16), word(entry, 32))
            } else {
                (word(entry, 4), word(entry, 8), word(entry, 16))
            };
            match kind {
                1 => loads.push((offset, address, length)),
                2 => dynamic = Some((offset, length)),
                _ => {}
            }
        }
        let Some((offset, length)) = dynamic else {
            return Ok(Vec::new());
        };
        ensure!(length <= 1 << 20, "ELF dynamic table of {length} bytes");
        let raw = self.need(offset, length as usize, "ELF dynamic table")?;
        let step = if wide { 8 } else { 4 };
        let mut names = Vec::new();
        let mut strings = None;
        for entry in raw.chunks_exact(2 * step) {
            match word(entry, 0) {
                0 => break,
                1 => names.push(word(entry, step)),
                5 => strings = Some(word(entry, step)),
                _ => {}
            }
        }
        if names.is_empty() {
            return Ok(Vec::new());
        }
        let strings = strings.context("ELF: DT_NEEDED without DT_STRTAB")?;
        let base = loads
            .iter()
            .find(|(_, address, length)| {
                (*address..address.saturating_add(*length)).contains(&strings)
            })
            .and_then(|(offset, address, _)| offset.checked_add(strings - address))
            .context("ELF: the dynamic strings are not in the file")?;
        names
            .into_iter()
            .map(|name| {
                let at = base.checked_add(name).context("ELF: string offset")?;
                Ok(Library {
                    name: self.text(at, 4096)?,
                    file_offset: at,
                    delay: false,
                    functions: Vec::new(),
                })
            })
            .collect()
    }

    /// The load commands that name a library, of every slice.
    fn macho_libraries(&self) -> Result<Vec<Library>> {
        let head = self.need(0, 8, "Mach-O header")?;
        let mut slices = vec![0];
        if head[..4] == [0xca, 0xfe, 0xba, 0xbe] {
            let count = be32(&head[4..]) as usize;
            slices = self
                .need(8, count * 20, "universal header")?
                .chunks_exact(20)
                .map(|entry| u64::from(be32(&entry[8..])))
                .collect();
        }
        let mut libraries: Vec<Library> = Vec::new();
        for slice in slices {
            let head = self.need(slice, 32, "Mach-O header")?;
            let start = match le32(&head) {
                0xfeed_facf => 32,
                0xfeed_face => 28,
                other => bail!("Mach-O slice at {slice:#x} has magic {other:#x}"),
            };
            let (count, size) = (le32(&head[16..]), le32(&head[20..]) as usize);
            ensure!(size <= 16 << 20, "Mach-O load commands of {size} bytes");
            let commands = self.need(slice + start, size, "Mach-O load commands")?;
            let mut at = 0;
            for _ in 0..count {
                let head = commands.get(at..at + 8).context("Mach-O load command")?;
                let (command, length) = (le32(head), le32(&head[4..]) as usize);
                ensure!(length >= 8, "Mach-O load command of {length} bytes");
                let body = commands
                    .get(at..at + length)
                    .context("Mach-O load command")?;
                // LC_LOAD_DYLIB, _WEAK_DYLIB, LC_REEXPORT_DYLIB, LC_LAZY_LOAD_DYLIB
                if matches!(command, 0xc | 0x8000_0018 | 0x8000_001f | 0x20) {
                    let place = body.get(8..12).map(le32).context("Mach-O library name")? as usize;
                    let text = body.get(place..).context("Mach-O library name")?;
                    let text = text.split(|byte| *byte == 0).next().unwrap_or_default();
                    let name = String::from_utf8_lossy(text).into_owned();
                    if !libraries.iter().any(|library| library.name == name) {
                        libraries.push(Library {
                            name,
                            file_offset: slice + start + (at + place) as u64,
                            delay: false,
                            functions: Vec::new(),
                        });
                    }
                }
                at += length;
            }
        }
        Ok(libraries)
    }

    /// The symbols an ELF or Mach-O program takes from other files, with the
    /// file offset of each name. Mach-O names keep their leading underscore.
    pub fn undefined_symbols(&self) -> Result<Vec<(String, u64)>> {
        if !matches!(self.kind, Kind::Elf | Kind::MachO) {
            return Ok(Vec::new());
        }
        ensure!(
            self.size <= MAX_SYMBOL_FILE,
            "symbols of a file of {} bytes",
            self.size
        );
        let data = self.need(0, self.size as usize, "file")?;
        let mut slices = vec![(0, data.len())];
        if data.starts_with(&[0xca, 0xfe, 0xba, 0xbe]) {
            slices = object::read::macho::MachOFatFile32::parse(&*data)?
                .arches()
                .iter()
                .map(|arch| (arch.offset.get(BIG) as usize, arch.size.get(BIG) as usize))
                .collect();
        }
        let mut names: Vec<(String, u64)> = Vec::new();
        for (start, length) in slices {
            let slice = start
                .checked_add(length)
                .and_then(|end| data.get(start..end))
                .context("a slice reaches past the end of the file")?;
            let file = object::File::parse(slice)?;
            let elf = self.kind == Kind::Elf;
            if elf && file.sections().next().is_none() {
                bail!("ELF without section headers: its symbols were not read");
            }
            let symbols = if elf {
                file.dynamic_symbols()
            } else {
                file.symbols()
            };
            for symbol in symbols.filter(|symbol| symbol.is_undefined()) {
                let name = symbol.name_bytes()?;
                // The name is a part of `data`, so its place is its offset.
                let at = (name.as_ptr() as usize).saturating_sub(data.as_ptr() as usize);
                names.push((String::from_utf8_lossy(name).into_owned(), at as u64));
            }
        }
        Ok(names)
    }

    /// Bytes a format promises; missing ones are an error.
    pub fn need(&self, offset: u64, length: usize, what: &str) -> Result<Vec<u8>> {
        self.bytes(offset, length)?
            .with_context(|| format!("{what} at {offset:#x} reaches past the end of the file"))
    }

    /// The zero-terminated text at a file offset.
    pub fn text(&self, offset: u64, limit: usize) -> Result<String> {
        let room = usize::try_from(self.size.saturating_sub(offset)).unwrap_or(usize::MAX);
        let bytes = self.need(offset, limit.min(room), "text")?;
        let end = bytes
            .iter()
            .position(|byte| *byte == 0)
            .with_context(|| format!("text at {offset:#x} has no end"))?;
        Ok(String::from_utf8_lossy(&bytes[..end]).into_owned())
    }
}

/// The entries of a folder, sorted by name.
pub fn entries(folder: &Path) -> Result<Vec<PathBuf>> {
    let mut paths = Vec::new();
    for entry in
        std::fs::read_dir(folder).with_context(|| format!("listing {}", folder.display()))?
    {
        ensure!(paths.len() < MAX_ENTRIES, "more than {MAX_ENTRIES} entries");
        paths.push(entry?.path());
    }
    paths.sort();
    Ok(paths)
}

/// The last component of a library name without its folder, in lower case.
pub fn base_name(name: &str) -> String {
    name.rsplit(['/', '\\'])
        .next()
        .unwrap_or(name)
        .to_ascii_lowercase()
}

fn whole(status: &str, diagnostic: Option<&str>, what: &str) -> Result<()> {
    if !matches!(status, "complete" | "ok" | "absent") {
        bail!("{what}: {status}: {}", diagnostic.unwrap_or("no detail"));
    }
    Ok(())
}

fn le32(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn be32(bytes: &[u8]) -> u32 {
    u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

#[derive(Debug, Serialize)]
pub struct Unchecked {
    pub criterion: &'static str,
    pub reason: String,
}

#[derive(Debug, Serialize)]
pub struct Report {
    pub path: String,
    pub kind: Kind,
    pub file_size: u64,
    pub findings: Vec<Finding>,
    pub checked: Vec<&'static str>,
    pub not_applicable: Vec<&'static str>,
    pub not_checked: Vec<Unchecked>,
}

/// Run every criterion, or those named in `only`, over one file or folder.
pub fn examine(path: &Path, only: &[String]) -> Result<Report> {
    if let Some(unknown) = only.iter().find(|name| {
        !CRITERIA
            .iter()
            .any(|criterion| criterion.id == name.as_str())
    }) {
        bail!("no criterion named {unknown:?}; `zword traits --list` names them");
    }
    let subject = Subject::open(path)?;
    let mut report = Report {
        path: path.display().to_string(),
        kind: subject.kind(),
        file_size: subject.size(),
        findings: Vec::new(),
        checked: Vec::new(),
        not_applicable: Vec::new(),
        not_checked: Vec::new(),
    };
    for criterion in CRITERIA {
        if !only.is_empty() && !only.iter().any(|name| name == criterion.id) {
            continue;
        }
        if !criterion.kinds.contains(&subject.kind()) {
            report.not_applicable.push(criterion.id);
            continue;
        }
        match (criterion.run)(&subject) {
            Ok(findings) if findings.len() > MAX_FINDINGS => report.not_checked.push(Unchecked {
                criterion: criterion.id,
                reason: format!("more than {MAX_FINDINGS} findings"),
            }),
            Ok(findings) => {
                report.checked.push(criterion.id);
                report
                    .findings
                    .extend(findings.into_iter().map(|finding| Finding {
                        criterion: criterion.id,
                        ..finding
                    }));
            }
            Err(error) => report.not_checked.push(Unchecked {
                criterion: criterion.id,
                reason: format!("{error:#}"),
            }),
        }
    }
    Ok(report)
}
