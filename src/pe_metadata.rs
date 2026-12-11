use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Seek},
    path::Path,
};

use crate::image::input::ImageInput;

pub const MAX_PAGE: usize = 256;
const MAX_NAME: usize = 1024;
const MAX_IMPORT_ENTRIES: usize = 262_144;
const MAX_EXPORT_NAMES: usize = 262_144;
const MAX_EXPORT_SCAN: usize = 16_384;

#[derive(Serialize)]
pub struct PePage<T> {
    pub status: &'static str,
    pub offset: usize,
    pub limit: usize,
    pub next_offset: Option<usize>,
    pub records: Vec<T>,
    pub diagnostic: Option<String>,
}

pub type PeImportPage = PePage<PeImport>;
pub type PeDelayImportPage = PePage<PeDelayImport>;
pub type PeExportPage = PePage<PeExport>;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeString {
    pub text: String,
    pub file_offset: u64,
}

/// The import slots an image's import table names, by preferred address. A
/// table that was only read in part keeps the rows it has and records why it
/// stopped, so the calls those rows name are still named.
#[derive(Clone, Debug, Default)]
pub(crate) struct PeImportIndex {
    pub slots: BTreeMap<u64, PeImportTarget>,
    pub warning: Option<String>,
}

impl PeImportIndex {
    pub(crate) fn new() -> Self {
        Self::default()
    }
}

impl std::ops::Deref for PeImportIndex {
    type Target = BTreeMap<u64, PeImportTarget>;

    fn deref(&self) -> &Self::Target {
        &self.slots
    }
}

impl std::ops::DerefMut for PeImportIndex {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.slots
    }
}

impl<'a> IntoIterator for &'a PeImportIndex {
    type Item = (&'a u64, &'a PeImportTarget);
    type IntoIter = std::collections::btree_map::Iter<'a, u64, PeImportTarget>;

    fn into_iter(self) -> Self::IntoIter {
        self.slots.iter()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PeImportTable {
    Ordinary,
    DelayLoad,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PeImportTarget {
    pub slot_address: u64,
    pub iat_file_offset: u64,
    pub descriptor_file_offset: u64,
    pub lookup_file_offset: u64,
    pub library: PeString,
    pub name: Option<PeString>,
    pub ordinal: Option<u16>,
    pub table: PeImportTable,
}

#[derive(Serialize)]
pub struct PeImport {
    pub library: PeString,
    pub descriptor_file_offset: u64,
    pub lookup_rva: u32,
    pub lookup_file_offset: u64,
    pub lookup_value: u64,
    pub iat_rva: u32,
    pub iat_file_offset: u64,
    pub ordinal: Option<u16>,
    pub hint: Option<u16>,
    pub name: Option<PeString>,
}

#[derive(Serialize)]
pub struct PeDelayImport {
    pub library: PeString,
    pub descriptor_rva: u32,
    pub descriptor_file_offset: u64,
    pub attributes: u32,
    pub timestamp: u32,
    pub module_handle_rva: u32,
    pub module_handle_file_offset: Option<u64>,
    pub lookup_rva: u32,
    pub lookup_file_offset: u64,
    pub lookup_value: u64,
    pub iat_rva: u32,
    pub iat_file_offset: u64,
    pub iat_value: u64,
    pub bound: Option<PeDelayThunk>,
    pub unload: Option<PeDelayThunk>,
    pub ordinal: Option<u16>,
    pub hint: Option<u16>,
    pub hint_file_offset: Option<u64>,
    pub name: Option<PeString>,
}

#[derive(Serialize)]
pub struct PeDelayThunk {
    pub rva: u32,
    pub file_offset: u64,
    /// The original pointer-sized value in the file.
    pub thunk_value: u64,
}

#[derive(Serialize)]
pub struct PeExport {
    pub directory_file_offset: u64,
    pub ordinal: u32,
    pub address_table_file_offset: u64,
    pub name_pointer_file_offset: Option<u64>,
    pub name_ordinal_file_offset: Option<u64>,
    pub name: Option<PeString>,
    pub target_rva: u32,
    pub target_file_offset: Option<u64>,
    pub forwarder: Option<PeString>,
}

#[derive(Clone, Copy, Default)]
struct Directory {
    rva: u32,
    size: u32,
}

impl Directory {
    fn present(self) -> bool {
        self.rva != 0 || self.size != 0
    }
}

struct Mapping {
    rva: u64,
    virtual_end: u64,
    file_start: u64,
    raw_size: u64,
}

/// Reads of the PE file through a few cached 4 KiB pages. The metadata
/// scans jump between descriptor tables, name strings and thunk tables; a
/// 64 KiB `BufReader` refilled on every jump read (and copied) 64 KiB each
/// time, 12% of a cold one-call answer on shell32
/// (benchmarks/results/speed-batch11-floor).
struct PageReader {
    file: ImageInput,
    file_len: u64,
    /// Most recently used last.
    pages: Vec<(u64, Vec<u8>)>,
}

impl PageReader {
    const PAGE: u64 = 4096;
    const PAGES: usize = 16;

    fn page(&mut self, start: u64) -> Result<&[u8]> {
        if let Some(index) = self.pages.iter().position(|(at, _)| *at == start) {
            let hit = self.pages.remove(index);
            self.pages.push(hit);
        } else {
            let size = Self::PAGE.min(self.file_len.saturating_sub(start)) as usize;
            let mut bytes = vec![0; size];
            self.file.seek(std::io::SeekFrom::Start(start))?;
            self.file.read_exact(&mut bytes)?;
            if self.pages.len() >= Self::PAGES {
                self.pages.remove(0);
            }
            self.pages.push((start, bytes));
        }
        Ok(&self.pages.last().expect("page just cached").1)
    }

    /// The bytes at `offset`, which the caller has checked lie in the file.
    fn read_at(&mut self, mut offset: u64, mut buffer: &mut [u8]) -> Result<()> {
        while !buffer.is_empty() {
            let start = offset - offset % Self::PAGE;
            let page = self.page(start)?;
            let from = (offset - start) as usize;
            let count = buffer.len().min(page.len().saturating_sub(from));
            ensure!(count > 0, "PE byte range exceeds file");
            buffer[..count].copy_from_slice(&page[from..from + count]);
            buffer = &mut buffer[count..];
            offset += count as u64;
        }
        Ok(())
    }

    /// Bytes from `offset` up to and including the first zero, at most
    /// `limit` bytes and not past the end of the file.
    fn read_until_zero(&mut self, mut offset: u64, limit: u64, text: &mut Vec<u8>) -> Result<()> {
        let end = offset.saturating_add(limit).min(self.file_len);
        while offset < end {
            let start = offset - offset % Self::PAGE;
            let page = self.page(start)?;
            let from = (offset - start) as usize;
            let to = page.len().min((end - start) as usize);
            if from >= to {
                break;
            }
            let chunk = &page[from..to];
            if let Some(zero) = chunk.iter().position(|&byte| byte == 0) {
                text.extend_from_slice(&chunk[..=zero]);
                return Ok(());
            }
            text.extend_from_slice(chunk);
            offset += chunk.len() as u64;
        }
        Ok(())
    }
}

struct Pe {
    file: PageReader,
    file_len: u64,
    mappings: Vec<Mapping>,
    directories: [Directory; 14],
    thunk_size: u32,
    image_base: u64,
}

fn word(data: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes(data[offset..offset + 2].try_into().unwrap())
}

fn dword(data: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap())
}

impl Pe {
    fn parse(mut file: ImageInput) -> Result<Option<Self>> {
        file.rewind()?;
        let mut pe = Self {
            file_len: file.len()?,
            file: PageReader {
                file_len: file.len()?,
                file,
                pages: Vec::new(),
            },
            mappings: Vec::new(),
            directories: [Directory::default(); 14],
            thunk_size: 0,
            image_base: 0,
        };
        if pe.file_len < 2 || pe.read::<2>(0)? != *b"MZ" {
            return Ok(None);
        }
        let dos = pe.read::<64>(0)?;
        let offset = u64::from(dword(&dos, 60));
        ensure!(offset >= 64, "invalid PE header offset");
        let header = pe.read::<24>(offset)?;
        if header[..4] != *b"PE\0\0" {
            return Ok(None);
        }
        let sections = u64::from(word(&header, 6));
        ensure!(sections <= 96, "PE exceeds Windows section count limit");
        let optional_size = usize::from(word(&header, 20));
        let optional_start = offset + 24;
        ensure!(optional_size >= 2, "missing PE optional header");
        let magic = word(&pe.read::<2>(optional_start)?, 0);
        let directories = match magic {
            0x10b => 96,
            0x20b => 112,
            _ => return Ok(None),
        };
        pe.thunk_size = if magic == 0x10b { 4 } else { 8 };
        ensure!(optional_size >= directories, "truncated PE optional header");
        let mut optional = vec![0; optional_size];
        pe.read_into(optional_start, &mut optional)?;
        pe.image_base = if magic == 0x20b {
            u64::from_le_bytes(optional[24..32].try_into()?)
        } else {
            u64::from(dword(&optional, 28))
        };
        let count = dword(&optional, directories - 4) as usize;
        ensure!(
            count <= (optional_size - directories) / 8,
            "truncated PE data directories"
        );
        for (index, dir) in pe.directories.iter_mut().take(count).enumerate() {
            let entry = directories + index * 8;
            *dir = Directory {
                rva: dword(&optional, entry),
                size: dword(&optional, entry + 4),
            };
        }
        let section_table = optional_start + optional_size as u64;
        let header_size = u64::from(dword(&optional, 60));
        ensure!(
            section_table + sections * 40 <= header_size && header_size <= pe.file_len,
            "invalid PE header extent"
        );
        pe.mappings.push(Mapping {
            rva: 0,
            virtual_end: header_size,
            file_start: 0,
            raw_size: header_size,
        });
        for index in 0..sections {
            let section = pe.read::<40>(section_table + index * 40)?;
            let virtual_size = u64::from(dword(&section, 8));
            let rva = u64::from(dword(&section, 12));
            let raw_size = u64::from(dword(&section, 16));
            let file_start = u64::from(dword(&section, 20));
            let size = virtual_size.max(raw_size);
            if size == 0 {
                continue;
            }
            ensure!(rva + size <= 1 << 32, "PE section RVA overflow");
            ensure!(
                raw_size == 0 || file_start + raw_size <= pe.file_len,
                "PE section raw extent exceeds file"
            );
            pe.mappings.push(Mapping {
                rva,
                virtual_end: rva + size,
                file_start,
                raw_size,
            });
        }
        pe.mappings.sort_unstable_by_key(|map| map.rva);
        ensure!(
            pe.mappings
                .windows(2)
                .all(|pair| pair[0].virtual_end <= pair[1].rva),
            "overlapping PE virtual mappings"
        );
        let mut raw: Vec<_> = pe.mappings.iter().filter(|map| map.raw_size > 0).collect();
        raw.sort_unstable_by_key(|map| map.file_start);
        ensure!(
            raw.windows(2)
                .all(|pair| pair[0].file_start + pair[0].raw_size <= pair[1].file_start),
            "overlapping PE file mappings"
        );
        Ok(Some(pe))
    }

    fn read_into(&mut self, offset: u64, buffer: &mut [u8]) -> Result<()> {
        ensure!(
            offset <= self.file_len && buffer.len() as u64 <= self.file_len - offset,
            "PE byte range exceeds file"
        );
        self.file.read_at(offset, buffer)
    }

    fn read<const N: usize>(&mut self, offset: u64) -> Result<[u8; N]> {
        let mut bytes = [0; N];
        self.read_into(offset, &mut bytes)?;
        Ok(bytes)
    }

    fn mapped(&self, rva: u32) -> Option<(u64, u64)> {
        let rva = u64::from(rva);
        let index = self.mappings.partition_point(|map| map.rva <= rva);
        let map = &self.mappings[index.checked_sub(1)?];
        let delta = rva - map.rva;
        (delta < map.raw_size).then(|| (map.file_start + delta, map.raw_size - delta))
    }

    fn map(&self, rva: u32, size: u64) -> Result<u64> {
        ensure!(rva != 0, "missing PE metadata RVA");
        let (offset, available) = self.mapped(rva).context("unmapped PE metadata RVA")?;
        ensure!(
            size <= available,
            "PE metadata range exceeds file-backed mapping"
        );
        Ok(offset)
    }

    fn string(&mut self, rva: u32, maximum: u64) -> Result<PeString> {
        let file_offset = self.map(rva, 1)?;
        let bytes = self
            .mapped(rva)
            .unwrap()
            .1
            .min(maximum)
            .min(MAX_NAME as u64) as usize;
        let mut text = Vec::new();
        self.file
            .read_until_zero(file_offset, bytes as u64, &mut text)?;
        ensure!(
            text.pop() == Some(0) && !text.is_empty(),
            "invalid or overlong PE string"
        );
        ensure!(text.is_ascii(), "non-ASCII PE metadata string");
        Ok(PeString {
            text: String::from_utf8(text)?,
            file_offset,
        })
    }

    fn thunk(&mut self, offset: u64) -> Result<u64> {
        if self.thunk_size == 4 {
            Ok(u64::from(dword(&self.read::<4>(offset)?, 0)))
        } else {
            Ok(u64::from_le_bytes(self.read::<8>(offset)?))
        }
    }
}

impl<T> PePage<T> {
    fn new(offset: usize, limit: usize) -> Self {
        Self {
            status: "complete",
            offset,
            limit,
            next_offset: None,
            records: Vec::new(),
            diagnostic: None,
        }
    }

    fn partial(&mut self, message: &str) {
        self.status = "partial";
        self.diagnostic = Some(match self.diagnostic.take() {
            Some(previous) => format!("{previous}; {message}"),
            None => message.to_owned(),
        });
    }
}

fn read_page<T>(
    path: &Path,
    offset: usize,
    limit: usize,
    scan: impl FnOnce(&mut Pe, &mut PePage<T>) -> Result<()>,
) -> Result<PePage<T>> {
    ensure!(
        (1..=MAX_PAGE).contains(&limit),
        "PE page limit must be in 1..={MAX_PAGE}"
    );
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    read_page_from_file(file, offset, limit, scan)
}

fn read_page_from_file<T>(
    file: File,
    offset: usize,
    limit: usize,
    scan: impl FnOnce(&mut Pe, &mut PePage<T>) -> Result<()>,
) -> Result<PePage<T>> {
    ensure!(
        (1..=MAX_PAGE).contains(&limit),
        "PE page limit must be in 1..={MAX_PAGE}"
    );
    let mut page = PePage::new(offset, limit);
    let result = match Pe::parse(file.into()) {
        Ok(Some(mut pe)) => scan(&mut pe, &mut page),
        Ok(None) => {
            page.status = "unsupported";
            page.diagnostic = Some("expected a PE32 or PE32+ image".into());
            Ok(())
        }
        Err(error) => Err(error),
    };
    if let Err(error) = result {
        page.status = if error.downcast_ref::<std::io::Error>().is_some() {
            "failed"
        } else if page.records.is_empty() {
            "malformed"
        } else {
            "partial"
        };
        page.next_offset = None;
        page.diagnostic = Some(format!("{error:#}"));
    }
    Ok(page)
}

pub fn delay_imports(path: &Path, offset: usize, limit: usize) -> Result<PeDelayImportPage> {
    read_page(path, offset, limit, scan_delay_imports)
}

pub fn delay_imports_from_file(
    file: File,
    offset: usize,
    limit: usize,
) -> Result<PeDelayImportPage> {
    read_page_from_file(file, offset, limit, scan_delay_imports)
}

struct DelayTable {
    rva: u32,
    start: u64,
    available: u64,
}

impl DelayTable {
    fn open(pe: &Pe, rva: u32) -> Result<Self> {
        let start = pe.map(rva, u64::from(pe.thunk_size))?;
        let (_, available) = pe.mapped(rva).unwrap();
        Ok(Self {
            rva,
            start,
            available,
        })
    }

    fn row(&self, pe: &mut Pe, delta: u32) -> Result<PeDelayThunk> {
        ensure!(
            u64::from(delta) + u64::from(pe.thunk_size) <= self.available,
            "PE delay import thunk exceeds its file-backed table mapping"
        );
        let rva = self
            .rva
            .checked_add(delta)
            .context("PE delay import thunk RVA overflow")?;
        let file_offset = self.start + u64::from(delta);
        Ok(PeDelayThunk {
            rva,
            file_offset,
            thunk_value: pe.thunk(file_offset)?,
        })
    }
}

fn delay_rva(value: u64, image_base: u64) -> Result<u32> {
    if value == 0 {
        return Ok(0);
    }
    let rva = value
        .checked_sub(image_base)
        .filter(|&rva| rva != 0)
        .context("PE delay import address does not refer to this image")?;
    u32::try_from(rva).context("PE delay import RVA overflow")
}

fn scan_delay_imports(pe: &mut Pe, page: &mut PeDelayImportPage) -> Result<()> {
    scan_delay_import_rows(pe, page, MAX_IMPORT_ENTRIES)
}

fn scan_delay_import_rows(
    pe: &mut Pe,
    page: &mut PeDelayImportPage,
    max_work: usize,
) -> Result<()> {
    const DESCRIPTOR_BYTES: u32 = 32;
    const ADDRESS_IS_RVA: u32 = 1;
    let dir = pe.directories[13];
    if !dir.present() {
        return Ok(());
    }
    let start = pe.map(dir.rva, u64::from(dir.size))?;
    let step = u64::from(pe.thunk_size);
    let ordinal_flag = 1_u64 << (pe.thunk_size * 8 - 1);
    let mut cursor = 0;
    let mut work = 0;
    for index in 0..dir.size / DESCRIPTOR_BYTES {
        work += 1;
        if work > max_work {
            page.partial("PE delay import scan limit reached");
            return Ok(());
        }
        let delta = index * DESCRIPTOR_BYTES;
        let descriptor_rva = dir
            .rva
            .checked_add(delta)
            .context("PE delay descriptor RVA overflow")?;
        let descriptor_file_offset = start + u64::from(delta);
        let entry = pe.read::<32>(descriptor_file_offset)?;
        if entry == [0; 32] {
            return Ok(());
        }
        let attributes = dword(&entry, 0);
        ensure!(
            attributes & !ADDRESS_IS_RVA == 0,
            "reserved PE delay import attributes are set"
        );
        let legacy = attributes == 0;
        ensure!(
            !legacy || pe.thunk_size == 4,
            "legacy VA-based delay imports require PE32"
        );
        let image_base = if legacy { pe.image_base } else { 0 };
        let rva = |field| delay_rva(u64::from(dword(&entry, field)), image_base);
        let library = pe.string(rva(4)?, u64::MAX)?;
        let module_handle_rva = rva(8)?;
        let handle = u64::from(module_handle_rva);
        ensure!(
            handle != 0
                && pe.mappings.iter().any(|mapping| {
                    mapping.rva <= handle && handle + step <= mapping.virtual_end
                }),
            "unmapped PE delay import module handle"
        );
        let module_handle_file_offset = pe.map(module_handle_rva, step).ok();
        let iat = DelayTable::open(pe, rva(12)?).context("PE delay import IAT")?;
        let lookup = DelayTable::open(pe, rva(16)?).context("PE delay import name table")?;
        let optional = |field| -> Result<Option<DelayTable>> {
            let address = rva(field)?;
            (address != 0)
                .then(|| DelayTable::open(pe, address))
                .transpose()
        };
        let bound = optional(20).context("PE delay import bound table")?;
        let unload = optional(24).context("PE delay import unload table")?;
        let timestamp = dword(&entry, 28);

        for index in 0_u32.. {
            work += 1;
            if work > max_work {
                page.partial("PE delay import scan limit reached");
                return Ok(());
            }
            let delta = index
                .checked_mul(pe.thunk_size)
                .context("PE delay import index overflow")?;
            let lookup_row = lookup.row(pe, delta)?;
            let iat_row = iat.row(pe, delta)?;
            let bound_row = bound
                .as_ref()
                .map(|table| table.row(pe, delta))
                .transpose()?;
            let unload_row = unload
                .as_ref()
                .map(|table| table.row(pe, delta))
                .transpose()?;
            if lookup_row.thunk_value == 0 {
                ensure!(
                    iat_row.thunk_value == 0
                        && bound_row.is_none_or(|row| row.thunk_value == 0)
                        && unload_row.is_none_or(|row| row.thunk_value == 0),
                    "PE delay import tables disagree on their terminator"
                );
                break;
            }
            if cursor < page.offset {
                cursor += 1;
                continue;
            }
            if page.records.len() == page.limit {
                page.next_offset = Some(cursor);
                return Ok(());
            }
            let lookup_value = lookup_row.thunk_value;
            let (ordinal, hint, hint_file_offset, name) = if lookup_value & ordinal_flag != 0 {
                ensure!(
                    lookup_value & !(ordinal_flag | 0xffff) == 0,
                    "reserved PE delay import ordinal bits are set"
                );
                (Some(lookup_value as u16), None, None, None)
            } else {
                ensure!(
                    lookup_value <= 0x7fff_ffff,
                    "invalid PE delay import name address"
                );
                let name_rva = delay_rva(lookup_value, image_base)?;
                let hint_file_offset = pe.map(name_rva, 3)?;
                let hint = word(&pe.read::<2>(hint_file_offset)?, 0);
                (
                    None,
                    Some(hint),
                    Some(hint_file_offset),
                    Some(pe.string(name_rva + 2, u64::MAX)?),
                )
            };
            page.records.push(PeDelayImport {
                library: library.clone(),
                descriptor_rva,
                descriptor_file_offset,
                attributes,
                timestamp,
                module_handle_rva,
                module_handle_file_offset,
                lookup_rva: lookup_row.rva,
                lookup_file_offset: lookup_row.file_offset,
                lookup_value,
                iat_rva: iat_row.rva,
                iat_file_offset: iat_row.file_offset,
                iat_value: iat_row.thunk_value,
                bound: bound_row,
                unload: unload_row,
                ordinal,
                hint,
                hint_file_offset,
                name,
            });
            cursor += 1;
        }
    }
    bail!("unterminated PE delay import descriptor table")
}

#[cfg(test)]
mod delay_tests {
    use super::*;

    fn fixture(wide: bool, legacy: bool) -> Vec<u8> {
        let mut bytes = vec![0; 0x600];
        bytes[..2].copy_from_slice(b"MZ");
        put32(&mut bytes, 0x3c, 0x80);
        bytes[0x80..0x84].copy_from_slice(b"PE\0\0");
        bytes[0x86] = 1;
        let dirs = if wide { 112 } else { 96 };
        let optional_size = dirs + 16 * 8;
        bytes[0x94..0x96].copy_from_slice(&(optional_size as u16).to_le_bytes());
        let optional = 0x98;
        let magic: u16 = if wide { 0x20b } else { 0x10b };
        bytes[optional..optional + 2].copy_from_slice(&magic.to_le_bytes());
        put32(&mut bytes, optional + 28, if wide { 1 } else { 0x400000 });
        put32(&mut bytes, optional + 60, 0x200);
        put32(&mut bytes, optional + dirs - 4, 16);
        put32(&mut bytes, optional + dirs + 13 * 8, 0x1000);
        put32(&mut bytes, optional + dirs + 13 * 8 + 4, 64);
        let section = optional + optional_size;
        for (field, value) in [(8, 0x500), (12, 0x1000), (16, 0x400), (20, 0x200)] {
            put32(&mut bytes, section + field, value);
        }
        let base = if legacy { 0x400000 } else { 0 };
        put32(&mut bytes, 0x200, u32::from(!legacy));
        for (field, rva) in [
            (4, 0x1080),
            (8, 0x1400),
            (12, 0x10a0),
            (16, 0x10c0),
            (20, 0x10e0),
            (24, 0x1100),
        ] {
            put32(&mut bytes, 0x200 + field, base + rva);
        }
        put32(&mut bytes, 0x21c, 42);
        bytes[0x280..0x289].copy_from_slice(b"demo.dll\0");
        bytes[0x320..0x328].copy_from_slice(b"\x03\0Named\0");
        let step = if wide { 8 } else { 4 };
        let iat = if wide { 0x1_4000_2000_u64 } else { 0x401200 };
        for (offset, first, second) in [
            (0x2a0, iat, iat + 4),
            (
                0x2c0,
                u64::from(base + 0x1120),
                (1_u64 << (step * 8 - 1)) | 7,
            ),
            (0x2e0, iat + 16, iat + 20),
            (0x300, iat, iat + 4),
        ] {
            bytes[offset..offset + step].copy_from_slice(&first.to_le_bytes()[..step]);
            bytes[offset + step..offset + 2 * step].copy_from_slice(&second.to_le_bytes()[..step]);
        }
        bytes
    }

    fn put32(bytes: &mut [u8], offset: usize, value: u32) {
        bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn pages(bytes: &[u8], suffix: &str, verify: impl FnOnce(&Path) -> Result<()>) -> Result<()> {
        let path = std::env::temp_dir().join(format!(
            "zword-delay-import-{}-{suffix}",
            std::process::id()
        ));
        std::fs::write(&path, bytes)?;
        let result = verify(&path);
        std::fs::remove_file(&path)?;
        result
    }

    #[test]
    fn decodes_both_widths_and_legacy_va_with_checked_provenance() -> Result<()> {
        for (wide, legacy, suffix) in [
            (false, false, "pe32"),
            (true, false, "pe64"),
            (false, true, "legacy"),
        ] {
            pages(&fixture(wide, legacy), suffix, |path| {
                let page = delay_imports(path, 0, 1)?;
                assert_eq!(page.status, "complete");
                assert_eq!(page.next_offset, Some(1));
                let record = &page.records[0];
                assert_eq!(
                    (record.descriptor_rva, record.descriptor_file_offset),
                    (0x1000, 0x200)
                );
                assert_eq!(
                    (record.attributes, record.timestamp),
                    (u32::from(!legacy), 42)
                );
                assert_eq!(
                    (record.module_handle_rva, record.module_handle_file_offset),
                    (0x1400, None)
                );
                assert_eq!(
                    (record.library.text.as_str(), record.library.file_offset),
                    ("demo.dll", 0x280)
                );
                assert_eq!(
                    (record.hint, record.hint_file_offset),
                    (Some(3), Some(0x320))
                );
                let name = record.name.as_ref().unwrap();
                assert_eq!((name.text.as_str(), name.file_offset), ("Named", 0x322));
                assert_eq!(record.lookup_value, if legacy { 0x401120 } else { 0x1120 });
                assert_eq!(
                    record.bound.as_ref().unwrap().thunk_value,
                    record.iat_value + 16
                );
                assert_eq!(record.unload.as_ref().unwrap().file_offset, 0x300);
                let page = delay_imports_from_file(File::open(path)?, 1, 1)?;
                assert_eq!(page.status, "complete");
                assert_eq!(page.next_offset, None);
                assert_eq!(page.records[0].ordinal, Some(7));
                assert_eq!(
                    page.records[0].lookup_file_offset,
                    0x2c0 + if wide { 8 } else { 4 }
                );
                let ordinary = read_imports(path, 0, 1)?;
                assert_eq!(ordinary.status, "partial");
                assert!(ordinary.records.is_empty());
                Ok(())
            })?;
        }
        Ok(())
    }

    #[test]
    fn distinguishes_partial_rows_and_a_malformed_descriptor() -> Result<()> {
        let mut bytes = fixture(true, false);
        put32(&mut bytes, 0x2c8, 0x10007);
        pages(&bytes, "partial", |path| {
            let page = delay_imports(path, 0, 2)?;
            assert_eq!(page.status, "partial");
            assert_eq!(page.records.len(), 1);
            assert_eq!(page.next_offset, None);
            assert!(page.diagnostic.unwrap().contains("ordinal bits"));
            Ok(())
        })?;
        put32(&mut bytes, 0x200, 3);
        pages(&bytes, "malformed", |path| {
            let page = delay_imports(path, 0, 2)?;
            assert_eq!(page.status, "malformed");
            assert!(page.records.is_empty());
            assert!(page.diagnostic.unwrap().contains("reserved"));
            Ok(())
        })
    }

    fn mixed_import_fixture() -> Vec<u8> {
        let mut bytes = fixture(true, false);
        let directory = 0x98 + 112 + 8;
        put32(&mut bytes, directory, 0x1140);
        put32(&mut bytes, directory + 4, 40);
        put32(&mut bytes, 0x340, 0x1170);
        put32(&mut bytes, 0x34c, 0x1080);
        put32(&mut bytes, 0x350, 0x1188);
        put32(&mut bytes, 0x370, 0x1120);
        bytes[0x388..0x390].copy_from_slice(&0x8877_6655_4433_2211_u64.to_le_bytes());
        bytes
    }

    #[test]
    fn import_index_combines_pe32_plus_tables_and_preserves_slot_provenance() -> Result<()> {
        let bytes = mixed_import_fixture();
        pages(&bytes, "index", |path| {
            let index =
                read_import_index(File::open(path)?.into())?.context("missing import index")?;
            assert_eq!(index.len(), 3);
            let normal = &index[&0x1_0000_1188];
            assert_eq!(normal.table, PeImportTable::Ordinary);
            assert_eq!(normal.descriptor_file_offset, 0x340);
            assert_eq!(normal.lookup_file_offset, 0x370);
            assert_eq!(normal.iat_file_offset, 0x388);
            assert_eq!(normal.name.as_ref().unwrap().text, "Named");
            let delay = &index[&0x1_0000_10a8];
            assert_eq!(delay.table, PeImportTable::DelayLoad);
            assert_eq!(delay.ordinal, Some(7));
            assert_eq!(delay.name, None);
            assert_eq!(delay.lookup_file_offset, 0x2c8);
            let ordinary_page = read_imports(path, 0, 256)?;
            assert_eq!(ordinary_page.status, "partial");
            assert_eq!(ordinary_page.records.len(), 1);
            Ok(())
        })?;
        pages(&fixture(false, false), "index-pe32", |path| {
            assert!(read_import_index(File::open(path)?.into())?.is_none());
            Ok(())
        })
    }

    #[test]
    fn import_index_refuses_overlapping_slots_and_reports_a_partial_table() -> Result<()> {
        for (iat, suffix) in [(0x10a0, "index-duplicate"), (0x10a4, "index-overlap")] {
            let mut bytes = mixed_import_fixture();
            put32(&mut bytes, 0x350, iat);
            bytes[0x2a0..0x2b8].fill(0);
            pages(&bytes, suffix, |path| {
                let error = read_import_index(File::open(path)?.into()).unwrap_err();
                assert!(error.to_string().contains("duplicate or overlapping"));
                Ok(())
            })?;
        }

        let mut bytes = mixed_import_fixture();
        put32(&mut bytes, 0x340, 0);
        put32(&mut bytes, 0x344, 1); // Bound ordinary IAT, without an independent lookup table.
        pages(&bytes, "index-partial", |path| {
            let index =
                read_import_index(File::open(path)?.into())?.context("missing import index")?;
            // The ordinary row was skipped; the delay-load rows it did read
            // are kept, and the warning says which table stopped early.
            assert_eq!(index.len(), 2);
            assert_eq!(index[&0x1_0000_10a8].table, PeImportTable::DelayLoad);
            let warning = index.warning.as_deref().unwrap_or_default();
            assert!(warning.contains("ordinary"), "{warning}");
            assert!(warning.contains("bound IAT"), "{warning}");
            assert!(!warning.contains("delay"), "{warning}");
            Ok(())
        })?;

        // Both tables stop early: both reasons are kept. A limit of one slot
        // is a scan budget of two, which the delay table spends on its
        // descriptor and first row.
        pages(&bytes, "index-partial-both", |path| {
            let index = read_import_index_within(File::open(path)?.into(), 8, 1)?
                .context("missing import index")?;
            assert_eq!(index.len(), 1);
            assert_eq!(index[&0x1_0000_10a0].table, PeImportTable::DelayLoad);
            let warning = index.warning.as_deref().unwrap_or_default();
            assert_eq!(
                warning,
                "incomplete PE ordinary import index: imports with a bound IAT and no \
                 lookup table were skipped; incomplete PE delay import index: PE delay \
                 import scan limit reached"
            );
            Ok(())
        })?;

        // Only the delay table stops early: the ordinary row takes one of the
        // two slots.
        pages(&mixed_import_fixture(), "index-partial-delay", |path| {
            let index = read_import_index_within(File::open(path)?.into(), 8, 2)?
                .context("missing import index")?;
            assert_eq!(index.len(), 2);
            assert_eq!(index[&0x1_0000_1188].table, PeImportTable::Ordinary);
            assert_eq!(index[&0x1_0000_10a0].table, PeImportTable::DelayLoad);
            let warning = index.warning.as_deref().unwrap_or_default();
            assert_eq!(
                warning,
                "incomplete PE delay import index: import slot limit reached"
            );
            Ok(())
        })?;

        // A bound ordinary table and no delay table: no row, but the reason.
        let mut bytes = mixed_import_fixture();
        put32(&mut bytes, 0x340, 0);
        put32(&mut bytes, 0x344, 1);
        let delay_directory = 0x98 + 112 + 13 * 8;
        bytes[delay_directory..delay_directory + 8].fill(0);
        pages(&bytes, "index-partial-empty", |path| {
            let index =
                read_import_index(File::open(path)?.into())?.context("missing import index")?;
            assert!(index.is_empty());
            let warning = index.warning.as_deref().unwrap_or_default();
            assert!(warning.contains("bound IAT"), "{warning}");
            Ok(())
        })
    }
}

pub fn read_imports(path: &Path, offset: usize, limit: usize) -> Result<PeImportPage> {
    read_page(path, offset, limit, scan_imports)
}

/// Identify on-disk import slots in preferred-address coordinates on PE32+.
/// A table that was only read in part keeps the rows it has and says why in
/// the index's warning.
pub(crate) fn read_import_index(file: ImageInput) -> Result<Option<PeImportIndex>> {
    read_import_index_of_width(file, 8)
}

/// The same index for a PE32 image (4-byte slots), for the 32-bit x86 call
/// evidence of `crate::x86_32_abi`. The image's shared index stays PE32+
/// only, so every earlier profile reads PE32 images as it did.
pub(crate) fn read_pe32_import_index(file: ImageInput) -> Result<Option<PeImportIndex>> {
    read_import_index_of_width(file, 4)
}

/// The `GuardCFCheckFunctionPointer` slot of a PE32 image's load
/// configuration (`IMAGE_LOAD_CONFIG_DIRECTORY32`, the virtual address at
/// offset 72), when the directory is long enough to hold it.
pub(crate) fn read_pe32_guard_check_slot(file: ImageInput) -> Result<Option<u64>> {
    const FIELD: usize = 72;
    let Some(mut pe) = Pe::parse(file)? else {
        return Ok(None);
    };
    let directory = pe.directories[10];
    if pe.thunk_size != 4 || !directory.present() {
        return Ok(None);
    }
    let start = pe.map(directory.rva, 4)?;
    let declared = u64::from(dword(&pe.read::<4>(start)?, 0)).min(u64::from(directory.size));
    if declared < FIELD as u64 + 4 {
        return Ok(None);
    }
    let start = pe.map(directory.rva, FIELD as u64 + 4)?;
    let fields = pe.read::<{ FIELD + 4 }>(start)?;
    let slot = dword(&fields, FIELD);
    Ok((slot != 0).then_some(u64::from(slot)))
}

/// What a PE32 image's base relocation directory says about its 32-bit
/// address words.
pub(crate) struct Pe32Relocations {
    pub image_base: u64,
    /// Virtual addresses of the `IMAGE_REL_BASED_HIGHLOW` words, ascending.
    pub slots: Vec<u64>,
    /// The directory was cut by `limit`, or a block could not be read: the
    /// list is not every relocated word.
    pub truncated: bool,
}

/// The `IMAGE_REL_BASED_HIGHLOW` words of a PE32 image (PE/COFF, "The
/// .reloc Section": blocks of `PageRVA`, `BlockSize`, then 16-bit rows of a
/// 4-bit type and a 12-bit page offset). `None` for an image that is not
/// PE32 or has no base relocation directory: nothing in such an image says
/// which words are addresses.
pub(crate) fn read_pe32_base_relocations(
    file: ImageInput,
    limit: usize,
) -> Result<Option<Pe32Relocations>> {
    const HIGHLOW: u16 = 3;
    let Some(mut pe) = Pe::parse(file)? else {
        return Ok(None);
    };
    let directory = pe.directories[5];
    if pe.thunk_size != 4 || directory.rva == 0 || directory.size < 8 {
        return Ok(None);
    }
    let mut out = Pe32Relocations {
        image_base: pe.image_base,
        slots: Vec::new(),
        truncated: false,
    };
    let Some((start, available)) = pe.mapped(directory.rva) else {
        out.truncated = true;
        return Ok(Some(out));
    };
    let size = u64::from(directory.size);
    if size > available {
        out.truncated = true;
    }
    let end = start + size.min(available);
    let mut at = start;
    let mut rows = Vec::new();
    while at + 8 <= end {
        let Ok(header) = pe.read::<8>(at) else {
            out.truncated = true;
            break;
        };
        let page = u64::from(dword(&header, 0));
        let block = u64::from(dword(&header, 4));
        // A block is at least its header, a multiple of four bytes, and
        // inside the directory; anything else ends the table.
        if block < 8 || block % 4 != 0 || block > end - at {
            out.truncated = block != 0 || page != 0;
            break;
        }
        rows.clear();
        rows.resize((block - 8) as usize, 0);
        if pe.read_into(at + 8, &mut rows).is_err() {
            out.truncated = true;
            break;
        }
        for row in rows.chunks_exact(2) {
            let row = u16::from_le_bytes([row[0], row[1]]);
            if row >> 12 != HIGHLOW {
                continue;
            }
            if out.slots.len() >= limit {
                out.truncated = true;
                break;
            }
            out.slots
                .push(out.image_base + page + u64::from(row & 0xfff));
        }
        if out.slots.len() >= limit && out.truncated {
            break;
        }
        at += block;
    }
    out.slots.sort_unstable();
    out.slots.dedup();
    Ok(Some(out))
}

fn read_import_index_of_width(file: ImageInput, thunk_size: u32) -> Result<Option<PeImportIndex>> {
    read_import_index_within(file, thunk_size, crate::limits::IMPORT_SLOT_LIMIT)
}

fn read_import_index_within(
    file: ImageInput,
    thunk_size: u32,
    slot_limit: usize,
) -> Result<Option<PeImportIndex>> {
    let Some(mut pe) = Pe::parse(file)? else {
        return Ok(None);
    };
    if pe.thunk_size != thunk_size || !(pe.directories[1].present() || pe.directories[13].present())
    {
        return Ok(None);
    }
    let mut index = PeImportIndex::new();
    // The scan budget of one table. A table of D descriptors and N slots
    // costs up to 2D + N + 1: each descriptor and its lookup table's zero
    // terminator, each slot, and the null descriptor that ends the table.
    // Twice the slot limit covers a full table of fewer than half as many
    // descriptors.
    let work_limit = slot_limit.saturating_mul(2);
    let mut ordinary = PeImportPage::new(0, slot_limit);
    scan_ordinary_import_rows(&mut pe, &mut ordinary, work_limit, true)
        .context("reading PE ordinary import index")?;
    index.warning = import_index_diagnostic(&ordinary, "ordinary");
    for row in ordinary.records {
        insert_import_target(
            &mut index,
            PeImportTarget {
                slot_address: import_slot_address(pe.image_base, row.iat_rva)?,
                iat_file_offset: row.iat_file_offset,
                descriptor_file_offset: row.descriptor_file_offset,
                lookup_file_offset: row.lookup_file_offset,
                library: row.library,
                name: row.name,
                ordinal: row.ordinal,
                table: PeImportTable::Ordinary,
            },
            u64::from(thunk_size),
        )?;
    }

    let mut delay = PeDelayImportPage::new(0, slot_limit.saturating_sub(index.len()));
    scan_delay_import_rows(&mut pe, &mut delay, work_limit)
        .context("reading PE delay import index")?;
    index.warning = match (
        index.warning.take(),
        import_index_diagnostic(&delay, "delay"),
    ) {
        (Some(ordinary), Some(delay)) => Some(format!("{ordinary}; {delay}")),
        (ordinary, delay) => ordinary.or(delay),
    };
    for row in delay.records {
        insert_import_target(
            &mut index,
            PeImportTarget {
                slot_address: import_slot_address(pe.image_base, row.iat_rva)?,
                iat_file_offset: row.iat_file_offset,
                descriptor_file_offset: row.descriptor_file_offset,
                lookup_file_offset: row.lookup_file_offset,
                library: row.library,
                name: row.name,
                ordinal: row.ordinal,
                table: PeImportTable::DelayLoad,
            },
            u64::from(thunk_size),
        )?;
    }
    // A table that kept no row still reports why, rather than looking absent.
    Ok((!index.is_empty() || index.warning.is_some()).then_some(index))
}

/// Why a table was only read in part, if it was. The rows it did read are
/// kept: the calls those rows name are still named.
fn import_index_diagnostic<T>(page: &PePage<T>, table: &str) -> Option<String> {
    if page.status == "complete" && page.next_offset.is_none() {
        return None;
    }
    Some(format!(
        "incomplete PE {table} import index: {}",
        page.diagnostic
            .as_deref()
            .unwrap_or("import slot limit reached")
    ))
}

fn import_slot_address(image_base: u64, rva: u32) -> Result<u64> {
    image_base
        .checked_add(u64::from(rva))
        .context("PE import slot address overflow")
}

fn insert_import_target(
    index: &mut PeImportIndex,
    target: PeImportTarget,
    width: u64,
) -> Result<()> {
    let address = target.slot_address;
    let end = address
        .checked_add(width)
        .context("PE import slot extent overflow")?;
    ensure!(
        index
            .range(..end)
            .next_back()
            .is_none_or(|(&previous, _)| previous + width <= address),
        "duplicate or overlapping PE import slots at preferred address 0x{address:x}"
    );
    index.insert(address, target);
    Ok(())
}

fn scan_imports(pe: &mut Pe, page: &mut PeImportPage) -> Result<()> {
    if pe.directories[13].present() {
        page.partial("delay-load imports are outside this page's coverage");
    }
    scan_ordinary_import_rows(pe, page, MAX_IMPORT_ENTRIES, false)
}

fn scan_ordinary_import_rows(
    pe: &mut Pe,
    page: &mut PeImportPage,
    max_work: usize,
    verify_iat_end: bool,
) -> Result<()> {
    let dir = pe.directories[1];
    if !dir.present() {
        return Ok(());
    }
    let start = pe.map(dir.rva, u64::from(dir.size))?;
    let ordinal_flag = 1_u64 << (pe.thunk_size * 8 - 1);
    let step = u64::from(pe.thunk_size);
    let mut cursor = 0;
    let mut work = 0;
    let mut skipped_bound_iat = false;
    for index in 0..u64::from(dir.size / 20) {
        work += 1;
        if work > max_work {
            page.partial("import lookup scan limit reached");
            return Ok(());
        }
        let descriptor_file_offset = start + index * 20;
        let entry = pe.read::<20>(descriptor_file_offset)?;
        if entry == [0; 20] {
            return Ok(());
        }
        let mut lookup = dword(&entry, 0);
        let stamp = dword(&entry, 4);
        let library_rva = dword(&entry, 12);
        let iat = dword(&entry, 16);
        let iat_start = pe.map(iat, step)?;
        let (_, iat_available) = pe.mapped(iat).unwrap();
        if lookup == 0 {
            if stamp != 0 {
                if !skipped_bound_iat {
                    page.partial("imports with a bound IAT and no lookup table were skipped");
                    skipped_bound_iat = true;
                }
                continue;
            }
            lookup = iat;
        }
        let lookup_start = pe.map(lookup, step)?;
        let (_, lookup_available) = pe.mapped(lookup).unwrap();
        let mut library = verify_iat_end
            .then(|| pe.string(library_rva, u64::MAX))
            .transpose()?;
        for index in 0_u32.. {
            work += 1;
            if work > max_work {
                page.partial("import lookup scan limit reached");
                return Ok(());
            }
            let delta = index
                .checked_mul(pe.thunk_size)
                .context("import index overflow")?;
            let lookup_rva = lookup
                .checked_add(delta)
                .context("import lookup RVA overflow")?;
            ensure!(
                u64::from(delta) + step <= lookup_available,
                "unterminated PE import lookup table"
            );
            let lookup_file_offset = lookup_start + u64::from(delta);
            let lookup_value = pe.thunk(lookup_file_offset)?;
            if lookup_value == 0 {
                if verify_iat_end {
                    ensure!(
                        u64::from(delta) + step <= iat_available
                            && pe.thunk(iat_start + u64::from(delta))? == 0,
                        "PE ordinary import IAT does not terminate with its lookup table"
                    );
                }
                break;
            }
            if cursor < page.offset {
                cursor += 1;
                continue;
            }
            if page.records.len() == page.limit {
                page.next_offset = Some(cursor);
                return Ok(());
            }
            let iat_rva = iat.checked_add(delta).context("import IAT RVA overflow")?;
            ensure!(
                u64::from(delta) + step <= iat_available,
                "PE import IAT entry exceeds file-backed mapping"
            );
            let iat_file_offset = iat_start + u64::from(delta);
            if library.is_none() {
                library = Some(pe.string(library_rva, u64::MAX)?);
            }
            let library = library.as_ref().unwrap();
            let (ordinal, hint, name) = if lookup_value & ordinal_flag != 0 {
                ensure!(
                    lookup_value & !(ordinal_flag | 0xffff) == 0,
                    "reserved PE import ordinal bits are set"
                );
                (Some(lookup_value as u16), None, None)
            } else {
                ensure!(lookup_value <= 0x7fff_ffff, "invalid PE import name RVA");
                let name_rva = lookup_value as u32;
                let hint_offset = pe.map(name_rva, 3)?;
                let hint = word(&pe.read::<2>(hint_offset)?, 0);
                (None, Some(hint), Some(pe.string(name_rva + 2, u64::MAX)?))
            };
            page.records.push(PeImport {
                library: library.clone(),
                descriptor_file_offset,
                lookup_rva,
                lookup_file_offset,
                lookup_value,
                iat_rva,
                iat_file_offset,
                ordinal,
                hint,
                name,
            });
            cursor += 1;
        }
    }
    bail!("unterminated PE import descriptor table")
}

pub fn read_exports(path: &Path, offset: usize, limit: usize) -> Result<PeExportPage> {
    read_page(path, offset, limit, scan_exports)
}

pub(crate) fn read_exports_for_discovery(
    file: ImageInput,
    limit: usize,
) -> Result<(u64, PeExportPage)> {
    let mut pe = Pe::parse(file)?.context("expected a linked PE image")?;
    let mut page = PeExportPage {
        status: "complete",
        offset: 0,
        limit: limit.min(MAX_EXPORT_SCAN),
        next_offset: None,
        records: Vec::new(),
        diagnostic: None,
    };
    scan_exports(&mut pe, &mut page)?;
    Ok((pe.image_base, page))
}

fn scan_exports(pe: &mut Pe, page: &mut PeExportPage) -> Result<()> {
    let dir = pe.directories[0];
    if !dir.present() {
        return Ok(());
    }
    ensure!(dir.size >= 40, "truncated PE export directory");
    let directory_file_offset = pe.map(dir.rva, u64::from(dir.size))?;
    let dir_end = u64::from(dir.rva) + u64::from(dir.size);
    let entry = pe.read::<40>(directory_file_offset)?;
    let base = dword(&entry, 16);
    let address_count = dword(&entry, 20) as usize;
    let name_count = dword(&entry, 24) as usize;
    if address_count == 0 {
        ensure!(name_count == 0, "PE export names have no address table");
        return Ok(());
    }
    let addresses = pe.map(dword(&entry, 28), address_count as u64 * 4)?;
    if name_count > MAX_EXPORT_NAMES {
        page.partial("export name table exceeds scan limit");
        return Ok(());
    }
    let total = name_count
        .checked_add(address_count)
        .context("PE export cursor overflow")?;
    if page.offset >= total {
        return Ok(());
    }
    let mut ordinal_bytes = vec![0; name_count * 2];
    let (names, ordinals) = if name_count == 0 {
        (0, 0)
    } else {
        let names = pe.map(dword(&entry, 32), name_count as u64 * 4)?;
        let ordinals = pe.map(dword(&entry, 36), name_count as u64 * 2)?;
        pe.read_into(ordinals, &mut ordinal_bytes)?;
        (names, ordinals)
    };
    let mut named = vec![false; address_count.min(usize::from(u16::MAX) + 1)];
    for index in 0..name_count {
        let slot = usize::from(word(&ordinal_bytes, index * 2));
        ensure!(
            slot < address_count,
            "PE export name ordinal exceeds address table"
        );
        named[slot] = true;
    }
    let stop = total.min(page.offset.saturating_add(MAX_EXPORT_SCAN));
    // A cursor covers name-table rows first and address-table slots second.
    // Named slots are emitted only in the first range, once per alias.
    for cursor in page.offset..stop {
        let name_index = (cursor < name_count).then_some(cursor);
        let slot = match name_index {
            Some(index) => usize::from(word(&ordinal_bytes, index * 2)),
            None => {
                let slot = cursor - name_count;
                if named.get(slot) == Some(&true) {
                    continue;
                }
                slot
            }
        };
        let address_table_file_offset = addresses + slot as u64 * 4;
        let target_rva = dword(&pe.read::<4>(address_table_file_offset)?, 0);
        if target_rva == 0 {
            ensure!(
                name_index.is_none(),
                "PE export name references an empty address slot"
            );
            continue;
        }
        if page.records.len() == page.limit {
            page.next_offset = Some(cursor);
            return Ok(());
        }
        let name_pointer_file_offset = name_index.map(|index| names + index as u64 * 4);
        let name_ordinal_file_offset = name_index.map(|index| ordinals + index as u64 * 2);
        let name = if let Some(offset) = name_pointer_file_offset {
            let name_rva = dword(&pe.read::<4>(offset)?, 0);
            Some(pe.string(name_rva, u64::MAX)?)
        } else {
            None
        };
        let forwarder = if target_rva >= dir.rva && u64::from(target_rva) < dir_end {
            Some(pe.string(target_rva, dir_end - u64::from(target_rva))?)
        } else {
            None
        };
        page.records.push(PeExport {
            directory_file_offset,
            ordinal: base
                .checked_add(slot as u32)
                .context("PE export ordinal overflow")?,
            address_table_file_offset,
            name_pointer_file_offset,
            name_ordinal_file_offset,
            name,
            target_rva,
            target_file_offset: pe.mapped(target_rva).map(|(offset, _)| offset),
            forwarder,
        });
    }
    if stop < total {
        page.next_offset = Some(stop);
    }
    Ok(())
}
