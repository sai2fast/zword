use std::{
    io::{Read, Seek, SeekFrom},
    ops::Range,
};

use anyhow::{Result, ensure};
use object::{Object, ObjectSection, SectionFlags, elf};
use serde::Serialize;

use super::{
    BoundedObjectRead, ImageInfo, elf_executable_sections, input::ImageInput, mapped_file_offset,
};

const DESCRIPTOR_BYTES: u64 = 8;
const MAX_SECTIONS: usize = 16_384;
const MAX_DESCRIPTORS: u64 = 65_536;
const MAX_TOC_SCAN_BYTES: u64 = 64 * 1024 * 1024;

#[derive(Serialize)]
pub struct PpuElfPage {
    pub native_status: &'static str,
    pub descriptor_status: &'static str,
    pub code_scope: &'static str,
    pub header_entry_file_offset: u64,
    pub entry_descriptor_status: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub entry_descriptor: Option<PpuDescriptor>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub opd: Option<PpuOpd>,
    pub offset: usize,
    pub descriptors: Vec<PpuDescriptor>,
    pub next_offset: Option<usize>,
}

#[derive(Serialize)]
pub struct PpuOpd {
    pub address: u64,
    pub file_offset: u64,
    pub size: u64,
    pub descriptor_count: usize,
}

#[derive(Clone, Serialize)]
pub struct PpuDescriptor {
    pub address: u64,
    pub file_offset: u64,
    pub bytes: [u8; DESCRIPTOR_BYTES as usize],
    pub code_address: u32,
    /// The original TOC register value. Its bias can place the pointer outside
    /// the backing LOAD even when the instructions' TOC-relative data is mapped.
    pub toc: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub code_file_offset: Option<u64>,
}

struct Sections {
    opd: Option<PpuOpd>,
    code: Vec<Range<u64>>,
}

fn sections(file: &ImageInput, info: &ImageInfo) -> Result<Sections> {
    let cache = object::read::ReadCache::new(file.try_clone()?);
    let bounded = BoundedObjectRead::new(&cache, None);
    let object = object::File::parse(&bounded)?;
    let code = elf_executable_sections(&object, &info.segments, MAX_SECTIONS, None)?
        .into_values()
        .filter(|(start, end)| start.is_multiple_of(4) && end.is_multiple_of(4))
        .map(|(start, end)| start..end)
        .collect();
    let mut opd = None;
    for section in object.sections() {
        if section.name_bytes()? != b".opd" {
            continue;
        }
        ensure!(opd.is_none(), "multiple PPU descriptor sections");
        let address = section.address();
        let size = section.size();
        let SectionFlags::Elf { sh_flags, sh_type } = section.flags() else {
            continue;
        };
        let file_offset = data_offset(info, address, size);
        ensure!(
            sh_type == elf::SHT_PROGBITS
                && sh_flags & elf::SHF_ALLOC == elf::SHF_ALLOC
                && sh_flags & elf::SHF_EXECINSTR != elf::SHF_EXECINSTR
                && address.is_multiple_of(DESCRIPTOR_BYTES)
                && size.is_multiple_of(DESCRIPTOR_BYTES)
                && (DESCRIPTOR_BYTES..=MAX_DESCRIPTORS * DESCRIPTOR_BYTES).contains(&size)
                && file_offset.is_some_and(|at| section.file_range() == Some((at, size))),
            "PPU descriptor section is outside the supported file-backed layout"
        );
        opd = file_offset.map(|file_offset| PpuOpd {
            address,
            file_offset,
            size,
            descriptor_count: (size / DESCRIPTOR_BYTES) as usize,
        });
    }
    Ok(Sections { opd, code })
}

fn data_offset(info: &ImageInfo, address: u64, size: u64) -> Option<u64> {
    let offset = mapped_file_offset(&info.segments, address, size, false)?;
    info.segments
        .iter()
        .any(|load| {
            load.readable
                && !load.executable
                && super::segment_file_offset(load, address, size) == Some(offset)
        })
        .then_some(offset)
}

fn read_descriptor(
    file: &mut ImageInput,
    info: &ImageInfo,
    code: Option<&[Range<u64>]>,
    address: u64,
    file_offset: u64,
) -> Result<PpuDescriptor> {
    let mut bytes = [0; DESCRIPTOR_BYTES as usize];
    file.seek(SeekFrom::Start(file_offset))?;
    file.read_exact(&mut bytes)?;
    let code_address = u32::from_be_bytes(bytes[..4].try_into().unwrap());
    let toc = u32::from_be_bytes(bytes[4..].try_into().unwrap());
    let code_va = u64::from(code_address);
    let code_file_offset = if code_va != 0
        && code_va.is_multiple_of(4)
        && code.is_none_or(|ranges| {
            ranges
                .iter()
                .any(|range| code_va >= range.start && code_va + 4 <= range.end)
        }) {
        mapped_file_offset(&info.segments, code_va, 4, true)
    } else {
        None
    };
    Ok(PpuDescriptor {
        address,
        file_offset,
        bytes,
        code_address,
        toc,
        code_file_offset,
    })
}

fn read_entry(
    file: &mut ImageInput,
    info: &ImageInfo,
    opd: Option<&PpuOpd>,
    code: Option<&[Range<u64>]>,
) -> Result<Option<PpuDescriptor>> {
    info.entry
        .filter(|entry| {
            *entry <= u64::from(u32::MAX)
                && entry.is_multiple_of(DESCRIPTOR_BYTES)
                && opd.is_none_or(|opd| {
                    *entry >= opd.address && *entry + DESCRIPTOR_BYTES <= opd.address + opd.size
                })
        })
        .and_then(|entry| data_offset(info, entry, DESCRIPTOR_BYTES).map(|at| (entry, at)))
        .map(|(entry, at)| read_descriptor(file, info, code, entry, at))
        .transpose()
}

pub(super) fn native_layout(
    file: &mut ImageInput,
    info: &ImageInfo,
) -> Result<(Vec<Range<u64>>, Option<PpuDescriptor>)> {
    let metadata = sections(file, info)?;
    let entry = read_entry(file, info, metadata.opd.as_ref(), Some(&metadata.code))?
        .filter(|entry| entry.code_file_offset.is_some());
    Ok((metadata.code, entry))
}

pub(super) fn inspect(
    file: &mut ImageInput,
    info: &ImageInfo,
    native_supported: bool,
    offset: usize,
    limit: usize,
) -> Result<PpuElfPage> {
    let (descriptor_status, metadata) = match sections(file, info) {
        Ok(sections) if sections.opd.is_some() => ("available", Some(sections)),
        Ok(sections) => ("section_absent", Some(sections)),
        Err(_) => ("unsupported_layout", None),
    };
    let code = match &metadata {
        Some(sections) if !sections.code.is_empty() || sections.opd.is_some() => {
            Some(sections.code.as_slice())
        }
        Some(_) => None,
        None => Some([].as_slice()),
    };
    let opd = metadata.as_ref().and_then(|sections| sections.opd.as_ref());
    let entry_descriptor = read_entry(file, info, opd, code)?;
    let mut descriptors = Vec::new();
    let mut next_offset = None;
    if let Some(opd) = opd {
        let end = offset.saturating_add(limit).min(opd.descriptor_count);
        for index in offset..end {
            let delta = index as u64 * DESCRIPTOR_BYTES;
            descriptors.push(read_descriptor(
                file,
                info,
                code,
                opd.address + delta,
                opd.file_offset + delta,
            )?);
        }
        next_offset = (limit > 0 && end < opd.descriptor_count).then_some(end);
    }
    Ok(PpuElfPage {
        native_status: if native_supported {
            "available"
        } else {
            "unsupported"
        },
        descriptor_status,
        code_scope: if metadata.is_none() {
            "unavailable"
        } else if code.is_some() {
            "executable_sections"
        } else {
            "executable_loads"
        },
        header_entry_file_offset: 24,
        entry_descriptor_status: match &entry_descriptor {
            Some(row) if row.code_file_offset.is_some() => "mapped",
            Some(_) => "unmapped_code",
            None => "unmapped_descriptor",
        },
        entry_descriptor,
        opd: metadata.and_then(|sections| sections.opd),
        offset,
        descriptors,
        next_offset,
    })
}

/// Scan non-executable file-backed LOAD segments for 8-byte big-endian
/// `(code_address, entry_toc)` descriptors when a stripped PS3 ELF has no
/// `.opd` section header.
pub(super) fn scan_toc_descriptors(
    file: &mut ImageInput,
    info: &ImageInfo,
    limit: usize,
) -> Result<Vec<PpuDescriptor>> {
    let metadata = sections(file, info)?;
    if metadata.opd.is_some() {
        return Ok(Vec::new());
    }
    let code = if !metadata.code.is_empty() {
        Some(metadata.code.as_slice())
    } else {
        None
    };
    let Some(entry) = read_entry(file, info, None, code)? else {
        return Ok(Vec::new());
    };
    if entry.toc == 0 || entry.code_file_offset.is_none() {
        return Ok(Vec::new());
    }
    let target_toc = entry.toc;
    let align_rem = entry.address % DESCRIPTOR_BYTES;
    let cap = limit.min(MAX_DESCRIPTORS as usize);
    let mut seen = std::collections::BTreeSet::new();
    let mut found = Vec::new();
    let mut scanned = 0u64;
    let mut buf = Vec::new();
    for segment in &info.segments {
        if segment.executable || segment.file_size < DESCRIPTOR_BYTES {
            continue;
        }
        let budget = MAX_TOC_SCAN_BYTES.saturating_sub(scanned);
        if budget < DESCRIPTOR_BYTES {
            break;
        }
        let to_read = segment.file_size.min(budget);
        let start_delta = (align_rem + DESCRIPTOR_BYTES - (segment.address % DESCRIPTOR_BYTES))
            % DESCRIPTOR_BYTES;
        if start_delta + DESCRIPTOR_BYTES > to_read {
            continue;
        }
        buf.resize(to_read as usize, 0);
        file.seek(SeekFrom::Start(segment.file_offset))?;
        file.read_exact(&mut buf)?;
        scanned += to_read;
        let mut pos = start_delta as usize;
        while pos + 8 <= buf.len() {
            if found.len() >= cap {
                return Ok(found);
            }
            let toc = u32::from_be_bytes(buf[pos + 4..pos + 8].try_into().unwrap());
            if toc == target_toc {
                let code_address = u32::from_be_bytes(buf[pos..pos + 4].try_into().unwrap());
                let code_va = u64::from(code_address);
                if code_va != 0
                    && code_va.is_multiple_of(4)
                    && code.is_none_or(|ranges| {
                        ranges
                            .iter()
                            .any(|range| code_va >= range.start && code_va + 4 <= range.end)
                    })
                    && let Some(code_file_offset) =
                        mapped_file_offset(&info.segments, code_va, 4, true)
                    && !seen.contains(&code_address)
                {
                    let mut word = [0u8; 4];
                    file.seek(SeekFrom::Start(code_file_offset))?;
                    if file.read_exact(&mut word).is_ok() && word != [0; 4] {
                        seen.insert(code_address);
                        let bytes: [u8; 8] = buf[pos..pos + 8].try_into().unwrap();
                        found.push(PpuDescriptor {
                            address: segment.address + pos as u64,
                            file_offset: segment.file_offset + pos as u64,
                            bytes,
                            code_address,
                            toc,
                            code_file_offset: Some(code_file_offset),
                        });
                    }
                }
            }
            pos += DESCRIPTOR_BYTES as usize;
        }
    }
    Ok(found)
}
