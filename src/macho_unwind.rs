//! Bounded Mach-O v1 compact-unwind indexes and LSDA cleanup call sites.
//!
//! See LLVM's libunwind compact_unwind_encoding.h for the index and
//! libcxxabi cxa_personality.cpp for the DWARF call-site format.

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU64;
use std::ops::Range;

use crate::dyld_macho::read_uleb;

pub(crate) const MAX_SECTION_BYTES: usize = 8 * 1024 * 1024;
const MAX_OWNERS: usize = 65_536;
pub(crate) const MAX_OWNER_ROWS: usize = 512;
const MAX_TOTAL_ROWS: usize = 65_536;
const PAGE_BYTES: usize = 4096;
const HAS_LSDA: u32 = 0x4000_0000;
const NOT_FUNCTION_START: u32 = 0x8000_0000;
const PERSONALITY_MASK: u32 = 0x3000_0000;
const OMIT: u8 = 0xff;
const ULEB128: u8 = 0x01;
// Darwin arm64 DW_EH_PE_indirect | DW_EH_PE_pcrel | DW_EH_PE_sdata4.
const DARWIN_TYPE_ENCODING: u8 = 0x9b;

#[derive(Clone, Copy)]
pub(crate) struct Section<'a> {
    pub(crate) address: u64,
    pub(crate) file_offset: u64,
    pub(crate) bytes: &'a [u8],
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Owner {
    pub(crate) start: u64,
    /// Upper bound from the next compact-unwind index row, possibly a sentinel.
    pub(crate) end: u64,
    pub(crate) descriptor_file_offset: u64,
    pub(crate) descriptor_bytes: [u8; 8],
    pub(crate) lsda_address: u64,
    pub(crate) lsda_file_offset: Option<u64>,
    pub(crate) personality: Option<Personality>,
    pub(crate) status: Result<CallSiteTable, &'static str>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Personality {
    pub(crate) slot: u64,
    pub(crate) file_offset: u64,
    pub(crate) bytes: [u8; 4],
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct CallSiteTable {
    pub(crate) rows: Vec<CallSite>,
    pub(crate) type_table_base: Option<u64>,
    pub(crate) header: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct CallSite {
    pub(crate) protected_start: u64,
    pub(crate) protected_end: u64,
    pub(crate) landing_pad: Option<u64>,
    pub(crate) action: Option<NonZeroU64>,
    pub(crate) file_offset: u64,
    pub(crate) bytes: Vec<u8>,
}

struct FirstLevel {
    function_offset: u32,
    page: usize,
    lsda_index: usize,
}

struct UnwindRow {
    function_offset: u32,
    encoding: u32,
}

struct CompactIndex<'a> {
    bytes: &'a [u8],
    first_level: Vec<FirstLevel>,
    common: Range<usize>,
    personalities: Range<usize>,
    last_header_byte: usize,
}

fn array_range(
    offset: usize,
    count: usize,
    stride: usize,
    len: usize,
) -> Result<Range<usize>, &'static str> {
    let end = count
        .checked_mul(stride)
        .and_then(|size| offset.checked_add(size))
        .filter(|&end| end <= len)
        .ok_or("compact-unwind array is out of bounds")?;
    if !offset.is_multiple_of(4) {
        return Err("unaligned compact-unwind array");
    }
    Ok(offset..end)
}

fn word(bytes: &[u8], at: usize) -> Result<u32, &'static str> {
    let bytes = bytes.get(at..).ok_or("truncated compact-unwind word")?;
    Ok(u32::from_le_bytes(
        *bytes.first_chunk().ok_or("truncated compact-unwind word")?,
    ))
}

fn halfword(bytes: &[u8], at: usize) -> Result<usize, &'static str> {
    let bytes = bytes
        .get(at..)
        .ok_or("truncated compact-unwind page header")?;
    Ok(usize::from(u16::from_le_bytes(
        *bytes
            .first_chunk()
            .ok_or("truncated compact-unwind page header")?,
    )))
}

fn overlaps<T: Ord>(a: &Range<T>, b: &Range<T>) -> bool {
    a.start < a.end && b.start < b.end && a.start < b.end && b.start < a.end
}

fn image_address(base: u64, offset: u32) -> Result<u64, &'static str> {
    base.checked_add(u64::from(offset))
        .ok_or("compact-unwind address overflow")
}

fn second_level(
    bytes: &[u8],
    first: u32,
    next: u32,
    common: &[u8],
    personality_count: usize,
) -> Result<Vec<UnwindRow>, &'static str> {
    let kind = word(bytes, 0)?;
    let (header, entry_stride) = match kind {
        2 => (8, 8),
        3 => (12, 4),
        _ => return Err("unsupported compact-unwind second-level page kind"),
    };
    let entry_offset = halfword(bytes, 4)?;
    let count = halfword(bytes, 6)?;
    if entry_offset < header || count == 0 {
        return Err("invalid compact-unwind page entry array");
    }
    let entries = array_range(entry_offset, count, entry_stride, bytes.len())?;
    let local = if kind == 3 {
        let offset = halfword(bytes, 8)?;
        let count = halfword(bytes, 10)?;
        let range = array_range(offset, count, 4, bytes.len())?;
        if count > 0 && offset < header
            || overlaps(&entries, &range)
            || common.len() / 4 + count > 256
        {
            return Err("invalid compact-unwind compressed encoding array");
        }
        &bytes[range]
    } else {
        &[]
    };

    let mut rows = Vec::<UnwindRow>::with_capacity(count);
    for entry in bytes[entries].chunks_exact(entry_stride) {
        let data = word(entry, 0)?;
        let (function_offset, encoding) = if kind == 2 {
            (data, word(entry, 4)?)
        } else {
            let encoding_index = (data >> 24) as usize;
            let common_count = common.len() / 4;
            let encoding = if encoding_index < common_count {
                word(common, encoding_index * 4)?
            } else {
                word(local, (encoding_index - common_count) * 4)
                    .map_err(|_| "invalid compact-unwind compressed encoding index")?
            };
            let function_offset = first
                .checked_add(data & 0x00ff_ffff)
                .ok_or("compact-unwind function offset overflow")?;
            (function_offset, encoding)
        };
        if function_offset < first
            || function_offset >= next
            || !function_offset.is_multiple_of(4)
            || rows.last().map_or(function_offset != first, |last| {
                function_offset <= last.function_offset
            })
            || ((encoding & PERSONALITY_MASK) >> 28) as usize > personality_count
        {
            return Err("invalid compact-unwind function ordering or personality index");
        }
        rows.push(UnwindRow {
            function_offset,
            encoding,
        });
    }
    Ok(rows)
}

fn check_section(image_base: u64, section: Section<'_>) -> Result<(), &'static str> {
    if section.bytes.len() > MAX_SECTION_BYTES {
        return Err("Mach-O unwind section exceeds the byte limit");
    }
    let len = section.bytes.len() as u64;
    if (len != 0 && section.address < image_base)
        || section.address.checked_add(len).is_none()
        || section.file_offset.checked_add(len).is_none()
    {
        return Err("Mach-O unwind section is outside the image range");
    }
    Ok(())
}

fn read_index(bytes: &[u8]) -> Result<CompactIndex<'_>, &'static str> {
    if word(bytes, 0)? != 1 {
        return Err("unsupported compact-unwind version");
    }
    let common_count = word(bytes, 8)? as usize;
    let personality_count = word(bytes, 16)? as usize;
    let index_count = word(bytes, 24)? as usize;
    if common_count > 256 || personality_count > 3 || index_count < 2 {
        return Err("invalid compact-unwind table counts");
    }
    let common = array_range(word(bytes, 4)? as usize, common_count, 4, bytes.len())?;
    let personalities = array_range(word(bytes, 12)? as usize, personality_count, 4, bytes.len())?;
    let index = array_range(word(bytes, 20)? as usize, index_count, 12, bytes.len())?;
    let table_regions = [0..28, common.clone(), personalities.clone(), index.clone()];
    for (i, range) in table_regions.iter().enumerate() {
        if table_regions[..i]
            .iter()
            .any(|prior| overlaps(prior, range))
        {
            return Err("overlapping compact-unwind index sections");
        }
    }
    let first_level: Vec<_> = bytes[index]
        .chunks_exact(12)
        .map(|row| {
            Ok(FirstLevel {
                function_offset: word(row, 0)?,
                page: word(row, 4)? as usize,
                lsda_index: word(row, 8)? as usize,
            })
        })
        .collect::<Result<_, &'static str>>()?;
    let first = &first_level[0];
    let sentinel = &first_level[index_count - 1];
    if sentinel.page != 0 || sentinel.lsda_index < first.lsda_index {
        return Err("invalid compact-unwind sentinel");
    }
    let total_descriptors = sentinel.lsda_index - first.lsda_index;
    if !total_descriptors.is_multiple_of(8) || total_descriptors / 8 > MAX_OWNERS {
        return Err("invalid or excessive compact-unwind LSDA descriptor array");
    }
    let descriptor_range = array_range(first.lsda_index, total_descriptors / 8, 8, bytes.len())?;
    if table_regions
        .iter()
        .any(|range| overlaps(range, &descriptor_range))
    {
        return Err("overlapping compact-unwind index sections");
    }
    let last_header_byte = table_regions
        .iter()
        .chain([&descriptor_range])
        .filter(|range| !range.is_empty())
        .map(|range| range.end)
        .max()
        .expect("compact-unwind header participates in the index size");

    Ok(CompactIndex {
        bytes,
        first_level,
        common,
        personalities,
        last_header_byte,
    })
}

impl CompactIndex<'_> {
    /// The rows of every second-level page, with the first-level rows that
    /// bound the page. The index ordering and each page are checked; the
    /// LSDA descriptors are not read.
    fn visit_pages(
        &self,
        mut visit: impl FnMut(&FirstLevel, &FirstLevel, &[UnwindRow]) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        let bytes = self.bytes;
        for pair in self.first_level.windows(2) {
            let [here, next] = pair else { unreachable!() };
            let page_limit = if next.page == 0 {
                bytes.len()
            } else {
                next.page
            };
            if here.function_offset >= next.function_offset
                || here.page < self.last_header_byte
                || !here.page.is_multiple_of(4)
                || page_limit <= here.page
                || page_limit > bytes.len()
                || next.lsda_index < here.lsda_index
                || !(next.lsda_index - here.lsda_index).is_multiple_of(8)
            {
                return Err("invalid compact-unwind first-level index ordering");
            }
            let page_end = here.page.saturating_add(PAGE_BYTES).min(page_limit);
            let rows = second_level(
                &bytes[here.page..page_end],
                here.function_offset,
                next.function_offset,
                &bytes[self.common.clone()],
                self.personalities.len() / 4,
            )?;
            visit(here, next, &rows)?;
        }
        Ok(())
    }

    fn visit_rows(
        &self,
        mut visit: impl FnMut(&UnwindRow, u32, Option<usize>) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        let bytes = self.bytes;
        self.visit_pages(|here, next, rows| {
            let mut descriptors = bytes
                .get(here.lsda_index..next.lsda_index)
                .ok_or("compact-unwind LSDA index is out of bounds")?
                .chunks_exact(8)
                .enumerate()
                .peekable();
            for (idx, row) in rows.iter().enumerate() {
                let has_lsda = row.encoding & HAS_LSDA != 0;
                let matches_owner = descriptors
                    .peek()
                    .is_some_and(|(_, raw)| word(raw, 0) == Ok(row.function_offset));
                if has_lsda != matches_owner {
                    return Err("compact-unwind LSDA descriptor disagrees with its function row");
                }
                let descriptor = has_lsda.then(|| {
                    let (index, _) = descriptors.next().expect("matching descriptor");
                    here.lsda_index + index * 8
                });
                let end = rows
                    .get(idx + 1)
                    .map_or(next.function_offset, |following| following.function_offset);
                visit(row, end, descriptor)?;
            }
            if descriptors.next().is_some() {
                return Err("unmatched or conflicting compact-unwind LSDA descriptor");
            }
            Ok(())
        })
    }
}

/// Nonzero compact-unwind function-entry rows from the verified original
/// index. The caller checks the executable mapping of each address.
pub(crate) fn function_starts(
    image_base: u64,
    compact: Section<'_>,
) -> Result<BTreeSet<u64>, &'static str> {
    check_section(image_base, compact)?;
    let mut starts = BTreeSet::new();
    read_index(compact.bytes)?.visit_rows(|row, _, _| {
        if row.encoding != 0 && row.encoding & NOT_FUNCTION_START == 0 {
            starts.insert(image_address(image_base, row.function_offset)?);
        }
        Ok(())
    })?;
    Ok(starts)
}

/// Nonzero compact-unwind function-entry rows, read from the index and its
/// second-level pages alone. [`function_starts`] also requires every LSDA
/// descriptor to agree with its row, which the owners of cleanup code need;
/// a row starts a function whether or not its descriptor can be matched.
/// The caller checks the executable mapping of each address.
pub(crate) fn function_row_starts(
    image_base: u64,
    compact: Section<'_>,
) -> Result<BTreeSet<u64>, &'static str> {
    check_section(image_base, compact)?;
    let mut starts = BTreeSet::new();
    read_index(compact.bytes)?.visit_pages(|_, _, rows| {
        for row in rows {
            if row.encoding != 0 && row.encoding & NOT_FUNCTION_START == 0 {
                starts.insert(image_address(image_base, row.function_offset)?);
            }
        }
        Ok(())
    })?;
    Ok(starts)
}

/// Parse compact-unwind version 1 for little-endian ARM64. The caller supplies
/// the verified preferred image base and original, uniquely file-backed
/// sections. Owner and target executable mappings are checked by the caller.
pub(crate) fn parse(
    image_base: u64,
    compact: Section<'_>,
    lsda: Section<'_>,
    typed: bool,
) -> Result<BTreeMap<u64, Owner>, &'static str> {
    for section in [compact, lsda] {
        check_section(image_base, section)?;
    }
    let compact_address = compact.address..compact.address + compact.bytes.len() as u64;
    let lsda_address = lsda.address..lsda.address + lsda.bytes.len() as u64;
    let compact_file = compact.file_offset..compact.file_offset + compact.bytes.len() as u64;
    let lsda_file = lsda.file_offset..lsda.file_offset + lsda.bytes.len() as u64;
    if overlaps(&compact_address, &lsda_address) || overlaps(&compact_file, &lsda_file) {
        return Err("overlapping Mach-O unwind sections");
    }
    let bytes = compact.bytes;
    let index = read_index(bytes)?;
    let mut owners = BTreeMap::new();
    index.visit_rows(|row, end, descriptor| {
        let Some(descriptor) = descriptor else {
            return Ok(());
        };
        let raw = &bytes[descriptor..descriptor + 8];
        let start = image_address(image_base, row.function_offset)?;
        let end = image_address(image_base, end)?;
        let lsda_address = image_address(image_base, word(raw, 4)?)?;
        let lsda_file_offset = lsda_address
            .checked_sub(lsda.address)
            .filter(|&offset| offset < lsda.bytes.len() as u64)
            .and_then(|offset| lsda.file_offset.checked_add(offset));
        let personality_index = ((row.encoding & PERSONALITY_MASK) >> 28) as usize;
        let personality = if typed && personality_index != 0 {
            let offset = index.personalities.start + (personality_index - 1) * 4;
            Some(Personality {
                slot: image_address(image_base, word(bytes, offset)?)?,
                file_offset: compact.file_offset + offset as u64,
                bytes: bytes[offset..offset + 4]
                    .try_into()
                    .expect("four-byte compact-unwind personality"),
            })
        } else {
            None
        };
        let status = if row.encoding & NOT_FUNCTION_START != 0 {
            Err("non-entry compact-unwind LSDA ownership is unsupported")
        } else if row.encoding & PERSONALITY_MASK == 0 {
            Err("compact-unwind LSDA has no personality index")
        } else if lsda_file_offset.is_none() {
            Err("LSDA address is outside the original exception table")
        } else {
            Ok(CallSiteTable::default())
        };
        let descriptor_file_offset = compact.file_offset + descriptor as u64;
        owners.insert(
            start,
            Owner {
                start,
                end,
                descriptor_file_offset,
                descriptor_bytes: raw.try_into().expect("eight-byte descriptor"),
                lsda_address,
                lsda_file_offset,
                personality,
                status,
            },
        );
        Ok(())
    })?;

    // A neighboring descriptor limits the bytes a table can consume. Two
    // ownership records can refer to the same original table.
    let mut lsda_offsets: Vec<_> = owners
        .values()
        .filter_map(|owner| owner.lsda_file_offset)
        .collect();
    lsda_offsets.sort_unstable();
    lsda_offsets.dedup();
    let mut remaining = MAX_TOTAL_ROWS;
    for owner in owners.values_mut().filter(|owner| owner.status.is_ok()) {
        let begin = owner.lsda_file_offset.expect("mapped LSDA");
        let offset = (begin - lsda.file_offset) as usize;
        let next = lsda_offsets.partition_point(|&known| known <= begin);
        let limit = lsda_offsets
            .get(next)
            .map_or(lsda.bytes.len(), |&end| (end - lsda.file_offset) as usize);
        owner.status = parse_lsda(
            &lsda.bytes[offset..limit],
            begin,
            owner.start..owner.end,
            &mut remaining,
            typed,
        );
    }
    Ok(owners)
}

fn parse_lsda(
    bytes: &[u8],
    file_offset: u64,
    owner: Range<u64>,
    remaining_rows: &mut usize,
    typed: bool,
) -> Result<CallSiteTable, &'static str> {
    let Some(header) = bytes.first_chunk::<3>() else {
        return Err("truncated LSDA header");
    };
    if header[0] != OMIT {
        return Err("unsupported LSDA header encoding");
    }
    let (encoding_at, type_table_base) = match header[1] {
        OMIT => (2, None),
        DARWIN_TYPE_ENCODING if typed => {
            let (displacement, used) =
                read_uleb(&bytes[2..]).ok_or("invalid LSDA type-table offset")?;
            let end = 2 + used;
            // TTBase is relative to the end of its ULEB. Type pointers are
            // indexed backward from it and are never dereferenced here.
            let base = (end as u64)
                .checked_add(displacement)
                .filter(|&base| base <= bytes.len() as u64)
                .ok_or("LSDA type-table base is outside its original range")?;
            (end, Some(base as usize))
        }
        _ => return Err("unsupported LSDA header encoding"),
    };
    if bytes.get(encoding_at) != Some(&ULEB128) {
        return Err("unsupported LSDA header encoding");
    }
    let start = encoding_at + 1;
    let (len, used) = read_uleb(&bytes[start..]).ok_or("truncated LSDA call-site length")?;
    let at = start + used;
    let len = usize::try_from(len).map_err(|_| "excessive LSDA call-site length")?;
    let limit = type_table_base.unwrap_or(bytes.len());
    let end = at
        .checked_add(len)
        .filter(|&end| end <= limit)
        .ok_or("LSDA call-site table extends past its original range")?;
    let table = &bytes[at..end];
    let mut rows = Vec::new();
    let mut cursor = 0;
    let mut previous_end = owner.start;
    while cursor < table.len() {
        if rows.len() >= MAX_OWNER_ROWS || *remaining_rows == 0 {
            return Err("LSDA call-site rows exceed the inspection limit");
        }
        // Malformed rows also spend inspection work.
        *remaining_rows -= 1;
        let row_start = cursor;
        let mut values = [0u64; 4];
        for value in &mut values {
            let (decoded, used) =
                read_uleb(&table[cursor..]).ok_or("invalid LSDA call-site row")?;
            *value = decoded;
            cursor += used;
        }
        let [start, size, landing, action] = values;
        if action != 0 && type_table_base.is_none() {
            return Err("LSDA catch and filter actions are unsupported");
        }
        if landing != 0
            && let (Some(action), Some(base)) = (action.checked_sub(1), type_table_base)
            && action >= (base - end) as u64
        {
            return Err("LSDA action offset is outside its original range");
        }
        let protected_start = owner
            .start
            .checked_add(start)
            .ok_or("LSDA protected address overflow")?;
        let protected_end = protected_start
            .checked_add(size)
            .ok_or("LSDA protected address overflow")?;
        if protected_start < previous_end
            || protected_end > owner.end
            || !protected_start.is_multiple_of(4)
            || !protected_end.is_multiple_of(4)
            || (size == 0 && landing != 0)
        {
            return Err("invalid or overlapping LSDA protected ranges");
        }
        let landing_pad = if landing == 0 {
            None
        } else {
            Some(
                owner
                    .start
                    .checked_add(landing)
                    .filter(|&pad| pad < owner.end && pad.is_multiple_of(4))
                    .ok_or("LSDA landing pad is outside the aligned owner range")?,
            )
        };
        rows.push(CallSite {
            protected_start,
            protected_end,
            landing_pad,
            action: NonZeroU64::new(action),
            file_offset: file_offset + (at + row_start) as u64,
            bytes: table[row_start..cursor].to_vec(),
        });
        previous_end = protected_end;
    }
    Ok(CallSiteTable {
        rows,
        type_table_base: type_table_base.map(|base| file_offset + base as u64),
        header: type_table_base.map_or_else(Vec::new, |_| bytes[..at].to_vec()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: u64 = 0x1000_0000;
    const LSDA: [u8; 16] = [0xff, 0xff, 1, 12, 0, 4, 12, 0, 4, 4, 0, 0, 8, 8, 16, 0];

    fn put32(out: &mut [u8], at: usize, value: u32) {
        out[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }

    fn put16(out: &mut [u8], at: usize, value: u16) {
        out[at..at + 2].copy_from_slice(&value.to_le_bytes());
    }

    fn compact(compressed: bool) -> Vec<u8> {
        let mut bytes = vec![0; 92];
        // Header, common encodings, personality, then the first-level pair.
        for (index, value) in [
            1,
            28,
            1,
            32,
            1,
            36,
            2,
            0x0200_0000,
            0x400,
            0x100,
            68,
            60,
            0x141,
            0,
            68,
            0x100,
            0x300,
        ]
        .into_iter()
        .enumerate()
        {
            put32(&mut bytes, index * 4, value);
        }
        let page = 68;
        put32(&mut bytes, page, if compressed { 3 } else { 2 });
        put16(&mut bytes, page + 4, if compressed { 12 } else { 8 });
        put16(&mut bytes, page + 6, 2);
        if compressed {
            put16(&mut bytes, page + 8, 20);
            put16(&mut bytes, page + 10, 1);
            put32(&mut bytes, page + 12, 1 << 24); // First local encoding.
            put32(&mut bytes, page + 16, 0x20); // First shared encoding.
            put32(&mut bytes, page + 20, 0x5400_000f);
        } else {
            put32(&mut bytes, page + 8, 0x100);
            put32(&mut bytes, page + 12, 0x5400_000f);
            put32(&mut bytes, page + 16, 0x120);
            put32(&mut bytes, page + 20, 0x0200_0000);
        }
        bytes
    }

    fn read(compact: &[u8], lsda: &[u8]) -> Result<BTreeMap<u64, Owner>, &'static str> {
        parse(
            BASE,
            Section {
                address: BASE + 0x200,
                file_offset: 0x8200,
                bytes: compact,
            },
            Section {
                address: BASE + 0x300,
                file_offset: 0x8300,
                bytes: lsda,
            },
            true,
        )
    }

    #[test]
    fn function_starts_require_nonzero_entry_rows_in_both_page_layouts() {
        let starts = |bytes: &[u8]| {
            function_starts(
                BASE,
                Section {
                    address: BASE + 0x200,
                    file_offset: 0x8200,
                    bytes,
                },
            )
        };
        for compressed in [false, true] {
            let mut bytes = compact(compressed);
            assert_eq!(
                starts(&bytes).unwrap(),
                BTreeSet::from([BASE + 0x100, BASE + 0x120])
            );
            let encoding = if compressed { 28 } else { 88 };
            for rejected in [0, 0x0200_0000 | NOT_FUNCTION_START] {
                put32(&mut bytes, encoding, rejected);
                assert_eq!(starts(&bytes).unwrap(), BTreeSet::from([BASE + 0x100]));
            }
            put32(&mut bytes, 60, 0x104); // LSDA descriptor owner disagrees.
            assert!(starts(&bytes).is_err());
        }
    }

    #[test]
    fn function_row_starts_do_not_depend_on_the_lsda_descriptors() {
        let rows = |bytes: &[u8]| {
            function_row_starts(
                BASE,
                Section {
                    address: BASE + 0x200,
                    file_offset: 0x8200,
                    bytes,
                },
            )
        };
        for compressed in [false, true] {
            let mut bytes = compact(compressed);
            let both = BTreeSet::from([BASE + 0x100, BASE + 0x120]);
            assert_eq!(rows(&bytes).unwrap(), both);
            put32(&mut bytes, 60, 0x104); // LSDA descriptor owner disagrees.
            assert_eq!(rows(&bytes).unwrap(), both);
            // A row that is no function start is still left out, and a
            // page that is not in order still fails.
            let encoding = if compressed { 28 } else { 88 };
            put32(&mut bytes, encoding, 0x0200_0000 | NOT_FUNCTION_START);
            assert_eq!(rows(&bytes).unwrap(), BTreeSet::from([BASE + 0x100]));
            put32(&mut bytes, 36, 0x400); // First-level rows out of order.
            assert!(rows(&bytes).is_err());
        }
    }

    #[test]
    fn retains_identical_cleanup_bytes_with_either_index_layout() {
        let mut expected = None;
        for compressed in [false, true] {
            let result = read(&compact(compressed), &LSDA).unwrap();
            let owner = &result[&(BASE + 0x100)];
            assert_eq!(result.len(), 1);
            assert_eq!(owner.start, BASE + 0x100);
            assert_eq!(owner.end, BASE + 0x120);
            assert_eq!(owner.descriptor_bytes, [0, 1, 0, 0, 0, 3, 0, 0]);
            assert_eq!(owner.descriptor_file_offset, 0x823c);
            assert_eq!(owner.lsda_address, BASE + 0x300);
            assert_eq!(owner.lsda_file_offset, Some(0x8300));
            let rows = &owner.status.as_ref().unwrap().rows;
            assert_eq!(rows.len(), 3);
            assert_eq!(rows[0].protected_start, BASE + 0x100);
            assert_eq!(rows[0].protected_end, BASE + 0x104);
            assert_eq!(rows[0].landing_pad, Some(BASE + 0x10c));
            assert_eq!(rows[0].file_offset, 0x8304);
            assert_eq!(rows[0].bytes, [0, 4, 12, 0]);
            assert_eq!(rows[1].landing_pad, None);
            assert_eq!(rows[2].landing_pad, Some(BASE + 0x110));
            if let Some(expected) = &expected {
                assert_eq!(expected, &result);
            } else {
                expected = Some(result);
            }
        }
    }

    #[test]
    fn rejects_bad_indexes_and_ambiguous_ownership() {
        for (at, word, reason) in [
            (20, 28, "overlapping compact-unwind index sections"),
            (
                56,
                60,
                "compact-unwind LSDA descriptor disagrees with its function row",
            ),
            (40, 64, "invalid compact-unwind first-level index ordering"),
            (
                60,
                0x104,
                "compact-unwind LSDA descriptor disagrees with its function row",
            ),
            (
                80,
                255 << 24,
                "invalid compact-unwind compressed encoding index",
            ),
            (
                84,
                0x44,
                "invalid compact-unwind function ordering or personality index",
            ),
        ] {
            let mut bytes = compact(true);
            put32(&mut bytes, at, word);
            assert_eq!(read(&bytes, &LSDA).unwrap_err(), reason, "at={at}");
        }
    }

    #[test]
    fn retains_owner_when_original_call_site_data_is_unusable() {
        for (offset, value, reason) in [
            (1, 0, "unsupported LSDA header encoding"),
            (
                3,
                13,
                "LSDA call-site table extends past its original range",
            ),
            (6, 32, "LSDA landing pad is outside the aligned owner range"),
            (7, 1, "LSDA catch and filter actions are unsupported"),
            (8, 0, "invalid or overlapping LSDA protected ranges"),
            (15, 0x80, "invalid LSDA call-site row"),
        ] {
            let mut lsda = LSDA;
            lsda[offset] = value;
            let owners = read(&compact(true), &lsda).unwrap();
            let owner = &owners[&(BASE + 0x100)];
            assert_eq!(owner.status, Err(reason), "offset={offset}");
        }
    }

    #[test]
    fn typed_lsda_keeps_cleanup_rows_and_unresolved_actions_separate() {
        let lsda = [
            0xff, 0x9b, 21, 1, 12, // TTBase at byte 24
            0, 4, 12, 0, // First cleanup
            4, 4, 16, 1, // Typed action
            8, 8, 20, 0, // Another cleanup
            1, 0, 0, 0, 0, 0, 0, // Action/type area
        ];
        let owner_range = BASE + 0x100..BASE + 0x120;
        let parse =
            |bytes: &[u8], typed| parse_lsda(bytes, 0x8300, owner_range.clone(), &mut 3, typed);
        let table = parse(&lsda, true).unwrap();
        assert_eq!(table.type_table_base, Some(0x8318));
        assert_eq!(table.header, &lsda[..5]);
        assert_eq!(table.rows.len(), 3);
        assert_eq!(table.rows[0].landing_pad, Some(BASE + 0x10c));
        assert_eq!(table.rows[0].action, None);
        assert_eq!(table.rows[1].landing_pad, Some(BASE + 0x110));
        assert_eq!(table.rows[1].action, NonZeroU64::new(1));
        assert_eq!(table.rows[1].bytes, [4, 4, 16, 1]);
        assert_eq!(table.rows[1].file_offset, 0x8309);
        assert_eq!(table.rows[2].landing_pad, Some(BASE + 0x114));
        assert_eq!(table.rows[2].action, None);
        assert_eq!(parse(&lsda, false), Err("unsupported LSDA header encoding"));
        for (index, value, reason) in [
            (
                2,
                13,
                "LSDA call-site table extends past its original range",
            ),
            (2, 22, "LSDA type-table base is outside its original range"),
            (3, 3, "unsupported LSDA header encoding"),
            (12, 12, "LSDA action offset is outside its original range"),
        ] {
            let mut damaged = lsda;
            damaged[index] = value;
            assert_eq!(parse(&damaged, true), Err(reason), "index={index}");
        }
        assert_eq!(
            parse_lsda(&lsda, 0x8300, owner_range, &mut 2, true),
            Err("LSDA call-site rows exceed the inspection limit")
        );
    }

    #[test]
    fn absent_section_does_not_fabricate_file_offsets() {
        let bytes = compact(true);
        let owners = parse(
            BASE,
            Section {
                address: BASE + 0x200,
                file_offset: 0x8200,
                bytes: &bytes,
            },
            Section {
                address: 0,
                file_offset: 0,
                bytes: &[],
            },
            true,
        )
        .unwrap();
        assert_eq!(owners[&(BASE + 0x100)].lsda_file_offset, None);
        assert_eq!(
            owners[&(BASE + 0x100)].status,
            Err("LSDA address is outside the original exception table"),
        );
    }
}
