//! Primary ISO 9660 directory records in cooked and raw CD data images.
//!
//! ECMA-119 defines the volume descriptors, directory records and extents.
//! For raw sectors the logical block starts after the Mode 1 header or the
//! duplicated Mode 2 Form 1 subheader. Payload reads validate that geometry
//! at each sector. Declared CD-XA Form 2 audio can be copied as exact raw
//! sector bodies. Alternate directory trees, media decoding and sector
//! checksums are outside this reader's scope.

use std::{
    collections::HashSet,
    fmt::Write as _,
    io::{self, Read, Seek, SeekFrom, Write},
};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

mod ps2_boot;
pub use ps2_boot::{BootDeclaration, Ps2Boot, Ps2BootStatus};
mod xa;
pub use xa::XaStream;

const BLOCK_SIZE: usize = 2048;
const FIRST_DESCRIPTOR: u32 = 16;
const MAX_DESCRIPTOR_BLOCKS: u32 = 256;
const MAX_PAGE_SIZE: usize = 1000;
const MAX_ENTRIES: usize = 100_000;
const MAX_PATH_BYTES: usize = 4096;
const MAX_DEPTH: usize = 64;
const MAX_DIRECTORY_BYTES: u64 = 64 * 1024 * 1024;
const XA_FORM2: u16 = 1 << 12;
const XA_INTERLEAVED: u16 = 1 << 13;
const XA_CDDA: u16 = 1 << 14;
const CD_SYNC: [u8; 12] = [
    0, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Layout {
    Cooked,
    Mode1,
    Mode2Form1,
}

impl Layout {
    pub fn sector_size(self) -> u64 {
        match self {
            Self::Cooked => BLOCK_SIZE as u64,
            Self::Mode1 | Self::Mode2Form1 => 2352,
        }
    }

    pub fn data_offset(self) -> u64 {
        match self {
            Self::Cooked => 0,
            Self::Mode1 => 16,
            Self::Mode2Form1 => 24,
        }
    }

    fn sector_offset(self, lba: u32) -> u64 {
        u64::from(lba) * self.sector_size()
    }

    fn user_offset(self, lba: u32) -> u64 {
        self.sector_offset(lba) + self.data_offset()
    }

    fn mode(self) -> Option<u8> {
        match self {
            Self::Cooked => None,
            Self::Mode1 => Some(1),
            Self::Mode2Form1 => Some(2),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiscStatus {
    Complete,
    Partial,
    Unsupported,
    Failed,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscEntry {
    pub index: usize,
    pub path: String,
    pub record_offset: u64,
    pub record_size: u8,
    pub extent_lba: u32,
    pub data_lba: u32,
    pub data_file_offset: u64,
    pub size: u64,
    pub is_directory: bool,
    pub file_identifier: Vec<u8>,
    pub flags: u8,
    pub volume_sequence: u16,
    pub extended_attribute_blocks: u8,
    pub file_unit_size: u8,
    pub interleave_gap_size: u8,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub xa_attributes: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub xa_stream: Option<XaStream>,
    /// Eligibility for a supported file read, based on the metadata and the
    /// first raw Mode 2 data sector. Copying validates every contributing sector.
    pub status: DiscStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

impl DiscEntry {
    pub fn materialized_size(&self) -> u64 {
        self.xa_stream
            .as_ref()
            .map_or(self.size, XaStream::output_size)
    }

    pub fn materialized_sector_data_offset(&self, layout: Layout) -> u64 {
        if self.xa_stream.is_some() {
            xa::BODY_OFFSET
        } else {
            layout.data_offset()
        }
    }
}

#[derive(Debug, Serialize)]
pub struct DiscVolume {
    pub descriptor_offset: u64,
    pub system_identifier: String,
    pub system_identifier_bytes: [u8; 32],
    pub identifier: String,
    pub identifier_bytes: [u8; 32],
    pub xa_marker_present: bool,
    pub blocks: u32,
    pub block_size: u16,
    pub set_size: u16,
    pub sequence: u16,
    pub root_record_offset: u64,
}

#[derive(Debug, Serialize)]
pub struct DiscPage {
    pub layout: Layout,
    pub status: DiscStatus,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    pub observed_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub volume: Option<DiscVolume>,
    /// An observed BOOT2 declaration and its resolution in the primary tree.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ps2_boot: Option<Ps2Boot>,
    /// True when the parser finished scanning its primary tree traversal.
    pub scan_finished: bool,
    /// Number of entries observed in the in-scope traversal. Partial pages
    /// may omit subtrees which cannot be interpreted.
    pub total_entries: usize,
    pub offset: usize,
    pub entries: Vec<DiscEntry>,
    pub has_more: bool,
    pub next_offset: Option<usize>,
}

fn invalid(reason: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, reason.into())
}

fn unsupported(reason: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::Unsupported, reason.into())
}

fn read_at(reader: &mut (impl Read + Seek), offset: u64, buf: &mut [u8]) -> io::Result<()> {
    reader.seek(SeekFrom::Start(offset))?;
    reader.read_exact(buf)
}

/// Recognize an anchored descriptor signature without assuming a complete
/// volume or trusting the suffix of its pathname.
pub fn detect(reader: &mut (impl Read + Seek), file_len: u64) -> io::Result<Option<Layout>> {
    // A validated raw sector header is stronger evidence than a cooked
    // identifier alone, which can also occur in a raw image's system area.
    for layout in [Layout::Mode1, Layout::Mode2Form1, Layout::Cooked] {
        let offset = layout.user_offset(FIRST_DESCRIPTOR);
        if offset + 6 > file_len {
            continue;
        }
        let mut descriptor = [0; 6];
        read_at(reader, offset, &mut descriptor)?;
        if &descriptor[1..] != b"CD001" {
            continue;
        }
        if let Some(mode) = layout.mode() {
            // The mode and sync distinguish a raw data descriptor from
            // coincidental identifier bytes in a different-sized sector.
            let mut header = [0; 16];
            read_at(reader, layout.sector_offset(FIRST_DESCRIPTOR), &mut header)?;
            if header[..12] != CD_SYNC || header[15] != mode {
                continue;
            }
        }
        return Ok(Some(layout));
    }
    Ok(None)
}

fn seek_user_sector(reader: &mut (impl Read + Seek), layout: Layout, lba: u32) -> io::Result<()> {
    reader.seek(SeekFrom::Start(layout.sector_offset(lba)))?;
    let Some(mode) = layout.mode() else {
        return Ok(());
    };
    let mut header = [0; 24];
    reader.read_exact(&mut header[..layout.data_offset() as usize])?;
    if header[..12] != CD_SYNC || header[15] != mode {
        return Err(invalid(format!("invalid raw sector header at LBA {lba}")));
    }
    if mode == 2 {
        if header[16..20] != header[20..24] {
            return Err(invalid(format!("Mode 2 subheaders differ at LBA {lba}")));
        }
        if header[18] & 0x20 != 0 {
            return Err(unsupported(format!("Mode 2 Form 2 sector at LBA {lba}")));
        }
    }
    Ok(())
}

fn read_sector(
    reader: &mut (impl Read + Seek),
    layout: Layout,
    lba: u32,
    block: &mut [u8; BLOCK_SIZE],
) -> io::Result<()> {
    seek_user_sector(reader, layout, lba)?;
    reader.read_exact(block)
}

fn both_u16(bytes: &[u8]) -> io::Result<u16> {
    let value = u16::from_le_bytes([bytes[0], bytes[1]]);
    if value != u16::from_be_bytes([bytes[2], bytes[3]]) {
        return Err(invalid("16-bit little- and big-endian fields differ"));
    }
    Ok(value)
}

fn both_u32(bytes: &[u8]) -> io::Result<u32> {
    let value = u32::from_le_bytes(bytes[..4].try_into().expect("four bytes"));
    if value != u32::from_be_bytes(bytes[4..8].try_into().expect("four bytes")) {
        return Err(invalid("32-bit little- and big-endian fields differ"));
    }
    Ok(value)
}

struct Record<'a> {
    identifier: &'a [u8],
    extent_lba: u32,
    data_lba: u32,
    size: u64,
    volume_sequence: u16,
    extended_attribute_blocks: u8,
    flags: u8,
    file_unit_size: u8,
    interleave_gap_size: u8,
    xa_attributes: Option<u16>,
}

impl Record<'_> {
    fn is_directory(&self) -> bool {
        self.flags & 2 != 0
    }

    fn is_special(&self) -> bool {
        matches!(self.identifier, [0] | [1])
    }

    fn continues(&self) -> bool {
        self.flags & 0x80 != 0
    }

    fn unsupported_xa(&self) -> Option<&'static str> {
        let fields = self.xa_attributes?;
        if fields & XA_CDDA != 0 {
            Some("CD-XA declares a CD-DA audio track")
        } else if fields & XA_FORM2 != 0 {
            Some("CD-XA declares Mode 2 Form 2 data")
        } else if fields & XA_INTERLEAVED != 0 {
            Some("CD-XA declares interleaved data")
        } else {
            None
        }
    }
}

fn parse_record(bytes: &[u8]) -> io::Result<Record<'_>> {
    if bytes.len() < 34 || usize::from(bytes[0]) != bytes.len() {
        return Err(invalid("invalid directory record length"));
    }
    let identifier_len = usize::from(bytes[32]);
    let identifier_end = 33 + identifier_len;
    let padded_end = identifier_end + usize::from(identifier_len.is_multiple_of(2));
    if identifier_len == 0 || padded_end > bytes.len() {
        return Err(invalid("directory identifier exceeds its record"));
    }
    if bytes[25] & 0x60 != 0 {
        return Err(invalid("reserved directory record flag is set"));
    }
    let extent_lba = both_u32(&bytes[2..10])?;
    let extended_attribute_blocks = bytes[1];
    let data_lba = extent_lba
        .checked_add(u32::from(extended_attribute_blocks))
        .ok_or_else(|| invalid("extended attributes exceed the LBA range"))?;
    // A CD-XA System Use field starts immediately after its padded ID.
    // Some mastered images include valid per-record fields without the
    // volume-level marker. Check the per-record signature and reserved bytes.
    let xa_attributes = bytes.get(padded_end..padded_end + 14).and_then(|xa| {
        (&xa[6..8] == b"XA" && xa[9..14] == [0; 5]).then(|| u16::from_be_bytes([xa[4], xa[5]]))
    });
    Ok(Record {
        identifier: &bytes[33..identifier_end],
        extent_lba,
        data_lba,
        size: u64::from(both_u32(&bytes[10..18])?),
        volume_sequence: both_u16(&bytes[28..32])?,
        extended_attribute_blocks,
        flags: bytes[25],
        file_unit_size: bytes[26],
        interleave_gap_size: bytes[27],
        xa_attributes,
    })
}

fn display_name(raw: &[u8]) -> String {
    let mut display = String::new();
    for &byte in raw {
        if (byte.is_ascii_alphanumeric() || b".-_; ".contains(&byte)) && raw != b"." && raw != b".."
        {
            display.push(char::from(byte));
        } else {
            write!(&mut display, "%{byte:02X}").expect("writing to a string");
        }
    }
    display
}

fn check_range(lba: u32, size: u64, volume_blocks: u64) -> io::Result<()> {
    let sectors = size.div_ceil(BLOCK_SIZE as u64);
    if u64::from(lba)
        .checked_add(sectors)
        .is_none_or(|end| end > volume_blocks)
    {
        return Err(invalid(format!(
            "extent at LBA {lba} exceeds volume bounds"
        )));
    }
    Ok(())
}

fn volume_label(bytes: &[u8; 32]) -> String {
    String::from_utf8_lossy(bytes)
        .trim_end_matches([' ', '\0'])
        .to_owned()
}

struct Scanner<'a, 'observer> {
    page: &'a mut DiscPage,
    limit: usize,
    descriptors_end: u32,
    visited: HashSet<u32>,
    directory_bytes: u64,
    xa_extent_guard: Option<xa::ExtentGuard>,
    observe_entry: Option<&'observer mut dyn FnMut(&DiscEntry)>,
}

impl Scanner<'_, '_> {
    fn mark_partial(&mut self, reason: &str) {
        if self.page.status == DiscStatus::Complete {
            self.page.status = DiscStatus::Partial;
            self.page.reason = Some(reason.to_owned());
        }
    }

    fn scan(&mut self, reader: &mut (impl Read + Seek)) -> io::Result<()> {
        let layout = self.page.layout;
        let physical_blocks = self.page.observed_bytes / layout.sector_size();
        let mut primary = None;
        for lba in FIRST_DESCRIPTOR..FIRST_DESCRIPTOR + MAX_DESCRIPTOR_BLOCKS {
            if u64::from(lba) >= physical_blocks {
                return Err(invalid("unterminated volume descriptor set"));
            }
            let mut block = [0; BLOCK_SIZE];
            read_sector(reader, layout, lba, &mut block)?;
            if &block[1..6] != b"CD001" {
                return Err(invalid(format!(
                    "bad volume descriptor identifier at LBA {lba}"
                )));
            }
            if block[6] != 1 {
                return Err(unsupported(format!(
                    "unsupported descriptor version {} at LBA {lba}",
                    block[6]
                )));
            }
            match block[0] {
                0 => {} // Boot records do not select filesystem entries.
                1 => {
                    if primary.replace((lba, block)).is_some() {
                        return Err(invalid("multiple primary volume descriptors"));
                    }
                }
                2 | 3 => self.mark_partial("alternate volume descriptors were not traversed"),
                255 => {
                    self.descriptors_end = lba + 1;
                    break;
                }
                kind => self.mark_partial(&format!(
                    "volume descriptor type {kind} was not interpreted"
                )),
            }
        }
        if self.descriptors_end == 0 {
            return Err(unsupported("volume descriptor scan limit reached"));
        }
        let (lba, block) = primary.ok_or_else(|| unsupported("no primary volume descriptor"))?;
        let descriptor_offset = layout.user_offset(lba);
        let system_identifier_bytes: [u8; 32] = block[8..40].try_into().expect("system identifier");
        let identifier_bytes: [u8; 32] = block[40..72].try_into().expect("volume identifier");
        let volume = DiscVolume {
            descriptor_offset,
            system_identifier: volume_label(&system_identifier_bytes),
            system_identifier_bytes,
            identifier: volume_label(&identifier_bytes),
            identifier_bytes,
            xa_marker_present: &block[1024..1032] == b"CD-XA001",
            blocks: both_u32(&block[80..88])?,
            block_size: both_u16(&block[128..132])?,
            set_size: both_u16(&block[120..124])?,
            sequence: both_u16(&block[124..128])?,
            root_record_offset: descriptor_offset + 156,
        };
        let block_size = volume.block_size;
        let set_size = volume.set_size;
        let sequence = volume.sequence;
        let blocks = volume.blocks;
        self.page.volume = Some(volume);
        if block_size != BLOCK_SIZE as u16 {
            return Err(unsupported(format!(
                "logical block size {block_size} is unsupported"
            )));
        }
        if u64::from(blocks) > physical_blocks || blocks < self.descriptors_end {
            return Err(invalid("primary volume size is outside the image"));
        }
        if set_size != 1 || sequence != 1 {
            return Err(unsupported("multi-volume ISO 9660 is unsupported"));
        }

        if block[156] != 34 {
            return Err(invalid("invalid primary root directory record size"));
        }
        let root = parse_record(&block[156..190])?;
        if !root.is_directory() || root.identifier != [0] || root.volume_sequence != sequence {
            return Err(invalid("invalid primary root directory record"));
        }
        if root.file_unit_size != 0 || root.interleave_gap_size != 0 || root.continues() {
            return Err(unsupported("interleaved or multi-extent root directory"));
        }
        if let Some(guard) = &self.xa_extent_guard {
            guard.check(descriptor_offset + 156, &root)?;
        }
        self.walk_directory(reader, &root, "", 0, blocks)
    }

    fn remember(&mut self, entry: DiscEntry) -> io::Result<()> {
        if self.page.total_entries == MAX_ENTRIES {
            return Err(unsupported("directory entry scan limit reached"));
        }
        if let Some(reason) = &entry.reason {
            self.mark_partial(reason);
        }
        self.page.total_entries += 1;
        if let Some(observe) = &mut self.observe_entry {
            observe(&entry);
        }
        if entry.index >= self.page.offset && self.page.entries.len() < self.limit {
            self.page.entries.push(entry);
        }
        Ok(())
    }

    fn walk_directory(
        &mut self,
        reader: &mut (impl Read + Seek),
        directory: &Record<'_>,
        parent: &str,
        depth: usize,
        blocks: u32,
    ) -> io::Result<()> {
        if depth >= MAX_DEPTH {
            return Err(unsupported("directory depth limit reached"));
        }
        if directory.size == 0 || directory.data_lba < self.descriptors_end {
            return Err(invalid("directory extent is empty or overlaps descriptors"));
        }
        check_range(directory.data_lba, directory.size, blocks.into())?;
        if !self.visited.insert(directory.data_lba) {
            return Err(invalid(format!(
                "repeated directory extent at LBA {}",
                directory.data_lba
            )));
        }
        self.directory_bytes += directory.size;
        if self.directory_bytes > MAX_DIRECTORY_BYTES {
            return Err(unsupported("directory byte scan limit reached"));
        }
        let sectors = directory.size.div_ceil(BLOCK_SIZE as u64);
        let layout = self.page.layout;
        let mut continuation: Option<Vec<u8>> = None;
        for sector in 0..sectors {
            let lba = directory.data_lba + sector as u32;
            let mut block = [0; BLOCK_SIZE];
            read_sector(reader, layout, lba, &mut block)?;
            let used_bytes =
                (directory.size - sector * BLOCK_SIZE as u64).min(BLOCK_SIZE as u64) as usize;
            let mut cursor = 0;
            while cursor < used_bytes {
                let length = usize::from(block[cursor]);
                if length == 0 {
                    break;
                }
                let record_offset = layout.user_offset(lba) + cursor as u64;
                let end = cursor + length;
                let bytes = block
                    .get(cursor..end)
                    .filter(|_| end <= used_bytes)
                    .ok_or_else(|| {
                        invalid(format!(
                            "directory record crosses its block at {record_offset:#x}"
                        ))
                    })?;
                let record = parse_record(bytes).map_err(|error| {
                    invalid(format!("directory record at {record_offset:#x}: {error}"))
                })?;
                cursor = end;
                if record.is_special() {
                    if !record.is_directory() || record.continues() || continuation.is_some() {
                        return Err(invalid("invalid self or parent directory record"));
                    }
                    if record.volume_sequence != 1
                        || record.data_lba < self.descriptors_end
                        || record.size == 0
                    {
                        return Err(invalid(
                            "self or parent directory extent is outside the data area",
                        ));
                    }
                    check_range(record.data_lba, record.size, blocks.into())?;
                    if record.identifier == [0]
                        && (record.data_lba, record.size) != (directory.data_lba, directory.size)
                    {
                        return Err(invalid("self directory record disagrees with its extent"));
                    }
                    continue;
                }

                if let Some(guard) = &self.xa_extent_guard {
                    guard.check(record_offset, &record)?;
                }

                let continues = record.continues();
                let continued = continuation.take();
                if let Some(identifier) = &continued {
                    if identifier != record.identifier {
                        return Err(invalid("multi-extent records have different identifiers"));
                    }
                }
                if continues {
                    continuation = continued
                        .clone()
                        .or_else(|| Some(record.identifier.to_vec()));
                }
                let path = format!("{parent}/{}", display_name(record.identifier));
                if path.len() > MAX_PATH_BYTES {
                    return Err(unsupported("directory path length limit reached"));
                }
                let mut reason = None;
                let mut xa_stream = None;
                if record.volume_sequence != 1 {
                    reason = Some("non-local volume extent".to_owned());
                } else if layout == Layout::Mode2Form1
                    && !record.is_directory()
                    && record.file_unit_size == 0
                    && record.interleave_gap_size == 0
                    && !continues
                    && continued.is_none()
                    && record
                        .xa_attributes
                        .is_some_and(|attrs| attrs & (XA_FORM2 | XA_CDDA) == XA_FORM2)
                {
                    if record.data_lba < self.descriptors_end || record.data_lba >= blocks {
                        return Err(invalid(format!(
                            "XA file extent is outside the data area at {record_offset:#x}"
                        )));
                    }
                    check_range(record.data_lba, record.size, blocks.into())?;
                    match XaStream::inspect(reader, &record) {
                        Ok(stream) => xa_stream = Some(stream),
                        Err(error) if error.kind() == io::ErrorKind::Unsupported => {
                            reason = Some(error.to_string());
                        }
                        Err(error) => return Err(error),
                    }
                } else if let Some(xa_issue) = record.unsupported_xa() {
                    reason = Some(xa_issue.to_owned());
                } else if record.file_unit_size != 0 || record.interleave_gap_size != 0 {
                    reason = Some("interleaved extent".to_owned());
                } else if continues || continued.is_some() {
                    reason = Some("multi-extent file".to_owned());
                } else if record.size != 0 {
                    if record.data_lba < self.descriptors_end || record.data_lba >= blocks {
                        return Err(invalid(format!(
                            "file extent is outside the data area at {record_offset:#x}"
                        )));
                    }
                    if layout == Layout::Mode2Form1 && !record.is_directory() {
                        match seek_user_sector(reader, layout, record.data_lba) {
                            Ok(()) => {}
                            Err(error) if error.kind() == io::ErrorKind::Unsupported => {
                                reason = Some(error.to_string());
                            }
                            Err(error) => return Err(error),
                        }
                    }
                }
                if reason.is_none() {
                    check_range(record.data_lba, record.size, blocks.into())?;
                } else if record.volume_sequence == 1 {
                    let physical_blocks = self.page.observed_bytes / layout.sector_size();
                    let bound = if record
                        .xa_attributes
                        .is_some_and(|attrs| attrs & XA_CDDA != 0)
                    {
                        physical_blocks
                    } else {
                        blocks.into()
                    };
                    check_range(record.data_lba, u64::from(record.size != 0), bound)?;
                }
                let traversable = reason.is_none();
                self.remember(DiscEntry {
                    index: self.page.total_entries,
                    path: path.clone(),
                    record_offset,
                    record_size: length as u8,
                    extent_lba: record.extent_lba,
                    data_lba: record.data_lba,
                    data_file_offset: if xa_stream.is_some() {
                        layout.sector_offset(record.data_lba) + xa::BODY_OFFSET
                    } else {
                        layout.user_offset(record.data_lba)
                    },
                    size: record.size,
                    is_directory: record.is_directory(),
                    file_identifier: record.identifier.to_vec(),
                    flags: record.flags,
                    volume_sequence: record.volume_sequence,
                    extended_attribute_blocks: record.extended_attribute_blocks,
                    file_unit_size: record.file_unit_size,
                    interleave_gap_size: record.interleave_gap_size,
                    xa_attributes: record.xa_attributes,
                    xa_stream,
                    status: if traversable {
                        DiscStatus::Complete
                    } else {
                        DiscStatus::Unsupported
                    },
                    reason,
                })?;
                if record.is_directory() && traversable {
                    self.walk_directory(reader, &record, &path, depth + 1, blocks)?;
                }
            }
        }
        if continuation.is_some() {
            return Err(invalid("unterminated multi-extent file"));
        }
        Ok(())
    }
}

pub fn inspect(
    reader: &mut (impl Read + Seek),
    file_len: u64,
    layout: Layout,
    offset: usize,
    limit: usize,
) -> Result<DiscPage> {
    let mut config = ps2_boot::Config::default();
    let (mut page, failure) = scan_page(
        reader,
        file_len,
        layout,
        offset,
        limit,
        None,
        Some(&mut |entry| config.observe(entry)),
    )?;
    if failure.is_none()
        && let Some((mut boot, lookup)) = config.read(reader, layout)
    {
        if let Some(mut lookup) = lookup {
            // Only valid BOOT2 paths need another pass. Reuse the primary
            // traversal to keep entry ordinals identical to materialization.
            let (_, failure) = scan_page(
                reader,
                file_len,
                layout,
                0,
                0,
                None,
                Some(&mut |entry| lookup.observe(entry)),
            )?;
            lookup.finish(&mut boot, failure.is_some());
        }
        page.ps2_boot = Some(boot);
    }
    Ok(page)
}

fn scan_page(
    reader: &mut (impl Read + Seek),
    file_len: u64,
    layout: Layout,
    offset: usize,
    limit: usize,
    xa_extent_guard: Option<xa::ExtentGuard>,
    observe_entry: Option<&mut dyn FnMut(&DiscEntry)>,
) -> Result<(DiscPage, Option<io::Error>)> {
    ensure!(
        limit <= MAX_PAGE_SIZE,
        "ISO 9660 page limit exceeds {MAX_PAGE_SIZE}"
    );
    let mut page = DiscPage {
        layout,
        status: DiscStatus::Complete,
        reason: None,
        observed_bytes: file_len,
        volume: None,
        ps2_boot: None,
        scan_finished: false,
        total_entries: 0,
        offset,
        entries: Vec::new(),
        has_more: false,
        next_offset: None,
    };
    let mut scanner = Scanner {
        page: &mut page,
        limit,
        descriptors_end: 0,
        visited: HashSet::new(),
        directory_bytes: 0,
        xa_extent_guard,
        observe_entry,
    };
    let failure = match scanner.scan(reader) {
        Ok(()) => {
            page.scan_finished = true;
            None
        }
        Err(error) => {
            page.status = if page.total_entries != 0 {
                DiscStatus::Partial
            } else if error.kind() == io::ErrorKind::Unsupported {
                DiscStatus::Unsupported
            } else {
                DiscStatus::Failed
            };
            page.reason = Some(error.to_string());
            Some(error)
        }
    };
    let end = offset.saturating_add(page.entries.len());
    page.has_more = end < page.total_entries;
    page.next_offset = (limit != 0 && page.has_more).then_some(end);
    Ok((page, failure))
}

pub fn locate(
    reader: &mut (impl Read + Seek),
    file_len: u64,
    layout: Layout,
    index: usize,
) -> Result<DiscEntry> {
    let (page, failure) = scan_page(reader, file_len, layout, index, 1, None, None)?;
    if let Some(error) = failure {
        return Err(error.into());
    }
    page.entries
        .into_iter()
        .next()
        .with_context(|| format!("no ISO 9660 member at index {index}"))
}

pub fn copy_entry(
    reader: &mut (impl Read + Seek),
    file_len: u64,
    layout: Layout,
    entry: &DiscEntry,
    output: &mut impl Write,
) -> Result<u64> {
    if entry.is_directory || entry.status != DiscStatus::Complete {
        return Err(unsupported(entry.reason.as_deref().unwrap_or("member is a directory")).into());
    }
    check_range(entry.data_lba, entry.size, file_len / layout.sector_size())?;
    if let Some(stream) = &entry.xa_stream {
        let (page, failure) = scan_page(
            reader,
            file_len,
            layout,
            entry.index,
            1,
            Some(xa::ExtentGuard::new(entry, stream)),
            None,
        )?;
        if let Some(error) = failure {
            return Err(error.into());
        }
        if page.entries.first() != Some(entry) {
            return Err(invalid("XA audio directory or first sector changed").into());
        }
        return Ok(stream.copy(reader, entry.data_lba, output)?);
    }
    if entry.size == 0 {
        return Ok(0);
    }
    if layout == Layout::Cooked {
        reader.seek(SeekFrom::Start(layout.user_offset(entry.data_lba)))?;
        let copied = io::copy(&mut reader.take(entry.size), output)?;
        if copied != entry.size {
            return Err(invalid("truncated member data").into());
        }
        return Ok(copied);
    }
    let mut block = [0; BLOCK_SIZE];
    let mut remaining = entry.size;
    let mut lba = entry.data_lba;
    while remaining != 0 {
        read_sector(reader, layout, lba, &mut block)?;
        let used = remaining.min(BLOCK_SIZE as u64) as usize;
        output.write_all(&block[..used])?;
        remaining -= used as u64;
        if remaining != 0 {
            lba = lba
                .checked_add(1)
                .ok_or_else(|| invalid("member LBA overflow"))?;
        }
    }
    Ok(entry.size)
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    const BLOCKS: u32 = 30;
    const FIRST_FILE: u32 = 23;
    const FILE_SIZE: u32 = BLOCK_SIZE as u32 + 19;

    fn write_u16(dst: &mut [u8], value: u16) {
        dst[..2].copy_from_slice(&value.to_le_bytes());
        dst[2..4].copy_from_slice(&value.to_be_bytes());
    }

    fn write_u32(dst: &mut [u8], value: u32) {
        dst[..4].copy_from_slice(&value.to_le_bytes());
        dst[4..8].copy_from_slice(&value.to_be_bytes());
    }

    fn record(name: &[u8], lba: u32, size: u32, flags: u8) -> Vec<u8> {
        let length = 33 + name.len() + usize::from(name.len().is_multiple_of(2));
        let mut record = vec![0; length];
        record[0] = length as u8;
        write_u32(&mut record[2..10], lba);
        write_u32(&mut record[10..18], size);
        record[25] = flags;
        write_u16(&mut record[28..32], 1);
        record[32] = name.len() as u8;
        record[33..33 + name.len()].copy_from_slice(name);
        record
    }

    fn sector(media: &mut [u8], layout: Layout, lba: u32) -> &mut [u8] {
        let start = layout.user_offset(lba) as usize;
        &mut media[start..start + BLOCK_SIZE]
    }

    fn directory(records: &[Vec<u8>], sector: &mut [u8]) {
        sector.fill(0);
        let mut offset = 0;
        for record in records {
            sector[offset..offset + record.len()].copy_from_slice(record);
            offset += record.len();
        }
    }

    fn media(layout: Layout) -> Vec<u8> {
        let mut image = vec![0; layout.sector_offset(BLOCKS) as usize];
        if let Some(mode) = layout.mode() {
            for lba in 0..BLOCKS {
                let start = layout.sector_offset(lba) as usize;
                image[start..start + 12].copy_from_slice(&CD_SYNC);
                image[start + 15] = mode;
            }
        }
        let descriptor = sector(&mut image, layout, FIRST_DESCRIPTOR);
        descriptor[..7].copy_from_slice(b"\x01CD001\x01");
        descriptor[40..72].fill(b' ');
        descriptor[40..49].copy_from_slice(b"TEST_DISC");
        write_u32(&mut descriptor[80..88], BLOCKS);
        write_u16(&mut descriptor[120..124], 1);
        write_u16(&mut descriptor[124..128], 1);
        write_u16(&mut descriptor[128..132], BLOCK_SIZE as u16);
        descriptor[156..190].copy_from_slice(&record(&[0], 20, BLOCK_SIZE as u32, 2));
        sector(&mut image, layout, FIRST_DESCRIPTOR + 1)[..7].copy_from_slice(b"\xffCD001\x01");

        // The boot file skips one extended attribute block. Its first and
        // last logical sectors contain different data and a tail fragment.
        let mut boot = record(b"BOOT.EXE;1", FIRST_FILE - 1, FILE_SIZE, 0);
        boot[1] = 1;
        directory(
            &[
                record(&[0], 20, BLOCK_SIZE as u32, 2),
                record(&[1], 20, BLOCK_SIZE as u32, 2),
                boot,
                record(b"SUB", 21, BLOCK_SIZE as u32, 2),
            ],
            sector(&mut image, layout, 20),
        );
        directory(
            &[
                record(&[0], 21, BLOCK_SIZE as u32, 2),
                record(&[1], 20, BLOCK_SIZE as u32, 2),
                record(b"READ.ME;1", 25, 4, 0),
            ],
            sector(&mut image, layout, 21),
        );
        sector(&mut image, layout, FIRST_FILE - 1).fill(0x69);
        sector(&mut image, layout, FIRST_FILE).fill(0xa1);
        sector(&mut image, layout, FIRST_FILE + 1).fill(0x5e);
        sector(&mut image, layout, 25)[..4].copy_from_slice(b"data");
        image
    }

    fn page(image: &[u8], layout: Layout, offset: usize, limit: usize) -> Result<DiscPage> {
        inspect(
            &mut Cursor::new(image),
            image.len() as u64,
            layout,
            offset,
            limit,
        )
    }

    fn with_boot_config(
        layout: Layout,
        config: &[u8],
        config_size: u32,
        targets: &[&[u8]],
    ) -> Vec<u8> {
        let mut image = media(layout);
        let mut records = vec![
            record(&[0], 20, BLOCK_SIZE as u32, 2),
            record(&[1], 20, BLOCK_SIZE as u32, 2),
        ];
        records.extend(
            targets
                .iter()
                .enumerate()
                .map(|(index, name)| record(name, 23 + index as u32, 4, 0)),
        );
        records.push(record(b"SYSTEM.CNF;1", 27, config_size, 0));
        directory(&records, sector(&mut image, layout, 20));
        sector(&mut image, layout, 27)[..config.len()].copy_from_slice(config);
        image
    }

    #[test]
    fn ps2_boot_observation_preserves_raw_coordinates_through_pagination() -> Result<()> {
        let prefix = b"VER = 1.00\r\n";
        let line = b"  BOOT2 = cdrom0:\\GAME.ELF;2\r\n";
        let config = [prefix.as_slice(), line].concat();
        for layout in [Layout::Cooked, Layout::Mode1, Layout::Mode2Form1] {
            let image = with_boot_config(
                layout,
                &config,
                config.len() as u32,
                &[b"GAME.ELF;1", b"GAME.ELF;2"],
            );
            let observed = page(&image, layout, 2, 1)?;
            let expected = locate(&mut Cursor::new(&image), image.len() as u64, layout, 1)?;
            let boot = observed.ps2_boot.unwrap();
            assert_eq!(boot.status, Ps2BootStatus::Resolved);
            assert_eq!(boot.target, Some(expected));
            assert_eq!(boot.system_cnf.unwrap(), observed.entries[0]);
            let declaration = boot.declaration.unwrap();
            assert_eq!(declaration.cnf_offset, prefix.len());
            assert_eq!(
                declaration.file_offset,
                layout.user_offset(27) + prefix.len() as u64
            );
            assert_eq!(declaration.bytes, line);
        }
        Ok(())
    }

    #[test]
    fn ps2_boot_distinguishes_invalid_and_ambiguous_declarations_and_targets() -> Result<()> {
        let layout = Layout::Cooked;
        let cases: &[(&[u8], &[&[u8]], Ps2BootStatus)] = &[
            (
                b"BOOT2 = cdrom0:\\GAME.ELF",
                &[b"GAME.ELF;1", b"game.elf;2"],
                Ps2BootStatus::Ambiguous,
            ),
            (
                b"BOOT2 = cdrom0:\\GAME.ELF;3",
                &[b"GAME.ELF;1", b"GAME.ELF;2"],
                Ps2BootStatus::Unresolved,
            ),
            (
                b"BOOT2 = cdrom0:\\..\\GAME.ELF",
                &[b"GAME.ELF;1"],
                Ps2BootStatus::Malformed,
            ),
            (
                b"BOOT2 = mc0:\\GAME.ELF",
                &[b"GAME.ELF;1"],
                Ps2BootStatus::Unsupported,
            ),
            (
                b"BOOT2 = cdrom0:\\GAME.ELF;1\nBOOT2 = cdrom0:\\OTHER.ELF;1",
                &[b"GAME.ELF;1", b"OTHER.ELF;1"],
                Ps2BootStatus::Ambiguous,
            ),
        ];
        for &(config, targets, expected) in cases {
            let image = with_boot_config(layout, config, config.len() as u32, targets);
            let page = page(&image, layout, 0, 0)?;
            assert_eq!(page.status, DiscStatus::Complete);
            let boot = page.ps2_boot.unwrap();
            assert_eq!(boot.status, expected);
            assert!(boot.target.is_none());
            assert!(boot.declaration.is_some());
        }

        let ps1 = b"BOOT = cdrom:\\GAME.EXE;1";
        let image = with_boot_config(layout, ps1, ps1.len() as u32, &[b"GAME.EXE;1"]);
        assert!(page(&image, layout, 0, 1)?.ps2_boot.is_none());

        let image = with_boot_config(layout, b"", BLOCK_SIZE as u32 + 1, &[b"GAME.ELF;1"]);
        let oversized = page(&image, layout, 0, 0)?.ps2_boot.unwrap();
        assert_eq!(oversized.status, Ps2BootStatus::Unsupported);
        assert!(oversized.declaration.is_none());
        Ok(())
    }

    #[test]
    fn pages_and_copies_real_record_coordinates_in_each_geometry() -> Result<()> {
        for layout in [Layout::Cooked, Layout::Mode1, Layout::Mode2Form1] {
            let image = media(layout);
            let size = image.len() as u64;
            assert_eq!(detect(&mut Cursor::new(&image), size)?, Some(layout));

            let first = page(&image, layout, 0, 1)?;
            assert!(first.scan_finished);
            assert_eq!(first.status, DiscStatus::Complete);
            assert_eq!(first.total_entries, 3);
            assert_eq!(first.next_offset, Some(1));
            let volume = first.volume.as_ref().unwrap();
            assert_eq!(volume.identifier, "TEST_DISC");
            assert_eq!(
                volume.descriptor_offset,
                layout.user_offset(FIRST_DESCRIPTOR)
            );
            let boot = &first.entries[0];
            assert_eq!(boot.path, "/BOOT.EXE;1");
            assert_eq!(boot.file_identifier, b"BOOT.EXE;1");
            assert_eq!(boot.record_offset, layout.user_offset(20) + 68);
            assert_eq!(boot.record_size, 44);
            assert_eq!(boot.extent_lba, FIRST_FILE - 1);
            assert_eq!(boot.data_lba, FIRST_FILE);
            assert_eq!(boot.data_file_offset, layout.user_offset(FIRST_FILE));
            let mut bytes = Vec::new();
            assert_eq!(
                copy_entry(&mut Cursor::new(&image), size, layout, boot, &mut bytes)?,
                u64::from(FILE_SIZE)
            );
            assert_eq!(bytes[..BLOCK_SIZE], [0xa1; BLOCK_SIZE]);
            assert_eq!(bytes[BLOCK_SIZE..], [0x5e; 19]);

            let last = page(&image, layout, 1, 5)?;
            assert_eq!(last.next_offset, None);
            assert!(last.entries[0].is_directory);
            assert_eq!(last.entries[1].path, "/SUB/READ.ME;1");
            assert_eq!(last.entries[1].record_offset, layout.user_offset(21) + 68);
            assert_eq!(
                locate(&mut Cursor::new(&image), size, layout, 2)?,
                last.entries[1]
            );
            assert!(page(&image, layout, 0, MAX_PAGE_SIZE + 1).is_err());
            assert!(page(&image, layout, usize::MAX, 1)?.entries.is_empty());
        }
        Ok(())
    }

    #[test]
    fn unsupported_multi_extent_continuation_and_interleaving_stay_unreadable() -> Result<()> {
        let layout = Layout::Cooked;
        let mut image = media(layout);
        let mut interleaved = record(b"GAPS.DAT;1", 25, 32, 0);
        interleaved[26] = 1;
        interleaved[27] = 1;
        directory(
            &[
                record(&[0], 20, BLOCK_SIZE as u32, 2),
                record(&[1], 20, BLOCK_SIZE as u32, 2),
                record(b"PARTS.DAT;1", 23, BLOCK_SIZE as u32, 0x80),
                record(b"PARTS.DAT;1", 24, 8, 0),
                interleaved,
            ],
            sector(&mut image, layout, 20),
        );
        let view = page(&image, layout, 0, 10)?;
        assert!(view.scan_finished);
        assert_eq!(view.status, DiscStatus::Partial);
        assert_eq!(view.entries.len(), 3);
        for entry in &view.entries {
            assert_eq!(entry.status, DiscStatus::Unsupported);
            let size = image.len() as u64;
            let error = copy_entry(
                &mut Cursor::new(&image),
                size,
                layout,
                entry,
                &mut io::sink(),
            )
            .unwrap_err();
            assert_eq!(
                error.downcast_ref::<io::Error>().unwrap().kind(),
                io::ErrorKind::Unsupported
            );
        }
        Ok(())
    }

    #[test]
    fn cooked_projection_does_not_treat_declared_xa_form2_as_data() -> Result<()> {
        let layout = Layout::Cooked;
        let mut image = media(layout);
        let mut audio = record(b"MUSIC.XA;1", 23, BLOCK_SIZE as u32, 0);
        audio.extend_from_slice(&[0, 0, 0, 0, 0x3d, 0x55, b'X', b'A', 0, 0, 0, 0, 0, 0]);
        audio[0] = audio.len() as u8;
        directory(
            &[
                record(&[0], 20, BLOCK_SIZE as u32, 2),
                record(&[1], 20, BLOCK_SIZE as u32, 2),
                audio,
            ],
            sector(&mut image, layout, 20),
        );
        let view = page(&image, layout, 0, 10)?;
        assert!(view.scan_finished);
        assert_eq!(view.status, DiscStatus::Partial);
        assert!(!view.volume.unwrap().xa_marker_present);
        assert_eq!(view.entries[0].status, DiscStatus::Unsupported);
        assert_eq!(view.entries[0].xa_attributes, Some(0x3d55));
        assert_eq!(
            view.entries[0].reason.as_deref(),
            Some("CD-XA declares Mode 2 Form 2 data")
        );
        Ok(())
    }

    fn xa_media(overlay: bool) -> Vec<u8> {
        let layout = Layout::Mode2Form1;
        let mut image = media(layout);
        let mut audio = record(b"MUSIC.XA;1", 26, 3 * BLOCK_SIZE as u32, 0);
        audio.extend_from_slice(&[0, 0, 0, 0, 0x3d, 0x55, b'X', b'A', 0, 0, 0, 0, 0, 0]);
        audio[0] = audio.len() as u8;
        let mut records = vec![
            record(&[0], 20, BLOCK_SIZE as u32, 2),
            record(&[1], 20, BLOCK_SIZE as u32, 2),
            audio,
        ];
        if overlay {
            records.push(record(b"SHARED.XA;1", 28, BLOCK_SIZE as u32, 0));
        }
        directory(&records, sector(&mut image, layout, 20));
        for (lba, frames) in [(26, 0x26), (27, 0x27), (28, 0x28)] {
            let p = layout.sector_offset(lba) as usize;
            image[p + 12..p + 15].copy_from_slice(&[0, 2, frames]);
            if lba == 27 {
                image[p + 15] = 0;
            } else {
                let subheader = [1, (lba - 26) as u8, 0x64, 1];
                image[p + 16..p + 20].copy_from_slice(&subheader);
                image[p + 20..p + 24].copy_from_slice(&subheader);
                image[p + 24..p + 2352].fill(lba as u8);
            }
        }
        image
    }

    #[test]
    fn copies_exact_xa_sector_bodies_with_channels_and_mode0_padding() -> Result<()> {
        let layout = Layout::Mode2Form1;
        let image = xa_media(false);
        let size = image.len() as u64;
        let entry = locate(&mut Cursor::new(&image), size, layout, 0)?;
        assert_eq!(entry.size, 3 * BLOCK_SIZE as u64);
        assert_eq!(entry.data_file_offset, 26 * 2352 + 16);
        assert_eq!(entry.materialized_sector_data_offset(layout), 16);
        assert_eq!(entry.materialized_size(), 3 * 2336);
        let stream = entry.xa_stream.as_ref().unwrap();
        assert_eq!(stream.first_audio_subheader, [1, 0, 0x64, 1]);
        assert_eq!(stream.sector_count, 3);
        assert_eq!(stream.bytes_per_sector, 2336);
        let mut output = Vec::new();
        assert_eq!(
            copy_entry(&mut Cursor::new(&image), size, layout, &entry, &mut output)?,
            entry.materialized_size()
        );
        for (offset, block) in output.as_chunks::<2336>().0.iter().enumerate() {
            let p = (26 + offset) * 2352;
            assert_eq!(block, &image[p + 16..p + 2352]);
        }
        Ok(())
    }

    #[test]
    fn rejects_xa_sector_changes_and_overlapping_catalog_ranges() -> Result<()> {
        let layout = Layout::Mode2Form1;
        for (patch, kind) in [
            (&[(27 * 2352 + 16, 1)][..], io::ErrorKind::InvalidData),
            (&[(28 * 2352 + 14, 0)][..], io::ErrorKind::InvalidData),
            (&[(28 * 2352 + 16, 2)][..], io::ErrorKind::InvalidData),
            (
                &[(28 * 2352 + 16, 2), (28 * 2352 + 20, 2)][..],
                io::ErrorKind::Unsupported,
            ),
        ] {
            let mut image = xa_media(false);
            let size = image.len() as u64;
            for &(index, value) in patch {
                image[index] = value;
            }
            let entry = locate(&mut Cursor::new(&image), size, layout, 0)?;
            let error = copy_entry(
                &mut Cursor::new(&image),
                size,
                layout,
                &entry,
                &mut io::sink(),
            )
            .unwrap_err();
            assert_eq!(error.downcast_ref::<io::Error>().unwrap().kind(), kind);
        }

        let image = xa_media(true);
        let size = image.len() as u64;
        let entry = locate(&mut Cursor::new(&image), size, layout, 0)?;
        let mut output = Vec::new();
        let error =
            copy_entry(&mut Cursor::new(&image), size, layout, &entry, &mut output).unwrap_err();
        assert_eq!(
            error.downcast_ref::<io::Error>().unwrap().kind(),
            io::ErrorKind::Unsupported
        );
        assert!(output.is_empty());
        Ok(())
    }

    #[test]
    fn raw_geometry_takes_precedence_over_an_incidental_cooked_signature() -> Result<()> {
        let layout = Layout::Mode2Form1;
        let mut image = media(layout);
        let offset = Layout::Cooked.user_offset(FIRST_DESCRIPTOR) as usize;
        image[offset..offset + 7].copy_from_slice(b"\x01CD001\x01");
        assert_eq!(
            detect(&mut Cursor::new(&image), image.len() as u64)?,
            Some(layout)
        );
        Ok(())
    }

    #[test]
    fn rejects_later_form2_and_mismatched_subheader_on_copy() -> Result<()> {
        let layout = Layout::Mode2Form1;
        let mut image = media(layout);
        let size = image.len() as u64;
        let entry = locate(&mut Cursor::new(&image), size, layout, 0)?;
        let later = layout.sector_offset(FIRST_FILE + 1) as usize;
        image[later + 18] = 0x20;
        image[later + 22] = 0x20;
        let error = copy_entry(
            &mut Cursor::new(&image),
            size,
            layout,
            &entry,
            &mut io::sink(),
        )
        .unwrap_err();
        assert_eq!(
            error.downcast_ref::<io::Error>().unwrap().kind(),
            io::ErrorKind::Unsupported
        );

        image[later + 22] = 0;
        let error = copy_entry(
            &mut Cursor::new(&image),
            size,
            layout,
            &entry,
            &mut io::sink(),
        )
        .unwrap_err();
        assert_eq!(
            error.downcast_ref::<io::Error>().unwrap().kind(),
            io::ErrorKind::InvalidData
        );

        let first = layout.sector_offset(FIRST_FILE) as usize;
        image[first + 18] = 0x20;
        image[first + 22] = 0x20;
        let first = page(&image, layout, 0, 1)?;
        assert_eq!(first.status, DiscStatus::Partial);
        assert_eq!(first.entries[0].status, DiscStatus::Unsupported);
        Ok(())
    }

    #[test]
    fn refuses_bad_dual_endian_and_recursive_directory_reuse() -> Result<()> {
        let layout = Layout::Cooked;
        let mut image = media(layout);
        let size = image.len() as u64;
        sector(&mut image, layout, 20)[68 + 6] ^= 1;
        let failure = page(&image, layout, 0, 10)?;
        assert_eq!(failure.status, DiscStatus::Failed);
        assert!(failure.entries.is_empty());
        assert!(failure.reason.unwrap().contains("endian"));
        let error = locate(&mut Cursor::new(&image), size, layout, 0).unwrap_err();
        assert_eq!(
            error.downcast_ref::<io::Error>().unwrap().kind(),
            io::ErrorKind::InvalidData
        );

        directory(
            &[
                record(&[0], 20, BLOCK_SIZE as u32, 2),
                record(&[1], 20, BLOCK_SIZE as u32, 2),
                record(b"CYCLE", 20, BLOCK_SIZE as u32, 2),
            ],
            sector(&mut image, layout, 20),
        );
        let cycle = page(&image, layout, 0, 10)?;
        assert!(!cycle.scan_finished);
        assert_eq!(cycle.status, DiscStatus::Partial);
        assert_eq!(cycle.entries.len(), 1);
        assert!(cycle.reason.unwrap().contains("repeated directory extent"));
        assert!(locate(&mut Cursor::new(&image), size, layout, 0).is_err());
        Ok(())
    }
}
