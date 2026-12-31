//! Read-only inspection and bounded materialization of UDIF block maps.

use std::io::{self, Read, Seek, SeekFrom, Write};

use anyhow::{Context, Result, bail, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use flate2::{Decompress, FlushDecompress, Status};
use quick_xml::{Reader, events::Event};
use serde::Serialize;

const FOOTER_SIZE: usize = 512;
const MAX_XML_BYTES: u64 = 16 * 1024 * 1024;
const MAX_XML_DEPTH: usize = 32;
const MAX_MAP_PREVIEWS: usize = 32;
const MAX_RUN_PREVIEWS: usize = 8;
const BLOCK_MAP_HEADER_SIZE: usize = 204;
const RUN_SIZE: usize = 40;
const SECTOR_SIZE: u64 = 512;
const COPY_BUFFER_SIZE: usize = 32 * 1024;
const RUN_ZERO: u32 = 0;
const RUN_RAW: u32 = 1;
const RUN_SPARSE: u32 = 2;
const RUN_ZLIB: u32 = 0x8000_0005;
const RUN_LZFSE: u32 = 0x8000_0007;
/// Largest stored LZFSE run read into memory (UDIF chunks are normally 1 MiB or less).
const MAX_LZFSE_RUN_BYTES: u64 = 64 * 1024 * 1024;
/// Zero fill (zero and sparse runs, which need no stored byte) one volume
/// may add on top of [`ZERO_FILL_PER_STORED_BYTE`] times its stored bytes.
/// A blank or nearly empty disk image is mostly such runs, so the allowance
/// is not tied to the stored size alone: 1 GiB covers the blank images
/// `hdiutil create` makes at common sizes.
const ZERO_FILL_ALLOWANCE_BYTES: u64 = 1 << 30;
/// Zero fill allowed per stored byte of the same volume. System and cryptex
/// images are mostly stored data; a filesystem image with free space rarely
/// has more than a few times its stored bytes in holes. Without this bound a
/// kilobyte of block map made the caller write and hash its whole output
/// limit (32 GiB by default) of zeros.
const ZERO_FILL_PER_STORED_BYTE: u64 = 64;
/// Decoded bytes the compressed (zlib and LZFSE) runs of one volume may
/// claim per stored compressed byte, on top of [`COMPRESSED_ALLOWANCE_BYTES`].
/// Deflate cannot exceed about 1032:1, so no valid zlib run is refused;
/// LZFSE can go further only on long constant chunks, which the allowance
/// covers. Without this bound a few MiB of stored stream (or a short stream
/// with an inflated sector count) made the caller write, and hash, output up
/// to its limit (32 GiB by default) before the decoder could disagree.
const COMPRESSED_PER_STORED_BYTE: u64 = 1100;
/// Decoded bytes of compressed runs allowed beyond the ratio, per volume:
/// covers highly compressible (zeroed) chunks in otherwise small images.
const COMPRESSED_ALLOWANCE_BYTES: u64 = 1 << 30;
const RUN_COMMENT: u32 = 0x7fff_fffe;
const RUN_END: u32 = 0xffff_ffff;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DmgStatus {
    Complete,
    Partial,
    Unsupported,
    Failed,
}

/// An observed offset and length from the UDIF footer, with a file bounds check.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct DmgRange {
    pub offset: u64,
    pub length: u64,
    pub in_bounds: bool,
}

#[derive(Debug, Serialize)]
pub struct DmgFooter {
    pub offset: u64,
    pub version: u32,
    pub header_size: u32,
    pub flags: u32,
    pub running_data_fork_offset: u64,
    pub segment_number: u32,
    pub segment_count: u32,
    pub segment_id: [u8; 16],
    pub data_fork_checksum_type: u32,
    pub data_fork_checksum_bits: u32,
    pub master_checksum_type: u32,
    pub master_checksum_bits: u32,
    pub image_variant: u32,
    pub sector_count: u64,
}

#[derive(Debug, Serialize)]
pub struct DmgInspection {
    pub status: DmgStatus,
    pub warnings: Vec<&'static str>,
    pub file_size: u64,
    pub footer: DmgFooter,
    pub data_fork: DmgRange,
    pub resource_fork: DmgRange,
    pub xml: DmgRange,
    pub block_maps: DmgBlockMaps,
}

#[derive(Debug, Serialize)]
pub struct DmgBlockMaps {
    pub status: DmgStatus,
    pub declared_entries: Option<usize>,
    pub preview_truncated: bool,
    pub entries: Vec<DmgBlockMap>,
    pub malformed_entries: usize,
    pub unsupported_entries: usize,
}

#[derive(Debug, Serialize)]
pub struct DmgBlockMap {
    pub index: usize,
    pub version: u32,
    pub first_sector: u64,
    pub sector_count: u64,
    pub data_offset: u64,
    pub declared_runs: u32,
    pub runs: Vec<DmgRun>,
}

#[derive(Debug, Serialize)]
pub struct DmgRun {
    pub type_code: u32,
    pub sector_offset: u64,
    pub sector_count: u64,
    pub compressed_offset: u64,
    pub compressed_length: u64,
}

/// The extent copied from the selected BLKX map, without disk-level padding.
#[derive(Debug, Serialize)]
pub struct DmgVolume {
    pub index: usize,
    pub first_sector: u64,
    pub sector_count: u64,
    pub bytes_written: u64,
}

/// A UDIF layout or encoding outside the supported materialization formats.
#[derive(Debug)]
pub struct UnsupportedDmgVolume(String);

impl std::fmt::Display for UnsupportedDmgVolume {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl std::error::Error for UnsupportedDmgVolume {}

/// Check only the end-of-file signature. The caller's stream position is restored.
pub fn probe(reader: &mut (impl Read + Seek)) -> io::Result<bool> {
    let position = reader.stream_position()?;
    let result = (|| {
        let size = reader.seek(SeekFrom::End(0))?;
        let Some(offset) = size.checked_sub(FOOTER_SIZE as u64) else {
            return Ok(false);
        };
        reader.seek(SeekFrom::Start(offset))?;
        let mut magic = [0; 4];
        reader.read_exact(&mut magic)?;
        Ok(magic == *b"koly")
    })();
    reader.seek(SeekFrom::Start(position))?;
    result
}

/// Read the footer and a bounded metadata region. All sector and compressed
/// offsets in block maps are verbatim values relative to their UDIF fields.
/// Layout reference: libdmg-hfsplus includes/dmg/dmg.h (UDIFResourceFile and BLKXTable).
pub fn inspect(reader: &mut (impl Read + Seek)) -> Result<DmgInspection> {
    inspect_with_selection(reader, None)
}

fn inspect_with_selection(
    reader: &mut (impl Read + Seek),
    selected_index: Option<usize>,
) -> Result<DmgInspection> {
    let file_size = reader.seek(SeekFrom::End(0))?;
    let Some(footer_offset) = file_size.checked_sub(FOOTER_SIZE as u64) else {
        bail!("file is too short for a UDIF footer");
    };
    reader.seek(SeekFrom::Start(footer_offset))?;
    let mut bytes = [0; FOOTER_SIZE];
    reader.read_exact(&mut bytes)?;
    ensure!(bytes.starts_with(b"koly"), "UDIF koly footer not found");
    let range = |at| {
        let offset = be64(&bytes, at);
        let length = be64(&bytes, at + 8);
        let in_bounds = offset
            .checked_add(length)
            .is_some_and(|end| end <= footer_offset);
        DmgRange {
            offset,
            length,
            in_bounds,
        }
    };
    let footer = DmgFooter {
        offset: footer_offset,
        version: be32(&bytes, 4),
        header_size: be32(&bytes, 8),
        flags: be32(&bytes, 12),
        running_data_fork_offset: be64(&bytes, 16),
        segment_number: be32(&bytes, 56),
        segment_count: be32(&bytes, 60),
        segment_id: bytes[64..80].try_into()?,
        data_fork_checksum_type: be32(&bytes, 80),
        data_fork_checksum_bits: be32(&bytes, 84),
        master_checksum_type: be32(&bytes, 352),
        master_checksum_bits: be32(&bytes, 356),
        image_variant: be32(&bytes, 488),
        sector_count: be64(&bytes, 492),
    };
    let mut report = DmgInspection {
        status: DmgStatus::Complete,
        warnings: Vec::new(),
        file_size,
        footer,
        data_fork: range(24),
        resource_fork: range(40),
        xml: range(216),
        block_maps: DmgBlockMaps::with_status(DmgStatus::Unsupported),
    };
    if report.footer.version != 4 {
        report.status = DmgStatus::Unsupported;
        report.warnings.push("unsupported UDIF footer version");
        return Ok(report);
    }
    if report.footer.header_size != FOOTER_SIZE as u32 {
        report.status = DmgStatus::Failed;
        report.warnings.push("invalid UDIF footer size");
        return Ok(report);
    }
    if !report.data_fork.in_bounds || !report.resource_fork.in_bounds || !report.xml.in_bounds {
        report.status = DmgStatus::Partial;
        report
            .warnings
            .push("a declared UDIF range extends outside the file data preceding the footer");
    }
    if report.footer.segment_count > 1 {
        report.status = DmgStatus::Partial;
        report
            .warnings
            .push("footer describes one segment of a multi-segment UDIF image");
    }
    let xml = report.xml;
    if !xml.in_bounds {
        report.block_maps.status = DmgStatus::Failed;
    } else if xml.length == 0 {
        report.warnings.push("footer declares no XML property list");
    } else if xml.length > MAX_XML_BYTES {
        report
            .warnings
            .push("XML property list exceeds the 16 MiB inspection limit");
    } else {
        reader.seek(SeekFrom::Start(xml.offset))?;
        let mut metadata = vec![0; xml.length as usize];
        reader.read_exact(&mut metadata)?;
        if metadata.starts_with(b"bplist")
            || metadata.starts_with(&[0xfe, 0xff])
            || metadata.starts_with(&[0xff, 0xfe])
        {
            report
                .warnings
                .push("unsupported UDIF property list encoding");
        } else {
            match parse_xml(&metadata, selected_index) {
                Ok(maps) => {
                    if maps.declared_entries.is_none() {
                        report
                            .warnings
                            .push("XML property list contains no supported blkx array");
                    }
                    if maps.preview_truncated {
                        report
                            .warnings
                            .push("block-map preview is limited to 32 maps and eight runs per map");
                    }
                    report.block_maps = maps;
                }
                Err(_) => {
                    report.block_maps.status = DmgStatus::Failed;
                    report
                        .warnings
                        .push("invalid or over-nested UDIF XML block-map metadata");
                }
            }
        }
    }
    if report.block_maps.status != DmgStatus::Complete {
        report.status = DmgStatus::Partial;
    }
    Ok(report)
}

/// Write the selected BLKX map as raw sectors starting at volume-relative sector zero.
/// The byte limit applies independently to the decoded output and the stored run data.
/// A failed read, decode, or write can leave partial output. Stage the result before publishing.
pub fn materialize_volume(
    source: &mut (impl Read + Seek),
    output: &mut impl Write,
    index: usize,
    max_bytes: u64,
) -> Result<DmgVolume> {
    let report = inspect_with_selection(source, Some(index))?;
    ensure!(
        report.footer.header_size == FOOTER_SIZE as u32,
        "invalid UDIF footer size"
    );
    if report.footer.version != 4 {
        return Err(UnsupportedDmgVolume("unsupported UDIF footer version".into()).into());
    }
    ensure!(
        report.footer.segment_count <= 1
            && report.footer.segment_number <= 1
            && report.footer.running_data_fork_offset == 0,
        UnsupportedDmgVolume("unsupported segmented UDIF image".into())
    );
    ensure!(report.data_fork.in_bounds, "invalid UDIF data fork range");
    ensure!(
        report.xml.length <= MAX_XML_BYTES,
        "UDIF property list exceeds the metadata byte limit"
    );
    ensure!(
        report.block_maps.status != DmgStatus::Failed,
        "invalid UDIF block-map metadata"
    );
    ensure!(
        report.block_maps.unsupported_entries == 0,
        UnsupportedDmgVolume(format!(
            "unsupported UDIF block-map version at index {index}"
        ))
    );
    ensure!(
        report.block_maps.malformed_entries == 0,
        "invalid UDIF block-map at index {index}"
    );
    ensure!(
        report.block_maps.declared_entries.is_some(),
        UnsupportedDmgVolume("unsupported UDIF block-map metadata".into())
    );
    let mut map = report
        .block_maps
        .entries
        .into_iter()
        .next()
        .with_context(|| format!("UDIF block-map index {index} is out of range"))?;
    let data_fork = report.data_fork;
    let data_end = data_fork.offset + data_fork.length;
    for region in [report.xml, report.resource_fork] {
        ensure!(region.in_bounds, "invalid UDIF metadata range");
        ensure!(
            data_fork.length == 0
                || region.length == 0
                || data_end <= region.offset
                || region.offset + region.length <= data_fork.offset,
            "UDIF metadata overlaps the data fork"
        );
    }
    ensure!(
        map.first_sector
            .checked_add(map.sector_count)
            .is_some_and(|end| end <= report.footer.sector_count),
        "UDIF block-map sectors exceed the image extent"
    );
    let bytes_written = map
        .sector_count
        .checked_mul(SECTOR_SIZE)
        .filter(|length| *length <= max_bytes)
        .context("UDIF volume exceeds the output byte limit")?;
    let data_start = data_fork
        .offset
        .checked_add(map.data_offset)
        .filter(|start| *start <= data_end)
        .context("invalid UDIF block-map data start")?;
    validate_volume_runs(&mut map, data_start, data_end, max_bytes)?;

    let mut decoded = [0; COPY_BUFFER_SIZE];
    let mut compressed = [0; COPY_BUFFER_SIZE];
    let mut lzfse_stored = Vec::new();
    // One LZFSE decoder (about 0.8 MB zeroed) for every run of the map.
    let mut lzfse_decoder = None;
    for run in &map.runs {
        let byte_count = run.sector_count * SECTOR_SIZE;
        if matches!(run.type_code, RUN_ZERO | RUN_SPARSE) {
            let mut remaining = byte_count;
            decoded.fill(0);
            while remaining > 0 {
                let count = remaining.min(decoded.len() as u64) as usize;
                output.write_all(&decoded[..count])?;
                remaining -= count as u64;
            }
            continue;
        }
        source.seek(SeekFrom::Start(data_start + run.compressed_offset))?;
        let mut input = source.take(run.compressed_length);
        if run.type_code == RUN_RAW {
            ensure!(
                io::copy(&mut input, output)? == byte_count,
                "truncated UDIF raw run"
            );
        } else if run.type_code == RUN_LZFSE {
            lzfse_run(
                &mut input,
                output,
                &mut lzfse_stored,
                &mut lzfse_decoder,
                byte_count,
            )
            .with_context(|| format!("invalid UDIF LZFSE run at sector {}", run.sector_offset))?;
        } else {
            inflate_run(
                &mut input,
                output,
                &mut compressed,
                &mut decoded,
                byte_count,
            )
            .with_context(|| format!("invalid UDIF zlib run at sector {}", run.sector_offset))?;
        }
    }
    Ok(DmgVolume {
        index,
        first_sector: map.first_sector,
        sector_count: map.sector_count,
        bytes_written,
    })
}

fn validate_volume_runs(
    map: &mut DmgBlockMap,
    data_start: u64,
    data_end: u64,
    max_bytes: u64,
) -> Result<()> {
    ensure!(
        map.runs.last().is_some_and(|run| run.type_code == RUN_END),
        "missing UDIF block-map terminator"
    );
    let terminator = map.runs.pop().expect("validated terminator");
    ensure!(
        terminator.sector_count == 0 && terminator.compressed_length == 0,
        "invalid UDIF block-map terminator"
    );
    for run in &map.runs {
        ensure!(
            run.type_code != RUN_END,
            "unexpected UDIF block-map terminator"
        );
        if run.type_code == RUN_COMMENT {
            ensure!(
                run.sector_count == 0 && run.compressed_length == 0,
                "invalid UDIF block-map comment"
            );
        }
    }
    map.runs.retain(|run| run.type_code != RUN_COMMENT);
    map.runs.sort_unstable_by_key(|run| run.sector_offset);
    let mut next_sector = 0u64;
    let mut stored_bytes = 0u64;
    let mut zero_fill_bytes = 0u64;
    let mut compressed_stored = 0u64;
    let mut compressed_decoded = 0u64;
    let mut stored_ranges = Vec::new();
    for run in &map.runs {
        ensure!(
            run.sector_count > 0 && run.sector_offset == next_sector,
            "UDIF block-map has a gap, overlap, or empty run at sector {next_sector}"
        );
        next_sector = next_sector
            .checked_add(run.sector_count)
            .filter(|end| *end <= map.sector_count)
            .context("UDIF run exceeds the block-map sector extent")?;
        match run.type_code {
            RUN_ZERO | RUN_SPARSE => {
                ensure!(run.compressed_length == 0, "UDIF zero run has stored data");
                zero_fill_bytes = run
                    .sector_count
                    .checked_mul(SECTOR_SIZE)
                    .and_then(|bytes| zero_fill_bytes.checked_add(bytes))
                    .context("UDIF zero run length overflows")?;
                continue;
            }
            RUN_RAW => ensure!(
                run.compressed_length == run.sector_count * SECTOR_SIZE,
                "UDIF raw run length does not match its sector count"
            ),
            RUN_ZLIB => ensure!(
                run.compressed_length > 0,
                "UDIF zlib run has no stored data"
            ),
            RUN_LZFSE => ensure!(
                run.compressed_length > 0 && run.compressed_length <= MAX_LZFSE_RUN_BYTES,
                "UDIF LZFSE run stored length is empty or above {MAX_LZFSE_RUN_BYTES} bytes"
            ),
            code => bail!(UnsupportedDmgVolume(format!(
                "unsupported UDIF block run type {code:#010x}"
            ))),
        }
        let start = data_start
            .checked_add(run.compressed_offset)
            .context("UDIF run offset overflows")?;
        let end = start
            .checked_add(run.compressed_length)
            .filter(|end| *end <= data_end)
            .context("UDIF run exceeds the data fork extent")?;
        stored_ranges.push((start, end));
        stored_bytes = stored_bytes
            .checked_add(run.compressed_length)
            .filter(|length| *length <= max_bytes)
            .context("UDIF volume exceeds the input byte limit")?;
        if matches!(run.type_code, RUN_ZLIB | RUN_LZFSE) {
            compressed_stored += run.compressed_length; // bounded by stored_bytes
            compressed_decoded = run
                .sector_count
                .checked_mul(SECTOR_SIZE)
                .and_then(|bytes| compressed_decoded.checked_add(bytes))
                .context("UDIF compressed run length overflows")?;
        }
    }
    ensure!(
        next_sector == map.sector_count,
        "UDIF block-map does not cover its declared sectors"
    );
    let zero_fill_limit = stored_bytes
        .saturating_mul(ZERO_FILL_PER_STORED_BYTE)
        .saturating_add(ZERO_FILL_ALLOWANCE_BYTES);
    ensure!(
        zero_fill_bytes <= zero_fill_limit,
        "UDIF volume declares {zero_fill_bytes} bytes of zero fill for {stored_bytes} stored \
         bytes, above the limit of {zero_fill_limit}; the volume was not materialized"
    );
    // Finding C1-F3: the zero-fill bound above left compressed runs free to
    // claim up to the output limit from a few stored bytes.
    let compressed_limit = compressed_stored
        .saturating_mul(COMPRESSED_PER_STORED_BYTE)
        .saturating_add(COMPRESSED_ALLOWANCE_BYTES);
    ensure!(
        compressed_decoded <= compressed_limit,
        "UDIF volume declares {compressed_decoded} decoded bytes for {compressed_stored} stored \
         compressed bytes, above the limit of {compressed_limit}; the volume was not materialized"
    );
    stored_ranges.sort_unstable();
    ensure!(
        stored_ranges
            .windows(2)
            .all(|ranges| ranges[0].1 <= ranges[1].0),
        "UDIF runs overlap in the data fork"
    );
    Ok(())
}

/// Decode one LZFSE run (read whole, at most [`MAX_LZFSE_RUN_BYTES`]) into
/// exactly `expected_bytes` of output.
fn lzfse_run(
    input: &mut io::Take<impl Read>,
    output: &mut impl Write,
    stored: &mut Vec<u8>,
    decoder: &mut Option<lzfse_rust::LzfseRingDecoder>,
    expected_bytes: u64,
) -> Result<()> {
    stored.clear();
    input.read_to_end(stored)?;
    struct Bounded<'a, W: Write> {
        inner: &'a mut W,
        written: u64,
        limit: u64,
    }
    impl<W: Write> Write for Bounded<'_, W> {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            if self.written + bytes.len() as u64 > self.limit {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "LZFSE output exceeds the declared run length",
                ));
            }
            self.inner.write_all(bytes)?;
            self.written += bytes.len() as u64;
            Ok(bytes.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            self.inner.flush()
        }
    }
    let mut bounded = Bounded {
        inner: output,
        written: 0,
        limit: expected_bytes,
    };
    decoder
        .get_or_insert_with(crate::decmpfs::new_lzfse_decoder)
        .decode(&mut &stored[..], &mut bounded)
        .map_err(|error| anyhow::anyhow!("LZFSE stream: {error}"))?;
    ensure!(
        bounded.written == expected_bytes,
        "LZFSE output is shorter than the declared run"
    );
    Ok(())
}

#[cfg(test)]
mod lzfse_decoder_tests {
    use super::*;

    /// TP-L3: the runs of one block map share one LZFSE decoder.
    #[test]
    fn lzfse_runs_share_one_decoder() -> Result<()> {
        let mut stored = Vec::new();
        let mut decoder = None;
        let before = crate::decmpfs::LZFSE_DECODERS_MADE.with(std::cell::Cell::get);
        for seed in 0..3_u8 {
            let plain: Vec<u8> = (0..4096).map(|i| (i % 61) as u8 ^ seed).collect();
            let mut encoded = Vec::new();
            lzfse_rust::encode_bytes(&plain, &mut encoded)?;
            let mut input = (&encoded[..]).take(encoded.len() as u64);
            let mut output = Vec::new();
            lzfse_run(
                &mut input,
                &mut output,
                &mut stored,
                &mut decoder,
                plain.len() as u64,
            )?;
            assert_eq!(output, plain);
        }
        let made = crate::decmpfs::LZFSE_DECODERS_MADE.with(std::cell::Cell::get) - before;
        assert_eq!(made, 1, "decoders made for three runs");
        Ok(())
    }
}

fn inflate_run(
    input: &mut io::Take<impl Read>,
    output: &mut impl Write,
    compressed: &mut [u8],
    decoded: &mut [u8],
    expected_bytes: u64,
) -> Result<()> {
    let mut decoder = Decompress::new(true);
    let mut start = 0;
    let mut end = 0;
    loop {
        if start == end && input.limit() > 0 {
            let size = (compressed.len() as u64).min(input.limit()) as usize;
            input.read_exact(&mut compressed[..size])?;
            start = 0;
            end = size;
        }
        let before_in = decoder.total_in();
        let before_out = decoder.total_out();
        // One extra byte detects an oversized run without writing past its extent.
        let remaining = expected_bytes - before_out;
        let capacity = remaining.saturating_add(1).min(decoded.len() as u64) as usize;
        let status = decoder.decompress(
            &compressed[start..end],
            &mut decoded[..capacity],
            FlushDecompress::None,
        )?;
        let consumed = (decoder.total_in() - before_in) as usize;
        let produced = (decoder.total_out() - before_out) as usize;
        ensure!(
            produced as u64 <= remaining,
            "zlib output exceeds the declared run length"
        );
        output.write_all(&decoded[..produced])?;
        start += consumed;
        if status == Status::StreamEnd {
            ensure!(
                decoder.total_out() == expected_bytes,
                "zlib output is shorter than the declared run"
            );
            ensure!(
                start == end && input.limit() == 0,
                "trailing bytes in UDIF zlib run"
            );
            return Ok(());
        }
        ensure!(consumed > 0 || produced > 0, "incomplete UDIF zlib stream");
    }
}

impl DmgBlockMaps {
    fn with_status(status: DmgStatus) -> Self {
        Self {
            status,
            declared_entries: None,
            preview_truncated: false,
            entries: Vec::new(),
            malformed_entries: 0,
            unsupported_entries: 0,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    Plist,
    Root,
    Resources,
    BlockMaps,
    Entry,
    Data,
    Key,
    Other,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Key {
    None,
    Resources,
    BlockMaps,
    Data,
}

struct Element {
    role: Role,
    pending_key: Key,
    text: Vec<u8>,
}

fn parse_xml(metadata: &[u8], selected_index: Option<usize>) -> Result<DmgBlockMaps> {
    let mut reader = Reader::from_reader(metadata);
    reader.config_mut().expand_empty_elements = true;
    let mut stack: Vec<Element> = Vec::new();
    let mut report = DmgBlockMaps::with_status(DmgStatus::Unsupported);
    let mut entry = None;
    let mut seen_root = false;
    loop {
        match reader.read_event()? {
            Event::Start(tag) => {
                ensure!(stack.len() < MAX_XML_DEPTH, "XML nesting limit exceeded");
                let name = tag.name();
                let parent = stack.last_mut();
                let parent_role = parent.as_ref().map(|node| node.role);
                let key = match parent {
                    Some(node) => std::mem::replace(&mut node.pending_key, Key::None),
                    None => Key::None,
                };
                let role = match (parent_role, key, name.as_ref()) {
                    (None, _, b"plist") if !seen_root => {
                        seen_root = true;
                        Role::Plist
                    }
                    (None, _, _) => bail!("expected a single plist root"),
                    (Some(Role::Plist), _, b"dict") => Role::Root,
                    (Some(Role::Root), Key::Resources, b"dict") => Role::Resources,
                    (Some(Role::Resources), Key::BlockMaps, b"array") => {
                        ensure!(report.declared_entries.is_none(), "duplicate blkx array");
                        report.declared_entries = Some(0);
                        report.status = DmgStatus::Complete;
                        Role::BlockMaps
                    }
                    (Some(Role::BlockMaps), _, _) => {
                        let index = report.declared_entries.expect("blkx array count");
                        report.declared_entries = Some(index + 1);
                        if selected_index.is_some_and(|selected| selected != index) {
                            Role::Other
                        } else if name.as_ref() == b"dict" {
                            entry = Some((index, None));
                            Role::Entry
                        } else {
                            report.malformed_entries += 1;
                            Role::Other
                        }
                    }
                    (Some(Role::Entry), Key::Data, b"data") => Role::Data,
                    (Some(Role::Root | Role::Resources | Role::Entry), _, b"key") => Role::Key,
                    (Some(Role::Data | Role::Key), _, _) => bail!("nested markup in plist scalar"),
                    _ => Role::Other,
                };
                stack.push(Element {
                    role,
                    pending_key: Key::None,
                    text: Vec::new(),
                });
            }
            Event::Text(text) => {
                if let Some(node) = stack.last_mut() {
                    match node.role {
                        Role::Key => node.text.extend_from_slice(text.as_ref()),
                        Role::Data => node.text.extend(
                            text.iter()
                                .copied()
                                .filter(|byte| !byte.is_ascii_whitespace()),
                        ),
                        _ => {}
                    }
                } else {
                    ensure!(
                        text.iter().all(|byte| byte.is_ascii_whitespace()),
                        "text outside plist root"
                    );
                }
            }
            Event::CData(text) => {
                if let Some(node) = stack.last_mut() {
                    match node.role {
                        Role::Key => node.text.extend_from_slice(text.as_ref()),
                        Role::Data => node.text.extend(
                            text.iter()
                                .copied()
                                .filter(|byte| !byte.is_ascii_whitespace()),
                        ),
                        _ => {}
                    }
                }
            }
            Event::GeneralRef(_) => {
                ensure!(
                    !stack
                        .last()
                        .is_some_and(|node| matches!(node.role, Role::Data | Role::Key)),
                    "entity reference in block-map key or data"
                );
            }
            Event::End(_) => {
                let Some(node) = stack.pop() else {
                    bail!("unexpected plist closing tag");
                };
                match node.role {
                    Role::Key => {
                        let parent = stack.last_mut().expect("key parent");
                        parent.pending_key = match node.text.trim_ascii() {
                            b"resource-fork" => Key::Resources,
                            b"blkx" => Key::BlockMaps,
                            b"Data" => Key::Data,
                            _ => Key::None,
                        };
                    }
                    Role::Data => {
                        let (index, block_map) = entry.as_mut().expect("data entry");
                        ensure!(block_map.is_none(), "duplicate block-map data");
                        let limit = selected_index.map_or(MAX_RUN_PREVIEWS, |_| usize::MAX);
                        *block_map = Some(parse_block_map(*index, &node.text, limit));
                    }
                    Role::Entry => {
                        let (_, block_map) = entry.take().expect("block-map entry");
                        match block_map {
                            Some(Ok(map)) => {
                                if map.declared_runs as usize > map.runs.len()
                                    || report.entries.len() == MAX_MAP_PREVIEWS
                                {
                                    report.preview_truncated = true;
                                }
                                if report.entries.len() < MAX_MAP_PREVIEWS {
                                    report.entries.push(map);
                                }
                            }
                            Some(Err(DmgStatus::Unsupported)) => report.unsupported_entries += 1,
                            _ => report.malformed_entries += 1,
                        }
                    }
                    _ => {}
                }
            }
            Event::Eof => break,
            _ => {}
        }
    }
    ensure!(seen_root && stack.is_empty(), "incomplete XML plist");
    if report.preview_truncated || report.malformed_entries > 0 || report.unsupported_entries > 0 {
        report.status = DmgStatus::Partial;
    }
    Ok(report)
}

fn parse_block_map(
    index: usize,
    text: &[u8],
    run_limit: usize,
) -> std::result::Result<DmgBlockMap, DmgStatus> {
    let data = STANDARD.decode(text).map_err(|_| DmgStatus::Failed)?;
    if data.len() < BLOCK_MAP_HEADER_SIZE || !data.starts_with(b"mish") {
        return Err(DmgStatus::Failed);
    }
    let version = be32(&data, 4);
    if version != 1 {
        return Err(DmgStatus::Unsupported);
    }
    let declared_runs = be32(&data, 200);
    let records = &data[BLOCK_MAP_HEADER_SIZE..];
    if declared_runs as usize > records.len() / RUN_SIZE {
        return Err(DmgStatus::Failed);
    }
    let runs = records
        .chunks_exact(RUN_SIZE)
        .take((declared_runs as usize).min(run_limit))
        .map(|record| DmgRun {
            type_code: be32(record, 0),
            sector_offset: be64(record, 8),
            sector_count: be64(record, 16),
            compressed_offset: be64(record, 24),
            compressed_length: be64(record, 32),
        })
        .collect();
    Ok(DmgBlockMap {
        index,
        version,
        first_sector: be64(&data, 8),
        sector_count: be64(&data, 16),
        data_offset: be64(&data, 24),
        declared_runs,
        runs,
    })
}

fn be32(bytes: &[u8], at: usize) -> u32 {
    u32::from_be_bytes(bytes[at..at + 4].try_into().expect("fixed-width field"))
}

fn be64(bytes: &[u8], at: usize) -> u64 {
    u64::from_be_bytes(bytes[at..at + 8].try_into().expect("fixed-width field"))
}

#[cfg(test)]
mod zero_run_tests {
    use super::*;

    fn run(type_code: u32, sector_offset: u64, sector_count: u64) -> DmgRun {
        DmgRun {
            type_code,
            sector_offset,
            sector_count,
            compressed_offset: 0,
            compressed_length: 0,
        }
    }

    fn map(runs: Vec<DmgRun>) -> DmgBlockMap {
        let sector_count = runs.iter().map(|run| run.sector_count).sum();
        DmgBlockMap {
            index: 0,
            version: 1,
            first_sector: 0,
            sector_count,
            data_offset: 0,
            declared_runs: runs.len() as u32,
            runs,
        }
    }

    #[test]
    fn a_zero_run_without_stored_bytes_cannot_fill_the_output_limit() {
        // Finding 2-M17: 32 GiB of zero fill needs no stored byte, and the
        // only bound was the caller's output limit (32 GiB by default).
        const GIB: u64 = 1 << 30;
        let sectors = 32 * GIB / SECTOR_SIZE;
        let mut hostile = map(vec![run(RUN_ZERO, 0, sectors), run(RUN_END, sectors, 0)]);
        let error = validate_volume_runs(&mut hostile, 0, 0, 32 * GIB)
            .expect_err("32 GiB of zero fill for no stored bytes must be refused");
        let text = format!("{error:#}");
        assert!(text.contains("zero fill"), "{text}");
        assert!(text.contains("not materialized"), "{text}");

        // A blank image up to the allowance is still accepted,
        let sectors = GIB / SECTOR_SIZE;
        let mut blank = map(vec![run(RUN_ZERO, 0, sectors), run(RUN_END, sectors, 0)]);
        validate_volume_runs(&mut blank, 0, 0, 32 * GIB).unwrap();
        // one sector more is not,
        let mut over = map(vec![
            run(RUN_SPARSE, 0, sectors + 1),
            run(RUN_END, sectors + 1, 0),
        ]);
        assert!(validate_volume_runs(&mut over, 0, 0, 32 * GIB).is_err());
        // and stored data raises the limit: 64 MiB stored allows 4 GiB more.
        let stored = 64 * 1024 * 1024 / SECTOR_SIZE;
        let holes = 5 * GIB / SECTOR_SIZE;
        let mut raw = run(RUN_RAW, 0, stored);
        raw.compressed_length = stored * SECTOR_SIZE;
        let end = stored + holes;
        let mut mixed = map(vec![
            raw,
            run(RUN_ZERO, stored, holes),
            run(RUN_END, end, 0),
        ]);
        validate_volume_runs(&mut mixed, 0, stored * SECTOR_SIZE, 32 * GIB).unwrap();
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    fn bare_run(type_code: u32, sector_offset: u64, sector_count: u64, stored: u64) -> DmgRun {
        DmgRun {
            type_code,
            sector_offset,
            sector_count,
            compressed_offset: 0,
            compressed_length: stored,
        }
    }

    fn bare_map(runs: Vec<DmgRun>) -> DmgBlockMap {
        let sector_count = runs.iter().map(|run| run.sector_count).sum();
        DmgBlockMap {
            index: 0,
            version: 1,
            first_sector: 0,
            sector_count,
            data_offset: 0,
            declared_runs: runs.len() as u32,
            runs,
        }
    }

    #[test]
    fn a_zero_run_without_stored_bytes_cannot_fill_the_output_limit() {
        // Finding 2-M17: 32 GiB of zero fill needs no stored byte.
        const GIB: u64 = 1 << 30;
        let sectors = 32 * GIB / SECTOR_SIZE;
        let mut hostile = bare_map(vec![
            bare_run(RUN_ZERO, 0, sectors, 0),
            bare_run(RUN_END, sectors, 0, 0),
        ]);
        let error = validate_volume_runs(&mut hostile, 0, 0, 32 * GIB)
            .expect_err("32 GiB of zero fill for no stored bytes must be refused");
        let text = format!("{error:#}");
        assert!(text.contains("zero fill"), "{text}");
        assert!(text.contains("not materialized"), "{text}");
        let sectors = GIB / SECTOR_SIZE;
        let mut blank = bare_map(vec![
            bare_run(RUN_ZERO, 0, sectors, 0),
            bare_run(RUN_END, sectors, 0, 0),
        ]);
        validate_volume_runs(&mut blank, 0, 0, 32 * GIB).unwrap();
        let mut over = bare_map(vec![
            bare_run(RUN_SPARSE, 0, sectors + 1, 0),
            bare_run(RUN_END, sectors + 1, 0, 0),
        ]);
        assert!(validate_volume_runs(&mut over, 0, 0, 32 * GIB).is_err());
    }

    #[test]
    fn compressed_runs_cannot_claim_output_far_beyond_their_stored_bytes() {
        // Finding C1-F3: a 1 MiB zlib or LZFSE run claiming 32 GiB passed
        // validation, so materialization wrote up to the output limit.
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        for code in [RUN_ZLIB, RUN_LZFSE] {
            let sectors = 32 * GIB / SECTOR_SIZE;
            let mut hostile = bare_map(vec![
                bare_run(code, 0, sectors, MIB),
                bare_run(RUN_END, sectors, 0, 0),
            ]);
            let error = validate_volume_runs(&mut hostile, 0, MIB, 32 * GIB)
                .expect_err("32 GiB from 1 MiB of compressed data must be refused");
            let text = format!("{error:#}");
            assert!(text.contains("stored compressed bytes"), "{text}");
            assert!(text.contains("not materialized"), "{text}");
        }
        // Deflate's best case (about 1032:1) on 1 MiB stored still passes,
        let sectors = 1032 * MIB / SECTOR_SIZE;
        let mut deflate_max = bare_map(vec![
            bare_run(RUN_ZLIB, 0, sectors, MIB),
            bare_run(RUN_END, sectors, 0, 0),
        ]);
        validate_volume_runs(&mut deflate_max, 0, MIB, 32 * GIB).unwrap();
        // and so do highly compressible chunks within the allowance.
        let sectors = GIB / SECTOR_SIZE;
        let mut zeroed = bare_map(vec![
            bare_run(RUN_LZFSE, 0, sectors, 1),
            bare_run(RUN_END, sectors, 0, 0),
        ]);
        validate_volume_runs(&mut zeroed, 0, 1, 32 * GIB).unwrap();
    }

    fn image(xml: &[u8]) -> Vec<u8> {
        let mut footer = [0; FOOTER_SIZE];
        footer[..4].copy_from_slice(b"koly");
        footer[4..8].copy_from_slice(&4u32.to_be_bytes());
        footer[8..12].copy_from_slice(&(FOOTER_SIZE as u32).to_be_bytes());
        let mut bytes = vec![0; 32];
        footer[32..40].copy_from_slice(&32u64.to_be_bytes());
        footer[216..224].copy_from_slice(&32u64.to_be_bytes());
        footer[224..232].copy_from_slice(&(xml.len() as u64).to_be_bytes());
        footer[492..500].copy_from_slice(&4u64.to_be_bytes());
        bytes.extend_from_slice(xml);
        bytes.extend_from_slice(&footer);
        bytes
    }

    fn plist(map: &[u8]) -> String {
        format!(
            r#"<?xml version="1.0"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
 <key>ignored</key><dict><key>blkx</key><array/></dict>
 <key>resource-fork</key><dict><key>blkx</key><array>
 <dict><key>Name</key><string>sample &amp; value</string><key>Data</key><data>
 {}
 </data></dict></array></dict></dict></plist>"#,
            STANDARD.encode(map)
        )
    }

    #[test]
    fn observes_footer_ranges_and_block_runs() {
        let mut map = [0; BLOCK_MAP_HEADER_SIZE + RUN_SIZE];
        map[..4].copy_from_slice(b"mish");
        map[4..8].copy_from_slice(&1u32.to_be_bytes());
        map[200..204].copy_from_slice(&1u32.to_be_bytes());
        map[204..208].copy_from_slice(&0x80000005u32.to_be_bytes());
        map[236..244].copy_from_slice(&20u64.to_be_bytes());
        let xml = plist(&map);
        let mut stream = Cursor::new(image(xml.as_bytes()));
        stream.set_position(15);
        assert!(probe(&mut stream).unwrap());
        assert_eq!(stream.position(), 15);
        let report = inspect(&mut stream).unwrap();
        assert_eq!(report.status, DmgStatus::Complete);
        assert_eq!(report.footer.offset, 32 + xml.len() as u64);
        assert_eq!(report.footer.sector_count, 4);
        assert_eq!(report.data_fork.length, 32);
        assert_eq!(report.xml.offset, 32);
        assert_eq!(report.xml.length, xml.len() as u64);
        assert_eq!(report.block_maps.declared_entries, Some(1));
        let run = &report.block_maps.entries[0].runs[0];
        assert_eq!(run.type_code, 0x80000005);
        assert_eq!(run.compressed_length, 20);
    }

    #[test]
    fn records_invalid_ranges_and_malformed_maps() {
        let mut map = [0; BLOCK_MAP_HEADER_SIZE];
        map[..4].copy_from_slice(b"mish");
        map[4..8].copy_from_slice(&1u32.to_be_bytes());
        map[200..204].copy_from_slice(&u32::MAX.to_be_bytes());
        let xml = plist(&map);
        let mut image = image(xml.as_bytes());
        let footer = image.len() - FOOTER_SIZE;
        image[footer + 24..footer + 32].copy_from_slice(&u64::MAX.to_be_bytes());
        let report = inspect(&mut Cursor::new(image)).unwrap();
        assert_eq!(report.data_fork.offset, u64::MAX);
        assert!(!report.data_fork.in_bounds);
        assert_eq!(report.status, DmgStatus::Partial);
        assert_eq!(report.block_maps.malformed_entries, 1);
        assert!(report.block_maps.entries.is_empty());
    }

    #[test]
    fn handles_unsupported_and_deep_metadata() {
        let report = inspect(&mut Cursor::new(image(b"bplist00"))).unwrap();
        assert_eq!(report.status, DmgStatus::Partial);
        assert_eq!(report.block_maps.status, DmgStatus::Unsupported);

        let xml = format!(
            "<plist>{}{}</plist>",
            "<dict>".repeat(MAX_XML_DEPTH),
            "</dict>".repeat(MAX_XML_DEPTH)
        );
        let report = inspect(&mut Cursor::new(image(xml.as_bytes()))).unwrap();
        assert_eq!(report.status, DmgStatus::Partial);
        assert_eq!(report.block_maps.status, DmgStatus::Failed);
    }

    #[test]
    fn caps_previews_and_preserves_declared_run_count() {
        let count = MAX_RUN_PREVIEWS + 1;
        let mut map = vec![0; BLOCK_MAP_HEADER_SIZE + RUN_SIZE * count];
        map[..4].copy_from_slice(b"mish");
        map[4..8].copy_from_slice(&1u32.to_be_bytes());
        map[200..204].copy_from_slice(&(count as u32).to_be_bytes());
        let xml = plist(&map);
        let report = inspect(&mut Cursor::new(image(xml.as_bytes()))).unwrap();
        assert_eq!(report.status, DmgStatus::Partial);
        assert!(report.block_maps.preview_truncated);
        let entry = &report.block_maps.entries[0];
        assert_eq!(entry.declared_runs as usize, count);
        assert_eq!(entry.runs.len(), MAX_RUN_PREVIEWS);
    }

    fn volume_image(runs: &[(u32, u64, u64, u64, u64)], sectors: u64, payload: &[u8]) -> Vec<u8> {
        let mut map = vec![0; BLOCK_MAP_HEADER_SIZE + RUN_SIZE * (runs.len() + 1)];
        map[..4].copy_from_slice(b"mish");
        map[4..8].copy_from_slice(&1u32.to_be_bytes());
        map[8..16].copy_from_slice(&1u64.to_be_bytes());
        map[16..24].copy_from_slice(&sectors.to_be_bytes());
        map[24..32].copy_from_slice(&3u64.to_be_bytes());
        map[200..204].copy_from_slice(&(runs.len() as u32 + 1).to_be_bytes());
        for (record, &(code, offset, count, start, length)) in map[BLOCK_MAP_HEADER_SIZE..]
            .as_chunks_mut::<RUN_SIZE>()
            .0
            .iter_mut()
            .zip(runs)
        {
            record[..4].copy_from_slice(&code.to_be_bytes());
            record[8..16].copy_from_slice(&offset.to_be_bytes());
            record[16..24].copy_from_slice(&count.to_be_bytes());
            record[24..32].copy_from_slice(&start.to_be_bytes());
            record[32..40].copy_from_slice(&length.to_be_bytes());
        }
        let last = map.len() - RUN_SIZE;
        map[last..last + 4].copy_from_slice(&RUN_END.to_be_bytes());
        let xml = plist(&map);
        let mut bytes = image(xml.as_bytes());
        bytes.splice(..32, [0; 8].iter().copied().chain(payload.iter().copied()));
        let footer = bytes.len() - FOOTER_SIZE;
        bytes[footer + 24..footer + 32].copy_from_slice(&5u64.to_be_bytes());
        bytes[footer + 32..footer + 40].copy_from_slice(&(3 + payload.len() as u64).to_be_bytes());
        bytes[footer + 216..footer + 224]
            .copy_from_slice(&(8 + payload.len() as u64).to_be_bytes());
        bytes[footer + 492..footer + 500].copy_from_slice(&(sectors + 1).to_be_bytes());
        bytes
    }

    fn zlib(bytes: &[u8]) -> Vec<u8> {
        let mut writer = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
        writer.write_all(bytes).unwrap();
        writer.finish().unwrap()
    }

    #[test]
    fn materializes_sorted_raw_zlib_and_sparse_runs() {
        let raw = [0x25; 512];
        let mut state = 1u32;
        let plain: Vec<u8> = (0..96 * 1024)
            .map(|index| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                if index % 2 == 0 { 0 } else { state as u8 }
            })
            .collect();
        let compressed = zlib(&plain);
        assert!(compressed.len() > COPY_BUFFER_SIZE);
        let mut payload = raw.to_vec();
        payload.extend_from_slice(&compressed);
        let mut runs = vec![
            (RUN_ZLIB, 1, 192, 512, compressed.len() as u64),
            (RUN_RAW, 0, 1, 0, 512),
        ];
        runs.extend((193..205).map(|sector| (RUN_SPARSE, sector, 1, 0, 0)));
        let mut source = Cursor::new(volume_image(&runs, 205, &payload));
        let mut output = Vec::new();
        let volume = materialize_volume(&mut source, &mut output, 0, 205 * SECTOR_SIZE).unwrap();
        assert_eq!(volume.first_sector, 1);
        assert_eq!(volume.sector_count, 205);
        assert_eq!(volume.bytes_written, 205 * SECTOR_SIZE);
        assert_eq!(&output[..512], raw);
        assert_eq!(&output[512..193 * 512], plain);
        assert!(output[193 * 512..].iter().all(|byte| *byte == 0));
    }

    #[test]
    fn rejects_invalid_extents_before_writing() {
        for runs in [
            vec![(RUN_RAW, 0, 1, 0, 512), (RUN_RAW, 1, 1, 0, 512)],
            vec![(RUN_RAW, 1, 1, 0, 512)],
            vec![(RUN_RAW, 0, 1, u64::MAX, 512)],
            vec![(RUN_RAW, 0, 1, 0, 511)],
            vec![(0x8000_0006, 0, 2, 0, 512)],
        ] {
            let mut source = Cursor::new(volume_image(&runs, 2, &[0; 512]));
            let mut output = Vec::new();
            assert!(materialize_volume(&mut source, &mut output, 0, 1024).is_err());
            assert!(output.is_empty());
        }
        let mut source = Cursor::new(volume_image(&[(RUN_ZERO, 0, 2, 0, 0)], 2, &[]));
        assert!(materialize_volume(&mut source, &mut io::sink(), 0, 1023).is_err());
        assert!(materialize_volume(&mut source, &mut io::sink(), 1, 1024).is_err());
    }

    #[test]
    fn distinguishes_unsupported_encodings_from_quotas() {
        let mut source = Cursor::new(volume_image(&[(0x8000_0006, 0, 1, 0, 1)], 1, &[0]));
        let error = materialize_volume(&mut source, &mut io::sink(), 0, 512).unwrap_err();
        assert!(error.is::<UnsupportedDmgVolume>());

        let mut bytes = volume_image(&[(RUN_ZERO, 0, 1, 0, 0)], 1, &[]);
        let footer = bytes.len() - FOOTER_SIZE;
        bytes[footer + 60..footer + 64].copy_from_slice(&2u32.to_be_bytes());
        let error =
            materialize_volume(&mut Cursor::new(bytes), &mut io::sink(), 0, 512).unwrap_err();
        assert!(error.is::<UnsupportedDmgVolume>());

        let mut source = Cursor::new(volume_image(&[(RUN_ZLIB, 0, 1, 0, 513)], 1, &[0; 513]));
        let error = materialize_volume(&mut source, &mut io::sink(), 0, 512).unwrap_err();
        assert!(!error.is::<UnsupportedDmgVolume>());
        assert!(error.to_string().contains("input byte limit"));
    }

    #[test]
    fn validates_the_zlib_stream_and_caps_output_on_error() {
        let valid = zlib(&[7; 512]);
        let mut trailing = valid.clone();
        trailing.push(0);
        let mut corrupted = valid.clone();
        *corrupted.last_mut().unwrap() ^= 1;
        for compressed in [
            zlib(&[7; 513]),
            zlib(&[7; 511]),
            valid[..valid.len() - 1].to_vec(),
            trailing,
            corrupted,
        ] {
            let runs = [(RUN_ZLIB, 0, 1, 0, compressed.len() as u64)];
            let mut source = Cursor::new(volume_image(&runs, 1, &compressed));
            let mut output = Vec::new();
            assert!(materialize_volume(&mut source, &mut output, 0, 512).is_err());
            assert!(output.len() <= 512);
        }
    }
}
