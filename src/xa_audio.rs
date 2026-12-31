//! Native-rate PCM for the 2,336-byte CD-XA sector bodies retained by extraction.

use std::collections::BTreeMap;
use std::io::{self, BufReader, Read, Seek, SeekFrom, Write};

use serde::Serialize;

const SECTOR_BYTES: usize = 2336;
const SUBHEADER_BYTES: usize = 8;
const GROUP_BYTES: usize = 128;
const GROUPS_PER_SECTOR: usize = 18;
const FRAMES_PER_GROUP: usize = 4 * 28;
const FRAMES_PER_SECTOR: usize = GROUPS_PER_SECTOR * FRAMES_PER_GROUP;
const CHANNELS: u16 = 2;
const SAMPLE_RATE: u32 = 37_800;
const PCM_FRAME_BYTES: usize = CHANNELS as usize * 2;
const WAV_HEADER_BYTES: u64 = 44;
const STEREO_ADPCM: u8 = 0x01;
const FORM_AND_CONTENT: u8 = 0x2e;
const AUDIO_FORM2: u8 = 0x24;
const END_OF_FILE: u8 = 0x80;
const MAX_STREAMS: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Complete,
    Partial,
    Unsupported,
}

#[derive(Debug, Serialize)]
pub struct Catalog {
    pub status: Status,
    pub source_bytes: u64,
    pub sector_body_bytes: usize,
    pub sector_count: u64,
    pub zero_padding_sectors: u64,
    pub streams: Vec<Stream>,
}

/// The original file, channel and coding fields for one XA audio stream.
/// Frame counts describe the supported encoded layout before sample decoding.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Stream {
    pub file_number: u8,
    pub channel: u8,
    pub status: Status,
    pub coding: u8,
    pub coding_changes: bool,
    pub sector_count: u64,
    pub first_sector_index: u64,
    pub last_sector_index: u64,
    pub sample_rate_hz: Option<u32>,
    pub channels: Option<u16>,
    pub pcm_frames: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<&'static str>,
}

#[derive(Debug)]
pub struct DecodePlan {
    source_bytes: u64,
    stream: Stream,
    pcm_bytes: u32,
}

impl DecodePlan {
    pub fn wav_bytes(&self) -> u64 {
        WAV_HEADER_BYTES + u64::from(self.pcm_bytes)
    }
}

#[derive(Debug, Serialize)]
pub struct DecodeReport {
    pub profile: &'static str,
    pub stream: Stream,
    pub wav_bytes: u64,
    pub saturated_samples: u64,
    pub mirrored_parameter_mismatches: u64,
    pub mirror_diagnostics: Vec<MirrorDiagnostic>,
}

#[derive(Debug, Serialize)]
pub struct MirrorDiagnostic {
    pub sector_index: u64,
    pub group_index: usize,
    pub source_file_offset: u64,
    pub observed_parameters: [u8; 16],
    pub selected_parameters: [u8; 8],
}

#[derive(Clone, Copy)]
struct Subheader {
    file_number: u8,
    channel: u8,
    submode: u8,
    coding: u8,
}

struct StreamObservation {
    initial: Subheader,
    count: u64,
    first: u64,
    last: u64,
    coding_changes: bool,
    ended: bool,
    repeated_after_end: bool,
}

impl StreamObservation {
    fn new(header: Subheader, index: u64) -> Self {
        Self {
            initial: header,
            count: 0,
            first: index,
            last: index,
            coding_changes: false,
            ended: false,
            repeated_after_end: false,
        }
    }

    fn add(&mut self, header: Subheader, index: u64) {
        self.count += 1;
        self.last = index;
        self.coding_changes |= header.coding != self.initial.coding;
        self.repeated_after_end |= self.ended;
        self.ended |= header.submode & END_OF_FILE != 0;
    }

    fn stream(self) -> Stream {
        let reason = if self.repeated_after_end {
            Some("XA stream reuses a channel after its end-of-file marker")
        } else if self.coding_changes {
            Some("XA coding changes within a single file and channel")
        } else if self.initial.coding != STEREO_ADPCM {
            Some("XA decoding requires 4-bit stereo ADPCM at 37,800 Hz without emphasis")
        } else {
            None
        };
        let supported = reason.is_none();
        Stream {
            file_number: self.initial.file_number,
            channel: self.initial.channel,
            status: if supported {
                Status::Complete
            } else {
                Status::Unsupported
            },
            coding: self.initial.coding,
            coding_changes: self.coding_changes,
            sector_count: self.count,
            first_sector_index: self.first,
            last_sector_index: self.last,
            sample_rate_hz: supported.then_some(SAMPLE_RATE),
            channels: supported.then_some(CHANNELS),
            pcm_frames: supported.then_some(self.count * FRAMES_PER_SECTOR as u64),
            reason,
        }
    }
}

fn unsupported(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::Unsupported, message.into())
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

fn source_size(reader: &mut impl Seek) -> io::Result<u64> {
    let size = reader.seek(SeekFrom::End(0))?;
    if size == 0 || !size.is_multiple_of(SECTOR_BYTES as u64) {
        return Err(invalid(
            "XA input must contain whole 2336-byte sector bodies",
        ));
    }
    reader.seek(SeekFrom::Start(0))?;
    Ok(size)
}

fn visit_sectors(
    reader: &mut impl Read,
    bytes: u64,
    mut visit: impl FnMut(u64, Subheader, &[u8; SECTOR_BYTES]) -> io::Result<()>,
) -> io::Result<u64> {
    let mut reader = BufReader::with_capacity(64 * 1024, reader);
    let mut sector = [0; SECTOR_BYTES];
    let mut file_number = None;
    let mut padding = 0;
    for index in 0..bytes / SECTOR_BYTES as u64 {
        reader.read_exact(&mut sector)?;
        if sector[..SUBHEADER_BYTES] == [0; SUBHEADER_BYTES] && sector.iter().all(|&b| b == 0) {
            padding += 1;
            continue;
        }
        if sector[..4] != sector[4..SUBHEADER_BYTES] {
            return Err(invalid(format!("XA subheaders differ at sector {index}")));
        }
        let header = Subheader {
            file_number: sector[0],
            channel: sector[1],
            submode: sector[2],
            coding: sector[3],
        };
        if header.submode & FORM_AND_CONTENT != AUDIO_FORM2 {
            return Err(unsupported(format!(
                "expected a Form 2 XA audio sector at {index}"
            )));
        }
        if *file_number.get_or_insert(header.file_number) != header.file_number {
            return Err(unsupported(format!(
                "XA file number changes at sector {index}"
            )));
        }
        visit(index, header, &sector)?;
    }
    if reader.read(&mut [0])? != 0 {
        return Err(invalid("XA input grew during the sector scan"));
    }
    Ok(padding)
}

/// Catalog a saved single-file XA extent by its original file and channel fields.
pub fn inspect(reader: &mut (impl Read + Seek)) -> io::Result<Catalog> {
    let source_bytes = source_size(reader)?;
    let mut observed = BTreeMap::new();
    let zero_padding_sectors = visit_sectors(reader, source_bytes, |index, header, _| {
        if observed.len() == MAX_STREAMS && !observed.contains_key(&header.channel) {
            return Err(unsupported(
                "XA stream catalog exceeds 128 distinct channels",
            ));
        }
        observed
            .entry(header.channel)
            .or_insert_with(|| StreamObservation::new(header, index))
            .add(header, index);
        Ok(())
    })?;
    let streams: Vec<_> = observed
        .into_values()
        .map(StreamObservation::stream)
        .collect();
    let supported_count = streams
        .iter()
        .filter(|stream| stream.status == Status::Complete)
        .count();
    let status = if supported_count == 0 {
        Status::Unsupported
    } else if supported_count == streams.len() {
        Status::Complete
    } else {
        Status::Partial
    };
    Ok(Catalog {
        status,
        source_bytes,
        sector_body_bytes: SECTOR_BYTES,
        sector_count: source_bytes / SECTOR_BYTES as u64,
        zero_padding_sectors,
        streams,
    })
}

/// Size a deterministic PCM WAV before opening a destination.
pub fn plan(
    reader: &mut (impl Read + Seek),
    file_number: u8,
    channel: u8,
) -> io::Result<DecodePlan> {
    let catalog = inspect(reader)?;
    let stream = catalog
        .streams
        .into_iter()
        .find(|stream| stream.file_number == file_number && stream.channel == channel)
        .ok_or_else(|| {
            io::Error::new(io::ErrorKind::NotFound, "XA file and channel not present")
        })?;
    if let Some(reason) = stream.reason {
        return Err(unsupported(reason));
    }
    let pcm_bytes = stream
        .pcm_frames
        .and_then(|frames| frames.checked_mul(PCM_FRAME_BYTES as u64))
        .and_then(|bytes| u32::try_from(bytes).ok())
        .filter(|bytes| bytes.checked_add(36).is_some())
        .ok_or_else(|| unsupported("selected XA stream exceeds the RIFF WAV size limit"))?;
    Ok(DecodePlan {
        source_bytes: catalog.source_bytes,
        stream,
        pcm_bytes,
    })
}

/// Decode one channel selection to interleaved little-endian PCM16 in WAV.
/// The caller should stage the output, since a malformed sector can fail a
/// running decode after earlier samples have been written.
pub fn decode_wav(
    reader: &mut (impl Read + Seek),
    plan: &DecodePlan,
    output: &mut impl Write,
) -> io::Result<DecodeReport> {
    let size = source_size(reader)?;
    if size != plan.source_bytes {
        return Err(invalid("XA input size changed after planning"));
    }
    output.write_all(&wav_header(plan.pcm_bytes))?;
    let mut observed = None;
    let mut pcm = [0; FRAMES_PER_SECTOR * PCM_FRAME_BYTES];
    let mut state = DecodeState::default();
    visit_sectors(reader, size, |index, header, sector| {
        if header.file_number != plan.stream.file_number || header.channel != plan.stream.channel {
            return Ok(());
        }
        let stream = observed.get_or_insert_with(|| StreamObservation::new(header, index));
        stream.add(header, index);
        if stream.count > plan.stream.sector_count
            || header.coding != plan.stream.coding
            || stream.repeated_after_end
        {
            return Err(invalid("XA audio stream changed after planning"));
        }
        let data = &sector[SUBHEADER_BYTES..SUBHEADER_BYTES + GROUPS_PER_SECTOR * GROUP_BYTES];
        for (group_index, (group, block)) in data
            .chunks_exact(GROUP_BYTES)
            .zip(pcm.chunks_exact_mut(FRAMES_PER_GROUP * PCM_FRAME_BYTES))
            .enumerate()
        {
            state.decode_group(
                group,
                block,
                index,
                group_index,
                index == plan.stream.last_sector_index,
            )?;
        }
        output.write_all(&pcm)
    })?;
    if observed.map(StreamObservation::stream).as_ref() != Some(&plan.stream) {
        return Err(invalid("XA audio allocation changed after planning"));
    }
    Ok(DecodeReport {
        profile: "cd_xa_adpcm_pcm16_native_rate_v1",
        stream: plan.stream.clone(),
        wav_bytes: plan.wav_bytes(),
        saturated_samples: state.saturated_samples,
        mirrored_parameter_mismatches: state.mirrored_parameter_mismatches,
        mirror_diagnostics: state.mirror_diagnostics,
    })
}

fn wav_header(pcm_bytes: u32) -> [u8; WAV_HEADER_BYTES as usize] {
    let mut bytes =
        *b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0\x01\0\0\0\0\0\0\0\0\0\0\0\0\0\x10\0data\0\0\0\0";
    bytes[4..8].copy_from_slice(&(pcm_bytes + 36).to_le_bytes());
    bytes[22..24].copy_from_slice(&CHANNELS.to_le_bytes());
    bytes[24..28].copy_from_slice(&SAMPLE_RATE.to_le_bytes());
    bytes[28..32].copy_from_slice(&(SAMPLE_RATE * PCM_FRAME_BYTES as u32).to_le_bytes());
    bytes[32..34].copy_from_slice(&(PCM_FRAME_BYTES as u16).to_le_bytes());
    bytes[40..44].copy_from_slice(&pcm_bytes.to_le_bytes());
    bytes
}

#[derive(Default)]
struct DecodeState {
    left: History,
    right: History,
    saturated_samples: u64,
    mirrored_parameter_mismatches: u64,
    mirror_diagnostics: Vec<MirrorDiagnostic>,
}

impl DecodeState {
    fn decode_group(
        &mut self,
        group: &[u8],
        output: &mut [u8],
        sector: u64,
        index: usize,
        last_sector: bool,
    ) -> io::Result<()> {
        if group[..4] != group[4..8] || group[8..12] != group[12..16] {
            // The publisher's mastering tool sets bit 7 of the first sound
            // group byte in the last sector, outside the primary copy.
            if !last_sector
                || index != 0
                || group[0] != (group[4] | END_OF_FILE)
                || group[1..4] != group[5..8]
                || group[8..12] != group[12..16]
            {
                return Err(invalid(format!(
                    "XA parameter mirrors differ at sector {sector}, group {index}"
                )));
            }
            self.mirrored_parameter_mismatches += 1;
            self.mirror_diagnostics.push(MirrorDiagnostic {
                sector_index: sector,
                group_index: index,
                source_file_offset: sector * SECTOR_BYTES as u64 + SUBHEADER_BYTES as u64,
                observed_parameters: group[..16].try_into().expect("parameter header"),
                selected_parameters: group[4..12].try_into().expect("primary parameters"),
            });
        }
        for (unit, block) in output.chunks_exact_mut(28 * PCM_FRAME_BYTES).enumerate() {
            let left = Parameter::parse(group[4 + 2 * unit], sector, index)?;
            let right = Parameter::parse(group[5 + 2 * unit], sector, index)?;
            for (&packed, frame) in group[16 + unit..]
                .iter()
                .step_by(4)
                .zip(block.chunks_exact_mut(PCM_FRAME_BYTES))
            {
                let (left_sample, left_saturated) = self.left.sample(packed & 15, left)?;
                let (right_sample, right_saturated) = self.right.sample(packed >> 4, right)?;
                self.saturated_samples += u64::from(left_saturated) + u64::from(right_saturated);
                frame[..2].copy_from_slice(&left_sample.to_le_bytes());
                frame[2..].copy_from_slice(&right_sample.to_le_bytes());
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Parameter {
    positive: i64,
    negative: i64,
    scale: u8,
}

impl Parameter {
    fn parse(byte: u8, sector: u64, group: usize) -> io::Result<Self> {
        const FILTERS: [(i64, i64); 4] = [(0, 0), (60, 0), (115, -52), (98, -55)];
        let range = byte & 15;
        match FILTERS.get(usize::from(byte >> 4)) {
            Some(&(positive, negative)) if range <= 12 => Ok(Self {
                positive,
                negative,
                scale: 12 - range,
            }),
            _ => Err(invalid(format!(
                "invalid XA predictor parameter {byte:#04x} at sector {sector}, group {group}"
            ))),
        }
    }
}

#[derive(Default)]
struct History {
    last: i32,
    before: i32,
}

impl History {
    fn sample(&mut self, nibble: u8, param: Parameter) -> io::Result<(i16, bool)> {
        let signed = i64::from(nibble ^ 8) - 8;
        let prediction =
            (param.positive * i64::from(self.last) + param.negative * i64::from(self.before) + 32)
                >> 6;
        let sample = i32::try_from((signed << param.scale) + prediction)
            .map_err(|_| invalid("XA predictor history exceeds the supported range"))?;
        // Preserve exact predictor history and saturate only the PCM output.
        self.before = self.last;
        self.last = sample;
        let pcm = sample.clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
        Ok((pcm, sample != i32::from(pcm)))
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    fn sector(channel: u8, submode: u8, coding: u8) -> [u8; SECTOR_BYTES] {
        let mut bytes = [0; SECTOR_BYTES];
        for header in bytes[..SUBHEADER_BYTES].as_chunks_mut::<4>().0 {
            header.copy_from_slice(&[1, channel, submode, coding]);
        }
        bytes
    }

    #[test]
    fn decodes_only_the_selected_track_and_records_a_terminal_marker() -> io::Result<()> {
        let mut first = sector(5, 0x64, STEREO_ADPCM);
        first[SUBHEADER_BYTES + 16] = 0x87;
        let mut last = sector(5, 0x64, STEREO_ADPCM);
        last[SUBHEADER_BYTES] = 0x80;
        let mut input =
            Cursor::new([first, sector(2, 0x64, 0x04), [0; SECTOR_BYTES], last].concat());
        let catalog = inspect(&mut input)?;
        assert_eq!(catalog.status, Status::Partial);
        assert_eq!(catalog.zero_padding_sectors, 1);
        assert_eq!(catalog.streams.len(), 2);
        assert_eq!(catalog.streams[0].status, Status::Unsupported);
        assert_eq!(catalog.streams[1].pcm_frames, Some(4032));

        let plan = plan(&mut input, 1, 5)?;
        let mut output = Vec::new();
        let result = decode_wav(&mut input, &plan, &mut output)?;
        assert_eq!(output.len() as u64, plan.wav_bytes());
        assert_eq!(&output[..4], b"RIFF");
        assert_eq!(&output[8..12], b"WAVE");
        assert_eq!(&output[22..24], &2_u16.to_le_bytes());
        assert_eq!(&output[24..28], &37_800_u32.to_le_bytes());
        assert_eq!(&output[36..44], b"data\0\x3f\0\0");
        assert_eq!(&output[44..48], &[0, 0x70, 0, 0x80]);
        assert!(output[48..].iter().all(|&byte| byte == 0));
        assert_eq!(result.mirrored_parameter_mismatches, 1);
        assert_eq!(result.mirror_diagnostics[0].source_file_offset, 7016);
        assert_eq!(result.mirror_diagnostics[0].observed_parameters[0], 0x80);
        assert_eq!(result.mirror_diagnostics[0].selected_parameters[0], 0x00);
        Ok(())
    }

    #[test]
    fn rejects_corrupt_headers_and_ambiguous_reused_channels() -> io::Result<()> {
        let original = sector(1, 0xe4, STEREO_ADPCM);
        let next_song = sector(1, 0x64, STEREO_ADPCM);
        let mut repeated = Cursor::new([original, next_song].concat());
        let error = plan(&mut repeated, 1, 1).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::Unsupported);

        let mut bad_subheader = next_song;
        bad_subheader[4] = 2;
        let error = inspect(&mut Cursor::new(bad_subheader)).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);

        let mut bad_parameter = next_song;
        bad_parameter[SUBHEADER_BYTES] = 0x1d;
        bad_parameter[SUBHEADER_BYTES + 4] = 0x1d;
        let mut input = Cursor::new(bad_parameter);
        let plan = plan(&mut input, 1, 1)?;
        let error = decode_wav(&mut input, &plan, &mut io::sink()).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);

        input.get_mut()[SUBHEADER_BYTES] = 0x1e;
        let error = decode_wav(&mut input, &plan, &mut io::sink()).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
        Ok(())
    }
}
