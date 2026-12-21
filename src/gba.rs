//! Flat Game Boy Advance cartridges. Only the first ROM window is mapped.
use std::io::{self, Read, Seek};

use crate::image::{ImageInfo, Segment};

const BASE: u64 = 0x0800_0000;
const HEADER_SIZE: usize = 0xc0;

#[derive(Debug, serde::Serialize)]
pub struct GbaInfo {
    pub title: String,
    pub game_code: String,
    pub maker_code: String,
    pub software_version: u8,
}

pub(crate) fn probe(file: &mut (impl Read + Seek), length: u64) -> io::Result<Option<GbaInfo>> {
    if !(HEADER_SIZE as u64..=0x0200_0000).contains(&length) {
        return Ok(None);
    }
    file.rewind()?;
    let mut header = [0; HEADER_SIZE];
    file.read_exact(&mut header)?;
    // Unconditional A32 B, relative to PC + 8. Require a complete target
    // instruction beyond the header, even for an unpadded homebrew image.
    let [lo, mid, hi, opcode] = header[..4].try_into().unwrap();
    let displacement = (i32::from_le_bytes([lo, mid, hi, 0]) << 8) >> 6;
    let target = 8 + displacement;
    if opcode != 0xea || target < HEADER_SIZE as i32 || target as u64 + 4 > length {
        return Ok(None);
    }
    // The complement includes the fixed byte and version. Do not require
    // the boot logo, which may be absent from homebrew images.
    let sum = header[0xa0..=0xbd]
        .iter()
        .fold(0x19u8, |sum, byte| sum.wrapping_add(*byte));
    if header[0xb2] != 0x96 || sum != 0 {
        return Ok(None);
    }
    let field = |bytes: &[u8]| {
        String::from_utf8_lossy(bytes)
            .trim_end_matches(['\0', ' '])
            .to_owned()
    };
    Ok(Some(GbaInfo {
        title: field(&header[0xa0..0xac]),
        game_code: field(&header[0xac..0xb0]),
        maker_code: field(&header[0xb0..0xb2]),
        software_version: header[0xbc],
    }))
}

pub(crate) fn image_info(length: u64) -> ImageInfo {
    ImageInfo {
        format: "gba".to_owned(),
        architecture: "arm".to_owned(),
        entry: Some(BASE),
        segments: vec![Segment {
            name: Some("GBA ROM".to_owned()),
            address: BASE,
            memory_size: length,
            file_offset: 0,
            file_size: length,
            readable: true,
            writable: false,
            executable: true,
        }],
        cli_directory: None,
        encryption: None,
        architecture_variant: None,
        armv7_macho_entry: None,
    }
}
