//! Bounded DER reader over an in-memory slice, used for the small Apple
//! Image4 structures (IM4M manifests, keybags, payload headers).
//!
//! Only definite lengths are accepted, lengths must fit their parent, and
//! high tag numbers are limited to five base-128 groups (enough for the
//! private-class four-character codes Image4 uses as tags).

use anyhow::{Result, bail, ensure};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Class {
    Universal,
    Application,
    Context,
    Private,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct Node<'a> {
    pub class: Class,
    pub constructed: bool,
    pub number: u32,
    /// Offset of the identifier octet in the slice the reader was given.
    pub offset: usize,
    /// Offset of the first value byte.
    pub value_offset: usize,
    pub value: &'a [u8],
}

impl<'a> Node<'a> {
    pub fn end(&self) -> usize {
        self.value_offset + self.value.len()
    }

    pub fn is(&self, class: Class, number: u32) -> bool {
        self.class == class && self.number == number
    }

    pub fn is_sequence(&self) -> bool {
        self.is(Class::Universal, 16) && self.constructed
    }

    pub fn is_set(&self) -> bool {
        self.is(Class::Universal, 17) && self.constructed
    }

    pub fn ia5(&self) -> Option<&'a str> {
        if !self.is(Class::Universal, 22) || !self.value.is_ascii() {
            return None;
        }
        std::str::from_utf8(self.value).ok()
    }

    /// A non-negative INTEGER that fits 64 bits.
    pub fn unsigned(&self) -> Option<u64> {
        if !self.is(Class::Universal, 2) || self.value.is_empty() || self.value[0] & 0x80 != 0 {
            return None;
        }
        let digits = if self.value.len() > 1 && self.value[0] == 0 {
            &self.value[1..]
        } else {
            self.value
        };
        if digits.len() > 8 {
            return None;
        }
        Some(
            digits
                .iter()
                .fold(0_u64, |value, &byte| (value << 8) | u64::from(byte)),
        )
    }

    pub fn boolean(&self) -> Option<bool> {
        (self.is(Class::Universal, 1) && self.value.len() == 1).then(|| self.value[0] != 0)
    }

    pub fn octets(&self) -> Option<&'a [u8]> {
        self.is(Class::Universal, 4).then_some(self.value)
    }

    /// Children of a constructed node, with offsets in the reader's slice.
    pub fn children(&self) -> Children<'a> {
        Children {
            bytes: self.value,
            base: self.value_offset,
            position: 0,
        }
    }

    /// Four-character code of a private-class tag, such as `MANB`.
    pub fn fourcc(&self) -> Option<String> {
        if self.class != Class::Private {
            return None;
        }
        let bytes = self.number.to_be_bytes();
        bytes
            .iter()
            .all(|byte| byte.is_ascii_graphic())
            .then(|| String::from_utf8_lossy(&bytes).into_owned())
    }
}

pub(crate) struct Children<'a> {
    bytes: &'a [u8],
    base: usize,
    position: usize,
}

impl<'a> Iterator for Children<'a> {
    type Item = Result<Node<'a>>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.position >= self.bytes.len() {
            return None;
        }
        let result = read_at(self.bytes, self.position).map(|mut node| {
            node.offset += self.base;
            node.value_offset += self.base;
            node
        });
        match &result {
            Ok(node) => self.position = node.end() - self.base,
            Err(_) => self.position = self.bytes.len(),
        }
        Some(result)
    }
}

/// Read one element at `offset` in `bytes`. The element must end inside `bytes`.
pub(crate) fn read_at(bytes: &[u8], offset: usize) -> Result<Node<'_>> {
    let mut position = offset;
    let mut next = || -> Result<u8> {
        let Some(&byte) = bytes.get(position) else {
            bail!("truncated DER header at byte {offset}");
        };
        position += 1;
        Ok(byte)
    };
    let identifier = next()?;
    let class = match identifier >> 6 {
        0 => Class::Universal,
        1 => Class::Application,
        2 => Class::Context,
        _ => Class::Private,
    };
    let constructed = identifier & 0x20 != 0;
    let mut number = u32::from(identifier & 0x1f);
    if number == 0x1f {
        number = 0;
        let mut groups = 0;
        loop {
            let byte = next()?;
            ensure!(
                groups != 0 || byte != 0x80,
                "nonminimal DER tag at byte {offset}"
            );
            groups += 1;
            ensure!(
                groups <= 5,
                "DER tag number exceeds 32 bits at byte {offset}"
            );
            number = number
                .checked_mul(128)
                .and_then(|value| value.checked_add(u32::from(byte & 0x7f)))
                .ok_or_else(|| anyhow::anyhow!("DER tag number overflows at byte {offset}"))?;
            if byte & 0x80 == 0 {
                break;
            }
        }
    }
    let lead = next()?;
    let length = if lead < 0x80 {
        usize::from(lead)
    } else {
        let count = lead & 0x7f;
        ensure!(
            (1..=4).contains(&count),
            "unsupported DER length form at byte {offset}"
        );
        let mut length = 0_usize;
        for _ in 0..count {
            length = (length << 8) | usize::from(next()?);
        }
        length
    };
    let end = position
        .checked_add(length)
        .filter(|&end| end <= bytes.len())
        .ok_or_else(|| anyhow::anyhow!("DER element at byte {offset} exceeds its container"))?;
    Ok(Node {
        class,
        constructed,
        number,
        offset,
        value_offset: position,
        value: &bytes[position..end],
    })
}

/// The first IA5String marker of a SEQUENCE, such as `IM4M` or `IM4P`.
pub(crate) fn sequence_marker<'a>(node: &Node<'a>) -> Option<&'a str> {
    if !node.is_sequence() {
        return None;
    }
    node.children().next()?.ok()?.ia5()
}

/// Lowercase hexadecimal text.
pub(crate) fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut text = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        let _ = write!(text, "{byte:02x}");
    }
    text
}

/// Parse hexadecimal text, ignoring an optional 0x prefix, spaces and colons.
/// (Key text is parsed by `img4_crypt::parse_iv_key`, into cleared buffers.)
#[cfg(test)]
pub(crate) fn parse_hex(text: &str) -> Result<Vec<u8>> {
    let digits: Vec<u8> = text
        .trim()
        .trim_start_matches("0x")
        .bytes()
        .filter(|byte| !matches!(byte, b' ' | b':' | b'-'))
        .collect();
    ensure!(
        digits.len().is_multiple_of(2),
        "hex text has an odd number of digits"
    );
    ensure!(digits.len() <= 4096, "hex text is too long");
    digits
        .chunks(2)
        .map(|pair| {
            let text = std::str::from_utf8(pair)?;
            Ok(u8::from_str_radix(text, 16)?)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_private_fourcc_tags_and_rejects_overruns() {
        // [PRIVATE 'MANB'] constructed: 0xff, then 'M'(0x4d) 'A' 'N' 'B'
        // as base-128 groups of 0x4d414e42.
        let value = 0x4d41_4e42_u32;
        let mut tag = vec![0xff];
        let groups = [
            (value >> 28) & 0x7f,
            (value >> 21) & 0x7f,
            (value >> 14) & 0x7f,
            (value >> 7) & 0x7f,
            value & 0x7f,
        ];
        let first = groups.iter().position(|&g| g != 0).unwrap();
        for (index, group) in groups[first..].iter().enumerate() {
            let more = index + first + 1 < groups.len();
            tag.push(*group as u8 | if more { 0x80 } else { 0 });
        }
        tag.extend([0x02, 0x05, 0x00]);
        let node = read_at(&tag, 0).unwrap();
        assert_eq!(node.fourcc().as_deref(), Some("MANB"));
        assert!(node.constructed);
        assert_eq!(node.value, &[0x05, 0x00]);
        assert!(read_at(&[0x30, 0x05, 0x00], 0).is_err());
        assert!(read_at(&[0x30, 0x85, 1, 0, 0, 0, 0], 0).is_err());
        assert!(read_at(&[0x1f, 0x80, 0x01, 0x00], 0).is_err());
        assert_eq!(parse_hex("0x0aFF").unwrap(), [0x0a, 0xff]);
        assert_eq!(hex(&[0, 0xab]), "00ab");
    }
}
