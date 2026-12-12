//! Compiler-split parts of x86-64 functions, read from DWARF call frame
//! information (`.eh_frame`).
//!
//! GCC moves the unlikely blocks of a function into a separate part
//! (`f.cold` in a symbol table; a stripped image keeps only its unwind row)
//! that the function jumps to and that jumps back into it. The part runs in
//! the function's frame, and its frame description entry (FDE) says so: its
//! rules at its first instruction already describe that frame
//! (`DW_CFA_def_cfa: rbp+16`, saved registers), where a function entered
//! by a call starts with the common information entry's (CIE's) rules, the
//! canonical frame address at `rsp+8` and the return address just below it
//! (System V psABI, "DWARF Definition"). An FDE whose first instruction
//! changes a rule before any location advance describes such a part.
//!
//! This is evidence from the image's unwind table. Rows are read as the
//! FDE encodings say (DWARF 4 §6.4.1, LSB "Exception Frames"); anything the
//! reader does not understand makes the row not a fragment.

use std::collections::{BTreeMap, BTreeSet};

/// Bytes read for one CIE or the head of one FDE.
const ENTRY_BYTES: usize = 256;
/// DWARF register number of RSP on x86-64.
const RSP: u64 = 7;
/// DWARF register number of the return address column on x86-64.
const RETURN_ADDRESS: u64 = 16;

/// What the unwind table says about the code at each row's start.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct UnwindFacts {
    /// Rows whose FDE describes a part entered in another function's frame,
    /// with the exclusive end of the range each covers.
    pub fragments: BTreeMap<u64, u64>,
    /// Rows whose FDE was read completely and names no language-specific
    /// data area: no exception handler or landing pad covers the range.
    pub without_handlers: BTreeSet<u64>,
    /// Every row whose FDE was read and covers a nonempty range starting at
    /// the row's address, with the exclusive end of that range: the
    /// function (or, where `fragments` holds the row, the part) the unwind
    /// table describes there.
    pub ranges: BTreeMap<u64, u64>,
}

/// The facts of `rows` (function start, FDE address). `read(address,
/// limit)` returns up to `limit` mapped bytes at a virtual address.
pub(crate) fn facts(
    rows: &[(u64, u64)],
    read: impl Fn(u64, usize) -> Option<Vec<u8>>,
) -> UnwindFacts {
    let mut cies: BTreeMap<u64, Option<Cie>> = BTreeMap::new();
    let mut found = UnwindFacts::default();
    for &(start, fde) in rows {
        let Some(bytes) = read(fde, ENTRY_BYTES) else {
            continue;
        };
        let Some(cie_address) = cie_of(&bytes, fde) else {
            continue;
        };
        let cie = if let Some(cached) = cies.get(&cie_address) {
            cached.clone()
        } else {
            let parsed = read(cie_address, ENTRY_BYTES).and_then(|bytes| parse_cie(&bytes));
            if cies.len() < MAX_CIE_CACHE {
                cies.insert(cie_address, parsed.clone());
            }
            parsed
        };
        let Some(cie) = cie else {
            continue;
        };
        let Some(entry) = parse_fde(&bytes, fde, &cie) else {
            continue;
        };
        if entry.begin != start {
            continue;
        }
        if !entry.lsda {
            found.without_handlers.insert(start);
        }
        if entry.range > 0 {
            found
                .ranges
                .insert(start, start.saturating_add(entry.range));
        }
        if entry.mid_frame && cie.standard_entry && entry.range > 0 {
            found
                .fragments
                .insert(start, start.saturating_add(entry.range));
        }
    }
    found
}

/// Maximum number of distinct CIE entries cached during `.eh_frame` FDE range
/// scanning, bounding memory on hostile inputs with thousands of fake CIEs.
const MAX_CIE_CACHE: usize = 65_536;

/// Architecture-neutral extraction of `(start, address_range)` pairs from
/// `.eh_frame` FDEs for `rows` (`(function_start, fde_address)`). Every row's
/// start address is preserved even when its CIE or FDE cannot be decoded,
/// returning `None` for the size in that case.
pub(crate) fn fde_ranges(
    rows: &[(u64, u64)],
    ptr_bytes: usize,
    mut read_into: impl FnMut(u64, &mut [u8]) -> Option<usize>,
) -> Vec<(u64, Option<u64>)> {
    let mut cies: crate::fast_hash::FastHashMap<u64, Option<u8>> =
        crate::fast_hash::FastHashMap::default();
    let mut out = Vec::with_capacity(rows.len());
    let mut fde_buf = [0u8; 32];
    let mut cie_buf = [0u8; ENTRY_BYTES];
    for &(start, fde) in rows {
        let mut size = None;
        if let Some(fde_len) = read_into(fde, &mut fde_buf) {
            let fde_slice = &fde_buf[..fde_len];
            if let Some(cie_address) = cie_of(fde_slice, fde) {
                let encoding = if let Some(&cached) = cies.get(&cie_address) {
                    cached
                } else {
                    let parsed = read_into(cie_address, &mut cie_buf)
                        .and_then(|n| parse_cie_range_encoding(&cie_buf[..n], ptr_bytes));
                    if cies.len() < MAX_CIE_CACHE {
                        cies.insert(cie_address, parsed);
                    }
                    parsed
                };
                if let Some(encoding) = encoding
                    && let Some((begin, range)) =
                        parse_fde_range(fde_slice, fde, encoding, ptr_bytes)
                    && begin == start
                    && range > 0
                {
                    size = Some(range);
                }
            }
        }
        out.push((start, size));
    }
    out
}

/// Parse only the pointer encoding of a CIE, independent of target ABI
/// (supports x86-64, AArch64, RISC-V and 32-bit targets, CIE v1/v3/v4, and
/// `z`/`R`/`L`/`P`/`S`/`B`/`G` augmentations).
fn parse_cie_range_encoding(bytes: &[u8], ptr_bytes: usize) -> Option<u8> {
    let mut cursor = Cursor { bytes, at: 0 };
    let length = cursor.u32()?;
    if length == 0 || length == u32::MAX {
        return None;
    }
    let end = 4usize.checked_add(length as usize)?.min(bytes.len());
    cursor.bytes = &bytes[..end];
    if cursor.u32()? != 0 {
        return None;
    }
    let version = cursor.u8()?;
    if !matches!(version, 1 | 3 | 4) {
        return None;
    }
    let mut augmentation = [0u8; 16];
    let mut aug_len = 0usize;
    loop {
        match cursor.u8()? {
            0 => break,
            byte => {
                if aug_len >= augmentation.len() {
                    return None;
                }
                augmentation[aug_len] = byte;
                aug_len += 1;
            }
        }
    }
    let aug = &augmentation[..aug_len];
    if version == 4 {
        let addr_size = cursor.u8()? as usize;
        if addr_size != ptr_bytes {
            return None;
        }
        let _segment_size = cursor.u8()?;
    }
    let _code_align = cursor.uleb()?;
    let _data_align = cursor.sleb()?;
    if version == 1 {
        let _return_column = cursor.u8()?;
    } else {
        let _return_column = cursor.uleb()?;
    }
    let mut pointer_encoding = 0u8;
    if aug.first() == Some(&b'z') {
        let data_end = cursor.uleb_span()?;
        let mut aug_cursor = Cursor {
            bytes: cursor.bytes.get(..data_end)?,
            at: cursor.at,
        };
        for &letter in &aug[1..] {
            match letter {
                b'R' => pointer_encoding = aug_cursor.u8()?,
                b'L' => {
                    let _ = aug_cursor.u8()?;
                }
                b'P' => {
                    let enc = aug_cursor.u8()?;
                    aug_cursor.skip(pointer_size_for(enc, ptr_bytes)?)?;
                }
                b'S' | b'B' | b'G' => {}
                _ => return None,
            }
        }
    } else if !aug.is_empty() {
        return None;
    }
    Some(pointer_encoding)
}

fn pointer_size_for(encoding: u8, ptr_bytes: usize) -> Option<usize> {
    if encoding == 0xff {
        return None;
    }
    match encoding & 0x0f {
        0x00 => Some(ptr_bytes),
        0x02 | 0x0a => Some(2),
        0x03 | 0x0b => Some(4),
        0x04 | 0x0c => Some(8),
        _ => None,
    }
}

fn parse_fde_range(
    bytes: &[u8],
    address: u64,
    encoding: u8,
    ptr_bytes: usize,
) -> Option<(u64, u64)> {
    // Reject indirect pointer encodings (DW_EH_PE_indirect = 0x80).
    if encoding & 0x80 != 0 {
        return None;
    }
    let mut cursor = Cursor { bytes, at: 0 };
    let length = cursor.u32()?;
    if length == 0 || length == u32::MAX {
        return None;
    }
    let end = 4usize.checked_add(length as usize)?.min(bytes.len());
    cursor.bytes = &bytes[..end];
    if cursor.u32()? == 0 {
        return None;
    }
    let field = address.checked_add(cursor.at as u64)?;
    let size = pointer_size_for(encoding, ptr_bytes)?;
    let raw = cursor.bytes.get(cursor.at..cursor.at.checked_add(size)?)?;
    let value: i64 = match (encoding & 0x0f, size) {
        (0x02, 2) => i64::from(u16::from_le_bytes(raw.try_into().ok()?)),
        (0x0a, 2) => i64::from(i16::from_le_bytes(raw.try_into().ok()?)),
        (0x03, 4) => i64::from(u32::from_le_bytes(raw.try_into().ok()?)),
        (0x0b, 4) => i64::from(i32::from_le_bytes(raw.try_into().ok()?)),
        (0x00, 4) => {
            if encoding & 0x70 == 0x10 {
                // DW_EH_PE_pcrel | DW_EH_PE_absptr on 32-bit targets is a signed
                // 32-bit PC-relative offset.
                i64::from(i32::from_le_bytes(raw.try_into().ok()?))
            } else {
                i64::from(u32::from_le_bytes(raw.try_into().ok()?))
            }
        }
        (0x00 | 0x04 | 0x0c, 8) => i64::from_le_bytes(raw.try_into().ok()?),
        _ => return None,
    };
    cursor.skip(size)?;
    let begin = match encoding & 0x70 {
        0x00 => value as u64,
        0x10 => {
            if ptr_bytes == 4 {
                u64::from((field as u32).wrapping_add(value as u32))
            } else {
                field.wrapping_add_signed(value)
            }
        }
        _ => return None,
    };
    let raw = cursor.bytes.get(cursor.at..cursor.at.checked_add(size)?)?;
    let range = match size {
        2 => u64::from(u16::from_le_bytes(raw.try_into().ok()?)),
        4 => u64::from(u32::from_le_bytes(raw.try_into().ok()?)),
        8 => u64::from_le_bytes(raw.try_into().ok()?),
        _ => return None,
    };
    Some((begin, range))
}

/// The parts of an FDE this module reads.
struct Fde {
    begin: u64,
    range: u64,
    /// A nonzero language-specific data area pointer.
    lsda: bool,
    /// A rule changes at the first address, before any location advance,
    /// other than a restatement of the entry CFA offset.
    mid_frame: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Cie {
    /// The `R` augmentation's pointer encoding.
    pointer_encoding: u8,
    /// The `L` augmentation's LSDA pointer encoding, when present.
    lsda_encoding: Option<u8>,
    /// Whether the augmentation starts with `z` (an augmentation data
    /// length precedes the FDE's instructions).
    has_length: bool,
    /// The CIE's own initial instructions leave the entry state: the CFA
    /// at rsp+8 and the return address at CFA-8.
    standard_entry: bool,
}

struct Cursor<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Cursor<'_> {
    fn u8(&mut self) -> Option<u8> {
        let byte = *self.bytes.get(self.at)?;
        self.at += 1;
        Some(byte)
    }

    fn u32(&mut self) -> Option<u32> {
        let end = self.at.checked_add(4)?;
        let raw = self.bytes.get(self.at..end)?;
        self.at = end;
        Some(u32::from_le_bytes(raw.try_into().ok()?))
    }

    /// An unsigned LEB128 integer; none when it is truncated or does not
    /// fit 64 bits (the shared reader refuses both, it never cuts a value).
    fn uleb(&mut self) -> Option<u64> {
        let (value, length) = crate::leb128::uleb64(self.bytes.get(self.at..)?).ok()?;
        self.at += length;
        Some(value)
    }

    fn sleb(&mut self) -> Option<i64> {
        let (value, length) = crate::leb128::sleb64(self.bytes.get(self.at..)?).ok()?;
        self.at += length;
        Some(value)
    }

    /// An unsigned LEB128 length, and the position that many bytes on. None
    /// when the length does not fit the address space or runs past `bytes`:
    /// a wrapped or out-of-bounds end must never slice out of bounds.
    fn uleb_span(&mut self) -> Option<usize> {
        let length = usize::try_from(self.uleb()?).ok()?;
        let end = self.at.checked_add(length)?;
        (end <= self.bytes.len()).then_some(end)
    }

    fn skip(&mut self, count: usize) -> Option<()> {
        let end = self.at.checked_add(count)?;
        (end <= self.bytes.len()).then(|| self.at = end)
    }
}

/// The address of the CIE an FDE at `address` refers to.
fn cie_of(bytes: &[u8], address: u64) -> Option<u64> {
    let mut cursor = Cursor { bytes, at: 0 };
    let length = cursor.u32()?;
    if length == 0 || length == u32::MAX {
        return None;
    }
    let pointer = cursor.u32()?;
    if pointer == 0 {
        return None; // a CIE, not an FDE
    }
    address.checked_add(4)?.checked_sub(u64::from(pointer))
}

fn parse_cie(bytes: &[u8]) -> Option<Cie> {
    parse_cie_of(bytes, true)
}

/// A CIE. With `x86_64_frame`, only one whose alignment factors and return
/// column are those of x86-64 code (what [`facts`] reads); without it, the
/// CIE of any 64-bit little-endian target, for the fields an FDE's range
/// and language-specific data pointer need ([`cover`]): AArch64 has code
/// alignment 4 and return column 30, and its augmentation may name the
/// B key (`B`) or memory tagging (`G`), neither of which adds data.
fn parse_cie_of(bytes: &[u8], x86_64_frame: bool) -> Option<Cie> {
    let mut cursor = Cursor { bytes, at: 0 };
    let length = cursor.u32()?;
    if length == 0 || length == u32::MAX || cursor.u32()? != 0 {
        return None;
    }
    let end = 4_usize.checked_add(length as usize)?;
    let bounded_end = end.min(bytes.len());
    cursor.bytes = &bytes[..bounded_end];
    let version = cursor.u8()?;
    if !matches!(version, 1 | 3) {
        return None;
    }
    let mut augmentation = Vec::new();
    loop {
        match cursor.u8()? {
            0 => break,
            byte => augmentation.push(byte),
        }
    }
    let code_align = cursor.uleb()?;
    let data_align = cursor.sleb()?;
    let return_column = if version == 1 {
        u64::from(cursor.u8()?)
    } else {
        cursor.uleb()?
    };
    if x86_64_frame && (code_align != 1 || data_align != -8 || return_column != RETURN_ADDRESS) {
        return None;
    }
    let mut pointer_encoding = 0;
    let mut lsda_encoding = None;
    let has_length = augmentation.first() == Some(&b'z');
    if has_length {
        let data_end = cursor.uleb_span()?;
        if data_end > bounded_end {
            return None;
        }
        let mut aug = Cursor {
            bytes: &bytes[..data_end],
            at: cursor.at,
        };
        for &letter in &augmentation[1..] {
            match letter {
                b'R' => pointer_encoding = aug.u8()?,
                b'L' => lsda_encoding = Some(aug.u8()?),
                b'P' => {
                    let encoding = aug.u8()?;
                    aug.skip(pointer_size(encoding)?)?;
                }
                b'S' => {}
                b'B' | b'G' if !x86_64_frame => {}
                _ => return None,
            }
        }
        cursor.at = data_end;
    } else if !augmentation.is_empty() {
        return None;
    }
    // The CIE's own initial instructions: the common entry state is
    // `DW_CFA_def_cfa: rsp+8` and `DW_CFA_offset: r16 at cfa-8`.
    let instructions = bytes.get(cursor.at..bounded_end)?;
    let standard_entry =
        instructions.starts_with(&[0x0c, RSP as u8, 8, 0x80 | RETURN_ADDRESS as u8, 1]);
    Some(Cie {
        pointer_encoding,
        lsda_encoding,
        has_length,
        standard_entry,
    })
}

/// Bytes of an encoded pointer, by its DW_EH_PE format (low nibble).
fn pointer_size(encoding: u8) -> Option<usize> {
    match encoding & 0x0f {
        0x00 => Some(8), // absptr on a 64-bit target
        0x02 | 0x0a => Some(2),
        0x03 | 0x0b => Some(4),
        0x04 | 0x0c => Some(8),
        _ => None,
    }
}

/// The FDE at `address`, read under its CIE.
fn parse_fde(bytes: &[u8], address: u64, cie: &Cie) -> Option<Fde> {
    let mut cursor = Cursor { bytes, at: 0 };
    let length = cursor.u32()?;
    if length == 0 || length == u32::MAX {
        return None;
    }
    cursor.u32()?;
    let end = 4_usize.checked_add(length as usize)?;
    let bounded_end = end.min(bytes.len());
    cursor.bytes = &bytes[..bounded_end];
    let encoding = cie.pointer_encoding;
    if encoding & 0x80 != 0 {
        return None;
    }
    let field = address.checked_add(cursor.at as u64)?;
    let size = pointer_size(encoding)?;
    let raw = cursor.bytes.get(cursor.at..cursor.at.checked_add(size)?)?;
    let value: i64 = match encoding & 0x0f {
        0x03 => i64::from(u32::from_le_bytes(raw.try_into().ok()?)),
        0x0b => i64::from(i32::from_le_bytes(raw.try_into().ok()?)),
        0x00 | 0x04 | 0x0c => i64::from_le_bytes(raw.try_into().ok()?),
        _ => return None,
    };
    cursor.skip(size)?;
    let begin = match encoding & 0x70 {
        0x00 => value as u64,
        0x10 => field.wrapping_add_signed(value),
        _ => return None,
    };
    let raw = cursor.bytes.get(cursor.at..cursor.at.checked_add(size)?)?;
    let range = match encoding & 0x0f {
        0x03 | 0x0b => u64::from(u32::from_le_bytes(raw.try_into().ok()?)),
        _ => u64::from_le_bytes(raw.try_into().ok()?),
    };
    cursor.skip(size)?;
    let mut lsda = false;
    if cie.has_length {
        let data_end = cursor.uleb_span()?;
        if data_end > bounded_end {
            return None;
        }
        if let Some(lsda_encoding) = cie.lsda_encoding
            && lsda_encoding != 0xff
        {
            let width = pointer_size(lsda_encoding)?;
            let raw = bytes
                .get(..data_end)?
                .get(cursor.at..cursor.at.checked_add(width)?)?;
            lsda = raw.iter().any(|&byte| byte != 0);
        }
        cursor.at = data_end;
    } else if cie.lsda_encoding.is_some() {
        return None;
    }
    // The first instruction that is not a no-op.
    let mut mid_frame = false;
    while cursor.at < bounded_end {
        let opcode = cursor.u8()?;
        mid_frame = match opcode {
            0x00 => continue, // DW_CFA_nop
            // DW_CFA_advance_loc, DW_CFA_set_loc, DW_CFA_advance_loc1/2/4:
            // the first rule change, if any, applies after the start.
            op if op & 0xc0 == 0x40 => false,
            0x01..=0x04 => false,
            // A def_cfa_offset that only restates the entry offset.
            0x0e => cursor.uleb()? != 8,
            // Any other instruction changes a rule at the first address:
            // def_cfa (0x0c), def_cfa_register (0x0d), offset (0x80 | reg)
            // and the rest.
            _ => true,
        };
        break;
    }
    Some(Fde {
        begin,
        range,
        lsda,
        mid_frame,
    })
}

/// The address ranges the frame description entries of an unwind index
/// cover, and whether a handler may cover each: what [`cover`] reads.
///
/// The C++ and Rust personality routines find a function's landing pads
/// through the language-specific data area its FDE names, and the unwinder
/// finds the FDE by the address of the call that raised. A call at an
/// address inside an FDE without such an area, or inside no FDE at all,
/// therefore has no landing pad in its own function: what it raises leaves
/// the function.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct UnwindCover {
    /// `(start, end, handler)` in start order. `handler` is set for an FDE
    /// with a language-specific data area and for a row that could not be
    /// read, which then reaches to the next row's start.
    rows: Vec<(u64, u64, bool)>,
    /// For each row, the greatest end of the rows up to it that may hold a
    /// handler: rows of a well-formed index do not overlap, and this keeps
    /// the answer right when they do.
    handler_ends: Vec<u64>,
}

impl UnwindCover {
    /// The row with the greatest start at or below `address`.
    fn row_at(&self, address: u64) -> Option<usize> {
        self.rows
            .partition_point(|row| row.0 <= address)
            .checked_sub(1)
    }

    /// Whether no row that may hold a handler covers `address`.
    pub(crate) fn handler_free(&self, address: u64) -> bool {
        self.row_at(address)
            .is_none_or(|index| self.handler_ends[index] <= address)
    }

    /// The range `[start, end)` of the row that covers `address`, when the
    /// row was read and no other row overlaps it there.
    pub(crate) fn range(&self, address: u64) -> Option<(u64, u64)> {
        let index = self.row_at(address)?;
        let (start, end, _) = self.rows[index];
        let before = index
            .checked_sub(1)
            .is_none_or(|previous| self.rows[previous].1 <= start);
        let after = self.rows.get(index + 1).is_none_or(|next| next.0 >= end);
        (address < end && before && after).then_some((start, end))
    }
}

/// The cover of `rows` (function start, FDE address) of an unwind index,
/// for x86-64 and AArch64 alike. `read(address, limit)` returns up to
/// `limit` mapped bytes at a virtual address.
pub(crate) fn cover(
    rows: &[(u64, u64)],
    read: impl Fn(u64, usize) -> Option<Vec<u8>>,
) -> UnwindCover {
    let mut cies: BTreeMap<u64, Option<Cie>> = BTreeMap::new();
    let mut found = UnwindCover::default();
    for (index, &(start, fde)) in rows.iter().enumerate() {
        let entry = read(fde, ENTRY_BYTES).and_then(|bytes| {
            let cie_address = cie_of(&bytes, fde)?;
            let cie = cies
                .entry(cie_address)
                .or_insert_with(|| {
                    read(cie_address, ENTRY_BYTES).and_then(|bytes| parse_cie_of(&bytes, false))
                })
                .clone()?;
            parse_fde(&bytes, fde, &cie)
        });
        let row = match entry {
            Some(entry) if entry.begin == start && entry.range > 0 => {
                (start, start.saturating_add(entry.range), entry.lsda)
            }
            // Not read: anything up to the next row may be covered.
            _ => (
                start,
                rows.get(index + 1).map_or(u64::MAX, |next| next.0),
                true,
            ),
        };
        found.rows.push(row);
    }
    found.rows.sort_unstable();
    let mut greatest = 0;
    for &(_, end, handler) in &found.rows {
        if handler {
            greatest = greatest.max(end);
        }
        found.handler_ends.push(greatest);
    }
    found
}

#[cfg(test)]
mod leb_tests {
    use super::Cursor;

    #[test]
    fn a_uleb_that_does_not_fit_64_bits_is_refused() {
        // Finding 2-L12: the tenth byte carries bit 63 only; 0x7f there used
        // to be cut down to its lowest bit and returned as a value.
        let bytes = [0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x7f];
        assert_eq!(
            Cursor {
                bytes: &bytes,
                at: 0
            }
            .uleb(),
            None
        );
        let max = [0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01];
        assert_eq!(Cursor { bytes: &max, at: 0 }.uleb(), Some(u64::MAX));
        // Eleven bytes, truncated input.
        let long = [0x80; 11];
        assert_eq!(
            Cursor {
                bytes: &long,
                at: 0
            }
            .uleb(),
            None
        );
        assert_eq!(
            Cursor {
                bytes: &[0x80],
                at: 0
            }
            .uleb(),
            None
        );
        // The position moves past exactly the integer read, and not at all
        // on a refusal.
        let mut cursor = Cursor {
            bytes: &[0x88, 0x01, 0x78, 0xff],
            at: 0,
        };
        assert_eq!(cursor.uleb(), Some(0x88));
        assert_eq!(cursor.sleb(), Some(-8));
        assert_eq!((cursor.sleb(), cursor.at), (None, 3));
    }

    #[test]
    fn a_length_that_wraps_the_position_is_refused() {
        // Finding 2-L8: `at + length` wrapped in release builds and left
        // the position inside the record.
        let mut bytes = vec![0xff; 9];
        bytes.push(0x01);
        let mut cursor = Cursor {
            bytes: &bytes,
            at: 0,
        };
        assert_eq!(cursor.uleb_span(), None);
        let mut cursor = Cursor {
            bytes: &[0x03, 0, 0, 0],
            at: 0,
        };
        assert_eq!(cursor.uleb_span(), Some(4));
        assert_eq!(
            Cursor {
                bytes: &[0; 8],
                at: usize::MAX - 1
            }
            .u32(),
            None
        );
        assert_eq!(
            Cursor {
                bytes: &[0; 8],
                at: 2
            }
            .skip(usize::MAX),
            None
        );
        assert_eq!(super::cie_of(&[8, 0, 0, 0, 1, 0, 0, 0], u64::MAX - 1), None);

        // Hostile CIE with 'z' augmentation whose ULEB128 length exceeds the
        // buffer must return None without panicking.
        let hostile_cie = [
            0x20, 0, 0, 0, // declared length = 32
            0, 0, 0, 0, // CIE ID = 0
            1, // version = 1
            b'z', b'R', 0,    // augmentation "zR"
            1,    // code_align = 1
            0x78, // data_align = -8
            16,   // return_column = 16
            0x7f, // augmentation data length = 127 (> remaining bytes)
            0x1b, // R encoding
        ];
        assert_eq!(super::parse_cie_range_encoding(&hostile_cie, 8), None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A CIE as GCC writes it: version 1, "zR", code alignment 1, data
    /// alignment -8, return column 16, pcrel|sdata4, def_cfa rsp+8,
    /// offset r16 at cfa-8.
    fn cie() -> Vec<u8> {
        let body = [
            0, 0, 0, 0, // CIE id
            1, b'z', b'R', 0, 1, 0x78, 16, 1, 0x1b, // version .. augmentation data
            0x0c, 7, 8, 0x90, 1, 0, 0, // def_cfa rsp+8; offset r16 cfa-8; nops
        ];
        let mut bytes = (body.len() as u32).to_le_bytes().to_vec();
        bytes.extend(body);
        bytes
    }

    /// An FDE at `address` for `[begin, begin + range)` whose CIE is at
    /// `cie`, with `instructions`.
    fn fde(address: u64, cie: u64, begin: u64, range: u32, instructions: &[u8]) -> Vec<u8> {
        let mut body = ((address + 4 - cie) as u32).to_le_bytes().to_vec();
        let field = address + 8;
        body.extend(((begin as i64 - field as i64) as i32).to_le_bytes());
        body.extend(range.to_le_bytes());
        body.push(0); // augmentation data length
        body.extend(instructions);
        let mut bytes = (body.len() as u32).to_le_bytes().to_vec();
        bytes.extend(body);
        bytes
    }

    #[test]
    fn a_part_entered_in_another_frame_is_a_fragment_and_a_function_is_not() {
        let cie_at = 0x1000;
        // GCC's cold part: def_cfa rbp+16 and saved registers at once.
        let cold = fde(
            0x1100,
            cie_at,
            0x4000,
            0x22,
            &[0x0c, 6, 16, 0x83, 4, 0x86, 2],
        );
        // An ordinary function: advance 1, then def_cfa_offset 16.
        let normal = fde(0x1200, cie_at, 0x5000, 0x40, &[0x41, 0x0e, 16, 0x86, 2]);
        // An entry that only restates the entry CFA offset.
        let restated = fde(0x1300, cie_at, 0x6000, 0x10, &[0x0e, 8]);
        let read = |address: u64, _limit: usize| -> Option<Vec<u8>> {
            match address {
                0x1000 => Some(cie()),
                0x1100 => Some(cold.clone()),
                0x1200 => Some(normal.clone()),
                0x1300 => Some(restated.clone()),
                _ => None,
            }
        };
        let found = facts(
            &[(0x4000, 0x1100), (0x5000, 0x1200), (0x6000, 0x1300)],
            read,
        );
        assert_eq!(
            found.fragments.into_iter().collect::<Vec<_>>(),
            vec![(0x4000, 0x4022)]
        );
        // "zR" names no LSDA: no row has a handler.
        assert_eq!(
            found.without_handlers.into_iter().collect::<Vec<_>>(),
            vec![0x4000, 0x5000, 0x6000]
        );
    }

    #[test]
    fn fde_ranges_decodes_aarch64_cie_and_fde_address_range() {
        // AArch64 CIE: version 1, augmentation "zRB" (B = PAC B-key),
        // code_align = 4, data_align = -8 (0x78), return_column = 30 (x30),
        // aug_len = 1, R = 0x1b (pcrel | sdata4).
        let mut aarch64_cie = Vec::new();
        aarch64_cie.extend_from_slice(&0u32.to_le_bytes()); // CIE id
        aarch64_cie.push(1); // version
        aarch64_cie.extend_from_slice(b"zRB\0");
        aarch64_cie.push(4); // code alignment factor
        aarch64_cie.push(0x78); // data alignment factor (-8)
        aarch64_cie.push(30); // return register x30
        aarch64_cie.push(1); // augmentation data length
        aarch64_cie.push(0x1b); // pcrel sdata4
        let mut framed_cie = (aarch64_cie.len() as u32).to_le_bytes().to_vec();
        framed_cie.extend(aarch64_cie);

        let cie_at = 0x1000u64;
        let fde1 = fde(0x1100, cie_at, 0x4000, 0x84, &[]);
        let fde2 = fde(0x1140, cie_at, 0x4084, 0x3c, &[]);
        let ranges = fde_ranges(
            &[(0x4000, 0x1100), (0x4084, 0x1140), (0x5000, 0x9999)],
            8,
            |address, dst| {
                let src = match address {
                    0x1000 => framed_cie.as_slice(),
                    0x1100 => fde1.as_slice(),
                    0x1140 => fde2.as_slice(),
                    _ => return None,
                };
                let n = src.len().min(dst.len());
                dst[..n].copy_from_slice(&src[..n]);
                Some(n)
            },
        );
        assert_eq!(
            ranges,
            vec![(0x4000, Some(0x84)), (0x4084, Some(0x3c)), (0x5000, None),]
        );
    }

    #[test]
    fn cie_and_fde_parsers_honor_declared_entry_and_augmentation_lengths() {
        // CIE declaring aug_len = 0 for "zR" with trailing garbage bytes: must
        // NOT read past `data_end` into trailing bytes.
        let mut bad_aug_cie = Vec::new();
        bad_aug_cie.extend_from_slice(&0u32.to_le_bytes()); // CIE id
        bad_aug_cie.push(1); // version
        bad_aug_cie.extend_from_slice(b"zR\0");
        bad_aug_cie.push(1); // code align
        bad_aug_cie.push(0x78); // data align
        bad_aug_cie.push(16); // return col
        bad_aug_cie.push(0); // aug_len = 0 (too short for 'R')
        bad_aug_cie.push(0x1b); // trailing byte outside augmentation data
        let mut framed_bad_aug = (bad_aug_cie.len() as u32).to_le_bytes().to_vec();
        framed_bad_aug.extend(&bad_aug_cie);
        assert_eq!(parse_cie_range_encoding(&framed_bad_aug, 8), None);

        // CIE whose declared `length` ends before augmentation 'R', followed by
        // extra bytes in the caller's read buffer: must NOT read past `4 + length`.
        let mut short_cie = Vec::new();
        short_cie.extend_from_slice(&0u32.to_le_bytes());
        short_cie.push(1);
        short_cie.extend_from_slice(b"zR\0");
        short_cie.push(1);
        short_cie.push(0x78);
        short_cie.push(16);
        let declared_len = short_cie.len() as u32; // stops before aug_len + 'R'
        let mut framed_short_cie = declared_len.to_le_bytes().to_vec();
        framed_short_cie.extend(&short_cie);
        framed_short_cie.extend_from_slice(&[1, 0x1b]); // adjacent entry bytes
        assert_eq!(parse_cie_range_encoding(&framed_short_cie, 8), None);

        // FDE whose declared `length` is only 8 bytes (CIE pointer + begin, no range),
        // followed by trailing bytes in the buffer: must NOT read `range` from trailing bytes.
        let mut short_fde = Vec::new();
        short_fde.extend_from_slice(&8u32.to_le_bytes()); // declared length = 8
        short_fde.extend_from_slice(&0x104u32.to_le_bytes()); // cie_pointer
        short_fde.extend_from_slice(&0x2ef8i32.to_le_bytes()); // begin (pcrel)
        short_fde.extend_from_slice(&0x40u32.to_le_bytes()); // trailing bytes past 4+8
        assert_eq!(parse_fde_range(&short_fde, 0x1100, 0x1b, 8), None);

        // 32-bit ELF `DW_EH_PE_pcrel | DW_EH_PE_absptr` (0x10) with negative
        // signed 32-bit offset: field at 0x1108 + (-0x108) = 0x1000.
        let mut pcrel32_fde = Vec::new();
        pcrel32_fde.extend_from_slice(&12u32.to_le_bytes());
        pcrel32_fde.extend_from_slice(&0x104u32.to_le_bytes());
        pcrel32_fde.extend_from_slice(&(-0x108i32).to_le_bytes());
        pcrel32_fde.extend_from_slice(&0x50u32.to_le_bytes());
        assert_eq!(
            parse_fde_range(&pcrel32_fde, 0x1100, 0x10, 4),
            Some((0x1000, 0x50))
        );

        // 32-bit ELF `DW_EH_PE_pcrel | DW_EH_PE_udata4` (0x13) wraps modulo 2^32
        // (field 0x2008 + 0xffff_eff8u32 == 0x1000).
        let mut pcrel_udata4 = Vec::new();
        pcrel_udata4.extend_from_slice(&12u32.to_le_bytes());
        pcrel_udata4.extend_from_slice(&0x104u32.to_le_bytes());
        pcrel_udata4.extend_from_slice(&0xffff_eff8u32.to_le_bytes());
        pcrel_udata4.extend_from_slice(&0x40u32.to_le_bytes());
        assert_eq!(
            parse_fde_range(&pcrel_udata4, 0x2000, 0x13, 4),
            Some((0x1000, 0x40))
        );

        // 64-bit ELF `DW_EH_PE_pcrel | DW_EH_PE_udata8` (0x14) with negative
        // two's-complement offset (>= 2^63) wraps modulo 2^64 cleanly.
        let mut pcrel_udata8 = Vec::new();
        pcrel_udata8.extend_from_slice(&20u32.to_le_bytes());
        pcrel_udata8.extend_from_slice(&0x104u32.to_le_bytes());
        pcrel_udata8.extend_from_slice(&((-0x1008i64) as u64).to_le_bytes());
        pcrel_udata8.extend_from_slice(&0x60u64.to_le_bytes());
        assert_eq!(
            parse_fde_range(&pcrel_udata8, 0x2000, 0x14, 8),
            Some((0x1000, 0x60))
        );

        // I12: parse_cie / parse_fde reject truncated augmentation, zero length,
        // and DW_EH_PE_indirect pointers.
        let bad_cie_z = [
            14u8, 0, 0, 0, // length = 14
            0, 0, 0, 0, // CIE id = 0
            1, // version 1
            b'z', b'R', 0, // augmentation "zR"
            1, 0x78, 16, // code_align=1, data_align=-8, ra=16
            0,  // augmentation data length = 0, but 'R' needs 1 byte!
            0x1b, 0x0c,
        ];
        assert!(parse_cie(&bad_cie_z).is_none());

        let cie_indirect = Cie {
            pointer_encoding: 0x9b, // DW_EH_PE_indirect | pcrel | sdata4
            lsda_encoding: None,
            has_length: false,
            standard_entry: true,
        };
        let mut fde_buf = Vec::new();
        fde_buf.extend_from_slice(&12u32.to_le_bytes());
        fde_buf.extend_from_slice(&0x10u32.to_le_bytes());
        fde_buf.extend_from_slice(&0x100i32.to_le_bytes());
        fde_buf.extend_from_slice(&0x20u32.to_le_bytes());
        assert!(parse_fde(&fde_buf, 0x2000, &cie_indirect).is_none());
        let zero_len_fde = [0u8; 16];
        let cie_ok = Cie {
            pointer_encoding: 0x1b,
            lsda_encoding: None,
            has_length: false,
            standard_entry: true,
        };
        assert!(parse_fde(&zero_len_fde, 0x2000, &cie_ok).is_none());
    }

    /// A CIE with an LSDA pointer, as a C++ compiler writes it ("zPLR"),
    /// with the alignment factors and return column given.
    fn cie_with_lsda(code_align: u8, return_column: u8) -> Vec<u8> {
        let body = [
            0,
            0,
            0,
            0, // CIE id
            1,
            b'z',
            b'P',
            b'L',
            b'R',
            0,
            code_align,
            0x78,
            return_column,
            7,    // augmentation data length
            0x9b, // personality: indirect pcrel sdata4
            0,
            0,
            0,
            0,    // personality pointer
            0x1b, // LSDA: pcrel sdata4
            0x1b, // FDE pointers: pcrel sdata4
            0,
            0,
            0,
        ];
        let mut bytes = (body.len() as u32).to_le_bytes().to_vec();
        bytes.extend(body);
        bytes
    }

    /// An FDE under [`cie_with_lsda`], with the LSDA pointer given.
    fn fde_with_lsda(address: u64, cie: u64, begin: u64, range: u32, lsda: i32) -> Vec<u8> {
        let mut body = ((address + 4 - cie) as u32).to_le_bytes().to_vec();
        let field = address + 8;
        body.extend(((begin as i64 - field as i64) as i32).to_le_bytes());
        body.extend(range.to_le_bytes());
        body.push(4); // augmentation data length
        body.extend(lsda.to_le_bytes());
        let mut bytes = (body.len() as u32).to_le_bytes().to_vec();
        bytes.extend(body);
        bytes
    }

    /// The cover names, for x86-64 and AArch64 frame descriptions alike,
    /// which addresses a handler may cover: those of an FDE with a
    /// language-specific data area and those of a row that was not read.
    /// An address in an FDE without one, or in no row, is free of handlers.
    #[test]
    fn the_cover_tells_addresses_a_handler_may_cover_from_the_rest() {
        // AArch64: code alignment 4, return column 30. `facts` reads no
        // such CIE; the cover does.
        for (code_align, return_column) in [(1, 16), (4, 30)] {
            let plain = fde(0x1100, 0x1000, 0x4000, 0x20, &[]);
            let handled = fde_with_lsda(0x1200, 0x1080, 0x5000, 0x40, 0x1234);
            let unhandled = fde_with_lsda(0x1300, 0x1080, 0x6000, 0x10, 0);
            let read = |address: u64, _limit: usize| -> Option<Vec<u8>> {
                match address {
                    0x1000 => {
                        let mut plain_cie = cie();
                        // Version, "zR", then the two factors and the column.
                        plain_cie[12] = code_align;
                        plain_cie[14] = return_column;
                        Some(plain_cie)
                    }
                    0x1080 => Some(cie_with_lsda(code_align, return_column)),
                    0x1100 => Some(plain.clone()),
                    0x1200 => Some(handled.clone()),
                    0x1300 => Some(unhandled.clone()),
                    // The row at 0x7000 names an FDE that cannot be read.
                    _ => None,
                }
            };
            let found = cover(
                &[
                    (0x4000, 0x1100),
                    (0x5000, 0x1200),
                    (0x6000, 0x1300),
                    (0x7000, 0x1400),
                    (0x8000, 0x1100),
                ],
                read,
            );
            // No row below 0x4000; a row without an LSDA; the gap after it.
            for free in [
                0x3fff, 0x4000, 0x401f, 0x4020, 0x4fff, 0x6000, 0x600f, 0x6010,
            ] {
                assert!(found.handler_free(free), "{code_align} 0x{free:x}");
            }
            // The FDE with an LSDA, and the unread row up to the next one.
            for covered in [0x5000, 0x503f, 0x7000, 0x7fff] {
                assert!(!found.handler_free(covered), "{code_align} 0x{covered:x}");
            }
            assert!(found.handler_free(0x5040));
            // The row at 0x8000 names the FDE of 0x4000: its start does not
            // match, so it is not read and reaches to the end.
            assert!(!found.handler_free(0x8000) && !found.handler_free(u64::MAX - 1));
            assert_eq!(found.range(0x4010), Some((0x4000, 0x4020)));
            assert_eq!(found.range(0x4020), None);
            assert_eq!(found.range(0x5001), Some((0x5000, 0x5040)));
            assert_eq!(found.range(0x3000), None);
        }
        // Without rows nothing is covered.
        let empty = cover(&[], |_, _| None);
        assert!(empty.handler_free(0x1000));
        assert_eq!(empty.range(0x1000), None);
    }

    /// The x86-64 reader still refuses a CIE of another machine: its
    /// fragment rule is about the x86-64 entry frame.
    #[test]
    fn the_fragment_reader_still_refuses_a_cie_of_another_machine() {
        let mut other = cie();
        other[12] = 4;
        other[14] = 30;
        assert!(parse_cie(&other).is_none());
        assert!(parse_cie_of(&other, false).is_some());
        assert!(parse_cie(&cie()).is_some());
    }
}
