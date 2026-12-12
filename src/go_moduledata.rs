//! Verify the text anchor in a linked Go runtime module record.
//!
//! In recent Go executables the pcHeader's former textStart field is zero.
//! Validate the recorded moduledata pointers against this exact pclntab before
//! using moduledata.text. A linker may put other code before Go's text.

use std::ops::Range;

use anyhow::{Result, ensure};

const HEADER_WORDS: usize = 8;
const MODULE_PREFIX_WORDS: usize = 24;

pub(crate) fn find_text(
    data: &[u8],
    table_address: u64,
    table: &[u8],
    code: Range<u64>,
) -> Result<Option<Range<u64>>> {
    Ok(find_module(data, table_address, table, code)?.map(|module| module.text))
}

pub(crate) struct Module<'a> {
    pub text: Range<u64>,
    record: &'a [u8],
}

impl Module<'_> {
    /// Go added a word after gofunc when it moved funcdata into pclntab.
    /// Bind both section mappings to this module's types and itablinks.
    pub(crate) fn matches_itabs(&self, ro: &Range<u64>, links: &Range<u64>) -> bool {
        let Some(record) = self.record.get(..51 * 8) else {
            return false;
        };
        let at = if ro.contains(&word(record, 40, 8)) {
            47
        } else {
            48
        };
        let count = word(record, at + 1, 8);
        word(record, 37, 8) == ro.start
            && word(record, 38, 8) == ro.end
            && word(record, at, 8) == links.start
            && count == word(record, at + 2, 8)
            && count.checked_mul(8) == Some(links.end - links.start)
    }

    /// Go 1.20+ amd64. New linkers put go.func.* after the function
    /// records. Older ones keep it within the read-only type data.
    pub(crate) fn func_data(&self, pcln: &Range<u64>, ro: &Range<u64>) -> Option<Range<u64>> {
        let record = self.record.get(..41 * 8)?;
        let start = word(record, 40, 8);
        if word(record, 39, 8) != ro.start || !start.is_multiple_of(4) {
            return None;
        }
        if pcln.contains(&start) {
            let end = word(self.record.get(..42 * 8)?, 41, 8);
            let records_end = word(record, 13, 8).checked_add(word(record, 14, 8))?;
            return (end == pcln.end && start >= records_end).then_some(start..end);
        }
        (ro.contains(&start) && word(record, 38, 8) == ro.end).then_some(start..ro.end)
    }
}

pub(crate) fn find_module<'a>(
    data: &'a [u8],
    table_address: u64,
    table: &[u8],
    code: Range<u64>,
) -> Result<Option<Module<'a>>> {
    let Some(&[0xf0 | 0xf1, 0xff, 0xff, 0xff, 0, 0, 1 | 4, width @ (4 | 8)]) = table.get(..8)
    else {
        return Ok(None);
    };
    let width = usize::from(width);
    let Some(prefix) = table.get(8..8 + HEADER_WORDS * width) else {
        return Ok(None);
    };
    let nfunc = word(prefix, 0, width);
    let legacy_text_base = word(prefix, 2, width) != 0;
    let offsets: [_; 5] = std::array::from_fn(|index| word(prefix, index + 3, width));
    let table_len = table.len() as u64;
    let [_, _, _, _, pcln] = offsets;
    let Some(last_row) = nfunc
        .checked_mul(8)
        .and_then(|count| pcln.checked_add(count))
    else {
        return Ok(None);
    };
    if nfunc == 0
        || offsets[0] < (8 + prefix.len()) as u64
        || offsets.windows(2).any(|adjacent| adjacent[0] > adjacent[1])
        || last_row.checked_add(4).is_none_or(|end| end > table_len)
    {
        return Ok(None);
    }
    let first_pc = entry_offset(table, pcln as usize);
    let last_pc = entry_offset(table, last_row as usize);
    if first_pc >= last_pc {
        return Ok(None);
    }
    let addresses = offsets.map(|offset| table_address.checked_add(offset));
    let ftab_len = nfunc + 1;
    let mut found = None;
    for (index, module) in data
        .windows(MODULE_PREFIX_WORDS * width)
        .step_by(width)
        .enumerate()
    {
        let word = |index| word(module, index, width);
        if word(0) != table_address {
            continue;
        }
        // The runtime module holds slices for funcnametab, cutab, filetab,
        // pctab, pclntable and ftab in that order. cutab elements are u32.
        let ends = [offsets[1], offsets[2], offsets[3], pcln, table_len];
        let slices_match = (0..5).all(|slot| {
            let index = 1 + slot * 3;
            let byte_width = if slot == 1 { 4 } else { 1 };
            let len = word(index + 1);
            let available = ends[slot] - offsets[slot];
            let legacy_cutab = slot == 1
                && legacy_text_base
                && len.is_multiple_of(4)
                && available
                    .checked_sub(len)
                    .is_some_and(|padding| padding < 32)
                && table[(offsets[slot] + len) as usize..ends[slot] as usize]
                    .iter()
                    .all(|&byte| byte == 0);
            Some(word(index)) == addresses[slot]
                && len == word(index + 2)
                && (legacy_cutab
                    || len
                        .checked_mul(byte_width)
                        .is_some_and(|bytes| bytes <= available))
                && (slot != 4 || len >= last_row + 4 - pcln)
        });
        if !slices_match
            || Some(word(16)) != addresses[4]
            || word(17) != ftab_len
            || word(18) != ftab_len
        {
            continue;
        }
        let text = word(22)..word(23);
        let min_pc = word(20);
        let max_pc = word(21);
        if text.start >= code.start
            && text.end <= code.end
            && max_pc <= text.end
            && text.start.checked_add(first_pc) == Some(min_pc)
            && text.start.checked_add(last_pc) == Some(max_pc)
        {
            ensure!(found.is_none(), "ambiguous Go runtime text mapping");
            found = Some(Module {
                text,
                record: &data[index * width..],
            });
        }
    }
    Ok(found)
}

fn word(bytes: &[u8], index: usize, width: usize) -> u64 {
    let start = index * width;
    if width == 4 {
        entry_offset(bytes, start)
    } else {
        u64::from_le_bytes(bytes[start..start + width].try_into().unwrap())
    }
}

fn entry_offset(table: &[u8], at: usize) -> u64 {
    u64::from(u32::from_le_bytes(table[at..at + 4].try_into().unwrap()))
}

#[cfg(test)]
mod tests {
    use super::*;

    const MODULE_PREFIX_BYTES: usize = MODULE_PREFIX_WORDS * 8;

    #[test]
    fn trace_data_stays_within_the_verified_linker_extent() {
        let mut bytes = [0; 42 * 8];
        let range = |record: &[u8]| {
            Module {
                text: 0x100..0x200,
                record,
            }
            .func_data(&(0x500..0x900), &(0x200..0x400))
        };
        for (i, v) in [
            (13, 0x600),
            (14, 0x100),
            (38, 0x400),
            (39, 0x200),
            (40, 0x300),
        ] {
            set_word(&mut bytes, i, v);
        }
        assert_eq!(range(&bytes), Some(0x300..0x400));
        set_word(&mut bytes, 40, 0x700);
        assert_eq!(range(&bytes), None);
        set_word(&mut bytes, 41, 0x900);
        assert_eq!(range(&bytes), Some(0x700..0x900));
        set_word(&mut bytes, 40, 0x6fc);
        assert_eq!(range(&bytes), None);
    }

    #[test]
    fn agrees_with_go_tables_and_accepts_text_after_non_go_code() -> Result<()> {
        let mut table = [0_u8; 256];
        table[..8].copy_from_slice(&[0xf1, 0xff, 0xff, 0xff, 0, 0, 1, 8]);
        let offsets = [72, 80, 88, 96, 104];
        for (index, value) in [(1, 2)].into_iter().chain((4..).zip(offsets)) {
            set_word(&mut table, index, value);
        }
        table[120..124].copy_from_slice(&30_u32.to_le_bytes());
        let base = 0x4000;
        let mut module = [0_u8; MODULE_PREFIX_BYTES];
        set_word(&mut module, 0, base);
        for (slot, offset) in offsets.into_iter().enumerate() {
            let index = 1 + slot * 3;
            let count = [8, 2, 8, 8, 64][slot];
            set_word(&mut module, index, base + offset);
            set_word(&mut module, index + 1, count);
            set_word(&mut module, index + 2, count);
        }
        for (index, value) in [
            (16, base + 104),
            (17, 3),
            (18, 3),
            (20, 0x1100),
            (21, 0x111e),
            (22, 0x1100),
            (23, 0x111f),
        ] {
            set_word(&mut module, index, value);
        }
        let code = 0x1000..0x2000;
        assert_eq!(
            find_text(&module, base, &table, code.clone())?,
            Some(0x1100..0x111f)
        );
        let duplicate: Vec<_> = module.into_iter().chain(module).collect();
        assert!(find_text(&duplicate, base, &table, code.clone()).is_err());
        set_word(&mut module, 20, 0x1000);
        assert!(find_text(&module, base, &table, code)?.is_none());
        Ok(())
    }

    #[test]
    fn historical_cutab_byte_count_requires_legacy_base_and_zero_padding() -> Result<()> {
        let mut table = [0_u8; 256];
        table[..8].copy_from_slice(&[0xf0, 0xff, 0xff, 0xff, 0, 0, 1, 8]);
        let offsets = [72, 80, 88, 96, 104];
        for (index, value) in [(1, 2)].into_iter().chain((4..).zip(offsets)) {
            set_word(&mut table, index, value);
        }
        table[112..116].copy_from_slice(&16_u32.to_le_bytes());
        table[120..124].copy_from_slice(&30_u32.to_le_bytes());
        let base = 0x4000;
        let mut module = [0_u8; MODULE_PREFIX_BYTES];
        set_word(&mut module, 0, base);
        for (slot, offset) in offsets.into_iter().enumerate() {
            let index = 1 + slot * 3;
            let count = [8, 4, 8, 8, 64][slot];
            set_word(&mut module, index, base + offset);
            set_word(&mut module, index + 1, count);
            set_word(&mut module, index + 2, count);
        }
        for (index, value) in [
            (16, base + 104),
            (17, 3),
            (18, 3),
            (20, 0x1100),
            (21, 0x111e),
            (22, 0x1100),
            (23, 0x111f),
        ] {
            set_word(&mut module, index, value);
        }
        let code = 0x1000..0x2000;
        assert!(find_text(&module, base, &table, code.clone())?.is_none());
        set_word(&mut table, 3, 0x1100);
        assert_eq!(
            find_text(&module, base, &table, code.clone())?,
            Some(0x1100..0x111f)
        );
        table[84] = 1;
        assert!(find_text(&module, base, &table, code)?.is_none());
        Ok(())
    }

    fn set_word(bytes: &mut [u8], index: usize, value: u64) {
        let start = index * 8;
        bytes[start..start + 8].copy_from_slice(&value.to_le_bytes());
    }
}
