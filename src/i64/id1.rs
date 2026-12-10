use anyhow::{Result, bail, ensure};

const PAGE: usize = 0x2000;
const MAX_FLAGS: usize = 64 * 1024 * 1024;

/// One half-open address range and its raw, per-address IDA flags.
/// The low byte is the byte value; bit 0x100 indicates it is initialized.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Range {
    pub start: u64,
    pub end: u64,
    pub flags: Vec<u32>,
}

fn u32_at(data: &[u8], offset: usize) -> Result<u32> {
    let bytes = data
        .get(offset..offset + 4)
        .ok_or_else(|| anyhow::anyhow!("truncated ID1 header"))?;
    Ok(u32::from_le_bytes(bytes.try_into().unwrap()))
}

fn u64_at(data: &[u8], offset: usize) -> Result<u64> {
    let bytes = data
        .get(offset..offset + 8)
        .ok_or_else(|| anyhow::anyhow!("truncated ID1 header"))?;
    Ok(u64::from_le_bytes(bytes.try_into().unwrap()))
}

pub(super) fn parse(data: &[u8]) -> Result<Vec<Range>> {
    parse_limited(data, MAX_FLAGS)
}

fn parse_limited(data: &[u8], max_flags: usize) -> Result<Vec<Range>> {
    ensure!(data.len() >= PAGE, "truncated ID1 header page");
    let (count, pages, header, entry, explicit_offsets) = match &data[..4] {
        b"VA*\0" => {
            ensure!(
                u32_at(data, 4)? == 3 && u32_at(data, 12)? == 2048,
                "invalid ID1 header"
            );
            (
                u32_at(data, 8)? as usize,
                u32_at(data, 16)? as usize,
                20,
                16,
                false,
            )
        }
        b"Va0\0" | b"Va1\0" | b"Va2\0" | b"Va3\0" | b"Va4\0" => (
            u16::from_le_bytes(data[4..6].try_into().unwrap()) as usize,
            u16::from_le_bytes(data[6..8].try_into().unwrap()) as usize,
            8,
            24,
            true,
        ),
        _ => bail!("unsupported ID1 signature"),
    };
    ensure!(
        pages > 0
            && pages
                .checked_mul(PAGE)
                .is_some_and(|size| size <= data.len()),
        "invalid ID1 page count"
    );
    ensure!(
        count <= (PAGE - header) / entry,
        "ID1 range table exceeds header page"
    );
    let page_end = pages * PAGE;
    let mut ranges = Vec::with_capacity(count);
    let mut spans = Vec::with_capacity(count);
    let mut next = PAGE;
    let mut total = 0usize;
    for i in 0..count {
        let at = header + i * entry;
        let start = u64_at(data, at)?;
        let end = u64_at(data, at + 8)?;
        let len = usize::try_from(
            end.checked_sub(start)
                .ok_or_else(|| anyhow::anyhow!("invalid ID1 address range"))?,
        )?;
        total = total
            .checked_add(len)
            .ok_or_else(|| anyhow::anyhow!("ID1 range size overflow"))?;
        let offset = if explicit_offsets {
            usize::try_from(u64_at(data, at + 16)?)?
        } else {
            next
        };
        let finish = offset
            .checked_add(
                len.checked_mul(4)
                    .ok_or_else(|| anyhow::anyhow!("ID1 data size overflow"))?,
            )
            .ok_or_else(|| anyhow::anyhow!("ID1 data offset overflow"))?;
        ensure!(
            offset >= PAGE && finish <= page_end,
            "ID1 range data outside section"
        );
        if total > max_flags {
            return Err(super::Limit("id1_flags_limit").into());
        }
        spans.push((offset, finish));
        let flags = data[offset..finish]
            .chunks_exact(4)
            .map(|chunk| u32::from_le_bytes(chunk.try_into().unwrap()))
            .collect();
        ranges.push(Range { start, end, flags });
        next = finish;
    }
    spans.sort_unstable();
    ensure!(
        spans.windows(2).all(|w| w[0].1 <= w[1].0),
        "overlapping ID1 data ranges"
    );
    ranges.sort_unstable_by_key(|range| range.start);
    ensure!(
        ranges.windows(2).all(|w| w[0].end <= w[1].start),
        "overlapping ID1 address ranges"
    );
    Ok(ranges)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_vax_ranges_and_raw_flags() {
        let mut data = vec![0; PAGE * 2];
        data[..4].copy_from_slice(b"VA*\0");
        data[4..8].copy_from_slice(&3u32.to_le_bytes());
        data[8..12].copy_from_slice(&2u32.to_le_bytes());
        data[12..16].copy_from_slice(&2048u32.to_le_bytes());
        data[16..20].copy_from_slice(&2u32.to_le_bytes());
        data[20..28].copy_from_slice(&0x1000u64.to_le_bytes());
        data[28..36].copy_from_slice(&0x1002u64.to_le_bytes());
        data[36..44].copy_from_slice(&0x2000u64.to_le_bytes());
        data[44..52].copy_from_slice(&0x2001u64.to_le_bytes());
        for (i, flag) in [0x100_0190u32, 0x42, 0x600_01ff].iter().enumerate() {
            data[PAGE + i * 4..PAGE + i * 4 + 4].copy_from_slice(&flag.to_le_bytes());
        }
        let ranges = parse(&data).unwrap();
        assert_eq!(
            ranges[0],
            Range {
                start: 0x1000,
                end: 0x1002,
                flags: vec![0x100_0190, 0x42]
            }
        );
        assert_eq!(ranges[1].flags, vec![0x600_01ff]);
        data[28..36].copy_from_slice(&0x3000u64.to_le_bytes());
        assert!(parse(&data).is_err());
        data[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(parse(&data).is_err());
        assert!(parse(&data[..PAGE - 1]).is_err());
    }

    #[test]
    fn flag_cap_is_distinct_from_invalid_range_data() {
        let mut data = vec![0; PAGE * 2];
        data[..4].copy_from_slice(b"VA*\0");
        data[4..8].copy_from_slice(&3u32.to_le_bytes());
        data[8..12].copy_from_slice(&1u32.to_le_bytes());
        data[12..16].copy_from_slice(&2048u32.to_le_bytes());
        data[16..20].copy_from_slice(&2u32.to_le_bytes());
        data[20..28].copy_from_slice(&0x1000u64.to_le_bytes());
        data[28..36].copy_from_slice(&0x1001u64.to_le_bytes());
        let error = parse_limited(&data, 0).unwrap_err();
        assert_eq!(
            error.downcast_ref::<super::super::Limit>().unwrap().0,
            "id1_flags_limit"
        );
        data[28..36].copy_from_slice(&0x4000u64.to_le_bytes());
        let error = parse_limited(&data, 0).unwrap_err();
        assert!(error.downcast_ref::<super::super::Limit>().is_none());
    }

    #[test]
    fn parses_legacy_explicit_offsets_and_rejects_overlap() {
        let mut data = vec![0; PAGE * 2];
        data[..4].copy_from_slice(b"Va4\0");
        data[4..6].copy_from_slice(&2u16.to_le_bytes());
        data[6..8].copy_from_slice(&2u16.to_le_bytes());
        for (i, (start, offset)) in [(0x2000u64, PAGE as u64 + 4), (0x1000, PAGE as u64)]
            .iter()
            .enumerate()
        {
            let at = 8 + i * 24;
            data[at..at + 8].copy_from_slice(&start.to_le_bytes());
            data[at + 8..at + 16].copy_from_slice(&(start + 1).to_le_bytes());
            data[at + 16..at + 24].copy_from_slice(&offset.to_le_bytes());
        }
        data[PAGE..PAGE + 4].copy_from_slice(&0x1234u32.to_le_bytes());
        assert_eq!(parse(&data).unwrap()[0].flags, vec![0x1234]);
        data[48..56].copy_from_slice(&(PAGE as u64 + 4).to_le_bytes());
        assert!(parse(&data).is_err());
    }
}
