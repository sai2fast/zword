use std::collections::HashMap;

use anyhow::{Context, Result, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use serde_json::{Value, json};

// ID0 is already bounded, but JSON rows can amplify its size substantially.
const MAX_FUNCTIONS: usize = 100_000;
const MAX_NAME_BYTES: usize = 32 * 1024 * 1024;
const FUNC_TAIL: u16 = 0x8000;

// IDA's packed 32-bit integer, used twice (low word first) for 64-bit values.
fn dd(data: &[u8], pos: &mut usize) -> Result<u32> {
    let first = *data.get(*pos).context("truncated packed function value")?;
    let len = if first & 0x80 == 0 {
        1
    } else if first & 0xc0 != 0xc0 {
        2
    } else if first & 0xe0 != 0xe0 {
        4
    } else {
        5
    };
    let bytes = data
        .get(*pos..*pos + len)
        .context("truncated packed function value")?;
    *pos += len;
    Ok(match len {
        1 => first as u32,
        2 => (((first & 0x7f) as u32) << 8) | bytes[1] as u32,
        4 => {
            (((first & 0x3f) as u32) << 24)
                | ((bytes[1] as u32) << 16)
                | ((bytes[2] as u32) << 8)
                | bytes[3] as u32
        }
        _ => u32::from_be_bytes([bytes[1], bytes[2], bytes[3], bytes[4]]),
    })
}

fn dq(data: &[u8], pos: &mut usize) -> Result<u64> {
    let low = dd(data, pos)? as u64;
    Ok(low | ((dd(data, pos)? as u64) << 32))
}

fn dw(data: &[u8], pos: &mut usize) -> Result<u16> {
    let first = *data.get(*pos).context("truncated packed function flags")?;
    let len = if first & 0x80 == 0 {
        1
    } else if first & 0xc0 != 0xc0 {
        2
    } else {
        3
    };
    let bytes = data
        .get(*pos..*pos + len)
        .context("truncated packed function flags")?;
    *pos += len;
    Ok(match len {
        1 => first as u16,
        2 => (((first & 0x7f) as u16) << 8) | bytes[1] as u16,
        _ => u16::from_be_bytes([bytes[1], bytes[2]]),
    })
}

/// IDA-stated entry chunks from the `$ funcs` netnode, not inferred code.
pub(super) fn inventory_bounded(
    records: &[(Vec<u8>, Vec<u8>)],
    partial: &mut Vec<&'static str>,
) -> Result<Vec<Value>> {
    let mut node = None;
    for (key, value) in records {
        if key == b"N$ funcs" {
            ensure!(node.is_none(), "duplicate $ funcs netnode");
            let bytes: [u8; 8] = value
                .as_slice()
                .try_into()
                .context("invalid $ funcs netnode ID")?;
            node = Some(u64::from_le_bytes(bytes));
        }
    }
    let node = node.context("missing $ funcs netnode; function inventory unavailable")?;
    let mut prefix = [0u8; 10];
    prefix[0] = b'.';
    prefix[1..9].copy_from_slice(&node.to_be_bytes());
    prefix[9] = b'S';

    let mut rows = Vec::new();
    let mut starts = HashMap::new();
    for (key, value) in records {
        if !key.starts_with(&prefix) {
            continue;
        }
        ensure!(key.len() == 18, "unsupported $ funcs supval key length");
        let index = u64::from_be_bytes(key[10..18].try_into().unwrap());
        let mut pos = 0;
        let start = dq(value, &mut pos).context("invalid $ funcs start")?;
        let size = dq(value, &mut pos).context("invalid $ funcs size")?;
        let flags = dw(value, &mut pos).context("invalid $ funcs flags")?;
        ensure!(
            index == start,
            "$ funcs index does not match function start"
        );
        let end = start.checked_add(size).context("$ funcs end overflow")?;
        ensure!(size != 0, "empty $ funcs range");
        if flags & FUNC_TAIL != 0 {
            continue;
        }
        if rows.len() == MAX_FUNCTIONS {
            partial.push("function_count_limit");
            break;
        }
        ensure!(
            starts.insert(start, rows.len()).is_none(),
            "duplicate IDA function start"
        );
        rows.push(json!({"start": format!("0x{start:x}"), "end": format!("0x{end:x}"), "flags": flags, "name": null, "origin": "ida_database", "observation": "database_claim"}));
    }

    let mut name_bytes = 0usize;
    for (key, value) in records {
        if key.len() != 10 || key[0] != b'.' || key[9] != b'N' {
            continue;
        }
        let address = u64::from_be_bytes(key[1..9].try_into().unwrap());
        let Some(&row) = starts.get(&address) else {
            continue;
        };
        ensure!(
            rows[row]["name"].is_null() && rows[row].get("name_raw_base64").is_none(),
            "duplicate IDA function name"
        );
        let name = value.strip_suffix(&[0]).unwrap_or(value);
        name_bytes = name_bytes
            .checked_add(name.len())
            .context("function names too large")?;
        if name_bytes > MAX_NAME_BYTES {
            partial.push("function_name_bytes_limit");
            break;
        }
        match std::str::from_utf8(name) {
            Ok(name) => rows[row]["name"] = json!(name),
            Err(_) => rows[row]["name_raw_base64"] = json!(STANDARD.encode(name)),
        }
    }
    Ok(rows)
}

/// Names whose addresses are in IDA's stored address ranges.
pub(super) fn names_bounded(
    records: &[(Vec<u8>, Vec<u8>)],
    ranges: &[super::Range],
    partial: &mut Vec<&'static str>,
) -> Result<Vec<Value>> {
    let mut rows = Vec::new();
    let mut name_bytes = 0usize;
    for (key, value) in records {
        if key.len() != 10 || key[0] != b'.' || key[9] != b'N' {
            continue;
        }
        let address = u64::from_be_bytes(key[1..9].try_into().unwrap());
        let index = ranges.partition_point(|range| range.start <= address);
        if index == 0 || address >= ranges[index - 1].end {
            continue;
        }
        if rows.len() == MAX_FUNCTIONS {
            partial.push("address_name_count_limit");
            break;
        }
        let name = value.strip_suffix(&[0]).unwrap_or(value);
        name_bytes = name_bytes
            .checked_add(name.len())
            .context("address names too large")?;
        if name_bytes > MAX_NAME_BYTES {
            partial.push("address_name_bytes_limit");
            break;
        }
        let mut row = json!({"address": format!("0x{address:x}"), "name": null, "origin": "ida_database", "observation": "database_claim"});
        match std::str::from_utf8(name) {
            Ok(name) => row["name"] = json!(name),
            Err(_) => row["name_raw_base64"] = json!(STANDARD.encode(name)),
        }
        rows.push(row);
    }
    Ok(rows)
}

#[cfg(test)]
fn inventory(records: &[(Vec<u8>, Vec<u8>)]) -> Result<Vec<Value>> {
    inventory_bounded(records, &mut Vec::new())
}

#[cfg(test)]
fn names(records: &[(Vec<u8>, Vec<u8>)], ranges: &[super::Range]) -> Result<Vec<Value>> {
    names_bounded(records, ranges, &mut Vec::new())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(node: u64, tag: u8, index: Option<u64>) -> Vec<u8> {
        let mut key = vec![b'.'];
        key.extend(node.to_be_bytes());
        key.push(tag);
        if let Some(index) = index {
            key.extend(index.to_be_bytes());
        }
        key
    }

    #[test]
    fn entry_chunks_and_names_without_tails() {
        let node = 0xff00_0000_0000_0001u64;
        let records = vec![
            (b"N$ funcs".to_vec(), node.to_le_bytes().to_vec()),
            (key(node, b'S', Some(0x10)), vec![0x10, 0, 0x20, 0, 0]),
            (
                key(node, b'S', Some(0x40)),
                vec![0x40, 0, 0x10, 0, 0xff, 0x80, 0],
            ),
            (key(0x10, b'N', None), b"entry\0".to_vec()),
        ];
        let rows = inventory(&records).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["start"], "0x10");
        assert_eq!(rows[0]["end"], "0x30");
        assert_eq!(rows[0]["name"], "entry");
    }

    #[test]
    fn address_names_exclude_unmapped_nodes() {
        let records = vec![
            (key(0x10, b'N', None), b"label\0".to_vec()),
            (key(0x11, b'N', None), vec![0xff, 0]),
            (key(0x20, b'N', None), b"unmapped\0".to_vec()),
        ];
        let ranges = vec![super::super::Range {
            start: 0x10,
            end: 0x12,
            flags: vec![0; 2],
        }];
        let rows = names(&records, &ranges).unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["address"], "0x10");
        assert_eq!(rows[0]["name"], "label");
        assert_eq!(rows[1]["name_raw_base64"], "/w==");
    }

    #[test]
    fn address_name_cap_returns_partial_inventory() {
        let records = vec![(key(0x10, b'N', None), b"label".to_vec()); MAX_FUNCTIONS + 1];
        let ranges = vec![super::super::Range {
            start: 0x10,
            end: 0x11,
            flags: vec![0],
        }];
        let mut partial = Vec::new();
        let rows = names_bounded(&records, &ranges, &mut partial).unwrap();
        assert_eq!(rows.len(), MAX_FUNCTIONS);
        assert_eq!(partial, ["address_name_count_limit"]);
    }

    #[test]
    fn public_kernel32_entry_boundaries() {
        // python-idb's public kernel32 fixture documents this entry chunk.
        let node = 0xff00_0000_0000_0001u64;
        let records = vec![
            (b"N$ funcs".to_vec(), node.to_le_bytes().to_vec()),
            (
                key(node, b'S', Some(0x68901695)),
                vec![0xff, 0x68, 0x90, 0x16, 0x95, 0, 0x1b, 0, 0],
            ),
        ];
        let rows = inventory(&records).unwrap();
        assert_eq!(rows[0]["start"], "0x68901695");
        assert_eq!(rows[0]["end"], "0x689016b0");
    }

    #[test]
    fn invalid_names_and_truncated_records() {
        let node = 0xff00_0000_0000_0001u64;
        let mut records = vec![
            (b"N$ funcs".to_vec(), node.to_le_bytes().to_vec()),
            (key(node, b'S', Some(1)), vec![1, 0, 2, 0, 0]),
            (key(1, b'N', None), vec![0xff, 0]),
        ];
        assert_eq!(inventory(&records).unwrap()[0]["name_raw_base64"], "/w==");
        records[1].1.pop();
        assert!(inventory(&records).is_err());
    }
}
