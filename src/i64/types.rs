//! Inventory local TIL types without treating encoded type bytes as C text.

mod aggregate;
mod expr;
mod ordinal;
use std::io::Read;

use anyhow::{Context, Result, bail, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use flate2::bufread::ZlibDecoder;
use serde_json::{Value, json};

const MAX_BUCKET: usize = 64 * 1024 * 1024;
const MAX_TYPES: usize = 100_000;

struct Reader<'a>(&'a [u8]);
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        ensure!(n <= self.0.len(), "truncated TIL");
        let (head, tail) = self.0.split_at(n);
        self.0 = tail;
        Ok(head)
    }
    fn byte(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }
    fn cstr(&mut self) -> Result<&'a [u8]> {
        let n = self
            .0
            .iter()
            .position(|&b| b == 0)
            .context("unterminated TIL string")?;
        let result = self.take(n)?;
        self.take(1)?;
        Ok(result)
    }
    fn len_string(&mut self) -> Result<()> {
        let n = self.byte()? as usize;
        self.take(n)?;
        Ok(())
    }
}

fn bucket(input: &mut Reader<'_>, zipped: bool) -> Result<(usize, Vec<u8>)> {
    let count = input.u32()? as usize;
    let len = input.u32()? as usize;
    let compressed_len = if zipped && (count != 0 || len != 0) {
        Some(input.u32()? as usize)
    } else {
        None
    };
    let stored = input.take(compressed_len.unwrap_or(len))?;
    if count > MAX_TYPES {
        return Err(super::Limit("til_record_count_limit").into());
    }
    if len > MAX_BUCKET || compressed_len.is_some_and(|size| size > MAX_BUCKET) {
        return Err(super::Limit("til_bucket_bytes_limit").into());
    }
    if let Some(compressed_len) = compressed_len {
        let compressed = stored;
        let mut decoder = ZlibDecoder::new(compressed);
        let mut bytes = Vec::new();
        (&mut decoder)
            .take(len as u64 + 1)
            .read_to_end(&mut bytes)?;
        ensure!(
            bytes.len() == len && decoder.total_in() == compressed_len as u64,
            "invalid compressed TIL bucket length"
        );
        Ok((count, bytes))
    } else {
        Ok((count, stored.to_vec()))
    }
}

// shortcut: IDA-specific layouts and unrepresentable attributes remain
// encoded until their semantics can be preserved.
fn declaration(
    name: &str,
    ty: &[u8],
    fields: &[u8],
    storage: u8,
    ordinals: &ordinal::Index,
) -> Option<String> {
    if !expr::identifier(name) || !matches!(storage, 0 | 1) {
        return None;
    }
    if let Some(decl) = aggregate::declaration(name, ty, fields, storage, ordinals) {
        return Some(decl);
    }
    if !fields.is_empty() {
        return None;
    }
    let (rendered, consumed) = expr::prefix(ty, name, ordinals)?;
    (consumed == ty.len()).then(|| format!("typedef {rendered};"))
}

/// Parse a decompressed IDB TIL section. Unsupported type encodings remain
/// identifiable raw bytes, never declarations. Entries are local TIL types,
/// not original executable metadata.
pub(super) fn inventory(til: &[u8]) -> Result<Vec<Value>> {
    let mut input = Reader(til);
    ensure!(input.take(6)? == b"IDATIL", "invalid TIL signature");
    let format = input.u32()?;
    ensure!(
        (0x10..=0x12).contains(&format),
        "unsupported TIL format {format:#x}"
    );
    let flags = input.u32()?;
    ensure!(flags & !0x1ff == 0, "unsupported TIL flags {flags:#x}");
    input.len_string()?;
    input.len_string()?;
    input.take(6)?;
    if flags & 4 != 0 {
        input.take(3)?;
    }
    if flags & 0x100 != 0 {
        input.take(1)?;
    }
    let zipped = flags & 1 != 0;
    let _ = bucket(&mut input, zipped).context("reading TIL symbols")?;
    let mut aliases = Vec::new();
    if flags & 0x10 != 0 {
        let next = input.u32()?;
        if flags & 0x20 != 0 && next != 0 {
            loop {
                let src = input.u32()?;
                if src == u32::MAX {
                    break;
                }
                if aliases.len() == MAX_TYPES {
                    return Err(super::Limit("til_alias_count_limit").into());
                }
                let dst = input.u32()?;
                ensure!(src < next && dst < next, "invalid TIL ordinal alias");
                aliases.push((src, dst));
            }
        }
    }
    let (count, bytes) = bucket(&mut input, zipped).context("reading TIL types")?;
    let mut data = Reader(&bytes);
    struct Record<'a> {
        ordinal: u64,
        name: &'a [u8],
        ty: &'a [u8],
        fields: &'a [u8],
        field_comments: &'a [u8],
        storage: u8,
    }
    let mut records = Vec::with_capacity(count);
    for _ in 0..count {
        let entry_flags = data.u32()?;
        ensure!(
            entry_flags == u32::MAX || entry_flags == 0x7fff_ffff,
            "unsupported TIL type record flags {entry_flags:#x}"
        );
        let name = data.cstr()?;
        let ordinal = if format >= 0x12 && entry_flags == u32::MAX {
            data.u64()?
        } else {
            u64::from(data.u32()?)
        };
        let ty = data.cstr()?;
        let _comment = data.cstr()?;
        let fields = data.cstr()?;
        let field_comments = data.cstr()?;
        let storage = data.byte()?;
        records.push(Record {
            ordinal,
            name,
            ty,
            fields,
            field_comments,
            storage,
        });
    }
    if !data.0.is_empty() {
        bail!("trailing data in TIL type bucket");
    }
    let keys: Vec<_> = records
        .iter()
        .map(|record| (record.ordinal, record.name, record.ty, record.storage))
        .collect();
    let ordinals = ordinal::Index::new(&keys, &aliases);
    Ok(records.into_iter().map(|record| {
        let Record { ordinal, name, ty, fields, field_comments, storage } = record;
        let name_text = std::str::from_utf8(name).ok();
        let decl = name_text.and_then(|name| declaration(name, ty, fields, storage, &ordinals));
        json!({
            "unsupported_reason": if decl.is_none() { Some("type encoding, storage class, name, or ordinal reference is not supported for declaration rendering") } else { None },
            "source": "ida_til", "ordinal": ordinal,
            "name": name_text, "name_base64": STANDARD.encode(name),
            "declaration": decl,
            "declaration_basis": if decl.is_some() { Some("normalized_from_ida_type") } else { None },
            "encoding": "ida_type_blob", "type_base64": STANDARD.encode(ty),
            "fields_base64": STANDARD.encode(fields), "field_comments_base64": STANDARD.encode(field_comments),
            "storage_class": storage,
            "decode_status": if decl.is_some() { "decoded" } else { "unsupported_encoding" },
        })
    }).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(records: &[u8], count: u32) -> Vec<u8> {
        let mut til = b"IDATIL".to_vec();
        til.extend(0x12u32.to_le_bytes());
        til.extend(0x10u32.to_le_bytes());
        til.extend([0, 0, 0, 0, 4, 1, 0, 0]);
        til.extend([0; 8]);
        til.extend(3u32.to_le_bytes());
        til.extend(count.to_le_bytes());
        til.extend((records.len() as u32).to_le_bytes());
        til.extend(records);
        til
    }
    fn record(name: &[u8], ty: &[u8]) -> Vec<u8> {
        let mut out = u32::MAX.to_le_bytes().to_vec();
        out.extend(name);
        out.push(0);
        out.extend(1u64.to_le_bytes());
        out.extend(ty);
        out.extend([0, 0, 0, 0, 1]);
        out
    }

    fn record_at(name: &[u8], ty: &[u8], ordinal: u64) -> Vec<u8> {
        let mut bytes = record(name, ty);
        let start = 4 + name.len() + 1;
        bytes[start..start + 8].copy_from_slice(&ordinal.to_le_bytes());
        bytes
    }

    fn fixture_with_aliases(records: &[u8], aliases: &[(u32, u32)]) -> Vec<u8> {
        let mut til = fixture(records, 2);
        til[10..14].copy_from_slice(&0x30u32.to_le_bytes());
        til[30..34].copy_from_slice(&100u32.to_le_bytes());
        let mut encoded = Vec::new();
        for &(src, dst) in aliases {
            encoded.extend(src.to_le_bytes());
            encoded.extend(dst.to_le_bytes());
        }
        encoded.extend(u32::MAX.to_le_bytes());
        til.splice(34..34, encoded);
        til
    }

    #[test]
    fn resolves_forward_ordinals_and_aliases_without_fabricating_missing_types() {
        let mut records = record_at(b"Use", &[0x0a, 0x3d, 3, b'#', 2], 1);
        records.extend(record_at(b"Later", &[0x17], 4));
        let direct = fixture_with_aliases(&records, &[(2, 4)]);
        let rows = inventory(&direct).unwrap();
        assert_eq!(rows[0]["declaration"], "typedef Later *Use;");
        let cycle = fixture_with_aliases(&records, &[(2, 3), (3, 2)]);
        let rows = inventory(&cycle).unwrap();
        assert_eq!(rows[0]["declaration"], Value::Null);
        assert_eq!(rows[0]["type_base64"], "Cj0DIwI=");
    }
    #[test]
    fn primitive_and_encoded_are_distinct() {
        let mut records = record(b"number", &[0x17]);
        records.extend(record(b"ptr", &[0x0a, 0x17]));
        records.extend(record(b"unknown", &[0x3a, 0x17]));
        let rows = inventory(&fixture(&records, 3)).unwrap();
        assert_eq!(rows[0]["declaration"], "typedef int number;");
        assert_eq!(rows[1]["declaration"], "typedef int *ptr;");
        assert_eq!(rows[2]["declaration"], Value::Null);
        assert_eq!(rows[2]["decode_status"], "unsupported_encoding");
        assert_eq!(rows[2]["type_base64"], "Ohc=");
    }

    #[test]
    fn inventory_renders_fixed_width_integer_and_preserves_ambiguous_type() {
        let mut records = record_at(b"word", &[0x25], 1);
        records.extend(record_at(b"ambiguous", &[0x05], 2));
        records.extend(record_at(b"wide", &[0x16], 3));
        records.extend(record_at(b"uwide", &[0x26], 4));
        let rows = inventory(&fixture(&records, 4)).unwrap();
        assert_eq!(rows[0]["declaration"], "typedef uint64_t word;");
        assert_eq!(rows[0]["decode_status"], "decoded");
        assert_eq!(rows[1]["declaration"], Value::Null);
        assert_eq!(rows[1]["type_base64"], "BQ==");
        assert_eq!(rows[2]["declaration"], "typedef __int128 wide;");
        assert_eq!(rows[3]["declaration"], "typedef unsigned __int128 uwide;");
    }
    #[test]
    fn inventory_renders_struct_and_preserves_unsupported_field_names() {
        let mut pair = record(b"Pair", &[0x0d, 17, 0x17, 0x17]);
        pair.truncate(pair.len() - 3);
        pair.extend(b"\x02a\x02b\0\0");
        pair.push(0);
        let mut unsupported = record(b"Broken", &[0x0d, 9, 0x17]);
        unsupported.truncate(unsupported.len() - 3);
        unsupported.extend(b"\x02a\x02b\0\0");
        unsupported.push(0);
        pair.extend(unsupported);
        let rows = inventory(&fixture(&pair, 2)).unwrap();
        assert_eq!(
            rows[0]["declaration"],
            "struct Pair {\n    int a;\n    int b;\n};"
        );
        assert_eq!(rows[1]["declaration"], Value::Null);
        assert_eq!(rows[1]["fields_base64"], "AmECYg==");
    }
    #[test]
    fn keyword_and_unsupported_format_are_not_declarations() {
        let rows = inventory(&fixture(&record(b"int", &[0x17]), 1)).unwrap();
        assert_eq!(rows[0]["declaration"], Value::Null);
        assert!(rows[0]["unsupported_reason"].is_string());
        let mut til = fixture(&[], 0);
        til[6..10].copy_from_slice(&0x13u32.to_le_bytes());
        assert!(inventory(&til).is_err());
    }
    #[test]
    fn rejects_truncated_and_excessive_buckets() {
        let mut til = fixture(&record(b"n", &[0x17]), 1);
        til.pop();
        assert!(inventory(&til).is_err());
        assert!(inventory(&fixture(&[], 100_001)).is_err());
    }
}
