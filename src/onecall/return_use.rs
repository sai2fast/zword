use super::{FunctionIndex, QuickRefs, RefKind, Session, hex, refs_complete};
use crate::decompile::return_uses::MAX_CALL_SITES;
use iced_x86::{Code, Decoder, DecoderOptions, OpKind, Register};
use serde_json::{Value, json};

fn extension(
    bytes: &[u8],
    site: u64,
    size: u8,
    entry: u64,
) -> Option<(&'static str, &'static str)> {
    let mut decoder = Decoder::with_ip(64, bytes, site, DecoderOptions::NONE);
    let call = decoder.decode();
    if call.code() != Code::Call_rel32_64
        || call.len() != usize::from(size)
        || call.near_branch_target() != entry
    {
        return None;
    }
    let next = decoder.decode();
    let signed = ("int32_t", "sign_extend_eax");
    if next.code() == Code::Cdqe {
        return Some(signed);
    }
    if next.op0_kind() != OpKind::Register
        || next.op1_kind() != OpKind::Register
        || next.op1_register() != Register::EAX
    {
        return None;
    }
    match (next.code(), next.op0_register()) {
        (Code::Movsxd_r64_rm32, Register::RAX) => Some(signed),
        (Code::Mov_rm32_r32 | Code::Mov_r32_rm32, Register::EAX) => {
            Some(("uint32_t", "zero_extend_eax"))
        }
        _ => None,
    }
}

pub(super) fn indexed(
    session: &Session<'_>,
    index: &FunctionIndex,
    refs: &QuickRefs,
    entry: u64,
) -> Option<Value> {
    if index.header.architecture != "x86_64"
        || !matches!(index.header.format.as_str(), "elf" | "pe")
    {
        return None;
    }
    let rows = refs.range(entry, entry.checked_add(1)?);
    let count = rows.len();
    if !(1..=MAX_CALL_SITES).contains(&count) {
        return None;
    }
    let mut first = None;
    let mut buffer = [0; 30];
    for ordinal in rows {
        let row = refs.row(ordinal);
        if row.kind != RefKind::Call || session.out_of_budget() {
            return None;
        }
        let owner = row.function? as usize;
        if owner >= index.len() {
            return None;
        }
        let caller = index.function(owner);
        if row.source < caller.address {
            return None;
        }
        let available = caller.end.checked_sub(row.source)?.min(buffer.len() as u64) as usize;
        let (_, image) = session.kept_image().ok()?.as_ref().ok()?;
        let bytes = image
            .read_code_into(row.source, &mut buffer[..available])
            .ok()?;
        let ty = extension(bytes, row.source, row.size, entry)?;
        let (expected, _, _) = first.get_or_insert((ty, row.source, row.size));
        if ty != *expected {
            return None;
        }
    }
    let ((ty, basis), site, size) = first?;
    Some(json!({
        "inferred_type": ty,
        "basis": basis,
        "indexed_direct_calls": count,
        "reference_index_complete": refs_complete(refs),
        "first_call": hex(site),
        "first_use": hex(site.checked_add(u64::from(size))?),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_an_immediate_extension_of_the_call_result_counts() {
        let infer = |after: &[u8]| {
            let mut bytes = vec![0xe8, 0x0b, 0, 0, 0];
            bytes.extend_from_slice(after);
            extension(&bytes, 0x1000, 5, 0x1010).map(|usage| usage.0)
        };
        assert_eq!(infer(&[0x48, 0x98]), Some("int32_t"));
        assert_eq!(infer(&[0x48, 0x63, 0xc0]), Some("int32_t"));
        assert_eq!(infer(&[0x89, 0xc0]), Some("uint32_t"));
        assert_eq!(infer(&[0x8b, 0xc0]), Some("uint32_t"));
        for after in [
            &[0x48, 0x89, 0xc0][..],
            &[0x48, 0x63, 0xc1],
            &[0x48, 0x63, 0x00],
            &[0x31, 0xc0, 0x48, 0x98],
            &[0xc3],
            &[0x48],
            &[],
        ] {
            assert_eq!(infer(after), None, "{after:x?}");
        }
    }
}
