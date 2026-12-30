//! Thumb control transfers with a finite proof in the linked image.
//!
//! All reads are from one fixed, immutable ELF mapping. A jump through
//! mutable object storage is deliberately outside these rules.

use super::{ArmLocation, ArmMode, BTreeMap, CodeSource, FunctionGraph, Image, InstructionRecord};
use crate::jump_table::{Dispatch, JumpTableEntry, JumpTableEvidence};

fn fixed(source: &impl CodeSource, r: &InstructionRecord) -> bool {
    let mut bytes = [0; 4];
    let Some(dst) = bytes.get_mut(..r.size as usize) else {
        return false;
    };
    r.thumb_it.is_none() && source.fixed_thumb_bytes(r.address, dst) && dst == r.bytes.as_slice()
}

/// Thumb state follows from BX/BLX bit zero or from TBB's semantics.
/// Contradictory mappings or a truncated destination are not evidence.
fn executable(source: &impl CodeSource, pc: u64) -> bool {
    pc < u64::from(u32::MAX)
        && pc & 1 == 0
        && source.is_executable_address(pc)
        && source.is_executable_address(pc + 1)
        && source.fixed_thumb_bytes(pc, &mut [0; 2])
        && source
            .arm32_location(pc)
            .is_none_or(|v| v == ArmLocation::Code(ArmMode::Thumb))
}

fn follows(a: &InstructionRecord, b: &InstructionRecord) -> bool {
    a.flow == "next"
        && a.successors[..] == [b.address]
        && a.address.checked_add(u64::from(a.size)) == Some(b.address)
}

// T16 LDR literal and BLX register in one basic block. No dynamic
// dereference is accepted, even if it once contained a known address.
pub(super) fn literal_call(source: &impl CodeSource, rows: &[InstructionRecord]) -> Option<u64> {
    let [.., load, call] = rows else { return None };
    if call.flow != "indirect_call" || !follows(load, call) {
        return None;
    }
    let &[imm, op @ 0x48..=0x4f] = load.bytes.as_slice() else {
        return None;
    };
    if call.bytes.as_slice() != [0x80 | ((op & 7) << 3), 0x47]
        || source.thumb_function(call.address)
        || !fixed(source, load)
        || !fixed(source, call)
    {
        return None;
    }
    let slot = (load.address.checked_add(4)? & !3).checked_add(4 * u64::from(imm))?;
    if slot < call.address.checked_add(2)? || slot > u64::from(u32::MAX) - 3 {
        return None;
    }
    let mut pointer = [0; 4];
    if !source.fixed_thumb_bytes(slot, &mut pointer) {
        return None;
    }
    let pointer = u32::from_le_bytes(pointer);
    let target = u64::from(pointer & !1);
    (pointer & 1 != 0 && source.thumb_function(target) && executable(source, target))
        .then_some(target)
}

/// MOVW and MOVT encode imm4:i:imm3:imm8. Both must write R12 (IP).
fn ip_half(bytes: &[u8], opcode: u16) -> Option<u32> {
    let &[a, b, c, d] = bytes else { return None };
    let first = u16::from_le_bytes([a, b]);
    if first & 0xfbf0 != opcode || d & 0x8f != 12 {
        return None;
    }
    Some(u32::from(
        (first & 15) << 12 | (first & 0x400) << 1 | u16::from(d & 0x70) << 4 | u16::from(c),
    ))
}

fn veneer(source: &impl CodeSource, rows: &[InstructionRecord]) -> Option<(u64, u64)> {
    let [.., lo, hi, bx] = rows else { return None };
    if bx.flow != "indirect_branch"
        || bx.bytes.as_slice() != [0x60, 0x47]
        || !follows(lo, hi)
        || !follows(hi, bx)
        || source.thumb_function(hi.address)
        || source.thumb_function(bx.address)
        || ![lo, hi, bx].iter().all(|r| fixed(source, r))
    {
        return None;
    }
    let target =
        ip_half(lo.bytes.as_slice(), 0xf240)? | (ip_half(hi.bytes.as_slice(), 0xf2c0)? << 16);
    let pc = u64::from(target & !1);
    (target & 1 != 0
        && !(lo.address..bx.address.checked_add(2)?).contains(&pc)
        && executable(source, pc))
    .then_some((lo.address, pc))
}

pub(super) fn resolved(source: &impl CodeSource, graph: &FunctionGraph) -> BTreeMap<u64, u64> {
    let mut edges = BTreeMap::new();
    // Basic block splits exclude alternate branch entries. Calls too
    // must not target the middle of a setup sequence.
    for b in &graph.blocks {
        for (i, row) in b.instructions.iter().enumerate() {
            let rows = &b.instructions[..=i];
            let (start, destination) = match row.flow.as_str() {
                "indirect_call" => {
                    let Some(target) = literal_call(source, rows) else {
                        continue;
                    };
                    (b.instructions[i - 1].address, target)
                }
                "indirect_branch" => {
                    let Some(pair) = veneer(source, rows) else {
                        continue;
                    };
                    pair
                }
                _ => continue,
            };
            let first = graph.call_targets.partition_point(|&pc| pc <= start);
            if graph
                .call_targets
                .get(first)
                .is_none_or(|&pc| pc > row.address)
            {
                edges.insert(row.address, destination);
            }
        }
    }
    edges
}

// Only the unsigned HI conditional branch establishes <= imm8 on
// fallthrough. Check both narrow and wide encodings, including the
// condition field. The graph already supplies the decoded destination.
fn bhi(bytes: &[u8]) -> bool {
    match *bytes {
        [_, 0xd8] => true,
        [a, b, _, d] => u16::from_le_bytes([a, b]) & 0xfbc0 == 0xf200 && d & 0xd0 == 0x80,
        _ => false,
    }
}

/// CMP Rm,#upper; BHI default; TBB [PC,Rm]. The common dispatch pass
/// reruns traversal, checks every incoming edge to the protected range
/// and requires the final graph to reproduce these rows.
fn guarded(image: &Image, graph: &FunctionGraph, rows: &[InstructionRecord]) -> Option<Dispatch> {
    let [.., cmp, guard] = rows else { return None };
    let &[upper, op @ 0x28..=0x2f] = cmp.bytes.as_slice() else {
        return None;
    };
    if guard.flow != "conditional_branch"
        || !bhi(guard.bytes.as_slice())
        || !follows(cmp, guard)
        || !fixed(image, cmp)
        || !fixed(image, guard)
    {
        return None;
    }
    let &[default, site] = guard.successors.as_slice() else {
        return None;
    };
    if site != guard.address.checked_add(u64::from(guard.size))? {
        return None;
    }
    let block = &graph.blocks[graph.blocks.binary_search_by_key(&site, |b| b.start).ok()?];
    let [jump] = block.instructions.as_slice() else {
        return None;
    };
    let rm = op & 7;
    if jump.flow != "indirect_branch"
        || jump.bytes.as_slice() != [0xdf, 0xe8, rm, 0xf0]
        || !fixed(image, jump)
        || image.thumb_function(guard.address)
        || image.thumb_function(site)
    {
        return None;
    }
    // PC here is address+4, including at address 2 mod 4. Unlike a
    // literal LDR, TBB does not round its PC down to a word boundary.
    let table = site.checked_add(4)?;
    let count = usize::from(upper) + 1;
    let end = table.checked_add(count as u64)?;
    // An unsigned comparison only bounds the fallthrough path. In
    // particular BHI -2 can send *both* edges to the TBB in T16.
    // No additional root may start between the comparison and jump.
    let protected = cmp.address.checked_add(1)?..table;
    if end > u64::from(u32::MAX)
        || (protected.start..end).contains(&graph.entry)
        || (protected.start..end).contains(&default)
        || !executable(image, default)
    {
        return None;
    }
    let mut bytes = vec![0; count];
    if !image.fixed_thumb_bytes(table, &mut bytes) {
        return None;
    }
    let mapped = image.read_mapped_bytes(table, count).ok()?;
    if mapped.bytes != bytes {
        return None;
    }
    let mut entries = Vec::with_capacity(count);
    for (i, &byte) in bytes.iter().enumerate() {
        let target = table.checked_add(u64::from(byte) * 2)?;
        if target < end || !executable(image, target) {
            return None;
        }
        entries.push(JumpTableEntry {
            index: i as u32,
            entry_address: table + i as u64,
            file_offset: mapped.file_offset.checked_add(i as u64)?,
            bytes: format!("{byte:02x}"),
            target_address: target,
        });
    }
    Some(Dispatch {
        jump_address: site,
        protected_start: protected.start,
        compare_address: cmp.address,
        evidence: JumpTableEvidence {
            encoding: "thumb_tbb_pc_u8".into(),
            selector: format!("arm_r{rm}"),
            guard_address: guard.address,
            alternate_guard_address: None,
            reentry_guards: Vec::new(),
            default_address: Some(default),
            table_address: table,
            table_file_offset: mapped.file_offset,
            target_base: None,
            index_remap: None,
            selector_proof: None,
            entries,
            assumptions: Vec::new(),
        },
    })
}

pub(super) fn tables(image: &Image, graph: &FunctionGraph) -> Vec<Dispatch> {
    graph
        .blocks
        .iter()
        .filter_map(|b| guarded(image, graph, &b.instructions))
        .take(super::MAX_FUNCTION_TABLES)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::{
        AnalysisStatus, NORETURN_PROOF_LIMITS, analyze_function, thumb_static_call,
    };
    use super::*;

    const BASE: u32 = 0x0800_0000;
    const PC: u64 = BASE as u64 + 16;

    fn fixture(body: &[u8]) -> Vec<u8> {
        let mut bytes = crate::discovery::thumb_call_fixture();
        bytes[0x110..0x110 + body.len()].copy_from_slice(body);
        bytes
    }

    fn run(bytes: Vec<u8>) -> (Image, FunctionGraph) {
        let image = Image::open_snapshot_bytes("control.elf".as_ref(), bytes.into()).unwrap();
        let graph = analyze_function(&image, PC, NORETURN_PROOF_LIMITS).unwrap();
        (image, graph)
    }

    #[test]
    fn thumb_tbb_uses_the_unrounded_pc_and_unsigned_bound() {
        for guard in [&[4, 0xd8][..], &[0, 0xf2, 5, 0x80][..]] {
            let mut body = vec![1, 0x2b]; // CMP r3,#1
            body.extend_from_slice(guard); // BHI default
            let site = PC + body.len() as u64;
            body.extend([0xdf, 0xe8, 3, 0xf0, 1, 2]); // TBB [PC,r3]; cases
            body.extend([0x70, 0x47].repeat(3)); // two cases and default
            let (_, graph) = run(fixture(&body));
            assert_eq!(
                graph.status,
                AnalysisStatus::Complete,
                "{:?}",
                graph.warnings
            );
            let row = graph
                .blocks
                .iter()
                .flat_map(|b| &b.instructions)
                .find(|r| r.address == site)
                .unwrap();
            assert_eq!(row.successors[..], [site + 6, site + 8]);
            let evidence = row.jump_table.as_ref().unwrap();
            assert_eq!(evidence.table_address, site + 4);
            assert_eq!(evidence.default_address, Some(site + 10));
            assert!(evidence.assumptions.is_empty());
            assert_eq!(evidence.entries.len(), 2);
            assert_eq!(evidence.entries[1].entry_address, site + 5);
            assert_eq!(evidence.entries[1].file_offset, 0x110 + site - PC + 5);
        }
    }

    #[test]
    fn thumb_tbb_rejects_invalid_guards_reentry_and_data_targets() {
        let body = [
            1, 0x2b, 4, 0xd8, 0xdf, 0xe8, 3, 0xf0, 1, 2, 0x70, 0x47, 0x70, 0x47, 0x70, 0x47,
        ];
        for (at, change) in [
            (0x110, [1, 0x2a]),    // a different selector
            (0x112, [4, 0xdc]),    // signed BGT
            (0x112, [0xff, 0xd8]), // both BHI edges enter TBB
            (0x118, [0, 2]),       // table bytes as code
            (0x118, [1, 255]),     // unbacked second target
            (0x11a, [0xfb, 0xe7]), // case bypasses the guard on reentry
            (52 + 24, [7, 0]),     // writable PT_LOAD
        ] {
            let mut bytes = fixture(&body);
            bytes[at..at + 2].copy_from_slice(&change);
            let (_, graph) = run(bytes);
            assert_eq!(graph.status, AnalysisStatus::Partial, "{at:#x} {change:?}");
            assert!(
                graph
                    .blocks
                    .iter()
                    .flat_map(|b| &b.instructions)
                    .all(|r| r.jump_table.is_none())
            );
        }
    }

    #[test]
    fn thumb_ip_movw_movt_immediates_roundtrip() {
        for opcode in [0xf240u16, 0xf2c0] {
            for imm in 0..=u16::MAX {
                let [a, b] = (opcode | imm >> 12 | ((imm >> 1) & 0x400)).to_le_bytes();
                let code = [a, b, imm as u8, 12 | ((imm >> 4) as u8 & 0x70)];
                assert_eq!(ip_half(&code, opcode), Some(u32::from(imm)));
                assert_eq!(ip_half(&code, opcode ^ 0x80), None);
            }
        }
    }

    #[test]
    fn thumb_bx_ip_follows_only_a_dominating_immutable_odd_pointer() {
        let body = [0x40, 0xf2, 0x31, 0x0c, 0xc0, 0xf6, 0, 0x0c, 0x60, 0x47];
        let mut bytes = fixture(&body);
        bytes[0x130..0x132].copy_from_slice(&[0x70, 0x47]);
        let (_, graph) = run(bytes.clone());
        assert_eq!(
            graph.status,
            AnalysisStatus::Complete,
            "{:?}",
            graph.warnings
        );
        assert!(graph.blocks.iter().any(|b| b.start == PC + 32));
        assert_eq!(graph.blocks[0].successors[..], [PC + 32]);
        for (at, value) in [
            (0x112, 0x30), // bit 0 clear
            (0x117, 11),   // MOVT writes a different register
            (0x112, 0xf1), // outside mapping
            (52 + 24, 7),  // writable
        ] {
            let mut other = bytes.clone();
            other[at] = value;
            let (_, graph) = run(other);
            assert_eq!(graph.status, AnalysisStatus::Partial);
            assert!(graph.blocks[0].successors.is_empty());
        }
        // Newly followed block branches directly to BX IP.
        bytes[0x130..0x132].copy_from_slice(&[0xf2, 0xe7]);
        assert_eq!(run(bytes).1.status, AnalysisStatus::Partial);
    }

    #[test]
    fn thumb_blx_requires_a_declared_target_and_a_fixed_literal() {
        const TARGET: u32 = BASE + 76;
        for flags in 0..32 {
            let mut bytes = fixture(&[1, 0x4a, 0x90, 0x47, 0x70, 0x47]); // LDR r2; BLX r2; BX lr
            bytes[0x118..0x11c]
                .copy_from_slice(&(TARGET | u32::from(flags & 1 == 0)).to_le_bytes());
            if flags & 2 != 0 {
                bytes[52 + 24] = 7;
            }
            if flags & 4 != 0 {
                bytes[0x110..0x112].copy_from_slice(&[0x42, 0x68]); // LDR r2,[r0,#4]
            }
            let info = if flags & 8 == 0 { 0x12 } else { 0x22 }; // weak
            let mapping = if flags & 16 == 0 { 1 } else { 4 }; // mapping as data
            let names = b"\0$t\0$d\0f\0";
            bytes[48] = 8;
            let symtab = bytes.len() as u32 + 80;
            let symbols = [
                [0; 4],
                [4, BASE, 0, 1 << 16],
                [1, BASE + 16, 0, 1 << 16],
                [4, BASE + 24, 0, 1 << 16],
                [mapping, TARGET, 0, 1 << 16],
                [7, TARGET | 1, 2, (1 << 16) | info],
            ];
            let size = symbols.len() as u32 * 16;
            let headers = [
                [0, 2, 0, 0, symtab, size, 7, 5, 4, 16],
                [0, 3, 0, 0, symtab + size, names.len() as u32, 0, 0, 1, 0],
            ];
            for word in headers
                .into_iter()
                .flatten()
                .chain(symbols.into_iter().flatten())
            {
                bytes.extend(word.to_le_bytes());
            }
            bytes.extend(names);
            let (image, graph) = run(bytes);
            let expected = (flags == 0).then_some(u64::from(TARGET));
            assert_eq!(
                graph.call_targets.as_slice(),
                expected.as_slice(),
                "flags {flags:#x}, {:?}",
                graph.warnings
            );
            assert_eq!(thumb_static_call(&image, &graph, PC + 2), expected);
            assert_eq!(graph.status == AnalysisStatus::Complete, flags == 0);
        }
    }
}
