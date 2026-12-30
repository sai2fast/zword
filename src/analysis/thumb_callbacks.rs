//! Evidence for a Thumb call through a mutable callback slot.
//!
//! Each witness is local to a byte-checked path, assuming normal execution.
//! Neither one registration nor clearing the slot establishes an exhaustive
//! target set. These observations must not add edges or change lift status.
use super::{ArmLocation, ArmMode, CodeSource, FunctionGraph, Image, InstructionRecord};
use crate::arm32;
use iced_x86::FlowControl;
use serde_json::{Value, json};

fn code(source: &impl CodeSource, pc: u64, dst: &mut [u8]) -> bool {
    pc & 1 == 0
        && pc
            .checked_add(dst.len() as u64)
            .is_some_and(|end| end <= 1u64 << 32)
        && source.fixed_thumb_bytes(pc, dst)
        && source
            .arm32_location(pc)
            .is_none_or(|x| x == ArmLocation::Code(ArmMode::Thumb))
}

fn verified(source: &impl CodeSource, row: &InstructionRecord) -> bool {
    let mut b = [0u8; 4];
    let Some(buf) = b.get_mut(..row.size as usize) else {
        return false;
    };
    row.thumb_it.is_none()
        && matches!(row.size, 2 | 4)
        && code(source, row.address, buf)
        && row.bytes.as_slice() == buf
}

fn predecessor(source: &impl CodeSource, row: &InstructionRecord, next: u64) -> bool {
    row.flow == "next"
        && row.address.checked_add(u64::from(row.size)) == Some(next)
        && row.successors[..] == [next]
        && verified(source, row)
}

fn half(b: &[u8]) -> Option<u16> {
    Some(u16::from_le_bytes(b.try_into().ok()?))
}

// T16 LDR/STR word with immediate offset.
fn mem(op: u16, load: bool) -> Option<(u16, u16, u16)> {
    (op & 0xf800 == (if load { 0x6800 } else { 0x6000 })).then_some((
        op & 7,
        (op >> 3) & 7,
        ((op >> 6) & 31) * 4,
    ))
}

// T16 MOV between low registers, leaving the flags alone.
fn mov(op: u16) -> Option<(u16, u16)> {
    (op & 0xffc0 == 0x4600).then_some((op & 7, (op >> 3) & 7))
}

fn dynamic(source: &impl CodeSource, rows: &[InstructionRecord]) -> Option<Value> {
    let (call, path) = rows.split_last()?;
    if call.flow != "indirect_call" || !verified(source, call) {
        return None;
    }
    let op = half(call.bytes.as_slice())?;
    if op & 0xffc7 != 0x4780 {
        return None;
    }
    let rm = (op >> 3) & 7;
    let mut pc = call.address;
    let mut writes: Vec<(u64, u16, u16, u16)> = Vec::new();
    let mut changed = 0u16;
    for r in path.iter().rev().take(12) {
        if !predecessor(source, r, pc) {
            return None;
        }
        pc = r.address;
        let word = half(r.bytes.as_slice())?;
        if let Some((rt, rn, offset)) = mem(word, true) {
            // Only describe subsequent accesses with the same base
            // if this base never changes between load and call.
            if rt != rm || rn == rt || changed & (1 << rn) != 0 {
                return None;
            }
            let stores: Vec<_> = writes
                .into_iter()
                .rev()
                .filter(|(_, _, base, _)| *base == rn)
                .map(|(address, src, _, off)| {
                    json!({
                        "address": address, "offset": off, "source_register": src,
                        "same_slot": off == offset
                    })
                })
                .collect();
            return Some(json!({
                "site":call.address,"kind":"memory_word","target_register":rm,
                "load":pc,"base_register":rn,"offset":offset,
                "same_base_stores_after_load":stores,
                "target":null,
                "obligation":"The target is the word at load time. Later stores leave that register intact. A closed set of admissible writers and object lifetimes is still required."
            }));
        }
        if let Some((src, base, off)) = mem(word, false) {
            writes.push((pc, src, base, off));
        } else if let Some((dst, _)) = mov(word) {
            if dst == rm {
                return None;
            }
            changed |= 1 << dst;
        } else if word != 0xbf00 {
            return None;
        }
    }
    None
}

fn materialized(b: &[u8], top: bool) -> Option<(u16, u32)> {
    let &[a, b, c, d] = b else { return None };
    let hi = u16::from_le_bytes([a, b]);
    if hi & 0xfbf0 != (if top { 0xf2c0 } else { 0xf240 }) || d & 0x80 != 0 {
        return None;
    }
    let imm = (hi & 15) << 12 | (hi & 0x400) << 1 | u16::from(d & 0x70) << 4 | u16::from(c);
    Some((u16::from(d & 15), u32::from(imm)))
}

// A complete MOVW/MOVT pair before a direct call or tail branch.
// An argument load, a different destination or an unmodeled write
// in the slice invalidates the witness.
fn argument(source: &impl CodeSource, rows: &[InstructionRecord]) -> Option<(u64, u16, u32)> {
    let (transfer, path) = rows.split_last()?;
    let mut pc = transfer.address;
    let mut upper = None;
    let mut clobbered = 0u16;
    for r in path.iter().rev().take(8) {
        if !predecessor(source, r, pc) {
            return None;
        }
        pc = r.address;
        let bytes = r.bytes.as_slice();
        if let Some((reg, imm)) = materialized(bytes, true) {
            if upper.is_some() || reg > 3 || clobbered & (1 << reg) != 0 {
                return None;
            }
            upper = Some((reg, imm << 16));
        } else if let Some((reg, imm)) = materialized(bytes, false) {
            let (dst, top) = upper?;
            if dst != reg || clobbered & (1 << reg) != 0 {
                return None;
            }
            return Some((pc, reg, top | imm));
        } else if let &[0xbd, 0xe8, lo, hi] = bytes {
            let mask = u16::from_le_bytes([lo, hi]);
            if mask & 0xa000 != 0 || mask.count_ones() < 2 {
                return None;
            }
            clobbered |= mask;
        } else if let &[a, b, _, d] = bytes {
            // ADD.W Rd,Rn,#imm, unshifted byte immediate, no flags.
            let h = u16::from_le_bytes([a, b]);
            if h & 0xfff0 != 0xf100 || h & 15 >= 13 || d >= 13 {
                return None;
            }
            clobbered |= 1 << d;
        } else if let Some((dst, _)) = mov(half(bytes)?) {
            clobbered |= 1 << dst;
        } else {
            return None;
        }
    }
    None
}

fn at(source: &impl CodeSource, pc: u64) -> Option<u16> {
    let mut b = [0; 2];
    code(source, pc, &mut b).then(|| u16::from_le_bytes(b))
}

// Replay a guarded insertion path. Track incoming register identities
// across the prologue, copies and a proved interrupt-mask helper only.
// No ABI clobber set is assumed for any intervening call.
fn insertion(source: &impl CodeSource, entry: u64, argument: u16) -> Option<Value> {
    let mut regs: [Option<u16>; 8] = std::array::from_fn(|i| Some(i as u16));
    let mut pc = entry;
    let push = at(source, pc)?;
    if push & 0xfe00 != 0xb400 || push & 0x1ff == 0 {
        return None;
    }
    pc += 2;
    for _ in 0..6 {
        let Some((dst, src)) = mov(at(source, pc)?) else {
            break;
        };
        regs[dst as usize] = regs[src as usize];
        pc += 2;
    }
    let mut guard = None;
    let mut b = [0; 4];
    if !code(source, pc, &mut b) {
        return None;
    }
    if let Some((helper, ArmMode::Thumb)) = arm32::direct_call(ArmMode::Thumb, &b, pc) {
        // MRS r0,PRIMASK; CPSID i; BX LR. Only the register
        // preservation is used. Interrupt exclusion is not assumed.
        let mut body = [0; 8];
        if !code(source, helper, &mut body)
            || body != [0xef, 0xf3, 0x10, 0x80, 0x72, 0xb6, 0x70, 0x47]
        {
            return None;
        }
        regs[0] = None;
        guard = Some(helper);
        pc += 4;
    }
    let cbz = at(source, pc)?;
    let value = cbz & 7;
    if cbz & 0xfd00 != 0xb100 || regs[value as usize] != Some(argument) {
        return None;
    }
    let (tmp, node, slot) = mem(at(source, pc + 2)?, true)?;
    if tmp == value || tmp == node || node == value || slot == 0 {
        return None;
    }
    if at(source, pc + 4)? != (0x2800 | tmp << 8) || at(source, pc + 6)? != 0xbf01 {
        return None;
    }
    // ITTTT EQ. STR callback, LDR old head, STR next, STR new head.
    if mem(at(source, pc + 8)?, false)? != (value, node, slot) {
        return None;
    }
    let (old, list, head) = mem(at(source, pc + 10)?, true)?;
    if list == tmp || list == node || list == value || old == node || old == list {
        return None;
    }
    let (src, base, next) = mem(at(source, pc + 12)?, false)?;
    if src != old
        || base != node
        || next == slot
        || mem(at(source, pc + 14)?, false)? != (node, list, head)
    {
        return None;
    }
    let arg_node = regs[node as usize]?;
    let arg_list = regs[list as usize]?;
    if arg_list == arg_node || arg_list == argument || arg_node == argument {
        return None;
    }
    Some(json!({
        "helper":entry, "mask_helper":guard,
        "node_input_register":arg_node,"list_input_register":arg_list,
        "slot_offset":slot,"next_offset":next,"head_offset":head,
        "callback_store":pc+8,"link_store":pc+12,"head_store":pc+14,
        "condition":"Normal execution, nonzero pointer and zero word observed in the slot. Writes are in instruction order. No non-aliasing or writer exclusivity is assumed."
    }))
}

fn registration(source: &impl CodeSource, rows: &[InstructionRecord]) -> Option<Value> {
    let transfer = rows.last()?;
    let (entry, ArmMode::Thumb, flow) =
        arm32::direct(ArmMode::Thumb, transfer.bytes.as_slice(), transfer.address)?
    else {
        return None;
    };
    if !matches!(
        (flow, transfer.flow.as_str()),
        (FlowControl::Call, "call") | (FlowControl::UnconditionalBranch, "branch")
    ) || !verified(source, transfer)
    {
        return None;
    }
    let (start, arg, pointer) = argument(source, rows)?;
    let target = u64::from(pointer & !1);
    if pointer & 1 == 0 || !code(source, target, &mut [0; 2]) {
        return None;
    }
    Some(json!({"setup":start,"transfer":transfer.address,
        "input_register":arg,"pointer":pointer,"thumb_target":target,
        "insertion":insertion(source,entry,arg)?}))
}

pub(crate) fn callback_evidence(graph: &FunctionGraph, image: &Image) -> Option<Value> {
    if graph.architecture != "arm"
        || graph.arm_mode != Some(ArmMode::Thumb)
        || graph.format != "elf"
        || graph.instruction_count > 8192
        || !image.is_arm32_static_executable()
    {
        return None;
    }
    let mut calls = Vec::new();
    let mut registrations = Vec::new();
    let mut budget = 512;
    for block in &graph.blocks {
        for (i, row) in block.instructions.iter().enumerate() {
            let path = &block.instructions[..=i];
            let indirect = match row.flow.as_str() {
                "indirect_call" => true,
                "call" | "branch" => false,
                _ => continue,
            };
            if budget == 0 || calls.len() + registrations.len() >= 64 {
                return None;
            }
            budget -= 1;
            if indirect {
                if let Some(target) = super::thumb_control::literal_call(image, path)
                    && graph.call_targets.contains(&target)
                    && !graph.call_targets.contains(&row.address)
                {
                    calls.push(
                        json!({"site":row.address,"kind":"immutable_literal","target":target}),
                    );
                } else if let Some(link) = dynamic(image, path) {
                    calls.push(link)
                }
            } else if let Some(witness) = registration(image, path) {
                registrations.push(witness)
            }
        }
    }
    if calls.is_empty() && registrations.is_empty() {
        return None;
    }
    Some(
        json!({"scope":"Local normal Thumb paths in a fixed image. A conditional insertion does not close the set of possible calls through memory. No ABI or return type is inferred.",
        "calls":calls,"conditional_insertions":registrations}),
    )
}

#[cfg(test)]
mod tests {
    use super::super::{AnalysisStatus, NORETURN_PROOF_LIMITS, analyze_function};
    use super::*;
    const BASE: u64 = 0x08000000;
    const START: u64 = BASE + 16;

    fn image(code: &[u8]) -> Image {
        let mut data = crate::discovery::thumb_call_fixture();
        data[0x110..0x110 + code.len()].copy_from_slice(code);
        Image::open_snapshot_bytes("cb.elf".as_ref(), data.into()).unwrap()
    }

    fn slot(second: u16, third: u16, call: u16) -> (Image, FunctionGraph) {
        let body = [0x689au16, second, third, call, 0x4770];
        let img = image(
            &body
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .collect::<Vec<_>>(),
        );
        let graph = analyze_function(&img, START, NORETURN_PROOF_LIMITS).unwrap();
        (img, graph)
    }

    #[test]
    fn thumb_callback_postload_store_does_not_fix_the_target() {
        // LDR r2,[r3,#8]; MOV r1,r4; STR r0,[r3,#8]; BLX r2
        let (img, graph) = slot(0x4621, 0x6098, 0x4790);
        let observed = callback_evidence(&graph, &img).unwrap();
        let witness = &observed["calls"][0];
        assert_eq!(witness["site"], START + 6);
        assert_eq!(witness["offset"], 8);
        assert_eq!(witness["base_register"], 3);
        assert_eq!(witness["target_register"], 2);
        assert_eq!(witness["same_base_stores_after_load"][0]["same_slot"], true);
        assert!(witness["target"].is_null());
        assert_eq!(graph.status, AnalysisStatus::Partial);
        assert!(graph.call_targets.is_empty());
        let (img, graph) = slot(0x4621, 0x6058, 0x4790);
        let observed = callback_evidence(&graph, &img).unwrap();
        assert_eq!(
            observed["calls"][0]["same_base_stores_after_load"][0]["same_slot"],
            false
        );
    }

    #[test]
    fn thumb_callback_rejects_clobbers_and_edited_records() {
        for (mid, call) in [
            (0x4622, 0x4790), // MOV r2,r4 overwrites target
            (0x4623, 0x4790), // MOV r3,r4 changes store base
            (0x4621, 0x47a0), // BLX r4
            (0x3201, 0x4790), // ADDS r2,#1
        ] {
            let (img, graph) = slot(mid, 0x6098, call);
            assert!(callback_evidence(&graph, &img).is_none());
        }
        let (img, mut graph) = slot(0x4621, 0x6098, 0x4790);
        graph.blocks[0].instructions[0].bytes =
            crate::analysis::RecordBytes::from_hex("5a68").unwrap();
        assert!(callback_evidence(&graph, &img).is_none());
    }

    fn registrar() -> Vec<u8> {
        // An independent code pointer in r3, an unrelated ADD and a
        // POP restoring r4 and LR, followed by a tail jump.
        let words: [u16; 31] = [
            0xf240, 0x034d, 0xf104, 0x010c, 0xf6c0, 0x0300, 0xe8bd, 0x4010, 0xf000, 0xb800, 0xb570,
            0x461e, 0x460c, 0x4605, 0xf000, 0xf808, 0xb16e, 0x68a1, 0x2900, 0xbf01, 0x60a6, 0x6969,
            0x6061, 0x616c, 0xf3ef, 0x8010, 0xb672, 0x4770, 0xbf00, 0xbf00, 0x4770,
        ];
        words.into_iter().flat_map(u16::to_le_bytes).collect()
    }
    #[test]
    fn thumb_callback_conditional_insert_preserves_pointer_only_on_the_checked_path() {
        let data = registrar();
        let img = image(&data);
        let graph = analyze_function(&img, START, NORETURN_PROOF_LIMITS).unwrap();
        let observed = callback_evidence(&graph, &img).unwrap();
        let w = &observed["conditional_insertions"][0];
        assert_eq!(w["thumb_target"], BASE + 76);
        assert_eq!(w["input_register"], 3);
        assert_eq!(w["insertion"]["callback_store"], BASE + 56);
        assert_eq!(w["insertion"]["slot_offset"], 8);
        assert_eq!(w["insertion"]["head_offset"], 20);
        assert_eq!(w["insertion"]["node_input_register"], 1);
        assert_eq!(w["insertion"]["list_input_register"], 0);
        assert!(!graph.call_targets.contains(&(BASE + 76)));
        for (at, v) in [
            (16, 0x4c), // mode bit cleared
            (23, 3),    // ADD to r3
            (30, 0x18), // POP overwrites r3
            (38, 0x16), // wrong forwarded pointer
            (54, 0x11), // ITTTT NE
            (56, 0x66), // store to a different field
            (68, 0x62), // changed callee
        ] {
            let mut bytes = data.clone();
            bytes[at - 16] = v;
            let bad = image(&bytes);
            let rows = analyze_function(&bad, START, NORETURN_PROOF_LIMITS).unwrap();
            assert!(callback_evidence(&rows, &bad).is_none(), "at {at}");
        }
    }
}
