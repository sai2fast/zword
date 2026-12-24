//! Destinations of indirect transfers that a Mach-O arm64 image's own
//! instruction encodings and loader metadata determine, under `Current`
//! itself (sweeps from v168; `callee_keeps::Setting::auth_slots`).
//!
//! * [`constant_branches`]: a `BR Xn` whose register holds, on the one path
//!   that reaches it, the address an `ADRP Xn` and `ADD Xn, Xn, #imm` before
//!   it form (dyld's `___chkstk_darwin` leaves through one). The address is
//!   the encodings' arithmetic, with nothing else on the path that may write
//!   the register.
//! * [`slot_calls`]: a call `ADRP Xa; ADD Xa, Xa, #off; LDR Xb, [Xa];
//!   BLRAA Xb, Xa` (the slot's own address as the modifier), or `ADRP Xa;
//!   [ADD Xa, Xa, #off;] LDR Xb, [Xa, #imm]; BLRAAZ Xb` or `BLR Xb`, through
//!   an 8-byte slot of `__auth_got`, `__auth_ptr` or `__got` in a segment
//!   the loader makes read-only after its fixups (`__DATA_CONST`,
//!   `__AUTH_CONST`), whose chained fixup rebases it to the image's own
//!   code, signed with the key and the modifier the call authenticates with
//!   (or not signed, for `BLR`). The call goes there: observed metadata. A
//!   slot bound to another image is not resolved.

use std::collections::BTreeMap;

use super::{FunctionGraph, InstructionRecord};
use crate::image::Image;
use crate::macho_fixups::{FixupSource, FixupStatus, FixupTarget, PacKey, PointerAuth};

/// Instructions a constant branch's register is followed back over.
const MAX_STEPS: usize = 64;

/// The sections a resolved call's slot may lie in.
const SLOT_SECTIONS: [&str; 3] = ["__auth_got", "__auth_ptr", "__got"];

/// The segments the loader makes read-only after its fixups.
const READ_ONLY_SEGMENTS: [&str; 2] = ["__DATA_CONST", "__AUTH_CONST"];

fn word(record: &InstructionRecord) -> Option<u32> {
    let bytes = record.bytes.as_slice();
    if record.size != 4 || bytes.len() != 4 {
        return None;
    }
    Some(u32::from_le_bytes(bytes.try_into().ok()?))
}

/// `ADRP Xd, page`: `(d, page)`.
fn adrp(word: u32, address: u64) -> Option<(u32, u64)> {
    if word & 0x9f00_0000 != 0x9000_0000 {
        return None;
    }
    let immediate = (((word >> 5) & 0x7ffff) << 2) | ((word >> 29) & 3);
    let pages = i64::from(((immediate << 11) as i32) >> 11);
    let page = (address & !0xfff).checked_add_signed(pages.checked_mul(1 << 12)?)?;
    Some((word & 0x1f, page))
}

/// The address an `ADR` of `register` forms.
fn adr(word: u32, address: u64, register: u32) -> Option<u64> {
    if word & 0x9f00_001f != 0x1000_0000 | register {
        return None;
    }
    let immediate = (((word >> 5) & 0x7ffff) << 2) | ((word >> 29) & 3);
    address.checked_add_signed(i64::from(((immediate << 11) as i32) >> 11))
}

/// `ADD Xd, Xn, #imm{, LSL #12}` (64-bit, flags not set): `(d, n, imm)`.
/// Register 31 is SP here.
fn add_immediate(word: u32) -> Option<(u32, u32, u64)> {
    if word & 0xff80_0000 != 0x9100_0000 {
        return None;
    }
    let shift = if word & (1 << 22) != 0 { 12 } else { 0 };
    let immediate = u64::from((word >> 10) & 0xfff) << shift;
    Some((word & 0x1f, (word >> 5) & 0x1f, immediate))
}

/// `LDR Xt, [Xn, #imm]` (64-bit, unsigned offset): `(t, n, imm)`.
fn load_unsigned(word: u32) -> Option<(u32, u32, u64)> {
    if word & 0xffc0_0000 != 0xf940_0000 {
        return None;
    }
    Some((
        word & 0x1f,
        (word >> 5) & 0x1f,
        u64::from((word >> 10) & 0xfff) * 8,
    ))
}

/// Whether an A64 instruction may write general register `n` (below 31).
fn may_write(word: u32, n: u32) -> bool {
    written(word) >> n & 1 == 1
}

/// The general registers an A64 instruction may write, one bit each.
/// A superset: a register the instruction names other than as the tested
/// register of `CBZ`, `CBNZ`, `TBZ` and `TBNZ`, or the data or base
/// (without writeback) of a plain store, counts.
pub(crate) fn written(word: u32) -> u32 {
    // CBZ, CBNZ, TBZ and TBNZ only read their register.
    if matches!(word & 0x7e00_0000, 0x3400_0000 | 0x3600_0000) {
        return 0;
    }
    let Ok(instruction) = crate::aarch64::decode(&word.to_le_bytes()) else {
        return u32::MAX;
    };
    use yaxpeax_arm::armv8::a64::{Opcode, Operand};
    let store = matches!(
        instruction.opcode,
        Opcode::STR
            | Opcode::STRB
            | Opcode::STRH
            | Opcode::STUR
            | Opcode::STURB
            | Opcode::STURH
            | Opcode::STP
            | Opcode::STNP
            | Opcode::STLR
            | Opcode::STLRB
            | Opcode::STLRH
    );
    let bit = |register: u16, counts: bool| u32::from(counts) << (register & 31);
    instruction
        .operands
        .iter()
        .map(|operand| match *operand {
            Operand::Register(_, register)
            | Operand::RegisterOrSP(_, register)
            | Operand::RegShift(_, _, _, register) => bit(register, !store),
            Operand::RegisterPair(_, register) => bit(register, true) | bit(register + 1, true),
            Operand::RegRegOffset(base, index, ..) => bit(base, !store) | bit(index, !store),
            Operand::RegPreIndex(base, _, writeback) => bit(base, writeback || !store),
            Operand::RegPostIndex(base, _) => bit(base, true),
            Operand::RegPostIndexReg(base, index) => bit(base, true) | bit(index, !store),
            _ => 0,
        })
        .fold(0, |all, one| all | one)
}

/// The `BR` jumps of `graph` the traversal left unresolved whose register
/// holds, on the one path that reaches each, the address an `ADRP` and
/// `ADD`s of the function form, where that address is the image's code:
/// `(jump, target)`.
pub(super) fn constant_branches(
    image: &Image,
    graph: &FunctionGraph,
    check_entry: bool,
) -> Vec<(u64, u64)> {
    let unresolved: Vec<u64> = graph
        .warnings
        .iter()
        .filter_map(|warning| {
            let hex = warning.strip_prefix("unresolved indirect branch at 0x")?;
            u64::from_str_radix(hex, 16).ok()
        })
        .collect();
    resolve_branches(image, graph, &unresolved, check_entry)
}

/// Check a proposed edge again after traversal. Its destination may have
/// supplied a second route to the branch that bypasses the register write.
pub(super) fn branches_still_proven(
    image: &Image,
    graph: &FunctionGraph,
    targets: &BTreeMap<u64, u64>,
) -> bool {
    let jumps: Vec<_> = targets.keys().copied().collect();
    let found = resolve_branches(image, graph, &jumps, true);
    found.len() == targets.len()
        && found
            .iter()
            .all(|(jump, target)| targets.get(jump) == Some(target))
}

fn resolve_branches(
    image: &Image,
    graph: &FunctionGraph,
    jumps: &[u64],
    check_entry: bool,
) -> Vec<(u64, u64)> {
    if jumps.is_empty() {
        return Vec::new();
    }
    let records: BTreeMap<u64, &InstructionRecord> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .map(|record| (record.address, record))
        .collect();
    let mut predecessors: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    for record in records.values() {
        for &successor in &record.successors {
            // The caller is another predecessor of the function entry.
            // A back edge cannot prove the value on the first visit.
            if check_entry && successor == graph.entry {
                continue;
            }
            let list = predecessors.entry(successor).or_default();
            if !list.contains(&record.address) {
                list.push(record.address);
            }
        }
    }
    let pe = image.info.format == "pe";
    let mut found = Vec::new();
    for &jump in jumps {
        let Some(&record) = records.get(&jump) else {
            continue;
        };
        let Some(branch) = word(record).filter(|word| word & 0xffff_fc1f == 0xd61f_0000) else {
            continue;
        };
        let register = (branch >> 5) & 0x1f;
        if register == 31 {
            continue;
        }
        if let Some(target) = constant_before(jump, register, &records, &predecessors, pe)
            && image.is_executable_address(target)
        {
            found.push((jump, target));
        }
    }
    found
}

/// The value of `register` before the instruction at `at`, when every path
/// back from it reaches an `ADRP` of the register through `ADD`s of it and
/// instructions that do not write it, with the same result. Only PE code
/// (`pe`) may have more than one path, and may use `ADR`.
fn constant_before(
    at: u64,
    register: u32,
    records: &BTreeMap<u64, &InstructionRecord>,
    predecessors: &BTreeMap<u64, Vec<u64>>,
    pe: bool,
) -> Option<u64> {
    let mut result = None;
    let mut seen = std::collections::BTreeSet::new();
    let mut pending = vec![(at, register, 0_u64)];
    while let Some((at, register, addend)) = pending.pop() {
        let previous = predecessors.get(&at)?;
        if previous.len() > 1 && !pe {
            return None;
        }
        for address in previous {
            let record = records.get(address)?;
            // A call may change any register a caller does not keep.
            if matches!(record.flow.as_str(), "call" | "indirect_call") {
                return None;
            }
            let word = word(record)?;
            let formed = match adrp(word, record.address) {
                Some((destination, page)) if destination == register => Some(page),
                _ if pe => adr(word, record.address, register),
                _ => None,
            };
            if let Some(formed) = formed {
                let value = formed.checked_add(addend)?;
                if *result.get_or_insert(value) != value {
                    return None;
                }
                continue;
            }
            let next = match add_immediate(word) {
                Some((destination, source, immediate)) if destination == register => {
                    if source == 31 {
                        return None;
                    }
                    (*address, source, addend.checked_add(immediate)?)
                }
                // Barriers and system register moves write at most Rt.
                _ if pe && word >> 22 == 0x354 && word & 31 != register => {
                    (*address, register, addend)
                }
                _ if may_write(word, register) => return None,
                _ => (*address, register, addend),
            };
            if seen.insert(next) {
                if seen.len() > MAX_STEPS {
                    return None;
                }
                pending.push(next);
            }
        }
    }
    result
}

/// A call through a pointer slot whose chained fixup rebases it to the
/// image's own code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SlotCall {
    pub call: u64,
    pub slot: u64,
    pub target: u64,
    pub section: &'static str,
}

/// The calls of `graph` through a slot whose chained fixup rebases it, with
/// the signature the call checks, to the image's own code (see the module
/// documentation).
pub(super) fn slot_calls(image: &Image, graph: &FunctionGraph) -> Vec<SlotCall> {
    let Some(table) = image.macho_fixups() else {
        return Vec::new();
    };
    if table.status != FixupStatus::Complete || table.source != Some(FixupSource::ChainedFixups) {
        return Vec::new();
    }
    let mut found = Vec::new();
    for block in &graph.blocks {
        let instructions = &block.instructions;
        for (index, record) in instructions.iter().enumerate() {
            if record.flow != "indirect_call" || record.successors.is_empty() {
                continue;
            }
            let Some((slot, auth)) = slot_of(&instructions[..=index]) else {
                continue;
            };
            let Some((segment, section)) = table.section_of(slot) else {
                continue;
            };
            let Some(&section) = SLOT_SECTIONS.iter().find(|name| **name == section) else {
                continue;
            };
            if !READ_ONLY_SEGMENTS.contains(&segment) || !slot.is_multiple_of(8) {
                continue;
            }
            let Some(fixup) = table.at(slot) else {
                continue;
            };
            let FixupTarget::Rebase { target, high8: 0 } = fixup.target else {
                continue;
            };
            if fixup.location != slot
                || fixup.width != 8
                || fixup.auth != auth
                || !image.is_executable_address(target)
            {
                continue;
            }
            found.push(SlotCall {
                call: record.address,
                slot,
                target,
                section,
            });
        }
    }
    found
}

/// The slot a call (the last of `window`) loads its target from, and the
/// signature it checks, when the instructions before it in the same block
/// are one of the forms of the module documentation.
fn slot_of(window: &[InstructionRecord]) -> Option<(u64, Option<PointerAuth>)> {
    let (call, before) = window.split_last()?;
    // Each instruction of the form runs straight into the next.
    let straight = |records: &[&InstructionRecord]| {
        records.windows(2).all(|pair| {
            pair[0].flow == "next" && pair[0].address.checked_add(4) == Some(pair[1].address)
        })
    };
    let call_word = word(call)?;
    let ia = |address_diversity| {
        Some(PointerAuth {
            key: PacKey::Ia,
            diversity: 0,
            address_diversity,
        })
    };
    // BLRAA Xb, Xa; BLRAAZ Xb; BLR Xb.
    let (loaded, modifier, auth) = if call_word & 0xffff_fc00 == 0xd73f_0800 {
        ((call_word >> 5) & 0x1f, Some(call_word & 0x1f), ia(true))
    } else if call_word & 0xffff_fc1f == 0xd63f_081f {
        ((call_word >> 5) & 0x1f, None, ia(false))
    } else if call_word & 0xffff_fc1f == 0xd63f_0000 {
        ((call_word >> 5) & 0x1f, None, None)
    } else {
        return None;
    };
    let load = before.last()?;
    let (destination, base, offset) = load_unsigned(word(load)?)?;
    if destination != loaded || base == 31 {
        return None;
    }
    let base_window = &before[..before.len() - 1];
    // The base: ADRP, or ADRP and ADD, of the load's base register.
    let (page_record, add) = match base_window {
        [.., page, add]
            if add_immediate(word(add)?)
                .is_some_and(|(destination, source, _)| destination == base && source == base) =>
        {
            (page, Some(add))
        }
        [.., page] => (page, None),
        [] => return None,
    };
    let (page_register, page) = adrp(word(page_record)?, page_record.address)?;
    if page_register != base {
        return None;
    }
    let added = match add {
        Some(add) => add_immediate(word(add)?)?.2,
        None => 0,
    };
    let mut records = vec![page_record];
    records.extend(add);
    records.extend([load, call]);
    if !straight(&records) {
        return None;
    }
    let slot = page.checked_add(added)?.checked_add(offset)?;
    match modifier {
        // The modifier is the slot's own address: the base register after
        // the ADD, with the load at offset 0 and not overwriting it.
        Some(modifier) => (modifier == base && offset == 0 && loaded != base && add.is_some())
            .then_some((slot, auth)),
        None => Some((slot, auth)),
    }
}

#[cfg(test)]
#[path = "slot_targets_tests.rs"]
mod tests;
