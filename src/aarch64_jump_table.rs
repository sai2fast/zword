use std::collections::{BTreeSet, HashMap};
use std::ops::Range;

use crate::analysis::{Block, FunctionGraph, InstructionRecord};
use crate::image::Image;
use crate::jump_table::{Dispatch, JumpTableEntry, JumpTableEvidence};

const MAX_ENTRIES: u32 = 512;
const MAX_BOUNDED_ABSOLUTE_ENTRIES: u32 = 128;
const ABSOLUTE_ROW_BYTES: usize = 8;
const NOP: u32 = 0xd503_201f;

pub(crate) fn infer(image: &Image, graph: &FunctionGraph) -> Option<Dispatch> {
    if !matches!(image.info.format.as_str(), "elf" | "macho" | "pe")
        || image.info.architecture != "aarch64"
    {
        return None;
    }
    let entry = graph
        .blocks
        .iter()
        .find(|block| block.start == graph.entry)?;
    let mut guard = entry.instructions.as_slice();
    let mut compare_address = graph.entry;
    if let [first, rest @ ..] = guard {
        if word(first, graph.entry) == Some(NOP) {
            guard = rest;
            compare_address = compare_address.checked_add(4)?;
        }
    }
    let [compare, branch] = guard else {
        return None;
    };
    let blocks = BlockLookup::new(&graph.blocks);
    infer_guarded(
        image,
        &blocks,
        compare,
        branch,
        compare_address,
        graph.entry,
    )
}

/// Blocks of one graph by start address. Dispatch inference looks up the
/// fall-through block once per candidate block, so a linear find was
/// quadratic in the block count (about 4e8 comparisons at the 20,000-block
/// graph ceiling). Sorted graphs use binary search; others a map. Both
/// return the first block with the start, as the linear find did.
enum BlockLookup<'a> {
    Sorted(&'a [Block]),
    Map(HashMap<u64, &'a Block>),
}

impl<'a> BlockLookup<'a> {
    fn new(blocks: &'a [Block]) -> Self {
        if blocks.is_sorted_by_key(|block| block.start) {
            return Self::Sorted(blocks);
        }
        let mut map = HashMap::with_capacity(blocks.len());
        for block in blocks {
            map.entry(block.start).or_insert(block);
        }
        Self::Map(map)
    }

    fn at(&self, start: u64) -> Option<&'a Block> {
        match self {
            Self::Sorted(blocks) => {
                let index = blocks.partition_point(|block| block.start < start);
                blocks.get(index).filter(|block| block.start == start)
            }
            Self::Map(map) => map.get(&start).copied(),
        }
    }
}

/// Every guarded dispatch in the function: any block that ends in the bounds
/// comparison and its branch, followed by the dispatch sequence. The caller
/// verifies that nothing reaches the dispatch except through its guard.
pub(crate) fn infer_all(
    image: &Image,
    graph: &FunctionGraph,
    allow_frozen_absolute: bool,
) -> Vec<Dispatch> {
    if !matches!(image.info.format.as_str(), "elf" | "macho" | "pe")
        || image.info.architecture != "aarch64"
    {
        return Vec::new();
    }
    let blocks = BlockLookup::new(&graph.blocks);
    graph
        .blocks
        .iter()
        .filter_map(|block| {
            let [before @ .., compare, branch] = block.instructions.as_slice() else {
                return None;
            };
            infer_guarded(
                image,
                &blocks,
                compare,
                branch,
                compare.address,
                compare.address,
            )
            .or_else(|| {
                infer_general(
                    image,
                    graph,
                    &blocks,
                    before,
                    compare,
                    branch,
                    allow_frozen_absolute,
                )
            })
        })
        .collect()
}

/// Go's type-switch dispatcher bounds the index with UBFX or a low-bit AND.
/// Every possible index has a table row.
pub(crate) fn infer_bounded_absolute(
    image: &Image,
    graph: &FunctionGraph,
    allow_masked_and: bool,
) -> Vec<Dispatch> {
    if !matches!(image.info.format.as_str(), "elf" | "macho")
        || image.info.architecture != "aarch64"
    {
        return Vec::new();
    }
    let Some(owner) = verified_go_extent(image, graph.entry) else {
        return Vec::new();
    };
    graph
        .blocks
        .iter()
        .filter_map(|block| {
            let proof = bounded_absolute_suffix(&block.instructions, allow_masked_and)?;
            let end = proof.jump_address.checked_add(4)?;
            if proof.bounds_address < owner.start || end > owner.end {
                return None;
            }
            let size = proof.count * ABSOLUTE_ROW_BYTES;
            let (file_offset, bytes) = image
                .read_verified_bounded_dispatch_table(proof.table_address, size)
                .ok()?;
            if bytes.len() != size {
                return None;
            }
            let mut targets = BTreeSet::new();
            let mut entries = Vec::with_capacity(proof.count);
            for (index, row) in bytes.chunks_exact(ABSOLUTE_ROW_BYTES).enumerate() {
                let target = u64::from_le_bytes(row.try_into().ok()?);
                if (proof.bounds_address..end).contains(&target) {
                    return None;
                }
                verify_local_target(image, &owner, &mut targets, target)?;
                let delta = (index * ABSOLUTE_ROW_BYTES) as u64;
                entries.push(JumpTableEntry {
                    index: index as u32,
                    entry_address: proof.table_address.checked_add(delta)?,
                    file_offset: file_offset.checked_add(delta)?,
                    bytes: row.iter().map(|byte| format!("{byte:02x}")).collect(),
                    target_address: target,
                });
            }
            Some(Dispatch {
                jump_address: proof.jump_address,
                protected_start: proof.bounds_address.checked_add(4)?,
                compare_address: proof.bounds_address,
                evidence: JumpTableEvidence {
                    encoding: "aarch64_absolute_u64".to_owned(),
                    selector: format!("x{}", proof.selector),
                    guard_address: proof.bounds_address,
                    alternate_guard_address: None,
                    extra_guard_addresses: Vec::new(),
                    index_remap: None,
                    selector_proof: None,
                    reentry_guards: Vec::new(),
                    default_address: None,
                    table_address: proof.table_address,
                    table_file_offset: file_offset,
                    target_base: None,
                    entries,
                    assumptions: Vec::new(),
                },
            })
        })
        .collect()
}

fn verified_go_extent(image: &Image, entry: u64) -> Option<Range<u64>> {
    let functions = &image.go_call_index()?.table.entries;
    let index = functions
        .binary_search_by_key(&entry, |function| function.address)
        .ok()?;
    Some(entry..functions[index].end)
}

fn verify_local_target(
    image: &Image,
    owner: &Range<u64>,
    verified: &mut BTreeSet<u64>,
    target: u64,
) -> Option<()> {
    if !target.is_multiple_of(4)
        || target < owner.start
        || target.checked_add(4)? > owner.end
        || (verified.insert(target) && image.read_code(target, 4).ok()?.len() != 4)
    {
        return None;
    }
    Some(())
}

#[derive(Debug, PartialEq, Eq)]
struct BoundedAbsoluteSuffix {
    bounds_address: u64,
    selector: usize,
    count: usize,
    table_address: u64,
    jump_address: u64,
}

fn bounded_absolute_suffix(
    records: &[InstructionRecord],
    allow_masked_and: bool,
) -> Option<BoundedAbsoluteSuffix> {
    let [.., bound, page, add, load, branch] = records else {
        return None;
    };
    if branch.flow != "indirect_branch" {
        return None;
    }
    let address = bound.address;
    let page_address = address.checked_add(4)?;
    let jump_address = address.checked_add(16)?;
    let bound = word(bound, address)?;
    let immr = (bound >> 16) & 63;
    let imms = (bound >> 10) & 63;
    let bits = match bound & 0xffc0_0000 {
        // Non-wrapping UBFM Xd, Xn, #lsb, #last (UBFX).
        0xd340_0000 => imms.checked_sub(immr)? + 1,
        // AND Xd, Xn, #mask with N = 1 and no rotation: a single
        // 64-bit element with exactly imms + 1 low bits set.
        0x9240_0000 if allow_masked_and && immr == 0 => imms + 1,
        _ => return None,
    };
    let count = 1u32.checked_shl(bits)?;
    if count > MAX_BOUNDED_ABSOLUTE_ENTRIES {
        return None;
    }
    let selector = register(bound)?;
    // XZR is a constant source, so this table's full index domain would be spurious.
    register(bound >> 5)?;
    let page = word(page, page_address)?;
    let add = word(add, address.checked_add(8)?)?;
    let load = word(load, address.checked_add(12)?)?;
    let branch = word(branch, jump_address)?;
    let base = register(page)?;
    let target = register(load)?;
    if page & 0x9f00_0000 != 0x9000_0000
        || add & 0xffc0_0000 != 0x9100_0000
        || base == selector
        || register(add)? != base
        || register(add >> 5)? != base
        || load & 0xffe0_fc00 != 0xf860_7800
        || register(load >> 5)? != base
        || register(load >> 16)? != selector
        || branch != 0xd61f_0000 | ((target as u32) << 5)
    {
        return None;
    }
    let table_page = (page_address & !0xfff).checked_add_signed(adr_immediate(page) * 4096)?;
    let table_address = table_page.checked_add(u64::from((add >> 10) & 0xfff))?;
    if !table_address.is_multiple_of(ABSOLUTE_ROW_BYTES as u64) {
        return None;
    }
    Some(BoundedAbsoluteSuffix {
        bounds_address: address,
        selector,
        count: count as usize,
        table_address,
        jump_address,
    })
}

/// Instruction classes whose only register write is Rd (bits 4:0), and
/// whether that write is a 32-bit one, which clears bits 63:32 of the X
/// register: data processing (immediate and register classes) and loads
/// with an unsigned offset. `None` for every other class.
fn single_destination(word: u32) -> Option<bool> {
    let data_processing = word & 0x1f00_0000 == 0x1100_0000 // ADD/SUB immediate
        || word & 0x1f80_0000 == 0x1200_0000 // logical immediate
        || word & 0x1f80_0000 == 0x1280_0000 // move wide
        || word & 0x1f80_0000 == 0x1300_0000 // bitfield
        || word & 0x1f00_0000 == 0x0a00_0000 // logical shifted register
        || word & 0x1f20_0000 == 0x0b00_0000 // ADD/SUB shifted register
        || word & 0x1fe0_0000 == 0x1a80_0000; // conditional select
    if data_processing {
        return Some(word >> 31 == 0);
    }
    // ADR / ADRP write a 64-bit address to Xd.
    if word & 0x1f00_0000 == 0x1000_0000 {
        return Some(false);
    }
    // LDRB, LDRH, LDR (32-bit) zero-extend; LDR (64-bit) does not.
    match word & 0xffc0_0000 {
        0x3940_0000 | 0x7940_0000 | 0xb940_0000 => Some(true),
        0xf940_0000 => Some(false),
        _ => None,
    }
}

/// Whether the last write of X`register` in `before`, the straight-line
/// instructions of the guard's block ahead of the comparison, is a 32-bit
/// write. Unclassified instructions stop the search.
fn upper_half_is_zero(before: &[InstructionRecord], register: usize) -> bool {
    for record in before.iter().rev() {
        if record.size != 4 || record.bytes.byte_len() != 4 {
            return false;
        }
        let Ok(word) = u32::from_str_radix(&record.bytes.as_str(), 16).map(u32::swap_bytes) else {
            return false;
        };
        if is_plain_store(word) {
            continue;
        }
        match single_destination(word) {
            Some(narrow) if (word & 31) as usize == register => return narrow,
            Some(_) => continue,
            None => return false,
        }
    }
    false
}

/// STR, STRB, STRH (unsigned offset), STUR forms and STP (signed offset):
/// stores that write no register.
fn is_plain_store(word: u32) -> bool {
    word & 0x3fc0_0000 == 0x3900_0000
        || word & 0x3fe0_0c00 == 0x3800_0000
        || word & 0x7fc0_0000 == 0x2900_0000
}

/// Track hoisted `ADRP` / `ADRP+ADD` / `ADR` definitions in the straight-line
/// instructions of the guard block ahead of `CMP + B.cond`, conservatively
/// clearing any register overwritten by intervening instructions.
fn seed_pre_guard_addresses(before: &[InstructionRecord], registers: &mut [Value; 31]) {
    let start = before.len().saturating_sub(24);
    for record in &before[start..] {
        let Some(instruction) = word(record, record.address) else {
            registers.fill(Value::Unknown);
            continue;
        };
        if instruction == NOP || is_plain_store(instruction) {
            continue;
        }
        // ADRP Xd, #page.
        if instruction & 0x9f00_0000 == 0x9000_0000 {
            if let Some(dst) = register(instruction) {
                let page =
                    (record.address & !0xfff).checked_add_signed(adr_immediate(instruction) * 4096);
                registers[dst] = page.map_or(Value::Unknown, Value::AdrpPage);
            }
            continue;
        }
        // ADR Xd, #offset.
        if instruction & 0x9f00_0000 == 0x1000_0000 {
            if let Some(dst) = register(instruction) {
                registers[dst] =
                    adr(instruction, record.address).map_or(Value::Unknown, Value::Address);
            }
            continue;
        }
        // ADD Xd, Xn, #imm12 (unshifted) completing a hoisted ADRP.
        if instruction & 0xffc0_0000 == 0x9100_0000 {
            if let Some(dst) = register(instruction) {
                let resolved = register(instruction >> 5).and_then(|src| match registers[src] {
                    Value::AdrpPage(page) => {
                        page.checked_add(u64::from((instruction >> 10) & 0xfff))
                    }
                    _ => None,
                });
                registers[dst] = resolved.map_or(Value::Unknown, Value::Address);
            }
            continue;
        }
        // CMP / CMN immediate or shifted register (writes flags only).
        if matches!(instruction & 0x7fc0_001f, 0x7100_001f | 0x3100_001f)
            || instruction & 0x7f20_001f == 0x6b00_001f
        {
            continue;
        }
        // LDP (signed offset, no writeback): clears Rt and Rt2.
        if instruction & 0x7fc0_0000 == 0x2940_0000 {
            if let Some(rt) = register(instruction) {
                registers[rt] = Value::Unknown;
            }
            if let Some(rt2) = register(instruction >> 10) {
                registers[rt2] = Value::Unknown;
            }
            continue;
        }
        // Signed/unsigned single-destination ALU or plain loads.
        if single_destination(instruction).is_some()
            || matches!(
                instruction & 0xffc0_0000,
                0x3980_0000 | 0x39c0_0000 | 0x7980_0000 | 0x79c0_0000 | 0xb980_0000
            )
            || matches!(
                instruction & 0x3fe0_0c00,
                0x3840_0000 | 0x3880_0000 | 0x38c0_0000
            )
        {
            if let Some(dst) = register(instruction) {
                registers[dst] = Value::Unknown;
            }
            continue;
        }
        // BL / BLR clobber caller-saved x0..=x18.
        if instruction & 0xfc00_0000 == 0x9400_0000 || instruction & 0xffff_fc1f == 0xd63f_0000 {
            registers[..19].fill(Value::Unknown);
            continue;
        }
        registers.fill(Value::Unknown);
    }
}

/// The dispatch forms of GCC, Go and Clang with speculative load hardening,
/// which [`infer_guarded`] does not accept: 64-bit bounds comparisons,
/// `B.LS`/`B.LO`/`B.HS` guard polarities, 32-bit comparisons whose register
/// the guard block zero-extends, hoisted `ADRP`/`ADD`/`ADR` setups ahead of
/// the guard, signed byte/halfword/word offset tables (`LDRSB`/`LDRSH`/`LDRSW`
/// and `SXTB`/`SXTH`/`SXTW` scaled additions), the re-clamp
/// `cmp xN, #max; csel xN, xN, xzr, ls` inside the dispatch, stores to the
/// stack interleaved with the setup, and rows that hold absolute 8-byte
/// addresses (`ldr xT, [xB, xN, lsl #3]; br xT`).
fn infer_general(
    image: &Image,
    graph: &FunctionGraph,
    blocks: &BlockLookup<'_>,
    before: &[InstructionRecord],
    compare_record: &InstructionRecord,
    branch_record: &InstructionRecord,
    allow_frozen_absolute: bool,
) -> Option<Dispatch> {
    let compare_address = compare_record.address;
    let compare = word(compare_record, compare_address)?;
    // CMP Wn|Xn, #imm12 (SUBS ZR, Rn, #imm12, no shift).
    if compare & 0x7fc0_001f != 0x7100_001f {
        return None;
    }
    let wide = compare >> 31 == 1;
    let selector = register(compare >> 5)?;
    let limit = (compare >> 10) & 0xfff;
    let guard_address = compare_address.checked_add(4)?;
    let branch = word(branch_record, guard_address)?;
    if branch & 0xff00_0010 != 0x5400_0000 {
        return None;
    }
    let cond = branch & 0xf;
    let (count, branch_to_dispatch, inclusive_limit) = match cond {
        0x8 => (limit + 1, false, true), // B.HI default (0..=limit)
        0x9 => (limit + 1, true, true),  // B.LS dispatch (0..=limit)
        0x2 if limit > 0 => (limit, false, false), // B.HS default (0..limit)
        0x3 if limit > 0 => (limit, true, false), // B.LO dispatch (0..limit)
        _ => return None,
    };
    if count > MAX_GENERAL_ENTRIES {
        return None;
    }
    let branch_target =
        guard_address.checked_add_signed(signed((branch >> 5) & 0x7ffff, 19) * 4)?;
    let fallthrough = guard_address.checked_add(4)?;
    let (dispatch_start, default_address) = if branch_to_dispatch {
        (branch_target, fallthrough)
    } else {
        (fallthrough, branch_target)
    };
    let dispatch = blocks.at(dispatch_start)?;
    if dispatch.instructions.is_empty() || dispatch.instructions.len() > 12 {
        return None;
    }
    let last_record = dispatch.instructions.last()?;
    let last_word = word(last_record, last_record.address)?;
    if last_word & 0xffff_fc1f != 0xd61f_0000 {
        return None;
    }
    let mut registers = [Value::Unknown; 31];
    seed_pre_guard_addresses(before, &mut registers);
    registers[selector] = if wide || upper_half_is_zero(before, selector) {
        Value::Selector64
    } else {
        Value::Selector
    };
    let mut address = dispatch_start;
    let mut loaded: Option<(u64, GeneralLoad, usize)> = None;
    let mut computed: Option<(usize, u64, GeneralEncoding)> = None;
    let mut jump = None;
    let mut instructions = dispatch.instructions.iter().peekable();
    while let Some(record) = instructions.next() {
        let instruction = word(record, address)?;
        let pc = address;
        address = address.checked_add(4)?;
        if instructions.peek().is_none() {
            // BR Xn.
            if instruction & 0xffff_fc1f != 0xd61f_0000 {
                return None;
            }
            jump = Some((pc, register(instruction >> 5)?));
            break;
        }
        if instruction == NOP || is_plain_store(instruction) {
            continue;
        }
        // CMP Xs, #limit; CSEL Xs, Xs, XZR, LS clamps the selector.
        if inclusive_limit
            && instruction == (0xf100_001f | (limit << 10) | ((selector as u32) << 5))
        {
            if loaded.is_some_and(|(_, _, row)| row == selector)
                || computed.is_some_and(|(target, _, _)| target == selector)
            {
                return None;
            }
            let next = word(instructions.next()?, address)?;
            address = address.checked_add(4)?;
            let s = selector as u32;
            if next != 0x9a9f_9000 | (s << 5) | s {
                return None;
            }
            registers[selector] = Value::Selector64;
            continue;
        }
        // ADRP Xd, #page.
        if instruction & 0x9f00_0000 == 0x9000_0000 {
            let destination = register(instruction)?;
            if loaded.is_some_and(|(_, _, row)| row == destination)
                || computed.is_some_and(|(target, _, _)| target == destination)
            {
                return None;
            }
            let page = (pc & !0xfff).checked_add_signed(adr_immediate(instruction) * 4096)?;
            registers[destination] = Value::AdrpPage(page);
            continue;
        }
        // ADD Xd, Xn, #imm12 (unshifted) completing an ADRP (either hoisted or in-block).
        if instruction & 0xffc0_0000 == 0x9100_0000 {
            let destination = register(instruction)?;
            if loaded.is_some_and(|(_, _, row)| row == destination)
                || computed.is_some_and(|(target, _, _)| target == destination)
            {
                return None;
            }
            let Value::AdrpPage(page) = registers[register(instruction >> 5)?] else {
                return None;
            };
            let target = page.checked_add(u64::from((instruction >> 10) & 0xfff))?;
            registers[destination] = Value::Address(target);
            continue;
        }
        // ADR Xd, #offset.
        if instruction & 0x9f00_0000 == 0x1000_0000 {
            let destination = register(instruction)?;
            if loaded.is_some_and(|(_, _, row)| row == destination)
                || computed.is_some_and(|(target, _, _)| target == destination)
            {
                return None;
            }
            registers[destination] = Value::Address(adr(instruction, pc)?);
            continue;
        }
        if instruction & 0xffe0_ffe0 == 0x2a00_03e0 {
            // MOV Wd, Wn zeroes the high half of the physical register.
            if !matches!(
                registers[register(instruction >> 16)?],
                Value::Selector | Value::Selector64
            ) {
                return None;
            }
            let destination = register(instruction)?;
            if loaded.is_some_and(|(_, _, row)| row == destination)
                || computed.is_some_and(|(target, _, _)| target == destination)
            {
                return None;
            }
            registers[destination] = Value::ZeroExtendedSelector;
            continue;
        }
        let load = match instruction & 0xffe0_fc00 {
            0x3860_4800 | 0x3860_5800 => Some((GeneralLoad::UnsignedByte, true)), // LDRB Wt, [Xn, Wm, UXTW]
            0x3860_6800 | 0x3860_7800 => Some((GeneralLoad::UnsignedByte, false)), // LDRB Wt, [Xn, Xm]
            0x38a0_4800 | 0x38a0_5800 => Some((GeneralLoad::SignedByte64, true)), // LDRSB Xt, [Xn, Wm, UXTW]
            0x38a0_6800 | 0x38a0_7800 => Some((GeneralLoad::SignedByte64, false)), // LDRSB Xt, [Xn, Xm]
            0x38e0_4800 | 0x38e0_5800 => Some((GeneralLoad::SignedByte32, true)), // LDRSB Wt, [Xn, Wm, UXTW]
            0x38e0_6800 | 0x38e0_7800 => Some((GeneralLoad::SignedByte32, false)), // LDRSB Wt, [Xn, Xm]
            0x7860_5800 => Some((GeneralLoad::UnsignedHalf, true)), // LDRH Wt, [Xn, Wm, UXTW #1]
            0x7860_7800 => Some((GeneralLoad::UnsignedHalf, false)), // LDRH Wt, [Xn, Xm, LSL #1]
            0x78a0_5800 => Some((GeneralLoad::SignedHalf64, true)), // LDRSH Xt, [Xn, Wm, UXTW #1]
            0x78a0_7800 => Some((GeneralLoad::SignedHalf64, false)), // LDRSH Xt, [Xn, Xm, LSL #1]
            0x78e0_5800 => Some((GeneralLoad::SignedHalf32, true)), // LDRSH Wt, [Xn, Wm, UXTW #1]
            0x78e0_7800 => Some((GeneralLoad::SignedHalf32, false)), // LDRSH Wt, [Xn, Xm, LSL #1]
            0xb860_5800 => Some((GeneralLoad::Word32, true)),       // LDR Wt, [Xn, Wm, UXTW #2]
            0xb860_7800 => Some((GeneralLoad::Word32, false)),      // LDR Wt, [Xn, Xm, LSL #2]
            0xb8a0_5800 => Some((GeneralLoad::SignedWord64, true)), // LDRSW Xt, [Xn, Wm, UXTW #2]
            0xb8a0_7800 => Some((GeneralLoad::SignedWord64, false)), // LDRSW Xt, [Xn, Xm, LSL #2]
            0xf860_5800 => Some((GeneralLoad::Absolute, true)),     // LDR Xt, [Xn, Wm, UXTW #3]
            0xf860_7800 => Some((GeneralLoad::Absolute, false)),    // LDR Xt, [Xn, Xm, LSL #3]
            _ => None,
        };
        if let Some((row, uses_w)) = load {
            let Value::Address(table_address) = registers[register(instruction >> 5)?] else {
                return None;
            };
            let index = registers[register(instruction >> 16)?];
            let valid_index = if uses_w {
                matches!(index, Value::Selector | Value::Selector64)
            } else {
                matches!(index, Value::Selector64 | Value::ZeroExtendedSelector)
            };
            if loaded.is_some() || !valid_index {
                return None;
            }
            let destination = register(instruction)?;
            loaded = Some((table_address, row, destination));
            registers[destination] = Value::Unknown;
            continue;
        }
        // ADD Xd, Xbase, Xrow/Wrow with the load's scaling/extension.
        let (_, row, row_register) = loaded?;
        if computed.is_some() {
            return None;
        }
        let op = instruction & 0xffe0_fc00;
        let rn = register(instruction >> 5)?;
        let rm = register(instruction >> 16)?;
        let (base_reg, encoding) = if rm == row_register {
            let encoding = match (row, op) {
                (GeneralLoad::UnsignedByte, 0x8b00_0800 | 0x8b20_0800) => {
                    GeneralEncoding::U8Scaled4
                }
                (GeneralLoad::UnsignedByte, 0x8b20_8800) => GeneralEncoding::I8Scaled4,
                (GeneralLoad::SignedByte64, 0x8b00_0800 | 0x8b20_8800 | 0x8b20_c800) => {
                    GeneralEncoding::I8Scaled4
                }
                (GeneralLoad::SignedByte32, 0x8b20_8800 | 0x8b20_c800) => {
                    GeneralEncoding::I8Scaled4
                }
                (GeneralLoad::UnsignedHalf, 0x8b00_0800 | 0x8b20_2800) => {
                    GeneralEncoding::U16Scaled4
                }
                (GeneralLoad::UnsignedHalf, 0x8b20_a800) => GeneralEncoding::I16Scaled4,
                (GeneralLoad::SignedHalf64, 0x8b00_0800 | 0x8b20_a800 | 0x8b20_c800) => {
                    GeneralEncoding::I16Scaled4
                }
                (GeneralLoad::SignedHalf32, 0x8b20_a800 | 0x8b20_c800) => {
                    GeneralEncoding::I16Scaled4
                }
                (GeneralLoad::Word32, 0x8b20_c000) => GeneralEncoding::I32,
                (GeneralLoad::Word32, 0x8b20_c800) => GeneralEncoding::I32Scaled4,
                (GeneralLoad::Word32, 0x8b00_0800 | 0x8b20_4800) => GeneralEncoding::U32Scaled4,
                (GeneralLoad::SignedWord64, 0x8b00_0000 | 0x8b20_c000) => GeneralEncoding::I32,
                (GeneralLoad::SignedWord64, 0x8b00_0800 | 0x8b20_c800) => {
                    GeneralEncoding::I32Scaled4
                }
                _ => return None,
            };
            (rn, encoding)
        } else if op == 0x8b00_0000 && rn == row_register && row == GeneralLoad::SignedWord64 {
            (rm, GeneralEncoding::I32)
        } else {
            return None;
        };
        let Value::Address(base) = registers[base_reg] else {
            return None;
        };
        let target = register(instruction)?;
        registers[target] = Value::Unknown;
        computed = Some((target, base, encoding));
    }
    let (jump_address, jump_register) = jump?;
    let (table_address, row, row_register) = loaded?;
    let (target_base, encoding) = match row {
        GeneralLoad::Absolute => {
            if computed.is_some() || row_register != jump_register {
                return None;
            }
            (None, GeneralEncoding::AbsoluteU64)
        }
        _ => {
            let (target, base, encoding) = computed?;
            if target != jump_register {
                return None;
            }
            (Some(base), encoding)
        }
    };
    let (width, encoding_name) = match encoding {
        GeneralEncoding::U8Scaled4 => (1, "aarch64_pc_relative_u8_scaled4"),
        GeneralEncoding::I8Scaled4 => (1, "aarch64_pc_relative_i8_scaled4"),
        GeneralEncoding::U16Scaled4 => (2, "aarch64_pc_relative_u16_scaled4"),
        GeneralEncoding::I16Scaled4 => (2, "aarch64_pc_relative_i16_scaled4"),
        GeneralEncoding::I32 => (4, "aarch64_pc_relative_i32"),
        GeneralEncoding::I32Scaled4 => (4, "aarch64_pc_relative_i32_scaled4"),
        GeneralEncoding::U32Scaled4 => (4, "aarch64_pc_relative_u32_scaled4"),
        GeneralEncoding::AbsoluteU64 => (8, "aarch64_absolute_u64"),
    };
    let dispatch_end = jump_address.checked_add(4)?;
    let valid_destination = |address: u64| {
        let in_dispatch = if branch_to_dispatch {
            (dispatch_start..dispatch_end).contains(&address)
                || address == compare_address
                || address == guard_address
        } else {
            (compare_address..dispatch_end).contains(&address)
        };
        address % 4 == 0 && !in_dispatch && image.is_executable_address(address)
    };
    if !valid_destination(default_address)
        || target_base.is_some_and(|base| base % 4 != 0)
        || table_address % width as u64 != 0
    {
        return None;
    }
    let size = count as usize * width;
    let mut frozen_extent = None;
    let (table_file_offset, bytes) = match image.read_static_dispatch_table(table_address, size) {
        Ok(table) => table,
        Err(_) if allow_frozen_absolute && matches!(row, GeneralLoad::Absolute) => {
            let extent = verified_go_extent(image, graph.entry)?;
            if compare_address < extent.start || dispatch_end > extent.end {
                return None;
            }
            frozen_extent = Some(extent);
            image
                .read_verified_bounded_dispatch_table(table_address, size)
                .ok()?
        }
        Err(_) => return None,
    };
    if bytes.len() != size {
        return None;
    }
    let mut verified = BTreeSet::new();
    if let Some(extent) = &frozen_extent {
        verify_local_target(image, extent, &mut verified, default_address)?;
    }
    let mut entries = Vec::with_capacity(count as usize);
    for (index, row_bytes) in bytes.chunks_exact(width).enumerate() {
        let target_address = match (encoding, row_bytes, target_base) {
            (GeneralEncoding::U8Scaled4, [low], Some(base)) => {
                base.checked_add(u64::from(*low) * 4)?
            }
            (GeneralEncoding::I8Scaled4, [low], Some(base)) => {
                base.checked_add_signed(i64::from(*low as i8) * 4)?
            }
            (GeneralEncoding::U16Scaled4, [low, high], Some(base)) => {
                base.checked_add(u64::from(u16::from_le_bytes([*low, *high])) * 4)?
            }
            (GeneralEncoding::I16Scaled4, [low, high], Some(base)) => {
                base.checked_add_signed(i64::from(i16::from_le_bytes([*low, *high])) * 4)?
            }
            (GeneralEncoding::I32, [a, b, c, d], Some(base)) => {
                base.checked_add_signed(i64::from(i32::from_le_bytes([*a, *b, *c, *d])))?
            }
            (GeneralEncoding::I32Scaled4, [a, b, c, d], Some(base)) => {
                base.checked_add_signed(i64::from(i32::from_le_bytes([*a, *b, *c, *d])) * 4)?
            }
            (GeneralEncoding::U32Scaled4, [a, b, c, d], Some(base)) => {
                base.checked_add(u64::from(u32::from_le_bytes([*a, *b, *c, *d])) * 4)?
            }
            (GeneralEncoding::AbsoluteU64, row_bytes, None) if row_bytes.len() == 8 => {
                u64::from_le_bytes(row_bytes.try_into().ok()?)
            }
            _ => return None,
        };
        if !valid_destination(target_address) {
            return None;
        }
        if let Some(extent) = &frozen_extent {
            verify_local_target(image, extent, &mut verified, target_address)?;
        }
        let row_offset = (index * width) as u64;
        entries.push(JumpTableEntry {
            index: index as u32,
            entry_address: table_address.checked_add(row_offset)?,
            file_offset: table_file_offset.checked_add(row_offset)?,
            bytes: row_bytes.iter().map(|byte| format!("{byte:02x}")).collect(),
            target_address,
        });
    }
    Some(Dispatch {
        jump_address,
        protected_start: if branch_to_dispatch {
            dispatch_start
        } else {
            compare_address.checked_add(4)?
        },
        compare_address,
        evidence: JumpTableEvidence {
            encoding: encoding_name.to_owned(),
            selector: format!("{}{selector}", if wide { "x" } else { "w" }),
            guard_address,
            alternate_guard_address: None,
            extra_guard_addresses: Vec::new(),
            index_remap: None,
            selector_proof: None,
            reentry_guards: Vec::new(),
            default_address: Some(default_address),
            table_address,
            table_file_offset,
            target_base,
            entries,
            assumptions: Vec::new(),
        },
    })
}

const MAX_GENERAL_ENTRIES: u32 = 512;

#[derive(Clone, Copy, PartialEq, Eq)]
enum GeneralLoad {
    UnsignedByte,
    SignedByte32,
    SignedByte64,
    UnsignedHalf,
    SignedHalf32,
    SignedHalf64,
    Word32,
    SignedWord64,
    Absolute,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GeneralEncoding {
    U8Scaled4,
    I8Scaled4,
    U16Scaled4,
    I16Scaled4,
    I32,
    I32Scaled4,
    U32Scaled4,
    AbsoluteU64,
}

/// Recover the table behind one guard. Destinations may not lie between
/// `guarded_start` and the end of the dispatch sequence, and the range after
/// the instruction at `guarded_start` is the one no other transfer may enter.
fn infer_guarded(
    image: &Image,
    blocks: &BlockLookup<'_>,
    compare: &InstructionRecord,
    branch: &InstructionRecord,
    compare_address: u64,
    guarded_start: u64,
) -> Option<Dispatch> {
    // CMP Wn, #imm12 (SUBS WZR, Wn, #imm12) and B.HI.
    let compare = word(compare, compare_address)?;
    if compare & 0xffc0_001f != 0x7100_001f {
        return None;
    }
    let selector = register(compare >> 5)?;
    let count = ((compare >> 10) & 0xfff) + 1;
    if count > MAX_ENTRIES {
        return None;
    }
    let guard_address = compare_address.checked_add(4)?;
    let branch = word(branch, guard_address)?;
    if branch & 0xff00_001f != 0x5400_0008 {
        return None;
    }
    let default_address =
        guard_address.checked_add_signed(signed((branch >> 5) & 0x7ffff, 19) * 4)?;
    let fallthrough = guard_address.checked_add(4)?;
    let dispatch = blocks.at(fallthrough)?;
    let [setup @ .., add, jump] = dispatch.instructions.as_slice() else {
        return None;
    };
    if !(3..=5).contains(&setup.len()) {
        return None;
    }
    let mut address = fallthrough;
    let mut registers = [Value::Unknown; 31];
    registers[selector] = Value::Selector;
    let mut table_setup = false;
    let mut target_setup = false;
    let mut copied = false;
    let mut loaded = false;
    let mut instructions = setup.iter().peekable();
    while let Some(record) = instructions.next() {
        let instruction = word(record, address)?;
        let pc = address;
        address = address.checked_add(4)?;
        // Mach-O linker optimization hints can relax ADRP+ADD to ADR+NOP.
        // ELF LLD emits the same address calculation as NOP+ADR.
        let relaxed_macho = image.info.format == "macho"
            && instruction & 0x9f00_0000 == 0x1000_0000
            && instructions.peek().and_then(|next| word(next, address)) == Some(NOP);
        if instruction & 0x9f00_0000 == 0x9000_0000 || instruction == NOP || relaxed_macho {
            if table_setup || loaded {
                return None;
            }
            let second = word(instructions.next()?, address)?;
            let (destination, table_address) = if relaxed_macho {
                (register(instruction)?, adr(instruction, pc)?)
            } else if instruction == NOP {
                (register(second)?, adr(second, address)?)
            } else {
                let reg = register(instruction)?;
                if second & 0xffc0_0000 != 0x9100_0000
                    || register(second >> 5)? != reg
                    || register(second)? != reg
                {
                    return None;
                }
                let page = (pc & !0xfff).checked_add_signed(adr_immediate(instruction) * 4096)?;
                (reg, page.checked_add(u64::from((second >> 10) & 0xfff))?)
            };
            registers[destination] = Value::Table(table_address);
            table_setup = true;
            address = address.checked_add(4)?;
        } else if instruction & 0x9f00_0000 == 0x1000_0000 {
            if target_setup {
                return None;
            }
            registers[register(instruction)?] = Value::TargetBase(adr(instruction, pc)?);
            target_setup = true;
        } else if instruction & 0xffe0_ffe0 == 0x2a00_03e0 {
            // MOV Wd, Wn zeroes the high half of the physical register.
            if loaded || copied || registers[register(instruction >> 16)?] != Value::Selector {
                return None;
            }
            registers[register(instruction)?] = Value::ZeroExtendedSelector;
            copied = true;
        } else {
            let (encoding, uses_w) = match instruction & 0xffe0_fc00 {
                0x3860_4800 => (Encoding::Byte, true), // LDRB Wt, [Xn, Wm, UXTW]
                0x3860_6800 => (Encoding::Byte, false), // LDRB Wt, [Xn, Xm]
                0x7860_5800 => (Encoding::Half, true), // LDRH Wt, [Xn, Wm, UXTW #1]
                0x7860_7800 => (Encoding::Half, false), // LDRH Wt, [Xn, Xm, LSL #1]
                0xb8a0_7800 => (Encoding::Word, false), // LDRSW Xt, [Xn, Xm, LSL #2]
                _ => return None,
            };
            let Value::Table(table_address) = registers[register(instruction >> 5)?] else {
                return None;
            };
            let index = registers[register(instruction >> 16)?];
            let valid_index = matches!(
                (uses_w, index, copied),
                (true, Value::Selector, false) | (false, Value::ZeroExtendedSelector, true)
            );
            if loaded || !valid_index {
                return None;
            }
            registers[register(instruction)?] = Value::Row {
                table_address,
                encoding,
            };
            loaded = true;
        }
    }
    // ADD Xd, Xbase, Xrow with the row encoding's shift, followed by BR Xd.
    let add = word(add, address)?;
    let Value::TargetBase(target_base) = registers[register(add >> 5)?] else {
        return None;
    };
    let Value::Row {
        table_address,
        encoding,
    } = registers[register(add >> 16)?]
    else {
        return None;
    };
    let (width, add_opcode, encoding_name) = match encoding {
        Encoding::Byte => (1, 0x8b00_0800, "aarch64_pc_relative_u8_scaled4"),
        Encoding::Half => (2, 0x8b00_0800, "aarch64_pc_relative_u16_scaled4"),
        Encoding::Word => (4, 0x8b00_0000, "aarch64_pc_relative_i32"),
    };
    if add & 0xffe0_fc00 != add_opcode {
        return None;
    }
    let jump_address = address.checked_add(4)?;
    let jump = word(jump, jump_address)?;
    if jump & 0xffff_fc1f != 0xd61f_0000 || register(jump >> 5)? != register(add)? {
        return None;
    }
    let dispatch_end = jump_address.checked_add(4)?;
    let valid_destination = |address| {
        address % 4 == 0
            && !(guarded_start..dispatch_end).contains(&address)
            && image.is_executable_address(address)
    };
    if !valid_destination(default_address)
        || target_base % 4 != 0
        || table_address % width as u64 != 0
    {
        return None;
    }
    let (table_file_offset, bytes) = image
        .read_static_jump_table(table_address, count as usize * width)
        .ok()?;
    let mut entries = Vec::with_capacity(count as usize);
    for (index, row) in bytes.chunks_exact(width).enumerate() {
        let (offset, bytes) = match row {
            [low] => (i64::from(*low) * 4, format!("{low:02x}")),
            [low, high] => (
                i64::from(u16::from_le_bytes([*low, *high])) * 4,
                format!("{low:02x}{high:02x}"),
            ),
            [a, b, c, d] => (
                i64::from(i32::from_le_bytes([*a, *b, *c, *d])),
                format!("{a:02x}{b:02x}{c:02x}{d:02x}"),
            ),
            _ => return None,
        };
        let target_address = target_base.checked_add_signed(offset)?;
        if !valid_destination(target_address) {
            return None;
        }
        let row_offset = (index * width) as u64;
        entries.push(JumpTableEntry {
            index: index as u32,
            entry_address: table_address.checked_add(row_offset)?,
            file_offset: table_file_offset.checked_add(row_offset)?,
            bytes,
            target_address,
        });
    }

    Some(Dispatch {
        jump_address,
        protected_start: guarded_start.checked_add(4)?,
        compare_address,
        evidence: JumpTableEvidence {
            encoding: encoding_name.to_owned(),
            selector: format!("w{selector}"),
            guard_address,
            alternate_guard_address: None,
            extra_guard_addresses: Vec::new(),
            index_remap: None,
            selector_proof: None,
            reentry_guards: Vec::new(),
            default_address: Some(default_address),
            table_address,
            table_file_offset,
            target_base: Some(target_base),
            entries,
            assumptions: Vec::new(),
        },
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Value {
    Unknown,
    /// The W register holds the bounded selector; the X register's upper
    /// half is unknown.
    Selector,
    /// The whole X register holds the bounded selector.
    Selector64,
    ZeroExtendedSelector,
    AdrpPage(u64),
    Address(u64),
    Table(u64),
    TargetBase(u64),
    Row {
        table_address: u64,
        encoding: Encoding,
    },
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Encoding {
    Byte,
    Half,
    Word,
}

fn word(record: &InstructionRecord, address: u64) -> Option<u32> {
    if record.address != address
        || address % 4 != 0
        || record.size != 4
        || record.bytes.byte_len() != 4
    {
        return None;
    }
    Some(
        u32::from_str_radix(&record.bytes.as_str(), 16)
            .ok()?
            .swap_bytes(),
    )
}

fn register(bits: u32) -> Option<usize> {
    let reg = (bits & 31) as usize;
    (reg < 31).then_some(reg)
}

fn signed(bits: u32, width: u32) -> i64 {
    i64::from(((bits << (32 - width)) as i32) >> (32 - width))
}

fn adr_immediate(instruction: u32) -> i64 {
    signed(
        ((instruction >> 3) & 0x1f_fffc) | ((instruction >> 29) & 3),
        21,
    )
}

fn adr(instruction: u32, address: u64) -> Option<u64> {
    if instruction & 0x9f00_0000 != 0x1000_0000 {
        return None;
    }
    address.checked_add_signed(adr_immediate(instruction))
}

#[cfg(test)]
mod bounded_absolute_tests {
    use super::*;

    const ADDRESS: u64 = 0x1000_e0260;
    // Go 1.27.4, go/parser.(*resolver).Visit, arm64 Mach-O.
    const WORDS: [u32; 5] = [
        0xd346_2d4a,
        0xd000_0ae3,
        0x912b_0063,
        0xf86a_787b,
        0xd61f_0360,
    ];

    fn records(words: [u32; 5], address: u64) -> Vec<InstructionRecord> {
        words
            .into_iter()
            .enumerate()
            .map(|(index, word)| InstructionRecord {
                address: address + index as u64 * 4,
                size: 4,
                bytes: crate::analysis::RecordBytes::from_hex(&format!(
                    "{:08x}",
                    word.swap_bytes()
                ))
                .unwrap(),
                text: String::new(),
                flow: if index == 4 {
                    "indirect_branch".into()
                } else {
                    Default::default()
                },
                successors: smallvec::SmallVec::new(),
                thumb_it: None,
                jump_table: None,
                go_call: None,
                pe_import: None,
                xbe_kernel_import: None,
            })
            .collect()
    }

    #[test]
    fn accepts_observed_six_and_seven_bit_go_dispatches() {
        assert_eq!(
            bounded_absolute_suffix(&records(WORDS, ADDRESS), false),
            Some(BoundedAbsoluteSuffix {
                bounds_address: ADDRESS,
                selector: 10,
                count: 64,
                table_address: 0x1002_3eac0,
                jump_address: ADDRESS + 16,
            })
        );
        // go/printer.(*printer).expr1 uses all seven extracted selector bits.
        let address = 0x1000_f21cc;
        let words = [
            0xd34d_4ca5,
            0xb000_0a62,
            0x910d_8042,
            0xf865_785b,
            0xd61f_0360,
        ];
        assert_eq!(
            bounded_absolute_suffix(&records(words, address), false),
            Some(BoundedAbsoluteSuffix {
                bounds_address: address,
                selector: 5,
                count: 128,
                table_address: 0x1002_3f360,
                jump_address: address + 16,
            })
        );
    }

    #[test]
    fn rejects_unbounded_or_inconsistent_dispatch_inputs() {
        let reject = |index: usize, word: u32| {
            let mut words = WORDS;
            words[index] = word;
            assert_eq!(
                bounded_absolute_suffix(&records(words, ADDRESS), false),
                None
            );
        };
        reject(0, WORDS[0] & !(63 << 10) | (5 << 10)); // Wrapping UBFM.
        reject(0, WORDS[0] & !(63 << 10) | (13 << 10)); // 256 rows.
        reject(0, WORDS[0] | (31 << 5)); // The index is always zero.
        reject(0, WORDS[0] & !31 | 3); // ADRP overwrites the index.
        reject(2, WORDS[2] ^ 1); // ADD writes a different register.
        reject(3, WORDS[3] ^ (1 << 16)); // LDR uses a different index.
        reject(3, WORDS[3] ^ (1 << 12)); // Unscaled register offset.
        reject(4, WORDS[4] ^ (1 << 5)); // BR uses a different pointer.
        let mut gap = records(WORDS, ADDRESS);
        gap[2].address += 4;
        assert_eq!(bounded_absolute_suffix(&gap, false), None);
    }

    #[test]
    fn accepts_observed_low_masked_go_dispatches_under_current_profile() {
        // go/ast.(*Object).Pos and go/printer.getLastComment on arm64 Mach-O.
        let cases = [
            (
                0x1000_c72b0,
                [
                    0x9240_0cc6,
                    0xd000_0ba0,
                    0x9137_8000,
                    0xf866_781b,
                    0xd61f_0360,
                ],
                6,
                16,
                0x1002_3dde0,
            ),
            (
                0x1000_fb378,
                [
                    0x9240_0842,
                    0xd000_0a03,
                    0x9111_0063,
                    0xf862_787b,
                    0xd61f_0360,
                ],
                2,
                8,
                0x1002_3d440,
            ),
        ];
        for (address, words, selector, count, table_address) in cases {
            let records = records(words, address);
            assert_eq!(bounded_absolute_suffix(&records, false), None);
            assert_eq!(
                bounded_absolute_suffix(&records, true),
                Some(BoundedAbsoluteSuffix {
                    bounds_address: address,
                    selector,
                    count,
                    table_address,
                    jump_address: address + 16,
                })
            );
        }
    }

    #[test]
    fn rejects_masks_or_operands_without_a_bounded_low_bit_domain() {
        let address = 0x1000_c72b0;
        let words = [
            0x9240_0cc6,
            0xd000_0ba0,
            0x9137_8000,
            0xf866_781b,
            0xd61f_0360,
        ];
        let bound = words[0];
        for invalid in [
            bound | (1 << 16),               // A rotated mask includes the top bit.
            bound & !(1 << 22),              // A replicated mask sets bits in both halves.
            bound & !(1 << 31 | 1 << 22),    // AND Wd, Wn.
            bound | (1 << 29),               // ORR retains unbounded source bits.
            bound & !(63 << 10) | (7 << 10), // 256 rows.
            bound | (31 << 5),               // XZR admits only one possible index.
            bound | 31,                      // Writes SP rather than the index.
            bound ^ 1,                       // Writes a different register.
        ] {
            let mut candidate = words;
            candidate[0] = invalid;
            assert_eq!(
                bounded_absolute_suffix(&records(candidate, address), true),
                None
            );
        }
    }
}

#[cfg(test)]
mod block_lookup_tests {
    use super::*;

    fn block(start: u64, tag: u64) -> Block {
        Block {
            start,
            instructions: Vec::new(),
            successors: smallvec::smallvec![tag],
        }
    }

    /// P2-L2: the indexed lookup returns exactly what the linear find did,
    /// first block for a repeated start included, sorted or not.
    #[test]
    fn block_lookup_matches_linear_find() {
        let sorted = vec![
            block(0x10, 0),
            block(0x20, 1),
            block(0x20, 2),
            block(0x40, 3),
        ];
        let unsorted = vec![
            block(0x40, 0),
            block(0x10, 1),
            block(0x20, 2),
            block(0x10, 3),
        ];
        for blocks in [&sorted, &unsorted] {
            let lookup = BlockLookup::new(blocks);
            for start in [0, 0x10, 0x18, 0x20, 0x40, 0x50] {
                let linear = blocks.iter().find(|block| block.start == start);
                assert_eq!(
                    lookup.at(start).map(|block| block.successors[0]),
                    linear.map(|block| block.successors[0]),
                    "start {start:#x}"
                );
            }
        }
        assert!(matches!(BlockLookup::new(&sorted), BlockLookup::Sorted(_)));
        assert!(matches!(BlockLookup::new(&unsorted), BlockLookup::Map(_)));
    }
}

#[cfg(test)]
mod gcc_signed_dispatch_tests {
    use std::path::Path;
    use std::sync::Arc;

    use super::*;
    use crate::analysis::{Limits, analyze_function};

    /// Build a minimal two-segment little-endian ELF64 AArch64 image with
    /// executable code at `0x4000` and read-only table data at `0x5000`.
    fn synthetic_aarch64_elf(code_words: &[u32], rodata: &[u8]) -> Image {
        let mut bytes = vec![0u8; 0x3000];
        // ELF64 header (e_machine = EM_AARCH64 = 183).
        bytes[0..4].copy_from_slice(b"\x7fELF");
        bytes[4] = 2;
        bytes[5] = 1;
        bytes[6] = 1;
        bytes[16..18].copy_from_slice(&3u16.to_le_bytes()); // ET_DYN
        bytes[18..20].copy_from_slice(&183u16.to_le_bytes()); // EM_AARCH64
        bytes[20..24].copy_from_slice(&1u32.to_le_bytes());
        bytes[24..32].copy_from_slice(&0x4000u64.to_le_bytes());
        bytes[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
        bytes[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
        bytes[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
        bytes[56..58].copy_from_slice(&2u16.to_le_bytes()); // e_phnum

        let write_phdr = |buf: &mut [u8], idx: usize, flags: u32, off: u64, vaddr: u64, sz: u64| {
            let base = 64 + idx * 56;
            buf[base..base + 4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
            buf[base + 4..base + 8].copy_from_slice(&flags.to_le_bytes());
            buf[base + 8..base + 16].copy_from_slice(&off.to_le_bytes());
            buf[base + 16..base + 24].copy_from_slice(&vaddr.to_le_bytes());
            buf[base + 24..base + 32].copy_from_slice(&vaddr.to_le_bytes());
            buf[base + 32..base + 40].copy_from_slice(&sz.to_le_bytes());
            buf[base + 40..base + 48].copy_from_slice(&sz.to_le_bytes());
            buf[base + 48..base + 56].copy_from_slice(&0x1000u64.to_le_bytes());
        };
        write_phdr(&mut bytes, 0, 5, 0x1000, 0x4000, 0x1000); // R-X
        write_phdr(&mut bytes, 1, 4, 0x2000, 0x5000, 0x1000); // R--

        for (i, &w) in code_words.iter().enumerate() {
            let off = 0x1000 + i * 4;
            bytes[off..off + 4].copy_from_slice(&w.to_le_bytes());
        }
        bytes[0x2000..0x2000 + rodata.len()].copy_from_slice(rodata);

        Image::open_snapshot_bytes(Path::new("gcc_jt_aarch64.elf"), Arc::from(bytes))
            .expect("open elf")
    }

    const TEST_LIMITS: Limits = Limits {
        max_instructions: 64,
        max_blocks: 32,
    };

    #[test]
    fn recovers_gcc_bls_ldrb_sxtb_and_hoisted_adrp_signed_tables() {
        // Code layout at 0x4000 (mirrors GCC sqlite3VdbeSerialGet + hoisted ADRP):
        // 0x4000: adrp x3, 0x5000           (hoisted before CMP + B.LS)
        // 0x4004: cmp  w1, #2
        // 0x4008: b.ls 0x4014               (taken = dispatch, fallthrough = default 0x400c)
        // 0x400c: ret                       (default)
        // 0x4010: ret                       (negative signed offset target: base 0x4028 + (-6)*4)
        // 0x4014: add  x3, x3, #0x0         (completes hoisted ADRP -> 0x5000)
        // 0x4018: ldrb w3, [x3, w1, uxtw]
        // 0x401c: adr  x4, 0x4028
        // 0x4020: add  x3, x4, w3, sxtb #2
        // 0x4024: br   x3
        // 0x4028: ret                       (offset 0 -> 0x4028)
        // 0x402c: ret                       (offset +1 -> 0x402c)
        let code = [
            0x9000_0003u32 | (1 << 29), // adrp x3, +1 page (0x4000 -> 0x5000)
            0x7100_083f,                // cmp w1, #2
            0x5400_0069,                // b.ls +12 (0x4008 -> 0x4014)
            0xd65f_03c0,                // ret (0x400c)
            0xd65f_03c0,                // ret (0x4010)
            0x9100_0063,                // add x3, x3, #0
            0x3861_4863,                // ldrb w3, [x3, w1, uxtw]
            0x1000_0064,                // adr x4, +12 (0x401c -> 0x4028)
            0x8b23_8883,                // add x3, x4, w3, sxtb #2
            0xd61f_0060,                // br x3
            0xd65f_03c0,                // ret (0x4028)
            0xd65f_03c0,                // ret (0x402c)
        ];
        // Signed byte table: [0, 1, -6] -> [0x4028, 0x402c, 0x4010].
        let rodata = [0u8, 1u8, (-6i8) as u8];
        let image = synthetic_aarch64_elf(&code, &rodata);
        let graph = analyze_function(&image, 0x4000, TEST_LIMITS).expect("analyze");
        assert_eq!(graph.status, crate::analysis::AnalysisStatus::Complete);
        let jt = graph
            .blocks
            .iter()
            .flat_map(|b| &b.instructions)
            .find_map(|i| i.jump_table.as_ref())
            .expect("recovered jump table");
        assert_eq!(jt.encoding, "aarch64_pc_relative_i8_scaled4");
        assert_eq!(jt.default_address, Some(0x400c));
        let targets: Vec<u64> = jt.entries.iter().map(|e| e.target_address).collect();
        assert_eq!(targets, vec![0x4028, 0x402c, 0x4010]);
    }

    #[test]
    fn recovers_gcc_ldrsh_sxth_signed_halfword_table() {
        // 0x4000: cmp  w1, #2
        // 0x4004: b.hi 0x4020               (default = 0x4020, fallthrough = dispatch 0x4008)
        // 0x4008: adrp x3, 0x5000
        // 0x400c: add  x3, x3, #0x0
        // 0x4010: ldrsh x3, [x3, w1, uxtw #1]
        // 0x4014: adr  x4, 0x4024
        // 0x4018: add  x3, x4, x3, lsl #2
        // 0x401c: br   x3
        // 0x4020: ret                       (default & entry 2 via offset -1)
        // 0x4024: ret                       (entry 0 via offset 0)
        // 0x4028: ret                       (entry 1 via offset +1)
        let code = [
            0x7100_083f,                // cmp w1, #2
            0x5400_00e8,                // b.hi +28 (0x4004 -> 0x4020)
            0x9000_0003u32 | (1 << 29), // adrp x3, 0x5000
            0x9100_0063,                // add x3, x3, #0
            0x78a1_5863,                // ldrsh x3, [x3, w1, uxtw #1]
            0x1000_0084,                // adr x4, +16 (0x4014 -> 0x4024)
            0x8b03_0883,                // add x3, x4, x3, lsl #2
            0xd61f_0060,                // br x3
            0xd65f_03c0,                // ret (0x4020)
            0xd65f_03c0,                // ret (0x4024)
            0xd65f_03c0,                // ret (0x4028)
        ];
        let mut rodata = Vec::new();
        for v in [0i16, 1i16, -1i16] {
            rodata.extend_from_slice(&v.to_le_bytes());
        }
        let image = synthetic_aarch64_elf(&code, &rodata);
        let graph = analyze_function(&image, 0x4000, TEST_LIMITS).expect("analyze");
        assert_eq!(graph.status, crate::analysis::AnalysisStatus::Complete);
        let jt = graph
            .blocks
            .iter()
            .flat_map(|b| &b.instructions)
            .find_map(|i| i.jump_table.as_ref())
            .expect("recovered jump table");
        assert_eq!(jt.encoding, "aarch64_pc_relative_i16_scaled4");
        let targets: Vec<u64> = jt.entries.iter().map(|e| e.target_address).collect();
        assert_eq!(targets, vec![0x4024, 0x4028, 0x4020]);
    }

    #[test]
    fn rejects_dispatch_when_computed_target_is_overwritten_before_br() {
        // Regression for I14: after `add x3, x4, x3, lsl #2` sets `computed`,
        // an intervening `adr x3, 0x4028` overwrites x3 before `br x3`.
        // `infer_general` MUST NOT attribute `br x3` to the old jump table.
        let code = [
            0x7100_083f,                // cmp w1, #2
            0x5400_0108,                // b.hi +32 (0x4004 -> 0x4024)
            0x9000_0003u32 | (1 << 29), // adrp x3, 0x5000
            0x9100_0063,                // add x3, x3, #0
            0x78a1_5863,                // ldrsh x3, [x3, w1, uxtw #1]
            0x1000_00a4,                // adr x4, +20 (0x4014 -> 0x4028)
            0x8b03_0883,                // add x3, x4, x3, lsl #2
            0x1000_0063,                // adr x3, +12 (0x401c -> 0x4028) overwrites x3!
            0xd61f_0060,                // br x3
            0xd65f_03c0,                // ret (0x4024)
            0xd65f_03c0,                // ret (0x4028)
            0xd65f_03c0,                // ret (0x402c)
        ];
        let mut rodata = Vec::new();
        for v in [0i16, 1i16, -1i16] {
            rodata.extend_from_slice(&v.to_le_bytes());
        }
        let image = synthetic_aarch64_elf(&code, &rodata);
        let graph = analyze_function(&image, 0x4000, TEST_LIMITS).expect("analyze");
        assert!(
            graph
                .blocks
                .iter()
                .flat_map(|b| &b.instructions)
                .all(|i| i.jump_table.is_none()),
            "overwritten target register must invalidate jump table recovery"
        );

        // Regression for I16: when `loaded` resides in `selector` (`x1`) and a
        // subsequent `cmp x1, #2; csel x1, x1, xzr, ls` overwrites `x1` before
        // `br x1`, `infer_general` must invalidate `loaded` and return None.
        let code_csel = [
            0xf100_083f,                // cmp x1, #2
            0x5400_0128,                // b.hi +36
            0x9000_0003u32 | (1 << 29), // adrp x3, 0x5000
            0x9100_0063,                // add x3, x3, #0
            0xf861_7861,                // ldr x1, [x3, x1, lsl #3] -> loaded into selector x1!
            0xf100_083f,                // cmp x1, #2
            0x9a9f_9021,                // csel x1, x1, xzr, ls -> overwrites loaded x1!
            0xd61f_0020,                // br x1
            0xd65f_03c0,                // ret
        ];
        let mut rodata64 = Vec::new();
        for target in [0x4020u64, 0x4020, 0x4020] {
            rodata64.extend_from_slice(&target.to_le_bytes());
        }
        let image_csel = synthetic_aarch64_elf(&code_csel, &rodata64);
        let graph_csel = analyze_function(&image_csel, 0x4000, TEST_LIMITS).expect("analyze");
        assert!(
            graph_csel
                .blocks
                .iter()
                .flat_map(|b| &b.instructions)
                .all(|i| i.jump_table.is_none()),
            "CMP; CSEL overwriting loaded register must invalidate jump table recovery"
        );
    }
}
