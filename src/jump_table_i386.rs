//! The `case` tables of 32-bit Delphi images.
//!
//! Delphi compiles a dense `case` to a bounds check, an optional byte map and
//! an indirect jump, with the tables in the code right behind the jump:
//!
//! ```text
//! cmp eax, N          cmp eax, N
//! ja  default         ja  default
//! jmp [eax*4 + T]     mov al, [eax + M]
//! T:  dd ...          jmp [eax*4 + T]
//!                     M:  db ...
//!                     T:  dd ...
//! ```
//!
//! The rows are absolute addresses. An image loaded away from its preferred
//! base has them relocated together with the code, so they are read as they
//! stand in the file. That the tables start where the jump ends is required:
//! it is what the compiler emits, and nothing else explains a row there.

use iced_x86::{Code, Instruction, OpKind, Register};

use super::{Dispatch, IndexRemapEvidence, JumpTableEntry, JumpTableEvidence};
use crate::analysis::{FunctionGraph, InstructionRecord};
use crate::image::Image;

pub(crate) const ENCODING: &str = "i386_delphi_absolute";

/// A byte map can reach no more rows, and no larger table was seen.
const MAX_ROWS: u32 = 256;
const ROW_BYTES: u64 = 4;

pub(crate) fn infer_all(image: &Image, graph: &FunctionGraph) -> Vec<Dispatch> {
    graph
        .blocks
        .iter()
        .filter_map(|block| {
            let [.., compare, branch] = block.instructions.as_slice() else {
                return None;
            };
            infer(
                graph,
                compare,
                branch,
                &|address| image.is_executable_address(address),
                &|address, len| {
                    let read = image.read_code_evidence(address, len).ok()?;
                    (read.bytes.len() == len).then_some((read.file_offset, read.bytes))
                },
            )
        })
        .collect()
}

/// The dispatch guarded by `compare` and `branch`. `read` gives the file
/// offset and all of the bytes at an address.
fn infer(
    graph: &FunctionGraph,
    compare: &InstructionRecord,
    branch: &InstructionRecord,
    executable: &dyn Fn(u64) -> bool,
    read: &dyn Fn(u64, usize) -> Option<(u64, Vec<u8>)>,
) -> Option<Dispatch> {
    let compare = decode(compare)?;
    let branch = decode(branch)?;
    if !matches!(
        compare.code(),
        Code::Cmp_rm32_imm8 | Code::Cmp_rm32_imm32 | Code::Cmp_EAX_imm32
    ) || compare.op0_kind() != OpKind::Register
        || !matches!(branch.code(), Code::Ja_rel8_32 | Code::Ja_rel32_32)
        || compare.next_ip() != branch.ip()
    {
        return None;
    }
    let selector = compare.op0_register();
    let rows = (compare.immediate(1) as u32)
        .checked_add(1)
        .filter(|rows| *rows <= MAX_ROWS)?;
    let block = graph
        .blocks
        .iter()
        .find(|block| block.start == branch.next_ip())?;
    let (map, jump) = match block.instructions.as_slice() {
        [jump] => (None, decode(jump)?),
        [map, jump] => (Some(decode(map)?), decode(jump)?),
        _ => return None,
    };
    if jump.code() != Code::Jmp_rm32
        || jump.op0_kind() != OpKind::Memory
        || jump.memory_base() != Register::None
        || jump.memory_index() != selector
        || jump.memory_index_scale() != ROW_BYTES as u32
        || jump.has_segment_prefix()
    {
        return None;
    }
    let behind = jump.next_ip();
    let table = u64::from(jump.memory_displacement32());
    let (row_of, remap) = match map {
        None => {
            if table != behind {
                return None;
            }
            ((0..rows).collect::<Vec<u32>>(), None)
        }
        Some(map) => {
            // The selector is at most 255 here, so writing its low byte
            // replaces it whole.
            if !matches!(map.code(), Code::Mov_r8_rm8 | Code::Mov_AL_moffs8)
                || map.op1_kind() != OpKind::Memory
                || map.op0_register().full_register32() != selector
                || !matches!(
                    map.op0_register(),
                    Register::AL | Register::CL | Register::DL | Register::BL
                )
                || map.memory_base() != selector
                || map.memory_index() != Register::None
                || map.has_segment_prefix()
                || map.next_ip() != jump.ip()
                || u64::from(map.memory_displacement32()) != behind
                || table < behind.checked_add(u64::from(rows))?
            {
                return None;
            }
            let (file_offset, bytes) = read(behind, rows as usize)?;
            // The rows start right behind the map, which the compiler may
            // pad to a word: the map names every row up to the last one.
            if table >= behind + u64::from(rows) + ROW_BYTES {
                return None;
            }
            (
                bytes.iter().map(|&row| u32::from(row)).collect(),
                Some(IndexRemapEvidence {
                    address: behind,
                    file_offset,
                    bytes: bytes.iter().map(|byte| format!("{byte:02x}")).collect(),
                }),
            )
        }
    };
    let last = *row_of.iter().max()?;
    let (table_file_offset, bytes) = read(table, (last as usize + 1) * ROW_BYTES as usize)?;
    let tables_end = table.checked_add((u64::from(last) + 1) * ROW_BYTES)?;
    let lands = |address: u64| {
        !(compare.ip()..behind).contains(&address)
            && !(behind..tables_end).contains(&address)
            && executable(address)
    };
    let default_address = branch.near_branch_target();
    if !lands(default_address) {
        return None;
    }
    let mut entries = Vec::with_capacity(row_of.len());
    for (index, row) in (0u32..).zip(row_of) {
        let offset = u64::from(row) * ROW_BYTES;
        let bytes: [u8; 4] = bytes
            .get(offset as usize..offset as usize + 4)?
            .try_into()
            .ok()?;
        let target_address = u64::from(u32::from_le_bytes(bytes));
        if !lands(target_address) {
            return None;
        }
        entries.push(JumpTableEntry {
            index,
            entry_address: table + offset,
            file_offset: table_file_offset.checked_add(offset)?,
            bytes: format!("{:08x}", u32::from_be_bytes(bytes)),
            target_address,
        });
    }
    Some(Dispatch {
        jump_address: jump.ip(),
        protected_start: compare.ip().checked_add(1)?,
        compare_address: compare.ip(),
        evidence: JumpTableEvidence {
            encoding: ENCODING.to_owned(),
            selector: format!("{selector:?}").to_ascii_lowercase(),
            guard_address: branch.ip(),
            alternate_guard_address: None,
            reentry_guards: Vec::new(),
            default_address: Some(default_address),
            table_address: table,
            table_file_offset,
            target_base: None,
            index_remap: remap,
            selector_proof: None,
            entries,
            assumptions: Vec::new(),
        },
    })
}

fn decode(record: &InstructionRecord) -> Option<Instruction> {
    let bytes = record.bytes.as_slice();
    let instruction = crate::analysis::decode_x86(32, bytes, record.address);
    (!instruction.is_invalid() && instruction.len() == bytes.len()).then_some(instruction)
}

#[cfg(test)]
#[path = "jump_table_i386_tests.rs"]
mod tests;
