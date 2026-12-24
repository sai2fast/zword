//! Switch tables of 32-bit PE code:
//!
//! ```text
//! cmp   eax, N
//! ja    default
//! movzx eax, byte ptr [eax + rows]    ; MSVC, when cases share code
//! jmp   dword ptr [eax*4 + table]
//! ```
//!
//! `and eax, N` in front of the jump bounds the table the same way.

use iced_x86::{Code, Instruction, InstructionInfoFactory, OpAccess, OpKind, Register};

use super::{Dispatch, IndexRemapEvidence, JumpTableEntry, JumpTableEvidence, record_bytes};
use crate::analysis::{Block, FunctionGraph, InstructionRecord, hex};
use crate::image::Image;

const MAX_ENTRIES: u32 = 512;
const ENTRY_BYTES: u64 = 4;

pub(super) fn infer_all(image: &Image, graph: &FunctionGraph) -> Vec<Dispatch> {
    graph
        .blocks
        .iter()
        .filter_map(|block| infer(image, graph, block))
        .collect()
}

/// What bounds the selector of a table.
struct Bound {
    /// The first instruction no destination may follow into.
    start: u64,
    /// The guard, or the mask.
    address: u64,
    highest: u32,
    default: Option<u64>,
}

fn infer(image: &Image, graph: &FunctionGraph, block: &Block) -> Option<Dispatch> {
    let (last, setup) = block.instructions.split_last()?;
    let jump = decode(last)?;
    if jump.code() != Code::Jmp_rm32
        || jump.op0_kind() != OpKind::Memory
        || jump.memory_base() != Register::None
        || jump.memory_index() == Register::None
        || jump.memory_index_scale() != ENTRY_BYTES as u32
    {
        return None;
    }
    let mut factory = InstructionInfoFactory::new();
    let mut selector = jump.memory_index();
    let mut remap = None;
    let mut bound = None;
    for record in setup.iter().rev() {
        let instruction = decode(record)?;
        let writes = factory
            .info(&instruction)
            .used_registers()
            .iter()
            .any(|used| {
                used.register().full_register32() == selector.full_register32()
                    && !matches!(used.access(), OpAccess::Read | OpAccess::CondRead)
            });
        if !writes {
            continue;
        }
        match instruction.code() {
            Code::Movzx_r32_rm8
                if remap.is_none()
                    && instruction.op1_kind() == OpKind::Memory
                    && instruction.memory_index() == Register::None
                    && instruction.memory_base().is_gpr32() =>
            {
                remap = Some(instruction.memory_displacement64());
                selector = instruction.memory_base();
            }
            Code::Movzx_r32_rm8 if instruction.op1_kind() == OpKind::Register => {
                selector = instruction.op1_register();
            }
            Code::And_rm32_imm8 | Code::And_rm32_imm32 | Code::And_EAX_imm32
                if instruction.op0_register() == selector =>
            {
                let highest = instruction.immediate(1) as u32;
                bound = highest.wrapping_add(1).is_power_of_two().then_some(Bound {
                    start: instruction.ip(),
                    address: instruction.ip(),
                    highest,
                    default: None,
                });
                break;
            }
            _ => return None,
        }
    }
    let bound = match bound {
        Some(bound) => bound,
        None => guard(graph, block.start, selector)?,
    };
    let count = bound
        .highest
        .checked_add(1)
        .filter(|count| (2..=MAX_ENTRIES).contains(count))?;
    let end = jump.next_ip();
    let table_address = jump.memory_displacement64();
    let rows = match remap {
        Some(address) => Some(image.read_pe32_constant(address, count as usize)?),
        None => None,
    };
    let slot = |index: u32| match &rows {
        Some((_, rows)) => u32::from(rows[index as usize]),
        None => index,
    };
    let slots = (0..count).map(slot).max()? + 1;
    let (table_file_offset, table) =
        image.read_pe32_constant(table_address, slots as usize * ENTRY_BYTES as usize)?;
    let is_destination = |address: u64| {
        !(bound.start..end).contains(&address)
            && !(table_address..table_address + table.len() as u64).contains(&address)
            && image.is_executable_address(address)
    };
    if bound
        .default
        .is_some_and(|address| !is_destination(address))
    {
        return None;
    }
    let entries = (0..count)
        .map(|index| {
            let offset = u64::from(slot(index)) * ENTRY_BYTES;
            let row = &table[offset as usize..][..ENTRY_BYTES as usize];
            let target_address = u64::from(u32::from_le_bytes(row.try_into().ok()?));
            is_destination(target_address).then(|| JumpTableEntry {
                index,
                entry_address: table_address + offset,
                file_offset: table_file_offset + offset,
                bytes: hex(row),
                target_address,
            })
        })
        .collect::<Option<Vec<_>>>()?;
    Some(Dispatch {
        jump_address: jump.ip(),
        protected_start: bound.start + 1,
        compare_address: bound.start,
        evidence: JumpTableEvidence {
            encoding: "x86_32_absolute_u32".to_owned(),
            selector: format!("{selector:?}").to_ascii_lowercase(),
            guard_address: bound.address,
            alternate_guard_address: None,
            reentry_guards: Vec::new(),
            default_address: bound.default,
            table_address,
            table_file_offset,
            target_base: None,
            index_remap: remap
                .zip(rows)
                .map(|(address, (file_offset, rows))| IndexRemapEvidence {
                    address,
                    file_offset,
                    bytes: hex(&rows),
                }),
            selector_proof: None,
            entries,
            assumptions: Vec::new(),
        },
    })
}

/// The `cmp selector, N; ja` that falls through to `dispatch`.
fn guard(graph: &FunctionGraph, dispatch: u64, selector: Register) -> Option<Bound> {
    let at = graph
        .blocks
        .partition_point(|block| block.start < dispatch)
        .checked_sub(1)?;
    let [.., compare, branch] = graph.blocks[at].instructions.as_slice() else {
        return None;
    };
    let compare = decode(compare)?;
    let branch = decode(branch)?;
    if !matches!(branch.code(), Code::Ja_rel8_32 | Code::Ja_rel32_32)
        || branch.next_ip() != dispatch
        || !matches!(
            compare.code(),
            Code::Cmp_rm32_imm8
                | Code::Cmp_rm32_imm32
                | Code::Cmp_EAX_imm32
                | Code::Cmp_rm8_imm8
                | Code::Cmp_AL_imm8
        )
        || compare.op0_kind() != OpKind::Register
        || compare.op0_register() != selector
    {
        return None;
    }
    let highest = if selector.is_gpr8() {
        u32::from(compare.immediate(1) as u8)
    } else {
        compare.immediate(1) as u32
    };
    Some(Bound {
        start: compare.ip(),
        address: branch.ip(),
        highest,
        default: Some(branch.near_branch_target()),
    })
}

fn decode(record: &InstructionRecord) -> Option<Instruction> {
    let (bytes, size) = record_bytes(record)?;
    let instruction = crate::analysis::decode_x86(32, &bytes[..size], record.address);
    (!instruction.is_invalid() && instruction.len() == size).then_some(instruction)
}
