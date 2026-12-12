use iced_x86::{
    Code, Decoder, DecoderOptions, Instruction, InstructionInfoFactory, OpAccess, OpKind, Register,
};
use serde::{Deserialize, Serialize};

use crate::analysis::{FunctionGraph, InstructionRecord};
use crate::image::Image;

const MAX_ENTRIES: u32 = 128;
const ENTRY_BYTES: usize = 4;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JumpTableEvidence {
    pub encoding: String,
    pub selector: String,
    /// The conditional guard branch, or the selector extraction instruction
    /// when the table covers its entire output range.
    pub guard_address: u64,
    /// A second conditional guard whose in-range edge enters the same dispatch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub alternate_guard_address: Option<u64>,
    /// Further conditional guards (third and beyond) whose in-range edges enter
    /// the same dispatch block with a proved bound <= the table's row count.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_guard_addresses: Vec<u64>,
    /// Other bounds checks and the exact edges that enter the same setup.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reentry_guards: Vec<ReentryGuardEvidence>,
    /// Out-of-range branch of a conditional guard. An extracted selector
    /// admits exactly the recorded rows and has no out-of-range branch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_address: Option<u64>,
    pub table_address: u64,
    pub table_file_offset: u64,
    /// Base of the encoded destinations when it differs from the table address.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_base: Option<u64>,
    /// Original bytes of the optional selector-to-row map.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub index_remap: Option<IndexRemapEvidence>,
    /// Additional bounded selector facts recovered from the original instruction stream.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selector_proof: Option<SelectorProof>,
    pub entries: Vec<JumpTableEntry>,
    /// What the recovery takes for granted beyond the bytes it cites, such
    /// as a register a call is assumed to preserve under the image's
    /// calling convention. Empty for a table proved from its bytes alone.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub assumptions: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexRemapEvidence {
    pub address: u64,
    pub file_offset: u64,
    pub bytes: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SelectorProof {
    RegisterBound {
        compare_address: u64,
        bound_register: String,
        upper_bound: u32,
        definition_addresses: Vec<u64>,
    },
    RoundedUnsigned {
        compare_address: u64,
        source: String,
        input_upper_bound: u64,
        addend: u64,
        #[serde(with = "rounded_mask")]
        mask: u64,
        shift: u8,
        calculation_addresses: Vec<u64>,
    },
}

mod rounded_mask {
    use serde::{Deserialize, Deserializer, Serializer, de};

    pub(super) fn serialize<S: Serializer>(bits: &u64, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&format!("0x{bits:016x}"))
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<u64, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Mask {
            Hex(String),
            Integer(u64),
        }
        match Mask::deserialize(deserializer)? {
            Mask::Hex(text) => text
                .strip_prefix("0x")
                .and_then(|digits| u64::from_str_radix(digits, 16).ok())
                .ok_or_else(|| de::Error::custom("invalid rounded selector mask")),
            Mask::Integer(bits) => Ok(bits),
        }
    }
}

/// How the rows of an unguarded table (`jump_table_unguarded`) are counted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum UnguardedRows {
    /// While each destination stays inside the function's declared extent,
    /// up to another table the function addresses (every profile before
    /// ELF x86-64 sweep v150).
    Extent,
    /// On ELF x86-64 under `AnalysisProfile::Current` (sweep v150), as
    /// `Extent` does, with two more rules: a selector the setup masks with
    /// `and` to a 32- or 64-bit register admits at most the mask plus one
    /// rows, which bounds the table without assumption when all of them are
    /// read; and reading stops at the first row whose destination lies
    /// inside an instruction the function's graph decodes.
    Proved,
    /// On ELF x86-64 under `AnalysisProfile::Current` (sweep v151), as
    /// `Proved` does, with bounds for the rows of a table no mask bounds:
    /// they stop at the next table the image's code addresses (any
    /// RIP-relative `lea` target, [`crate::image::Image::code_lea_targets`]);
    /// a destination outside the function's extent is a case when it lies
    /// in a part of the function (an instruction its graph decodes, or a
    /// range the unwind table describes as entered in another function's
    /// frame, a GCC `.cold` part), and ends the rows when it is not code;
    /// and a table whose rows end any other way (a destination in other
    /// code, inside an instruction, or after the most rows read) keeps
    /// an assumption starting with [`UNBOUNDED_ROWS`], under which its
    /// switch is not exhaustive.
    Bounded,
    /// ELF v155. Only a fully read selector range proves completeness.
    /// A code reference can stop a speculative scan, never a masked one.
    Strict,
}

/// How the assumption of an unguarded table whose rows no bound ends
/// starts (`UnguardedRows::Bounded`): its rows may be too many or too few,
/// so its switch is never taken as exhaustive.
pub(crate) const UNBOUNDED_ROWS: &str = "no guard bounds the selector and nothing bounds its rows";

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum PeSwitchProfile {
    Original,
    Reentry,
    Remapped,
    Bounds,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JumpTableEntry {
    pub index: u32,
    pub entry_address: u64,
    pub file_offset: u64,
    pub bytes: String,
    pub target_address: u64,
}

pub(crate) struct Dispatch {
    pub jump_address: u64,
    pub protected_start: u64,
    /// Address of the instruction establishing the bound. Control may fall from it into the
    /// protected range, and from nowhere else outside that range.
    pub compare_address: u64,
    pub evidence: JumpTableEvidence,
}

pub(crate) fn infer(image: &Image, graph: &FunctionGraph) -> Option<Dispatch> {
    if !matches!(image.info.format.as_str(), "elf" | "pe") || image.info.architecture != "x86_64" {
        return None;
    }
    let entry_block = graph
        .blocks
        .iter()
        .find(|block| block.start == graph.entry)?;
    let first_record = entry_block.instructions.first()?;
    if first_record.address != graph.entry {
        return None;
    }
    let mut guard_records = entry_block.instructions.as_slice();
    let compare_address = if first_record.bytes == "f30f1efa" && first_record.size == 4 {
        guard_records = &guard_records[1..];
        graph.entry.checked_add(4)?
    } else {
        graph.entry
    };
    let [compare_record, branch_record] = guard_records else {
        return None;
    };
    infer_guarded(
        image,
        graph,
        &[],
        compare_record,
        branch_record,
        compare_address,
        graph.entry,
        false,
    )
}

/// Every guarded dispatch in the function: any block that ends in the bounds
/// comparison and its branch, followed by the dispatch sequence. The caller
/// verifies that nothing reaches the dispatch except through its guard.
///
/// Besides the sequence [`infer`] accepts, the forms GCC and Clang emit in
/// distribution binaries are recognised here:
///
/// * the indirect jump carries the CET `notrack` prefix (`3E FF /4`), which
///   changes indirect-branch tracking and not the target;
/// * the comparison is on a byte register and the index is its
///   zero-extension (`cmp al, N` ... `movzx eax, al`);
/// * the index is the compared register itself, with no copy, when the
///   guard's block shows that its upper half is zero: the last write to the
///   register before the comparison has the 32-bit register as its
///   destination, which in 64-bit mode clears bits 63:32 (Intel SDM volume
///   1, section 3.4.1.1).
///
/// `unoptimized` admits the dispatch sequences GCC emits without
/// optimization as well (see `jump_table_general`); only one-function
/// commands on ELF x86-64 ask for them, so the graphs of saved sweeps keep
/// the tables they were made with.
pub(crate) fn infer_all(
    image: &Image,
    graph: &FunctionGraph,
    allow_prospero: bool,
    pe_profile: PeSwitchProfile,
    unguarded_rows: UnguardedRows,
    pe_unwind: crate::image::PeUnwindRule,
    unoptimized: bool,
) -> Vec<Dispatch> {
    if !matches!(image.info.format.as_str(), "elf" | "pe") || image.info.architecture != "x86_64" {
        return Vec::new();
    }
    let prospero = allow_prospero && image.is_sectionless_prospero_elf();
    let allow_unguarded = pe_profile == PeSwitchProfile::Bounds;
    let pe_profile = if prospero {
        PeSwitchProfile::Original
    } else {
        pe_profile
    };
    let mut facts = None;
    // The whole-function maps of the bounds proof, built once for every
    // guard candidate of this graph (P2-M7).
    let mut bounds_maps = None;
    let mut dispatches: Vec<Dispatch> = graph
        .blocks
        .iter()
        .filter_map(|block| {
            let [before @ .., compare, branch] = block.instructions.as_slice() else {
                return None;
            };
            if !prospero
                && let Some(dispatch) = infer_guarded(
                    image,
                    graph,
                    before,
                    compare,
                    branch,
                    compare.address,
                    compare.address,
                    true,
                )
            {
                return Some(dispatch);
            }
            let facts = facts
                .get_or_insert_with(|| general::Facts::compute(image, graph, prospero, pe_profile));
            general::infer(
                image,
                graph,
                facts,
                block,
                prospero,
                pe_profile,
                unoptimized,
            )
            .or_else(|| {
                if pe_profile == PeSwitchProfile::Bounds {
                    bounds::infer(image, graph, block, &mut bounds_maps, pe_unwind)
                } else {
                    None
                }
            })
        })
        .collect();
    if allow_unguarded {
        // Run unguarded recovery only for indirect jumps that no guarded
        // switch already claimed, so a guarded table always keeps its proved
        // row count and default destination.
        let mut lea_targets = None;
        for block in &graph.blocks {
            let Some(last) = block.instructions.last() else {
                continue;
            };
            if last.flow != "indirect_branch"
                || dispatches
                    .iter()
                    .any(|known| known.jump_address == last.address)
            {
                continue;
            }
            let facts_ref = facts
                .get_or_insert_with(|| general::Facts::compute(image, graph, prospero, pe_profile));
            if let Some(dispatch) = unguarded::infer(
                image,
                graph,
                block,
                Some(facts_ref),
                &mut lea_targets,
                unguarded_rows,
            ) {
                dispatches.push(dispatch);
            }
        }
    }
    dispatches
}

#[path = "jump_table_bounds.rs"]
mod bounds;
#[path = "jump_table_constant.rs"]
mod constant;
#[path = "jump_table_general.rs"]
mod general;
#[path = "jump_table_reentry.rs"]
pub(crate) mod reentry;
#[path = "jump_table_remap.rs"]
mod remap;
#[path = "jump_table_unguarded.rs"]
mod unguarded;
pub use reentry::ReentryGuardEvidence;

/// The registers (bit `n` for the `n`th general-purpose register, `rax`
/// first) whose value across a call the evidence of an x86-64 table takes
/// for granted from the image's calling convention, when that is all it
/// takes for granted.
pub(crate) fn kept_registers(format: &str, evidence: &JumpTableEvidence) -> Option<u16> {
    general::kept_registers(format, evidence)
}

/// The direct calls, as (call address, raw target), from whose blocks
/// control can reach one of the x86-64 dispatches that end at `jumps`,
/// sorted, each once.
pub(crate) fn calls_reaching(
    graph: &FunctionGraph,
    jumps: impl Iterator<Item = u64>,
) -> Vec<(u64, u64)> {
    general::calls_reaching(graph, jumps)
}

/// For each table, by the address of its jump with the registers it takes
/// as kept across calls (from [`kept_registers`]), whether it holds without
/// that assumption when each direct call in `kept` (by address) is proved
/// to keep the registers it names. With `guarded_entries`, a dispatch with
/// an entry that is not a guard is not proved.
pub(crate) fn proves_kept(
    format: &str,
    graph: &FunctionGraph,
    tables: &[(u64, u16, u64)],
    kept: crate::fast_hash::FastHashMap<u64, CallPreservation>,
    guarded_entries: bool,
) -> Vec<TableBasis> {
    general::proves_kept(format, graph, tables, kept, guarded_entries)
}

#[derive(Clone, Copy)]
pub(crate) enum CallPreservation {
    Proven(u16),
    Import,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum TableBasis {
    Proven,
    ImportAbi,
    Unknown,
}

pub(crate) fn replays_guarded_setup(graph: &FunctionGraph, table: &Dispatch) -> bool {
    general::replay_from_guard(graph, table).is_some()
}

/// Whether the last write to the 64-bit register that holds `register` (a
/// 32-bit register) in `before`, the straight-line instructions that lead to
/// the comparison, wrote the 32-bit register as an instruction's
/// destination. Such a write zero-extends into the 64-bit register. A call
/// in between, an unreadable instruction, a write of another width or no
/// write at all leaves the upper half unknown.
fn upper_half_is_zero(before: &[InstructionRecord], register: Register) -> bool {
    let mut factory = InstructionInfoFactory::new();
    for record in before.iter().rev() {
        if matches!(record.flow.as_str(), "call" | "indirect_call") {
            return false;
        }
        let Some(instruction) = decode_any(record) else {
            return false;
        };
        let info = factory.info(&instruction);
        let writes = info.used_registers().iter().any(|used| {
            used.register().full_register() == register.full_register()
                && !matches!(used.access(), OpAccess::Read | OpAccess::CondRead)
        });
        if writes {
            return instruction.op0_kind() == OpKind::Register
                && instruction.op0_register() == register
                && matches!(info.op0_access(), OpAccess::Write | OpAccess::ReadWrite);
        }
    }
    false
}

/// Recover the table behind one guard. Destinations may not lie between
/// `guarded_start` and the end of the dispatch sequence, and the range after
/// `guarded_start` is the one no other transfer may enter. `before` holds
/// the instructions of the guard's block ahead of the comparison. `relaxed`
/// admits the additional forms described at [`infer_all`]; without it only
/// the sequence profiles up to v45 recovered is accepted.
#[allow(clippy::too_many_arguments)]
fn infer_guarded(
    image: &Image,
    graph: &FunctionGraph,
    before: &[InstructionRecord],
    compare_record: &InstructionRecord,
    branch_record: &InstructionRecord,
    compare_address: u64,
    guarded_start: u64,
    relaxed: bool,
) -> Option<Dispatch> {
    let compare = decode(compare_record)?;
    let byte_compare = relaxed && matches!(compare.code(), Code::Cmp_rm8_imm8 | Code::Cmp_AL_imm8);
    if compare.ip() != compare_address
        || !(byte_compare
            || matches!(
                compare.code(),
                Code::Cmp_rm32_imm8 | Code::Cmp_rm32_imm32 | Code::Cmp_EAX_imm32
            ))
        || compare.op0_kind() != OpKind::Register
    {
        return None;
    }
    let selector = compare.op0_register();
    let upper = if byte_compare {
        u32::from(compare.immediate(1) as u8)
    } else {
        compare.immediate(1) as u32
    };
    let count = upper.checked_add(1).filter(|count| *count <= MAX_ENTRIES)?;
    let branch = decode(branch_record)?;
    if !matches!(branch.code(), Code::Ja_rel8_64 | Code::Ja_rel32_64)
        || compare.next_ip() != branch.ip()
    {
        return None;
    }

    let default_address = branch.near_branch_target();
    let fallthrough = branch.next_ip();
    let dispatch_block = graph
        .blocks
        .iter()
        .find(|block| block.start == fallthrough)?;
    let [setup @ .., load, add, jump] = dispatch_block.instructions.as_slice() else {
        return None;
    };
    if setup.len() > 2 || (!relaxed && setup.len() != 2) {
        return None;
    }
    let setup: Vec<Instruction> = setup.iter().map(decode).collect::<Option<_>>()?;
    let load = decode(load)?;
    let add = decode(add)?;
    let jump = if relaxed {
        decode_jump(jump)?
    } else {
        decode(jump)?
    };
    // The sequence is contiguous from the guard's fallthrough to the jump.
    let mut expected = fallthrough;
    for instruction in setup.iter().chain([&load, &add, &jump]) {
        if instruction.ip() != expected {
            return None;
        }
        expected = instruction.next_ip();
    }
    let is_lea = |instruction: &Instruction| instruction.code() == Code::Lea_r64_m;
    let lea = *setup.iter().find(|instruction| is_lea(instruction))?;
    if lea.memory_base() != Register::RIP {
        return None;
    }
    let copy = match setup.as_slice() {
        [_] => None,
        [first, second] => Some(if is_lea(first) { *second } else { *first }),
        _ => return None,
    };
    let base = lea.op0_register();
    let index = match copy {
        Some(copy) => {
            let zero_extends = if byte_compare {
                copy.code() == Code::Movzx_r32_rm8
            } else {
                matches!(copy.code(), Code::Mov_rm32_r32 | Code::Mov_r32_rm32)
            };
            if !zero_extends || !register_operands(&copy) || copy.op1_register() != selector {
                return None;
            }
            if lea.ip() < copy.ip() && base == selector.full_register() {
                return None;
            }
            copy.op0_register().full_register()
        }
        // The compared register indexes the table directly.
        None if !byte_compare && upper_half_is_zero(before, selector) => selector.full_register(),
        None => return None,
    };
    if base == index {
        return None;
    }
    let target = load.op0_register();
    if load.code() != Code::Movsxd_r64_rm32
        || load.op1_kind() != OpKind::Memory
        || load.memory_base() != base
        || load.memory_index() != index
        || load.memory_index_scale() != ENTRY_BYTES as u32
        || load.memory_displ_size() != 0
        || target == base
        || !matches!(add.code(), Code::Add_rm64_r64 | Code::Add_r64_rm64)
        || !register_operands(&add)
        || add.op0_register() != target
        || add.op1_register() != base
        || jump.code() != Code::Jmp_rm64
        || jump.op0_kind() != OpKind::Register
        || jump.op0_register() != target
    {
        return None;
    }

    let dispatch_end = jump.ip().checked_add(jump.len() as u64)?;
    let valid_destination = |address| {
        !(guarded_start..dispatch_end).contains(&address) && image.is_executable_address(address)
    };
    if !valid_destination(default_address) {
        return None;
    }
    let table_address = lea.ip_rel_memory_address();
    // Require the row alignment emitted by Clang/LLD for this PE pattern.
    if image.info.format == "pe" && table_address % ENTRY_BYTES as u64 != 0 {
        return None;
    }
    let (table_file_offset, bytes) = image
        .read_static_jump_table(table_address, count as usize * ENTRY_BYTES)
        .ok()?;
    let mut entries = Vec::with_capacity(count as usize);
    for index in 0..count {
        let offset = index as usize * ENTRY_BYTES;
        let row: [u8; ENTRY_BYTES] = bytes.get(offset..offset + ENTRY_BYTES)?.try_into().ok()?;
        let target_address = table_address.checked_add_signed(i32::from_le_bytes(row).into())?;
        if !valid_destination(target_address) {
            return None;
        }
        entries.push(JumpTableEntry {
            index,
            entry_address: table_address.checked_add(offset as u64)?,
            file_offset: table_file_offset.checked_add(offset as u64)?,
            bytes: format!("{:08x}", u32::from_be_bytes(row)),
            target_address,
        });
    }

    Some(Dispatch {
        jump_address: jump.ip(),
        protected_start: guarded_start.checked_add(1)?,
        compare_address,
        evidence: JumpTableEvidence {
            encoding: "x86_64_rip_relative_i32".to_owned(),
            selector: format!("{selector:?}").to_ascii_lowercase(),
            guard_address: branch.ip(),
            alternate_guard_address: None,
            extra_guard_addresses: Vec::new(),
            index_remap: None,
            selector_proof: None,
            reentry_guards: Vec::new(),
            default_address: Some(default_address),
            table_address,
            table_file_offset,
            target_base: None,
            entries,
            assumptions: Vec::new(),
        },
    })
}

fn register_operands(instruction: &Instruction) -> bool {
    instruction.op0_kind() == OpKind::Register && instruction.op1_kind() == OpKind::Register
}

fn record_bytes(record: &InstructionRecord) -> Option<([u8; 15], usize)> {
    let size = record.size as usize;
    let mut bytes = [0; 15];
    if record.bytes.byte_len() != size {
        return None;
    }
    bytes
        .get_mut(..size)?
        .copy_from_slice(record.bytes.as_slice());
    Some((bytes, size))
}

/// Whether `bytes` start with nothing but an optional REX prefix. Legacy
/// prefixes can change the addressing, segment base, or control-transfer
/// semantics.
fn plain_prefixes(bytes: &[u8]) -> bool {
    let opcode = match bytes {
        [0x40..=0x4f, opcode, ..] => *opcode,
        [opcode, ..] => *opcode,
        [] => return false,
    };
    !matches!(
        opcode,
        0x26 | 0x2e | 0x36 | 0x3e | 0x40..=0x4f | 0x64..=0x67 | 0xf0 | 0xf2 | 0xf3
    )
}

fn decode_bytes(record: &InstructionRecord, bytes: &[u8]) -> Option<Instruction> {
    let instruction = Decoder::with_ip(64, bytes, record.address, DecoderOptions::NONE).decode();
    (!instruction.is_invalid()
        && instruction.len() == bytes.len()
        && record.address.checked_add(bytes.len() as u64).is_some())
    .then_some(instruction)
}

fn decode(record: &InstructionRecord) -> Option<Instruction> {
    let (bytes, size) = record_bytes(record)?;
    plain_prefixes(&bytes[..size]).then(|| decode_bytes(record, &bytes[..size]))?
}

/// As [`decode`], for the indirect jump of a dispatch: one `notrack` prefix
/// (3E) is allowed in front. On `JMP r/m64` with a register operand it
/// exempts the jump from CET indirect-branch tracking and has no other
/// effect (Intel SDM volume 1, section 17.3.8).
fn decode_jump(record: &InstructionRecord) -> Option<Instruction> {
    let (bytes, size) = record_bytes(record)?;
    let bytes = &bytes[..size];
    let rest = bytes.strip_prefix(&[0x3e]).unwrap_or(bytes);
    plain_prefixes(rest).then(|| decode_bytes(record, bytes))?
}

/// Decode a record whatever its prefixes, to find out what it writes.
fn decode_any(record: &InstructionRecord) -> Option<Instruction> {
    let (bytes, size) = record_bytes(record)?;
    decode_bytes(record, &bytes[..size])
}
