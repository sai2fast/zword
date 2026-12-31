//! Bounded machine traces rooted at action-zero ARM64 Mach-O landing pads.
//!
//! The traces describe the detached instructions under symbolic landing
//! register values. They do not choose an unwind path or run any callee.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Serialize, Serializer};

use crate::analysis::{AnalysisStatus, ExceptionCleanupEvidence, FunctionGraph, InstructionRecord};
use crate::dyld_macho::read_uleb;
use crate::ir::decode_hex_into;
use crate::macho_unwind::MAX_OWNER_ROWS;

use super::SourceSpan;

mod branch;
mod memory;

pub const LEGACY_SCHEMA_VERSION: u32 = 1;
pub const MEMORY_SCHEMA_VERSION: u32 = 2;
pub const SCHEMA_VERSION: u32 = 3;
const WORD_BYTES: u64 = 4;
const MAX_INDEXED_INSTRUCTIONS: usize = 8192;
const MAX_STEPS_PER_TRACE: usize = 32;
const MAX_DOCUMENT_STEPS: usize = 128;
const MAX_BRANCH_STEPS_PER_PAD: usize = 32;
const MAX_DOCUMENT_BRANCH_STEPS: usize = 256;
const MAX_BRANCH_DEPTH: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Register {
    X(u8),
    Sp,
}

impl Serialize for Register {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::X(register) => serializer.collect_str(&format_args!("x{register}")),
            Self::Sp => serializer.serialize_str("sp"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RegisterValue {
    /// Landing value plus a constant, modulo 2^64.
    LandingRegister {
        register: Register,
        addend: u64,
    },
    /// An unconstrained register after the named call, plus a constant.
    UnknownAfterCall {
        call_site: u64,
        register: Register,
        addend: u64,
    },
    Constant {
        value: u64,
    },
    /// Full architectural register value produced by this trace's load step,
    /// then offset modulo 2^64. The underlying memory bytes are unknown.
    MemoryReadResult {
        instruction_address: u64,
        addend: u64,
    },
}

impl RegisterValue {
    fn add(self, displacement: u64) -> Self {
        match self {
            Self::LandingRegister { register, addend } => Self::LandingRegister {
                register,
                addend: addend.wrapping_add(displacement),
            },
            Self::UnknownAfterCall {
                call_site,
                register,
                addend,
            } => Self::UnknownAfterCall {
                call_site,
                register,
                addend: addend.wrapping_add(displacement),
            },
            Self::Constant { value } => Self::Constant {
                value: value.wrapping_add(displacement),
            },
            Self::MemoryReadResult {
                instruction_address,
                addend,
            } => Self::MemoryReadResult {
                instruction_address,
                addend: addend.wrapping_add(displacement),
            },
        }
    }
}

#[derive(Clone, Debug, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MachineEffect {
    RegisterWrite {
        destination: Register,
        value: RegisterValue,
    },
    DiscardedWrite,
    DirectBranch {
        target: u64,
    },
    DirectCall {
        target: u64,
        link_address: u64,
        /// X0 through X7 at the boundary. The target signature is unknown.
        argument_registers: [RegisterValue; 8],
        /// A graph continuation, conditional on a returning, conforming call.
        recorded_return: Option<u64>,
    },
    MemoryRead {
        address: RegisterValue,
        width_bytes: u8,
        signed: bool,
        /// Extension width. A 32-bit write clears the upper half of Xd.
        register_bits: u8,
        /// A missing destination discards the result (WZR or XZR).
        destination: Option<Register>,
        #[serde(skip_serializing_if = "Option::is_none")]
        writeback: Option<Writeback>,
    },
    MemoryWrite {
        address: RegisterValue,
        width_bytes: u8,
        /// The memory write takes the low width_bytes * 8 bits of this value.
        value: RegisterValue,
        #[serde(skip_serializing_if = "Option::is_none")]
        writeback: Option<Writeback>,
    },
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Writeback {
    pub register: Register,
    pub value: RegisterValue,
}

#[derive(Clone, Debug, Serialize)]
pub struct MachineStep {
    pub source: SourceSpan,
    #[serde(flatten)]
    pub effect: MachineEffect,
}

#[derive(Clone, Debug, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TraceStop {
    InstructionIndexLimit,
    MissingDetachedInstruction {
        address: u64,
    },
    InvalidInstruction {
        address: u64,
    },
    ControlFlowMismatch {
        source: SourceSpan,
    },
    UnsupportedInstruction {
        source: SourceSpan,
    },
    RevisitedInstruction {
        address: u64,
    },
    StepLimit {
        address: u64,
    },
    BranchDepthLimit {
        source: SourceSpan,
    },
    InfeasibleBranch {
        address: u64,
    },
    ConditionalBranch {
        source: SourceSpan,
        predicate: BranchPredicate,
        taken: Box<BranchArm>,
        fallthrough: Box<BranchArm>,
    },
    /// The call target and architectural link are known. Runtime return
    /// behavior is unresolved here.
    NoRecordedReturn,
}

#[derive(Clone, Debug, Serialize)]
pub struct LandingTrace {
    pub landing_pad: u64,
    pub steps: Vec<MachineStep>,
    pub stop: TraceStop,
}

#[derive(Clone, Debug, Serialize)]
pub struct BranchPredicate {
    value: RegisterValue,
    test: branch::Condition,
}

#[derive(Clone, Debug, Serialize)]
pub struct BranchArm {
    address: u64,
    #[serde(flatten)]
    trace: TraceSegment,
}

#[derive(Clone, Debug, Serialize)]
struct TraceSegment {
    steps: Vec<MachineStep>,
    stop: TraceStop,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LandingEntryState {
    UnknownLandingRegistersAndMemory,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReturningCallAssumption {
    /// Only for continuations reached after an AAPCS64-conforming return.
    Aapcs64PreservesSpAndX19ThroughX29,
}

#[derive(Clone, Debug, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MemorySemantics {
    /// Each event describes a successful access to unknown memory at that
    /// step. The trace does not infer values or aliasing across accesses.
    SymbolicAccessesOnSuccessfulExecution,
}

#[derive(Clone, Debug, Serialize)]
pub struct MachoCleanupDocument {
    pub schema_version: u32,
    pub owner_entry: u64,
    /// Dispatch, unwind frame state and callee effects are unmodeled.
    pub status: AnalysisStatus,
    pub entry_state: LandingEntryState,
    pub returning_call_assumption: ReturningCallAssumption,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory_semantics: Option<MemorySemantics>,
    pub evidence: ExceptionCleanupEvidence,
    pub unmodeled_action_row_count: usize,
    pub traces: Vec<LandingTrace>,
}

pub(super) fn build(graph: &FunctionGraph, schema: u32) -> Option<MachoCleanupDocument> {
    if !matches!(
        schema,
        LEGACY_SCHEMA_VERSION | MEMORY_SCHEMA_VERSION | SCHEMA_VERSION
    ) {
        return None;
    }
    let memory_enabled = schema >= MEMORY_SCHEMA_VERSION;
    let cleanup = graph.exception_cleanup.as_deref()?;
    let evidence = &cleanup.evidence;
    if graph.format != "macho"
        || graph.architecture != "aarch64"
        || graph.status != AnalysisStatus::Partial
        || evidence.ordinary_block_count != graph.blocks.len()
        || evidence.pe_scope_table.is_some()
        || evidence.go_recovery.is_some()
        || !valid_metadata(graph.entry, evidence)
    {
        return None;
    }

    let pads: BTreeSet<_> = evidence
        .call_sites
        .iter()
        .filter(|row| row.action.is_none())
        .filter_map(|row| row.landing_pad)
        .collect();
    if pads.is_empty() {
        return None;
    }
    let indexed_count = cleanup.blocks.iter().try_fold(0usize, |count, block| {
        count.checked_add(block.instructions.len())
    })?;
    let mut steps_left = MAX_DOCUMENT_STEPS;
    let mut branch_steps_left = MAX_DOCUMENT_BRANCH_STEPS;
    let mut traces = Vec::with_capacity(pads.len());
    if indexed_count > MAX_INDEXED_INSTRUCTIONS {
        for landing_pad in pads {
            traces.push(LandingTrace {
                landing_pad,
                steps: Vec::new(),
                stop: TraceStop::InstructionIndexLimit,
            });
        }
    } else {
        let mut detached = BTreeMap::new();
        for block in &cleanup.blocks {
            let mut address = block.start;
            let (last, prefix) = block.instructions.split_last()?;
            for record in prefix {
                if record.address != address || detached.insert(address, record).is_some() {
                    return None;
                }
                address = address.checked_add(WORD_BYTES)?;
            }
            if last.address != address
                || last.successors != block.successors
                || detached.insert(address, last).is_some()
            {
                return None;
            }
        }
        if graph.blocks.iter().any(|block| {
            block
                .instructions
                .iter()
                .any(|record| detached.contains_key(&record.address))
        }) {
            return None;
        }
        let machine = TraceMachine {
            owner_entry: graph.entry,
            code_end: evidence.code_end,
            detached: &detached,
            memory_enabled,
        };
        for landing_pad in pads {
            let mut cursor = TraceCursor::landing(landing_pad);
            let mut trace = machine.trace(&mut cursor, steps_left.min(MAX_STEPS_PER_TRACE));
            steps_left -= trace.steps.len();
            if schema == SCHEMA_VERSION {
                // Branch continuations have a separate budget so an early
                // fork cannot remove any later pad's existing linear steps.
                let limit = branch_steps_left.min(MAX_BRANCH_STEPS_PER_PAD);
                let mut remaining = limit;
                machine.extend_branch(&mut trace.stop, cursor, &mut remaining, MAX_BRANCH_DEPTH);
                branch_steps_left -= limit - remaining;
            }
            traces.push(LandingTrace {
                landing_pad,
                steps: trace.steps,
                stop: trace.stop,
            });
        }
    }

    Some(MachoCleanupDocument {
        schema_version: schema,
        owner_entry: graph.entry,
        status: AnalysisStatus::Partial,
        entry_state: LandingEntryState::UnknownLandingRegistersAndMemory,
        returning_call_assumption: ReturningCallAssumption::Aapcs64PreservesSpAndX19ThroughX29,
        memory_semantics: memory_enabled
            .then_some(MemorySemantics::SymbolicAccessesOnSuccessfulExecution),
        evidence: evidence.clone(),
        unmodeled_action_row_count: evidence
            .call_sites
            .iter()
            .filter(|row| row.action.is_some())
            .count(),
        traces,
    })
}

fn valid_metadata(entry: u64, evidence: &ExceptionCleanupEvidence) -> bool {
    if !entry.is_multiple_of(WORD_BYTES)
        || entry >= evidence.code_end
        || evidence.call_sites.is_empty()
        || evidence.call_sites.len() > MAX_OWNER_ROWS
        || evidence.descriptor_bytes.len() != 16
    {
        return false;
    }
    let mut descriptor = [0; 8];
    if decode_hex_into(&evidence.descriptor_bytes, &mut descriptor).is_none()
        || evidence.descriptor_file_offset.checked_add(8).is_none()
    {
        return false;
    }
    let owner_offset = u32::from_le_bytes(descriptor[..4].try_into().expect("fixed field"));
    let lsda_offset = u32::from_le_bytes(descriptor[4..].try_into().expect("fixed field"));
    let lsda = entry
        .checked_sub(u64::from(owner_offset))
        .and_then(|base| base.checked_add(u64::from(lsda_offset)));
    if lsda.is_none() || lsda != evidence.lsda_address {
        return false;
    }
    let Some(first_row_minimum) = evidence
        .lsda_file_offset
        .and_then(|offset| offset.checked_add(4))
    else {
        return false;
    };
    let mut next_file_offset = None;
    let mut previous_end = entry;
    for row in &evidence.call_sites {
        if row.bytes.len() > 80 // Four u64 ULEBs.
            || row.file_offset < first_row_minimum
            || next_file_offset.is_some_and(|offset| row.file_offset != offset)
        {
            return false;
        }
        let mut buf = [0; 40];
        let Some(length) = decode_hex_into(&row.bytes, &mut buf) else {
            return false;
        };
        let mut raw = &buf[..length];
        let mut values = [0u64; 4];
        for value in &mut values {
            let Some((number, used)) = read_uleb(raw) else {
                return false;
            };
            *value = number;
            raw = &raw[used..];
        }
        let [start, size, landing, action] = values;
        if !raw.is_empty()
            || entry.checked_add(start) != Some(row.protected_start)
            || row.protected_start.checked_add(size) != Some(row.protected_end)
            || row.protected_start < previous_end
            || row.protected_end > evidence.code_end
            || !row.protected_start.is_multiple_of(WORD_BYTES)
            || !row.protected_end.is_multiple_of(WORD_BYTES)
            || action != row.action.map_or(0, std::num::NonZeroU64::get)
            || (action != 0 && evidence.macho_lsda_type_table.is_none())
        {
            return false;
        }
        match row.landing_pad {
            None if landing == 0 => {}
            Some(pad)
                if landing != 0
                    && size != 0
                    && entry.checked_add(landing) == Some(pad)
                    && pad.is_multiple_of(WORD_BYTES)
                    && pad
                        .checked_add(WORD_BYTES)
                        .is_some_and(|end| end <= evidence.code_end) => {}
            _ => return false,
        }
        let Some(next) = row.file_offset.checked_add(length as u64) else {
            return false;
        };
        next_file_offset = Some(next);
        previous_end = row.protected_end;
    }
    true
}

#[derive(Clone)]
struct TraceCursor {
    address: u64,
    seen: BTreeSet<u64>,
    registers: [RegisterValue; 32],
}

impl TraceCursor {
    fn landing(address: u64) -> Self {
        Self {
            address,
            seen: BTreeSet::new(),
            registers: std::array::from_fn(|index| RegisterValue::LandingRegister {
                register: register(index),
                addend: 0,
            }),
        }
    }
}

struct TraceMachine<'a> {
    owner_entry: u64,
    code_end: u64,
    detached: &'a BTreeMap<u64, &'a InstructionRecord>,
    memory_enabled: bool,
}

impl TraceMachine<'_> {
    fn trace(&self, cursor: &mut TraceCursor, limit: usize) -> TraceSegment {
        let mut steps = Vec::new();
        let stop = loop {
            let address = cursor.address;
            if steps.len() == limit {
                break TraceStop::StepLimit { address };
            }
            if !cursor.seen.insert(address) {
                break TraceStop::RevisitedInstruction { address };
            }
            let Some(record) = self.detached.get(&address) else {
                break TraceStop::MissingDetachedInstruction { address };
            };
            let Some(next) = address.checked_add(WORD_BYTES) else {
                break TraceStop::InvalidInstruction { address };
            };
            let mut bytes = [0; 4];
            if address < self.owner_entry
                || next > self.code_end
                || !address.is_multiple_of(WORD_BYTES)
                || u64::from(record.size) != WORD_BYTES
                || record.bytes.byte_len() != bytes.len()
                || decode_hex_into(&record.bytes, &mut bytes).is_none()
            {
                break TraceStop::InvalidInstruction { address };
            }
            let source = SourceSpan {
                address,
                size: record.size,
                bytes: record.bytes.to_hex(),
            };
            let (effect, successor) = match model_word(
                u32::from_le_bytes(bytes),
                next,
                record,
                &mut cursor.registers,
                self.memory_enabled,
            ) {
                Ok(modeled) => modeled,
                Err(WordError::ControlFlow) => break TraceStop::ControlFlowMismatch { source },
                Err(WordError::Unsupported) => break TraceStop::UnsupportedInstruction { source },
            };
            steps.push(MachineStep { source, effect });
            let Some(successor) = successor else {
                break TraceStop::NoRecordedReturn;
            };
            cursor.address = successor;
        };
        TraceSegment { steps, stop }
    }

    fn extend_branch(
        &self,
        stop: &mut TraceStop,
        cursor: TraceCursor,
        budget: &mut usize,
        depth: usize,
    ) {
        let TraceStop::UnsupportedInstruction { source } = stop else {
            return;
        };
        let mut bytes = [0; 4];
        let Some(decoded) = decode_hex_into(&source.bytes, &mut bytes)
            .and_then(|_| branch::decode(u32::from_le_bytes(bytes)))
        else {
            return;
        };
        let record = self.detached[&source.address];
        let fallthrough = source.address + WORD_BYTES; // Checked by trace().
        let Some(target) = source.address.checked_add_signed(decoded.displacement) else {
            *stop = TraceStop::ControlFlowMismatch {
                source: source.clone(),
            };
            return;
        };
        if record.flow != "conditional_branch" || record.successors[..] != [target, fallthrough] {
            *stop = TraceStop::ControlFlowMismatch {
                source: source.clone(),
            };
            return;
        }
        if depth == 0 {
            *stop = TraceStop::BranchDepthLimit {
                source: source.clone(),
            };
            return;
        }
        // Preserve the predicate even when this landing pad has no
        // continuation budget. Both eligible arms then stop at their entries.
        *budget = budget.saturating_sub(1);
        let value = if decoded.register == 31 {
            RegisterValue::Constant { value: 0 }
        } else {
            cursor.registers[decoded.register]
        };
        let decision = match value {
            RegisterValue::Constant { value } => Some(decoded.condition.evaluate(value)),
            _ => None,
        };
        let limit = if decision.is_none() {
            budget.div_ceil(2)
        } else {
            *budget
        };
        let mut taken_budget = limit;
        let taken = self.branch_arm(
            target,
            &cursor,
            &mut taken_budget,
            depth - 1,
            decision != Some(false),
        );
        *budget -= limit - taken_budget;
        let other = self.branch_arm(
            fallthrough,
            &cursor,
            budget,
            depth - 1,
            decision != Some(true),
        );
        *stop = TraceStop::ConditionalBranch {
            source: source.clone(),
            predicate: BranchPredicate {
                value,
                test: decoded.condition,
            },
            taken: Box::new(taken),
            fallthrough: Box::new(other),
        };
    }

    fn branch_arm(
        &self,
        address: u64,
        cursor: &TraceCursor,
        budget: &mut usize,
        depth: usize,
        feasible: bool,
    ) -> BranchArm {
        let trace = if feasible {
            let mut cursor = cursor.clone();
            cursor.address = address;
            let mut trace = self.trace(&mut cursor, *budget);
            *budget -= trace.steps.len();
            self.extend_branch(&mut trace.stop, cursor, budget, depth);
            trace
        } else {
            TraceSegment {
                steps: Vec::new(),
                stop: TraceStop::InfeasibleBranch { address },
            }
        };
        BranchArm { address, trace }
    }
}

fn register(index: usize) -> Register {
    if index == 31 {
        Register::Sp
    } else {
        Register::X(index as u8)
    }
}

enum WordError {
    ControlFlow,
    Unsupported,
}

fn model_word(
    word: u32,
    next: u64,
    record: &InstructionRecord,
    registers: &mut [RegisterValue; 32],
    memory_enabled: bool,
) -> Result<(MachineEffect, Option<u64>), WordError> {
    match word & 0xfc00_0000 {
        0x1400_0000 | 0x9400_0000 => {
            let displacement = i64::from((word << 6) as i32 >> 6) * 4;
            let target = record
                .address
                .checked_add_signed(displacement)
                .ok_or(WordError::ControlFlow)?;
            if word & (1 << 31) == 0 {
                if record.flow != "branch" || record.successors[..] != [target] {
                    return Err(WordError::ControlFlow);
                }
                return Ok((MachineEffect::DirectBranch { target }, Some(target)));
            }
            if record.flow != "call" {
                return Err(WordError::ControlFlow);
            }
            let recorded_return = match record.successors.as_slice() {
                [] => None,
                [address] if *address == next => Some(next),
                _ => return Err(WordError::ControlFlow),
            };
            let argument_registers = std::array::from_fn(|index| registers[index]);
            if recorded_return.is_some() {
                for (index, value) in registers.iter_mut().enumerate() {
                    if index < 19 || index == 30 {
                        *value = RegisterValue::UnknownAfterCall {
                            call_site: record.address,
                            register: register(index),
                            addend: 0,
                        };
                    }
                }
            }
            return Ok((
                MachineEffect::DirectCall {
                    target,
                    link_address: next,
                    argument_registers,
                    recorded_return,
                },
                recorded_return,
            ));
        }
        _ => {}
    }

    let destination = (word & 31) as usize;
    let effect = if memory_enabled && let Some(access) = memory::decode(word) {
        model_memory(access, record.address, registers)
    } else if word & 0xffe0_ffe0 == 0xaa00_03e0 {
        // MOV Xd, Xm: ORR Xd, XZR, Xm, LSL #0. Register 31 means XZR.
        let from = ((word >> 16) & 31) as usize;
        let value = if from == 31 {
            RegisterValue::Constant { value: 0 }
        } else {
            registers[from]
        };
        if destination == 31 {
            MachineEffect::DiscardedWrite
        } else {
            registers[destination] = value;
            MachineEffect::RegisterWrite {
                destination: register(destination),
                value,
            }
        }
    } else if word & 0xff80_0000 == 0x9100_0000
        || memory_enabled && word & 0xff80_0000 == 0xd100_0000
    {
        // ADD/SUB (immediate), 64-bit without flags. Register 31 means SP.
        let from = ((word >> 5) & 31) as usize;
        let shift = if word & (1 << 22) != 0 { 12 } else { 0 };
        let immediate = u64::from((word >> 10) & 4095) << shift;
        let displacement = if word & (1 << 30) == 0 {
            immediate
        } else {
            immediate.wrapping_neg()
        };
        let value = registers[from].add(displacement);
        registers[destination] = value;
        MachineEffect::RegisterWrite {
            destination: register(destination),
            value,
        }
    } else if memory_enabled && let Some(value) = move_wide_immediate(word) {
        if destination == 31 {
            MachineEffect::DiscardedWrite
        } else {
            let value = RegisterValue::Constant { value };
            registers[destination] = value;
            MachineEffect::RegisterWrite {
                destination: register(destination),
                value,
            }
        }
    } else {
        return Err(WordError::Unsupported);
    };
    if record.flow != "next" || record.successors[..] != [next] {
        return Err(WordError::ControlFlow);
    }
    Ok((effect, Some(next)))
}

fn move_wide_immediate(word: u32) -> Option<u64> {
    if word & 0x1f80_0000 != 0x1280_0000 {
        return None;
    }
    let shift = (word >> 21 & 3) * 16;
    let wide = word & (1 << 31) != 0;
    if !wide && shift >= 32 {
        return None;
    }
    let encoded = u64::from(word >> 5 & 0xffff) << shift;
    let value = match word >> 29 & 3 {
        0 => !encoded, // MOVN
        2 => encoded,  // MOVZ
        _ => return None,
    };
    Some(if wide { value } else { u64::from(value as u32) })
}

fn model_memory(
    access: memory::Access,
    instruction_address: u64,
    registers: &mut [RegisterValue; 32],
) -> MachineEffect {
    let base = registers[access.base];
    let address = base.add(access.offset as u64);
    let writeback = access.writeback.map(|displacement| Writeback {
        register: register(access.base),
        value: base.add(displacement as u64),
    });
    let effect = match access.direction {
        memory::Direction::Load {
            signed,
            register_bits,
        } => {
            let destination = (access.transfer != 31).then(|| {
                registers[access.transfer] = RegisterValue::MemoryReadResult {
                    instruction_address,
                    addend: 0,
                };
                register(access.transfer)
            });
            MachineEffect::MemoryRead {
                address,
                width_bytes: access.width_bytes,
                signed,
                register_bits,
                destination,
                writeback,
            }
        }
        memory::Direction::Store => MachineEffect::MemoryWrite {
            address,
            width_bytes: access.width_bytes,
            value: if access.transfer == 31 {
                RegisterValue::Constant { value: 0 }
            } else {
                registers[access.transfer]
            },
            writeback,
        },
    };
    if let Some(update) = writeback {
        registers[access.base] = update.value;
    }
    effect
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::analysis::{Block, BoundaryConfidence, ExceptionCallSite, ExceptionCleanup, Limits};

    fn record(address: u64, bytes: &str, flow: &str, successors: &[u64]) -> InstructionRecord {
        InstructionRecord {
            address,
            size: 4,
            bytes: crate::analysis::RecordBytes::from_hex(bytes).unwrap(),
            text: String::new(), // Display text is deliberately unavailable.
            flow: flow.to_owned().into(),
            successors: successors.into(),
            thumb_it: None,
            jump_table: None,
            go_call: None,
            pe_import: None,
            xbe_kernel_import: None,
        }
    }

    pub(crate) fn fixture() -> FunctionGraph {
        const OWNER: u64 = 0xd54;
        FunctionGraph {
            schema_version: 1,
            stage: "reachable_disassembly".to_owned(),
            format: "macho".to_owned(),
            architecture: "aarch64".to_owned(),
            arm_mode: None,
            entry: OWNER,
            limits: Limits {
                max_instructions: 64,
                max_blocks: 16,
            },
            status: AnalysisStatus::Partial,
            boundary_confidence: BoundaryConfidence::Verified,
            instruction_count: 7,
            blocks: vec![Block {
                start: OWNER,
                instructions: vec![record(OWNER, "c0035fd6", "return", &[])],
                successors: smallvec::SmallVec::new(),
            }],
            call_targets: Vec::new(),
            warnings: Vec::new(),
            exception_cleanup: Some(Box::new(ExceptionCleanup {
                evidence: ExceptionCleanupEvidence {
                    ordinary_block_count: 1,
                    code_end: 0xfe0,
                    descriptor_file_offset: 7100,
                    descriptor_bytes: "540d000068140000".to_owned(),
                    lsda_address: Some(0x1468),
                    lsda_file_offset: Some(0x1468),
                    macho_lsda_type_table: None,
                    pe_scope_table: None,
                    go_recovery: None,
                    call_sites: vec![
                        ExceptionCallSite {
                            protected_start: OWNER,
                            protected_end: OWNER + 4,
                            landing_pad: Some(0xfc8),
                            action: None,
                            file_offset: 0x146c,
                            bytes: "0004f40400".to_owned(),
                        },
                        ExceptionCallSite {
                            protected_start: OWNER + 4,
                            protected_end: OWNER + 8,
                            landing_pad: Some(0xfcc),
                            action: None,
                            file_offset: 0x1471,
                            bytes: "0404f80400".to_owned(),
                        },
                    ],
                    status: AnalysisStatus::Complete,
                    call_targets: vec![0x1088, 0x11e8],
                },
                blocks: vec![
                    Block {
                        start: 0xfc8,
                        instructions: vec![record(0xfc8, "01000014", "branch", &[0xfcc])],
                        successors: smallvec::smallvec![0xfcc],
                    },
                    Block {
                        start: 0xfcc,
                        instructions: vec![
                            record(0xfcc, "f30300aa", "next", &[0xfd0]),
                            record(0xfd0, "e0430091", "next", &[0xfd4]),
                            record(0xfd4, "85000094", "call", &[0xfd8]),
                            record(0xfd8, "e00313aa", "next", &[0xfdc]),
                            record(0xfdc, "2b000094", "call", &[]),
                        ],
                        successors: smallvec::SmallVec::new(),
                    },
                ],
            })),
        }
    }

    pub(crate) fn conditional_fixture() -> FunctionGraph {
        let mut graph = fixture();
        graph.exception_cleanup.as_mut().unwrap().blocks = vec![
            Block {
                start: 0xfc8,
                instructions: vec![
                    record(0xfc8, "e8dfc539", "next", &[0xfcc]), // LDRSB W8, [SP, #0x177]
                    record(0xfcc, "68003836", "conditional_branch", &[0xfd8, 0xfd0]),
                ], // TBZ W8, #7, 0xfd8
                successors: smallvec::smallvec![0xfd8, 0xfd0],
            },
            Block {
                start: 0xfd0,
                instructions: vec![
                    record(0xfd0, "e00308aa", "next", &[0xfd4]), // MOV X0, X8
                    record(0xfd4, "85000094", "call", &[]),
                ],
                successors: smallvec::SmallVec::new(),
            },
            Block {
                start: 0xfd8,
                instructions: vec![
                    record(0xfd8, "e00180d2", "next", &[0xfdc]), // MOV X0, #15
                    record(0xfdc, "2b000094", "call", &[]),
                ],
                successors: smallvec::SmallVec::new(),
            },
        ];
        graph
    }

    #[test]
    fn conditional_paths_carry_the_same_symbolic_prefix_and_independent_registers() {
        let graph = conditional_fixture();
        let old = build(&graph, MEMORY_SCHEMA_VERSION).unwrap();
        let new = build(&graph, SCHEMA_VERSION).unwrap();
        for (previous, current) in old.traces.iter().zip(&new.traces) {
            assert_eq!(
                serde_json::to_vec(&previous.steps).unwrap(),
                serde_json::to_vec(&current.steps).unwrap(),
            );
            assert!(matches!(
                previous.stop,
                TraceStop::UnsupportedInstruction { .. }
            ));
        }
        let TraceStop::ConditionalBranch {
            source,
            predicate,
            taken,
            fallthrough,
        } = &new.traces[0].stop
        else {
            panic!("expected two guarded continuations");
        };
        let loaded = RegisterValue::MemoryReadResult {
            instruction_address: 0xfc8,
            addend: 0,
        };
        assert_eq!(source.address, 0xfcc);
        assert_eq!(source.bytes, "68003836");
        assert_eq!(predicate.value, loaded);
        assert_eq!(
            predicate.test,
            branch::Condition::Bit { bit: 7, set: false }
        );
        for (arm, address, value) in [
            (taken, 0xfd8, RegisterValue::Constant { value: 15 }),
            (fallthrough, 0xfd0, loaded),
        ] {
            assert_eq!(arm.address, address);
            let MachineEffect::DirectCall {
                argument_registers, ..
            } = &arm.trace.steps[1].effect
            else {
                panic!("expected a call");
            };
            assert_eq!(argument_registers[0], value);
            assert!(matches!(arm.trace.stop, TraceStop::NoRecordedReturn));
        }
    }

    #[test]
    fn constant_w_predicate_prunes_only_the_impossible_arm() {
        let mut graph = conditional_fixture();
        let records = &mut graph.exception_cleanup.as_mut().unwrap().blocks[0].instructions;
        records[0].bytes = crate::analysis::RecordBytes::from_hex("2800c0d2").unwrap(); // MOVZ X8, #1, LSL #32
        records[1].bytes = crate::analysis::RecordBytes::from_hex("68000034").unwrap(); // CBZ W8, 0xfd8
        let doc = build(&graph, SCHEMA_VERSION).unwrap();
        let TraceStop::ConditionalBranch {
            predicate,
            taken,
            fallthrough,
            ..
        } = &doc.traces[0].stop
        else {
            panic!("expected the verified predicate");
        };
        assert_eq!(predicate.value, RegisterValue::Constant { value: 1 << 32 });
        assert!(matches!(taken.trace.stop, TraceStop::NoRecordedReturn));
        assert!(fallthrough.trace.steps.is_empty());
        assert!(matches!(
            fallthrough.trace.stop,
            TraceStop::InfeasibleBranch { address: 0xfd0 }
        ));
    }

    #[test]
    fn a_condition_with_mismatched_edges_stops_before_forking() {
        let mut graph = conditional_fixture();
        let block = &mut graph.exception_cleanup.as_mut().unwrap().blocks[0];
        block.instructions[1].successors = smallvec::smallvec![0xfd0];
        block.successors = smallvec::smallvec![0xfd0];
        let doc = build(&graph, SCHEMA_VERSION).unwrap();
        assert!(matches!(
            doc.traces[0].stop,
            TraceStop::ControlFlowMismatch { .. }
        ));
        assert_eq!(doc.traces[0].steps.len(), 1);
        assert!(matches!(
            doc.traces[1].stop,
            TraceStop::ControlFlowMismatch { .. }
        ));
    }

    #[test]
    fn a_branch_back_to_its_prefix_remains_bounded() {
        let mut graph = conditional_fixture();
        graph.exception_cleanup.as_mut().unwrap().blocks[2] = Block {
            start: 0xfd8,
            instructions: vec![record(0xfd8, "fdffff17", "branch", &[0xfcc])],
            successors: smallvec::smallvec![0xfcc],
        };
        let doc = build(&graph, SCHEMA_VERSION).unwrap();
        let TraceStop::ConditionalBranch {
            taken, fallthrough, ..
        } = &doc.traces[0].stop
        else {
            panic!("expected both paths");
        };
        assert_eq!(taken.trace.steps.len(), 1);
        assert!(matches!(
            taken.trace.stop,
            TraceStop::RevisitedInstruction { address: 0xfcc }
        ));
        assert!(matches!(
            fallthrough.trace.stop,
            TraceStop::NoRecordedReturn
        ));
    }

    #[test]
    fn landing_traces_keep_exact_call_arguments_and_the_observed_link() {
        let doc = build(&fixture(), LEGACY_SCHEMA_VERSION).unwrap();
        assert_eq!(doc.status, AnalysisStatus::Partial);
        assert_eq!(doc.owner_entry, 0xd54);
        assert_eq!(doc.traces.len(), 2);
        assert_eq!(doc.traces[0].steps.len(), 6);
        assert_eq!(doc.traces[1].steps.len(), 5);
        for trace in doc.traces {
            assert!(matches!(trace.stop, TraceStop::NoRecordedReturn));
            let calls: Vec<_> = trace
                .steps
                .iter()
                .filter_map(|step| match &step.effect {
                    MachineEffect::DirectCall {
                        target,
                        link_address,
                        argument_registers,
                        recorded_return,
                    } => Some((
                        step.source.address,
                        *target,
                        *link_address,
                        argument_registers[0],
                        *recorded_return,
                    )),
                    _ => None,
                })
                .collect();
            assert_eq!(
                calls,
                vec![
                    (
                        0xfd4,
                        0x11e8,
                        0xfd8,
                        RegisterValue::LandingRegister {
                            register: Register::Sp,
                            addend: 16,
                        },
                        Some(0xfd8),
                    ),
                    (
                        0xfdc,
                        0x1088,
                        0xfe0,
                        RegisterValue::LandingRegister {
                            register: Register::X(0),
                            addend: 0,
                        },
                        None,
                    ),
                ]
            );
        }
    }

    #[test]
    fn a_returning_call_makes_volatile_registers_unconstrained() {
        let mut graph = fixture();
        let block = &mut graph.exception_cleanup.as_mut().unwrap().blocks[1];
        block.instructions[3].bytes = crate::analysis::RecordBytes::from_hex("e00301aa").unwrap(); // MOV X0, X1
        let doc = build(&graph, LEGACY_SCHEMA_VERSION).unwrap();
        let last = doc.traces[0].steps.last().unwrap();
        let MachineEffect::DirectCall {
            argument_registers, ..
        } = &last.effect
        else {
            panic!("expected terminal call");
        };
        assert_eq!(
            argument_registers[0],
            RegisterValue::UnknownAfterCall {
                call_site: 0xfd4,
                register: Register::X(1),
                addend: 0,
            }
        );
    }

    #[test]
    fn malformed_or_unsupported_words_stop_before_inferred_effects() {
        let mut graph = fixture();
        graph.exception_cleanup.as_mut().unwrap().blocks[1].instructions[2].bytes =
            crate::analysis::RecordBytes::from_hex("850000").unwrap();
        let doc = build(&graph, LEGACY_SCHEMA_VERSION).unwrap();
        assert!(matches!(
            doc.traces[1].stop,
            TraceStop::InvalidInstruction { address: 0xfd4 }
        ));
        assert_eq!(doc.traces[1].steps.len(), 2);

        graph.exception_cleanup.as_mut().unwrap().blocks[1].instructions[2].bytes =
            crate::analysis::RecordBytes::from_hex("e08b40f9").unwrap(); // An unmodeled memory load.
        let doc = build(&graph, LEGACY_SCHEMA_VERSION).unwrap();
        assert!(matches!(
            doc.traces[1].stop,
            TraceStop::UnsupportedInstruction { .. }
        ));
        assert_eq!(doc.traces[1].steps.len(), 2);
    }

    #[test]
    fn contradicting_graph_or_lsda_records_cannot_authorize_the_path() {
        let mut graph = fixture();
        graph.exception_cleanup.as_mut().unwrap().blocks[0].instructions[0].bytes =
            crate::analysis::RecordBytes::from_hex("02000014").unwrap();
        let doc = build(&graph, LEGACY_SCHEMA_VERSION).unwrap();
        assert!(matches!(
            doc.traces[0].stop,
            TraceStop::ControlFlowMismatch { .. }
        ));
        assert!(doc.traces[0].steps.is_empty());
        assert_eq!(doc.traces[1].steps.len(), 5);

        graph
            .exception_cleanup
            .as_mut()
            .unwrap()
            .evidence
            .call_sites[0]
            .bytes = "0004f80400".to_owned();
        assert!(build(&graph, LEGACY_SCHEMA_VERSION).is_none());
    }

    #[test]
    fn signed_word_load_feeds_the_call_only_in_schema_two() {
        let mut graph = fixture();
        let records = &mut graph.exception_cleanup.as_mut().unwrap().blocks[1].instructions;
        records[0].bytes = crate::analysis::RecordBytes::from_hex("e8dfc539").unwrap(); // LDRSB W8, [SP, #0x177]
        records[1].bytes = crate::analysis::RecordBytes::from_hex("e00308aa").unwrap(); // MOV X0, X8
        let old = build(&graph, LEGACY_SCHEMA_VERSION).unwrap();
        assert!(old.memory_semantics.is_none());
        assert!(matches!(
            old.traces[1].stop,
            TraceStop::UnsupportedInstruction { .. }
        ));
        let doc = build(&graph, MEMORY_SCHEMA_VERSION).unwrap();
        let [load, copy, call, ..] = doc.traces[1].steps.as_slice() else {
            panic!("expected a modeled register path");
        };
        assert!(matches!(
            load.effect,
            MachineEffect::MemoryRead {
                address: RegisterValue::LandingRegister {
                    register: Register::Sp,
                    addend: 0x177
                },
                width_bytes: 1,
                signed: true,
                register_bits: 32,
                destination: Some(Register::X(8)),
                writeback: None,
            }
        ));
        let expected = RegisterValue::MemoryReadResult {
            instruction_address: 0xfcc,
            addend: 0,
        };
        assert!(matches!(
            copy.effect,
            MachineEffect::RegisterWrite { destination: Register::X(0), value } if value == expected
        ));
        assert!(matches!(
            &call.effect,
            MachineEffect::DirectCall { argument_registers, .. } if argument_registers[0] == expected
        ));
    }

    #[test]
    fn post_index_store_uses_old_base_and_discards_zero_register_state() {
        let mut state = std::array::from_fn(|index| RegisterValue::LandingRegister {
            register: register(index),
            addend: 0,
        });
        let access = memory::decode(0x3800_153f).unwrap(); // STRB WZR, [X9], #1
        let effect = model_memory(access, 0x1000, &mut state);
        let prior = RegisterValue::LandingRegister {
            register: Register::X(9),
            addend: 0,
        };
        let after = prior.add(1);
        assert!(matches!(
            effect,
            MachineEffect::MemoryWrite {
                address,
                width_bytes: 1,
                value: RegisterValue::Constant { value: 0 },
                writeback: Some(Writeback { register: Register::X(9), value })
            } if address == prior && value == after
        ));
        assert_eq!(state[9], after);
    }

    #[test]
    fn wide_immediates_respect_register_width_and_reserved_encodings() {
        assert_eq!(move_wide_immediate(0xd282_4680), Some(0x1234)); // MOVZ X0, #0x1234
        assert_eq!(move_wide_immediate(0x1280_0001), Some(0xffff_ffff)); // MOVN W1, #0
        assert_eq!(move_wide_immediate(0x92a0_0022), Some(!0x10000)); // MOVN X2, #1, LSL #16
        assert_eq!(move_wide_immediate(0x52c0_0001), None); // Unallocated W shift
        assert_eq!(move_wide_immediate(0xf280_0000), None); // MOVK preserves other lanes
    }
}
