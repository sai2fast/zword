//! Machine effects of a verified, detached ARM64 Go recovery epilogue.

use iced_x86::FlowControl;
use serde::{Deserialize, Serialize};
use yaxpeax_arm::armv8::a64::{Opcode, Operand};

use crate::aarch64::{self, INSTRUCTION_BYTES};
use crate::analysis::{
    AnalysisStatus, Block, FunctionGraph, GoPanicRecoveryEvidence, InstructionRecord,
    MAX_GO_RECOVERY_INSTRUCTIONS,
};
use crate::ir::{FunctionIr, decode_hex_into, lift_function_for_schema, supports_schema};
use crate::ssa::{FunctionSsa, build_ssa};

use super::{SourceSpan, render};

pub const SCHEMA_VERSION: u32 = 1;
const WORD_BYTES: u64 = INSTRUCTION_BYTES as u64;
const RET_X30: u32 = 0xd65f_03c0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GoRecoveryEntryState {
    /// Conditional on normal return from runtime.deferreturn. The frame,
    /// registers, and memory at entry are unknown. Execution of Go defers
    /// and the runtime's decision to return are unmodeled.
    UnknownAfterRuntimeCall,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GoRecoveryMachineEffects {
    /// Every recorded post-call instruction has exact machine IR.
    Exact,
    Partial,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoRecoveryCall {
    pub instruction: InstructionRecord,
    /// The architectural x30 value written by BL. The post-call x30 value
    /// starts unknown independently of this observed link.
    pub link_address: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoRecoveryEffectLine {
    pub text: String,
    pub source: SourceSpan,
    pub file_offset: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GoRecoveryDocument {
    pub schema_version: u32,
    pub owner_entry: u64,
    pub status: AnalysisStatus,
    pub descriptor_file_offset: u64,
    pub descriptor_bytes: String,
    pub evidence: GoPanicRecoveryEvidence,
    pub call: GoRecoveryCall,
    pub entry_state: GoRecoveryEntryState,
    pub machine_effects: GoRecoveryMachineEffects,
    pub ir: FunctionIr,
    pub ssa: FunctionSsa,
    /// Source-attributed machine pseudocode for the post-call instructions.
    /// Definition names refer to this document's independent SSA.
    pub effects: Vec<GoRecoveryEffectLine>,
}

pub(super) fn build(graph: &FunctionGraph, ir_schema: u32) -> Option<GoRecoveryDocument> {
    let cleanup = graph.exception_cleanup.as_deref()?;
    let metadata = &cleanup.evidence;
    let evidence = metadata.go_recovery.as_ref()?;
    let [block] = cleanup.blocks.as_slice() else {
        return None;
    };
    let (call, post_call) = block.instructions.split_first()?;
    let link_address = call.address.checked_add(WORD_BYTES)?;
    let size = (block.instructions.len() as u64).checked_mul(WORD_BYTES)?;
    let descriptor = u64::from(u32::from_le_bytes(decode_word(&metadata.descriptor_bytes)?));
    if !supports_schema(ir_schema)
        || graph.architecture != "aarch64"
        || !matches!(graph.format.as_str(), "elf" | "macho")
        || graph.status != AnalysisStatus::Partial
        || metadata.status != AnalysisStatus::Complete
        || metadata.ordinary_block_count != graph.blocks.len()
        || metadata.pe_scope_table.is_some()
        || metadata.lsda_address.is_some()
        || metadata.lsda_file_offset.is_some()
        || !metadata.call_sites.is_empty()
        || !(4..=MAX_GO_RECOVERY_INSTRUCTIONS).contains(&block.instructions.len())
        || block.start != evidence.entry
        || call.address != block.start
        || !block.successors.is_empty()
        || descriptor == 0
        || graph.entry.checked_add(descriptor) != Some(evidence.entry)
        || evidence.entry.checked_add(size) != Some(evidence.end)
        || evidence.end > metadata.code_end
        || (graph.entry..metadata.code_end).contains(&evidence.runtime_deferreturn.address)
        || evidence.runtime_deferreturn.name.as_deref() != Some("runtime.deferreturn")
        || evidence.runtime_deferreturn.function_flags != 0
        || metadata.call_targets != [evidence.runtime_deferreturn.address]
    {
        return None;
    }
    metadata.descriptor_file_offset.checked_add(WORD_BYTES)?;
    evidence.entry_file_offset.checked_add(size)?;
    let call_bytes = recorded_word(call)?;
    let instruction = aarch64::decode(&call_bytes).ok()?;
    let [Operand::PCOffset(displacement), ..] = instruction.operands else {
        return None;
    };
    if instruction.opcode != Opcode::BL
        || call.flow != "call"
        || call.successors[..] != [link_address]
        || call.address.checked_add_signed(displacement)
            != Some(evidence.runtime_deferreturn.address)
        || !post_call_records(post_call, link_address)
    {
        return None;
    }

    // Keeping the BL outside this graph gives the continuation its own
    // live-ins and avoids the lifter's platform call summary.
    let continuation = FunctionGraph {
        schema_version: graph.schema_version,
        stage: graph.stage.clone(),
        format: graph.format.clone(),
        architecture: graph.architecture.clone(),
        arm_mode: None,
        entry: link_address,
        limits: graph.limits,
        status: AnalysisStatus::Partial,
        boundary_confidence: graph.boundary_confidence,
        instruction_count: post_call.len(),
        blocks: vec![Block {
            start: link_address,
            instructions: post_call.to_vec(),
            successors: crate::analysis::Successors::new(),
        }],
        exception_cleanup: None,
        call_targets: Vec::new(),
        warnings: Vec::new(),
    };
    let ir = lift_function_for_schema(&continuation, ir_schema);
    let mut ssa = build_ssa(&ir);
    for instruction in ssa
        .blocks
        .iter_mut()
        .flat_map(|block| &mut block.instructions)
    {
        // The SSA engine exposes generic ABI return registers separately
        // from effects. Keep the actual RET target and memory bindings.
        instruction.integer_return_register = None;
        instruction.vector_return_register = None;
    }
    let effects = render(&ir, &ssa)
        .lines
        .into_iter()
        .filter_map(|line| {
            let source = line.source?;
            let file_offset = evidence
                .entry_file_offset
                .checked_add(source.address.checked_sub(evidence.entry)?)?;
            Some(GoRecoveryEffectLine {
                text: line.text,
                source,
                file_offset,
            })
        })
        .collect();
    let machine_effects = if ir.exact_count == post_call.len() {
        GoRecoveryMachineEffects::Exact
    } else {
        GoRecoveryMachineEffects::Partial
    };
    Some(GoRecoveryDocument {
        schema_version: SCHEMA_VERSION,
        owner_entry: graph.entry,
        status: AnalysisStatus::Partial,
        descriptor_file_offset: metadata.descriptor_file_offset,
        descriptor_bytes: metadata.descriptor_bytes.clone(),
        evidence: evidence.clone(),
        call: GoRecoveryCall {
            instruction: call.clone(),
            link_address,
        },
        entry_state: GoRecoveryEntryState::UnknownAfterRuntimeCall,
        machine_effects,
        ir,
        ssa,
        effects,
    })
}

fn decode_word(hex: &str) -> Option<[u8; INSTRUCTION_BYTES]> {
    let mut bytes = [0; INSTRUCTION_BYTES];
    if hex.len() != INSTRUCTION_BYTES * 2 {
        return None;
    }
    decode_hex_into(hex, &mut bytes)?;
    Some(bytes)
}

fn recorded_word(record: &InstructionRecord) -> Option<[u8; INSTRUCTION_BYTES]> {
    if u64::from(record.size) != WORD_BYTES || !record.address.is_multiple_of(WORD_BYTES) {
        return None;
    }
    decode_word(&record.bytes.as_str())
}

fn post_call_records(records: &[InstructionRecord], start: u64) -> bool {
    records.iter().enumerate().all(|(index, record)| {
        let Some(bytes) = recorded_word(record) else {
            return false;
        };
        let address = start + index as u64 * WORD_BYTES;
        record.address == address
            && if index + 1 == records.len() {
                record.flow == "return"
                    && record.successors.is_empty()
                    && u32::from_le_bytes(bytes) == RET_X30
            } else {
                record.flow == "next"
                    && record.successors[..] == [address + WORD_BYTES]
                    && aarch64::decode(&bytes)
                        .ok()
                        .and_then(|instruction| aarch64::flow(&instruction))
                        == Some(FlowControl::Next)
            }
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::analysis::{
        BoundaryConfidence, ExceptionCleanup, ExceptionCleanupEvidence, GoFunctionRow, Limits,
    };
    use crate::ir::{Effect, IR_SCHEMA_VERSION, Location, Value};
    use crate::ssa::{DefinitionOrigin, SsaIssue, SsaStatus, Variable};

    pub(crate) fn fixture() -> FunctionGraph {
        let entry = 0x1040;
        let instructions = [
            ("30000094", "bl 0x1100", "call"),
            ("e00340f9", "ldr x0, [sp]", "next"),
            ("fd835ff8", "ldur x29, [sp, #-8]", "next"),
            ("fe0746f8", "ldr x30, [sp], #0x60", "next"),
            ("c0035fd6", "ret", "return"),
        ]
        .into_iter()
        .enumerate()
        .map(|(index, (bytes, text, flow))| {
            let address = entry + index as u64 * WORD_BYTES;
            InstructionRecord {
                address,
                size: WORD_BYTES as u32,
                bytes: crate::analysis::RecordBytes::from_hex(bytes).unwrap(),
                text: text.to_owned(),
                flow: flow.to_owned().into(),
                successors: if flow == "return" {
                    smallvec::SmallVec::new()
                } else {
                    smallvec::smallvec![address + WORD_BYTES]
                },
                thumb_it: None,
                jump_table: None,
                go_call: None,
                pe_import: None,
                xbe_kernel_import: None,
            }
        })
        .collect::<Vec<_>>();
        FunctionGraph {
            schema_version: crate::analysis::AARCH64_LITERAL_LOAD_SCHEMA,
            stage: "reachable_disassembly".to_owned(),
            format: "macho".to_owned(),
            architecture: "aarch64".to_owned(),
            arm_mode: None,
            entry: 0x1000,
            limits: Limits {
                max_instructions: 16,
                max_blocks: 4,
            },
            status: AnalysisStatus::Partial,
            boundary_confidence: BoundaryConfidence::Verified,
            instruction_count: 6,
            blocks: vec![Block {
                start: 0x1000,
                instructions: vec![InstructionRecord {
                    address: 0x1000,
                    ..instructions.last().unwrap().clone()
                }],
                successors: smallvec::SmallVec::new(),
            }],
            exception_cleanup: Some(Box::new(ExceptionCleanup {
                evidence: ExceptionCleanupEvidence {
                    ordinary_block_count: 1,
                    code_end: 0x1080,
                    descriptor_file_offset: 0x900,
                    descriptor_bytes: "40000000".to_owned(),
                    lsda_address: None,
                    lsda_file_offset: None,
                    macho_lsda_type_table: None,
                    pe_scope_table: None,
                    go_recovery: Some(GoPanicRecoveryEvidence {
                        entry,
                        end: 0x1054,
                        entry_file_offset: 0x240,
                        runtime_deferreturn: GoFunctionRow {
                            address: 0x1100,
                            table_entry_file_offset: 0xa20,
                            function_id: 0,
                            function_id_file_offset: 0xa24,
                            function_flags: 0,
                            function_flags_file_offset: 0xa25,
                            name: Some("runtime.deferreturn".to_owned()),
                        },
                    }),
                    call_sites: Vec::new(),
                    status: AnalysisStatus::Complete,
                    call_targets: vec![0x1100],
                },
                blocks: vec![Block {
                    start: entry,
                    instructions,
                    successors: smallvec::SmallVec::new(),
                }],
            })),
            call_targets: Vec::new(),
            warnings: Vec::new(),
        }
    }

    #[test]
    fn recovery_uses_independent_live_ins_and_the_reloaded_return_address() {
        let document = build(&fixture(), IR_SCHEMA_VERSION).unwrap();
        assert_eq!(document.status, AnalysisStatus::Partial);
        assert_eq!(document.machine_effects, GoRecoveryMachineEffects::Exact);
        assert_eq!(document.call.instruction.address, 0x1040);
        assert_eq!(document.call.instruction.bytes, "30000094");
        assert_eq!(document.evidence.runtime_deferreturn.address, 0x1100);
        assert_eq!(document.call.link_address, 0x1044);
        assert_eq!(document.ir.entry, 0x1044);
        assert_eq!(document.ssa.entry, 0x1044);
        assert_eq!(document.ir.status, AnalysisStatus::Partial);
        assert_eq!(document.ir.exact_count, 4);
        assert_eq!(document.ssa.status, SsaStatus::Partial);
        assert_eq!(document.ssa.issues, [SsaIssue::SourcePartial]);
        assert_eq!(document.ssa.blocks.len(), 1);

        let pop = &document.ir.blocks[0].instructions[2];
        assert!(matches!(&pop.effects[..], [
                Effect::Write { destination: Location::Register { slice: lr }, value: Value::Read { location }, .. },
                Effect::Write { destination: Location::Register { slice: sp }, value: Value::Address { address: updated, .. }, .. },
            ] if lr.root == "x30"
                && sp.root == "sp"
                && matches!(location.as_ref(), Location::Memory { address, bits: 64 }
                    if address.base.as_ref().is_some_and(|base| base.root == "sp")
                        && address.displacement == 0)
                && updated.displacement == 0x60));
        let ret = document.ssa.blocks[0].instructions.last().unwrap();
        assert_eq!(ret.address, 0x1050);
        assert_eq!(ret.integer_return_register, None);
        assert_eq!(ret.vector_return_register, None);
        let [link] = ret.effects[0].reads.as_slice() else {
            panic!("RET should read the reloaded link register");
        };
        let link = &document.ssa.definitions[*link as usize];
        assert!(matches!(&link.variable, Variable::Register { root } if root == "x30"));
        assert!(matches!(
            link.origin,
            DefinitionOrigin::Effect {
                instruction: 0x104c,
                ..
            }
        ));
        let memory = &document.ssa.definitions[ret.memory_at_return.unwrap() as usize];
        assert_eq!(memory.variable, Variable::Memory);
        assert_eq!(memory.origin, DefinitionOrigin::LiveIn);
        assert!(document.effects.iter().all(|line| {
            (0x1044..0x1054).contains(&line.source.address)
                && line.file_offset == 0x240 + line.source.address - 0x1040
                && !line.text.contains("x0 =")
        }));
        assert!(document.effects.iter().any(|line| {
            line.source.address == 0x1050
                && line.source.bytes == "c0035fd6"
                && line.text.contains("return_to_address(")
        }));
        assert!(
            document
                .effects
                .iter()
                .any(|line| line.text.contains("load64("))
        );
    }

    #[test]
    fn recovery_rejects_a_mismatched_target_and_disguised_post_call_transfer() {
        let mut graph = fixture();
        let cleanup = graph.exception_cleanup.as_mut().unwrap();
        cleanup.blocks[0].instructions[0].bytes =
            crate::analysis::RecordBytes::from_hex("31000094").unwrap();
        assert!(build(&graph, IR_SCHEMA_VERSION).is_none());
        let cleanup = graph.exception_cleanup.as_mut().unwrap();
        cleanup.blocks[0].instructions[0].bytes =
            crate::analysis::RecordBytes::from_hex("30000094").unwrap();
        cleanup.blocks[0].instructions[1].bytes =
            crate::analysis::RecordBytes::from_hex("30000094").unwrap();
        assert!(build(&graph, IR_SCHEMA_VERSION).is_none());
    }
}
