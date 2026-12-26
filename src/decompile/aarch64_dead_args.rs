//! AAPCS64 callee-dead-argument proof, modeled on Kuna's `calleedeadarg`.
//!
//! For a direct callee, walk from its entry up to a small instruction/cut
//! budget and compute which argument registers (`x0..x7`, `v0..v7`) are
//! demonstrably written before any read on every path before control leaves
//! straight-line code (call, return, indirect branch, opaque effect, or
//! missing edge).
//!
//! Requiring an explicit write rather than merely the absence of a read keeps
//! stubs and `ret`-only placeholders intact. Callers pair this proof with
//! [`is_leftover_call_result`] so caller-placed arguments are never dropped.

use std::collections::{HashMap, HashSet};

use crate::analysis::Limits;
use crate::image::Image;
use crate::ir::{ControlTarget, Effect, FunctionIr, LiftStatus, Location};
use crate::ssa::{Variable, effect_variables};

use super::hir::{Function, Op, ValueId};

/// Bounds of one entry-liveness probe. Most argument-free prologues overwrite
/// unused entry registers well before their first call or branch.
const PROBE_LIMITS: Limits = Limits {
    max_instructions: 192,
    max_blocks: 32,
};
const MAX_PROBE_INSTRUCTIONS: usize = 192;
const MAX_CUTS: usize = 64;
const MAX_STATES: usize = 256;

pub(crate) fn arg_bit(root: &str) -> Option<u16> {
    Some(match root {
        "x0" => 1 << 0,
        "x1" => 1 << 1,
        "x2" => 1 << 2,
        "x3" => 1 << 3,
        "x4" => 1 << 4,
        "x5" => 1 << 5,
        "x6" => 1 << 6,
        "x7" => 1 << 7,
        "v0" => 1 << 8,
        "v1" => 1 << 9,
        "v2" => 1 << 10,
        "v3" => 1 << 11,
        "v4" => 1 << 12,
        "v5" => 1 << 13,
        "v6" => 1 << 14,
        "v7" => 1 << 15,
        _ => return None,
    })
}

fn variable_bit(var: &Variable) -> Option<u16> {
    match var {
        Variable::Register { root } => arg_bit(root),
        _ => None,
    }
}

fn write_bit(effect: &Effect) -> Option<u16> {
    let Effect::Write {
        destination: Location::Register { slice },
        zero_extend_upper,
        ..
    } = effect
    else {
        return None;
    };
    let bit = arg_bit(&slice.root)?;
    if bit < (1 << 8) {
        // Writing wN zero-extends into all 64 bits of xN on AArch64.
        (slice.bits == 64 || (slice.low_bit == 0 && slice.bits == 32 && *zero_extend_upper))
            .then_some(bit)
    } else {
        // Only credit a vector write when it replaces the whole register or
        // explicitly clears upper lanes.
        (slice.bits == 128 || (slice.low_bit == 0 && *zero_extend_upper)).then_some(bit)
    }
}

fn is_cut_effect(effect: &Effect) -> bool {
    matches!(
        effect,
        Effect::Call { .. }
            | Effect::AbiCall { .. }
            | Effect::Return { .. }
            | Effect::RegisterReturn { .. }
            | Effect::Opaque { .. }
            | Effect::BoundedOpaque { .. }
            | Effect::Aarch64Trap { .. }
            | Effect::Aarch64System { .. }
            | Effect::Branch {
                target: ControlTarget::Indirect { .. },
                ..
            }
    )
}

/// Probe `entry` in `image` and return a bitmask of AAPCS64 argument registers
/// (`x0..x7` in bits `0..8`, `v0..v7` in bits `8..16`) guaranteed to be written
/// before any read on every path from entry. Returns `0` whenever the walk
/// cannot prove a register dead.
pub fn probe(image: &Image, entry: u64) -> u16 {
    if !image.is_executable_address(entry) {
        return 0;
    }
    let Ok(graph) = crate::analysis::analyze_function_with_profile(
        image,
        entry,
        PROBE_LIMITS,
        super::callee_reads::pinned_analysis_profile(image),
        None,
    ) else {
        return 0;
    };
    let ir = crate::ir::lift_function_for_schema_x1(
        &graph,
        super::profile::current().ir_schema,
        image.uses_arm64e_x1_decoder(),
    );
    if image.capture_failure().is_some() {
        return 0;
    }
    dead_entry_args(&ir)
}

/// Pure entry-liveness proof over a lifted AAPCS64 [`FunctionIr`].
///
/// Works on partial graphs as well as complete ones because every missing
/// successor, call, return, indirect branch, or opaque effect acts as a cut
/// that requires the register to already have been written on that path.
pub fn dead_entry_args(ir: &FunctionIr) -> u16 {
    if ir.blocks.is_empty() {
        return 0;
    }
    let mut by_start: HashMap<u64, usize> = HashMap::with_capacity(ir.blocks.len());
    for (index, block) in ir.blocks.iter().enumerate() {
        by_start.insert(block.start, index);
    }
    let Some(&entry_idx) = by_start.get(&ir.entry) else {
        return 0;
    };
    let mut work: Vec<(usize, u16)> = vec![(entry_idx, 0)];
    let mut seen: HashSet<(usize, u16)> = HashSet::new();
    let mut must_written: u16 = u16::MAX;
    let mut read_before_write: u16 = 0;
    let mut cuts: usize = 0;
    let mut steps: usize = 0;

    while let Some((block_idx, mut written)) = work.pop() {
        if seen.len() >= MAX_STATES {
            return 0;
        }
        if !seen.insert((block_idx, written)) {
            continue;
        }
        let block = &ir.blocks[block_idx];
        let mut terminated = false;
        let mut branch_targets: Vec<u64> = Vec::new();
        let mut unconditional = false;

        for insn in &block.instructions {
            steps += 1;
            if steps > MAX_PROBE_INSTRUCTIONS {
                return 0;
            }
            if insn.status == LiftStatus::Opaque {
                must_written &= written;
                cuts += 1;
                terminated = true;
                break;
            }
            let mut insn_reads: u16 = 0;
            let mut insn_writes: u16 = 0;
            let mut hit_cut = false;
            let mut parse_failed = false;

            for effect in &insn.effects {
                if let Effect::Aarch64PointerAuth {
                    pointer,
                    modifier,
                    modifier2,
                    destination,
                    ..
                } = effect
                {
                    let mut read_ir = |val: &crate::ir::Value| {
                        if let crate::ir::Value::Read { location } = val
                            && let Location::Register { slice } = location.as_ref()
                            && let Some(bit) = arg_bit(&slice.root)
                        {
                            insn_reads |= bit;
                        }
                    };
                    read_ir(pointer);
                    if let Some(m) = modifier {
                        read_ir(m);
                    }
                    if let Some(m) = modifier2 {
                        read_ir(m);
                    }
                    if let Some(slice) = destination
                        && let Some(bit) = arg_bit(&slice.root)
                        && slice.bits == 64
                    {
                        insn_writes |= bit;
                    }
                    continue;
                }
                if let Some((reads, _)) = effect_variables(effect, ir.schema_version) {
                    for var in reads {
                        if let Some(bit) = variable_bit(&var) {
                            insn_reads |= bit;
                        }
                    }
                } else {
                    parse_failed = true;
                }
                if is_cut_effect(effect) {
                    hit_cut = true;
                }
                if let Some(bit) = write_bit(effect) {
                    insn_writes |= bit;
                }
                match effect {
                    Effect::Branch {
                        target: ControlTarget::Direct { address },
                        condition,
                    } => {
                        branch_targets.push(*address);
                        if condition.is_none() {
                            unconditional = true;
                        }
                    }
                    Effect::Aarch64Branch { target, .. } => {
                        branch_targets.push(*target);
                    }
                    _ => {}
                }
            }

            // A partial instruction whose semantics could not be analyzed stops
            // the walk conservatively without crediting any writes.
            if parse_failed || (insn.status != LiftStatus::Exact && !hit_cut) {
                read_before_write |= insn_reads & !written;
                must_written &= written;
                cuts += 1;
                terminated = true;
                break;
            }

            read_before_write |= insn_reads & !written;
            if hit_cut {
                must_written &= written;
                cuts += 1;
                if cuts > MAX_CUTS || (must_written & !read_before_write) == 0 {
                    return 0;
                }
                terminated = true;
                break;
            }

            written |= insn_writes;
            if unconditional {
                terminated = true;
                break;
            }
        }

        if terminated {
            if !branch_targets.is_empty() && unconditional {
                for target in branch_targets {
                    match by_start.get(&target) {
                        Some(&next) => work.push((next, written)),
                        None => {
                            must_written &= written;
                            cuts += 1;
                        }
                    }
                }
            }
            if cuts > MAX_CUTS || (must_written & !read_before_write) == 0 {
                return 0;
            }
            continue;
        }

        let mut nexts: Vec<u64> = branch_targets;
        for &succ in &block.successors {
            if !nexts.contains(&succ) {
                nexts.push(succ);
            }
        }
        if nexts.is_empty() {
            must_written &= written;
            cuts += 1;
            if cuts > MAX_CUTS || (must_written & !read_before_write) == 0 {
                return 0;
            }
            continue;
        }
        for target in nexts {
            match by_start.get(&target) {
                Some(&next) => work.push((next, written)),
                None => {
                    must_written &= written;
                    cuts += 1;
                    if cuts > MAX_CUTS || (must_written & !read_before_write) == 0 {
                        return 0;
                    }
                }
            }
        }
    }

    if cuts == 0 {
        return 0;
    }
    must_written & !read_before_write
}

/// Whether `value` comes strictly from an earlier call's return value (never
/// from a constant, parameter, load, or caller-computed expression).
///
/// Mirrors Kuna's `is_leftover_call_result`: dropping only leftover call
/// results ensures caller-placed arguments are never erased even if a callee
/// ignores them.
pub fn is_leftover_call_result(function: &Function, value: ValueId) -> bool {
    fn visit(function: &Function, id: ValueId, depth: u8, seen: &mut Vec<ValueId>) -> bool {
        if depth > 4 || seen.len() >= 16 {
            return false;
        }
        if seen.contains(&id) {
            return false;
        }
        seen.push(id);
        match &function.value(id).op {
            Op::CallResult { .. } => true,
            Op::Result { of, .. } => matches!(function.value(*of).op, Op::Call(_)),
            Op::Ext { v, .. } | Op::Extract { lo: 0, v } => visit(function, *v, depth + 1, seen),
            Op::Insert { lo: 0, v, .. } => visit(function, *v, depth + 1, seen),
            Op::Phi { inputs, .. } if !inputs.is_empty() => inputs
                .iter()
                .all(|&(_, input)| visit(function, input, depth + 1, seen)),
            _ => false,
        }
    }
    let mut seen = Vec::new();
    visit(function, value, 0, &mut seen)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::AnalysisStatus;
    use crate::ir::{
        CallConvention, InstructionBytes, InstructionIr, IrBlock, RegisterSlice, Value,
    };

    fn reg(root: &str, bits: u16) -> Location {
        Location::Register {
            slice: RegisterSlice {
                root: root.into(),
                low_bit: 0,
                bits: bits as u8,
            },
        }
    }

    fn write_const(root: &str, bits: u16, imm: u64, zero_extend_upper: bool) -> Effect {
        Effect::Write {
            destination: reg(root, bits),
            value: Value::Constant { bits, value: imm },
            zero_extend_upper,
        }
    }

    fn read_write(dst: &str, src: &str, bits: u16) -> Effect {
        Effect::Write {
            destination: reg(dst, bits),
            value: Value::Read {
                location: Box::new(reg(src, bits)),
            },
            zero_extend_upper: bits == 32,
        }
    }

    fn insn(addr: u64, status: LiftStatus, effects: Vec<Effect>) -> InstructionIr {
        InstructionIr {
            address: addr,
            size: 4,
            bytes: InstructionBytes::from("00000000"),
            status,
            effects,
            pe_import: None,
        }
    }

    fn ir_of(blocks: Vec<IrBlock>, status: AnalysisStatus) -> FunctionIr {
        FunctionIr {
            schema_version: crate::ir::IR_SCHEMA_VERSION,
            source_schema_version: 1,
            entry: blocks[0].start,
            status,
            boundary_confidence: crate::analysis::BoundaryConfidence::Inferred,
            blocks,
            exact_count: 0,
            partial_count: 0,
            opaque_count: 0,
            lift_coverage: Vec::new(),
        }
    }

    fn abi_call(target: u64) -> Effect {
        Effect::AbiCall {
            convention: CallConvention::Aapcs64,
            target: ControlTarget::Direct { address: target },
            link_address: None,
            go_evidence: None,
        }
    }

    fn ret() -> Effect {
        Effect::Return { stack_pop_bytes: 0 }
    }

    #[test]
    fn proves_overwritten_x0_dead_before_direct_call_even_when_partial() {
        let ir = ir_of(
            vec![IrBlock {
                start: 0x1000,
                successors: vec![],
                instructions: vec![
                    insn(
                        0x1000,
                        LiftStatus::Exact,
                        vec![write_const("x0", 64, 0x2000, false)],
                    ),
                    insn(0x1004, LiftStatus::Partial, vec![abi_call(0x3000)]),
                ],
            }],
            AnalysisStatus::Partial,
        );
        assert_eq!(dead_entry_args(&ir), arg_bit("x0").unwrap());
    }

    #[test]
    fn ret_only_callee_proves_nothing_dead() {
        let ir = ir_of(
            vec![IrBlock {
                start: 0x1000,
                successors: vec![],
                instructions: vec![insn(0x1000, LiftStatus::Exact, vec![ret()])],
            }],
            AnalysisStatus::Complete,
        );
        assert_eq!(dead_entry_args(&ir), 0);
    }

    #[test]
    fn read_before_write_and_branch_without_write_veto_register() {
        let read_first = ir_of(
            vec![IrBlock {
                start: 0x1000,
                successors: vec![],
                instructions: vec![
                    insn(0x1000, LiftStatus::Exact, vec![read_write("x0", "x0", 64)]),
                    insn(
                        0x1004,
                        LiftStatus::Exact,
                        vec![write_const("x0", 64, 0, false)],
                    ),
                    insn(0x1008, LiftStatus::Exact, vec![ret()]),
                ],
            }],
            AnalysisStatus::Complete,
        );
        assert_eq!(dead_entry_args(&read_first), 0);

        let one_branch_only = ir_of(
            vec![
                IrBlock {
                    start: 0x1000,
                    successors: vec![0x1008, 0x1010],
                    instructions: vec![insn(
                        0x1000,
                        LiftStatus::Exact,
                        vec![Effect::Aarch64Branch {
                            target: 0x1010,
                            condition: crate::ir::Aarch64Condition::Nzcv { code: 0 },
                        }],
                    )],
                },
                IrBlock {
                    start: 0x1008,
                    successors: vec![],
                    instructions: vec![
                        insn(
                            0x1008,
                            LiftStatus::Exact,
                            vec![write_const("x0", 64, 1, false)],
                        ),
                        insn(0x100c, LiftStatus::Exact, vec![ret()]),
                    ],
                },
                IrBlock {
                    start: 0x1010,
                    successors: vec![],
                    instructions: vec![insn(0x1010, LiftStatus::Exact, vec![ret()])],
                },
            ],
            AnalysisStatus::Complete,
        );
        assert_eq!(dead_entry_args(&one_branch_only), 0);
    }

    #[test]
    fn endless_loop_without_cuts_proves_nothing_dead() {
        let ir = ir_of(
            vec![IrBlock {
                start: 0x1000,
                successors: vec![0x1000],
                instructions: vec![
                    insn(
                        0x1000,
                        LiftStatus::Exact,
                        vec![write_const("x0", 64, 0, false)],
                    ),
                    insn(
                        0x1004,
                        LiftStatus::Exact,
                        vec![Effect::Branch {
                            target: ControlTarget::Direct { address: 0x1000 },
                            condition: None,
                        }],
                    ),
                ],
            }],
            AnalysisStatus::Complete,
        );
        assert_eq!(dead_entry_args(&ir), 0);
    }

    #[test]
    fn w0_zero_extending_write_kills_x0_but_partial_v0_does_not_kill_v0() {
        let ir = ir_of(
            vec![IrBlock {
                start: 0x1000,
                successors: vec![],
                instructions: vec![
                    insn(
                        0x1000,
                        LiftStatus::Exact,
                        vec![write_const("x0", 32, 0, true)],
                    ),
                    insn(
                        0x1004,
                        LiftStatus::Exact,
                        vec![write_const("v0", 64, 0, false)],
                    ),
                    insn(0x1008, LiftStatus::Exact, vec![ret()]),
                ],
            }],
            AnalysisStatus::Complete,
        );
        assert_eq!(dead_entry_args(&ir), arg_bit("x0").unwrap());
    }

    #[test]
    fn pacibsp_prologue_still_proves_overwritten_x0_dead() {
        let pacibsp = Effect::Aarch64PointerAuth {
            op: crate::ir::Aarch64PacOp::Sign,
            key: crate::ir::Aarch64PacKey::Ib,
            pointer: Value::Read {
                location: Box::new(reg("x30", 64)),
            },
            modifier: Some(Box::new(Value::Read {
                location: Box::new(reg("sp", 64)),
            })),
            modifier2: None,
            destination: Some(RegisterSlice {
                root: "x30".into(),
                low_bit: 0,
                bits: 64,
            }),
        };
        let ir = ir_of(
            vec![IrBlock {
                start: 0x1000,
                successors: vec![],
                instructions: vec![
                    insn(0x1000, LiftStatus::Exact, vec![pacibsp]),
                    insn(
                        0x1004,
                        LiftStatus::Exact,
                        vec![write_const("x0", 64, 0x2000, false)],
                    ),
                    insn(0x1008, LiftStatus::Partial, vec![abi_call(0x3000)]),
                ],
            }],
            AnalysisStatus::Partial,
        );
        assert_eq!(dead_entry_args(&ir), arg_bit("x0").unwrap());
    }
}
