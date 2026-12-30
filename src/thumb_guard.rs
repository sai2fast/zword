//! Thumb IT with conditional memory traffic. Keep the IT halfword as
//! the guard. The two paths contain only the instructions that execute
//! under each predicate, at their real addresses. In particular a false
//! predicate never reads a peripheral, advances SP or writes memory.
//! Do not manufacture a select on a load, or a read/modify/write store.
use super::{
    Arm32Condition, ControlTarget, Effect, FunctionIr, InstructionIr, IrBlock, LiftStatus, arm32_ir,
};
use crate::analysis::{AnalysisStatus, FunctionGraph, InstructionRecord};
use crate::arm32::ArmMode;
use crate::thumb_it::{ThumbItState, ThumbItStep};
use iced_x86::FlowControl;

struct Run {
    end: usize,
    held: u8,
    sides: [Vec<InstructionIr>; 2],
    exits: [u64; 2],
    resume: u64,
}

fn run(source: &[InstructionRecord], block: &IrBlock, start: usize, schema: u32) -> Option<Run> {
    let marker = &source[start];
    if marker.flow != "thumb_it"
        || marker.thumb_it.is_some()
        || marker.size != 2
        || !marker.address.is_multiple_of(2)
        || block.instructions[start].effects != [Effect::Nop]
        || marker.successors[..] != [marker.address.checked_add(2)?]
    {
        return None;
    }
    // Replay the encoded mask. Never trust stale slot metadata or join
    // a broken IT sequence across a block entry.
    let mut state = ThumbItState::default();
    if !matches!(
        state.step(
            marker.address,
            marker.bytes.as_slice(),
            Some(FlowControl::Next)
        ),
        ThumbItStep::Instruction { it_start: true, .. }
    ) {
        return None;
    }
    let held = state.slot_at(marker.address + 2)?.condition;
    if held >= 14 {
        return None;
    }
    let mut sides = [Vec::new(), Vec::new()];
    let mut destinations = [None; 2];
    let mut changes = false;
    let mut end = start + 1;
    let mut resume = marker.address + 2;
    while state.active() {
        let record = source.get(end)?;
        if record.address != resume || record.bytes.as_slice().len() != record.size as usize {
            return None;
        }
        let old = &block.instructions[end];
        let branch = record.flow == "conditional_branch";
        let flow = if branch {
            FlowControl::UnconditionalBranch
        } else {
            FlowControl::Next
        };
        let ThumbItStep::Instruction {
            slot: Some(slot), ..
        } = state.step(record.address, record.bytes.as_slice(), Some(flow))
        else {
            return None;
        };
        if Some(slot) != record.thumb_it || slot.condition >> 1 != held >> 1 {
            return None;
        }
        let side = usize::from(slot.condition != held);
        resume = resume.checked_add(u64::from(record.size))?;
        let ir = if branch {
            // The original lift already checked the Thumb branch bytes,
            // mode and both successor addresses against the graph.
            let [
                Effect::Arm32Branch {
                    target,
                    condition: Arm32Condition::Nzcv { code },
                },
            ] = old.effects.as_slice()
            else {
                return None;
            };
            if !slot.last
                || *code != slot.condition
                || end + 1 != source.len()
                || old.status != LiftStatus::Exact
                || block.successors.len() != 2
                || !block.successors.contains(target)
                || !block.successors.contains(&resume)
                || *target == resume
            {
                return None;
            }
            destinations[side] = Some(*target);
            let mut ir = old.clone();
            ir.effects = vec![Effect::Branch {
                target: ControlTarget::Direct { address: *target },
                condition: None,
            }];
            ir
        } else {
            if record.flow != "next" || record.successors[..] != [resume] {
                return None;
            }
            // Keep IT state so Thumb16 setflags = !InITBlock() remains
            // false. Only the condition changes, on the taken side.
            let mut always = record.clone();
            always.thumb_it.as_mut()?.condition = 14;
            let ir = arm32_ir::lift_record_with(&always, ArmMode::Thumb, schema, true, false);
            if ir.status != LiftStatus::Exact
                || ir.effects.is_empty()
                || !ir.effects.iter().all(|e| {
                    matches!(
                        e,
                        Effect::Write { .. }
                            | Effect::Nop
                            | Effect::StorePair { .. }
                            | Effect::StoreWords32 { .. }
                            | Effect::DiscardLoad { .. }
                    )
                })
            {
                return None;
            }
            ir
        };
        changes |= old.status != LiftStatus::Exact;
        sides[side].push(ir);
        end += 1;
    }
    if !changes
        || (end == source.len() && destinations == [None, None] && block.successors != [resume])
        || source.get(end).is_some_and(|next| next.address != resume)
    {
        return None;
    }
    Some(Run {
        end,
        held,
        sides,
        exits: destinations.map(|v| v.unwrap_or(resume)),
        resume,
    })
}

fn expand(source: &[InstructionRecord], block: IrBlock, schema: u32) -> Vec<IrBlock> {
    let mut parts = Vec::new();
    let mut pos = 0;
    let mut first = 0;
    while pos < source.len() {
        let Some(plan) = run(source, &block, pos, schema) else {
            pos += 1;
            continue;
        };
        let mut head = block.instructions[first..=pos].to_vec();
        let skip = plan.sides[1].first().map_or(plan.resume, |i| i.address);
        head.last_mut().unwrap().effects = vec![Effect::Arm32Branch {
            condition: Arm32Condition::Nzcv {
                code: plan.held ^ 1,
            },
            target: skip,
        }];
        parts.push(IrBlock {
            start: source[first].address,
            successors: vec![source[pos + 1].address, skip],
            instructions: head,
        });
        for (instructions, exit) in plan.sides.into_iter().zip(plan.exits) {
            if !instructions.is_empty() {
                parts.push(IrBlock {
                    start: instructions[0].address,
                    successors: vec![exit],
                    instructions,
                });
            }
        }
        pos = plan.end;
        first = pos;
    }
    if first == 0 {
        return vec![block];
    }
    if first < source.len() {
        parts.push(IrBlock {
            start: source[first].address,
            successors: block.successors,
            instructions: block.instructions[first..].to_vec(),
        });
    }
    parts
}

/// Analysis already splits a guarded return into a conditional branch.
/// In the absence of an ordinary IT group, only an unresolved BX can
/// need this pass. Keep the existing profile for all other returns.
pub(crate) fn needs_thumb_guard_pass(graph: &FunctionGraph) -> bool {
    if graph.arm_mode != Some(ArmMode::Thumb)
        || graph.architecture != "arm"
        || !matches!(graph.format.as_str(), "elf" | "raw_firmware")
    {
        return false;
    }
    let mut guarded_return = false;
    for r in graph.blocks.iter().flat_map(|b| &b.instructions) {
        if r.flow == "thumb_it" {
            return true;
        }
        guarded_return |= r.flow == "conditional_branch"
            && r.size == 2
            && crate::thumb_it::is_thumb_it_start(r.bytes.as_slice());
    }
    guarded_return
        && graph
            .blocks
            .iter()
            .filter_map(|b| b.instructions.last())
            .any(|r| arm32_ir::unresolved_thumb_bx(r).is_some())
}

pub(super) fn apply(graph: &FunctionGraph, ir: &mut FunctionIr, schema: u32) {
    if !needs_thumb_guard_pass(graph)
        || schema < super::ARM32_INDIRECT_IR_SCHEMA_VERSION
        || graph.blocks.len() != ir.blocks.len()
        || graph.blocks.iter().zip(&ir.blocks).any(|(a, b)| {
            a.start != b.start
                || a.instructions.len() != b.instructions.len()
                || a.instructions
                    .iter()
                    .zip(&b.instructions)
                    .any(|(r, i)| r.address != i.address)
        })
    {
        return;
    }
    ir.blocks = std::mem::take(&mut ir.blocks)
        .into_iter()
        .zip(&graph.blocks)
        .flat_map(|(mut b, original)| {
            if let (Some(record), Some(insn)) =
                (original.instructions.last(), b.instructions.last_mut())
            {
                arm32_ir::bound_thumb_bx(record, insn);
            }
            expand(&original.instructions, b, schema)
        })
        .collect();
    // Every input instruction is still present exactly once.
    ir.exact_count = 0;
    ir.partial_count = 0;
    ir.opaque_count = 0;
    for inst in ir.blocks.iter().flat_map(|b| &b.instructions) {
        match inst.status {
            LiftStatus::Exact => ir.exact_count += 1,
            LiftStatus::Partial => ir.partial_count += 1,
            LiftStatus::Opaque => ir.opaque_count += 1,
        }
    }
    if ir.partial_count == 0 && ir.opaque_count == 0 && graph.status == AnalysisStatus::Complete {
        ir.status = AnalysisStatus::Complete;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::RecordBytes;
    use crate::thumb_it::ThumbItSlot;

    fn sample(mask: &str, body: &[(&str, u8)]) -> (Vec<InstructionRecord>, IrBlock) {
        let mut records = Vec::new();
        let mut pc = 0x1000;
        for (n, (hex, condition)) in std::iter::once((mask, 14))
            .chain(body.iter().copied())
            .enumerate()
        {
            let size = (hex.len() / 2) as u32;
            let next = pc + u64::from(size);
            records.push(InstructionRecord {
                address: pc,
                size,
                bytes: RecordBytes::from_hex(hex).unwrap(),
                flow: if n == 0 { "thumb_it" } else { "next" }.to_owned().into(),
                text: String::new(),
                successors: vec![next].into(),
                jump_table: None,
                go_call: None,
                pe_import: None,
                xbe_kernel_import: None,
                thumb_it: (n > 0).then_some(ThumbItSlot {
                    origin: 0x1000,
                    condition,
                    last: n == body.len(),
                }),
            });
            pc = next;
        }
        let instructions = records
            .iter()
            .map(|r| {
                arm32_ir::lift_record_with(
                    r,
                    ArmMode::Thumb,
                    super::super::IR_SCHEMA_VERSION,
                    true,
                    false,
                )
            })
            .collect();
        (
            records,
            IrBlock {
                start: 0x1000,
                successors: vec![pc],
                instructions,
            },
        )
    }

    #[test]
    fn thumb_guard_store_and_load_only_run_on_the_taken_edge() {
        // ITT EQ; STR r0,[r1]; LDR r2,[r1].
        let (r, b) = sample("04bf", &[("0860", 0), ("0a68", 0)]);
        let v = expand(&r, b, super::super::IR_SCHEMA_VERSION);
        assert_eq!(v.len(), 2);
        assert_eq!(v[0].successors, [0x1002, 0x1006]);
        assert!(matches!(
            v[0].instructions[0].effects.as_slice(),
            [Effect::Arm32Branch {
                condition: Arm32Condition::Nzcv { code: 1 },
                target: 0x1006
            }]
        ));
        assert_eq!(v[1].successors, [0x1006]);
        assert_eq!(v[1].instructions.len(), 2);
        assert!(matches!(
            v[1].instructions[0].effects.as_slice(),
            [Effect::Write {
                destination: super::super::Location::Memory { .. },
                ..
            }]
        ));
        assert!(
            v[1].instructions
                .iter()
                .all(|i| i.status == LiftStatus::Exact)
        );
    }
    #[test]
    fn thumb_guard_inverse_slots_are_disjoint() {
        let (r, b) = sample("0cbf", &[("0860", 0), ("0a68", 1)]);
        let v = expand(&r, b, super::super::IR_SCHEMA_VERSION);
        assert_eq!(v.len(), 3);
        assert_eq!(v[0].successors, [0x1002, 0x1004]);
        for i in [1usize, 2] {
            assert_eq!(v[i].instructions.len(), 1);
            assert_eq!(v[i].start, 0x1000 + 2 * i as u64);
            assert_eq!(v[i].successors, [0x1006]);
        }
    }
    #[test]
    fn thumb_guard_rejects_stale_masks_missing_slots_and_flag_writes() {
        for (mask, a, c) in [
            ("04bf", "0860", 1),
            ("02bf", "0860", 0),
            ("04bf", "0028", 0),
        ] {
            let (r, b) = sample(mask, &[(a, 0), ("0a68", c)]);
            assert_eq!(expand(&r, b, super::super::IR_SCHEMA_VERSION).len(), 1);
        }
        let (mut r, b) = sample("08bf", &[("0860", 0)]);
        r[1].successors = vec![0x1234].into();
        assert_eq!(expand(&r, b, super::super::IR_SCHEMA_VERSION).len(), 1);
    }
}
