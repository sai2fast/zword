//! Bounded composition of Thumb floating point lane observations.
//!
//! Read, overwrite and pass-through are separate facts. A callee that
//! passes a lane through asks its caller's continuation what happens next.
//! Normal-return paths only. This evidence is deliberately independent of
//! both source signature selection and the completion gates.

use super::{Lanes, READ, RETURN, UNKNOWN, WRITE, call, lanes, node};
use crate::analysis::{AnalysisProfile, FunctionGraph, Limits, analyze_function_with_profile};
use crate::arm32::{ArmLocation, ArmMode};
use crate::image::Image;
use crate::ir::{ControlTarget, Effect, FunctionIr, InstructionIr, LiftStatus, Value};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

const FUNCTIONS: usize = 16;
const DEPTH: usize = 4;
const LIMITS: Limits = Limits {
    max_instructions: 256,
    max_blocks: 64,
};
const MAX_PATH: usize = 128;
const MAX_EDGES: usize = 16384;

// RETURN represents the empty trace for a lane. The first member of a
// nonempty trace is a READ or WRITE. The second array tracks whether it
// contains a write at all, even when the lane was read first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Flow {
    first: Lanes,
    changed: Lanes,
}
impl Flow {
    const EMPTY: Self = Self {
        first: [RETURN; 8],
        changed: [RETURN; 8],
    };
    const OPEN: Self = Self {
        first: [UNKNOWN; 8],
        changed: [UNKNOWN; 8],
    };
    fn union(mut self, rhs: Self) -> Self {
        for i in 0..8 {
            self.first[i] |= rhs.first[i];
            self.changed[i] |= rhs.changed[i];
        }
        self
    }
    fn then(mut self, rhs: Self) -> Self {
        for i in 0..8 {
            let pass = |x: u8, y: u8| (x & !RETURN) | if x & RETURN != 0 { y } else { 0 };
            self.first[i] = pass(self.first[i], rhs.first[i]);
            self.changed[i] = pass(rhs.changed[i], self.changed[i]);
        }
        self
    }
    fn paths(self) -> Masks {
        let mask = |v: Lanes, k: u8| {
            v.into_iter()
                .enumerate()
                .fold(0u8, |m, (n, w)| if w == k { m | (1 << n) } else { m })
        };
        Masks {
            reads_before_write: mask(self.first, READ),
            overwrites_before_read: mask(self.first, WRITE),
            preserves_without_read: mask(self.first, RETURN),
            written: mask(self.changed, WRITE),
            unchanged: mask(self.changed, RETURN),
            first_access_open: !(mask(self.first, READ)
                | mask(self.first, WRITE)
                | mask(self.first, RETURN)),
            write_open: !(mask(self.changed, WRITE) | mask(self.changed, RETURN)),
        }
    }
}

#[derive(Debug, Serialize)]
pub(crate) struct Masks {
    reads_before_write: u8,
    overwrites_before_read: u8,
    preserves_without_read: u8,
    written: u8,
    unchanged: u8,
    first_access_open: u8,
    write_open: u8,
}
#[derive(Debug, Serialize)]
pub(crate) struct Link {
    address: u64,
    target: Option<u64>,
    callee: Option<Masks>,
    continuation: Masks,
    argument_read_after_caller_definition: u8,
    callee_write_read_by_continuation: u8,
}

/// A local producer before an unconditional jump and an observed read
/// of that lane from its successor. This does not classify the jump as
/// a tail call or establish a function boundary.
#[derive(Debug, Serialize)]
pub(crate) struct Forwarded {
    address: u64,
    successor: u64,
    read_after_definition: u8,
}

#[derive(Debug, Serialize)]
pub(crate) struct Report {
    entry: Masks,
    sites: Vec<Link>,
    jumps: Vec<Forwarded>,
    examined: usize,
}

#[derive(Debug, Clone, Copy)]
struct Step {
    flow: Flow,
    next: [Option<u64>; 2],
    // Terminate a block-local producer proof at any call.
    boundary: bool,
}

fn writes(i: &InstructionIr, schema: u32) -> Option<u8> {
    let mut w = Some(0u8);
    for e in &i.effects {
        if matches!(
            e,
            Effect::Nop
                | Effect::Branch { .. }
                | Effect::Arm32Branch { .. }
                | Effect::Arm32Return { .. }
        ) {
            continue;
        }
        if !super::super::arm_vectors::accesses(
            e,
            schema,
            &mut |_, _, _, _| {},
            &mut |r, lo, bits, conditional| {
                w = w.and_then(|n| {
                    let x = lanes(r, lo, bits)?;
                    (!conditional || x == 0).then_some(n | x)
                });
            },
        ) {
            return None;
        }
    }
    w
}

fn local(i: &InstructionIr, schema: u32) -> Option<Step> {
    use crate::ir::{Arm32SystemOp, Location};
    let after = i.address.checked_add(u64::from(i.size))?;
    if i.status != LiftStatus::Exact || i.effects.is_empty() {
        return None;
    }
    let next = [Some(after), None];
    match i.effects.as_slice() {
        [
            Effect::Arm32System {
                op: Arm32SystemOp::InterruptMask,
                ..
            },
        ] => {
            return Some(Step {
                flow: Flow::EMPTY,
                next,
                boundary: false,
            });
        }
        // Both arms of a select might be used, but neither operand alone
        // proves a read on all paths. Do not infer a kill when one arm
        // retains the previous destination.
        [
            Effect::Write {
                destination: Location::Register { slice },
                value: Value::Select { .. },
                ..
            },
        ] => {
            let mut touched = lanes(&slice.root, u16::from(slice.low_bit), u16::from(slice.bits))?;
            if !super::super::arm_vectors::accesses(
                &i.effects[0],
                schema,
                &mut |r, lo, bits, _| touched |= lanes(r, lo, bits).unwrap_or(255),
                &mut |_, _, _, _| {},
            ) {
                return None;
            }
            let mut flow = Flow::EMPTY;
            let mask = lanes(&slice.root, u16::from(slice.low_bit), u16::from(slice.bits))?;
            let unconditional = writes(i, schema).unwrap_or(0);
            for n in 0..8 {
                if touched & (1 << n) != 0 {
                    flow.first[n] = UNKNOWN;
                }
                if mask & (1 << n) != 0 {
                    flow.changed[n] = if unconditional & (1 << n) != 0 {
                        WRITE
                    } else {
                        UNKNOWN
                    };
                }
            }
            return Some(Step {
                flow,
                next,
                boundary: false,
            });
        }
        _ => {}
    }
    let info = node(i, schema)?;
    let wr = writes(i, schema)?;
    let mut flow = Flow::EMPTY;
    for n in 0..8 {
        if info.first[n] != 0 {
            flow.first[n] = info.first[n];
        }
        if wr & (1 << n) != 0 {
            flow.changed[n] = WRITE;
        }
    }
    Some(Step {
        flow,
        next: info.next,
        boundary: false,
    })
}

#[derive(Default)]
struct Body {
    nodes: BTreeMap<u64, Step>,
    memo: BTreeMap<u64, Flow>,
    active: BTreeSet<u64>,
}
impl Body {
    fn visit(&mut self, pc: u64, budget: &mut usize) -> Flow {
        if let Some(v) = self.memo.get(&pc) {
            return *v;
        }
        let Some(step) = self.nodes.get(&pc).copied() else {
            return Flow::OPEN;
        };
        if *budget == 0 || self.active.len() >= MAX_PATH || !self.active.insert(pc) {
            return Flow::OPEN;
        }
        *budget -= 1;
        let mut tail: Option<Flow> = None;
        for dst in step.next.into_iter().flatten() {
            let result = self.visit(dst, budget);
            tail = Some(tail.map_or(result, |v| v.union(result)));
        }
        let result = step.flow.then(tail.unwrap_or(Flow::EMPTY));
        self.active.remove(&pc);
        // UNKNOWN must never be specialized to a particular path in a cycle.
        if !result
            .first
            .iter()
            .chain(&result.changed)
            .any(|w| w & UNKNOWN != 0)
        {
            self.memo.insert(pc, result);
        }
        result
    }
}

fn describe(
    ir: &FunctionIr,
    calls: &BTreeMap<u64, (u64, Flow)>,
    top: bool,
    budget: &mut usize,
) -> Option<(Flow, Vec<Link>, Vec<Forwarded>)> {
    let mut body = Body::default();
    let mut roots = Vec::new();
    let mut candidates = Vec::new();
    for block in &ir.blocks {
        let mut written = 0u8;
        for (n, i) in block.instructions.iter().enumerate() {
            let follows = |address| match block.instructions.get(n + 1) {
                Some(ins) => ins.address == address,
                None => block.successors.contains(&address),
            };
            let step = if call(i).is_some() {
                let continuation = i.address.checked_add(u64::from(i.size))?;
                let known = calls.get(&i.address).copied();
                let start = follows(continuation).then_some(continuation);
                if top {
                    if roots.len() >= super::MAX_SITES {
                        return None;
                    }
                    roots.push((i.address, known, start, written));
                }
                let flow = known.map_or(Flow::OPEN, |(_, v)| v);
                Step {
                    flow: if start.is_some() { flow } else { Flow::OPEN },
                    next: [start, None],
                    boundary: true,
                }
            } else {
                let Some(s) = local(i, ir.schema_version) else {
                    written = 0;
                    continue;
                };
                if s.next.iter().flatten().any(|&pc| !follows(pc)) {
                    written = 0;
                    continue;
                }
                s
            };
            if top
                && written != 0
                && candidates.len() < super::MAX_SITES
                && let [
                    Effect::Branch {
                        target: ControlTarget::Direct { address: to },
                        condition: None,
                    },
                ] = &i.effects[..]
                && step.next == [Some(*to), None]
            {
                candidates.push((i.address, *to, written));
            }
            if body.nodes.insert(i.address, step).is_some() {
                return None;
            }
            // Restrict argument provenance to a contiguous, unbranched suffix
            // of the caller. A stale value at a new block isn't a definition.
            if step.boundary || step.next != [i.address.checked_add(u64::from(i.size)), None] {
                written = 0;
            } else {
                let masks = step.flow.paths();
                written = (written & masks.unchanged) | masks.written;
            }
        }
    }
    let entry = body.visit(ir.entry, budget);
    let mut links = Vec::new();
    for (address, known, start, defined) in roots {
        let continuation = start
            .map_or(Flow::OPEN, |pc| body.visit(pc, budget))
            .paths();
        let callee = known.map(|(_, v)| v.paths());
        links.push(Link {
            address,
            target: known.map(|(p, _)| p),
            argument_read_after_caller_definition: defined
                & callee.as_ref().map_or(0, |m| m.reads_before_write),
            callee_write_read_by_continuation: continuation.reads_before_write
                & callee.as_ref().map_or(0, |m| m.written),
            callee,
            continuation,
        });
    }
    let jumps = candidates
        .into_iter()
        .filter_map(|(address, successor, defined)| {
            let read_after_definition =
                body.visit(successor, budget).paths().reads_before_write & defined;
            (read_after_definition != 0).then_some(Forwarded {
                address,
                successor,
                read_after_definition,
            })
        })
        .collect();
    Some((entry, links, jumps))
}

struct Verification<'a> {
    image: &'a Image,
    memo: BTreeMap<u64, Flow>,
    active: BTreeSet<u64>,
    functions: usize,
    edges: usize,
}
impl Verification<'_> {
    fn callee(&mut self, entry: u64, depth: usize) -> Option<Flow> {
        if let Some(&summary) = self.memo.get(&entry) {
            return Some(summary);
        }
        if depth > DEPTH
            || self.functions == 0
            || self.active.contains(&entry)
            || self.image.arm32_weak_function(entry)
            || self
                .image
                .arm32_symbol_mode(entry)
                .is_some_and(|mode| mode != ArmMode::Thumb)
            || self
                .image
                .arm32_location(entry)
                .is_some_and(|loc| loc != ArmLocation::Code(ArmMode::Thumb))
            || crate::decompile::cancel::ambient_cancelled()
        {
            return None;
        }
        self.functions -= 1;
        let graph = analyze_function_with_profile(
            self.image,
            entry,
            LIMITS,
            AnalysisProfile::Current,
            Some(ArmMode::Thumb),
        )
        .ok()?;
        if graph.entry != entry || graph.status != crate::analysis::AnalysisStatus::Complete {
            return None;
        }
        self.active.insert(entry);
        let out = self.walk(&graph, depth);
        self.active.remove(&entry);
        let (summary, _, _) = out?;
        self.memo.insert(entry, summary);
        Some(summary)
    }
    fn walk(
        &mut self,
        g: &FunctionGraph,
        depth: usize,
    ) -> Option<(Flow, Vec<Link>, Vec<Forwarded>)> {
        if g.architecture != "arm"
            || g.arm_mode != Some(ArmMode::Thumb)
            || g.format != "elf"
            || g.instruction_count > 1024
        {
            return None;
        }
        for b in &g.blocks {
            for i in &b.instructions {
                let mut bytes = [0u8; 4];
                let window = bytes.get_mut(..i.size as usize)?;
                if !self
                    .image
                    .arm32_code_is_final(i.address, i.address.checked_add(u64::from(i.size))?)
                {
                    return None;
                }
                self.image.read_static_arm32_dispatch(i.address, window)?;
                if window != i.bytes.as_slice() {
                    return None;
                }
            }
        }
        let profile = crate::decompile::profile::for_graph(crate::decompile::profile::current(), g);
        let ir = crate::ir::lift_function_for_profile(g, profile);
        let mut calls = BTreeMap::new();
        for (b, r) in ir.blocks.iter().zip(&g.blocks) {
            for (i, ins) in b.instructions.iter().zip(&r.instructions) {
                if let Some(ControlTarget::Direct { address: dest }) = call(i)
                    && i.address == ins.address
                    && i.size == 4
                    && ins.size == 4
                    && ins.flow == "call"
                    && ins.thumb_it.is_none()
                    && ins.go_call.is_none()
                    && crate::arm32::direct_call(ArmMode::Thumb, ins.bytes.as_slice(), ins.address)
                        == Some((*dest, ArmMode::Thumb))
                    && let Some(f) = self.callee(*dest, depth + 1)
                {
                    calls.insert(i.address, (*dest, f));
                }
            }
        }
        describe(&ir, &calls, depth == 0, &mut self.edges)
    }
}

pub(crate) fn check(image: &Image, g: &FunctionGraph) -> Option<Report> {
    if !image.is_arm32_static_executable()
        || image.info.encryption.is_some()
        || image.arm32_modes_status().is_err()
    {
        return None;
    }
    let mut verification = Verification {
        image,
        memo: BTreeMap::new(),
        active: BTreeSet::from([g.entry]),
        functions: FUNCTIONS,
        edges: MAX_EDGES,
    };
    let (flow, sites, jumps) = verification.walk(g, 0)?;
    Some(Report {
        entry: flow.paths(),
        sites,
        jumps,
        examined: FUNCTIONS - verification.functions,
    })
}

#[cfg(test)]
mod tests {
    use super::super::tests::fixture;
    use super::*;
    fn body(words: &[u16]) -> Flow {
        let ir = fixture(words);
        describe(&ir, &BTreeMap::new(), false, &mut 2048).unwrap().0
    }

    #[test]
    fn thumb_vfp_cross_call_carried_through_integer_helper() {
        let untouched = body(&[0x2004, 0x4770]);
        assert_eq!(untouched, Flow::EMPTY);
        let caller = fixture(&[
            0xb510, 0x4798, 0xf000, 0xf803, 0xed80, 0x0a00, 0xbd10, 0x4770,
        ]);
        let known = BTreeMap::from([(caller.entry + 4, (caller.entry + 14, untouched))]);
        let (_, sites, _) = describe(&caller, &known, true, &mut 1024).unwrap();
        assert_eq!(sites.len(), 2);
        assert_eq!(sites[0].continuation.reads_before_write, 1);
        assert_eq!(sites[0].continuation.unchanged, 255);
        let (_, unknown, _) = describe(&caller, &BTreeMap::new(), true, &mut 1024).unwrap();
        assert_eq!(unknown[0].continuation.reads_before_write, 0);
        assert_eq!(unknown[0].continuation.first_access_open, 255);
    }
    #[test]
    fn thumb_vfp_produces_and_consumes_at_call_boundaries() {
        // VLDR S0,[R0]; BL ; VSTR S0,[R0]; POP. The callee
        // reads both operands of S0+S2, but only the caller's S0
        // was set in this block. D0's high half is unaffected.
        let caller = fixture(&[
            0xb510, 0xed90, 0x0a00, 0xf000, 0xf803, 0xed80, 0x0a00, 0xbd10, 0x4770,
        ]);
        let child = body(&[0xee30, 0x0a01, 0x4770]);
        assert_eq!(child.paths().reads_before_write, 5);
        assert_eq!(child.paths().written, 1);
        let known = BTreeMap::from([(caller.entry + 6, (caller.entry + 16, child))]);
        let (_, sites, _) = describe(&caller, &known, true, &mut 1024).unwrap();
        assert_eq!(sites[0].argument_read_after_caller_definition, 1);
        assert_eq!(sites[0].callee_write_read_by_continuation, 1);
    }
    #[test]
    fn thumb_vfp_mixed_paths_and_unknown_calls_are_not_proofs() {
        let overwritten = body(&[0xed90, 0x0a00, 0x4770]);
        let use_it = body(&[0xed80, 0x0a00, 0x4770]);
        let sometimes = Flow::EMPTY.union(overwritten);
        let out = sometimes.then(use_it).paths();
        assert_eq!(out.first_access_open, 1);
        assert_eq!(out.write_open, 1);
        assert_eq!(out.reads_before_write, 0);
        assert_eq!(out.overwrites_before_read, 0);
        assert_eq!(overwritten.then(use_it).paths().overwrites_before_read, 1);
        assert_eq!(Flow::OPEN.then(use_it).paths().reads_before_write, 0);
        assert_eq!(use_it.then(Flow::OPEN).paths().written, 0);
        assert_eq!(Flow::OPEN.then(overwritten).paths().written, 1);
    }
    #[test]
    fn thumb_vfp_forwarded_jump_is_a_register_observation() {
        // VLDR S0,[R0] ; B over a NOP ; VSTR S0,[R0] ; BX LR.
        let mut ir = fixture(&[0xed90, 0x0a00, 0xe000, 0xbf00, 0xed80, 0x0a00, 0x4770]);
        let (_, _, jumps) = describe(&ir, &BTreeMap::new(), true, &mut 1024).unwrap();
        assert_eq!(jumps.len(), 1);
        assert_eq!(jumps[0].read_after_definition, 1);
        assert_eq!(jumps[0].successor, ir.entry + 8);
        ir.blocks[0].successors.clear();
        let (_, _, missing) = describe(&ir, &BTreeMap::new(), true, &mut 1024).unwrap();
        assert!(missing.is_empty());
    }
    #[test]
    fn thumb_vfp_unseen_edge_and_cycle_leave_lanes_open() {
        let mut b = Body::default();
        b.nodes.insert(
            2,
            Step {
                flow: Flow::EMPTY,
                next: [Some(2), None],
                boundary: false,
            },
        );
        assert_eq!(b.visit(2, &mut 128), Flow::OPEN);
        assert_eq!(b.visit(8, &mut 128), Flow::OPEN);
        assert_eq!(b.visit(2, &mut 0), Flow::OPEN);
    }
}
