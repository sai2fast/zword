//! A bounded check of reachable, untrimmed Thumb effects. Each BL carries
//! an actual link and a recursively checked destination. A complete call
//! proof needs both a closed child effect trace and a proved continuation.
//! This never converts a diagnostic closure into a typed ABI or into an
//! exact caller instruction. Only the symbolic composer can do the latter.
use super::noreturn_closure::{
    thumb_context::{Transfer, resume},
    thumb_transfer,
};
use super::{AnalysisProfile, AnalysisStatus, ArmLocation, ArmMode, FunctionGraph, Image, Limits};
use crate::decompile::{callees::CalleeNames, pipeline::thumb_leaf, profile};
use crate::ir::{CallConvention, ControlTarget, Effect, LiftStatus};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

const FUNCTIONS: usize = 512;
const DEPTH: usize = 48;
const INSTRUCTIONS: usize = 131072;
const PER_FUNCTION: Limits = Limits {
    max_instructions: 2048,
    max_blocks: 384,
};

#[derive(Clone, Copy, Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Verdict {
    Closed,
    GraphGap,
    MissingBytes,
    Mode,
    Limit,
    Cycle,
    Indirect,
    Predicated,
    Nonlocal,
    SavedContext,
    OpenExit,
    Instruction,
    ReturnUnproved,
    Dependency,
}

#[derive(Debug, Serialize)]
struct Edge {
    pc: u64,
    target: Option<u64>,
    link: u64,
    outcome: Verdict,
}
#[derive(Debug, Serialize)]
struct Node {
    status: Verdict,
    instructions: usize,
    /// Calls already replaced by checked local register or system effects.
    composed: usize,
    simple_return: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    return_proof: Option<super::thumb_link::Report>,
    calls: Vec<Edge>,
    gaps: Vec<(u64, Verdict)>,
    more_gaps: usize,
}
impl Node {
    fn new(instructions: usize) -> Self {
        Self {
            status: Verdict::Closed,
            instructions,
            composed: 0,
            simple_return: false,
            return_proof: None,
            calls: Vec::new(),
            gaps: Vec::new(),
            more_gaps: 0,
        }
    }
    fn block(&mut self, pc: u64, reason: Verdict) {
        if matches!(self.status, Verdict::Closed | Verdict::Dependency) {
            self.status = reason
        }
        if self.gaps.len() < 16 {
            self.gaps.push((pc, reason))
        } else {
            self.more_gaps += 1
        }
    }
    fn edge(&mut self, e: Edge) {
        if e.outcome != Verdict::Closed && self.status == Verdict::Closed {
            self.status = Verdict::Dependency
        }
        self.calls.push(e);
    }
}

#[derive(Debug, Serialize)]
pub(crate) struct Report {
    scope: &'static str,
    root: u64,
    status: Verdict,
    nodes: BTreeMap<u64, Node>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    contexts: BTreeMap<u64, resume::Witness>,
    memo_hits: usize,
    limited: bool,
}
struct Check<'a, F> {
    image: &'a Image,
    names: &'a CalleeNames,
    stop: F,
    report: Report,
    active: BTreeSet<u64>,
    transfers: BTreeMap<u64, (Transfer, Option<u64>)>,
    left: usize,
    functions: usize,
}
fn call_kind(rec: &super::InstructionRecord, target: Option<u64>, link: u64) -> Option<Verdict> {
    if link >= 0xf0000000 {
        return Some(Verdict::Mode);
    }
    if rec.thumb_it.is_some() || rec.go_call.is_some() {
        return Some(Verdict::Predicated);
    }
    if target.is_none() {
        return Some(Verdict::Indirect);
    }
    if rec.successors[..] != [link & !1] {
        return Some(Verdict::Nonlocal);
    }
    None
}
impl<F: Fn() -> bool> Check<'_, F> {
    fn limit(&mut self) -> Verdict {
        self.report.limited = true;
        Verdict::Limit
    }
    fn child(&mut self, pc: u64) -> Verdict {
        if let Some(node) = self.report.nodes.get(&pc) {
            self.report.memo_hits += 1;
            return node.status;
        }
        if self.active.contains(&pc) {
            return Verdict::Cycle;
        }
        if self.functions == 0 || self.active.len() >= DEPTH || self.left == 0 || (self.stop)() {
            return self.limit();
        }
        if pc & 1 != 0
            || pc >= 1 << 32
            || self.image.arm32_weak_function(pc)
            || self
                .image
                .arm32_symbol_mode(pc)
                .is_some_and(|m| m != ArmMode::Thumb)
            || self
                .image
                .arm32_location(pc)
                .is_some_and(|m| m != ArmLocation::Code(ArmMode::Thumb))
        {
            return Verdict::Mode;
        }
        self.functions -= 1;
        let limits = Limits {
            max_instructions: PER_FUNCTION.max_instructions.min(self.left),
            ..PER_FUNCTION
        };
        let Ok(g) = super::analyze_function_with_profile(
            self.image,
            pc,
            limits,
            AnalysisProfile::Current,
            Some(ArmMode::Thumb),
        ) else {
            return Verdict::GraphGap;
        };
        if g.entry != pc {
            return Verdict::Mode;
        }
        if g.instruction_count >= limits.max_instructions || g.blocks.len() >= limits.max_blocks {
            self.report.limited = true;
        }
        self.node(&g)
    }
    fn node(&mut self, g: &FunctionGraph) -> Verdict {
        let entry = g.entry;
        if g.arm_mode != Some(ArmMode::Thumb) || g.format != "elf" || g.architecture != "arm" {
            return Verdict::Mode;
        }
        if g.instruction_count > self.left || (self.stop)() {
            return self.limit();
        }
        self.left -= g.instruction_count;
        self.active.insert(entry);
        let mut node = Node::new(g.instruction_count);
        if g.status != AnalysisStatus::Complete
            || g.exception_cleanup.is_some()
            || g.blocks.is_empty()
        {
            node.block(entry, Verdict::GraphGap)
        }
        let profile = profile::for_graph(profile::current(), g);
        let ir = thumb_leaf::lift(g, profile, self.names);
        // A Thumb IT group can split into several blocks. Require one
        // correctly lifted instruction per original PC, independent of order.
        let mut ops = BTreeMap::new();
        for i in ir.blocks.iter().flat_map(|b| &b.instructions) {
            if ops.insert(i.address, i).is_some() {
                node.block(i.address, Verdict::Instruction);
            }
        }
        let pcs: BTreeSet<_> = ops.keys().copied().collect();
        if !pcs.contains(&entry) {
            node.block(entry, Verdict::GraphGap);
        }
        for r in &g.blocks {
            if (self.stop)() {
                node.block(r.start, self.limit());
                break;
            }
            for rec in &r.instructions {
                let pc = rec.address;
                let Some(i) = ops.remove(&pc) else {
                    node.block(pc, Verdict::Instruction);
                    continue;
                };
                let bytes = rec.bytes.as_slice();
                let mut check = [0u8; 4];
                let n = rec.size as usize;
                if !matches!(n, 2 | 4)
                    || pc > u64::from(u32::MAX) - n as u64
                    || pc & 1 != 0
                    || pc != i.address
                    || i.bytes.as_str() != &*rec.bytes.as_str()
                    || rec.size != i.size
                    || !self.image.arm32_code_is_final(pc, pc + n as u64)
                    || self
                        .image
                        .read_static_arm32_dispatch(pc, &mut check[..n])
                        .is_none()
                    || &check[..n] != bytes
                {
                    node.block(pc, Verdict::MissingBytes);
                    continue;
                }
                if !matches!(rec.flow.as_str(), "call" | "indirect_call") {
                    if rec.successors.iter().any(|pc| !pcs.contains(pc)) {
                        node.block(pc, Verdict::OpenExit);
                    }
                    if i.status != LiftStatus::Exact {
                        node.block(pc, Verdict::Instruction)
                    }
                    continue;
                }
                if rec.flow == "call"
                    && i.status == LiftStatus::Exact
                    && !i.effects.is_empty()
                    && !i
                        .effects
                        .iter()
                        .any(|e| matches!(e, Effect::AbiCall { .. } | Effect::Opaque { .. }))
                {
                    if !pcs.contains(&(pc + n as u64)) {
                        node.block(pc, Verdict::OpenExit);
                    } else {
                        node.composed += 1;
                    }
                    continue;
                }
                let target = if rec.flow == "call" {
                    crate::arm32::direct_call(ArmMode::Thumb, bytes, pc)
                        .and_then(|(dest, mode)| (mode == ArmMode::Thumb).then_some(dest))
                } else {
                    super::thumb_static_call(self.image, g, pc)
                };
                let link = (pc + n as u64) | 1;
                let mut issue = call_kind(rec, target, link);
                // A byte-derived saved transfer is still an open edge.
                // A compatible save site alone cannot establish live RAM.
                if let (Some(Verdict::Nonlocal), Some(dest)) = (issue, target)
                    && rec.flow == "call"
                    && let Some(path) = thumb_transfer(
                        self.image,
                        dest,
                        super::InstructionSet::Arm32(ArmMode::Thumb),
                    )
                {
                    self.transfers.insert(dest, path);
                    issue = Some(Verdict::SavedContext);
                }
                if issue.is_none() && !pcs.contains(&(link & !1)) {
                    issue = Some(Verdict::OpenExit);
                }
                if issue.is_none() && i.status != LiftStatus::Partial {
                    issue = Some(Verdict::Instruction);
                }
                if issue.is_none() {
                    match i.effects.as_slice() {
                        [
                            Effect::AbiCall {
                                target: ct,
                                convention: CallConvention::Aapcs32 | CallConvention::Aapcs32Vfp,
                                link_address: None,
                                go_evidence: None,
                            },
                        ] if match ct {
                            ControlTarget::Direct { address } => {
                                rec.flow == "call" && Some(*address) == target
                            }
                            ControlTarget::Indirect { .. } => rec.flow == "indirect_call",
                        } => {}
                        _ => issue = Some(Verdict::Instruction),
                    }
                }
                let outcome = match (issue, target) {
                    (Some(why), _) => why,
                    (None, Some(dest)) => match self.child(dest) {
                        Verdict::Closed
                            if !self
                                .report
                                .nodes
                                .get(&dest)
                                .is_some_and(|c| c.simple_return) =>
                        {
                            Verdict::ReturnUnproved
                        }
                        other => other,
                    },
                    _ => Verdict::Indirect,
                };
                node.edge(Edge {
                    pc,
                    target,
                    link,
                    outcome,
                });
            }
        }
        if !ops.is_empty() {
            node.block(entry, Verdict::Instruction);
        }
        if node.gaps.is_empty() && node.more_gaps == 0 {
            node.return_proof = super::thumb_link::verify(g, &ir);
        }
        // Conditional frames only describe outstanding obligations. A
        // certified return cannot repair a missing child effect either.
        node.simple_return = node.status == Verdict::Closed
            && (preserves_link(g, &ir, &pcs)
                || node
                    .return_proof
                    .as_ref()
                    .is_some_and(|p| p.unconditionally_preserves_link));
        self.active.remove(&entry);
        let status = node.status;
        self.report.nodes.insert(entry, node);
        status
    }
}

// Inductive invariant over every modeled step, including loop back
// edges. If a path returns, it uses the incoming link. No termination,
// stack-restoration or memory-disjointness premise is supplied here.
fn preserves_link(g: &FunctionGraph, ir: &crate::ir::FunctionIr, pcs: &BTreeSet<u64>) -> bool {
    if g.blocks.iter().any(|b| {
        b.instructions.is_empty()
            || b.instructions.iter().any(|i| {
                i.successors.iter().any(|p| !pcs.contains(p))
                    || match i.flow.as_str() {
                        "return" => {
                            i.bytes.as_slice() != [0x70, 0x47]
                                || !i.successors.is_empty()
                                || i.thumb_it.is_some()
                        }
                        "next" | "thumb_it" => i.successors[..] != [i.address + u64::from(i.size)],
                        "branch" => i.successors.len() != 1,
                        "conditional_branch" => i.successors.len() != 2,
                        _ => true,
                    }
            })
    }) {
        return false;
    }
    let mut exits = 0;
    for i in ir.blocks.iter().flat_map(|b| &b.instructions) {
        if i.status != LiftStatus::Exact || i.effects.is_empty() {
            return false;
        }
        for e in &i.effects {
            match e {
                Effect::Arm32Return { .. } if i.bytes.as_str() == "7047" => exits += 1,
                Effect::Arm32Branch { target, .. }
                | Effect::Branch {
                    target: ControlTarget::Direct { address: target },
                    ..
                } if pcs.contains(target) => {}
                e if link_neutral(e) => {}
                _ => return false,
            }
        }
    }
    exits > 0
}

fn link_neutral(e: &Effect) -> bool {
    use crate::ir::Location;
    match e {
        Effect::Write {
            destination: Location::Register { slice },
            ..
        } => slice
            .root
            .strip_prefix("arm_r")
            .and_then(|s| s.parse::<u8>().ok())
            .is_some_and(|n| n < 14),
        Effect::Write {
            destination: Location::Memory { .. },
            ..
        }
        | Effect::Flags { .. }
        | Effect::Arm32GuardedFlags { .. }
        | Effect::Nop => true,
        _ => false,
    }
}

pub(crate) fn verify(
    image: &Image,
    graph: &FunctionGraph,
    stop: impl Fn() -> bool,
) -> Option<Report> {
    if !image.is_arm32_static_executable()
        || image.info.encryption.is_some()
        || image.arm32_modes_status().is_err()
        || graph.architecture != "arm"
        || graph.arm_mode != Some(ArmMode::Thumb)
        || graph.format != "elf"
    {
        return None;
    }
    let names = CalleeNames::build(image, None);
    let mut c = Check {
        image,
        names: &names,
        stop,
        active: BTreeSet::new(),
        transfers: BTreeMap::new(),
        left: INSTRUCTIONS,
        functions: FUNCTIONS,
        report: Report {
            scope: "Untrimmed, immutable Thumb code. Closed describes modeled instruction effects on recorded paths. Nested calls require an established return link. No source signature, totality, interrupt or physical behavior is inferred.",
            root: graph.entry,
            nodes: BTreeMap::new(),
            contexts: BTreeMap::new(),
            status: Verdict::GraphGap,
            memo_hits: 0,
            limited: false,
        },
    };
    c.report.status = c.node(graph);
    for (target, (transfer, helper)) in c.transfers {
        let witness = resume::scan(image, transfer, helper, &c.stop);
        c.report.limited |= witness.limited;
        c.report.contexts.insert(target, witness);
        if c.report.limited {
            break;
        }
    }
    Some(c.report)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn thumb_recursive_link_induction_excludes_control_and_lr_writes() {
        use crate::ir::{Location, RegisterSlice, Value};
        let put = |n: u8| Effect::Write {
            destination: Location::Register {
                slice: RegisterSlice {
                    root: format!("arm_r{n}").into(),
                    bits: 32,
                    low_bit: 0,
                },
            },
            value: Value::Constant { value: 0, bits: 32 },
            zero_extend_upper: false,
        };
        assert!(link_neutral(&put(0)));
        assert!(!link_neutral(&put(14)));
        assert!(!link_neutral(&put(15)));
        assert!(!link_neutral(&Effect::Branch {
            target: ControlTarget::Direct { address: 4 },
            condition: None
        }));
    }
    #[test]
    fn thumb_recursive_failure_is_sticky() {
        for why in [
            Verdict::Cycle,
            Verdict::SavedContext,
            Verdict::OpenExit,
            Verdict::Limit,
            Verdict::ReturnUnproved,
            Verdict::Nonlocal,
            Verdict::Indirect,
        ] {
            let mut n = Node::new(4);
            for result in [why, Verdict::Closed] {
                n.edge(Edge {
                    pc: 2,
                    target: Some(8),
                    link: 7,
                    outcome: result,
                });
            }
            assert_eq!(n.status, Verdict::Dependency);
            n.block(4, Verdict::GraphGap);
            assert_eq!(n.status, Verdict::GraphGap);
        }
    }
}
