//! What an ARM32 function does with r0-r3, for the calls to it.
//!
//! A caller leaves more in the argument registers than it passes: r3 is a
//! scratch register. The callee's own code bounds the count. A register it
//! reads is an argument; one that reaches nothing in it, nor in the
//! functions it hands the register on to, is not.

use super::calls::{self, ArgPlace, CalleeSource, FloatLane, RecoveredArg, argument_registers};
use super::confidence::Confidence;
use super::hir::{ArgLoc, CallSite, Function, Op, Target, Terminator, ValueId, VarId};
use super::pipeline::GraphSideInfo;
use super::ssa_build::{self, BuildOptions};
use crate::analysis::{
    AnalysisProfile, AnalysisStatus, FunctionGraph, Limits, analyze_function_with_profile,
};
use crate::image::Image;
use crate::ir::CallConvention;
use crate::ssa::Variable;

/// r0-r3.
const ALL: u32 = 0xf;
pub(crate) const LIMITS: Limits = Limits {
    max_instructions: 512,
    max_blocks: 64,
};
const WORK_BUDGET: u64 = 500_000;
/// The hard-float argument registers.
const FLOAT_ARGUMENTS: [&str; 8] = [
    "arm_d0", "arm_d1", "arm_d2", "arm_d3", "arm_d4", "arm_d5", "arm_d6", "arm_d7",
];
/// Functions one answer looks at, and how far it follows a register.
const MAX_BODIES: usize = 16;
const MAX_DEPTH: usize = 8;
/// Values a search for what wrote a register half looks at.
const MAX_JOINS: usize = 64;

/// The argument registers of one body, as bits.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Reads {
    /// Its code uses the entry value.
    read: u32,
    /// The entry value reaches code this analysis does not follow.
    possible: u32,
    /// D0-D7 its code uses.
    pub floats: u8,
    /// Still in place at a direct call or a jump to this function.
    handed: Vec<(u64, u32)>,
}

pub(super) fn is_aapcs32(convention: CallConvention) -> bool {
    matches!(
        convention,
        CallConvention::Aapcs32 | CallConvention::Aapcs32Vfp
    )
}

/// Read the function at `entry`; `None` when it cannot be built.
pub(super) fn analyze(image: &Image, entry: u64) -> Option<Reads> {
    let graph =
        analyze_function_with_profile(image, entry, LIMITS, AnalysisProfile::Current, None).ok()?;
    read_graph(image, &graph)
}

/// [`analyze`], from the graph it makes.
pub(super) fn read_graph(image: &Image, graph: &FunctionGraph) -> Option<Reads> {
    let mut side = GraphSideInfo::from_graph(graph);
    side.arm32_vfp_arguments = image.arm32_vfp_arguments();
    let profile = super::profile::for_graph(super::profile::current(), graph);
    let mut ir = crate::ir::lift_function_for_profile(graph, profile);
    calls::assume_aapcs32_vfp(&mut ir, Some(&side));
    let convention = calls::function_convention(&ir, Some(&side))?;
    let options = BuildOptions {
        work_budget: WORK_BUDGET,
        call_results: true,
        ..BuildOptions::default()
    };
    let mut function = ssa_build::build(&ir, &options).ok()?.function;
    let escaped = super::arm32_padding::remove_escaped(&mut function);
    let body = super::callee_reads::body_reads(&function, convention, &side.tail_jumps);
    let mut reads = Reads {
        read: body.direct,
        possible: 0,
        floats: float_reads(&function),
        handed: body.forwarded,
    };
    escaping(&function, convention, &side.tail_jumps, &mut reads);
    // A variadic function saves registers the caller may not have set.
    let variadic = super::arm32_padding::variadic(&function);
    reads.read &= !variadic;
    reads.possible |= variadic | escaped;
    if graph.status != AnalysisStatus::Complete {
        reads.possible = ALL;
    }
    Some(reads)
}

/// The uses `callee_reads::body_reads` does not follow. A register moved to
/// another one for a call was read by the move; one left in place for code
/// that is not known may be read there.
fn escaping(
    function: &Function,
    convention: CallConvention,
    tail_jumps: &[u64],
    reads: &mut Reads,
) {
    let vars: Vec<Option<VarId>> = argument_registers(convention)
        .iter()
        .map(|root| {
            function
                .vars
                .iter()
                .position(|var| matches!(&var.variable, Variable::Register { root: name } if name == root))
                .map(|var| var as VarId)
        })
        .collect();
    let bit = |var: VarId| {
        vars.iter()
            .position(|&known| known == Some(var))
            .map_or(0, |index| 1u32 << index)
    };
    // A register the body never names is in place at every exit.
    let unnamed = vars
        .iter()
        .enumerate()
        .filter(|(_, var)| var.is_none())
        .fold(0, |mask, (index, _)| mask | 1 << index);
    let mut leave = |at: VarId, value: ValueId, followed: bool| {
        let Op::LiveIn(var) = function.value(value).op else {
            return;
        };
        if at != var {
            reads.read |= bit(var);
        } else if !followed {
            reads.possible |= bit(var);
        }
    };
    let mut unknown = 0;
    for block in &function.blocks {
        for &id in &block.body {
            match &function.value(id).op {
                Op::OpaqueEffect { .. } => unknown = ALL,
                Op::Call(site) => {
                    let followed = matches!(site.target, Target::Direct { .. })
                        && site.convention == Some(convention);
                    for arg in &site.args {
                        let ArgLoc::Register(at) = arg.loc;
                        if bit(at) != 0 {
                            leave(at, arg.value, followed);
                        }
                    }
                }
                _ => {}
            }
        }
        let (values, followed) = match &block.term {
            Terminator::Unrecovered { values, .. } => {
                let tail = block
                    .insn_count
                    .checked_sub(1)
                    .and_then(|last| function.insns.get((block.first_insn + last) as usize))
                    .is_some_and(|insn| tail_jumps.contains(&insn.address));
                (values, tail)
            }
            Terminator::IndirectJump { values, .. } => (values, false),
            _ => continue,
        };
        if !followed {
            unknown |= unnamed;
        }
        for &(loc, value) in values {
            if bit(loc.var()) != 0 {
                leave(loc.var(), value, followed);
            }
        }
    }
    reads.possible |= unknown;
}

/// The D registers whose entry value the body uses. Each half is an S
/// register: replacing one half reads neither.
fn float_reads(function: &Function) -> u8 {
    let bits = |id: ValueId| function.value(id).bits;
    let halves = |lo: u8, bits: u16| u8::from(lo < 32) | u8::from(u16::from(lo) + bits > 32) << 1;
    let mut read = vec![0u8; function.values.len()];
    let mut work: Vec<(ValueId, u8)> = Vec::new();
    for &id in function.blocks.iter().flat_map(|block| &block.body) {
        match &function.value(id).op {
            Op::Extract { lo, v } if bits(*v) == 64 => work.push((*v, halves(*lo, bits(id)))),
            Op::Insert { v, .. } => work.push((*v, 3)),
            // What a call receives is its callee's to read.
            Op::Call(_) => {}
            op => op.for_each_operand(|operand| work.push((operand, 3))),
        }
    }
    let mut found = 0;
    while let Some((id, half)) = work.pop() {
        let new = half & !read[id as usize];
        if new == 0 {
            continue;
        }
        read[id as usize] |= new;
        match &function.value(id).op {
            Op::LiveIn(var) => {
                let variable = &function.vars[usize::from(*var)].variable;
                found |= FLOAT_ARGUMENTS
                    .iter()
                    .position(
                        |name| matches!(variable, Variable::Register { root } if root == name),
                    )
                    .map_or(0, |index| 1u8 << index);
            }
            Op::Insert { lo, into, v } if bits(id) == 64 => {
                work.push((*into, new & !halves(*lo, bits(*v))));
            }
            Op::Phi { inputs, .. } => work.extend(inputs.iter().map(|&(_, input)| (input, new))),
            _ => {}
        }
    }
    found
}

/// The registers the function at `entry` reads (bits 0-3) and may read
/// (bits 16-19), through the functions it hands them on to.
pub(super) fn resolve(entry: u64, mut body: impl FnMut(u64) -> Option<Reads>) -> u32 {
    fn visit(
        entry: u64,
        chain: &mut Vec<u64>,
        budget: &mut usize,
        body: &mut dyn FnMut(u64) -> Option<Reads>,
    ) -> (u32, u32) {
        if *budget == 0 || chain.len() >= MAX_DEPTH {
            return (0, ALL);
        }
        *budget -= 1;
        let Some(reads) = body(entry) else {
            return (0, ALL);
        };
        let mut read = reads.read;
        let mut possible = reads.read | reads.possible;
        chain.push(entry);
        for &(destination, handed) in &reads.handed {
            if handed & !read != 0 && !chain.contains(&destination) {
                let further = visit(destination, chain, budget, body);
                read |= handed & further.0;
                possible |= handed & further.1;
            }
        }
        chain.pop();
        (read, possible)
    }
    let mut budget = MAX_BODIES;
    let (read, possible) = visit(entry, &mut Vec::new(), &mut budget, &mut body);
    read | possible << 16
}

/// The argument counts an answer of [`resolve`] allows: the fewest and the
/// most.
pub(super) fn positions(answer: u32) -> (usize, usize) {
    let count = |mask: u32| (32 - (mask & ALL).leading_zeros()) as usize;
    (count(answer), count(answer >> 16))
}

/// Append the hard-float registers a direct callee uses to the arguments of
/// a call, in the order the callee's header lists them.
pub(super) fn float_arguments(
    function: &Function,
    site: &CallSite,
    callees: &dyn CalleeSource,
    args: &mut Vec<RecoveredArg>,
) {
    let (Some(convention @ CallConvention::Aapcs32Vfp), Target::Direct { address }) =
        (site.convention, site.target)
    else {
        return;
    };
    let listed = FLOAT_ARGUMENTS.map(|name| {
        site.args.iter().find(|arg| {
            let ArgLoc::Register(at) = arg.loc;
            matches!(&function.vars[usize::from(at)].variable,
                Variable::Register { root } if root == name)
                && !matches!(function.value(arg.value).op, Op::Unknown { .. })
        })
    });
    if listed.iter().all(Option::is_none) {
        return;
    }
    let used = callees
        .float_argument_reads(address, convention)
        .unwrap_or(0);
    for (index, arg) in listed.into_iter().enumerate() {
        let Some(arg) = arg.filter(|_| used & (1 << index) != 0) else {
            continue;
        };
        let ArgLoc::Register(at) = arg.loc;
        let (value, float) = single(function, arg.value);
        args.push(RecoveredArg {
            place: ArgPlace::Register(at),
            value,
            confidence: Confidence::Medium,
            float,
        });
    }
}

/// The `float` in the low half of a D register whose high half is left over.
fn single(function: &Function, value: ValueId) -> (ValueId, Option<FloatLane>) {
    if let Op::Insert { into, v, lo: 0 } = function.value(value).op
        && function.value(v).bits == 32
        && left_over(function, into)
    {
        return (v, Some(FloatLane::Float));
    }
    (value, None)
}

/// Whether nothing here wrote the high half of the D register value `id`.
fn left_over(function: &Function, id: ValueId) -> bool {
    let mut seen = vec![id];
    let mut next = 0;
    while let Some(&id) = seen.get(next) {
        next += 1;
        let mut from = |id: ValueId| {
            if !seen.contains(&id) {
                seen.push(id);
            }
        };
        match &function.value(id).op {
            Op::LiveIn(_) | Op::CallResult { .. } | Op::Unknown { .. } => {}
            Op::Insert { into, v, lo: 0 } if function.value(*v).bits == 32 => from(*into),
            Op::Phi { inputs, .. } if inputs.len() + next <= MAX_JOINS => {
                inputs.iter().for_each(|&(_, input)| from(input));
            }
            _ => return false,
        }
    }
    true
}
