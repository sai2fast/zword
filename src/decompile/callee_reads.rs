//! Which argument registers a function of the image reads before it writes
//! them: what call recovery may show at a call whose caller hands the
//! callee registers it never set itself (a wrapper that forwards its own
//! arguments, a tail jump).
//!
//! The answer is read from the callee's own instructions. The function at
//! the address is traversed and lifted as any other, and its pruned SSA
//! built without simplification. An argument register counts as read when
//! its entry value is an operand of something the body computes, stores,
//! compares or jumps through; a join of it counts when the join does. A
//! register the body only hands on to another function of the image (as
//! the same argument register of a call under the same convention, or
//! still in place at a direct tail jump) counts when that function reads
//! it, followed a bounded number of steps. Nothing else counts: a register
//! merely observed at a return, a register handed to an import, or a
//! register the body never mentions.
//!
//! All of it is a lower bound. A traversal or a build stopped by a limit
//! reports what it saw; a callee that cannot be analysed has no answer. A
//! register reported read is read on some path of the callee's own code,
//! so an argument shown from it is never one the callee ignores. Partial
//! register writes (`Insert`) carry the old value only when something
//! reads the merged value.

use std::collections::HashMap;
use std::fmt;
use std::mem::Discriminant;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use crate::analysis::Limits;
use crate::image::{Image, OwnedSnapshot};
use crate::ir::{BinaryOp, CallConvention, Effect, lift_function_for_profile};
use crate::ssa::Variable;

use super::calls::argument_registers;
use super::hir::{ArgLoc, Function, IssueKind, Op, Target, Terminator, ValueId};
use super::library_types::{BodyReturn, BodySignature};
use super::pair_results::{A64Callers, SecondResult};
use super::profile::ProfileId;
use super::return_uses::{CallerIndex, UnreadResult};
use super::ssa_build::{self, BuildOptions};

/// Bounds of one callee's traversal: wrappers and argument checks are
/// short, and a lower bound is all that is promised.
const LIMITS: Limits = Limits {
    max_instructions: 512,
    max_blocks: 64,
};
/// Construction work for one callee.
const WORK_BUDGET: u64 = 500_000;
/// Functions a chain of forwarding wrappers is followed through.
pub const MAX_DEPTH: usize = 3;
/// Function bodies one answer looks at, the queried one included: each
/// body may forward to many functions, so the depth alone does not bound
/// the work of one query.
pub const MAX_BODIES: usize = 64;
/// Answers one process keeps per image.
const MAX_CACHED: usize = 1 << 18;

/// What one function's body does with its argument registers, as masks
/// over [`argument_registers`] of the convention (bit `i` for the `i`th
/// register).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BodyReads {
    /// Registers whose entry value the body itself reads.
    pub direct: u32,
    /// Registers handed unchanged to another function of the image, by its
    /// address: the same register of a direct call under the convention,
    /// or the register still in place at a direct jump out of the body.
    pub forwarded: Vec<(u64, u32)>,
    /// The answer is exact, not only a lower bound: the traversal and the
    /// lift of the body were complete, no instruction is opaque, and no
    /// argument register's entry value reaches anything the reads do not
    /// follow (an indirect call, a call under another convention, another
    /// register of a call, or an exit the graph does not recover). Set by
    /// [`analyze`] only.
    pub exact: bool,
}

impl BodyReads {
    /// The registers the body reads, with each forwarded register counted
    /// when `reads` says its destination reads it.
    pub fn resolve(&self, mut reads: impl FnMut(u64) -> Option<u32>) -> u32 {
        let mut mask = self.direct;
        for &(destination, handed) in &self.forwarded {
            if handed & !mask == 0 {
                continue;
            }
            if let Some(read) = reads(destination) {
                mask |= handed & read;
            }
        }
        mask
    }
}

/// The argument registers of `convention` that a built (unsimplified)
/// function reads, and those it hands on. See the module documentation.
///
/// `tail_jumps` are the addresses of the jumps the graph names as jumps to
/// another function's start (`GraphSideInfo::tail_jumps`): only through
/// those is a register handed on. Any other exit of the blocks (an edge a
/// traversal limit cut) leads into the same function.
pub fn body_reads(
    function: &Function,
    convention: CallConvention,
    tail_jumps: &[u64],
) -> BodyReads {
    let registers = argument_registers(convention);
    let var_of = |root: &str| {
        function.vars.iter().position(
            |var| matches!(&var.variable, Variable::Register { root: name } if name == root),
        )
    };
    // Bit of each variable that is an argument register.
    let mut bit_of: HashMap<usize, u32> = HashMap::new();
    // Argument registers the body never names: they reach every exit as
    // they came.
    let mut unnamed = 0u32;
    for (index, root) in registers.iter().enumerate().take(32) {
        match var_of(root) {
            Some(var) => {
                bit_of.insert(var, 1 << index);
            }
            None => unnamed |= 1 << index,
        }
    }
    let mut result = BodyReads::default();
    let count = function.values.len();
    let mut used = vec![false; count];
    let mut work: Vec<ValueId> = Vec::new();
    let mark = |id: ValueId, used: &mut Vec<bool>, work: &mut Vec<ValueId>| {
        if let Some(slot) = used.get_mut(id as usize)
            && !std::mem::replace(slot, true)
        {
            work.push(id);
        }
    };
    // The entry value of an argument register, when `id` is one.
    let entry_bit = |id: ValueId| -> u32 {
        match function.values.get(id as usize).map(|value| &value.op) {
            Some(Op::LiveIn(var)) => bit_of.get(&usize::from(*var)).copied().unwrap_or(0),
            _ => 0,
        }
    };
    let mut forwarded: Vec<(u64, u32)> = Vec::new();
    let forward = |destination: u64, bit: u32, forwarded: &mut Vec<(u64, u32)>| {
        if bit == 0 {
            return;
        }
        match forwarded
            .iter_mut()
            .find(|(known, _)| *known == destination)
        {
            Some((_, mask)) => *mask |= bit,
            None => forwarded.push((destination, bit)),
        }
    };
    // The argument a call or jump hands on in register `var`, when it is
    // that register's own entry value.
    let handed_bit = |var: usize, value: ValueId| -> u32 {
        let bit = bit_of.get(&var).copied().unwrap_or(0);
        if bit != 0 && entry_bit(value) == bit {
            bit
        } else {
            0
        }
    };
    let mut operands: Vec<ValueId> = Vec::new();
    // Values the body only stores, decided below.
    let mut stored: Vec<ValueId> = Vec::new();
    for (index, block) in function.blocks.iter().enumerate() {
        for &id in &block.body {
            let Some(value) = function.values.get(id as usize) else {
                continue;
            };
            operands.clear();
            match &value.op {
                Op::Call(site) => {
                    if let Target::Indirect { value } = site.target {
                        operands.push(value);
                    }
                    if let (Target::Direct { address }, Some(same)) = (site.target, site.convention)
                        && same == convention
                    {
                        for arg in &site.args {
                            let ArgLoc::Register(var) = arg.loc;
                            forward(
                                address,
                                handed_bit(usize::from(var), arg.value),
                                &mut forwarded,
                            );
                        }
                    }
                }
                // The old value of a partial write is read only when the
                // merged value is.
                Op::Insert { v, .. } => operands.push(*v),
                // A join is read only when something reads it.
                Op::Phi { .. } => {}
                // `xor r, r` and `sub r, r` zero a register whatever it
                // held: the idiom reads nothing.
                Op::Bin(BinaryOp::Xor | BinaryOp::Subtract, a, b)
                    if same_bits(function, *a, *b) => {}
                Op::Flags {
                    op: BinaryOp::Xor | BinaryOp::Subtract,
                    a,
                    b,
                    prev,
                    ..
                } if same_bits(function, *a, *b) => operands.extend(*prev),
                Op::Store { mem_in, addr, v } => {
                    operands.push(*mem_in);
                    operands.push(*addr);
                    stored.push(*v);
                }
                op => op.for_each_operand(|operand| operands.push(operand)),
            }
            for &operand in &operands {
                mark(operand, &mut used, &mut work);
            }
        }
        operands.clear();
        match &block.term {
            Terminator::Branch { cond, .. } => operands.push(*cond),
            Terminator::Switch { sel, .. } => operands.push(*sel),
            Terminator::IndirectJump { target, .. } => operands.push(*target),
            Terminator::Unrecovered {
                target: Some(destination),
                targets,
                values,
            } if targets.is_empty()
                && block
                    .insn_count
                    .checked_sub(1)
                    .and_then(|last| function.insns.get((block.first_insn + last) as usize))
                    .is_some_and(|insn| tail_jumps.contains(&insn.address)) =>
            {
                // A register the body never names still holds its entry
                // value at the jump unless a call or an unmodeled
                // instruction on the way may have changed it.
                if !super::calls::unnamed_may_change(function, index) {
                    forward(*destination, unnamed, &mut forwarded);
                }
                for &(loc, value) in values {
                    forward(
                        *destination,
                        handed_bit(usize::from(loc.var()), value),
                        &mut forwarded,
                    );
                }
            }
            // A return's observed state and the return address are not
            // reads of an argument.
            _ => {}
        }
        for &operand in &operands {
            mark(operand, &mut used, &mut work);
        }
    }
    // A System V function that reads AL at entry is variadic: AL holds the
    // number of vector registers its caller used, and the prologue stores
    // every argument register into its register save area for `va_arg`,
    // whether or not the call passed one. Those stores are no evidence of
    // a parameter; every other use still is. Elsewhere a store of a
    // register (MSVC's home-space spill of a parameter) is a read.
    let variadic = convention == CallConvention::SysvAmd64
        && var_of("rax").is_some_and(|rax| {
            function.values.iter().enumerate().any(|(id, value)| {
                matches!(value.op, Op::LiveIn(var) if usize::from(var) == rax) && used[id]
            })
        });
    if !variadic {
        for &value in &stored {
            mark(value, &mut used, &mut work);
        }
    }
    while let Some(id) = work.pop() {
        match &function.value(id).op {
            Op::Phi { inputs, .. } => {
                for &(_, input) in inputs.iter() {
                    mark(input, &mut used, &mut work);
                }
            }
            Op::Insert { into, .. } => mark(*into, &mut used, &mut work),
            _ => {}
        }
    }
    for (id, used) in used.iter().enumerate() {
        if *used {
            result.direct |= entry_bit(id as ValueId);
        }
    }
    forwarded.sort_unstable();
    result.forwarded = forwarded;
    result
}

/// Whether the entry value of an argument register of `convention` may
/// reach something [`body_reads`] does not follow (see [`escapes`]).
pub fn reads_may_escape(
    function: &Function,
    convention: CallConvention,
    tail_jumps: &[u64],
) -> bool {
    let mut bit_of: HashMap<usize, u32> = HashMap::new();
    let mut unnamed = 0u32;
    for (index, root) in argument_registers(convention).iter().enumerate().take(32) {
        match function.vars.iter().position(
            |var| matches!(&var.variable, Variable::Register { root: name } if name == root),
        ) {
            Some(var) => {
                bit_of.insert(var, 1 << index);
            }
            None => unnamed |= 1 << index,
        }
    }
    escapes(function, convention, &bit_of, unnamed, tail_jumps)
}

/// Whether the entry value of an argument register may reach something
/// [`body_reads`] does not follow, or an instruction the build left
/// opaque: then an empty answer is no proof that the body reads nothing.
fn escapes(
    function: &Function,
    convention: CallConvention,
    bit_of: &HashMap<usize, u32>,
    unnamed: u32,
    tail_jumps: &[u64],
) -> bool {
    let entry_argument = |id: ValueId| {
        matches!(function.values.get(id as usize).map(|value| &value.op),
            Some(Op::LiveIn(var)) if bit_of.contains_key(&usize::from(*var)))
    };
    for block in &function.blocks {
        for &id in &block.body {
            match function.values.get(id as usize).map(|value| &value.op) {
                Some(Op::OpaqueEffect { .. }) => return true,
                Some(Op::Call(site)) => {
                    let followed = matches!(site.target, Target::Direct { .. })
                        && site.convention == Some(convention);
                    for arg in &site.args {
                        let ArgLoc::Register(var) = arg.loc;
                        // A followed call hands a register on only as itself.
                        let own = bit_of.get(&usize::from(var)).is_some_and(|&bit| {
                            matches!(function.value(arg.value).op,
                                Op::LiveIn(entry) if bit_of.get(&usize::from(entry)) == Some(&bit))
                        });
                        if entry_argument(arg.value) && !(followed && own) {
                            return true;
                        }
                    }
                }
                _ => {}
            }
        }
        let values = match &block.term {
            Terminator::Unrecovered { values, .. } => {
                let tail = block
                    .insn_count
                    .checked_sub(1)
                    .and_then(|last| function.insns.get((block.first_insn + last) as usize))
                    .is_some_and(|insn| tail_jumps.contains(&insn.address));
                if !tail && unnamed != 0 {
                    return true;
                }
                values.as_slice()
            }
            Terminator::IndirectJump { values, .. } => {
                if unnamed != 0 {
                    return true;
                }
                values.as_slice()
            }
            _ => continue,
        };
        if values.iter().any(|&(_, value)| entry_argument(value)) {
            return true;
        }
    }
    false
}

/// Whether two values are the same bits of one value: the same value, or
/// the same low-aligned slice of it (`xor ecx, ecx` reads ECX twice).
fn same_bits(function: &Function, a: ValueId, b: ValueId) -> bool {
    let slice = |mut id: ValueId| {
        let mut lo = 0u32;
        for _ in 0..8 {
            match function.values.get(id as usize).map(|value| &value.op) {
                Some(Op::Extract { lo: low, v }) => {
                    lo += u32::from(*low);
                    id = *v;
                }
                _ => break,
            }
        }
        (id, lo)
    };
    let bits = |id: ValueId| function.values.get(id as usize).map(|value| value.bits);
    a == b || (bits(a) == bits(b) && slice(a) == slice(b))
}

/// The analyzer a callee's graph is read with. Callee answers are recorded
/// in the artifacts of every sweep profile: a PE ARM64 image keeps the
/// graphs of the analyzer before sweep v121 (no literal loads), except an
/// ARM64X image, whose x64 ranges need the code map. Every other image
/// keeps the analyzer of sweeps v112 to v123, which reads PE x64 unwind
/// records only from read-only data (`PrePeUnwindInCode` is `Current`
/// without reading them from code). A linked ARM32 ELF is read as one-function
/// commands read it (`Current`, which takes the Thumb-only core the file
/// declares as mode evidence): only AAPCS32 callers, from IR schema 61 (row
/// 85 and sweep v134), ask for an ARM32 callee's answers.
pub(crate) fn pinned_analysis_profile(image: &Image) -> crate::analysis::AnalysisProfile {
    if image.info.format == "pe"
        && image.info.architecture == "aarch64"
        && image.pe_hybrid().is_none()
    {
        crate::analysis::AnalysisProfile::PreXbeKernelImports
    } else if image.info.format == "elf" && image.info.architecture == "arm" {
        crate::analysis::AnalysisProfile::Current
    } else {
        crate::analysis::AnalysisProfile::PrePeUnwindInCode
    }
}

/// Bounds of the graph of a callee whose own signature the callee-types
/// layer reads: larger than a wrapper's, so most callees are read whole;
/// a callee past them has no signature.
pub(crate) const SIGNATURE_LIMITS: Limits = Limits {
    max_instructions: 4096,
    max_blocks: 512,
};

/// The signature the text of the function at `entry` gives itself when it
/// is decompiled on its own under `profile` (the callee-types layer, see
/// `library_types::BodySignature`). Only a whole graph whose text is
/// complete answers (or, from row 83, partial only because a floating-point
/// value is not shown; see [`signature_of_output`]): a text with a part
/// left out may type what it shows otherwise than the whole function
/// would. `None` when there is no answer or it says nothing.
pub fn body_signature(
    image: &Image,
    entry: u64,
    profile: &'static super::profile::SemanticProfile,
    callees: &dyn super::calls::CalleeSource,
) -> Option<BodySignature> {
    let graph = crate::analysis::analyze_function_with_profile(
        image,
        entry,
        SIGNATURE_LIMITS,
        pinned_analysis_profile(image),
        None,
    )
    .ok()?;
    if graph.status != crate::analysis::AnalysisStatus::Complete {
        return None;
    }
    super::pipeline::read_signature(graph, profile, callees)
}

/// What the complete text `output` of the function at `entry` (or, from row
/// 83, one partial only for a floating-point value not shown) says of its
/// own signature (see [`body_signature`]).
pub(crate) fn signature_of_output(
    output: &super::pipeline::Output,
    entry: u64,
    format: &str,
    architecture: &str,
) -> Option<BodySignature> {
    signature_of_text(
        &output.decompilation,
        output.profile,
        output.emitted.as_deref(),
        output.ssa.hir(),
        entry,
        format,
        architecture,
    )
}

/// [`signature_of_output`], from the parts of an output it reads: the
/// text's decompilation, the profile it was made under, what the emitter
/// made beside it and the simplified function.
pub(crate) fn signature_of_text(
    decompilation: &crate::decompile::Decompilation,
    profile: &super::profile::SemanticProfile,
    emitted: Option<&super::pipeline::Emitted>,
    function: Option<&Function>,
    entry: u64,
    format: &str,
    architecture: &str,
) -> Option<BodySignature> {
    // From row 83 a text that is partial only because a floating-point
    // value is not shown (`xmm_results`) still answers for its integer
    // parameters: that reason names an XMM0/V0 value the text leaves out at
    // a call or a return, and says nothing of what the body does with its
    // integer argument registers. Its result is not answered when the value
    // left out may be the result.
    //
    // Under the pair-results layer a text partial only because a value the
    // function wrote is left in the second integer return register
    // (`pair_results`) answers the same way: that reason names what a
    // return leaves in RDX or X1, nothing of the parameters, and its result
    // is not answered, since it may be half of a pair.
    let float_reason = |unknown: &crate::decompile::Unknown, kind| {
        unknown.reason == super::listing::issue_reason(kind)
    };
    let row_83 =
        super::profile::base_profile_id(profile.id) >= super::profile::SYSTEM_FLOAT_VALUES_PROFILE;
    let pairs = profile.has_pair_results();
    let second_reason = |unknown: &crate::decompile::Unknown| {
        pairs
            && (float_reason(unknown, IssueKind::SecondResultInX1)
                || float_reason(unknown, IssueKind::SecondResultInRdx))
    };
    let unknowns = &decompilation.unknowns;
    let float_only = decompilation.status == crate::decompile::DecompilationStatus::Partial
        && decompilation.omitted_unknowns == 0
        && (row_83 || unknowns.iter().any(second_reason))
        && unknowns.iter().all(|unknown| {
            (row_83
                && (float_reason(unknown, IssueKind::FloatReturnNotRendered)
                    || float_reason(unknown, IssueKind::FloatCallArgumentNotRendered)))
                || second_reason(unknown)
        });
    if decompilation.status != crate::decompile::DecompilationStatus::Complete && !float_only {
        return None;
    }
    let float_result = float_only
        && unknowns.iter().any(|unknown| {
            float_reason(unknown, IssueKind::FloatReturnNotRendered) || second_reason(unknown)
        });
    let emitted = emitted?;
    let typing = emitted.types.as_ref()?;
    let function = function?;
    let convention = super::calls::convention_for_image(format, architecture)?;
    let (params, typed) = typing.body_types(function, convention);
    let void = matches!(emitted.summary.returns, super::summary::Returns::Nothing)
        || decompilation
            .library_types
            .as_ref()
            .and_then(|types| types.returns.as_ref())
            .is_some_and(|returns| returns.ty == "void");
    let returns = match typed {
        _ if float_result => BodyReturn::Unknown,
        Some(ty) if !void => BodyReturn::Typed(ty),
        None if void => BodyReturn::Void,
        _ => BodyReturn::Unknown,
    };
    let name = emitted
        .summary
        .name
        .clone()
        .unwrap_or_else(|| format!("sub_{entry:x}"));
    let signature = BodySignature {
        name,
        params,
        returns,
    };
    (!signature.is_empty()).then_some(signature)
}

/// The argument reads of the function at `entry` of `image`, under
/// `convention`, without following what it forwards. `None` when the
/// function cannot be traversed, lifted or built.
pub fn analyze(image: &Image, entry: u64, convention: CallConvention) -> Option<BodyReads> {
    let profile = super::profile::profile(super::profile::NATIVE_HIR_PROFILE)?;
    let graph = crate::analysis::analyze_function_with_profile(
        image,
        entry,
        LIMITS,
        pinned_analysis_profile(image),
        None,
    )
    .ok()?;
    let complete = graph.status == crate::analysis::AnalysisStatus::Complete;
    let ir = lift_function_for_profile(&graph, profile);
    let tail_jumps = super::pipeline::GraphSideInfo::from_graph(&graph).tail_jumps;
    drop(graph);
    let lifted = ir
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .all(|instruction| instruction.status == crate::ir::LiftStatus::Exact);
    let options = BuildOptions {
        work_budget: WORK_BUDGET,
        call_results: true,
        ..BuildOptions::default()
    };
    let build = ssa_build::build(&ir, &options).ok()?;
    let mut reads = body_reads(&build.function, convention, &tail_jumps);
    reads.exact = complete && lifted && !reads_may_escape(&build.function, convention, &tail_jumps);
    Some(reads)
}

/// The argument reads of the function at `entry`, as [`analyze`] finds
/// them, when its body is closed: its traversal visited every reachable
/// edge within the bounds (`AnalysisStatus::Complete`) and every one of its
/// instructions is modeled, the x87 register-clearing runs (`x87`)
/// included. `None` otherwise: an unmodeled instruction may read any
/// argument register, and a traversal cut short may miss a read. Asked
/// only by the valid-C layer (`closed_argument_reads`).
pub fn analyze_closed(image: &Image, entry: u64, convention: CallConvention) -> Option<ClosedBody> {
    analyze_pair(image, entry, convention).1
}

/// A closed body ([`analyze_closed`]): the reads of a body of the image's
/// own code, or an import thunk, whose reads are its import's.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClosedBody {
    Body(BodyReads),
    Thunk,
}

/// [`analyze`] and [`analyze_closed`] of one function from one traversal
/// and lift: the closed answer is the plain one when nothing needed
/// modeling, and is built again only over a modeled x87 clearing run.
fn analyze_pair(
    image: &Image,
    entry: u64,
    convention: CallConvention,
) -> (Option<BodyReads>, Option<ClosedBody>) {
    let Some(profile) = super::profile::profile(super::profile::NATIVE_HIR_PROFILE) else {
        return (None, None);
    };
    let Ok(graph) = crate::analysis::analyze_function_with_profile(
        image,
        entry,
        LIMITS,
        pinned_analysis_profile(image),
        None,
    ) else {
        return (None, None);
    };
    let complete = graph.status == crate::analysis::AnalysisStatus::Complete;
    // An import thunk reads what its import reads, which is not this
    // image's code (its traversal stops at its jump): the walk asks the
    // import's prototype (`resolve_closed`).
    let thunk = !complete && is_import_thunk(&graph);
    let ir = lift_function_for_profile(&graph, profile);
    let tail_jumps = super::pipeline::GraphSideInfo::from_graph(&graph).tail_jumps;
    let x86 = super::x87::is_x86(&graph.architecture);
    drop(graph);
    let options = BuildOptions {
        work_budget: WORK_BUDGET,
        call_results: true,
        ..BuildOptions::default()
    };
    let read = |ir: &crate::ir::FunctionIr| {
        ssa_build::build(ir, &options)
            .ok()
            .map(|build| body_reads(&build.function, convention, &tail_jumps))
    };
    // The plain answer is the one `analyze` gives, its exactness included:
    // `StoredReads::closed_body` keeps it for `StoredReads::body`, so an
    // AAPCS32 caller's question (`argument_reads`) gets the same answer
    // whichever question about the callee came first.
    let lifted = ir
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .all(|instruction| instruction.status == crate::ir::LiftStatus::Exact);
    let plain = ssa_build::build(&ir, &options).ok().map(|build| {
        let mut reads = body_reads(&build.function, convention, &tail_jumps);
        reads.exact =
            complete && lifted && !reads_may_escape(&build.function, convention, &tail_jumps);
        reads
    });
    if thunk {
        return (plain, Some(ClosedBody::Thunk));
    }
    if !complete {
        return (plain, None);
    }
    let unmodeled = |ir: &crate::ir::FunctionIr| {
        ir.blocks.iter().any(|block| {
            block.instructions.iter().any(|insn| {
                insn.effects.iter().any(|effect| {
                    matches!(effect, Effect::Opaque { .. } | Effect::BoundedOpaque { .. })
                })
            })
        })
    };
    if !unmodeled(&ir) {
        let closed = plain.clone().map(ClosedBody::Body);
        return (plain, closed);
    }
    if !x86 {
        return (plain, None);
    }
    let mut modeled = ir;
    if super::x87::model_clearing(&mut modeled) == 0 || unmodeled(&modeled) {
        return (plain, None);
    }
    let closed = read(&modeled).map(ClosedBody::Body);
    (plain, closed)
}

/// Whether a graph is an import thunk: one block of at most a branch
/// target marker and padding before a jump through a memory slot (a PLT
/// entry, a PE import thunk).
fn is_import_thunk(graph: &crate::analysis::FunctionGraph) -> bool {
    let [block] = graph.blocks.as_slice() else {
        return false;
    };
    let Some((jump, before)) = block.instructions.split_last() else {
        return false;
    };
    let text = jump.text.strip_prefix("bnd ").unwrap_or(&jump.text);
    text.starts_with("jmp ")
        && text.contains('[')
        && before
            .iter()
            .all(|insn| matches!(insn.text.as_str(), "endbr64" | "endbr32" | "nop"))
}

/// The argument registers the functions of one stored binary read, opened
/// lazily from the store and remembered for the process.
pub struct StoredReads {
    root: PathBuf,
    binary_id: String,
    snapshot: Option<OwnedSnapshot>,
    image: OnceLock<Option<Box<Image>>>,
    bodies: Mutex<HashMap<(u64, Discriminant<CallConvention>), Option<BodyReads>>>,
    /// Callee signatures (the callee-types layer), by entry and profile.
    signatures: Mutex<HashMap<(u64, ProfileId), Option<Arc<BodySignature>>>>,
    /// The image's caller index (the return-types layer), built on first
    /// use; `Some(None)` when the image has none.
    callers: Mutex<Option<Option<Arc<CallerIndex>>>>,
    /// Unread-result answers (the return-types layer), by entry.
    unread: Mutex<HashMap<u64, Option<Arc<UnreadResult>>>>,
    /// The image's AArch64 call index (the pair-results layer), built on
    /// first use; `Some(None)` when the image has none.
    a64_callers: Mutex<Option<Option<Arc<A64Callers>>>>,
    /// Second-result answers (the pair-results layer), by entry.
    second: Mutex<HashMap<u64, Option<Arc<SecondResult>>>>,
    /// Closed bodies (the valid-C layer, `analyze_closed`), by entry and
    /// convention.
    closed: Mutex<HashMap<(u64, Discriminant<CallConvention>), Option<ClosedBody>>>,
    /// The same answers where a caller may hand the result on (the
    /// source-structure layer), by entry.
    unread_handed_on: Mutex<HashMap<u64, Option<Arc<UnreadResult>>>>,
    /// The profiles signatures were asked under, in the order first asked.
    asked: Mutex<Vec<ProfileId>>,
}

impl fmt::Debug for StoredReads {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StoredReads")
            .field("binary_id", &self.binary_id)
            .finish_non_exhaustive()
    }
}

impl StoredReads {
    pub fn new(root: PathBuf, binary_id: String) -> Self {
        Self {
            root,
            binary_id,
            snapshot: None,
            image: OnceLock::new(),
            bodies: Mutex::new(HashMap::new()),
            signatures: Mutex::new(HashMap::new()),
            callers: Mutex::new(None),
            unread: Mutex::new(HashMap::new()),
            a64_callers: Mutex::new(None),
            second: Mutex::new(HashMap::new()),
            closed: Mutex::new(HashMap::new()),
            unread_handed_on: Mutex::new(HashMap::new()),
            asked: Mutex::new(Vec::new()),
        }
    }

    /// Set the input before publishing this private reader to sweep workers.
    pub(super) fn use_owned_snapshot(&mut self, snapshot: OwnedSnapshot) {
        self.snapshot = Some(snapshot);
    }

    fn image(&self) -> Option<&Image> {
        self.image
            .get_or_init(|| {
                if let Some(snapshot) = &self.snapshot {
                    return snapshot.open().ok().map(Box::new);
                }
                match crate::lookup::open_image_in_store(&self.root, &self.binary_id) {
                    Ok(crate::lookup::OpenedImage::Image(image)) => Some(image),
                    _ => None,
                }
            })
            .as_deref()
    }

    fn body(&self, entry: u64, convention: CallConvention) -> Option<BodyReads> {
        let key = (entry, std::mem::discriminant(&convention));
        if let Some(known) = self
            .bodies
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .get(&key)
        {
            return known.clone();
        }
        let image = self.image()?;
        let found = analyze(image, entry, convention);
        if image.capture_failure().is_some() {
            // `found` may be "no answer" only because a read of the verified
            // capture failed. It is not remembered, and the sweep records
            // nothing computed after that read.
            return found;
        }
        let mut bodies = self
            .bodies
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if bodies.len() < MAX_CACHED {
            bodies.insert(key, found.clone());
        }
        found
    }

    /// The signature the text of the function at `entry` gives itself under
    /// `profile` (see [`body_signature`]), read once per process. `callees`
    /// are the names this reader belongs to.
    pub fn body_signature(
        &self,
        entry: u64,
        profile: &'static super::profile::SemanticProfile,
        callees: &dyn super::calls::CalleeSource,
    ) -> Option<Arc<BodySignature>> {
        let key = (entry, profile.id);
        if let Some(known) = self
            .signatures
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .get(&key)
        {
            return known.clone();
        }
        self.note_profile(profile.id);
        let image = self.image()?;
        // Not held while the callee is decompiled: that may ask this
        // reader again.
        let found = body_signature(image, entry, profile, callees).map(Arc::new);
        if image.capture_failure().is_some() || super::cancel::requested() {
            // An answer cut short by a failed read of the verified capture
            // or by cancellation is not remembered; the output it went
            // into is not kept either.
            return found;
        }
        let mut signatures = self
            .signatures
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if signatures.len() < MAX_CACHED {
            signatures.insert(key, found.clone());
        }
        found
    }

    /// Note `profile` as one signatures are or may be asked under: a
    /// sweep notes the one each candidate's own run would ask under.
    pub fn note_profile(&self, profile: ProfileId) {
        let mut asked = self.asked.lock().unwrap_or_else(|error| error.into_inner());
        if !asked.contains(&profile) {
            asked.push(profile);
        }
    }

    /// The profiles signatures were asked under so far, or may be (see
    /// [`StoredReads::note_profile`]): callers decompiled under different
    /// profiles ask under different ones.
    pub fn asked_profiles(&self) -> Vec<ProfileId> {
        self.asked
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .clone()
    }

    /// Whether the signature of the function at `entry` under the profile
    /// `profile` is already known to this reader.
    pub fn knows_signature(&self, entry: u64, profile: ProfileId) -> bool {
        self.signatures
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .contains_key(&(entry, profile))
    }

    /// Remember `signature` as the answer of [`StoredReads::body_signature`]
    /// for the function at `entry` under the profile `profile`: what the
    /// sweep's own decompilation of that function found it to be, from the
    /// same graph and the same recovered function a read would make (see
    /// `pipeline::SignatureFork`). The answer a read already holds is kept;
    /// both are the same answer.
    pub fn publish_signature(
        &self,
        entry: u64,
        profile: ProfileId,
        signature: Option<Arc<BodySignature>>,
    ) {
        let mut signatures = self
            .signatures
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if signatures.len() < MAX_CACHED {
            signatures.entry((entry, profile)).or_insert(signature);
        }
    }

    /// Whether some direct call or jump of the image may reach `entry`, as
    /// the image's caller index (the return-types layer) reads its bytes;
    /// `None` when the image has no index.
    pub fn may_be_called(&self, entry: u64) -> Option<bool> {
        Some(self.caller_index()?.is_direct_target(entry))
    }

    /// Whether every caller in the image ignores the result of the function
    /// at `entry` (the return-types layer, see `return_uses`), read once per
    /// process from the image's caller index, itself built once.
    pub fn unread_result(&self, entry: u64) -> Option<Arc<UnreadResult>> {
        if let Some(known) = self
            .unread
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .get(&entry)
        {
            return known.clone();
        }
        let index = self.caller_index()?;
        let found = index.unread_result(entry).map(Arc::new);
        let mut unread = self
            .unread
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if unread.len() < MAX_CACHED {
            unread.insert(entry, found.clone());
        }
        found
    }

    /// What the callers in the image do with the second integer return
    /// register after a call of the function at `entry` (the pair-results
    /// layer, see `pair_results`): from the x86-64 caller index, or the
    /// AArch64 call index, each built once; read once per process.
    pub fn second_result(&self, entry: u64) -> Option<Arc<SecondResult>> {
        if let Some(known) = self
            .second
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .get(&entry)
        {
            return known.clone();
        }
        let image = self.image()?;
        let found = match image.info.architecture.as_str() {
            "x86_64" => self.caller_index()?.second_result(entry),
            "aarch64" => self.a64_callers()?.second_result(entry),
            _ => None,
        }
        .map(Arc::new);
        let mut second = self
            .second
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if second.len() < MAX_CACHED {
            second.insert(entry, found.clone());
        }
        found
    }

    /// As `unread_result`, where a caller that hands the result on to
    /// callers that ignore it does not read it (the source-structure layer,
    /// `CallerIndex::unread_result_handed_on`), read once per process.
    pub fn unread_result_handed_on(&self, entry: u64) -> Option<Arc<UnreadResult>> {
        if let Some(known) = self
            .unread_handed_on
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .get(&entry)
        {
            return known.clone();
        }
        let index = self.caller_index()?;
        let found = index.unread_result_handed_on(entry).map(Arc::new);
        let mut unread = self
            .unread_handed_on
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if unread.len() < MAX_CACHED {
            unread.insert(entry, found.clone());
        }
        found
    }

    fn a64_callers(&self) -> Option<Arc<A64Callers>> {
        let mut callers = self
            .a64_callers
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if let Some(known) = &*callers {
            return known.clone();
        }
        let image = self.image()?;
        let built = A64Callers::build(image).map(Arc::new);
        if image.capture_failure().is_some() {
            // An index cut short by a failed read of the verified capture
            // is not kept, and the sweep keeps nothing computed after it.
            return None;
        }
        *callers = Some(built.clone());
        built
    }

    /// The image's caller index (the return-types layer), built once.
    pub(crate) fn caller_index(&self) -> Option<Arc<CallerIndex>> {
        let mut callers = self
            .callers
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if let Some(known) = &*callers {
            return known.clone();
        }
        let image = self.image()?;
        let built = CallerIndex::build(image).map(Arc::new);
        if image.capture_failure().is_some() {
            // An index cut short by a failed read of the verified capture
            // is not kept, and the sweep keeps nothing computed after it.
            return None;
        }
        *callers = Some(built.clone());
        built
    }

    /// The argument registers of `convention` that the function at `entry`
    /// reads, as a mask over [`argument_registers`]; see
    /// [`resolve_reads`]. Under AAPCS32 (IR schema 61) an empty answer is
    /// given only when it is exact ([`BodyReads::exact`], nothing handed
    /// on): the caller then passes no argument at all.
    pub fn argument_reads(&self, entry: u64, convention: CallConvention) -> Option<u32> {
        let mask = resolve_reads(entry, |address| self.body(address, convention))?;
        if mask == 0 && convention == CallConvention::Aapcs32 {
            return (resolve_exact_reads(entry, |address| self.body(address, convention))
                == Some(0))
            .then_some(0);
        }
        Some(mask)
    }

    fn closed_body(&self, entry: u64, convention: CallConvention) -> Option<ClosedBody> {
        let key = (entry, std::mem::discriminant(&convention));
        if let Some(known) = self
            .closed
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .get(&key)
        {
            return known.clone();
        }
        let image = self.image()?;
        let (plain, found) = analyze_pair(image, entry, convention);
        if image.capture_failure().is_some() {
            // As for `body`: an answer a failed read cut short is not kept.
            return found;
        }
        // The plain answer of the same traversal, for `body`.
        {
            let mut bodies = self
                .bodies
                .lock()
                .unwrap_or_else(|error| error.into_inner());
            if bodies.len() < MAX_CACHED {
                bodies.entry(key).or_insert(plain);
            }
        }
        let mut closed = self
            .closed
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if closed.len() < MAX_CACHED {
            closed.insert(key, found.clone());
        }
        found
    }

    /// The argument registers of `convention` that the function at `entry`
    /// reads, when its body and every body it forwards a register to are
    /// closed ([`analyze_closed`], [`resolve_closed`]); the valid-C layer.
    /// `import_reads` gives the argument registers an import thunk's import
    /// reads (from its prototype).
    pub fn closed_argument_reads(
        &self,
        entry: u64,
        convention: CallConvention,
        import_reads: impl FnMut(u64) -> Option<u32>,
    ) -> Option<u32> {
        resolve_closed(
            entry,
            |address| self.closed_body(address, convention),
            import_reads,
        )
    }
}

/// The argument registers the function at `entry` reads, as
/// [`resolve_reads`] follows them, when every body the walk looks at has
/// an answer: a forwarded register whose destination has none leaves the
/// whole answer `None`. A register handed to an import thunk is read when
/// the import's prototype has a parameter in it (`import_reads`, `None`
/// without a prototype, which leaves the answer `None`); a thunk at `entry`
/// itself has no answer, its count being its prototype's. As for
/// [`resolve_reads`], a function already on the chain (recursion), one past
/// the depth ([`MAX_DEPTH`]) and one past the body budget ([`MAX_BODIES`])
/// read nothing more, and a register handed through a pointer is not read.
pub fn resolve_closed(
    entry: u64,
    mut body: impl FnMut(u64) -> Option<ClosedBody>,
    mut import_reads: impl FnMut(u64) -> Option<u32>,
) -> Option<u32> {
    fn visit(
        reads: BodyReads,
        chain: &mut Vec<u64>,
        budget: &mut usize,
        body: &mut dyn FnMut(u64) -> Option<ClosedBody>,
        import_reads: &mut dyn FnMut(u64) -> Option<u32>,
    ) -> Option<u32> {
        let mut mask = reads.direct;
        if chain.len() > MAX_DEPTH {
            return Some(mask);
        }
        for &(destination, handed) in &reads.forwarded {
            if handed & !mask == 0 || chain.contains(&destination) {
                continue;
            }
            let Some(left) = budget.checked_sub(1) else {
                break;
            };
            *budget = left;
            let read = match body(destination)? {
                ClosedBody::Thunk => import_reads(destination)?,
                ClosedBody::Body(inner) => {
                    chain.push(destination);
                    let read = visit(inner, chain, budget, body, import_reads);
                    chain.pop();
                    read?
                }
            };
            mask |= handed & read;
        }
        Some(mask)
    }
    let ClosedBody::Body(reads) = body(entry)? else {
        return None;
    };
    let mut budget = MAX_BODIES - 1;
    visit(
        reads,
        &mut vec![entry],
        &mut budget,
        &mut body,
        &mut import_reads,
    )
}

/// The argument registers the function at `entry` reads, following what
/// each body forwards through at most [`MAX_DEPTH`] functions and
/// [`MAX_BODIES`] bodies in all. A function already on the chain
/// (recursion), one past the depth and one past the body budget read
/// nothing more. `None` when the function at `entry` itself has no answer.
pub fn resolve_reads(entry: u64, mut body: impl FnMut(u64) -> Option<BodyReads>) -> Option<u32> {
    let mut budget = MAX_BODIES;
    let mut limited = |address: u64| {
        budget = budget.checked_sub(1)?;
        body(address)
    };
    fn visit(
        entry: u64,
        chain: &mut Vec<u64>,
        body: &mut dyn FnMut(u64) -> Option<BodyReads>,
    ) -> Option<u32> {
        let reads = body(entry)?;
        if chain.len() >= MAX_DEPTH {
            return Some(reads.direct);
        }
        chain.push(entry);
        let mask = reads.resolve(|destination| {
            if chain.contains(&destination) {
                None
            } else {
                visit(destination, chain, body)
            }
        });
        chain.pop();
        Some(mask)
    }
    visit(entry, &mut Vec::new(), &mut limited)
}

/// As [`resolve_reads`], but only from exact answers
/// ([`BodyReads::exact`]): `None` unless the body at `entry` and every
/// body a handed register reaches is exact, within the same bounds. A
/// register handed back to a function already on the chain (recursion)
/// is not read by that path.
pub fn resolve_exact_reads(
    entry: u64,
    mut body: impl FnMut(u64) -> Option<BodyReads>,
) -> Option<u32> {
    let mut budget = MAX_BODIES;
    fn visit(
        entry: u64,
        chain: &mut Vec<u64>,
        budget: &mut usize,
        body: &mut dyn FnMut(u64) -> Option<BodyReads>,
    ) -> Option<u32> {
        *budget = budget.checked_sub(1)?;
        let reads = body(entry).filter(|reads| reads.exact)?;
        let mut mask = reads.direct;
        if reads
            .forwarded
            .iter()
            .all(|&(_, handed)| handed & !mask == 0)
        {
            return Some(mask);
        }
        if chain.len() >= MAX_DEPTH {
            return None;
        }
        chain.push(entry);
        for &(destination, handed) in &reads.forwarded {
            if handed & !mask == 0 || chain.contains(&destination) {
                continue;
            }
            let Some(read) = visit(destination, chain, budget, body) else {
                chain.pop();
                return None;
            };
            mask |= handed & read;
        }
        chain.pop();
        Some(mask)
    }
    visit(entry, &mut Vec::new(), &mut budget, &mut body)
}

#[cfg(test)]
#[path = "callee_reads_tests.rs"]
mod tests;
