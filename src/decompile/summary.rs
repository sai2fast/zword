//! Local function summary: what one function's own body says about its
//! interface, with no knowledge of its callers or callees.
//!
//! A parameter is an argument location of the image's convention whose
//! entry value the function really uses. The return value is what reaches
//! the convention's return register at each return. A register is
//! preserved when the value at every return is the entry value itself;
//! only registers the body mentions are listed.
//! All of it is inference from one body: a parameter the function never
//! reads is not seen, and a register saved to the stack and restored is
//! not proven preserved until stack slots are tracked.

use serde::{Deserialize, Serialize};

use crate::ir::CallConvention;
use crate::ssa::Variable;

use super::calls::{
    CallTable, StackAccess, argument_registers, entry_stack_offset, float_argument_registers,
    incoming_stack_base, stack_pointer,
};
use super::confidence::Confidence;
use super::emit::{cumulative_fp_status_input, printed_operands, terminator_operands};
use super::hir::{Function, IntrinsicDef, Op, RetLoc, Terminator, ValueId, VarId};

pub const SUMMARY_SCHEMA_VERSION: u32 = 1;
/// Most stack parameters one summary lists.
pub const MAX_STACK_PARAMETERS: usize = 12;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ParamPlace {
    Register(VarId),
    /// Bytes above the stack pointer at function entry.
    Stack {
        offset: u32,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Param {
    pub place: ParamPlace,
    /// The register's name, or `stack_<offset>`.
    pub name: String,
    /// `Medium` for a location the body uses; `Low` for one listed only
    /// because a later location is used.
    pub confidence: Confidence,
}

/// Whether returns leave a value of the function's own making in the
/// return register.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Returns {
    /// Every return does.
    Value,
    /// Some returns do; the others leave the entry value or an unknown.
    Sometimes,
    /// No return does.
    Nothing,
    /// The function has no return.
    NoReturn,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FunctionSummary {
    pub schema: u32,
    pub entry: u64,
    /// The function's own name, when a table of the image names its entry.
    /// Set by the caller that has the name source; `summarize` sees only
    /// the body.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// The convention the parameters and the return value assume.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub convention: Option<CallConvention>,
    pub params: Vec<Param>,
    pub returns: Returns,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub return_register: Option<String>,
    /// Registers whose value at every return is their entry value.
    pub preserved: Vec<String>,
    /// Bytes the returns pop beyond the return address, when all agree.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stack_pop_bytes: Option<u16>,
    pub return_count: u32,
    pub call_count: u32,
    pub tail_call_count: u32,
}

impl FunctionSummary {
    /// Whether the listed parameters include both a general-purpose
    /// register and a floating-point register of the System V AMD64 or
    /// AAPCS64 conventions. The body shows each class in its own order but
    /// not how the two orders interleave, so a flat parameter list states
    /// an order between them the body does not establish.
    pub(crate) fn mixed_parameter_classes(&self) -> bool {
        let Some(float) = self
            .convention
            .and_then(super::xmm_results::FloatConvention::of)
            .filter(|float| *float != super::xmm_results::FloatConvention::MicrosoftX64)
        else {
            return false;
        };
        let mut integer = false;
        let mut floating = false;
        for param in &self.params {
            if matches!(param.place, ParamPlace::Stack { .. }) {
                continue;
            }
            if float.argument_registers().contains(&param.name.as_str()) {
                floating = true;
            } else {
                integer = true;
            }
        }
        integer && floating
    }
}

/// The trace gives boundaries and the restart identifies physical
/// registers. Require the body itself to use exactly those entry words.
fn go_register_prefix(function: &Function, used: &[bool], words: usize) -> bool {
    let abi = CallConvention::GoInternalAmd64;
    let mut mask = 0u16;
    for (value, &used) in function.values.iter().zip(used) {
        if used
            && let Op::LiveIn(var) = value.op
            && let Variable::Register { root } = &function.vars[usize::from(var)].variable
        {
            if let Some(index) = argument_registers(abi).iter().position(|&r| r == root) {
                mask |= 1 << index;
            } else if float_argument_registers(abi).contains(&root.as_str()) {
                return false;
            }
        }
    }
    mask == (1 << words) - 1
}

/// Only accept a single ordinary exit. Its dominators must read the
/// complete input, and that exit itself must write the entire result.
/// Go may overlap the last two vector copies of a non-vector-sized slot.
pub(super) fn go_stack_pair(
    function: &Function,
    summary: &mut FunctionSummary,
    bytes: u8,
    callees: &dyn super::calls::CalleeSource,
    calls: &CallTable,
    profile: &super::profile::SemanticProfile,
) -> Option<StackAccess> {
    let [receiver] = summary.params.as_slice() else {
        return None;
    };
    if receiver.name != "rax"
        || receiver.confidence != Confidence::Medium
        || summary.return_count != 1
        || summary.tail_call_count != 0
        || !(80..=120).contains(&bytes)
        || !bytes.is_multiple_of(8)
    {
        return None;
    }
    let sp = register(function, "rsp")?;
    let exit = function
        .blocks
        .iter()
        .position(|b| matches!(b.term, Terminator::Return { target: None, .. }))?;
    let mut index = exit;
    let mut loaded = 0u128;
    let mut written = 0u128;
    let width = i64::from(bytes);
    for _ in 0..function.blocks.len() {
        let block = function.blocks.get(index)?;
        for &id in &block.body {
            let value = function.value(id);
            let (addr, bits, store) = match value.op {
                Op::Load { addr, .. } => (addr, value.bits, false),
                Op::Store { addr, v, .. } => (addr, function.value(v).bits, true),
                _ => continue,
            };
            let Some(at) = entry_stack_offset(function, addr, sp) else {
                continue;
            };
            let end = at.checked_add(i64::from(bits.div_ceil(8)))?;
            if end <= 8 || at >= 8 + 2 * width {
                continue;
            }
            let start = if store { 8 + width } else { 8 };
            if at < start || end > start + width || !matches!(bits, 64 | 128) {
                return None;
            }
            let mask = ((1u128 << (bits / 8)) - 1) << (at - start);
            if !store {
                loaded |= mask;
            } else if index == exit {
                written |= mask;
            }
        }
        if index == 0 {
            break;
        }
        index = block.idom as usize;
    }
    let full = (1u128 << bytes) - 1;
    if index != 0 || loaded != full || written != full {
        return None;
    }
    let access = if profile.has_frame_bounds() {
        if check_stack_uses(function, sp, width, callees, None).is_some() {
            StackAccess::Objects(sp)
        } else {
            StackAccess::Memory
        }
    } else {
        if profile.has_frame_provenance() {
            check_stack_uses(function, sp, width, callees, Some(calls))?;
        }
        StackAccess::Objects(sp)
    };
    // The returned summary owns parameter names after this pass.
    summary.params.push(Param {
        place: ParamPlace::Stack { offset: 8 },
        name: "stack_8".to_owned(),
        confidence: Confidence::Medium,
    });
    summary.return_register = None;
    summary.returns = Returns::Value;
    Some(access)
}

/// Check every path, including blocks outside the exit's dominators.
/// Copies in SSA share a value. Refuse an address as soon as its use
/// would hide its origin, before a reload or merge can lose the offset.
fn check_stack_uses(
    function: &Function,
    sp: VarId,
    width: i64,
    callees: &dyn super::calls::CalleeSource,
    legacy_calls: Option<&CallTable>,
) -> Option<()> {
    use super::hir::{ArgLoc, Target};
    let offset = |id| entry_stack_offset(function, id, sp);
    let abi = CallConvention::GoInternalAmd64;
    for block in &function.blocks {
        let mut copied = 0u128;
        let mut copy_base = None;
        for &id in block.phis.iter().chain(&block.body) {
            let value = function.value(id);
            let (addr, bits, start) = match &value.op {
                Op::Load { addr, .. } => (*addr, value.bits, 8),
                Op::Store { addr, v, .. } => {
                    if offset(*v).is_some() {
                        return None;
                    }
                    // Only the historical renderer used an outgoing copy
                    // to discount an otherwise live physical candidate.
                    if legacy_calls.is_some()
                        && let Op::Load { addr: from, .. } = function.value(*v).op
                        && function.value(*v).bits == 128
                        && let Some(src) = offset(from)
                        && (8..=8 + width - 16).contains(&src)
                        && let Some(dest) = offset(*addr)
                        && dest <= -16
                    {
                        let base = dest.checked_sub(src - 8)?;
                        if base > -width || *copy_base.get_or_insert(base) != base {
                            return None;
                        }
                        copied |= 0xffff << (src - 8);
                    }
                    (*addr, function.value(*v).bits, 8 + width)
                }
                Op::Call(site) => {
                    if let Target::Indirect { value } = site.target
                        && offset(value).is_some()
                    {
                        return None;
                    }
                    for arg in &site.args {
                        let ArgLoc::Register(var) = arg.loc;
                        if var == sp || offset(arg.value).is_none_or(|at| at < 0) {
                            continue;
                        }
                        if site.convention != Some(abi) {
                            return None;
                        }
                        let Target::Direct { address } = site.target else {
                            // A gap can truncate the printed list before a
                            // register still holding the original address.
                            let call = legacy_calls?.of_value(id)?;
                            let local = copy_base?;
                            if offset(arg.value) != Some(8)
                                || copied != (1u128 << width) - 1
                                || !call.args.iter().any(|a| offset(a.value) == Some(local))
                                || call.args.iter().any(|a| a.value == arg.value)
                            {
                                return None;
                            }
                            continue;
                        };
                        if callees
                            .strict_shown_arity(address, abi)
                            .is_some_and(|a| a.exact_extended && a.reads == 0)
                        {
                            continue;
                        }
                        let frame = if legacy_calls.is_some() {
                            callees.go_frame_with_provenance(address)
                        } else {
                            callees.go_bounded_frame(address)
                        };
                        let n = match frame {
                            Some(crate::go_pclntab::GoFrame::Spills(n)) => n,
                            _ => callees.go_spilled_inputs(address)?,
                        };
                        if !argument_registers(abi)
                            .get(usize::from(n)..)?
                            .iter()
                            .any(|r| function.var_is(var, r))
                        {
                            return None;
                        }
                    }
                    copied = 0;
                    copy_base = None;
                    continue;
                }
                Op::Cmp { .. } | Op::Flags { .. } => continue,
                Op::Bin(..) if value.bits == 64 && offset(id).is_some() => continue,
                Op::OpaqueEffect { memory: true, .. } => return None,
                op => {
                    let mut escapes = false;
                    op.for_each_operand(|v| escapes |= offset(v).is_some());
                    if escapes {
                        return None;
                    }
                    continue;
                }
            };
            if let Some(at) = offset(addr) {
                let end = at.checked_add(i64::from(bits.div_ceil(8)))?;
                if end > 8 && at < 8 + 2 * width && (at < start || end > start + width) {
                    return None;
                }
            }
        }
        match &block.term {
            Terminator::Return { values, .. } => {
                for &(loc, v) in values {
                    if loc != RetLoc::Preserved(sp) && offset(v).is_some_and(|at| at >= 0) {
                        return None;
                    }
                }
            }
            Terminator::IndirectJump { .. } | Terminator::Unrecovered { .. } => return None,
            _ => {}
        }
    }
    Some(())
}

fn register(function: &Function, root: &str) -> Option<VarId> {
    function
        .vars
        .iter()
        .position(|var| matches!(&var.variable, Variable::Register { root: name } if name == root))
        .map(|index| index as VarId)
}

/// The register root a value reads from, when it reads a whole register.
fn read_register_root(value: &crate::ir::Value) -> Option<&str> {
    let crate::ir::Value::Read { location } = value else {
        return None;
    };
    match location.as_ref() {
        crate::ir::Location::Register { slice } => Some(slice.root.as_str()),
        _ => None,
    }
}

/// Whether `op` reads the entry value `reading` only as the lane-preserving
/// destination of a scalar conversion of `root`: the conversion writes the
/// register and the old value fills only lanes its result does not use.
/// Such a read does not make the register an argument; the old value of an
/// argument register a function never takes an argument from is its
/// caller's scratch.
fn lane_preserving_use(function: &Function, reading: ValueId, op: &Op, root: &str) -> bool {
    let Op::Intrinsic { name, args } = op else {
        return false;
    };
    let Some(IntrinsicDef::Effect { effect, reads, .. }) = function.intrinsics.get(*name as usize)
    else {
        return false;
    };
    let Some(position) = args.iter().position(|&arg| arg == reading) else {
        return false;
    };
    let Some(var) = reads
        .get(position)
        .and_then(|&var| function.vars.get(usize::from(var)))
    else {
        return false;
    };
    if !matches!(&var.variable, Variable::Register { root: name } if name == root) {
        return false;
    }
    match effect.as_ref() {
        crate::ir::Effect::X86Float {
            op,
            register: slice,
            source,
            ..
        } => {
            // A conversion whose source is the same register reads its
            // value: `cvtss2sd xmm0, xmm0` takes the low lane of xmm0.
            slice.root == root
                && read_register_root(source) != Some(root)
                && matches!(
                    op,
                    crate::ir::X86FloatOp::FromSigned
                        | crate::ir::X86FloatOp::Widen
                        | crate::ir::X86FloatOp::Narrow
                        | crate::ir::X86FloatOp::SquareRoot
                )
        }
        crate::ir::Effect::Aarch64Float {
            op,
            operands,
            destination,
            merge_from,
            ..
        } => {
            destination.as_ref().is_some_and(|slice| slice.root == root)
                && merge_from.as_ref().is_some_and(|slice| slice.root == root)
                && !operands
                    .iter()
                    .any(|value| read_register_root(value) == Some(root))
                && matches!(
                    op,
                    crate::ir::Aarch64FloatOp::Abs
                        | crate::ir::Aarch64FloatOp::Negate
                        | crate::ir::Aarch64FloatOp::SquareRoot
                        | crate::ir::Aarch64FloatOp::Convert
                )
        }
        _ => false,
    }
}

/// Whether every use of `live` is a lane-preserving conversion of `root`
/// and none is a terminator's value. [`live`] is the value of the
/// register's entry.
fn only_lane_preserved(function: &Function, live: ValueId, root: &str) -> bool {
    let mut seen = false;
    let mut lane = true;
    for block in &function.blocks {
        if block.body.contains(&live) {
            return false;
        }
        block.term.for_each_operand(|operand| {
            if operand == live {
                lane = false;
            }
        });
    }
    for value in &function.values {
        value.op.for_each_operand(|operand| {
            if operand == live {
                seen = true;
                if !lane_preserving_use(function, live, &value.op, root) {
                    lane = false;
                }
            }
        });
    }
    seen && lane
}

/// Mark every value the function really reads: everything reached from
/// its stores, calls and other effects and from what its exits show.
///
/// A candidate argument list or an exit's observation only says a value
/// could be read; a recovered argument, an operand, a condition or a
/// returned value does read it. A join is read only when something reads
/// the join: a loop that merges an argument register's entry value with
/// what a call left in it, for the sake of a later call that shows no such
/// argument, does not read the register.
fn real_uses(function: &Function, calls: &CallTable) -> Vec<bool> {
    real_uses_with(function, calls, true)
}

fn real_uses_without_stores(function: &Function, calls: &CallTable) -> Vec<bool> {
    real_uses_with(function, calls, false)
}

fn real_uses_with(function: &Function, calls: &CallTable, include_stores: bool) -> Vec<bool> {
    let mut used = vec![false; function.values.len()];
    let mut work: Vec<ValueId> = Vec::new();
    let mark = |id: ValueId, used: &mut Vec<bool>, work: &mut Vec<ValueId>| {
        if let Some(slot) = used.get_mut(id as usize)
            && !std::mem::replace(slot, true)
        {
            work.push(id);
        }
    };
    let mut operands = Vec::new();
    for (index, block) in function.blocks.iter().enumerate() {
        for &id in &block.body {
            if function.is_root(id)
                && (include_stores || !matches!(function.value(id).op, Op::Store { .. }))
            {
                mark(id, &mut used, &mut work);
            }
        }
        terminator_operands(function, calls, index as u32, &mut operands);
        for &operand in &operands {
            mark(operand, &mut used, &mut work);
        }
        if let Terminator::Return {
            target: Some(target),
            ..
        } = &block.term
        {
            mark(*target, &mut used, &mut work);
        }
    }
    while let Some(id) = work.pop() {
        match &function.value(id).op {
            Op::Phi { inputs, .. } => {
                for &(_, input) in inputs.iter() {
                    mark(input, &mut used, &mut work);
                }
            }
            Op::Result { of, index } => {
                let of = *of;
                let index = *index;
                mark(of, &mut used, &mut work);
                if let Some(status_arg) = cumulative_fp_status_input(function, of, index) {
                    mark(status_arg, &mut used, &mut work);
                }
            }
            Op::CallResult { call: of, .. } => {
                mark(*of, &mut used, &mut work);
            }
            _ => {
                printed_operands(function, calls, id, &mut operands);
                for &operand in &operands {
                    mark(operand, &mut used, &mut work);
                }
            }
        }
    }
    used
}

/// Summarise a simplified function under the convention of its image.
///
/// With `float_parameters` (semantic row 74) a Microsoft x64 function's
/// parameter at a position is its XMM register when the body reads that
/// register's entry value and not the integer register's: the convention
/// passes the argument of a position in one of the two.
pub fn summarize(
    function: &Function,
    calls: &CallTable,
    convention: Option<CallConvention>,
    float_parameters: bool,
) -> FunctionSummary {
    summarize_with_go_floats(
        function,
        calls,
        convention,
        float_parameters,
        false,
        false,
        None,
    )
}

/// As [`summarize`], and when `go_float_parameters` is set
/// (`PassSet::EXTENDED_ABI_ARITY`), also lists floating-point parameters passed
/// in Go's independent FP register bank (`xmm0` to `xmm14` on amd64, `v0` to
/// `v15` on arm64). With `printed_stack_reads` (the use-types layer) a load
/// of a stack argument slot whose value nothing printed reads, such as an
/// epilogue's restore of a register its caller saved, reads no argument.
pub(super) fn summarize_with_go_floats(
    function: &Function,
    calls: &CallTable,
    convention: Option<CallConvention>,
    float_parameters: bool,
    go_float_parameters: bool,
    printed_stack_reads: bool,
    restart_words: Option<usize>,
) -> FunctionSummary {
    let used = real_uses(function, calls);
    let convention = if restart_words.is_some_and(|n| go_register_prefix(function, &used, n)) {
        Some(CallConvention::GoInternalAmd64)
    } else {
        convention
    };
    let live_in = |var: VarId| {
        function
            .values
            .iter()
            .position(|value| matches!(value.op, Op::LiveIn(same) if same == var))
    };
    let mut params = Vec::new();
    if let Some(convention) = convention {
        let registers = argument_registers(convention);
        let read: Vec<Option<(VarId, bool)>> = registers
            .iter()
            .map(|root| {
                let var = register(function, root)?;
                Some((var, live_in(var).is_some_and(|value| used[value])))
            })
            .collect();
        let integer_count = read
            .iter()
            .rposition(|entry| entry.is_some_and(|(_, used)| used))
            .map_or(0, |last| last + 1);
        let push_integer = |params: &mut Vec<Param>, index: usize| {
            let (var, confidence) = match read[index] {
                Some((var, true)) => (Some(var), Confidence::Medium),
                Some((var, false)) => (Some(var), Confidence::Low),
                None => (None, Confidence::Low),
            };
            params.push(Param {
                // A register the body never mentions has no variable; the
                // gap is still a parameter position.
                place: ParamPlace::Register(var.unwrap_or(VarId::MAX)),
                name: registers[index].to_owned(),
                confidence,
            });
        };
        let float = float_parameters
            .then(|| super::xmm_results::FloatConvention::of(convention))
            .flatten();
        let float_var = |root: &str, skip_lane_only: bool| {
            let var = register(function, root)?;
            let live = live_in(var)?;
            if !used[live]
                || (skip_lane_only && only_lane_preserved(function, live as ValueId, root))
            {
                return None;
            }
            Some(var)
        };
        // Register positions already listed, by class: the Microsoft x64
        // branch lists one position at a time (its floating-point
        // parameters replace the integer ones), the class branch lists the
        // integer class first.
        let integer_listed;
        if float == Some(super::xmm_results::FloatConvention::MicrosoftX64) {
            // Microsoft x64 passes the argument at position N in the Nth
            // integer register or in the Nth XMM register: one register per
            // position, so the floating-point value replaces the integer
            // one at its own position.
            let float = float.expect("the Microsoft x64 branch");
            let floats: Vec<Option<VarId>> = float
                .argument_registers()
                .iter()
                .enumerate()
                .map(|(index, root)| {
                    let integer = read
                        .get(index)
                        .copied()
                        .flatten()
                        .is_some_and(|(_, used)| used);
                    (!integer).then(|| float_var(root, false)).flatten()
                })
                .collect();
            let float_count = floats
                .iter()
                .rposition(Option::is_some)
                .map_or(0, |last| last + 1);
            let count = integer_count.max(float_count);
            for index in 0..count {
                if let Some(var) = floats.get(index).copied().flatten() {
                    params.push(Param {
                        place: ParamPlace::Register(var),
                        name: function.var_name(var),
                        confidence: Confidence::Medium,
                    });
                    continue;
                }
                push_integer(&mut params, index);
            }
            integer_listed = count;
        } else {
            for index in 0..integer_count {
                push_integer(&mut params, index);
            }
            integer_listed = integer_count;
            if let Some(float) = float {
                // System V AMD64 and AAPCS64 number their floating-point
                // argument registers by value class: the integer and
                // floating-point registers the body reads are two ordered
                // classes, and the merge of the orders (the C parameter
                // order) is not recoverable. Every read floating-point
                // position is listed, up to the last one; a gap before it is
                // its floating-point register, never the integer register of
                // the same position, which the body gives no reason to
                // prefer. A register whose entry value only a scalar
                // conversion's lane-preserving destination read uses is no
                // floating-point input (`only_lane_preserved`).
                let floats: Vec<Option<VarId>> = float
                    .argument_registers()
                    .iter()
                    .map(|root| float_var(root, true))
                    .collect();
                let float_count = floats
                    .iter()
                    .rposition(Option::is_some)
                    .map_or(0, |last| last + 1);
                for (index, root) in float
                    .argument_registers()
                    .iter()
                    .enumerate()
                    .take(float_count)
                {
                    match floats[index] {
                        Some(var) => params.push(Param {
                            place: ParamPlace::Register(var),
                            name: function.var_name(var),
                            confidence: Confidence::Medium,
                        }),
                        None => params.push(Param {
                            place: ParamPlace::Register(
                                register(function, root).unwrap_or(VarId::MAX),
                            ),
                            name: (*root).to_owned(),
                            confidence: Confidence::Low,
                        }),
                    }
                }
            }
        }
        // Independent floating-point parameter register bank (Go internal ABI:
        // `xmm0` to `xmm14` on amd64, `v0` to `v15` on arm64; System V AMD64:
        // `xmm0` to `xmm7`).
        if go_float_parameters {
            let fp_regs = if !float_parameters && convention == CallConvention::SysvAmd64 {
                &super::ssa_build::SYSV_AMD64_FLOAT_ARGUMENTS[..]
            } else {
                float_argument_registers(convention)
            };
            if !fp_regs.is_empty() {
                // On System V AMD64 (section 3.5.7), a variadic prologue reads
                // AL (`rax`) and conditionally stores all 8 XMM0..XMM7 into the
                // register save area for `va_arg`. Those stores are not real FP
                // parameters; require a non-store use when `rax` is live-in.
                let sysv_variadic = convention == CallConvention::SysvAmd64
                    && register(function, "rax")
                        .and_then(&live_in)
                        .is_some_and(|value| used[value]);
                let non_store_used =
                    sysv_variadic.then(|| real_uses_without_stores(function, calls));
                let fp_used = non_store_used.as_deref().unwrap_or(&used);
                let fp_read: Vec<Option<(VarId, bool)>> = fp_regs
                    .iter()
                    .map(|root| {
                        let var = register(function, root)?;
                        Some((var, live_in(var).is_some_and(|value| fp_used[value])))
                    })
                    .collect();
                let fp_count = fp_read
                    .iter()
                    .rposition(|entry| entry.is_some_and(|(_, used)| used))
                    .map_or(0, |last| last + 1);
                for (index, root) in fp_regs.iter().enumerate().take(fp_count) {
                    let (var, confidence) = match fp_read[index] {
                        Some((var, true)) => (Some(var), Confidence::Medium),
                        Some((var, false)) => (Some(var), Confidence::Low),
                        None => (None, Confidence::Low),
                    };
                    params.push(Param {
                        place: ParamPlace::Register(var.unwrap_or(VarId::MAX)),
                        name: (*root).to_owned(),
                        confidence,
                    });
                }
            }
        }
        // Stack parameters: slots above the incoming base that the body
        // loads without storing, OR loads in the entry block before any store
        // to that slot (handles compilers that later spill back into their
        // own incoming stack-parameter slot). They follow a full set of
        // register parameters, which the heuristic adds at low confidence.
        if let (Some(base), Some(sp)) = (
            incoming_stack_base(convention),
            stack_pointer(convention).and_then(|root| register(function, root)),
        ) {
            let mut loaded = [false; MAX_STACK_PARAMETERS];
            let mut stored = [false; MAX_STACK_PARAMETERS];
            let mut loaded_before_store = [false; MAX_STACK_PARAMETERS];
            let word = super::calls::stack_argument_slot_bytes(convention);
            let slot = |address: ValueId| {
                let relative = entry_stack_offset(function, address, sp)?.checked_sub(base)?;
                (relative >= 0
                    && relative % word == 0
                    && (relative / word) < MAX_STACK_PARAMETERS as i64)
                    .then_some((relative / word) as usize)
            };
            // Mark every argument slot whose byte interval overlaps a stack
            // store `[relative, relative + bytes)` (including unaligned or wide
            // stores that straddle a slot boundary).
            let mark_store_overlap = |address: ValueId,
                                      value_id: ValueId,
                                      target: &mut [bool; MAX_STACK_PARAMETERS]|
             -> bool {
                let Some(offset) = entry_stack_offset(function, address, sp) else {
                    return false;
                };
                let Some(relative) = offset.checked_sub(base) else {
                    return true;
                };
                let bytes = i64::from(function.value(value_id).bits.max(8).div_ceil(8));
                let Some(end) = relative.checked_add(bytes) else {
                    return true;
                };
                for (index, slot_flag) in target.iter_mut().enumerate() {
                    let slot_start = word * index as i64;
                    let slot_end = slot_start + word;
                    if relative < slot_end && end > slot_start {
                        *slot_flag = true;
                    }
                }
                true
            };
            if let Some(entry_block) = function.blocks.first() {
                let mut stored_in_entry = [false; MAX_STACK_PARAMETERS];
                for &id in &entry_block.body {
                    match &function.value(id).op {
                        Op::Load { addr, .. } if used[id as usize] => {
                            if let Some(index) = slot(*addr)
                                && !stored_in_entry[index]
                            {
                                loaded_before_store[index] = true;
                            }
                        }
                        Op::Store { addr, v, .. } => {
                            if !mark_store_overlap(*addr, *v, &mut stored_in_entry) {
                                break;
                            }
                        }
                        Op::Call { .. } | Op::OpaqueEffect { memory: true, .. } => break,
                        _ => {}
                    }
                }
            }
            for (id, value) in function.values.iter().enumerate() {
                match &value.op {
                    Op::Load { addr, .. } => {
                        if let Some(index) = slot(*addr)
                            && (!printed_stack_reads || used[id])
                        {
                            loaded[index] = true;
                        }
                    }
                    Op::Store { addr, v, .. } => {
                        mark_store_overlap(*addr, *v, &mut stored);
                    }
                    _ => {}
                }
            }
            let stack = (0..MAX_STACK_PARAMETERS)
                .rposition(|index| loaded[index] && (!stored[index] || loaded_before_store[index]))
                .map_or(0, |last| last + 1);
            if stack > 0 {
                for (index, root) in registers.iter().enumerate().skip(integer_listed) {
                    params.push(Param {
                        place: ParamPlace::Register(read[index].map_or(VarId::MAX, |(var, _)| var)),
                        name: (*root).to_owned(),
                        confidence: Confidence::Low,
                    });
                }
                for index in 0..stack {
                    let offset = (base + word * index as i64) as u32;
                    params.push(Param {
                        place: ParamPlace::Stack { offset },
                        name: format!("stack_{offset:x}"),
                        confidence: Confidence::Low,
                    });
                }
            }
        }
    }

    let mut return_count = 0u32;
    let mut tail_call_count = 0u32;
    let mut with_value = 0u32;
    let mut return_register = None;
    let mut pops: Option<Option<u16>> = None;
    let mut preserved: Option<Vec<VarId>> = None;
    for block in &function.blocks {
        let values = match &block.term {
            Terminator::Return {
                values,
                stack_pop_bytes,
                ..
            } => {
                return_count += 1;
                pops = Some(match pops {
                    None => Some(*stack_pop_bytes),
                    Some(Some(known)) if known == *stack_pop_bytes => Some(known),
                    Some(_) => None,
                });
                if let Some((RetLoc::Vector(var), _)) = super::emit::returned_at(function, values) {
                    // The return shows XMM0's value.
                    return_register = Some(function.var_name(var));
                    with_value += 1;
                } else if let Some(&(RetLoc::Integer(var), value)) = values
                    .iter()
                    .find(|(loc, _)| matches!(loc, RetLoc::Integer(_)))
                {
                    return_register = Some(function.var_name(var));
                    // A pair (the pair-results layer) is a value whatever
                    // its low half is.
                    if returned_value(function, var, value)
                        || super::emit::pair_returned(function, values).is_some()
                    {
                        with_value += 1;
                    }
                }
                values
            }
            Terminator::TailCall { values, .. } => {
                tail_call_count += 1;
                values
            }
            _ => continue,
        };
        let here: Vec<VarId> = values
            .iter()
            .filter_map(|&(loc, value)| match loc {
                RetLoc::Preserved(var)
                    if matches!(function.value(value).op, Op::LiveIn(same) if same == var) =>
                {
                    Some(var)
                }
                _ => None,
            })
            .collect();
        preserved = Some(match preserved {
            None => here,
            Some(known) => known.into_iter().filter(|var| here.contains(var)).collect(),
        });
    }
    let returns = if return_count == 0 {
        Returns::NoReturn
    } else if with_value == return_count {
        Returns::Value
    } else if with_value == 0 {
        Returns::Nothing
    } else {
        Returns::Sometimes
    };
    let call_count = calls.calls.iter().filter(|call| !call.tail).count() as u32;
    // A tail-called function's result is this function's result, so a
    // function whose only exits are tail calls returns what they return.
    let returns = match (returns, tail_call_count) {
        (Returns::NoReturn, 1..) => Returns::Sometimes,
        (returns, _) => returns,
    };
    FunctionSummary {
        schema: SUMMARY_SCHEMA_VERSION,
        entry: function.entry,
        name: None,
        convention,
        params,
        returns,
        return_register,
        preserved: preserved
            .unwrap_or_default()
            .into_iter()
            .map(|var| function.var_name(var))
            .collect(),
        stack_pop_bytes: pops.flatten(),
        return_count,
        call_count,
        tail_call_count,
    }
}

/// Whether the value reaching the return register at a return is one the
/// function produced on every path: not the register's own entry value,
/// not an unbound result, and not a join that some path reaches with either. A
/// function that leaves the register alone on one path does not return a
/// value a caller could use.
/// not an unbound result, and not a join that some path reaches with either. A
/// function that leaves the register alone on one path does not return a
/// value a caller could use.
pub fn returned_value(function: &Function, var: VarId, value: ValueId) -> bool {
    // Only an unknown, an entry value and a join need the walk below; any
    // other value is one the function produced.
    if !matches!(
        function.value(value).op,
        Op::Unknown { .. } | Op::LiveIn(_) | Op::Phi { .. }
    ) {
        return true;
    }
    let mut seen: Vec<ValueId> = Vec::new();
    let mut work = vec![(value, 0u8)];
    while let Some((id, depth)) = work.pop() {
        if seen.contains(&id) {
            continue;
        }
        seen.push(id);
        match &function.value(id).op {
            // An explicit DIT read after a clobber still produces a return
            // value. Its operand is unknown rather than an untouched result
            // register, so the printer keeps it visible.
            Op::Unknown { var: source, .. }
                if matches!(
                    &function.vars[usize::from(*source)].variable,
                    Variable::Register { root } if root == "dit"
                ) => {}
            Op::Unknown { .. } => return false,
            Op::LiveIn(same) if *same == var => return false,
            Op::Phi { inputs, .. } if depth < 8 && seen.len() < 64 => {
                work.extend(inputs.iter().map(|&(_, input)| (input, depth + 1)));
            }
            _ => {}
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decompile::calls::CallTable;
    use crate::decompile::ssa_build::tests::{
        based, block, constant, function, load, store, write,
    };
    use crate::decompile::ssa_build::{BuildOptions, build};
    use crate::ir::CallConvention;

    #[test]
    fn unaligned_stack_store_overlapping_arg_slot_suppresses_false_stack_param() {
        // SysV x86-64: incoming stack arg 0 is at [rsp + 8..16).
        // Writing an 8-byte store at [rsp + 4..12) overlaps arg slot 0 before
        // loading [rsp + 8]; it must NOT be treated as an incoming stack param.
        let ir = function(vec![block(
            0,
            &[],
            vec![
                store(based("rsp", 4), constant(0x1122_3344_5566_7788)),
                write("rax", load(based("rsp", 8))),
                crate::ir::Effect::Return { stack_pop_bytes: 0 },
            ],
        )]);
        let built = build(&ir, &BuildOptions::default()).expect("ssa");
        let calls = CallTable::default();
        let summary = summarize(
            &built.function,
            &calls,
            Some(CallConvention::SysvAmd64),
            false,
        );
        assert!(
            !summary
                .params
                .iter()
                .any(|p| matches!(p.place, ParamPlace::Stack { .. })),
            "overlapping unaligned store must not produce a stack param: {:?}",
            summary.params
        );
    }
}
