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

use crate::fast_hash::FastHashMap;
use std::collections::HashMap;
use std::fmt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use crate::analysis::{AnalysisStatus, Limits};
use crate::image::{Image, OwnedSnapshot};
use crate::ir::{BinaryOp, CallConvention, Effect, lift_function_for_schema};
use crate::ssa::Variable;

use super::calls::{Callee, CalleeSource, TailInputs, argument_registers, stack_pointer};
use super::hir::{ArgLoc, CallSite, Function, IssueKind, Op, Target, Terminator, ValueId};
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
/// Functions a chain of forwarding wrappers is followed through for archived
/// `resolve_reads` and `CALLEE_ARITY` (`exact`).
pub const MAX_DEPTH: usize = 3;
/// Functions a chain of forwarding wrappers or checked callees is followed
/// through under `EXTENDED_ABI_ARITY` (`exact_extended`), deep enough to prove
/// standard 5 to 6 hop Rust/C++ panic and unwind chains while still strictly
/// bounded by [`MAX_BODIES`].
const MAX_ARITY_DEPTH: usize = 7;
/// Function bodies one answer looks at, the queried one included: each
/// body may forward to many functions, so the depth alone does not bound
/// the work of one query.
pub const MAX_BODIES: usize = 64;
/// Shards per cache table in [`StoredReads`] to avoid cross-worker `RwLock`
/// contention on multi-worker sweeps.
const CACHE_SHARDS: usize = 32;
/// Answers one process keeps per image across all shards (`1 << 20` covers
/// 100% of large 750k+ function binaries such as browser DLLs without freezing).
const MAX_CACHED: usize = 1 << 20;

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

/// Summary of the argument registers a callee reads (`PassSet::CALLEE_ARITY`,
/// refined by `PassSet::EXTENDED_ABI_ARITY`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CalleeArity {
    /// Mask of integer argument registers read (bit `i` for register `i`).
    pub reads: u32,
    /// True when the callee's complete closed body proves it reads no other
    /// integer, floating-point, or stack arguments.
    pub exact: bool,
    /// True when the callee's complete closed body (including `NoReturn` exits
    /// and zero-read chains that overwrite the first argument register before
    /// forwarding) proves no other argument is read (`PassSet::EXTENDED_ABI_ARITY`).
    pub exact_extended: bool,
}

/// Per-body arity facts before resolving forwarded calls.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BodyArity {
    pub reads: BodyReads,
    pub exact: bool,
    /// True when the body itself is closed under `EXTENDED_ABI_ARITY`
    /// (allowing `Terminator::NoReturn` exits).
    pub exact_extended: bool,
    /// True when the first argument register is unconditionally overwritten in
    /// the entry block before any read, call, or opaque effect (and the body
    /// is non-variadic with no float live-in or caller-stack argument load).
    pub arg0_killed: bool,
    /// Bitmask of integer argument registers unconditionally overwritten before
    /// any read on all paths (under the same ABI guards as `arg0_killed`).
    pub killed_args: u32,
    /// First-wave direct/resolved-slot callees (on separate-float-bank ABIs)
    /// and direct/resolved-slot tail-jump targets whose own `exact_extended`
    /// proof is required to rule out unobserved float or caller-stack reads.
    pub checked_callees: Vec<u64>,
    /// True when the body's own CFG is closed and the only reason standalone
    /// `exact_extended` was cleared is an unverified callee in `checked_callees`.
    pub closed_if_callees_exact: bool,
    /// The shown-arity layer's direct reads (`PassSet::SHOWN_ARITY`): those of
    /// `reads.direct` that are not only the stores of a variadic register
    /// save area, and the entry values an unresolved indirect call is shown
    /// to take.
    pub shown_direct: u32,
    /// The shown-arity layer's forwards: `reads.forwarded` with arguments
    /// narrowed over their own entry value.
    pub shown_forwarded: Vec<(u64, u32)>,
    /// `exact_extended` under the shown-arity layer: an unresolved indirect
    /// call that shows its arguments reads only those, and a body with a
    /// variadic register save area is never closed (its callers pass what
    /// they set).
    pub shown_closed: bool,
    /// `closed_if_callees_exact` under the same rules.
    pub shown_closed_if_callees_exact: bool,
    /// An unresolved indirect call or tail jump of the body leaves an
    /// argument register past the arguments it shows holding the body's
    /// entry value: the unknown callee may read it, so under the strict
    /// rules (`PassSet::STRICT_SHOWN_ARITY`) the body is open.
    pub shown_entry_open: bool,
    /// Direct tail jumps to a callee with a prototype, whose reads are
    /// already in `shown_direct`: the strict rules follow no forward to them.
    pub shown_prototyped_tails: Vec<u64>,
}

fn is_positional_c_abi(convention: CallConvention) -> bool {
    matches!(
        convention,
        CallConvention::SysvAmd64 | CallConvention::MicrosoftX64 | CallConvention::Aapcs64
    )
}

/// Blocks reachable from entry (`block 0`) without crossing an `Op::Call` of
/// `convention` (which clobbers every caller-saved integer and float argument
/// register under positional C/Rust ABIs).
fn blocks_reachable_without_call(function: &Function, convention: CallConvention) -> Vec<bool> {
    let n = function.blocks.len();
    let mut reachable = vec![false; n];
    if n == 0 {
        return reachable;
    }
    let mut stack = Vec::with_capacity(n.min(16));
    reachable[0] = true;
    stack.push(0usize);
    while let Some(idx) = stack.pop() {
        let block = &function.blocks[idx];
        let has_clobbering_call = block.body.iter().any(|&id| {
            matches!(
                function.values.get(id as usize).map(|v| &v.op),
                Some(Op::Call(site)) if site.convention == Some(convention)
            )
        });
        if has_clobbering_call {
            continue;
        }
        for &succ in &block.succs {
            let succ_idx = succ as usize;
            if let Some(slot) = reachable.get_mut(succ_idx)
                && !*slot
            {
                *slot = true;
                stack.push(succ_idx);
            }
        }
    }
    reachable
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
    scan_reads(function, convention, tail_jumps, false, &|_| None, &|_| {
        false
    })
    .reads
}

/// What [`scan_reads`] finds in one body.
struct Scan {
    reads: BodyReads,
    /// Values something reads, by id.
    used: Vec<bool>,
    /// A System V body that reads AL at entry.
    variadic: bool,
    /// A bounded walk of what an argument holds could not finish.
    overflow: bool,
    /// The shown-arity layer's direct reads: `reads.direct` without the
    /// stores of a variadic register save area ([`variadic_save_area`]).
    shown_direct: u32,
    /// The registers of that save area.
    save_area: u32,
    /// The shown-arity layer's forwards: `reads.forwarded`, where an
    /// argument whose low bits the body wrote over the register's own entry
    /// value hands on those bits only ([`narrowed_over_entry`]).
    shown_forwarded: Vec<(u64, u32)>,
}

/// The value a call argument in register `var` shows when the shown-arity
/// layer narrows it: the low bits the function wrote over the register's
/// own entry value (`setne cl` over the incoming RCX). A caller that writes
/// only those bits passes only them, since the convention leaves the rest
/// of the register undefined for a narrow parameter; the entry value is no
/// part of the argument. Any other value is itself.
pub(super) fn narrowed_over_entry(function: &Function, var: usize, value: ValueId) -> ValueId {
    match function.values.get(value as usize).map(|node| &node.op) {
        Some(Op::Insert { lo: 0, into, v, .. })
            if matches!(
                function.values.get(*into as usize).map(|node| &node.op),
                Some(Op::LiveIn(entry)) if usize::from(*entry) == var
            ) && function
                .values
                .get(*v as usize)
                .is_some_and(|node| node.class == super::hir::Class::Int) =>
        {
            *v
        }
        _ => value,
    }
}

/// The argument registers whose entry values a variadic prologue stores in
/// its register save area, as a mask over [`argument_registers`]; 0 when the
/// body has none. Only these two conventions are read here: System V marks
/// a variadic body by its read of AL (`scan_reads`).
///
/// - AAPCS64: the stores, in stack slots, of the trailing run `x_k..x7`,
///   with those of a trailing run of `v_m..v7`: a body that stores the entry
///   values of the floating-point argument registers it was not given is
///   saving them for `va_arg`.
/// - Microsoft x64: the spills of the trailing run `..r9` to their own home
///   slots, when the body takes the address of the first of them, as
///   `va_start` does.
///
/// `stores` are the `(address, value)` pairs of the body's stores.
fn variadic_save_area(
    function: &Function,
    convention: CallConvention,
    stores: &[(ValueId, ValueId)],
    sp_var: Option<usize>,
) -> u32 {
    let Some(sp) = sp_var else {
        return 0;
    };
    // Whether the body stores the entry value of `root` to the stack slot at
    // entry-relative `offset`.
    let saved_at = |root: &str, offset: i64| {
        stores.iter().any(|&(addr, value)| {
            let Some(Op::LiveIn(var)) = function.values.get(value as usize).map(|node| &node.op)
            else {
                return false;
            };
            let named = matches!(
                function.vars.get(usize::from(*var)).map(|info| &info.variable),
                Some(Variable::Register { root: name }) if name == root
            );
            named && entry_sp_offset(function, addr, sp, 0) == Some(offset)
        })
    };
    // The first index of the longest run of `roots` ending at the last one
    // whose saves are one contiguous area, `width` bytes each in register
    // order; `None` when the last root has no save. The saves of the last
    // root are read as they are found.
    let run_start = |roots: &[&str], width: i64| -> Option<usize> {
        let last = roots.len().checked_sub(1)?;
        stores
            .iter()
            .filter(|&&(_, value)| {
                matches!(
                    function.values.get(value as usize).map(|node| &node.op),
                    Some(Op::LiveIn(var)) if matches!(
                        function.vars.get(usize::from(*var)).map(|info| &info.variable),
                        Some(Variable::Register { root: name }) if name == roots[last]
                    )
                )
            })
            .filter_map(|&(addr, _)| entry_sp_offset(function, addr, sp, 0))
            .map(|top| {
                let mut start = last;
                while start > 0
                    && saved_at(roots[start - 1], top - width * (last - start + 1) as i64)
                {
                    start -= 1;
                }
                start
            })
            .min()
    };
    let registers = argument_registers(convention);
    let mask_from = |start: usize| -> u32 {
        (start..registers.len().min(32)).fold(0, |mask, index| mask | (1 << index))
    };
    match convention {
        CallConvention::Aapcs64 => {
            const VECTORS: [&str; 8] = ["v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7"];
            // Most bodies save no `x7`: the vector run is read only after
            // the integer one is found.
            match run_start(registers, 8) {
                Some(start) if run_start(&VECTORS, 16).is_some() => mask_from(start),
                _ => 0,
            }
        }
        CallConvention::MicrosoftX64 => {
            // Each spill is to its own home slot: entry + 8 for RCX up to
            // entry + 0x20 for R9.
            let home = |index: usize| 8 + 8 * index as i64;
            let mut start = registers.len();
            while start > 0 && saved_at(registers[start - 1], home(start - 1)) {
                start -= 1;
            }
            if start == registers.len() {
                return 0;
            }
            // `va_start`: the address of the first saved slot is a value the
            // body stores or hands to a call.
            let first = home(start);
            let at_first = |value: ValueId| entry_sp_offset(function, value, sp, 0) == Some(first);
            let taken = stores.iter().any(|&(_, value)| at_first(value))
                || function.values.iter().any(|node| {
                    matches!(&node.op, Op::Call(site)
                        if site.args.iter().any(|arg| at_first(arg.value)))
                });
            if taken { mask_from(start) } else { 0 }
        }
        _ => 0,
    }
}

fn scan_reads(
    function: &Function,
    convention: CallConvention,
    tail_jumps: &[u64],
    lazy_extract: bool,
    resolve_slot: &dyn Fn(u64) -> Option<u64>,
    skip_call_forward: &dyn Fn(ValueId) -> bool,
) -> Scan {
    let registers = argument_registers(convention);
    let var_of = |root: &str| {
        function.vars.iter().position(
            |var| matches!(&var.variable, Variable::Register { root: name } if name == root),
        )
    };
    // Bit of each variable that is an argument register.
    let mut bit_of: FastHashMap<usize, u32> = FastHashMap::default();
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
    let mut shown_forwarded: Vec<(u64, u32)> = Vec::new();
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
    // The argument a call or jump hands on in register `var`, including
    // values flowing through `Op::Phi` or preserved upper bits of `Op::Insert`.
    let mut reachable_overflow = false;
    let forwarded_bit = |var: usize, value: ValueId, overflowed: &mut bool| -> u32 {
        let bit = bit_of.get(&var).copied().unwrap_or(0);
        if bit == 0 {
            return 0;
        }
        let (src_bits, over) = reachable_entry_bits(function, value, &bit_of);
        if over {
            *overflowed = true;
        }
        src_bits & bit
    };
    let mut operands: Vec<ValueId> = Vec::new();
    // The stores of the body, `(address, value)`: their values are read or
    // not as decided below.
    let mut stored: Vec<(ValueId, ValueId)> = Vec::new();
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
                    let direct_target = match site.target {
                        Target::Direct { address } => Some(address),
                        Target::Indirect { value } => {
                            super::calls::loaded_slot(function, value).and_then(resolve_slot)
                        }
                    };
                    if !skip_call_forward(id)
                        && let (Some(address), Some(same)) = (direct_target, site.convention)
                        && same == convention
                    {
                        for arg in &site.args {
                            let ArgLoc::Register(var) = arg.loc;
                            let var = usize::from(var);
                            forward(
                                address,
                                forwarded_bit(var, arg.value, &mut reachable_overflow),
                                &mut forwarded,
                            );
                            let narrowed = narrowed_over_entry(function, var, arg.value);
                            forward(
                                address,
                                forwarded_bit(var, narrowed, &mut reachable_overflow),
                                &mut shown_forwarded,
                            );
                        }
                    }
                }
                // The old value of a partial write is read only when the
                // merged value is.
                Op::Insert { v, .. } => operands.push(*v),
                // A join is read only when something reads it.
                Op::Phi { .. } => {}
                // Under `CALLEE_ARITY`, a pure sub-register extract (such as
                // `ecx` extracted from `rcx` for `xor ecx, ecx`) is read only
                // when something reads the extracted value.
                Op::Extract { .. } if lazy_extract => {}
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
                    stored.push((*addr, *v));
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
            Terminator::IndirectJump {
                target,
                targets,
                values,
            } => {
                operands.push(*target);
                if targets.is_empty()
                    && let Some(destination) =
                        super::calls::loaded_slot(function, *target).and_then(resolve_slot)
                    && super::calls::in_tail_position(function, values, convention)
                {
                    if !super::calls::unnamed_may_change(function, index) {
                        forward(destination, unnamed, &mut forwarded);
                        forward(destination, unnamed, &mut shown_forwarded);
                    }
                    for &(loc, value) in values {
                        let bit =
                            forwarded_bit(usize::from(loc.var()), value, &mut reachable_overflow);
                        forward(destination, bit, &mut forwarded);
                        forward(destination, bit, &mut shown_forwarded);
                    }
                }
            }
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
                    forward(*destination, unnamed, &mut shown_forwarded);
                }
                for &(loc, value) in values {
                    let bit = forwarded_bit(usize::from(loc.var()), value, &mut reachable_overflow);
                    forward(*destination, bit, &mut forwarded);
                    forward(*destination, bit, &mut shown_forwarded);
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
    let drain_work = |used: &mut Vec<bool>, work: &mut Vec<ValueId>| {
        while let Some(id) = work.pop() {
            match &function.value(id).op {
                Op::Phi { inputs, .. } => {
                    for &(_, input) in inputs.iter() {
                        mark(input, used, work);
                    }
                }
                Op::Insert { into, .. } => mark(*into, used, work),
                Op::Extract { v, .. } if lazy_extract => mark(*v, used, work),
                _ => {}
            }
        }
    };
    if lazy_extract {
        // Propagate through `Extract` (e.g. `test al, al` in a variadic
        // prologue) before deciding whether `rax` was read at entry.
        drain_work(&mut used, &mut work);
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
    // The shown-arity layer reads the stores of a variadic register save
    // area as no read of the registers they save. They are marked last, so
    // the reads without them are known first; `used` ends as it always did.
    let sp_var = stack_pointer(convention).and_then(var_of);
    let save_area = if variadic {
        0
    } else {
        variadic_save_area(function, convention, &stored, sp_var)
    };
    let in_save_area = |value: ValueId| entry_bit(value) & save_area != 0;
    if !variadic {
        for &(_, value) in &stored {
            if !in_save_area(value) {
                mark(value, &mut used, &mut work);
            }
        }
    }
    drain_work(&mut used, &mut work);
    let read_mask = |used: &[bool]| {
        used.iter()
            .enumerate()
            .filter(|(_, used)| **used)
            .fold(0, |mask, (id, _)| mask | entry_bit(id as ValueId))
    };
    let shown_direct = read_mask(&used);
    if save_area != 0 {
        for &(_, value) in &stored {
            if in_save_area(value) {
                mark(value, &mut used, &mut work);
            }
        }
        drain_work(&mut used, &mut work);
    }
    result.direct = read_mask(&used);
    forwarded.sort_unstable();
    result.forwarded = forwarded;
    shown_forwarded.sort_unstable();
    Scan {
        reads: result,
        used,
        variadic,
        overflow: reachable_overflow,
        shown_direct,
        save_area,
        shown_forwarded,
    }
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

/// What the complete text `output` of the function at `entry` says of its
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
    let ir = lift_function_for_schema(&graph, profile.ir_schema);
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
    let ir = lift_function_for_schema(&graph, profile.ir_schema);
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

/// The argument reads and exactness of the function at `entry` of `image`,
/// under `convention`, without following what it forwards.
pub fn analyze_arity(image: &Image, entry: u64, convention: CallConvention) -> Option<BodyArity> {
    analyze_arity_with(image, entry, convention, &|_| None)
}

fn analyze_arity_with(
    image: &Image,
    entry: u64,
    convention: CallConvention,
    resolve_slot_proto: &dyn Fn(u64) -> Option<u32>,
) -> Option<BodyArity> {
    analyze_arity_with_callees(
        image,
        entry,
        convention,
        resolve_slot_proto,
        None,
        TailInputs::BranchWrites,
    )
}

fn analyze_arity_with_callees(
    image: &Image,
    entry: u64,
    convention: CallConvention,
    resolve_slot_proto: &dyn Fn(u64) -> Option<u32>,
    callees: Option<&dyn CalleeSource>,
    tails: TailInputs,
) -> Option<BodyArity> {
    let graph = crate::analysis::analyze_function_with_profile(
        image,
        entry,
        LIMITS,
        pinned_analysis_profile(image),
        None,
    )
    .ok()?;
    let graph_complete = graph.status == AnalysisStatus::Complete
        || (graph.status == AnalysisStatus::Partial
            && graph.warnings.iter().all(|warning| {
                warning.starts_with(crate::analysis::TAIL_JUMP_WARNING_PREFIX)
                    || warning.starts_with(crate::analysis::NORETURN_WARNING_PREFIX)
            }));
    let graph_complete_extended = graph_complete
        || (graph.status == AnalysisStatus::Partial
            && graph.warnings.iter().all(|warning| {
                warning.starts_with(crate::analysis::TAIL_JUMP_WARNING_PREFIX)
                    || warning.starts_with(crate::analysis::NORETURN_WARNING_PREFIX)
                    || warning.starts_with(crate::callee_effects::CALLEE_PRESERVES_WARNING_PREFIX)
                    || warning.starts_with(crate::callee_effects::CALLEE_WRITES_WARNING_PREFIX)
                    || warning.starts_with(
                        crate::callee_effects::CALLEE_OVERWRITES_PRESERVED_WARNING_PREFIX,
                    )
                    || warning.starts_with("interrupt or exception at ")
                    || warning.starts_with("unresolved indirect call at ")
                    || warning.starts_with("unresolved indirect branch at ")
            }));
    // Pin the analysis IR schema to X86_SIMD_PROFILE (schema <= 50) rather than
    // `current()` so future IR schema bumps cannot drift archived profiles.
    let pinned = super::profile::profile(super::profile::X86_SIMD_PROFILE)?;
    let ir_schema = super::profile::for_graph(pinned, &graph).ir_schema;
    let ir = lift_function_for_schema(&graph, ir_schema);
    let tail_jumps = super::pipeline::GraphSideInfo::from_graph(&graph).tail_jumps;
    drop(graph);
    let options = BuildOptions {
        work_budget: WORK_BUDGET,
        call_results: true,
        ..BuildOptions::default()
    };
    let build = ssa_build::build(&ir, &options).ok()?;
    let resolve_slot = |slot: u64| {
        image
            .local_plt_slot_target(slot)
            .or_else(|| image.elf_relro_code_slots().get(&slot).copied())
    };
    // Keep clobbers unknown here. Promoting possible results throughout
    // the body would change unrelated read and forwarding proofs.
    Some(body_arity_full(
        &build.function,
        convention,
        &tail_jumps,
        graph_complete,
        graph_complete_extended,
        tails,
        &resolve_slot,
        resolve_slot_proto,
        callees,
    ))
}

/// Entry argument register bits reachable from `value` through simple moves,
/// joins, partial writes (`Op::Insert` both `into` and `v`), and width
/// conversions (never through arithmetic or memory). Returns `(mask, overflowed)`
/// where `overflowed` is true when the bounded worklist could not finish.
fn reachable_entry_bits(
    function: &Function,
    value: ValueId,
    bit_of: &FastHashMap<usize, u32>,
) -> (u32, bool) {
    let mut mask = 0u32;
    let mut stack = [value; 32];
    let mut len = 1usize;
    let mut steps = 0usize;
    let mut overflowed = false;
    while len > 0 && steps < 64 {
        len -= 1;
        steps += 1;
        let id = stack[len];
        let Some(node) = function.values.get(id as usize) else {
            continue;
        };
        match &node.op {
            Op::LiveIn(var) => {
                mask |= bit_of.get(&usize::from(*var)).copied().unwrap_or(0);
            }
            Op::Phi { inputs, .. } => {
                for &(_, input) in inputs.iter() {
                    if len < stack.len() {
                        stack[len] = input;
                        len += 1;
                    } else {
                        overflowed = true;
                    }
                }
            }
            Op::Insert { into, v, .. } => {
                if len + 2 <= stack.len() {
                    stack[len] = *into;
                    stack[len + 1] = *v;
                    len += 2;
                } else {
                    overflowed = true;
                }
            }
            Op::Extract { v, .. } | Op::Ext { v, .. } => {
                if len < stack.len() {
                    stack[len] = *v;
                    len += 1;
                } else {
                    overflowed = true;
                }
            }
            _ => {}
        }
    }
    if len > 0 {
        overflowed = true;
    }
    (mask, overflowed)
}

/// Whether `name` is a floating-point or vector register root.
fn is_float_or_vector_register(root: &str) -> bool {
    root.starts_with("xmm")
        || root.starts_with("ymm")
        || root.starts_with("zmm")
        || root.starts_with("st")
        || matches!(
            root.as_bytes().first(),
            Some(b'v' | b'd' | b's' | b'q' | b'f')
        ) && root.len() >= 2
            && root.as_bytes()[1].is_ascii_digit()
}

/// Minimum positive byte offset from entry stack pointer that holds a caller
/// stack argument (above the return address and any mandatory home space).
fn caller_stack_arg_offset(convention: CallConvention) -> i64 {
    match convention {
        CallConvention::MicrosoftX64 => 0x28,
        CallConvention::SysvAmd64 => 8,
        _ => 0,
    }
}

/// Fold `id` into `entry_sp + offset` through constant add/sub chains.
fn entry_sp_offset(function: &Function, id: ValueId, sp_var: usize, depth: u8) -> Option<i64> {
    if depth > 12 {
        return None;
    }
    let value = function.values.get(id as usize)?;
    match &value.op {
        Op::LiveIn(var) if usize::from(*var) == sp_var => Some(0),
        Op::Bin(BinaryOp::Add, a, b) => {
            if let Op::Const(c) = function.values.get(*b as usize)?.op {
                entry_sp_offset(function, *a, sp_var, depth + 1)?.checked_add(c.get() as i64)
            } else if let Op::Const(c) = function.values.get(*a as usize)?.op {
                entry_sp_offset(function, *b, sp_var, depth + 1)?.checked_add(c.get() as i64)
            } else {
                None
            }
        }
        Op::Bin(BinaryOp::Subtract, a, b) => {
            if let Op::Const(c) = function.values.get(*b as usize)?.op {
                entry_sp_offset(function, *a, sp_var, depth + 1)?.checked_sub(c.get() as i64)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Extended arity analysis for `PassSet::CALLEE_ARITY`:
/// - Counts cross-register forwarding into a call or tail jump (e.g. moving
///   `rdi` into `rsi` before calling `strcmp`) as a direct read of `rdi`.
/// - Marks `exact = true` only when the complete, closed body proves no
///   other integer, floating-point, or caller-stack argument is read.
pub fn body_arity(
    function: &Function,
    convention: CallConvention,
    tail_jumps: &[u64],
    graph_complete: bool,
) -> BodyArity {
    body_arity_with(
        function,
        convention,
        tail_jumps,
        graph_complete,
        graph_complete,
        false,
        &|_| None,
    )
}

fn body_arity_with(
    function: &Function,
    convention: CallConvention,
    tail_jumps: &[u64],
    graph_complete: bool,
    graph_complete_extended: bool,
    graph_has_noreturn_or_trap: bool,
    resolve_slot: &dyn Fn(u64) -> Option<u64>,
) -> BodyArity {
    body_arity_with_slots(
        function,
        convention,
        tail_jumps,
        graph_complete,
        graph_complete_extended,
        graph_has_noreturn_or_trap,
        resolve_slot,
        &|_| None,
    )
}

/// Whether `var` is unconditionally zeroed via a 32-bit or 64-bit self-xor or
/// self-sub idiom (`xor edi, edi` / `sub rdi, rdi`) in the entry block before
/// any call or opaque effect on a 2-operand x86 architecture, and `LiveIn(var)`
/// does not survive as the live value of `var` at any call, terminator, or phi.
fn zeroed_in_entry(function: &Function, var: usize, convention: CallConvention) -> bool {
    if !matches!(
        convention,
        CallConvention::SysvAmd64
            | CallConvention::MicrosoftX64
            | CallConvention::GoInternalAmd64
            | CallConvention::I386(_)
    ) {
        return false;
    }
    let Some(entry) = function.blocks.first() else {
        return false;
    };
    let mut found_zeroing = false;
    for &id in &entry.body {
        let Some(value) = function.values.get(id as usize) else {
            continue;
        };
        match &value.op {
            Op::Call(_) | Op::OpaqueEffect { .. } => break,
            Op::Bin(BinaryOp::Xor | BinaryOp::Subtract, a, b)
                if value.bits >= 32 && same_bits(function, *a, *b) =>
            {
                let mut cur = *a;
                for _ in 0..4 {
                    match function.values.get(cur as usize).map(|v| &v.op) {
                        Some(Op::Extract { lo: 0, v }) => cur = *v,
                        Some(Op::LiveIn(live)) if usize::from(*live) == var => {
                            found_zeroing = true;
                            break;
                        }
                        _ => break,
                    }
                }
                if found_zeroing {
                    break;
                }
            }
            _ => {}
        }
    }
    if !found_zeroing {
        return false;
    }
    let is_live_in_var = |id: ValueId| {
        matches!(
            function.values.get(id as usize).map(|v| &v.op),
            Some(Op::LiveIn(live)) if usize::from(*live) == var
        )
    };
    for block in &function.blocks {
        for &id in &block.body {
            match function.values.get(id as usize).map(|v| &v.op) {
                Some(Op::Call(site)) => {
                    if site.args.iter().any(|arg| {
                        let ArgLoc::Register(arg_var) = arg.loc;
                        usize::from(arg_var) == var && is_live_in_var(arg.value)
                    }) {
                        return false;
                    }
                }
                Some(Op::Phi { inputs, .. }) => {
                    if inputs.iter().any(|&(_, input)| is_live_in_var(input)) {
                        return false;
                    }
                }
                _ => {}
            }
        }
        let term_values = match &block.term {
            Terminator::Return { values, .. }
            | Terminator::IndirectJump { values, .. }
            | Terminator::Unrecovered { values, .. }
            | Terminator::TailCall { values, .. } => Some(values.as_slice()),
            _ => None,
        };
        if let Some(values) = term_values
            && values
                .iter()
                .any(|&(loc, val)| usize::from(loc.var()) == var && is_live_in_var(val))
        {
            return false;
        }
    }
    true
}

/// Parse a narrow C `printf`-family format string and return the exact number
/// of integer/pointer variadic arguments it consumes, or `None` if it uses any
/// floating-point specifier, dynamic `*` width/precision, positional `n$`, `L`
/// length modifier, or unrecognized conversion.
fn printf_integer_vararg_count(fmt: &str) -> Option<usize> {
    let bytes = fmt.as_bytes();
    if bytes.len() > 4096 {
        return None;
    }
    let mut i = 0usize;
    let mut count = 0usize;
    while i < bytes.len() {
        if bytes[i] != b'%' {
            i += 1;
            continue;
        }
        i += 1;
        if i >= bytes.len() {
            return None;
        }
        if bytes[i] == b'%' {
            i += 1;
            continue;
        }
        while i < bytes.len() && matches!(bytes[i], b'-' | b'+' | b' ' | b'#' | b'0') {
            i += 1;
        }
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i < bytes.len() && matches!(bytes[i], b'$' | b'*') {
            return None;
        }
        if i < bytes.len() && bytes[i] == b'.' {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i < bytes.len() && matches!(bytes[i], b'$' | b'*') {
                return None;
            }
        }
        if i < bytes.len() {
            match bytes[i] {
                b'h' => {
                    i += 1;
                    if i < bytes.len() && bytes[i] == b'h' {
                        i += 1;
                    }
                }
                b'l' => {
                    i += 1;
                    if i < bytes.len() && bytes[i] == b'l' {
                        i += 1;
                    }
                }
                b'j' | b'z' | b't' => {
                    i += 1;
                }
                _ => {}
            }
        }
        if i >= bytes.len() {
            return None;
        }
        match bytes[i] {
            b'd' | b'i' | b'u' | b'o' | b'x' | b'X' | b'c' | b's' | b'p' | b'n' => {
                count += 1;
                i += 1;
            }
            _ => return None,
        }
    }
    Some(count)
}

/// If `site` calls a known variadic `printf`-family prototype with a constant
/// narrow format string whose conversions are strictly integer/pointer (0
/// floats, 0 stack args), return its exact integer argument register mask.
fn variadic_printf_integer_mask(
    function: &Function,
    site: &CallSite,
    callees: &dyn CalleeSource,
    callee: &Callee<'_>,
    convention: CallConvention,
) -> Option<u32> {
    if !is_positional_c_abi(convention) {
        return None;
    }
    let prototype = callees.prototype(callee)?;
    if !prototype.variadic {
        return None;
    }
    let row = super::protos::by_row_id(super::protos::RowId(prototype.row))?;
    if !row.is_variadic() {
        return None;
    }
    let (fmt_index, fixed_params) = match row.symbol() {
        "printf" => (0usize, 1usize),
        "__printf_chk" => (1usize, 2usize),
        "fprintf" | "sprintf" | "dprintf" => (1usize, 2usize),
        "__fprintf_chk" | "snprintf" => (2usize, 3usize),
        "__sprintf_chk" => (3usize, 4usize),
        "__snprintf_chk" => (4usize, 5usize),
        _ => return None,
    };
    if row.params().len() != fixed_params {
        return None;
    }
    let registers = argument_registers(convention);
    let max_regs = registers.len().min(32);
    let fmt_root = *registers.get(fmt_index)?;
    let fmt_var = function
        .vars
        .iter()
        .position(|var| matches!(&var.variable, Variable::Register { root } if root == fmt_root))?;
    let fmt_var = u16::try_from(fmt_var).ok()?;
    let fmt_arg = site
        .args
        .iter()
        .find(|arg| arg.loc == ArgLoc::Register(fmt_var))?;
    let Op::Const(addr) = function.values.get(fmt_arg.value as usize)?.op else {
        return None;
    };
    let (fmt, wide) = callees.string_at(u64::try_from(addr.get()).ok()?)?;
    if wide {
        return None;
    }
    let varargs = printf_integer_vararg_count(&fmt)?;
    let total = fixed_params.checked_add(varargs)?;
    if total > max_regs {
        return None;
    }
    Some(if total == 0 {
        0
    } else if total == 32 {
        u32::MAX
    } else {
        (1u32 << total) - 1
    })
}

#[allow(clippy::too_many_arguments)]
fn body_arity_with_slots(
    function: &Function,
    convention: CallConvention,
    tail_jumps: &[u64],
    graph_complete: bool,
    graph_complete_extended: bool,
    _graph_has_noreturn_or_trap: bool,
    resolve_slot: &dyn Fn(u64) -> Option<u64>,
    resolve_slot_proto: &dyn Fn(u64) -> Option<u32>,
) -> BodyArity {
    body_arity_full(
        function,
        convention,
        tail_jumps,
        graph_complete,
        graph_complete_extended,
        TailInputs::BranchWrites,
        resolve_slot,
        resolve_slot_proto,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn body_arity_full(
    function: &Function,
    convention: CallConvention,
    tail_jumps: &[u64],
    graph_complete: bool,
    graph_complete_extended: bool,
    tails: TailInputs,
    resolve_slot: &dyn Fn(u64) -> Option<u64>,
    resolve_slot_proto: &dyn Fn(u64) -> Option<u32>,
    callees: Option<&dyn CalleeSource>,
) -> BodyArity {
    // Pre-resolve direct/slot call sites whose exact integer mask is proved by
    // a non-variadic prototype or a variadic `printf`-family literal format so
    // `scan_reads` does not forward them to external/variadic symbols.
    let mut resolved_call_protos: FastHashMap<ValueId, (u32, bool)> = FastHashMap::default();
    if let Some(cs) = callees {
        for block in &function.blocks {
            for &id in &block.body {
                let Some(Op::Call(site)) = function.values.get(id as usize).map(|v| &v.op) else {
                    continue;
                };
                if site.convention != Some(convention) {
                    continue;
                }
                let (callee, is_resolved_local) = match site.target {
                    Target::Direct { address } => (Callee::Address(address), false),
                    Target::Indirect { value } => {
                        let Some(slot) = super::calls::loaded_slot(function, value) else {
                            continue;
                        };
                        if let Some(local) = resolve_slot(slot) {
                            (Callee::Address(local), true)
                        } else {
                            (Callee::Slot(slot), false)
                        }
                    }
                };
                if !is_resolved_local
                    && let Some(mask) = prototype_integer_mask(cs, &callee, convention)
                {
                    resolved_call_protos.insert(id, (mask, true));
                } else if !is_resolved_local
                    && let Some(mask) =
                        variadic_printf_integer_mask(function, site, cs, &callee, convention)
                {
                    resolved_call_protos.insert(id, (mask, true));
                }
            }
        }
    }
    let Scan {
        mut reads,
        used,
        variadic,
        overflow: reachable_overflow,
        shown_direct: scan_shown_direct,
        save_area,
        shown_forwarded,
    } = scan_reads(
        function,
        convention,
        tail_jumps,
        true,
        resolve_slot,
        &|id| resolved_call_protos.contains_key(&id),
    );
    // Reads found after the scan, which the shown-arity layer keeps too,
    // and those it alone finds (what an unresolved indirect call is shown
    // to take).
    let mut later_reads = 0u32;
    let mut shown_reads = 0u32;
    let mut has_unshown_first_wave_indirect = false;
    // An unresolved indirect call or tail jump leaves an argument register
    // past what it shows holding its entry value (strict rules only).
    let mut shown_entry_open = false;
    let mut shown_prototyped_tails: Vec<u64> = Vec::new();
    // Entry values an unresolved indirect call is shown to take unchanged
    // in their own register: the body is closed only if it reads each of
    // them itself.
    let mut forwarded_unknown = 0u32;
    // An unresolved indirect tail jump was seen: the archived answers read
    // it as no proof (`exact_extended` cleared after the walk).
    let mut unresolved_tail_jump = false;
    // The instructions of the body's calls, for the arguments an indirect
    // call shows (`calls::shown_arguments`), built on first use.
    let mut calls_at: Option<std::collections::BTreeSet<super::origin::InsnIx>> = None;
    let registers = argument_registers(convention);
    let var_of = |root: &str| {
        function.vars.iter().position(
            |var| matches!(&var.variable, Variable::Register { root: name } if name == root),
        )
    };
    let mut bit_of: FastHashMap<usize, u32> = FastHashMap::default();
    let mut unnamed = 0u32;
    for (index, root) in registers.iter().enumerate().take(32) {
        match var_of(root) {
            Some(var) => {
                bit_of.insert(var, 1 << index);
            }
            None => unnamed |= 1 << index,
        }
    }
    let sp_var = stack_pointer(convention).and_then(&var_of);
    let min_stack_arg = caller_stack_arg_offset(convention);
    let issues_clean = !variadic
        && !function.blocks.is_empty()
        && function.issues.iter().all(|issue| {
            matches!(
                issue.kind,
                IssueKind::SourcePartial
                    | IssueKind::InferredCallAbi
                    | IssueKind::UnresolvedContinuation
                    | IssueKind::MissingSuccessor
            )
        });
    let mut exact = graph_complete
        && !variadic
        && !function.blocks.is_empty()
        && function.issues.iter().all(|issue| {
            matches!(
                issue.kind,
                IssueKind::SourcePartial | IssueKind::InferredCallAbi
            )
        });
    let mut exact_extended = graph_complete_extended && issues_clean;
    let is_float_var = |var: usize| -> bool {
        function.vars.get(var).is_some_and(|info| {
            matches!(&info.variable, Variable::Register { root } if is_float_or_vector_register(root))
        })
    };
    let mut used_float_live_in = function.values.iter().enumerate().any(|(id, value)| {
        used[id] && matches!(value.op, Op::LiveIn(var) if is_float_var(usize::from(var)))
    });
    let mut stack_arg_load = false;
    let mut has_unforwarded_tail_jump = false;
    let mut has_unforwarded_float_risk_call = false;
    let mut has_non_call_inexact = reachable_overflow;
    if reachable_overflow {
        exact = false;
        exact_extended = false;
    }
    let mut has_unresolved_first_wave_indirect = false;
    let mut checked_callees: Vec<u64> = Vec::new();
    let positional_c = is_positional_c_abi(convention);
    let separate_float_bank = matches!(
        convention,
        CallConvention::SysvAmd64
            | CallConvention::MicrosoftX64
            | CallConvention::Aapcs64
            | CallConvention::RiscvLp64
    );
    let mut reachable_without_call: Option<Vec<bool>> = None;
    for (block_idx, block) in function.blocks.iter().enumerate() {
        let mut seen_clobbering_call = false;
        for &id in &block.body {
            let Some(value) = function.values.get(id as usize) else {
                continue;
            };
            match &value.op {
                Op::OpaqueEffect { .. } => {
                    exact = false;
                    exact_extended = false;
                    has_non_call_inexact = true;
                }
                Op::Call(site) => {
                    let is_direct = matches!(site.target, Target::Direct { .. });
                    let slot_addr = match site.target {
                        Target::Indirect { value } => super::calls::loaded_slot(function, value),
                        Target::Direct { .. } => None,
                    };
                    let resolved_slot = match site.target {
                        Target::Direct { address } => Some(address),
                        Target::Indirect { .. } => slot_addr.and_then(resolve_slot),
                    };
                    let pre_proto = resolved_call_protos.get(&id).copied();
                    let resolved_import_mask = if let Some((mask, _)) = pre_proto {
                        Some(mask)
                    } else if resolved_slot.is_none() {
                        slot_addr.and_then(resolve_slot_proto)
                    } else {
                        None
                    };
                    if matches!(pre_proto, Some((_, true))) {
                        // Keep archived `CALLEE_ARITY` (`exact = false`) on
                        // variadic format-string proofs while enabling
                        // `EXTENDED_ABI_ARITY`.
                        exact = false;
                    }
                    let mut indirect_unread_entry_bits = 0u32;
                    let mut call_forwarded_bits = 0u32;
                    for arg in &site.args {
                        let ArgLoc::Register(var) = arg.loc;
                        if let Some(arg_val) = function.values.get(arg.value as usize)
                            && matches!(arg_val.op, Op::LiveIn(v) if is_float_var(usize::from(v)))
                        {
                            used_float_live_in = true;
                        }
                        let target_bit = bit_of.get(&usize::from(var)).copied().unwrap_or(0);
                        let (src_bits, over) = reachable_entry_bits(function, arg.value, &bit_of);
                        if over {
                            exact = false;
                            exact_extended = false;
                            has_non_call_inexact = true;
                        }
                        call_forwarded_bits |= src_bits & target_bit;
                        // Moving an entry argument into a different argument
                        // register for a call proves the source argument is read.
                        reads.direct |= src_bits & !target_bit;
                        later_reads |= src_bits & !target_bit;
                        if let Some(import_mask) = resolved_import_mask {
                            if (target_bit & import_mask) != 0 {
                                reads.direct |= src_bits;
                                later_reads |= src_bits;
                            }
                        } else if resolved_slot.is_none() {
                            indirect_unread_entry_bits |= src_bits;
                        }
                    }
                    if site.convention != Some(convention) {
                        exact = false;
                        exact_extended = false;
                        has_non_call_inexact = true;
                    } else {
                        if separate_float_bank
                            && let Some(dest) = resolved_slot
                            && resolved_import_mask.is_none()
                        {
                            let reach = reachable_without_call.get_or_insert_with(|| {
                                blocks_reachable_without_call(function, convention)
                            });
                            if !seen_clobbering_call && reach[block_idx] {
                                checked_callees.push(dest);
                                if call_forwarded_bits == 0 {
                                    has_unforwarded_float_risk_call = true;
                                }
                            }
                        }
                        if !is_direct {
                            // Preserve archived `CALLEE_ARITY` (`exact = false`)
                            // on any indirect call while letting `EXTENDED_ABI_ARITY`
                            // resolve verified local GOT/RELRO slots, known import
                            // prototypes, and post-call indirect calls whose
                            // caller-saved entry registers were already clobbered.
                            exact = false;
                            if resolved_slot.is_none() && resolved_import_mask.is_none() {
                                if positional_c {
                                    let reach = reachable_without_call.get_or_insert_with(|| {
                                        blocks_reachable_without_call(function, convention)
                                    });
                                    let post_call = seen_clobbering_call || !reach[block_idx];
                                    let unresolved = !post_call
                                        || (indirect_unread_entry_bits & !reads.direct) != 0;
                                    if unresolved {
                                        has_unresolved_first_wave_indirect = true;
                                        // The shown-arity layer: the call reads
                                        // the arguments its own text shows, as
                                        // the body's signature does; one shown
                                        // as `(?)` leaves the body open.
                                        let calls_at = calls_at.get_or_insert_with(|| {
                                            super::calls::call_instructions(function)
                                        });
                                        match super::calls::shown_arguments(
                                            function,
                                            site,
                                            calls_at,
                                            TailInputs::Legacy,
                                        ) {
                                            Some(shown) => {
                                                let super::calls::EntryBeyond {
                                                    first_unshown,
                                                    held: held_beyond,
                                                } = super::calls::entry_held_beyond(
                                                    function,
                                                    site,
                                                    &shown,
                                                    TailInputs::Legacy,
                                                );
                                                shown_entry_open |= held_beyond
                                                    || unnamed
                                                        .checked_shr(first_unshown as u32)
                                                        .is_some_and(|bits| bits != 0);
                                                for (var, value) in shown {
                                                    let (bits, over) = reachable_entry_bits(
                                                        function, value, &bit_of,
                                                    );
                                                    if over {
                                                        has_unshown_first_wave_indirect = true;
                                                    }
                                                    // A register's own entry value
                                                    // handed on unchanged is read
                                                    // only if the body reads it
                                                    // itself; any other entry
                                                    // value it holds is read.
                                                    let own = bit_of
                                                        .get(&usize::from(var))
                                                        .copied()
                                                        .unwrap_or(0);
                                                    shown_reads |= bits & !own;
                                                    forwarded_unknown |= bits & own;
                                                }
                                            }
                                            None => has_unshown_first_wave_indirect = true,
                                        }
                                    }
                                } else {
                                    exact_extended = false;
                                }
                            }
                        }
                    }
                    if site.convention == Some(convention) {
                        seen_clobbering_call = true;
                    }
                }
                Op::Load { addr, .. } => {
                    if let Some(sp) = sp_var
                        && let Some(offset) = entry_sp_offset(function, *addr, sp, 0)
                        && offset >= min_stack_arg
                    {
                        exact = false;
                        exact_extended = false;
                        stack_arg_load = true;
                        has_non_call_inexact = true;
                    }
                }
                _ => {}
            }
        }
        match &block.term {
            Terminator::Jump(_) | Terminator::Branch { .. } | Terminator::Switch { .. } => {}
            Terminator::Return { .. } => {}
            Terminator::NoReturn => {
                exact = false;
            }
            Terminator::IndirectJump {
                target,
                targets,
                values,
            } if targets.is_empty()
                && super::calls::in_tail_position(function, values, convention) =>
            {
                exact = false;
                let slot_addr = super::calls::loaded_slot(function, *target);
                if let Some(destination) = slot_addr.and_then(resolve_slot) {
                    checked_callees.push(destination);
                    if !reads.forwarded.iter().any(|&(addr, _)| addr == destination) {
                        has_unforwarded_tail_jump = true;
                    }
                    for &(loc, value) in values {
                        let target_bit = bit_of.get(&usize::from(loc.var())).copied().unwrap_or(0);
                        let (src_bits, over) = reachable_entry_bits(function, value, &bit_of);
                        if over {
                            exact = false;
                            exact_extended = false;
                            has_non_call_inexact = true;
                        }
                        reads.direct |= src_bits & !target_bit;
                        later_reads |= src_bits & !target_bit;
                    }
                } else if let Some(import_mask) = slot_addr.and_then(resolve_slot_proto) {
                    if !super::calls::unnamed_may_change(function, block_idx) {
                        reads.direct |= unnamed & import_mask;
                        later_reads |= unnamed & import_mask;
                    }
                    for &(loc, value) in values {
                        let target_bit = bit_of.get(&usize::from(loc.var())).copied().unwrap_or(0);
                        if (target_bit & import_mask) != 0 {
                            let (src_bits, over) = reachable_entry_bits(function, value, &bit_of);
                            if over {
                                exact = false;
                                exact_extended = false;
                                has_non_call_inexact = true;
                            }
                            reads.direct |= src_bits;
                            later_reads |= src_bits;
                        }
                    }
                } else {
                    // An unresolved tail jump: `exact_extended` is cleared
                    // after the walk. The shown-arity layer reads it as the
                    // tail call its text shows, as for an unresolved call.
                    unresolved_tail_jump = true;
                    has_non_call_inexact = true;
                    let calls_at =
                        calls_at.get_or_insert_with(|| super::calls::call_instructions(function));
                    match super::calls::shown_tail_arguments(
                        function, *target, values, convention, calls_at, tails,
                    ) {
                        Some((
                            shown,
                            super::calls::EntryBeyond {
                                first_unshown,
                                held: held_beyond,
                            },
                        )) => {
                            shown_entry_open |= held_beyond
                                || unnamed
                                    .checked_shr(first_unshown as u32)
                                    .is_some_and(|bits| bits != 0);
                            for (var, value) in shown {
                                let (bits, over) = reachable_entry_bits(function, value, &bit_of);
                                if over {
                                    has_unshown_first_wave_indirect = true;
                                }
                                let own = bit_of.get(&usize::from(var)).copied().unwrap_or(0);
                                shown_reads |= bits & !own;
                                forwarded_unknown |= bits & own;
                            }
                        }
                        None => has_unshown_first_wave_indirect = true,
                    }
                }
            }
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
                if let Some(import_mask) = callees.and_then(|cs| {
                    prototype_integer_mask(cs, &Callee::Address(*destination), convention)
                }) {
                    // Keep archived `CALLEE_ARITY` (`exact = false`) bit-identical
                    // while letting `EXTENDED_ABI_ARITY` prove direct prototype
                    // tail jumps.
                    exact = false;
                    reads.forwarded.retain(|&(addr, _)| addr != *destination);
                    shown_prototyped_tails.push(*destination);
                    if !super::calls::unnamed_may_change(function, block_idx) {
                        reads.direct |= unnamed & import_mask;
                        later_reads |= unnamed & import_mask;
                    }
                    for &(loc, value) in values {
                        let target_bit = bit_of.get(&usize::from(loc.var())).copied().unwrap_or(0);
                        if (target_bit & import_mask) != 0 {
                            let (src_bits, over) = reachable_entry_bits(function, value, &bit_of);
                            if over {
                                exact = false;
                                exact_extended = false;
                                has_non_call_inexact = true;
                            }
                            reads.direct |= src_bits;
                            later_reads |= src_bits;
                        }
                    }
                } else {
                    checked_callees.push(*destination);
                    if !reads
                        .forwarded
                        .iter()
                        .any(|&(addr, _)| addr == *destination)
                    {
                        has_unforwarded_tail_jump = true;
                    }
                    for &(loc, value) in values {
                        let target_bit = bit_of.get(&usize::from(loc.var())).copied().unwrap_or(0);
                        let (src_bits, over) = reachable_entry_bits(function, value, &bit_of);
                        if over {
                            exact = false;
                            exact_extended = false;
                            has_non_call_inexact = true;
                        }
                        reads.direct |= src_bits & !target_bit;
                        later_reads |= src_bits & !target_bit;
                    }
                }
            }
            _ => {
                exact = false;
                exact_extended = false;
                has_non_call_inexact = true;
            }
        }
    }
    // The shown-arity layer's `exact_extended`, which an unresolved tail
    // jump does not clear by itself.
    let shown_extended = exact_extended && !used_float_live_in;
    if unresolved_tail_jump {
        exact_extended = false;
    }
    if used_float_live_in {
        exact = false;
        exact_extended = false;
        has_non_call_inexact = true;
    }
    let entry_has_opaque = function.blocks.first().is_some_and(|entry| {
        entry.body.iter().any(|&id| {
            matches!(
                function.values.get(id as usize).map(|value| &value.op),
                Some(Op::OpaqueEffect { .. })
            )
        })
    });
    let body_closed = graph_complete_extended && issues_clean && !has_non_call_inexact;
    let mut killed_args = 0u32;
    if !function.blocks.is_empty()
        && !variadic
        && !used_float_live_in
        && !stack_arg_load
        && !entry_has_opaque
    {
        for (index, root) in registers.iter().enumerate().take(32) {
            let bit = 1u32 << index;
            if let Some(var) = var_of(root) {
                let no_live_in = body_closed
                    && !function
                        .values
                        .iter()
                        .any(|value| matches!(value.op, Op::LiveIn(v) if usize::from(v) == var));
                let zeroed = !no_live_in
                    && (reads.direct & bit) == 0
                    && !reads
                        .forwarded
                        .iter()
                        .any(|&(_, handed)| (handed & bit) != 0)
                    && zeroed_in_entry(function, var, convention);
                if no_live_in || zeroed {
                    killed_args |= bit;
                }
            }
        }
    }
    let arg0_killed = (killed_args & 1) != 0 && (reads.direct & 1) == 0;
    checked_callees.sort_unstable();
    checked_callees.dedup();
    let closed_if_callees_exact = exact_extended
        && !has_unresolved_first_wave_indirect
        && (has_unforwarded_tail_jump || has_unforwarded_float_risk_call)
        && !checked_callees.is_empty();
    // The shown-arity layer: what an unresolved indirect call shows stands
    // for what it reads, and a variadic register save area keeps the body
    // open, since its callers pass what they set.
    let shown_direct = scan_shown_direct | later_reads | shown_reads;
    let shown_open =
        has_unshown_first_wave_indirect || forwarded_unknown & !shown_direct != 0 || save_area != 0;
    let shown_closed_if_callees_exact = shown_extended
        && !shown_open
        && (has_unforwarded_tail_jump || has_unforwarded_float_risk_call)
        && !checked_callees.is_empty();
    let shown_closed = shown_extended
        && !shown_open
        && !has_unforwarded_tail_jump
        && !has_unforwarded_float_risk_call;
    if has_unresolved_first_wave_indirect
        || has_unforwarded_tail_jump
        || has_unforwarded_float_risk_call
    {
        exact_extended = false;
    }
    if has_unforwarded_tail_jump || has_unforwarded_float_risk_call {
        exact = false;
    }
    BodyArity {
        reads,
        exact,
        exact_extended,
        arg0_killed,
        killed_args,
        checked_callees,
        closed_if_callees_exact,
        shown_direct,
        shown_forwarded,
        shown_closed,
        shown_closed_if_callees_exact,
        shown_entry_open,
        shown_prototyped_tails,
    }
}

/// If `callee` has a known non-variadic prototype whose every parameter passes
/// in an integer argument register of `convention`, return its integer read mask.
fn prototype_integer_mask(
    callees: &dyn CalleeSource,
    callee: &Callee<'_>,
    convention: CallConvention,
) -> Option<u32> {
    let prototype = callees.prototype(callee)?;
    let max_regs = argument_registers(convention).len().min(32);
    let (int_count, float_count) = super::calls::prototype_param_banks(prototype, convention)?;
    if float_count != 0 || int_count > max_regs {
        return None;
    }
    Some(if int_count == 0 {
        0
    } else if int_count == 32 {
        u32::MAX
    } else {
        (1u32 << int_count) - 1
    })
}

/// If `address` has a known non-variadic prototype whose every parameter passes
/// in an integer argument register of `convention`, return its exact arity.
fn prototype_integer_arity(
    callees: &dyn CalleeSource,
    address: u64,
    convention: CallConvention,
) -> Option<BodyArity> {
    let direct = prototype_integer_mask(callees, &Callee::Address(address), convention)?;
    Some(BodyArity {
        reads: BodyReads {
            exact: true,
            direct,
            forwarded: Vec::new(),
        },
        exact: true,
        exact_extended: true,
        arg0_killed: direct == 0,
        killed_args: u32::from(direct == 0),
        checked_callees: Vec::new(),
        closed_if_callees_exact: false,
        shown_direct: direct,
        shown_forwarded: Vec::new(),
        shown_closed: true,
        shown_closed_if_callees_exact: false,
        shown_entry_open: false,
        shown_prototyped_tails: Vec::new(),
    })
}

/// Resolve [`BodyArity`] across forwarded calls up to [`MAX_DEPTH`] (for
/// archived `exact`) / [`MAX_ARITY_DEPTH`] (for `exact_extended`) and
/// [`MAX_BODIES`]. `exact` stays true only when every forwarded call that
/// could still add an unread register also resolves to an exact body.
pub fn resolve_arity(
    entry: u64,
    mut body: impl FnMut(u64) -> Option<BodyArity>,
) -> Option<CalleeArity> {
    resolve_arity_arc(entry, |address| body(address).map(Arc::new))
}

fn resolve_arity_arc(
    entry: u64,
    mut body: impl FnMut(u64) -> Option<Arc<BodyArity>>,
) -> Option<CalleeArity> {
    let mut budget = MAX_BODIES;
    let mut limited = |address: u64| {
        budget = budget.checked_sub(1)?;
        body(address)
    };
    type Memo = FastHashMap<(u64, usize), Option<(CalleeArity, u32)>>;
    fn visit(
        entry: u64,
        chain: &mut Vec<u64>,
        body: &mut dyn FnMut(u64) -> Option<Arc<BodyArity>>,
        memo: &mut Memo,
    ) -> (Option<(CalleeArity, u32)>, bool) {
        let depth = chain.len();
        if let Some(cached) = memo.get(&(entry, depth)) {
            return (*cached, false);
        }
        let Some(info) = body(entry) else {
            memo.insert((entry, depth), None);
            return (None, false);
        };
        let mut mask = info.reads.direct;
        let mut exact = info.exact;
        let killed = info.killed_args | u32::from(info.arg0_killed);
        let body_closed = info.exact_extended || info.closed_if_callees_exact;
        let mut uncertain = if body_closed { 0 } else { !mask & !killed };
        let has_unresolved_forward = info
            .reads
            .forwarded
            .iter()
            .any(|&(_, handed)| handed & !mask != 0);
        // Preserve archived `CALLEE_ARITY` (`MAX_DEPTH = 3`) bit-identically:
        // past `MAX_DEPTH`, `exact` cannot stay true, and we only recurse
        // further (up to `MAX_ARITY_DEPTH`) when `body_closed` can prove
        // `exact_extended`.
        if depth >= MAX_DEPTH {
            if has_unresolved_forward || !info.checked_callees.is_empty() {
                exact = false;
            }
            if !body_closed {
                let result = Some((
                    CalleeArity {
                        reads: mask,
                        exact,
                        exact_extended: false,
                    },
                    !mask & !killed,
                ));
                memo.insert((entry, depth), result);
                return (result, false);
            }
        }
        if depth >= MAX_ARITY_DEPTH {
            if body_closed {
                for &(_, handed) in &info.reads.forwarded {
                    uncertain |= handed & !mask;
                }
            }
            let callees_exact = info.checked_callees.is_empty();
            let exact_extended = body_closed && callees_exact && uncertain == 0;
            if !exact_extended {
                uncertain |= !mask & !killed;
            }
            let result = Some((
                CalleeArity {
                    reads: mask,
                    exact: exact && !has_unresolved_forward && info.checked_callees.is_empty(),
                    exact_extended,
                },
                uncertain,
            ));
            memo.insert((entry, depth), result);
            return (result, false);
        }
        let shallow_mask = mask;
        let mut callees_exact = true;
        let mut saw_cycle = false;
        let mut checked_visited: Vec<u64> = Vec::new();
        chain.push(entry);
        for &(destination, handed) in &info.reads.forwarded {
            let needed = handed & !mask;
            let is_checked = info.checked_callees.binary_search(&destination).is_ok();
            let must_verify_callee = (body_closed || exact) && is_checked;
            if needed == 0 && !must_verify_callee {
                continue;
            }
            if chain.contains(&destination) {
                saw_cycle = true;
                if needed != 0 {
                    exact = false;
                    uncertain |= needed;
                }
                if must_verify_callee {
                    exact = false;
                    callees_exact = false;
                }
                continue;
            }
            let (child_res, child_cycle) = visit(destination, chain, body, memo);
            saw_cycle |= child_cycle;
            match child_res {
                Some((child, child_uncertain)) => {
                    mask |= handed & child.reads;
                    if !child.exact && ((handed & !mask) != 0 || must_verify_callee) {
                        exact = false;
                    }
                    uncertain |= handed & child_uncertain & !mask;
                    if must_verify_callee {
                        checked_visited.push(destination);
                        if !child.exact_extended {
                            callees_exact = false;
                        }
                    }
                }
                None => {
                    if needed != 0 {
                        exact = false;
                        uncertain |= needed;
                    }
                    if must_verify_callee {
                        exact = false;
                        callees_exact = false;
                    }
                }
            }
        }
        if (body_closed && callees_exact) || exact {
            for &destination in &info.checked_callees {
                if checked_visited.contains(&destination) {
                    continue;
                }
                if chain.contains(&destination) {
                    saw_cycle = true;
                    exact = false;
                    callees_exact = false;
                    break;
                }
                let (child_res, child_cycle) = visit(destination, chain, body, memo);
                saw_cycle |= child_cycle;
                match child_res {
                    Some((child, _)) => {
                        if !child.exact {
                            exact = false;
                        }
                        if !child.exact_extended {
                            callees_exact = false;
                        }
                    }
                    None => {
                        exact = false;
                        callees_exact = false;
                    }
                }
                if !exact && !callees_exact {
                    break;
                }
            }
        }
        chain.pop();
        uncertain &= !mask;
        let exact_extended = body_closed && callees_exact && uncertain == 0;
        if !exact_extended {
            uncertain |= !mask & !killed;
        }
        // Keep archived `MAX_DEPTH` reads unchanged when deep recursion did not
        // prove `exact_extended`.
        let final_reads = if depth >= MAX_DEPTH && !exact_extended {
            shallow_mask
        } else {
            mask
        };
        let result = Some((
            CalleeArity {
                reads: final_reads,
                exact,
                exact_extended,
            },
            uncertain,
        ));
        if !saw_cycle {
            memo.insert((entry, depth), result);
        }
        (result, saw_cycle)
    }
    let mut memo = FastHashMap::default();
    visit(entry, &mut Vec::new(), &mut limited, &mut memo)
        .0
        .map(|(arity, _)| arity)
}

/// Whether the shown-arity layer has its own answer under `convention`:
/// the positional C conventions its rules are written for. Another
/// convention's callers read `callee_arity`.
pub fn has_shown_arity(convention: CallConvention) -> bool {
    is_positional_c_abi(convention)
}

/// One body's resolved answer in [`resolve_shown_arity`]: the registers
/// read, whether no other argument is, and the registers that may still be.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Shown {
    reads: u32,
    exact: bool,
    uncertain: u32,
}

/// The shown-arity layer's answer (`PassSet::SHOWN_ARITY`): [`BodyArity`]'s
/// shown facts resolved across forwarded calls and checked callees, up to
/// [`MAX_ARITY_DEPTH`] functions and [`MAX_BODIES`] bodies. A call back into
/// the chain (recursion, a cycle of wrappers) adds nothing the chain does
/// not read itself: what a cycle reads is the least fixpoint of what its
/// members read and hand on, so such a call leaves the answer exact. Both
/// `exact` and `exact_extended` of the result carry that exactness.
///
/// Under the strict rules (`strict`, `PassSet::STRICT_SHOWN_ARITY`) a body
/// whose unresolved call or tail jump leaves an argument register past what
/// it shows holding its entry value (`BodyArity::shown_entry_open`) is
/// open, and a direct tail jump to a callee with a prototype is no forward.
pub fn resolve_shown_arity(
    entry: u64,
    strict: bool,
    mut body: impl FnMut(u64) -> Option<BodyArity>,
) -> Option<CalleeArity> {
    resolve_shown_arity_arc(entry, strict, |address| body(address).map(Arc::new))
}

fn resolve_shown_arity_arc(
    entry: u64,
    strict: bool,
    mut body: impl FnMut(u64) -> Option<Arc<BodyArity>>,
) -> Option<CalleeArity> {
    let mut budget = MAX_BODIES;
    let mut limited = |address: u64| {
        budget = budget.checked_sub(1)?;
        body(address)
    };
    type Memo = FastHashMap<(u64, usize), Option<Shown>>;
    fn visit(
        entry: u64,
        strict: bool,
        chain: &mut Vec<u64>,
        body: &mut dyn FnMut(u64) -> Option<Arc<BodyArity>>,
        memo: &mut Memo,
    ) -> (Option<Shown>, bool) {
        let depth = chain.len();
        if let Some(known) = memo.get(&(entry, depth)) {
            return (*known, false);
        }
        let Some(info) = body(entry) else {
            memo.insert((entry, depth), None);
            return (None, false);
        };
        let killed = info.killed_args | u32::from(info.arg0_killed);
        let closed = (info.shown_closed || info.shown_closed_if_callees_exact)
            && !(strict && info.shown_entry_open);
        // The forwards the rules follow: under the strict rules, none to a
        // direct tail jump's prototyped callee, whose reads are in
        // `shown_direct` already.
        let followed = |&&(destination, _): &&(u64, u32)| {
            !(strict && info.shown_prototyped_tails.contains(&destination))
        };
        let mut reads = info.shown_direct;
        if depth >= MAX_ARITY_DEPTH {
            // Past the depth nothing is followed: the body stands alone.
            let exact = closed
                && info.checked_callees.is_empty()
                && info
                    .shown_forwarded
                    .iter()
                    .filter(followed)
                    .all(|&(_, handed)| handed & !reads == 0);
            let uncertain = if exact { 0 } else { !reads & !killed };
            let result = Some(Shown {
                reads,
                exact,
                uncertain,
            });
            memo.insert((entry, depth), result);
            return (result, false);
        }
        let mut uncertain = 0u32;
        let mut callees_exact = true;
        let mut cycle = false;
        let mut checked_visited: Vec<u64> = Vec::new();
        chain.push(entry);
        for &(destination, handed) in info.shown_forwarded.iter().filter(followed) {
            let checked = info.checked_callees.binary_search(&destination).is_ok();
            if handed & !reads == 0 && !checked {
                continue;
            }
            if chain.contains(&destination) {
                cycle = true;
                continue;
            }
            let (child, child_cycle) = visit(destination, strict, chain, body, memo);
            cycle |= child_cycle;
            match child {
                Some(child) => {
                    reads |= handed & child.reads;
                    uncertain |= handed & child.uncertain;
                    if checked {
                        checked_visited.push(destination);
                        callees_exact &= child.exact;
                    }
                }
                None => {
                    uncertain |= handed;
                    callees_exact &= !checked;
                }
            }
        }
        for &destination in &info.checked_callees {
            if checked_visited.contains(&destination) {
                continue;
            }
            if chain.contains(&destination) {
                cycle = true;
                continue;
            }
            let (child, child_cycle) = visit(destination, strict, chain, body, memo);
            cycle |= child_cycle;
            callees_exact &= child.is_some_and(|child| child.exact);
        }
        chain.pop();
        uncertain &= !reads;
        let exact = closed && callees_exact && uncertain == 0;
        if !exact {
            uncertain |= !reads & !killed;
        }
        let result = Some(Shown {
            reads,
            exact,
            uncertain,
        });
        // An answer that leaned on a call back into the chain holds for
        // this chain only.
        if !cycle {
            memo.insert((entry, depth), result);
        }
        (result, cycle)
    }
    let mut memo = FastHashMap::default();
    visit(entry, strict, &mut Vec::new(), &mut limited, &mut memo)
        .0
        .map(|shown| CalleeArity {
            reads: shown.reads,
            exact: shown.exact,
            exact_extended: shown.exact,
        })
}

struct CacheShard<K, V> {
    full: AtomicBool,
    map: RwLock<FastHashMap<K, V>>,
}

impl<K, V> CacheShard<K, V> {
    fn new() -> Self {
        Self {
            full: AtomicBool::new(false),
            map: RwLock::new(FastHashMap::default()),
        }
    }
}

struct ShardedCache<K, V> {
    shards: [CacheShard<K, V>; CACHE_SHARDS],
    per_shard_cap: usize,
}

impl<K: Eq + std::hash::Hash, V: Clone> ShardedCache<K, V> {
    fn new(total_cap: usize) -> Self {
        Self {
            shards: std::array::from_fn(|_| CacheShard::new()),
            per_shard_cap: (total_cap / CACHE_SHARDS).max(1),
        }
    }

    #[inline]
    fn shard(&self, address: u64) -> &CacheShard<K, V> {
        const FIBONACCI_MIX: u64 = 0x9e37_79b9_7f4a_7c15;
        &self.shards[(address.wrapping_mul(FIBONACCI_MIX) >> 59) as usize & (CACHE_SHARDS - 1)]
    }

    #[inline]
    fn get(&self, address: u64, key: &K) -> Option<V> {
        self.shard(address)
            .map
            .read()
            .unwrap_or_else(|error| error.into_inner())
            .get(key)
            .cloned()
    }

    #[cfg(test)]
    fn contains_key(&self, address: u64, key: &K) -> bool {
        self.shard(address)
            .map
            .read()
            .unwrap_or_else(|error| error.into_inner())
            .contains_key(key)
    }

    #[inline]
    fn insert(&self, address: u64, key: K, value: V) {
        let shard = self.shard(address);
        if shard.full.load(Ordering::Relaxed) {
            return;
        }
        let mut map = shard.map.write().unwrap_or_else(|error| error.into_inner());
        if map.len() >= self.per_shard_cap {
            shard.full.store(true, Ordering::Relaxed);
            return;
        }
        map.entry(key).or_insert(value);
    }
}

const fn convention_key(convention: CallConvention) -> u8 {
    match convention {
        CallConvention::SysvAmd64 => 1,
        CallConvention::MicrosoftX64 => 2,
        CallConvention::Aapcs64 => 3,
        CallConvention::MipsO32 => 4,
        CallConvention::RiscvLp64 => 5,
        CallConvention::Ppc64ElfV2 => 6,
        CallConvention::Ppc64ElfV1 => 7,
        CallConvention::Ppc32Sysv => 8,
        CallConvention::Sparc32 => 9,
        CallConvention::Sparc64 => 10,
        CallConvention::AvrGcc => 11,
        CallConvention::XtensaCall0 => 12,
        CallConvention::XtensaWindowed => 13,
        CallConvention::XtensaCall4 => 14,
        CallConvention::XtensaCall8 => 15,
        CallConvention::XtensaCall12 => 16,
        CallConvention::Mips32O32 => 17,
        CallConvention::Mips32O32Be => 18,
        CallConvention::MipsN32 => 19,
        CallConvention::MipsN32Be => 20,
        CallConvention::MipsN64 => 21,
        CallConvention::MipsN64Be => 22,
        CallConvention::GoInternalAmd64 => 23,
        CallConvention::GoInternalArm64 => 24,
        CallConvention::GoStackI386 => 25,
        CallConvention::GoUnresolved => 26,
        CallConvention::GoMorestackAmd64 => 27,
        CallConvention::GoMorestackArm64 => 28,
        CallConvention::GoWriteBarrierAmd64 => 29,
        CallConvention::GoWriteBarrierArm64 => 30,
        CallConvention::Aapcs32 => 39,
        CallConvention::Aapcs32Vfp => 40,
        CallConvention::I386(call) => match call.kind {
            crate::ir::I386Kind::Cdecl => 31,
            crate::ir::I386Kind::Stdcall => 32,
            crate::ir::I386Kind::Fastcall => 33,
            crate::ir::I386Kind::Thiscall => 34,
            crate::ir::I386Kind::StackProbe => 35,
        },
    }
}

type BodyKey = (u64, u8);
type ArityKey = (u64, u8, TailInputs);

/// The argument registers the functions of one stored binary read, opened
/// lazily from the store and remembered for the process.
pub struct StoredReads {
    root: PathBuf,
    binary_id: String,
    snapshot: Option<OwnedSnapshot>,
    image: OnceLock<Option<Box<Image>>>,
    bodies: ShardedCache<BodyKey, Option<Arc<BodyReads>>>,
    /// Per-body arity facts (the callee-arity layer), by entry and convention.
    arities: ShardedCache<ArityKey, Option<Arc<BodyArity>>>,
    /// Resolved transitive `CalleeArity` answers (flat `Copy` values), by entry
    /// and convention, avoiding repeated `resolve_arity` graph walks.
    resolved_arities: ShardedCache<BodyKey, Option<CalleeArity>>,
    /// The shown-arity layer's resolved answers, by entry and convention.
    shown_arities: ShardedCache<ArityKey, Option<CalleeArity>>,
    /// The strict shown-arity layer's resolved answers, by entry and
    /// convention.
    strict_shown_arities: ShardedCache<ArityKey, Option<CalleeArity>>,
    /// Callee signatures (the callee-types layer), by entry and profile.
    signatures: ShardedCache<(u64, ProfileId), Option<Arc<BodySignature>>>,
    /// The image's caller index (the return-types layer), built on first
    /// use; `Some(None)` when the image has none.
    callers: Mutex<Option<Option<Arc<CallerIndex>>>>,
    /// Unread-result answers (the return-types layer), by entry.
    unread: ShardedCache<u64, Option<Arc<UnreadResult>>>,
    /// Per-body preserved-register summaries (`PassSet::CALLEE_PRESERVED_REGS`),
    /// by `(entry, abi_wire_tag)`.
    preserved_bodies: ShardedCache<(u64, u8), Option<Arc<crate::callee_effects::PreservedBody>>>,
    /// Resolved greatest-fixed-point preserved-register bitmasks, by
    /// `(entry, abi_wire_tag)`.
    preserved_masks: ShardedCache<(u64, u8), u64>,
    /// The image's AArch64 call index (the pair-results layer), built on
    /// first use; `Some(None)` when the image has none.
    a64_callers: Mutex<Option<Option<Arc<A64Callers>>>>,
    /// Second-result answers (the pair-results layer), by entry.
    second: Mutex<HashMap<u64, Option<Arc<SecondResult>>>>,
    /// Closed bodies (the valid-C layer, `analyze_closed`), by entry and
    /// convention.
    closed: Mutex<HashMap<(u64, std::mem::Discriminant<CallConvention>), Option<ClosedBody>>>,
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
            bodies: ShardedCache::new(MAX_CACHED),
            arities: ShardedCache::new(MAX_CACHED),
            resolved_arities: ShardedCache::new(MAX_CACHED),
            shown_arities: ShardedCache::new(MAX_CACHED),
            strict_shown_arities: ShardedCache::new(MAX_CACHED),
            signatures: ShardedCache::new(MAX_CACHED),
            callers: Mutex::new(None),
            unread: ShardedCache::new(MAX_CACHED),
            preserved_bodies: ShardedCache::new(MAX_CACHED),
            preserved_masks: ShardedCache::new(MAX_CACHED),
            a64_callers: Mutex::new(None),
            second: Mutex::new(HashMap::new()),
            closed: Mutex::new(HashMap::new()),
            unread_handed_on: Mutex::new(HashMap::new()),
            asked: Mutex::new(Vec::new()),
        }
    }

    /// A reader of `image` alone, for tests of the answers it gives.
    #[cfg(test)]
    pub(crate) fn with_image(image: Image) -> Self {
        let reads = Self::new(PathBuf::new(), String::new());
        let _ = reads.image.set(Some(Box::new(image)));
        reads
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

    /// Whether the ELF x86-64 image's frame description entries start a
    /// function at `address` that is not a compiler-split part of another
    /// one (`CalleeSource::declared_start`). Other images answer nothing:
    /// only there are such parts told apart (`Image::unwind_facts`).
    pub(crate) fn declared_function_start(&self, address: u64) -> bool {
        self.image().is_some_and(|image| {
            image.info.format == "elf"
                && image.info.architecture == "x86_64"
                && image.function_extents().contains_key(&address)
                && !image.unwind_facts().fragments.contains_key(&address)
        })
    }

    fn body(&self, entry: u64, convention: CallConvention) -> Option<Arc<BodyReads>> {
        let key = (entry, convention_key(convention));
        if let Some(known) = self.bodies.get(entry, &key) {
            return known;
        }
        // Arity uses a different IR schema. A failed build there says
        // nothing about the work needed to build this read set.
        let image = self.image()?;
        let found = analyze(image, entry, convention).map(Arc::new);
        if image.capture_failure().is_some() || super::cancel::requested() {
            // `found` may be "no answer" only because a read of the verified
            // capture failed or per-function cancellation fired. It is not
            // remembered, and the sweep records nothing computed after it.
            return found;
        }
        self.bodies.insert(entry, key, found.clone());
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
        if let Some(known) = self.signatures.get(entry, &key) {
            return known;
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
        self.signatures.insert(entry, key, found.clone());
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
        self.signatures.get(entry, &(entry, profile)).is_some()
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
        self.signatures.insert(entry, (entry, profile), signature);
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
        if let Some(known) = self.unread.get(entry, &entry) {
            return known;
        }
        let index = self.caller_index()?;
        let found = index.unread_result(entry).map(Arc::new);
        self.unread.insert(entry, entry, found.clone());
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
        let mask = resolve_reads_arc(entry, |address| self.body(address, convention))?;
        if mask == 0 && convention == CallConvention::Aapcs32 {
            return (resolve_exact_reads_arc(entry, |address| self.body(address, convention))
                == Some(0))
            .then_some(0);
        }
        Some(mask)
    }

    fn arity_body(
        &self,
        entry: u64,
        convention: CallConvention,
        callees: &dyn CalleeSource,
        tails: TailInputs,
    ) -> Option<Arc<BodyArity>> {
        let key = (entry, convention_key(convention), tails);
        if let Some(known) = self.arities.get(entry, &key) {
            return known;
        }
        let image = self.image()?;
        let resolve_slot_proto =
            |slot: u64| prototype_integer_mask(callees, &Callee::Slot(slot), convention);
        let found = analyze_arity_with_callees(
            image,
            entry,
            convention,
            &resolve_slot_proto,
            Some(callees),
            tails,
        )
        .map(Arc::new);
        if image.capture_failure().is_some() || super::cancel::requested() {
            return found;
        }
        self.arities.insert(entry, key, found.clone());
        found
    }

    pub fn callee_arity(
        &self,
        entry: u64,
        convention: CallConvention,
        callees: &dyn CalleeSource,
    ) -> Option<CalleeArity> {
        let target = callees.local_plt_target(entry).unwrap_or(entry);
        if let Some(proto) = prototype_integer_arity(callees, target, convention) {
            return Some(CalleeArity {
                reads: proto.reads.direct,
                exact: true,
                exact_extended: true,
            });
        }
        let key = (target, convention_key(convention));
        if let Some(known) = self.resolved_arities.get(target, &key) {
            return known;
        }
        // The physical read mask and exactness never consult shown_*.
        // Reuse the current body when both queries reach the same callee.
        // Archived shown queries still have a separate cache key.
        let found = resolve_arity_arc(target, |address| {
            let resolved = callees.local_plt_target(address).unwrap_or(address);
            prototype_integer_arity(callees, resolved, convention)
                .map(Arc::new)
                .or_else(|| {
                    self.arity_body(resolved, convention, callees, TailInputs::BranchWrites)
                })
        });
        let tainted = self
            .image
            .get()
            .and_then(Option::as_deref)
            .is_some_and(|image| image.capture_failure().is_some())
            || super::cancel::requested();
        if !tainted {
            self.resolved_arities.insert(target, key, found);
        }
        found
    }

    /// The shown-arity layer's answer for the function at `entry` under
    /// `convention` (see [`resolve_shown_arity`]), read once per process. A
    /// convention without its own answer ([`has_shown_arity`]) gets
    /// [`Self::callee_arity`]'s.
    pub fn shown_arity(
        &self,
        entry: u64,
        convention: CallConvention,
        callees: &dyn CalleeSource,
        strict: bool,
    ) -> Option<CalleeArity> {
        self.shown_arity_with(entry, convention, callees, strict, TailInputs::Legacy)
    }

    pub(crate) fn shown_arity_with(
        &self,
        entry: u64,
        convention: CallConvention,
        callees: &dyn CalleeSource,
        strict: bool,
        tails: TailInputs,
    ) -> Option<CalleeArity> {
        if !has_shown_arity(convention) {
            return self.callee_arity(entry, convention, callees);
        }
        let target = callees.local_plt_target(entry).unwrap_or(entry);
        if let Some(proto) = prototype_integer_arity(callees, target, convention) {
            return Some(CalleeArity {
                reads: proto.reads.direct,
                exact: true,
                exact_extended: true,
            });
        }
        let key = (target, convention_key(convention), tails);
        let cache = if strict {
            &self.strict_shown_arities
        } else {
            &self.shown_arities
        };
        if let Some(known) = cache.get(target, &key) {
            return known;
        }
        let found = resolve_shown_arity_arc(target, strict, |address| {
            let resolved = callees.local_plt_target(address).unwrap_or(address);
            prototype_integer_arity(callees, resolved, convention)
                .map(Arc::new)
                .or_else(|| self.arity_body(resolved, convention, callees, tails))
        });
        let tainted = self
            .image
            .get()
            .and_then(Option::as_deref)
            .is_some_and(|image| image.capture_failure().is_some())
            || super::cancel::requested();
        if !tainted {
            cache.insert(target, key, found);
        }
        found
    }

    /// Prove which caller-saved registers the local, non-interposable callee
    /// at `entry` hands back intact under `abi` (`PassSet::CALLEE_PRESERVED_REGS`).
    pub(crate) fn callee_preserved(
        &self,
        entry: u64,
        abi: crate::callee_effects::PreservedAbi,
        wanted: u64,
        callees: &dyn CalleeSource,
    ) -> u64 {
        let wanted = wanted & abi.valid_mask();
        if wanted == 0 {
            return 0;
        }
        let Some(image) = self.image() else {
            return 0;
        };
        let resolve_local = |raw: u64| -> Option<u64> {
            let target = if let Some(local) = callees.local_plt_target(raw) {
                local
            } else if callees.is_import_stub(raw) {
                return None;
            } else {
                raw
            };
            let interposable = if abi.is_strict() {
                image.is_interposable_elf_export_strict(target)
            } else {
                image.is_interposable_elf_export(target)
            };
            if !image.is_executable_code_address(target) || interposable {
                return None;
            }
            Some(target)
        };
        let Some(target) = resolve_local(entry) else {
            return 0;
        };
        let abi_tag = abi.wire_tag();
        let key = (target, abi_tag);
        // Under the strict layouts (bit 59), only the asked bits, as a
        // replay of the recorded answer gives them: the answer never depends
        // on what an earlier caller asked. Tags 1 to 10 keep the answers
        // their plans recorded, the whole mask found.
        let asked = if abi.is_strict() { wanted } else { u64::MAX };
        if let Some(known) = self.preserved_masks.get(target, &key) {
            return known & asked;
        }
        let (found, is_full) =
            crate::callee_effects::solve_preserved_fixpoint_for(target, wanted, |addr| {
                let bkey = (addr, abi_tag);
                if let Some(cached) = self.preserved_bodies.get(addr, &bkey) {
                    return cached;
                }
                let body =
                    crate::callee_effects::analyze_preserved_body(image, addr, abi, &resolve_local)
                        .map(Arc::new);
                if image.capture_failure().is_none() && !super::cancel::requested() {
                    self.preserved_bodies
                        .insert(addr, bkey, body.as_ref().map(Arc::clone));
                }
                body
            });
        if is_full && image.capture_failure().is_none() && !super::cancel::requested() {
            self.preserved_masks.insert(target, key, found);
        }
        found & asked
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
        // The sharded cache lends the same read set to concurrent callers.
        self.bodies.insert(
            entry,
            (entry, convention_key(convention)),
            plain.map(Arc::new),
        );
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
    resolve_reads_arc(entry, |address| body(address).map(Arc::new))
}

fn resolve_reads_arc(
    entry: u64,
    mut body: impl FnMut(u64) -> Option<Arc<BodyReads>>,
) -> Option<u32> {
    let mut budget = MAX_BODIES;
    let mut limited = |address: u64| {
        budget = budget.checked_sub(1)?;
        body(address)
    };
    fn visit(
        entry: u64,
        chain: &mut Vec<u64>,
        body: &mut dyn FnMut(u64) -> Option<Arc<BodyReads>>,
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
    // Test callers own each answer. The production resolver borrows shared cache entries.
    resolve_exact_reads_arc(entry, |address| body(address).map(Arc::new))
}

fn resolve_exact_reads_arc(
    entry: u64,
    mut body: impl FnMut(u64) -> Option<Arc<BodyReads>>,
) -> Option<u32> {
    let mut budget = MAX_BODIES;
    fn visit(
        entry: u64,
        chain: &mut Vec<u64>,
        budget: &mut usize,
        body: &mut dyn FnMut(u64) -> Option<Arc<BodyReads>>,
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
