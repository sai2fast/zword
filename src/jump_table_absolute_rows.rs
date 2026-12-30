//! ELF x86-64 dispatches through a table of 8-byte addresses, as code that is
//! linked to a fixed address has them:
//!
//! ```text
//! cmp  ebx, 4
//! jae  out
//! call f
//! jmp  qword ptr [rbx*8 + table]
//! ```
//!
//! or with `mov rJ, qword ptr [rX*8 + table]` ahead of `jmp rJ`. The general
//! reader takes one guard that ends the block before the dispatch, with no
//! call between them. This one takes what [`guarded_rows`] proves: a guard on
//! every way in, copies of the index, and calls behind the guard. A mask, or
//! the end of the table, gives the rows as for a table of distances. A callee
//! keeps RBX, RBP and R12 to R15 (AMD64 psABI section 3.2.1, figure 3.4), so
//! an index in one of them has its bound behind the call too, and the evidence
//! names the register as an assumption. A stack slot is given up at a call:
//! the callee may have its address, or own it as an argument.
//!
//! Go sets the address of the table in the same block instead of putting it
//! into the operand:
//!
//! ```text
//! and  ecx, 7
//! lea  rdx, [rip + table]
//! jmp  qword ptr [rdx + rcx*8]
//! ```
//!
//! The register holds what the `lea` computed as long as no instruction between
//! them writes any part of it, and a call may write every register, so none may
//! stand there. The operand is then the constant address above. Its rows are
//! taken only in an image that is loaded where it was linked, and where a mask
//! or guards prove their number and no name of other data between them speaks
//! against it.
//!
//! Without a mask or guards the end of the table is less certain than that of
//! a table of distances, because code names it by an operand that need not be
//! its start ([`Row::may_be_cut`]), and because other data can hold addresses
//! of the function as well. More refuses it: a name between the rows, rows of
//! the function behind the end, and a row to the start of the function.

use iced_x86::{Code, FlowControl, Instruction, InstructionInfoFactory, OpKind, Register};

use super::super::values::{Calls, Pass, guarded_rows, survives_calls, writes_any};
use super::super::{Dispatch, JumpTableEvidence, decode, decode_any, decode_jump, register_name};
use super::{
    Base, Bound, Count, Row, Way, assumptions, extent_around, read_entries, row_count,
    selector_bound,
};
use crate::analysis::{Block, FunctionGraph, InstructionRecord};
use crate::image::Image;

/// The table that ends at the indirect jump of `block`, if any.
pub(super) fn infer<'a>(
    image: &Image,
    graph: &'a FunctionGraph,
    block: &'a Block,
    pass: &mut Pass<'a>,
) -> Option<Dispatch> {
    let mut info = InstructionInfoFactory::new();
    let jump = decode_jump(block.instructions.last()?)?;
    if jump.code() != Code::Jmp_rm64 {
        return None;
    }
    let Load {
        at: load_at,
        table,
        selector,
        behind_lea,
    } = row_load(block, &jump, &mut info, pass)?;
    let load_address = block.instructions[load_at].address;
    let before = &block.instructions[..load_at];
    let mut way = Way::default();
    let mut over_call = false;
    let mut bound = selector_bound(before, selector, &mut info)?;
    match bound {
        Bound::Mask(_, mask_address) => {
            if called_since(before, mask_address, pass)? {
                if !survives_calls(selector) {
                    return None;
                }
                over_call = true;
                way.kept.push(selector);
            }
        }
        Bound::Open => {
            let calls = Calls::KeepRegisters;
            if let Some(guarded) =
                guarded_rows(graph, block, before, selector, calls, &mut info, pass)
            {
                over_call = !guarded.kept.is_empty();
                bound = Bound::Guards(guarded);
            }
        }
        Bound::Guards(_) => {}
    }
    if over_call && calls_go(graph, pass)? {
        return None;
    }
    let extent = extent_around(image, graph.entry, jump.ip())?;
    let (rows, guard_address, count) = row_count(
        image,
        graph,
        (block, load_address),
        (Row::Address, table, &extent),
        &bound,
        pass,
    )?;
    // An operand with an absolute address says that the image is not moved. A
    // `lea` does not, and what the file holds in a slot the loader fills says
    // nothing.
    if behind_lea && (count != Count::Proved || image.elf_loads_where_linked() != Some(true)) {
        return None;
    }
    // As for the tables of distances. The guard can stand on the only path,
    // and a table whose rows it refutes is not read to its end without it.
    if pass.ends_at_callees && count != Count::Proved {
        return None;
    }
    let checked = count == Count::Open || matches!(bound, Bound::Guards(_));
    let rows = (table, rows, checked);
    let (table_file_offset, entries) =
        read_entries(image, graph, &jump, (Row::Address, rows), &extent, pass)?;
    // A table of functions can hold the function itself more than once in
    // front of another. No case that nothing counts is taken for one there.
    if count == Count::Open
        && entries
            .iter()
            .any(|entry| entry.target_address == extent.start)
    {
        return None;
    }
    Some(Dispatch {
        jump_address: jump.ip(),
        // As for the tables of distances: nothing may come in behind the
        // mask, or without one behind the row load.
        protected_start: guard_address.checked_add(1)?,
        protected_end: None,
        compare_address: guard_address,
        evidence: JumpTableEvidence {
            encoding: "x86_64_absolute_u64".to_owned(),
            selector: register_name(selector),
            guard_address,
            alternate_guard_address: None,
            reentry_guards: Vec::new(),
            default_address: None,
            table_address: table,
            table_file_offset,
            target_base: None,
            index_remap: None,
            selector_proof: None,
            entries,
            assumptions: assumptions((Register::None, Base::Fixed), &bound, count, &way),
        },
    })
}

/// The load of a row.
struct Load {
    /// The position of the instruction in its block.
    at: usize,
    table: u64,
    /// The index register.
    selector: Register,
    /// The table's address is what a `lea` ahead of the load computed.
    behind_lea: bool,
}

/// The load of the row that `jump`, the last instruction of `block`, goes to:
/// the jump itself or a load ahead of it.
fn row_load(
    block: &Block,
    jump: &Instruction,
    info: &mut InstructionInfoFactory,
    pass: &mut Pass<'_>,
) -> Option<Load> {
    let last = block.instructions.len() - 1;
    if jump.op0_kind() == OpKind::Memory {
        return row(block, (last, jump), info, pass);
    }
    let at = last_write(&block.instructions[..last], jump.op0_register(), info, pass)?;
    let load = decode(&block.instructions[at])?;
    if load.code() != Code::Mov_r64_rm64 {
        return None;
    }
    row(block, (at, &load), info, pass)
}

/// The position of the last instruction in `before` that writes a part of
/// `register`, unless a call stands behind it, which may change the register
/// without naming it.
fn last_write(
    before: &[InstructionRecord],
    register: Register,
    info: &mut InstructionInfoFactory,
    pass: &mut Pass<'_>,
) -> Option<usize> {
    for (at, record) in before.iter().enumerate().rev() {
        pass.spend(1)?;
        let instruction = decode_any(record)?;
        if instruction.flow_control() != FlowControl::Next {
            return None;
        }
        if writes_any(info, &instruction, &[register]) {
            return Some(at);
        }
    }
    None
}

/// The row that the memory operand `[index*8 + table]` of the instruction at
/// `at` names, or `[base + index*8 + offset]` where a `lea` in the block set
/// the base. The decoders let no segment prefix through but `notrack`, which
/// names none on a jump.
fn row(
    block: &Block,
    (at, instruction): (usize, &Instruction),
    info: &mut InstructionInfoFactory,
    pass: &mut Pass<'_>,
) -> Option<Load> {
    let (base, selector) = (instruction.memory_base(), instruction.memory_index());
    if instruction.memory_index_scale() != 8 {
        return None;
    }
    let offset = instruction.memory_displacement64();
    let table = if base == Register::None {
        offset
    } else {
        let set = last_write(&block.instructions[..at], base, info, pass)?;
        let lea = decode_any(&block.instructions[set])?;
        if lea.code() != Code::Lea_r64_m || !lea.is_ip_rel_memory_operand() {
            return None;
        }
        lea.ip_rel_memory_address()
            .checked_add_signed(offset.cast_signed())?
    };
    Some(Load {
        at,
        table,
        selector,
        behind_lea: base != Register::None,
    })
}

/// Whether a call stands behind the instruction at `address` in `before`.
fn called_since(before: &[InstructionRecord], address: u64, pass: &mut Pass<'_>) -> Option<bool> {
    for record in before.iter().rev() {
        pass.spend(1)?;
        if record.address == address {
            return Some(false);
        }
        if decode_any(record)?.flow_control() != FlowControl::Next {
            return Some(true);
        }
    }
    None
}

/// Whether the function is Go code, whose own convention keeps none of these
/// registers over a call (Go `abi-internal.md`, amd64 register table).
pub(super) fn calls_go(graph: &FunctionGraph, pass: &mut Pass<'_>) -> Option<bool> {
    for block in &graph.blocks {
        pass.spend(block.instructions.len())?;
        if block.instructions.iter().any(|call| call.go_call.is_some()) {
            return Some(true);
        }
    }
    Some(false)
}

#[cfg(test)]
#[path = "jump_table_absolute_rows_forms.rs"]
mod forms;
#[cfg(test)]
#[path = "jump_table_lea_addresses_tests.rs"]
mod lea_tests;
#[cfg(test)]
#[path = "jump_table_open_addresses_forms.rs"]
mod open_forms;
#[cfg(test)]
#[path = "jump_table_open_addresses_tests.rs"]
mod open_tests;
#[cfg(test)]
#[path = "jump_table_absolute_rows_tests.rs"]
pub(super) mod tests;
