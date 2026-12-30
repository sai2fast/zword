//! ELF x86-64 dispatch tables that no single guard before the jump bounds.
//! What does is a mask of the selector, guards on every way in, or the end
//! of the table itself. Compilers emit them for a `match` on a value whose
//! range the language guarantees (a Rust enum discriminant, `x & 3`):
//!
//! ```text
//! and    eax, 3
//! lea    rB, [rip + table]
//! movsxd rJ, dword ptr [rB + rX*4]
//! add    rJ, rB
//! jmp    rJ
//! ```
//!
//! Code of low optimization adds the row to the base instead (`movsxd rX,
//! dword ptr [rB + rX*4]; add rB, rX; jmp rB`).
//!
//! The sum can also be made in another block than the jump, and the base be
//! copied from a register or stack slot that other blocks set: `origin` finds
//! where. What follows about the block of the dispatch is then said of the
//! block that makes the sum.
//!
//! In a masked table the setup's last write to the selector is `and` with
//! an immediate `2^k - 1` to its 32- or 64-bit register. The selector is
//! then at most the mask (a 32-bit destination also clears the upper half,
//! Intel SDM volume 1, section 3.4.1.1), so the table has at most the mask
//! plus one rows. The table is read with all of them only when every one
//! leads to a case the function can reach: inside the function extent the
//! ELF function table declares, or in a part of the function outside it,
//! and not inside an instruction the function's graph decodes. As for
//! `general::infer_masked`, nothing may enter the instructions after the
//! `and` but the `and` itself (`analysis::verified_dispatch`). Its evidence
//! names the `and` as the guard. It assumes nothing of the rows unless other data can begin
//! between them: the code names an address there, or could not be searched
//! for one. The rows are then all kept, as the address can be one inside
//! this table, but the evidence says that their number is not proved.
//!
//! Most such selectors have no mask: a discriminant loaded from memory is
//! in range because the language says so, and the code does not show it.
//! The table then ends at the first of two addresses that do not depend on
//! what the graph has decoded so far:
//!
//! * a row that leads out of the function, or
//! * the next address outside the code that a `lea` of the image names: the
//!   next table, or other data.
//!
//! Where every way into the block is the in-range side of a comparison of
//! the selector with a constant, those guards prove the rows instead, over
//! a call too where the selector is in a register the calling convention
//! keeps, which the evidence then takes for granted. Where
//! a guard is there but does not prove them, or a mask admits more rows than
//! the table has, only the second end counts.
//!
//! A table with neither end, with fewer than two rows, or with a row that
//! leads into an instruction of the function is not read. Where a table
//! ends so, nothing proves that the selector stays within the rows. The
//! evidence then says that their number is taken for granted, and the
//! function stays partial.

use std::ops::Deref;

use iced_x86::{Code, Instruction, InstructionInfoFactory, Mnemonic, OpKind, Register};

use super::general::{self, Facts, RELOADED_SELECTOR};
use super::origin::{Sum, Way, called_behind, copied_from, jump_sum, summands, table_base};
use super::unguarded::{
    MAX_ROWS, MAX_SETUP, function_extent, in_function_part, inside_instruction, is_row_load,
};
use super::values::{
    Calls, Guarded, Pass, Place, Reading, follows_guard, guarded_rows, reaching_address, writes_any,
};
use super::{Dispatch, JumpTableEntry, JumpTableEvidence, decode_any, register_name};
use crate::analysis::{Block, FunctionGraph, InstructionRecord};
use crate::image::{Image, MAX_STATIC_TABLE_BYTES};

/// Most rows a table that neither a mask nor guards bound is read for.
/// Tables that guards bound have `MAX_GUARDED_ROWS`.
const MAX_OPEN_ROWS: usize = 1024;

/// The assumption of a table that ends where [`open_rows`] says, with or
/// without a mask.
const OPEN_ROWS: &str = "no check bounds the selector: the table is taken to end before its first \
                         row outside the function or the next address the code refers to";

/// The assumption of a masked table that other data may cut short.
const MASK_ROWS: &str = "the table has a row for every value the mask admits: the code refers to an \
                         address between its rows, or could not be searched for one, and another \
                         table can begin there";

/// The assumption of a table address [`reaching_address`] found.
const SAVED_BASE: &str = "every path that reaches the dispatch sets the table's address, which \
                          calls keep in the registers their convention preserves and which only \
                          the instructions that name its stack slot change there";

/// The assumption of a jump whose address lay in a stack slot
/// ([`super::origin`]).
pub(crate) const SAVED_DESTINATION: &str = "every path to the jump brings it the address that one instruction \
                                 computes from the table, which only the instructions that name its \
                                 stack slot change there";

/// The assumption of a guard that compares the stack slot from which the index
/// was loaded before ([`super::origin::index_from_slot`]).
pub(super) const INDEX_FROM_SLOT: &str = "every path to the guard loaded the index from the stack slot that \
                               the guard compares, which only the instructions that name it \
                               change in between";

/// What the code before the row load says about the selector.
enum Bound {
    /// This many rows, by the mask at this address.
    Mask(usize, u64),
    /// A guard on every way into the block.
    Guards(Guarded),
    /// No mask.
    Open,
}

/// How the address of a table is known.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Base {
    /// No call can have changed it.
    Fixed,
    /// It stays in the base register over a call.
    KeptOverCall,
    /// As [`SAVED_BASE`] says.
    Saved,
}

/// What says how many rows a table has.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Count {
    /// A mask or the guards.
    Proved,
    /// A mask, but as [`MASK_ROWS`] says.
    MaskAlone,
    /// As [`OPEN_ROWS`] says.
    Open,
}

/// The instructions of a dispatch.
struct Setup {
    /// The position of the row load in the block, and its address.
    load_at: usize,
    load_address: u64,
    base: Register,
    selector: Register,
    /// The table's address when the block sets the base to it.
    table: Option<u64>,
    /// Whether the block copies the base from another register or a slot.
    copied: bool,
}

/// The position of the sum of a row and its base that the jump at the end of
/// `block` goes to, when it is made in front of the jump.
fn sum_before(
    block: &Block,
    jump: &Instruction,
    info: &mut InstructionInfoFactory,
) -> Option<usize> {
    if jump.op0_kind() != OpKind::Register {
        return None;
    }
    let destination = jump.op0_register().full_register();
    let before = block.instructions.split_last()?.1;
    for (at, record) in before.iter().enumerate().rev().take(MAX_SETUP) {
        let instruction = decode_any(record)?;
        if summands(&instruction, destination).is_some() {
            return Some(at);
        }
        if writes_any(info, &instruction, &[destination]) {
            return None;
        }
    }
    None
}

/// The dispatch whose sum of a row and the base is the instruction at `sum`
/// of `block`, from the instruction at `window` on: the load of the row in
/// front of it, and what sets the base.
fn trace_dispatch(
    block: &Block,
    window: usize,
    sum: usize,
    info: &mut InstructionInfoFactory,
) -> Option<Setup> {
    let made = decode_any(block.instructions.get(sum)?)?;
    // The base of the table and the loaded row, in either order.
    let (destination, other) = summands(&made, made.op0_register().full_register())?;
    let mut found: Option<Setup> = None;
    let walk = block.instructions[..sum].iter().enumerate().skip(window);
    for (at, record) in walk.rev() {
        let instruction = decode_any(record)?;
        let Some(setup) = &mut found else {
            if is_row_load(&instruction, destination, other)
                || is_row_load(&instruction, other, destination)
            {
                found = Some(Setup {
                    load_at: at,
                    load_address: record.address,
                    base: instruction.memory_base(),
                    selector: instruction.memory_index().full_register(),
                    table: None,
                    copied: false,
                });
            } else if writes_any(info, &instruction, &[destination, other]) {
                return None;
            }
            continue;
        };
        if instruction.code() == Code::Lea_r64_m
            && instruction.op0_register().full_register() == setup.base
            && instruction.memory_base() == Register::RIP
        {
            setup.table = Some(instruction.memory_displacement64());
            break;
        }
        if copied_from(&instruction, Place::Register(setup.base)).is_some() {
            setup.copied = true;
            break;
        }
        if writes_any(info, &instruction, &[setup.base]) {
            return None;
        }
    }
    found
}

/// The address of the table of the dispatch `setup` in `block`.
fn table_address<'a>(
    image: &Image,
    graph: &'a FunctionGraph,
    (block, setup): (&'a Block, &Setup),
    facts: &impl Deref<Target = Facts>,
    info: &mut InstructionInfoFactory,
    pass: &mut Pass<'a>,
) -> Option<(u64, Base)> {
    if let Some(table) = setup.table {
        return Some((table, Base::Fixed));
    }
    // A base the block does not set: the address the function's register
    // facts give it at the row load, set up before a call or another block.
    let known = facts.address_at(&image.info.format, block, setup.load_at, setup.base);
    match known {
        Some((table, false)) => Some((table, Base::Fixed)),
        Some((table, true)) => Some((table, Base::KeptOverCall)),
        None if setup.copied => {
            let from = (block, setup.load_at, setup.base);
            let (table, way) = table_base(graph, from, info, pass)?;
            let fixed = !way.slot && way.kept.is_empty();
            Some((table, if fixed { Base::Fixed } else { Base::Saved }))
        }
        None => {
            let table = reaching_address(graph, block, setup.load_at, setup.base, info, pass)?;
            Some((table, Base::Saved))
        }
    }
}

/// How many rows the table at `table` in the function at `extent` has, the
/// address of the instruction that says so (without one, of the row load),
/// and how sure that is.
fn row_count<'a>(
    image: &Image,
    graph: &'a FunctionGraph,
    (block, load_address): (&Block, u64),
    (row, table, extent): (Row, u64, &std::ops::Range<u64>),
    bound: &Bound,
    pass: &mut Pass<'a>,
) -> Option<(usize, u64, Count)> {
    let end = || open_rows(image, extent, (row, table));
    match *bound {
        // A mask can admit values the program never has: the compiler then
        // leaves their rows out. Only the next table or other data shows
        // that, not a row that leads nowhere. Where every row leads to an
        // instruction the address the code names can be one inside this
        // table, whose rows behind it are real cases: they are all kept, and
        // the table says that their number is not proved.
        Bound::Mask(rows, mask_address) => {
            pass.spend(rows)?;
            // Code that does not decode checks nothing. Too much work leaves
            // nothing to count the entries with, which refuses the table.
            let starts = pass.starts(image, extent);
            let whole = |bytes: &[u8]| {
                row.target(table, bytes).is_some_and(|target| {
                    match (starts, extent.contains(&target)) {
                        (Some(starts), true) => starts[(target - extent.start) as usize],
                        (None, true) => true,
                        (_, false) => in_function_part(image, graph, target),
                    }
                })
            };
            let size = row.size();
            let all = read_rows(image, table, rows * size)
                .is_some_and(|(_, bytes)| bytes.chunks_exact(size).all(whole));
            if let Some((shown, End::Reference)) = end()
                && !all
                && shown < rows
            {
                return Some((shown, mask_address, Count::Open));
            }
            // Whether other data can begin before the last row.
            let other = rows_to_next_data(image, (row, table)).is_none_or(|next| next < rows)
                || row.may_be_cut(image, table, rows);
            let count = if other {
                Count::MaskAlone
            } else {
                Count::Proved
            };
            Some((rows, mask_address, count))
        }
        // Nothing may enter the dispatch after the row load: a loop comes
        // back to the instructions before it, and the table is kept only if
        // the graph with that path in it still has these rows
        // (`analysis::refine`).
        Bound::Guards(Guarded { rows, .. }) => Some((rows, load_address, Count::Proved)),
        // As above. A guard before the setup that does not bound the row index says that the index
        // is not what it seems, which again only the next data settles.
        Bound::Open => match end()? {
            (_, End::Row) if follows_guard(graph, block, pass) => None,
            (rows, _) => Some((rows, load_address, Count::Open)),
        },
    }
}

/// What a row of a table holds.
#[derive(Clone, Copy)]
enum Row {
    /// The distance from the table to a case, in 4 bytes.
    Distance,
    /// The address of a case, in 8 bytes.
    Address,
}

impl Row {
    fn size(self) -> usize {
        match self {
            Self::Distance => 4,
            Self::Address => 8,
        }
    }

    /// Where the row of these bytes leads in the table at `table`.
    fn target(self, table: u64, bytes: &[u8]) -> Option<u64> {
        match self {
            Self::Distance => {
                let distance = i32::from_le_bytes(bytes.try_into().ok()?);
                table.checked_add_signed(i64::from(distance))
            }
            Self::Address => Some(u64::from_le_bytes(bytes.try_into().ok()?)),
        }
    }

    /// Whether the code names an address between the first `rows` rows of the
    /// table at `table` in a way that does not say that data begins there. The
    /// base of a table of distances is a part of its rows, so code names it as
    /// it is, with a `lea`. A table of addresses is named by the operand that
    /// loads its row. A compiler takes the lowest index off that address (GCC,
    /// for `switch (x)` on 3 to 7: `jmp qword ptr [rdi*8 + table - 24]`), so
    /// it can lie in another table, which goes on behind it.
    fn may_be_cut(self, image: &Image, table: u64, rows: usize) -> bool {
        let Self::Address = self else {
            return false;
        };
        let end = table.saturating_add((rows * self.size()) as u64);
        image.absolute_data_operands().is_none_or(|named| {
            named
                .get(named.partition_point(|&address| address <= table))
                .is_some_and(|&address| address < end)
        })
    }
}

/// The rows of the table at `table` and its place in the file, when every
/// row leads to a case of the function at `extent`. Rows that are `checked`
/// must lead to where its code, decoded in order, has an instruction.
fn read_entries(
    image: &Image,
    graph: &FunctionGraph,
    jump: &Instruction,
    (row, (table, rows, checked)): (Row, (u64, usize, bool)),
    extent: &std::ops::Range<u64>,
    pass: &mut Pass<'_>,
) -> Option<(u64, Vec<JumpTableEntry>)> {
    pass.spend(rows)?;
    let size = row.size();
    let (table_file_offset, bytes) = read_rows(image, table, rows * size)?;
    let jump_range = jump.ip()..jump.next_ip();
    let table_range = table..table.saturating_add((rows * size) as u64);
    let mut entries = Vec::with_capacity(rows);
    for (index, bytes) in bytes.chunks_exact(size).enumerate() {
        let target_address = row.target(table, bytes)?;
        if checked && extent.contains(&target_address) {
            let starts = pass.starts(image, extent)?;
            if !starts[usize::try_from(target_address - extent.start).ok()?] {
                return None;
            }
        }
        // Every row must lead to a case.
        if (!extent.contains(&target_address) && !in_function_part(image, graph, target_address))
            || jump_range.contains(&target_address)
            || table_range.contains(&target_address)
            || inside_instruction(graph, target_address)
        {
            return None;
        }
        let row_offset = (index * size) as u64;
        entries.push(JumpTableEntry {
            index: u32::try_from(index).ok()?,
            entry_address: table.checked_add(row_offset)?,
            file_offset: table_file_offset.checked_add(row_offset)?,
            bytes: crate::analysis::hex(bytes),
            target_address,
        });
    }
    (entries.len() == rows).then_some((table_file_offset, entries))
}

/// What the evidence of a table takes for granted.
fn assumptions(base: (Register, Base), bound: &Bound, count: Count, way: &Way) -> Vec<String> {
    let guarded = match bound {
        Bound::Guards(guarded) => Some(guarded),
        Bound::Mask(..) | Bound::Open => None,
    };
    let kept = guarded.map_or([].as_slice(), |guarded| guarded.kept.as_slice());
    let (base, known) = base;
    let mut assumptions: Vec<String> = (known == Base::KeptOverCall)
        .then_some(&base)
        .into_iter()
        .chain(kept)
        .chain(way.kept.iter().filter(|register| !kept.contains(register)))
        .map(|&register| general::kept_over_calls("elf", &register_name(register)))
        .collect();
    if known == Base::Saved {
        assumptions.push(SAVED_BASE.to_owned());
    }
    if way.slot {
        assumptions.push(SAVED_DESTINATION.to_owned());
    }
    if guarded.is_some_and(|guarded| guarded.reloaded) {
        assumptions.push(RELOADED_SELECTOR.to_owned());
    }
    if guarded.is_some_and(|guarded| guarded.from_slot) {
        assumptions.push(INDEX_FROM_SLOT.to_owned());
    }
    match count {
        Count::Proved => {}
        Count::MaskAlone => assumptions.push(MASK_ROWS.to_owned()),
        Count::Open => assumptions.push(OPEN_ROWS.to_owned()),
    }
    assumptions
}

impl Reading {
    /// The tables of the graph that this module reads.
    pub(super) fn read(
        &mut self,
        image: &Image,
        graph: &FunctionGraph,
        facts: &impl Deref<Target = Facts>,
    ) -> Vec<Dispatch> {
        let jumps = self.jumps.take();
        let tables = self.tables;
        let mut pass = Pass::new(image, self);
        let found = graph
            .blocks
            .iter()
            .filter(|block| {
                block.instructions.last().is_some_and(|jump| {
                    jump.flow == "indirect_branch"
                        && jumps
                            .as_ref()
                            .is_none_or(|jumps| jumps.contains(&jump.address))
                })
            })
            .filter_map(|block| read_jump(image, graph, block, facts, &mut pass))
            .take(tables)
            .collect();
        self.jumps = jumps;
        found
    }
}

/// The table that ends at the indirect jump of `block`, if any: with every
/// path of the graph or, when that gives none, without those that end at a
/// call of a function that does not return by [`super::callee_ends`].
fn read_jump<'a>(
    image: &Image,
    graph: &'a FunctionGraph,
    block: &'a Block,
    facts: &impl Deref<Target = Facts>,
    pass: &mut Pass<'a>,
) -> Option<Dispatch> {
    pass.ends_at_callees = false;
    pass.callees.clear();
    if let Some(found) = infer(image, graph, block, facts, pass)
        .or_else(|| absolute::infer(image, graph, block, pass))
    {
        return Some(found);
    }
    let callees = std::mem::take(&mut pass.callees);
    if !callees
        .into_iter()
        .any(|callee| pass.callee_end(callee).is_some())
    {
        return None;
    }
    pass.ends_at_callees = true;
    let mut found = infer(image, graph, block, facts, pass).or_else(|| {
        pass.callees.clear();
        absolute::infer(image, graph, block, pass)
    })?;
    let ends = &pass.reading.callee_ends;
    found.evidence.assumptions.extend(
        pass.callees
            .iter()
            .filter_map(|callee| ends.get(callee).cloned().flatten()),
    );
    Some(found)
}

/// The table that ends at the indirect jump of `block`, if any. `facts`
/// holds the register facts of the whole function, computed on the first
/// table whose base the jump's block does not set, and `pass` what the
/// jumps of the graph share.
fn infer<'a>(
    image: &Image,
    graph: &'a FunctionGraph,
    block: &'a Block,
    facts: &impl Deref<Target = Facts>,
    pass: &mut Pass<'a>,
) -> Option<Dispatch> {
    let mut info = InstructionInfoFactory::new();
    let jump = decode_any(block.instructions.last()?)?;
    if jump.code() != Code::Jmp_rm64 {
        return None;
    }
    let last = block.instructions.len() - 1;
    let (sum, window) = match sum_before(block, &jump, &mut info) {
        Some(at) => {
            let way = Way::default();
            (Sum { block, at, way }, last.saturating_sub(MAX_SETUP))
        }
        None => {
            let sum = jump_sum(graph, block, &jump, &mut info, pass)?;
            let window = sum.at.saturating_sub(MAX_SETUP - 1);
            (sum, window)
        }
    };
    let Sum { block, at, way } = sum;
    // From here on `block` is the one of the sum. A call that enters it later
    // brings a destination of its own.
    if called_behind(graph, block, at + 1) {
        return None;
    }
    let made = block.instructions.get(at)?;
    let setup = trace_dispatch(block, window, at, &mut info)?;
    let Setup {
        load_address,
        base,
        selector,
        ..
    } = setup;
    // Checked first: a mask that bounds no table needs nothing else read.
    let before = block.instructions.get(..setup.load_at)?;
    let mut bound = selector_bound(before, selector, &mut info)?;
    if matches!(bound, Bound::Open)
        && let Some(guarded) = guards(graph, block, (before, selector), &mut info, pass)
    {
        bound = Bound::Guards(guarded);
    }
    let extent = extent_around(image, graph.entry, jump.ip())?;
    let (table, base_known) = table_address(image, graph, (block, &setup), facts, &mut info, pass)?;
    let (rows, guard_address, count) = row_count(
        image,
        graph,
        (block, load_address),
        (Row::Distance, table, &extent),
        &bound,
        pass,
    )?;
    // One thing taken for granted is enough: a table that needs a path left
    // out must have its rows proved.
    if pass.ends_at_callees && count != Count::Proved {
        return None;
    }
    // Rows counted by guards or up to the table's end are checked against
    // the code too. The rows a mask admits are not, also where their number
    // is not proved (`Count::MaskAlone`).
    let checked = count == Count::Open || matches!(bound, Bound::Guards(_));
    let (table_file_offset, entries) = read_entries(
        image,
        graph,
        &jump,
        (Row::Distance, (table, rows, checked)),
        &extent,
        pass,
    )?;
    Some(Dispatch {
        jump_address: jump.ip(),
        // Nothing may enter the instructions after the mask (without one,
        // after the row load) but that instruction itself
        // (`analysis::verified_dispatch`): an edge into them, a row of this
        // table included, would reach the load with a selector no mask
        // bounds.
        protected_start: guard_address.checked_add(1)?,
        compare_address: guard_address,
        // What enters behind the sum brings a destination of its own, which
        // the walk from the jump finds once that path is in the graph.
        protected_end: Some(made.address.checked_add(u64::from(made.size))?),
        evidence: JumpTableEvidence {
            encoding: "x86_64_rip_relative_i32".to_owned(),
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
            assumptions: assumptions((base, base_known), &bound, count, &way),
        },
    })
}

/// How the last write to the selector in `before` (the setup ahead of the
/// row load) bounds it. `and` with an immediate `2^k - 1` to its 32- or
/// 64-bit register admits exactly the mask plus one rows, from 2 to
/// `MAX_ROWS`, as `general::infer_masked` reads them. None when its last
/// write is a mask that bounds no table, or an instruction does not decode.
fn selector_bound(
    before: &[InstructionRecord],
    selector: Register,
    info: &mut InstructionInfoFactory,
) -> Option<Bound> {
    for record in before.iter().rev() {
        let instruction = decode_any(record)?;
        if !writes_any(info, &instruction, &[selector]) {
            continue;
        }
        let masked = matches!(
            instruction.code(),
            Code::And_rm32_imm8
                | Code::And_rm32_imm32
                | Code::And_EAX_imm32
                | Code::And_rm64_imm8
                | Code::And_rm64_imm32
                | Code::And_RAX_imm32
        ) && instruction.op0_kind() == OpKind::Register
            && instruction.op0_register().full_register() == selector;
        if !masked {
            // `and` of two registers is arithmetic, not a mask (Rust maps
            // the values of a niche to variant numbers with it).
            let mask = instruction.mnemonic() == Mnemonic::And
                && !matches!(instruction.op1_kind(), OpKind::Register | OpKind::Memory);
            return (!mask).then_some(Bound::Open);
        }
        // A sign-extended negative mask keeps the high bits: no bound. A
        // mask that is not all low bits leaves values with no row of their
        // own between its bits, which the switch cannot show.
        return usize::try_from(instruction.immediate(1))
            .ok()
            .filter(|mask| (1..MAX_ROWS).contains(mask) && (mask + 1).is_power_of_two())
            .map(|mask| Bound::Mask(mask + 1, instruction.ip()));
    }
    Some(Bound::Open)
}

/// What the guards on every way into `block` admit. A register is followed
/// over a call only where they prove nothing without that, as it takes the
/// calling convention for granted.
fn guards<'a>(
    graph: &'a FunctionGraph,
    block: &'a Block,
    (before, selector): (&[InstructionRecord], Register),
    info: &mut InstructionInfoFactory,
    pass: &mut Pass<'a>,
) -> Option<Guarded> {
    pass.forgot_kept = false;
    let calls = Calls::Forget;
    if let Some(guarded) = guarded_rows(graph, block, before, selector, calls, info, pass) {
        return Some(guarded);
    }
    if !pass.forgot_kept {
        return None;
    }
    let calls = Calls::KeepRegisters;
    let guarded = guarded_rows(graph, block, before, selector, calls, info, pass)?;
    (guarded.kept.is_empty() || !absolute::calls_go(graph, pass)?).then_some(guarded)
}

/// What ends a table whose number of rows nothing proves.
#[derive(Clone, Copy, PartialEq, Eq)]
enum End {
    /// The next data address the code names.
    Reference,
    /// A row that leads out of the function.
    Row,
}

/// How many whole rows fit between `table` and the next data address the code
/// names. None when those addresses are not known.
fn rows_to_next_data(image: &Image, (row, table): (Row, u64)) -> Option<usize> {
    let targets = image.lea_data_targets()?;
    let next = targets.get(targets.partition_point(|&target| target <= table));
    Some(next.map_or(usize::MAX, |next| {
        usize::try_from((next - table) / row.size() as u64).unwrap_or(usize::MAX)
    }))
}

/// The rows of the table at `table` when nothing proves their number: up to
/// the first that leads out of the function, or to the next data address the
/// code names. None without either end, with fewer than two rows, or where the
/// code may name the start of another table between them ([`Row::may_be_cut`]). The
/// graph has no say in it: a table is kept only while the graph it completes
/// still gives it the same rows.
fn open_rows(
    image: &Image,
    extent: &std::ops::Range<u64>,
    (row, table): (Row, u64),
) -> Option<(usize, End)> {
    let limit = rows_to_next_data(image, (row, table))?;
    let size = row.size();
    // In steps of what the image reads at once, up to where the segment ends.
    let mut bytes = Vec::new();
    while bytes.len() < MAX_OPEN_ROWS * size {
        let step = (MAX_OPEN_ROWS * size - bytes.len()).min(MAX_STATIC_TABLE_BYTES);
        let place = table.checked_add(bytes.len() as u64)?;
        match image.read_mapped_prefix(place, step) {
            Ok(part) => {
                let whole = part.bytes.len() == step;
                bytes.extend(part.bytes);
                if !whole {
                    break;
                }
            }
            Err(_) if !bytes.is_empty() => break,
            Err(_) => return None,
        }
    }
    let unwind = image.unwind_facts();
    let leads = |bytes: &[u8]| {
        row.target(table, bytes)
            .filter(|target| extent.contains(target) || unwind.in_fragment(*target))
    };
    // The index can be negative: `switch (x)` on -2 to 4 is a jump through
    // `[rax*8 + table + 16]`. A row of the function in front of the named
    // address can be a case that the rows behind it leave out.
    if let Row::Address = row
        && let Some(front) = table.checked_sub(size as u64)
        && image
            .read_mapped_prefix(front, size)
            .is_ok_and(|front| leads(&front.bytes).is_some())
    {
        return None;
    }
    let mut read = bytes.chunks_exact(size);
    let rows = read
        .by_ref()
        .take(limit)
        .take_while(|bytes| leads(bytes).is_some())
        .count();
    let end = if rows == limit {
        End::Reference
    } else if rows < bytes.len() / size {
        End::Row
    } else {
        return None;
    };
    // An address with the lowest index taken off it lies in front of its
    // table: rows of the function behind that end can be the real ones.
    let starts_later = matches!((row, end), (Row::Address, End::Row))
        && read.filter_map(leads).any(|target| target != extent.start);
    (rows >= 2 && !starts_later && !row.may_be_cut(image, table, rows)).then_some((rows, end))
}

/// The extent of the function at `entry` or, for a jump in a neighbour the
/// graph follows a tail jump into, of the function around `address`.
pub(crate) fn extent_around(
    image: &Image,
    entry: u64,
    address: u64,
) -> Option<std::ops::Range<u64>> {
    function_extent(image, entry)
        .filter(|extent| extent.contains(&address))
        .or_else(|| {
            let (&start, _) = image.function_extents().range(..=address).next_back()?;
            function_extent(image, start).filter(|extent| extent.contains(&address))
        })
}

/// The file offset and the `size` bytes of the rows at `table`, read in
/// steps of what the image reads at once.
fn read_rows(image: &Image, table: u64, size: usize) -> Option<(u64, Vec<u8>)> {
    let mut file_offset = None;
    let mut bytes = Vec::with_capacity(size);
    while bytes.len() < size {
        let step = (size - bytes.len()).min(MAX_STATIC_TABLE_BYTES);
        let done = bytes.len() as u64;
        let (at, part) = image
            .read_static_dispatch_table(table.checked_add(done)?, step)
            .ok()?;
        let start = *file_offset.get_or_insert(at);
        // One piece of the file, as the evidence names it.
        if at != start.checked_add(done)? || part.len() != step {
            return None;
        }
        bytes.extend(part);
    }
    Some((file_offset?, bytes))
}

#[path = "jump_table_absolute_rows.rs"]
mod absolute;
#[cfg(test)]
#[path = "jump_table_calls_forms.rs"]
mod calls_forms;
#[cfg(test)]
#[path = "jump_table_calls_tests.rs"]
mod calls_tests;
#[cfg(test)]
#[path = "jump_table_checked_rows_forms.rs"]
mod forms;
#[cfg(test)]
#[path = "jump_table_checked_rows_forms_tests.rs"]
mod forms_tests;
#[cfg(test)]
#[path = "jump_table_guard_copy_forms.rs"]
mod guard_copy_forms;
#[cfg(test)]
#[path = "jump_table_guard_copy_tests.rs"]
mod guard_copy_tests;
#[cfg(test)]
#[path = "jump_table_guarded_addresses_tests.rs"]
mod guarded_addresses_tests;
#[cfg(test)]
#[path = "jump_table_origin_forms.rs"]
mod origin_forms;
#[cfg(test)]
#[path = "jump_table_origin_tests.rs"]
mod origin_tests;
#[cfg(test)]
#[path = "jump_table_rounds_tests.rs"]
mod rounds_tests;

#[cfg(test)]
pub(super) mod tests {
    use super::Facts;
    use crate::analysis::{AnalysisProfile, FunctionGraph, Limits};
    use crate::image::Image;
    use crate::jump_table::JumpTableEvidence;
    use crate::jump_table::PeSwitchProfile;
    use crate::jump_table::unguarded::tests::rows_to;
    pub(super) use crate::jump_table::unguarded::tests::{
        CASES, RODATA, ROOMY, TEXT, analyzed, analyzed_within, build_elf, build_elf_of, image_of,
        masked_code, rows, targets,
    };

    /// An image whose function masks its selector with `and eax, 255` and
    /// jumps through 256 rows: one for each of `tails` jumps into functions
    /// of their own, the rest for a run of `nop` that ends in `last`. Also
    /// the address of the dispatch.
    fn tail_jump_cases(tails: usize, last: u8) -> (Vec<u8>, u64) {
        #[rustfmt::skip]
        let mut code = vec![
            0x89, 0xf8,                               // mov eax, edi
            0x25, 0xff, 0x00, 0x00, 0x00,             // and eax, 255
            0x48, 0x8d, 0x0d, 0xf2, 0x0f, 0x00, 0x00, // lea rcx, [rip + 0xff2]
            0x48, 0x63, 0x14, 0x81,                   // movsxd rdx, [rcx + rax*4]
            0x48, 0x01, 0xca,                         // add rdx, rcx
            0xff, 0xe2,                               // jmp rdx
        ];
        let jump = TEXT + code.len() as u64 - 2;
        let jumps = code.len();
        code.resize(jumps + tails * 5, 0);
        let run = TEXT + code.len() as u64;
        code.resize(code.len() + 100, 0x90);
        code.push(last);
        let mut functions = vec![(TEXT, code.len() as u64)];
        let mut cases = Vec::new();
        for tail in 0..tails {
            let at = jumps + tail * 5;
            let distance = i32::try_from(code.len() - (at + 5)).expect("a short jump");
            code[at] = 0xe9;
            code[at + 1..at + 5].copy_from_slice(&distance.to_le_bytes());
            cases.push(TEXT + at as u64);
            functions.push((TEXT + code.len() as u64, 4));
            code.extend([0x90, 0x90, 0x90, 0xc3]);
        }
        assert!(code.len() <= 0x1000, "the code reaches the rows");
        cases.resize(256, run);
        (build_elf_of(&code, &functions, &rows_to(&cases)), jump)
    }

    #[test]
    fn jumps_into_other_functions_hide_no_reason_to_refuse_a_table() -> anyhow::Result<()> {
        // A graph keeps 128 warnings, and each of these jumps is one. The
        // limits admit the function without the functions it jumps into.
        for tails in [127, 128, 129, 200] {
            let limits = Limits {
                max_instructions: tails + 150,
                max_blocks: 2000,
            };
            for (last, rows) in [(0xc3, Some(256)), (0x06, None)] {
                let (image, jump) = tail_jump_cases(tails, last);
                let (graph, table) =
                    analyzed_within(&image, jump, AnalysisProfile::Current, "tails", limits)?;
                assert_eq!(
                    table.map(|table| table.entries.len()),
                    rows,
                    "{tails} jumps, last byte {last:#x}: {:?}",
                    graph.warnings.last()
                );
            }
        }
        Ok(())
    }

    /// `elf` with 257 more executable segments of one MiB, more code than is
    /// read for the data addresses it names.
    fn with_unread_code(mut elf: Vec<u8>) -> Vec<u8> {
        const SIZE: u64 = 1 << 20;
        const SEGMENTS: u64 = 257;
        let mut headers = elf[64..64 + 2 * 56].to_vec();
        let offset = 0x1_0000_u64;
        elf.resize((offset + SIZE) as usize, 0x90);
        for segment in 0..SEGMENTS {
            headers.extend(1_u32.to_le_bytes());
            headers.extend(5_u32.to_le_bytes());
            let address = 0x1000_0000 + segment * SIZE;
            for value in [offset, address, address, SIZE, SIZE, 0x1000] {
                headers.extend(value.to_le_bytes());
            }
        }
        let at = elf.len() as u64;
        elf[32..40].copy_from_slice(&at.to_le_bytes());
        elf[56..58].copy_from_slice(&(2 + SEGMENTS as u16).to_le_bytes());
        elf.extend(headers);
        elf
    }

    /// A second `lea` names a row of an eight-row table: it does not shorten
    /// the rows the mask bounds, for the address can be one inside the table.
    /// It can as well begin the next table, so the switch with a case for
    /// each row is one of a partial function, as it is when the addresses the
    /// code names are not known. The address behind the last row says
    /// nothing against the rows.
    #[test]
    fn a_reference_into_the_rows_leaves_their_number_unproved() -> anyhow::Result<()> {
        use crate::decompile::{DecompilationStatus, pipeline};
        #[rustfmt::skip]
        let mut code = [
            0x89, 0xf8,                               // mov eax, edi
            0x83, 0xe0, 0x07,                         // and eax, 7
            0x48, 0x8d, 0x0d, 0xf4, 0x0f, 0x00, 0x00, // lea rcx, [0x402000]
            0x4c, 0x8d, 0x05, 0xf9, 0x0f, 0x00, 0x00, // lea r8, [0x40200c]
            0x48, 0x63, 0x04, 0x81,                   // movsxd rax, [rcx + rax*4]
            0x48, 0x01, 0xc8, 0xff, 0xe0,             // add rax, rcx; jmp rax
            0xb8, 1, 0, 0, 0, 0xc3, 0xb8, 2, 0, 0, 0, 0xc3,
            0xb8, 3, 0, 0, 0, 0xc3, 0xb8, 4, 0, 0, 0, 0xc3,
            0xb8, 5, 0, 0, 0, 0xc3, 0xb8, 6, 0, 0, 0, 0xc3,
            0xb8, 7, 0, 0, 0, 0xc3, 0xb8, 8, 0, 0, 0, 0xc3,
        ];
        let cases: [u64; 8] = std::array::from_fn(|i| 0x40_101c + i as u64 * 6);
        for (named, unread, proved) in [
            (1_u8, false, false),
            (3, false, false),
            (7, false, false),
            (8, false, true),
            (8, true, false),
        ] {
            let name = format!("row {named}, unread code {unread}");
            // The displacement of the second `lea`.
            code[15..17].copy_from_slice(&(0x0fed + u16::from(named) * 4).to_le_bytes());
            let mut image = build_elf(&code, code.len() as u64, &rows_to(&cases));
            if unread {
                image = with_unread_code(image);
            }
            let (graph, table) = analyzed(&image, 0x40_101a, AnalysisProfile::Current, &name)?;
            let table = table.expect("the table");
            assert_eq!(targets(&table), cases, "{name}");
            let document = pipeline::run(&graph, &pipeline::Context::current()).decompilation;
            let text = document.text();
            assert!(
                text.contains("switch (") && text.contains("case 7:"),
                "{name}: {text}"
            );
            let (status, assumptions) = if proved {
                (DecompilationStatus::Complete, vec![])
            } else {
                (
                    DecompilationStatus::Partial,
                    vec![super::MASK_ROWS.to_owned()],
                )
            };
            assert_eq!(table.assumptions, assumptions, "{name}");
            assert_eq!(document.status, status, "{name}: {text}");
        }
        Ok(())
    }

    /// Code of low optimization adds the row to the base's register and
    /// jumps through that one: the row load writes the index register.
    fn swapped_code(mask: [u8; 3]) -> Vec<u8> {
        let mut code = masked_code(mask);
        #[rustfmt::skip]
        code[5..21].copy_from_slice(&[
            0x48, 0x8d, 0x0d, 0xf4, 0x0f, 0x00, 0x00, // 0x401005 lea rcx, [rip + 0xff4]
            0x48, 0x63, 0x04, 0x81,                   // 0x40100c movsxd rax, [rcx + rax*4]
            0x48, 0x01, 0xc1,                         // 0x401010 add rcx, rax
            0xff, 0xe1,                               // 0x401013 jmp rcx
        ]);
        code
    }

    #[test]
    fn a_row_added_to_the_base_register_is_read() -> anyhow::Result<()> {
        let code = swapped_code([0x83, 0xe0, 0x03]);
        let image = build_elf(&code, code.len() as u64, &rows_to(&CASES));
        let (_, table) = analyzed(&image, 0x40_1013, AnalysisProfile::Current, "swapped")?;
        let table = table.expect("the table");
        assert_eq!(targets(&table), CASES);
        assert!(table.assumptions.is_empty(), "{:?}", table.assumptions);
        Ok(())
    }

    /// `movzx eax, al` in place of a mask: nothing bounds the rows.
    const NO_MASK: [u8; 3] = [0x0f, 0xb6, 0xc0];
    /// An address outside every function.
    const OUTSIDE: u64 = 0x50_0000;

    /// The register facts of `graph`, computed when they are asked for.
    pub(crate) fn facts_of<'a>(
        image: &'a Image,
        graph: &'a FunctionGraph,
    ) -> std::cell::LazyCell<Facts, impl FnOnce() -> Facts + 'a> {
        std::cell::LazyCell::new(|| Facts::compute(image, graph, false, PeSwitchProfile::Original))
    }

    /// An image with a table that no mask bounds, only its rows.
    pub(crate) fn open_elf_fixture() -> Vec<u8> {
        let code = masked_code(NO_MASK);
        let rows = rows_to(&[CASES[0], CASES[1], CASES[2], OUTSIDE]);
        build_elf(&code, code.len() as u64, &rows)
    }

    /// With no mask the table ends at its first row outside the function,
    /// and the evidence says that its size is taken for granted.
    #[test]
    fn a_table_no_mask_bounds_ends_at_a_row_outside_the_function() -> anyhow::Result<()> {
        let mut rows = CASES.to_vec();
        rows.extend([OUTSIDE, CASES[0]]);
        for (code, name) in [
            (masked_code(NO_MASK), "open"),
            (swapped_code(NO_MASK), "open-swapped"),
            // and eax, ecx; nop
            (masked_code([0x21, 0xc8, 0x90]), "open-registers"),
        ] {
            let image = build_elf(&code, code.len() as u64, &rows_to(&rows));
            let (_, table) = analyzed(&image, 0x40_1013, AnalysisProfile::Current, name)?;
            let table = table.expect("the table");
            assert_eq!(targets(&table), CASES, "{name}");
            assert_eq!(table.default_address, None);
            assert_eq!(table.assumptions, [super::OPEN_ROWS], "{name}");
        }
        Ok(())
    }

    /// Two tables of one function, the second right after the first: the
    /// first ends where the code refers to the second.
    #[test]
    fn a_table_no_mask_bounds_ends_at_the_next_referenced_address() -> anyhow::Result<()> {
        #[rustfmt::skip]
        let code = [
            0x85, 0xf6, 0x75, 0x14,                   // 0x401000 test esi, esi; jne 0x401018
            0x40, 0x0f, 0xb6, 0xc7,                   // 0x401004 movzx eax, dil
            0x48, 0x8d, 0x0d, 0xf1, 0x0f, 0x00, 0x00, // 0x401008 lea rcx, [0x402000]
            0x48, 0x63, 0x14, 0x81,                   // 0x40100f movsxd rdx, [rcx + rax*4]
            0x48, 0x01, 0xca, 0xff, 0xe2,             // 0x401013 add rdx, rcx; jmp rdx
            0x40, 0x0f, 0xb6, 0xc7,                   // 0x401018 movzx eax, dil
            0x48, 0x8d, 0x0d, 0xe5, 0x0f, 0x00, 0x00, // 0x40101c lea rcx, [0x402008]
            0x48, 0x63, 0x14, 0x81,                   // 0x401023 movsxd rdx, [rcx + rax*4]
            0x48, 0x01, 0xca, 0xff, 0xe2,             // 0x401027 add rdx, rcx; jmp rdx
            0xb8, 1, 0, 0, 0, 0xc3, 0xb8, 2, 0, 0, 0, 0xc3, // 0x40102c
            0xb8, 3, 0, 0, 0, 0xc3, 0xb8, 4, 0, 0, 0, 0xc3, // 0x401038
        ];
        let cases = [0x40_102c, 0x40_1032, 0x40_1038, 0x40_103e];
        // The rows of the second table are relative to 0x402008.
        let rows = rows_to(&[cases[0], cases[1], cases[2] - 8, cases[3] - 8, OUTSIDE]);
        let image = build_elf(&code, code.len() as u64, &rows);
        let (_, first) = analyzed(&image, 0x40_1016, AnalysisProfile::Current, "first")?;
        let (_, second) = analyzed(&image, 0x40_102a, AnalysisProfile::Current, "second")?;
        assert_eq!(targets(&first.expect("the first table")), cases[..2]);
        assert_eq!(targets(&second.expect("the second table")), cases[2..]);
        Ok(())
    }

    /// No table is read when nothing ends it, when one row is left, or when
    /// a row before its end leads into an instruction.
    #[test]
    fn a_table_no_mask_bounds_needs_an_end_and_whole_cases() -> anyhow::Result<()> {
        let code = masked_code(NO_MASK);
        for (rows, name) in [
            (CASES.to_vec(), "endless"),
            (vec![CASES[0], OUTSIDE], "single"),
            (vec![CASES[0], CASES[1], CASES[2] + 1, OUTSIDE], "into"),
        ] {
            let image = build_elf(&code, code.len() as u64, &rows_to(&rows));
            let (_, table) = analyzed(&image, 0x40_1013, AnalysisProfile::Current, name)?;
            assert!(table.is_none(), "{name}: {table:?}");
        }
        Ok(())
    }

    /// Such a dispatch is shown as a switch, and the function stays partial:
    /// that no other value reaches the jump is not proven.
    #[test]
    fn a_table_no_mask_bounds_is_a_switch_of_a_partial_function() -> anyhow::Result<()> {
        use crate::decompile::{DecompilationStatus, pipeline};
        for (code, name) in [
            (masked_code(NO_MASK), "text"),
            (swapped_code(NO_MASK), "text-swapped"),
        ] {
            let rows = rows_to(&[CASES[0], CASES[1], CASES[2], OUTSIDE]);
            let image = build_elf(&code, code.len() as u64, &rows);
            let (graph, _) = analyzed(&image, 0x40_1013, AnalysisProfile::Current, name)?;
            let document = pipeline::run(&graph, &pipeline::Context::current()).decompilation;
            let text = document.text();
            assert!(
                text.contains("switch (") && text.contains("case 2:") && !text.contains("case 3:"),
                "{name}: {text}"
            );
            assert_eq!(document.status, DecompilationStatus::Partial, "{text}");
        }
        Ok(())
    }

    /// `switch` on `edi` over [`GUARDED_CASES`], whose default makes `calls`
    /// calls through a register and then runs `end`.
    fn guarded_code(calls: usize, end: &[u8]) -> Vec<u8> {
        #[rustfmt::skip]
        let mut code = vec![
            0x83, 0xff, 0x03, 0x77, 0x2a,             // 0x401000 cmp edi, 3; ja 0x40102f
            0x89, 0xf8,                               // 0x401005 mov eax, edi
            0x48, 0x8d, 0x0d, 0xf2, 0x0f, 0x00, 0x00, // 0x401007 lea rcx, [rip + 0xff2]
            0x48, 0x63, 0x14, 0x81,                   // 0x40100e movsxd rdx, [rcx + rax*4]
            0x48, 0x01, 0xca, 0xff, 0xe2,             // 0x401012 add rdx, rcx; jmp rdx
            0xb8, 1, 0, 0, 0, 0xc3,                   // 0x401017 mov eax, 1; ret
            0xb8, 2, 0, 0, 0, 0xc3,                   // 0x40101d
            0xb8, 3, 0, 0, 0, 0xc3,                   // 0x401023
            0xb8, 4, 0, 0, 0, 0xc3,                   // 0x401029
        ];
        code.extend([0xff, 0xd6].repeat(calls)); // 0x40102f call rsi
        code.extend(end);
        code
    }

    const GUARDED_CASES: [u64; 4] = [0x40_1017, 0x40_101d, 0x40_1023, 0x40_1029];

    /// The table of [`guarded_code`], and whether the graph omits warnings.
    fn guarded(
        calls: usize,
        end: &[u8],
        profile: AnalysisProfile,
        name: &str,
    ) -> anyhow::Result<(Option<JumpTableEvidence>, bool)> {
        let code = guarded_code(calls, end);
        let image = build_elf(&code, code.len() as u64, &rows_to(&GUARDED_CASES));
        let (graph, table) = analyzed_within(&image, 0x40_1015, profile, name, ROOMY)?;
        let omitted = graph
            .warnings
            .iter()
            .any(|warning| warning.starts_with("additional warnings omitted"));
        Ok((table, omitted))
    }

    /// More unresolved indirect calls than the graph lists warnings leave the
    /// table alone, as a few do. Earlier sweeps keep the graphs without it.
    #[test]
    fn a_table_is_kept_in_a_function_of_many_indirect_calls() -> anyhow::Result<()> {
        const RET: [u8; 1] = [0xc3];
        let current = AnalysisProfile::Current;
        let earlier = AnalysisProfile::PreUnguardedTables;
        let of_024 = AnalysisProfile::PreOutputs025;
        let of_025 = AnalysisProfile::PreOutputs026;
        let of_026 = AnalysisProfile::PreOutputs027;
        for (calls, profile, kept, name) in [
            (20, current, true, "few-calls"),
            (20, earlier, true, "few-calls-earlier"),
            (20, of_024, true, "few-calls-024"),
            (20, of_025, true, "few-calls-025"),
            (20, of_026, true, "few-calls-026"),
            (200, current, true, "many-calls"),
            (200, earlier, false, "many-calls-earlier"),
            (200, of_024, false, "many-calls-024"),
            (200, of_025, false, "many-calls-025"),
            (200, of_026, false, "many-calls-026"),
        ] {
            let (table, omitted) = guarded(calls, &RET, profile, name)?;
            assert_eq!(omitted, calls == 200, "{name}");
            assert_eq!(
                table.as_ref().map(targets),
                kept.then(|| GUARDED_CASES.to_vec()),
                "{name}"
            );
        }
        Ok(())
    }

    /// A reason to refuse the table still counts when it comes after the
    /// last warning the graph has room for.
    #[test]
    fn a_reason_past_the_warning_limit_still_refuses_the_table() -> anyhow::Result<()> {
        // 0x06 is no instruction in 64-bit code.
        for (calls, name) in [(20, "few-calls-invalid"), (200, "many-calls-invalid")] {
            let (table, _) = guarded(calls, &[0x06], AnalysisProfile::Current, name)?;
            assert!(table.is_none(), "{name}: {table:?}");
        }
        Ok(())
    }

    /// The same for a table that only a mask bounds.
    #[test]
    fn a_masked_table_is_kept_in_a_function_of_many_indirect_calls() -> anyhow::Result<()> {
        let mut code = masked_code([0x83, 0xe0, 0x03]);
        // The last case calls through rax 200 times, then returns.
        code.truncate(0x27);
        code.extend([0xff, 0xd0].repeat(200));
        code.push(0xc3);
        let image = build_elf(&code, code.len() as u64, &rows_to(&CASES));
        let (graph, table) =
            analyzed_within(&image, 0x40_1013, AnalysisProfile::Current, "calls", ROOMY)?;
        assert!(
            graph
                .warnings
                .iter()
                .any(|warning| warning.starts_with("additional warnings omitted")),
            "{:?}",
            graph.warnings.len()
        );
        assert_eq!(targets(&table.expect("the table")), CASES);
        Ok(())
    }

    /// Two guards that lead to one dispatch, the second by a jump back to
    /// its setup, prove its rows: nothing is assumed, and the switch and the
    /// function are complete. With another bound at one of them, the higher
    /// one counts, and its rows must all lead to cases.
    #[test]
    fn a_guard_on_every_way_into_the_dispatch_proves_its_rows() -> anyhow::Result<()> {
        use crate::decompile::{DecompilationStatus, pipeline};
        #[rustfmt::skip]
        let code = |second: u8| [
            0x85, 0xf6, 0x75, 0x18,                   // 0x401000 test esi, esi; jne 0x40101c
            0x48, 0x83, 0xff, 0x03,                   // 0x401004 cmp rdi, 3
            0x77, 0x20,                               // 0x401008 ja 0x40102a
            0x48, 0x8d, 0x0d, 0xef, 0x0f, 0x00, 0x00, // 0x40100a lea rcx, [0x402000]
            0x48, 0x63, 0x14, 0xb9,                   // 0x401011 movsxd rdx, [rcx + rdi*4]
            0x48, 0x01, 0xca, 0xff, 0xe2,             // 0x401015 add rdx, rcx; jmp rdx
            0x90, 0x90,                               // 0x40101a
            0x48, 0x83, 0xc7, 0x01,                   // 0x40101c add rdi, 1
            0x48, 0x83, 0xff, second,                 // 0x401020 cmp rdi, second
            0x76, 0xe4,                               // 0x401024 jbe 0x40100a
            0x66, 0x90, 0x66, 0x90,                   // 0x401026
            0x31, 0xc0, 0xc3,                         // 0x40102a xor eax, eax; ret
            0xb8, 1, 0, 0, 0, 0xc3, 0xb8, 2, 0, 0, 0, 0xc3, // 0x40102d
            0xb8, 3, 0, 0, 0, 0xc3, 0xb8, 4, 0, 0, 0, 0xc3, // 0x401039
        ];
        let cases = [0x40_102d, 0x40_1033, 0x40_1039, 0x40_103f];
        for (second, found) in [(3, true), (2, true), (4, false)] {
            let code = code(second);
            let image = build_elf(&code, code.len() as u64, &rows_to(&cases));
            let name = format!("guards-{second}");
            let (graph, table) = analyzed(&image, 0x40_1018, AnalysisProfile::Current, &name)?;
            let Some(table) = table else {
                assert!(!found, "{second}");
                continue;
            };
            assert!(found, "{second}");
            assert_eq!(targets(&table), cases);
            assert!(table.assumptions.is_empty(), "{:?}", table.assumptions);
            let document = pipeline::run(&graph, &pipeline::Context::current()).decompilation;
            let text = document.text();
            assert!(
                text.contains("switch (") && text.contains("case 3:"),
                "{text}"
            );
            assert_eq!(document.status, DecompilationStatus::Complete, "{text}");
        }
        Ok(())
    }

    /// A guard on another register does not bound the rows. The table is
    /// then read only when other data the code names ends it, and a mask
    /// that admits more values than it has rows is treated the same.
    #[test]
    fn a_bound_that_does_not_fit_needs_the_next_data_to_end_the_table() -> anyhow::Result<()> {
        // cmp rsi, 3; ja 0x401033 before the setup of `masked_code`, and a
        // `lea r8` to 0x40200c in the first case.
        let form = |mask: [u8; 3], guard: bool, reference: bool| {
            #[rustfmt::skip]
            let mut code = vec![
                0x48, 0x83, 0xfe, 0x03, 0x77, 0x2d,       // 0x401000
                0x89, 0xf8, mask[0], mask[1], mask[2],    // 0x401006
                0x48, 0x8d, 0x0d, 0xee, 0x0f, 0x00, 0x00, // 0x40100b lea rcx, [0x402000]
                0x48, 0x63, 0x14, 0x81,                   // 0x401012
                0x48, 0x01, 0xca, 0xff, 0xe2,             // 0x401016
                0x4c, 0x8d, 0x05, 0xea, 0x0f, 0x00, 0x00, // 0x40101b lea r8, [0x40200c]
                0xc3,                                     // 0x401022
                0xb8, 2, 0, 0, 0, 0xc3,                   // 0x401023
                0xb8, 3, 0, 0, 0, 0xc3,                   // 0x401029
                0x90, 0x90, 0x90, 0x90, 0xc3,             // 0x40102f
            ];
            if !guard {
                code[4..6].copy_from_slice(&[0x66, 0x90]);
            }
            if !reference {
                code[0x1b..0x22].fill(0x90);
            }
            code
        };
        let cases = [0x40_101b, 0x40_1023, 0x40_1029];
        let rows = rows_to(&[cases[0], cases[1], cases[2], OUTSIDE, OUTSIDE]);
        for (mask, guard, reference, found) in [
            (NO_MASK, true, true, true),
            (NO_MASK, true, false, false),
            (NO_MASK, false, false, true),
            ([0x83, 0xe0, 0x03], false, true, true),
            ([0x83, 0xe0, 0x03], false, false, false),
        ] {
            let code = form(mask, guard, reference);
            let image = build_elf(&code, code.len() as u64, &rows);
            let name = format!("bound-{}-{guard}-{reference}", mask[0]);
            let (_, table) = analyzed(&image, 0x40_1019, AnalysisProfile::Current, &name)?;
            assert_eq!(table.is_some(), found, "{name}");
            if let Some(table) = table {
                assert_eq!(targets(&table), cases, "{name}");
                assert_eq!(table.assumptions, [super::OPEN_ROWS], "{name}");
            }
        }
        Ok(())
    }
}
