//! The two `switch` forms Borland C emits in 16-bit DOS code. Both keep
//! their table in the code segment and read it through `cs`:
//!
//! ```text
//! dense                          sparse
//!     cmp bx, N                      mov  cx, N
//!     ja  default                    mov  bx, V
//!     shl bx, 1                  L:  mov  ax, cs:[bx]
//!     jmp cs:[bx + T]                cmp  ax, selector
//!                                    je   D
//! (or `jbe` over a                   add  bx, 2
//!  `jmp default`)                    loop L
//!                                    jmp  default
//!                                D:  jmp  cs:[bx + 2*N]
//! ```
//!
//! A dense table holds `N + 1` target offsets at `cs:T`. A sparse one holds
//! `N` case values at `cs:V` and then their `N` target offsets.
//!
//! The code itself gives the length of either table; it is never guessed. A
//! jump of any other form, and one whose table or targets leave its code
//! segment, stays unresolved.

use std::ops::Range;

use crate::analysis::{Block, FunctionGraph, InstructionRecord};
use crate::image::Image;
use crate::jump_table::{Dispatch, IndexRemapEvidence, JumpTableEntry, JumpTableEvidence};

/// The encoding name of a dense switch in the evidence.
pub(crate) const DENSE_ENCODING: &str = "x86_16_cs_offset_u16";

/// The encoding name of a sparse switch in the evidence. Its
/// `index_remap` holds the case values, two bytes for each row.
pub(crate) const SPARSE_ENCODING: &str = "x86_16_cs_searched_offset_u16";

/// Whether evidence with this encoding name comes from this module.
pub(crate) fn is_encoding(encoding: &str) -> bool {
    matches!(encoding, DENSE_ENCODING | SPARSE_ENCODING)
}

/// Largest table this recovery reads.
const MAX_ENTRIES: u16 = 512;

/// Bytes read before the jump. The longest form (the sparse one with a
/// 16-bit frame offset and a near default jump) takes 24.
const MAX_SETUP_BYTES: u64 = 32;

/// `shl bx, 1`.
const DOUBLE_BX: [u8; 2] = [0xd1, 0xe3];

/// `mov ax, cs:[bx]`.
const LOAD_CASE_VALUE: [u8; 3] = [0x2e, 0x8b, 0x07];

/// `add bx, 2`.
const NEXT_CASE_VALUE: [u8; 3] = [0x83, 0xc3, 0x02];

/// The search loop of a sparse switch.
struct Search {
    /// Address of `mov cx, N`, which `mov bx, V` follows.
    setup: u64,
    /// Address of `mov ax, cs:[bx]`, the head of the loop.
    head: u64,
    /// Address of `add bx, 2`.
    advance: u64,
    /// Address of the case values.
    values: u64,
}

/// A switch read from the bytes that end in its jump.
struct Form {
    /// Address of the comparison before the guard.
    compare: u64,
    /// Address of the conditional branch that admits the dispatch.
    guard: u64,
    /// The first instruction that only an admitted selector reaches.
    protected_start: u64,
    /// Where the switch goes when no case matches.
    default: u64,
    /// Address of the first target offset.
    table: u64,
    /// Rows in the table, from 1 to [`MAX_ENTRIES`].
    count: u16,
    /// The search loop of a sparse switch; `None` for a dense one.
    search: Option<Search>,
}

/// A resolved switch: its form and the rows of its table.
struct Switch {
    /// What the code before the jump says.
    form: Form,
    /// The rows, one for each case.
    entries: Vec<JumpTableEntry>,
}

/// The bytes before a jump, read from their end.
struct Setup<'a> {
    /// Bytes not taken yet.
    bytes: &'a [u8],
    /// The address after `bytes`.
    end: u64,
}

impl Setup<'_> {
    /// Take the last `N` bytes.
    fn take<const N: usize>(&mut self) -> Option<[u8; N]> {
        let (rest, taken) = self.bytes.split_last_chunk::<N>()?;
        self.bytes = rest;
        self.end -= N as u64;

        Some(*taken)
    }

    /// Take the last bytes when they are `expected`.
    fn take_exact<const N: usize>(&mut self, expected: [u8; N]) -> Option<()> {
        self.ends_with(&expected).then(|| self.take::<N>())?;

        Some(())
    }

    /// Whether the bytes not taken yet end in `expected`.
    fn ends_with(&self, expected: &[u8]) -> bool {
        self.bytes.ends_with(expected)
    }
}

/// The address `offset` has in the 64 KiB window of `address`.
fn in_window(address: u64, offset: u16) -> u64 {
    (address & !0xffff) | u64::from(offset)
}

/// The target of a branch that ends at `end`, in its window.
fn relative(end: u64, displacement: i16) -> u64 {
    in_window(end, (end as u16).wrapping_add_signed(displacement))
}

/// Take `jmp rel16` or `jmp rel8` and return its target. `is_near` tells
/// which one the code before it skips.
fn take_jump(setup: &mut Setup<'_>, is_near: bool) -> Option<u64> {
    let end = setup.end;
    if is_near {
        let [0xe9, low, high] = setup.take()? else {
            return None;
        };
        Some(relative(end, i16::from_le_bytes([low, high])))
    } else {
        let [0xeb, displacement] = setup.take()? else {
            return None;
        };
        Some(relative(end, i16::from(displacement as i8)))
    }
}

/// Read a dense switch backwards from its jump. `table` is the operand of
/// the jump.
fn dense(mut setup: Setup<'_>, table: u16) -> Option<Form> {
    setup.take_exact(DOUBLE_BX)?;
    let protected_start = setup.end;

    let default = if let [.., 0x76, 0x03, 0xe9, _, _] = setup.bytes {
        take_jump(&mut setup, true)?
    } else if let [.., 0x76, 0x02, 0xeb, _] = setup.bytes {
        take_jump(&mut setup, false)?
    } else if let [.., 0x76, 0x03, 0xeb, _, 0x90] = setup.bytes {
        // A near jump the assembler shortened, padded with a nop.
        setup.take::<1>()?;
        take_jump(&mut setup, false)?
    } else {
        let &[.., 0x77, displacement] = setup.bytes else {
            return None;
        };
        relative(setup.end, i16::from(displacement as i8))
    };
    setup.take::<2>()?;
    let guard = setup.end;

    let highest = if let [.., 0x81, 0xfb, low, high] = *setup.bytes {
        setup.take::<4>()?;
        u16::from_le_bytes([low, high])
    } else {
        let [0x83, 0xfb, highest @ 0..=0x7f] = setup.take()? else {
            return None;
        };
        u16::from(highest)
    };

    Some(Form {
        compare: setup.end,
        guard,
        protected_start,
        default,
        table: in_window(guard, table),
        count: highest.checked_add(1)?,
        search: None,
    })
}

/// Read a sparse switch backwards from its jump. `distance` is the operand
/// of the jump: how far the targets lie after the case values.
fn sparse(mut setup: Setup<'_>, distance: u16) -> Option<Form> {
    let jump = setup.end;
    let is_near = matches!(setup.bytes, [.., 0xe2, _, 0xe9, _, _]);
    let default = take_jump(&mut setup, is_near)?;

    let loop_end = setup.end;
    let [0xe2, back] = setup.take()? else {
        return None;
    };
    let head = relative(loop_end, i16::from(back as i8));
    setup.take_exact(NEXT_CASE_VALUE)?;
    let advance = setup.end;
    let [0x74, forward] = setup.take()? else {
        return None;
    };
    if relative(advance, i16::from(forward as i8)) != jump {
        return None;
    }

    let guard = setup.end;
    take_selector_compare(&mut setup)?;
    let compare = setup.end;
    setup.take_exact(LOAD_CASE_VALUE)?;
    if setup.end != head {
        return None;
    }

    let [0xb9, count_low, count_high, 0xbb, values_low, values_high] = setup.take()? else {
        return None;
    };
    let count = u16::from_le_bytes([count_low, count_high]);
    if count.checked_mul(2)? != distance {
        return None;
    }
    let values = u16::from_le_bytes([values_low, values_high]);

    Some(Form {
        compare,
        guard,
        protected_start: jump,
        default,
        table: in_window(jump, values.checked_add(distance)?),
        count,
        search: Some(Search {
            setup: setup.end,
            head,
            advance,
            values: in_window(jump, values),
        }),
    })
}

/// Take `cmp ax, selector`, where the selector is a frame slot, a fixed
/// address or a register the loop does not change.
fn take_selector_compare(setup: &mut Setup<'_>) -> Option<()> {
    // [bp + disp16] and [disp16]
    if matches!(setup.bytes, [.., 0x3b, 0x86 | 0x06, _, _]) {
        setup.take::<4>()?;
        return Some(());
    }
    // [bp + disp8]
    if matches!(setup.bytes, [.., 0x3b, 0x46, _]) {
        setup.take::<3>()?;
        return Some(());
    }
    // dx, bp, si or di: not ax, bx or cx, which the loop writes, nor sp.
    let [0x3b, 0xc2 | 0xc5..=0xc7] = setup.take()? else {
        return None;
    };

    Some(())
}

/// The addresses of the code segment that holds `address` and is stored in
/// the file.
fn code_segment(image: &Image, address: u64) -> Option<Range<u64>> {
    image
        .info
        .segments
        .iter()
        .filter(|segment| segment.executable)
        .map(|segment| segment.address..segment.address + segment.file_size)
        .find(|range| range.contains(&address))
}

/// Read the form of the switch that jumps at `jump`.
fn read_form(image: &Image, segment: &Range<u64>, jump: u64) -> Option<(Form, u64)> {
    let start = jump.saturating_sub(MAX_SETUP_BYTES).max(segment.start);
    let code = image
        .read_code(start, usize::try_from(jump - start).ok()? + 5)
        .ok()?;
    let (before, instruction) = code.split_at_checked(usize::try_from(jump - start).ok()?)?;
    let setup = || Setup {
        bytes: before,
        end: jump,
    };

    match *instruction {
        [0x2e, 0xff, 0xa7, low, high, ..] => {
            let operand = u16::from_le_bytes([low, high]);
            let form = dense(setup(), operand).or_else(|| sparse(setup(), operand))?;
            Some((form, jump + 5))
        }
        [0x2e, 0xff, 0x67, operand @ 0..=0x7f, ..] => {
            Some((sparse(setup(), u16::from(operand))?, jump + 4))
        }
        _ => None,
    }
}

/// Read the switch that jumps at `jump`: its form, and every row of its
/// table. The table and each target must lie in the jump's code segment.
fn read_switch(image: &Image, jump: u64) -> Option<Switch> {
    let segment = code_segment(image, jump)?;
    let (form, end) = read_form(image, &segment, jump)?;
    if !(1..=MAX_ENTRIES).contains(&form.count) || !segment.contains(&form.default) {
        return None;
    }

    let size = u64::from(form.count) * 2;
    if form.table < segment.start || form.table + size > segment.end {
        return None;
    }
    let rows = image
        .read_mapped_bytes(form.table, usize::try_from(size).ok()?)
        .ok()?;
    let entries = rows
        .bytes
        .as_chunks::<2>()
        .0
        .iter()
        .zip(0_u32..)
        .map(|(row, index)| {
            let target_address = in_window(jump, u16::from_le_bytes([row[0], row[1]]));
            let is_valid =
                segment.contains(&target_address) && !(form.compare..end).contains(&target_address);
            is_valid.then(|| JumpTableEntry {
                index,
                entry_address: form.table + u64::from(index) * 2,
                file_offset: rows.file_offset + u64::from(index) * 2,
                bytes: crate::analysis::hex(row),
                target_address,
            })
        })
        .collect::<Option<Vec<_>>>()?;

    Some(Switch { form, entries })
}

/// The destinations of the switch that jumps at `jump`, for function
/// discovery. `is_decoded` tells whether an instruction is known to start at
/// an address; the comparison must be one.
pub(crate) fn targets(
    image: &Image,
    jump: u64,
    is_decoded: impl Fn(u64) -> bool,
) -> Option<Vec<u64>> {
    if image.info.format != crate::mz::FORMAT {
        return None;
    }
    let switch = read_switch(image, jump)?;

    is_decoded(switch.form.compare).then(|| {
        switch
            .entries
            .iter()
            .map(|entry| entry.target_address)
            .collect()
    })
}

/// Every switch of the function whose blocks agree with its form.
pub(crate) fn infer_all(image: &Image, graph: &FunctionGraph) -> Vec<Dispatch> {
    graph
        .blocks
        .iter()
        .filter_map(|block| block.instructions.last())
        .filter(|record| record.flow == "indirect_branch")
        .filter_map(|jump| infer(image, graph, jump))
        .collect()
}

/// The switch that jumps at `jump`, as table evidence.
fn infer(image: &Image, graph: &FunctionGraph, jump: &InstructionRecord) -> Option<Dispatch> {
    let Switch { form, entries } = read_switch(image, jump.address)?;
    if !is_guarded(graph, &form) {
        return None;
    }

    let index_remap = match &form.search {
        Some(search) => Some(case_values(image, search, form.count)?),
        None => None,
    };
    let encoding = if form.search.is_some() {
        SPARSE_ENCODING
    } else {
        DENSE_ENCODING
    };

    Some(Dispatch {
        jump_address: jump.address,
        protected_start: form.protected_start,
        compare_address: form.guard,
        evidence: JumpTableEvidence {
            encoding: encoding.to_owned(),
            selector: "bx".to_owned(),
            guard_address: form.guard,
            alternate_guard_address: None,
            reentry_guards: Vec::new(),
            default_address: Some(form.default),
            table_address: form.table,
            table_file_offset: entries.first()?.file_offset,
            target_base: Some(jump.address & !0xffff),
            index_remap,
            selector_proof: None,
            entries,
            assumptions: Vec::new(),
        },
    })
}

/// The case values of a sparse switch.
fn case_values(image: &Image, search: &Search, count: u16) -> Option<IndexRemapEvidence> {
    let values = image
        .read_mapped_bytes(search.values, usize::from(count) * 2)
        .ok()?;

    Some(IndexRemapEvidence {
        address: search.values,
        file_offset: values.file_offset,
        bytes: crate::analysis::hex(&values.bytes),
    })
}

/// Whether the comparison always runs right before the guard, and whether
/// nothing but its own setup enters the search loop of a sparse switch.
fn is_guarded(graph: &FunctionGraph, form: &Form) -> bool {
    let compares = graph.blocks.iter().any(|block| {
        matches!(block.instructions.as_slice(), [.., compare, guard]
            if compare.address == form.compare && guard.address == form.guard)
    });

    compares
        && form
            .search
            .as_ref()
            .is_none_or(|search| is_closed_loop(graph, search, form.guard))
}

/// Whether the loop is entered only from `mov cx, N; mov bx, V`, so that `bx`
/// points at a case value and at most `N` values are tried.
fn is_closed_loop(graph: &FunctionGraph, search: &Search, guard: u64) -> bool {
    let predecessors = |address: u64| {
        graph
            .blocks
            .iter()
            .filter(move |block| block.successors.contains(&address))
    };
    let sets_up = |block: &Block| {
        matches!(block.instructions.as_slice(), [.., count, values]
            if count.address == search.setup && values.address == search.setup + 3)
    };
    let starts_at = |block: &Block, address: u64| block.start == address;

    predecessors(search.head).any(sets_up)
        && predecessors(search.head).all(|block| sets_up(block) || starts_at(block, search.advance))
        && predecessors(search.advance).all(|block| {
            starts_at(block, search.head)
                && block
                    .instructions
                    .last()
                    .is_some_and(|record| record.address == guard)
        })
}

#[cfg(test)]
#[path = "jump_table_x86_16_tests.rs"]
mod tests;
