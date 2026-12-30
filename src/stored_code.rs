//! Whether a function's own addresses are stored in the image's data.
//!
//! A jump through a table of pointers behind a teardown of the frame is a
//! call of another function when its rows are functions, and the dispatch of a
//! switch when they are cases of the function itself. A compiler that moves
//! the setup of the frame into one path leaves such a teardown in front of a
//! switch too. The rows tell the two apart, and a case can be a row only when
//! its address is stored somewhere in the image: a table the loader fills
//! holds an address the image's relocations name.

use std::cell::Cell;
use std::ops::Range;

use iced_x86::{Decoder, DecoderOptions, FlowControl, Instruction, Mnemonic, OpKind, Register};

use crate::address_ranges::AddressRanges;
use crate::analysis::{Block, FunctionGraph};
use crate::image::{Image, Segment};
use crate::jump_table::decode_any;
use crate::unwind_fragments::{FrameRule, frame_rules};

/// Prefix of the warning that says a function's own addresses are stored
/// nowhere. A graph without it proves nothing.
pub const NO_STORED_CASE_WARNING_PREFIX: &str = "no address stored in data: ";

/// Prefix of the warning that names a table of functions in the image's data.
/// The first address of the table and the one behind it follow.
pub const FUNCTION_TABLE_WARNING_PREFIX: &str = "table of functions in data: ";

/// Rows of a table of functions at most.
const MAX_FUNCTION_ROWS: u64 = 1 << 16;

/// Code addresses kept, and relocations read, at most.
const MAX_POINTERS: u64 = 4_000_000;

/// Bytes read at most, counted for each segment that maps them.
const MAX_SCANNED_DATA: u64 = 1 << 28;

/// Steps [`part_may_be_jumped_to`] takes for one image at most: bytes of unwind
/// data and of code read, and addresses looked at. Folded parts share their
/// addresses and their code, and a file can declare any number of them.
const MAX_PART_WORK: u64 = 1 << 26;

/// The addresses of code the image's data holds.
pub(crate) struct StoredCode {
    /// Sorted, each once.
    addresses: Vec<u64>,
    /// One of them lies in a compiler-split part of some function and can be
    /// where a jump with the stack pointer as at entry leads
    /// ([`may_be_jumped_to`]). Which function the part belongs to is not
    /// recorded.
    in_part: bool,
}

impl StoredCode {
    fn any_in(&self, range: Range<u64>) -> bool {
        let first = self
            .addresses
            .partition_point(|&address| address < range.start);
        self.addresses
            .get(first)
            .is_some_and(|&address| address < range.end)
    }

    /// [`Self::any_in`] without the address `entry`.
    fn any_in_but(&self, range: &Range<u64>, entry: u64) -> bool {
        self.any_in(range.start..range.end.min(entry))
            || self.any_in(range.start.max(entry.saturating_add(1))..range.end)
    }
}

/// See [`Image::stored_code`]. In a file that is loaded where it was linked,
/// the eight bytes at every address of every segment: a linker may put the
/// constants beside the code, and nothing makes a table aligned. In one the
/// loader moves, the addresses its relocations store; a word that no
/// relocation names holds none.
pub(crate) fn stored_code(image: &Image) -> Option<StoredCode> {
    scan(image, MAX_SCANNED_DATA)
}

/// [`stored_code`] of an image with at most `left` bytes in its segments.
pub(crate) fn scan(image: &Image, mut left: u64) -> Option<StoredCode> {
    if image.info.format != "elf" || image.info.architecture != "x86_64" {
        return None;
    }
    let code = loaded(image, |segment| segment.executable);
    if code.size() == 0 {
        return None;
    }
    let mut addresses = Vec::new();
    let mut store = |address: u64| {
        if !code.contains(address) {
            return Some(());
        }
        if addresses.len() as u64 == MAX_POINTERS {
            return None;
        }
        addresses.push(address);
        Some(())
    };
    if image.elf_loads_where_linked()? {
        each_word(image, &mut left, |_, word| store(word))?;
    }
    for address in image.elf_loader_addresses(MAX_POINTERS)? {
        store(address)?;
    }
    addresses.sort_unstable();
    addresses.dedup();
    let mut stored = StoredCode {
        addresses,
        in_part: false,
    };
    stored.in_part = part_may_be_jumped_to(image, &stored.addresses, &Work::new(MAX_PART_WORK));
    Some(stored)
}

/// Gives `word` the eight bytes at every address of every segment of a file
/// that is loaded where it was linked, at most `left` bytes of it.
fn each_word(
    image: &Image,
    left: &mut u64,
    mut word: impl FnMut(u64, u64) -> Option<()>,
) -> Option<()> {
    /// Largest read of a data scan.
    const READ_BYTES: usize = 64 * 1024;
    let mut buffer = vec![0; READ_BYTES];
    for (index, segment) in image.info.segments.iter().enumerate() {
        if !segment.readable && !segment.executable {
            continue;
        }
        let size = segment.file_size.min(segment.memory_size);
        *left = left.checked_sub(size)?;
        let mut delta = 0;
        while size.saturating_sub(delta) >= 8 {
            let at = segment.address.checked_add(delta)?;
            let read;
            let bytes = if segment.executable {
                let want = usize::try_from(size - delta)
                    .unwrap_or(READ_BYTES)
                    .min(READ_BYTES);
                image.read_code_into(at, &mut buffer[..want]).ok()?
            } else {
                read = image.read_data_chunk(index, delta, READ_BYTES).ok()?;
                &read[..]
            };
            let words = bytes.windows(8);
            if words.len() == 0 {
                return None;
            }
            delta += words.len() as u64;
            for (place, bytes) in (at..).zip(words) {
                word(place, u64::from_le_bytes(bytes.try_into().ok()?))?;
            }
        }
    }
    Some(())
}

/// The steps left for all parts of an image.
struct Work(Cell<u64>);

impl Work {
    fn new(steps: u64) -> Self {
        Self(Cell::new(steps))
    }

    /// Takes `steps`, or none and says so when fewer are left.
    fn spend(&self, steps: usize) -> Option<()> {
        self.0.set(self.0.get().checked_sub(steps as u64)?);
        Some(())
    }
}

/// Whether one of `addresses`, which are sorted, lies in a compiler-split part
/// of a function and can be a case of a jump that has the stack pointer as at
/// its function's entry. Only such a jump is asked about: the decompiler takes
/// no other for a tail call. The unwind table says for each address of a part
/// how far above the stack pointer the caller's lies. Where a frame is set up
/// there, a jump without one would lose the return address, so what is stored
/// is a case of another jump, or no address at all. This needs no answer to
/// whose part it is.
///
/// The psABI asks for tables that hold at every instruction (System V x86-64,
/// "Stack Unwind Algorithm"), and compilers write such ones by default. One
/// that is exact at calls only (`-fno-asynchronous-unwind-tables` with
/// exceptions) still says at the start of a part which frame is set up there,
/// and a row leads to a block, not into the middle of a prologue or epilogue.
///
/// The rules are read again here: [`crate::unwind_fragments::UnwindFacts`]
/// keeps only what they say at the start of a part. Without `work` left, the
/// answer is the one that proves nothing.
fn part_may_be_jumped_to(image: &Image, addresses: &[u64], work: &Work) -> bool {
    let within = |start: u64, end: u64| {
        let first = addresses.partition_point(|&address| address < start);
        let behind = addresses.partition_point(|&address| address < end);
        &addresses[first..behind.max(first)]
    };
    let fragments = &image.unwind_facts().fragments;
    let mut held = fragments
        .iter()
        .map(|(&start, &end)| (start, within(start, end)))
        .filter(|(_, held)| !held.is_empty())
        .peekable();
    if held.peek().is_none() {
        return false;
    }
    let Ok(rows) = image.unwind_index_rows() else {
        return true;
    };
    let read = |address, limit| {
        work.spend(limit)?;
        let read = image.read_mapped_prefix(address, limit);
        read.ok().map(|mapped| mapped.bytes)
    };
    held.any(|(start, held)| {
        // Folded parts share a start, and each has an FDE.
        let first = rows.partition_point(|&(row, _)| row < start);
        let mut rows = rows[first..].iter().take_while(|&&(row, _)| row == start);
        rows.any(|&row| {
            frame_rules(row, read)
                .and_then(|rules| any_may_be_jumped_to(image, &rules, held, work))
                .unwrap_or(true)
        })
    })
}

/// Whether a jump with the stack pointer as at entry can lead to one of
/// `addresses`, which are sorted and which the FDE with `rules` covers. None
/// without `work` left.
fn any_may_be_jumped_to(
    image: &Image,
    rules: &[(u64, FrameRule)],
    mut addresses: &[u64],
    work: &Work,
) -> Option<bool> {
    for (index, &(from, rule)) in rules.iter().enumerate() {
        let here = rules.get(index + 1).map_or(addresses.len(), |&(next, _)| {
            addresses.partition_point(|&address| address < next)
        });
        let (here, behind) = addresses.split_at(here);
        addresses = behind;
        let possible = match rule {
            _ if here.is_empty() => false,
            // No function has code among the stubs of a linker.
            FrameRule::Framed | FrameRule::Stub => false,
            FrameRule::Unknown => true,
            // Behind the last `pop` of a part is the jump or the return that
            // leaves it. A rule starts between two instructions, and a case
            // where one starts.
            FrameRule::Entry => any_may_start_an_instruction(image, from, here, work)?,
        };
        if possible {
            return Some(true);
        }
    }
    Some(false)
}

/// Whether an instruction may start at one of `addresses`, which are sorted,
/// when one starts at `from` in front of them. None without `work` left.
fn any_may_start_an_instruction(
    image: &Image,
    from: u64,
    addresses: &[u64],
    work: &Work,
) -> Option<bool> {
    /// Code read behind `from` at most.
    const MAX_CODE: usize = 4096;
    work.spend(MAX_CODE.saturating_add(addresses.len()))?;
    let mut code = [0; MAX_CODE];
    let Ok(code) = image.read_code_into(from, &mut code) else {
        return Some(true);
    };
    let mut decoder = Decoder::with_ip(64, code, from, DecoderOptions::NONE);
    Some(addresses.iter().any(|&address| {
        while decoder.ip() < address && decoder.can_decode() {
            if decoder.decode().is_invalid() {
                return true;
            }
        }
        decoder.ip() <= address
    }))
}

/// The addresses at which the segments `which` picks are loaded.
fn loaded(image: &Image, which: impl Fn(&Segment) -> bool) -> AddressRanges {
    let segments = image.info.segments.iter().filter(|segment| which(segment));
    let ranges = segments
        .map(|segment| segment.address..segment.address.saturating_add(segment.memory_size));
    AddressRanges::new(ranges.collect())
}

/// Whether the jump that ends `block` follows a teardown of the frame in
/// it: an instruction that raises the stack pointer. With the stack pointer
/// back where the function received it, such a jump can leave the function.
/// It need not: a compiler that sets the frame up on one path only, around a
/// call, tears it down in front of a switch whose cases need none.
fn follows_teardown(block: &Block) -> bool {
    block.instructions.iter().any(|record| {
        decode_any(record).is_some_and(|instruction| match instruction.mnemonic() {
            Mnemonic::Pop | Mnemonic::Leave => true,
            Mnemonic::Add | Mnemonic::Lea | Mnemonic::Mov => {
                instruction.op0_kind() == OpKind::Register
                    && instruction.op0_register() == Register::RSP
            }
            _ => false,
        })
    })
}

/// The x86-64 indirect jumps of `graph` without a jump table that follow a
/// teardown of the frame in their block, by address.
pub(crate) fn teardown_jumps(graph: &FunctionGraph) -> Vec<u64> {
    jumps_without_table(graph, true)
}

/// The x86-64 indirect jumps of `graph` without a jump table that follow a
/// teardown of the frame in their block, or those that do not.
fn jumps_without_table(graph: &FunctionGraph, teardown: bool) -> Vec<u64> {
    if graph.architecture != "x86_64" {
        return Vec::new();
    }
    let jumps = graph.blocks.iter().filter_map(|block| {
        let jump = block.instructions.last()?;
        (jump.flow == "indirect_branch"
            && jump.jump_table.is_none()
            && follows_teardown(block) == teardown)
            .then_some(jump.address)
    });
    jumps.collect()
}

/// The warning for a graph with a jump behind a teardown that has no table,
/// when no row of a table can be a case of it.
pub(crate) fn no_stored_case(image: &Image, graph: &FunctionGraph) -> Option<String> {
    data_without_cases(image, graph, &teardown_jumps(graph))?;
    Some(format!(
        "{NO_STORED_CASE_WARNING_PREFIX}none inside the function at 0x{:x} is one that a jump \
         with the stack pointer as at entry can lead to, so a table of pointers holds no case of \
         such a jump",
        graph.entry
    ))
}

/// The addresses in the image that the code of `graph` names, when no row of
/// a table there can be a case `jumps` lead to: none of the function's
/// addresses but its entry is stored in the image's data, and none is taken
/// by its own code, which could store it at run time. None without `jumps`,
/// and when the code names no such address.
fn data_without_cases(image: &Image, graph: &FunctionGraph, jumps: &[u64]) -> Option<Vec<u64>> {
    if jumps.is_empty() {
        return None;
    }
    let mut own = vec![crate::jump_table::extent_around(
        image,
        graph.entry,
        graph.entry,
    )?];
    for &jump in jumps {
        if !own.iter().any(|range| range.contains(&jump)) {
            own.push(crate::jump_table::extent_around(image, graph.entry, jump)?);
        }
    }
    let own = AddressRanges::new(own);
    let names_own = |address: u64| address != graph.entry && own.contains(address);
    let data = loaded(image, |_| true);
    let mut named = Vec::new();
    for record in graph.blocks.iter().flat_map(|block| &block.instructions) {
        let instruction = crate::jump_table::decode_any(record)?;
        for address in named_addresses(&instruction).into_iter().flatten() {
            if names_own(address) {
                return None;
            }
            if data.contains(address) {
                named.push(address);
            }
        }
    }
    // Without a table in the image, no case is a row of one.
    if named.is_empty() {
        return None;
    }
    let stored = image.stored_code()?;
    let held = stored.in_part
        || own
            .iter()
            .any(|range| stored.any_in_but(range, graph.entry))
        || graph.blocks.iter().any(|block| {
            let end = block.instructions.last().map_or(block.start, |record| {
                record.address.saturating_add(u64::from(record.size))
            });
            stored.any_in_but(&(block.start..end), graph.entry)
        });
    (!held).then_some(named)
}

/// The warnings that name the tables of functions a jump without a teardown
/// in front of it may go through.
///
/// That no address inside the function is stored or taken
/// ([`data_without_cases`]) is what proves that such a jump is no switch, also
/// when the program writes the table. A function without a frame has the
/// stack pointer as at entry in front of its switch too, so more is asked for
/// here than behind a teardown: the table is a data object the symbol table
/// gives a size, or rows that follow each other where no object is ([`runs`]),
/// and each of its rows is the start of a function. Whether the
/// memory is writable says nothing: the table of a computed `goto` is in
/// writable data when the program changes it, and a constant table of
/// functions is in read-only data. The entry is no case that counts: a jump
/// there with the stack as at entry does what a call of the function does.
///
/// Taken as given is that the address the code names lies in the table it
/// reads. A compiler that takes the lowest index of a switch off that address
/// can name one in front of the table, and a table of functions may be there.
/// The jump is then taken for a call only when no case is stored that is known
/// to be one, which leaves cases in a part without a frame that nothing marks.
///
/// The rows are evidence, not the callees: a writable table can hold other
/// functions at run time.
pub(crate) fn function_tables(image: &Image, graph: &FunctionGraph) -> Vec<String> {
    tables_of_functions(image, graph)
        .unwrap_or_default()
        .iter()
        .map(|table| {
            format!(
                "{FUNCTION_TABLE_WARNING_PREFIX}0x{:x} to 0x{:x}, each row there starts a function \
                 and none is a case of a jump here with the stack pointer as at entry",
                table.start, table.end
            )
        })
        .collect()
}

fn tables_of_functions(image: &Image, graph: &FunctionGraph) -> Option<Vec<Range<u64>>> {
    let jumps = jumps_without_table(graph, false);
    let reads_row = |record| {
        decode_any(record).is_some_and(|instruction| {
            instruction.memory_index_scale() == 8 && instruction.memory_index() != Register::None
        })
    };
    let mut records = graph.blocks.iter().flat_map(|block| &block.instructions);
    // Asked first: the rest reads the image.
    if jumps.is_empty() || !records.any(reads_row) {
        return None;
    }
    let named = data_without_cases(image, graph, &jumps)?;
    let tables = image.function_tables();
    let mut found: Vec<Range<u64>> = named
        .into_iter()
        .filter_map(|address| {
            let behind = tables.partition_point(|table| table.start <= address);
            let table = tables.get(behind.checked_sub(1)?)?;
            table.contains(&address).then(|| table.clone())
        })
        .collect();
    found.sort_unstable_by_key(|table| table.start);
    found.dedup();
    Some(found)
}

/// See [`Image::function_tables`]. The sized data objects whose every eight
/// bytes hold the start of a function once the image is loaded, and the
/// [`runs`] of such rows that touch no sized object. They do not overlap, so no
/// row is read twice.
pub(crate) fn tables(image: &Image) -> Option<Vec<Range<u64>>> {
    let objects = image.elf_sized_objects()?;
    // What symbols and unwind data declare, never a start an analysis found: the
    // rows would then vouch for themselves. The unwind index lists the split-off
    // part of a function as well, which is no function.
    let starts = image.function_extents();
    let parts = &image.unwind_facts().fragments;
    let starts_function =
        |address: &u64| starts.contains_key(address) && !parts.contains_key(address);
    let rows = rows_of_code(image)?;
    let within = |table: &Range<u64>| {
        let first = rows.partition_point(|&(slot, _)| slot < table.start);
        let end = rows.partition_point(|&(slot, _)| slot < table.end);
        &rows[first..end]
    };
    let is_table = |table: &Range<u64>| {
        let size = table.end - table.start;
        let rows = within(table);
        let slots = rows.iter().map(|&(slot, _)| slot);
        size.is_multiple_of(8)
            && size / 8 <= MAX_FUNCTION_ROWS
            && slots.eq((table.start..table.end).step_by(8))
            && rows.iter().all(|(_, address)| starts_function(address))
    };
    let runs = runs(&rows).filter(|run| {
        let behind = objects.partition_point(|object| object.end <= run.start);
        let object = objects.get(behind);
        object.is_none_or(|object| object.start >= run.end) && all_change(within(run))
    });
    let mut tables: Vec<Range<u64>> = objects.iter().cloned().chain(runs).collect();
    tables.retain(is_table);
    tables.sort_unstable_by_key(|table| table.start);
    Some(tables)
}

/// The slots of the image's data that hold an address of code once it is
/// loaded, and those addresses, in order. In a file that is loaded where it was
/// linked, the aligned ones only: an array of pointers is aligned (System V
/// psABI, "Scalar Types"), and a word across two rows of it is none.
fn rows_of_code(image: &Image) -> Option<Vec<(u64, u64)>> {
    let code = loaded(image, |segment| segment.executable);
    let mut rows = Vec::new();
    if image.elf_loads_where_linked()? {
        let mut left = MAX_SCANNED_DATA;
        each_word(image, &mut left, |slot, word| {
            if slot.is_multiple_of(8) && code.contains(word) {
                if rows.len() as u64 == MAX_POINTERS {
                    return None;
                }
                rows.push((slot, word));
            }
            Some(())
        })?;
    } else {
        // What the file holds in a slot the loader fills says nothing.
        let found = image.elf_relative_relocations(MAX_POINTERS as usize).ok()?;
        if found.incomplete.is_some() {
            return None;
        }
        rows = found.rows;
        rows.retain(|&(_, address)| code.contains(address));
    }
    rows.sort_unstable();
    rows.dedup();
    Some(rows)
}

/// The rows of [`rows_of_code`] that follow each other without a gap, as
/// tables. This is where a table without a symbol ends: at a word that leads to
/// no code. It may be two tables, or a table and the fields beside it. That is
/// why no number of rows is concluded from it, and why every row has to start a
/// function: a table of cases that touches the one asked about leaves the jump
/// open. A relocation can name any slot: a run that reaches past the last
/// address is no table.
fn runs(rows: &[(u64, u64)]) -> impl Iterator<Item = Range<u64>> {
    rows.chunk_by(|(slot, _), (next, _)| next - slot == 8)
        .filter_map(|run| Some(run.first()?.0..run.last()?.0.checked_add(8)?))
}

/// Whether no address follows itself in a run of two rows or more.
///
/// Cases that a compiler moved out of a function without a frame have no rule
/// that tells their part from a function, and one of them starts where the part
/// does. It is the only one that does, as a compiler splits one part off a
/// function: a switch whose rows all start a function holds that address in
/// every row, whatever stands beside it in the run. Where in the run it starts
/// is not known, as a compiler can take the lowest index of a table off its
/// address. LLVM can be told to give each block a part of its own
/// (`-fbasic-block-sections`), which this does not consider.
fn all_change(run: &[(u64, u64)]) -> bool {
    run.len() > 1 && run.windows(2).all(|rows| rows[0].1 != rows[1].1)
}

/// The table a warning names.
pub(crate) fn function_table_of(warning: &str) -> Option<(u64, u64)> {
    let rest = warning.strip_prefix(FUNCTION_TABLE_WARNING_PREFIX)?;
    let (start, rest) = rest.strip_prefix("0x")?.split_once(" to 0x")?;
    let (end, _) = rest.split_once(',')?;
    Some((
        u64::from_str_radix(start, 16).ok()?,
        u64::from_str_radix(end, 16).ok()?,
    ))
}

/// Whether a warning is evidence about the addresses the data holds.
pub(crate) fn is_evidence(warning: &str) -> bool {
    warning.starts_with(NO_STORED_CASE_WARNING_PREFIX)
        || warning.starts_with(FUNCTION_TABLE_WARNING_PREFIX)
}

/// The addresses an instruction names as a value: what it computes relative
/// to its own address, and its constant. A branch only goes to the one it
/// names.
fn named_addresses(instruction: &Instruction) -> [Option<u64>; 2] {
    if !matches!(
        instruction.flow_control(),
        FlowControl::Next | FlowControl::IndirectBranch
    ) {
        return [None; 2];
    }
    let constant = (0..instruction.op_count()).find_map(|operand| {
        matches!(
            instruction.op_kind(operand),
            OpKind::Immediate32 | OpKind::Immediate32to64 | OpKind::Immediate64
        )
        .then(|| instruction.immediate(operand))
    });
    let memory = (0..instruction.op_count())
        .any(|operand| instruction.op_kind(operand) == OpKind::Memory)
        .then(|| instruction.memory_displacement64());
    [constant, memory]
}

#[cfg(test)]
#[path = "stored_code_tests.rs"]
mod tests;
