//! What the x86-64 code of an image says when it is read in order, without
//! the graph of a function: where its instructions start and which data
//! addresses it names.

use std::ops::Range;

use iced_x86::{Code, Decoder, DecoderOptions, Instruction, OpKind};

use crate::address_ranges::AddressRanges;
use crate::image::Image;

/// Most bytes of code read for the data addresses it names.
const MAX_SCANNED_CODE: u64 = 1 << 28;
/// Most data addresses kept that the code names.
const MAX_DATA_TARGETS: usize = 4_000_000;

/// Decode the code of `range` in order, starting again at each address of
/// `entries` (sorted), and pass every instruction to `visit`. None when the
/// range is not read in full, or `visit` stops.
fn decode_range(
    image: &Image,
    range: Range<u64>,
    entries: &mut dyn Iterator<Item = u64>,
    visit: &mut impl FnMut(&Instruction) -> Option<()>,
) -> Option<()> {
    /// Longest x86 instruction.
    const LONGEST: usize = 15;
    let longest_read = (range.end - range.start).min(64 * 1024);
    let mut buffer = vec![0; longest_read as usize];
    let mut instruction = Instruction::default();
    let mut entry = entries.next();
    let mut at = range.start;
    while at < range.end {
        let left = usize::try_from(range.end - at).unwrap_or(usize::MAX);
        let want = left.min(buffer.len());
        let bytes = image.read_code_into(at, &mut buffer[..want]).ok()?;
        if bytes.len() != want {
            return None;
        }
        let mut decoder = Decoder::with_ip(64, bytes, at, DecoderOptions::NONE);
        while decoder.can_decode() && (want == left || decoder.position() + LONGEST <= want) {
            decoder.decode_out(&mut instruction);
            while entry.is_some_and(|entry| entry <= instruction.ip()) {
                entry = entries.next();
            }
            if let Some(start) = entry.filter(|&entry| entry < instruction.next_ip()) {
                // Padding or data ran into the next function.
                let position = usize::try_from(start - at).ok()?;
                if position > want {
                    break;
                }
                decoder.set_position(position).ok()?;
                decoder.set_ip(start);
                continue;
            }
            visit(&instruction)?;
        }
        at += decoder.position() as u64;
    }
    Some(())
}

/// Whether an instruction starts at each byte of `extent`, decoded in order
/// from its first.
pub(crate) fn instruction_starts(image: &Image, extent: &Range<u64>) -> Option<Vec<bool>> {
    let mut starts = vec![false; usize::try_from(extent.end - extent.start).ok()?];
    decode_range(
        image,
        extent.clone(),
        &mut std::iter::empty(),
        &mut |instruction| {
            starts[(instruction.ip() - extent.start) as usize] = !instruction.is_invalid();
            Some(())
        },
    )?;
    Some(starts)
}

/// See [`Image::lea_data_targets`].
pub(crate) fn lea_data_targets(image: &Image) -> Option<Vec<u64>> {
    lea_targets(image, MAX_DATA_TARGETS)
}

/// [`lea_data_targets`] of an image that names at most `most` addresses.
pub(crate) fn lea_targets(image: &Image, most: usize) -> Option<Vec<u64>> {
    named_data(image, most, |instruction, code, name| {
        if instruction.code() == Code::Lea_r64_m && instruction.is_ip_rel_memory_operand() {
            let target = instruction.ip_rel_memory_address();
            if !code.contains(target) {
                name(target);
            }
        }
    })
}

/// See [`Image::absolute_data_operands`].
pub(crate) fn absolute_data_operands(image: &Image) -> Option<Vec<u64>> {
    absolute_operands(image, MAX_DATA_TARGETS)
}

/// [`absolute_data_operands`] of an image that has at most `most` of them.
pub(crate) fn absolute_operands(image: &Image, most: usize) -> Option<Vec<u64>> {
    let loaded = image.info.segments.iter();
    let loaded =
        loaded.map(|segment| segment.address..segment.address.saturating_add(segment.memory_size));
    let loaded = AddressRanges::new(loaded.collect());
    named_data(image, most, |instruction, code, name| {
        for operand in 0..instruction.op_count() {
            let address = match instruction.op_kind(operand) {
                // The `lea` names its operand as `lea_data_targets` says.
                OpKind::Memory
                    if instruction.is_ip_rel_memory_operand()
                        && instruction.code() == Code::Lea_r64_m =>
                {
                    continue;
                }
                OpKind::Memory => instruction.memory_displacement64(),
                OpKind::Immediate32 | OpKind::Immediate64 | OpKind::Immediate32to64 => {
                    instruction.immediate(operand)
                }
                _ => continue,
            };
            if loaded.contains(address) && !code.contains(address) {
                name(address);
            }
        }
    })
}

/// The addresses `names` finds in the instructions of the code of `image`,
/// which it is given with the ranges of that code, sorted and each once.
/// None when there are more than `most`, or not all code is read.
fn named_data(
    image: &Image,
    most: usize,
    names: impl Fn(&Instruction, &AddressRanges, &mut dyn FnMut(u64)),
) -> Option<Vec<u64>> {
    /// Addresses found before repeats are first removed.
    const FIRST_FULL: usize = 64;
    if image.info.architecture != "x86_64" {
        return None;
    }
    let code = image
        .info
        .segments
        .iter()
        .filter(|segment| segment.executable)
        .map(|segment| {
            let size = segment.file_size.min(segment.memory_size);
            Some(segment.address..segment.address.checked_add(size)?)
        })
        .collect::<Option<_>>()?;
    let code = AddressRanges::new(code);
    if code.size() > MAX_SCANNED_CODE {
        return None;
    }
    let extents = image.function_extents();
    let mut targets = Vec::new();
    // Code can name one address many times over: the list is made short
    // whenever it has doubled.
    let mut full = FIRST_FULL;
    for range in code.iter() {
        decode_range(
            image,
            range.clone(),
            &mut extents.range(range.clone()).map(|(&start, _)| start),
            &mut |instruction| {
                names(instruction, &code, &mut |target| targets.push(target));
                if targets.len() >= full {
                    targets.sort_unstable();
                    targets.dedup();
                    full = full.max(2 * targets.len());
                }
                (full <= most.saturating_mul(2).max(FIRST_FULL)).then_some(())
            },
        )?;
    }
    targets.sort_unstable();
    targets.dedup();
    (targets.len() <= most).then_some(targets)
}
