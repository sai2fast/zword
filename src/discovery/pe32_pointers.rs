//! Functions of a PE32 x86 image that no direct call reaches.
//!
//! PE32 x86 has no exception directory to list its functions, but its base
//! relocations mark every absolute address the image stores. An address in
//! an executable section there is a function, data the linker merged into the
//! section, the row of a switch table, or a label its function hands to the
//! exception runtime. Only the first follows the end of other code and does
//! not use a frame it did not set up.

use std::ops::Range;

use iced_x86::{Code, Decoder, DecoderOptions, FlowControl, InstructionInfoFactory, OpAccess};
use iced_x86::{OpKind, Register};

use super::{CandidateConfidence, CandidateEvidence, ExecutableRange, Traversal, WINDOW_BYTES};

const MAX_SLOTS: usize = 4_000_000;
/// The longest `mov dword ptr [...], imm32` before its immediate.
const MAX_MOV_PREFIX: usize = 7;
/// Instructions of a target looked at for a use of its caller's frame.
const MAX_FRAME_PROBE: usize = 8;
/// INT3 bytes between two functions. One alone can follow a call that does
/// not return, inside a function.
const MIN_PADDING: usize = 2;

/// One relocated word.
struct Word {
    slot: u64,
    value: u64,
    /// The word is a constant operand, or is in a data segment.
    is_address: bool,
}

impl Traversal<'_> {
    pub(super) fn seed_pe32_pointers(&mut self) {
        // The guard table already lists every function whose address is taken.
        let has_guard_table = self.candidates.values().any(|candidate| {
            candidate
                .evidence
                .iter()
                .any(|evidence| matches!(evidence, CandidateEvidence::PeControlFlowGuard { .. }))
        });
        if has_guard_table {
            return;
        }
        let slots = match self.image.read_pe32_base_relocations(MAX_SLOTS) {
            Ok(Some(relocations)) => relocations.slots,
            Ok(None) => return,
            Err(_) => {
                self.warnings
                    .insert("PE base relocations could not be read for discovery");
                return;
            }
        };
        let (words, mut tables) = self.relocated_code_addresses(&slots);
        tables.sort_unstable();
        tables.dedup();
        let mut row = None;
        for word in words {
            // The rows of a table follow its start without a gap.
            let is_row = tables.binary_search(&word.slot).is_ok() || row == Some(word.slot);
            row = is_row.then_some(word.slot + 4);
            if is_row
                || !word.is_address
                || self.candidates.contains_key(&word.value)
                || self.decoded.is_interior(word.value)
                || slots.binary_search(&word.value).is_ok()
                || tables.binary_search(&word.value).is_ok()
                || !self.starts_function(word.value)
            {
                continue;
            }
            if self.candidates.len() == self.limits.max_candidates {
                self.warnings.insert("candidate limit reached");
                return;
            }
            self.candidate(
                word.value,
                CandidateConfidence::Inferred,
                CandidateEvidence::DataPointer { slot: word.slot },
            );
        }
    }

    /// Seed the code after INT3 padding in `gaps`, the code not reached yet,
    /// and the code right after one that only jumps reach.
    pub(super) fn seed_pe32_padding(&mut self, gaps: &[ExecutableRange]) {
        let mut scanned = 0;
        for gap in gaps {
            let mut padding = 0;
            let mut cursor = gap.start;
            while cursor < gap.end {
                let length = (gap.end - cursor).min(WINDOW_BYTES as u64) as usize;
                if scanned + length > self.limits.max_scan_bytes {
                    self.warnings.insert("executable gap scan limit reached");
                    return;
                }
                let Ok(bytes) = self.image.read_code(cursor, length) else {
                    break;
                };
                for (address, byte) in (cursor..).zip(&bytes) {
                    if *byte == 0xcc {
                        padding += 1;
                        continue;
                    }
                    if padding >= MIN_PADDING {
                        self.seed_padded(address);
                    }
                    padding = 0;
                }
                scanned += length;
                cursor += length as u64;
            }
            if padding >= MIN_PADDING && self.decoded.is_start(gap.end) {
                self.seed_padded(gap.end);
            }
        }
    }

    fn seed_padded(&mut self, address: u64) {
        if !self.candidates.contains_key(&address)
            && self.candidates.len() < self.limits.max_candidates
            && self.starts_function(address)
        {
            self.candidate(
                address,
                CandidateConfidence::Speculative,
                CandidateEvidence::PaddingAlignedStart,
            );
        }
    }

    /// The relocated words that hold a code address, and the starts of the
    /// tables that `jmp [table + register * 4]` reads.
    fn relocated_code_addresses(&self, slots: &[u64]) -> (Vec<Word>, Vec<u64>) {
        let mut words = Vec::new();
        let mut tables = Vec::new();
        for (index, segment) in self.image.info.segments.iter().enumerate() {
            let backed = segment.file_size.min(segment.memory_size);
            let end = segment.address.saturating_add(backed);
            let inside = |range: Range<u64>| {
                slots.partition_point(|&slot| slot < range.start)
                    ..slots.partition_point(|&slot| slot + 4 <= range.end)
            };
            let mut rest = &slots[inside(segment.address..end)];
            while let Some(&first) = rest.first() {
                let start = first
                    .saturating_sub(MAX_MOV_PREFIX as u64)
                    .max(segment.address);
                let length = (end - start).min(WINDOW_BYTES as u64) as usize;
                let bytes = if segment.executable {
                    self.image.read_code(start, length)
                } else {
                    self.image
                        .read_data_chunk(index, start - segment.address, length)
                };
                let read = bytes.as_ref().map_or(0, |bytes| bytes.len() as u64);
                let count = rest.partition_point(|&slot| slot + 4 <= start + read);
                let Ok(bytes) = bytes else { break };
                if count == 0 {
                    break;
                }
                for &slot in &rest[..count] {
                    let at = (slot - start) as usize;
                    let value = u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"));
                    let value = u64::from(value);
                    if segment.executable && is_table_jump(&bytes[..at]) {
                        tables.push(value);
                    }
                    if self.is_code_address(value) {
                        words.push(Word {
                            slot,
                            value,
                            is_address: !segment.executable || is_constant(&bytes[..at + 4]),
                        });
                    }
                }
                rest = &rest[count..];
            }
        }
        words.sort_unstable_by_key(|word| word.slot);
        (words, tables)
    }

    /// Whether the code at `address` can start a function: other code ends
    /// before it, and it does not use a frame it did not set up.
    fn starts_function(&self, address: u64) -> bool {
        let before = address
            .checked_sub(MAX_EXIT as u64)
            .and_then(|start| self.image.read_code(start, MAX_EXIT).ok());
        if !before.is_some_and(|before| self.ends_code(&before, address)) {
            return false;
        }
        let Some(bytes) = [64, 16, 4]
            .into_iter()
            .find_map(|length| self.image.read_code(address, length).ok())
        else {
            return false;
        };
        if bytes.starts_with(&[0, 0]) || bytes[0] == 0xcc {
            return false;
        }
        let mut factory = InstructionInfoFactory::new();
        for instruction in Decoder::with_ip(32, &bytes, address, DecoderOptions::NONE)
            .iter()
            .take(MAX_FRAME_PROBE)
        {
            if instruction.is_invalid() {
                return instruction.next_ip() >= address + bytes.len() as u64;
            }
            if instruction.memory_base() == Register::EBP || instruction.is_privileged() {
                return false;
            }
            let sets_frame = factory
                .info(&instruction)
                .used_registers()
                .iter()
                .any(|used| used.register() == Register::EBP && used.access() == OpAccess::Write);
            if sets_frame || instruction.flow_control() != FlowControl::Next {
                break;
            }
        }
        true
    }

    /// Whether the bytes before `address` are padding, a return, a jump, or
    /// a call, which does not return when nothing after it is reached.
    fn ends_code(&self, before: &[u8], address: u64) -> bool {
        let relative = |distance: i64| self.is_code_address(address.wrapping_add_signed(distance));
        let word = || i32::from_le_bytes(before[MAX_EXIT - 4..].try_into().expect("4 bytes"));
        if matches!(before, [.., 0xcc]) {
            return true;
        }
        if self.decoded.is_start(address) {
            return false;
        }
        match before {
            [.., 0xc3 | 0x90] | [.., 0xc2, _, 0] | [0xff, 0x25, ..] => true,
            [.., 0xeb, distance] if relative(i64::from(*distance as i8)) => true,
            [_, 0xe8 | 0xe9, ..] => relative(i64::from(word())),
            _ => false,
        }
    }
}

/// The longest instruction `ends_code` knows.
const MAX_EXIT: usize = 6;

/// Whether `before` ends in `jmp dword ptr [disp32 + register * 4]` up to
/// its displacement.
fn is_table_jump(before: &[u8]) -> bool {
    matches!(before, [.., 0xff, 0x24, sib] if sib & 0xc7 == 0x85 && *sib != 0xa5)
}

/// Whether `code` ends in an instruction that uses its last four bytes as a
/// constant: `push`, `mov` to a register or `mov` to memory.
fn is_constant(code: &[u8]) -> bool {
    let end = code.len();
    if end >= 5 && matches!(code[end - 5], 0x68 | 0xb8..=0xbf) {
        return true;
    }
    (2..=MAX_MOV_PREFIX).any(|prefix| {
        let Some(start) = end.checked_sub(prefix + 4) else {
            return false;
        };
        if code[start] != 0xc7 {
            return false;
        }
        let instruction = Decoder::new(32, &code[start..], DecoderOptions::NONE).decode();
        instruction.code() == Code::Mov_rm32_imm32
            && instruction.op1_kind() == OpKind::Immediate32
            && instruction.len() == prefix + 4
    })
}
