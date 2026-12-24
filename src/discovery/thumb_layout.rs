//! Sweep v207. A linker lays the functions of a Thumb ELF end to end, with
//! only literal pools, jump tables and padding between them. The first
//! other bytes after a decoded function therefore start the next one.

use super::*;

const THUMB: InstructionSet = InstructionSet::Arm32(ArmMode::Thumb);

/// What the decoded code of a stripped Thumb ELF says about its other bytes.
pub(super) struct ThumbLayout {
    /// Bytes that a load or a table branch reads. The walk stops there.
    data: AddressBits,
    /// Code addresses that literal words name as data: even ones, since a
    /// pointer to Thumb code is odd, and strings.
    named: AddressBits,
    /// The last `ADR`: its address, register and value.
    adr: Option<(u64, u16, u64)>,
    /// The last `CMP` with a constant, in the same form.
    cmp: Option<(u64, u16, u64)>,
    /// The last 16-bit load that may read a table row: its address, its
    /// register, and the row size or, for an indexed load, the base register.
    row: Option<(u64, u16, Row)>,
    tables: Vec<Table>,
}

#[derive(Clone, Copy)]
enum Row {
    Size(usize),
    Base(u16),
}

/// A jump table, and the end of the branch that reads it.
struct Table {
    base: u64,
    row: usize,
    rows: Option<u64>,
    branch_end: u64,
}

impl ThumbLayout {
    pub(super) fn new() -> Self {
        Self {
            data: AddressBits::new(0..0),
            named: AddressBits::new(0..0),
            adr: None,
            cmp: None,
            row: None,
            tables: Vec::new(),
        }
    }

    pub(super) fn is_data(&self, address: u64) -> bool {
        self.data.contains(address)
    }

    pub(super) fn name_data(&mut self, address: u64) {
        self.named.insert(address);
    }

    /// Record what a decoded instruction reads.
    pub(super) fn observe(&mut self, bytes: &[u8], address: u64) {
        if let Some(read) = literal(bytes, address) {
            self.data.insert_range(read);
        }
        let next = address + bytes.len() as u64;
        let near = |last: Option<(u64, u16, u64)>, register| {
            last.filter(|&(at, r, _)| r == register && (at..at + 16).contains(&address))
                .map(|(_, _, value)| value)
        };
        match *bytes {
            [offset, op] if op & 0xf8 == 0xa0 => {
                let value = ((address + 4) & !3) + u64::from(offset) * 4;
                self.adr = Some((address, u16::from(op & 7), value));
            }
            [value, op] if op & 0xf8 == 0x28 => {
                self.cmp = Some((address, u16::from(op & 7), u64::from(value)));
            }
            [low, high] => {
                let half = u16::from_le_bytes([low, high]);
                let (first, second) = (half & 7, half >> 3 & 7);
                // The register of ADD pc, Rm or MOV pc, Rm.
                let last = self.row;
                let loaded = |distance| {
                    last.filter(|&(at, r, _)| r == second && at + distance == address)
                        .map(|(.., row)| row)
                };
                match half & !0x3f {
                    // LDRB and LDRH Rt, [Rt, #4], where Rt is PC-relative.
                    0x7900 if first == second => self.row = Some((address, first, Row::Size(1))),
                    0x8880 if first == second => self.row = Some((address, first, Row::Size(2))),
                    // LDR Rt, [Rn, Rm].
                    word if word & 0xfe00 == 0x5800 => {
                        self.row = Some((address, first, Row::Base(second)));
                    }
                    _ => {}
                }
                let table = match half & !0x38 {
                    0x4487 => match loaded(4) {
                        Some(Row::Size(row)) => Some(Table {
                            base: next,
                            row,
                            rows: near(self.cmp, second).map(|last| last + 1),
                            branch_end: next + 2,
                        }),
                        _ => None,
                    },
                    0x4687 => match loaded(2) {
                        Some(Row::Base(base)) => near(self.adr, base).map(|base| Table {
                            base,
                            row: 4,
                            rows: None,
                            branch_end: next,
                        }),
                        _ => None,
                    },
                    _ => None,
                };
                self.tables.extend(table);
            }
            [a, b, c, d] => {
                let second = u16::from_le_bytes([c, d]);
                let table = match (u16::from_le_bytes([a, b]), second) {
                    // TBB and TBH [pc, Rm].
                    (0xe8df, 0xf000..=0xf00f) => Some((next, 1)),
                    (0xe8df, 0xf010..=0xf01f) => Some((next, 2)),
                    // LDR.W pc, [Rn, Rm, LSL #2] after ADR Rn.
                    (first @ 0xf850..=0xf857, 0xf020..=0xf02f) => {
                        near(self.adr, first & 7).map(|base| (base, 4))
                    }
                    _ => None,
                };
                self.tables.extend(table.map(|(base, row)| Table {
                    base,
                    row,
                    rows: near(self.cmp, second & 15).map(|last| last + 1),
                    branch_end: next,
                }));
            }
            _ => {}
        }
    }
}

/// The bytes a Thumb PC-relative LDR, LDRB, LDRH, LDRD or VLDR reads.
pub(super) fn literal(bytes: &[u8], address: u64) -> Option<Range<u64>> {
    if let Some(slot) = crate::quick_refs::arm32_literal_pool(ArmMode::Thumb, bytes, address) {
        return Some(slot..slot + 4);
    }
    let &[a, b, c, d] = bytes else { return None };
    let first = u16::from_le_bytes([a, b]);
    let second = u16::from_le_bytes([c, d]);
    let scaled = u64::from(c) * 4;
    let (offset, len) = match first & 0xff7f {
        0xf81f | 0xf91f => (u64::from(second & 0xfff), 1),
        0xf83f | 0xf93f => (u64::from(second & 0xfff), 2),
        0xe95f => (scaled, 8),
        0xed1f | 0xed5f if second & 0xe00 == 0xa00 => {
            (scaled, if second & 0x100 == 0 { 4 } else { 8 })
        }
        _ => return None,
    };
    let pc = (address + 4) & !3;
    let slot = if first & 0x80 != 0 {
        pc + offset
    } else {
        pc.wrapping_sub(offset)
    } & 0xffff_ffff;
    Some(slot..slot + len)
}

fn is_text(byte: u8) -> bool {
    matches!(byte, b'\t'..=b'\r' | b' '..=b'~')
}

fn decode(bytes: &[u8], address: u64) -> DecodedInstruction {
    let profile = crate::arm32::DecodeProfile::System;
    InstructionDecoder::with_arm32_profile(THUMB, bytes, address, profile).decode()
}

impl Traversal<'_> {
    /// Whether an odd literal word names the code at `target`. The text of
    /// an ELF can hold strings, at odd addresses too.
    pub(super) fn is_thumb_elf_code(&mut self, target: u64) -> bool {
        const TEXT: usize = 6;
        let is_text = self
            .image
            .read_code(target + 1, TEXT)
            .is_ok_and(|bytes| bytes.len() == TEXT && bytes.iter().all(|&b| is_text(b)));
        if is_text && let Some(layout) = &mut self.thumb_layout {
            layout.name_data(target);
        }
        !is_text
            && self
                .code_end(target)
                .is_some_and(|end| self.thumb_run_end(target, end).is_some())
    }

    /// `thumb_run_end` with IT blocks, floating point and known data.
    pub(super) fn thumb_elf_run_end(
        &self,
        layout: &ThumbLayout,
        bytes: &[u8],
        start: u64,
    ) -> Option<u64> {
        let mut it = ThumbItState::default();
        let mut address = start;
        loop {
            let rest = bytes.get((address - start) as usize..)?;
            let instruction = decode(rest, address);
            let encoded = rest.get(..instruction.len())?;
            if encoded.is_empty() || layout.named.contains(address) || layout.data.contains(address)
            {
                return None;
            }
            let next = address + encoded.len() as u64;
            let ThumbItStep::Instruction { flow, .. } =
                it.step(address, encoded, instruction.flow())
            else {
                return None;
            };
            match flow? {
                FlowControl::Return | FlowControl::IndirectBranch => return Some(next),
                FlowControl::UnconditionalBranch => {
                    let target = instruction.direct_target(address)?;
                    return self.is_code_address(target).then_some(next);
                }
                _ => address = next,
            }
        }
    }

    /// Seed the function after each decoded one, in address order.
    pub(super) fn seed_thumb_layout(&mut self, ranges: &[ExecutableRange]) {
        let mut window = MappedWindow::new(self.image);
        self.follow_thumb_tables(&mut window, ranges);
        for range in ranges {
            let mut cursor = range.start;
            // Whether control cannot run past the last instruction.
            let mut leaves = false;
            while cursor < range.end {
                if self.decoded.is_start(cursor) {
                    let end = self.decoded.instruction_end(cursor);
                    let Some(bytes) = window.get(cursor, (end - cursor) as usize) else {
                        break;
                    };
                    leaves = matches!(
                        decode(bytes, cursor).flow(),
                        Some(
                            FlowControl::Return
                                | FlowControl::UnconditionalBranch
                                | FlowControl::IndirectBranch
                        )
                    ) || self.is_thumb_data(end);
                    cursor = end;
                    continue;
                }
                let next = self
                    .decoded
                    .next_start(cursor..range.end)
                    .unwrap_or(range.end);
                let start = self.skip_thumb_data(&mut window, cursor, next);
                cursor = next;
                if !std::mem::take(&mut leaves)
                    || start >= next
                    || self.candidates.len() >= self.limits.max_candidates
                    || self
                        .thumb_run_end(start, next)
                        .is_none_or(|end| self.uses_callers_frame(start, end))
                {
                    continue;
                }
                let evidence = CandidateEvidence::ProloguePattern;
                self.inferred_arm_candidate(start, ArmMode::Thumb, evidence);
                self.traverse();
                self.follow_thumb_tables(&mut window, ranges);
                if self.decoded.is_start(start) {
                    cursor = start;
                }
            }
        }
    }

    /// Whether the code uses a stack frame it does not make: the middle of a
    /// function, reached in a way the walk does not follow.
    fn uses_callers_frame(&self, start: u64, end: u64) -> bool {
        const BX_LR: u16 = 0x4770;
        let Ok(bytes) = self.image.read_code(start, (end - start) as usize) else {
            return false;
        };
        let mut offset = 0;
        let mut loads = false;
        while let Some(&[a, b]) = bytes.get(offset..offset + 2) {
            let half = u16::from_le_bytes([a, b]);
            match half {
                // PUSH and SUB SP, then the 32-bit STMDB SP!, SUB SP, STR
                // [SP, #-4]! and VPUSH.
                0xb400..=0xb5ff | 0xb080..=0xb0ff | 0xe92d | 0xf1ad | 0xf84d | 0xed2d => {
                    return false;
                }
                // POP, ADD SP, STR [SP] and ADD Rd, SP.
                0xbc00..=0xbdff | 0xb000..=0xb07f | 0x9000..=0x97ff | 0xa800..=0xafff => {
                    return true;
                }
                // LDR [SP]: also how a leaf function reads stack arguments.
                0x9800..=0x9fff => loads = true,
                BX_LR => return false,
                _ => {}
            }
            offset += if half >= 0xe800 { 4 } else { 2 };
        }
        loads
    }

    fn is_thumb_data(&self, address: u64) -> bool {
        self.thumb_layout
            .as_ref()
            .is_some_and(|layout| layout.is_data(address))
    }

    /// The first bytes from `cursor` that are neither known data nor padding.
    fn skip_thumb_data(&self, window: &mut MappedWindow<'_>, mut cursor: u64, end: u64) -> u64 {
        while cursor < end {
            if cursor & 1 != 0 || self.is_thumb_data(cursor) {
                cursor += 1;
            } else if window.get(cursor, 2).is_some_and(|bytes| {
                matches!(bytes, [0, 0xbf | 0]) || bytes == crate::arm32::THUMB_FILLER
            }) {
                cursor += 2;
            } else {
                break;
            }
        }
        cursor
    }

    /// Walk the cases of every jump table seen so far, and of those their
    /// code leads to.
    fn follow_thumb_tables(&mut self, window: &mut MappedWindow<'_>, ranges: &[ExecutableRange]) {
        while let Some(table) = self
            .thumb_layout
            .as_mut()
            .and_then(|layout| layout.tables.pop())
        {
            let Some(range) = ranges
                .iter()
                .find(|range| (range.start..range.end).contains(&table.base))
            else {
                continue;
            };
            for case in self.thumb_table_cases(window, &table, range.end) {
                self.arm32_after_call.insert(case);
                self.enqueue(case, CandidateConfidence::Inferred, THUMB);
            }
            self.traverse();
        }
    }

    /// The rows end where the first case begins, or where the compare before
    /// the branch, or else other decoded code, says.
    fn thumb_table_cases(
        &mut self,
        window: &mut MappedWindow<'_>,
        table: &Table,
        limit: u64,
    ) -> Vec<u64> {
        let base = table.base;
        let mut end = match table.rows {
            Some(rows) => limit.min(base + rows * table.row as u64),
            None => self.decoded.next_start(base..limit).unwrap_or(limit),
        };
        let mut at = base;
        let mut cases = Vec::new();
        while at + table.row as u64 <= end {
            let case = match window.get(at, table.row) {
                Some(&[a]) => table.branch_end + 2 * u64::from(a),
                Some(&[a, b]) => table.branch_end + 2 * u64::from(u16::from_le_bytes([a, b])),
                Some(&[a, b, c, d]) if a & 1 == 1 => {
                    u64::from(u32::from_le_bytes([a & !1, b, c, d]))
                }
                _ => break,
            };
            if (base..=at).contains(&case) || !self.is_code_address(case) {
                break;
            }
            if case > at {
                end = end.min(case);
            }
            cases.push(case);
            at += table.row as u64;
        }
        if let Some(layout) = &mut self.thumb_layout {
            layout.data.insert_range(base..at);
        }
        cases
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: u32 = 0x0800_0000;

    /// The stripped Cortex-M fixture with other code after its vectors.
    fn firmware(code: &[(usize, u16)]) -> Vec<u8> {
        let mut bytes = thumb_call_fixture();
        // NOPs.
        bytes[0x110..0x152].copy_from_slice(&[0x00, 0xbf].repeat(0x21));
        for &(at, half) in code {
            bytes[0x100 + at..0x102 + at].copy_from_slice(&half.to_le_bytes());
        }
        bytes
    }

    fn starts(bytes: &[u8]) -> Vec<u64> {
        let path = std::path::Path::new("thumb.elf");
        let image = Image::open_snapshot_bytes(path, bytes.into()).unwrap();
        discover_for_function_index(&image, DiscoveryLimits::default(), Vec::new())
            .unwrap()
            .0
            .candidates
            .iter()
            .map(|candidate| candidate.address - u64::from(BASE))
            .collect()
    }

    #[test]
    fn functions_that_nothing_names_follow_pools_tables_and_padding() {
        let code = [
            // ldr r0, [pc, #4]; bx lr. Its literal would decode as code.
            (16, 0x4801),
            (18, 0x4770),
            (24, 0x2000),
            (26, 0x4770),
            // A leaf without a frame.
            (28, 0x7840),
            (30, 0x4770),
            // An early return in an IT block before the frame.
            (32, 0x2800),
            (34, 0xbf08),
            (36, 0x4770),
            (38, 0xb510),
            (40, 0xbd10),
            // cmp r0, #1; bhi; tbb [pc, r0]; two rows; three returns.
            (44, 0x2801),
            (46, 0xd804),
            (48, 0xe8df),
            (50, 0xf000),
            (52, 0x0201),
            (54, 0x4770),
            (56, 0x4770),
            (58, 0x4770),
            (60, 0xb500),
            (62, 0xbd00),
        ];
        let mut bytes = firmware(&code);
        assert_eq!(starts(&bytes), [16, 28, 32, 44, 60]);
        // The entry point of some images has no Thumb bit.
        bytes[24] &= !1;
        assert_eq!(starts(&bytes), [16, 28, 32, 44, 60]);
    }

    #[test]
    fn a_table_of_addresses_can_point_back() {
        // b +4; bx lr (row 0); adr r1; ldr.w pc, [r1, r0, lsl #2]; two rows.
        let code = [
            (16, 0xe002),
            (20, 0x2000),
            (22, 0x4770),
            (24, 0x2801),
            (26, 0xa101),
            (28, 0xf851),
            (30, 0xf020),
            (32, (BASE + 21) as u16),
            (34, (BASE >> 16) as u16),
            (36, (BASE + 41) as u16),
            (38, (BASE >> 16) as u16),
            (40, 0x4770),
            (42, 0x2001),
            (44, 0x4770),
        ];
        assert_eq!(starts(&firmware(&code)), [16, 42]);
    }

    #[test]
    fn thumb1_reads_a_table_with_plain_loads() {
        // cmp r0, #1; bhi; add r0, pc; ldrb r0, [r0, #4]; lsls r0, r0, #1;
        // add pc, r0; two byte rows; three returns.
        let bytes = [
            (16, 0x2801),
            (18, 0xd806),
            (20, 0x4478),
            (22, 0x7900),
            (24, 0x0040),
            (26, 0x4487),
            (28, 0x0100),
            (30, 0x4770),
            (32, 0x4770),
            (34, 0x4770),
            (36, 0xb500),
            (38, 0xbd00),
        ];
        assert_eq!(starts(&firmware(&bytes)), [16, 36]);
        // lsls r0, r0, #2; adr r1; ldr r0, [r1, r0]; mov pc, r0; two rows.
        let words = [
            (16, 0x0080),
            (18, 0xa101),
            (20, 0x5808),
            (22, 0x4687),
            (24, (BASE + 33) as u16),
            (26, (BASE >> 16) as u16),
            (28, (BASE + 35) as u16),
            (30, (BASE >> 16) as u16),
            (32, 0x4770),
            (34, 0x4770),
            (36, 0x2001),
            (38, 0x4770),
        ];
        assert_eq!(starts(&firmware(&words)), [16, 36]);
    }

    #[test]
    fn filler_and_the_middle_of_a_function_start_nothing() {
        let code = [
            (16, 0x4770),
            (18, 0xd4d4),
            (20, 0x2001),
            (22, 0x4770),
            // str r0, [sp, #4]; pop {pc}
            (24, 0x9001),
            (26, 0xbd00),
        ];
        assert_eq!(starts(&firmware(&code)), [16, 20]);
        // ldr r0, [sp]; bx lr reads a stack argument.
        let mut leaf = code;
        leaf[4].1 = 0x9800;
        leaf[5].1 = 0x4770;
        assert_eq!(starts(&firmware(&leaf)), [16, 20, 24]);
    }

    #[test]
    fn data_in_the_text_is_not_a_function() {
        let load = |word: u32, at: &[(usize, u16)]| {
            let mut code = vec![
                (16, 0x4800),
                (18, 0x4770),
                (20, word as u16),
                (22, (word >> 16) as u16),
            ];
            code.extend_from_slice(at);
            starts(&firmware(&code))
        };
        let leaf = [(28, 0x2000), (30, 0x4770)];
        // An odd address names the leaf as code, an even one as data.
        assert_eq!(load(BASE + 29, &leaf), [16, 28]);
        assert_eq!(load(BASE + 28, &leaf), [16]);
        // The text "strings" at an odd address, then bx lr.
        let text = [
            (28, 0x7300),
            (30, 0x7274),
            (32, 0x6e69),
            (34, 0x7367),
            (36, 0x4770),
        ];
        assert_eq!(load(BASE + 29, &text), [16]);
    }
}
