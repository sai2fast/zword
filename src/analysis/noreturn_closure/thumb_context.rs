//! Narrow evidence for a Thumb saved-context transfer in statically linked
//! code. Decode only the straight-line instructions needed for a witness.
//! Neither a function name, a terminal BX LR nor a literal by itself is one.
//! Missing bytes, a different branch mode or any unsupported operation fail.
//! Callers still have to establish that there is no local continuation.

#[cfg(test)]
pub(in crate::analysis) mod resume;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::analysis) struct Transfer {
    pub(super) restore: u64,
    pub(super) base: u64,
    pub(super) end: u64,
    pub(super) sp: u64,
    pub(super) lr: u64,
}

// Little-endian Thumb halfwords. Register numbers are architectural.
const SP: u16 = 13;
const LR: u16 = 14;
const IP: u16 = 12;
const BX_LR: u16 = 0x4770;

fn mov(dst: u16, src: u16) -> u16 {
    0x4600 | (dst & 8) << 4 | src << 3 | (dst & 7)
}

struct Reader<F, G> {
    read: F,
    bl: G,
}

impl<F, G> Reader<F, G>
where
    F: Fn(u64, &mut [u8], bool) -> bool,
    G: Fn(u64, &[u8]) -> Option<u64>,
{
    fn half(&self, address: u64) -> Option<u16> {
        let mut bytes = [0; 2];
        (address < u32::MAX as u64 && (self.read)(address, &mut bytes, true))
            .then(|| u16::from_le_bytes(bytes))
    }

    fn require(&self, address: u64, expected: u16) -> Option<()> {
        (self.half(address)? == expected).then_some(())
    }

    fn wide(&self, address: u64, first: u16, second: u16) -> Option<()> {
        self.require(address, first)?;
        self.require(address + 2, second)
    }

    // The outer caller uses the normal ARM decoder and requires a Thumb BL.
    fn call(&self, address: u64) -> Option<u64> {
        let mut bytes = [0; 4];
        if address > u64::from(u32::MAX) - 3 || !(self.read)(address, &mut bytes, true) {
            return None;
        }
        let dst = (self.bl)(address, &bytes)?;
        (dst <= u64::from(u32::MAX) && dst.is_multiple_of(2)).then_some(dst)
    }

    // MOVW/MOVT Rd, #imm16 with the same Rd throughout.
    fn immediate(&self, address: u64, opcode: u16, dst: u16) -> Option<u64> {
        let a = self.half(address)?;
        let b = self.half(address + 2)?;
        if a & !0x040f != opcode || b & 0x8f00 != dst << 8 {
            return None;
        }
        Some(u64::from(
            (a & 15) << 12 | (a & 0x400) << 1 | (b & 0x7000) >> 4 | b & 255,
        ))
    }

    fn split(&self, low: u64, high: u64, reg: u16) -> Option<u64> {
        Some(self.immediate(low, 0xf240, reg)? | self.immediate(high, 0xf2c0, reg)? << 16)
    }

    // Whitelist the leaf that masks interrupts and returns to the wrapper.
    fn mask(&self, address: u64) -> Option<()> {
        self.wide(self.call(address)?, 0xb672, BX_LR)
    }

    fn literal(&self, pc: u64) -> Option<u64> {
        let load = self.half(pc)?;
        if load >> 8 != 0x48 {
            return None;
        } // LDR r0, [pc, #imm]
        let address = ((pc + 4) & !3) + u64::from(load & 255) * 4;
        let mut bytes = [0; 4];
        (address <= u64::from(u32::MAX) - 3 && (self.read)(address, &mut bytes, false))
            .then(|| u64::from(u32::from_le_bytes(bytes)))
    }

    // R0 is loaded from a literal or immediate. R1 restores the requested status. No
    // incoming SP/LR is used by the subsequent restore operation.
    fn wrapper(&self, p: u64) -> Option<(u64, u64)> {
        match self.half(p)? {
            0xb500 => {
                // PUSH {lr}
                let frame = self.half(p + 2)?;
                let store = self.half(p + 4)?;
                if frame & 0xff80 != 0xb080 || store >> 8 != 0x90 || (store & 255) >= (frame & 127)
                {
                    return None;
                }
                self.mask(p + 6)?;
                self.require(p + 10, 0x9900 | (store & 255))?; // LDR r1, same SP slot
                Some((self.literal(p + 12)?, self.call(p + 14)?))
            }
            op if op == mov(4, 0) => {
                self.mask(p + 2)?;
                self.require(p + 10, mov(1, 4))?;
                let base = self.split(p + 6, p + 12, 0)?;
                let stub = self.call(p + 16)?;
                let pointer = self.split(stub, stub + 4, IP)?;
                self.require(stub + 8, 0x4700 | IP << 3)?; // BX ip
                (pointer & 1 == 1).then(|| (base, pointer - 1))
            }
            _ => None,
        }
    }

    fn status(&self, at: u64, reg: u16) -> Option<()> {
        self.require(at, reg << 3)?; // MOVS r0, Rm (LSLS #0)
        self.require(at + 2, 0xbf08)?; // IT EQ
        self.require(at + 4, 0x2001) // MOVEQ r0, #1
    }

    fn restore(&self, p: u64) -> Option<Transfer> {
        let (base, r) = self.wrapper(p)?;
        if base == 0 || base & 3 != 0 {
            return None;
        }
        let (sp, lr, end) = match self.half(r)? {
            0xe8b0 => {
                // LDMIA r0!, {r4-r12,lr}, in register order
                self.require(r + 2, (1 << LR) | (0x1ff << 4))?;
                self.require(r + 4, mov(SP, IP))?;
                self.status(r + 6, 1)?;
                self.require(r + 12, BX_LR)?;
                // LDMIA also writes back the address after the last
                // word. Do not let that increment wrap (DDI 0403E.e A3.1).
                let end = base + 10 * 4;
                if end > u64::from(u32::MAX) {
                    return None;
                }
                (base + 4 * u64::from(IP - 4), base + 9 * 4, end)
            }
            0xf100 => {
                // ADD.W r8,r0,#size. The restore pops a spare word, then
                // SP, then r4-r7, then r8-r11 and LR, in descending groups.
                let arg = self.half(r + 2)?;
                if arg & 0xff00 != 8 << 8 || arg & 255 != 11 * 4 {
                    return None;
                }
                let end = base + u64::from(arg & 255);
                // Both initial LDRs pre-decrement. The last byte
                // actually read is end - 1.
                if end > 1 << 32 {
                    return None;
                }
                self.require(r + 4, mov(4, 1))?;
                self.wide(r + 6, 0xf858, 0x0d04)?; // LDR r0,[r8,#-4]!
                self.wide(r + 10, 0xf3af, 0x8000)?; // NOP.W
                self.wide(r + 14, 0xf858, 0x0d04)?;
                self.require(r + 18, mov(SP, 0))?;
                self.status(r + 20, 4)?;
                self.wide(r + 26, 0xe938, 0xf << 4)?; // LDMDB r8!, {r4-r7}
                self.wide(r + 30, 0xe918, (0xf << 8) | (1 << LR))?;
                self.require(r + 34, BX_LR)?;
                (end - 8, end - 8 - 4 * 4 - 4, end)
            }
            _ => return None,
        };
        Some(Transfer {
            restore: r,
            base,
            end,
            sp,
            lr,
        })
    }
}

pub(super) fn derive(
    start: u64,
    read: impl Fn(u64, &mut [u8], bool) -> bool,
    bl: impl Fn(u64, &[u8]) -> Option<u64>,
) -> Option<Transfer> {
    if start > u64::from(u32::MAX) || start & 1 != 0 {
        return None;
    }
    Reader { read, bl }.restore(start)
}

/// A single unconditional diagnostic path, with no intervening branch.
/// Its store cannot supply LR. Its first BL either resumes here or leaves.
/// The two following data words are independently referenced from the body.
pub(super) fn forwarder(
    p: u64,
    read: impl Fn(u64, &mut [u8], bool) -> bool,
    bl: impl Fn(u64, &[u8]) -> Option<u64>,
) -> Option<(u64, u64)> {
    if !p.is_multiple_of(4) || p > u64::from(u32::MAX) - 27 {
        return None;
    }
    let r = Reader { read, bl };
    r.require(p, 0xb508)?; // PUSH {r3,lr}
    r.require(p + 2, 0x4b00 | ((20 - 4) / 4))?; // LDR r3,[pc,#off] to p+20
    r.require(p + 4, 0x4800 | ((24 - 8) / 4))?; // LDR r0,[pc,#off] to p+24
    if r.half(p + 6)? >> 8 != 0x22 {
        return None;
    } // MOVS r2,#imm
    r.require(p + 8, 0x601a)?; // STR r2,[r3]
    let encoder = r.call(p + 10)?;
    let dest = r.call(p + 14)?;
    r.require(p + 18, 0xbf00)?;
    let mut data = [0; 8];
    if encoder == dest
        || (p..p + 28).contains(&encoder)
        || (p..p + 28).contains(&dest)
        || !(r.read)(p + 20, &mut data, false)
    {
        return None;
    }
    r.half(encoder)?;
    let status = u64::from(u32::from_le_bytes(data[..4].try_into().ok()?));
    let text = u32::from_le_bytes(data[4..].try_into().ok()?);
    (status != 0 && status & 3 == 0 && text != 0).then_some((dest, status))
}

#[cfg(test)]
mod tests {
    use super::*;

    // Small relocatable code window. The first 12 bytes are for a caller.
    const START: usize = 12;
    const MASK: usize = 56;
    const VENEER: usize = 80;
    const RESTORE: usize = 112;
    const BUFFER: u32 = 0x1234_ab80;
    const END: usize = 192;
    type Code = [u8; END];

    fn emit(dst: &mut Code, at: usize, half: u16) {
        dst[at..at + 2].copy_from_slice(&half.to_le_bytes());
    }

    fn bl(dst: &mut Code, at: usize, to: usize) {
        // Both J bits are set for short displacements of either sign.
        let delta = (to as i32 - at as i32 - 4) / 2;
        emit(dst, at, if delta < 0 { 0xf7ff } else { 0xf000 });
        emit(dst, at + 2, 0xf800 | (delta as u16 & 0x7ff));
    }

    fn mov_half(dst: &mut Code, at: usize, reg: u16, op: u16, value: u16) {
        emit(dst, at, op | value >> 12 | ((value & 0x800) >> 1));
        emit(dst, at + 2, reg << 8 | (value & 255) | (value & 0x700) << 4);
    }

    fn set_base(code: &mut Code, veneer: bool, base: u32) {
        if veneer {
            mov_half(code, START + 6, 0, 0xf240, base as u16);
            mov_half(code, START + 12, 0, 0xf2c0, (base >> 16) as u16);
        } else {
            code[START + 32..START + 36].copy_from_slice(&base.to_le_bytes());
        }
    }

    fn fixture(veneer: bool) -> Code {
        let mut code = [0xff; END];
        let c = &mut code;
        set_base(c, veneer, BUFFER);
        emit(c, MASK, 0xb672);
        emit(c, MASK + 2, BX_LR);
        let p = START;
        let r = RESTORE;
        let status = if veneer {
            emit(c, p, mov(4, 0));
            bl(c, p + 2, MASK);
            emit(c, p + 10, mov(1, 4));
            bl(c, p + 16, VENEER);
            mov_half(c, VENEER, IP, 0xf240, r as u16 | 1);
            mov_half(c, VENEER + 4, IP, 0xf2c0, 0);
            emit(c, VENEER + 8, 0x4760);
            emit(c, r, 0xf100);
            emit(c, r + 2, 8 << 8 | 44);
            emit(c, r + 4, mov(4, 1));
            for at in [r + 6, r + 14] {
                emit(c, at, 0xf858);
                emit(c, at + 2, 0x0d04);
            }
            emit(c, r + 10, 0xf3af);
            emit(c, r + 12, 0x8000);
            emit(c, r + 18, mov(SP, 0));
            emit(c, r + 26, 0xe938);
            emit(c, r + 28, 0x00f0);
            emit(c, r + 30, 0xe918);
            emit(c, r + 32, 0x4f00);
            emit(c, r + 34, BX_LR);
            (r + 20, 4)
        } else {
            emit(c, p, 0xb500);
            emit(c, p + 2, 0xb087); // SUB sp,#28
            emit(c, p + 4, 0x9005);
            bl(c, p + 6, MASK);
            emit(c, p + 10, 0x9905);
            emit(c, p + 12, 0x4804);
            bl(c, p + 14, r);
            emit(c, r, 0xe8b0);
            emit(c, r + 2, 0x5ff0);
            emit(c, r + 4, mov(SP, IP));
            emit(c, r + 12, BX_LR);
            (r + 6, 1)
        };
        let (pc, reg) = status;
        emit(c, pc, reg << 3);
        emit(c, pc + 2, 0xbf08);
        emit(c, pc + 4, 0x2001);
        code
    }

    fn run(code: &[u8]) -> Option<Transfer> {
        derive(
            START as u64,
            |pc, dst, _| {
                let i = pc as usize;
                if let Some(values) = code.get(i..i + dst.len()) {
                    dst.copy_from_slice(values);
                    return true;
                }
                false
            },
            |pc, bb| {
                let first = u16::from_le_bytes([bb[0], bb[1]]);
                let second = u16::from_le_bytes([bb[2], bb[3]]);
                (first == 0xf000 && second & 0xf800 == 0xf800)
                    .then_some(pc + 4 + 2 * u64::from(second & 0x7ff))
            },
        )
    }

    fn diagnostic(code: &mut Code, p: usize, encoder: usize, target: usize) {
        for (i, x) in [0xb508, 0x4b04, 0x4804, 0x2201, 0x601a].iter().enumerate() {
            emit(code, p + 2 * i, *x);
        }
        bl(code, p + 10, encoder);
        bl(code, p + 14, target);
        emit(code, p + 18, 0xbf00);
    }

    #[test]
    fn thumb_context_one_level_only() {
        let mut code = [0_u8; END];
        let p = START;
        diagnostic(&mut code, p, MASK, RESTORE);
        emit(&mut code, p + 20, 0x88);
        emit(&mut code, p + 24, 0x40);
        let run = |code: &Code| {
            forwarder(
                p as u64,
                |address, dst, _| {
                    let a = address as usize;
                    dst.copy_from_slice(&code[a..a + dst.len()]);
                    true
                },
                |address, bytes| {
                    if bytes[0..2] != [0, 0xf0] || bytes[3] != 0xf8 {
                        return None;
                    }
                    Some(address + 4 + 2 * u64::from(bytes[2]))
                },
            )
        };
        assert_eq!(run(&code), Some((RESTORE as u64, 0x88)));
        for n in [0, 2, 4, 6, 8, 10, 14, 18, 20, 24] {
            let mut altered = code;
            emit(&mut altered, p + n, 0);
            assert_eq!(run(&altered), None);
        }
    }

    #[test]
    fn thumb_context_concrete_stack_and_link_slots() {
        for (veneer, sp, lr) in [(false, 32, 36), (true, 36, 16)] {
            let base = u64::from(BUFFER);
            assert_eq!(
                run(&fixture(veneer)),
                Some(Transfer {
                    restore: RESTORE as u64,
                    base,
                    end: base + if veneer { 44 } else { 40 },
                    sp: base + sp,
                    lr: base + lr,
                })
            );
        }
    }

    #[test]
    fn thumb_context_spill_slots_and_split_immediates() {
        // All 7-bit SUB SP sizes and 8-bit spill offsets. An in-frame
        // store must be paired with a load from the same word.
        let mut code = fixture(false);
        for frame in 0..128 {
            emit(&mut code, START + 2, 0xb080 | frame);
            for slot in 0..256 {
                emit(&mut code, START + 4, 0x9000 | slot);
                emit(&mut code, START + 10, 0x9900 | slot);
                assert_eq!(run(&code).is_some(), slot < frame, "{frame} {slot}");
                emit(&mut code, START + 10, 0x9900 | (slot ^ 1));
                assert_eq!(run(&code), None, "{frame} {slot}");
            }
        }

        // Each possible MOVT immediate, paired with a permutation of all
        // MOVW immediates. DDI 0403E.e A7.7.42 loads LR last in the
        // r8-r11,lr group. SP came from the second pre-decrementing LDR.
        let mut code = fixture(true);
        for hi in 0..=u16::MAX {
            let lo = hi.wrapping_mul(40503);
            mov_half(&mut code, START + 6, 0, 0xf240, lo);
            mov_half(&mut code, START + 12, 0, 0xf2c0, hi);
            let base = u64::from(hi) << 16 | u64::from(lo);
            let expected =
                (base != 0 && base.is_multiple_of(4)).then_some((base, base + 36, base + 16));
            assert_eq!(
                run(&code).map(|t| (t.base, t.sp, t.lr)),
                expected,
                "{base:x}"
            );
        }
    }

    const TEXT: u32 = 0x0800_0000;

    // Keep the test ELF's Cortex-M attributes. Replace the complete code
    // segment and drop the original exception index and other segments.
    fn image(code: &Code, kind: u8, flags: u8) -> crate::image::Image {
        let mut file = crate::discovery::thumb_call_fixture();
        file[16] = kind;
        file[24..28].copy_from_slice(&(TEXT | 1).to_le_bytes());
        file[44] = 1;
        for at in [68, 72, 0x274 + 40 + 20] {
            file[at..at + 4].copy_from_slice(&(END as u32).to_le_bytes());
        }
        file[76] = flags;
        file[0x274 + 80..0x274 + 120].fill(0);
        file[0x100..0x100 + END].copy_from_slice(code);
        crate::image::Image::open_snapshot_bytes("context.elf".as_ref(), file.into()).unwrap()
    }

    #[test]
    fn thumb_resume_marks_an_interrupted_scan_as_limited() {
        let code = fixture(false);
        let transfer = run(&code).unwrap();
        let image = image(&code, 2, 5);
        assert!(resume::scan(&image, transfer, None, &|| true).limited);
        assert!(!resume::scan(&image, transfer, None, &|| false).limited);
    }

    #[test]
    fn thumb_context_only_ends_the_proven_site_in_a_fixed_image() {
        use crate::analysis::{AnalysisProfile, Limits, analyze_function_with_profile};
        const HELPER: usize = 152;
        const ENCODER: usize = 184;
        #[track_caller]
        fn check(code: &Code, kind: u8, flags: u8, expected: bool) {
            let image = image(code, kind, flags);
            let graph = analyze_function_with_profile(
                &image,
                u64::from(TEXT),
                Limits {
                    max_instructions: 32,
                    max_blocks: 8,
                },
                AnalysisProfile::Current,
                None,
            )
            .unwrap();
            let call = graph
                .blocks
                .iter()
                .flat_map(|b| &b.instructions)
                .find(|r| r.address == u64::from(TEXT) + 2)
                .unwrap();
            assert_eq!(call.flow, "call");
            let evidence = graph
                .warnings
                .iter()
                .any(|s| s.contains("Thumb saved-context transfer"));
            assert_eq!(evidence, expected, "{:?}", graph.warnings);
            assert_eq!(call.successors.is_empty(), expected, "{:?}", graph.warnings);
        }
        for veneer in [false, true] {
            let mut code = fixture(veneer);
            if veneer {
                mov_half(&mut code, VENEER + 4, IP, 0xf2c0, (TEXT >> 16) as u16);
            }
            emit(&mut code, 0, 0xb510); // PUSH {r4,lr}
            bl(&mut code, 2, START);
            emit(&mut code, 6, 0xbd10); // POP {r4,pc}
            check(&code, 2, 5, false);
            emit(&mut code, 6, 0xdefe); // UDF
            check(&code, 2, 5, true);
            check(&code, 3, 5, false); // ET_DYN
            check(&code, 2, 7, false); // writable code and pool
            // Although the base is outside the code, the saved SP and
            // LR slots would be inside it.
            let mut alias = code;
            set_base(&mut alias, veneer, TEXT - 4);
            check(&alias, 2, 5, false);
            emit(&mut code, 0, 0xbf08); // IT EQ, skipped BL still continues
            check(&code, 2, 5, false);

            emit(&mut code, 0, 0x4b01); // LDR r3,[pc,#4]
            emit(&mut code, 6, 0xbf00); // NOP before the pool at +8
            code[8..12].copy_from_slice(&BUFFER.to_le_bytes());
            check(&code, 2, 5, true);

            // A store through the diagnostic helper must miss all words
            // read by the restore. The layouts read 10 and 11 words.
            emit(&mut code, 0, 0xb510);
            bl(&mut code, 2, HELPER);
            emit(&mut code, 6, 0xdefe);
            diagnostic(&mut code, HELPER, ENCODER, START);
            code[HELPER + 24..HELPER + 28].copy_from_slice(&TEXT.to_le_bytes());
            emit(&mut code, ENCODER, BX_LR);
            for offset in (0..=44).step_by(4) {
                code[HELPER + 20..HELPER + 24].copy_from_slice(&(BUFFER + offset).to_le_bytes());
                check(&code, 2, 5, offset >= if veneer { 44 } else { 40 });
            }
        }
    }

    #[test]
    fn thumb_context_rejects_live_lr_wrong_stack_and_transfer() {
        for (veneer, at, op) in [
            (false, RESTORE + 2, 0x1ff0), // no LR restored
            (true, RESTORE + 32, 0x0f00),
            (false, RESTORE + 4, mov(SP, 1)),
            (true, RESTORE + 18, mov(SP, 1)),
            (true, RESTORE + 34, 0x4700),
            (false, RESTORE + 12, 0x4700),
            (false, START + 10, 0x9906), // wrong spill slot
            (false, START + 16, 0xe800), // BLX
            (true, VENEER + 2, IP << 8), // non-Thumb pointer, including zero
            (true, VENEER + 8, BX_LR),
            (false, MASK, BX_LR),
        ] {
            let mut code = fixture(veneer);
            emit(&mut code, at, op);
            assert_eq!(run(&code), None, "offset {at}");
        }
    }

    #[test]
    fn thumb_context_rejects_truncation_alignment_and_wrap() {
        for (veneer, size) in [(false, 14), (true, 36)] {
            let code = fixture(veneer);
            for n in 0..RESTORE + size {
                assert_eq!(run(&code[..n]), None);
            }
            let mut code = code;
            set_base(&mut code, veneer, 0xffff_ffd4);
            assert!(run(&code).is_some());
            for ptr in [0u32, 1, BUFFER + 2, 0xffff_ffd8, u32::MAX - 3] {
                set_base(&mut code, veneer, ptr);
                assert_eq!(run(&code), None);
            }
        }
        for pc in [1, u64::MAX, 0xffff_fffe] {
            assert_eq!(derive(pc, |_, _, _| false, |_, _| None), None);
        }
    }
}
