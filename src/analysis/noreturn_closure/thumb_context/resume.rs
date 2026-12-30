//! Pair a checked restore with candidate saves in immutable code. This is
//! evidence about two byte sequences, not a global proof of reachability,
//! exclusive ownership of the buffer, or the absence of other writers.
use super::{BX_LR, IP, Reader, Transfer, mov};
use crate::analysis::{ArmLocation, ArmMode, Image};
use serde::Serialize;
use std::collections::BTreeSet;

#[derive(Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
struct Pair {
    call: u64,
    save: u64,
    veneer: Option<u64>,
    saved_link: u64,
    continuation: u64,
    initial_successor: u64,
    restored_successor: u64,
    scratch_below_sp: u8,
}

#[derive(Debug, Serialize)]
pub(in crate::analysis) struct Witness {
    restore: u64,
    helper: Option<u64>,
    frame: [u64; 2],
    sp_slot: u64,
    lr_slot: u64,
    candidates: BTreeSet<Pair>,
    pub(in crate::analysis) limited: bool,
    scope: &'static str,
}

impl<F, G> Reader<F, G>
where
    F: Fn(u64, &mut [u8], bool) -> bool,
    G: Fn(u64, &[u8]) -> Option<u64>,
{
    // Check the complete save body, the R0 setup, actual BL and, when
    // applicable, a non-linking veneer. Reconstruct slots independently
    // from store order and require agreement with every restore offset.
    fn pair(&self, call: u64, t: Transfer) -> Option<Pair> {
        if call & 1 != 0 || call >= 0xefff_fff8 || t.base & 3 != 0 || t.base == 0 {
            return None;
        }
        let callee = self.call(call)?;
        let pc = call + 4;
        let (save, veneer, base, sp, lr, size, scratch, cmp, kind, words): (
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            &[u16],
        ) = match t.end.checked_sub(t.base)? {
            40 => {
                // IP holds the original SP. STMIA saves r4-r12,lr.
                self.require(pc, mov(4, 0))?;
                (
                    callee,
                    None,
                    self.literal(call.checked_sub(2)?)?,
                    32,
                    36,
                    40,
                    0,
                    pc + 2,
                    0xd100,
                    &[mov(IP, 13), 0xe8a0, 0x5ff0, 0xf04f, 0, BX_LR],
                )
            }
            44 => {
                let ptr = self.split(callee, callee + 4, IP)?;
                self.require(callee + 8, 0x4700 | (IP << 3))?;
                if ptr & 1 == 0 {
                    return None;
                }
                // STMIA r8-r11,lr and r4-r7, store pre-push SP, then
                // the spare word. PUSH/POP uses two scratch stack words.
                (
                    ptr - 1,
                    Some(callee),
                    self.split(call.checked_sub(8)?, call - 4, 0)?,
                    36,
                    16,
                    44,
                    8,
                    pc,
                    0xd000,
                    &[
                        0xe8a0, 0x4f00, 0xc0f0, 0xf840, 0xdb04, 0xb501, 0xf3af, 0x8000, 0xe8bd,
                        0x4002, 0xc101, 0x2000, BX_LR,
                    ],
                )
            }
            _ => return None,
        };
        if base != t.base
            || base + sp != t.sp
            || base + lr != t.lr
            || base + size != t.end
            || t.end > u64::from(u32::MAX)
        {
            return None;
        }
        for (i, &word) in words.iter().enumerate() {
            self.require(save + 2 * i as u64, word)?;
        }
        self.require(cmp, 0x2800)?; // CMP r0,#0
        let cond = self.half(cmp + 2)?;
        if cond & 0xff00 != kind {
            return None;
        }
        // B<cond> reads its own PC+4, with signed halfword displacement.
        // Save returns zero. The checked restore maps even status zero to one.
        let branch = (cmp + 6).checked_add_signed(i64::from(cond as i8) * 2)?;
        let fall = cmp + 4;
        self.half(branch)?;
        self.half(fall)?;
        if branch == fall {
            return None;
        }
        let (initial_successor, restored_successor) = if kind == 0xd000 {
            (branch, fall)
        } else {
            (fall, branch)
        };
        Some(Pair {
            call,
            save,
            veneer,
            saved_link: pc | 1,
            continuation: pc,
            initial_successor,
            restored_successor,
            scratch_below_sp: scratch,
        })
    }
}

pub(in crate::analysis) fn scan(
    image: &Image,
    t: Transfer,
    helper: Option<u64>,
    stop: &impl Fn() -> bool,
) -> Witness {
    let mut out = Witness {
        restore: t.restore,
        helper,
        frame: [t.base, t.end],
        sp_slot: t.sp,
        lr_slot: t.lr,
        candidates: BTreeSet::new(),
        limited: false,
        scope: "Candidate halfword sequences only. Requires unpredicated execution at the decoded boundaries, valid disjoint stack and frame, successful accesses, same live save generation and unchanged saved words through restore. No completeness, uniqueness, reachability or ordinary return follows.",
    };
    let reader = Reader {
        read: |at: u64, bytes: &mut [u8], code: bool| {
            let end = at + bytes.len() as u64;
            end <= 1 << 32
                && (!code
                    || (!image.arm32_weak_function(at)
                        && image
                            .arm32_symbol_mode(at)
                            .is_none_or(|m| m == ArmMode::Thumb)
                        && image
                            .arm32_location(at)
                            .is_none_or(|m| m == ArmLocation::Code(ArmMode::Thumb))))
                && image.arm32_code_is_final(at, end)
                && image.read_static_arm32_dispatch(at, bytes).is_some()
        },
        bl: |pc: u64, bytes: &[u8]| {
            let (target, mode) = crate::arm32::direct_call(ArmMode::Thumb, bytes, pc)?;
            (mode == ArmMode::Thumb).then_some(target)
        },
    };
    let mut left = 2 * 1024 * 1024usize;
    let mut probes = 32768usize;
    let mut buf = [0u8; 4096];
    for s in &image.info.segments {
        if !s.executable || s.writable || !s.readable || s.address >= 1 << 32 {
            continue;
        }
        let end = s
            .address
            .saturating_add(s.file_size.min(s.memory_size))
            .min(1 << 32);
        let mut p = (s.address + 1) & !1;
        while p + 4 <= end {
            if left < 4 || stop() {
                out.limited = true;
                return out;
            }
            let n = ((end - p).min(buf.len() as u64) as usize).min(left) & !1;
            left -= n - 2;
            if image.read_static_arm32_dispatch(p, &mut buf[..n]).is_some() {
                for i in (0..n - 2).step_by(2) {
                    if buf[i + 1] & 0xf8 != 0xf0 || buf[i + 3] & 0xd0 != 0xd0 {
                        continue;
                    }
                    if probes == 0 || out.candidates.len() >= 64 {
                        out.limited = true;
                        return out;
                    }
                    probes -= 1;
                    if let Some(pair) = reader.pair(p + i as u64, t) {
                        out.candidates.insert(pair);
                    }
                }
            }
            // Overlap the last halfword to cover a BL split across chunks.
            p += (n - 2) as u64;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    fn words(mem: &mut [u8], at: usize, values: &[u16]) {
        for (i, v) in values.iter().enumerate() {
            mem[at + i * 2..at + i * 2 + 2].copy_from_slice(&v.to_le_bytes());
        }
    }
    fn check(mem: &[u8], t: Transfer) -> Option<Pair> {
        Reader {
            read: |a: u64, b: &mut [u8], _: bool| {
                let Some(v) = mem.get(a as usize..a as usize + b.len()) else {
                    return false;
                };
                b.copy_from_slice(v);
                true
            },
            bl: |pc, bytes: &[u8]| {
                let (target, mode) = crate::arm32::direct_call(ArmMode::Thumb, bytes, pc)?;
                (mode == ArmMode::Thumb).then_some(target)
            },
        }
        .pair(0x20, t)
    }
    fn sample() -> ([u8; 256], Transfer) {
        let mut mem = [0u8; 256];
        // literal @0x40, BL 0x80, BNE -10 from 0x2c
        words(
            &mut mem,
            0x1e,
            &[0x4808, 0xf000, 0xf82e, 0x4604, 0x2800, 0xd1fb],
        );
        words(&mut mem, 0x40, &[0x1000, 0x2000]);
        words(&mut mem, 0x80, &[0x46ec, 0xe8a0, 0x5ff0, 0xf04f, 0, BX_LR]);
        let base = 0x20001000;
        (
            mem,
            Transfer {
                restore: 0x90,
                base,
                end: base + 40,
                sp: base + 32,
                lr: base + 36,
            },
        )
    }
    #[test]
    fn thumb_resume_maps_both_status_paths() {
        let (mut mem, t) = sample();
        words(&mut mem, 0x28, &[0xd1f8]);
        let p = check(&mem, t).unwrap();
        assert_eq!((p.save, p.saved_link, p.continuation), (0x80, 0x25, 0x24));
        assert_eq!((p.initial_successor, p.restored_successor), (0x2a, 0x1c));
        assert!(check(&mem, Transfer { lr: t.sp, ..t }).is_none());
        assert!(check(&mem, Transfer { sp: t.lr, ..t }).is_none());
        assert!(
            check(
                &mem,
                Transfer {
                    end: t.end - 4,
                    ..t
                }
            )
            .is_none()
        );
        for i in [
            0x1e, 0x20, 0x22, 0x24, 0x26, 0x29, 0x40, 0x80, 0x82, 0x84, 0x86, 0x88, 0x8a,
        ] {
            let mut bad = mem;
            bad[i] ^= 1;
            assert!(check(&bad, t).is_none(), "{i:x}");
        }
    }
    #[test]
    fn thumb_resume_checks_split_immediate_and_veneer() {
        let (mut mem, t) = sample();
        words(
            &mut mem,
            0x18,
            &[0xf241, 0, 0xf2c2, 0, 0xf000, 0xf82e, 0x2800, 0xd008],
        );
        words(&mut mem, 0x80, &[0xf240, 0x0ca1, 0xf2c0, 0x0c00, 0x4760]);
        words(
            &mut mem,
            0xa0,
            &[
                0xe8a0, 0x4f00, 0xc0f0, 0xf840, 0xdb04, 0xb501, 0xf3af, 0x8000, 0xe8bd, 0x4002,
                0xc101, 0x2000, BX_LR,
            ],
        );
        let t = Transfer {
            end: t.base + 44,
            lr: t.base + 16,
            sp: t.base + 36,
            ..t
        };
        let p = check(&mem, t).unwrap();
        assert_eq!(p.veneer, Some(0x80));
        assert_eq!((p.initial_successor, p.restored_successor), (0x3a, 0x28));
        for i in [0x18, 0x1c, 0x82, 0x88, 0xa2, 0xa8, 0xb2, 0xb8] {
            let mut bad = mem;
            bad[i] ^= 1;
            assert!(check(&bad, t).is_none(), "{i:x}");
        }
    }
}
