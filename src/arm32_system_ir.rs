//! ARM32 system instructions as named side effects (`Effect::Arm32System`),
//! from IR schema 61. Earlier schemas leave them opaque.
//!
//! - `SVC #imm` and `BKPT #imm` (16-bit Thumb and A32).
//! - `CPSID` and `CPSIE` (16-bit Thumb, and A32 without a mode change).
//! - The hints `YIELD`, `WFE`, `WFI` and `SEV` (16-bit and 32-bit Thumb,
//!   A32 without a condition).
//! - `DMB`, `DSB` and `ISB` (32-bit Thumb and A32).
//! - `MRS` and `MSR` of the M-profile special registers (32-bit Thumb):
//!   APSR, IPSR, EPSR, XPSR and their combinations, MSP, PSP, PRIMASK,
//!   BASEPRI, BASEPRI_MAX, FAULTMASK, CONTROL. A32 `MRS` of CPSR or SPSR,
//!   and A32 `MSR` of the CPSR flags (`CPSR_f`) from a register.
//!
//! Each is lifted only where the graph recorded the instruction's own flow:
//! the next instruction, or for SVC and BKPT a trap or the next
//! instruction.

use super::{Arm32SystemOp, ArmMode, Effect, InstructionRecord, LiftStatus, read, register};

type Lifted = (LiftStatus, Vec<Effect>);

const PC: u32 = 15;
const SP: u32 = 13;

pub(super) fn lift(mode: ArmMode, bytes: &[u8], record: &InstructionRecord) -> Option<Lifted> {
    let effect = match (mode, bytes) {
        (ArmMode::Thumb, &[lo, hi]) => thumb16(u16::from_le_bytes([lo, hi])),
        (ArmMode::Thumb, &[b0, b1, b2, b3]) => {
            thumb32(u16::from_le_bytes([b0, b1]), u16::from_le_bytes([b2, b3]))
        }
        (ArmMode::Arm, &[b0, b1, b2, b3]) => a32(u32::from_le_bytes([b0, b1, b2, b3])),
        _ => None,
    }?;
    let next = u64::from((record.address as u32).wrapping_add(record.size));
    let falls_through = record.flow == "next" && record.successors[..] == [next];
    let trap = matches!(
        effect,
        Effect::Arm32System {
            op: Arm32SystemOp::SupervisorCall | Arm32SystemOp::Breakpoint,
            ..
        }
    );
    if !(falls_through || trap && record.flow == "trap" && record.successors.is_empty()) {
        return None;
    }
    Some((LiftStatus::Exact, vec![effect]))
}

fn system(op: Arm32SystemOp, name: &str, immediate: Option<u16>) -> Effect {
    Effect::Arm32System {
        op,
        name: name.to_owned(),
        immediate,
        source: None,
        destination: None,
    }
}

fn hint(number: u32) -> Option<Effect> {
    let name = match number {
        1 => "yield",
        2 => "wfe",
        3 => "wfi",
        4 => "sev",
        _ => return None,
    };
    Some(system(Arm32SystemOp::Hint, name, None))
}

/// CPSID or CPSIE with the A, I and F bits `flags`.
fn interrupt_mask(disable: bool, flags: u32) -> Option<Effect> {
    let name = match (disable, flags) {
        (_, 0) => return None,
        (true, 0b010) => "disable_irq".to_owned(),
        (false, 0b010) => "enable_irq".to_owned(),
        (true, 0b001) => "disable_fault_irq".to_owned(),
        (false, 0b001) => "enable_fault_irq".to_owned(),
        _ => {
            let letters: String = [(0b100, 'a'), (0b010, 'i'), (0b001, 'f')]
                .into_iter()
                .filter(|&(bit, _)| flags & bit != 0)
                .map(|(_, letter)| letter)
                .collect();
            format!("{}_{letters}", if disable { "cpsid" } else { "cpsie" })
        }
    };
    Some(system(Arm32SystemOp::InterruptMask, &name, None))
}

fn thumb16(halfword: u16) -> Option<Effect> {
    let word = u32::from(halfword);
    match halfword {
        0xdf00..=0xdfff => Some(system(
            Arm32SystemOp::SupervisorCall,
            "svc",
            Some(halfword & 0xff),
        )),
        0xbe00..=0xbeff => Some(system(
            Arm32SystemOp::Breakpoint,
            "bkpt",
            Some(halfword & 0xff),
        )),
        // CPS: 1011 0110 011 im 0 A I F.
        _ if halfword & 0xffe8 == 0xb660 => interrupt_mask(word & 0x10 != 0, word & 7),
        // Hints: 1011 1111 hint 0000.
        _ if halfword & 0xff0f == 0xbf00 => hint((word >> 4) & 0xf),
        _ => None,
    }
}

/// The M-profile special register an `MRS` or `MSR` SYSm names.
fn special_register(sysm: u16) -> Option<&'static str> {
    Some(match sysm {
        0 => "apsr",
        1 => "iapsr",
        2 => "eapsr",
        3 => "xpsr",
        5 => "ipsr",
        6 => "epsr",
        7 => "iepsr",
        8 => "msp",
        9 => "psp",
        16 => "primask",
        17 => "basepri",
        18 => "basepri_max",
        19 => "faultmask",
        20 => "control",
        _ => return None,
    })
}

fn thumb32(first: u16, second: u16) -> Option<Effect> {
    // Hints: 1111 0011 1010 1111 | 1000 0000 hint.
    if first == 0xf3af && second & 0xff00 == 0x8000 {
        return hint(u32::from(second & 0xff));
    }
    // Barriers: 1111 0011 1011 1111 | 1000 1111 01op option.
    if first == 0xf3bf && second & 0xffc0 == 0x8f40 {
        let name = match (second >> 4) & 3 {
            0 => "dsb",
            1 => "dmb",
            2 => "isb",
            _ => return None,
        };
        return Some(system(Arm32SystemOp::Barrier, name, Some(second & 0xf)));
    }
    // MRS Rd, spec_reg: 1111 0011 1110 1111 | 1000 Rd SYSm.
    if first == 0xf3ef && second & 0xf000 == 0x8000 {
        let rd = u32::from((second >> 8) & 0xf);
        let name = special_register(second & 0xff)?;
        if rd == SP || rd == PC {
            return None;
        }
        return Some(Effect::Arm32System {
            op: Arm32SystemOp::ReadRegister,
            name: name.to_owned(),
            immediate: None,
            source: None,
            destination: Some(register(rd)),
        });
    }
    // MSR spec_reg, Rn: 1111 0011 1000 Rn | 1000 mask 00 SYSm. Only the
    // full writes: mask 0b10 (APSR_nzcvq for the xPSR forms, required for
    // the others).
    if first & 0xfff0 == 0xf380 && second & 0xff00 == 0x8800 {
        let rn = u32::from(first & 0xf);
        let sysm = second & 0xff;
        if rn == SP || rn == PC || !matches!(sysm, 0 | 8 | 9 | 16..=20) {
            return None;
        }
        return Some(Effect::Arm32System {
            op: Arm32SystemOp::WriteRegister,
            name: special_register(sysm)?.to_owned(),
            immediate: None,
            source: Some(read(rn)),
            destination: None,
        });
    }
    None
}

fn a32(word: u32) -> Option<Effect> {
    if let Some(barrier) = a32_barrier(word) {
        return Some(barrier);
    }
    let condition = word >> 28;
    // CPS without a mode change: 1111 0001 0000 imod 0 0 0000 000 A I F 0 00000.
    if word & 0xfff3_fe3f == 0xf100_0000 {
        let imod = (word >> 18) & 3;
        return match imod {
            2 | 3 => interrupt_mask(imod == 3, (word >> 6) & 7),
            _ => None,
        };
    }
    if condition != 14 {
        return None;
    }
    // SVC: cond 1111 imm24 (an immediate above 16 bits is not modeled).
    if word & 0x0f00_0000 == 0x0f00_0000 {
        let immediate = u16::try_from(word & 0x00ff_ffff).ok()?;
        return Some(system(
            Arm32SystemOp::SupervisorCall,
            "svc",
            Some(immediate),
        ));
    }
    // BKPT: cond 0001 0010 imm12 0111 imm4.
    if word & 0x0ff0_00f0 == 0x0120_0070 {
        let immediate = (((word >> 8) & 0xfff) << 4 | (word & 0xf)) as u16;
        return Some(system(Arm32SystemOp::Breakpoint, "bkpt", Some(immediate)));
    }
    // Hints: cond 0011 0010 0000 1111 0000 hint.
    if word & 0x0fff_ff00 == 0x0320_f000 {
        return hint(word & 0xff);
    }
    // MRS Rd, CPSR or SPSR: cond 0001 0R00 1111 Rd 0000 0000 0000.
    if word & 0x0fbf_0fff == 0x010f_0000 {
        let rd = (word >> 12) & 0xf;
        if rd == SP || rd == PC {
            return None;
        }
        let name = if word & 0x0040_0000 != 0 {
            "spsr"
        } else {
            "cpsr"
        };
        return Some(Effect::Arm32System {
            op: Arm32SystemOp::ReadRegister,
            name: name.to_owned(),
            immediate: None,
            source: None,
            destination: Some(register(rd)),
        });
    }
    if let Some(effect) = coprocessor(word, false) {
        return effect;
    }
    // MSR CPSR_f, Rn: cond 0001 0010 1000 1111 0000 0000 Rn.
    if word & 0x0fff_fff0 == 0x0128_f000 {
        let rn = word & 0xf;
        if rn == PC {
            return None;
        }
        return Some(Effect::Arm32System {
            op: Arm32SystemOp::WriteRegister,
            name: "cpsr_f".to_owned(),
            immediate: None,
            source: Some(read(rn)),
            destination: None,
        });
    }
    None
}
/// MCR, MRC and CDP on a coprocessor other than 10 and 11 (the
/// floating-point and SIMD encodings): cond 1110 opc1 L CRn Rt coproc
/// opc2 op CRm in A32, and the same bits after `1110 1110` in the T32
/// encoding T1. `None` when the word is no such instruction, `Some(None)`
/// when it is one this IR does not model: the PC as the transfer register,
/// the SP as the destination of a read, and in Thumb (`thumb`) the SP as
/// either transfer register, which is UNPREDICTABLE there.
fn coprocessor(word: u32, thumb: bool) -> Option<Option<Effect>> {
    if word & 0x0f00_0000 != 0x0e00_0000 || (word >> 8) & 0xe == 0xa {
        return None;
    }
    let coproc = (word >> 8) & 15;
    let crn = (word >> 16) & 15;
    let rt = (word >> 12) & 15;
    let opc2 = (word >> 5) & 7;
    let crm = word & 15;
    if word & 0x10 == 0 {
        let opc1 = (word >> 20) & 15;
        return Some(Some(system(
            Arm32SystemOp::CoprocessorOperation,
            &format!("p{coproc}_{opc1}_c{rt}_c{crn}_c{crm}_{opc2}"),
            None,
        )));
    }
    let name = format!("p{coproc}_{}_c{crn}_c{crm}_{opc2}", (word >> 21) & 7);
    if rt == PC || (thumb && rt == SP) {
        return Some(None);
    }
    Some(if word & 0x0010_0000 == 0 {
        Some(Effect::Arm32System {
            op: Arm32SystemOp::CoprocessorWrite,
            name,
            immediate: None,
            source: Some(read(rt)),
            destination: None,
        })
    } else if rt == SP {
        None
    } else {
        Some(Effect::Arm32System {
            op: Arm32SystemOp::CoprocessorRead,
            name,
            immediate: None,
            source: None,
            destination: Some(register(rt)),
        })
    })
}

/// The Thumb coprocessor layer (semantic profile bit 85): `MCR`, `MRC` or
/// `CDP` in the T32 encoding T1 (first halfword 0xEE00 to 0xEEFF) on a
/// coprocessor other than 10 and 11, as the effect its A32 form is. The
/// record must continue at the next instruction. The unconditional T2
/// forms (`MCR2`, `MRC2`, `CDP2`, first halfword 0xFE00 to 0xFEFF), `LDC`,
/// `STC`, `MCRR` and `MRRC` (0xEC00 to 0xEDFF) and Advanced SIMD data
/// processing (0xEF00 to 0xEFFF) are not modeled, here or in A32.
pub(super) fn lift_thumb_coprocessor(
    mode: ArmMode,
    bytes: &[u8],
    record: &InstructionRecord,
) -> Option<Lifted> {
    let (ArmMode::Thumb, &[b0, b1, b2, b3]) = (mode, bytes) else {
        return None;
    };
    let first = u16::from_le_bytes([b0, b1]);
    let second = u16::from_le_bytes([b2, b3]);
    if first & 0xff00 != 0xee00 {
        return None;
    }
    let effect = coprocessor((u32::from(first) << 16) | u32::from(second), true)??;
    let next = u64::from((record.address as u32).wrapping_add(record.size));
    (record.flow == "next" && record.successors[..] == [next])
        .then(|| (LiftStatus::Exact, vec![effect]))
}

/// DMB, DSB and ISB in A32 have no condition: 1111 0101 0111 1111 1111
/// 0000 01op option.
fn a32_barrier(word: u32) -> Option<Effect> {
    if word & 0xffff_ffc0 != 0xf57f_f040 {
        return None;
    }
    let name = match (word >> 4) & 3 {
        0 => "dsb",
        1 => "dmb",
        2 => "isb",
        _ => return None,
    };
    Some(system(
        Arm32SystemOp::Barrier,
        name,
        Some((word & 0xf) as u16),
    ))
}

#[cfg(test)]
mod tests {
    use super::super::{ARM32_INDIRECT_IR_SCHEMA_VERSION, lift_record};
    use super::*;

    fn lifted(mode: ArmMode, hex: &str, flow: &str, schema: u32) -> (LiftStatus, Vec<Effect>) {
        let size = (hex.len() / 2) as u32;
        let record = InstructionRecord {
            address: 0x1000,
            size,
            bytes: crate::analysis::RecordBytes::from_hex(hex).unwrap(),
            text: String::new(),
            flow: flow.to_owned().into(),
            successors: if flow == "next" {
                smallvec::smallvec![0x1000 + u64::from(size)]
            } else {
                smallvec::SmallVec::new()
            },
            jump_table: None,
            go_call: None,
            pe_import: None,
            xbe_kernel_import: None,
            thumb_it: None,
        };
        let lifted = lift_record(&record, mode, schema);
        (lifted.status, lifted.effects)
    }

    fn check(mode: ArmMode, hex: &str, flow: &str, expected: Effect) {
        assert_eq!(
            lifted(mode, hex, flow, ARM32_INDIRECT_IR_SCHEMA_VERSION),
            (LiftStatus::Exact, vec![expected]),
            "{hex}"
        );
        let (status, _) = lifted(mode, hex, flow, ARM32_INDIRECT_IR_SCHEMA_VERSION - 1);
        assert_ne!(status, LiftStatus::Exact, "{hex} before schema 61");
    }

    #[test]
    fn thumb_supervisor_calls_breakpoints_masks_and_hints_are_named() {
        use Arm32SystemOp::{Breakpoint, Hint, InterruptMask, SupervisorCall};
        let thumb = ArmMode::Thumb;
        check(
            thumb,
            "00df",
            "trap",
            system(SupervisorCall, "svc", Some(0)),
        );
        check(
            thumb,
            "01df",
            "next",
            system(SupervisorCall, "svc", Some(1)),
        );
        check(
            thumb,
            "abbe",
            "trap",
            system(Breakpoint, "bkpt", Some(0xab)),
        );
        check(
            thumb,
            "72b6",
            "next",
            system(InterruptMask, "disable_irq", None),
        );
        check(
            thumb,
            "62b6",
            "next",
            system(InterruptMask, "enable_irq", None),
        );
        check(
            thumb,
            "71b6",
            "next",
            system(InterruptMask, "disable_fault_irq", None),
        );
        check(
            thumb,
            "61b6",
            "next",
            system(InterruptMask, "enable_fault_irq", None),
        );
        check(thumb, "30bf", "next", system(Hint, "wfi", None));
        check(thumb, "20bf", "next", system(Hint, "wfe", None));
        check(thumb, "40bf", "next", system(Hint, "sev", None));
        check(thumb, "10bf", "next", system(Hint, "yield", None));
        check(thumb, "aff30380", "next", system(Hint, "wfi", None));
        // A call the graph continues after no differently from its record.
        let (status, _) = lifted(thumb, "00df", "branch", ARM32_INDIRECT_IR_SCHEMA_VERSION);
        assert_ne!(status, LiftStatus::Exact);
    }

    #[test]
    fn barriers_and_special_registers_are_named() {
        use Arm32SystemOp::{Barrier, ReadRegister, WriteRegister};
        let thumb = ArmMode::Thumb;
        check(thumb, "bff34f8f", "next", system(Barrier, "dsb", Some(0xf)));
        check(thumb, "bff35f8f", "next", system(Barrier, "dmb", Some(0xf)));
        check(thumb, "bff36f8f", "next", system(Barrier, "isb", Some(0xf)));
        let read_register = |name: &str, rd| Effect::Arm32System {
            op: ReadRegister,
            name: name.to_owned(),
            immediate: None,
            source: None,
            destination: Some(register(rd)),
        };
        let write_register = |name: &str, rn| Effect::Arm32System {
            op: WriteRegister,
            name: name.to_owned(),
            immediate: None,
            source: Some(read(rn)),
            destination: None,
        };
        // mrs r0, primask; mrs r3, basepri; msr basepri, r3; msr psp, r0;
        // msr control, r0.
        check(thumb, "eff31080", "next", read_register("primask", 0));
        check(thumb, "eff31183", "next", read_register("basepri", 3));
        check(thumb, "83f31188", "next", write_register("basepri", 3));
        check(thumb, "80f30988", "next", write_register("psp", 0));
        check(thumb, "80f31488", "next", write_register("control", 0));
        // An unknown SYSm and SP as the destination stay unmodeled.
        assert!(thumb32(0xf3ef, 0x8015).is_none());
        assert!(thumb32(0xf3ef, 0x8d10).is_none());
        let arm = ArmMode::Arm;
        check(arm, "00000fe1", "next", read_register("cpsr", 0));
        check(arm, "01f028e1", "next", write_register("cpsr_f", 1));
        check(
            arm,
            "03f020e3",
            "next",
            system(Arm32SystemOp::Hint, "wfi", None),
        );
        check(arm, "4ff07ff5", "next", system(Barrier, "dsb", Some(0xf)));
        check(
            arm,
            "800008f1",
            "next",
            interrupt_mask(false, 0b010).unwrap(),
        );
        check(
            arm,
            "c0000cf1",
            "next",
            interrupt_mask(true, 0b011).unwrap(),
        );
        check(
            arm,
            "123400ef",
            "trap",
            system(Arm32SystemOp::SupervisorCall, "svc", Some(0x3412)),
        );
        // A conditional hint is not modeled.
        assert!(a32(0x0320_f003).is_none());
    }

    #[test]
    fn a32_coprocessor_transfers_are_named() {
        use Arm32SystemOp::{CoprocessorOperation, CoprocessorRead, CoprocessorWrite};
        let arm = ArmMode::Arm;
        // mrc p15, 0, r0, c1, c0, 0; mcr p15, 0, r0, c7, c5, 6 (u-boot's
        // reset path: read SCTLR, invalidate the branch predictor).
        check(
            arm,
            "100f11ee",
            "next",
            Effect::Arm32System {
                op: CoprocessorRead,
                name: "p15_0_c1_c0_0".to_owned(),
                immediate: None,
                source: None,
                destination: Some(register(0)),
            },
        );
        check(
            arm,
            "d50f07ee",
            "next",
            Effect::Arm32System {
                op: CoprocessorWrite,
                name: "p15_0_c7_c5_6".to_owned(),
                immediate: None,
                source: Some(read(0)),
                destination: None,
            },
        );
        check(
            arm,
            "430f12ee",
            "next",
            system(CoprocessorOperation, "p15_1_c0_c2_c3_2", None),
        );
        assert_eq!(
            CoprocessorWrite.coprocessor_call("p15_0_c7_c5_6"),
            Some(("__arm_mcr", "15, 0, ".to_owned(), ", 7, 5, 6".to_owned()))
        );
        assert_eq!(
            CoprocessorRead.coprocessor_call("p15_0_c1_c0_0").unwrap().1,
            "15, 0, 1, 0, 0"
        );
        assert!(CoprocessorWrite.writes_memory() && !CoprocessorRead.writes_memory());
        // The PC as the transfer register, a condition, and coprocessor 10
        // (VMOV) stay unmodeled.
        assert!(a32(0xee01_ff10).is_none());
        assert!(a32(0x1e01_0f10).is_none());
        assert!(a32(0xee01_0a10).is_none());
    }

    #[test]
    fn the_operations_name_what_they_change() {
        use Arm32SystemOp::*;
        assert_eq!(
            SupervisorCall.reads(),
            ["arm_r0", "arm_r1", "arm_r2", "arm_r3"]
        );
        assert_eq!(
            SupervisorCall.results("svc"),
            ["arm_r0", "arm_r1", "arm_r2", "arm_r3", "arm_r12", "arm_r14"]
        );
        assert!(SupervisorCall.writes_nzcv("svc") && SupervisorCall.writes_memory());
        assert_eq!(WriteRegister.results("psp"), ["arm_r13"]);
        assert!(WriteRegister.results("basepri").is_empty());
        assert!(WriteRegister.writes_nzcv("apsr") && !WriteRegister.writes_nzcv("primask"));
        for op in [Breakpoint, InterruptMask, Hint, Barrier, ReadRegister] {
            assert!(op.results("x").is_empty() && op.reads().is_empty());
            assert!(!op.writes_nzcv("x") && !op.writes_memory());
        }
        assert_eq!(SupervisorCall.intrinsic("svc", Some(0)), "__svc_0x0");
        assert_eq!(
            InterruptMask.intrinsic("disable_irq", None),
            "__disable_irq"
        );
        assert_eq!(Barrier.intrinsic("dsb", Some(0xf)), "__dsb_0xf");
        assert_eq!(ReadRegister.intrinsic("primask", None), "__mrs_primask");
        assert_eq!(WriteRegister.intrinsic("basepri", None), "__msr_basepri");
    }
}
