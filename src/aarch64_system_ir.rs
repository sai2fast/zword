//! A64 system instructions first lifted by IR schema 47: system register
//! reads and writes, PSTATE field writes, the SYS and SYSL maintenance
//! instructions, barriers, hints and the exception-generating calls SVC,
//! HVC and SMC. Encodings follow the Arm A-profile A64 ISA (DDI 0602,
//! "System instructions" and "Exception generation"), register names the
//! Arm Architecture Reference Manual (DDI 0487, D23 and C5).
//!
//! What the instruction word holds is observed: the encoding of the
//! register, the barrier option, the hint number, the immediate. The value
//! of a system register is not: a read is an input of the function named by
//! its register, and a write an effect that the pseudocode keeps. Registers
//! that the IR already tracks as state (NZCV, FPCR, FPSR, DIT) or whose
//! writes change what other instructions mean (SPSel, SP_EL0, SVCR) are not
//! lifted here and stay opaque.

use super::{Aarch64SystemOp, Effect, LiftStatus, Location, RegisterSlice, Value};

/// The fields of a word in the system instruction class
/// (`1101 0101 00 L op0 op1 CRn CRm op2 Rt`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SystemWord {
    read: bool,
    op0: u32,
    op1: u32,
    crn: u32,
    crm: u32,
    op2: u32,
    rt: u32,
}

impl SystemWord {
    fn decode(word: u32) -> Option<Self> {
        (word & 0xffc0_0000 == 0xd500_0000).then_some(Self {
            read: word & (1 << 21) != 0,
            op0: (word >> 19) & 3,
            op1: (word >> 16) & 7,
            crn: (word >> 12) & 15,
            crm: (word >> 8) & 15,
            op2: (word >> 5) & 7,
            rt: word & 31,
        })
    }
}

/// Lift one word. `format` is the image format (`macho`, `elf`, ...): it
/// names the system call convention of SVC.
pub(super) fn lift(word: u32, format: &str) -> Option<(LiftStatus, Vec<Effect>)> {
    if let Some(effect) = exception_call(word, format) {
        return Some((LiftStatus::Exact, vec![effect]));
    }
    let fields = SystemWord::decode(word)?;
    let effect = match fields.op0 {
        2 | 3 => register_access(fields)?,
        1 => system_instruction(fields)?,
        _ if fields.read => return None,
        _ => match fields.crn {
            2 if fields.rt == 31 => hint(fields)?,
            3 if fields.rt == 31 => barrier(fields)?,
            4 if fields.rt == 31 => pstate(fields)?,
            _ => return None,
        },
    };
    Some((LiftStatus::Exact, vec![effect]))
}

/// IR schema 61: `MRS` and `MSR` on `FPCR`, `FPSR` and `NZCV`.
///
/// Reading copies the named system state into `Xt` (or discards into `XZR`)
/// without disturbing `sp` or any other register; writing reads `Xt` (or zero
/// for `XZR`) and updates only the named system state.
pub(super) fn lift_fp_status_or_nzcv(word: u32) -> Option<(LiftStatus, Vec<Effect>)> {
    let fields = SystemWord::decode(word)?;
    let name = match (fields.op0, fields.op1, fields.crn, fields.crm, fields.op2) {
        (3, 3, 4, 2, 0) => "nzcv",
        (3, 3, 4, 4, 0) => "fpcr",
        (3, 3, 4, 4, 1) => "fpsr",
        _ => return None,
    };
    let eff = if fields.read {
        effect(
            Aarch64SystemOp::ReadRegister,
            name.to_owned(),
            None,
            None,
            x_slice(fields.rt),
        )
    } else {
        effect(
            Aarch64SystemOp::WriteRegister,
            name.to_owned(),
            None,
            Some(x_value(fields.rt)),
            None,
        )
    };
    Some((LiftStatus::Exact, vec![eff]))
}

fn x_slice(number: u32) -> Option<RegisterSlice> {
    (number < 31).then(|| RegisterSlice {
        root: format!("x{number}").into(),
        low_bit: 0,
        bits: 64,
    })
}

fn x_value(number: u32) -> Value {
    match x_slice(number) {
        Some(slice) => Value::Read {
            location: Box::new(Location::Register { slice }),
        },
        None => Value::Constant { value: 0, bits: 64 },
    }
}

fn effect(
    op: Aarch64SystemOp,
    name: String,
    immediate: Option<u16>,
    source: Option<Value>,
    destination: Option<RegisterSlice>,
) -> Effect {
    Effect::Aarch64System {
        op,
        name,
        immediate,
        source,
        destination,
    }
}

/// SVC, HVC and SMC (`1101 0100 000 imm16 000 LL`, LL = 1, 2, 3).
fn exception_call(word: u32, format: &str) -> Option<Effect> {
    if word & 0xffe0_001c != 0xd400_0000 {
        return None;
    }
    let op = match word & 3 {
        1 => Aarch64SystemOp::SupervisorCall,
        2 => Aarch64SystemOp::HypervisorCall,
        3 => Aarch64SystemOp::SecureMonitorCall,
        _ => return None,
    };
    let immediate = ((word >> 5) & 0xffff) as u16;
    let name = match op {
        // Darwin passes the number in X16 (Mach-O images); Linux and the
        // BSDs in X8.
        Aarch64SystemOp::SupervisorCall if format == "macho" => "darwin_svc",
        Aarch64SystemOp::SupervisorCall => "svc",
        Aarch64SystemOp::HypervisorCall => "hvc",
        _ => "smc",
    };
    Some(effect(op, name.to_owned(), Some(immediate), None, None))
}

/// MRS and MSR (register).
fn register_access(fields: SystemWord) -> Option<Effect> {
    let SystemWord {
        read,
        op0,
        op1,
        crn,
        crm,
        op2,
        rt,
    } = fields;
    let key = (op0, op1, crn, crm, op2);
    // State the IR tracks elsewhere, or writes that change what later
    // instructions mean: left to their own models (or opaque).
    match key {
        (3, 3, 4, 2, 0)    // NZCV
        | (3, 3, 4, 4, 0)  // FPCR
        | (3, 3, 4, 4, 1)  // FPSR
        | (3, 3, 4, 4, 2)  // FPMR
        | (3, 3, 4, 2, 5)  // DIT (schema 37)
        | (3, 3, 2, 4, 0)  // RNDR: also writes NZCV
        | (3, 3, 2, 4, 1)  // RNDRRS
        | (3, 3, 4, 2, 2)  // SVCR
        => return None,
        (3, 0, 4, 2, 0) | (3, 0, 4, 1, 0) if !read => return None, // SPSel, SP_EL0
        _ => {}
    }
    let name = register_name(key);
    Some(if read {
        effect(Aarch64SystemOp::ReadRegister, name, None, None, x_slice(rt))
    } else {
        effect(
            Aarch64SystemOp::WriteRegister,
            name,
            None,
            Some(x_value(rt)),
            None,
        )
    })
}

/// SYS and SYSL, with the names of their DC, IC, AT and TLBI aliases.
fn system_instruction(fields: SystemWord) -> Option<Effect> {
    let SystemWord {
        read,
        op1,
        crn,
        crm,
        op2,
        rt,
        ..
    } = fields;
    let name = system_alias(op1, crn, crm, op2)
        .map(str::to_owned)
        .unwrap_or_else(|| format!("sys_{op1}_c{crn}_c{crm}_{op2}"));
    Some(if read {
        effect(
            Aarch64SystemOp::InstructionResult,
            name,
            None,
            None,
            x_slice(rt),
        )
    } else {
        let source = (rt != 31).then(|| x_value(rt));
        effect(Aarch64SystemOp::Instruction, name, None, source, None)
    })
}

/// HINT space (op0 = 0, CRn = 2). NOP, the pointer-authentication hints
/// and BTI are lifted elsewhere; CHKFEAT writes X16 and is left out.
fn hint(fields: SystemWord) -> Option<Effect> {
    let number = (fields.crm << 3) | fields.op2;
    let name = match number {
        1 => "yield",
        2 => "wfe",
        3 => "wfi",
        4 => "sev",
        5 => "sevl",
        6 => "dgh",
        16 => "esb",
        17 => "psb_csync",
        18 => "tsb_csync",
        19 => "gcsb_dsync",
        20 => "csdb",
        22 => "clrbhb",
        // NOP, XPACLRI, the 1716 PAC hints, the SP/Z PAC hints, BTI,
        // CHKFEAT and STSHH (which takes an operand): not here.
        0 | 7 | 8 | 10 | 12 | 14 | 24..=31 | 32 | 34 | 36 | 38 | 40 | 48 | 49 => return None,
        // Unallocated hints execute as NOP (DDI 0602, HINT).
        _ => "hint",
    };
    Some(effect(
        Aarch64SystemOp::Hint,
        name.to_owned(),
        Some(number as u16),
        None,
        None,
    ))
}

/// Barriers (op0 = 0, CRn = 3).
fn barrier(fields: SystemWord) -> Option<Effect> {
    let SystemWord { op1, crm, op2, .. } = fields;
    if op1 != 3 {
        return None;
    }
    let option = |crm: u32| match crm {
        1 => "oshld".to_owned(),
        2 => "oshst".to_owned(),
        3 => "osh".to_owned(),
        5 => "nshld".to_owned(),
        6 => "nshst".to_owned(),
        7 => "nsh".to_owned(),
        9 => "ishld".to_owned(),
        10 => "ishst".to_owned(),
        11 => "ish".to_owned(),
        13 => "ld".to_owned(),
        14 => "st".to_owned(),
        15 => "sy".to_owned(),
        other => format!("option{other}"),
    };
    let name = match (op2, crm) {
        (2, _) => "clrex".to_owned(),
        (4, 0) => "ssbb".to_owned(),
        (4, 4) => "pssbb".to_owned(),
        (4, _) => format!("dsb_{}", option(crm)),
        (5, _) => format!("dmb_{}", option(crm)),
        (6, _) => "isb".to_owned(),
        (7, _) => "sb".to_owned(),
        // DSB with the nXS qualifier (FEAT_XS): CRm<1:0> = 10.
        (1, _) if crm & 3 == 2 => {
            let domain = match crm >> 2 {
                0 => "osh",
                1 => "nsh",
                2 => "ish",
                _ => "sy",
            };
            format!("dsb_{domain}nxs")
        }
        _ => return None,
    };
    Some(effect(
        Aarch64SystemOp::Barrier,
        name,
        Some(crm as u16),
        None,
        None,
    ))
}

/// MSR (immediate) to a PSTATE field. SPSel changes which stack pointer
/// `sp` names and SVCR (SMSTART/SMSTOP) the register file; DIT is lifted
/// by schema 37; CFINV, XAFLAG and AXFLAG change NZCV. None is lifted here.
fn pstate(fields: SystemWord) -> Option<Effect> {
    let name = match (fields.op1, fields.op2) {
        (0, 3) => "uao",
        (0, 4) => "pan",
        (1, 0) if fields.crm >> 1 == 0 => "allint",
        (3, 1) => "ssbs",
        (3, 4) => "tco",
        (3, 6) => "daifset",
        (3, 7) => "daifclr",
        _ => return None,
    };
    Some(effect(
        Aarch64SystemOp::WritePstate,
        name.to_owned(),
        Some(fields.crm as u16),
        None,
        None,
    ))
}

fn system_alias(op1: u32, crn: u32, crm: u32, op2: u32) -> Option<&'static str> {
    Some(match (op1, crn, crm, op2) {
        (0, 7, 1, 0) => "ic_ialluis",
        (0, 7, 5, 0) => "ic_iallu",
        (3, 7, 5, 1) => "ic_ivau",
        (0, 7, 6, 1) => "dc_ivac",
        (0, 7, 6, 2) => "dc_isw",
        (0, 7, 10, 2) => "dc_csw",
        (0, 7, 14, 2) => "dc_cisw",
        (3, 7, 4, 1) => "dc_zva",
        (3, 7, 4, 3) => "dc_gva",
        (3, 7, 4, 4) => "dc_gzva",
        (3, 7, 10, 1) => "dc_cvac",
        (3, 7, 11, 1) => "dc_cvau",
        (3, 7, 12, 1) => "dc_cvap",
        (3, 7, 13, 1) => "dc_cvadp",
        (3, 7, 14, 1) => "dc_civac",
        (0, 7, 8, 0) => "at_s1e1r",
        (0, 7, 8, 1) => "at_s1e1w",
        (0, 7, 8, 2) => "at_s1e0r",
        (0, 7, 8, 3) => "at_s1e0w",
        (0, 7, 9, 0) => "at_s1e1rp",
        (0, 7, 9, 1) => "at_s1e1wp",
        (0, 8, 3, 0) => "tlbi_vmalle1is",
        (0, 8, 3, 1) => "tlbi_vae1is",
        (0, 8, 3, 2) => "tlbi_aside1is",
        (0, 8, 3, 3) => "tlbi_vaae1is",
        (0, 8, 3, 5) => "tlbi_vale1is",
        (0, 8, 3, 7) => "tlbi_vaale1is",
        (0, 8, 7, 0) => "tlbi_vmalle1",
        (0, 8, 7, 1) => "tlbi_vae1",
        (0, 8, 7, 2) => "tlbi_aside1",
        (0, 8, 7, 3) => "tlbi_vaae1",
        (0, 8, 7, 5) => "tlbi_vale1",
        (0, 8, 7, 7) => "tlbi_vaale1",
        (0, 8, 1, 0) => "tlbi_vmalle1os",
        (0, 8, 1, 1) => "tlbi_vae1os",
        (0, 8, 1, 2) => "tlbi_aside1os",
        (0, 8, 1, 3) => "tlbi_vaae1os",
        (0, 8, 1, 5) => "tlbi_vale1os",
        (0, 8, 1, 7) => "tlbi_vaale1os",
        _ => return None,
    })
}

/// The architectural name of a system register encoding, lower case, or
/// its generic name `s<op0>_<op1>_c<n>_c<m>_<op2>`.
fn register_name(key: (u32, u32, u32, u32, u32)) -> String {
    let name = match key {
        (3, 0, 0, 0, 0) => "midr_el1",
        (3, 0, 0, 0, 5) => "mpidr_el1",
        (3, 0, 0, 0, 6) => "revidr_el1",
        (3, 0, 0, 4, 0) => "id_aa64pfr0_el1",
        (3, 0, 0, 4, 1) => "id_aa64pfr1_el1",
        (3, 0, 0, 4, 4) => "id_aa64zfr0_el1",
        (3, 0, 0, 4, 5) => "id_aa64smfr0_el1",
        (3, 0, 0, 5, 0) => "id_aa64dfr0_el1",
        (3, 0, 0, 5, 1) => "id_aa64dfr1_el1",
        (3, 0, 0, 5, 4) => "id_aa64afr0_el1",
        (3, 0, 0, 5, 5) => "id_aa64afr1_el1",
        (3, 0, 0, 6, 0) => "id_aa64isar0_el1",
        (3, 0, 0, 6, 1) => "id_aa64isar1_el1",
        (3, 0, 0, 6, 2) => "id_aa64isar2_el1",
        (3, 0, 0, 7, 0) => "id_aa64mmfr0_el1",
        (3, 0, 0, 7, 1) => "id_aa64mmfr1_el1",
        (3, 0, 0, 7, 2) => "id_aa64mmfr2_el1",
        (3, 0, 1, 0, 0) => "sctlr_el1",
        (3, 0, 1, 0, 1) => "actlr_el1",
        (3, 0, 1, 0, 2) => "cpacr_el1",
        (3, 0, 1, 0, 5) => "rgsr_el1",
        (3, 0, 1, 0, 6) => "gcr_el1",
        (3, 0, 2, 0, 0) => "ttbr0_el1",
        (3, 0, 2, 0, 1) => "ttbr1_el1",
        (3, 0, 2, 0, 2) => "tcr_el1",
        (3, 0, 2, 1, 0) => "apiakeylo_el1",
        (3, 0, 2, 1, 1) => "apiakeyhi_el1",
        (3, 0, 2, 1, 2) => "apibkeylo_el1",
        (3, 0, 2, 1, 3) => "apibkeyhi_el1",
        (3, 0, 2, 2, 0) => "apdakeylo_el1",
        (3, 0, 2, 2, 1) => "apdakeyhi_el1",
        (3, 0, 2, 2, 2) => "apdbkeylo_el1",
        (3, 0, 2, 2, 3) => "apdbkeyhi_el1",
        (3, 0, 2, 3, 0) => "apgakeylo_el1",
        (3, 0, 2, 3, 1) => "apgakeyhi_el1",
        (3, 0, 4, 0, 0) => "spsr_el1",
        (3, 0, 4, 0, 1) => "elr_el1",
        (3, 0, 4, 1, 0) => "sp_el0",
        (3, 0, 4, 2, 0) => "spsel",
        (3, 0, 4, 2, 2) => "currentel",
        (3, 0, 4, 2, 3) => "pan",
        (3, 0, 4, 2, 4) => "uao",
        (3, 0, 4, 3, 0) => "allint",
        (3, 0, 4, 6, 0) => "icc_pmr_el1",
        (3, 0, 5, 1, 0) => "afsr0_el1",
        (3, 0, 5, 1, 1) => "afsr1_el1",
        (3, 0, 5, 2, 0) => "esr_el1",
        (3, 0, 5, 6, 0) => "tfsr_el1",
        (3, 0, 5, 6, 1) => "tfsre0_el1",
        (3, 0, 6, 0, 0) => "far_el1",
        (3, 0, 7, 4, 0) => "par_el1",
        (3, 0, 10, 2, 0) => "mair_el1",
        (3, 0, 10, 3, 0) => "amair_el1",
        (3, 0, 12, 0, 0) => "vbar_el1",
        (3, 0, 12, 1, 0) => "isr_el1",
        (3, 0, 12, 12, 0) => "icc_iar1_el1",
        (3, 0, 12, 12, 1) => "icc_eoir1_el1",
        (3, 0, 12, 12, 4) => "icc_ctlr_el1",
        (3, 0, 12, 12, 5) => "icc_sre_el1",
        (3, 0, 12, 12, 7) => "icc_igrpen1_el1",
        (3, 0, 12, 11, 5) => "icc_sgi1r_el1",
        (3, 0, 13, 0, 1) => "contextidr_el1",
        (3, 0, 13, 0, 4) => "tpidr_el1",
        (3, 0, 14, 1, 0) => "cntkctl_el1",
        (3, 1, 0, 0, 0) => "ccsidr_el1",
        (3, 1, 0, 0, 1) => "clidr_el1",
        (3, 1, 0, 0, 4) => "gmid_el1",
        (3, 1, 0, 0, 7) => "aidr_el1",
        (3, 2, 0, 0, 0) => "csselr_el1",
        (3, 3, 0, 0, 1) => "ctr_el0",
        (3, 3, 0, 0, 7) => "dczid_el0",
        (3, 3, 4, 2, 1) => "daif",
        (3, 3, 4, 2, 6) => "ssbs",
        (3, 3, 4, 2, 7) => "tco",
        (3, 3, 9, 12, 0) => "pmcr_el0",
        (3, 3, 9, 13, 0) => "pmccntr_el0",
        (3, 3, 9, 14, 0) => "pmuserenr_el0",
        (3, 3, 13, 0, 2) => "tpidr_el0",
        (3, 3, 13, 0, 3) => "tpidrro_el0",
        (3, 3, 13, 0, 5) => "tpidr2_el0",
        (3, 3, 14, 0, 0) => "cntfrq_el0",
        (3, 3, 14, 0, 1) => "cntpct_el0",
        (3, 3, 14, 0, 2) => "cntvct_el0",
        (3, 3, 14, 0, 5) => "cntpctss_el0",
        (3, 3, 14, 0, 6) => "cntvctss_el0",
        (3, 3, 14, 2, 0) => "cntp_tval_el0",
        (3, 3, 14, 2, 1) => "cntp_ctl_el0",
        (3, 3, 14, 2, 2) => "cntp_cval_el0",
        (3, 3, 14, 3, 0) => "cntv_tval_el0",
        (3, 3, 14, 3, 1) => "cntv_ctl_el0",
        (3, 3, 14, 3, 2) => "cntv_cval_el0",
        (3, 4, 1, 1, 0) => "hcr_el2",
        (3, 4, 4, 0, 0) => "spsr_el2",
        (3, 4, 4, 0, 1) => "elr_el2",
        (3, 4, 4, 1, 0) => "sp_el1",
        (3, 4, 5, 2, 0) => "esr_el2",
        (3, 4, 6, 0, 0) => "far_el2",
        (3, 4, 12, 0, 0) => "vbar_el2",
        (3, 4, 13, 0, 2) => "tpidr_el2",
        (3, 4, 14, 0, 3) => "cntvoff_el2",
        (3, 4, 14, 1, 0) => "cnthctl_el2",
        (2, 0, 0, 2, 2) => "mdscr_el1",
        (2, 0, 1, 0, 4) => "oslar_el1",
        (2, 0, 1, 1, 4) => "oslsr_el1",
        (2, 0, 1, 3, 4) => "osdlr_el1",
        (op0, op1, crn, crm, op2) => return format!("s{op0}_{op1}_c{crn}_c{crm}_{op2}"),
    };
    name.to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn only(word: u32) -> Effect {
        let (status, mut effects) = lift(word, "macho").expect("lifted");
        assert_eq!(status, LiftStatus::Exact);
        assert_eq!(effects.len(), 1);
        effects.remove(0)
    }

    fn parts(effect: &Effect) -> (Aarch64SystemOp, &str, Option<u16>, bool, Option<&str>) {
        let Effect::Aarch64System {
            op,
            name,
            immediate,
            source,
            destination,
        } = effect
        else {
            panic!("not a system effect: {effect:?}");
        };
        (
            *op,
            name.as_str(),
            *immediate,
            source.is_some(),
            destination.as_ref().map(|slice| &*slice.root),
        )
    }

    #[test]
    fn system_registers_are_named_reads_and_kept_writes() {
        // mrs x1, tpidr_el1 (kernel _open), mrs x8, tpidrro_el0 (libdispatch)
        assert_eq!(
            parts(&only(0xd538_d081)),
            (
                Aarch64SystemOp::ReadRegister,
                "tpidr_el1",
                None,
                false,
                Some("x1")
            )
        );
        assert_eq!(
            parts(&only(0xd53b_d068)),
            (
                Aarch64SystemOp::ReadRegister,
                "tpidrro_el0",
                None,
                false,
                Some("x8")
            )
        );
        // mrs x1, s3_4_c15_c10_6: implementation defined, generic name.
        assert_eq!(parts(&only(0xd53c_fac1)).1, "s3_4_c15_c10_6");
        // msr daif, x4
        assert_eq!(
            parts(&only(0xd51b_4224)),
            (Aarch64SystemOp::WriteRegister, "daif", None, true, None)
        );
        // mrs xzr, cntvct_el0 discards the value; the read stays.
        assert_eq!(parts(&only(0xd53b_e05f)).4, None);
        // NZCV, FPCR, FPSR, DIT, RNDR and SPSel/SP_EL0 writes are not here.
        for word in [
            0xd53b_4200_u32,
            0xd51b_4200,
            0xd53b_4400,
            0xd51b_4420,
            0xd53b_42a0,
            0xd53b_2400,
            0xd518_4200,
            0xd518_4100,
        ] {
            assert!(lift(word, "macho").is_none(), "{word:#x}");
        }
        // Reads of SPSel and SP_EL0 are plain named inputs.
        assert_eq!(parts(&only(0xd538_4100)).1, "sp_el0");
    }

    #[test]
    fn barriers_hints_and_pstate_fields() {
        assert_eq!(parts(&only(0xd503_3bbf)).1, "dmb_ish");
        assert_eq!(parts(&only(0xd503_39bf)).1, "dmb_ishld");
        assert_eq!(parts(&only(0xd503_3ebf)).1, "dmb_st");
        assert_eq!(parts(&only(0xd503_3f9f)).1, "dsb_sy");
        assert_eq!(parts(&only(0xd503_379f)).1, "dsb_nsh");
        assert_eq!(parts(&only(0xd503_309f)).1, "ssbb");
        assert_eq!(parts(&only(0xd503_349f)).1, "pssbb");
        assert_eq!(parts(&only(0xd503_3fdf)).1, "isb");
        assert_eq!(parts(&only(0xd503_30ff)).1, "sb");
        assert_eq!(parts(&only(0xd503_3f5f)).1, "clrex");
        assert_eq!(parts(&only(0xd503_323f)).1, "dsb_oshnxs");
        assert_eq!(parts(&only(0xd503_3a3f)).1, "dsb_ishnxs");
        assert_eq!(parts(&only(0xd503_205f)).1, "wfe");
        assert_eq!(parts(&only(0xd503_207f)).1, "wfi");
        assert_eq!(parts(&only(0xd503_203f)).1, "yield");
        assert_eq!(parts(&only(0xd503_229f)).1, "csdb");
        // hint #0x7f executes as NOP.
        assert_eq!(
            parts(&only(0xd503_2fff)),
            (Aarch64SystemOp::Hint, "hint", Some(127), false, None)
        );
        // NOP, PACIASP, BTI c, XPACLRI, CHKFEAT: lifted elsewhere or not at all.
        for word in [
            0xd503_201f_u32,
            0xd503_233f,
            0xd503_245f,
            0xd503_20ff,
            0xd503_251f,
        ] {
            assert!(lift(word, "macho").is_none(), "{word:#x}");
        }
        // msr daifset, #0xf; msr daifclr, #7; msr tco, #0; msr pan, #1
        assert_eq!(
            parts(&only(0xd503_4fdf)),
            (
                Aarch64SystemOp::WritePstate,
                "daifset",
                Some(15),
                false,
                None
            )
        );
        assert_eq!(parts(&only(0xd503_47ff)).1, "daifclr");
        assert_eq!(parts(&only(0xd503_409f)).1, "tco");
        assert_eq!(parts(&only(0xd500_419f)).1, "pan");
        // msr spsel, #0 and msr dit, #1 stay out.
        assert!(lift(0xd500_40bf, "macho").is_none());
        assert!(lift(0xd503_415f, "macho").is_none());
    }

    #[test]
    fn maintenance_instructions_and_calls() {
        // dc zva, x0
        assert_eq!(
            parts(&only(0xd50b_7420)),
            (Aarch64SystemOp::Instruction, "dc_zva", None, true, None)
        );
        // tlbi vmalle1is (no register)
        assert_eq!(
            parts(&only(0xd508_831f)),
            (
                Aarch64SystemOp::Instruction,
                "tlbi_vmalle1is",
                None,
                false,
                None
            )
        );
        assert_eq!(
            parts(&only(0xd400_1001)),
            (
                Aarch64SystemOp::SupervisorCall,
                "darwin_svc",
                Some(0x80),
                false,
                None
            )
        );
        assert_eq!(parts(&only(0xd400_0001)).2, Some(0));
        let elf = lift(0xd400_0001, "elf").expect("svc").1;
        assert_eq!(parts(&elf[0]).1, "svc");
        assert_eq!(parts(&only(0xd400_0002)).0, Aarch64SystemOp::HypervisorCall);
        assert_eq!(
            parts(&only(0xd400_0003)).0,
            Aarch64SystemOp::SecureMonitorCall
        );
        // brk, hlt and udf are traps lifted elsewhere.
        for word in [0xd420_0000_u32, 0xd440_0000, 0x0000_0000] {
            assert!(lift(word, "macho").is_none());
        }
    }

    #[test]
    fn schema_61_lifts_fpcr_fpsr_and_nzcv_mrs_msr() {
        // mrs x0, nzcv / msr nzcv, x1 / mrs x2, fpcr / msr fpcr, x3 / mrs x4, fpsr / msr fpsr, x5
        let cases = [
            (
                0xd53b_4200_u32,
                Aarch64SystemOp::ReadRegister,
                "nzcv",
                false,
                Some("x0"),
            ),
            (
                0xd51b_4201,
                Aarch64SystemOp::WriteRegister,
                "nzcv",
                true,
                None,
            ),
            (
                0xd53b_4402,
                Aarch64SystemOp::ReadRegister,
                "fpcr",
                false,
                Some("x2"),
            ),
            (
                0xd51b_4403,
                Aarch64SystemOp::WriteRegister,
                "fpcr",
                true,
                None,
            ),
            (
                0xd53b_4424,
                Aarch64SystemOp::ReadRegister,
                "fpsr",
                false,
                Some("x4"),
            ),
            (
                0xd51b_4425,
                Aarch64SystemOp::WriteRegister,
                "fpsr",
                true,
                None,
            ),
            // mrs xzr, fpsr discards register destination.
            (
                0xd53b_443f,
                Aarch64SystemOp::ReadRegister,
                "fpsr",
                false,
                None,
            ),
        ];
        for (word, op, name, has_src, dst) in cases {
            // Schema 47 lifter must keep leaving these untouched.
            assert!(lift(word, "elf").is_none(), "{word:#x}");
            let (status, effects) = lift_fp_status_or_nzcv(word).expect("schema 61 lifted");
            assert_eq!(status, LiftStatus::Exact, "{word:#x}");
            assert_eq!(effects.len(), 1);
            assert_eq!(parts(&effects[0]), (op, name, None, has_src, dst));
        }
        // Unrelated system registers (DIT, SVCR, SPSel, tpidr_el0) stay out.
        for word in [0xd53b_42a0_u32, 0xd51b_4240, 0xd518_4200, 0xd53b_d040] {
            assert!(lift_fp_status_or_nzcv(word).is_none(), "{word:#x}");
        }
    }
}
