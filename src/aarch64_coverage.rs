//! A64 instructions first lifted by IR schema 33: pointer authentication,
//! exception-generating instructions, integer division, conditional
//! compares, multiply-long, register-offset stores, load-acquire and
//! store-release, LSE atomics, compare-and-swap, exclusive stores and bit
//! reversal. Encodings follow the Arm A-profile A64 ISA (DDI 0602 and DDI
//! 0487 section C4). As elsewhere in this IR, exact effects describe
//! successful execution in one thread: memory ordering, the exclusive
//! monitor's state and faults are outside it.

use super::{
    Aarch64PacKey, Aarch64PacOp, Aarch64TrapKind, BinaryOp, ControlTarget, Effect, LiftStatus,
    Location, RegisterSlice, Value, binary, constant, load_register, memory_address,
    memory_writeback, read, register, register_offset_address, signed_field, unsupported, write,
};
use crate::ir::AARCH64_DIT_BIT_MASK;

pub(super) fn lift(word: u32, pc: u64, schema_version: u32) -> Option<(LiftStatus, Vec<Effect>)> {
    if schema_version >= crate::ir::AARCH64_DIT_IR_SCHEMA_VERSION
        && let Some(access) = dit_access(word)
    {
        return Some((LiftStatus::Exact, lift_dit(access)));
    }
    if schema_version >= crate::ir::AARCH64_PAC_LR_IR_SCHEMA_VERSION
        && let Some(lifted) = pointer_auth_lr(word, pc)
    {
        return Some(lifted);
    }
    hint_pointer_auth(word)
        .or_else(|| data_pointer_auth(word))
        .or_else(|| authenticated_branch(word, pc))
        .or_else(|| trap(word))
        .or_else(|| divide(word))
        .or_else(|| conditional_compare(word))
        .or_else(|| multiply_long(word))
        .or_else(|| register_offset_store(word))
        .or_else(|| ordered_or_exclusive(word))
        .or_else(|| atomic_memory(word))
        .or_else(|| reverse_bits(word))
        .or_else(|| load_pair_signed_word(word))
}

enum DitAccess {
    Read(u32),
    WriteRegister(u32),
    WriteImmediate(bool),
}

pub(crate) fn is_dit_word(word: u32) -> bool {
    dit_access(word).is_some()
}

fn dit_access(word: u32) -> Option<DitAccess> {
    let rt = word & 31;
    match word & !31 {
        0xd53b_42a0 => Some(DitAccess::Read(rt)),
        0xd51b_42a0 => Some(DitAccess::WriteRegister(rt)),
        _ if word & !0x0f00 == 0xd503_405f => Some(DitAccess::WriteImmediate(word & 0x0100 != 0)),
        _ => None,
    }
}

/// DIT (Arm DDI 0601) exposes PSTATE.DIT at bit 24 of the register view.
/// An immediate write takes CRm bit 0 (Arm DDI 0616, MSR immediate).
/// This models successful accesses when FEAT_DIT is present.
fn lift_dit(access: DitAccess) -> Vec<Effect> {
    let dit = Location::Register {
        slice: RegisterSlice {
            root: "dit".into(),
            low_bit: 0,
            bits: 64,
        },
    };
    let mask = |value| binary(BinaryOp::And, value, constant(AARCH64_DIT_BIT_MASK, 64), 64);
    let value = match access {
        DitAccess::Read(rt) => {
            let source = Value::Read {
                location: Box::new(dit),
            };
            return write(rt, 64, false, mask(source)).into_iter().collect();
        }
        DitAccess::WriteRegister(rt) => mask(read(rt, 64, false)),
        DitAccess::WriteImmediate(enabled) => {
            constant(if enabled { AARCH64_DIT_BIT_MASK } else { 0 }, 64)
        }
    };
    vec![Effect::Write {
        destination: dit,
        value,
        zero_extend_upper: false,
    }]
}

fn slice(number: u32, bits: u8, use_sp: bool) -> Option<RegisterSlice> {
    match register(number, bits, use_sp)? {
        Location::Register { slice } => Some(slice),
        Location::Memory { .. } => None,
    }
}

fn x(number: u32) -> RegisterSlice {
    slice(number, 64, false).expect("x0 to x30")
}

fn pac(
    op: Aarch64PacOp,
    key: Aarch64PacKey,
    pointer: u32,
    modifier: Option<Value>,
    destination: bool,
) -> Effect {
    Effect::Aarch64PointerAuth {
        op,
        key,
        pointer: read(pointer, 64, false),
        modifier: modifier.map(Box::new),
        modifier2: None,
        destination: destination.then(|| x(pointer)),
    }
}

/// Fixed PAC-LR forms (Arm DDI 0602, PACIASPPC/AUTIASPPC, and DDI 0487,
/// RETAASPPC). Successful execution of these encodings requires FEAT_PAuth_LR
/// and uses both modifiers independently of the PSTATE.PACM hint state.
/// As for the older forms, the keyed result is symbolic and the implicit BTI
/// check, guarded control stack and exception behavior are outside this lift.
fn pointer_auth_lr(word: u32, pc: u64) -> Option<(LiftStatus, Vec<Effect>)> {
    use Aarch64PacKey::{Ia, Ib};
    use Aarch64PacOp::{Authenticate, Sign};

    let (op, key, returns) = match word {
        0xdac1_a3fe => (Sign, Ia, false), // PACIASPPC
        0xdac1_a7fe => (Sign, Ib, false), // PACIBSPPC
        _ => match word & 0xffe0_001f {
            0xf380_001f => (Authenticate, Ia, false), // AUTIASPPC (immediate)
            0xf3a0_001f => (Authenticate, Ib, false), // AUTIBSPPC (immediate)
            0x5500_001f => (Authenticate, Ia, true),  // RETAASPPC (immediate)
            0x5520_001f => (Authenticate, Ib, true),  // RETABSPPC (immediate)
            _ => return None,
        },
    };
    let signing_pc = if op == Sign {
        pc
    } else {
        // Arm specifies a 64-bit subtraction of the zero-extended imm16:'00'.
        pc.wrapping_sub(u64::from((word >> 5) & 0xffff) * 4)
    };
    let mut effects = vec![Effect::Aarch64PointerAuth {
        op,
        key,
        pointer: read(30, 64, false),
        modifier: Some(Box::new(read(31, 64, true))),
        modifier2: Some(Box::new(constant(signing_pc, 64))),
        destination: (!returns).then(|| x(30)),
    }];
    if returns {
        effects.push(Effect::RegisterReturn {
            target: read(30, 64, false),
        });
    }
    Some((LiftStatus::Exact, effects))
}

/// The FEAT_PAuth_LR forms the fixed PAC-LR lift above leaves out, lifted
/// in arm64e.x1 graphs under semantic profile bit 63 (`crate::aarch64_ext`):
/// PACNBIASPPC and PACNBIBSPPC (PACIASPPC and PACIBSPPC without the
/// branch-target landing pad), AUTIASPPCR and AUTIBSPPCR and RETAASPPCR and
/// RETABSPPCR (the second modifier read from a register; register 31 is
/// XZR), and PACIA171615, PACIB171615, AUTIA171615 and AUTIB171615 (X17
/// with modifiers X16 and X15). As for the fixed forms the keyed result is
/// symbolic and the implicit BTI check is outside this lift.
pub(super) fn pointer_auth_lr_x1(word: u32, pc: u64) -> Option<(LiftStatus, Vec<Effect>)> {
    use Aarch64PacKey::{Ia, Ib};
    use Aarch64PacOp::{Authenticate, Sign};

    let sp = || Some(Box::new(read(31, 64, true)));
    let lr = |op, key, modifier2: Value, returns: bool| {
        let mut effects = vec![Effect::Aarch64PointerAuth {
            op,
            key,
            pointer: read(30, 64, false),
            modifier: sp(),
            modifier2: Some(Box::new(modifier2)),
            destination: (!returns).then(|| x(30)),
        }];
        if returns {
            effects.push(Effect::RegisterReturn {
                target: read(30, 64, false),
            });
        }
        Some((LiftStatus::Exact, effects))
    };
    let x17 = |op, key| {
        Some((
            LiftStatus::Exact,
            vec![Effect::Aarch64PointerAuth {
                op,
                key,
                pointer: read(17, 64, false),
                modifier: Some(Box::new(read(16, 64, false))),
                modifier2: Some(Box::new(read(15, 64, false))),
                destination: Some(x(17)),
            }],
        ))
    };
    match word {
        0xdac1_83fe => return lr(Sign, Ia, constant(pc, 64), false), // PACNBIASPPC
        0xdac1_87fe => return lr(Sign, Ib, constant(pc, 64), false), // PACNBIBSPPC
        0xdac1_8bfe => return x17(Sign, Ia),                         // PACIA171615
        0xdac1_8ffe => return x17(Sign, Ib),                         // PACIB171615
        0xdac1_bbfe => return x17(Authenticate, Ia),                 // AUTIA171615
        0xdac1_bffe => return x17(Authenticate, Ib),                 // AUTIB171615
        _ => {}
    }
    let rn = (word >> 5) & 31;
    match word & 0xffff_fc1f {
        0xdac1_901e => return lr(Authenticate, Ia, read(rn, 64, false), false), // AUTIASPPCR
        0xdac1_941e => return lr(Authenticate, Ib, read(rn, 64, false), false), // AUTIBSPPCR
        _ => {}
    }
    let rm = word & 31;
    match word & 0xffff_ffe0 {
        // RETAASPPCR and RETABSPPCR; Rm 31 encodes RETAA and RETAB.
        0xd65f_0be0 if rm != 31 => lr(Authenticate, Ia, read(rm, 64, false), true),
        0xd65f_0fe0 if rm != 31 => lr(Authenticate, Ib, read(rm, 64, false), true),
        _ => None,
    }
}

/// PACIASP and the other pointer authentication hints (HINT #8 to #31 in
/// the PAC space). On a processor without FEAT_PAuth they execute as NOPs,
/// which the undetermined result also covers.
fn hint_pointer_auth(word: u32) -> Option<(LiftStatus, Vec<Effect>)> {
    use Aarch64PacKey::{Ia, Ib};
    use Aarch64PacOp::{Authenticate, Sign, Strip};
    let sp = || Some(read(31, 64, true));
    let x16 = || Some(read(16, 64, false));
    let (op, key, pointer, modifier) = match word {
        0xd503_211f => (Sign, Ia, 17, x16()),         // PACIA1716
        0xd503_215f => (Sign, Ib, 17, x16()),         // PACIB1716
        0xd503_219f => (Authenticate, Ia, 17, x16()), // AUTIA1716
        0xd503_21df => (Authenticate, Ib, 17, x16()), // AUTIB1716
        0xd503_231f => (Sign, Ia, 30, None),          // PACIAZ
        0xd503_233f => (Sign, Ia, 30, sp()),          // PACIASP
        0xd503_235f => (Sign, Ib, 30, None),          // PACIBZ
        0xd503_237f => (Sign, Ib, 30, sp()),          // PACIBSP
        0xd503_239f => (Authenticate, Ia, 30, None),  // AUTIAZ
        0xd503_23bf => (Authenticate, Ia, 30, sp()),  // AUTIASP
        0xd503_23df => (Authenticate, Ib, 30, None),  // AUTIBZ
        0xd503_23ff => (Authenticate, Ib, 30, sp()),  // AUTIBSP
        0xd503_20ff => (Strip, Ia, 30, None),         // XPACLRI
        _ => return None,
    };
    Some((
        LiftStatus::Exact,
        vec![pac(op, key, pointer, modifier, true)],
    ))
}

/// PACIA, AUTDB, PACIZA, XPACI and the rest of data-processing (1 source)
/// with opcode2 00001.
fn data_pointer_auth(word: u32) -> Option<(LiftStatus, Vec<Effect>)> {
    use Aarch64PacKey::{Da, Db, Ia, Ib};
    use Aarch64PacOp::{Authenticate, Sign, Strip};
    let opcode = (word >> 10) & 0x3f;
    if word & 0xffff_0000 != 0xdac1_0000 || opcode > 17 {
        return None;
    }
    let rn = (word >> 5) & 31;
    let rd = word & 31;
    let key = [Ia, Ib, Da, Db][(opcode & 3) as usize];
    let (op, modifier) = match opcode {
        0..=3 => (Sign, Some(read(rn, 64, true))),
        4..=7 => (Authenticate, Some(read(rn, 64, true))),
        8..=11 if rn == 31 => (Sign, None),
        12..=15 if rn == 31 => (Authenticate, None),
        16 | 17 if rn == 31 => (Strip, None),
        _ => {
            return Some(unsupported(
                "unallocated A64 pointer authentication encoding",
            ));
        }
    };
    let key = if op == Strip {
        if opcode == 16 { Ia } else { Da }
    } else {
        key
    };
    if rd == 31 {
        return Some(unsupported("A64 pointer authentication of XZR"));
    }
    Some((LiftStatus::Exact, vec![pac(op, key, rd, modifier, true)]))
}

/// BRAA, BRAAZ, BLRAA, BLRAAZ, RETAA and their key B forms.
fn authenticated_branch(word: u32, pc: u64) -> Option<(LiftStatus, Vec<Effect>)> {
    if word >> 25 != 0b110_1011 || (word >> 16) & 31 != 31 || (word >> 11) & 31 != 1 {
        return None;
    }
    let z = (word >> 24) & 1;
    let opc = (word >> 21) & 7;
    let key = if word & (1 << 10) != 0 {
        Aarch64PacKey::Ib
    } else {
        Aarch64PacKey::Ia
    };
    let rn = (word >> 5) & 31;
    let rm = word & 31;
    let modifier = match (z, opc) {
        (0, 0 | 1) if rm == 31 => None,
        (1, 0 | 1) => Some(read(rm, 64, true)),
        (0, 2) if rn == 31 && rm == 31 => Some(read(31, 64, true)),
        _ => return None,
    };
    let pointer = if opc == 2 { 30 } else { rn };
    let check = pac(Aarch64PacOp::Authenticate, key, pointer, modifier, false);
    let target = || ControlTarget::Indirect {
        value: read(pointer, 64, false),
    };
    Some(match opc {
        0 => (
            LiftStatus::Exact,
            vec![
                check,
                Effect::Branch {
                    target: target(),
                    condition: None,
                },
            ],
        ),
        1 => (
            LiftStatus::Partial,
            vec![
                check,
                Effect::Call { target: target() },
                write(30, 64, false, constant(pc.wrapping_add(4), 64)).expect("x30 is writable"),
                Effect::Opaque {
                    reason: "ABI-dependent call side effects are not modeled".to_owned(),
                },
            ],
        ),
        _ => (
            LiftStatus::Exact,
            vec![
                check,
                Effect::RegisterReturn {
                    target: read(30, 64, false),
                },
            ],
        ),
    })
}

/// LDPSW: two 32-bit words loaded and sign-extended to 64 bits, with
/// post-index, signed-offset and pre-index addressing (the offset scaled by
/// 4). Mode 00 with opc 01 is unallocated.
fn load_pair_signed_word(word: u32) -> Option<(LiftStatus, Vec<Effect>)> {
    if word & 0xfe40_0000 != 0x6840_0000 {
        return None;
    }
    let mode = (word >> 23) & 3;
    if mode == 0 {
        return Some(unsupported("unallocated A64 load pair encoding"));
    }
    let first = word & 31;
    let base = (word >> 5) & 31;
    let second = (word >> 10) & 31;
    let offset = signed_field((word >> 15) & 0x7f, 7) * 4;
    let writeback = mode != 2;
    if first == second {
        return Some(unsupported(
            "constrained unpredictable AArch64 pair load destination overlap",
        ));
    }
    if writeback && base != 31 && (base == first || base == second) {
        return Some(unsupported(
            "constrained unpredictable AArch64 pair writeback overlap",
        ));
    }
    let displacement = if mode == 1 { 0 } else { offset };
    let mut effects = vec![
        load_register(memory_address(base, displacement), 32, first, 64, true),
        load_register(memory_address(base, displacement + 4), 32, second, 64, true),
    ];
    if writeback {
        effects.push(memory_writeback(base, offset));
    }
    Some((LiftStatus::Exact, effects))
}

/// BRK, HLT and UDF.
fn trap(word: u32) -> Option<(LiftStatus, Vec<Effect>)> {
    let (kind, immediate) = match word {
        _ if word & 0xffe0_001f == 0xd420_0000 => (Aarch64TrapKind::Breakpoint, (word >> 5) as u16),
        _ if word & 0xffe0_001f == 0xd440_0000 => (Aarch64TrapKind::Halt, (word >> 5) as u16),
        _ if word & 0xffff_0000 == 0 => (Aarch64TrapKind::Undefined, word as u16),
        _ => return None,
    };
    Some((
        LiftStatus::Exact,
        vec![Effect::Aarch64Trap {
            trap: kind,
            immediate,
        }],
    ))
}

/// UDIV and SDIV.
fn divide(word: u32) -> Option<(LiftStatus, Vec<Effect>)> {
    if word & 0x7fe0_f800 != 0x1ac0_0800 {
        return None;
    }
    let bits: u8 = if word >> 31 == 0 { 32 } else { 64 };
    let rd = word & 31;
    let Some(destination) = slice(rd, bits, false) else {
        // A write to XZR discards the quotient.
        return Some((LiftStatus::Exact, vec![Effect::Nop]));
    };
    Some((
        LiftStatus::Exact,
        vec![Effect::Aarch64Divide {
            destination,
            dividend: read((word >> 5) & 31, bits, false),
            divisor: Box::new(read((word >> 16) & 31, bits, false)),
            bits: bits.into(),
            signed: word & (1 << 10) != 0,
        }],
    ))
}

/// CCMP and CCMN, register and immediate forms.
fn conditional_compare(word: u32) -> Option<(LiftStatus, Vec<Effect>)> {
    if word & 0x3fe0_0410 != 0x3a40_0000 {
        return None;
    }
    let bits: u8 = if word >> 31 == 0 { 32 } else { 64 };
    let field = (word >> 16) & 31;
    let right = if word & (1 << 11) != 0 {
        constant(field.into(), bits)
    } else {
        read(field, bits, false)
    };
    Some((
        LiftStatus::Exact,
        vec![Effect::Aarch64ConditionalCompare {
            code: ((word >> 12) & 15) as u8,
            op: if word & (1 << 30) != 0 {
                BinaryOp::Subtract
            } else {
                BinaryOp::Add
            },
            left: read((word >> 5) & 31, bits, false),
            right,
            bits: bits.into(),
            fallback: (word & 15) as u8,
        }],
    ))
}

/// SMADDL, SMSUBL, UMADDL and UMSUBL, with SMULL and UMULL as their Ra=XZR
/// aliases: the 64-bit accumulator plus or minus the product of two
/// extended 32-bit registers.
fn multiply_long(word: u32) -> Option<(LiftStatus, Vec<Effect>)> {
    if word & 0xff60_0000 != 0x9b20_0000 {
        return None;
    }
    let signed = word & (1 << 23) == 0;
    let extend = |number| Value::Extend {
        value: Box::new(read(number, 32, false)),
        bits: 64,
        signed,
    };
    let product = binary(
        BinaryOp::Multiply,
        extend((word >> 5) & 31),
        extend((word >> 16) & 31),
        64,
    );
    let ra = (word >> 10) & 31;
    let value = if word & (1 << 15) != 0 {
        binary(BinaryOp::Subtract, read(ra, 64, false), product, 64)
    } else if ra == 31 {
        product
    } else {
        binary(BinaryOp::Add, read(ra, 64, false), product, 64)
    };
    Some((
        LiftStatus::Exact,
        vec![write(word & 31, 64, false, value).unwrap_or(Effect::Nop)],
    ))
}

/// STRB, STRH and STR (register offset) of a general-purpose register.
fn register_offset_store(word: u32) -> Option<(LiftStatus, Vec<Effect>)> {
    if word & 0x3fe0_0c00 != 0x3820_0800 {
        return None;
    }
    let bits = 8_u8 << (word >> 30);
    let address = match register_offset_address(word, bits, true) {
        Ok(address) => address,
        Err(reason) => return Some(unsupported(reason)),
    };
    Some((
        LiftStatus::Exact,
        vec![Effect::Write {
            destination: Location::Memory {
                address,
                bits: bits.into(),
            },
            value: read(word & 31, bits, false),
            zero_extend_upper: false,
        }],
    ))
}

/// LDAR, LDLAR, LDAXR, LDXR, LDAPR, STLR, STLLR, STXR and STLXR on a
/// single register of any size.
fn ordered_or_exclusive(word: u32) -> Option<(LiftStatus, Vec<Effect>)> {
    let size = word >> 30;
    let bits = 8_u8 << size;
    let target_bits = bits.max(32);
    let rn = (word >> 5) & 31;
    let rt = word & 31;
    let address = memory_address(rn, 0);
    let load = |address| {
        (
            LiftStatus::Exact,
            vec![load_register(address, bits, rt, target_bits, false)],
        )
    };
    match word & 0x3fff_7c00 {
        // LDAR and LDLAR; LDXR and LDAXR. An exclusive load also marks the
        // address for the exclusive monitor, which this IR does not track.
        0x08df_7c00 | 0x085f_7c00 => return Some(load(address)),
        // STLR and STLLR.
        0x089f_7c00 => {
            return Some((
                LiftStatus::Exact,
                vec![Effect::Write {
                    destination: Location::Memory {
                        address,
                        bits: bits.into(),
                    },
                    value: read(rt, bits, false),
                    zero_extend_upper: false,
                }],
            ));
        }
        _ => {}
    }
    // LDAPR (FEAT_LRCPC).
    if word & 0x3fff_fc00 == 0x38bf_c000 {
        return Some(load(address));
    }
    // STXR and STLXR.
    if word & 0x3fe0_7c00 == 0x0800_7c00 {
        let rs = (word >> 16) & 31;
        if rs == rt || (rs == rn && rn != 31) {
            return Some(unsupported(
                "constrained unpredictable A64 exclusive store status register",
            ));
        }
        let Some(status) = slice(rs, 32, false) else {
            return Some(unsupported("A64 exclusive store status to WZR"));
        };
        return Some((
            LiftStatus::Exact,
            vec![Effect::Aarch64StoreExclusive {
                status,
                value: read(rt, bits, false),
                address,
                bits: bits.into(),
            }],
        ));
    }
    // CAS, CASA, CASL and CASAL.
    if word & 0x3fa0_7c00 == 0x08a0_7c00 {
        let rs = (word >> 16) & 31;
        let Some(compare) = slice(rs, target_bits, false) else {
            return Some(unsupported("A64 compare-and-swap with XZR"));
        };
        return Some((
            LiftStatus::Exact,
            vec![Effect::Aarch64CompareAndSwap {
                compare,
                value: read(rt, bits, false),
                address,
                bits: bits.into(),
            }],
        ));
    }
    None
}

/// LDADD, LDCLR, LDEOR, LDSET and SWP of any size and ordering, with the
/// ST* aliases (Rt = ZR). The loaded value is the old memory element; the
/// new element combines it with Rs.
fn atomic_memory(word: u32) -> Option<(LiftStatus, Vec<Effect>)> {
    if word & 0x3f20_0c00 != 0x3820_0000 {
        return None;
    }
    let size = word >> 30;
    let bits = 8_u8 << size;
    let rs = (word >> 16) & 31;
    let rn = (word >> 5) & 31;
    let rt = word & 31;
    let o3 = (word >> 15) & 1;
    let opc = (word >> 12) & 7;
    let address = memory_address(rn, 0);
    let old = Value::Read {
        location: Box::new(Location::Memory {
            address: address.clone(),
            bits: bits.into(),
        }),
    };
    let operand = read(rs, bits, false);
    let new = match (o3, opc) {
        (0, 0) => binary(BinaryOp::Add, old, operand, bits),
        (0, 1) => binary(
            BinaryOp::And,
            old,
            binary(
                BinaryOp::Xor,
                operand,
                constant(u64::MAX >> (64 - bits), bits),
                bits,
            ),
            bits,
        ),
        (0, 2) => binary(BinaryOp::Xor, old, operand, bits),
        (0, 3) => binary(BinaryOp::Or, old, operand, bits),
        (1, 0) => operand,
        // LDAPR is matched before; the signed and unsigned extrema are
        // not modeled.
        _ => return None,
    };
    let mut effects = vec![Effect::Write {
        destination: Location::Memory {
            address: address.clone(),
            bits: bits.into(),
        },
        value: new,
        zero_extend_upper: false,
    }];
    if rt != 31 {
        effects.push(load_register(address, bits, rt, bits.max(32), false));
    }
    Some((LiftStatus::Exact, effects))
}

/// RBIT.
fn reverse_bits(word: u32) -> Option<(LiftStatus, Vec<Effect>)> {
    if word & 0x7fff_fc00 != 0x5ac0_0000 {
        return None;
    }
    let bits: u8 = if word >> 31 == 0 { 32 } else { 64 };
    let Some(destination) = slice(word & 31, bits, false) else {
        return Some((LiftStatus::Exact, vec![Effect::Nop]));
    };
    Some((
        LiftStatus::Exact,
        vec![Effect::Aarch64ReverseBits {
            destination,
            source: read((word >> 5) & 31, bits, false),
            bits: bits.into(),
        }],
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{EffectiveAddress, EffectiveAddressParts, InstructionRecord};

    const NATIVE: u32 = crate::ir::NATIVE_COVERAGE_IR_SCHEMA_VERSION;

    /// The yaxpeax-arm text of a word: an independent decoder's reading of
    /// the encodings these tests assemble by hand.
    fn text(word: u32) -> String {
        crate::aarch64::decode(&word.to_le_bytes())
            .map(|instruction| instruction.to_string())
            .unwrap_or_default()
    }

    fn lifted(word: u32, schema: u32) -> (LiftStatus, Vec<Effect>) {
        lifted_at(word, 0x1000, schema)
    }

    fn lifted_at(word: u32, pc: u64, schema: u32) -> (LiftStatus, Vec<Effect>) {
        let record = InstructionRecord {
            address: pc,
            size: 4,
            bytes: crate::analysis::RecordBytes::new(&word.to_le_bytes()),
            text: text(word),
            flow: "next".into(),
            successors: smallvec::SmallVec::new(),
            thumb_it: None,
            jump_table: None,
            go_call: None,
            pe_import: None,
            xbe_kernel_import: None,
        };
        let ir = super::super::lift_record(&record, true, true, schema);
        (ir.status, ir.effects)
    }

    fn x(number: u8, bits: u8) -> RegisterSlice {
        RegisterSlice {
            root: format!("x{number}").into(),
            low_bit: 0,
            bits,
        }
    }

    fn reads(number: u8, bits: u8) -> Value {
        Value::Read {
            location: Box::new(Location::Register {
                slice: x(number, bits),
            }),
        }
    }

    fn sp() -> Value {
        Value::Read {
            location: Box::new(Location::Register {
                slice: RegisterSlice {
                    root: "sp".into(),
                    low_bit: 0,
                    bits: 64,
                },
            }),
        }
    }

    fn base(number: u8) -> EffectiveAddress {
        EffectiveAddress::from(EffectiveAddressParts {
            segment: None,
            linear_bits: None,
            base: Some(x(number, 64)),
            index: None,
            index_signed: false,
            scale: 1,
            displacement: 0,
            address_bits: 64,
            absolute: None,
            align_down: 0,
        })
    }

    #[test]
    fn dit_register_accesses_use_only_pstate_bit_24() {
        let schema = crate::ir::AARCH64_DIT_IR_SCHEMA_VERSION;
        let dit = Location::Register {
            slice: RegisterSlice {
                root: "dit".into(),
                low_bit: 0,
                bits: 64,
            },
        };
        let masked = |source| binary(BinaryOp::And, source, constant(0x0100_0000, 64), 64);
        assert_eq!(
            lifted(0xd53b_42a0, schema), // MRS X0, DIT
            (
                LiftStatus::Exact,
                vec![Effect::Write {
                    destination: Location::Register { slice: x(0, 64) },
                    value: masked(Value::Read {
                        location: Box::new(dit.clone()),
                    }),
                    zero_extend_upper: false,
                }],
            ),
        );
        assert_eq!(lifted(0xd53b_42bf, schema), (LiftStatus::Exact, vec![])); // MRS XZR, DIT
        for (word, source) in [
            (0xd51b_42b1, reads(17, 64)),   // MSR DIT, X17
            (0xd51b_42bf, constant(0, 64)), // MSR DIT, XZR
        ] {
            assert_eq!(
                lifted(word, schema),
                (
                    LiftStatus::Exact,
                    vec![Effect::Write {
                        destination: dit.clone(),
                        value: masked(source),
                        zero_extend_upper: false,
                    }],
                ),
            );
        }
        for word in [0xd53b_42a0, 0xd53b_42bf, 0xd51b_42b1, 0xd51b_42bf] {
            assert!(is_dit_word(word));
            assert_eq!(lifted(word, schema - 1).0, LiftStatus::Opaque);
        }
    }

    #[test]
    fn dit_immediates_use_only_crm_bit_zero() {
        let schema = crate::ir::AARCH64_DIT_IR_SCHEMA_VERSION;
        for imm in 0..16 {
            let word = 0xd503_405f | (imm << 8); // MSR DIT, #imm
            assert!(is_dit_word(word));
            assert_eq!(lifted(word, schema - 1).0, LiftStatus::Opaque);
            assert_eq!(
                lifted(word, schema),
                (
                    LiftStatus::Exact,
                    vec![Effect::Write {
                        destination: Location::Register {
                            slice: RegisterSlice {
                                root: "dit".into(),
                                low_bit: 0,
                                bits: 64,
                            },
                        },
                        value: constant(u64::from(imm & 1) << 24, 64),
                        zero_extend_upper: false,
                    }],
                ),
            );
        }
        for word in [0xd53b_42c0, 0xd51b_42c0, 0xd503_415e, 0xd503_417f] {
            assert!(!is_dit_word(word));
            assert_eq!(lifted(word, schema).0, LiftStatus::Opaque, "{word:08x}");
        }
    }

    #[test]
    fn encodings_match_an_independent_decoder() {
        for (word, expected) in [
            (0xd503_233f, "paciasp"),
            (0xd503_237f, "pacibsp"),
            (0xd503_23bf, "autiasp"),
            (0xd503_23ff, "autibsp"),
            (0xd65f_0bff, "retaa"),
            (0xd65f_0fff, "retab"),
            (0xd71f_0811, "braa x0, x17"),
            (0xd61f_081f, "braaz x0"),
            (0xd73f_0a29, "blraa x17, x9"),
            (0xd63f_0a1f, "blraaz x16"),
            (0xdac1_23e8, "paciza x8"),
            (0xd420_0020, "brk #0x1"),
            (0x9ac2_0820, "udiv x0, x1, x2"),
            (0x1ac2_0c20, "sdiv w0, w1, w2"),
            (0x7a49_1100, "ccmp w8, w9, #0x0, ne"),
            (0xba41_0904, "ccmn x8, #0x1, #0x4, eq"),
            (0x9ba2_7c20, "umull x0, w1, w2"),
            (0xb82a_d928, "str w8, [x9, w10, sxtw #2]"),
            (0xc8df_fc20, "ldar x0, [x1]"),
            (0x889f_fc20, "stlr w0, [x1]"),
            (0x885f_7c20, "ldxr w0, [x1]"),
            (0xc802_fc20, "stlxr w2, x0, [x1]"),
            (0xb8e2_0020, "ldaddal w2, w0, [x1]"),
            (0xc8e2_fc20, "casal x2, x0, [x1]"),
            (0x5ac0_0020, "rbit w0, w1"),
        ] {
            let decoded = text(word);
            assert!(
                decoded.starts_with(expected),
                "{word:#010x} decodes as {decoded:?}, not {expected:?}"
            );
            let (status, _) = lifted(word, NATIVE);
            assert_ne!(status, LiftStatus::Opaque, "{expected}");
            // Schema 32 keeps its earlier, inexact reading of each one.
            let (old_status, _) = lifted(word, 32);
            assert_ne!(old_status, LiftStatus::Exact, "{expected} under schema 32");
        }
    }

    #[test]
    fn pointer_authentication_is_a_keyed_effect_and_never_a_nop() {
        // PACIBSP signs X30 with key B and SP as the modifier.
        assert_eq!(
            lifted(0xd503_237f, NATIVE),
            (
                LiftStatus::Exact,
                vec![Effect::Aarch64PointerAuth {
                    op: Aarch64PacOp::Sign,
                    key: Aarch64PacKey::Ib,
                    pointer: reads(30, 64),
                    modifier: Some(Box::new(sp())),
                    modifier2: None,
                    destination: Some(x(30, 64)),
                }]
            )
        );
        // RETAB checks X30 and returns through it; X30 is not written.
        assert_eq!(
            lifted(0xd65f_0fff, NATIVE),
            (
                LiftStatus::Exact,
                vec![
                    Effect::Aarch64PointerAuth {
                        op: Aarch64PacOp::Authenticate,
                        key: Aarch64PacKey::Ib,
                        pointer: reads(30, 64),
                        modifier: Some(Box::new(sp())),
                        modifier2: None,
                        destination: None,
                    },
                    Effect::RegisterReturn {
                        target: reads(30, 64),
                    },
                ]
            )
        );
        // BRAA X0, X17: check with key A and X17, then branch to X0.
        let (status, effects) = lifted(0xd71f_0811, NATIVE);
        assert_eq!(status, LiftStatus::Exact);
        assert_eq!(
            effects,
            vec![
                Effect::Aarch64PointerAuth {
                    op: Aarch64PacOp::Authenticate,
                    key: Aarch64PacKey::Ia,
                    pointer: reads(0, 64),
                    modifier: Some(Box::new(reads(17, 64))),
                    modifier2: None,
                    destination: None,
                },
                Effect::Branch {
                    target: ControlTarget::Indirect {
                        value: reads(0, 64)
                    },
                    condition: None,
                },
            ]
        );
        // PACIZA X8: the zero modifier is absent.
        assert_eq!(
            lifted(0xdac1_23e8, NATIVE).1,
            vec![Effect::Aarch64PointerAuth {
                op: Aarch64PacOp::Sign,
                key: Aarch64PacKey::Ia,
                pointer: reads(8, 64),
                modifier: None,
                modifier2: None,
                destination: Some(x(8, 64)),
            }]
        );
    }

    #[test]
    fn pac_lr_preserves_both_modifiers_and_the_authenticating_return() {
        use Aarch64PacKey::{Ia, Ib};
        use Aarch64PacOp::{Authenticate, Sign};

        let schema = crate::ir::AARCH64_PAC_LR_IR_SCHEMA_VERSION;
        for (word, pc, signing_pc, op, key, returns) in [
            (0xdac1_a3fe, 0x2000, 0x2000, Sign, Ia, false),
            (0xdac1_a7fe, 0x0ce8, 0x0ce8, Sign, Ib, false),
            (0xf380_001f, 0x2000, 0x2000, Authenticate, Ia, false),
            (0xf3a0_00bf, 0x1010, 0x0ffc, Authenticate, Ib, false),
            (0x5500_001f, 0x3000, 0x3000, Authenticate, Ia, true),
            (0x5520_035f, 0x0d50, 0x0ce8, Authenticate, Ib, true),
            (0x5520_139f, 0x0fc4, 0x0d54, Authenticate, Ib, true),
            (0x553f_ffff, 0x40000, 4, Authenticate, Ib, true),
        ] {
            let mut wanted = vec![Effect::Aarch64PointerAuth {
                op,
                key,
                pointer: reads(30, 64),
                modifier: Some(Box::new(sp())),
                modifier2: Some(Box::new(constant(signing_pc, 64))),
                destination: (!returns).then(|| x(30, 64)),
            }];
            if returns {
                wanted.push(Effect::RegisterReturn {
                    target: reads(30, 64),
                });
            }
            assert_eq!(lifted_at(word, pc, schema), (LiftStatus::Exact, wanted));
            assert!(
                !lifted_at(word, pc, NATIVE).1.iter().any(|effect| {
                    matches!(
                        effect,
                        Effect::Aarch64PointerAuth {
                            modifier2: Some(_),
                            ..
                        }
                    )
                }),
                "{word:#010x} gained a PAC-LR effect in the frozen schema"
            );
        }
    }

    #[test]
    fn pac_lr_does_not_admit_neighbor_encodings() {
        for word in [
            0xdac1_83fe, // PACNBIASPPC is outside this profile.
            0xdac1_a7ff, // PACIBSPPC with an invalid fixed destination.
            0xf3a0_001e, // AUTIBSPPC with an invalid fixed low field.
            0x5520_001e, // RETABSPPC with an invalid fixed low field.
            0x5540_001f, // RET variant field 2.
        ] {
            assert!(pointer_auth_lr(word, 0x1000).is_none(), "{word:#010x}");
        }
    }

    #[test]
    fn division_compares_and_atomics_name_their_operands() {
        assert_eq!(
            lifted(0x1ac2_0c20, NATIVE).1,
            vec![Effect::Aarch64Divide {
                destination: x(0, 32),
                dividend: reads(1, 32),
                divisor: Box::new(reads(2, 32)),
                bits: 32,
                signed: true,
            }]
        );
        // CCMN X8, #1, #4, EQ: condition 0, immediate 1, fallback Z.
        assert_eq!(
            lifted(0xba41_0904, NATIVE).1,
            vec![Effect::Aarch64ConditionalCompare {
                code: 0,
                op: BinaryOp::Add,
                left: reads(8, 64),
                right: Value::Constant { value: 1, bits: 64 },
                bits: 64,
                fallback: 4,
            }]
        );
        // LDADDAL W2, W0, [X1]: memory becomes old + W2, W0 the old value.
        let old = Value::Read {
            location: Box::new(Location::Memory {
                address: base(1),
                bits: 32,
            }),
        };
        assert_eq!(
            lifted(0xb8e2_0020, NATIVE).1,
            vec![
                Effect::Write {
                    destination: Location::Memory {
                        address: base(1),
                        bits: 32,
                    },
                    value: binary(BinaryOp::Add, old.clone(), reads(2, 32), 32),
                    zero_extend_upper: false,
                },
                Effect::Write {
                    destination: Location::Register { slice: x(0, 32) },
                    value: old,
                    zero_extend_upper: true,
                },
            ]
        );
        // STLXR W2, X0, [X1]: the status goes to W2.
        assert_eq!(
            lifted(0xc802_fc20, NATIVE).1,
            vec![Effect::Aarch64StoreExclusive {
                status: x(2, 32),
                value: reads(0, 64),
                address: base(1),
                bits: 64,
            }]
        );
        // A status register equal to the transferred register is
        // constrained unpredictable (STLXR W0, X0, [X1]).
        assert_eq!(lifted(0xc800_fc20, NATIVE).0, LiftStatus::Opaque);
        // UMULL X0, W1, W2: the zero-extended product.
        let extend = |number| Value::Extend {
            value: Box::new(reads(number, 32)),
            bits: 64,
            signed: false,
        };
        assert_eq!(
            lifted(0x9ba2_7c20, NATIVE).1,
            vec![Effect::Write {
                destination: Location::Register { slice: x(0, 64) },
                value: binary(BinaryOp::Multiply, extend(1), extend(2), 64),
                zero_extend_upper: false,
            }]
        );
        // BRK #1 traps.
        assert_eq!(
            lifted(0xd420_0020, NATIVE).1,
            vec![Effect::Aarch64Trap {
                trap: Aarch64TrapKind::Breakpoint,
                immediate: 1,
            }]
        );
    }
    #[test]
    fn load_pair_of_signed_words_extends_each_word() {
        // LDPSW X0, X1, [SP, #24]: imm7 = 6 scaled by 4 (Arm ARM C6.2.169),
        // the word taken from gofmt for macOS.
        assert!(
            text(0x6943_07e0).starts_with("ldpsw x0, x1"),
            "{}",
            text(0x6943_07e0)
        );
        let word_at = |displacement: i64| Value::Extend {
            value: Box::new(Value::Read {
                location: Box::new(Location::Memory {
                    address: memory_address(31, displacement),
                    bits: 32,
                }),
            }),
            bits: 64,
            signed: true,
        };
        assert_eq!(
            lifted(0x6943_07e0, NATIVE),
            (
                LiftStatus::Exact,
                vec![
                    Effect::Write {
                        destination: Location::Register { slice: x(0, 64) },
                        value: word_at(24),
                        zero_extend_upper: false,
                    },
                    Effect::Write {
                        destination: Location::Register { slice: x(1, 64) },
                        value: word_at(28),
                        zero_extend_upper: false,
                    },
                ]
            )
        );
        // Pre-index LDPSW X2, X3, [X4, #-8]!: loads at X4 - 8, X4 - 4, then
        // X4 -= 8.
        let (status, effects) = lifted(0x69ff_0c82, NATIVE);
        assert!(
            text(0x69ff_0c82).starts_with("ldpsw x2, x3"),
            "{}",
            text(0x69ff_0c82)
        );
        assert_eq!(status, LiftStatus::Exact);
        let word_from = |base: u32, displacement: i64| Value::Extend {
            value: Box::new(Value::Read {
                location: Box::new(Location::Memory {
                    address: memory_address(base, displacement),
                    bits: 32,
                }),
            }),
            bits: 64,
            signed: true,
        };
        assert_eq!(
            effects,
            vec![
                Effect::Write {
                    destination: Location::Register { slice: x(2, 64) },
                    value: word_from(4, -8),
                    zero_extend_upper: false,
                },
                Effect::Write {
                    destination: Location::Register { slice: x(3, 64) },
                    value: word_from(4, -4),
                    zero_extend_upper: false,
                },
                memory_writeback(4, -8),
            ]
        );
        // Post-index LDPSW X2, X3, [X4], #8 (mode 01, imm7 = 2): loads at X4
        // and X4 + 4, then X4 += 8.
        let word = 0x68c1_0c82;
        assert!(text(word).starts_with("ldpsw x2, x3"), "{}", text(word));
        let (_, effects) = lifted(word, NATIVE);
        assert_eq!(
            effects[0],
            Effect::Write {
                destination: Location::Register { slice: x(2, 64) },
                value: word_from(4, 0),
                zero_extend_upper: false,
            }
        );
        assert_eq!(effects[2], memory_writeback(4, 8));
        // Mode 00 is unallocated, and schema 32 keeps its earlier reading.
        assert_eq!(lifted(0x6843_07e0, NATIVE).0, LiftStatus::Opaque);
        assert_ne!(lifted(0x6943_07e0, 32).0, LiftStatus::Exact);
    }
}
