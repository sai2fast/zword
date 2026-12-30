//! Compose a small, closed class of returning Thumb helpers at BL.
//! Use the immutable image, not disassembly text or a function name.
//! This describes normal execution. A memory-mapped load stays a load.
//! Neither an ABI, a literal pointer nor a returned value is proof of
//! what happens at an unrecognized call.

use super::{
    AnalysisStatus, ArmMode, CalleeSource, FunctionGraph, FunctionIr, LiftStatus, SemanticProfile,
};
use crate::ir::{
    Arm32SystemOp, BinaryOp, CallConvention, ControlTarget, Effect, EffectiveAddressParts,
    Location, RegisterSlice, Value,
};

#[path = "thumb_compose.rs"]
mod thumb_compose;

pub(crate) fn lift(
    graph: &FunctionGraph,
    profile: &SemanticProfile,
    callees: &dyn CalleeSource,
) -> FunctionIr {
    let mut ir = super::lift_function_for_profile(graph, profile);
    if graph.architecture != "arm"
        || !matches!(graph.format.as_str(), "elf" | "raw_firmware")
        || graph.arm_mode != Some(ArmMode::Thumb)
        || !profile.has_outputs_027()
        || !profile.has_arm32_predicated_effects()
        || ir.partial_count == 0
    {
        return ir;
    }
    let Some(source) = callees.constant_literals() else {
        return ir;
    };
    let get = |pc: u64, n: usize| source.fixed_arm_bytes(pc, n);
    let mut resolved = 0;
    // Thumb IT materialization can split a block, retaining the real PCs.
    // Require a one-to-one mapping before borrowing evidence from the graph.
    let mut records = std::collections::BTreeMap::new();
    for r in graph.blocks.iter().flat_map(|b| &b.instructions) {
        if records.insert(r.address, r).is_some() {
            return ir;
        }
    }
    if ir.blocks.iter().flat_map(|b| &b.instructions).count() != records.len() {
        return ir;
    }
    let mut seen = std::collections::BTreeSet::new();
    for i in ir.blocks.iter().flat_map(|b| &b.instructions) {
        if !seen.insert(i.address)
            || !records
                .get(&i.address)
                .is_some_and(|r| r.size == i.size && i.bytes.as_str() == &*r.bytes.as_str())
        {
            return ir;
        }
    }
    for block in &mut ir.blocks {
        for op in &mut block.instructions {
            let r = records[&op.address];
            let pc = op.address;
            let [
                Effect::AbiCall {
                    target: ControlTarget::Direct { address: target },
                    convention: CallConvention::Aapcs32 | CallConvention::Aapcs32Vfp,
                    link_address: None,
                    go_evidence: None,
                },
            ] = op.effects.as_slice()
            else {
                continue;
            };
            if op.status != LiftStatus::Partial
                || r.address != pc
                || r.size != 4
                || op.size != 4
                || r.flow != "call"
                || r.thumb_it.is_some()
                || r.go_call.is_some()
                || pc >= 0xf0000000 - 4
                || r.successors[..] != [pc + 4]
                || !records.contains_key(&(pc + 4))
                || get(pc, 4) != Some(r.bytes.as_slice())
                || destination(pc, r.bytes.as_slice()) != Some(*target)
            {
                continue;
            }
            let link = (pc + 4) | 1;
            if let Some(effects) = body(*target, &get)
                .map(|mut effects| {
                    effects.push(write(14, constant(link as u32)));
                    effects
                })
                .or_else(|| thumb_compose::compose(*target, link, &get))
            {
                op.effects = effects;
                op.status = LiftStatus::Exact;
                resolved += 1;
            }
        }
    }
    ir.partial_count -= resolved;
    ir.exact_count += resolved;
    // Same test as lift_function. Run before any tail trimming.
    if resolved > 0
        && graph.status == AnalysisStatus::Complete
        && ir.partial_count == 0
        && ir.opaque_count == 0
    {
        ir.status = AnalysisStatus::Complete;
    }
    ir
}

fn destination(pc: u64, bytes: &[u8]) -> Option<u64> {
    let &[a, b, c, d] = bytes else { return None };
    let h = u32::from(u16::from_le_bytes([a, b]));
    let l = u32::from(u16::from_le_bytes([c, d]));
    if pc & 1 != 0 || h & 0xf800 != 0xf000 || l & 0xd000 != 0xd000 {
        return None;
    }
    let s = h >> 10 & 1;
    let disp = s << 24
        | (!(s ^ (l >> 13)) & 1) << 23
        | (!(s ^ (l >> 11)) & 1) << 22
        | (h & 1023) << 12
        | (l & 2047) << 1;
    let offset = ((disp << 7) as i32) >> 7;
    let target = pc.checked_add(4)?.checked_add_signed(i64::from(offset))?;
    (target <= u64::from(u32::MAX)).then_some(target)
}
fn constant(v: u32) -> Value {
    Value::Constant {
        value: v.into(),
        bits: 32,
    }
}
fn write(reg: usize, value: Value) -> Effect {
    Effect::Write {
        destination: Location::Register {
            slice: RegisterSlice {
                root: format!("arm_r{reg}").into(),
                low_bit: 0,
                bits: 32,
            },
        },
        value,
        zero_extend_upper: false,
    }
}

// LDRB Rt,[Rn,#imm5] / AND.W Rt,Rt,#imm8 / BX LR. Require the
// whole leaf so the address uses the incoming register even if Rn == Rt.
// The mask must consume the load once without a second result or a flag
// write. Keep the read in the result expression, including for MMIO.
fn masked_byte(pc: u64, bytes: &[u8]) -> Option<Vec<Effect>> {
    let &[lo, 0x78..=0x7f, src, 0xf0, mask, dst, 0x70, 0x47] = bytes else {
        return None;
    };
    // A zero mask could let constant folding erase the load.
    if src != (lo & 7) || dst != src || mask == 0 || pc > u64::from(u32::MAX) - 7 {
        return None;
    }
    let load = crate::ir::thumb_scalar(&bytes[..2], pc)?;
    let mut masked = crate::ir::thumb_scalar(&bytes[2..6], pc + 2)?;
    if load.status != LiftStatus::Exact || masked.status != LiftStatus::Exact {
        return None;
    }
    let [
        Effect::Write {
            destination: loaded @ Location::Register { .. },
            value,
            zero_extend_upper: false,
        },
    ] = load.effects.as_slice()
    else {
        return None;
    };
    let Value::Extend {
        value: byte,
        bits: 32,
        signed: false,
    } = value
    else {
        return None;
    };
    if !matches!(byte.as_ref(), Value::Read { location }
        if matches!(location.as_ref(), Location::Memory { bits: 8, .. }))
    {
        return None;
    }
    let [
        Effect::Write {
            destination,
            value:
                Value::Binary {
                    op: BinaryOp::And,
                    left,
                    right,
                    bits: 32,
                },
            zero_extend_upper: false,
        },
    ] = masked.effects.as_mut_slice()
    else {
        return None;
    };
    if *destination != *loaded
        || !matches!(left.as_ref(), Value::Read { location } if location.as_ref() == loaded)
        || right.as_ref() != &constant(u32::from(mask))
    {
        return None;
    }
    **left = value.clone();
    Some(masked.effects)
}

fn body<'a>(mut pc: u64, get: &impl Fn(u64, usize) -> Option<&'a [u8]>) -> Option<Vec<Effect>> {
    if pc & 1 != 0 {
        return None;
    }
    let half = |p| Some(u16::from_le_bytes(get(p, 2)?.try_into().ok()?));
    let mut regs = [None::<u32>; 4];
    let mut last = None;
    for step in 0..=6 {
        let op = half(pc)?;
        // BX LR is the only accepted exit. BL set bit zero of LR.
        if op == 0x4770 {
            let mut effects = Vec::new();
            for (reg, v) in regs.into_iter().enumerate() {
                if let Some(v) = v {
                    effects.push(write(reg, constant(v)))
                }
            }
            effects.extend(last);
            return Some(effects);
        }
        // Never erase, duplicate or reorder an observable operation.
        if last.is_some() {
            return None;
        }
        match op {
            0x7800..=0x7fff if step == 0 => return masked_byte(pc, get(pc, 8)?),
            0xb672 | 0xb662 => {
                last = Some(Effect::Arm32System {
                    op: Arm32SystemOp::InterruptMask,
                    name: if op == 0xb672 {
                        "disable_irq"
                    } else {
                        "enable_irq"
                    }
                    .to_owned(),
                    immediate: None,
                    source: None,
                    destination: None,
                });
            }
            _ if op & 0xf800 == 0x4800 => {
                let slot = (pc.checked_add(4)? & !3).checked_add(u64::from(op & 255) * 4)?;
                *regs.get_mut(usize::from((op >> 8) & 7))? =
                    Some(u32::from_le_bytes(get(slot, 4)?.try_into().ok()?));
            }
            _ if matches!(op & 0xfbf0, 0xf240 | 0xf2c0) => {
                pc = pc.checked_add(2)?;
                let l = half(pc)?;
                if l & 0x8000 != 0 {
                    return None;
                }
                let idx = usize::from(l >> 8 & 15);
                let slot = regs.get_mut(idx)?;
                let imm =
                    u32::from((op & 15) << 12 | (op & 0x400) << 1 | (l & 0x7000) >> 4 | l & 255);
                *slot = Some(if op & 0x80 == 0 {
                    imm
                } else {
                    ((*slot)? & 0xffff) | (imm << 16)
                });
            }
            _ if op & 0xf800 == 0x6800 => {
                let base = (*regs.get(usize::from(op >> 3 & 7))?)?;
                let addr = base.checked_add(u32::from((op >> 6) & 31) * 4)?;
                if addr & 3 != 0 {
                    return None;
                }
                let rd = usize::from(op & 7);
                *regs.get_mut(rd)? = None;
                let address = EffectiveAddressParts {
                    segment: None,
                    linear_bits: None,
                    base: None,
                    index: None,
                    index_signed: false,
                    scale: 1,
                    displacement: 0,
                    address_bits: 32,
                    absolute: Some(addr.into()),
                };
                last = Some(write(
                    rd,
                    Value::Read {
                        location: Box::new(Location::Memory {
                            address: address.into(),
                            bits: 32,
                        }),
                    },
                ));
            }
            _ => return None,
        }
        pc = pc.checked_add(2)?;
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    fn prove(b: &[u8]) -> Option<Vec<Effect>> {
        body(0, &|p, n| b.get(p as usize..p as usize + n))
    }
    #[test]
    fn thumb_leaf_checks_link_branch_and_mode() {
        assert_eq!(destination(0x1000, &[0, 0xf0, 2, 0xf8]), Some(0x1008));
        assert_eq!(destination(0x1000, &[255, 0xf7, 0xfc, 0xff]), Some(0xffc));
        assert_eq!(destination(0x1000, &[0, 0xf0, 2, 0xe8]), None);
        assert_eq!(destination(1, &[0, 0xf0, 2, 0xf8]), None);
        assert_eq!(prove(&[0x70, 0x47]), Some(vec![]));
    }
    #[test]
    fn thumb_leaf_keeps_system_effects_and_dynamic_reads() {
        for (a, n) in [(0x72, "disable_irq"), (0x62, "enable_irq")] {
            assert!(
                matches!(&prove(&[a,0xb6,0x70,0x47]).unwrap()[..],[Effect::Arm32System{op:Arm32SystemOp::InterruptMask,name,..}] if name==n)
            );
        }
        let r = prove(&[1, 0x4b, 0x58, 0x68, 0x70, 0x47, 0, 0, 0, 0x20, 0, 0x40]).unwrap();
        assert_eq!(r[0], write(3, constant(0x40002000)));
        assert!(
            matches!(&r[1],Effect::Write{value:Value::Read{location},..} if matches!(&**location,Location::Memory{address,bits:32} if address.absolute==Some(0x40002004)))
        );
        let r = prove(&[0x41, 0xf2, 4, 0, 0xce, 0xf2, 0, 0, 0, 0x68, 0x70, 0x47]).unwrap();
        assert!(
            matches!(&r[..],[Effect::Write{value:Value::Read{location},..}] if matches!(&**location,Location::Memory{address,bits:32} if address.absolute==Some(0xe0001004)))
        );
    }
    #[test]
    fn thumb_leaf_masked_byte_reads_once_from_original_base() {
        for (bytes, rt, rn, offset, mask) in [
            ([0, 0x7c, 0, 0xf0, 1, 0, 0x70, 0x47], 0, 0, 16, 1),
            ([0xd5, 0x7f, 5, 0xf0, 0xa5, 5, 0x70, 0x47], 5, 2, 31, 0xa5),
        ] {
            let address = EffectiveAddressParts {
                segment: None,
                linear_bits: None,
                base: Some(RegisterSlice {
                    root: format!("arm_r{rn}").into(),
                    low_bit: 0,
                    bits: 32,
                }),
                index: None,
                index_signed: false,
                scale: 1,
                displacement: offset,
                address_bits: 32,
                absolute: None,
            };
            let byte = Value::Read {
                location: Box::new(Location::Memory {
                    address: address.into(),
                    bits: 8,
                }),
            };
            let result = Value::Binary {
                op: BinaryOp::And,
                left: Box::new(Value::Extend {
                    value: Box::new(byte),
                    bits: 32,
                    signed: false,
                }),
                right: Box::new(constant(mask)),
                bits: 32,
            };
            assert_eq!(prove(&bytes), Some(vec![write(rt, result)]));
        }
    }
    #[test]
    fn thumb_leaf_masked_byte_rejects_unmodeled_effects() {
        for bytes in [
            &[0, 0x7c, 0x10, 0xf0, 1, 0, 0x70, 0x47][..], // ANDS
            &[0, 0x7c, 1, 0xf0, 1, 0, 0x70, 0x47],        // another source
            &[0, 0x7c, 0, 0xf0, 1, 1, 0x70, 0x47],        // two live results
            &[0, 0x7c, 0, 0xf0, 0, 0, 0x70, 0x47],        // zero mask
            &[0, 0x7c, 0, 0xf0, 1, 0, 0x18, 0x47],        // BX r3
            &[0, 0x7c, 0, 0xf0, 1, 0, 0x70],              // truncated return
            &[0, 0x7c, 0, 0x7c, 0, 0xf0, 1, 0, 0x70, 0x47],
            &[0, 0x7c, 0, 0x70, 0, 0xf0, 1, 0, 0x70, 0x47],
            &[0x40, 0xf2, 1, 0, 0, 0x7c, 0, 0xf0, 1, 0, 0x70, 0x47],
        ] {
            assert_eq!(prove(bytes), None, "{bytes:x?}");
        }
    }
    #[test]
    fn thumb_leaf_rejects_missing_evidence_and_hidden_effects() {
        for b in [
            &[0, 0x48, 0x70, 0x47][..],
            &[0, 0x68, 0x70, 0x47],
            &[0, 0x60, 0x70, 0x47],
            &[0x72, 0xb6, 0x62, 0xb6, 0x70, 0x47],
            &[0x08, 0xbf, 0x70, 0x47],
            &[0x70, 0x46],
            &[0xce, 0xf2, 0, 0, 0x70, 0x47],
            &[0x40, 0xf2, 0, 4, 0x70, 0x47],
        ] {
            assert_eq!(prove(b), None);
        }
    }
}
