//! Bounded symbolic composition for immutable Thumb register routines.
//! The machine is shared by nested calls, including the actual LR. There
//! is no automatic register restoration at a call/return boundary. A
//! successful return must prove the destination from executed operations.
//! No memory writes, implicit ABI, stack alias or unwind assumptions.
use super::{constant, destination, write};
use crate::ir::{Effect, FlagRule, LiftStatus, Location, RegisterSlice, Value};

const MAX_DEPTH: usize = 10;
const MAX_STEPS: usize = 80;
const MAX_NODES: usize = 512;
#[derive(Default)]
struct State {
    regs: [Option<Value>; 15],
    flags: Option<Effect>,
    active: Vec<u64>,
    fuel: usize,
    nodes: usize,
}
fn number(slice: &RegisterSlice) -> Option<usize> {
    let n = slice.root.strip_prefix("arm_r")?.parse::<usize>().ok()?;
    (slice.low_bit == 0 && slice.bits == 32 && n < 15 && n != 13).then_some(n)
}
fn read(n: usize) -> Value {
    Value::Read {
        location: Box::new(Location::Register {
            slice: RegisterSlice {
                root: format!("arm_r{n}").into(),
                bits: 32,
                low_bit: 0,
            },
        }),
    }
}
fn size(v: &Value) -> usize {
    match v {
        Value::Binary { left, right, .. } => 1 + size(left) + size(right),
        _ => 1,
    }
}
impl State {
    fn subst(&mut self, v: &Value) -> Option<Value> {
        self.nodes = self.nodes.checked_sub(1)?;
        match v {
            Value::Constant { bits: 32, .. } => Some(v.clone()),
            Value::Read { location } => {
                let Location::Register { slice } = location.as_ref() else {
                    return None;
                };
                let n = number(slice)?;
                match self.regs[n].as_ref() {
                    None => Some(read(n)),
                    Some(expr) => {
                        self.nodes = self.nodes.checked_sub(size(expr))?;
                        Some(expr.clone())
                    }
                }
            }
            Value::Binary {
                op,
                left,
                right,
                bits: 32,
            } => Some(Value::Binary {
                op: *op,
                left: Box::new(self.subst(left)?),
                right: Box::new(self.subst(right)?),
                bits: 32,
            }),
            _ => None,
        }
    }
    fn scalar(&mut self, pc: u64, bytes: &[u8]) -> Option<()> {
        let ir = crate::ir::thumb_scalar(bytes, pc)?;
        if ir.status != LiftStatus::Exact {
            return None;
        }
        let [
            Effect::Write {
                destination: Location::Register { slice },
                value,
                zero_extend_upper: false,
            },
            tail @ ..,
        ] = ir.effects.as_slice()
        else {
            return None;
        };
        let n = number(slice)?;
        let expr = self.subst(value)?;
        match tail {
            [] => {}
            [
                Effect::Flags {
                    op,
                    rule,
                    left,
                    right,
                    bits: 32,
                },
            ] => {
                // A logical or shift operation may inherit C or V. Do not
                // discard a previous flag definition in that case.
                if self.flags.is_some()
                    && !matches!(rule, FlagRule::Arm32Add | FlagRule::Arm32Subtract)
                {
                    return None;
                }
                self.flags = Some(Effect::Flags {
                    op: *op,
                    rule: *rule,
                    left: self.subst(left)?,
                    right: self.subst(right)?,
                    bits: 32,
                });
            }
            _ => return None,
        }
        self.regs[n] = Some(expr);
        Some(())
    }
    fn walk<'a>(
        &mut self,
        entry: u64,
        expected: u64,
        get: &impl Fn(u64, usize) -> Option<&'a [u8]>,
    ) -> Option<()> {
        if entry & 1 != 0
            || self.active.len() >= MAX_DEPTH
            || self.active.contains(&entry)
            || expected >= 0xf0000000
        {
            return None;
        }
        self.active.push(entry);
        let mut pc = entry;
        loop {
            self.fuel = self.fuel.checked_sub(1)?;
            let h = u16::from_le_bytes(get(pc, 2)?.try_into().ok()?);
            let len = if h >= 0xe800 { 4 } else { 2 };
            let next = pc.checked_add(len)?;
            if next > u64::from(u32::MAX) {
                return None;
            }
            let bytes = get(pc, len as usize)?;
            match h {
                _ if h & 0xff87 == 0x4700 => {
                    let reg = usize::from(h >> 3 & 15);
                    if self.regs.get(reg)?.as_ref() != Some(&constant(expected as u32)) {
                        return None;
                    }
                    self.active.pop();
                    return Some(());
                }
                _ if destination(pc, bytes).is_some() => {
                    let target = destination(pc, bytes)?;
                    self.regs[14] = Some(constant((next | 1) as u32));
                    self.walk(target, next | 1, get)?;
                }
                // MOV high register (including explicit LR save/restore).
                _ if h & 0xff00 == 0x4600 => {
                    let n = usize::from(h >> 3 & 15);
                    let d = usize::from(h & 7 | (h >> 4) & 8);
                    if n >= 15 || d >= 15 || n == 13 || d == 13 {
                        return None;
                    }
                    let value = self.subst(&read(n))?;
                    self.regs[d] = Some(value);
                }
                // Permit only register-only Thumb forms. The native lifter
                // supplies widths, operands, flag rules and encoding checks.
                0x0000..=0x3fff | 0x4000..=0x43ff | 0xea00..=0xebff | 0xf04f | 0xf44f => {
                    self.scalar(pc, bytes)?
                }
                _ if matches!(h & 0xfbf0, 0xf240 | 0xf2c0) => {
                    let l = u16::from_le_bytes(bytes[2..].try_into().ok()?);
                    let n = usize::from(l >> 8 & 15);
                    if n == 13 || n == 15 || l & 0x8000 != 0 {
                        return None;
                    }
                    let v =
                        u32::from((h & 15) << 12 | (h & 1024) << 1 | (l & 0x7000) >> 4 | l & 255);
                    let value = if h & 0x80 == 0 {
                        v
                    } else {
                        let Some(Value::Constant { bits: 32, value }) = self.regs[n].as_ref()
                        else {
                            return None;
                        };
                        (v << 16) | (*value as u32 & 0xffff)
                    };
                    self.regs[n] = Some(constant(value));
                }
                0x4800..=0x4fff => {
                    let slot = ((pc + 4) & !3) + u64::from(h & 255) * 4;
                    let v = u32::from_le_bytes(get(slot, 4)?.try_into().ok()?);
                    self.regs[usize::from(h >> 8 & 7)] = Some(constant(v));
                }
                0xe000..=0xe7ff => {
                    let off = ((h << 5) as i16 >> 4) as i64;
                    pc = (pc + 4).checked_add_signed(off)?;
                    continue;
                }
                _ => return None,
            }
            pc = next;
        }
    }
}

pub(super) fn compose<'a>(
    target: u64,
    link: u64,
    get: &impl Fn(u64, usize) -> Option<&'a [u8]>,
) -> Option<Vec<Effect>> {
    if link & 1 == 0 {
        return None;
    }
    let mut state = State {
        fuel: MAX_STEPS,
        nodes: MAX_NODES,
        ..Default::default()
    };
    state.regs[14] = Some(constant(link as u32));
    state.walk(target, link, get)?;
    let mut effects = Vec::new();
    for (n, reg) in state.regs.into_iter().enumerate() {
        if let Some(v) = reg {
            effects.push(write(n, v));
        }
    }
    effects.extend(state.flags);
    Some(effects)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn run(words: &[u16]) -> Option<Vec<Effect>> {
        let b: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        compose(0, 0x101, &|p, n| b.get(p as usize..p as usize + n))
    }
    #[test]
    fn thumb_recursive_saved_link_return_and_live_clobbers() {
        // MOV R3,LR ; BL 10 ; MOV LR,R3 ; BX LR ; MOV R0,R1 ; BX LR
        let result = run(&[0x4673, 0xf000, 0xf802, 0x469e, 0x4770, 0x4608, 0x4770]).unwrap();
        assert_eq!(
            result,
            vec![
                write(0, read(1)),
                write(3, constant(0x101)),
                write(14, constant(0x101))
            ]
        );
        // Returning through the saved register leaves the inner link in LR.
        let r = run(&[0x4673, 0xf000, 0xf801, 0x4718, 0x4770]).unwrap();
        assert_eq!(r, vec![write(3, constant(0x101)), write(14, constant(7))]);
    }
    #[test]
    fn thumb_recursive_rejects_lost_link_alias_cycle_and_partial_flags() {
        for w in [
            &[0x4673, 0xf000, 0xf801, 0x4718, 0x4603, 0x4770][..],
            &[0xf000, 0xf800, 0x4770],
            &[0xf7ff, 0xfffe, 0x4770],
            &[0xe7fe],
            &[0xb500, 0xbd00],
            &[0x1840, 0x0040, 0x4770],
            &[0x6008, 0x4770],
            &[0x6808, 0x4770],
            &[0xbf08, 0x4770],
        ] {
            assert!(run(w).is_none(), "{w:x?}");
        }
    }
    #[test]
    fn thumb_recursive_substitution_and_flags() {
        let r = run(&[0xeb00, 0x00c0, 0x0100, 0x4770]).unwrap();
        let [
            Effect::Write {
                value: Value::Binary { left, .. },
                ..
            },
            _,
            Effect::Flags {
                left: lhs,
                rule: FlagRule::Arm32ShiftCarry,
                ..
            },
        ] = &r[..]
        else {
            panic!()
        };
        assert_eq!(left.as_ref(), lhs);
        assert!(matches!(lhs, Value::Binary { .. }));
    }
}
