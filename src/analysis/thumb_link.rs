//! Normal-return link identity on the original, byte-checked Thumb CFG.
//! Every fact holds on ALL incoming paths. The only memory facts tracked
//! are whole words equal to the incoming link, relative to entry SP.
//! This projection makes no claim about totality, exception unstacking,
//! unrelated saved registers, ABI, or hardware. Never promote a premise.
use super::{AnalysisStatus, ArmMode, FunctionGraph, InstructionRecord};
use crate::ir::{
    Arm32SystemOp, ControlTarget, Effect, FunctionIr, InstructionIr, LiftStatus, Location,
    RegisterSlice,
};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

const MAX_OPS: usize = 2048;
const MAX_STEPS: usize = 16384;
const MAX_SLOTS: usize = 32;
const MAX_FACTS: usize = 128;
const SP: u16 = 1 << 13;
const LR: u16 = 1 << 14;
const PC: u16 = 1 << 15;

#[derive(Debug, Serialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
enum Premise {
    // A constant address alone says nothing about the entry stack.
    StoreDisjoint {
        pc: u64,
        link_slot_from_entry_sp: i32,
        address: Option<u32>,
        bytes: u32,
    },
    // A direct BL with only ABI effects supplies NO return guarantee.
    ChildReturnsToLinkWithSameSpAndPreservesSlots {
        pc: u64,
        target: u64,
        link: u64,
        child_sp_from_entry: i32,
        link_slots_from_entry_sp: Vec<i32>,
    },
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
enum Gap {
    UnknownEffect,
    UnknownControl,
    Predicated,
    StackWrite,
    StackConflict,
    FrameBounds,
    LinkLost,
    Unbalanced,
    MissingExit,
    Limit,
}

#[derive(Debug, Default, Serialize)]
pub(super) struct Report {
    /// True only if every ordinary exit uses the incoming link, restores
    /// SP and needs no extra store-separation or child-return premises.
    pub(super) unconditionally_preserves_link: bool,
    preserves_link_if_premises_hold: bool,
    exits: BTreeSet<u64>,
    premises: BTreeSet<Premise>,
    gaps: BTreeSet<(u64, Gap)>,
    /// A definitely overlapping stack write kills the saved equality.
    /// The bytes could still agree by coincidence.
    invalidated: BTreeSet<(u64, i32)>,
    max_local_frame: u32,
    scope: &'static str,
}

#[derive(Debug, Clone, Eq, PartialEq)]
struct State {
    sp: i32,
    lr: bool,
    saved: BTreeSet<i32>,
    constants: [Option<u32>; 15],
}
impl State {
    fn entry() -> Self {
        Self {
            sp: 0,
            lr: true,
            saved: BTreeSet::new(),
            constants: [None; 15],
        }
    }
    fn meet(&mut self, other: &Self) -> Result<bool, Gap> {
        if self.sp != other.sp {
            return Err(Gap::StackConflict);
        }
        let old = self.clone();
        self.lr &= other.lr;
        self.saved.retain(|s| other.saved.contains(s));
        for (x, y) in self.constants.iter_mut().zip(&other.constants) {
            if *x != *y {
                *x = None;
            }
        }
        Ok(*self != old)
    }
    // Restrict to locally owned, non-wrapping frame offsets. Once a slot
    // has been deallocated, a later allocation does not revive its fact.
    fn adjust(&mut self, amount: i32) -> Result<(), Gap> {
        self.sp = self.sp.checked_add(amount).ok_or(Gap::FrameBounds)?;
        if !(-1_048_576..=0).contains(&self.sp) {
            return Err(Gap::FrameBounds);
        }
        self.saved.retain(|&slot| slot >= self.sp);
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stack {
    Push(u16),
    Pop(u16),
    Adjust(i32),
}
fn stack(bytes: &[u8]) -> Option<Stack> {
    use Stack::*;
    match *bytes {
        // Narrow PUSH / POP, and ADD / SUB SP, #imm.
        [lo, h @ (0xb4 | 0xb5 | 0xbc | 0xbd)] if lo != 0 || h & 1 != 0 => {
            let list = u16::from(lo);
            Some(if h & 8 == 0 {
                Push(list | if h & 1 != 0 { LR } else { 0 })
            } else {
                Pop(list | if h & 1 != 0 { PC } else { 0 })
            })
        }
        [lo, 0xb0] => Some(Adjust(i32::from(lo & 127) * if lo < 128 { 4 } else { -4 })),
        // STMDB SP! and LDMIA SP!. Reject unpredictable register lists.
        [b @ (0x2d | 0xbd), 0xe8 | 0xe9, lo, hi] => {
            let mask = u16::from_le_bytes([lo, hi]);
            if mask.count_ones() < 2 || mask & SP != 0 {
                return None;
            }
            match (b, bytes[1]) {
                (0x2d, 0xe9) if mask & PC == 0 => Some(Push(mask)),
                (0xbd, 0xe8) if mask & (LR | PC) != (LR | PC) => Some(Pop(mask)),
                _ => None,
            }
        }
        // Single-register aliases STR Rt,[SP,#-4]! and LDR Rt,[SP],#4.
        [0x4d, 0xf8, 4, high] if high & 15 == 13 && high >> 4 != 13 && high >> 4 != 15 => {
            Some(Push(1 << (high >> 4)))
        }
        [0x5d, 0xf8, 4, high] if high & 15 == 11 && high >> 4 != 13 => Some(Pop(1 << (high >> 4))),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy)]
enum Address {
    Stack(u32),
    Fixed(u32),
    Base(usize, u32),
    Unknown,
}

#[derive(Debug, Clone)]
enum Op {
    Stack(Stack),
    Return,
    // The parent projection is conditional on normal child behavior.
    Child(u64),
    // All addresses and source values are from the instruction pre-state.
    Other {
        clobber: u16,
        stores: Vec<(Address, u32)>,
        mov: Option<(usize, bool, u32)>,
    },
}
#[derive(Debug)]
struct Step {
    op: Result<Op, Gap>,
    next: Vec<u64>,
}

fn reg(r: &RegisterSlice) -> Option<usize> {
    let n = r.root.strip_prefix("arm_r")?.parse::<usize>().ok()?;
    (n < 15 && r.bits == 32 && r.low_bit == 0).then_some(n)
}

// MOVW/MOVT are the only register constants needed to describe static
// peripheral stores. A join or any unrecognized write loses the constant.
fn mov(bytes: &[u8]) -> Option<(usize, bool, u32)> {
    let [a, b, c, d] = *bytes else { return None };
    let first = u16::from_le_bytes([a, b]);
    let high = match first & 0xfbf0 {
        0xf240 => false,
        0xf2c0 => true,
        _ => return None,
    };
    let rd = usize::from(d & 15);
    if d & 128 != 0 || rd == 13 || rd >= 15 {
        return None;
    }
    let imm =
        ((first & 15) << 12) | ((first & 0x400) << 1) | (u16::from(d & 0x70) << 4) | u16::from(c);
    Some((rd, high, u32::from(imm)))
}

fn decode(r: &InstructionRecord, i: &InstructionIr) -> Result<Op, Gap> {
    let pc = r.address;
    let bytes = r.bytes.as_slice();
    let after = pc + u64::from(r.size);
    if r.thumb_it.is_some() || r.go_call.is_some() || r.jump_table.is_some() {
        return Err(Gap::Predicated);
    }
    let effects = i.effects.as_slice();
    if i.status != LiftStatus::Exact {
        if i.status == LiftStatus::Partial
            && r.flow == "call"
            && r.successors[..] == [after]
            && after < 0xf0000000
            && let [
                Effect::AbiCall {
                    target: ControlTarget::Direct { address },
                    ..
                },
            ] = effects
            && crate::arm32::direct_call(ArmMode::Thumb, bytes, pc)
                == Some((*address, ArmMode::Thumb))
        {
            return Ok(Op::Child(*address));
        }
        return Err(Gap::UnknownEffect);
    }
    if effects.is_empty() {
        return Err(Gap::UnknownEffect);
    }
    if r.flow == "return" && r.successors.is_empty() {
        if !effects
            .iter()
            .any(|e| matches!(e, Effect::Arm32Return { .. }))
        {
            return Err(Gap::UnknownControl);
        }
        if bytes == [0x70, 0x47] {
            return Ok(Op::Return);
        }
        if let Some(Stack::Pop(mask)) = stack(bytes)
            && mask & PC != 0
        {
            return Ok(Op::Stack(Stack::Pop(mask)));
        }
        return Err(Gap::UnknownControl);
    }
    if r.flow == "next"
        && r.successors[..] == [after]
        && let Some(action) = stack(bytes)
    {
        if matches!(action,Stack::Pop(mask) if mask & PC != 0) {
            return Err(Gap::UnknownControl);
        }
        return Ok(Op::Stack(action));
    }
    let mut clobber = 0u16;
    let mut stores = Vec::new();
    let mut branch = None;
    for e in effects {
        match e {
            Effect::Write {
                destination: Location::Register { slice },
                ..
            } => {
                let n = reg(slice).ok_or(Gap::UnknownEffect)?;
                if n == 13 {
                    return Err(Gap::StackWrite);
                }
                clobber |= 1 << n;
            }
            Effect::Write {
                destination: Location::Memory { address, bits },
                ..
            } => {
                if *bits == 0 || bits % 8 != 0 {
                    return Err(Gap::UnknownEffect);
                }
                let a = if address.address_bits != 32
                    || address.index.is_some()
                    || address.segment.is_some()
                    || address.linear_bits.is_some()
                {
                    Address::Unknown
                } else if let Some(value) = address.absolute {
                    if address.base.is_some() {
                        Address::Unknown
                    } else {
                        Address::Fixed(value as u32)
                    }
                } else {
                    let disp = address.displacement as u32;
                    match address.base.as_ref().and_then(reg) {
                        Some(13) => Address::Stack(disp),
                        Some(n) => Address::Base(n, disp),
                        None => Address::Unknown,
                    }
                };
                stores.push((a, u32::from(*bits) / 8));
            }
            Effect::Branch {
                target: ControlTarget::Direct { address },
                condition: None,
            } if branch.is_none() => {
                branch = Some((*address, false));
            }
            Effect::Arm32Branch { target, .. } if branch.is_none() => {
                branch = Some((*target, true));
            }
            Effect::Flags { .. }
            | Effect::Nop
            | Effect::Arm32System {
                op: Arm32SystemOp::Barrier | Arm32SystemOp::InterruptMask,
                ..
            } => {}
            _ => return Err(Gap::UnknownEffect),
        }
    }
    match (r.flow.as_str(), branch) {
        ("next", None) if r.successors[..] == [after] => {}
        ("call", None) if r.successors[..] == [after] && clobber & LR != 0 => {}
        ("branch", Some((to, false))) if r.successors[..] == [to] => {}
        ("conditional_branch", Some((to, true)))
            if r.successors[..] == [to, after] || r.successors[..] == [after, to] => {}
        _ => return Err(Gap::UnknownControl),
    }
    Ok(Op::Other {
        clobber,
        stores,
        mov: mov(bytes).filter(|(n, _, _)| clobber == 1 << *n),
    })
}

// Whether the write to [offset, offset+bytes) can touch a 4-byte word.
// Differences are taken modulo 2^32, including across address wrap.
fn overlaps(offset: u32, bytes: u32, slot: i32) -> bool {
    let start = slot as u32;
    start.wrapping_sub(offset) < bytes || offset.wrapping_sub(start) < 4
}

fn transfer(pc: u64, s: &mut State, op: &Op, report: &mut Report) -> Result<(), Gap> {
    match op {
        Op::Return => {
            if !s.lr {
                return Err(Gap::LinkLost);
            }
        }
        Op::Stack(Stack::Push(mask)) => {
            // LR, if present, is always the last (highest) word.
            let slot = s.sp - 4;
            s.adjust(-4 * mask.count_ones() as i32)?;
            if mask & LR != 0 && s.lr {
                s.saved.insert(slot);
                if s.saved.len() > MAX_SLOTS {
                    return Err(Gap::Limit);
                }
            }
        }
        Op::Stack(Stack::Pop(mask)) => {
            let amount = 4 * mask.count_ones() as i32;
            let restored = s.saved.contains(&(s.sp + amount - 4));
            s.adjust(amount)?;
            if mask & PC != 0 && !restored {
                return Err(Gap::LinkLost);
            }
            if mask & LR != 0 {
                s.lr = restored;
            }
            for (n, v) in s.constants.iter_mut().enumerate() {
                if mask & (1 << n) != 0 {
                    *v = None;
                }
            }
        }
        Op::Stack(Stack::Adjust(n)) => s.adjust(*n)?,
        Op::Child(target) => {
            report
                .premises
                .insert(Premise::ChildReturnsToLinkWithSameSpAndPreservesSlots {
                    pc,
                    target: *target,
                    link: (pc + 4) | 1,
                    child_sp_from_entry: s.sp,
                    link_slots_from_entry_sp: s.saved.iter().copied().collect(),
                });
            s.lr = false;
            s.constants.fill(None);
        }
        Op::Other {
            clobber,
            stores,
            mov,
        } => {
            for &(addr, bytes) in stores {
                if let Address::Stack(d) = addr {
                    let at = (s.sp as u32).wrapping_add(d);
                    s.saved.retain(|&slot| {
                        if overlaps(at, bytes, slot) {
                            report.invalidated.insert((pc, slot));
                            false
                        } else {
                            true
                        }
                    });
                    continue;
                }
                let address = match addr {
                    Address::Fixed(f) => Some(f),
                    Address::Base(n, d) => s.constants[n].map(|x| x.wrapping_add(d)),
                    _ => None,
                };
                for &slot in &s.saved {
                    report.premises.insert(Premise::StoreDisjoint {
                        pc,
                        link_slot_from_entry_sp: slot,
                        address,
                        bytes,
                    });
                }
            }
            if clobber & LR != 0 {
                s.lr = false;
            }
            let value = mov.and_then(|(rd, high, imm)| {
                let v = if high {
                    (s.constants[rd]? & 65535) | (imm << 16)
                } else {
                    imm
                };
                Some((rd, v))
            });
            for (n, v) in s.constants.iter_mut().enumerate() {
                if clobber & (1 << n) != 0 {
                    *v = None;
                }
            }
            if let Some((rd, v)) = value {
                s.constants[rd] = Some(v);
            }
        }
    }
    report.max_local_frame = report.max_local_frame.max(s.sp.unsigned_abs());
    if report.premises.len() + report.invalidated.len() > MAX_FACTS {
        return Err(Gap::Limit);
    }
    Ok(())
}

fn check(entry: u64, steps: &BTreeMap<u64, Step>) -> Report {
    let mut out = Report {
        scope: "Normal successful Thumb steps on fixed code and flat memory without outside interference. Checks the incoming link and entry SP only. Premises are unproved. Does not imply termination, exception unstacking, an ABI, or hardware behavior.",
        ..Report::default()
    };
    let mut at = BTreeMap::from([(entry, State::entry())]);
    let mut pending = VecDeque::from([entry]);
    let mut fuel = MAX_STEPS;
    while let Some(pc) = pending.pop_front() {
        if fuel == 0 || out.gaps.len() >= MAX_FACTS {
            out.gaps.insert((pc, Gap::Limit));
            break;
        }
        fuel -= 1;
        let Some(step) = steps.get(&pc) else {
            out.gaps.insert((pc, Gap::UnknownControl));
            continue;
        };
        let mut s = at[&pc].clone();
        let op = match &step.op {
            Ok(op) => op,
            Err(gap) => {
                out.gaps.insert((pc, *gap));
                continue;
            }
        };
        if let Err(gap) = transfer(pc, &mut s, op, &mut out) {
            out.gaps.insert((pc, gap));
            continue;
        }
        let returns =
            matches!(op, Op::Return) || matches!(op,Op::Stack(Stack::Pop(mask)) if mask & PC != 0);
        if returns != step.next.is_empty() {
            out.gaps.insert((pc, Gap::UnknownControl));
            continue;
        }
        if returns {
            if s.sp == 0 {
                out.exits.insert(pc);
            } else {
                out.gaps.insert((pc, Gap::Unbalanced));
            }
        }
        for dst in &step.next {
            if let Some(old) = at.get_mut(dst) {
                match old.meet(&s) {
                    Ok(true) => pending.push_back(*dst),
                    Ok(false) => {}
                    Err(gap) => {
                        out.gaps.insert((*dst, gap));
                    }
                }
            } else {
                at.insert(*dst, s.clone());
                pending.push_back(*dst);
            }
        }
    }
    if out.exits.is_empty() {
        out.gaps.insert((entry, Gap::MissingExit));
    }
    out.preserves_link_if_premises_hold = out.gaps.is_empty();
    out.unconditionally_preserves_link =
        out.preserves_link_if_premises_hold && out.premises.is_empty();
    out
}

/// Called from thumb_effects after immutable-image and mode validation.
/// Do not consume a report from a different graph or from trimmed IR.
pub(super) fn verify(g: &FunctionGraph, ir: &FunctionIr) -> Option<Report> {
    if g.status != AnalysisStatus::Complete
        || g.architecture != "arm"
        || g.arm_mode != Some(ArmMode::Thumb)
        || g.format != "elf"
        || g.exception_cleanup.is_some()
        || g.entry != ir.entry
        || g.instruction_count == 0
        || g.instruction_count > MAX_OPS
    {
        return None;
    }
    let mut ops = BTreeMap::new();
    for i in ir.blocks.iter().flat_map(|b| &b.instructions) {
        if ops.insert(i.address, i).is_some() || ops.len() > MAX_OPS {
            return None;
        }
    }
    if ops.len() != g.instruction_count || !ops.contains_key(&g.entry) {
        return None;
    }
    let mut steps = BTreeMap::new();
    for r in g.blocks.iter().flat_map(|b| &b.instructions) {
        let i = ops.remove(&r.address)?;
        if r.address & 1 != 0
            || r.address > u64::from(u32::MAX) - 4
            || !matches!(r.size, 2 | 4)
            || r.size != i.size
            || r.bytes.as_slice().len() != r.size as usize
            || i.bytes.as_str() != &*r.bytes.as_str()
            || r.successors.len() > 2
        {
            return None;
        }
        steps.insert(
            r.address,
            Step {
                op: decode(r, i),
                next: r.successors.iter().copied().collect(),
            },
        );
    }
    if !ops.is_empty() {
        return None;
    }
    Some(check(g.entry, &steps))
}

#[cfg(test)]
mod tests {
    use super::super::{Image, NORETURN_PROOF_LIMITS, analyze_function};
    use super::*;

    fn body(words: &[u16]) -> (FunctionGraph, FunctionIr) {
        let mut data = crate::discovery::thumb_call_fixture();
        let code: Vec<_> = words.iter().copied().flat_map(u16::to_le_bytes).collect();
        data[0x110..0x110 + code.len()].copy_from_slice(&code);
        let img = Image::open_snapshot_bytes("link.elf".as_ref(), data.into()).unwrap();
        let g = analyze_function(&img, 0x08000010, NORETURN_PROOF_LIMITS).unwrap();
        let ir = crate::ir::lift_function(&g);
        (g, ir)
    }

    fn evidence(words: &[u16]) -> Report {
        let (g, ir) = body(words);
        verify(&g, &ir).unwrap()
    }

    #[test]
    fn thumb_link_stack_slot_vs_neighbor_and_unknown_store() {
        // PUSH {r4,lr}, STR r0,[sp,#0 or #4], POP {r4,pc}.
        let good = evidence(&[0xb510, 0x9000, 0xbd10]);
        assert!(good.unconditionally_preserves_link, "{good:?}");
        assert_eq!(good.max_local_frame, 8);
        let lost = evidence(&[0xb510, 0x9001, 0xbd10]);
        assert!(!lost.preserves_link_if_premises_hold, "{lost:?}");
        assert!(lost.invalidated.contains(&(0x08000012, -4)));
        // STRB r0,[r1] needs a premise. A byte is enough to break a word.
        let open = evidence(&[0xb510, 0x7008, 0xbd10]);
        assert!(!open.unconditionally_preserves_link);
        assert!(open.preserves_link_if_premises_hold, "{open:?}");
        assert!(open.premises.contains(&Premise::StoreDisjoint {
            pc: 0x08000012,
            link_slot_from_entry_sp: -4,
            address: None,
            bytes: 1
        }));
    }

    #[test]
    fn thumb_link_register_return_does_not_rely_on_saved_r4() {
        // PUSH {r4}, STRB r0,[r1], LDR.W r4,[sp],#4, BX lr.
        let e = evidence(&[0xb410, 0x7008, 0xf85d, 0x4b04, 0x4770]);
        assert!(e.unconditionally_preserves_link, "{e:?}");
        assert_eq!(e.max_local_frame, 4);
        let (g, mut ir) = body(&[0x4770]);
        ir.blocks[0].instructions[0].address += 2;
        assert!(verify(&g, &ir).is_none());
    }

    fn step(op: Op, next: &[u64]) -> Step {
        Step {
            op: Ok(op),
            next: next.to_vec(),
        }
    }
    fn other(clobber: u16, stores: Vec<(Address, u32)>) -> Op {
        Op::Other {
            clobber,
            stores,
            mov: None,
        }
    }

    #[test]
    fn thumb_link_join_and_backedge_lose_unstable_facts() {
        // A return initially reached before the second pass is insufficient.
        let mut steps = BTreeMap::from([
            (0, step(other(0, vec![]), &[2, 4])),
            (2, step(Op::Return, &[])),
            (4, step(other(LR, vec![]), &[0])),
        ]);
        let err = check(0, &steps);
        assert!(err.gaps.contains(&(2, Gap::LinkLost)));
        assert!(!err.unconditionally_preserves_link);
        steps.insert(4, step(Op::Stack(Stack::Adjust(-8)), &[0]));
        assert!(check(0, &steps).gaps.contains(&(0, Gap::StackConflict)));
        steps.insert(4, step(other(0, vec![]), &[0]));
        assert!(check(0, &steps).unconditionally_preserves_link);
        steps.insert(0, step(other(0, vec![]), &[0]));
        assert!(!check(0, &steps).unconditionally_preserves_link);
    }

    #[test]
    fn thumb_link_child_call_is_only_a_conditional_proof() {
        let mut steps = BTreeMap::from([
            (0, step(Op::Stack(Stack::Push(LR | 0x10)), &[2])),
            (2, step(Op::Child(32), &[6])),
            (6, step(Op::Stack(Stack::Pop(PC | 0x10)), &[])),
        ]);
        let result = check(0, &steps);
        assert!(result.preserves_link_if_premises_hold);
        assert!(!result.unconditionally_preserves_link);
        assert!(result.premises.contains(
            &Premise::ChildReturnsToLinkWithSameSpAndPreservesSlots {
                pc: 2,
                target: 32,
                link: 7,
                child_sp_from_entry: -8,
                link_slots_from_entry_sp: vec![-4],
            }
        ));
        // Deallocating the frame instead does not restore LR.
        steps.insert(6, step(Op::Stack(Stack::Adjust(8)), &[8]));
        steps.insert(8, step(Op::Return, &[]));
        assert!(!check(0, &steps).preserves_link_if_premises_hold);
    }

    #[test]
    fn thumb_link_wide_restoration_and_static_store_address() {
        let mut steps = BTreeMap::from([
            (0, step(Op::Stack(stack(&[0x80, 0xb5]).unwrap()), &[2])),
            (
                2,
                step(
                    Op::Other {
                        clobber: 1,
                        stores: vec![],
                        mov: mov(&[0x44, 0xf2, 0x08, 0x40]),
                    },
                    &[6],
                ),
            ),
            (
                6,
                step(
                    Op::Other {
                        clobber: 1,
                        stores: vec![],
                        mov: mov(&[0xc5, 0xf6, 0x02, 0x00]),
                    },
                    &[10],
                ),
            ),
            (
                10,
                step(other(0, vec![(Address::Base(0, (-8i32) as u32), 4)]), &[14]),
            ),
            (14, step(other(LR, vec![]), &[18])),
            (
                18,
                step(Op::Stack(stack(&[0xbd, 0xe8, 0x80, 0x40]).unwrap()), &[22]),
            ),
            (22, step(Op::Return, &[])),
        ]);
        let result = check(0, &steps);
        assert!(result.preserves_link_if_premises_hold);
        assert!(!result.unconditionally_preserves_link);
        assert!(
            result.premises.contains(&Premise::StoreDisjoint {
                pc: 10,
                link_slot_from_entry_sp: -4,
                address: Some(0x58024400),
                bytes: 4,
            }),
            "{result:?}"
        );
        steps.insert(10, step(other(0, vec![]), &[14]));
        assert!(check(0, &steps).unconditionally_preserves_link);
        steps.insert(10, step(other(0, vec![(Address::Stack(3), 2)]), &[14]));
        assert!(!check(0, &steps).preserves_link_if_premises_hold);
        assert!(stack(&[0xbd, 0xe8, 0, 0xc0]).is_none());
        assert!(stack(&[0x2d, 0xe9, 1, 0x20]).is_none());
        assert!(overlaps(u32::MAX, 2, -4));
        assert!(!overlaps(0, 4, -4));
    }
}
