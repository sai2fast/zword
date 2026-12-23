//! Windows CE O32 facts derived from the instruction graph, before lifting.
//! A packed block boundary on its own says nothing about execution order.
use super::{
    BinaryOp, Effect, Flow, InstructionRecord, Lifter, MIPS_BEFORE_SLOT, MIPS_SLOT_END,
    MipsPredicate, Value, binary, constant, select,
};
use crate::{
    analysis::FunctionGraph,
    mips64::{Abi, Variant},
};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

type Records<'a> = BTreeMap<u64, &'a InstructionRecord>;

#[derive(Default)]
pub(crate) struct Plan {
    pub(super) words: BTreeMap<u64, Effect>,
    pub(super) divisions: BTreeSet<u64>,
    pub(super) checked: BTreeSet<u64>,
}

fn word(r: &InstructionRecord) -> Option<u32> {
    Some(u32::from_le_bytes(r.bytes.as_slice().try_into().ok()?))
}

impl Plan {
    pub(crate) fn new(graph: &FunctionGraph) -> Self {
        let mut plan = Self::default();
        let mut has_div = false;
        let mut has_pair = false;
        for r in graph.blocks.iter().flat_map(|b| &b.instructions) {
            let Some(w) = word(r) else { continue };
            has_div |= matches!(w & 0xfc00ffff, 26 | 27);
            has_pair |= matches!(w >> 26, 34 | 38 | 42 | 46);
        }
        if !(has_div || has_pair) || graph.instruction_count > 65536 {
            return plan;
        }
        let lifter = Lifter::new(Variant::new(Abi::O32, false));
        let records: Records = graph
            .blocks
            .iter()
            .flat_map(|b| &b.instructions)
            .map(|r| (r.address, r))
            .collect();
        if has_pair {
            // No other entry may jump into a pair, including its second half.
            let mut barriers = BTreeSet::from([graph.entry]);
            for (&pc, r) in &records {
                for &dst in &r.successors {
                    if pc.checked_add(4) != Some(dst) {
                        barriers.insert(dst);
                    }
                }
            }
            for (&pc, first) in &records {
                if first.flow != "next" || plan.words.contains_key(&pc) {
                    continue;
                }
                if let Some((end, initial, effect)) =
                    paired_word(&lifter, &records, &barriers, first)
                    && !plan.words.contains_key(&end)
                {
                    plan.words.insert(pc, initial);
                    plan.words.insert(end, effect);
                }
            }
        }
        if has_div {
            plan.divisions = defined_divisions(&lifter, &records, graph.entry);
            plan.checked = records
                .iter()
                .filter_map(|(&pc, r)| {
                    (r.flow == MIPS_SLOT_END && checked_division(&records, pc) == Some(true))
                        .then_some(pc)
                })
                .collect();
        }
        plan
    }
}

// The first half is deferred until the second. Across the intervening
// instructions the base and operand must be stable, and neither a partial
// register nor a partially updated word may be observed. Ordinary nonvolatile
// memory only, under the same fault assumptions as adjacent pairs.
fn paired_word(
    lifter: &Lifter,
    records: &Records<'_>,
    barriers: &BTreeSet<u64>,
    first: &InstructionRecord,
) -> Option<(u64, Effect, Effect)> {
    let a = word(first)?;
    let op = a >> 26;
    if !matches!(op, 34 | 38 | 42 | 46) {
        return None;
    }
    let load = op < 40;
    let reg = (a >> 16 & 31) as u8;
    let base = (a >> 21 & 31) as u8;
    if load && (reg == 0 || reg == base) {
        return None;
    }
    let offset = if op & 4 == 0 {
        (a as i16).checked_sub(3)?
    } else {
        a as i16
    };
    let other = if op & 4 == 0 {
        offset
    } else {
        offset.checked_add(3)?
    };
    let mut preserve_stores = false;
    let mut prev = first;
    for _ in 0..16 {
        let pc = prev.address.checked_add(4)?;
        if prev.successors.as_slice() != [pc] || barriers.contains(&pc) {
            break;
        }
        let r = *records.get(&pc)?;
        let w = word(r)?;
        let slot = prev.flow == MIPS_BEFORE_SLOT;
        if w >> 26 == (op ^ 4) && (w ^ a) & 0x03ff0000 == 0 && w as i16 == other {
            if !(r.flow == "next" && !slot || r.flow == MIPS_SLOT_END && slot) {
                break;
            }
            let effect = if load {
                lifter.load(reg, base, offset, 32, true)
            } else {
                lifter.store(reg, base, offset, 32)
            };
            if preserve_stores {
                let half = |left| partial_store(lifter, reg, base, offset, left);
                return Some((pc, half(op == 42), half(op == 46)));
            }
            return Some((pc, Effect::Nop, effect));
        }
        if slot {
            break;
        }
        let insn = lifter.decode(r)?;
        if insn.writes & ((1 << reg) | (1 << base)) != 0 || load && insn.reads & (1 << reg) != 0 {
            break;
        }
        if r.flow == MIPS_BEFORE_SLOT {
            // A normal transfer always executes the adjacent slot. No call
            // effects have occurred yet, but the link register is already set.
            if insn.likely
                || !insn.delay
                || insn.link.is_some_and(|link| link == reg || link == base)
            {
                break;
            }
        } else if r.flow != "next" || insn.flow != Flow::Next {
            break;
        } else {
            match w >> 26 {
                // A second load cannot observe a partial memory write if
                // the operation being deferred is also a load.
                32..=38 if load => {}
                32..=38 | 40..=43 | 46 => {
                    let other_base = (w >> 21 & 31) as u8;
                    let mut lo = i32::from(w as i16);
                    let size = match w >> 26 {
                        32 | 36 | 40 => 1,
                        33 | 37 | 41 => 2,
                        34 | 42 => {
                            lo -= 3;
                            4
                        }
                        _ => 4,
                    };
                    let start = i32::from(offset);
                    if base != other_base || (lo < start + 4 && start < lo + size) {
                        if load {
                            break;
                        }
                        // A possible alias prevents deferral. Keep both writes.
                        preserve_stores = true;
                    }
                }
                // Integer ALU instructions only. Exclude traps, barriers
                // and all other forms of memory access.
                0 if matches!(w & 63, 0 | 2..=4 | 6 | 7 | 0x21 | 0x23..=0x27 | 0x2a | 0x2b) => {}
                9..=15 => {}
                _ => break,
            }
        }
        prev = r;
    }
    None
}

type Constants = [Option<u32>; 32];

// A constant is usable only if every reachable incoming path agrees. Iterate
// to convergence before using any result (a loop may invalidate an early fact).
fn defined_divisions(lifter: &Lifter, records: &Records<'_>, entry: u64) -> BTreeSet<u64> {
    let mut initial: Constants = [None; 32];
    initial[0] = Some(0);
    let mut inputs = BTreeMap::from([(entry, initial)]);
    let mut queue = VecDeque::from([entry]);
    let mut budget = records.len() * 16;
    while let Some(pc) = queue.pop_front() {
        let Some(&r) = records.get(&pc) else { continue };
        if budget == 0 {
            return BTreeSet::new();
        }
        budget -= 1;
        let mut next = inputs[&pc];
        let (Some(insn), Some(w)) = (lifter.decode(r), word(r)) else {
            return BTreeSet::new();
        };
        let rs = (w >> 21 & 31) as usize;
        let rt = (w >> 16 & 31) as usize;
        let rd = (w >> 11 & 31) as usize;
        let lhs = next[rs];
        let mut writes = insn.writes;
        while writes != 0 {
            next[writes.trailing_zeros() as usize] = None;
            writes &= writes - 1;
        }
        match w >> 26 {
            9 if rt != 0 => next[rt] = lhs.map(|v| v.wrapping_add_signed(i32::from(w as i16))),
            13 if rt != 0 => next[rt] = lhs.map(|v| v | (w & 65535)),
            15 if rs == 0 && rt != 0 => next[rt] = Some(w << 16),
            0 if rd != 0 && rt == 0 && matches!(w & 0x7ff, 0x21 | 0x25) => next[rd] = lhs,
            _ => {}
        }
        if matches!(insn.flow, Flow::Syscall | Flow::CallBranch) {
            next = initial;
        }
        if r.flow == MIPS_SLOT_END
            && let Some(prev) = pc.checked_sub(4).and_then(|a| records.get(&a))
            && lifter.decode(prev).is_some_and(|i| {
                matches!(i.flow, Flow::Call | Flow::CallRegister | Flow::CallBranch)
            })
        {
            next[1..16].fill(None);
            next[24..30].fill(None);
            next[31] = None;
        }
        for &dst in &r.successors {
            if let Some(prior) = inputs.get_mut(&dst) {
                let mut changed = false;
                for (old, incoming) in prior.iter_mut().zip(next) {
                    if old.is_some() && *old != incoming {
                        *old = None;
                        changed = true;
                    }
                }
                if !changed {
                    continue;
                }
            } else {
                inputs.insert(dst, next);
            }
            queue.push_back(dst);
        }
    }
    inputs
        .into_iter()
        .filter_map(|(pc, regs)| {
            let r = records.get(&pc)?;
            let w = word(r)?;
            let op = w & 0xfc00ffff;
            if r.flow != "next" || !matches!(op, 26 | 27) {
                return None;
            }
            let divisor = regs[(w >> 16 & 31) as usize]?;
            (divisor != 0 && (op == 27 || divisor != u32::MAX)).then_some(pc)
        })
        .collect()
}

// Under the ordinary-memory model a proved SWL/SWR pair covers exactly
// four bytes. Express each partial write over those same bytes, preserving
// the other bytes as of that instruction (including any intervening store).
fn partial_store(lifter: &Lifter, reg: u8, base: u8, offset: i16, left: bool) -> Effect {
    use BinaryOp::*;
    let op = |kind, a, b| binary(kind, a, b, 32);
    let c = |n| constant(n, 32);
    let start = op(Add, lifter.gpr(base, 32), c(offset as u64));
    let distance = if left {
        op(Subtract, c(0), start)
    } else {
        start
    };
    let shift = op(ShiftLeft, op(And, distance, c(3)), c(3));
    let mask = op(
        if left { ShiftLeft } else { ShiftRight },
        c(0xffffffff),
        shift,
    );
    let address = lifter.address(base, i64::from(offset));
    let old = lifter.load_value(address.clone(), 32);
    let value = op(
        Or,
        op(And, lifter.gpr(reg, 32), mask.clone()),
        op(And, old, op(Xor, mask, c(0xffffffff))),
    );
    lifter.store_value(address, 32, value)
}

// The compiler schedules DIV in the slot of BNE divisor,zero,+2.
// On exceptional inputs a BREAK is mandatory before any HI/LO use.
// Signed DIV needs the full overflow guard as well. Check the original
// words, including both slots, and reject clobbered operands.
fn checked_division(records: &Records<'_>, pc: u64) -> Option<bool> {
    let get = |off: i64| word(records.get(&pc.checked_add_signed(off)?)?);
    let w = get(0)?;
    let op = w & 0xfc00ffff;
    let a = w >> 21 & 31;
    let b = w >> 16 & 31;
    if !matches!(op, 26 | 27)
        || b == 0
        || get(-4)? != (0x14000002 | b << 21)
        || get(4)? != 0x0007000d
        || records.get(&(pc - 4))?.flow != MIPS_BEFORE_SLOT
    {
        return None;
    }
    if op == 27 {
        return Some(true);
    }
    let tmp = get(8)? >> 16 & 31;
    Some(
        tmp != 0
            && tmp != a
            && tmp != b
            && get(8)? == (0x2400ffff | tmp << 16)
            && get(12)? == (0x14000005 | b << 21 | tmp << 16)
            && get(16)? == 0
            && get(20)? == (0x3c008000 | tmp << 16)
            && get(24)? == (0x14000002 | a << 21 | tmp << 16)
            && get(28)? == 0
            && get(32)? == 0x0006000d,
    )
}

// Keep the real branches and traps. Evaluate a total expression in the
// delay slot so that neither C nor the IR executes an undefined operation
// on a path that traps. For d == -1, (-n)/1 and (-n)%1 have the same
// observable results, using 32-bit wrapping negation.
pub(super) fn guard_operands(effects: &mut [Effect]) {
    let c = |x| constant(x, 32);
    for effect in effects {
        if let Effect::Write {
            value:
                Value::MipsDivide {
                    left,
                    right,
                    signed,
                    ..
                },
            ..
        } = effect
        {
            let d = right.as_ref().clone();
            let nonzero = select(MipsPredicate::Eq, d.clone(), c(0), c(1), d.clone(), 32);
            **right = if *signed {
                let n = left.as_ref().clone();
                **left = select(
                    MipsPredicate::Eq,
                    d,
                    c(0xffffffff),
                    binary(BinaryOp::Subtract, c(0), n.clone(), 32),
                    n,
                    32,
                );
                select(
                    MipsPredicate::Eq,
                    nonzero.clone(),
                    c(0xffffffff),
                    c(1),
                    nonzero,
                    32,
                )
            } else {
                nonzero
            };
        }
    }
}
