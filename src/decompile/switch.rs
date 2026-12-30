//! Switch statements from recovered jump tables.
//!
//! The graph records a jump table as evidence: the table's address, the
//! bytes of every entry and the destination each entry decodes to. The
//! HIR keeps the dispatch as an indirect jump through a computed address
//! with the destinations as its inferred successors. A dispatch becomes a
//! `switch` on a selector value when two things are shown:
//!
//! * The only way into the dispatch block is the in-range arm of a guard
//!   that compares the selector with a constant, so that on entry the
//!   selector is one of `0 ..= high` (unsigned).
//! * For each of those selector values, the dispatch's target expression,
//!   evaluated with the selector set to that value and every load served
//!   from the table's recorded bytes, is the destination the evidence
//!   records for that entry, and that destination starts one of the
//!   jump's inferred successors.
//!
//! Unoptimized code keeps the selector in memory: the guard compares the
//! variable there and the dispatch reads it again. Under the
//! unoptimized-switches layer (`PassSet::UNOPTIMIZED_SWITCHES`) a load of
//! the guard's selector, at the same width, from an address computed the
//! same way and in the same memory state (no store or call in between), is
//! the selector too: both loads read the same bytes. A fence between the two
//! (`memory_order`) says that another thread may have written them: the
//! loads are then two values, as behind a store. A load whose memory
//! state is a store of its width to an address computed the same way reads
//! the stored value (Clang keeps the selector in a frame slot it stores in
//! the guard's block). The dispatch's own read of the selector is then the
//! one the switch shows.
//!
//! Clang's hardened arm64e dispatch also clamps the row after the guard
//! (`cmp x16, #N; csel x16, x16, xzr, ls`). The guarded readers record
//! such a table with the guard's default; under the guarded clamp layer
//! (`PassSet::GUARDED_CLAMPS`, semantic profile bit 73) the comparison and
//! selection of the clamp are evaluated too, for each value the guard
//! admits, as they are for a table the clamped reader records. Without the
//! layer the dispatch stays an indirect jump, as every earlier profile
//! shows it.
//!
//! Optimized x86-64 code compares the low half of a register and indexes
//! the table with the whole of it. The compared value then does not name
//! the row, so the first of the two is not shown. In ELF code
//! (`SemanticProfile::has_unguarded_tables`) the row number the dispatch
//! loads is the selector, where the guard admits exactly the rows
//! of the table and compares the low half of that number, or its low 8 or
//! 16 bits where the function shows the others to be zero. The guard stays
//! in front of the switch as its own condition.
//!
//! The case labels are then exactly the values the guard admits, so the
//! switch needs no default: no other value reaches it. What the switch
//! takes for granted is what the jump table evidence does: memory at the
//! table holds the file's bytes when the jump runs. The bytes it read are
//! kept with the switch, so that evaluators can serve them as read-only
//! image memory.

use std::collections::{BTreeMap, HashMap};

use crate::ir::BinaryOp;
use crate::jump_table::{JumpTableEvidence, SAVED_DESTINATION, SelectorProof};

use super::hir::{BlockId, Function, IntrinsicDef, Op, Pred, Terminator, Value, ValueId};
use super::id_hash::IdMap;
use super::memory_order::Fence;
use super::origin::InsnIx;

/// Most selector values one recovered switch covers when each is tried, or
/// lies in a range a guard shows. A table whose rows the analysis proved
/// (`recover_indexed`) may have `jump_table::MAX_GUARDED_ROWS`: each row is
/// one case.
pub const MAX_CASES: u64 = 1024;
/// Most operations of a target expression evaluated per selector value.
const MAX_EXPRESSION_NODES: usize = 64;
/// Most bytes one load of a table entry reads.
const MAX_LOAD_BYTES: u64 = 16;

/// A dispatch recovered as a switch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Switch {
    /// The value compared at the guard, which the switch tests.
    pub sel: ValueId,
    /// The guard block whose in-range arm is the dispatch.
    pub guard: BlockId,
    /// Each selector value with the block it continues in, by value.
    pub cases: Vec<(u64, BlockId)>,
    /// Table bytes the target expression read, by address.
    pub image: Vec<(u64, u8)>,
    /// The evidence takes something beyond its bytes for granted.
    pub assumed: bool,
    /// The selector is read at the jump, so nothing defined in front of it
    /// may take over its variable (`emit::coalesce`, semantic profile bits 89
    /// and 88). The jump itself reads only the address or the row, which are
    /// often computed in the selector's register.
    pub read_at_jump: bool,
    /// A table entry that goes to the guard's other destination is printed as
    /// a `case` of its own when the jump and the guard hand different values
    /// to the join there (`emit::Builder::folded_guard`). Without it such an
    /// entry is always left to `default`, which prints the guard's values.
    pub keeps_default_rows: bool,
}

/// The switches of a function, by dispatch block.
pub type Switches = IdMap<BlockId, Switch>;

fn mask(bits: u16) -> u128 {
    if bits >= 128 {
        u128::MAX
    } else {
        (1u128 << bits) - 1
    }
}

/// The values of the selector's width for which the guard sends control to
/// the dispatch, as `0 ..= high`, when they are such an interval.
fn admitted(function: &Function, guard: BlockId, dispatch: BlockId) -> Option<(ValueId, u64)> {
    let Terminator::Branch { cond, then_, else_ } = &function.blocks.get(guard as usize)?.term
    else {
        return None;
    };
    if then_ == else_ {
        return None;
    }
    // Whether the dispatch is reached when the condition holds.
    let when = if *then_ == dispatch {
        true
    } else if *else_ == dispatch {
        false
    } else {
        return None;
    };
    let Op::Cmp { pred, a, b } = function.values.get(*cond as usize)?.op else {
        return None;
    };
    let constant = |id: ValueId| match function.values.get(id as usize)?.op {
        Op::Const(constant) => Some(constant),
        _ => None,
    };
    // `x pred c`, with the constant on the right.
    let (x, c, pred) = match (constant(a), constant(b)) {
        (None, Some(c)) => (a, c, pred),
        (Some(c), None) => (
            b,
            c,
            match pred {
                Pred::Ult => Pred::Ugt,
                Pred::Ule => Pred::Uge,
                Pred::Ugt => Pred::Ult,
                Pred::Uge => Pred::Ule,
                _ => return None,
            },
        ),
        _ => return None,
    };
    let bits = function.value(x).bits;
    if bits == 0 || bits > 64 {
        return None;
    }
    let c = c & mask(bits);
    // The predicate that holds exactly where the dispatch is reached.
    let pred = if when {
        pred
    } else {
        match pred {
            Pred::Ult => Pred::Uge,
            Pred::Ule => Pred::Ugt,
            Pred::Ugt => Pred::Ule,
            Pred::Uge => Pred::Ult,
            _ => return None,
        }
    };
    let high = match pred {
        // x < c: 0 ..= c - 1, empty for c = 0.
        Pred::Ult => c.checked_sub(1)?,
        // x <= c: 0 ..= c.
        Pred::Ule => c,
        _ => return None,
    };
    Some((x, u64::try_from(high).ok()?))
}

/// The one of `targets` that starts at `start`.
fn block_at(function: &Function, targets: &[BlockId], start: u64) -> Option<BlockId> {
    targets
        .iter()
        .copied()
        .find(|&next| function.blocks[next as usize].start == start)
}

/// The table bytes, by address, from the evidence.
fn table_bytes(evidence: &JumpTableEvidence) -> Option<HashMap<u64, u8>> {
    let mut bytes = HashMap::new();
    if let Some(remap) = &evidence.index_remap {
        if remap.bytes.len() != evidence.entries.len().checked_mul(2)?
            || evidence.entries.len() > MAX_CASES as usize
        {
            return None;
        }
        insert_bytes(&mut bytes, remap.address, &remap.bytes, true)?;
    }
    for entry in &evidence.entries {
        if entry.bytes.len() > 32 {
            return None;
        }
        insert_bytes(
            &mut bytes,
            entry.entry_address,
            &entry.bytes,
            evidence.index_remap.is_some(),
        )?;
    }
    Some(bytes)
}

fn insert_bytes(
    image: &mut HashMap<u64, u8>,
    address: u64,
    text: &str,
    reject_conflicts: bool,
) -> Option<()> {
    if !text.len().is_multiple_of(2) {
        return None;
    }
    for (index, pair) in text.as_bytes().chunks_exact(2).enumerate() {
        let byte = u8::from_str_radix(std::str::from_utf8(pair).ok()?, 16).ok()?;
        let address = address.checked_add(index as u64)?;
        if image.insert(address, byte).is_some_and(|old| old != byte) && reject_conflicts {
            return None;
        }
    }
    Some(())
}

/// Evaluates a target expression with the selector fixed and loads served
/// from the table.
struct Evaluate<'a> {
    function: &'a Function,
    /// The selector, unless the expression has none left.
    sel: Option<ValueId>,
    /// A value that is no constant and holds the table's address, as the
    /// evidence says of the base of the row load.
    base: Option<(ValueId, u64)>,
    /// With the unoptimized-switches layer, the memory state and address of
    /// the selector when it is a load: another load of the same address in
    /// the same memory state reads the selector again.
    reload: Option<(ValueId, ValueId)>,
    /// The first load that read the selector again.
    reloaded: Option<ValueId>,
    /// With the layer, a load from the store that made its memory state
    /// reads the stored value.
    forward: bool,
    value: u128,
    table: &'a HashMap<u64, u8>,
    /// The table bytes read so far, by address.
    read: BTreeMap<u64, u8>,
    nodes: usize,
    memo: IdMap<ValueId, u128>,
    /// For a clamped table ([`crate::aarch64_jump_table::CLAMPED_ENCODING`])
    /// only: comparisons and selections are evaluated too, so that the
    /// clamp `sel <= N ? sel : 0` reads the row it picks.
    selects: bool,
    /// The table is addressed from the value the selector was made from
    /// (`x`, where the selector is `x - 97`), as a byte table right after
    /// its jump is: that value and the constant added to it.
    unbiased: Option<(ValueId, u128)>,
}

/// The value and constant whose sum `sel` is.
fn unbiased(function: &Function, sel: ValueId) -> Option<(ValueId, u128)> {
    let constant = |id: ValueId| match function.value(id).op {
        Op::Const(constant) => Some(constant.get()),
        _ => None,
    };
    match function.value(sel).op {
        Op::Bin(BinaryOp::Add, a, b) => Some((a, constant(b)?)),
        Op::Bin(BinaryOp::Subtract, a, b) => Some((a, constant(b)?.wrapping_neg())),
        _ => None,
    }
}

/// Most operations compared when two address expressions are matched.
pub(super) const MAX_SAME_NODES: usize = 16;

/// Whether `a` and `b` compute the same value: the same value, or the same
/// pure operation on operands that are the same, within `budget`
/// operations.
pub(super) fn same_value(function: &Function, a: ValueId, b: ValueId, budget: &mut usize) -> bool {
    if a == b {
        return true;
    }
    if *budget == 0 {
        return false;
    }
    *budget -= 1;
    let (Some(x), Some(y)) = (
        function.values.get(a as usize),
        function.values.get(b as usize),
    ) else {
        return false;
    };
    if x.bits != y.bits {
        return false;
    }
    match (&x.op, &y.op) {
        (Op::Const(p), Op::Const(q)) => p == q,
        (Op::Bin(p, a1, b1), Op::Bin(q, a2, b2)) => {
            p == q
                && same_value(function, *a1, *a2, budget)
                && same_value(function, *b1, *b2, budget)
        }
        (Op::Ext { signed: p, v: u }, Op::Ext { signed: q, v: w }) => {
            p == q && same_value(function, *u, *w, budget)
        }
        (Op::Extract { lo: p, v: u }, Op::Extract { lo: q, v: w }) => {
            p == q && same_value(function, *u, *w, budget)
        }
        (Op::SlotAddr(p), Op::SlotAddr(q)) => p == q,
        // The same bytes: one memory state, one address.
        (Op::Load { mem: p, addr: u }, Op::Load { mem: q, addr: w }) => {
            p == q && same_value(function, *u, *w, budget)
        }
        _ => false,
    }
}

impl<'a> Evaluate<'a> {
    /// Without any of the layers, and with the selector 0.
    fn new(function: &'a Function, sel: Option<ValueId>, table: &'a HashMap<u64, u8>) -> Self {
        Self {
            function,
            sel,
            base: None,
            reload: None,
            reloaded: None,
            forward: false,
            value: 0,
            table,
            read: Default::default(),
            nodes: 0,
            memo: Default::default(),
            selects: false,
            unbiased: None,
        }
    }

    /// Whether `id` reads the selector again: a load of the selector's
    /// width from the address the selector was loaded from, in the memory
    /// state it was loaded in, so that nothing the function does can have
    /// changed the bytes between the two.
    fn reloads(&self, id: ValueId) -> bool {
        let (Some((mem, addr)), Some(sel)) = (self.reload, self.sel) else {
            return false;
        };
        let Some(value) = self.function.values.get(id as usize) else {
            return false;
        };
        let Op::Load {
            mem: at,
            addr: from,
        } = value.op
        else {
            return false;
        };
        at == mem
            && value.bits == self.function.value(sel).bits
            && same_value(self.function, from, addr, &mut { MAX_SAME_NODES })
    }

    /// With the layer, the value a load reads straight from the store that
    /// made its memory state: a store of the load's width to an address
    /// computed the same way. Unoptimized code keeps the selector in a frame
    /// slot it stored just before the guard (Clang's `mov [rbp-0x10], rcx`).
    fn stored(&self, mem: ValueId, addr: ValueId, bits: u16) -> Option<ValueId> {
        if !self.forward {
            return None;
        }
        let Op::Store { addr: to, v, .. } = self.function.values.get(mem as usize)?.op else {
            return None;
        };
        (self.function.value(v).bits == bits
            && same_value(self.function, addr, to, &mut { MAX_SAME_NODES }))
        .then_some(v)
    }

    /// With the layer, the value of `id` when the selector fixes it: `id`
    /// computes the selector, or what the selector extends (a zero or sign
    /// extension keeps its operand in its low bits).
    fn fixed(&self, id: ValueId) -> Option<u128> {
        if !self.forward {
            return None;
        }
        let bits = self.function.values.get(id as usize)?.bits;
        let mut at = self.sel?;
        for _ in 0..4 {
            if same_value(self.function, at, id, &mut { MAX_SAME_NODES }) {
                return Some(self.value & mask(bits));
            }
            let Op::Ext { v, .. } = self.function.values.get(at as usize)?.op else {
                return None;
            };
            at = v;
        }
        None
    }

    fn eval(&mut self, id: ValueId) -> Option<u128> {
        if Some(id) == self.sel {
            return Some(self.value & mask(self.function.value(id).bits));
        }
        if let Some((base, bias)) = self.unbiased
            && id == base
        {
            return Some(self.value.wrapping_sub(bias) & mask(self.function.value(id).bits));
        }
        if let Some((base, address)) = self.base
            && base == id
        {
            return Some(u128::from(address));
        }
        if self.reloads(id) {
            self.reloaded.get_or_insert(id);
            return Some(self.value & mask(self.function.value(id).bits));
        }
        if let Some(value) = self.fixed(id) {
            return Some(value);
        }
        if let Some(&known) = self.memo.get(&id) {
            return Some(known);
        }
        self.nodes += 1;
        if self.nodes > MAX_EXPRESSION_NODES {
            return None;
        }
        let value = self.function.values.get(id as usize)?;
        let bits = value.bits;
        if bits == 0 || bits > 64 {
            return None;
        }
        let result = match &value.op {
            Op::Const(constant) => constant.get(),
            Op::Bin(op, a, b) => {
                let (a, b) = (self.eval(*a)?, self.eval(*b)?);
                match op {
                    BinaryOp::Add => a.wrapping_add(b),
                    BinaryOp::Subtract => a.wrapping_sub(b),
                    BinaryOp::Multiply => a.wrapping_mul(b),
                    BinaryOp::Xor => a ^ b,
                    BinaryOp::And => a & b,
                    BinaryOp::Or => a | b,
                    BinaryOp::ShiftLeft => {
                        if b >= u128::from(bits) {
                            0
                        } else {
                            a << b
                        }
                    }
                    BinaryOp::ShiftRight => {
                        if b >= u128::from(bits) {
                            0
                        } else {
                            a >> b
                        }
                    }
                    _ => return None,
                }
            }
            Op::Not(a) => !self.eval(*a)?,
            Op::Neg(a) => self.eval(*a)?.wrapping_neg(),
            Op::Ext { signed, v } => {
                let from = self.function.value(*v).bits;
                let operand = self.eval(*v)?;
                if *signed && from > 0 && from < 128 && (operand >> (from - 1)) & 1 == 1 {
                    operand | !mask(from)
                } else {
                    operand
                }
            }
            Op::Extract { lo, v } => self.eval(*v)?.checked_shr(u32::from(*lo))?,
            Op::Cmp { pred, a, b } if self.selects => {
                let (a, b) = (self.eval(*a)?, self.eval(*b)?);
                u128::from(match pred {
                    Pred::Eq => a == b,
                    Pred::Ne => a != b,
                    Pred::Ult => a < b,
                    Pred::Ule => a <= b,
                    Pred::Ugt => a > b,
                    Pred::Uge => a >= b,
                    _ => return None,
                })
            }
            Op::Select { c, t, f } if self.selects => {
                if self.eval(*c)? != 0 {
                    self.eval(*t)?
                } else {
                    self.eval(*f)?
                }
            }
            Op::Load { mem, addr } if self.stored(*mem, *addr, bits).is_some() => {
                let stored = self.stored(*mem, *addr, bits)?;
                self.eval(stored)?
            }
            Op::Load { addr, .. } => {
                let address = u64::try_from(self.eval(*addr)?).ok()?;
                let size = u64::from(bits / 8);
                if bits % 8 != 0 || size == 0 || size > MAX_LOAD_BYTES {
                    return None;
                }
                let mut loaded = 0u128;
                for index in 0..size {
                    let at = address.checked_add(index)?;
                    let byte = *self.table.get(&at)?;
                    self.read.insert(at, byte);
                    loaded |= u128::from(byte) << (8 * index);
                }
                loaded
            }
            _ => return None,
        };
        let result = result & mask(bits);
        self.memo.insert(id, result);
        Some(result)
    }
}

/// Whether a fence that no load passes stands between the selector `sel` and
/// the end of `dispatch`. The text keeps the order of the two loads there,
/// so the second may read another value. A selector from a block before
/// `guard` counts every such fence of the function.
fn fenced(function: &Function, guard: BlockId, dispatch: BlockId, sel: ValueId) -> bool {
    let holds = |fence: Fence| fence.holds_reads();
    let guard = &function.blocks[guard as usize].body;
    let Some(compared) = guard.iter().position(|&id| id == sel) else {
        return function
            .intrinsics
            .iter()
            .any(|known| matches!(known, IntrinsicDef::Fence { fence } if holds(*fence)));
    };
    let dispatch = &function.blocks[dispatch as usize].body;
    guard[compared..]
        .iter()
        .chain(dispatch)
        .any(|&id| function.fence(id).is_some_and(holds))
}

/// The selector of a dispatch that several guards lead to, and the largest
/// value they admit, the same for each: the one value they all compare, or
/// the join of the values that each of them compares.
fn admitted_on_every_way(function: &Function, dispatch: BlockId) -> Option<(ValueId, u64)> {
    let block = function.blocks.get(dispatch as usize)?;
    let mut ways = Vec::with_capacity(block.preds.len());
    for &guard in &block.preds {
        if guard == dispatch {
            return None;
        }
        ways.push(admitted(function, guard, dispatch)?);
    }
    let (sel, high) = *ways.first()?;
    if ways.iter().any(|&(_, other)| other != high) {
        return None;
    }
    if ways.iter().all(|&(other, _)| other == sel) {
        return Some((sel, high));
    }
    let joins = |phi: &ValueId| match &function.value(*phi).op {
        Op::Phi { inputs, .. } => {
            let inputs = inputs.iter().map(|&(_, value)| value);
            inputs.eq(ways.iter().map(|&(sel, _)| sel))
        }
        _ => false,
    };
    let phi = block.phis.iter().copied().find(joins)?;
    Some((phi, high))
}

/// The switch of one dispatch block, if it is shown as described above.
/// With `reloads`, a load of the guard's selector from the same address in
/// the same memory state is the selector too: unoptimized code compares a
/// variable in memory and reads it again for the dispatch. With `clamps`
/// (the guarded clamp layer) a guarded table's target expression is
/// evaluated through comparisons and selections, as a clamped table's is.
fn recover_one(
    function: &Function,
    dispatch: BlockId,
    evidence: &JumpTableEvidence,
    reloads: bool,
    clamps: bool,
) -> Option<Switch> {
    // The HIR rule below proves a condition on an incoming branch; a table
    // without a default is bounded by a mask instead. A clamped table has
    // no default either (a row above its bound is row 0), and is shown as
    // a switch only where a guard before it admits no row above the bound,
    // with the clamp evaluated for each admitted value.
    let clamped = evidence.encoding == crate::aarch64_jump_table::CLAMPED_ENCODING;
    if evidence.default_address.is_none() && !clamped {
        return recover_masked(function, dispatch, evidence);
    }
    let block = function.blocks.get(dispatch as usize)?;
    let Terminator::IndirectJump {
        target, targets, ..
    } = &block.term
    else {
        return None;
    };
    let (guard, (sel, high)) = match block.preds.as_slice() {
        &[guard] if guard != dispatch => (guard, admitted(function, guard, dispatch)?),
        // The recovery has read a bound on each way. No arm of one guard is
        // the switch then, so the dispatch block stands in as for a mask.
        [_, _, ..]
            if !evidence.reentry_guards.is_empty() && evidence.encoding.starts_with("x86_32_") =>
        {
            (dispatch, admitted_on_every_way(function, dispatch)?)
        }
        _ => return None,
    };
    if high >= MAX_CASES {
        return None;
    }
    let reloads = reloads && !fenced(function, guard, dispatch, sel);
    let rounded = match &evidence.selector_proof {
        Some(SelectorProof::RoundedUnsigned {
            input_upper_bound,
            addend,
            mask,
            shift,
            ..
        }) => {
            if *input_upper_bound != high {
                return None;
            }
            Some((*addend, *mask, u32::from(*shift)))
        }
        _ if high.checked_add(1)? > evidence.entries.len() as u64 => return None,
        _ => None,
    };
    let destination: HashMap<u64, u64> = evidence
        .entries
        .iter()
        .map(|entry| (u64::from(entry.index), entry.target_address))
        .collect();
    let table = table_bytes(evidence)?;
    let reload = match function.value(sel).op {
        Op::Load { mem, addr } if reloads => Some((mem, addr)),
        _ => None,
    };
    let mut read = BTreeMap::new();
    let mut reloaded = None;
    let mut cases = Vec::new();
    for value in 0..=high {
        let row = match rounded {
            Some((addend, mask, shift)) => {
                (value.checked_add(addend)? & mask).checked_shr(shift)?
            }
            None => value,
        };
        let expected = *destination.get(&row)?;
        let mut evaluate = Evaluate {
            reload,
            reloaded,
            forward: reloads,
            value: u128::from(value),
            read: std::mem::take(&mut read),
            selects: clamped || clamps,
            unbiased: crate::gba_flow::CaseHelper::of_encoding(&evidence.encoding)
                .and_then(|_| unbiased(function, sel)),
            ..Evaluate::new(function, Some(sel), &table)
        };
        let address = evaluate.eval(*target)?;
        read = evaluate.read;
        reloaded = evaluate.reloaded;
        if address != u128::from(expected) {
            return None;
        }
        let next = block_at(function, targets, expected)?;
        cases.push((value, next));
    }
    Some(Switch {
        // The dispatch's own read of the selector, which the dispatch shows
        // and nothing else reads: printed where the switch is, as the
        // source's `switch (x)` reads `x` there.
        sel: reloaded.unwrap_or(sel),
        guard,
        cases,
        image: read.into_iter().collect(),
        assumed: !evidence.assumptions.is_empty(),
        read_at_jump: false,
        keeps_default_rows: false,
    })
}

/// The switch of an x86 dispatch whose selector the code masks to its
/// low bits instead of guarding it (`jump_table::DispatchForms::masked`,
/// issue #16): `x & (2^k - 1)` takes each of `0 ..= 2^k - 1` and no other
/// value, whatever `x` is, and the table has a row for each, so the case
/// labels are those values and the switch needs no default.
///
/// The selector is the AND of the dispatch's target expression whose
/// constant is that mask; the evidence of such a table has no default and
/// exactly `2^k` rows (a masked table with fewer is [`recover_indexed`]'s).
/// Every value is then checked as for a guarded table: the target
/// expression, evaluated with the selector set to it and loads served from
/// the table's bytes, is the destination of its row. Only the masked readers
/// (`general::infer_masked` and, on ELF, `unguarded::infer` and
/// `checked_rows` in `jump_table`, and `i386_jump_table`) make x86 evidence
/// without a default, and only in graphs of analyzers that have them, so no
/// earlier graph changes its text.
fn recover_masked(
    function: &Function,
    dispatch: BlockId,
    evidence: &JumpTableEvidence,
) -> Option<Switch> {
    if !evidence.encoding.starts_with("x86_")
        || evidence.index_remap.is_some()
        || evidence.selector_proof.is_some()
    {
        return None;
    }
    let count = evidence.entries.len() as u64;
    if count < 2 || !count.is_power_of_two() || count > MAX_CASES {
        return None;
    }
    let block = function.blocks.get(dispatch as usize)?;
    let Terminator::IndirectJump {
        target, targets, ..
    } = &block.term
    else {
        return None;
    };
    let sel = masked_selector(function, *target, count - 1)?;
    switch_on(function, dispatch, evidence, sel, None, *target, targets)
}

/// Whether the rows of `evidence` are the ones an x86-64 dispatch indexes
/// directly, as [`recover_indexed`] reads them.
pub(crate) fn names_rows(evidence: &JumpTableEvidence) -> bool {
    row_size(evidence).is_some()
}

/// The size of the rows an x86-64 dispatch indexes directly, with no other
/// table or proof between the index and the row: distances in position
/// independent code, addresses in code linked to a fixed address.
fn row_size(evidence: &JumpTableEvidence) -> Option<u32> {
    if evidence.index_remap.is_some() || evidence.selector_proof.is_some() {
        return None;
    }
    match evidence.encoding.as_str() {
        "x86_64_rip_relative_i32" => Some(4),
        "x86_64_absolute_u64" => Some(8),
        _ => None,
    }
}

/// Whether the only way into the dispatch is a guard that compares the low
/// bits of the row number `index` and lets through exactly the numbers of
/// `rows` rows. Of a guard on the low half the upper half is left open here;
/// the reader that recorded the table proved it zero or recorded that it
/// takes it for granted. That reader makes no such statement about a guard
/// on one or two bytes, so there [`is_zero_above`] has to show it. A guard
/// on the whole number is the selector of the ordinary reading.
fn guard_admits_rows(function: &Function, dispatch: BlockId, index: ValueId, rows: usize) -> bool {
    let Some(&[guard]) = function
        .blocks
        .get(dispatch as usize)
        .map(|block| block.preds.as_slice())
    else {
        return false;
    };
    let Some((compared, high)) = admitted(function, guard, dispatch) else {
        return false;
    };
    if !u64::try_from(rows).is_ok_and(|rows| high.checked_add(1) == Some(rows)) {
        return false;
    }
    let number = function.value(compared);
    matches!(number.op, Op::Extract { lo: 0, v } if v == index)
        && match number.bits {
            32 => true,
            8 | 16 => is_zero_above(function, index, number.bits),
            _ => false,
        }
}

/// Whether every bit of `id` from `bits` up is zero, shown within
/// `MAX_EXPRESSION_NODES` operations by the zero extensions and constants
/// it is made of. Compilers widen a narrow selector where they load it, so
/// at the guard it is often a join of such extensions. A join adds no bit
/// of its own: one met a second time, around a loop, holds what its other
/// inputs bring.
fn is_zero_above(function: &Function, id: ValueId, bits: u16) -> bool {
    let mut visited = 0;
    let shown = function.walk_values(id, MAX_EXPRESSION_NODES, |_, value, pending| {
        visited += 1;
        match &value.op {
            Op::Const(constant) if constant.get() <= mask(bits) => {}
            Op::Ext { signed: false, v } => {
                if function.value(*v).bits > bits {
                    pending.push(*v);
                }
            }
            Op::Extract { lo: 0, v } => pending.push(*v),
            // A file chooses how many inputs a join has, so they count
            // before they are listed.
            Op::Phi { inputs, .. }
                if visited + pending.len() + inputs.len() <= MAX_EXPRESSION_NODES =>
            {
                pending.extend(inputs.iter().map(|&(_, input)| input));
            }
            _ => return None,
        }
        Some(())
    });
    shown.is_some()
}

/// The switch of an x86-64 dispatch whose bound no single guard or mask in
/// the HIR shows. The evidence has it: the analysis proved the rows (by the
/// guards of several paths, or a guard on another width of the index), or
/// takes their number for granted, and then so does the switch
/// (`Switch::assumed`), which keeps the function partial. Such a table has
/// no default: one bounded by a guard belongs to [`recover_one`] and the
/// layers it asks, and comes here only when [`guard_admits_rows`]. It has one
/// of the encodings [`row_size`] knows, which `general::infer`,
/// `unguarded::infer` and `checked_rows` in `jump_table` write; a masked
/// table with another is [`recover_masked`]'s alone. The selector is the
/// index of the one table row the target expression loads, checked for every
/// row as a masked one is.
fn recover_indexed(
    function: &Function,
    dispatch: BlockId,
    evidence: &JumpTableEvidence,
) -> Option<Switch> {
    let bounded = evidence.default_address.is_some();
    let size = row_size(evidence)?;
    if !(2..=crate::jump_table::MAX_GUARDED_ROWS).contains(&evidence.entries.len()) {
        return None;
    }
    let block = function.blocks.get(dispatch as usize)?;
    let Terminator::IndirectJump {
        target, targets, ..
    } = &block.term
    else {
        return None;
    };
    let row = row_index(function, *target, size);
    if bounded
        && !row.is_some_and(|(index, _)| {
            guard_admits_rows(function, dispatch, index, evidence.entries.len())
        })
    {
        return None;
    }
    if let Some(row) = row {
        return switch_on_row(function, dispatch, evidence, row, *target, targets);
    }
    fixed_row(function, dispatch, evidence, *target, targets)
        .or_else(|| sum_elsewhere(function, dispatch, evidence, targets))
}

/// The switch of a dispatch whose target expression does not show the row:
/// the address was made in the block that loads the row and came to the jump
/// over other blocks, as a value of several paths or through a stack slot a
/// call may write to. The analysis proved that every path brings the address
/// that block made from the row (`origin` in `jump_table`), so the index it
/// was made with is the selector. That address is the value of the block that
/// takes in the instruction the evidence names and leads each row number to
/// the destination of its row. Where another value of the block does the
/// latter with another index, none is taken. Every path from the index to the jump runs
/// through the block, or a path around it would have refused the table, so
/// the index still has the value the row was loaded with. The table has no
/// default: with one, a target that shows no row is not read at all.
fn sum_elsewhere(
    function: &Function,
    dispatch: BlockId,
    evidence: &JumpTableEvidence,
    targets: &[BlockId],
) -> Option<Switch> {
    // The guard address is in the block of the row load.
    let guard = (0..)
        .zip(&function.insns)
        .find_map(|(at, insn)| (insn.address == evidence.guard_address).then_some(at))?;
    let (made_in, end) = (0..).zip(&function.blocks).find_map(|(id, block)| {
        let end = block.first_insn + block.insn_count;
        (block.first_insn..end)
            .contains(&guard)
            .then_some((id, end))
    })?;
    // The readers of a dispatch in one block say nothing about where the
    // jump's address comes from, unless a stack slot held it.
    if made_in == dispatch
        && !evidence
            .assumptions
            .iter()
            .any(|it| it == SAVED_DESTINATION)
    {
        return None;
    }
    let size = row_size(evidence)?;
    let comes_from = |value: &Value, from: std::ops::Range<InsnIx>| {
        let members = function.origins.members(value.origin);
        members.iter().any(|insn| from.contains(insn))
    };
    let mut found: Option<Switch> = None;
    let mut named = false;
    for (id, value) in (0..).zip(&function.values) {
        if value.uses == 0 || value.bits != 64 || !comes_from(value, guard..end) {
            continue;
        }
        let Some(row) = row_index(function, id, size) else {
            continue;
        };
        let Some(switch) = switch_on_row(function, dispatch, evidence, row, id, targets) else {
            continue;
        };
        if found.as_ref().is_some_and(|known| known.sel != switch.sel) {
            return None;
        }
        found = Some(switch);
        function.walk_values(id, MAX_EXPRESSION_NODES, |_, value, pending| {
            named |= comes_from(value, guard..guard + 1);
            // What was made before the instruction does not take it in, and
            // can be of any size.
            value.op.for_each_operand(|operand| {
                let made = function.values.get(operand as usize);
                pending.extend(
                    made.filter(|made| comes_from(made, guard..end))
                        .map(|_| operand),
                );
            });
            Some(())
        })?;
    }
    found.filter(|_| named)
}

/// The switch on the index of `row` ([`row_index`]) that `target` takes.
fn switch_on_row(
    function: &Function,
    dispatch: BlockId,
    evidence: &JumpTableEvidence,
    (mut sel, base): (ValueId, Option<ValueId>),
    target: ValueId,
    targets: &[BlockId],
) -> Option<Switch> {
    // A zero extension keeps every row number its operand can hold.
    while let Op::Ext { signed: false, v } = function.value(sel).op {
        if mask(function.value(v).bits) < evidence.entries.len() as u128 - 1 {
            break;
        }
        sel = v;
    }
    let base = base.map(|base| (base, evidence.table_address));
    switch_on(function, dispatch, evidence, sel, base, target, targets)
}

/// The switch of a dispatch that always takes the same row, on that row's
/// number: the compiler placed a copy of a loop's dispatch before the loop,
/// where the state is known (`state = 0; jump table[state]`). The target
/// expression has no index left and must lead to the row of a constant the
/// function has; the other cases are the evidence's.
fn fixed_row(
    function: &Function,
    dispatch: BlockId,
    evidence: &JumpTableEvidence,
    target: ValueId,
    targets: &[BlockId],
) -> Option<Switch> {
    let table = table_bytes(evidence)?;
    let mut evaluate = Evaluate::new(function, None, &table);
    let address = evaluate.eval(target)?;
    let read = evaluate.read;
    // The row is the one whose bytes the expression read.
    let row = evidence
        .entries
        .iter()
        .find(|entry| read.keys().next() == Some(&entry.entry_address))?;
    if address != u128::from(row.target_address) {
        return None;
    }
    let sel = (0..).zip(&function.values).find_map(|(id, value)| {
        (matches!(value.op, Op::Const(constant) if constant.get() == u128::from(row.index))
            && (8..=64).contains(&value.bits))
        .then_some(id)
    })?;
    let cases = evidence.entries.iter().map(|entry| {
        let next = block_at(function, targets, entry.target_address)?;
        Some((u64::from(entry.index), next))
    });
    Some(Switch {
        sel,
        guard: dispatch,
        cases: cases.collect::<Option<_>>()?,
        image: read.into_iter().collect(),
        assumed: !evidence.assumptions.is_empty(),
        read_at_jump: false,
        keeps_default_rows: false,
    })
}

/// The index `x` of the one load from `y + x * size` in the expression at
/// `target`, within `MAX_EXPRESSION_NODES` operations, and `y` when it is no
/// constant (paths that set the table's address meet before the dispatch).
/// `None` when there is no such load, or more than one.
fn row_index(
    function: &Function,
    target: ValueId,
    size: u32,
) -> Option<(ValueId, Option<ValueId>)> {
    let shift = u128::from(size.trailing_zeros());
    let size = u128::from(size);
    let constant = |id| constant(function, id);
    let scaled = |id: ValueId| match function.values.get(id as usize)?.op {
        Op::Bin(BinaryOp::ShiftLeft | BinaryOp::X86ShiftLeft, x, by) => {
            (constant(by) == Some(shift)).then_some(x)
        }
        Op::Bin(BinaryOp::Multiply, a, b) => match (constant(a), constant(b)) {
            (None, Some(by)) if by == size => Some(a),
            (Some(by), None) if by == size => Some(b),
            _ => None,
        },
        _ => None,
    };
    let mut found = None;
    function.walk_values(target, MAX_EXPRESSION_NODES, |_, value, pending| {
        match &value.op {
            Op::Load { addr, .. } => {
                let Op::Bin(BinaryOp::Add, a, b) = function.values.get(*addr as usize)?.op else {
                    return Some(());
                };
                let row = scaled(a)
                    .map(|index| (index, b))
                    .or_else(|| scaled(b).map(|index| (index, a)));
                if let Some((index, base)) = row {
                    let row = (index, constant(base).is_none().then_some(base));
                    if found.is_some_and(|known| known != row) {
                        return None;
                    }
                    found = Some(row);
                }
            }
            Op::Bin(_, a, b) => pending.extend([*a, *b]),
            Op::Ext { v, .. } | Op::Extract { v, .. } => pending.push(*v),
            _ => {}
        }
        Some(())
    })?;
    found
}

/// The value of `id` when it is a constant.
fn constant(function: &Function, id: ValueId) -> Option<u128> {
    match function.values.get(id as usize)?.op {
        Op::Const(constant) => Some(constant.get()),
        _ => None,
    }
}

/// The switch on `sel` with a case for each row of a table without a
/// default, if the target expression at `target` leads each row number to
/// the destination of its row.
fn switch_on(
    function: &Function,
    dispatch: BlockId,
    evidence: &JumpTableEvidence,
    sel: ValueId,
    base: Option<(ValueId, u64)>,
    target: ValueId,
    targets: &[BlockId],
) -> Option<Switch> {
    let count = evidence.entries.len() as u64;
    let destination: HashMap<u64, u64> = evidence
        .entries
        .iter()
        .map(|entry| (u64::from(entry.index), entry.target_address))
        .collect();
    let table = table_bytes(evidence)?;
    let mut read = BTreeMap::new();
    let mut cases = Vec::with_capacity(count as usize);
    for value in 0..count {
        let expected = *destination.get(&value)?;
        let mut evaluate = Evaluate {
            base,
            value: u128::from(value),
            read: std::mem::take(&mut read),
            ..Evaluate::new(function, Some(sel), &table)
        };
        let address = evaluate.eval(target)?;
        read = evaluate.read;
        if address != u128::from(expected) {
            return None;
        }
        let next = block_at(function, targets, expected)?;
        cases.push((value, next));
    }
    Some(Switch {
        sel,
        // No guard: the dispatch block stands in, which no guard's arm is.
        guard: dispatch,
        cases,
        image: read.into_iter().collect(),
        assumed: !evidence.assumptions.is_empty(),
        read_at_jump: false,
        keeps_default_rows: false,
    })
}

/// The one value of the expression at `target` that is `x & low` for a
/// value `x` that is no constant, within `MAX_EXPRESSION_NODES` operations.
/// `None` when there is none, or more than one.
fn masked_selector(function: &Function, target: ValueId, low: u64) -> Option<ValueId> {
    let mut found = None;
    function.walk_values(target, MAX_EXPRESSION_NODES, |id, value, pending| {
        match &value.op {
            Op::Bin(BinaryOp::And, a, b) => {
                let masked = match (constant(function, *a), constant(function, *b)) {
                    (None, Some(c)) | (Some(c), None) => c & mask(value.bits) == u128::from(low),
                    _ => false,
                };
                if masked {
                    if found.is_some_and(|known| known != id) {
                        return None;
                    }
                    found = Some(id);
                } else {
                    pending.extend([*a, *b]);
                }
            }
            Op::Bin(_, a, b) => pending.extend([*a, *b]),
            Op::Not(a) | Op::Neg(a) => pending.push(*a),
            Op::Ext { v, .. } | Op::Extract { v, .. } => pending.push(*v),
            Op::Load { addr, .. } => pending.push(*addr),
            _ => {}
        }
        Some(())
    })?;
    found
}

/// The switches of a function from the jump tables of its graph.
pub fn recover(function: &Function, jump_tables: &[(u64, JumpTableEvidence)]) -> Switches {
    recover_with(function, jump_tables, false, false, false)
}

/// [`recover`], with `reloads` (the unoptimized-switches layer) also
/// accepting a dispatch that loads the guard's selector again, and
/// `clamps` (the guarded clamp layer) one that clamps its row after the
/// guard. `rows` (`SemanticProfile::has_unguarded_tables`) also reads a table by the row
/// its dispatch loads.
pub fn recover_with(
    function: &Function,
    jump_tables: &[(u64, JumpTableEvidence)],
    reloads: bool,
    clamps: bool,
    rows: bool,
) -> Switches {
    let mut switches = Default::default();
    if jump_tables.is_empty() {
        return switches;
    }
    for (index, block) in function.blocks.iter().enumerate() {
        if !matches!(&block.term, Terminator::IndirectJump { targets, .. } if !targets.is_empty())
            || block.insn_count == 0
        {
            continue;
        }
        let last = block.first_insn + block.insn_count - 1;
        let Some(address) = function.insns.get(last as usize).map(|insn| insn.address) else {
            continue;
        };
        let Some((_, evidence)) = jump_tables.iter().find(|(jump, _)| *jump == address) else {
            continue;
        };
        let dispatch = index as BlockId;
        if let Some(switch) =
            recover_one(function, dispatch, evidence, reloads, clamps).or_else(|| {
                rows.then(|| recover_indexed(function, dispatch, evidence))
                    .flatten()
            })
        {
            switches.insert(index as BlockId, switch);
        }
    }
    switches
}

#[cfg(test)]
#[path = "switch_tests.rs"]
pub(crate) mod tests;
