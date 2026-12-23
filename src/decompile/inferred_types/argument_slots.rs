//! Semantic bit 114 (`PassSet::ARGUMENT_SLOTS`): the stack arguments of
//! PE i386 and ARM32 functions, read and written under their names and
//! declared with the type their uses show.
//!
//! An argument slot is an object of the function's own: its caller wrote it
//! and nothing else reads it after the call. The text names the accesses of
//! a slot (`stack_8 = stack_8 + 1`) when every access that touches its bytes
//! starts at it, every store has the width of its widest load, and nothing
//! else can reach it: no address at or above it is given to a call, stored
//! or indexed, and the function has no instruction whose effects are not
//! modeled. Any other slot stays memory below the same header.
//!
//! A Delphi function passes on addresses all the time: strings and records
//! it was given by value, and those of its locals. There a slot whose
//! address is given away is named too, and the address prints as `&stack_c`:
//! the name is the memory, whoever writes it. This rests on what the header
//! already says of locals, that a callee touches only the object it is
//! given and that an index or a moving pointer stays in its object
//! (`Inferred::arguments_assumed`, `Inferred::indexed_assumed`).
//!
//! Types:
//! - the width of the accesses, or of the widest low part read when nothing
//!   stores to the slot (`char c` read as `mov al, [esp + 4]` or as
//!   `mov eax, [esp + 4]` with only AL used);
//! - `uintN_t *` when the values the slot holds, followed through the
//!   variables they are kept in and through steps, address memory of one
//!   width only and take part in no other arithmetic (`argument_pointers`).

use super::super::calls;
use super::super::hir::{Function, Op, ValueId, VarId};
use super::super::summary::{FunctionSummary, ParamPlace};
use super::{BinaryOp, Decl, IdMap, IdSet, Inferred, Owner, Pass, Place, Step, User, find};
use crate::ir::CallConvention;

/// The stack arguments the header declares.
pub struct ArgumentInputs {
    /// The stack pointer whose entry value addresses them, when the body
    /// names it.
    sp: Option<VarId>,
    /// The offset of the first one from that value.
    base: i64,
    /// Offset and name of each, in order.
    slots: Vec<(i64, String)>,
    /// Bytes of one argument word.
    word: i64,
    /// Whether pointers among the argument registers are inferred too
    /// (`ecx` and `edx` of a 32-bit x86 function).
    pub registers: bool,
}

impl ArgumentInputs {
    /// What the header of a PE i386 or AAPCS32 function declares. ARM32
    /// code is taken only when it stores to one of its stack arguments:
    /// earlier layers already declare the others as words, and read them
    /// as memory.
    pub fn of(function: &Function, summary: &FunctionSummary) -> Option<Self> {
        let convention = summary.convention?;
        let registers = match convention {
            CallConvention::I386(_) => true,
            CallConvention::Aapcs32 | CallConvention::Aapcs32Vfp => false,
            _ => return None,
        };
        let root = calls::stack_pointer(convention)?;
        let sp = (0..function.vars.len())
            .filter_map(|index| VarId::try_from(index).ok())
            .find(|&var| function.var_is(var, root));
        let slots: Vec<(i64, String)> = summary
            .params
            .iter()
            .filter_map(|param| match param.place {
                ParamPlace::Stack { offset } => Some((i64::from(offset), param.name.clone())),
                ParamPlace::Register(_) => None,
            })
            .collect();
        let changed = || {
            function.values.iter().any(|value| {
                let (Op::Store { addr, .. }, Some(sp)) = (&value.op, sp) else {
                    return false;
                };
                calls::entry_stack_offset(function, *addr, sp)
                    .is_some_and(|offset| slots.iter().any(|slot| slot.0 == offset))
            })
        };
        if !registers && !changed() {
            return None;
        }
        Some(ArgumentInputs {
            sp,
            base: calls::incoming_stack_base(convention)?,
            slots,
            word: calls::stack_argument_slot_bytes(convention),
            registers,
        })
    }
}

/// One stack argument as the text declares it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArgumentSlot {
    pub offset: i64,
    pub name: String,
    /// The width of its stores and of its widest load.
    pub bits: u16,
    /// Whether the body reads and writes it under its name.
    pub named: bool,
    pub decl: Option<Decl>,
}

impl ArgumentSlot {
    pub fn spelling(&self) -> String {
        match self.decl {
            Some(decl) => decl.spelling(),
            None => format!("uint{}_t", self.bits),
        }
    }
}

/// Steps followed from a frame address through additions to the memory it
/// is used at.
const MAX_INDEX_STEPS: usize = 8;

/// The accesses of one slot.
#[derive(Default)]
struct SlotUse {
    /// Width, whether it stores, the address, the load or store.
    accesses: Vec<(u16, bool, ValueId, ValueId)>,
    /// An access starts elsewhere and touches the slot, or is too wide.
    refused: bool,
}

/// What the values of one owner say about the memory they address.
#[derive(Default, Clone)]
struct PointerUse {
    /// The widths of the accesses, each its own bit.
    widths: u16,
    /// A use no pointer has.
    refused: bool,
    /// An access at a constant nonzero offset: a field, not an element.
    field: bool,
    /// A step by whole elements.
    stride: bool,
    /// A value from somewhere other than the arguments is given to it.
    foreign: bool,
}

/// How far a value is from the pointer it is added to.
#[derive(Clone, Copy)]
enum Far {
    Bytes(i64),
    Value(ValueId),
}

impl Inferred {
    /// The stack argument an access of `bits` at `address` reads or writes,
    /// and whether it takes only the low part of it.
    pub fn argument_access(&self, address: ValueId, bits: u16) -> Option<(&ArgumentSlot, bool)> {
        let slot = self
            .argument_slots
            .get(*self.argument_at.get(&address)?)
            .filter(|slot| slot.named && bits <= slot.bits)?;
        Some((slot, bits < slot.bits))
    }

    /// The declaration of the stack argument at `offset`.
    pub fn argument_slot(&self, offset: i64) -> Option<&ArgumentSlot> {
        self.argument_slots
            .iter()
            .find(|slot| slot.offset == offset)
    }
}

impl Pass<'_> {
    /// The stack arguments: which are named, and the widths of the others.
    pub(super) fn argument_slots(&self, inputs: &ArgumentInputs, inferred: &mut Inferred) {
        let function = self.function;
        if inputs.slots.is_empty() {
            return;
        }
        let base = inputs.base;
        let mut uses: Vec<SlotUse> = inputs.slots.iter().map(|_| SlotUse::default()).collect();
        // The lowest argument address something else may reach memory from.
        let mut reached = i64::MAX;
        // Delphi: the argument addresses given to a call or stored, and
        // whether a name rests on a pointer staying among the locals.
        let mut given: Vec<(i64, ValueId, bool)> = Vec::new();
        let mut moving = false;
        for (index, _) in function.values.iter().enumerate() {
            let id = index as ValueId;
            let Some((sp, offset)) = inputs
                .sp
                .and_then(|sp| Some((sp, calls::entry_stack_offset(function, id, sp)?)))
            else {
                continue;
            };
            for &user in self.printed.of(id) {
                let reader = match user {
                    User::Value(reader) => reader,
                    User::Argument => {
                        if offset >= base && function.delphi {
                            given.push((offset, id, true));
                        } else if offset >= base {
                            reached = reached.min(offset);
                        }
                        continue;
                    }
                    User::Whole(_) => {
                        if offset >= base {
                            reached = i64::MIN;
                        }
                        continue;
                    }
                };
                if let Some(bits) = self.access_width(reader, id) {
                    let store = matches!(function.value(reader).op, Op::Store { .. });
                    if !store && self.printed.of(reader).is_empty() {
                        continue;
                    }
                    let last = offset + i64::from(bits.div_ceil(8));
                    if last <= base {
                        continue;
                    }
                    for (slot, used) in uses.iter_mut().enumerate() {
                        let start = inputs.slots[slot].0;
                        let end = start + inputs.word;
                        if offset == start && last <= end {
                            used.accesses.push((bits, store, id, reader));
                        } else if offset < end && start < last {
                            used.refused = true;
                        }
                    }
                    continue;
                }
                // Below the return address: a local of the function.
                let local = function.delphi && offset < 0;
                match function.value(reader).op {
                    Op::Bin(..) if calls::entry_stack_offset(function, reader, sp).is_some() => {}
                    Op::Cmp { .. } | Op::Flags { .. } => {}
                    // A value that may be this address or another: what is
                    // read through it is not known by its offset.
                    Op::Phi { .. } if local => moving = true,
                    Op::Phi { .. } => reached = i64::MIN,
                    Op::Bin(BinaryOp::Add | BinaryOp::Subtract, ..) => {
                        let highest = self.highest(reader, offset, 0);
                        if highest >= base {
                            // A pointer that moves has no highest place. An
                            // index whose constant part is among the
                            // arguments is into them.
                            if local && highest == i64::MAX {
                                moving = true;
                                continue;
                            }
                            reached = i64::MIN;
                        }
                    }
                    Op::Bin(..) if offset < base => {}
                    Op::Store { addr, v, .. } if v == id && addr != id => {
                        if offset >= base && function.delphi {
                            given.push((offset, id, false));
                        } else if offset >= base {
                            reached = reached.min(offset);
                        }
                    }
                    Op::Call(_) if self.passes(reader, id) => {
                        if offset >= base && function.delphi {
                            given.push((offset, id, true));
                        } else if offset >= base {
                            reached = reached.min(offset);
                        }
                    }
                    // A string instruction over a local, for one.
                    _ if local => moving = true,
                    _ => reached = i64::MIN,
                }
            }
        }
        // An instruction whose effects are not modeled may write any slot.
        let opaque = function.values.iter().any(|value| match value.op {
            Op::SlotAddr(_) => true,
            Op::OpaqueEffect { .. } => !function.delphi,
            _ => false,
        });
        // An address given away prints by name only where the slot does, as
        // a whole word: the callee may write all of it.
        given.retain(|&(offset, ..)| {
            let whole = inputs.slots.iter().zip(&uses).any(|(slot, used)| {
                slot.0 == offset
                    && !used.refused
                    && used
                        .accesses
                        .iter()
                        .all(|&(bits, store, ..)| bits == 32 || (!store && bits < 32))
                    && (used.accesses.is_empty() || used.accesses.iter().any(|a| a.0 == 32))
            });
            if !whole {
                reached = reached.min(offset);
            }
            whole
        });
        given.retain(|&(offset, ..)| !opaque && offset + inputs.word <= reached);
        for (index, (offset, name)) in inputs.slots.iter().enumerate() {
            let used = &uses[index];
            let is_given = given.iter().any(|&(at, ..)| at == *offset);
            let widest = used.accesses.iter().map(|access| access.0).max();
            let stored = used.accesses.iter().any(|access| access.1);
            let one_width = !used.refused
                && widest.is_some_and(|widest| {
                    matches!(widest, 8 | 16 | 32)
                        && used
                            .accesses
                            .iter()
                            .all(|&(bits, store, ..)| !store || bits == widest)
                });
            let named = one_width && !opaque && offset + inputs.word <= reached;
            let word = (inputs.word * 8) as u16;
            let mut slot = ArgumentSlot {
                offset: *offset,
                name: name.clone(),
                bits: widest.filter(|_| named).unwrap_or(word),
                named,
                decl: None,
            };
            if one_width && !stored && !is_given && slot.bits == word {
                let loads: Vec<ValueId> = used.accesses.iter().map(|access| access.3).collect();
                let (whole, narrow): (Vec<ValueId>, Vec<ValueId>) = loads
                    .into_iter()
                    .partition(|&load| function.value(load).bits == word);
                let part = narrow.iter().map(|&load| function.value(load).bits).max();
                let width = if whole.is_empty() {
                    part
                } else {
                    self.narrow(word, &whole, None)
                        .map(|bits| part.map_or(bits, |part| bits.max(part)))
                };
                slot.decl = width.map(Decl::Uint);
            }
            if is_given {
                let slot = inferred.argument_slots.len();
                for &(at, address, passed) in &given {
                    if at == *offset {
                        // Every use of the address prints alike: with the
                        // cast unless all of them are arguments.
                        let known = inferred
                            .argument_addresses
                            .entry(address)
                            .or_insert((slot, passed));
                        known.1 &= passed;
                    }
                }
            }
            if named && function.delphi {
                inferred.indexed_assumed |= moving;
                inferred.arguments_assumed |= moving || given.iter().any(|&(at, ..)| at <= *offset);
            }
            if named {
                for &(_, _, address, _) in &used.accesses {
                    inferred
                        .argument_at
                        .insert(address, inferred.argument_slots.len());
                }
            }
            inferred.argument_slots.push(slot);
        }
    }

    /// The highest entry offset among the constant parts of the addresses
    /// made from `value`, a frame address at `offset` plus something that
    /// is not constant.
    fn highest(&self, value: ValueId, offset: i64, depth: usize) -> i64 {
        if depth > MAX_INDEX_STEPS {
            return i64::MAX;
        }
        let mut highest = offset;
        for &user in self.printed.of(value) {
            let User::Value(reader) = user else {
                continue;
            };
            let next = match self.function.value(reader).op {
                Op::Bin(BinaryOp::Add, a, b) => {
                    let other = if a == value { b } else { a };
                    offset.saturating_add(self.word_constant(other).unwrap_or(0))
                }
                Op::Bin(BinaryOp::Subtract, a, b) if a == value => {
                    offset.saturating_sub(self.word_constant(b).unwrap_or(0))
                }
                Op::Phi { .. } if self.tree.var(value).is_none() => return i64::MAX,
                _ => continue,
            };
            highest = highest.max(self.highest(reader, next, depth + 1));
        }
        highest
    }

    /// A constant of 32 bits printed as a literal, as a signed number.
    fn word_constant(&self, id: ValueId) -> Option<i64> {
        self.constant(id)
            .map(|constant| i64::from(constant as u32 as i32))
    }

    /// The arguments that are pointers, with the variables and frame slots
    /// their values are kept in. The stack arguments, the argument registers
    /// (`registers`), the named frame slots and the variables of one word
    /// are joined by copies, joins and steps into groups. A group that holds
    /// an argument is declared `uintN_t *` when every access at its values
    /// is of N bits and:
    ///
    /// - each step and offset is a whole number of elements, an index of
    ///   wider elements is scaled by their size, and for elements wider than
    ///   a byte an access at a constant offset alone is a field of an
    ///   unknown structure, no element;
    /// - no value of it is an operand of a multiplication, a bitwise
    ///   operation or a shift, is cut or extended, or is called;
    /// - a stack argument is only given 0 or what the group's own arguments
    ///   led to: a slot the compiler reuses for another value says nothing
    ///   about the argument.
    ///
    /// Other reads (a call argument, a comparison, a store, a return, a
    /// difference) take a pointer as they take an integer. A variable that
    /// is also given a number (`mixed_variable`) stays one, with a cast.
    pub(super) fn argument_pointers(
        &self,
        registers: Vec<(Owner, Vec<ValueId>)>,
        variables: Vec<(Owner, Vec<ValueId>)>,
        inferred: &mut Inferred,
    ) -> Vec<(Owner, u16)> {
        let function = self.function;
        // Nodes: the stack arguments, the frame slots, then registers and
        // variables.
        let slots = inferred.argument_slots.len();
        let mut locals: Vec<usize> = Vec::new();
        for (index, named) in inferred.named.iter().enumerate() {
            if matches!(named.place, Place::Frame(_))
                && named.bits == 32
                && !named.taken
                && !named.split
                && !inferred.named_types.contains_key(&index)
                && !inferred.named_decls.contains_key(&index)
            {
                locals.push(index);
            }
        }
        let first_owner = slots + locals.len();
        let cell_of = |inferred: &Inferred, address: ValueId| -> Option<usize> {
            if let Some(&slot) = inferred.argument_at.get(&address) {
                return Some(slot);
            }
            let local = inferred.named_at.get(&address)?;
            Some(slots + locals.binary_search(local).ok()?)
        };
        let mut loads_of: Vec<Vec<ValueId>> = vec![Vec::new(); first_owner];
        let mut stores: Vec<(ValueId, usize)> = Vec::new();
        for (index, value) in function.values.iter().enumerate() {
            let (address, stored) = match value.op {
                Op::Load { addr, .. } => (addr, None),
                Op::Store { addr, v, .. } => (addr, Some(v)),
                _ => continue,
            };
            let Some(cell) = cell_of(inferred, address) else {
                continue;
            };
            match stored {
                Some(stored) => stores.push((stored, cell)),
                None => loads_of[cell].push(index as ValueId),
            }
        }
        let mut mixed: IdSet<ValueId> = IdSet::default();
        let variables: Vec<(Owner, Vec<ValueId>)> = variables
            .into_iter()
            .filter(|(_, values)| {
                let number = self.mixed_variable(values);
                if number {
                    mixed.extend(values.iter().copied());
                }
                !number
            })
            .collect();
        let arguments = first_owner + registers.len();
        let owners: Vec<(Owner, Vec<ValueId>)> = registers.into_iter().chain(variables).collect();
        let total = first_owner + owners.len();
        let mut uses: Vec<PointerUse> = vec![PointerUse::default(); total];
        let mut node_of: IdMap<ValueId, usize> = IdMap::default();
        for (cell, loads) in loads_of.iter().enumerate() {
            if let Some(known) = inferred.argument_slots.get(cell) {
                uses[cell].refused = !known.named
                    || known.bits != 32
                    || known.decl.is_some()
                    || inferred
                        .argument_addresses
                        .values()
                        .any(|&(slot, _)| slot == cell);
            }
            for &load in loads {
                if self.tree.var(load).is_none() && function.value(load).bits == 32 {
                    node_of.insert(load, cell);
                }
            }
        }
        for (index, (_, values)) in owners.iter().enumerate() {
            for &value in values {
                node_of.insert(value, first_owner + index);
            }
        }
        // A value kept in a variable some rule declares a number is none.
        for (cell, loads) in loads_of.iter().enumerate() {
            uses[cell].refused |= loads
                .iter()
                .any(|load| !node_of.contains_key(load) && !mixed.contains(load));
        }
        // From one owner to another, and how far.
        let mut links: Vec<(usize, usize, Far)> = Vec::new();
        // Additions printed in place: the sum, the pointer, its owner.
        let mut inline: Vec<(ValueId, ValueId, usize, Far)> = Vec::new();
        // Sums of two owners: which is the pointer is decided by the rest.
        let mut sums: Vec<(ValueId, ValueId, ValueId)> = Vec::new();
        let mut pointer_loads: Vec<(ValueId, usize)> = Vec::new();
        let cell_stored = |store: ValueId| match function.value(store).op {
            Op::Store { addr, .. } => cell_of(inferred, addr),
            _ => None,
        };
        // Values given to a stack argument or a frame slot.
        for &(value, slot) in &stores {
            let step = matches!(function.value(value).op, Op::Bin(BinaryOp::Add | BinaryOp::Subtract, a, b)
                if self.tree.var(value).is_none()
                    && (node_of.contains_key(&a) || node_of.contains_key(&b)));
            // A copy or a step is linked from the side of the pointer.
            if !step && !node_of.contains_key(&value) && self.constant(value) != Some(0) {
                uses[slot].foreign = true;
            }
        }
        for node in 0..total {
            let mut used = std::mem::take(&mut uses[node]);
            let values: &[ValueId] = if node < first_owner {
                &loads_of[node]
            } else {
                &owners[node - first_owner].1
            };
            let variable = node
                .checked_sub(first_owner)
                .is_some_and(|index| matches!(owners[index].0, Owner::Var(_)));
            for &member in values {
                if node_of.get(&member) != Some(&node) {
                    continue;
                }
                if variable {
                    match &function.value(member).op {
                        Op::Phi { inputs, .. } => {
                            for &(_, input) in inputs.iter() {
                                match node_of.get(&input) {
                                    Some(&other) => links.push((other, node, Far::Bytes(0))),
                                    None if self.constant(input) == Some(0) => {}
                                    None => used.foreign = true,
                                }
                            }
                        }
                        Op::Load { addr, .. } => {
                            pointer_loads.push((member, node));
                            match cell_of(inferred, *addr) {
                                Some(cell) => links.push((cell, node, Far::Bytes(0))),
                                _ => used.foreign = true,
                            }
                        }
                        Op::Bin(BinaryOp::Add | BinaryOp::Subtract, a, b)
                            if node_of.contains_key(a) || node_of.contains_key(b) => {}
                        Op::Const(constant) if constant.get() == 0 => {}
                        _ => used.foreign = true,
                    }
                }
                for &user in self.printed.of(member) {
                    let User::Value(reader) = user else {
                        continue;
                    };
                    if let Some(bits) = self.spill_access(reader, member) {
                        used.widths |= bits;
                        continue;
                    }
                    match &function.value(reader).op {
                        Op::Cmp { .. } | Op::Flags { .. } => {}
                        Op::Select { c, .. } if *c != member => {}
                        Op::Call(_) => used.refused |= !self.passes(reader, member),
                        Op::Phi { .. } => match node_of.get(&reader) {
                            // Linked from the variable's side.
                            Some(_) => {}
                            None => {
                                used.refused |=
                                    self.tree.var(reader).is_some() && !mixed.contains(&reader);
                            }
                        },
                        Op::Store { v, addr, .. } if *v == member && *addr != member => {
                            if let Some(slot) = cell_stored(reader) {
                                links.push((node, slot, Far::Bytes(0)));
                            }
                        }
                        Op::Bin(BinaryOp::Add, a, b) if (*a == member) != (*b == member) => {
                            let other = if *a == member { *b } else { *a };
                            if node_of.contains_key(&other) {
                                sums.push((reader, *a, *b));
                                continue;
                            }
                            let far = match self.word_constant(other) {
                                Some(bytes) => Far::Bytes(bytes),
                                None => Far::Value(other),
                            };
                            inline.push((reader, member, node, far));
                        }
                        Op::Bin(BinaryOp::Subtract, a, b) if *a == member && *b != member => {
                            if let Some(bytes) = self.word_constant(*b) {
                                inline.push((
                                    reader,
                                    member,
                                    node,
                                    Far::Bytes(bytes.wrapping_neg()),
                                ));
                            }
                        }
                        // A distance between two addresses.
                        Op::Bin(BinaryOp::Subtract, ..) => {}
                        _ => used.refused = true,
                    }
                }
            }
            uses[node] = used;
        }
        // What is done at each sum: `far` elements from its pointer.
        let mut parent: Vec<usize> = (0..total).collect();
        let settle = |sum: ValueId,
                      node: usize,
                      far: Far,
                      uses: &mut Vec<PointerUse>,
                      links: &mut Vec<(usize, usize, Far)>| {
            if let Some(&to) = node_of.get(&sum) {
                links.push((node, to, far));
                return;
            }
            for &user in self.printed.of(sum) {
                let User::Value(reader) = user else {
                    continue;
                };
                if let Some(bits) = self.spill_access(reader, sum) {
                    match far {
                        Far::Bytes(0) => uses[node].widths |= bits,
                        Far::Bytes(bytes) => {
                            uses[node].widths |= bits;
                            uses[node].field = true;
                            uses[node].refused |= bytes % i64::from(bits / 8) != 0;
                        }
                        Far::Value(index) => match self.scaled_word(index) {
                            Some((_, scale)) if scale == u64::from(bits / 8) => {
                                uses[node].widths |= bits;
                                uses[node].stride = true;
                            }
                            _ if bits == 8 => uses[node].widths |= bits,
                            // Bytes from a table of records, or a base
                            // whose pointer is the other operand.
                            _ => uses[node].refused = true,
                        },
                    }
                } else if let Some(slot) = cell_stored(reader) {
                    links.push((node, slot, far));
                }
            }
        };
        // A sum a variable keeps as a number is printed as one.
        inline.retain(|(sum, ..)| node_of.contains_key(sum) || self.tree.var(*sum).is_none());
        for &(sum, _, node, far) in &inline {
            settle(sum, node, far, &mut uses, &mut links);
        }
        let join = |parent: &mut Vec<usize>, links: &[(usize, usize, Far)]| {
            for &(a, b, _) in links {
                let (x, y) = (find(parent, a), find(parent, b));
                if x != y {
                    parent[x.max(y)] = x.min(y);
                }
            }
        };
        join(&mut parent, &links);
        // In a sum of two owners the one whose group addresses memory is the
        // pointer and the other its index.
        sums.sort_unstable();
        sums.dedup();
        let addressed: Vec<bool> = {
            let mut by_root = vec![false; total];
            for (node, used) in uses.iter().enumerate() {
                let root = find(&mut parent, node);
                by_root[root] |= used.widths != 0;
            }
            (0..total)
                .map(|node| by_root[find(&mut parent, node)])
                .collect()
        };
        for &(sum, a, b) in &sums {
            let (x, y) = (node_of[&a], node_of[&b]);
            let (pointer, node, index) = match (addressed[x], addressed[y]) {
                (true, false) => (a, x, b),
                (false, true) => (b, y, a),
                _ => {
                    uses[x].refused = true;
                    uses[y].refused = true;
                    continue;
                }
            };
            if !node_of.contains_key(&sum) && self.tree.var(sum).is_some() {
                continue;
            }
            inline.push((sum, pointer, node, Far::Value(index)));
            settle(sum, node, Far::Value(index), &mut uses, &mut links);
        }
        join(&mut parent, &links);
        // A value from elsewhere reaches what it is copied and stepped to.
        let mut changed = true;
        while changed {
            changed = false;
            for &(from, to, _) in &links {
                if uses[from].foreign && !uses[to].foreign {
                    uses[to].foreign = true;
                    changed = true;
                }
            }
        }
        let mut groups: IdMap<usize, PointerUse> = IdMap::default();
        let mut holds: Vec<bool> = vec![false; total];
        for (node, used) in uses.iter().enumerate() {
            let root = find(&mut parent, node);
            let group = groups.entry(root).or_default();
            group.widths |= used.widths;
            group.field |= used.field;
            group.stride |= used.stride;
            group.refused |= used.refused || (node < slots && used.foreign);
            holds[root] |= node < slots || (first_owner..arguments).contains(&node);
        }
        for &(from, _, far) in &links {
            let root = find(&mut parent, from);
            let group = groups.entry(root).or_default();
            let element = i64::from(group.widths / 8);
            match far {
                Far::Bytes(0) => {}
                Far::Bytes(bytes) if element > 0 && bytes % element == 0 => group.stride = true,
                Far::Value(index)
                    if group.widths == 8
                        || self
                            .scaled_word(index)
                            .is_some_and(|(_, scale)| scale as i64 == element) =>
                {
                    group.stride = true;
                }
                _ => group.refused = true,
            }
        }
        let width_of = |parent: &mut Vec<usize>, node: usize| -> Option<u16> {
            let root = find(parent, node);
            let group = groups.get(&root)?;
            (holds[root]
                && !group.refused
                && matches!(group.widths, 8 | 16 | 32 | 64)
                && (group.widths == 8 || !group.field || group.stride))
                .then_some(group.widths)
        };
        let step = |far: Far, width: u16| -> Option<Step> {
            let element = i64::from(width / 8);
            match far {
                Far::Bytes(bytes) => {
                    (bytes % element == 0).then(|| Step::Elements(bytes / element))
                }
                Far::Value(index) => match self.scaled_word(index) {
                    Some((index, scale)) if width > 8 && scale as i64 == element => {
                        Some(Step::Index(index))
                    }
                    _ => (width == 8).then_some(Step::Bytes(index)),
                },
            }
        };
        for &(sum, pointer, node, far) in &inline {
            if let Some(width) = width_of(&mut parent, node)
                && let Some(step) = step(far, width)
            {
                inferred.steps.insert(sum, (pointer, step));
            }
        }
        for &(load, node) in &pointer_loads {
            if let Some(width) = width_of(&mut parent, node) {
                inferred.pointer_loads.insert(load, width);
            }
        }
        for cell in 0..first_owner {
            let Some(width) = width_of(&mut parent, cell) else {
                continue;
            };
            let decl = Decl::Pointer(width);
            if cell < slots {
                inferred.argument_slots[cell].decl = Some(decl);
                continue;
            }
            let local = locals[cell - slots];
            inferred.named_types.insert(local, decl.spelling());
            inferred.named_decls.insert(local, decl);
            inferred.named_pointers.extend(
                loads_of[cell]
                    .iter()
                    .filter(|load| inferred.pointer_loads.contains_key(load)),
            );
        }
        owners
            .iter()
            .enumerate()
            .filter_map(|(index, (owner, _))| {
                Some((*owner, width_of(&mut parent, first_owner + index)?))
            })
            .collect()
    }

    /// Whether a variable is given a number: a byte or a halfword extended,
    /// a comparison, a cut, a product, a shift or a small constant. What is
    /// left in a register at a return is often both that and a pointer.
    fn mixed_variable(&self, values: &[ValueId]) -> bool {
        let number = |id: ValueId| {
            if self.tree.var(id).is_some() && !values.contains(&id) {
                return false;
            }
            match self.function.value(id).op {
                Op::Ext { .. } | Op::Extract { .. } | Op::Cmp { .. } => true,
                Op::Bin(op, ..) => !matches!(op, BinaryOp::Add | BinaryOp::Subtract),
                Op::Const(constant) => (1..0x1000).contains(&constant.get()),
                _ => false,
            }
        };
        values.iter().any(|&id| match &self.function.value(id).op {
            Op::Phi { inputs, .. } => inputs.iter().any(|&(_, input)| number(input)),
            _ => number(id),
        })
    }

    /// `value` as an index of 32 bits scaled by 2, 4 or 8 bytes.
    fn scaled_word(&self, value: ValueId) -> Option<(ValueId, u64)> {
        self.scaled_index_of(value, 32)
    }
}
