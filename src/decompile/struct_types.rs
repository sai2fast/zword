//! Structures recovered from use (semantic profiles with
//! `PassSet::STRUCT_TYPES`, the twin at id offset 0x40000000 applied last;
//! docs/pseudocode-semantics.md "Struct types").
//!
//! The analysis half of the layer, a child of `inferred_types` that runs on
//! the same candidates as its pointers (64-bit variables and header
//! parameters no other rule types) before them. The printing half is a few
//! hooks in `emit_text.rs` and `emit_text_inferred.rs`.
//!
//! Variables and parameters a join connects form a group, as for typed
//! pointers. A group is declared a pointer to a structure of the function,
//! `struct s_<entry>_<n> *`, when:
//!
//! - every read of each member is the address of a load or store (offset
//!   0), a constant step whose every reader is the address of a load or
//!   store (offset k), a call argument, a comparison with 0, a join into
//!   the group (or a join the text never prints), or a read the printer
//!   converts to an integer where it stands (`(uint64_t)p`, which costs a
//!   cast); any other arithmetic on the pointer (a step by a variable, a
//!   step kept in a variable, a step passed on as a pointer, a mask, a
//!   subtraction of another pointer) leaves the group as it is;
//! - every assignment of a member is a join of the group, 0, or an integer
//!   value given under a cast (`(struct s_1 *)f(x)`, which costs one);
//! - the accesses are integers of 8, 16, 32 or 64 bits at two or more
//!   distinct offsets from 0 to 0xffff, one width at each offset, each
//!   offset a multiple of its width (C's natural alignment, so the layout
//!   below needs no packing), and no two fields overlap;
//! - the accesses save more casts than the reads and assignments cost.
//!
//! The layout declares a field `uintN_t field_<offset>` at each accessed
//! offset with the access's width, and `uint8_t pad_<offset>[n]` arrays for
//! the bytes between, so every field sits at the byte offset the
//! instructions use: `p->field_10` is the N-bit load or store at `p + 0x10`
//! the text printed before. A 64-bit field every load of which is a member
//! of one structure pointer group (kept in its variable) and every store
//! of which stores a member of that group or 0 is declared a pointer to
//! that structure (`struct s_1 *field_8;`), so a list's `next` reads
//! without a cast; such fields are found with the groups, which they may
//! make worth their casts, until nothing changes. The layout is inferred
//! from the accesses of one function; it says nothing about the bytes no
//! access reads, and two functions' structures are never merged.

use std::collections::BTreeMap;

use crate::fast_hash::{FastHashMap as HashMap, FastHashSet as HashSet};

use super::{
    Decl, GlobalStructArray, Inferred, MIN_GLOBAL, Owner, Pass, Place, Step, Stepped,
    StructArrayRef, User, find,
};
use crate::decompile::calls::{self, CallTable};
use crate::decompile::emit::VarIx;
use crate::decompile::hir::{Class, Op, Pred, RetLoc, ValueId, VarId};
use crate::ir::BinaryOp;

/// Structures per function.
pub const MAX_STRUCTS: usize = 32;
/// Fields per structure.
pub const MAX_FIELDS: usize = 64;
/// The end of the highest field (exclusive).
pub(super) const MAX_OFFSET: i64 = 0x10000;
/// Rounds of the pointer-field search.
const MAX_ROUNDS: usize = 8;

/// A structure the layer declares.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructDef {
    /// `s_<entry>_<n>`.
    pub name: String,
    /// The fields in offset order; none overlap.
    pub fields: Vec<StructField>,
    /// Loads and stores printed as fields.
    pub accesses: usize,
    /// The field-types layer: the size a pointer to the structure steps
    /// by, when one does (`p + 1` for `p + 0x20`); the definition pads the
    /// structure to it.
    pub size: Option<u64>,
}

/// A field: an integer of `bits` at `offset` bytes, a pointer to the
/// structure `pointee` (64 bits), or a typed scalar pointer `typed_pointee`
/// (`uintN_t *`, 64 bits, field-types layer).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StructField {
    pub offset: u64,
    pub bits: u16,
    pub pointee: Option<u16>,
    pub typed_pointee: Option<u16>,
}

impl StructField {
    pub fn name(&self) -> String {
        format!("field_{:x}", self.offset)
    }
}

fn size_literal(bytes: u64) -> String {
    if bytes < 10 {
        bytes.to_string()
    } else {
        format!("{bytes:#x}")
    }
}

/// The bytes C aligns an integer field of `bits` to.
fn alignment(bits: u16) -> u64 {
    u64::from(bits / 8).max(1)
}

impl StructDef {
    /// Whether C's own layout does not put every field at its offset and
    /// end the structure at its size: a field is not at a multiple of its
    /// width (an `os_log` argument buffer), or the size of a frame object
    /// is no multiple of its widest field. Every field is then declared
    /// `__attribute__((packed))`, which gives each an alignment of one
    /// byte, so the fields and the padding arrays follow each other with
    /// no gaps and the structure ends at its last byte.
    pub fn packed(&self) -> bool {
        self.fields.iter().any(|field| {
            let align = alignment(field.bits);
            field.offset % align != 0 || self.size.is_some_and(|size| size % align != 0)
        })
    }

    /// The definition, one line each: `struct s_1 {`, the padding and the
    /// fields, `};`. `all` names the structures pointer fields point to.
    pub fn definition(&self, all: &[StructDef]) -> Vec<String> {
        let mut lines = vec![format!("struct {} {{", self.name)];
        let mut at = 0u64;
        let packed = if self.packed() {
            " __attribute__((packed))"
        } else {
            ""
        };
        for field in &self.fields {
            if field.offset > at {
                lines.push(format!(
                    "    uint8_t pad_{:x}[{}];",
                    at,
                    size_literal(field.offset - at)
                ));
            }
            let attribute = if field.bits > 8 { packed } else { "" };
            lines.push(format!(
                "    {}{}{attribute};",
                field_type(field, all),
                field.name()
            ));
            at = field.offset + u64::from(field.bits / 8);
        }
        if let Some(size) = self.size.filter(|&size| size > at) {
            lines.push(format!(
                "    uint8_t pad_{:x}[{}];",
                at,
                size_literal(size - at)
            ));
        }
        lines.push("};".to_owned());
        lines
    }
}

/// A field's type as a declaration spells it before the name.
fn field_type(field: &StructField, all: &[StructDef]) -> String {
    if let Some(pointee) = field.pointee.and_then(|index| all.get(usize::from(index))) {
        format!("struct {} *", pointee.name)
    } else if let Some(width) = field.typed_pointee {
        format!("uint{width}_t *")
    } else {
        format!("uint{}_t ", field.bits)
    }
}

/// One field access of a node: offset, width, the address value, the
/// pointer it is relative to, and the load or store.
#[derive(Debug, Clone, Copy)]
struct Access {
    offset: i64,
    bits: u16,
    address: ValueId,
    base: ValueId,
    access: ValueId,
}

/// One field-address variable (`uintW_t *v = &base->field_<offset>`) or
/// inline field address (`&base->field_<offset>`): the value computing
/// `base + offset`, the base pointer, optional variable node, offset, field
/// width, and the number of dereferences saved through it.
#[derive(Debug, Clone, Copy)]
struct FieldAddr {
    value: ValueId,
    base: ValueId,
    var_node: Option<usize>,
    offset: i64,
    bits: u16,
    accesses: usize,
}

#[derive(Debug, Default, Clone)]
struct Evidence {
    accesses: Vec<Access>,
    costs: usize,
    /// Assignments of a member from a load, each costing a cast unless
    /// the load is of a field that points to the group's structure.
    loads: Vec<ValueId>,
    /// Stores of a member as a value, each costing a cast unless the store
    /// is to a field that points to the group's structure.
    stores: Vec<ValueId>,
    /// The field-types layer: steps by a constant kept in a member of the
    /// group (or fed directly into its phi), with the member stepped from
    /// (`p = p + 0x20`): the group points into an array of the structure,
    /// whose size is the step.
    strides: Vec<(ValueId, ValueId, i64)>,
    /// The field-types layer: field addresses `&p->field_<offset>` kept in
    /// a dedicated variable (`uintW_t *v = &p->field_18`) or passed to calls.
    field_addrs: Vec<FieldAddr>,
    /// The field-types layer: inline constant steps passed as call arguments
    /// (`(step_value, base, offset)`), resolved after layout to either
    /// `&p->field_<offset>` (0 casts) or `(uint64_t)p + offset` (+1 cast).
    arg_steps: Vec<(ValueId, ValueId, i64)>,
    refused: Option<&'static str>,
}

impl Evidence {
    /// The first reason the group cannot be a structure pointer.
    fn refuse(&mut self, reason: &'static str) {
        self.refused.get_or_insert(reason);
    }
}

/// Why a group is no structure pointer, on standard error when
/// `ZWORD_STRUCT_DEBUG` is set (a development aid; the text is unchanged).
fn debug(entry: u64, names: &[String], reason: &str) {
    if std::env::var_os("ZWORD_STRUCT_DEBUG").is_some() {
        eprintln!("struct-types {entry:#x} [{}]: {reason}", names.join(", "));
    }
}

/// A group whose accesses lay out as a structure.
struct Candidate {
    root: usize,
    fields: Vec<StructField>,
    /// The size its strides give it (field-types layer).
    size: Option<u64>,
    /// Inline constant-step call arguments matching a laid-out field
    /// (`&base->field_<offset>`).
    resolved_arg_addrs: Vec<(ValueId, ValueId, u64)>,
    evidence: Evidence,
}

impl Pass<'_> {
    /// Whether the join `phi` is printed nowhere: no variable holds it and
    /// nothing the text prints reads it, or only further such joins.
    pub(super) fn unprinted_join(&self, phi: ValueId, depth: usize) -> bool {
        if depth > 8 || self.tree.var(phi).is_some() {
            return false;
        }
        self.printed.of(phi).iter().all(|&user| match user {
            User::Value(next) => {
                matches!(self.function.value(next).op, Op::Phi { .. })
                    && self.unprinted_join(next, depth + 1)
            }
            _ => false,
        })
    }

    /// The width of an integer load or store of 8 to 64 bits (or 128 bits
    /// under the field-types layer) at `address` by `access`.
    fn field_width(&self, access: ValueId, address: ValueId) -> Option<u16> {
        let width = self.access_width(access, address)?;
        let value = match self.function.value(access).op {
            Op::Load { .. } => self.function.value(access),
            Op::Store { v, .. } => self.function.value(v),
            _ => return None,
        };
        let ok = value.class == Class::Int
            && (matches!(width, 8 | 16 | 32 | 64) || (self.fields && width == 128));
        ok.then_some(width)
    }

    /// The field-types layer: which of the four Microsoft x64 home slots
    /// (`rsp + 8`, `+ 0x10`, `+ 0x18`, `+ 0x20`) are never read or escaped
    /// by the function, so a prologue home store of a register parameter
    /// does not count against recovering that parameter's structure type.
    fn dead_home_stores(&self, sp: Option<VarId>) -> [bool; 4] {
        let Some(sp) = sp.filter(|_| self.fields) else {
            return [false; 4];
        };
        if self.function.var_name(sp) != "rsp" {
            return [false; 4];
        }
        let function = self.function;
        if function
            .values
            .iter()
            .any(|v| matches!(v.op, Op::SlotAddr(_) | Op::OpaqueEffect { .. }))
        {
            return [false; 4];
        }
        let mut dead = [true; 4];
        for (ix, _) in function.values.iter().enumerate() {
            let id = ix as ValueId;
            let Some(off) = calls::entry_stack_offset(function, id, sp) else {
                continue;
            };
            for &user in self.printed.of(id) {
                match user {
                    User::Value(reader) => {
                        let rv = function.value(reader);
                        match rv.op {
                            Op::Load { addr, .. } if addr == id => {
                                let end = off.saturating_add(i64::from(rv.bits.div_ceil(8)));
                                for (slot, flag) in dead.iter_mut().enumerate() {
                                    let slot_off = 8 * (slot as i64 + 1);
                                    if off < slot_off + 8 && end > slot_off {
                                        *flag = false;
                                    }
                                }
                            }
                            Op::Store { addr, v, .. } if addr == id && v != id => {}
                            Op::Bin(..)
                                if calls::entry_stack_offset(function, reader, sp).is_some() => {}
                            _ if (0..0x28).contains(&off)
                                || matches!(rv.op, Op::Store { v, .. } if v == id) =>
                            {
                                return [false; 4];
                            }
                            _ => {}
                        }
                    }
                    User::Argument if (0..0x28).contains(&off) => return [false; 4],
                    User::Argument => {}
                    User::Whole(_) => return [false; 4],
                }
            }
        }
        dead
    }

    /// What one node's members say about a structure pointer.
    #[allow(clippy::too_many_arguments)]
    fn struct_evidence(
        &self,
        nodes: &[(Owner, Vec<ValueId>)],
        owner: Owner,
        values: &[ValueId],
        index: usize,
        node_of: &HashMap<ValueId, usize>,
        sp: Option<VarId>,
        dead_homes: [bool; 4],
        links: &mut Vec<(usize, usize)>,
    ) -> Evidence {
        let function = self.function;
        let mut ev = Evidence::default();
        for &member in values {
            // Assignments.
            if let Owner::Var(_) = owner {
                match &function.value(member).op {
                    Op::Phi { inputs, .. } => {
                        for &(_, input) in inputs.iter() {
                            match node_of.get(&input) {
                                Some(&other) => links.push((other, index)),
                                None if self.constant(input) == Some(0) => {}
                                // The field-types layer: an inline constant
                                // stride fed straight into the phi (`v = v + 0x20`)
                                // prints as `v + 1` with no cast.
                                None if self.fields
                                    && matches!(
                                        function.value(input).op,
                                        Op::Bin(_, a, b)
                                            if [a, b].into_iter().any(|operand| {
                                                node_of.contains_key(&operand)
                                                    && matches!(
                                                        self.step_of(input, operand, node_of),
                                                        Some(Stepped::Bytes(bytes)) if bytes != 0
                                                    )
                                            })
                                    ) => {}
                                None if self.integer(input) => ev.costs += 1,
                                None => ev.refuse("assigned a value that is no integer"),
                            }
                        }
                    }
                    Op::Load { .. } if function.value(member).bits == 64 => {
                        ev.costs += 1;
                        ev.loads.push(member);
                    }
                    Op::CallResult {
                        loc: RetLoc::Integer(_),
                        ..
                    } => ev.costs += 1,
                    // A step of another node is pointer arithmetic; the
                    // field-types layer takes a constant step, which the
                    // read side records as a stride.
                    Op::Bin(_, a, b) if node_of.contains_key(a) || node_of.contains_key(b) => {
                        let stride = self.fields
                            && [*a, *b].into_iter().any(|operand| {
                                node_of.contains_key(&operand)
                                    && matches!(
                                        self.step_of(member, operand, node_of),
                                        Some(Stepped::Bytes(bytes)) if bytes != 0
                                    )
                            });
                        if !stride {
                            if self.fields {
                                ev.costs += 1;
                            } else {
                                ev.refuse("assigned a step of another pointer");
                            }
                        }
                    }
                    _ if self.integer(member) => ev.costs += 1,
                    _ => ev.refuse("assigned a value that is no integer"),
                }
            }
            // Reads.
            for &user in self.printed.of(member) {
                let reader = match user {
                    User::Argument => continue,
                    User::Whole(_) => {
                        ev.costs += 1;
                        continue;
                    }
                    User::Value(reader) => reader,
                };
                if let Some(bits) = self.field_width(reader, member) {
                    ev.accesses.push(Access {
                        offset: 0,
                        bits,
                        address: member,
                        base: member,
                        access: reader,
                    });
                    continue;
                }
                match &function.value(reader).op {
                    Op::Cmp {
                        pred: Pred::Eq | Pred::Ne,
                        a,
                        b,
                    } if self.constant(if *a == member { *b } else { *a }) == Some(0) => {}
                    Op::Call(_) => {
                        if !self.passes(reader, member) {
                            ev.refuse("called through");
                        }
                    }
                    Op::Phi { .. } => match node_of.get(&reader) {
                        Some(&other) => links.push((index, other)),
                        // A join the text never shows (the state a return
                        // keeps for a callee-saved register).
                        None if self.unprinted_join(reader, 0) => {}
                        None => ev.refuse("joined into a value outside the group"),
                    },
                    Op::Store { v, addr, .. } if *v == member && *addr != member => {
                        let dead_home = self.fields
                            && matches!(owner, Owner::Param(_))
                            && sp
                                .and_then(|sp| calls::entry_stack_offset(function, *addr, sp))
                                .is_some_and(|off| {
                                    matches!(off, 8 | 0x10 | 0x18 | 0x20)
                                        && dead_homes[((off / 8) - 1) as usize]
                                });
                        if !dead_home {
                            ev.costs += 1;
                            ev.stores.push(reader);
                        }
                    }
                    Op::Bin(..) => {
                        let step = self.step_of(reader, member, node_of);
                        let Some(Stepped::Bytes(offset)) = step else {
                            ev.refuse("in arithmetic other than a constant step");
                            continue;
                        };
                        // The field-types layer: a step kept in a variable
                        // is either a field-address variable (`uintW_t *v =
                        // &p->field_k`) or a stride through an array of the
                        // structure (`p = p + 1`).
                        if self.fields
                            && offset != 0
                            && let Some(&other) = node_of.get(&reader)
                        {
                            if let Some((bits, accesses)) =
                                self.field_addr_var(nodes, index, other, reader, offset)
                            {
                                ev.field_addrs.push(FieldAddr {
                                    value: reader,
                                    base: member,
                                    var_node: Some(other),
                                    offset,
                                    bits,
                                    accesses,
                                });
                                continue;
                            }
                            links.push((index, other));
                            ev.strides.push((reader, member, offset));
                            continue;
                        }
                        if node_of.contains_key(&reader) || self.tree.var(reader).is_some() {
                            ev.refuse("a step kept in a variable");
                            continue;
                        }
                        // Every reader of the step is the address of an
                        // access: a field. Under the field-types layer, an
                        // inline step whose only readers are phis in
                        // `node_of` (and unprinted joins) is a stride
                        // (`v = v + 0x20` at the end of a loop body).
                        let readers = self.printed.of(reader);
                        if readers.is_empty() {
                            ev.refuse("a step nothing reads");
                        }
                        if self.fields && offset != 0 && !readers.is_empty() {
                            let mut phi_targets = Vec::new();
                            let all_phi = readers.iter().all(|&next| match next {
                                User::Value(phi)
                                    if matches!(function.value(phi).op, Op::Phi { .. }) =>
                                {
                                    if let Some(&other) = node_of.get(&phi) {
                                        phi_targets.push(other);
                                        true
                                    } else {
                                        self.unprinted_join(phi, 0)
                                    }
                                }
                                _ => false,
                            });
                            if all_phi && !phi_targets.is_empty() {
                                for other in phi_targets {
                                    links.push((index, other));
                                }
                                ev.strides.push((reader, member, offset));
                                continue;
                            }
                        }
                        let mut step_arg = false;
                        for &next in readers {
                            match next {
                                User::Value(access) => match self.field_width(access, reader) {
                                    Some(bits) => ev.accesses.push(Access {
                                        offset,
                                        bits,
                                        address: reader,
                                        base: member,
                                        access,
                                    }),
                                    None if self.fields
                                        && matches!(function.value(access).op, Op::Call(_))
                                        && self.passes(access, reader) =>
                                    {
                                        step_arg = true;
                                    }
                                    None => ev.refuse("a step read other than as an address"),
                                },
                                User::Argument if self.fields => step_arg = true,
                                _ => ev.refuse("a step passed on whole"),
                            }
                        }
                        if step_arg {
                            ev.arg_steps.push((reader, member, offset));
                        }
                    }
                    // Any other read takes the pointer as an integer.
                    _ => ev.costs += 1,
                }
            }
        }
        ev
    }

    /// The field-types layer: whether `other` (a node other than `index`
    /// assigned solely `member + offset`) is a field-address variable
    /// (`uintW_t *v = &p->field_k`), read only as offset-0 loads/stores of
    /// one naturally-aligned width `W` (at least one) or as call arguments.
    fn field_addr_var(
        &self,
        nodes: &[(Owner, Vec<ValueId>)],
        index: usize,
        other: usize,
        reader: ValueId,
        offset: i64,
    ) -> Option<(u16, usize)> {
        if other == index || offset <= 0 || offset >= MAX_OFFSET {
            return None;
        }
        let (owner, values) = &nodes[other];
        if !matches!(owner, Owner::Var(_)) || values.as_slice() != [reader] {
            return None;
        }
        let readers = self.printed.of(reader);
        if readers.is_empty() {
            return None;
        }
        let mut width: Option<u16> = None;
        let mut accesses = 0usize;
        for &user in readers {
            match user {
                User::Argument => {}
                User::Whole(_) => return None,
                User::Value(access) => {
                    if let Some(bits) = self.field_width(access, reader).filter(|&b| b <= 64) {
                        if width.is_some_and(|w| w != bits) {
                            return None;
                        }
                        width = Some(bits);
                        accesses += 1;
                    } else if matches!(self.function.value(access).op, Op::Call(_))
                        && self.passes(access, reader)
                    {
                    } else {
                        return None;
                    }
                }
            }
        }
        let bits = width?;
        let bytes = i64::from(bits / 8);
        (accesses > 0 && offset + bytes <= MAX_OFFSET && offset % bytes == 0)
            .then_some((bits, accesses))
    }

    /// The layout of a group's accesses and field addresses, or why there is
    /// none. Returns the fields and the count of unaligned or overlapping
    /// 128-bit accesses kept as raw casts (field-types layer).
    fn layout(
        &self,
        accesses: &[Access],
        field_addrs: &[FieldAddr],
        strides: &[(ValueId, ValueId, i64)],
        is_refined: bool,
    ) -> Result<(Vec<StructField>, usize), &'static str> {
        let mut layout: BTreeMap<i64, u16> = BTreeMap::new();
        for (offset, bits) in accesses
            .iter()
            .filter(|a| a.bits <= 64)
            .map(|a| (a.offset, a.bits))
            .chain(field_addrs.iter().map(|fa| (fa.offset, fa.bits)))
        {
            let bytes = i64::from(bits / 8);
            if offset < 0 || offset + bytes > MAX_OFFSET || offset % bytes != 0 {
                return Err("an offset out of range or not a multiple of its width");
            }
            if layout
                .insert(offset, bits)
                .is_some_and(|known| known != bits)
            {
                return Err("two widths at one offset");
            }
        }
        // Check scalar fields for overlaps before admitting aligned 128-bit
        // fields.
        let mut scalar_end = 0i64;
        for (&offset, &bits) in &layout {
            if offset < scalar_end {
                return Err("fields overlap");
            }
            scalar_end = offset + i64::from(bits / 8);
        }
        let mut skipped_128 = 0usize;
        if self.fields && !layout.is_empty() {
            let strides_ok_16 = strides
                .iter()
                .all(|&(_, _, bytes)| bytes.unsigned_abs().is_multiple_of(16));
            let mut vec_counts: BTreeMap<i64, usize> = BTreeMap::new();
            for access in accesses.iter().filter(|a| a.bits == 128) {
                *vec_counts.entry(access.offset).or_insert(0) += 1;
            }
            for (offset, count) in vec_counts {
                let aligned =
                    strides_ok_16 && offset >= 0 && offset + 16 <= MAX_OFFSET && offset % 16 == 0;
                let overlaps_scalar = layout
                    .iter()
                    .any(|(&so, &sb)| so < offset + 16 && offset < so + i64::from(sb / 8));
                if aligned && !overlaps_scalar {
                    layout.insert(offset, 128);
                } else {
                    skipped_128 += count;
                }
            }
        }
        let allow_single = self.fields
            && strides.is_empty()
            && !is_refined
            && layout.len() == 1
            && layout
                .iter()
                .next()
                .is_some_and(|(&offset, &bits)| offset >= 8 && bits <= 64);
        if layout.len() < if allow_single { 1 } else { 2 } {
            return Err("fewer than two offsets");
        }
        if layout.len() > MAX_FIELDS {
            return Err("too many fields");
        }
        let mut end = 0i64;
        let mut fields = Vec::with_capacity(layout.len());
        for (&offset, &bits) in &layout {
            if offset < end {
                return Err("fields overlap");
            }
            end = offset + i64::from(bits / 8);
            fields.push(StructField {
                offset: offset as u64,
                bits,
                pointee: None,
                typed_pointee: None,
            });
        }
        Ok((fields, skipped_128))
    }

    /// The field-types layer: the size of a structure whose pointers step
    /// by `strides` (none without a stride). Every stride must be the same
    /// number of bytes either way, past the last field and a multiple of
    /// the widest field's width, so the definition padded to it has that
    /// size in C and `p + 1` is the step.
    fn stride(
        strides: &[(ValueId, ValueId, i64)],
        fields: &[StructField],
    ) -> Result<Option<u64>, &'static str> {
        let Some(&(_, _, first)) = strides.first() else {
            return Ok(None);
        };
        let size = first.unsigned_abs();
        if strides
            .iter()
            .any(|&(_, _, bytes)| bytes.unsigned_abs() != size)
        {
            return Err("steps of several sizes");
        }
        let end = fields
            .last()
            .map_or(0, |field| field.offset + u64::from(field.bits / 8));
        let align = fields
            .iter()
            .map(|field| u64::from(field.bits / 8))
            .max()
            .unwrap_or(1);
        if size < end || !size.is_multiple_of(align) || size >= MAX_OFFSET as u64 {
            return Err("a step that is no size of the structure");
        }
        Ok(Some(size))
    }

    /// The groups of `nodes` printed as pointers to structures (and their
    /// field-address variables printed as typed pointers); their structures,
    /// field addresses and declarations go to `inferred`. The owners typed
    /// are returned so the pointer rule skips them.
    pub(super) fn structs(
        &self,
        nodes: &[(Owner, Vec<ValueId>)],
        refined: &[bool],
        entry: u64,
        sp: Option<VarId>,
        joins: &super::globals::GlobalJoins,
        inferred: &mut Inferred,
    ) -> Vec<(Owner, Decl)> {
        let function = self.function;
        let dead_homes = self.dead_home_stores(sp);
        let mut node_of: HashMap<ValueId, usize> = HashMap::default();
        for (index, (_, values)) in nodes.iter().enumerate() {
            for &value in values {
                node_of.insert(value, index);
            }
        }
        let mut links: Vec<(usize, usize)> = Vec::new();
        let evidence: Vec<Evidence> = nodes
            .iter()
            .enumerate()
            .map(|(index, (owner, values))| {
                self.struct_evidence(
                    nodes, *owner, values, index, &node_of, sp, dead_homes, &mut links,
                )
            })
            .collect();
        let mut parent: Vec<usize> = (0..nodes.len()).collect();
        // The use-types layer: candidates a global joins (a list's tail).
        links.extend_from_slice(&joins.links);
        for &(a, b) in &links {
            let (x, y) = (find(&mut parent, a), find(&mut parent, b));
            if x != y {
                parent[x.max(y)] = x.min(y);
            }
        }
        // Groups in the order of their first node.
        let mut roots: Vec<usize> = Vec::new();
        let mut groups: HashMap<usize, Evidence> = HashMap::default();
        let mut group_refined: HashMap<usize, bool> = HashMap::default();
        for (index, ev) in evidence.into_iter().enumerate() {
            let root = find(&mut parent, index);
            if !roots.contains(&root) {
                roots.push(root);
            }
            let group = groups.entry(root).or_default();
            group.accesses.extend(ev.accesses);
            group.loads.extend(ev.loads);
            group.stores.extend(ev.stores);
            group.strides.extend(ev.strides);
            group.field_addrs.extend(ev.field_addrs);
            group.arg_steps.extend(ev.arg_steps);
            group.costs += ev
                .costs
                .saturating_sub(joins.credits.get(index).copied().unwrap_or(0));
            group.refused = group.refused.or(ev.refused);
            if refined.get(index).copied().unwrap_or(false) {
                group_refined.insert(root, true);
            }
        }
        let names = |parent: &[usize], root: usize| -> Vec<String> {
            let mut parent = parent.to_vec();
            nodes
                .iter()
                .enumerate()
                .filter(|&(index, _)| find(&mut parent, index) == root)
                .map(|(_, (owner, _))| match owner {
                    Owner::Var(var) => format!("var {var}"),
                    Owner::Param(register) => function.var_name(*register),
                })
                .collect()
        };
        // The groups whose accesses lay out as a structure.
        let mut candidates: Vec<Candidate> = Vec::new();
        for root in roots {
            let Some(mut group) = groups.remove(&root) else {
                continue;
            };
            let is_refined = group_refined.get(&root).copied().unwrap_or(false);
            let laid = match group.refused {
                Some(reason) => Err(reason),
                None => self
                    .layout(
                        &group.accesses,
                        &group.field_addrs,
                        &group.strides,
                        is_refined,
                    )
                    .and_then(|(fields, skipped_128)| {
                        if is_refined && fields.iter().any(|field| field.bits <= 8) {
                            return Err("refining a generic pointer needs non-byte fields");
                        }
                        Self::stride(&group.strides, &fields)
                            .map(|size| (fields, size, skipped_128))
                    }),
            };
            match laid {
                Ok((fields, size, skipped_128)) => {
                    if skipped_128 > 0 {
                        group.accesses.retain(|a| {
                            a.bits <= 64
                                || fields
                                    .iter()
                                    .any(|f| f.offset == a.offset as u64 && f.bits == a.bits)
                        });
                        group.costs += skipped_128;
                    }
                    let mut resolved_arg_addrs = Vec::new();
                    for &(step_val, base, offset) in &group.arg_steps {
                        if offset >= 0 && fields.iter().any(|f| f.offset == offset as u64) {
                            resolved_arg_addrs.push((step_val, base, offset as u64));
                        } else {
                            group.costs += 1;
                        }
                    }
                    candidates.push(Candidate {
                        root,
                        fields,
                        size,
                        resolved_arg_addrs,
                        evidence: group,
                    });
                }
                Err(reason) => {
                    if group.accesses.len() >= 2 {
                        debug(entry, &names(&parent, root), reason);
                    }
                }
            }
        }
        let candidate_of: super::IdMap<usize, usize> = candidates
            .iter()
            .enumerate()
            .map(|(index, candidate)| (candidate.root, index))
            .collect();
        let group_of = |value: ValueId, parent: &mut Vec<usize>| -> Option<usize> {
            let &node = node_of.get(&value)?;
            candidate_of.get(&find(parent, node)).copied()
        };
        // The candidate and offset of every field address.
        let mut field_of: HashMap<ValueId, (usize, i64)> = HashMap::default();
        for (index, candidate) in candidates.iter().enumerate() {
            for access in &candidate.evidence.accesses {
                field_of.insert(access.address, (index, access.offset));
            }
        }
        // Which candidates are structure pointers, and which 64-bit fields
        // point to one: each pointer field may save a candidate the casts
        // of its loads and stores.
        let mut alive = vec![true; candidates.len()];
        let mut pointees: HashMap<(usize, i64), usize> = HashMap::default();
        for _ in 0..MAX_ROUNDS {
            pointees.clear();
            for (index, candidate) in candidates.iter().enumerate() {
                if !alive[index] {
                    continue;
                }
                for field in candidate.fields.iter().filter(|field| field.bits == 64) {
                    let offset = field.offset as i64;
                    let mut target: Option<usize> = None;
                    let mut ok = true;
                    let mut loads = 0;
                    for access in candidate
                        .evidence
                        .accesses
                        .iter()
                        .filter(|access| access.offset == offset)
                    {
                        let group = match function.value(access.access).op {
                            Op::Load { .. } => {
                                loads += 1;
                                group_of(access.access, &mut parent)
                            }
                            Op::Store { v, .. } if self.constant(v) == Some(0) => continue,
                            Op::Store { v, .. } => group_of(v, &mut parent),
                            _ => None,
                        };
                        match group {
                            Some(group) if alive[group] && target.is_none_or(|t| t == group) => {
                                target = Some(group);
                            }
                            _ => ok = false,
                        }
                    }
                    if ok && loads > 0 {
                        if let Some(target) = target {
                            pointees.insert((index, offset), target);
                        }
                    }
                }
            }
            let mut next = alive.clone();
            for (index, candidate) in candidates.iter().enumerate() {
                if !alive[index] {
                    continue;
                }
                let ev = &candidate.evidence;
                let points_here = |address: ValueId| {
                    field_of
                        .get(&address)
                        .and_then(|key| pointees.get(key))
                        .is_some_and(|&target| target == index)
                };
                let saved = ev
                    .loads
                    .iter()
                    .filter(|&&load| match function.value(load).op {
                        Op::Load { addr, .. } => points_here(addr),
                        _ => false,
                    })
                    .count()
                    + ev.stores
                        .iter()
                        .filter(|&&store| match function.value(store).op {
                            Op::Store { addr, .. } => points_here(addr),
                            _ => false,
                        })
                        .count();
                let fa_accesses: usize = ev.field_addrs.iter().map(|fa| fa.accesses).sum();
                let total_saved = ev.accesses.len() + fa_accesses + saved;
                let too_costly = if self.fields && saved > 0 && !ev.accesses.is_empty() {
                    total_saved < ev.costs
                } else {
                    total_saved <= ev.costs
                };
                if too_costly {
                    next[index] = false;
                    debug(
                        entry,
                        &names(&parent, candidate.root),
                        "the casts it needs outnumber the accesses",
                    );
                }
            }
            if next == alive {
                break;
            }
            alive = next;
        }
        // Number the structures in the order of their groups.
        let mut number: Vec<Option<usize>> = vec![None; candidates.len()];
        let mut numbered = inferred.structs.len();
        for (index, slot) in number.iter_mut().enumerate() {
            if alive[index] && numbered < MAX_STRUCTS {
                *slot = Some(numbered);
                numbered += 1;
            }
        }
        for (index, candidate) in candidates.iter().enumerate() {
            let Some(structure) = number[index] else {
                continue;
            };
            let fields = candidate
                .fields
                .iter()
                .map(|field| StructField {
                    pointee: pointees
                        .get(&(index, field.offset as i64))
                        .and_then(|&target| number[target])
                        .and_then(|target| u16::try_from(target).ok()),
                    ..*field
                })
                .collect();
            debug_assert_eq!(structure, inferred.structs.len());
            let fa_accesses: usize = candidate
                .evidence
                .field_addrs
                .iter()
                .map(|fa| fa.accesses)
                .sum();
            inferred.structs.push(StructDef {
                name: format!("s_{entry:x}_{}", structure + 1),
                fields,
                accesses: candidate.evidence.accesses.len() + fa_accesses,
                size: candidate.size,
            });
            // Strides print in elements of the structure (`p + 1`).
            if let Some(size) = candidate.size {
                for &(step, from, bytes) in &candidate.evidence.strides {
                    inferred
                        .steps
                        .insert(step, (from, Step::Elements(bytes / size as i64)));
                }
            }
            for access in &candidate.evidence.accesses {
                inferred.fields.insert(
                    access.address,
                    (access.base, structure, access.offset as u64),
                );
            }
            for fa in &candidate.evidence.field_addrs {
                inferred
                    .field_addrs
                    .insert(fa.value, (fa.base, structure, fa.offset as u64));
            }
            for &(step_val, base, offset) in &candidate.resolved_arg_addrs {
                inferred
                    .field_addrs
                    .insert(step_val, (base, structure, offset));
            }
        }
        let mut typed: Vec<(Owner, Decl)> = Vec::new();
        let mut field_ptr_nodes: HashMap<usize, u16> = HashMap::default();
        for (index, candidate) in candidates.iter().enumerate() {
            if number[index].is_some() {
                for fa in &candidate.evidence.field_addrs {
                    if let Some(var_node) = fa.var_node {
                        field_ptr_nodes.insert(var_node, fa.bits);
                    }
                }
            }
        }
        for (index, (owner, _)) in nodes.iter().enumerate() {
            let root = find(&mut parent, index);
            if let Some(&candidate) = candidate_of.get(&root)
                && let Some(structure) = number[candidate]
            {
                typed.push((*owner, Decl::Struct(structure as u16)));
            } else if let Some(&bits) = field_ptr_nodes.get(&index) {
                typed.push((*owner, Decl::Pointer(bits)));
            }
        }
        typed
    }

    /// The field-types layer: decompose a 64-bit integer scaling operation
    /// (`i << k`, `i * c`, or strength-reduced `(i + i * k) << m`) into its
    /// unscaled index and byte stride (at most `0x1000`). Intermediate nodes
    /// (`depth > 0`) must be inline with a single printed reader.
    fn scale_op(&self, value: ValueId, depth: usize) -> Option<(ValueId, u64)> {
        const MAX_STRIDE: u64 = 0x1000;
        let shown = self.function.value(value);
        if shown.class != Class::Int || shown.bits != 64 {
            return None;
        }
        if depth > 0 {
            if self.tree.var(value).is_some() {
                return None;
            }
            if !matches!(Some(self.printed.of(value)), Some([User::Value(_)])) {
                return None;
            }
        }
        match shown.op {
            Op::Bin(BinaryOp::ShiftLeft | BinaryOp::X86ShiftLeft, a, b) => {
                let k = self.constant(b)?;
                if !(1..=12).contains(&k) {
                    return None;
                }
                let factor = 1u64 << k;
                if depth < 2
                    && let Some((inner, scale)) = self.scale_op(a, depth + 1)
                    && let Some(total) = scale.checked_mul(factor)
                    && total <= MAX_STRIDE
                {
                    return Some((inner, total));
                }
                (self.function.value(a).bits == 64 && factor <= MAX_STRIDE).then_some((a, factor))
            }
            Op::Bin(BinaryOp::Multiply, a, b) => {
                let (other, factor) = match (self.constant(a), self.constant(b)) {
                    (None, Some(c)) if c >= 2 => (a, c as u64),
                    (Some(c), None) if c >= 2 => (b, c as u64),
                    _ => return None,
                };
                (self.function.value(other).bits == 64 && factor <= MAX_STRIDE)
                    .then_some((other, factor))
            }
            Op::Bin(BinaryOp::Add, a, b) if depth < 2 => {
                let (ia, sa) = self.scale_op(a, depth + 1).unwrap_or((a, 1));
                let (ib, sb) = self.scale_op(b, depth + 1).unwrap_or((b, 1));
                let total = sa.checked_add(sb)?;
                (ia == ib && self.function.value(ia).bits == 64 && total <= MAX_STRIDE)
                    .then_some((ia, total))
            }
            Op::Bin(BinaryOp::Subtract, a, b) if depth < 2 => {
                let (ia, sa) = self.scale_op(a, depth + 1).unwrap_or((a, 1));
                let (ib, sb) = self.scale_op(b, depth + 1).unwrap_or((b, 1));
                (ia == ib && sa > sb && self.function.value(ia).bits == 64 && sa - sb <= MAX_STRIDE)
                    .then_some((ia, sa - sb))
            }
            _ => None,
        }
    }

    /// The field-types layer: fixed-address arrays of structures
    /// (`extern struct s_<entry>_<n> <name>[];`). Recognises `C + scaled_i`
    /// where `scaled_i` is either an inline stride expression (`i << 5`,
    /// `i * 24`, `(i + i * 2) << 3`) or a single-definition scaled index
    /// variable whose every printed reader indexes the same array, and
    /// clusters constants within one element stride around a symbol start
    /// or the lowest base address.
    pub(super) fn global_struct_arrays(
        &self,
        calls: &CallTable,
        entry: u64,
        typed: &impl Fn(VarIx) -> bool,
        var_defs: &[u32],
        inferred: &mut Inferred,
    ) {
        struct Candidate {
            add_id: ValueId,
            const_addr: u64,
            symbol: Option<(u64, String)>,
            stride: u64,
            index_expr: ValueId,
            scaled_var: Option<(ValueId, ValueId)>,
            bits: Option<u16>,
            field_ptr_var: Option<VarIx>,
        }

        let function = self.function;
        let mut all_constants: Vec<u64> = Vec::new();
        for (index, value) in function.values.iter().enumerate() {
            let id = index as ValueId;
            if let Op::Const(constant) = value.op
                && value.bits == 64
                && !self.printed.of(id).is_empty()
            {
                let constant = constant.get();
                if constant >= MIN_GLOBAL && constant <= u128::from(u64::MAX) {
                    let is_string = calls
                        .constants
                        .get(id)
                        .is_some_and(|shown| shown.shape == super::super::literals::Shape::String);
                    if !is_string {
                        all_constants.push(constant as u64);
                    }
                }
            }
        }
        for named in &inferred.named {
            if let Place::Global(address) = named.place {
                all_constants.push(address);
            }
        }
        all_constants.sort_unstable();
        all_constants.dedup();

        // Values that are bases of an inferred pointer step cannot be
        // treated as single-field address variables (`v2[k]` steps past).
        let step_bases: HashSet<ValueId> = inferred.steps.values().map(|&(base, _)| base).collect();

        let mut candidates: Vec<Candidate> = Vec::new();
        for (index, value) in function.values.iter().enumerate() {
            let id = index as ValueId;
            let Op::Bin(BinaryOp::Add, a, b) = value.op else {
                continue;
            };
            if value.class != Class::Int
                || value.bits != 64
                || inferred.array_at.contains_key(&id)
                || inferred.named_at.contains_key(&id)
                || inferred.steps.contains_key(&id)
                || inferred.fields.contains_key(&id)
                || inferred.field_addrs.contains_key(&id)
            {
                continue;
            }
            let (const_id, const_addr, other) = match (self.constant(a), self.constant(b)) {
                (Some(c), None) if u128::from(c as u64) >= MIN_GLOBAL => (a, c as u64, b),
                (None, Some(c)) if u128::from(c as u64) >= MIN_GLOBAL => (b, c as u64, a),
                _ => continue,
            };
            let symbol = calls
                .constants
                .symbol(const_id)
                .map(|(start, name)| (start, name.to_owned()));
            // Reject string literals and function names; accept data symbols
            // and unnamed mapped data constants.
            if symbol.is_none() && calls.constants.get(const_id).is_some() {
                continue;
            }
            let (index_expr, stride, scaled_var) = match self.tree.var(other) {
                None => {
                    if !matches!(
                        Some(self.printed.of(other)),
                        Some([User::Value(reader)]) if *reader == id
                    ) {
                        continue;
                    }
                    let Some((idx, stride)) = self.scale_op(other, 0) else {
                        continue;
                    };
                    if stride < 8 {
                        continue;
                    }
                    (idx, stride, None)
                }
                Some(var) => {
                    let info = self.tree.vars[var as usize];
                    if var_defs.get(var as usize).copied().unwrap_or(0) != 1
                        || info.class != Class::Int
                        || info.bits != 64
                        || inferred.vars.get(var as usize).copied().flatten().is_some()
                        || typed(var)
                    {
                        continue;
                    }
                    let Some((unscaled, stride)) = self.scale_op(other, 0) else {
                        continue;
                    };
                    if stride < 8 {
                        continue;
                    }
                    (other, stride, Some((other, unscaled)))
                }
            };

            let readers = self.printed.of(id);
            if readers.is_empty() {
                continue;
            }
            let (bits, field_ptr_var) = match self.tree.var(id) {
                None => {
                    let mut widths: Vec<u16> = Vec::new();
                    let mut all_access = true;
                    let mut all_arg = true;
                    for &user in readers {
                        match user {
                            User::Argument => all_access = false,
                            User::Whole(_) => {
                                all_access = false;
                                all_arg = false;
                            }
                            User::Value(reader) => {
                                if let Some(w) = self.field_width(reader, id).filter(|&b| b <= 64)
                                    && !inferred.pointer_loads.contains_key(&reader)
                                {
                                    widths.push(w);
                                    all_arg = false;
                                } else if matches!(function.value(reader).op, Op::Call(_))
                                    && self.passes(reader, id)
                                {
                                    all_access = false;
                                } else {
                                    all_access = false;
                                    all_arg = false;
                                }
                            }
                        }
                    }
                    widths.sort_unstable();
                    widths.dedup();
                    if all_access && let [w] = widths[..] {
                        (Some(w), None)
                    } else if all_arg {
                        (None, None)
                    } else {
                        continue;
                    }
                }
                Some(var) => {
                    let info = self.tree.vars[var as usize];
                    if var_defs.get(var as usize).copied().unwrap_or(0) != 1
                        || info.class != Class::Int
                        || info.bits != 64
                        || typed(var)
                        || step_bases.contains(&id)
                    {
                        continue;
                    }
                    let existing_decl = inferred.vars.get(var as usize).copied().flatten();
                    let expected_bits = match existing_decl {
                        Some(Decl::Pointer(w)) if matches!(w, 8 | 16 | 32 | 64) => Some(w),
                        None => None,
                        _ => continue,
                    };
                    let mut width: Option<u16> = expected_bits;
                    let mut accesses = 0usize;
                    let mut ok = true;
                    for &user in readers {
                        match user {
                            User::Argument => {}
                            User::Whole(_) => ok = false,
                            User::Value(reader) => {
                                if let Some(w) = self.field_width(reader, id).filter(|&b| b <= 64) {
                                    if width.is_some_and(|known| known != w) {
                                        ok = false;
                                    } else {
                                        width = Some(w);
                                        accesses += 1;
                                    }
                                } else if matches!(function.value(reader).op, Op::Call(_))
                                    && self.passes(reader, id)
                                {
                                } else {
                                    ok = false;
                                }
                            }
                        }
                    }
                    let Some(w) = width.filter(|_| ok && accesses > 0) else {
                        continue;
                    };
                    (Some(w), Some(var))
                }
            };
            candidates.push(Candidate {
                add_id: id,
                const_addr,
                symbol,
                stride,
                index_expr,
                scaled_var,
                bits,
                field_ptr_var,
            });
        }

        if candidates.is_empty() {
            return;
        }
        candidates.sort_by_key(|c| {
            let anchor = c.symbol.as_ref().map_or(c.const_addr, |(s, _)| *s);
            (c.stride, anchor, c.const_addr, c.add_id)
        });

        // Cluster candidates sharing one stride whose constants lie within one
        // element of the cluster anchor.
        let mut clusters: Vec<Vec<Candidate>> = Vec::new();
        for cand in candidates {
            let cand_anchor = cand.symbol.as_ref().map_or(cand.const_addr, |(s, _)| *s);
            let fits = clusters.last().is_some_and(|cluster| {
                let first = &cluster[0];
                if first.stride != cand.stride {
                    return false;
                }
                let base = first
                    .symbol
                    .as_ref()
                    .map_or(first.const_addr, |(s, _)| *s)
                    .min(cand_anchor);
                let max_addr = cluster
                    .iter()
                    .map(|c| c.const_addr)
                    .max()
                    .unwrap_or(first.const_addr)
                    .max(cand.const_addr);
                max_addr >= base && max_addr - base < cand.stride
            });
            if fits {
                if let Some(last) = clusters.last_mut() {
                    last.push(cand);
                }
            } else {
                clusters.push(vec![cand]);
            }
        }

        for mut cluster in clusters {
            if inferred.structs.len() >= MAX_STRUCTS {
                break;
            }
            let stride = cluster[0].stride;
            // Every single-def scaled variable used in this cluster must have
            // all its printed readers inside this cluster; otherwise drop its
            // entries from the cluster.
            let cluster_adds: HashSet<ValueId> = cluster.iter().map(|c| c.add_id).collect();
            let bad_vars: HashSet<ValueId> = cluster
                .iter()
                .filter_map(|c| c.scaled_var.map(|(v, _)| v))
                .filter(|var_id| {
                    let readers = self.printed.of(*var_id);
                    readers.is_empty()
                        || !readers.iter().all(|user| {
                            matches!(user, User::Value(reader) if cluster_adds.contains(reader))
                        })
                })
                .collect();
            if !bad_vars.is_empty() {
                cluster.retain(|c| {
                    c.scaled_var
                        .is_none_or(|(var_id, _)| !bad_vars.contains(&var_id))
                });
            }
            if cluster.is_empty() {
                continue;
            }

            let min_addr = cluster
                .iter()
                .map(|c| c.const_addr)
                .min()
                .unwrap_or(u64::MAX);
            let max_addr = cluster.iter().map(|c| c.const_addr).max().unwrap_or(0);
            let symbol_anchor = cluster
                .iter()
                .find_map(|c| c.symbol.as_ref())
                .filter(|(start, _)| {
                    min_addr >= *start && max_addr >= *start && max_addr - *start < stride
                })
                .cloned();
            let (base, sym_name) = match symbol_anchor {
                Some((start, name)) => (start, Some(name)),
                None => (min_addr, None),
            };

            // Lay out the fields within `[0, stride)`.
            let mut layout: BTreeMap<u64, u16> = BTreeMap::new();
            let mut layout_ok = true;
            let mut field_accesses = 0usize;
            let mut has_base_arg = false;
            for cand in &cluster {
                let Some(offset) = cand.const_addr.checked_sub(base) else {
                    layout_ok = false;
                    break;
                };
                if let Some(bits) = cand.bits {
                    let bytes = u64::from(bits / 8);
                    if offset + bytes > stride || offset % bytes != 0 {
                        layout_ok = false;
                        break;
                    }
                    if layout
                        .insert(offset, bits)
                        .is_some_and(|known| known != bits)
                    {
                        layout_ok = false;
                        break;
                    }
                    field_accesses += 1;
                } else if offset == 0 {
                    has_base_arg = true;
                }
            }
            if !layout_ok || layout.is_empty() || layout.len() > MAX_FIELDS {
                continue;
            }
            // Any non-zero base arg must point to a laid-out field.
            if cluster.iter().any(|c| {
                c.bits.is_none()
                    && c.const_addr > base
                    && !layout.contains_key(&(c.const_addr - base))
            }) {
                continue;
            }
            let mut fields = Vec::with_capacity(layout.len());
            let mut end = 0u64;
            let mut max_align = 1u64;
            for (&offset, &bits) in &layout {
                if offset < end {
                    layout_ok = false;
                    break;
                }
                let bytes = u64::from(bits / 8);
                end = offset + bytes;
                max_align = max_align.max(bytes);
                fields.push(StructField {
                    offset,
                    bits,
                    pointee: None,
                    typed_pointee: None,
                });
            }
            if !layout_ok || end > stride || !stride.is_multiple_of(max_align) {
                continue;
            }
            // Require clear structure evidence: at least two fields, an
            // element-base argument alongside a field, or an interior offset
            // of a named symbol.
            let clearly_struct =
                fields.len() >= 2 || has_base_arg || (fields[0].offset > 0 && sym_name.is_some());
            if !clearly_struct {
                continue;
            }
            // No foreign constant or named global may fall inside element 0.
            let cluster_consts: HashSet<u64> = cluster.iter().map(|c| c.const_addr).collect();
            let foreign_const = all_constants.iter().any(|&c| {
                c >= base && c < base + stride && c != base && !cluster_consts.contains(&c)
            });
            let foreign_global = inferred.named.iter().any(|named| {
                matches!(named.place, Place::Global(addr) if addr >= base && addr < base + stride)
            });
            if foreign_const || foreign_global {
                continue;
            }

            // If an element-base argument feeds `strncpy`/`strcpy`/`memcpy`/
            // `memmove` whose return variable already recovered a compatible
            // structure, merge into that structure instead of emitting two.
            let base_args: Vec<ValueId> = cluster
                .iter()
                .filter(|c| c.bits.is_none() && c.const_addr == base)
                .map(|c| c.add_id)
                .collect();
            let merged_struct =
                self.merge_dst_returning_struct(calls, &base_args, &fields, stride, inferred);
            let structure = match merged_struct {
                Some(existing) => existing,
                None => {
                    let idx = inferred.structs.len();
                    inferred.structs.push(StructDef {
                        name: format!("s_{entry:x}_{}", idx + 1),
                        fields,
                        accesses: field_accesses,
                        size: Some(stride),
                    });
                    idx
                }
            };

            let array_idx = inferred.struct_arrays.len();
            inferred.struct_arrays.push(GlobalStructArray {
                base,
                name: sym_name,
                structure,
            });
            for cand in cluster {
                let offset = cand.const_addr - base;
                let field = cand.bits.is_some() || offset > 0;
                inferred.struct_array_at.insert(
                    cand.add_id,
                    StructArrayRef {
                        array: array_idx,
                        index: cand.index_expr,
                        offset,
                        field,
                    },
                );
                if let (Some(var), Some(bits)) = (cand.field_ptr_var, cand.bits)
                    && inferred.vars.get(var as usize).copied().flatten().is_none()
                {
                    inferred.vars[var as usize] = Some(Decl::Pointer(bits));
                }
                if let Some((var_val, unscaled_rhs)) = cand.scaled_var {
                    inferred.unscaled_vars.insert(var_val, unscaled_rhs);
                }
            }
        }
    }

    /// When a global struct array's element address (`&arr[i]`) is passed as
    /// argument 0 to a C memory/string copy that returns its first argument
    /// (`strncpy`, `strcpy`, `memcpy`, `memmove`), and the returned variable
    /// already recovered a compatible structure, merge the array's fields and
    /// stride into that structure and return its index.
    fn merge_dst_returning_struct(
        &self,
        calls: &CallTable,
        base_args: &[ValueId],
        fields: &[StructField],
        stride: u64,
        inferred: &mut Inferred,
    ) -> Option<usize> {
        if base_args.is_empty() {
            return None;
        }
        for (ix, v) in self.function.values.iter().enumerate() {
            let Op::CallResult {
                call: call_val,
                loc: RetLoc::Integer(_),
            } = v.op
            else {
                continue;
            };
            let Some(call) = calls.of_value(call_val) else {
                continue;
            };
            let Some(name) = call.name.as_deref() else {
                continue;
            };
            let bare = name.strip_prefix('_').unwrap_or(name);
            let bare = bare.split('@').next().unwrap_or(bare);
            if !matches!(bare, "strncpy" | "strcpy" | "memcpy" | "memmove") {
                continue;
            }
            if !call
                .args
                .first()
                .is_some_and(|arg| base_args.contains(&arg.value))
            {
                continue;
            }
            let Some(var) = self.tree.var(ix as ValueId) else {
                continue;
            };
            let Some(Decl::Struct(idx)) = inferred.vars.get(var as usize).copied().flatten() else {
                continue;
            };
            let existing_idx = usize::from(idx);
            let Some(existing) = inferred.structs.get_mut(existing_idx) else {
                continue;
            };
            if existing.size.is_some_and(|s| s != stride) {
                continue;
            }
            // Merge fields without conflicts or overlaps.
            let mut merged: BTreeMap<u64, StructField> = existing
                .fields
                .iter()
                .copied()
                .map(|f| (f.offset, f))
                .collect();
            let mut ok = true;
            for &field in fields {
                match merged.get(&field.offset) {
                    Some(known) if known.bits == field.bits => {}
                    Some(_) => {
                        ok = false;
                        break;
                    }
                    None => {
                        merged.insert(field.offset, field);
                    }
                }
            }
            if !ok || merged.len() > MAX_FIELDS {
                continue;
            }
            let mut end = 0u64;
            let mut max_align = 1u64;
            let mut out = Vec::with_capacity(merged.len());
            for (_, field) in merged {
                if field.offset < end {
                    ok = false;
                    break;
                }
                let bytes = u64::from(field.bits / 8);
                end = field.offset + bytes;
                max_align = max_align.max(bytes);
                out.push(field);
            }
            if ok && end <= stride && stride.is_multiple_of(max_align) {
                existing.fields = out;
                existing.size = Some(stride);
                return Some(existing_idx);
            }
        }
        None
    }

    /// The field-types layer: recover nested structure pointers loaded inline
    /// (or into single-source untyped variables) from 64-bit fields of
    /// recovered structures (`rdx->field_30->field_10`), up to two levels.
    pub(super) fn nested_field_structs(
        &self,
        entry: u64,
        typed: &impl Fn(VarIx) -> bool,
        inferred: &mut Inferred,
    ) {
        let function = self.function;
        let mut var_members: Vec<Vec<ValueId>> = vec![Vec::new(); self.tree.vars.len()];
        for (ix, _) in function.values.iter().enumerate() {
            let id = ix as ValueId;
            if let Some(var) = self.tree.var(id)
                && let Some(slot) = var_members.get_mut(var as usize)
            {
                slot.push(id);
            }
        }
        let empty_nodes: HashMap<ValueId, usize> = HashMap::default();
        for _ in 0..2 {
            let mut changed = false;
            let mut candidates: Vec<(usize, usize, u64)> = Vec::new();
            for (sidx, structure) in inferred.structs.iter().enumerate() {
                for (fidx, field) in structure.fields.iter().enumerate() {
                    if field.bits == 64 && field.pointee.is_none() && field.typed_pointee.is_none()
                    {
                        candidates.push((sidx, fidx, field.offset));
                    }
                }
            }
            if candidates.is_empty() {
                break;
            }
            let cand_set: HashSet<(usize, u64)> =
                candidates.iter().map(|&(s, _, o)| (s, o)).collect();
            let mut loads_by_field: HashMap<(usize, u64), Vec<ValueId>> = HashMap::default();
            let mut stores_by_field: HashMap<(usize, u64), Vec<ValueId>> = HashMap::default();
            for (ix, value) in function.values.iter().enumerate() {
                let id = ix as ValueId;
                match value.op {
                    Op::Load { addr, .. } if value.bits == 64 => {
                        if let Some(&(_, sidx, off)) = inferred.fields.get(&addr)
                            && cand_set.contains(&(sidx, off))
                        {
                            loads_by_field.entry((sidx, off)).or_default().push(id);
                        }
                    }
                    Op::Store { addr, v, .. } if function.value(v).bits == 64 => {
                        if let Some(&(_, sidx, off)) = inferred.fields.get(&addr)
                            && cand_set.contains(&(sidx, off))
                        {
                            stores_by_field.entry((sidx, off)).or_default().push(v);
                        }
                    }
                    _ => {}
                }
            }
            for (sidx, fidx, off) in candidates {
                if inferred.structs.len() >= MAX_STRUCTS {
                    break;
                }
                let Some(field_loads) = loads_by_field.get(&(sidx, off)) else {
                    continue;
                };
                if field_loads.is_empty() {
                    continue;
                }
                let load_set: HashSet<ValueId> = field_loads.iter().copied().collect();
                let mut costs = stores_by_field.get(&(sidx, off)).map_or(0, |stores| {
                    stores
                        .iter()
                        .filter(|&&v| self.constant(v) != Some(0))
                        .count()
                });
                let mut whole_costs = 0usize;
                let mut refused = false;
                let mut promoted_vars: Vec<VarIx> = Vec::new();
                let mut checked_vars: HashSet<VarIx> = HashSet::default();
                let mut roots: Vec<(ValueId, Option<VarIx>)> = Vec::new();
                for &load_id in field_loads {
                    match self.tree.var(load_id) {
                        None => roots.push((load_id, None)),
                        Some(var) => {
                            if typed(var)
                                || matches!(
                                    inferred.vars.get(var as usize).copied().flatten(),
                                    Some(Decl::Pointer(_) | Decl::Struct(_))
                                )
                            {
                                refused = true;
                                break;
                            }
                            if checked_vars.insert(var) {
                                let info = self.tree.vars[var as usize];
                                let members = &var_members[var as usize];
                                let single_source = info.class == Class::Int
                                    && info.bits == 64
                                    && inferred.vars.get(var as usize).copied().flatten().is_none()
                                    && !members.is_empty()
                                    && members.iter().all(|&m| {
                                        load_set.contains(&m)
                                            || matches!(
                                                &function.value(m).op,
                                                Op::Phi { inputs, .. }
                                                    if inputs.iter().all(|&(_, input)| {
                                                        self.constant(input) == Some(0)
                                                            || self.tree.var(input) == Some(var)
                                                    })
                                            )
                                    });
                                if single_source {
                                    promoted_vars.push(var);
                                    for &m in members {
                                        roots.push((m, Some(var)));
                                    }
                                } else {
                                    costs += 1;
                                }
                            } else if !promoted_vars.contains(&var) {
                                costs += 1;
                            }
                        }
                    }
                }
                if refused || roots.is_empty() {
                    continue;
                }
                let mut accesses: Vec<Access> = Vec::new();
                let mut arg_steps: Vec<(ValueId, ValueId, i64)> = Vec::new();
                for (root_val, root_var) in roots {
                    for &user in self.printed.of(root_val) {
                        let reader = match user {
                            User::Argument => continue,
                            User::Whole(_) => {
                                costs += 1;
                                whole_costs += 1;
                                continue;
                            }
                            User::Value(reader) => reader,
                        };
                        if let Some(bits) = self.field_width(reader, root_val) {
                            if inferred.fields.contains_key(&root_val)
                                || inferred.steps.contains_key(&root_val)
                            {
                                refused = true;
                                break;
                            }
                            accesses.push(Access {
                                offset: 0,
                                bits,
                                address: root_val,
                                base: root_val,
                                access: reader,
                            });
                            continue;
                        }
                        match &function.value(reader).op {
                            Op::Cmp {
                                pred: Pred::Eq | Pred::Ne,
                                a,
                                b,
                            } if self.constant(if *a == root_val { *b } else { *a }) == Some(0) => {
                            }
                            Op::Call(_) => {
                                if !self.passes(reader, root_val) {
                                    refused = true;
                                    break;
                                }
                            }
                            Op::Phi { .. } => {
                                if (root_var.is_some() && self.tree.var(reader) == root_var)
                                    || self.unprinted_join(reader, 0)
                                {
                                } else if let Some(other_var) = self.tree.var(reader)
                                    && !typed(other_var)
                                    && inferred
                                        .vars
                                        .get(other_var as usize)
                                        .copied()
                                        .flatten()
                                        .is_none()
                                {
                                    costs += 1;
                                    if self.returned_only(reader) {
                                        whole_costs += 1;
                                    }
                                } else {
                                    refused = true;
                                    break;
                                }
                            }
                            Op::Bin(..) => {
                                if self.tree.var(reader).is_some()
                                    || inferred.fields.contains_key(&reader)
                                    || inferred.steps.contains_key(&reader)
                                {
                                    refused = true;
                                    break;
                                }
                                let Some(Stepped::Bytes(offset)) =
                                    self.step_of(reader, root_val, &empty_nodes)
                                else {
                                    refused = true;
                                    break;
                                };
                                let readers = self.printed.of(reader);
                                if readers.is_empty() {
                                    refused = true;
                                    break;
                                }
                                let mut step_arg = false;
                                for &next in readers {
                                    match next {
                                        User::Value(access) => {
                                            match self.field_width(access, reader) {
                                                Some(bits) => accesses.push(Access {
                                                    offset,
                                                    bits,
                                                    address: reader,
                                                    base: root_val,
                                                    access,
                                                }),
                                                None if matches!(
                                                    function.value(access).op,
                                                    Op::Call(_)
                                                ) && self.passes(access, reader) =>
                                                {
                                                    step_arg = true;
                                                }
                                                None => {
                                                    refused = true;
                                                    break;
                                                }
                                            }
                                        }
                                        User::Argument => step_arg = true,
                                        _ => {
                                            refused = true;
                                            break;
                                        }
                                    }
                                }
                                if refused {
                                    break;
                                }
                                if step_arg {
                                    arg_steps.push((reader, root_val, offset));
                                }
                            }
                            _ => costs += 1,
                        }
                    }
                    if refused {
                        break;
                    }
                }
                if refused || accesses.is_empty() {
                    continue;
                }
                let Ok((fields, skipped_128)) = self.layout(&accesses, &[], &[], false) else {
                    continue;
                };
                if skipped_128 > 0 {
                    accesses.retain(|a| {
                        a.bits <= 64
                            || fields
                                .iter()
                                .any(|f| f.offset == a.offset as u64 && f.bits == a.bits)
                    });
                    costs += skipped_128;
                }
                let mut resolved_arg_addrs = Vec::new();
                for &(step_val, base, offset) in &arg_steps {
                    if offset >= 0 && fields.iter().any(|f| f.offset == offset as u64) {
                        resolved_arg_addrs.push((step_val, base, offset as u64));
                    } else {
                        costs += 1;
                    }
                }
                let saved = accesses.len();
                let worthwhile =
                    saved > costs || (saved >= costs && saved >= 1 && costs == whole_costs);
                if !worthwhile {
                    continue;
                }
                let new_idx = inferred.structs.len();
                let Ok(new_u16) = u16::try_from(new_idx) else {
                    break;
                };
                inferred.structs.push(StructDef {
                    name: format!("s_{entry:x}_{}", new_idx + 1),
                    fields,
                    accesses: saved,
                    size: None,
                });
                inferred.structs[sidx].fields[fidx].pointee = Some(new_u16);
                for access in accesses {
                    inferred
                        .fields
                        .insert(access.address, (access.base, new_idx, access.offset as u64));
                    inferred.pointer_loads.remove(&access.access);
                }
                for (step_val, base, offset) in resolved_arg_addrs {
                    inferred
                        .field_addrs
                        .insert(step_val, (base, new_idx, offset));
                }
                for var in promoted_vars {
                    inferred.vars[var as usize] = Some(Decl::Struct(new_u16));
                }
                changed = true;
            }
            if !changed {
                break;
            }
        }
    }

    /// The field-types layer: type 64-bit struct fields whose every load and
    /// store uses them as a typed scalar pointer `uintN_t *` (either via a
    /// `Decl::Pointer(N)` variable or direct inline dereferences `*p->field_k`).
    pub(super) fn typed_pointer_fields(
        &self,
        typed: &impl Fn(VarIx) -> bool,
        inferred: &mut Inferred,
    ) {
        let function = self.function;
        let mut candidates: Vec<(usize, usize, u64)> = Vec::new();
        for (sidx, structure) in inferred.structs.iter().enumerate() {
            for (fidx, field) in structure.fields.iter().enumerate() {
                if field.bits == 64 && field.pointee.is_none() && field.typed_pointee.is_none() {
                    candidates.push((sidx, fidx, field.offset));
                }
            }
        }
        if candidates.is_empty() {
            return;
        }
        let cand_set: HashSet<(usize, u64)> = candidates.iter().map(|&(s, _, o)| (s, o)).collect();
        let mut accesses_by_field: HashMap<(usize, u64), Vec<ValueId>> = HashMap::default();
        for (ix, value) in function.values.iter().enumerate() {
            let id = ix as ValueId;
            let (addr, bits) = match value.op {
                Op::Load { addr, .. } => (addr, value.bits),
                Op::Store { addr, v, .. } => (addr, function.value(v).bits),
                _ => continue,
            };
            if bits != 64 {
                continue;
            }
            if let Some(&(_, sidx, off)) = inferred.fields.get(&addr)
                && cand_set.contains(&(sidx, off))
            {
                accesses_by_field.entry((sidx, off)).or_default().push(id);
            }
        }
        for (sidx, fidx, off) in candidates {
            let Some(field_accesses) = accesses_by_field.get(&(sidx, off)) else {
                continue;
            };
            let mut width: Option<u16> = None;
            let mut ok = true;
            let mut loads = 0usize;
            let mut witness = false;
            for &access_id in field_accesses {
                match function.value(access_id).op {
                    Op::Load { .. } => {
                        loads += 1;
                        match self.tree.var(access_id) {
                            Some(var) => {
                                if typed(var) {
                                    ok = false;
                                    break;
                                }
                                match inferred.vars.get(var as usize).copied().flatten() {
                                    Some(Decl::Pointer(w))
                                        if matches!(w, 8 | 16 | 32 | 64)
                                            && width.is_none_or(|known| known == w) =>
                                    {
                                        width = Some(w);
                                        witness = true;
                                    }
                                    _ => {
                                        ok = false;
                                        break;
                                    }
                                }
                            }
                            None => {
                                let readers = self.printed.of(access_id);
                                if readers.is_empty() {
                                    ok = false;
                                    break;
                                }
                                for &user in readers {
                                    match user {
                                        User::Argument => {}
                                        User::Whole(_) => {
                                            ok = false;
                                            break;
                                        }
                                        User::Value(reader) => {
                                            if let Some(w) = self.access_width(reader, access_id) {
                                                let val_class = match function.value(reader).op {
                                                    Op::Load { .. } => function.value(reader).class,
                                                    Op::Store { v, .. } => function.value(v).class,
                                                    _ => Class::Flags,
                                                };
                                                if matches!(w, 8 | 16 | 32 | 64)
                                                    && val_class == Class::Int
                                                    && !inferred.pointer_loads.contains_key(&reader)
                                                    && !inferred.fields.contains_key(&access_id)
                                                    && !inferred.steps.contains_key(&access_id)
                                                    && width.is_none_or(|known| known == w)
                                                {
                                                    width = Some(w);
                                                    witness = true;
                                                } else {
                                                    ok = false;
                                                    break;
                                                }
                                            } else if matches!(
                                                function.value(reader).op,
                                                Op::Cmp {
                                                    pred: Pred::Eq | Pred::Ne,
                                                    a,
                                                    b,
                                                } if self.constant(if a == access_id { b } else { a })
                                                    == Some(0)
                                            ) || (matches!(
                                                function.value(reader).op,
                                                Op::Call(_)
                                            ) && self.passes(reader, access_id))
                                                || (matches!(
                                                    function.value(reader).op,
                                                    Op::Phi { .. }
                                                ) && self.unprinted_join(reader, 0))
                                            {
                                            } else {
                                                ok = false;
                                                break;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Op::Store { v, .. } if self.constant(v) == Some(0) => {}
                    Op::Store { v, .. } => {
                        let decl = match self.tree.var(v) {
                            Some(var) if !typed(var) => {
                                inferred.vars.get(var as usize).copied().flatten()
                            }
                            None => match function.value(v).op {
                                Op::LiveIn(reg) => inferred.params.get(&reg).copied(),
                                _ => None,
                            },
                            _ => None,
                        };
                        match decl {
                            Some(Decl::Pointer(w))
                                if matches!(w, 8 | 16 | 32 | 64)
                                    && width.is_none_or(|known| known == w) =>
                            {
                                width = Some(w);
                            }
                            _ => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    _ => {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    break;
                }
            }
            if ok
                && loads > 0
                && witness
                && let Some(w) = width
            {
                inferred.structs[sidx].fields[fidx].typed_pointee = Some(w);
            }
        }
    }
}

impl Inferred {
    /// The structure field an access of `bits` at `address` reads or
    /// writes: the pointer it is relative to, the structure and the field.
    pub fn struct_field(
        &self,
        address: ValueId,
        bits: u16,
    ) -> Option<(ValueId, usize, StructField)> {
        let &(base, index, offset) = self.fields.get(&address)?;
        let structure = self.structs.get(index)?;
        let field = structure
            .fields
            .iter()
            .find(|field| field.offset == offset && field.bits == bits)?;
        Some((base, index, *field))
    }

    /// The field-types layer: the field whose address `value` computes
    /// (`&base->field_<offset>`): the base pointer, the structure and the field.
    pub fn field_addr(&self, value: ValueId) -> Option<(ValueId, usize, StructField)> {
        let &(base, index, offset) = self.field_addrs.get(&value)?;
        let structure = self.structs.get(index)?;
        let field = structure
            .fields
            .iter()
            .find(|field| field.offset == offset)?;
        Some((base, index, *field))
    }

    /// The structure of a declaration, if it is one.
    pub fn structure(&self, decl: Decl) -> Option<&StructDef> {
        match decl {
            Decl::Struct(index) => self.structs.get(index as usize),
            _ => None,
        }
    }

    /// How a declaration is spelled: `struct s_1400010a0_1 *` for a pointer
    /// to a recovered structure.
    pub fn spelling(&self, decl: Decl) -> String {
        match self.structure(decl) {
            Some(structure) => format!("struct {} *", structure.name),
            None => decl.spelling(),
        }
    }

    /// The definition lines of a structure.
    pub fn definition(&self, structure: &StructDef) -> Vec<String> {
        structure.definition(&self.structs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_definition_pads_to_every_field_and_names_pointer_fields() {
        let node = StructDef {
            name: "s_1000_1".to_owned(),
            fields: vec![
                StructField {
                    offset: 0,
                    bits: 64,
                    pointee: Some(0),
                    typed_pointee: None,
                },
                StructField {
                    offset: 0xc,
                    bits: 32,
                    pointee: None,
                    typed_pointee: None,
                },
                StructField {
                    offset: 0x20,
                    bits: 8,
                    pointee: None,
                    typed_pointee: None,
                },
            ],
            accesses: 3,
            size: None,
        };
        let all = [node.clone()];
        assert_eq!(
            node.definition(&all),
            [
                "struct s_1000_1 {",
                "    struct s_1000_1 *field_0;",
                "    uint8_t pad_8[4];",
                "    uint32_t field_c;",
                "    uint8_t pad_10[0x10];",
                "    uint8_t field_20;",
                "};",
            ]
        );
    }
}
