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

use std::collections::{BTreeMap, HashMap};

use super::{Decl, Inferred, Owner, Pass, Stepped, User, find};
use crate::decompile::hir::{Class, Op, Pred, RetLoc, ValueId};

/// Structures per function.
pub const MAX_STRUCTS: usize = 32;
/// Fields per structure.
pub const MAX_FIELDS: usize = 64;
/// The end of the highest field (exclusive).
const MAX_OFFSET: i64 = 0x10000;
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
    /// The bytes of a frame object declared with the structure (the
    /// use-types layer, `inferred_types/frame.rs`): the definition is
    /// padded to exactly that size. 0 for a structure only pointed to,
    /// whose size nothing states.
    pub size: u64,
}

/// A field: an integer of `bits` at `offset` bytes, or a pointer to the
/// structure `pointee` (64 bits).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StructField {
    pub offset: u64,
    pub bits: u16,
    pub pointee: Option<u16>,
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
            field.offset % align != 0 || self.size % align != 0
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
        if self.size > at {
            lines.push(format!(
                "    uint8_t pad_{:x}[{}];",
                at,
                size_literal(self.size - at)
            ));
        }
        lines.push("};".to_owned());
        lines
    }
}

/// A field's type as a declaration spells it before the name.
fn field_type(field: &StructField, all: &[StructDef]) -> String {
    match field.pointee.and_then(|index| all.get(usize::from(index))) {
        Some(pointee) => format!("struct {} *", pointee.name),
        // Only x87 code has numbers of this size.
        None if field.bits == 80 => "long double ".to_owned(),
        None => format!("uint{}_t ", field.bits),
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
    evidence: Evidence,
}

impl Pass<'_> {
    /// Whether the join `phi` is printed nowhere: no variable holds it and
    /// nothing the text prints reads it, or only further such joins.
    fn unprinted_join(&self, phi: ValueId, depth: usize) -> bool {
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

    /// The width of an integer load or store of 8 to 64 bits at `address`
    /// by `access`.
    fn field_width(&self, access: ValueId, address: ValueId) -> Option<u16> {
        let width = self.access_width(access, address)?;
        let value = match self.function.value(access).op {
            Op::Load { .. } => self.function.value(access),
            Op::Store { v, .. } => self.function.value(v),
            _ => return None,
        };
        (value.class == Class::Int && matches!(width, 8 | 16 | 32 | 64)).then_some(width)
    }

    /// What one node's members say about a structure pointer.
    fn struct_evidence(
        &self,
        owner: Owner,
        values: &[ValueId],
        index: usize,
        node_of: &super::IdMap<ValueId, usize>,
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
                    // A step of another node is pointer arithmetic.
                    Op::Bin(_, a, b) if node_of.contains_key(a) || node_of.contains_key(b) => {
                        ev.refuse("assigned a step of another pointer");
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
                        ev.costs += 1;
                        ev.stores.push(reader);
                    }
                    Op::Bin(..) => {
                        let step = self.step_of(reader, member, node_of);
                        let Some(Stepped::Bytes(offset)) = step else {
                            ev.refuse("in arithmetic other than a constant step");
                            continue;
                        };
                        if node_of.contains_key(&reader) || self.tree.var(reader).is_some() {
                            ev.refuse("a step kept in a variable");
                            continue;
                        }
                        // Every reader of the step is the address of an
                        // access: a field.
                        let readers = self.printed.of(reader);
                        if readers.is_empty() {
                            ev.refuse("a step nothing reads");
                        }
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
                                    None => ev.refuse("a step read other than as an address"),
                                },
                                _ => ev.refuse("a step passed on whole"),
                            }
                        }
                    }
                    // Any other read takes the pointer as an integer.
                    _ => ev.costs += 1,
                }
            }
        }
        ev
    }

    /// The layout of a group's accesses, or why there is none.
    fn layout(accesses: &[Access]) -> Result<Vec<StructField>, &'static str> {
        let mut layout: BTreeMap<i64, u16> = BTreeMap::new();
        for access in accesses {
            let bytes = i64::from(access.bits / 8);
            if access.offset < 0 || access.offset + bytes > MAX_OFFSET || access.offset % bytes != 0
            {
                return Err("an offset out of range or not a multiple of its width");
            }
            if layout
                .insert(access.offset, access.bits)
                .is_some_and(|bits| bits != access.bits)
            {
                return Err("two widths at one offset");
            }
        }
        if layout.len() < 2 {
            return Err("fewer than two offsets");
        }
        if layout.len() > MAX_FIELDS {
            return Err("too many fields");
        }
        let mut end = 0i64;
        let mut fields = Vec::new();
        for (&offset, &bits) in &layout {
            if offset < end {
                return Err("fields overlap");
            }
            end = offset + i64::from(bits / 8);
            fields.push(StructField {
                offset: offset as u64,
                bits,
                pointee: None,
            });
        }
        Ok(fields)
    }

    /// The groups of `nodes` printed as pointers to structures; their
    /// structures, field addresses and declarations go to `inferred`. The
    /// owners typed are returned so the pointer rule skips them.
    pub(super) fn structs(
        &self,
        nodes: &[(Owner, Vec<ValueId>)],
        entry: u64,
        joins: &super::globals::GlobalJoins,
        inferred: &mut Inferred,
    ) -> Vec<(Owner, usize)> {
        let function = self.function;
        let mut node_of: super::IdMap<ValueId, usize> = Default::default();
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
                self.struct_evidence(*owner, values, index, &node_of, &mut links)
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
        let mut groups: super::IdMap<usize, Evidence> = Default::default();
        for (index, ev) in evidence.into_iter().enumerate() {
            let root = find(&mut parent, index);
            if !roots.contains(&root) {
                roots.push(root);
            }
            let group = groups.entry(root).or_default();
            group.accesses.extend(ev.accesses);
            group.loads.extend(ev.loads);
            group.stores.extend(ev.stores);
            group.costs += ev
                .costs
                .saturating_sub(joins.credits.get(index).copied().unwrap_or(0));
            group.refused = group.refused.or(ev.refused);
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
            let Some(group) = groups.remove(&root) else {
                continue;
            };
            let laid = match group.refused {
                Some(reason) => Err(reason),
                None => Self::layout(&group.accesses),
            };
            match laid {
                Ok(fields) => candidates.push(Candidate {
                    root,
                    fields,
                    evidence: group,
                }),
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
        let mut field_of: super::IdMap<ValueId, (usize, i64)> = Default::default();
        for (index, candidate) in candidates.iter().enumerate() {
            for access in &candidate.evidence.accesses {
                field_of.insert(access.address, (index, access.offset));
            }
        }
        // Which candidates are structure pointers, and which 64-bit fields
        // point to one: each pointer field may save a candidate the casts
        // of its loads and stores.
        let mut alive = vec![true; candidates.len()];
        let mut pointees: HashMap<(usize, i64), usize> = HashMap::new();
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
                if ev.accesses.len() + saved <= ev.costs {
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
            inferred.structs.push(StructDef {
                name: format!("s_{entry:x}_{}", structure + 1),
                fields,
                accesses: candidate.evidence.accesses.len(),
                size: 0,
            });
            for access in &candidate.evidence.accesses {
                inferred.fields.insert(
                    access.address,
                    (access.base, structure, access.offset as u64),
                );
            }
        }
        let mut typed: Vec<(Owner, usize)> = Vec::new();
        for (index, (owner, _)) in nodes.iter().enumerate() {
            let root = find(&mut parent, index);
            if let Some(&candidate) = candidate_of.get(&root)
                && let Some(structure) = number[candidate]
            {
                typed.push((*owner, structure));
            }
        }
        typed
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
                },
                StructField {
                    offset: 0xc,
                    bits: 32,
                    pointee: None,
                },
                StructField {
                    offset: 0x20,
                    bits: 8,
                    pointee: None,
                },
            ],
            accesses: 3,
            size: 0,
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
