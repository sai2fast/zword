//! Fixed-address globals: the array-types layer's global arrays and the
//! global accesses `Pass::named_memory` names.

use crate::fast_hash::{FastHashMap as HashMap, FastHashSet as HashSet};

use super::super::calls::CallTable;
use super::super::hir::{Class, Op, ValueId};
use super::super::literals::Shape;
use super::{Inferred, Owner, Pass, Place, User};
use crate::ir::BinaryOp;

/// Globals are named from this address up: lower constants are no data.
pub(super) const MIN_GLOBAL: u128 = 0x1000;

impl Pass<'_> {
    /// The array-types layer: arrays at fixed addresses. An address
    /// `C + i * N/8` (N of 16, 32 or 64), where `C` is a constant no symbol
    /// or string names, every reader of the address is a load or store of
    /// N bits at it, and the sum and the scaled index are printed nowhere
    /// else, is element `i` of `extern uintN_t g_C[];`. Every access with
    /// one base must have one width, and no other constant address of the
    /// function may lie within 0x10000 bytes after `C` (the array's extent
    /// is unknown; another object there could be the same memory). A load
    /// of a typed pointer's value keeps its form.
    pub(super) fn global_arrays(&self, calls: &CallTable, inferred: &mut Inferred) {
        const EXTENT: u64 = 0x10000;
        let function = self.function;
        // Every constant at a global address the function uses.
        let mut constants: Vec<u64> = Vec::new();
        for (index, value) in function.values.iter().enumerate() {
            if let Op::Const(constant) = value.op
                && value.bits == 64
            {
                let constant = constant.get();
                // A constant the names layer printed is still another
                // object's address here, as it was before that layer.
                if constant >= MIN_GLOBAL
                    && constant <= u128::from(u64::MAX)
                    && (calls.constants.get(index as ValueId).is_none()
                        || calls.constants.hooked(index as ValueId))
                {
                    constants.push(constant as u64);
                }
            }
        }
        for named in &inferred.named {
            if let Place::Global(address) = named.place {
                constants.push(address);
            }
        }
        constants.sort_unstable();
        constants.dedup();
        // (base, width, address, index) of each candidate access.
        let mut found: Vec<(u64, u16, ValueId, ValueId)> = Vec::new();
        let mut refused: Vec<u64> = Vec::new();
        for (index, value) in function.values.iter().enumerate() {
            let id = index as ValueId;
            let Op::Bin(BinaryOp::Add, a, b) = value.op else {
                continue;
            };
            if value.bits != 64 || self.tree.var(id).is_some() {
                continue;
            }
            let (base, other) = match (self.constant(a), self.constant(b)) {
                (Some(c), None) => (c as u64, b),
                (None, Some(c)) => (c as u64, a),
                _ => continue,
            };
            let constant_id = if self.constant(a).is_some() { a } else { b };
            // The use-types layer: a data symbol's start is an array's.
            let symbol = calls.constants.get(constant_id).is_some()
                && self.symbols
                && symbol_name(calls, constant_id).is_some();
            if u128::from(base) < MIN_GLOBAL
                || (calls.constants.get(constant_id).is_some() && !symbol)
                || inferred.named_at.contains_key(&id)
            {
                continue;
            }
            let readers = self.printed.of(id);
            let mut widths: Vec<u16> = Vec::new();
            let mut plain = !readers.is_empty();
            for &reader in readers {
                match reader {
                    User::Value(access) => match self.access_width(access, id) {
                        Some(bits)
                            if matches!(bits, 8 | 16 | 32 | 64)
                                && function.value(access).class == Class::Int
                                && !inferred.pointer_loads.contains_key(&access) =>
                        {
                            let stored = match function.value(access).op {
                                Op::Store { v, .. } => function.value(v).class == Class::Int,
                                _ => true,
                            };
                            plain &= stored;
                            widths.push(bits);
                        }
                        _ => plain = false,
                    },
                    _ => plain = false,
                }
            }
            widths.sort_unstable();
            widths.dedup();
            let [bits] = widths[..] else {
                continue;
            };
            if !plain {
                refused.push(base);
                continue;
            }
            // Bytes are left alone: `C + x` may as well be a pointer `x`
            // plus a large offset `C`; a scaled index is an index. Where a
            // data symbol starts at `C` (the use-types layer), `C` is the
            // object and `x` an integer offset into it: a byte array's
            // index is `x` itself (`_Py_ctype_table[v1 * 4]`).
            let element = if symbol && bits == 8 {
                self.integer_index(other, inferred).then_some(other)
            } else {
                self.scaled_index(other)
                    .filter(|&(_, bytes)| bits > 8 && bytes == u64::from(bits / 8))
                    .map(|(index, _)| index)
            };
            match element {
                Some(element) => found.push((base, bits, id, element)),
                None => refused.push(base),
            }
        }
        let mut bases: Vec<(u64, u16)> = Vec::new();
        for &(base, bits, ..) in &found {
            match bases.iter_mut().find(|(known, _)| *known == base) {
                Some((_, known)) if *known != bits => refused.push(base),
                Some(_) => {}
                None => bases.push((base, bits)),
            }
        }
        bases.retain(|&(base, _)| {
            !refused.contains(&base)
                && !constants
                    .iter()
                    .any(|&other| other > base && other - base < EXTENT)
        });
        bases.sort_unstable();
        for &(base, bits, address, element) in &found {
            if let Some(index) = bases.iter().position(|&(known, _)| known == base) {
                debug_assert_eq!(bases[index].1, bits);
                inferred.array_at.insert(address, (index, element));
            }
        }
        inferred.global_arrays = bases;
        if self.symbols {
            for &(base, _, address, _) in &found {
                if !inferred
                    .global_arrays
                    .iter()
                    .any(|&(known, _)| known == base)
                {
                    continue;
                }
                let Op::Bin(_, a, b) = function.value(address).op else {
                    continue;
                };
                let constant_id = if self.constant(a).is_some() { a } else { b };
                if let Some(name) = symbol_name(calls, constant_id) {
                    inferred.symbols.insert(base, name);
                }
            }
        }
    }

    /// Whether `id`, added to a data symbol's start, prints as an integer
    /// index: no variable or parameter the layer declares a pointer.
    fn integer_index(&self, id: ValueId, inferred: &Inferred) -> bool {
        let value = self.function.value(id);
        if value.class != Class::Int || value.bits != 64 {
            return false;
        }
        let pointer = |decl: Option<super::Decl>| {
            matches!(
                decl,
                Some(super::Decl::Pointer(_) | super::Decl::Struct(_) | super::Decl::String)
            )
        };
        match (self.tree.var(id), &value.op) {
            (Some(var), _) => !pointer(inferred.var(var)),
            (None, Op::LiveIn(register)) => !pointer(inferred.param(*register)),
            _ => true,
        }
    }

    /// The loads and stores at a constant address no symbol names, of a
    /// standard width, for `Pass::named_memory`: (place, width, address
    /// value) of each.
    pub(super) fn global_accesses(
        &self,
        calls: &CallTable,
        accesses: &mut Vec<(Place, u16, ValueId)>,
    ) {
        let function = self.function;
        let symbols = self.symbol_globals(calls);
        for block in &function.blocks {
            for &id in block.phis.iter().chain(&block.body) {
                let value = function.value(id);
                let (address, bits) = match value.op {
                    Op::Load { addr, .. } => (addr, value.bits),
                    Op::Store { addr, v, .. } => (addr, function.value(v).bits),
                    _ => continue,
                };
                if !matches!(bits, 8 | 16 | 32 | 64) {
                    continue;
                }
                if let Op::Const(constant) = function.value(address).op
                    && self.tree.var(address).is_none()
                    && (calls.constants.get(address).is_none()
                        || symbols.contains(&constant.get())
                        // The field-types layer: a data symbol that starts
                        // exactly at the address names the global.
                        || (self.fields
                            && calls
                                .constants
                                .symbol(address)
                                .is_some_and(|(start, _)| u128::from(start) == constant.get())))
                {
                    let constant = constant.get();
                    if constant >= MIN_GLOBAL && constant <= u128::from(u64::MAX) {
                        accesses.push((Place::Global(constant as u64), bits, address));
                    }
                }
            }
        }
    }

    /// The use-types layer: the pointer candidates a global joins. A global
    /// at a constant address no symbol names, every access to which is a
    /// 64-bit integer load kept in a candidate variable or a 64-bit store
    /// of a candidate or of 0, with at least one of each, holds the values
    /// of one pointer: a list's tail (`g_6b918 = v1; ... v6 = g_6b918`).
    /// Its loads and stores join their candidates into one group for the
    /// struct-types layer, and their casts are credited back to the nodes
    /// that paid for them, since the cast-types layer then declares the
    /// global that group's pointer (`pointer_slots`) and they print none.
    pub(super) fn global_joins(
        &self,
        calls: &CallTable,
        nodes: &[(Owner, Vec<ValueId>)],
    ) -> GlobalJoins {
        let function = self.function;
        let mut joins = GlobalJoins {
            links: Vec::new(),
            credits: vec![0; nodes.len()],
        };
        let mut node_of: super::IdMap<ValueId, usize> = Default::default();
        for (index, (_, values)) in nodes.iter().enumerate() {
            for &value in values {
                node_of.insert(value, index);
            }
        }
        // Each constant address: the nodes its loads give and its stores
        // take, or None once an access disqualifies it.
        #[allow(clippy::type_complexity)]
        let mut found: Vec<(u64, Option<(Vec<usize>, Vec<usize>)>)> = Vec::new();
        let mut slot_of: HashMap<u64, usize> = HashMap::default();
        // Every constant address accessed, for the overlap check.
        let mut addresses: Vec<u64> = Vec::new();
        for (index, value) in function.values.iter().enumerate() {
            let id = index as ValueId;
            let (address, stored) = match value.op {
                Op::Load { addr, .. } => (addr, None),
                Op::Store { addr, v, .. } => (addr, Some(v)),
                _ => continue,
            };
            let Op::Const(constant) = function.value(address).op else {
                continue;
            };
            let constant = constant.get();
            if constant < MIN_GLOBAL || constant > u128::from(u64::MAX) {
                continue;
            }
            let constant = constant as u64;
            addresses.push(constant);
            let slot = *slot_of.entry(constant).or_insert_with(|| {
                found.push((constant, Some((Vec::new(), Vec::new()))));
                found.len() - 1
            });
            let named = self.tree.var(address).is_none() && calls.constants.get(address).is_none();
            let Some((loads, stores)) = found[slot].1.as_mut() else {
                continue;
            };
            let ok = named
                && match stored {
                    None => {
                        value.bits == 64
                            && value.class == Class::Int
                            && match node_of.get(&id) {
                                Some(&node) => {
                                    loads.push(node);
                                    true
                                }
                                None => false,
                            }
                    }
                    Some(v) => {
                        let stored = function.value(v);
                        stored.bits == 64
                            && stored.class == Class::Int
                            && match node_of.get(&v) {
                                Some(&node) => {
                                    stores.push(node);
                                    true
                                }
                                None => self.tree.var(v).is_none() && self.constant(v) == Some(0),
                            }
                    }
                };
            if !ok {
                found[slot].1 = None;
            }
        }
        addresses.sort_unstable();
        addresses.dedup();
        for (constant, uses) in found {
            let Some((loads, stores)) = uses else {
                continue;
            };
            if loads.is_empty() || stores.is_empty() {
                continue;
            }
            // No other access of the function may reach into its bytes, or
            // start within the 8 bytes before them.
            let after = addresses.partition_point(|&other| other <= constant);
            let before = addresses.partition_point(|&other| other < constant);
            let overlapped = addresses
                .get(after)
                .is_some_and(|&other| other - constant < 8)
                || before
                    .checked_sub(1)
                    .and_then(|index| addresses.get(index))
                    .is_some_and(|&other| constant - other < 8);
            if overlapped {
                continue;
            }
            let first = loads[0];
            for &node in loads.iter().chain(&stores) {
                joins.credits[node] += 1;
                if node != first {
                    joins.links.push((first, node));
                }
            }
        }
        joins
    }
}

impl Pass<'_> {
    /// The use-types layer: the constant addresses of the data symbols the
    /// literals layer prints as `&name` (or `(uintN_t)&name`) that the text
    /// can name instead: the symbol starts at the address, the function
    /// reads or writes it at least twice (each access printed `*(T *)&name`
    /// costs a cast; the declaration costs one line), and no access of the
    /// function is inside the symbol at another address
    /// (`(uint64_t)&name + 8`), which would be the same object.
    fn symbol_globals(&self, calls: &CallTable) -> HashSet<u128> {
        let mut found = HashSet::default();
        // Only a constant the literals layer prints is a symbol's address.
        if !self.symbols || calls.constants.is_empty() {
            return found;
        }
        let function = self.function;
        // Each symbol start accessed: its name and accesses.
        let mut starts: HashMap<u128, (String, usize)> = HashMap::default();
        // The names of symbols accessed inside, at another address.
        let mut inside: HashSet<String> = HashSet::default();
        for value in &function.values {
            let at = match value.op {
                Op::Load { addr, .. } | Op::Store { addr, .. } => addr,
                _ => continue,
            };
            let Op::Const(constant) = function.value(at).op else {
                continue;
            };
            if self.tree.var(at).is_some() {
                continue;
            }
            let Some(shown) = calls.constants.get(at) else {
                continue;
            };
            if let Some(name) = symbol_name(calls, at) {
                starts.entry(constant.get()).or_insert((name, 0)).1 += 1;
            } else if let Some((_, after)) = shown.text.split_once('&')
                && let Some((name, _)) = after.split_once(" +")
            {
                inside.insert(name.to_owned());
            }
        }
        for (constant, (name, count)) in starts {
            if count >= 2 && !inside.contains(&name) {
                found.insert(constant);
            }
        }
        found
    }

    /// The use-types layer: the data symbols of the named globals and of
    /// the arrays (`Inferred::symbols`).
    pub(super) fn symbol_names(&self, calls: &CallTable, inferred: &mut Inferred) {
        if !self.symbols {
            return;
        }
        let function = self.function;
        for (&address, &index) in &inferred.named_at {
            let Place::Global(at) = inferred.named[index].place else {
                continue;
            };
            if !matches!(function.value(address).op, Op::Const(_))
                || calls.constants.get(address).is_none()
            {
                continue;
            }
            if let Some(name) = symbol_name(calls, address) {
                inferred.symbols.insert(at, name);
            }
        }
    }
}

/// The name of the data symbol a constant prints as, when the literals
/// layer prints it as the symbol's start (`&name`, `(uintN_t)&name`).
fn symbol_name(calls: &CallTable, address: ValueId) -> Option<String> {
    if calls.constants.hooked(address) {
        return None;
    }
    let shown = calls.constants.get(address)?;
    if shown.shape != Shape::Name {
        return None;
    }
    let text = shown.text.as_str();
    let rest = match text.strip_prefix('(') {
        Some(cast) => {
            let (_, after) = cast.split_once(")&")?;
            after
        }
        None => text.strip_prefix('&')?,
    };
    let ident = !rest.is_empty()
        && rest.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        && !rest.starts_with(|c: char| c.is_ascii_digit())
        && !rest.starts_with("g_");
    ident.then(|| rest.to_owned())
}

/// The joins of pointer candidates through globals (`Pass::global_joins`):
/// links between node indices, and the casts each node no longer pays.
#[derive(Debug, Clone, Default)]
pub struct GlobalJoins {
    pub links: Vec<(usize, usize)>,
    pub credits: Vec<usize>,
}
