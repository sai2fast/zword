//! The typing half of the cast-types layer for named frame slots and
//! globals (`PassSet::CAST_TYPES`): a 64-bit slot that only ever holds one
//! inferred pointer type is declared with it, so its stores and loads need
//! no conversion (`g_6b918 = v1;` for `g_6b918 = (uint64_t)v1;`).

use super::*;

/// What the accesses of one slot say about its type.
#[derive(Default)]
struct SlotUse {
    /// The pointer declaration every value it holds has.
    decl: Option<Decl>,
    /// Its loads.
    loads: Vec<ValueId>,
    /// An access the declaration could not print without a cast.
    refused: bool,
}

impl SlotUse {
    fn join(&mut self, decl: Decl) {
        match self.decl {
            None => self.decl = Some(decl),
            Some(known) if known == decl => {}
            Some(_) => self.refused = true,
        }
    }
}

impl Pass<'_> {
    /// The cast-types layer: a named 64-bit frame slot or global, never
    /// passed by address, every store to which writes a variable of one
    /// pointer declaration (a typed pointer or a pointer to a recovered
    /// structure) or 0, and every load of which is given to a variable of
    /// that declaration or compared with 0, is declared that pointer. A
    /// typed pointer's loads must be loads of its value as the pointer
    /// rule records them.
    pub(super) fn pointer_slots(&self, inferred: &mut Inferred) {
        let function = self.function;
        let decl_of = |var: VarIx| match inferred.vars.get(var as usize).copied().flatten() {
            Some(decl @ (Decl::Pointer(_) | Decl::Struct(_))) => Some(decl),
            _ => None,
        };
        let null = |id: ValueId| self.constant(id) == Some(0);
        let mut slots: HashMap<usize, SlotUse> = HashMap::default();
        for (index, value) in function.values.iter().enumerate() {
            let id = index as ValueId;
            let (address, stored) = match value.op {
                Op::Load { addr, .. } => (addr, None),
                Op::Store { addr, v, .. } => (addr, Some(v)),
                _ => continue,
            };
            let bits = match stored {
                Some(v) => function.value(v).bits,
                None => value.bits,
            };
            let Some((slot, _)) = inferred.named_access(address, bits) else {
                // Another width at a named address.
                if let Some(&slot) = inferred.named_at.get(&address) {
                    slots.entry(slot).or_default().refused = true;
                }
                continue;
            };
            let entry = slots.entry(slot).or_default();
            match stored {
                Some(v) => {
                    // A variable or a parameter of the declaration.
                    let decl = match (self.tree.var(v), &function.value(v).op) {
                        (Some(var), _) => decl_of(var),
                        (None, &Op::LiveIn(register)) => match inferred.params.get(&register) {
                            Some(&decl @ (Decl::Pointer(_) | Decl::Struct(_))) => Some(decl),
                            _ => None,
                        },
                        _ => None,
                    };
                    match decl {
                        Some(decl) => entry.join(decl),
                        None if self.tree.var(v).is_none() && null(v) => {}
                        None => entry.refused = true,
                    }
                }
                None => {
                    entry.loads.push(id);
                    if let Some(var) = self.tree.var(id) {
                        match decl_of(var) {
                            Some(decl) => entry.join(decl),
                            None => entry.refused = true,
                        }
                        continue;
                    }
                    let users = self.printed.of(id);
                    if users.is_empty() {
                        entry.refused = true;
                    }
                    for &user in users {
                        let User::Value(reader) = user else {
                            entry.refused = true;
                            continue;
                        };
                        match function.value(reader).op {
                            Op::Phi { .. } => match self.tree.var(reader).and_then(decl_of) {
                                Some(decl) => entry.join(decl),
                                None => entry.refused = true,
                            },
                            Op::Cmp {
                                pred: Pred::Eq | Pred::Ne,
                                a,
                                b,
                            } if a != b && null(if a == id { b } else { a }) => {}
                            _ => entry.refused = true,
                        }
                    }
                }
            }
        }
        let mut slots: Vec<(usize, SlotUse)> = slots.into_iter().collect();
        slots.sort_unstable_by_key(|(slot, _)| *slot);
        for (slot, found) in slots {
            let Some(decl) = found.decl.filter(|_| !found.refused) else {
                continue;
            };
            let Some(named) = inferred.named.get(slot) else {
                continue;
            };
            if named.bits != 64
                || named.split
                || named.taken
                || inferred.named_types.contains_key(&slot)
                || inferred.split_at.values().any(|&other| other == slot)
            {
                continue;
            }
            if let Decl::Pointer(width) = decl
                && !found
                    .loads
                    .iter()
                    .all(|load| inferred.pointer_loads.get(load) == Some(&width))
            {
                continue;
            }
            let spelling = inferred.spelling(decl);
            inferred.named_types.insert(slot, spelling);
            inferred.named_decls.insert(slot, decl);
            if let Decl::Pointer(_) = decl {
                inferred.named_pointers.extend(found.loads);
            }
        }
    }
}
