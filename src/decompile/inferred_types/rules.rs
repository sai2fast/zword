//! The rules of the layer: narrow integers, booleans, signed variables
//! and pointers.

use super::IdMap;
use crate::fast_hash::{FastHashMap as HashMap, FastHashSet as HashSet};

use super::super::calls::CallTable;
use super::super::emit::{self, Node, VarIx};
use super::super::hir::{Class, Op, Pred, Terminator, ValueId};
use super::{Inferred, Owner, Pass, Step, Stepped, User, find};
use crate::ir::BinaryOp;

/// Steps of the 0-or-1 search per variable.
const MAX_BOOL_STEPS: usize = 64;

/// What one variable or parameter says about its pointer type.
#[derive(Debug, Default, Clone)]
struct Evidence {
    /// Its accesses at the pointer itself: their widths (bits).
    accesses: Vec<(u16, Stepped)>,
    /// Steps printed in place, with the widths of the accesses at them.
    steps: Vec<(Stepped, Vec<u16>)>,
    /// Reads printed as an integer, with a cast, if it is typed.
    casts: usize,
    /// A use or assignment the text could not print typed.
    refused: bool,
}

impl Pass<'_> {
    /// The width every read of `values` (the members of `var`, or a
    /// parameter's entry values) cuts them to, when it is a standard width
    /// below `bits`.
    pub(super) fn narrow(&self, bits: u16, values: &[ValueId], var: Option<VarIx>) -> Option<u16> {
        if !matches!(bits, 16 | 32 | 64) {
            return None;
        }
        let mut widest = 0u16;
        for &member in values {
            let users = if self.exact {
                self.printed.of(member)
            } else {
                self.users(member)
            };
            for &user in users {
                let User::Value(reader) = user else {
                    return None;
                };
                let value = self.function.value(reader);
                match value.op {
                    // A join into the variable itself.
                    Op::Phi { .. } if var.is_some() && self.tree.var(reader) == var => {}
                    // The exact-casts layer: a join the text gives no
                    // variable is never printed.
                    Op::Phi { .. } if self.exact && self.tree.var(reader).is_none() => {}
                    Op::Extract { lo: 0, v }
                        if v == member && matches!(value.bits, 8 | 16 | 32) =>
                    {
                        widest = widest.max(value.bits);
                    }
                    _ => return None,
                }
            }
        }
        (widest > 0 && widest < bits).then_some(widest)
    }

    /// Whether `var` (`width` bits, or cut to them at every read) reads
    /// better as `int32_t` (`int64_t`): its reads at the width are signed
    /// comparisons and sign extensions (which then need no `(int32_t)`
    /// cast), equalities with a constant, stores of the width and cuts to
    /// fewer bits (which C computes on the same bits), and the first kind
    /// outnumbers none. `printed` reads only the readers the text prints
    /// (a parameter: a return keeps every entry register for the caller,
    /// which the text does not show).
    pub(super) fn signed(&self, var: VarIx, values: &[ValueId], width: u16, printed: bool) -> bool {
        let function = self.function;
        let users = |id: ValueId| {
            if printed {
                self.printed.of(id)
            } else {
                self.users(id)
            }
        };
        // The values that hold the variable's `width` bits.
        let mut reads: Vec<ValueId> = Vec::new();
        for &member in values {
            if function.value(member).bits == width {
                reads.push(member);
                continue;
            }
            for &user in users(member) {
                match user {
                    User::Value(reader) => match function.value(reader).op {
                        Op::Phi { .. } if self.tree.var(reader) == Some(var) => {}
                        Op::Extract { lo: 0, .. } if function.value(reader).bits == width => {
                            if self.tree.var(reader).is_some() {
                                return false;
                            }
                            reads.push(reader);
                        }
                        Op::Extract { lo: 0, .. } if function.value(reader).bits < width => {}
                        _ => return false,
                    },
                    _ => return false,
                }
            }
        }
        let mut saved = 0;
        for &read in &reads {
            for &user in users(read) {
                let reader = match user {
                    User::Value(reader) => reader,
                    // The cast-types layer: a return converts to the return
                    // type by the same bits; so does a 64-bit argument,
                    // which the call reads whole.
                    User::Whole(_) if self.casts && self.returned_only(read) => continue,
                    User::Argument if self.casts && width == 64 => continue,
                    _ => return false,
                };
                let value = function.value(reader);
                match &value.op {
                    Op::Phi { .. } if self.tree.var(reader) == Some(var) => {}
                    Op::Cmp {
                        pred: Pred::Slt | Pred::Sle | Pred::Sgt | Pred::Sge,
                        ..
                    } => saved += 1,
                    Op::Cmp {
                        pred: Pred::Eq | Pred::Ne,
                        a,
                        b,
                    } => {
                        let other = if *a == read { *b } else { *a };
                        // The cast-types layer: an equality compares the
                        // same bits whatever the other operand's type.
                        if (self.constant(other).is_none() && !self.casts) || *a == *b {
                            return false;
                        }
                    }
                    Op::Store { addr, v, .. } if *v == read && *addr != read => {}
                    Op::Extract { lo: 0, .. } if value.bits < width => {}
                    Op::Ext { signed: true, .. } if value.bits == 2 * width => saved += 1,
                    // The use-types layer: an arithmetic right shift by a
                    // constant below the width shifts the signed value,
                    // which then needs no `(intN_t)` cast.
                    Op::Bin(op, a, b)
                        if self.uses
                            && *a == read
                            && *b != read
                            && value.bits == width
                            && self.arithmetic_count(*op, *b, width) =>
                    {
                        saved += 1
                    }
                    _ => return false,
                }
            }
        }
        saved > 0
    }

    /// Whether `op` by `count` is an arithmetic right shift by a constant
    /// below `width` (an x86 count taken modulo the width).
    fn arithmetic_count(&self, op: BinaryOp, count: ValueId, width: u16) -> bool {
        let Some(count) = self.constant(count) else {
            return false;
        };
        let count = count as u64;
        match op {
            BinaryOp::ShiftArithmeticRight => count < u64::from(width),
            BinaryOp::X86ShiftArithmeticRight => (count & u64::from(width - 1)) < u64::from(width),
            _ => false,
        }
    }

    /// The use-types layer: whether `id` is a constant the text prints as
    /// the address of a named datum (`&name`, or `(uint64_t)&name` where it
    /// is read as a value), which a typed pointer takes as it is.
    /// `var` is the variable it is given to: a constant that is a member of
    /// another variable prints as that variable.
    fn data_address(&self, calls: &CallTable, id: ValueId, var: VarIx) -> bool {
        self.uses
            && self.tree.var(id).is_none_or(|own| own == var)
            && matches!(self.function.value(id).op, Op::Const(_))
            && calls.constants.get(id).is_some_and(|shown| {
                shown.shape == super::super::literals::Shape::Name
                    && bare_data_address(&shown.text, self.function.value(id).bits).is_some()
            })
    }

    /// Whether every assignment of `var` is 0 or 1 and every read of it
    /// takes it as a number.
    pub(super) fn boolean(&self, var: VarIx, values: &[ValueId]) -> bool {
        let mut steps = 0;
        let mut memo = HashMap::default();
        for &member in values {
            let value = self.function.value(member);
            let defined = match &value.op {
                Op::Phi { inputs, .. } => inputs.iter().all(|&(_, input)| {
                    self.tree.var(input) == Some(var)
                        || self.zero_or_one(input, &mut steps, &mut memo)
                }),
                _ => self.zero_or_one(member, &mut steps, &mut memo),
            };
            if !defined {
                return false;
            }
        }
        values.iter().all(|&member| {
            self.users(member).iter().all(|&user| match user {
                User::Whole(_) => self.returned_only(member),
                User::Argument => false,
                User::Value(reader) => {
                    let value = self.function.value(reader);
                    match &value.op {
                        Op::Phi { .. } => self.tree.var(reader) == Some(var),
                        Op::Extract { lo: 0, .. } | Op::Ext { signed: false, .. } => true,
                        Op::Cmp { pred, .. } => matches!(pred, Pred::Eq | Pred::Ne),
                        Op::Store { v, addr, .. } => *v == member && *addr != member,
                        _ => false,
                    }
                }
            })
        })
    }

    /// Whether the only whole reads of `member` are returns of it.
    pub(super) fn returned_only(&self, member: ValueId) -> bool {
        let function = self.function;
        let mut whole = false;
        for block in &function.blocks {
            let mut found = false;
            block
                .term
                .for_each_operand(|operand| found |= operand == member);
            if found {
                match &block.term {
                    Terminator::Return { values, .. }
                        if emit::returned(function, values) == Some(member) => {}
                    _ => return false,
                }
                whole = true;
            }
        }
        // A read outside the terminators (a switch, a register set for a
        // call).
        whole
            && !self
                .tree
                .nodes
                .iter()
                .any(|node| matches!(node, Node::Switch { sel, .. } if *sel == member))
    }

    /// Whether `id` is 0 or 1 whatever the inputs. `memo` holds what was
    /// decided, and `None` for a join being decided: a cycle of joins is
    /// 0 or 1 when every way into it is.
    fn zero_or_one(
        &self,
        id: ValueId,
        steps: &mut usize,
        memo: &mut IdMap<ValueId, Option<bool>>,
    ) -> bool {
        *steps += 1;
        if *steps > MAX_BOOL_STEPS {
            return false;
        }
        let value = self.function.value(id);
        if value.class != Class::Int {
            return false;
        }
        if value.bits == 1 {
            return true;
        }
        match memo.get(&id) {
            Some(Some(known)) => return *known,
            Some(None) => return true,
            None => {}
        }
        memo.insert(id, None);
        let one = |x: ValueId| matches!(self.function.value(x).op, Op::Const(c) if c.get() == 1);
        let result = match &value.op {
            Op::Const(constant) => constant.get() <= 1,
            Op::Cmp { .. } => true,
            Op::Ext { signed: false, v } | Op::Extract { lo: 0, v } => {
                self.zero_or_one(*v, steps, memo)
            }
            Op::Bin(BinaryOp::And, a, b) => {
                one(*a)
                    || one(*b)
                    || self.zero_or_one(*a, steps, memo)
                    || self.zero_or_one(*b, steps, memo)
            }
            Op::Bin(BinaryOp::Or | BinaryOp::Xor, a, b) => {
                self.zero_or_one(*a, steps, memo) && self.zero_or_one(*b, steps, memo)
            }
            Op::Select { t, f, .. } => {
                self.zero_or_one(*t, steps, memo) && self.zero_or_one(*f, steps, memo)
            }
            Op::Phi { inputs, .. } => inputs
                .iter()
                .all(|&(_, input)| self.zero_or_one(input, steps, memo)),
            _ => false,
        };
        memo.insert(id, Some(result));
        result
    }

    /// The variables and parameters printed as typed pointers, with the
    /// width of their elements; the steps and loads of their values go to
    /// `inferred`.
    ///
    /// Joins and steps of whole elements connect variables and parameters
    /// into groups typed alike. A group takes the element width that saves
    /// the most casts: an access of that width at a whole number of elements
    /// saves its cast (`*p`, `p[k]`); an access of another width at a whole
    /// number of elements keeps one (`*(uint64_t*)(p + 2)`); an access at a
    /// byte offset that is not one, and any read of the pointer as an
    /// integer (arithmetic, a comparison other than with 0, a store of it,
    /// a return), costs one (`(uint64_t)p`). Call arguments, comparisons
    /// with 0, joins and steps cost nothing. A group is typed only when the
    /// saving is positive and every assignment of its variables is a load
    /// of the pointer (printed `*(uintN_t **)address`), a step or join of
    /// the group, or 0.
    pub(super) fn pointers(
        &self,
        calls: &CallTable,
        nodes: &[(Owner, Vec<ValueId>)],
        inferred: &mut Inferred,
    ) -> Vec<(Owner, u16)> {
        let function = self.function;
        let mut node_of: HashMap<ValueId, usize> = HashMap::default();
        for (index, (_, values)) in nodes.iter().enumerate() {
            for &value in values {
                node_of.insert(value, index);
            }
        }
        let has_ptr = self.compute_pointer_nodes(nodes, &node_of);
        let mut evidence: Vec<Evidence> = vec![Evidence::default(); nodes.len()];
        // Steps and joins between nodes: (from, to, how far).
        let mut links: Vec<(usize, usize, Stepped)> = Vec::new();
        // Steps printed in place: the step, its pointer, the node, how far.
        let mut inline: Vec<(ValueId, ValueId, usize, Stepped, Vec<u16>)> = Vec::new();
        let mut loads: Vec<(ValueId, usize)> = Vec::new();
        // Loads and stores of 64-bit non-pointee struct fields that may become
        // `uintN_t *field_<off>` under the field-types layer.
        let mut field_loads: Vec<(ValueId, usize, usize, u64)> = Vec::new();
        let mut field_stores: Vec<(ValueId, usize, usize, u64)> = Vec::new();
        // Unsigned comparisons between two candidate nodes (field-types layer):
        // 0 casts when both sides land in the same typed pointer group.
        let mut peer_cmps: Vec<(usize, usize)> = Vec::new();
        for (index, (owner, values)) in nodes.iter().enumerate() {
            let mut ev = Evidence::default();
            for &member in values {
                // Assignments.
                if let Owner::Var(var) = *owner {
                    match &function.value(member).op {
                        Op::Phi { inputs, .. } => {
                            for &(_, input) in inputs.iter() {
                                match node_of.get(&input) {
                                    Some(&other) => {
                                        links.push((other, index, Stepped::Bytes(0)));
                                    }
                                    None if self.constant(input) == Some(0) => {}
                                    // The field-types layer: an inline step of
                                    // a node fed straight into the phi
                                    // (`v = v + 1`, `v = v + x`) is linked from
                                    // its read side and prints without a cast.
                                    None if self.fields
                                        && self.tree.var(input).is_none()
                                        && matches!(
                                            function.value(input).op,
                                            Op::Bin(_, a, b)
                                                if [a, b].into_iter().any(|operand| {
                                                    node_of.contains_key(&operand)
                                                        && self
                                                            .step_of_with_index(
                                                                input, operand, &node_of, &has_ptr,
                                                            )
                                                            .is_some()
                                                })
                                        ) => {}
                                    None if self.data_address(calls, input, var) => {}
                                    // Any other value is given to the
                                    // variable under a cast to its type.
                                    None if self.integer(input) => ev.casts += 1,
                                    None => ev.refused = true,
                                }
                            }
                        }
                        Op::Load { addr, .. } if function.value(member).bits == 64 => {
                            // Under the field-types layer, a load of a struct
                            // field declared as an integer needs a pointer cast
                            // unless the field itself becomes a typed pointer.
                            if self.fields && inferred.fields.contains_key(addr) {
                                if let Some(&(_, sidx, off)) = inferred.fields.get(addr)
                                    && inferred
                                        .structs
                                        .get(sidx)
                                        .and_then(|s| {
                                            s.fields
                                                .iter()
                                                .find(|f| f.offset == off && f.bits == 64)
                                        })
                                        .is_some_and(|f| {
                                            f.pointee.is_none() && f.typed_pointee.is_none()
                                        })
                                {
                                    field_loads.push((member, index, sidx, off));
                                }
                                ev.casts += 1;
                            } else {
                                loads.push((member, index));
                            }
                        }
                        // The first result of a call, under a cast.
                        Op::CallResult {
                            loc: super::super::hir::RetLoc::Integer(_),
                            ..
                        } => ev.casts += 1,
                        // A step of another node, linked from its side; any
                        // other operation under a cast.
                        Op::Bin(_, a, b)
                            if [*a, *b].into_iter().any(|operand| {
                                node_of.contains_key(&operand)
                                    && self
                                        .step_of_with_index(member, operand, &node_of, &has_ptr)
                                        .is_some()
                            }) => {}
                        Op::Const(_) if self.data_address(calls, member, var) => {}
                        _ if self.integer(member) => ev.casts += 1,
                        _ => ev.refused = true,
                    }
                }
                // Reads.
                let readers = if self.fields {
                    self.printed.of(member)
                } else {
                    self.users(member)
                };
                for &user in readers {
                    let reader = match user {
                        User::Argument => continue,
                        User::Whole(_) => {
                            ev.casts += 1;
                            continue;
                        }
                        User::Value(reader) => reader,
                    };
                    if let Some(width) = self.access_width(reader, member) {
                        ev.accesses.push((width, Stepped::Bytes(0)));
                        continue;
                    }
                    match &function.value(reader).op {
                        Op::Cmp {
                            pred: Pred::Eq | Pred::Ne,
                            a,
                            b,
                        } if self.constant(if *a == member { *b } else { *a }) == Some(0) => {}
                        Op::Cmp {
                            pred:
                                Pred::Eq | Pred::Ne | Pred::Ult | Pred::Ule | Pred::Ugt | Pred::Uge,
                            a,
                            b,
                        } if self.fields => {
                            let other = if *a == member { *b } else { *a };
                            let peer = node_of.get(&other).copied().or_else(|| {
                                if self.tree.var(other).is_some() {
                                    return None;
                                }
                                let Op::Bin(_, x, y) = function.value(other).op else {
                                    return None;
                                };
                                [x, y].into_iter().find_map(|operand| {
                                    let &node = node_of.get(&operand)?;
                                    self.step_of_with_index(other, operand, &node_of, &has_ptr)
                                        .map(|_| node)
                                })
                            });
                            if let Some(other_node) = peer {
                                peer_cmps.push((index, other_node));
                            } else {
                                ev.casts += 1;
                            }
                        }
                        Op::Call(_) => {
                            // A call through the pointer would call through
                            // an integer.
                            if !self.passes(reader, member) {
                                ev.refused = true;
                            }
                        }
                        Op::Phi { .. } => match node_of.get(&reader) {
                            Some(&other) => links.push((index, other, Stepped::Bytes(0))),
                            // The exact-casts layer: a join the text gives
                            // no variable is never printed.
                            None if (self.exact && self.tree.var(reader).is_none())
                                || (self.fields && self.unprinted_join(reader, 0)) => {}
                            None => ev.refused = true,
                        },
                        Op::Bin(..) => {
                            let Some(stepped) =
                                self.step_of_with_index(reader, member, &node_of, &has_ptr)
                            else {
                                ev.casts += 1;
                                continue;
                            };
                            if let Some(&other) = node_of.get(&reader) {
                                links.push((index, other, stepped));
                                continue;
                            }
                            if self.tree.var(reader).is_some() {
                                // A step another rule keeps as an integer.
                                ev.casts += 1;
                                continue;
                            }
                            // A step printed in place: its own readers.
                            let mut widths = Vec::new();
                            let mut non_phi_reader = false;
                            let step_readers = if self.fields {
                                self.printed.of(reader)
                            } else {
                                self.users(reader)
                            };
                            for &next in step_readers {
                                match next {
                                    User::Argument => non_phi_reader = true,
                                    User::Whole(_) => {
                                        non_phi_reader = true;
                                        ev.casts += 1;
                                    }
                                    User::Value(access) => {
                                        if let Some(width) = self.access_width(access, reader) {
                                            widths.push(width);
                                        } else if self.fields
                                            && matches!(function.value(access).op, Op::Phi { .. })
                                            && let Some(&other) = node_of.get(&access)
                                        {
                                            links.push((index, other, stepped));
                                        } else if self.fields
                                            && matches!(function.value(access).op, Op::Phi { .. })
                                            && self.unprinted_join(access, 0)
                                        {
                                        } else if !self.passes(access, reader) {
                                            non_phi_reader = true;
                                            ev.casts += 1;
                                        } else {
                                            non_phi_reader = true;
                                        }
                                    }
                                }
                            }
                            if !self.fields || !widths.is_empty() || non_phi_reader {
                                ev.steps.push((stepped, widths.clone()));
                            }
                            inline.push((reader, member, index, stepped, widths));
                        }
                        Op::Store { addr, v, .. }
                            if self.fields && *v == member && *addr != member =>
                        {
                            if let Some(&(_, sidx, off)) = inferred.fields.get(addr)
                                && inferred
                                    .structs
                                    .get(sidx)
                                    .and_then(|s| {
                                        s.fields.iter().find(|f| f.offset == off && f.bits == 64)
                                    })
                                    .is_some_and(|f| {
                                        f.pointee.is_none() && f.typed_pointee.is_none()
                                    })
                            {
                                field_stores.push((reader, index, sidx, off));
                            }
                            ev.casts += 1;
                        }
                        _ => ev.casts += 1,
                    }
                }
            }
            evidence[index] = ev;
        }
        let mut parent: Vec<usize> = (0..nodes.len()).collect();
        for &(a, b, _) in &links {
            let (x, y) = (find(&mut parent, a), find(&mut parent, b));
            if x != y {
                parent[x.max(y)] = x.min(y);
            }
        }
        let mut groups: HashMap<usize, Evidence> = HashMap::default();
        for (index, ev) in evidence.iter().enumerate() {
            let root = find(&mut parent, index);
            let group = groups.entry(root).or_default();
            group.accesses.extend(ev.accesses.iter().copied());
            group.steps.extend(ev.steps.iter().cloned());
            group.casts += ev.casts;
            group.refused |= ev.refused;
        }
        for &(a, b) in &peer_cmps {
            let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
            if ra != rb {
                groups.entry(ra).or_default().casts += 1;
            }
        }
        // The field-types layer: when every load and store of a 64-bit struct
        // field belongs to one pointer group (or standalone node), declaring
        // the field `uintN_t *` saves those casts.
        let mut field_pointees: Vec<(usize, u64, usize, Option<usize>)> = Vec::new();
        let mut node_field_credits: Vec<usize> = vec![0; nodes.len()];
        if self.fields && !field_loads.is_empty() {
            let mut candidate_fields: Vec<(usize, u64)> = field_loads
                .iter()
                .map(|&(_, _, sidx, off)| (sidx, off))
                .collect();
            candidate_fields.sort_unstable();
            candidate_fields.dedup();
            let candidate_set: HashSet<(usize, u64)> = candidate_fields.iter().copied().collect();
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
                    && candidate_set.contains(&(sidx, off))
                {
                    accesses_by_field.entry((sidx, off)).or_default().push(id);
                }
            }
            for (sidx, off) in candidate_fields {
                let Some(field_accesses) = accesses_by_field.get(&(sidx, off)) else {
                    continue;
                };
                let mut target_root: Option<usize> = None;
                let mut single_node: Option<Option<usize>> = None;
                let mut ok = true;
                let mut load_count = 0usize;
                for &access_id in field_accesses {
                    let node = match function.value(access_id).op {
                        Op::Load { .. } => {
                            load_count += 1;
                            node_of.get(&access_id).copied()
                        }
                        Op::Store { v, .. } if self.constant(v) == Some(0) => continue,
                        Op::Store { v, .. } => node_of.get(&v).copied(),
                        _ => None,
                    };
                    let Some(node) = node else {
                        ok = false;
                        break;
                    };
                    let root = find(&mut parent, node);
                    if target_root.is_some_and(|known| known != root) {
                        ok = false;
                        break;
                    }
                    target_root = Some(root);
                    single_node = match single_node {
                        None => Some(Some(node)),
                        Some(Some(known)) if known == node => Some(Some(node)),
                        _ => Some(None),
                    };
                }
                if ok
                    && load_count > 0
                    && let Some(root) = target_root
                {
                    let credit = field_loads
                        .iter()
                        .filter(|&&(_, _, s, o)| s == sidx && o == off)
                        .count()
                        + field_stores
                            .iter()
                            .filter(|&&(_, _, s, o)| s == sidx && o == off)
                            .count();
                    let group = groups.entry(root).or_default();
                    group.casts = group.casts.saturating_sub(credit);
                    let only_node = single_node.flatten();
                    if let Some(node) = only_node {
                        node_field_credits[node] += credit;
                    }
                    field_pointees.push((sidx, off, root, only_node));
                }
            }
        }
        let mut group_links: HashMap<usize, Vec<Stepped>> = HashMap::default();
        for &(a, _, stepped) in &links {
            let root = find(&mut parent, a);
            group_links.entry(root).or_default().push(stepped);
        }
        // Whether a step is a whole number of elements of `width` bits.
        let whole = |stepped: Stepped, width: u16| match stepped {
            Stepped::Bytes(bytes) => bytes % i64::from(width / 8) == 0,
            Stepped::Integer(value) => {
                width == 8
                    || self
                        .scaled_index(value)
                        .is_some_and(|(_, bytes)| bytes == u64::from(width / 8))
            }
        };
        let best_width =
            |group: &Evidence, link_steps: &[Stepped], extra_casts: usize, saved_casts: usize| {
                if group.refused {
                    return None;
                }
                let mut best: Option<(i64, u16)> = None;
                // The use-types layer: 128-bit elements too (an access of
                // 128 bits prints `p[k]` only at a multiple of 16 bytes).
                let widths: &[u16] = if self.uses {
                    &[8, 16, 32, 64, 128]
                } else {
                    &[8, 16, 32, 64]
                };
                for &width in widths {
                    if link_steps.iter().any(|&step| !whole(step, width)) {
                        continue;
                    }
                    // At the pointer itself an access of another width keeps
                    // its cast (`*(uint64_t*)p`).
                    let mut saved: i64 = 0;
                    for &(access, _) in &group.accesses {
                        if access == width {
                            saved += 1;
                        }
                    }
                    // A step of whole elements prints in elements (`p + k`,
                    // with its bytes in a comment); an access of the width there
                    // saves its cast (`p[k]`), one of another width keeps it
                    // (`*(uint64_t*)(p + 2 /* 0x10 */)`). Any other step is the
                    // byte arithmetic of the integer the pointer converts to,
                    // which costs a cast at each access
                    // (`*(uint64_t*)((uint64_t)p + 3)`).
                    for (stepped, widths) in &group.steps {
                        if whole(*stepped, width) {
                            saved +=
                                widths.iter().filter(|&&access| access == width).count() as i64;
                        } else {
                            saved -= (widths.len() as i64).max(1);
                        }
                    }
                    saved -= (group.casts + extra_casts).saturating_sub(saved_casts) as i64;
                    if saved > 0 && best.is_none_or(|(most, _)| saved > most) {
                        best = Some((saved, width));
                    }
                }
                best.map(|(_, width)| width)
            };
        let mut width_of: HashMap<usize, u16> = HashMap::default();
        for (&root, group) in &groups {
            let link_steps = group_links.get(&root).map_or(&[][..], Vec::as_slice);
            if let Some(width) = best_width(group, link_steps, 0, 0) {
                width_of.insert(root, width);
            }
        }
        let mut width_by_node: Vec<Option<u16>> = (0..nodes.len())
            .map(|index| width_of.get(&find(&mut parent, index)).copied())
            .collect();
        // The field-types layer: when a merged group fails (a base node is
        // cast-heavy or refused), retry clean member nodes standalone so a
        // derived pointer (`v4 = v3 + 8`) still saves its own dereferences.
        if self.fields {
            let mut self_steps: Vec<Stepped> = Vec::new();
            let mut seen_edges: Vec<(usize, usize)> = Vec::new();
            for index in 0..nodes.len() {
                if width_by_node[index].is_some() || evidence[index].refused {
                    continue;
                }
                self_steps.clear();
                seen_edges.clear();
                let mut extra_casts = 0usize;
                for &(from, to, stepped) in &links {
                    if from == index && to == index {
                        self_steps.push(stepped);
                    } else if from == index || to == index {
                        // A phi edge is recorded from both the assignment and
                        // the read side; count each external edge once.
                        if !seen_edges.contains(&(from, to)) {
                            seen_edges.push((from, to));
                            extra_casts += 1;
                        }
                    }
                }
                for &(a, b) in &peer_cmps {
                    if a == index && b != index {
                        extra_casts += 1;
                    }
                }
                if let Some(width) = best_width(
                    &evidence[index],
                    &self_steps,
                    extra_casts,
                    node_field_credits[index],
                ) {
                    width_by_node[index] = Some(width);
                }
            }
        }
        for (sidx, off, root, only_node) in field_pointees {
            let width = width_of
                .get(&root)
                .copied()
                .or_else(|| only_node.and_then(|node| width_by_node[node]));
            if let Some(width) = width
                && let Some(structure) = inferred.structs.get_mut(sidx)
                && let Some(field) = structure
                    .fields
                    .iter_mut()
                    .find(|f| f.offset == off && f.bits == 64)
            {
                field.typed_pointee = Some(width);
            }
        }
        let step = |stepped: Stepped, width: u16| match stepped {
            Stepped::Bytes(bytes) => Step::Elements(bytes / i64::from(width / 8)),
            Stepped::Integer(value) => match self.scaled_index(value) {
                Some((index, bytes)) if width > 8 && bytes == u64::from(width / 8) => {
                    Step::Index(index)
                }
                _ => Step::Bytes(value),
            },
        };
        for (value, pointer, node, stepped, _) in &inline {
            if let Some(width) = width_by_node[*node]
                && whole(*stepped, width)
            {
                inferred
                    .steps
                    .insert(*value, (*pointer, step(*stepped, width)));
            }
        }
        // Steps from one typed variable or parameter into another.
        for (index, (_, values)) in nodes.iter().enumerate() {
            let Some(width) = width_by_node[index] else {
                continue;
            };
            for &member in values {
                if let Op::Bin(_, a, b) = function.value(member).op
                    && let Some(pointer) = [a, b].into_iter().find(|operand| {
                        node_of
                            .get(operand)
                            .is_some_and(|&from| width_by_node[from] == Some(width))
                    })
                    && let Some(stepped) =
                        self.step_of_with_index(member, pointer, &node_of, &has_ptr)
                    && whole(stepped, width)
                {
                    inferred
                        .steps
                        .insert(member, (pointer, step(stepped, width)));
                }
            }
        }
        for &(load, node) in &loads {
            if let Some(width) = width_by_node[node] {
                inferred.pointer_loads.insert(load, width);
            }
        }
        nodes
            .iter()
            .enumerate()
            .filter_map(|(index, (owner, _))| width_by_node[index].map(|width| (*owner, width)))
            .collect()
    }
}

/// The address of a named datum a constant prints as, without the integer
/// cast a value read needs: `&name` for `&name` or `(uintN_t)&name`. None
/// for an address past the start of a datum (`((uint64_t)&name + 8)`), a
/// string or a function name.
pub fn bare_data_address(text: &str, bits: u16) -> Option<&str> {
    // A 32-bit constant the code zero-extends to an address is printed
    // with the cast of the address it stands for.
    let bare = text
        .strip_prefix(&format!("(uint{bits}_t)"))
        .or_else(|| text.strip_prefix("(uint64_t)"))
        .unwrap_or(text);
    let name = bare.strip_prefix('&')?;
    let identifier = name
        .chars()
        .next()
        .is_some_and(|first| first.is_ascii_alphabetic() || first == '_')
        && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
    identifier.then_some(bare)
}
