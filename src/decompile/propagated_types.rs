//! The propagated-types layer (semantic profiles with
//! `PassSet::PROPAGATED_TYPES`, the twin at id offset 0x80000000 applied
//! last; docs/pseudocode-semantics.md "Propagated types"): the analysis
//! half. The printing half is in `emit_text.rs` and `emit_text_inferred.rs`.
//!
//! Types go from the values to what holds them, only where every value
//! given and every read agree, so no value changes:
//!
//! - **One declaration for a reused frame slot.** A slot the exact-casts
//!   layer names once per width (`local_28_32`, `local_28_64`) is one
//!   `uintW_t local_28` of its widest width W when every load of a narrower
//!   width N is only given to a destination of N bits (a variable of N
//!   bits, a store of N bits, a cut to fewer bits). Each load of N bits
//!   reads, on every path, a store of N bits (`reads_other_writes`), which
//!   C converts to `uintW_t` modulo 2^W; the destination converts back
//!   modulo 2^N and gets the low N bits that store gave. Loads of W bits
//!   read only stores of W bits, as before.
//! - **Strings.** A 64-bit variable every value given to which is a
//!   string literal, a choice between two, or 0, and which is read only as
//!   a call argument that no prototype gives an integer type, or compared
//!   with 0, is `const char *`: the values are the same addresses. A named
//!   frame slot or global stored only such values, whose loads are read
//!   only so or given to such a variable, is declared alike.
//! - **Library types of slots and globals.** A named 64-bit frame slot or
//!   global every store to which gives a variable of one library type (or
//!   0), and every load of which is given to a variable of that type,
//!   compared with 0 or passed where no prototype wants an integer, is
//!   declared with that type: it holds only such values.
//! - **A choice between two strings** passed to a call where no prototype
//!   wants an integer is passed as the strings (`c ? "a" : "b"`), as a lone
//!   string already is.

use super::super::calls::CallTable;
use super::super::emit::VarIx;
use super::super::hir::{Class, Op, Pred, ValueId};
use super::super::literals::Shape;
use super::{Decl, Inferred, Pass, Place, User};

/// What the layer reads from the printer's plan and the library types.
pub struct PropagateInputs<'a> {
    /// Whether an effect's result prints in place of its variable in the
    /// statement after it (`condense::Plan::fold`).
    pub folded: &'a dyn Fn(ValueId) -> bool,
    /// The library type a variable is declared with.
    pub var_type: &'a dyn Fn(VarIx) -> Option<String>,
    /// Whether a variable's library type is an unsigned integer.
    pub var_unsigned: &'a dyn Fn(VarIx) -> bool,
    /// That type, when it is a pointer or a 64-bit integer.
    pub var_word_type: &'a dyn Fn(VarIx) -> Option<String>,
    /// Whether a value is passed to an integer parameter of a prototype.
    pub integer_argument: &'a dyn Fn(ValueId) -> bool,
    /// The use-types layer: the type of the prototype parameters a value
    /// is passed to, when they agree and it is this many bytes wide.
    pub argument_type: &'a dyn Fn(ValueId, u8) -> Option<String>,
    /// The use-types layer is on: a global only read, and read only as
    /// arguments of one parameter type, is declared with that type.
    pub uses: bool,
}

/// The spelling of a string variable, slot or global.
pub const STRING_TYPE: &str = "const char *";

/// The use-types layer's spelling of a slot or global that holds only
/// addresses of functions: a pointer to a function as zword's C calls one,
/// with unspecified parameters and a 64-bit result (`include/zword.h`:
/// `typedef uint64_t (*code_ptr_t)();`). A function designator converts to
/// it as it is.
pub const CODE_POINTER_TYPE: &str = "code_ptr_t";

/// The function designator of a constant the literals or names layer
/// prints as a function's address taken as a value (`(uint64_t)sub_1400`,
/// `(uint64_t)DebugBreak`): the name without the integer cast. A data
/// name's address (`(uint64_t)&name`) and a string are none.
pub fn function_designator(text: &str, bits: u16) -> Option<&str> {
    let bare = text.strip_prefix(&format!("(uint{bits}_t)"))?;
    let mut chars = bare.chars();
    let first = chars.next()?;
    ((first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_'))
    .then_some(bare)
}

/// Whether `id` is a constant printed as a function's address taken as a
/// value (`function_designator`).
pub fn is_function_constant(
    calls: &CallTable,
    function: &super::super::hir::Function,
    id: ValueId,
) -> bool {
    let value = function.value(id);
    matches!(value.op, Op::Const(_))
        && value.bits == 64
        && calls.constants.get(id).is_some_and(|shown| {
            shown.shape == Shape::Name && function_designator(&shown.text, 64).is_some()
        })
}

/// Whether `id` is a constant the literals layer prints as a narrow string
/// (`(uint64_t)"text"` where it is read as an integer).
pub fn is_string_constant(
    calls: &CallTable,
    function: &super::super::hir::Function,
    id: ValueId,
) -> bool {
    matches!(function.value(id).op, Op::Const(_))
        && function.value(id).bits == 64
        && calls.constants.get(id).is_some_and(|shown| {
            shown.shape == Shape::String && shown.text.starts_with("(uint64_t)\"")
        })
}

/// The condition and arms of a choice between two strings printed in
/// place (or, `top`, as its own operation): a select whose arms are string
/// constants of no variable.
pub fn string_choice(
    calls: &CallTable,
    function: &super::super::hir::Function,
    tree: &super::super::emit::Tree,
    id: ValueId,
    top: bool,
) -> Option<(ValueId, ValueId, ValueId)> {
    if !top && tree.var(id).is_some() {
        return None;
    }
    let Op::Select { c, t, f } = function.value(id).op else {
        return None;
    };
    let arm = |arm: ValueId| tree.var(arm).is_none() && is_string_constant(calls, function, arm);
    (function.value(id).bits == 64 && arm(t) && arm(f)).then_some((c, t, f))
}

impl Pass<'_> {
    /// Runs the layer over what the inferred-types layer decided.
    pub(super) fn propagate(
        &self,
        calls: &CallTable,
        inputs: &PropagateInputs<'_>,
        typed: &dyn Fn(VarIx) -> bool,
        inferred: &mut Inferred,
    ) {
        self.merge_splits(calls, inputs, inferred);
        let mut vars = std::mem::take(&mut inferred.vars);
        self.string_vars(calls, inputs, typed, &mut vars);
        self.typed_slots(calls, inputs, &vars, inferred);
        if inputs.uses {
            self.signed_globals(inferred);
        }
        inferred.vars = vars;
    }

    /// The use-types layer: a 32-bit global whose every load is printed in
    /// place and read as a signed number, by the rule of the variables
    /// (signed comparisons and sign extensions, at least one; equalities,
    /// stores of its width and cuts), is declared `int32_t`: those reads
    /// take the same 32 bits without an `(int32_t)` cast. No arithmetic
    /// reads it, so no signed overflow can arise.
    fn signed_globals(&self, inferred: &mut Inferred) {
        let function = self.function;
        for index in 0..inferred.named.len() {
            let named = inferred.named[index];
            if named.bits != 32
                || named.taken
                || named.split
                || !matches!(named.place, Place::Global(_))
                || inferred.named_types.contains_key(&index)
                || inferred.named_decls.contains_key(&index)
            {
                continue;
            }
            let mut loads: Vec<ValueId> = Vec::new();
            let mut other = false;
            for (id, value) in function.values.iter().enumerate() {
                let (address, bits, class) = match value.op {
                    Op::Load { addr, .. } => (addr, value.bits, value.class),
                    Op::Store { addr, v, .. } => {
                        (addr, function.value(v).bits, function.value(v).class)
                    }
                    _ => continue,
                };
                if inferred.named_at.get(&address) != Some(&index) {
                    continue;
                }
                if bits != 32 || class != Class::Int {
                    other = true;
                    break;
                }
                if matches!(value.op, Op::Load { .. }) {
                    if self.tree.var(id as ValueId).is_some() {
                        other = true;
                        break;
                    }
                    loads.push(id as ValueId);
                }
            }
            if other || loads.is_empty() || !self.signed(VarIx::MAX, &loads, 32, true) {
                continue;
            }
            inferred.named_types.insert(index, Decl::Int32.spelling());
            inferred.named_decls.insert(index, Decl::Int32);
        }
    }

    /// One declaration of the widest width for each frame slot the
    /// exact-casts layer names per width, where every narrower load is
    /// given only to a destination of its own width, or read as the number
    /// it is when every narrower store gives an unsigned value.
    fn merge_splits(
        &self,
        calls: &CallTable,
        inputs: &PropagateInputs<'_>,
        inferred: &mut Inferred,
    ) {
        let function = self.function;
        let mut places: Vec<Place> = Vec::new();
        for named in inferred.named.iter().filter(|named| named.split) {
            if !places.contains(&named.place) {
                places.push(named.place);
            }
        }
        for place in places {
            let indices: Vec<usize> = (0..inferred.named.len())
                .filter(|&index| {
                    inferred.named[index].split && inferred.named[index].place == place
                })
                .collect();
            let Some(&widest) = indices
                .iter()
                .max_by_key(|&&index| inferred.named[index].bits)
            else {
                continue;
            };
            let wide = inferred.named[widest].bits;
            // Every access of the place, by its slot.
            let mut fits = true;
            let mut numeric = false;
            let mut narrow_stores: Vec<ValueId> = Vec::new();
            for (id, value) in function.values.iter().enumerate() {
                let id = id as ValueId;
                let (address, bits, load) = match value.op {
                    Op::Load { addr, .. } => (addr, value.bits, true),
                    Op::Store { addr, v, .. } => (addr, function.value(v).bits, false),
                    _ => continue,
                };
                let Some(&index) = inferred.split_at.get(&(address, bits)) else {
                    continue;
                };
                if !indices.contains(&index) {
                    continue;
                }
                let class = match value.op {
                    Op::Store { v, .. } => function.value(v).class,
                    _ => value.class,
                };
                if class != Class::Int {
                    fits = false;
                    break;
                }
                if bits >= wide {
                    continue;
                }
                if load {
                    match self.given_at_own_width(calls, id, bits, wide, inputs, &inferred.vars) {
                        Some(reads_number) => numeric |= reads_number,
                        None => {
                            fits = false;
                            break;
                        }
                    }
                } else if let Op::Store { v, .. } = value.op {
                    narrow_stores.push(v);
                }
            }
            // A load read as its number reads, from the wide declaration,
            // the zero extension of what a store of its width gave: every
            // such store gives an unsigned value, which C converts to the
            // wider unsigned type by zero extension.
            if fits && numeric {
                fits = narrow_stores
                    .iter()
                    .all(|&v| self.printed_unsigned(calls, v, inputs, &inferred.vars));
            }
            if !fits {
                continue;
            }
            for slot in inferred.split_at.values_mut() {
                if indices.contains(slot) {
                    *slot = widest;
                }
            }
            inferred.named[widest].split = false;
        }
    }

    /// Whether the text prints `id` as an unsigned value: a literal, or a
    /// variable of an unsigned type.
    fn printed_unsigned(
        &self,
        calls: &CallTable,
        id: ValueId,
        inputs: &PropagateInputs<'_>,
        vars: &[Option<Decl>],
    ) -> bool {
        match self.tree.var(id) {
            Some(var) => {
                !(inputs.folded)(id)
                    && self.tree.vars[var as usize].class == Class::Int
                    && matches!(
                        vars.get(var as usize).copied().flatten(),
                        None | Some(Decl::Uint(_) | Decl::Bool)
                    )
                    && ((inputs.var_type)(var).is_none() || (inputs.var_unsigned)(var))
            }
            None => self.constant(id).is_some() && calls.constants.get(id).is_none(),
        }
    }

    /// Whether every printed reader of the load `id` of `bits` (of a slot
    /// declared `wide` bits) converts it to `bits` bits or fewer: it is
    /// assigned to a variable of that width, stored at that width, joined
    /// into such a variable, or cut narrower. `Some(true)` when some reader
    /// instead reads it as its number: an unsigned extension to `wide` bits
    /// or more, or an equality with a literal. None when another reads it.
    fn given_at_own_width(
        &self,
        calls: &CallTable,
        id: ValueId,
        bits: u16,
        wide: u16,
        inputs: &PropagateInputs<'_>,
        vars: &[Option<Decl>],
    ) -> Option<bool> {
        let function = self.function;
        // An integer variable of the width, which C converts to modulo its
        // width (not `bool`, not a pointer).
        let int_var = |var: VarIx| {
            let info = self.tree.vars[var as usize];
            info.class == Class::Int
                && info.bits == bits
                && matches!(
                    vars.get(var as usize).copied().flatten(),
                    None | Some(Decl::Uint(_) | Decl::Int32 | Decl::Int64)
                )
                && (inputs.var_type)(var).is_none_or(|ty| {
                    !ty.contains('*') && !ty.contains("bool") && !ty.contains("_Bool")
                })
        };
        if let Some(var) = self.tree.var(id) {
            return (int_var(var) && !(inputs.folded)(id)).then_some(false);
        }
        let mut numeric = false;
        let users = self.printed.of(id);
        let fine = users.iter().all(|&user| {
            let User::Value(reader) = user else {
                return false;
            };
            let value = function.value(reader);
            match value.op {
                Op::Store { addr, v, .. } => v == id && addr != id,
                Op::Phi { .. } => match self.tree.var(reader) {
                    Some(var) => int_var(var),
                    // A join the text gives no variable is never printed.
                    None => self.exact,
                },
                Op::Extract { lo: 0, v } => v == id && value.bits < bits,
                Op::Ext { signed: false, v } if v == id && value.bits >= wide => {
                    numeric = true;
                    true
                }
                Op::Cmp {
                    pred: Pred::Eq | Pred::Ne,
                    a,
                    b,
                } if a != b => {
                    let other = if a == id { b } else { a };
                    let literal = self
                        .constant(other)
                        .is_some_and(|constant| bits < 64 && (constant as u64) < (1u64 << bits))
                        && calls.constants.get(other).is_none();
                    numeric |= literal;
                    literal
                }
                _ => false,
            }
        });
        fine.then_some(numeric)
    }

    /// Whether `id`, given to a string variable or slot, is a string: a
    /// string constant, a choice between two, or 0.
    fn string_value(&self, calls: &CallTable, id: ValueId) -> bool {
        let function = self.function;
        is_string_constant(calls, function, id)
            || string_choice(calls, function, self.tree, id, false).is_some()
            || (self.tree.var(id).is_none() && self.constant(id) == Some(0))
    }

    /// Whether every printed reader of `id` reads it as a pointer that a
    /// string can be: a call argument no prototype gives an integer type,
    /// an equality with 0, or a join into `own` (the variable of `id`).
    fn read_as_string(
        &self,
        id: ValueId,
        own: Option<VarIx>,
        inputs: &PropagateInputs<'_>,
        string_var: &dyn Fn(VarIx) -> bool,
    ) -> bool {
        let function = self.function;
        let users = self.printed.of(id);
        users.iter().all(|&user| match user {
            User::Argument => !(inputs.integer_argument)(id),
            User::Whole(_) => false,
            User::Value(reader) => match &function.value(reader).op {
                Op::Phi { .. } => match self.tree.var(reader) {
                    Some(var) => Some(var) == own || string_var(var),
                    None => self.exact,
                },
                Op::Cmp {
                    pred: Pred::Eq | Pred::Ne,
                    a,
                    b,
                } => {
                    let other = if *a == id { *b } else { *a };
                    *a != *b && self.constant(other) == Some(0)
                }
                Op::Call(_) => self.passes(reader, id) && !(inputs.integer_argument)(id),
                _ => false,
            },
        })
    }

    /// The variables given only strings and read only as pointers: declared
    /// `const char *` (`Decl::String`).
    fn string_vars(
        &self,
        calls: &CallTable,
        inputs: &PropagateInputs<'_>,
        typed: &dyn Fn(VarIx) -> bool,
        vars: &mut [Option<Decl>],
    ) {
        let function = self.function;
        let mut members: Vec<Vec<ValueId>> = vec![Vec::new(); self.tree.vars.len()];
        for (id, _) in function.values.iter().enumerate() {
            if let Some(var) = self.tree.var(id as ValueId)
                && let Some(slot) = members.get_mut(var as usize)
            {
                slot.push(id as ValueId);
            }
        }
        for (var, values) in members.iter().enumerate() {
            let info = self.tree.vars[var];
            if info.class != Class::Int
                || info.bits != 64
                || values.is_empty()
                || vars[var].is_some()
                || typed(var as VarIx)
            {
                continue;
            }
            let own = Some(var as VarIx);
            let mut strings = 0;
            let given = values
                .iter()
                .all(|&member| match &function.value(member).op {
                    Op::Phi { inputs, .. } => inputs.iter().all(|&(_, input)| {
                        if self.tree.var(input) == own {
                            return true;
                        }
                        if is_string_constant(calls, function, input)
                            || string_choice(calls, function, self.tree, input, false).is_some()
                        {
                            strings += 1;
                            return true;
                        }
                        self.tree.var(input).is_none() && self.constant(input) == Some(0)
                    }),
                    _ => {
                        let string = is_string_constant(calls, function, member)
                            || matches!(function.value(member).op, Op::Select { t, f, .. }
                            if [t, f].into_iter().all(|arm| self.tree.var(arm).is_none()
                                && is_string_constant(calls, function, arm)));
                        strings += usize::from(string);
                        string
                    }
                });
            if !given || strings == 0 {
                continue;
            }
            let read = values
                .iter()
                .all(|&member| self.read_as_string(member, own, inputs, &|_| false));
            if read {
                vars[var] = Some(Decl::String);
            }
        }
    }

    /// Named 64-bit frame slots and globals that hold only strings, or only
    /// values of one library type: their declared types (`named_types`).
    fn typed_slots(
        &self,
        calls: &CallTable,
        inputs: &PropagateInputs<'_>,
        vars: &[Option<Decl>],
        inferred: &mut Inferred,
    ) {
        let function = self.function;
        let string_var =
            |var: VarIx| vars.get(var as usize).copied().flatten() == Some(Decl::String);
        for index in 0..inferred.named.len() {
            let named = inferred.named[index];
            if named.bits != 64 || named.taken || named.split {
                continue;
            }
            let mut stores: Vec<ValueId> = Vec::new();
            let mut loads: Vec<ValueId> = Vec::new();
            let mut other = false;
            for (id, value) in function.values.iter().enumerate() {
                let (address, bits, load) = match value.op {
                    Op::Load { addr, .. } => (addr, value.bits, true),
                    Op::Store { addr, v, .. } => (addr, function.value(v).bits, false),
                    _ => continue,
                };
                if inferred.named_at.get(&address) != Some(&index) {
                    continue;
                }
                if bits != 64 || inferred.pointer_loads.contains_key(&(id as ValueId)) {
                    other = true;
                    break;
                }
                if load {
                    loads.push(id as ValueId);
                } else if let Op::Store { v, .. } = value.op {
                    stores.push(v);
                }
            }
            if other || (stores.is_empty() && loads.is_empty()) {
                continue;
            }
            if let Some(ty) = self.slot_type(calls, inputs, vars, &stores, &loads, &string_var) {
                inferred.named_types.insert(index, ty);
            }
        }
    }

    /// The type a slot stored `stores` and loaded by `loads` holds, if
    /// every value given and every read agree on one.
    fn slot_type(
        &self,
        calls: &CallTable,
        inputs: &PropagateInputs<'_>,
        vars: &[Option<Decl>],
        stores: &[ValueId],
        loads: &[ValueId],
        string_var: &dyn Fn(VarIx) -> bool,
    ) -> Option<String> {
        let function = self.function;
        // The use-types layer: code pointers. A slot never loaded, every
        // store to which gives the address of a function (a constant the
        // text prints as the function's name) or 0, and at least one a
        // function, holds only code pointers: the stores give the same 64
        // bits to a `code_ptr_t`, a function designator without a cast.
        if inputs.uses
            && loads.is_empty()
            && stores.iter().all(|&v| {
                self.tree.var(v).is_none()
                    && (is_function_constant(calls, function, v) || self.constant(v) == Some(0))
            })
            && stores
                .iter()
                .any(|&v| is_function_constant(calls, function, v))
        {
            return Some(CODE_POINTER_TYPE.to_owned());
        }
        // Strings.
        let strings = stores.iter().all(|&v| match self.tree.var(v) {
            Some(var) => string_var(var),
            None => self.string_value(calls, v),
        }) && stores.iter().any(|&v| {
            self.tree.var(v).is_some_and(string_var)
                || is_string_constant(calls, function, v)
                || string_choice(calls, function, self.tree, v, false).is_some()
        });
        if strings
            && loads.iter().all(|&load| match self.tree.var(load) {
                Some(var) => string_var(var) && !(inputs.folded)(load),
                None => self.read_as_string(load, None, inputs, string_var),
            })
        {
            return Some(STRING_TYPE.to_owned());
        }
        // One library type.
        let mut ty: Option<String> = None;
        let mut agree = |found: Option<String>| match (found, &ty) {
            (Some(found), Some(known)) => *known == found,
            (Some(found), None) => {
                ty = Some(found);
                true
            }
            (None, _) => false,
        };
        let word_type = |var: VarIx| {
            if matches!(
                vars.get(var as usize).copied().flatten(),
                Some(Decl::Struct(_))
            ) {
                return None;
            }
            (inputs.var_word_type)(var)
        };
        for &v in stores {
            match self.tree.var(v) {
                Some(var) => {
                    if !agree(word_type(var)) {
                        return None;
                    }
                }
                None if self.constant(v) == Some(0) => {}
                None => return None,
            }
        }
        let mut bare: Vec<ValueId> = Vec::new();
        for &load in loads {
            match self.tree.var(load) {
                Some(var) if !(inputs.folded)(load) => {
                    if !agree(word_type(var)) {
                        return None;
                    }
                }
                Some(_) => return None,
                None => bare.push(load),
            }
        }
        // The use-types layer: a slot whose loads printed in place are all
        // passed to parameters of one type (`LPARAM`, `HWND`) holds values
        // of that type, the parameter's own bits.
        if ty.is_none() && inputs.uses && !bare.is_empty() {
            ty = self.argument_slot_type(inputs, &bare);
        }
        let ty = ty?;
        // A load printed in place: compared with 0 or passed where no
        // prototype wants an integer, or (the use-types layer) to a
        // parameter of the slot's own type.
        let own = |load: ValueId| {
            inputs.uses && (inputs.argument_type)(load, 8).as_deref() == Some(ty.as_str())
        };
        let fine = bare.iter().all(|&load| {
            let users = self.printed.of(load);
            users.iter().all(|&user| match user {
                User::Argument => !(inputs.integer_argument)(load) || own(load),
                User::Whole(_) => false,
                User::Value(reader) => match &function.value(reader).op {
                    Op::Cmp {
                        pred: Pred::Eq | Pred::Ne,
                        a,
                        b,
                    } => {
                        let other = if *a == load { *b } else { *a };
                        *a != *b && self.constant(other) == Some(0)
                    }
                    Op::Call(_) => {
                        self.passes(reader, load) && (!(inputs.integer_argument)(load) || own(load))
                    }
                    // The use-types layer: a stack argument's store of a
                    // value of the slot's type, the same 64 bits.
                    Op::Store { addr, v, .. } => own(load) && *v == load && *addr != load,
                    _ => false,
                },
            })
        });
        fine.then_some(ty)
    }

    /// The use-types layer: the type every load of `loads` (each printed in
    /// place) is passed as, when each is read only as call arguments (or
    /// stored whole, as a stack argument is) and the prototypes give every
    /// such parameter one 64-bit type.
    fn argument_slot_type(
        &self,
        inputs: &PropagateInputs<'_>,
        loads: &[ValueId],
    ) -> Option<String> {
        let function = self.function;
        let mut ty: Option<String> = None;
        for &load in loads {
            let users = self.printed.of(load);
            let passed = !users.is_empty()
                && users.iter().all(|&user| match user {
                    User::Argument => true,
                    User::Whole(_) => false,
                    User::Value(reader) => match function.value(reader).op {
                        Op::Call(_) => self.passes(reader, load),
                        // A stack argument's store (the call reads the
                        // slot), or any store of the 64 bits.
                        Op::Store { addr, v, .. } => v == load && addr != load,
                        _ => false,
                    },
                });
            let found = (inputs.argument_type)(load, 8);
            match (passed, found, &ty) {
                (true, Some(found), Some(known)) if found == *known => {}
                (true, Some(found), None) => ty = Some(found),
                _ => return None,
            }
        }
        ty
    }
}
