//! Types inferred from use (semantic profiles with
//! `PassSet::INFERRED_TYPES`, the twin at id offset 0x2000000 over the
//! readable-text layer; docs/pseudocode-semantics.md "Inferred types").
//!
//! The analysis half of the layer: which variables and parameters the text
//! can declare narrower than their width, as `bool`, or as a pointer,
//! without changing a value. The printing half is `emit_text_inferred.rs`.
//!
//! - **Narrow integers.** A variable (or parameter) whose every printed read
//!   is a cut to its low N bits or fewer (N of 8, 16 or 32, below its
//!   width) is declared `uintN_t`. C converts what is assigned to it modulo
//!   2^N, which keeps exactly the bits the reads take; a read of N bits is
//!   then the variable itself.
//! - **Booleans.** A variable every assignment of which is 0 or 1 (a
//!   comparison, a one-bit value, a constant 0 or 1, an unsigned extension
//!   or cut of one of those, a join of them), and which is read only by
//!   comparisons, cuts, unsigned extensions, stores and returns, is declared
//!   `bool`. C converts 0 and 1 to `bool` and back unchanged.
//! - **Signed 32-bit variables.** A 32-bit variable whose 32-bit reads are
//!   signed comparisons and sign extensions (at least one), equalities with
//!   a constant, 32-bit stores and cuts is declared `int32_t`; those reads
//!   take the same 32 bits without an `(int32_t)` cast.
//! - **Pointers.** A 64-bit variable or header parameter joined and
//!   stepped with others into a group is declared `uintN_t *` for the N
//!   that saves the most casts, when that is more than it costs: an access
//!   of N bits at the pointer or a step of whole elements saves its cast
//!   (`*p`, `p[k]`); a step of whole elements is printed in elements (C
//!   scales it by the element's size, so every address is the same byte
//!   address); a read as an integer costs a cast (`(uint64_t)p`), as does
//!   an access at a step that is no whole number of elements and an
//!   assignment that is not a load of the pointer (`*(uintN_t **)address`),
//!   a step or join of the group, or 0. A call argument and an equality
//!   with 0 take the pointer as it is.
//!
//! - **Frame slots and globals** (`Pass::named_memory`): a frame slot
//!   accessed at one offset and width, stored before every load, in a frame
//!   whose addresses are only accessed, stepped or let go of as whole
//!   objects, is `local_<offset>`; a constant address no symbol names,
//!   accessed at one width, is `extern uintN_t g_<address>`.
//!
//! Every type the layer gives is inferred; the reply's `library_types`
//! metadata lists each with its evidence (`inferred_from_use`). A variable
//! that a library type already types keeps its type.

use crate::fast_hash::{FastHashMap as HashMap, FastHashSet as HashSet};

use super::id_hash::IdMap;

use super::calls::CallTable;
use super::emit::{self, Node, Tree, VarIx};
use super::hir::{Class, Function, Op, Pred, Target, Terminator, ValueId, VarId};
use crate::ir::BinaryOp;
pub use frame::{FrameInputs, Named, Place};
use globals::MIN_GLOBAL;
pub use propagated::{
    CODE_POINTER_TYPE, PropagateInputs, STRING_TYPE, function_designator, is_string_constant,
    string_choice,
};
pub use rules::bare_data_address;
pub use structs::{StructDef, StructField};

/// A declaration the layer infers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decl {
    /// `uintN_t`, narrower than the value.
    Uint(u16),
    /// `bool`, for a value that is only ever 0 or 1.
    Bool,
    /// `uintN_t *`: a pointer every access through which reads or writes N
    /// bits.
    Pointer(u16),
    /// `int32_t`: a 32-bit value read as a signed number.
    Int32,
    /// `int64_t`: a 64-bit value read as a signed number (the cast-types
    /// layer).
    Int64,
    /// `struct s_<entry>_<n> *`: a pointer to the structure of this index
    /// (`Inferred::structs`, the struct-types layer).
    Struct(u16),
    /// `const char *`: a variable given only strings and read only as a
    /// pointer (the propagated-types layer).
    String,
}

impl Decl {
    pub fn spelling(self) -> String {
        match self {
            Decl::Uint(bits) => format!("uint{bits}_t"),
            Decl::Bool => "bool".to_owned(),
            Decl::Pointer(bits) => format!("uint{bits}_t *"),
            Decl::Int32 => "int32_t".to_owned(),
            Decl::Int64 => "int64_t".to_owned(),
            // Spelled by `Inferred::spelling`, which knows the name.
            Decl::Struct(index) => format!("struct s_{index} *"),
            Decl::String => STRING_TYPE.to_owned(),
        }
    }

    /// What the reply's metadata says the type rests on.
    pub fn evidence(self) -> &'static str {
        match self {
            Decl::Uint(_) => "every read takes only these low bits",
            Decl::Bool => "every value given is 0 or 1",
            Decl::Pointer(_) => "every access through it is of this width",
            Decl::Int32 | Decl::Int64 => "its reads are signed comparisons and sign extensions",
            Decl::Struct(_) => "every access is a field at a constant offset",
            Decl::String => "every value given is a string and every read a pointer",
        }
    }
}

/// How far a pointer step goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Step {
    /// A constant number of elements (negative for a step back).
    Elements(i64),
    /// A byte pointer plus an integer value.
    Bytes(ValueId),
    /// A pointer plus an index scaled by exactly the size of its elements
    /// (the array-types layer): the value is the index, `p[i]`, `p + i`.
    Index(ValueId),
}

/// A fixed-address array of structures recovered by the field-types layer
/// (`extern struct s_<entry>_<n> <name>[];`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlobalStructArray {
    /// Start address of element 0.
    pub base: u64,
    /// Symbol name when the image gives one; otherwise `g_<base>`.
    pub name: Option<String>,
    /// Index of the element structure in `Inferred::structs`.
    pub structure: usize,
}

impl GlobalStructArray {
    pub fn display_name(&self) -> String {
        match &self.name {
            Some(name) => name.clone(),
            None => format!("g_{:x}", self.base),
        }
    }
}

/// How an address expression indexes a [`GlobalStructArray`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StructArrayRef {
    /// Index in `Inferred::struct_arrays`.
    pub array: usize,
    /// Element index expression printed inside `[...]`.
    pub index: ValueId,
    /// Byte offset inside the element (`0` for element base or a field offset).
    pub offset: u64,
    /// When true, `offset` names a field of the element structure
    /// (`arr[i].field_k` on deref, `&arr[i].field_k` as an address).
    /// When false, `offset == 0` and this is the element address (`&arr[i]`).
    pub field: bool,
}

/// A recovered local structure in the function's frame (field-types layer,
/// `struct s_<entry>_<n> local_<hex>;`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StackStruct {
    /// Negative byte offset from the entry stack pointer.
    pub offset: i64,
    /// Index of the structure definition in `Inferred::structs`.
    pub structure: usize,
}

impl StackStruct {
    pub fn name(&self) -> String {
        format!("local_{:x}", self.offset.unsigned_abs())
    }
}

/// Layer switches and callbacks for [`infer`].
pub struct InferOptions<'a> {
    pub pointers: bool,
    pub frame: Option<FrameInputs<'a>>,
    pub exact: bool,
    pub structs: Option<u64>,
    pub propagate: Option<PropagateInputs<'a>>,
    pub arrays: bool,
    pub casts: bool,
    pub fields: bool,
    /// The use-types layer: signed parameters, 128-bit elements, data
    /// names as pointers, frame objects and data symbols as globals.
    pub uses: bool,
    /// The recorded-answers layer: an escaped stack region whose inside the
    /// function compares as an address is no stack structure.
    pub regions_compared: bool,
}

/// What the layer infers for one function's tree.
#[derive(Debug, Clone, Default)]
pub struct Inferred {
    /// The inferred declaration of each variable of the tree, by index.
    pub vars: Vec<Option<Decl>>,
    /// The inferred declaration of each parameter, by its register.
    pub params: IdMap<VarId, Decl>,
    /// Arithmetic on a typed pointer, printed in its elements: the value,
    /// the pointer it steps from, and the step.
    pub steps: IdMap<ValueId, (ValueId, Step)>,
    /// Loads of the value of a typed pointer variable, with the width of
    /// the pointer's elements (`*(uintN_t **)address`).
    pub pointer_loads: IdMap<ValueId, u16>,
    /// The frame slots and globals the text names (`local_28`, `g_6b094`).
    pub named: Vec<Named>,
    /// Symbol names for named scalar globals when the image provides one
    /// (the field-types layer, keyed by index in `named`).
    pub named_symbols: HashMap<usize, String>,
    /// The address values of their accesses, with the slot.
    pub named_at: IdMap<ValueId, usize>,
    /// The exact-casts layer: accesses of a frame slot reused at several
    /// widths, by address value and width, with the slot (`local_28_32`).
    pub split_at: IdMap<(ValueId, u16), usize>,
    /// The use-types layer: loads narrower than the frame slot they read
    /// (its low bits, the slot holding only stores of its own width), by
    /// address value and width, with the slot: `(uint32_t)local_208`.
    pub narrow_at: IdMap<(ValueId, u16), usize>,
    /// The use-types layer: loads of a frame slot whose one store spills
    /// an entry value, by load, with that entry value: the load prints as
    /// the entry value, which never changes (`frame::forward_spills`).
    pub forwarded: IdMap<ValueId, ValueId>,
    /// The stores of those slots, which then print nothing.
    pub forwarded_stores: Vec<ValueId>,
    /// Address values of slots passed to a call (`&local_20`).
    pub taken: HashSet<ValueId>,
    /// Whether naming the frame rests on the assumption that a callee
    /// given a frame address touches only the object there.
    pub escapes_assumed: bool,
    /// The structures the struct-types layer declares (`struct_types`).
    pub structs: Vec<StructDef>,
    /// The address values of their field accesses: the pointer the field
    /// is relative to, the structure and the field's offset.
    pub fields: HashMap<ValueId, (ValueId, usize, u64)>,
    /// The field-types layer: values printed as `&base->field_<offset>`,
    /// either a field-address variable (`uint32_t *v3 = &v2->field_18;`) or
    /// an inline field address passed to a call (`f(&p->field_18)`).
    pub field_addrs: HashMap<ValueId, (ValueId, usize, u64)>,
    /// The field-types layer: fixed-address arrays of structures.
    pub struct_arrays: Vec<GlobalStructArray>,
    /// The field-types layer: addresses indexing a [`GlobalStructArray`].
    pub struct_array_at: HashMap<ValueId, StructArrayRef>,
    /// The field-types layer: single-definition scaled index variables whose
    /// RHS (`idx << k` or `idx * S`) prints unscaled (`idx`) because every
    /// printed use indexes one [`GlobalStructArray`].
    pub unscaled_vars: HashMap<ValueId, ValueId>,
    /// The field-types layer: local stack structures whose addresses escape.
    pub stack_structs: Vec<StackStruct>,
    /// The field-types layer: frame address values printed as `&local_<hex>`.
    pub stack_struct_addrs: HashMap<ValueId, usize>,
    /// The field-types layer: frame address values accessing a field of a
    /// local stack structure (`(stack_struct_index, relative_byte_offset)`).
    pub stack_struct_fields: HashMap<ValueId, (usize, u64)>,
    /// The propagated-types layer: the declared types of named slots and
    /// globals that hold only strings or values of one library type, by
    /// slot.
    pub named_types: IdMap<usize, String>,
    /// The array-types layer: loads of a typed pointer's value from a
    /// named global only ever so loaded, which is declared that pointer
    /// (`extern uint16_t *g_6b094;`) and printed by its name.
    pub named_pointers: HashSet<ValueId>,
    /// The array-types layer: arrays at fixed addresses no symbol names,
    /// each with the width of its elements (`extern uint64_t g_78bda0[];`).
    pub global_arrays: Vec<(u64, u16)>,
    /// The address values of their accesses: the array and the index
    /// (`g_78bda0[i]` for the 64 bits at `0x78bda0 + i * 8`).
    pub array_at: IdMap<ValueId, (usize, ValueId)>,
    /// The cast-types layer: named slots and globals that hold only one
    /// inferred pointer type, declared with it, by slot.
    pub named_decls: IdMap<usize, Decl>,
    /// The use-types layer: the data symbols that name globals and arrays,
    /// by address (`PyExc_TypeError` for `g_a37200`).
    pub symbols: HashMap<u64, String>,
    /// The use-types layer: the frame objects of several fields
    /// (`frame::frame_object`), by slot, with their structure.
    pub objects: HashMap<usize, usize>,
    /// The address values of their field accesses: the slot and the
    /// field's offset in the object.
    pub object_at: HashMap<ValueId, (usize, u64)>,
    /// The use-types layer: stores of 0 that write several fields or
    /// objects of the frame (`frame::split_zero_stores`), by store, with
    /// what each piece is printed as: a taken slot, or a field of an
    /// object (`local_110 = local_10c = 0;`).
    pub zero_stores: HashMap<ValueId, Vec<(usize, Option<StructField>)>>,
    /// The use-types layer: frame addresses inside an object that a
    /// prototype sizes, which the function lets go of, with the field
    /// that starts there (`&local_b8.field_20`).
    pub inner_fields: HashMap<ValueId, StructField>,
}

impl Inferred {
    pub fn var(&self, var: VarIx) -> Option<Decl> {
        self.vars.get(var as usize).copied().flatten()
    }

    pub fn param(&self, var: VarId) -> Option<Decl> {
        self.params.get(&var).copied()
    }

    /// The named slot or global an access of `bits` at `address` reads or
    /// writes, with its index.
    pub fn named_access(&self, address: ValueId, bits: u16) -> Option<(usize, &Named)> {
        if let Some(&index) = self.split_at.get(&(address, bits)) {
            return Some((index, self.named.get(index)?));
        }
        let &index = self.named_at.get(&address)?;
        let named = self.named.get(index)?;
        (named.bits == bits).then_some((index, named))
    }

    /// The slot whose address `address` is, when it is passed to a call.
    pub fn taken_slot(&self, address: ValueId) -> Option<(usize, &Named)> {
        if !self.taken.contains(&address) {
            return None;
        }
        let &index = self.named_at.get(&address)?;
        Some((index, self.named.get(index)?))
    }

    /// The pointer step `id` is, if any.
    pub fn step(&self, id: ValueId) -> Option<(ValueId, Step)> {
        self.steps.get(&id).copied()
    }

    /// The name of the array at `base`: its data symbol's, else `g_<hex>`.
    pub fn array_name(&self, base: u64) -> String {
        match self.symbols.get(&base) {
            Some(symbol) => symbol.clone(),
            None => format!("g_{base:x}"),
        }
    }

    /// The type a named slot or global is declared with.
    pub fn named_spelling(&self, index: usize) -> String {
        match self.named_types.get(&index) {
            Some(ty) => ty.clone(),
            None => self.named[index].spelling(),
        }
    }

    /// The printed identifier of a named slot or global: the name of the
    /// data symbol a global prints as (the use-types layer), else its symbol
    /// name when the image provides one (the field-types layer), else
    /// `local_<hex>` or `g_<hex>`.
    pub fn named_name(&self, index: usize) -> String {
        let named = &self.named[index];
        if let Place::Global(address) = named.place
            && let Some(symbol) = self.symbols.get(&address)
        {
            return symbol.clone();
        }
        match self.named_symbols.get(&index) {
            Some(name) => name.clone(),
            None => named.name(),
        }
    }

    /// The global struct-array field accessed at `address` with `bits`.
    pub fn struct_array_field(
        &self,
        address: ValueId,
        bits: u16,
    ) -> Option<(StructArrayRef, &GlobalStructArray, StructField)> {
        let entry = *self.struct_array_at.get(&address)?;
        if !entry.field {
            return None;
        }
        let array = self.struct_arrays.get(entry.array)?;
        let structure = self.structs.get(array.structure)?;
        let field = structure
            .fields
            .iter()
            .copied()
            .find(|f| f.offset == entry.offset && f.bits == bits)?;
        Some((entry, array, field))
    }

    /// The global struct-array element or field whose address `id` computes.
    pub fn struct_array_addr(
        &self,
        id: ValueId,
    ) -> Option<(StructArrayRef, &GlobalStructArray, Option<StructField>)> {
        let entry = *self.struct_array_at.get(&id)?;
        let array = self.struct_arrays.get(entry.array)?;
        let field = if entry.field {
            let structure = self.structs.get(array.structure)?;
            Some(
                structure
                    .fields
                    .iter()
                    .copied()
                    .find(|f| f.offset == entry.offset)?,
            )
        } else {
            None
        };
        Some((entry, array, field))
    }

    /// The unscaled index expression of a single-def scaled index variable.
    pub fn unscaled_var(&self, id: ValueId) -> Option<ValueId> {
        self.unscaled_vars.get(&id).copied()
    }

    /// The local stack structure field accessed at `address` with `bits`.
    pub fn stack_struct_field(
        &self,
        address: ValueId,
        bits: u16,
    ) -> Option<(usize, StackStruct, StructField)> {
        let &(ss_idx, rel) = self.stack_struct_fields.get(&address)?;
        let ss = *self.stack_structs.get(ss_idx)?;
        let structure = self.structs.get(ss.structure)?;
        let field = structure
            .fields
            .iter()
            .copied()
            .find(|f| f.offset == rel && f.bits == bits)?;
        Some((ss_idx, ss, field))
    }

    /// The local stack structure whose address `id` computes (`&local_<hex>`).
    pub fn stack_struct_addr(&self, id: ValueId) -> Option<(usize, StackStruct)> {
        let &ss_idx = self.stack_struct_addrs.get(&id)?;
        Some((ss_idx, *self.stack_structs.get(ss_idx)?))
    }
}

/// Who reads a value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum User {
    Value(ValueId),
    /// A terminator (by its block), a switch, a register set for a call
    /// (`u32::MAX`), or anything else that prints the value as it is.
    Whole(u32),
    /// A call that passes the value as an argument.
    Argument,
}

/// The readers of each value of a function, in the order they were first
/// found and each once.
type Readers = super::by_value::ByValue<User>;

struct Pass<'a> {
    function: &'a Function,
    tree: &'a Tree,
    users: Readers,
    /// The readers the text prints: `users` without the operands the HIR
    /// keeps for state the text does not show (a call's or a return's
    /// stack pointer and preserved registers).
    printed: Readers,
    /// The exact-casts layer: a narrow declaration reads only the readers
    /// the text prints.
    exact: bool,
    /// The array-types layer: a step by an index scaled by the element
    /// size is a whole number of elements.
    arrays: bool,
    /// The cast-types layer: a signed variable may also be compared for
    /// equality with another value of its width.
    casts: bool,
    /// The field-types layer: a constant the image names as an address is
    /// no step, and structure pointers step by their size.
    fields: bool,
    /// The constants the text prints as what they point at, and the data
    /// addresses the names layer found.
    constants: &'a super::literals::Constants,
    /// The use-types layer: the declaration rules of that layer (signed
    /// parameters, 128-bit elements, data names as pointers, arithmetic
    /// shifts as signed reads).
    uses: bool,
    /// The use-types layer over the cast-types layer: data symbols read and
    /// written at one width are named globals and arrays (`globals.rs`).
    symbols: bool,
}

/// A variable or a parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Owner {
    Var(VarIx),
    Param(VarId),
}

/// Infer the declarations of `tree`. `typed(var)` says whether a library
/// type already types a variable; `refinable(var)` says whether a variable's
/// library type is an untyped or byte pointer (`char *`, `void *`) that the
/// field-types layer may refine into a structure pointer when every field is
/// wider than a byte; `typed_param(register)` whether a register's entry
/// value cannot take a type: a library type types it, or the header does not
/// declare it as a parameter (any other entry value is the register
/// `include/zword.h` declares, whatever the text says).
pub fn infer(
    function: &Function,
    calls: &CallTable,
    tree: &Tree,
    typed: impl Fn(VarIx) -> bool,
    refinable: impl Fn(VarIx) -> bool,
    typed_param: impl Fn(VarId) -> bool,
    options: InferOptions<'_>,
) -> Inferred {
    let InferOptions {
        pointers,
        frame,
        exact,
        structs,
        propagate,
        arrays,
        casts,
        fields,
        uses,
        regions_compared,
    } = options;
    let mut pass = Pass {
        function,
        tree,
        users: Default::default(),
        printed: Default::default(),
        exact,
        arrays,
        casts,
        fields,
        constants: &calls.constants,
        uses,
        symbols: uses && casts,
    };
    pass.index(calls);
    let mut members: Vec<Vec<ValueId>> = vec![Vec::new(); tree.vars.len()];
    for (id, _) in function.values.iter().enumerate() {
        if let Some(var) = tree.var(id as ValueId)
            && let Some(slot) = members.get_mut(var as usize)
        {
            slot.push(id as ValueId);
        }
    }
    let var_defs: Vec<u32> = members.iter().map(|values| values.len() as u32).collect();
    let mut vars: Vec<Option<Decl>> = members
        .iter()
        .enumerate()
        .map(|(var, values)| {
            let info = tree.vars[var];
            if info.class != Class::Int || values.is_empty() || typed(var as VarIx) {
                return None;
            }
            if info.bits > 1 && pass.boolean(var as VarIx, values) {
                return Some(Decl::Bool);
            }
            pass.narrow(info.bits, values, Some(var as VarIx))
                .map(Decl::Uint)
        })
        .collect();
    // Signed 32-bit variables, among the 32-bit ones.
    for (var, values) in members.iter().enumerate() {
        let info = tree.vars[var];
        let width = match vars[var] {
            Some(Decl::Uint(32)) => 32,
            None if info.class == Class::Int && info.bits == 32 && !typed(var as VarIx) => 32,
            _ => continue,
        };
        if width == 32 && !values.is_empty() && pass.signed(var as VarIx, values, 32, false) {
            vars[var] = Some(Decl::Int32);
        }
    }
    // The cast-types layer: signed 64-bit variables, among the 64-bit ones
    // no rule above typed, by the same rule.
    if casts {
        for (var, values) in members.iter().enumerate() {
            let info = tree.vars[var];
            if vars[var].is_none()
                && info.class == Class::Int
                && info.bits == 64
                && !typed(var as VarIx)
                && !values.is_empty()
                && pass.signed(var as VarIx, values, 64, false)
            {
                vars[var] = Some(Decl::Int64);
            }
        }
    }
    let mut entry: Vec<(VarId, Vec<ValueId>)> = Vec::new();
    for (id, value) in function.values.iter().enumerate() {
        if let Op::LiveIn(var) = value.op
            && value.class == Class::Int
        {
            match entry.iter_mut().find(|(register, _)| *register == var) {
                Some((_, values)) => values.push(id as ValueId),
                None => entry.push((var, vec![id as ValueId])),
            }
        }
    }
    let mut inferred = Inferred::default();
    for (var, values) in &entry {
        if typed_param(*var) {
            continue;
        }
        let bits = function.value(values[0]).bits;
        if values.iter().any(|&id| function.value(id).bits != bits) {
            continue;
        }
        if let Some(width) = pass.narrow(bits, values, None) {
            inferred.params.insert(*var, Decl::Uint(width));
        }
        // The use-types layer: a parameter of 32 bits (or read only at its
        // low 32) or of 64 bits, read as a signed number by the rule of the
        // variables, is `int32_t` (`int64_t`). No join takes it: a phi
        // reader refuses it.
        if uses {
            let width = match inferred.params.get(var) {
                Some(Decl::Uint(32)) => 32,
                None if bits == 32 => 32,
                None if bits == 64 => 64,
                _ => continue,
            };
            if pass.signed(VarIx::MAX, values, width, true) {
                let decl = if width == 32 {
                    Decl::Int32
                } else {
                    Decl::Int64
                };
                inferred.params.insert(*var, decl);
            }
        }
    }
    // Pointers, among the variables and parameters no rule above typed.
    // Under the field-types layer, generic/byte pointers from library types
    // (`char *`, `void *`) also enter struct recovery so non-byte field
    // layouts refine them; any that do not become structures are dropped
    // before the plain pointer rule so their library type stays untouched.
    let mut nodes: Vec<(Owner, Vec<ValueId>)> = Vec::new();
    let mut refined: Vec<bool> = Vec::new();
    for (var, values) in members.into_iter().enumerate() {
        let info = tree.vars[var];
        if info.class == Class::Int && info.bits == 64 && vars[var].is_none() && !values.is_empty()
        {
            let is_typed = typed(var as VarIx);
            if !is_typed {
                nodes.push((Owner::Var(var as VarIx), values));
                refined.push(false);
            } else if fields && structs.is_some() && refinable(var as VarIx) {
                nodes.push((Owner::Var(var as VarIx), values));
                refined.push(true);
            }
        }
    }
    for (register, values) in entry {
        if !inferred.params.contains_key(&register)
            && !typed_param(register)
            && values.iter().all(|&id| function.value(id).bits == 64)
        {
            nodes.push((Owner::Param(register), values));
            refined.push(false);
        }
    }
    if !pointers {
        nodes.clear();
        refined.clear();
    }
    let sp = (0..function.vars.len())
        .filter_map(|index| VarId::try_from(index).ok())
        .find(|&var| matches!(function.var_name(var).as_str(), "rsp" | "sp" | "esp"));
    // Pointers to structures (struct-types layer), before the pointer rule,
    // which then skips them. `structs` is the function's entry address,
    // which names them.
    if let Some(entry) = structs {
        // The use-types layer: candidates a global joins.
        let joins = if uses && casts {
            pass.global_joins(calls, &nodes)
        } else {
            globals::GlobalJoins::default()
        };
        let typed = pass.structs(&nodes, &refined, entry, sp, &joins, &mut inferred);
        for &(owner, decl) in &typed {
            match owner {
                Owner::Var(var) => vars[var as usize] = Some(decl),
                Owner::Param(register) => {
                    inferred.params.insert(register, decl);
                }
            }
        }
        let mut keep = refined.into_iter();
        nodes.retain(|(owner, _)| {
            let is_refined = keep.next().unwrap_or(false);
            !is_refined && !typed.iter().any(|(typed, _)| typed == owner)
        });
    }
    for (owner, bits) in pass.pointers(calls, &nodes, &mut inferred) {
        match owner {
            Owner::Var(var) => vars[var as usize] = Some(Decl::Pointer(bits)),
            Owner::Param(register) => {
                inferred.params.insert(register, Decl::Pointer(bits));
            }
        }
    }
    inferred.vars = vars;
    if fields && let Some(entry) = structs {
        pass.nested_field_structs(entry, &typed, &mut inferred);
        pass.typed_pointer_fields(&typed, &mut inferred);
    }
    if pointers {
        let arm32 = frame.as_ref().is_some_and(|frame| frame.arm32_stack);
        let sp = (0..function.vars.len())
            .filter_map(|index| VarId::try_from(index).ok())
            .find(|&var| {
                ["rsp", "sp", "esp"]
                    .iter()
                    .any(|name| function.var_is(var, name))
                    || (arm32 && function.var_is(var, "arm_r13"))
            });
        pass.named_memory(
            calls,
            sp,
            frame.as_ref(),
            exact,
            uses,
            regions_compared,
            structs,
            &mut inferred,
        );
        pass.symbol_names(calls, &mut inferred);
    }
    // The propagated-types layer, over what the rules above decided.
    if let Some(inputs) = propagate {
        pass.propagate(calls, &inputs, &typed, &mut inferred);
    }
    if arrays {
        pass.pointer_globals(&mut inferred);
        pass.global_arrays(calls, &mut inferred);
    }
    if fields
        && arrays
        && let Some(entry) = structs
    {
        pass.global_struct_arrays(calls, entry, &typed, &var_defs, &mut inferred);
    }
    if casts && pointers {
        pass.pointer_slots(&mut inferred);
    }
    inferred
}

mod frame;
mod globals;
mod rules;

#[path = "struct_types.rs"]
mod structs;

#[path = "propagated_types.rs"]
mod propagated;

#[path = "cast_slots.rs"]
mod cast_slots;

/// Union-find root.
fn find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

impl Pass<'_> {
    fn index(&mut self, calls: &CallTable) {
        let function = self.function;
        let push = |users: &mut Readers, operand: ValueId, user: User| users.push(operand, user);
        let mut operands = Vec::new();
        for (index, block) in function.blocks.iter().enumerate() {
            for &id in block.phis.iter().chain(&block.body) {
                let value = function.value(id);
                value
                    .op
                    .for_each_operand(|operand| push(&mut self.users, operand, User::Value(id)));
                if let Op::Phi { inputs, .. } = &value.op {
                    for &(_, input) in inputs.iter() {
                        push(&mut self.users, input, User::Value(id));
                        push(&mut self.printed, input, User::Value(id));
                    }
                } else {
                    emit::printed_operands(function, calls, id, &mut operands);
                    for &operand in &operands {
                        push(&mut self.users, operand, User::Value(id));
                        push(&mut self.printed, operand, User::Value(id));
                    }
                }
            }
            // A tail call's arguments are arguments; anything else a
            // terminator reads it reads whole.
            let tail = match &block.term {
                Terminator::TailCall { site, .. } => Some((
                    calls.of_block(index as u32),
                    match site.target {
                        Target::Indirect { value } => Some(value),
                        Target::Direct { .. } => None,
                    },
                )),
                _ => None,
            };
            match tail {
                Some((call, target)) => {
                    if let Some(call) = call {
                        for arg in &call.args {
                            push(&mut self.users, arg.value, User::Argument);
                            push(&mut self.printed, arg.value, User::Argument);
                        }
                    }
                    if let Some(target) = target {
                        push(&mut self.users, target, User::Whole(index as u32));
                        push(&mut self.printed, target, User::Whole(index as u32));
                    }
                    let args: Vec<ValueId> = call
                        .map(|call| call.args.iter().map(|arg| arg.value).collect())
                        .unwrap_or_default();
                    block.term.for_each_operand(|operand| {
                        if !args.contains(&operand) {
                            push(&mut self.users, operand, User::Whole(index as u32));
                        }
                    });
                }
                None => {
                    block.term.for_each_operand(|operand| {
                        push(&mut self.users, operand, User::Whole(index as u32))
                    });
                    emit::terminator_operands(function, calls, index as u32, &mut operands);
                    for &operand in &operands {
                        push(&mut self.users, operand, User::Whole(index as u32));
                        push(&mut self.printed, operand, User::Whole(index as u32));
                    }
                }
            }
        }
        // A call whose arguments are hidden still passes them whole; a
        // register set for a call is no argument.
        for call in &calls.calls {
            for arg in &call.args {
                push(&mut self.users, arg.value, User::Argument);
                push(&mut self.printed, arg.value, User::Argument);
            }
            if let Some(arg) = call.carried {
                push(&mut self.users, arg.value, User::Whole(u32::MAX));
                push(&mut self.printed, arg.value, User::Whole(u32::MAX));
            }
        }
        let mut sels = Vec::new();
        switch_selectors(&self.tree.nodes, &mut sels);
        for sel in sels {
            push(&mut self.users, sel, User::Whole(u32::MAX));
            push(&mut self.printed, sel, User::Whole(u32::MAX));
        }
        self.users.settle_unique();
        self.printed.settle_unique();
    }

    fn users(&self, id: ValueId) -> &[User] {
        self.users.of(id)
    }

    /// A constant printed as a literal, as a signed number of bytes.
    fn constant(&self, id: ValueId) -> Option<i64> {
        match self.function.value(id).op {
            Op::Const(constant) if self.tree.var(id).is_none() => {
                Some(constant.get() as u64 as i64)
            }
            _ => None,
        }
    }

    /// The field-types layer: whether `id` is a constant the image names as
    /// an address (a string, a data object, mapped data). Added to a value,
    /// it is the base the value indexes, never a step of that value.
    fn image_address(&self, id: ValueId) -> bool {
        self.fields && self.constant(id).is_some() && self.constants.image_address(id)
    }

    /// How `reader` steps from `pointer`: a constant number of bytes, or
    /// an integer value added.
    fn step_of(
        &self,
        reader: ValueId,
        pointer: ValueId,
        node_of: &IdMap<ValueId, usize>,
    ) -> Option<Stepped> {
        self.step_of_with_index(reader, pointer, node_of, &[])
    }

    /// The field-types layer: whether `value` is an inline addition or
    /// subtraction anchored on a node already identified as a pointer.
    fn is_inline_ptr_step(
        &self,
        value: ValueId,
        node_of: &HashMap<ValueId, usize>,
        has_ptr: &[bool],
    ) -> bool {
        if self.tree.var(value).is_some() {
            return false;
        }
        let is_ptr = |id: ValueId| {
            node_of
                .get(&id)
                .is_some_and(|&node| has_ptr.get(node).copied().unwrap_or(false))
        };
        match self.function.value(value).op {
            Op::Bin(BinaryOp::Add, a, b) => (is_ptr(a) && !is_ptr(b)) || (is_ptr(b) && !is_ptr(a)),
            Op::Bin(BinaryOp::Subtract, a, b) => {
                is_ptr(a) && self.constant(b).is_some() && !self.image_address(b)
            }
            _ => false,
        }
    }

    /// The field-types layer: classify which pointer-candidate nodes behave as
    /// pointers (rather than 64-bit integer indexes or counters) so `p + idx`
    /// can be recognized when both `p` and `idx` are 64-bit variables.
    fn compute_pointer_nodes(
        &self,
        nodes: &[(Owner, Vec<ValueId>)],
        node_of: &HashMap<ValueId, usize>,
    ) -> Vec<bool> {
        if !self.fields {
            return Vec::new();
        }
        let function = self.function;
        let small_nonzero = |id: ValueId| {
            self.constant(id)
                .is_some_and(|c| c >= 1 && (c as u128) < MIN_GLOBAL)
        };
        // Pass 1: direct dereferences and constant-offset dereferences.
        let mut direct_ptr = vec![false; nodes.len()];
        for (index, (_, values)) in nodes.iter().enumerate() {
            'node: for &member in values {
                for &user in self.printed.of(member) {
                    let User::Value(reader) = user else {
                        continue;
                    };
                    if self.access_width(reader, member).is_some() {
                        direct_ptr[index] = true;
                        break 'node;
                    }
                    if matches!(
                        function.value(reader).op,
                        Op::Bin(BinaryOp::Add | BinaryOp::Subtract, ..)
                    ) && self.tree.var(reader).is_none()
                        && matches!(
                            self.step_of(reader, member, node_of),
                            Some(Stepped::Bytes(_))
                        )
                        && self.printed.of(reader).iter().any(|&next| {
                            matches!(
                                next,
                                User::Value(access) if self.access_width(access, reader).is_some()
                            )
                        })
                    {
                        direct_ptr[index] = true;
                        break 'node;
                    }
                }
            }
        }
        // Pass 2: nodes with unmistakable integer-counter / index behavior.
        let mut clearly_int = vec![false; nodes.len()];
        for (index, (owner, values)) in nodes.iter().enumerate() {
            if direct_ptr[index] {
                continue;
            }
            let mut is_int = false;
            for &member in values {
                if let Owner::Var(_) = owner {
                    match &function.value(member).op {
                        Op::Const(c) if c.get() >= 1 && c.get() < MIN_GLOBAL => is_int = true,
                        Op::Ext { .. } => is_int = true,
                        Op::Phi { inputs, .. }
                            if inputs.iter().any(|&(_, input)| small_nonzero(input)) =>
                        {
                            is_int = true;
                        }
                        _ => {}
                    }
                }
                for &user in self.printed.of(member) {
                    if let User::Value(reader) = user {
                        match function.value(reader).op {
                            Op::Cmp { a, b, .. } => {
                                let other = if a == member { b } else { a };
                                if small_nonzero(other) {
                                    is_int = true;
                                }
                            }
                            Op::Bin(
                                BinaryOp::Multiply
                                | BinaryOp::ShiftLeft
                                | BinaryOp::X86ShiftLeft
                                | BinaryOp::ShiftRight
                                | BinaryOp::X86ShiftRight
                                | BinaryOp::ShiftArithmeticRight
                                | BinaryOp::X86ShiftArithmeticRight,
                                ..,
                            ) => is_int = true,
                            _ => {}
                        }
                    }
                }
            }
            clearly_int[index] = is_int;
        }
        // Pass 3: dereferenced `node + non_pointer_expr` / `node + clearly_int`.
        let mut has_ptr = direct_ptr.clone();
        for (index, (_, values)) in nodes.iter().enumerate() {
            if has_ptr[index] || clearly_int[index] {
                continue;
            }
            'seed: for &member in values {
                for &user in self.printed.of(member) {
                    let User::Value(reader) = user else {
                        continue;
                    };
                    let Op::Bin(BinaryOp::Add, a, b) = function.value(reader).op else {
                        continue;
                    };
                    if (a == member) == (b == member) || self.tree.var(reader).is_some() {
                        continue;
                    }
                    let derefed = self.printed.of(reader).iter().any(|&next| {
                        matches!(
                            next,
                            User::Value(access) if self.access_width(access, reader).is_some()
                        )
                    });
                    if !derefed {
                        continue;
                    }
                    let other = if a == member { b } else { a };
                    if self.image_address(other) {
                        continue;
                    }
                    let index_like = match node_of.get(&other) {
                        Some(&other_node) => clearly_int[other_node],
                        None => !self.is_inline_ptr_step(other, node_of, &direct_ptr),
                    };
                    if index_like {
                        has_ptr[index] = true;
                        break 'seed;
                    }
                }
            }
        }
        // Pass 4: propagate pointer classification across phis and `ptr + non_ptr`.
        for _ in 0..8 {
            let mut changed = false;
            for (index, (owner, values)) in nodes.iter().enumerate() {
                if !matches!(owner, Owner::Var(_)) {
                    continue;
                }
                for &member in values {
                    match &function.value(member).op {
                        Op::Phi { inputs, .. } => {
                            if !has_ptr[index] && !clearly_int[index] {
                                let from_ptr = inputs.iter().any(|&(_, input)| {
                                    node_of.get(&input).is_some_and(|&other| has_ptr[other])
                                        || self.is_inline_ptr_step(input, node_of, &has_ptr)
                                });
                                if from_ptr {
                                    has_ptr[index] = true;
                                    changed = true;
                                }
                            }
                            if has_ptr[index] {
                                for &(_, input) in inputs.iter() {
                                    if let Some(&other) = node_of.get(&input)
                                        && !has_ptr[other]
                                        && !clearly_int[other]
                                    {
                                        has_ptr[other] = true;
                                        changed = true;
                                    }
                                }
                            }
                        }
                        Op::Bin(BinaryOp::Add, a, b) if !has_ptr[index] && !clearly_int[index] => {
                            let pa = node_of.get(a).is_some_and(|&n| has_ptr[n]);
                            let pb = node_of.get(b).is_some_and(|&n| has_ptr[n]);
                            if (pa && !pb && !self.image_address(*b))
                                || (pb && !pa && !self.image_address(*a))
                            {
                                has_ptr[index] = true;
                                changed = true;
                            }
                        }
                        Op::Bin(BinaryOp::Subtract, a, b)
                            if !has_ptr[index]
                                && !clearly_int[index]
                                && node_of.get(a).is_some_and(|&n| has_ptr[n])
                                && self.constant(*b).is_some()
                                && !self.image_address(*b) =>
                        {
                            has_ptr[index] = true;
                            changed = true;
                        }
                        _ => {}
                    }
                }
            }
            if !changed {
                break;
            }
        }
        has_ptr
    }

    /// How `reader` steps from `pointer`, admitting a 64-bit integer index
    /// variable under `self.fields` when `has_ptr` distinguishes pointer and
    /// index.
    fn step_of_with_index(
        &self,
        reader: ValueId,
        pointer: ValueId,
        node_of: &HashMap<ValueId, usize>,
        has_ptr: &[bool],
    ) -> Option<Stepped> {
        match self.function.value(reader).op {
            Op::Bin(BinaryOp::Add, a, b) if (a == pointer) != (b == pointer) => {
                let other = if a == pointer { b } else { a };
                if self.image_address(other) {
                    return None;
                }
                if let Some(bytes) = self.constant(other) {
                    return Some(Stepped::Bytes(bytes));
                }
                if let Some(&other_node) = node_of.get(&other) {
                    if !self.fields || has_ptr.is_empty() {
                        return None;
                    }
                    let ptr_is_ptr = node_of
                        .get(&pointer)
                        .is_some_and(|&node| has_ptr.get(node).copied().unwrap_or(false));
                    if !ptr_is_ptr || has_ptr.get(other_node).copied().unwrap_or(false) {
                        return None;
                    }
                    return Some(Stepped::Integer(other));
                }
                if self.fields
                    && !has_ptr.is_empty()
                    && self.is_inline_ptr_step(other, node_of, has_ptr)
                {
                    return None;
                }
                Some(Stepped::Integer(other))
            }
            Op::Bin(BinaryOp::Subtract, a, b)
                if a == pointer && b != pointer && !self.image_address(b) =>
            {
                self.constant(b)
                    .map(|bytes| Stepped::Bytes(bytes.wrapping_neg()))
            }
            _ => None,
        }
    }

    /// The array-types layer: a named global every access of which is a
    /// load of a typed pointer's value, all of one element width, is
    /// declared that pointer; its loads print as its name, without the
    /// `*(uintN_t **)` they would need otherwise. A global any store
    /// writes, or loaded as pointers of two widths, is left as it is.
    fn pointer_globals(&self, inferred: &mut Inferred) {
        let mut loads: HashMap<usize, (Option<u16>, Vec<ValueId>)> = HashMap::default();
        for (index, value) in self.function.values.iter().enumerate() {
            let id = index as ValueId;
            let (address, load) = match value.op {
                Op::Load { addr, .. } => (addr, true),
                Op::Store { addr, .. } => (addr, false),
                _ => continue,
            };
            let Some(&slot) = inferred.named_at.get(&address) else {
                continue;
            };
            let entry = loads.entry(slot).or_insert((None, Vec::new()));
            match inferred.pointer_loads.get(&id) {
                Some(&width) if load && entry.0.is_none_or(|known| known == width) => {
                    entry.0 = Some(width);
                    entry.1.push(id);
                }
                // A store, a plain load or another width: refused.
                _ => entry.0 = Some(0),
            }
        }
        let mut slots: Vec<_> = loads.into_iter().collect();
        slots.sort_unstable_by_key(|(slot, _)| *slot);
        for (slot, (width, ids)) in slots {
            let Some(width @ (8 | 16 | 32 | 64)) = width else {
                continue;
            };
            let Some(named) = inferred.named.get(slot) else {
                continue;
            };
            if !matches!(named.place, Place::Global(_))
                || named.bits != 64
                || named.split
                || inferred.named_types.contains_key(&slot)
                || inferred.split_at.values().any(|&other| other == slot)
            {
                continue;
            }
            inferred
                .named_types
                .insert(slot, format!("uint{width}_t *"));
            inferred.named_pointers.extend(ids);
        }
    }

    /// The array-types layer: `value` as an index scaled by 2, 4 or 8 bytes
    /// (`i * 4`, `i << 2`), printed only where it is added to a pointer:
    /// the index and the scale. The scaled value has no variable and one
    /// printed reader, so printing `p[i]` leaves nothing of it out.
    fn scaled_index(&self, value: ValueId) -> Option<(ValueId, u64)> {
        if !self.arrays || self.tree.var(value).is_some() {
            return None;
        }
        let shown = self.function.value(value);
        if shown.class != Class::Int || shown.bits != 64 {
            return None;
        }
        let (index, bytes) = match shown.op {
            Op::Bin(BinaryOp::Multiply, a, b) => match (self.constant(a), self.constant(b)) {
                (None, Some(c)) => (a, c),
                (Some(c), None) => (b, c),
                _ => return None,
            },
            Op::Bin(BinaryOp::ShiftLeft | BinaryOp::X86ShiftLeft, a, b) => {
                match (self.constant(a), self.constant(b)) {
                    (None, Some(k @ 1..=3)) => (a, 1i64 << k),
                    _ => return None,
                }
            }
            _ => return None,
        };
        if !matches!(bytes, 2 | 4 | 8) || self.function.value(index).bits != 64 {
            return None;
        }
        match self.printed.of(value) {
            [User::Value(_)] => Some((index, bytes as u64)),
            _ => None,
        }
    }

    /// Whether a value read as an address by `access` is its address (not
    /// the value stored), and the width of the access.
    fn access_width(&self, access: ValueId, address: ValueId) -> Option<u16> {
        let value = self.function.value(access);
        match value.op {
            Op::Load { addr, .. } if addr == address => Some(value.bits),
            Op::Store { addr, v, .. } if addr == address && v != address => {
                Some(self.function.value(v).bits)
            }
            _ => None,
        }
    }

    /// Whether `id` is an integer operation the text prints as one: given to
    /// a pointer variable, it is converted by a cast.
    fn integer(&self, id: ValueId) -> bool {
        let value = self.function.value(id);
        value.class == Class::Int
            && value.bits == 64
            && matches!(
                value.op,
                Op::Bin(..)
                    | Op::Ext { .. }
                    | Op::Select { .. }
                    | Op::Const(_)
                    | Op::Load { .. }
                    | Op::LiveIn(_)
                    | Op::Not(_)
                    | Op::Neg(_)
                    | Op::Insert { .. }
            )
    }

    /// Whether `reader` passes `value` to a call, other than as the target.
    fn passes(&self, reader: ValueId, value: ValueId) -> bool {
        matches!(&self.function.value(reader).op, Op::Call(site)
            if !matches!(site.target, Target::Indirect { value: target } if target == value))
    }
}

/// How a pointer value steps from another.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stepped {
    /// A constant number of bytes.
    Bytes(i64),
    /// An integer value added.
    Integer(ValueId),
}

/// The selectors of every switch of the tree.
fn switch_selectors(nodes: &[Node], out: &mut Vec<ValueId>) {
    for node in nodes {
        match node {
            Node::Switch {
                sel,
                cases,
                default,
                ..
            } => {
                out.push(*sel);
                for case in cases {
                    switch_selectors(&case.body, out);
                }
                if let Some(default) = default {
                    switch_selectors(default, out);
                }
            }
            Node::If { then_, else_, .. } => {
                switch_selectors(then_, out);
                switch_selectors(else_, out);
            }
            Node::While { prelude, body, .. } => {
                switch_selectors(prelude, out);
                switch_selectors(body, out);
            }
            Node::DoWhile { body, .. } | Node::Loop { body, .. } => switch_selectors(body, out),
            _ => {}
        }
    }
}
