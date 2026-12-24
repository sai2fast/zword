//! The classes of a Delphi program, and which class a virtual call's object
//! has.
//!
//! The run-time library keeps a table for every class (the VMT) in the code
//! section: its name, size and parent, its virtual and dynamic methods and,
//! for forms, its published fields with their classes and its published
//! methods with their names. A pointer to a table is the class itself, and
//! the first word of each of its objects. The table is found by the pointer
//! to itself it starts with, 76 bytes before the address everyone uses.
//!
//! From these tables come
//!
//! - functions nothing calls directly ([`Classes::methods`]);
//! - the class of the object of a virtual call ([`Classes::sites`]), and with
//!   it the methods that call may reach: those of the class and of every
//!   class derived from it.
//!
//! The class of an object is followed from where it is sure: the first
//! argument of a method, a published field, a constructor called with a class
//! the program names. It goes through registers, frame slots, global
//! variables, fields and direct calls, over the whole program, until nothing
//! changes. Pascal is typed: a variable, field, parameter or result has one
//! declared class, and so has a register that holds the same expression on
//! every way to its use. A value nothing is known about therefore takes
//! nothing back, and a place that gets objects of several classes has the
//! nearest class all of them derive from. That is the declared class or one
//! derived from it. A type cast can break the rule, so the class of a call's
//! object is inferred, not proven.
//!
//! What a call passes does not depend on finding the declared class itself:
//! a method is declared once, where its slot first appears, and every class
//! below overrides it with the same parameters ([`Classes::declared`]).

use std::{
    cell::Cell,
    collections::{BTreeMap, BTreeSet, HashMap, HashSet},
};

use iced_x86::{
    Code, Decoder, DecoderOptions, FlowControl, Instruction, InstructionInfoFactory, Mnemonic,
    OpAccess, OpKind, Register,
};

use crate::directx7::INTERFACES;
use crate::image::Image;

/// From the pointer to itself a class table starts with to the address that
/// stands for the class.
const SELF_POINTER: u32 = 76;
/// The most a table's own name lies behind it.
const MAX_TABLE: u32 = 0x4000;
/// Rounds in which the classes of variables, fields, arguments and results
/// are followed through the program; after them nothing is kept.
const MAX_ROUNDS: usize = 24;
/// Bounds on what one image may make this do. Past any of them there are no
/// classes, or no class for any object: part of an answer could be wrong.
const MAX_CLASSES: usize = 1 << 14;
/// Rows of all class tables together.
const MAX_ENTRIES: usize = 1 << 20;
/// Instructions, and ways between them, of all functions together.
const MAX_CODE: usize = 1 << 23;
/// Instructions followed, places joined and methods looked up in all rounds.
const MAX_WORK: usize = 1 << 29;
/// Instructions of one function that is followed.
const MAX_INSTRUCTIONS: usize = 1 << 15;
/// Rows of one jump table.
const MAX_ROWS: u32 = 1024;
/// Frame slots known at one place of a function; others are forgotten.
const MAX_SLOTS: usize = 256;

/// How many pushed values are kept for the arguments of a call.
const MAX_PUSHES: usize = 16;

/// `@IntfClear`: it releases the interface at `[eax]`, clears it, and gives
/// EAX and the pushes back.
const INTF_CLEAR: &[u8] = &[
    0x8b, 0x10, 0x85, 0xd2, 0x74, 0x0e, 0xc7, 0x00, 0x00, 0x00, 0x00, 0x00, 0x50, 0x52, 0x8b, 0x02,
    0xff, 0x50, 0x08, 0x58, 0xc3,
];
/// Parents of one class.
const MAX_PARENTS: usize = 64;

/// One class table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Class {
    pub(crate) name: String,
    /// Bytes of an object.
    size: u32,
    parent: Option<u32>,
    /// Virtual methods by their offset in the table. Those every class has
    /// are at negative ones.
    virtuals: BTreeMap<i32, u32>,
    /// Methods called by number (`message` and `dynamic` ones).
    dynamics: BTreeMap<u16, u32>,
    /// The classes of the published fields by their offset in the object.
    fields: BTreeMap<u32, u32>,
    /// Published methods and their names.
    published: Vec<(u32, String)>,
    /// The event fields by their offset in the object: the words (Self and
    /// one per parameter) of the handler they are called with, or `None`
    /// when the handler is refused or the offset is named twice.
    events: BTreeMap<u32, Option<u8>>,
}

/// The object a method call goes to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Site {
    pub(crate) class: u32,
    pub(crate) slot: Slot,
}

impl Site {
    /// A number for the class and slot that no address of the image is.
    pub(crate) fn key(self) -> u64 {
        let (kind, slot) = match self.slot {
            Slot::Virtual(offset) => (1, offset as u16),
            Slot::Dynamic(number) => (2, number),
        };
        kind << 48 | u64::from(slot) << 32 | u64::from(self.class)
    }
}

/// The key of the methods of every class with the number, as [`Site::key`]
/// gives one (kind 3, no class).
pub(crate) fn numbered_key(number: u16) -> u64 {
    3 << 48 | u64::from(number) << 32
}

/// Which method of the class is called.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Slot {
    /// By its offset in the class table.
    Virtual(i32),
    /// By its number.
    Dynamic(u16),
}

/// An object type: its cell holds the cell's address + 12, then the size of
/// an object, the table pointer `P` (the object's word at `P`, which the
/// code loads to call the methods) and the methods by slot / 4.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ObjectType {
    pointer: u32,
    methods: Vec<u32>,
}

/// Most methods of one object type.
const MAX_OBJECT_METHODS: usize = 256;
/// Most distinct methods at one slot that are summarized (the same limit as
/// the callers of [`Classes::object_methods`] use).
const MAX_SLOT_METHODS: usize = 256;
/// Largest object of an object type.
const MAX_OBJECT_SIZE: u32 = 1 << 20;

#[derive(Debug, Default)]
pub(crate) struct Classes {
    by_address: BTreeMap<u32, Class>,
    /// The methods of the object types of the code, by table pointer.
    objects: HashMap<u32, Vec<Vec<u32>>>,
    derived: HashMap<u32, Vec<u32>>,
    /// Routines in virtual slots at different offsets.
    shared: HashSet<u32>,
    /// The words of the event at each offset, when every class with one
    /// there agrees (`None` when they do not).
    events: HashMap<u32, Option<u8>>,
}

/// The object type whose cell is at `cell`, if the cell and its words are
/// one: the methods run from `cell + 12` up to a none word (0 or -1) or to
/// the next cell. Every word read is charged to the budget.
fn read_object(memory: &Memory, cell: u32, budget: &mut usize) -> Option<ObjectType> {
    let at = |offset: u32| cell.wrapping_add(offset);
    if memory.word(cell)? != at(12) {
        return None;
    }
    let size = memory.word(at(4))?;
    let pointer = memory.word(at(8))?;
    if !(4..=MAX_OBJECT_SIZE).contains(&size)
        || (pointer as i32) < 0
        || u64::from(pointer) + 4 > u64::from(size)
    {
        return None;
    }
    // The methods end at the first word that is no code address, or that
    // is the cell of the next type (`+ 12`) or a type cell of its own (`+ 4`).
    let mut methods = Vec::new();
    let mut method_at = at(12);
    let mut too_many = false;
    while let Some(word) = memory.word(method_at) {
        if word == method_at.wrapping_add(4)
            || word == method_at.wrapping_add(12)
            || word == 0
            || word == u32::MAX
            || memory.at(word).is_none()
        {
            break;
        }
        methods.push(word);
        if methods.len() > MAX_OBJECT_METHODS {
            too_many = true;
            break;
        }
        method_at = method_at.wrapping_add(4);
    }
    *budget = budget.saturating_sub(methods.len() + 1);
    if too_many || methods.is_empty() {
        return None;
    }
    Some(ObjectType { pointer, methods })
}

/// The mapped bytes of the image that classes and code are read from.
struct Memory {
    code: Vec<(u64, Vec<u8>)>,
    data: Vec<(u32, u32)>,
}

impl Memory {
    fn at(&self, address: u32) -> Option<&[u8]> {
        self.code.iter().find_map(|(start, bytes)| {
            let at = u64::from(address).checked_sub(*start)?;
            bytes.get(usize::try_from(at).ok()?..)
        })
    }

    fn word(&self, address: u32) -> Option<u32> {
        let bytes = self.at(address)?.first_chunk::<4>()?;
        Some(u32::from_le_bytes(*bytes))
    }

    fn half(&self, address: u32) -> Option<u16> {
        let bytes = self.at(address)?.first_chunk::<2>()?;
        Some(u16::from_le_bytes(*bytes))
    }

    /// A string of one length byte and that many bytes: an identifier, with
    /// the generic and nested names of later compilers.
    fn name(&self, address: u32) -> Option<String> {
        let bytes = self.at(address)?;
        let length = usize::from(*bytes.first()?);
        let text = bytes.get(1..1 + length)?;
        let first = *text.first()?;
        ((first.is_ascii_alphabetic() || first == b'_')
            && text
                .iter()
                .all(|byte| byte.is_ascii_alphanumeric() || b"_.<>,".contains(byte)))
        .then(|| String::from_utf8_lossy(text).into_owned())
    }

    /// Whether the address is in a writable segment.
    fn is_data(&self, address: u32) -> bool {
        self.data
            .iter()
            .any(|&(start, size)| address >= start && address - start < size)
    }
}

impl Classes {
    /// The class tables of the image's code.
    fn read(memory: &Memory) -> Self {
        let mut by_address = BTreeMap::new();
        let mut pending = Vec::new();
        let mut budget = MAX_ENTRIES;
        let mut kinds = Kinds::default();
        let mut objects: HashMap<u32, Vec<Vec<u32>>> = HashMap::new();
        for (start, bytes) in &memory.code {
            for (at, word) in bytes.as_chunks::<4>().0.iter().enumerate() {
                let address = (*start as u32).wrapping_add(at as u32 * 4);
                let class = u32::from_le_bytes(*word);
                if budget == 0 || by_address.len() > MAX_CLASSES {
                    return Self::default();
                }
                if class == address.wrapping_add(SELF_POINTER)
                    && let Some((table, properties)) =
                        read_class(memory, class, &mut budget, &mut kinds)
                {
                    by_address.insert(class, table);
                    pending.push((class, properties));
                }
                if let Some(object) = read_object(memory, address, &mut budget) {
                    objects
                        .entry(object.pointer)
                        .or_default()
                        .push(object.methods);
                }
            }
        }
        let events = settle_events(&mut by_address, pending, &kinds.by_name);
        let mut classes = Self {
            by_address,
            objects,
            derived: HashMap::new(),
            shared: HashSet::new(),
            events,
        };
        let mut offsets: HashMap<u32, i32> = HashMap::new();
        for table in classes.by_address.values() {
            for (&offset, &method) in &table.virtuals {
                if *offsets.entry(method).or_insert(offset) != offset {
                    classes.shared.insert(method);
                }
            }
        }
        let all: Vec<u32> = classes.by_address.keys().copied().collect();
        for class in all {
            for parent in classes.line(class) {
                classes.derived.entry(parent).or_default().push(class);
            }
        }
        classes
    }

    pub(crate) fn get(&self, class: u32) -> Option<&Class> {
        self.by_address.get(&class)
    }

    /// The methods at `slot` of the object types whose table pointer is
    /// `pointer`; empty when one of them has no method there.
    pub(crate) fn object_methods(&self, pointer: u32, slot: u32) -> BTreeSet<u32> {
        if slot % 4 != 0 {
            return BTreeSet::new();
        }
        let index = (slot / 4) as usize;
        let mut found = BTreeSet::new();
        for methods in self.objects.get(&pointer).into_iter().flatten() {
            match methods.get(index) {
                Some(&method) => {
                    found.insert(method);
                }
                None => return BTreeSet::new(),
            }
            // Too many to summarize: the caller gives up on any such set,
            // so a truncated one must not be returned.
            if found.len() > MAX_SLOT_METHODS {
                return BTreeSet::new();
            }
        }
        found
    }

    /// The methods of every object type, which the pass reads.
    fn object_method_addresses(&self) -> impl Iterator<Item = u32> + '_ {
        self.objects.values().flatten().flatten().copied()
    }

    /// The words of the event field at `offset` of an object of `class`.
    /// The field is declared in a parent, and published by the classes that
    /// derive from it: every class that has it at `offset`, of the class and
    /// its descendants and of the parents large enough to hold it, must give
    /// the same words. `spend` is charged the work of the lookup.
    pub(crate) fn event(&self, class: u32, offset: u32, spend: impl Fn(usize)) -> Option<u8> {
        spend(MAX_PARENTS);
        let table = self.by_address.get(&class)?;
        let end = offset.checked_add(8)?;
        if end > table.size {
            return None;
        }
        let mut candidates = self.derived.get(&class).cloned().unwrap_or_default();
        for parent in self.line(class).into_iter().skip(1) {
            if self
                .by_address
                .get(&parent)
                .is_some_and(|parent| parent.size >= end)
            {
                candidates.push(parent);
            }
        }
        spend(candidates.len());
        let mut agreed: Option<Option<u8>> = None;
        for candidate in candidates {
            let Some(words) = self
                .by_address
                .get(&candidate)
                .and_then(|t| t.events.get(&offset))
            else {
                continue;
            };
            match agreed {
                None => agreed = Some(*words),
                Some(seen) if seen == *words => {}
                Some(_) => return None,
            }
        }
        agreed.flatten()
    }

    /// The words of the event at `offset` when every class with one there
    /// has the same.
    pub(crate) fn any_event(&self, offset: u32) -> Option<u8> {
        self.events.get(&offset).copied().flatten()
    }

    /// A class and its parents, itself first.
    fn line(&self, class: u32) -> Vec<u32> {
        let mut line = Vec::new();
        let mut next = Some(class);
        while let Some(class) = next
            && line.len() < MAX_PARENTS
            && !line.contains(&class)
            && let Some(table) = self.by_address.get(&class)
        {
            line.push(class);
            next = table.parent;
        }
        line
    }

    /// The nearest class both derive from.
    fn nearest(&self, one: u32, other: u32) -> Option<u32> {
        let others = self.line(other);
        self.line(one)
            .into_iter()
            .find(|class| others.contains(class))
    }

    /// Every method a class table points at, with the address of a pointer
    /// to it. The lowest class that has a method names it.
    pub(crate) fn methods(&self) -> BTreeMap<u32, u32> {
        let mut methods = BTreeMap::new();
        for (&class, table) in &self.by_address {
            for (&offset, &method) in &table.virtuals {
                methods
                    .entry(method)
                    .or_insert_with(|| class.wrapping_add_signed(offset));
            }
            for &method in table.dynamics.values() {
                methods.entry(method).or_insert(class);
            }
            for (method, _) in &table.published {
                methods.entry(*method).or_insert(class);
            }
        }
        methods
    }

    /// The class each method belongs to: the highest one that has it.
    fn owners(&self) -> HashMap<u32, u32> {
        let mut owners: HashMap<u32, (usize, u32)> = HashMap::new();
        for (&class, table) in &self.by_address {
            let depth = self.line(class).len();
            let published = table.published.iter().map(|(method, _)| method);
            for &method in table
                .virtuals
                .values()
                .chain(table.dynamics.values())
                .chain(published)
            {
                let owner = owners.entry(method).or_insert((depth, class));
                if depth < owner.0 {
                    *owner = (depth, class);
                }
            }
        }
        owners
            .into_iter()
            .map(|(method, (_, class))| (method, class))
            .collect()
    }

    /// Every method with the number in the dynamics of any class, without
    /// the shared ones ([`Self::implementations`]).
    pub(crate) fn numbered(&self, number: u16) -> BTreeSet<u32> {
        self.by_address
            .values()
            .filter_map(|class| class.dynamics.get(&number).copied())
            .filter(|method| !self.shared.contains(method))
            .collect()
    }

    /// The methods a call may reach: that of the class, or the one it
    /// inherits, and those of the classes derived from it.
    pub(crate) fn reached(&self, site: Site) -> BTreeSet<u32> {
        let mut reached = BTreeSet::new();
        for class in self.derived.get(&site.class).into_iter().flatten() {
            let method = match site.slot {
                Slot::Virtual(offset) => self.by_address[class].virtuals.get(&offset).copied(),
                Slot::Dynamic(number) => self
                    .line(*class)
                    .iter()
                    .find_map(|class| self.by_address[class].dynamics.get(&number).copied()),
            };
            reached.extend(method);
        }
        reached
    }

    /// The same method of the highest class that has it, which declares it.
    fn declared(&self, site: Site) -> Site {
        let has = |class: &u32| match site.slot {
            Slot::Virtual(offset) => self.by_address[class].virtuals.contains_key(&offset),
            Slot::Dynamic(number) => self.by_address[class].dynamics.contains_key(&number),
        };
        Site {
            class: self
                .line(site.class)
                .into_iter()
                .rfind(has)
                .unwrap_or(site.class),
            ..site
        }
    }

    /// The methods with the declaration of the called one that have a body: an abstract method's
    /// slot holds the run-time library's error routine, which is in slots of
    /// different places.
    pub(crate) fn implementations(&self, site: Site) -> BTreeSet<u32> {
        let mut reached = self.reached(self.declared(site));
        reached.retain(|method| !self.shared.contains(method));
        reached
    }

    /// `Class.Method` for each published method. One that several classes
    /// list goes by the highest of them.
    pub(crate) fn published_names(&self) -> BTreeMap<u32, String> {
        let mut names: BTreeMap<u32, (usize, String)> = BTreeMap::new();
        for (&class, table) in &self.by_address {
            let depth = self.line(class).len();
            for (method, name) in &table.published {
                let name = || (depth, format!("{}.{name}", table.name));
                let known = names.entry(*method).or_insert_with(name);
                if depth < known.0 {
                    *known = name();
                }
            }
        }
        names
            .into_iter()
            .map(|(method, (_, name))| (method, name))
            .collect()
    }

    fn published_field(&self, class: u32, offset: u32) -> Option<u32> {
        self.line(class)
            .iter()
            .find_map(|class| self.by_address[class].fields.get(&offset).copied())
    }

    /// The class of the line that added the field at `offset`.
    fn field_owner(&self, class: u32, offset: u32) -> u32 {
        self.line(class)
            .into_iter()
            .rev()
            .find(|class| self.by_address[class].size > offset)
            .unwrap_or(class)
    }
}

/// The table of a class. Every row looked at is taken from `budget`, also
/// those of a table that turns out to be none.
fn read_class(
    memory: &Memory,
    class: u32,
    budget: &mut usize,
    kinds: &mut Kinds,
) -> Option<(Class, Properties)> {
    let mut rows = |count: u32| {
        *budget = budget.saturating_sub(1 + count as usize);
        (*budget > 0).then_some(count)
    };
    rows(0)?;
    let entry = |back: u32| {
        memory
            .word(class.wrapping_sub(back))
            .filter(|&word| word != 0)
    };
    let name_at = entry(44).filter(|&at| at > class && at - class < MAX_TABLE)?;
    let name = memory.name(name_at)?;
    let size = entry(40)?;
    let parent = match entry(36) {
        Some(at) => Some(memory.word(at)?),
        None => None,
    };
    // The virtual methods reach to the first of the tables behind them.
    let end = [72, 68, 64, 60, 56, 52, 48, 44]
        .into_iter()
        .filter_map(entry)
        .filter(|&at| at > class)
        .min()?;
    let is_code = |address: &u32| memory.at(*address).is_some();
    let mut virtuals = BTreeMap::new();
    rows((end - class).min(MAX_TABLE) / 4)?;
    for offset in (-32..(end - class).min(MAX_TABLE) as i32).step_by(4) {
        if let Some(method) = memory
            .word(class.wrapping_add_signed(offset))
            .filter(is_code)
        {
            virtuals.insert(offset, method);
        }
    }
    let mut fields = BTreeMap::new();
    if let Some(table) = entry(56) {
        let classes = memory.word(table + 2)?;
        let mut at = table + 6;
        for _ in 0..rows(u32::from(memory.half(table)?))? {
            let (offset, index) = (memory.word(at)?, memory.half(at + 4)?);
            // An unused class (never linked) has a pointer to nothing.
            if let Some(of) = memory
                .word(classes + 2 + 4 * u32::from(index))
                .and_then(|pointer| memory.word(pointer))
            {
                fields.insert(offset, of);
            }
            at += 7 + u32::from(*memory.at(at + 6)?.first()?);
        }
    }
    let mut published = Vec::new();
    if let Some(table) = entry(52) {
        let mut at = table + 2;
        for _ in 0..rows(u32::from(memory.half(table)?))? {
            let (length, method) = (memory.half(at)?, memory.word(at + 2)?);
            if let Some(name) = memory.name(at + 6).filter(|_| is_code(&method)) {
                published.push((method, name));
            }
            at += u32::from(length.max(7));
        }
    }
    let mut dynamics = BTreeMap::new();
    if let Some(table) = entry(48) {
        let count = rows(u32::from(memory.half(table)?))?;
        for index in 0..count {
            let number = memory.half(table + 2 + 2 * index)?;
            let method = memory.word(table + 2 + 2 * count + 4 * index)?;
            if is_code(&method) {
                dynamics.insert(number, method);
            }
        }
    }
    // Read after the rest: a bad property table leaves the class without
    // events, and only an exhausted budget loses the class.
    let properties = match entry(60) {
        Some(info) => read_properties(memory, info, kinds, &mut rows).ok()?,
        None => Properties::default(),
    };
    Some((
        Class {
            name,
            size,
            parent,
            virtuals,
            dynamics,
            fields,
            published,
            events: BTreeMap::new(),
        },
        properties,
    ))
}

/// What a class's property table says about its events, before the rules
/// that the types of the image settle it.
#[derive(Default)]
struct Properties {
    /// The event fields: their offset in the object and their method type.
    events: Vec<(u32, Signature)>,
}

/// What the type infos of an image say, shared by all its classes: the
/// kind of each type info read, and the kind of each identifier name, the
/// first kept.
#[derive(Default)]
struct Kinds {
    /// By address, the kind of the type info, or `None` where it does not
    /// read as a name.
    read: HashMap<u32, Option<u8>>,
    /// By lowercase name, the kind of the first type info of that name.
    by_name: HashMap<String, u8>,
}

/// A method type: its parameters' flags and type names, and a function's
/// result name.
struct Signature {
    params: Vec<(u8, Vec<u8>)>,
    result: Option<Vec<u8>>,
}

/// A string of one length byte, and where it ends.
fn short(memory: &Memory, at: u32) -> Option<(Vec<u8>, u32)> {
    let length = *memory.at(at)?.first()?;
    let text = memory.at(at)?.get(1..1 + usize::from(length))?.to_vec();
    Some((text, at.wrapping_add(1 + u32::from(length))))
}

/// The byte at `at`, or else the empty result of a read that fails.
macro_rules! or_empty {
    ($value:expr) => {
        match $value {
            Some(value) => value,
            None => return Ok(Properties::default()),
        }
    };
}

/// The properties of the class whose type info is at `info`. A table that
/// does not read gives none; `Err` when the budget is gone.
fn read_properties(
    memory: &Memory,
    info: u32,
    kinds: &mut Kinds,
    rows: &mut dyn FnMut(u32) -> Option<u32>,
) -> Result<Properties, ()> {
    let mut properties = Properties::default();
    if or_empty!(memory.at(info)).first() != Some(&7) {
        return Ok(properties);
    }
    // The class's name, ten bytes, its unit's name, and the count.
    let (_, after_name) = or_empty!(short(memory, info.wrapping_add(1)));
    let (_, mut at) = or_empty!(short(memory, after_name.wrapping_add(10)));
    let count = u32::from(or_empty!(memory.half(at)));
    at = at.wrapping_add(2);
    rows(count).ok_or(())?;
    for _ in 0..count {
        // A property: its type, its getter, then its name after 24 bytes.
        let pointer = or_empty!(memory.word(at));
        let getter = or_empty!(memory.word(at.wrapping_add(4)));
        let (_, after) = or_empty!(short(memory, at.wrapping_add(26)));
        at = after;
        let Some(ti) = memory.word(pointer).filter(|&ti| ti != 0) else {
            continue;
        };
        let Some(kind) = type_kind(memory, ti, kinds, rows)? else {
            continue;
        };
        if kind == 8 && getter >> 24 == 0xff {
            if let Some(signature) = read_signature(memory, ti, rows)? {
                properties.events.push((getter & 0xff_ffff, signature));
            }
        }
    }
    Ok(properties)
}

/// The kind of the type info at `ti`, read once per image, or `None` where
/// it does not read. A name that is an identifier is kept in `kinds`, its
/// first kept of the name, and charged to the budget. `Err` when the budget
/// is gone.
fn type_kind(
    memory: &Memory,
    ti: u32,
    kinds: &mut Kinds,
    rows: &mut dyn FnMut(u32) -> Option<u32>,
) -> Result<Option<u8>, ()> {
    if let Some(&kind) = kinds.read.get(&ti) {
        return Ok(kind);
    }
    let kind = memory
        .at(ti)
        .and_then(|bytes| bytes.first())
        .copied()
        .filter(|_| short(memory, ti.wrapping_add(1)).is_some());
    if let Some(kind) = kind
        && let Some(name) = memory.name(ti.wrapping_add(1))
    {
        let name = name.to_ascii_lowercase();
        if !kinds.by_name.contains_key(&name) {
            rows(1).ok_or(())?;
            kinds.by_name.insert(name, kind);
        }
    }
    kinds.read.insert(ti, kind);
    Ok(kind)
}

/// The method type at `ti`, or `None` where it does not read. `Err` when the
/// budget is gone.
fn read_signature(
    memory: &Memory,
    ti: u32,
    rows: &mut dyn FnMut(u32) -> Option<u32>,
) -> Result<Option<Signature>, ()> {
    let Some((_, mut at)) = short(memory, ti.wrapping_add(1)) else {
        return Ok(None);
    };
    // The kind (0 procedure, 1 function), then the number of parameters.
    let Some(bytes) = memory.at(at) else {
        return Ok(None);
    };
    let (Some(&kind), Some(&count)) = (bytes.first(), bytes.get(1)) else {
        return Ok(None);
    };
    at = at.wrapping_add(2);
    rows(u32::from(count)).ok_or(())?;
    let mut params = Vec::new();
    for _ in 0..count {
        let Some(&flag) = memory.at(at).and_then(|bytes| bytes.first()) else {
            return Ok(None);
        };
        let Some((_, after_name)) = short(memory, at.wrapping_add(1)) else {
            return Ok(None);
        };
        let Some((ty, after_type)) = short(memory, after_name) else {
            return Ok(None);
        };
        params.push((flag, ty));
        at = after_type;
    }
    let result = if kind == 1 {
        match short(memory, at) {
            Some((name, _)) => Some(name),
            None => return Ok(None),
        }
    } else {
        None
    };
    Ok(Some(Signature { params, result }))
}

/// The names of the types a handler's parameters and result may have, as
/// Delphi has them: a result may not be a string.
const PLAIN: [&str; 14] = [
    "integer", "cardinal", "longint", "longword", "word", "smallint", "byte", "shortint",
    "boolean", "wordbool", "longbool", "char", "string", "pointer",
];

/// The words of an event's handler, when its arguments are passed as the
/// registers and words the call gives: no arrays, no floats or 64-bit
/// integers by value, and no type the image does not describe. `None` when
/// they are not.
fn event_words(kinds: &HashMap<String, u8>, signature: &Signature) -> Option<u8> {
    let words = u8::try_from(1 + signature.params.len()).ok()?;
    for (flag, ty) in &signature.params {
        if flag & 0x04 != 0 {
            return None;
        }
        if flag & 0x39 == 0 {
            let name = String::from_utf8_lossy(ty).to_ascii_lowercase();
            match kinds.get(&name) {
                Some(4 | 16) => return None,
                Some(_) => {}
                None if PLAIN.contains(&name.as_str()) => {}
                None => return None,
            }
        }
    }
    if let Some(result) = &signature.result {
        let name = String::from_utf8_lossy(result).to_ascii_lowercase();
        if name == "string" || !PLAIN.contains(&name.as_str()) {
            return None;
        }
    }
    Some(words)
}

/// Gives every class its events, and returns what every class with an event
/// at an offset agrees on.
fn settle_events(
    by_address: &mut BTreeMap<u32, Class>,
    pending: Vec<(u32, Properties)>,
    kinds: &HashMap<String, u8>,
) -> HashMap<u32, Option<u8>> {
    let mut events: HashMap<u32, Option<u8>> = HashMap::new();
    for (class, properties) in pending {
        let Some(table) = by_address.get_mut(&class) else {
            continue;
        };
        // An offset that two properties name is no one's event.
        let mut named: HashMap<u32, usize> = HashMap::new();
        for (offset, _) in &properties.events {
            *named.entry(*offset).or_insert(0) += 1;
        }
        for (offset, signature) in &properties.events {
            // A refused event, or one named twice, is no event here: the
            // offset then has no agreed words, whatever the other classes say.
            let words = if named[offset] > 1 {
                None
            } else {
                event_words(kinds, signature)
            };
            table.events.insert(*offset, words);
            events
                .entry(*offset)
                .and_modify(|agreed| {
                    if *agreed != words {
                        *agreed = None;
                    }
                })
                .or_insert(words);
        }
    }
    events
}

// ---------------------------------------------------------------------------
// The class of an object
// ---------------------------------------------------------------------------

/// What is known about a value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Known {
    /// Nothing gave one yet.
    Unseen,
    /// `nil`.
    Nil,
    /// An object of this class or one derived from it.
    Object(u32),
    /// This class or one derived from it: what an object starts with.
    Class(u32),
    /// The address of a global variable.
    Address(u32),
    /// The number of a dynamic method.
    Number(u16),
    /// The IID of one of the DirectX 7 interfaces, by its index.
    Iid(u8),
    /// An object of one of those interfaces, by its index.
    Interface(u8),
    /// The method table of one of those interfaces: what its object starts
    /// with.
    Table(u8),
    /// A value nothing is known about.
    Other,
    /// Values that are no objects of related classes.
    Mixed,
}

/// The places whose class holds for the whole program.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Place {
    Global(u32),
    /// A field, by the class that added it.
    Field(u32, u32),
    /// EAX, ECX or EDX at a function's entry.
    Argument(u32, usize),
    Result(u32),
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct State {
    registers: [Known; 8],
    /// The values pushed since the last call, the last one last.
    pushes: Vec<Known>,
    /// Frame slots by their distance from EBP; nothing is known about the
    /// others.
    frame: BTreeMap<i32, Known>,
}

const EAX: usize = 0;
const ECX: usize = 1;
const EDX: usize = 2;
const ESI: usize = 6;
const ESP: usize = 4;

fn index_of(register: Register) -> Option<usize> {
    [
        Register::EAX,
        Register::ECX,
        Register::EDX,
        Register::EBX,
        Register::ESP,
        Register::EBP,
        Register::ESI,
        Register::EDI,
    ]
    .iter()
    .position(|known| register.is_gpr() && *known == register.full_register32())
}

struct Function {
    entry: u32,
    code: Vec<Instruction>,
    /// The instructions control goes to after each, by index.
    next: Vec<Vec<u32>>,
    /// Whether EBP is the frame pointer.
    framed: bool,
    /// Whether the instruction at each index is a jump target, other than
    /// from the instruction before it.
    targets: Vec<bool>,
    /// The call of a constructor that makes the object when EAX is a class:
    /// `test dl, dl; je L; add esp, -16; call @ClassCreate`.
    creates: Option<u64>,
}

struct Program<'a> {
    classes: &'a Classes,
    memory: &'a Memory,
    owners: HashMap<u32, u32>,
    functions: Vec<Function>,
    /// By entry address, the index in `functions`.
    by_entry: HashMap<u32, usize>,
    places: HashMap<Place, Known>,
    changed: bool,
    /// What is left of [`MAX_WORK`].
    work: Cell<usize>,
    sites: HashMap<u64, Site>,
    fixed: HashMap<u64, Fixed>,
    /// The calls by number whose object has no known class: the number is
    /// in SI and EAX is no object ([`Model::by_number_only`]).
    by_number_only: HashMap<u64, u16>,
    /// The calls `call [r+slot]` of a method of an object type, by address:
    /// the table pointer and the slot ([`Model::by_table`]).
    by_table: HashMap<u64, (u32, u32)>,
    /// `@CallDynaInst` and the like: the method's number is in SI.
    by_number: HashSet<u32>,
    /// `@AsClass`, the `as` operator.
    casts: HashSet<u32>,
    /// The registers (EAX, ECX and EDX, bits 0 to 2) routines hand back as
    /// they were.
    kept: HashMap<u32, u8>,
    /// `@IntfClear`: it hands EAX and the pushes back.
    intf_clear: HashSet<u32>,
}

impl Program<'_> {
    fn spend(&self, work: usize) {
        self.work.set(self.work.get().saturating_sub(work));
    }

    /// The nearest class both derive from.
    fn nearest(&self, one: u32, other: u32) -> Option<u32> {
        self.spend(MAX_PARENTS);
        self.classes.nearest(one, other)
    }

    fn join(&self, one: Known, other: Known) -> Known {
        use Known::{Class, Interface, Mixed, Nil, Object, Other, Unseen};
        match (one, other) {
            (Unseen, known) | (known, Unseen) => known,
            (Other, known) | (known, Other) => known,
            (one, other) if one == other => one,
            (Nil, known @ (Object(_) | Class(_) | Interface(_)))
            | (known @ (Object(_) | Class(_) | Interface(_)), Nil) => known,
            (Object(one), Object(other)) => self.nearest(one, other).map_or(Mixed, Object),
            (Class(one), Class(other)) => self.nearest(one, other).map_or(Mixed, Class),
            _ => Mixed,
        }
    }

    fn give(&mut self, place: Place, known: Known) {
        let before = self.places.get(&place).copied().unwrap_or(Known::Unseen);
        // A variable's address or a method's number is of no use elsewhere.
        let known = match known {
            Known::Address(_) | Known::Number(_) | Known::Iid(_) | Known::Table(_) => Known::Other,
            known => known,
        };
        let after = self.join(before, known);
        if after != before {
            self.places.insert(place, after);
            self.changed = true;
        }
    }

    fn place(&self, place: Place) -> Known {
        self.places.get(&place).copied().unwrap_or(Known::Unseen)
    }

    /// The word a load from a fixed address gives.
    fn global(&self, address: u32) -> Known {
        if let Some(word) = self.memory.word(address) {
            // The code section holds the classes the code names.
            return if self.classes.get(word).is_some() {
                Known::Class(word)
            } else {
                Known::Other
            };
        }
        self.place(Place::Global(address))
    }

    fn field(&self, class: u32, offset: u32) -> Known {
        if let Some(of) = self.classes.published_field(class, offset) {
            return Known::Object(of);
        }
        self.place(Place::Field(
            self.classes.field_owner(class, offset),
            offset,
        ))
    }

    /// The place outside the function a memory operand names, and what a load
    /// from it gives.
    fn load(&self, function: &Function, state: &State, instruction: &Instruction) -> Known {
        if instruction.memory_index() != Register::None
            || instruction.segment_prefix() != Register::None
        {
            return Known::Other;
        }
        let displacement = instruction.memory_displacement32();
        let Some(base) = index_of(instruction.memory_base()) else {
            return self.global(displacement);
        };
        if function.framed && instruction.memory_base() == Register::EBP {
            return state
                .frame
                .get(&(displacement as i32))
                .copied()
                .unwrap_or(Known::Other);
        }
        match state.registers[base] {
            Known::Unseen => Known::Unseen,
            Known::Object(class) if displacement == 0 => Known::Class(class),
            Known::Object(class) => self.field(class, displacement),
            Known::Interface(interface) if displacement == 0 => Known::Table(interface),
            Known::Address(at) => self.global(at.wrapping_add(displacement)),
            _ => Known::Other,
        }
    }

    fn store(
        &mut self,
        function: &Function,
        state: &mut State,
        instruction: &Instruction,
        known: Known,
    ) {
        if instruction.memory_index() != Register::None
            || instruction.segment_prefix() != Register::None
        {
            return;
        }
        let displacement = instruction.memory_displacement32();
        // Part of a word is no object.
        let known = if instruction.memory_size().size() == 4 {
            known
        } else {
            Known::Other
        };
        let Some(base) = index_of(instruction.memory_base()) else {
            self.give(Place::Global(displacement), known);
            return;
        };
        if function.framed && instruction.memory_base() == Register::EBP {
            let slot = displacement as i32;
            if known == Known::Other {
                state.frame.remove(&slot);
            } else if state.frame.len() < MAX_SLOTS || state.frame.contains_key(&slot) {
                state.frame.insert(slot, known);
            }
            return;
        }
        match state.registers[base] {
            Known::Object(class) if displacement != 0 => {
                let owner = self.classes.field_owner(class, displacement);
                self.give(Place::Field(owner, displacement), known);
            }
            Known::Address(at) => {
                self.give(Place::Global(at.wrapping_add(displacement)), known);
            }
            _ => {}
        }
    }

    /// What a value written as an immediate is: a class, nil, an IID, the
    /// address of data, or nothing known.
    fn immediate(&self, value: u32) -> Known {
        if self.classes.get(value).is_some() {
            Known::Class(value)
        } else if value == 0 {
            Known::Nil
        } else if let Some(interface) = self.iid_at(value) {
            Known::Iid(interface)
        } else if self.memory.is_data(value) {
            Known::Address(value)
        } else {
            Known::Other
        }
    }

    /// The DirectX 7 interface whose IID is at `address`.
    fn iid_at(&self, address: u32) -> Option<u8> {
        let bytes = self.memory.at(address)?.get(..16)?;
        INTERFACES
            .iter()
            .position(|interface| interface.iid[..] == *bytes)
            .and_then(|index| u8::try_from(index).ok())
    }

    /// The DirectX 7 calls of `instruction`. For every call, direct or
    /// indirect, an IID and the address of a global pushed next to each other,
    /// in either order, give the global an object of that interface. A method
    /// called through the table of an interface, with the object first pushed,
    /// gives the globals its out parameters pass; its words are the fixed ones.
    fn interface_call(&mut self, state: &State, instruction: &Instruction) -> Option<Fixed> {
        // The arguments, the first one first.
        let args: Vec<Known> = state.pushes.iter().rev().copied().collect();
        self.spend(args.len() + 1);
        for pair in args.windows(2) {
            let (interface, global) = match (pair[0], pair[1]) {
                (Known::Iid(interface), Known::Address(global))
                | (Known::Address(global), Known::Iid(interface)) => (interface, global),
                _ => continue,
            };
            self.give(Place::Global(global), Known::Interface(interface));
        }
        if instruction.op0_kind() == OpKind::NearBranch32 {
            return None;
        }
        if instruction.op0_kind() != OpKind::Memory || instruction.memory_index() != Register::None
        {
            return None;
        }
        let Known::Table(interface) = state.registers[index_of(instruction.memory_base())?] else {
            return None;
        };
        let method = INTERFACES[usize::from(interface)]
            .methods
            .iter()
            .find(|method| method.slot == instruction.memory_displacement32())?;
        if args.len() < usize::from(method.words) || args[0] != Known::Interface(interface) {
            return None;
        }
        for &(param, out) in method.out {
            if let Some(&Known::Address(global)) = args.get(usize::from(param)) {
                self.give(Place::Global(global), Known::Interface(out));
            }
        }
        Some(Fixed {
            words: method.words,
            known_class: true,
            stdcall: true,
        })
    }

    fn call(&mut self, function: &Function, state: &mut State, instruction: &Instruction) {
        let interface = self.interface_call(state, instruction);
        if function.creates == Some(instruction.ip()) {
            // EAX is the new object now, of the class it was; the other two
            // are handed back.
            return;
        }
        use Known::{Class, Nil, Number, Object, Other, Table, Unseen};
        let registers = state.registers;
        let mut result = Other;
        // `Application.CreateForm(TMain, Main)` makes the object itself.
        if let (Class(class), Known::Address(at)) = (registers[EDX], registers[ECX])
            && self
                .classes
                .line(class)
                .iter()
                .any(|class| self.classes.by_address[class].name == "TComponent")
        {
            self.give(Place::Global(at), Object(class));
        }
        self.by_number_only.remove(&instruction.ip());
        self.by_table.remove(&instruction.ip());
        let mut site = None;
        let mut fixed: Option<Fixed> = None;
        let index = function
            .code
            .binary_search_by_key(&instruction.ip(), |code| code.ip())
            .ok();
        if instruction.op0_kind() == OpKind::NearBranch32 {
            let target = instruction.near_branch32();
            if self.by_number.contains(&target) {
                site = match (registers[EAX], registers[ESI]) {
                    (Object(class), Number(number)) => Some(Site {
                        class,
                        slot: Slot::Dynamic(number),
                    }),
                    _ => None,
                };
                if let Number(number) = registers[ESI]
                    && !matches!(registers[EAX], Object(_))
                {
                    self.by_number_only.insert(instruction.ip(), number);
                }
            } else if self.casts.contains(&target) {
                // `Sender as TButton`.
                result = match registers[EDX] {
                    Class(class) => Object(class),
                    _ => registers[EAX],
                };
            } else if let Some(&callee) = self.by_entry.get(&target) {
                let creates = self.functions[callee].creates.is_some();
                for index in [EAX, ECX, EDX] {
                    let known = match registers[index] {
                        // It goes on with an object of the class.
                        Class(class) if creates && index == EAX => Object(class),
                        known => known,
                    };
                    self.give(Place::Argument(target, index), known);
                }
                result = match registers[EAX] {
                    Class(class) | Object(class) if creates => Object(class),
                    Unseen if creates => Unseen,
                    _ => self.place(Place::Result(target)),
                };
            }
        } else if instruction.op0_kind() == OpKind::Memory
            && instruction.memory_index() == Register::None
            && let Some(base) = index_of(instruction.memory_base())
        {
            match registers[base] {
                Class(class) => {
                    site = Some(Site {
                        class,
                        slot: Slot::Virtual(instruction.memory_displacement32() as i32),
                    });
                    // A virtual constructor gets the class, not an object.
                    if registers[EAX] == Class(class) {
                        result = Object(class);
                    }
                }
                Unseen => result = Unseen,
                _ => {}
            }
            // `call [obj+N]` of an event: the handler's words, if EAX is
            // loaded from `[obj+N+4]`.
            let offset = instruction.memory_displacement32();
            if !matches!(registers[base], Class(_) | Table(_))
                && offset != 0
                && let Some(index) = index
            {
                // The event is looked up first: the walk back is charged
                // only for an event that is there.
                let object = match registers[base] {
                    Object(class) => Some(class),
                    _ => None,
                };
                let words = match object {
                    Some(class) => self.classes.event(class, offset, |work| self.spend(work)),
                    None => self.classes.any_event(offset),
                };
                let walks = words.is_some() && {
                    self.spend(MAX_RUN);
                    loads_event_self(function, index, instruction.memory_base(), offset)
                };
                if walks {
                    fixed = words.map(|words| Fixed {
                        words,
                        known_class: object.is_some(),
                        stdcall: false,
                    });
                }
            }
        }
        // `mov edx,[eax+P]; call [edx+slot]` of an object of no known class.
        if site.is_none()
            && interface.is_none()
            && fixed.is_none()
            && !matches!(registers[EAX], Object(_))
            && instruction.op0_kind() == OpKind::Memory
            && instruction.memory_index() == Register::None
            && instruction.memory_displacement32() % 4 == 0
            && let Some(index) = index
            && !self.classes.objects.is_empty()
        {
            self.spend(MAX_RUN);
            if let Some(pointer) = loads_object_table(function, index, instruction.memory_base())
                && self.classes.objects.contains_key(&pointer)
            {
                self.by_table.insert(
                    instruction.ip(),
                    (pointer, instruction.memory_displacement32()),
                );
            }
        }
        match interface.or(fixed) {
            Some(fixed) => {
                self.fixed.insert(instruction.ip(), fixed);
            }
            None => {
                self.fixed.remove(&instruction.ip());
            }
        }
        if let Some(site) = site {
            let derived = self.classes.derived.get(&site.class).map_or(0, Vec::len);
            let each = match site.slot {
                Slot::Virtual(_) => 1,
                Slot::Dynamic(_) => MAX_PARENTS,
            };
            self.spend(derived * each);
            if self.work.get() == 0 {
                return;
            }
            let reached = self.classes.reached(site);
            if !reached.is_empty() {
                self.sites.insert(instruction.ip(), site);
                for &method in &reached {
                    for index in [ECX, EDX] {
                        self.give(Place::Argument(method, index), registers[index]);
                    }
                }
                if result == Other {
                    result = reached.iter().fold(Unseen, |result, &method| {
                        self.join(result, self.place(Place::Result(method)))
                    });
                    if result == Nil {
                        result = Other;
                    }
                }
            }
        } else {
            self.sites.remove(&instruction.ip());
        }
        let mut kept = if instruction.op0_kind() == OpKind::NearBranch32 {
            self.kept
                .get(&instruction.near_branch32())
                .copied()
                .unwrap_or(0)
        } else {
            0
        };
        // `@IntfClear` hands EAX back whatever `kept` says.
        if instruction.op0_kind() == OpKind::NearBranch32
            && self.intf_clear.contains(&instruction.near_branch32())
        {
            kept |= 1 << EAX;
        }
        for index in [EAX, ECX, EDX] {
            if kept & (1 << index) == 0 {
                state.registers[index] = if index == EAX { result } else { Other };
            }
        }
    }

    fn step(
        &mut self,
        factory: &mut InstructionInfoFactory,
        function: &Function,
        state: &mut State,
        instruction: &Instruction,
    ) {
        match instruction.flow_control() {
            FlowControl::Call | FlowControl::IndirectCall => {
                self.call(function, state, instruction);
                // The arguments are taken, except by `@IntfClear`, which
                // leaves them.
                let keeps = instruction.op0_kind() == OpKind::NearBranch32
                    && self.intf_clear.contains(&instruction.near_branch32());
                if !keeps {
                    state.pushes.clear();
                }
                return;
            }
            FlowControl::Return => {
                self.give(Place::Result(function.entry), state.registers[EAX]);
                return;
            }
            _ => {}
        }
        if instruction.mnemonic() == Mnemonic::Push {
            let known = match instruction.op0_kind() {
                OpKind::Register => index_of(instruction.op0_register())
                    .filter(|_| instruction.op0_register().size() == 4)
                    .map_or(Known::Other, |index| state.registers[index]),
                OpKind::Memory => self.load(function, state, instruction),
                OpKind::Immediate32 => self.immediate(instruction.immediate32()),
                OpKind::Immediate8to32 if instruction.immediate8to32() == 0 => Known::Nil,
                _ => Known::Other,
            };
            if state.pushes.len() >= MAX_PUSHES {
                state.pushes.clear();
            }
            state.pushes.push(known);
            return;
        }
        // Any other instruction that moves ESP takes the pushes off the stack.
        if !state.pushes.is_empty()
            && factory
                .info(instruction)
                .used_registers()
                .iter()
                .any(|used| {
                    index_of(used.register()) == Some(ESP)
                        && !matches!(used.access(), OpAccess::Read | OpAccess::CondRead)
                })
        {
            state.pushes.clear();
        }
        let register = (instruction.op_count() > 0 && instruction.op0_kind() == OpKind::Register)
            .then(|| index_of(instruction.op0_register()))
            .flatten();
        let whole = instruction.op0_register().size() == 4;
        match (instruction.mnemonic(), instruction.op1_kind()) {
            (Mnemonic::Mov, from) => {
                let known = match from {
                    OpKind::Register => index_of(instruction.op1_register())
                        .filter(|_| instruction.op1_register().size() == 4)
                        .map_or(Known::Other, |index| state.registers[index]),
                    OpKind::Memory => self.load(function, state, instruction),
                    OpKind::Immediate32 => self.immediate(instruction.immediate32()),
                    OpKind::Immediate16 if instruction.op0_register() == Register::SI => {
                        Known::Number(instruction.immediate16())
                    }
                    OpKind::Immediate32to64 | OpKind::Immediate8to32 => Known::Other,
                    _ => Known::Other,
                };
                if let Some(index) = register {
                    state.registers[index] = if whole || matches!(known, Known::Number(_)) {
                        known
                    } else {
                        Known::Other
                    };
                } else if instruction.op0_kind() == OpKind::Memory {
                    self.store(function, state, instruction, known);
                }
                return;
            }
            (Mnemonic::Xor, OpKind::Register)
                if register.is_some()
                    && whole
                    && instruction.op0_register() == instruction.op1_register() =>
            {
                state.registers[register.unwrap_or(0)] = Known::Nil;
                return;
            }
            (Mnemonic::Cmp | Mnemonic::Test, _) => return,
            _ => {}
        }
        for used in factory.info(instruction).used_registers() {
            if let Some(index) = index_of(used.register())
                && !matches!(used.access(), OpAccess::Read | OpAccess::CondRead)
            {
                state.registers[index] = Known::Other;
            }
        }
        if instruction.op_count() > 0 && instruction.op0_kind() == OpKind::Memory {
            self.store(function, state, instruction, Known::Other);
        }
    }

    fn follow(&mut self, factory: &mut InstructionInfoFactory, function: &Function) {
        let mut registers = [Known::Other; 8];
        for (index, known) in registers.iter_mut().enumerate().take(3) {
            *known = self.place(Place::Argument(function.entry, index));
        }
        if let Some(&class) = self.owners.get(&function.entry) {
            registers[EAX] = Known::Object(class);
        }
        let mut states: Vec<Option<State>> = vec![None; function.code.len()];
        if states.is_empty() {
            return;
        }
        states[0] = Some(State {
            registers,
            pushes: Vec::new(),
            frame: BTreeMap::new(),
        });
        let mut work = vec![0usize];
        while let Some(at) = work.pop() {
            let Some(mut state) = states[at].clone() else {
                continue;
            };
            self.spend(8 + state.frame.len());
            if self.work.get() == 0 {
                return;
            }
            self.step(factory, function, &mut state, &function.code[at]);
            for &next in &function.next[at] {
                let next = next as usize;
                let known = states[next].as_ref().map_or(0, |old| old.frame.len());
                self.spend(8 + state.frame.len() + known);
                if self.work.get() == 0 {
                    return;
                }
                let joined = match &states[next] {
                    None => state.clone(),
                    Some(old) => {
                        let mut joined = old.clone();
                        for (known, other) in joined.registers.iter_mut().zip(state.registers) {
                            *known = self.join(*known, other);
                        }
                        if joined.pushes != state.pushes {
                            joined.pushes.clear();
                        }
                        for (&slot, &other) in &state.frame {
                            if let Some(known) = joined.frame.get_mut(&slot) {
                                *known = self.join(*known, other);
                            } else if joined.frame.len() < MAX_SLOTS {
                                joined.frame.insert(slot, other);
                            }
                        }
                        joined
                    }
                };
                if states[next].as_ref() != Some(&joined) {
                    states[next] = Some(joined);
                    work.push(next);
                }
            }
        }
    }
}

/// The instructions of the function at `entry`, and how control goes between
/// them. A jump through a table goes to every entry of it that lies in the
/// function: `end` is where the next function starts.
fn read_function(memory: &Memory, entry: u32, end: u32, budget: &mut usize) -> Option<Function> {
    let mut found: BTreeMap<u32, (Instruction, Vec<u32>)> = BTreeMap::new();
    let mut work = vec![entry];
    while let Some(at) = work.pop() {
        if found.contains_key(&at) || at < entry || at >= end {
            continue;
        }
        let bytes = memory.at(at)?;
        let bytes = &bytes[..bytes.len().min(15)];
        let instruction = Decoder::with_ip(32, bytes, u64::from(at), DecoderOptions::NONE).decode();
        if instruction.is_invalid() {
            continue;
        }
        let after = instruction.next_ip32();
        let next = match instruction.flow_control() {
            FlowControl::Next | FlowControl::Call | FlowControl::IndirectCall => vec![after],
            FlowControl::ConditionalBranch => vec![after, instruction.near_branch32()],
            FlowControl::UnconditionalBranch => vec![instruction.near_branch32()],
            FlowControl::IndirectBranch
                if instruction.op0_kind() == OpKind::Memory
                    && instruction.memory_index_scale() == 4
                    && instruction.memory_base() == Register::None =>
            {
                let table = instruction.memory_displacement32();
                (0..MAX_ROWS)
                    .map_while(|row| memory.word(table.wrapping_add(4 * row)))
                    .take_while(|&target| target >= entry && target < end)
                    .collect::<BTreeSet<u32>>()
                    .into_iter()
                    .collect()
            }
            // `push L; ...; ret` of a `finally`: control goes on at L.
            FlowControl::Return => found
                .range(..at)
                .rev()
                .take(24)
                .find(|(_, (instruction, _))| instruction.code() == Code::Pushd_imm32)
                .map(|(_, (instruction, _))| instruction.immediate32())
                .filter(|&target| target > at && target < end)
                .into_iter()
                .collect(),
            _ => Vec::new(),
        };
        // The handler a `try` installs is reached from anywhere in it.
        if instruction.code() == Code::Pushd_imm32 {
            let target = instruction.immediate32();
            if target > at && target < end {
                work.push(target);
            }
        }
        *budget = budget.checked_sub(1 + next.len())?;
        if found.len() == MAX_INSTRUCTIONS {
            return None;
        }
        work.extend(&next);
        found.insert(at, (instruction, next));
    }
    let places: HashMap<u32, u32> = found
        .keys()
        .enumerate()
        .map(|(index, &at)| (at, index as u32))
        .collect();
    let mut code = Vec::with_capacity(found.len());
    let mut next = Vec::with_capacity(found.len());
    for (instruction, targets) in found.into_values() {
        code.push(instruction);
        next.push(
            targets
                .iter()
                .filter_map(|target| places.get(target).copied())
                .collect(),
        );
    }
    let framed = matches!(code.as_slice(), [push, set, ..]
        if push.code() == Code::Push_r32
            && push.op0_register() == Register::EBP
            && set.mnemonic() == Mnemonic::Mov
            && set.op0_register() == Register::EBP
            && set.op1_register() == Register::ESP);
    let start = &code[..code.len().min(16)];
    let creates = start
        .windows(4)
        .find(|code| {
            code[0].mnemonic() == Mnemonic::Test
                && code[0].op0_register() == Register::DL
                && code[0].op1_register() == Register::DL
                && code[2].mnemonic() == Mnemonic::Add
                && code[2].op0_register() == Register::ESP
                && code[2].immediate(1) as i64 == -16
                && code[3].flow_control() == FlowControl::Call
        })
        .map(|code| code[3].ip());
    let mut targets = vec![false; code.len()];
    for (from, next) in next.iter().enumerate() {
        for &to in next {
            if from + 1 != to as usize
                && let Some(target) = targets.get_mut(to as usize)
            {
                *target = true;
            }
        }
    }
    Some(Function {
        entry,
        code,
        next,
        framed,
        creates,
        targets,
    })
}

/// Whether the routine at `entry` is `@IntfClear`.
fn is_intf_clear(memory: &Memory, entry: u32) -> bool {
    memory
        .at(entry)
        .is_some_and(|bytes| bytes.starts_with(INTF_CLEAR))
}

/// Whether the code at `entry` is `@CallDynaInst` or `@CallDynaClass`: it
/// looks the method numbered SI up and jumps to it with EAX, EDX and ECX as
/// they came.
fn calls_by_number(memory: &Memory, entry: u32) -> bool {
    let Some(code) = memory.at(entry) else {
        return false;
    };
    let found = |code: &[u8]| {
        code.len() >= 9
            && code[0] == 0xe8
            && code[5..9] == [0x59, 0x58, 0x74, 0x02]
            && code.get(9..11) == Some(&[0xff, 0xe6])
    };
    match code {
        // push eax; push ecx; mov eax, [eax]; call find; pop ecx; pop eax;
        // je L; jmp esi
        [0x50, 0x51, 0x8b, 0x00, rest @ ..] => found(rest),
        _ => false,
    }
}

/// Whether the code at `entry` is `@AsClass`: it looks for the class in EDX
/// among those of the object in EAX and returns the object.
fn is_cast(memory: &Memory, entry: u32) -> bool {
    // test eax, eax; je L; mov ecx, eax; mov ecx, [ecx]; cmp ecx, edx
    memory.at(entry).is_some_and(|code| {
        code.starts_with(&[0x85, 0xc0, 0x74])
            && code
                .get(4..)
                .is_some_and(|code| code.starts_with(&[0x89, 0xc1, 0x8b, 0x09, 0x39, 0xd1]))
    })
}

/// The classes of a Delphi image, and the calls whose object has a known one.
pub(crate) struct Model {
    pub(crate) classes: Classes,
    pub(crate) sites: HashMap<u64, Site>,
    /// The calls of event handlers, by address.
    pub(crate) fixed: HashMap<u64, Fixed>,
    /// The calls by number (`@CallDynaInst`) whose object has no known class,
    /// with the number: their methods are every one with the number.
    pub(crate) by_number_only: HashMap<u64, u16>,
    /// The calls `call [r+slot]` of a method of an object type, whose object
    /// has no known class and whose table pointer `P` (loaded by
    /// `mov r,[EAX+P]`) is one of the types': by address, `(P, slot)`.
    pub(crate) by_table: HashMap<u64, (u32, u32)>,
}

/// A call of an event handler: `call [obj+N]` with EAX loaded from
/// `[obj+N+4]`, which is the handler's Self.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Fixed {
    /// Self and one word per parameter.
    pub(crate) words: u8,
    /// Whether the object's class is known; otherwise every class with an
    /// event at the offset agrees.
    pub(crate) known_class: bool,
    /// Whether the handler is stdcall: the words are pushed and it pops them.
    pub(crate) stdcall: bool,
}

/// How many instructions back the load of an event's Self may be.
const MAX_RUN: usize = 32;

/// Whether the instruction at `at` is a jump target, other than from the
/// instruction before it.
fn is_target(function: &Function, at: usize) -> bool {
    function.targets.get(at).copied().unwrap_or(false)
}

/// Whether the instruction may write the register, or one of its family.
fn writes(
    factory: &mut InstructionInfoFactory,
    instruction: &Instruction,
    register: Register,
) -> bool {
    // A call may write any register.
    if instruction.mnemonic() == Mnemonic::Call {
        return true;
    }
    let family = register.full_register32();
    factory
        .info(instruction)
        .used_registers()
        .iter()
        .any(|used| {
            matches!(
                used.access(),
                OpAccess::Write
                    | OpAccess::CondWrite
                    | OpAccess::ReadWrite
                    | OpAccess::ReadCondWrite
            ) && used.register().full_register32() == family
        })
}

/// The table pointer `P` when the code before the call, in one straight run,
/// loads `base` by `mov base, [EAX+P]` and does not write EAX after that
/// load. Not when `base` is EAX itself.
fn loads_object_table(function: &Function, call: usize, base: Register) -> Option<u32> {
    if base == Register::None || base.full_register32() == Register::EAX {
        return None;
    }
    let mut factory = InstructionInfoFactory::new();
    let mut at = call;
    for _ in 0..MAX_RUN {
        if at == 0 || is_target(function, at) || function.next[at - 1] != [at as u32] {
            return None;
        }
        let previous = &function.code[at - 1];
        let is_load = previous.mnemonic() == Mnemonic::Mov
            && previous.op0_kind() == OpKind::Register
            && previous.op0_register() == base
            && previous.op1_kind() == OpKind::Memory
            && previous.memory_base() == Register::EAX
            && previous.memory_index() == Register::None;
        if is_load {
            return Some(previous.memory_displacement32());
        }
        if writes(&mut factory, previous, Register::EAX) || writes(&mut factory, previous, base) {
            return None;
        }
        at -= 1;
    }
    None
}

/// The code addresses that a routine stores into memory (`mov [m], imm32`),
/// such as the method pointer of an object field: such a routine is called
/// through the field, not by a direct call, so it is an entry of its own.
/// Each code byte is tried once as the start of one instruction, so the
/// work is linear in the size of the code; data between routines is not
/// decoded as a run.
fn stored_code(memory: &Memory, classes: &Classes) -> Vec<u32> {
    const LIMIT: usize = 1 << 16;
    let mut found = Vec::new();
    if classes.by_address.is_empty() && classes.objects.is_empty() {
        return found;
    }
    for (start, bytes) in &memory.code {
        for i in 0..bytes.len() {
            if found.len() >= LIMIT {
                return found;
            }
            // C7 /0 with a memory operand: mov r/m32, imm32.
            let Some(&modrm) = bytes.get(i + 1) else {
                break;
            };
            if bytes[i] != 0xc7 || (modrm >> 3) & 7 != 0 || modrm >> 6 == 3 {
                continue;
            }
            let end = (i + 15).min(bytes.len());
            let mut decoder =
                Decoder::with_ip(32, &bytes[i..end], *start + i as u64, DecoderOptions::NONE);
            let instruction = decoder.decode();
            if instruction.mnemonic() != Mnemonic::Mov
                || instruction.op0_kind() != OpKind::Memory
                || instruction.op1_kind() != OpKind::Immediate32
            {
                continue;
            }
            let address = instruction.immediate32();
            if address % 4 != 0 || memory.at(address).is_none() {
                continue;
            }
            // An object type or a class cell is data, not a routine.
            if classes.by_address.contains_key(&address)
                || classes.objects.contains_key(&address)
                || memory.word(address) == Some(address.wrapping_add(4))
                || memory.word(address) == Some(address.wrapping_add(12))
            {
                continue;
            }
            found.push(address);
        }
    }
    found
}

/// Whether the code before the call, in one straight run, last writes EAX
/// by `mov eax, [base+offset+4]`, and `base` is not written after it.
fn loads_event_self(function: &Function, call: usize, base: Register, offset: u32) -> bool {
    if base == Register::None || base.full_register32() == Register::EAX {
        return false;
    }
    let wanted = offset.wrapping_add(4);
    let mut factory = InstructionInfoFactory::new();
    let mut at = call;
    for _ in 0..MAX_RUN {
        if at == 0 || is_target(function, at) || function.next[at - 1] != [at as u32] {
            return false;
        }
        let previous = &function.code[at - 1];
        let is_load = previous.mnemonic() == Mnemonic::Mov
            && previous.op0_kind() == OpKind::Register
            && previous.op0_register() == Register::EAX
            && previous.op1_kind() == OpKind::Memory
            && previous.memory_base() == base
            && previous.memory_index() == Register::None
            && previous.memory_displacement32() == wanted;
        if is_load {
            return true;
        }
        if writes(&mut factory, previous, Register::EAX) || writes(&mut factory, previous, base) {
            return false;
        }
        at -= 1;
    }
    false
}

impl Model {
    /// `code` are the bytes of the executable segments, `called` the targets
    /// of the direct calls in them; `kept` tells which of EAX, ECX and EDX
    /// (bits 0 to 2) a routine hands back as they were.
    pub(crate) fn build(
        image: &Image,
        code: Vec<(u64, Vec<u8>)>,
        called: &[u64],
        kept: &dyn Fn(u64) -> u8,
    ) -> Self {
        let data = image
            .info
            .segments
            .iter()
            .filter(|segment| !segment.executable && segment.writable)
            .map(|segment| (segment.address as u32, segment.memory_size as u32))
            .collect();
        let entry = image.info.entry.map(|entry| entry as u32);
        Self::of(&Memory { code, data }, entry, called, kept)
    }

    fn of(memory: &Memory, entry: Option<u32>, called: &[u64], kept: &dyn Fn(u64) -> u8) -> Self {
        let classes = Classes::read(memory);
        if classes.by_address.is_empty() && classes.objects.is_empty() {
            return Self {
                classes,
                sites: HashMap::new(),
                fixed: HashMap::new(),
                by_number_only: HashMap::new(),
                by_table: HashMap::new(),
            };
        }
        let mut entries: BTreeSet<u32> = called.iter().map(|&entry| entry as u32).collect();
        entries.extend(classes.methods().into_keys());
        entries.extend(classes.object_method_addresses());
        entries.extend(stored_code(memory, &classes));
        entries.extend(entry);
        let entries: Vec<u32> = entries.into_iter().collect();
        let mut budget = MAX_CODE;
        let functions: Vec<Function> = entries
            .iter()
            .enumerate()
            .filter_map(|(index, &entry)| {
                let end = entries.get(index + 1).copied().unwrap_or(u32::MAX);
                read_function(memory, entry, end, &mut budget)
            })
            .collect();
        let by_entry: HashMap<u32, usize> = functions
            .iter()
            .enumerate()
            .map(|(index, function)| (function.entry, index))
            .collect();
        let mut program = Program {
            owners: classes.owners(),
            by_number: entries
                .iter()
                .copied()
                .filter(|&entry| calls_by_number(memory, entry))
                .collect(),
            casts: entries
                .iter()
                .copied()
                .filter(|&entry| is_cast(memory, entry))
                .collect(),
            intf_clear: entries
                .iter()
                .copied()
                .filter(|&entry| is_intf_clear(memory, entry))
                .collect(),
            kept: called
                .iter()
                .map(|&entry| (entry as u32, kept(entry)))
                .filter(|&(_, kept)| kept != 0)
                .collect(),
            classes: &classes,
            memory,
            by_entry,
            functions: Vec::new(),
            places: HashMap::new(),
            changed: false,
            work: Cell::new(MAX_WORK),
            sites: HashMap::new(),
            fixed: HashMap::new(),
            by_number_only: HashMap::new(),
            by_table: HashMap::new(),
        };
        program.functions = functions;
        let mut factory = InstructionInfoFactory::new();
        let mut settled = false;
        for _ in 0..MAX_ROUNDS {
            program.changed = false;
            for index in 0..program.functions.len() {
                if program.work.get() == 0 {
                    break;
                }
                let function = std::mem::replace(
                    &mut program.functions[index],
                    Function {
                        entry: 0,
                        code: Vec::new(),
                        next: Vec::new(),
                        framed: false,
                        creates: None,
                        targets: Vec::new(),
                    },
                );
                // A call to itself asks whether it is a constructor.
                program.functions[index].creates = function.creates;
                program.follow(&mut factory, &function);
                program.functions[index] = function;
            }
            if program.work.get() == 0 {
                break;
            }
            if !program.changed {
                settled = true;
                break;
            }
        }
        let (sites, fixed) = if settled {
            (
                std::mem::take(&mut program.sites),
                std::mem::take(&mut program.fixed),
            )
        } else {
            (HashMap::new(), HashMap::new())
        };
        let by_number_only = if settled {
            std::mem::take(&mut program.by_number_only)
        } else {
            HashMap::new()
        };
        let by_table = if settled {
            std::mem::take(&mut program.by_table)
        } else {
            HashMap::new()
        };
        Self {
            classes,
            sites,
            fixed,
            by_number_only,
            by_table,
        }
    }
}

#[cfg(test)]
#[path = "delphi_classes_tests.rs"]
mod tests;
