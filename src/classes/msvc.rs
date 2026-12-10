//! MSVC RTTI: complete object locators, type descriptors, class hierarchy
//! descriptors and base class arrays, and the vftables that point to the
//! locators.
//!
//! Layouts in x64 images (all offsets are RVAs from the image base):
//!
//! ```text
//! locator:    u32 signature (1), u32 offset, u32 cd_offset,
//!             u32 type_descriptor, u32 hierarchy, u32 self
//! descriptor: u64 vftable of type_info, u64 spare, char name[] (".?AV...")
//! hierarchy:  u32 signature (0), u32 attributes (1 multiple, 2 virtual),
//!             u32 base_count, u32 base_array
//! base array: u32 base_descriptor[base_count]   (entry 0 is the class)
//! base:       u32 type_descriptor, u32 contained_bases,
//!             i32 mdisp, i32 pdisp, i32 vdisp, u32 attributes, u32 hierarchy
//! ```
//!
//! A locator is accepted when its signature is 1, its self RVA is its own
//! RVA, and its type descriptor holds a `.?A` name: every class it yields
//! is read from those structures (observed). A vftable starts after an
//! 8-byte word that holds a locator's address; its slots run while the
//! words point into code (where it ends is inferred).
//!
//! Layouts in 32-bit x86 images. The fields sit at the same offsets, but
//! every reference is an absolute 32-bit virtual address, the locator has
//! no self field, and the descriptor's two leading words are 4 bytes each:
//!
//! ```text
//! locator:    u32 signature (0), u32 offset, u32 cd_offset,
//!             u32 type_descriptor, u32 hierarchy
//! descriptor: u32 vftable of type_info, u32 spare, char name[] (".?AV...")
//! hierarchy:  u32 signature (0), u32 attributes, u32 base_count,
//!             u32 base_array
//! base array: u32 base_descriptor[base_count]   (entry 0 is the class)
//! base:       u32 type_descriptor, u32 contained_bases,
//!             i32 mdisp, i32 pdisp, i32 vdisp, u32 attributes, u32 hierarchy
//! ```
//!
//! A 32-bit locator has no self reference to check, so it is accepted on
//! what the structures state about each other: its signature is 0, its type
//! descriptor holds a `.?A` name, its hierarchy has signature 0 and no
//! attribute bit outside the three defined ones, and the first entry of
//! the hierarchy's base array (the class itself) names the same type
//! descriptor as the locator. Each of those references must be a word the
//! image lets be an address: inside a readable section, and, when the
//! image has base relocations, listed there ([`Data::pointer`]). A vftable
//! starts after a 4-byte word that holds a locator's address, under the
//! same rule, as does each slot.

use std::collections::{BTreeMap, HashMap};

use super::{
    Base, Class, ClassModel, Data, MAX_BASES, MAX_CLASSES, MAX_SLOTS, MAX_VTABLES, SlotTarget,
    Source, Vtable, demangle,
};
use crate::image::Image;

struct Locator {
    offset: i64,
    descriptor: u64,
    hierarchy: u64,
}

/// The class a type descriptor at `address` names: `(shown, raw,
/// demangled)`.
fn descriptor_name(image: &Image, data: &Data, address: u64) -> Option<(String, String, bool)> {
    let raw = data.c_string(image, address.checked_add(2 * data.word)?)?;
    if !raw.starts_with(".?A") {
        return None;
    }
    Some(match demangle::msvc_type_descriptor(&raw) {
        Some(name) => (name, raw, true),
        None => (raw.clone(), raw, false),
    })
}

pub(super) fn read(image: &Image, data: &Data, base: u64, model: &mut ClassModel) {
    let rva = |address: u64| {
        address
            .checked_sub(base)
            .and_then(|rva| u32::try_from(rva).ok())
    };
    let va = |rva: u32| base.checked_add(u64::from(rva));
    let wide = data.word == 8;
    // A reference field: an RVA in an x64 image, an absolute address in a
    // 32-bit one (a word the image lets be an address, and not null).
    let field = |at: u64| -> Option<u64> {
        if wide {
            data.u32(at).and_then(va)
        } else {
            data.pointer(at).filter(|&address| address != 0)
        }
    };
    // Locators.
    let mut locators: BTreeMap<u64, Locator> = BTreeMap::new();
    for (start, bytes) in &data.blocks {
        let first = start.next_multiple_of(4);
        let end = start + bytes.len() as u64;
        let mut at = first;
        // A block may end near the top of the address space: the bound is
        // checked without overflow, and `at` stays below it.
        while !wide && at.checked_add(20).is_some_and(|after| after <= end) {
            // The descriptor and the hierarchy must lie in the data read
            // before anything is read through them: most zero words are
            // followed by words that are not such addresses.
            if data.u32(at) == Some(0)
                && let (Some(descriptor), Some(hierarchy)) = (field(at + 12), field(at + 16))
                && data.contains(descriptor)
                && data.u32(hierarchy) == Some(0)
                && data.u32(hierarchy + 4).is_some_and(|bits| bits & !7 == 0)
                && data.u32(hierarchy + 8).is_some_and(|count| count >= 1)
                && let Some(array) = field(hierarchy + 12)
                && let Some(own) = field(array)
                && field(own) == Some(descriptor)
                && descriptor_name(image, data, descriptor).is_some()
            {
                locators.insert(
                    at,
                    Locator {
                        offset: i64::from(data.i32(at + 4).unwrap_or(0)),
                        descriptor,
                        hierarchy,
                    },
                );
                if locators.len() >= MAX_VTABLES {
                    model.reason("more complete object locators than are read");
                    break;
                }
            }
            at += 4;
        }
        while wide && at.checked_add(24).is_some_and(|after| after <= end) {
            if data.u32(at) == Some(1)
                && let Some(own) = rva(at)
                && data.u32(at + 20) == Some(own)
                && let (Some(descriptor), Some(hierarchy)) = (data.u32(at + 12), data.u32(at + 16))
                && let (Some(descriptor), Some(hierarchy)) = (va(descriptor), va(hierarchy))
                && data.u32(hierarchy) == Some(0)
                && descriptor_name(image, data, descriptor).is_some()
            {
                locators.insert(
                    at,
                    Locator {
                        offset: i64::from(data.i32(at + 4).unwrap_or(0)),
                        descriptor,
                        hierarchy,
                    },
                );
                if locators.len() >= MAX_VTABLES {
                    model.reason("more complete object locators than are read");
                    break;
                }
            }
            at += 4;
        }
    }
    if locators.is_empty() {
        return;
    }
    model.abi = super::Abi::Msvc;
    let mut classes: HashMap<u64, usize> = HashMap::new();
    let mut class_of = |model: &mut ClassModel, descriptor: u64, hierarchy: Option<u64>| {
        if let Some(&index) = classes.get(&descriptor) {
            if model.classes[index].hierarchy.is_none() && hierarchy.is_some() {
                model.classes[index].hierarchy = hierarchy;
            }
            return Some(index);
        }
        if model.classes.len() >= MAX_CLASSES {
            return None;
        }
        let (name, raw, demangled) = descriptor_name(image, data, descriptor)?;
        model.classes.push(Class {
            name,
            raw_name: Some(raw),
            demangled,
            source: Source::MsvcRtti,
            type_info: Some(descriptor),
            kind: None,
            hierarchy,
            bases: Vec::new(),
            bases_partial: false,
            vtables: Vec::new(),
            derived: Vec::new(),
            constructors: Vec::new(),
            destructors: Vec::new(),
            methods: Vec::new(),
        });
        classes.insert(descriptor, model.classes.len() - 1);
        Some(model.classes.len() - 1)
    };
    let own: Vec<(u64, u64)> = locators
        .values()
        .map(|locator| (locator.descriptor, locator.hierarchy))
        .collect();
    for (descriptor, hierarchy) in own {
        let Some(index) = class_of(model, descriptor, Some(hierarchy)) else {
            model.reason(format!("more than {MAX_CLASSES} classes"));
            break;
        };
        if !model.classes[index].bases.is_empty() || model.classes[index].kind.is_some() {
            continue;
        }
        // Hierarchy.
        let attributes = data.u32(hierarchy + 4).unwrap_or(0);
        model.classes[index].kind = Some(if attributes & 2 != 0 {
            "virtual"
        } else if attributes & 1 != 0 {
            "multiple"
        } else {
            "single"
        });
        let count = data.u32(hierarchy + 8).unwrap_or(0) as usize;
        let array = field(hierarchy + 12);
        let (Some(array), true) = (array, count >= 1) else {
            model.classes[index].bases_partial = true;
            continue;
        };
        if count > MAX_BASES + 1 {
            model.classes[index].bases_partial = true;
        }
        let entries: Vec<u64> = (0..count.min(MAX_BASES + 1) as u64)
            .map_while(|slot| field(array.checked_add(4 * slot)?))
            .collect();
        if entries.len() < count.min(MAX_BASES + 1) {
            model.classes[index].bases_partial = true;
        }
        let mut next_direct = 1usize;
        for (position, &entry) in entries.iter().enumerate().skip(1) {
            // A 32-bit entry address is a word of the file: it may sit at
            // the top of the address space.
            let Some(entry_end) = entry.checked_add(24) else {
                model.classes[index].bases_partial = true;
                continue;
            };
            let (Some(base_descriptor), Some(contained), Some(mdisp), Some(pdisp), Some(vdisp)) = (
                field(entry),
                data.u32(entry + 4),
                data.i32(entry + 8),
                data.i32(entry + 12),
                data.i32(entry + 16),
            ) else {
                model.classes[index].bases_partial = true;
                continue;
            };
            let base_attributes = data.u32(entry_end - 4).unwrap_or(0);
            let direct = position == next_direct;
            if direct {
                // `contained` is a file word: saturate on a 32-bit host.
                next_direct = position
                    .saturating_add(1)
                    .saturating_add(contained as usize);
            }
            let base_class = class_of(model, base_descriptor, None);
            let Some(base_class) = base_class else {
                model.classes[index].bases_partial = true;
                continue;
            };
            let virtual_base = pdisp != -1;
            let name = model.classes[base_class].name.clone();
            model.classes[index].bases.push(Base {
                name,
                class: Some(base_class),
                offset: if virtual_base {
                    i64::from(vdisp)
                } else {
                    i64::from(mdisp)
                },
                virtual_base,
                // BCD_NOTVISIBLE (1) and BCD_PRIVORPROTBASE (4).
                public: base_attributes & 5 == 0,
                direct,
                evidence: entry,
            });
        }
    }
    let with_locator: std::collections::HashSet<usize> = locators
        .values()
        .filter_map(|locator| classes.get(&locator.descriptor).copied())
        .collect();
    model.base_only = model.classes.len() - with_locator.len();
    // Vftables: the word before slot 0 holds a locator's address.
    let locator_at: HashMap<u64, u64> = locators.keys().map(|&at| (at, at)).collect();
    let step = data.word;
    let mut tables = Vec::new();
    for word in data.words() {
        let value = if wide {
            data.raw64(word)
        } else {
            data.pointer(word)
        };
        let Some(value) = value else {
            continue;
        };
        if locator_at.contains_key(&value) {
            tables.push((word + step, value));
        }
    }
    let headers: std::collections::HashSet<u64> =
        tables.iter().map(|(table, _)| table - step).collect();
    for (table, locator_address) in tables {
        if model.vtables.len() >= MAX_VTABLES {
            model.reason(format!("more than {MAX_VTABLES} vtables"));
            break;
        }
        let locator = &locators[&locator_address];
        let mut slots = Vec::new();
        let mut end = "non_code_word";
        for slot in 0..=MAX_SLOTS as u64 {
            if slot == MAX_SLOTS as u64 {
                end = "slot_bound";
                break;
            }
            let Some(at) = table.checked_add(step * slot) else {
                end = "unreadable";
                break;
            };
            if headers.contains(&at) {
                end = "next_table";
                break;
            }
            match data.raw_word(at) {
                // In a 32-bit image whose tables share a section with code,
                // a locator or another table's header is in that section
                // too: such an address is no slot.
                Some(value)
                    if data.is_code(value)
                        && data.may_point(at)
                        && (wide
                            || !(locators.contains_key(&value) || headers.contains(&value))) =>
                {
                    slots.push(SlotTarget::Code(value))
                }
                Some(_) => break,
                None => {
                    end = "unreadable";
                    break;
                }
            }
        }
        model.vtables.push(Vtable {
            address: table,
            class: classes.get(&locator.descriptor).copied(),
            offset: locator.offset,
            header: Some(locator_address),
            slots,
            end,
            source: Source::MsvcRtti,
            stores: Vec::new(),
        });
    }
}
