//! Mach-O import slots against hostile load commands (finding 2-H3).

use std::path::Path;
use std::sync::Arc;

use super::*;

const SLOTS: usize = 64;

/// A 64-bit two-level Mach-O with one `LC_LOAD_DYLIB` named `dylib`, one
/// undefined symbol `_imp` bound to library ordinal 1, and a `__got` of
/// [`SLOTS`] non-lazy pointers whose indirect rows all name that symbol.
fn macho_with_dylib(dylib: &str) -> Vec<u8> {
    let put32 = |buffer: &mut Vec<u8>, offset: usize, value: u32| {
        buffer[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    };
    let put64 = |buffer: &mut Vec<u8>, offset: usize, value: u64| {
        buffer[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
    };
    let name_bytes = (dylib.len() + 1).next_multiple_of(8);
    let dylib_size = 24 + name_bytes;
    let commands = 152 + 24 + 80 + dylib_size;
    let data = (32 + commands).next_multiple_of(0x1000);
    let indirect = data + SLOTS * 8;
    let symbols = indirect + SLOTS * 4;
    let strings = symbols + 16;
    let mut bytes = vec![0_u8; strings + 8];
    put32(&mut bytes, 0, 0xfeed_facf);
    put32(&mut bytes, 4, 0x0100_000c); // CPU_TYPE_ARM64
    put32(&mut bytes, 12, 2); // MH_EXECUTE
    put32(&mut bytes, 16, 4);
    put32(&mut bytes, 20, commands as u32);
    put32(&mut bytes, 24, 0x80); // MH_TWOLEVEL
    // LC_SEGMENT_64 __DATA with one S_NON_LAZY_SYMBOL_POINTERS section.
    let segment = 32;
    put32(&mut bytes, segment, 0x19);
    put32(&mut bytes, segment + 4, 152);
    bytes[segment + 8..segment + 14].copy_from_slice(b"__DATA");
    put64(&mut bytes, segment + 24, 0x4000);
    put64(&mut bytes, segment + 32, 0x1000);
    put64(&mut bytes, segment + 40, data as u64);
    put64(&mut bytes, segment + 48, (SLOTS * 8) as u64);
    put32(&mut bytes, segment + 56, 3);
    put32(&mut bytes, segment + 60, 3);
    put32(&mut bytes, segment + 64, 1);
    let section = segment + 72;
    bytes[section..section + 5].copy_from_slice(b"__got");
    bytes[section + 16..section + 22].copy_from_slice(b"__DATA");
    put64(&mut bytes, section + 32, 0x4000);
    put64(&mut bytes, section + 40, (SLOTS * 8) as u64);
    put32(&mut bytes, section + 48, data as u32);
    put32(&mut bytes, section + 52, 3);
    put32(&mut bytes, section + 64, 0x6);
    // LC_SYMTAB.
    let symtab = segment + 152;
    put32(&mut bytes, symtab, 0x2);
    put32(&mut bytes, symtab + 4, 24);
    put32(&mut bytes, symtab + 8, symbols as u32);
    put32(&mut bytes, symtab + 12, 1);
    put32(&mut bytes, symtab + 16, strings as u32);
    put32(&mut bytes, symtab + 20, 8);
    // LC_DYSYMTAB.
    let dysymtab = symtab + 24;
    put32(&mut bytes, dysymtab, 0xb);
    put32(&mut bytes, dysymtab + 4, 80);
    put32(&mut bytes, dysymtab + 56, indirect as u32);
    put32(&mut bytes, dysymtab + 60, SLOTS as u32);
    // LC_LOAD_DYLIB.
    let load = dysymtab + 80;
    put32(&mut bytes, load, 0xc);
    put32(&mut bytes, load + 4, dylib_size as u32);
    put32(&mut bytes, load + 8, 24);
    bytes[load + 24..load + 24 + dylib.len()].copy_from_slice(dylib.as_bytes());
    // One undefined external symbol bound to library ordinal 1.
    put32(&mut bytes, symbols, 1);
    bytes[symbols + 4] = 0x01;
    bytes[symbols + 6..symbols + 8].copy_from_slice(&0x0100_u16.to_le_bytes());
    bytes[strings + 1..strings + 5].copy_from_slice(b"_imp");
    bytes
}

fn open(bytes: Vec<u8>) -> Image {
    Image::open_snapshot_bytes(Path::new("import-slots.macho"), Arc::from(bytes)).unwrap()
}

#[test]
fn a_long_dylib_name_is_not_copied_into_every_import_slot() {
    // 64 KiB of name and 64 slots: before the fix the image kept one owned
    // copy per slot (4 MiB from a 70 KiB file; 8 GiB at the review's sizes).
    let bytes = macho_with_dylib(&"L".repeat(64 * 1024));
    let file_size = bytes.len();
    let image = open(bytes);
    let slots = image.import_slots();
    assert_eq!(slots.len(), SLOTS);
    assert!(
        slots
            .values()
            .all(|slot| { slot.name.as_ref().is_some_and(|(name, _)| name == "_imp") })
    );
    let retained: usize = slots
        .values()
        .filter_map(|slot| slot.library.as_ref())
        .map(|(name, _)| name.len())
        .sum();
    assert!(
        retained <= file_size,
        "{retained} library name bytes kept for a {file_size}-byte file"
    );
}

#[test]
fn slots_of_one_dylib_share_one_copy_of_its_name() {
    const LIBSYSTEM: &str = "/usr/lib/libSystem.B.dylib";
    let image = open(macho_with_dylib(LIBSYSTEM));
    let slots = image.import_slots();
    assert_eq!(slots.len(), SLOTS);
    let first = slots.values().next().unwrap().library.clone().unwrap();
    assert_eq!(&*first.0, LIBSYSTEM);
    assert!(slots.values().all(|slot| {
        slot.library
            .as_ref()
            .is_some_and(|(name, offset)| Arc::ptr_eq(name, &first.0) && *offset == first.1)
    }));
    // The longest name kept is a path of PATH_MAX bytes; one byte more is
    // no library name, and the slots keep their symbols.
    let longest = format!("/{}", "a".repeat(1023));
    let image = open(macho_with_dylib(&longest));
    assert!(image.import_slots().values().all(|slot| {
        slot.library
            .as_ref()
            .is_some_and(|(name, _)| **name == *longest)
    }));
    let image = open(macho_with_dylib(&format!("{longest}a")));
    assert_eq!(image.import_slots().len(), SLOTS);
    assert!(image.import_slots().values().all(|slot| {
        slot.library.is_none() && slot.name.as_ref().is_some_and(|(name, _)| name == "_imp")
    }));
}

/// Synthetic ELF64 x86-64 `-rdynamic` executable with:
/// - `.plt` at `0x4000` containing `jmp [rip + 0x1ffa]` (`0x6000` GOT slot)
/// - `.text` at `0x4020` containing:
///   - `0x4020` (`local_die`): `ud2` (call-free local noreturn function)
///   - `0x4030` (`caller`): `call 0x4000` (`local_die@plt`); `nop`; `ret`
/// - `.dynamic`, `.dynsym`, `.dynstr`, `.rela.plt` at `0x5000`
/// - `.got.plt` at `0x6000`
fn rdynamic_elf64_with_local_plt_noreturn() -> Vec<u8> {
    let put16 = |b: &mut [u8], o: usize, v: u16| b[o..o + 2].copy_from_slice(&v.to_le_bytes());
    let put32 = |b: &mut [u8], o: usize, v: u32| b[o..o + 4].copy_from_slice(&v.to_le_bytes());
    let put64 = |b: &mut [u8], o: usize, v: u64| b[o..o + 8].copy_from_slice(&v.to_le_bytes());

    let mut bytes = vec![0u8; 0x4000];
    // ELF64 header (e_machine = EM_X86_64 = 62, ET_DYN = 3).
    bytes[0..4].copy_from_slice(b"\x7fELF");
    bytes[4] = 2;
    bytes[5] = 1;
    bytes[6] = 1;
    put16(&mut bytes, 16, 3);
    put16(&mut bytes, 18, 62);
    put32(&mut bytes, 20, 1);
    put64(&mut bytes, 24, 0x4030);
    put64(&mut bytes, 32, 64); // e_phoff
    put64(&mut bytes, 40, 0x3800); // e_shoff
    put16(&mut bytes, 52, 64); // e_ehsize
    put16(&mut bytes, 54, 56); // e_phentsize
    put16(&mut bytes, 56, 4); // e_phnum (3 PT_LOAD + 1 PT_DYNAMIC)
    put16(&mut bytes, 58, 64); // e_shentsize
    put16(&mut bytes, 60, 7); // e_shnum
    put16(&mut bytes, 62, 6); // e_shstrndx

    let write_phdr =
        |b: &mut [u8], idx: usize, ptype: u32, flags: u32, off: u64, va: u64, sz: u64| {
            let base = 64 + idx * 56;
            put32(b, base, ptype);
            put32(b, base + 4, flags);
            put64(b, base + 8, off);
            put64(b, base + 16, va);
            put64(b, base + 24, va);
            put64(b, base + 32, sz);
            put64(b, base + 40, sz);
            put64(b, base + 48, 0x1000);
        };
    write_phdr(&mut bytes, 0, 1, 5, 0x1000, 0x4000, 0x1000); // R-X (.plt + .text)
    write_phdr(&mut bytes, 1, 1, 4, 0x2000, 0x5000, 0x1000); // R-- (dynamic tables)
    write_phdr(&mut bytes, 2, 1, 6, 0x3000, 0x6000, 0x0400); // RW- (.got.plt)
    write_phdr(&mut bytes, 3, 2, 4, 0x2000, 0x5000, 0x00c0); // PT_DYNAMIC

    // .plt at 0x4000 (file 0x1000): jmp qword ptr [rip + 0x1ffa] -> slot 0x6000
    bytes[0x1000..0x1006].copy_from_slice(&[0xff, 0x25, 0xfa, 0x1f, 0x00, 0x00]);
    // local_die at 0x4020 (file 0x1020): ud2
    bytes[0x1020..0x1022].copy_from_slice(&[0x0f, 0x0b]);
    // caller at 0x4030 (file 0x1030): call 0x4000 (-0x35 = 0xffffffcb); nop; ret
    bytes[0x1030..0x1037].copy_from_slice(&[0xe8, 0xcb, 0xff, 0xff, 0xff, 0x90, 0xc3]);

    // .dynamic at 0x5000 (file 0x2000)
    let dyn_entries: [(u64, u64); 9] = [
        (5, 0x5200),                // DT_STRTAB
        (10, 0x40),                 // DT_STRSZ
        (6, 0x5100),                // DT_SYMTAB
        (11, 24),                   // DT_SYMENT
        (23, 0x5300),               // DT_JMPREL
        (2, 24),                    // DT_PLTRELSZ
        (20, 7),                    // DT_PLTREL = DT_RELA
        (0x6fff_fffb, 0x0800_0000), // DT_FLAGS_1 = DF_1_PIE
        (0, 0),                     // DT_NULL
    ];
    for (i, &(tag, val)) in dyn_entries.iter().enumerate() {
        put64(&mut bytes, 0x2000 + i * 16, tag);
        put64(&mut bytes, 0x2000 + i * 16 + 8, val);
    }

    // .dynsym at 0x5100 (file 0x2100): entry 0 null, entry 1 = local_die (STB_GLOBAL|STT_FUNC, shndx=2, value=0x4020)
    let sym1 = 0x2100 + 24;
    put32(&mut bytes, sym1, 1); // st_name -> "local_die"
    bytes[sym1 + 4] = (1 << 4) | 2; // STB_GLOBAL | STT_FUNC
    bytes[sym1 + 5] = 0; // STV_DEFAULT
    put16(&mut bytes, sym1 + 6, 2); // st_shndx = .text (section 2)
    put64(&mut bytes, sym1 + 8, 0x4020); // st_value
    put64(&mut bytes, sym1 + 16, 2); // st_size

    // .dynstr at 0x5200 (file 0x2200)
    bytes[0x2201..0x220a].copy_from_slice(b"local_die");

    // .rela.plt at 0x5300 (file 0x2300): r_offset = 0x6000, r_info = (1 << 32) | R_X86_64_JUMP_SLOT (7)
    put64(&mut bytes, 0x2300, 0x6000);
    put64(&mut bytes, 0x2308, (1u64 << 32) | 7);
    put64(&mut bytes, 0x2310, 0);

    // .shstrtab at file 0x3500
    let shstr = b"\0.plt\0.text\0.dynsym\0.dynstr\0.rela.plt\0.shstrtab\0";
    bytes[0x3500..0x3500 + shstr.len()].copy_from_slice(shstr);

    // Section headers at file 0x3800
    let write_shdr = |b: &mut [u8],
                      idx: usize,
                      name: u32,
                      stype: u32,
                      flags: u64,
                      addr: u64,
                      off: u64,
                      sz: u64,
                      link: u32,
                      entsize: u64| {
        let base = 0x3800 + idx * 64;
        put32(b, base, name);
        put32(b, base + 4, stype);
        put64(b, base + 8, flags);
        put64(b, base + 16, addr);
        put64(b, base + 24, off);
        put64(b, base + 32, sz);
        put32(b, base + 40, link);
        put64(b, base + 56, entsize);
    };
    write_shdr(&mut bytes, 1, 1, 1, 6, 0x4000, 0x1000, 0x20, 0, 0); // .plt
    write_shdr(&mut bytes, 2, 6, 1, 6, 0x4020, 0x1020, 0x40, 0, 0); // .text
    write_shdr(&mut bytes, 3, 12, 11, 2, 0x5100, 0x2100, 48, 4, 24); // .dynsym
    write_shdr(&mut bytes, 4, 20, 3, 2, 0x5200, 0x2200, 0x40, 0, 0); // .dynstr
    write_shdr(&mut bytes, 5, 28, 4, 2, 0x5300, 0x2300, 24, 3, 24); // .rela.plt
    write_shdr(&mut bytes, 6, 38, 3, 0, 0, 0x3500, shstr.len() as u64, 0, 0); // .shstrtab
    bytes
}

#[test]
fn elf_rdynamic_local_plt_resolves_target_and_proves_noreturn_through_stub() {
    let bytes = rdynamic_elf64_with_local_plt_noreturn();
    let image = Image::open_snapshot_bytes(Path::new("rdynamic.elf"), Arc::from(bytes.clone()))
        .expect("open synthetic elf");
    assert_eq!(image.local_plt_slot_target(0x6000), Some(0x4020));

    // Caller at 0x4030 calls local_die@plt (0x4000). Because local_die (0x4020)
    // is proved noreturn through its local PLT stub, the fallthrough nop/ret at
    // 0x4035 is pruned.
    let graph = crate::analysis::analyze_function(
        &image,
        0x4030,
        crate::analysis::Limits {
            max_instructions: 64,
            max_blocks: 16,
        },
    )
    .expect("analyze caller");
    assert_eq!(graph.blocks.len(), 1);
    assert_eq!(graph.blocks[0].instructions.len(), 1);
    assert!(
        graph
            .warnings
            .iter()
            .any(|w| w.starts_with(crate::analysis::NORETURN_WARNING_PREFIX)),
        "expected noreturn warning, got: {:?}",
        graph.warnings
    );

    // Exported local function in .dynsym keeps SymbolRole::Export and exposes
    // its .rela.plt slot so CalleeNames maps the PLT stub to 0x4020.
    let mut source = crate::nav_format::Source::from_owned(Arc::from(bytes));
    let collected = crate::symbols::collect_from_source(
        &mut source,
        crate::nav_format::ViewOrigin::Binary,
        32,
        64 * 1024,
    )
    .expect("read symbols")
    .expect("elf symbols");
    let local_die = collected
        .rows
        .iter()
        .find(|row| row.name == "local_die")
        .expect("local_die row");
    assert_eq!(local_die.role, crate::symbols::SymbolRole::Export);
    assert_eq!(local_die.slots.len(), 1);
    assert_eq!(local_die.slots[0].address, 0x6000);
}

#[test]
fn elf_local_slots_reject_interposable_shared_library_special_shndx_and_rodata() {
    let put16 = |b: &mut [u8], o: usize, v: u16| b[o..o + 2].copy_from_slice(&v.to_le_bytes());
    let put64 = |b: &mut [u8], o: usize, v: u64| b[o..o + 8].copy_from_slice(&v.to_le_bytes());

    // 1. Interposable ET_DYN shared library (no PT_INTERP, no DF_1_PIE,
    //    STV_DEFAULT global symbol) must NOT resolve local_plt_slot_target.
    let mut shared = rdynamic_elf64_with_local_plt_noreturn();
    // Clear DT_FLAGS_1 entry (index 7 at file 0x2000 + 7 * 16).
    put64(&mut shared, 0x2000 + 7 * 16, 0);
    put64(&mut shared, 0x2000 + 7 * 16 + 8, 0);
    let image = Image::open_snapshot_bytes(Path::new("shared.so"), Arc::from(shared.clone()))
        .expect("open shared.so");
    assert_eq!(image.local_plt_slot_target(0x6000), None);

    // 1b. Same shared library with STV_PROTECTED (sym[5] = 3) resolves locally.
    let mut protected = shared.clone();
    protected[0x2100 + 24 + 5] = 3;
    let image = Image::open_snapshot_bytes(Path::new("protected.so"), Arc::from(protected))
        .expect("open protected.so");
    assert_eq!(image.local_plt_slot_target(0x6000), Some(0x4020));

    // 2. SHN_ABS (0xfff1) in PIE executable must be rejected.
    let mut shn_abs = rdynamic_elf64_with_local_plt_noreturn();
    put16(&mut shn_abs, 0x2100 + 24 + 6, 0xfff1);
    let image = Image::open_snapshot_bytes(Path::new("shn_abs.elf"), Arc::from(shn_abs))
        .expect("open shn_abs.elf");
    assert_eq!(image.local_plt_slot_target(0x6000), None);

    // 3. Non-zero r_addend on a slot relocation must not resolve local_target.
    let mut nonzero_addend = rdynamic_elf64_with_local_plt_noreturn();
    put64(&mut nonzero_addend, 0x2310, 8);
    let image = Image::open_snapshot_bytes(Path::new("addend.elf"), Arc::from(nonzero_addend))
        .expect("open addend.elf");
    assert_eq!(image.local_plt_slot_target(0x6000), None);

    // 4. Target lying in the RX PT_LOAD segment (0x4000..0x5000) but outside
    //    SHF_EXECINSTR sections (.plt 0x4000..0x4020, .text 0x4020..0x4060),
    //    such as .rodata at 0x4100, must be rejected by is_executable_code_address
    //    and by local_plt_slot_target.
    let mut rodata_target = rdynamic_elf64_with_local_plt_noreturn();
    put64(&mut rodata_target, 0x2100 + 24 + 8, 0x4100);
    let image = Image::open_snapshot_bytes(Path::new("rodata.elf"), Arc::from(rodata_target))
        .expect("open rodata.elf");
    assert!(image.is_executable_address(0x4100));
    assert!(!image.is_executable_code_address(0x4100));
    assert_eq!(image.local_plt_slot_target(0x6000), None);

    // 5. DT_RELAENT != 24 must reject relocations cleanly.
    let mut bad_relaent = rdynamic_elf64_with_local_plt_noreturn();
    put64(&mut bad_relaent, 0x2000 + 8 * 16, 9); // DT_RELAENT
    put64(&mut bad_relaent, 0x2000 + 8 * 16 + 8, 16);
    put64(&mut bad_relaent, 0x2000 + 9 * 16, 0);
    let image = Image::open_snapshot_bytes(Path::new("bad_relaent.elf"), Arc::from(bad_relaent))
        .expect("open bad_relaent.elf");
    assert_eq!(image.local_plt_slot_target(0x6000), None);

    // 6. DT_BIND_NOW / DF_1_NOW without PT_GNU_RELRO does NOT make a
    //    writable GLOB_DAT slot read-only, so local_target must stay None.
    let mut bind_now_glob = rdynamic_elf64_with_local_plt_noreturn();
    // Change relocation at 0x2300 from R_X86_64_JUMP_SLOT (7) to R_X86_64_GLOB_DAT (6).
    put64(&mut bind_now_glob, 0x2308, (1u64 << 32) | 6);
    // Point DT_RELA (7) / DT_RELASZ (8) at 0x5300 / 24 and set DF_1_PIE | DF_1_NOW.
    put64(&mut bind_now_glob, 0x2000 + 4 * 16, 7); // DT_RELA
    put64(&mut bind_now_glob, 0x2000 + 4 * 16 + 8, 0x5300);
    put64(&mut bind_now_glob, 0x2000 + 5 * 16, 8); // DT_RELASZ
    put64(&mut bind_now_glob, 0x2000 + 5 * 16 + 8, 24);
    put64(&mut bind_now_glob, 0x2000 + 6 * 16, 24); // DT_BIND_NOW
    put64(&mut bind_now_glob, 0x2000 + 6 * 16 + 8, 0);
    put64(&mut bind_now_glob, 0x2000 + 7 * 16 + 8, 0x0800_0001); // DF_1_PIE | DF_1_NOW
    let image = Image::open_snapshot_bytes(Path::new("bind_now.elf"), Arc::from(bind_now_glob))
        .expect("open bind_now.elf");
    assert_eq!(image.local_plt_slot_target(0x6000), None);
}

#[test]
fn noreturn_arg_proof_cache_uses_exact_keys_and_per_target_cap() {
    let bytes = rdynamic_elf64_with_local_plt_noreturn();
    let image = Image::open_snapshot_bytes(Path::new("cache.elf"), Arc::from(bytes))
        .expect("open cache.elf");
    let proof_a = Some(crate::analysis::NoReturnProof {
        instructions: 4,
        call_free: true,
        grounded: true,
        trap_after_call: false,
    });
    let key_a: crate::image::ConstArgKey = [Some(0), Some(1), None, None, None, None];
    let key_b: crate::image::ConstArgKey = [Some(0), Some(2), None, None, None, None];
    image.record_noreturn_arg_proof(0x4020, 1, key_a, proof_a);
    image.record_noreturn_arg_proof(0x4020, 1, key_b, None);
    assert_eq!(image.noreturn_arg_proof(0x4020, 1, key_a), Some(proof_a));
    assert_eq!(image.noreturn_arg_proof(0x4020, 1, key_b), Some(None));

    // Hammer one noisy target (like an assert(file, line) helper) past the
    // per-target cap (64) and verify a second target can still cache proofs.
    for line in 0u64..128 {
        let k = [Some(0x5000), Some(line), None, None, None, None];
        image.record_noreturn_arg_proof(0x4030, 1, k, None);
    }
    assert!(
        image
            .noreturn_arg_proof(0x4030, 1, [Some(0x5000), Some(100), None, None, None, None])
            .is_none(),
        "noisy target must be capped at 64 entries"
    );
    image.record_noreturn_arg_proof(0x4040, 1, key_a, proof_a);
    assert_eq!(image.noreturn_arg_proof(0x4040, 1, key_a), Some(proof_a));
}
