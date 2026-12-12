use std::sync::Arc;

use super::*;
use crate::analysis::{
    AnalysisStatus, Block, BoundaryConfidence, FunctionGraph, InstructionRecord, InstructionSet,
    Limits,
};
use crate::decompile::calls::CalleeSource;
use crate::decompile::{pipeline, profile};
use crate::image::Image;
use crate::jump_table::JumpTableEvidence;

fn temp_image(name: &str, bytes: &[u8]) -> (std::path::PathBuf, Image) {
    let dir = std::env::temp_dir().join(format!(
        "zword-preserved-test-{}-{}",
        std::process::id(),
        name
    ));
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join("input.bin");
    std::fs::write(&path, bytes).unwrap();
    let image = Image::open(&path).unwrap();
    (path, image)
}

/// Build a minimal ELF64 executable (x86-64 or AArch64) with `code` mapped at
/// `0x1000` (file offset `0x100`).
fn minimal_elf64(machine: u16, code: &[u8]) -> Vec<u8> {
    let mut bytes = vec![0u8; 0x100 + code.len()];
    bytes[..4].copy_from_slice(b"\x7fELF");
    bytes[4] = 2; // ELF64
    bytes[5] = 1; // little endian
    bytes[6] = 1; // EV_CURRENT
    bytes[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    bytes[18..20].copy_from_slice(&machine.to_le_bytes());
    bytes[20..24].copy_from_slice(&1u32.to_le_bytes());
    bytes[24..32].copy_from_slice(&0x1000u64.to_le_bytes()); // e_entry
    bytes[32..40].copy_from_slice(&64u64.to_le_bytes()); // e_phoff
    bytes[52..54].copy_from_slice(&64u16.to_le_bytes()); // e_ehsize
    bytes[54..56].copy_from_slice(&56u16.to_le_bytes()); // e_phentsize
    bytes[56..58].copy_from_slice(&1u16.to_le_bytes()); // e_phnum

    // PT_LOAD at offset 0x100 -> vaddr 0x1000, PF_R | PF_X
    let ph = 64;
    bytes[ph..ph + 4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    bytes[ph + 4..ph + 8].copy_from_slice(&5u32.to_le_bytes()); // PF_R | PF_X
    bytes[ph + 8..ph + 16].copy_from_slice(&0x100u64.to_le_bytes()); // p_offset
    bytes[ph + 16..ph + 24].copy_from_slice(&0x1000u64.to_le_bytes()); // p_vaddr
    bytes[ph + 24..ph + 32].copy_from_slice(&0x1000u64.to_le_bytes()); // p_paddr
    bytes[ph + 32..ph + 40].copy_from_slice(&(code.len() as u64).to_le_bytes());
    bytes[ph + 40..ph + 48].copy_from_slice(&(code.len() as u64).to_le_bytes());
    bytes[ph + 48..ph + 56].copy_from_slice(&0x1000u64.to_le_bytes());
    bytes[0x100..0x100 + code.len()].copy_from_slice(code);
    bytes
}

/// Build an ELF64 `ET_DYN` image with `.text`, `.dynamic`, `.dynsym`,
/// `.dynstr`, `.shstrtab` so we can test interposable vs hidden/local/PIE
/// dynamic exports.
fn elf64_dso_with_exports(
    is_pie: bool,
    symbolic: bool,
    code: &[u8],
    symbols: &[(&str, u8, u8, u64)], // (name, st_bind, st_vis, st_value)
) -> Vec<u8> {
    let mut bytes = vec![0u8; 0x3000];
    let put16 =
        |buf: &mut [u8], off: usize, v: u16| buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
    let put32 =
        |buf: &mut [u8], off: usize, v: u32| buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
    let put64 =
        |buf: &mut [u8], off: usize, v: u64| buf[off..off + 8].copy_from_slice(&v.to_le_bytes());

    // ELF64 header: ET_DYN (3), EM_X86_64 (62)
    bytes[..4].copy_from_slice(b"\x7fELF");
    bytes[4] = 2;
    bytes[5] = 1;
    bytes[6] = 1;
    put16(&mut bytes, 16, 3); // ET_DYN
    put16(&mut bytes, 18, 62); // EM_X86_64
    put32(&mut bytes, 20, 1);
    put64(&mut bytes, 24, 0x1000);
    put64(&mut bytes, 32, 64); // e_phoff
    put64(&mut bytes, 40, 0x2800); // e_shoff
    put16(&mut bytes, 52, 64); // e_ehsize
    put16(&mut bytes, 54, 56); // e_phentsize
    put16(&mut bytes, 56, 3); // e_phnum (PT_LOAD code, PT_LOAD data, PT_DYNAMIC)
    put16(&mut bytes, 58, 64); // e_shentsize
    put16(&mut bytes, 60, 5); // e_shnum (null, .text, .dynsym, .dynstr, .shstrtab)
    put16(&mut bytes, 62, 4); // e_shstrndx

    // PHDR 0: PT_LOAD code at file 0x1000 -> vaddr 0x1000, size 0x1000, PF_R | PF_X
    put32(&mut bytes, 64, 1);
    put32(&mut bytes, 68, 5);
    put64(&mut bytes, 72, 0x1000);
    put64(&mut bytes, 80, 0x1000);
    put64(&mut bytes, 88, 0x1000);
    put64(&mut bytes, 96, 0x1000);
    put64(&mut bytes, 104, 0x1000);
    put64(&mut bytes, 112, 0x1000);

    // PHDR 1: PT_LOAD data at file 0x2000 -> vaddr 0x2000, size 0x800, PF_R | PF_W
    put32(&mut bytes, 120, 1);
    put32(&mut bytes, 124, 6);
    put64(&mut bytes, 128, 0x2000);
    put64(&mut bytes, 136, 0x2000);
    put64(&mut bytes, 144, 0x2000);
    put64(&mut bytes, 152, 0x800);
    put64(&mut bytes, 160, 0x800);
    put64(&mut bytes, 168, 0x1000);

    // PHDR 2: PT_DYNAMIC at file 0x2000 -> vaddr 0x2000, size 0x100
    put32(&mut bytes, 176, 2);
    put32(&mut bytes, 180, 6);
    put64(&mut bytes, 184, 0x2000);
    put64(&mut bytes, 192, 0x2000);
    put64(&mut bytes, 200, 0x2000);
    put64(&mut bytes, 208, 0x100);
    put64(&mut bytes, 216, 0x100);
    put64(&mut bytes, 224, 8);

    // Code at 0x1000
    bytes[0x1000..0x1000 + code.len()].copy_from_slice(code);

    // .dynstr at 0x2300
    let mut dynstr = vec![0u8];
    let mut name_offs = Vec::new();
    for (name, _, _, _) in symbols {
        name_offs.push(dynstr.len() as u32);
        dynstr.extend_from_slice(name.as_bytes());
        dynstr.push(0);
    }
    bytes[0x2300..0x2300 + dynstr.len()].copy_from_slice(&dynstr);

    // .dynsym at 0x2100 (row 0 = null, then symbols)
    let dynsym_count = 1 + symbols.len();
    for (i, &(_, bind, vis, value)) in symbols.iter().enumerate() {
        let off = 0x2100 + (i + 1) * 24;
        put32(&mut bytes, off, name_offs[i]);
        bytes[off + 4] = (bind << 4) | 2; // STT_FUNC
        bytes[off + 5] = vis;
        put16(&mut bytes, off + 6, 1); // shndx = .text
        put64(&mut bytes, off + 8, value);
        put64(&mut bytes, off + 16, 16);
    }

    // .dynamic at 0x2000
    let mut dyn_rows: Vec<(u64, u64)> = vec![
        (5, 0x2300),               // DT_STRTAB
        (6, 0x2100),               // DT_SYMTAB
        (10, dynstr.len() as u64), // DT_STRSZ
        (11, 24),                  // DT_SYMENT
    ];
    if symbolic {
        dyn_rows.push((16, 0)); // DT_SYMBOLIC
    }
    if is_pie {
        dyn_rows.push((0x6fff_fffb, 0x0800_0000)); // DT_FLAGS_1 = DF_1_PIE
    }
    dyn_rows.push((0, 0)); // DT_NULL
    for (i, (tag, val)) in dyn_rows.into_iter().enumerate() {
        put64(&mut bytes, 0x2000 + i * 16, tag);
        put64(&mut bytes, 0x2000 + i * 16 + 8, val);
    }

    // .shstrtab at 0x2400
    let shstr = b"\0.text\0.dynsym\0.dynstr\0.shstrtab\0";
    bytes[0x2400..0x2400 + shstr.len()].copy_from_slice(shstr);

    let write_shdr = |buf: &mut [u8],
                      idx: usize,
                      name: u32,
                      kind: u32,
                      flags: u64,
                      addr: u64,
                      off: u64,
                      size: u64,
                      link: u32,
                      entsize: u64| {
        let base = 0x2800 + idx * 64;
        put32(buf, base, name);
        put32(buf, base + 4, kind);
        put64(buf, base + 8, flags);
        put64(buf, base + 16, addr);
        put64(buf, base + 24, off);
        put64(buf, base + 32, size);
        put32(buf, base + 40, link);
        put64(buf, base + 56, entsize);
    };
    write_shdr(&mut bytes, 1, 1, 1, 6, 0x1000, 0x1000, 0x1000, 0, 0); // .text
    write_shdr(
        &mut bytes,
        2,
        7,
        11,
        2,
        0x2100,
        0x2100,
        (dynsym_count * 24) as u64,
        3,
        24,
    ); // .dynsym
    write_shdr(
        &mut bytes,
        3,
        15,
        3,
        2,
        0x2300,
        0x2300,
        dynstr.len() as u64,
        0,
        0,
    ); // .dynstr
    write_shdr(&mut bytes, 4, 23, 3, 0, 0, 0x2400, shstr.len() as u64, 0, 0); // .shstrtab
    bytes
}

fn bit(abi: PreservedAbi, reg: &str) -> u64 {
    1u64 << abi.bit_of_root(reg).expect(reg)
}

#[test]
fn vex_callee_preserves_gpr_and_vector_regs_and_completes_caller_under_bit_57() {
    // Caller at 0x1000:
    //   mov r9, rdi            ; 49 89 f9
    //   vmovdqu xmm1, [rsi]    ; c5 fa 6f 0e
    //   call 0x1020            ; e8 14 00 00 00
    //   mov rax, r9            ; 4c 89 c8
    //   vmovdqu [rdi], xmm1    ; c5 fa 7f 0f
    //   ret                    ; c3
    // Callee at 0x1020 (like ZSTD_safecopyLiterals: uses vmovdqu xmm0, never touches r9 or xmm1):
    //   vmovdqu xmm0, [rsi]    ; c5 fa 6f 06
    //   vmovdqu [rdi], xmm0    ; c5 fa 7f 07
    //   ret                    ; c3
    let mut code = vec![0x90u8; 0x40];
    let caller: &[u8] = &[
        0x49, 0x89, 0xf9, // mov r9, rdi (0x1000..0x1003)
        0xc5, 0xfa, 0x6f, 0x0e, // vmovdqu xmm1, [rsi] (0x1003..0x1007)
        0xe8, 0x14, 0x00, 0x00, 0x00, // call 0x1020 (0x1007..0x100c)
        0x4c, 0x89, 0xc8, // mov rax, r9 (0x100c..0x100f)
        0xc5, 0xfa, 0x7f, 0x0f, // vmovdqu [rdi], xmm1 (0x100f..0x1013)
        0xc3, // ret
    ];
    let callee: &[u8] = &[
        0xc5, 0xfa, 0x6f, 0x06, // vmovdqu xmm0, [rsi]
        0xc5, 0xfa, 0x7f, 0x07, // vmovdqu [rdi], xmm0
        0xc3, // ret
    ];
    code[..caller.len()].copy_from_slice(caller);
    code[0x20..0x20 + callee.len()].copy_from_slice(callee);

    let (path, image) = temp_image("vex_callee", &minimal_elf64(62, &code));
    let abi = PreservedAbi::SysvAmd64;
    let body = analyze_preserved_body(&image, 0x1020, abi, &|addr| {
        image.is_executable_code_address(addr).then_some(addr)
    })
    .expect("VEX callee must be proved under schema 51");
    let mask = body.unwritten_kept;
    assert_ne!(mask & bit(abi, "r9"), 0, "r9 must be preserved");
    assert_ne!(mask & bit(abi, "r10"), 0, "r10 must be preserved");
    assert_ne!(mask & bit(abi, "xmm1"), 0, "xmm1 must be preserved");
    assert_ne!(mask & bit(abi, "ymmh1"), 0, "ymmh1 must be preserved");
    // VEX.128 write to xmm0 clobbers BOTH xmm0 and ymmh0!
    assert_eq!(mask & bit(abi, "xmm0"), 0, "xmm0 was written");
    assert_eq!(
        mask & bit(abi, "ymmh0"),
        0,
        "VEX.128 vmovdqu xmm0 must zero/clobber ymmh0"
    );

    // End-to-end check: caller fails with unknown_r9 / unknown_xmm1 before bit 57,
    // and completes cleanly with bit 57 enabled.
    let graph = crate::analysis::analyze_function(
        &image,
        0x1000,
        crate::analysis::Limits {
            max_instructions: 64,
            max_blocks: 16,
        },
    )
    .unwrap();
    use crate::decompile::callee_reads::{CalleeArity, analyze_arity, resolve_arity};
    use crate::ir::CallConvention;
    struct ProvedCallee(u64, Option<CalleeArity>);
    impl CalleeSource for ProvedCallee {
        fn callee_arity(&self, address: u64, convention: CallConvention) -> Option<CalleeArity> {
            if address == 0x1020 && convention == CallConvention::SysvAmd64 {
                self.1
            } else {
                None
            }
        }
        fn callee_preserved(&self, address: u64, req_abi: PreservedAbi, wanted: u64) -> u64 {
            if address == 0x1020 && req_abi.strict() == PreservedAbi::SysvAmd64.strict() {
                self.0 & wanted
            } else {
                0
            }
        }
    }
    let source = ProvedCallee(mask, None);
    let unproved = pipeline::run_with(&graph, &pipeline::Context::current(), &source);
    assert_eq!(
        unproved.decompilation.status,
        crate::decompile::DecompilationStatus::Partial
    );
    let proof = resolve_arity(0x1020, |address| {
        analyze_arity(&image, address, CallConvention::SysvAmd64)
    });
    assert!(proof.is_some_and(|p| p.exact_extended), "{proof:?}");
    let source = ProvedCallee(mask, proof);
    let before = pipeline::run_with(
        &graph,
        &pipeline::Context::for_profile(profile::before_callee_preserved_regs()),
        &source,
    );
    let after = pipeline::run_with(&graph, &pipeline::Context::current(), &source);
    let before_text: String = before
        .decompilation
        .lines
        .iter()
        .map(|l| l.text.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    let after_text: String = after
        .decompilation
        .lines
        .iter()
        .map(|l| l.text.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert_eq!(
        before.decompilation.status,
        crate::decompile::DecompilationStatus::Partial,
        "without bit 57, VEX callee should leave caller partial:\n{before_text}"
    );
    assert!(
        before_text.contains("unknown_rdi"),
        "without bit 57, VEX callee should leave rdi unknown:\n{before_text}"
    );
    assert!(
        before_text.contains("__result_xmm1"),
        "without bit 57, VEX callee should treat xmm1 as clobbered:\n{before_text}"
    );
    assert!(
        !after_text.contains("unknown_"),
        "with bit 57, caller must have zero unknown values:\n{after_text}"
    );
    assert!(
        !after_text.contains("__result_xmm1"),
        "with bit 57, caller must keep xmm1 across the VEX callee:\n{after_text}"
    );
    assert!(
        after_text.contains("return rdi;"),
        "with bit 57, caller must keep r9 (holding rdi) across the VEX callee:\n{after_text}"
    );
    assert_eq!(
        after.decompilation.status,
        crate::decompile::DecompilationStatus::Complete,
        "with bit 57, caller must be complete:\n{after_text}\n{:?}",
        after.decompilation.unknowns
    );

    drop(image);
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn subregister_and_vex_upper_writes_are_refused() {
    let abi = PreservedAbi::SysvAmd64;
    let check_clobbers =
        |name: &str, insns: &[u8], expected_clobbered: &[&str], expected_kept: &[&str]| {
            let mut code = vec![0x90u8; 0x30];
            code[..insns.len()].copy_from_slice(insns);
            let (path, image) = temp_image(name, &minimal_elf64(62, &code));
            let body = analyze_preserved_body(&image, 0x1000, abi, &|addr| {
                image.is_executable_code_address(addr).then_some(addr)
            })
            .unwrap_or_else(|| panic!("{name}: expected valid body"));
            for reg in expected_clobbered {
                assert_eq!(
                    body.unwritten_kept & bit(abi, reg),
                    0,
                    "{name}: {reg} must NOT be preserved"
                );
            }
            for reg in expected_kept {
                assert_ne!(
                    body.unwritten_kept & bit(abi, reg),
                    0,
                    "{name}: {reg} SHOULD be preserved"
                );
            }
            drop(image);
            let _ = std::fs::remove_dir_all(path.parent().unwrap());
        };

    // 8-bit low write: mov r9b, 1; ret
    check_clobbers(
        "write_r9b",
        &[0x41, 0xb1, 0x01, 0xc3],
        &["r9"],
        &["r10", "r11"],
    );
    // 16-bit write: mov r9w, 1; ret
    check_clobbers(
        "write_r9w",
        &[0x66, 0x41, 0xb9, 0x01, 0x00, 0xc3],
        &["r9"],
        &["r10"],
    );
    // 32-bit self-move zeroes upper 32 bits: mov r9d, r9d; ret
    check_clobbers(
        "write_r9d_self",
        &[0x45, 0x89, 0xc9, 0xc3],
        &["r9"],
        &["r10"],
    );
    // High-8-bit write: mov ch, 1; ret
    check_clobbers("write_ch", &[0xb5, 0x01, 0xc3], &["rcx"], &["rdx", "r9"]);
    // VEX.128 self-move zeroes ymmh1 while leaving xmm1 intact: vmovdqa xmm1, xmm1; ret
    check_clobbers(
        "vex_self_xmm1",
        &[0xc5, 0xf9, 0x6f, 0xc9, 0xc3],
        &["ymmh1"],
        &["xmm1", "ymmh2"],
    );
    // vzeroupper zeroes all ymmh0..15 while leaving xmm0..15 intact
    check_clobbers(
        "vzeroupper",
        &[0xc5, 0xf8, 0x77, 0xc3],
        &["ymmh0", "ymmh1", "ymmh15"],
        &["xmm0", "xmm1", "r9"],
    );
}

#[test]
fn dso_interposable_exports_are_refused_while_hidden_local_and_pie_succeed() {
    // Three identical leaf functions `xor eax, eax; ret`:
    //   0x1000: exported_global (STB_GLOBAL, STV_DEFAULT) -> interposable in DSO!
    //   0x1010: exported_hidden (STB_GLOBAL, STV_HIDDEN)  -> non-interposable
    //   0x1020: local_sym       (STB_LOCAL,  STV_DEFAULT) -> non-interposable
    //   0x1030: exported_weak   (STB_WEAK,   STV_DEFAULT) -> interposable even with DT_SYMBOLIC
    let mut code = vec![0x90u8; 0x50];
    for off in [0x00, 0x10, 0x20, 0x30] {
        code[off..off + 3].copy_from_slice(&[0x31, 0xc0, 0xc3]); // xor eax, eax; ret
    }
    let syms = [
        ("exported_global", 1u8, 0u8, 0x1000u64),
        ("exported_hidden", 1u8, 2u8, 0x1010u64),
        ("local_sym", 0u8, 0u8, 0x1020u64),
        ("exported_weak", 2u8, 0u8, 0x1030u64),
    ];

    // 1. Ordinary ET_DYN shared library (not PIE, not DT_SYMBOLIC)
    let (p_dso, dso) = temp_image(
        "dso_interposable",
        &elf64_dso_with_exports(false, false, &code, &syms),
    );
    assert!(
        dso.is_interposable_elf_export(0x1000),
        "DSO global default export must be interposable"
    );
    assert!(
        !dso.is_interposable_elf_export(0x1010),
        "DSO hidden export must not be interposable"
    );
    assert!(
        !dso.is_interposable_elf_export(0x1020),
        "DSO local symbol must not be interposable"
    );
    assert!(
        dso.is_interposable_elf_export(0x1030),
        "DSO weak default export must be interposable"
    );
    assert!(
        !dso.is_interposable_elf_export(0x1040),
        "non-exported address must not be interposable"
    );

    let resolve_in = |img: &Image, addr: u64| {
        (img.is_executable_code_address(addr) && !img.is_interposable_elf_export(addr))
            .then_some(addr)
    };
    let abi = PreservedAbi::SysvAmd64;
    assert!(
        analyze_preserved_body(&dso, 0x1000, abi, &|a| resolve_in(&dso, a)).is_none(),
        "interposable DSO export must yield no preserved summary"
    );
    assert!(
        analyze_preserved_body(&dso, 0x1010, abi, &|a| resolve_in(&dso, a)).is_some(),
        "STV_HIDDEN DSO function must yield preserved summary"
    );
    assert!(
        analyze_preserved_body(&dso, 0x1020, abi, &|a| resolve_in(&dso, a)).is_some(),
        "STB_LOCAL DSO function must yield preserved summary"
    );
    drop(dso);
    let _ = std::fs::remove_dir_all(p_dso.parent().unwrap());

    // 2. PIE executable (DF_1_PIE): global default export is non-interposable
    let (p_pie, pie) = temp_image(
        "pie_exports",
        &elf64_dso_with_exports(true, false, &code, &syms),
    );
    assert!(
        !pie.is_interposable_elf_export(0x1000),
        "PIE global export is non-interposable"
    );
    assert!(
        pie.is_interposable_elf_export(0x1030),
        "PIE weak default export remains interposable"
    );
    assert!(
        analyze_preserved_body(&pie, 0x1000, abi, &|a| resolve_in(&pie, a)).is_some(),
        "PIE global function must yield preserved summary"
    );
    drop(pie);
    let _ = std::fs::remove_dir_all(p_pie.parent().unwrap());
}

#[test]
fn transitive_chain_and_call_cycles_solve_as_greatest_fixpoint() {
    let abi = PreservedAbi::SysvAmd64;
    let r9 = bit(abi, "r9");
    let r10 = bit(abi, "r10");
    let r11 = bit(abi, "r11");

    // 1. Transitive chain A -> B -> C where B writes r10, C writes r11, none writes r9.
    let chain = |addr: u64| -> Option<Arc<PreservedBody>> {
        match addr {
            0x1000 => Some(Arc::new(PreservedBody {
                unwritten_kept: r9 | r10 | r11,
                saved_across_calls: 0,
                direct_callees: vec![0x2000],
                tail_callees: vec![],
            })),
            0x2000 => Some(Arc::new(PreservedBody {
                unwritten_kept: r9 | r11,
                saved_across_calls: 0,
                direct_callees: vec![0x3000],
                tail_callees: vec![],
            })),
            0x3000 => Some(Arc::new(PreservedBody {
                unwritten_kept: r9 | r10,
                saved_across_calls: 0,
                direct_callees: vec![],
                tail_callees: vec![],
            })),
            _ => None,
        }
    };
    assert_eq!(solve_preserved_fixpoint(0x1000, chain), r9);

    // 2. Direct self-recursion A -> A (like HUF_simpleQuickSort): writes r10, keeps r9/r11.
    let self_rec = |addr: u64| -> Option<Arc<PreservedBody>> {
        (addr == 0x1000).then(|| {
            Arc::new(PreservedBody {
                unwritten_kept: r9 | r11,
                saved_across_calls: 0,
                direct_callees: vec![0x1000],
                tail_callees: vec![],
            })
        })
    };
    assert_eq!(solve_preserved_fixpoint(0x1000, self_rec), r9 | r11);

    // 3. Mutual recursion A <-> B where A writes r10, B writes r11, neither writes r9.
    let mutual = |addr: u64| -> Option<Arc<PreservedBody>> {
        match addr {
            0x1000 => Some(Arc::new(PreservedBody {
                unwritten_kept: r9 | r11,
                saved_across_calls: 0,
                direct_callees: vec![0x2000],
                tail_callees: vec![],
            })),
            0x2000 => Some(Arc::new(PreservedBody {
                unwritten_kept: r9 | r10,
                saved_across_calls: 0,
                direct_callees: vec![0x1000],
                tail_callees: vec![],
            })),
            _ => None,
        }
    };
    assert_eq!(solve_preserved_fixpoint(0x1000, mutual), r9);

    // 4. Cycle calling an unproven external node C (returns None) clobbers all unwritten regs,
    //    while a register saved on private stack across the call survives.
    let with_ext = |addr: u64| -> Option<Arc<PreservedBody>> {
        match addr {
            0x1000 => Some(Arc::new(PreservedBody {
                unwritten_kept: r10,
                saved_across_calls: r9,
                direct_callees: vec![0x2000],
                tail_callees: vec![],
            })),
            0x2000 => None,
            _ => None,
        }
    };
    assert_eq!(solve_preserved_fixpoint(0x1000, with_ext), r9);
}

#[test]
fn private_stack_save_restore_survives_external_call_while_red_zone_is_refused() {
    let abi = PreservedAbi::SysvAmd64;
    // 1. Positive: push r9; mov r9d, 7; call rax (indirect/unproven); pop r9; ret
    let saved_code: &[u8] = &[
        0x41, 0x51, // push r9
        0x41, 0xb9, 0x07, 0x00, 0x00, 0x00, // mov r9d, 7
        0xff, 0xd0, // call rax (indirect)
        0x41, 0x59, // pop r9
        0xc3, // ret
    ];
    let (p1, img1) = temp_image("save_restore_ok", &minimal_elf64(62, saved_code));
    let body1 = analyze_preserved_body(&img1, 0x1000, abi, &|addr| {
        img1.is_executable_code_address(addr).then_some(addr)
    })
    .expect("indirect call inside callee is explained and clobbers unsaved regs");
    assert_eq!(
        body1.unwritten_kept, 0,
        "indirect call must clobber all unsaved caller-saved regs"
    );
    assert_ne!(
        body1.saved_across_calls & bit(abi, "r9"),
        0,
        "push r9 / pop r9 around indirect call must prove r9 preserved"
    );
    assert_eq!(
        body1.saved_across_calls & bit(abi, "r10"),
        0,
        "unsaved r10 must not be preserved across indirect call"
    );
    drop(img1);
    let _ = std::fs::remove_dir_all(p1.parent().unwrap());

    // 2. Negative: red-zone save across a call (mov [rsp-8], r9; call rax; mov r9, [rsp-8]; ret)
    let red_zone_code: &[u8] = &[
        0x4c, 0x89, 0x4c, 0x24, 0xf8, // mov [rsp-8], r9
        0xff, 0xd0, // call rax (clobbers [rsp-8]!)
        0x4c, 0x8b, 0x4c, 0x24, 0xf8, // mov r9, [rsp-8]
        0xc3, // ret
    ];
    let (p2, img2) = temp_image("red_zone_refused", &minimal_elf64(62, red_zone_code));
    let body2 = analyze_preserved_body(&img2, 0x1000, abi, &|addr| {
        img2.is_executable_code_address(addr).then_some(addr)
    })
    .unwrap();
    assert_eq!(
        body2.saved_across_calls & bit(abi, "r9"),
        0,
        "red-zone slot below SP is clobbered by call and must be refused"
    );
    drop(img2);
    let _ = std::fs::remove_dir_all(p2.parent().unwrap());

    // 3. Negative: escaped stack address (push r9; lea rdi, [rsp]; call rax; pop r9; ret)
    let escaped_code: &[u8] = &[
        0x41, 0x51, // push r9
        0x48, 0x8d, 0x3c, 0x24, // lea rdi, [rsp]
        0xff, 0xd0, // call rax (callee received pointer to r9 slot!)
        0x41, 0x59, // pop r9
        0xc3, // ret
    ];
    let (p3, img3) = temp_image("escaped_slot_refused", &minimal_elf64(62, escaped_code));
    let body3 = analyze_preserved_body(&img3, 0x1000, abi, &|addr| {
        img3.is_executable_code_address(addr).then_some(addr)
    })
    .unwrap();
    assert_eq!(
        body3.saved_across_calls & bit(abi, "r9"),
        0,
        "escaped stack pointer passed to call must refuse save/restore proof"
    );
    drop(img3);
    let _ = std::fs::remove_dir_all(p3.parent().unwrap());
}

#[test]
fn verified_jump_table_succeeds_while_unexplained_partial_and_unresolved_jump_fail() {
    let abi = PreservedAbi::SysvAmd64;
    let insn = |address: u64,
                bytes: &str,
                flow: &str,
                successors: Vec<u64>,
                jt: Option<JumpTableEvidence>| {
        InstructionRecord {
            address,
            size: (bytes.len() / 2) as u32,
            bytes: crate::analysis::RecordBytes::from_hex(bytes).unwrap(),
            text: String::new(),
            flow: flow.to_owned().into(),
            successors: successors.into(),
            jump_table: jt.map(Box::new),
            go_call: None,
            thumb_it: None,
            pe_import: None,
            xbe_kernel_import: None,
        }
    };
    let jt = JumpTableEvidence {
        encoding: "rel32".to_owned(),
        selector: "eax".to_owned(),
        guard_address: 0x0ff0,
        alternate_guard_address: None,
        extra_guard_addresses: vec![],
        reentry_guards: vec![],
        default_address: None,
        table_address: 0x2000,
        table_file_offset: 0x2000,
        target_base: Some(0x2000),
        index_remap: None,
        selector_proof: None,
        entries: vec![],
        assumptions: vec![],
    };
    // Complete switch: jmp rax (jump_table: Some) reaches blocks 0x1010 (mov r10d, 1; ret) and 0x1020 (ret)
    let switch_graph = FunctionGraph {
        schema_version: 2,
        stage: "reachable_disassembly".to_owned(),
        entry: 0x1000,
        format: "elf".to_owned(),
        architecture: "x86_64".to_owned(),
        arm_mode: None,
        limits: Limits {
            max_instructions: 64,
            max_blocks: 16,
        },
        status: AnalysisStatus::Complete,
        boundary_confidence: BoundaryConfidence::Verified,
        instruction_count: 4,
        blocks: vec![
            Block {
                start: 0x1000,
                instructions: vec![insn(
                    0x1000,
                    "ffe0",
                    "indirect_branch",
                    vec![0x1010, 0x1020],
                    Some(jt),
                )],
                successors: smallvec::smallvec![0x1010, 0x1020],
            },
            Block {
                start: 0x1010,
                instructions: vec![
                    insn(0x1010, "41ba01000000", "next", vec![0x1016], None), // mov r10d, 1
                    insn(0x1016, "c3", "return", vec![], None),
                ],
                successors: smallvec::smallvec![],
            },
            Block {
                start: 0x1020,
                instructions: vec![insn(0x1020, "c3", "return", vec![], None)],
                successors: smallvec::smallvec![],
            },
        ],
        exception_cleanup: None,
        call_targets: vec![],
        warnings: vec![],
    };
    let body = analyze_preserved_graph(&switch_graph, abi, InstructionSet::X86, &Some)
        .expect("complete verified switch must be summarized");
    assert_ne!(
        body.unwritten_kept & bit(abi, "r9"),
        0,
        "r9 untouched on all switch arms"
    );
    assert_eq!(
        body.unwritten_kept & bit(abi, "r10"),
        0,
        "r10 written on one switch arm"
    );

    // Negative: indirect jump WITHOUT verified jump_table must be refused.
    let mut bad_switch = switch_graph.clone();
    bad_switch.blocks[0].instructions[0].jump_table = None;
    assert!(
        analyze_preserved_graph(&bad_switch, abi, InstructionSet::X86, &Some).is_none(),
        "indirect branch without verified jump table must be refused"
    );

    // Negative: unexplained partial graph (limit / decode error / truncated) must be refused.
    let mut partial_bad = switch_graph.clone();
    partial_bad.status = AnalysisStatus::Partial;
    partial_bad.warnings = vec!["block limit reached".to_owned()];
    assert!(
        analyze_preserved_graph(&partial_bad, abi, InstructionSet::X86, &Some).is_none(),
        "partial graph with limit warning must be refused"
    );

    // Negative: truncated block ending in `next` with no successors must be refused.
    let truncated = FunctionGraph {
        schema_version: 2,
        stage: "reachable_disassembly".to_owned(),
        entry: 0x1000,
        format: "elf".to_owned(),
        architecture: "x86_64".to_owned(),
        arm_mode: None,
        limits: Limits {
            max_instructions: 64,
            max_blocks: 16,
        },
        status: AnalysisStatus::Complete,
        boundary_confidence: BoundaryConfidence::Verified,
        instruction_count: 1,
        blocks: vec![Block {
            start: 0x1000,
            instructions: vec![insn(0x1000, "90", "next", vec![], None)],
            successors: smallvec::smallvec![],
        }],
        exception_cleanup: None,
        call_targets: vec![],
        warnings: vec![],
    };
    assert!(
        analyze_preserved_graph(&truncated, abi, InstructionSet::X86, &Some).is_none(),
        "truncated block without return must be refused"
    );

    // Negative: x86 `int 0x80` trap warning may resume, must be refused; `ud2` is strictly noreturn.
    let mut trap_int80 = switch_graph.clone();
    trap_int80.status = AnalysisStatus::Partial;
    trap_int80.blocks[2].instructions[0] = insn(0x1020, "cd80", "trap", vec![], None);
    trap_int80.warnings = vec!["interrupt or exception at 0x1020".to_owned()];
    assert!(
        analyze_preserved_graph(&trap_int80, abi, InstructionSet::X86, &Some).is_none(),
        "int 0x80 can return and must be refused"
    );

    let mut trap_ud2 = trap_int80;
    trap_ud2.blocks[2].instructions[0] = insn(0x1020, "0f0b", "trap", vec![], None);
    let ud2_body = analyze_preserved_graph(&trap_ud2, abi, InstructionSet::X86, &Some)
        .expect("off-path ud2 trap is strictly explained");
    assert_ne!(ud2_body.unwritten_kept & bit(abi, "r9"), 0);
}

#[test]
fn aarch64_preserves_v29_and_elf_x18_while_refusing_w_write_and_scalar_fp_write() {
    // AArch64 instructions (little-endian 32-bit words):
    //   mov w4, #1          : 52800024
    //   fmov s28, w0        : 1e27001c
    //   ret                 : d65f03c0
    let mut code = Vec::new();
    for word in [0x5280_0024u32, 0x1e27_001cu32, 0xd65f_03c0u32] {
        code.extend_from_slice(&word.to_le_bytes());
    }
    let (path, image) = temp_image("a64_preserved", &minimal_elf64(183, &code)); // EM_AARCH64 = 183
    let elf_abi = PreservedAbi::ElfAapcs64;
    let body = analyze_preserved_body(&image, 0x1000, elf_abi, &|addr| {
        image.is_executable_code_address(addr).then_some(addr)
    })
    .expect("AArch64 leaf callee must be proved");
    // w4 writes x4 (zero-extending upper 32 bits), so x4 is NOT preserved.
    assert_eq!(
        body.unwritten_kept & bit(elf_abi, "x4"),
        0,
        "w4 write must clobber x4"
    );
    // fmov s28, w0 writes v28, so v28 is NOT preserved.
    assert_eq!(
        body.unwritten_kept & bit(elf_abi, "v28"),
        0,
        "s28 write must clobber v28"
    );
    // Untouched x5, x18 (ELF), v29, v31 ARE preserved.
    assert_ne!(body.unwritten_kept & bit(elf_abi, "x5"), 0, "x5 untouched");
    assert_ne!(
        body.unwritten_kept & bit(elf_abi, "x18"),
        0,
        "x18 untouched on ELF"
    );
    assert_ne!(
        body.unwritten_kept & bit(elf_abi, "v29"),
        0,
        "v29 untouched"
    );
    assert_ne!(
        body.unwritten_kept & bit(elf_abi, "v31"),
        0,
        "v31 untouched"
    );

    // PlatformAapcs64 (Mach-O / PE) never includes x18 in its candidate set.
    assert!(PreservedAbi::PlatformAapcs64.bit_of_root("x18").is_none());

    drop(image);
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn aarch64_partial_64bit_save_restore_does_not_prove_128bit_v_register_preserved() {
    // AArch64 callee saves only the low 64 bits (d29) of v29, overwrites v29, then reloads d29:
    //   str d29, [sp, #-16]!   : fc1f0ffd  (64-bit FP store pre-index -16)
    //   fmov d29, x0           : 9e67001d  (clobbers all 128 bits of v29)
    //   ldr d29, [sp], #16     : fc4107fd  (reloads only low 64 bits, zeroing upper 64 bits!)
    //   ret                    : d65f03c0
    let mut code = Vec::new();
    for word in [
        0xfc1f_0ffdu32,
        0x9e67_001du32,
        0xfc41_07fdu32,
        0xd65f_03c0u32,
    ] {
        code.extend_from_slice(&word.to_le_bytes());
    }
    let (path, image) = temp_image("a64_partial_save", &minimal_elf64(183, &code));
    let abi = PreservedAbi::ElfAapcs64;
    let body = analyze_preserved_body(&image, 0x1000, abi, &|addr| {
        image.is_executable_code_address(addr).then_some(addr)
    })
    .expect("AArch64 callee with partial d29 save must analyze");
    assert_eq!(
        (body.unwritten_kept | body.saved_across_calls) & bit(abi, "v29"),
        0,
        "saving and restoring only 64-bit d29 must NOT prove 128-bit v29 preserved"
    );
    drop(image);
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn unmentioned_entry_register_is_not_forwarded_across_preserved_callee() {
    // Caller at 0x1000 only takes `rdi` (1 parameter), calls local leaf 0x1020
    // (which preserves every register), then calls an opaque external/open target
    // at 0x1030 with `rdi` = 1. Unmentioned entry registers (`rsi`..`r9`) must NOT
    // be kept across 0x1020 and leaked into 0x1030 as phantom parameters.
    //   0x1000: call 0x1020       ; e8 1b 00 00 00
    //   0x1005: mov edi, 1        ; bf 01 00 00 00
    //   0x100a: call 0x1030       ; e8 21 00 00 00
    //   0x100f: ret               ; c3
    //   0x1020: xor eax, eax; ret ; 31 c0 c3
    //   0x1030: ret               ; c3
    let mut code = vec![0x90u8; 0x40];
    let caller: &[u8] = &[
        0xe8, 0x1b, 0x00, 0x00, 0x00, // call 0x1020
        0xbf, 0x01, 0x00, 0x00, 0x00, // mov edi, 1
        0xe8, 0x21, 0x00, 0x00, 0x00, // call 0x1030
        0xc3, // ret
    ];
    code[..caller.len()].copy_from_slice(caller);
    code[0x20..0x23].copy_from_slice(&[0x31, 0xc0, 0xc3]);
    code[0x30] = 0xc3;

    let (path, image) = temp_image("no_phantom_param", &minimal_elf64(62, &code));
    let abi = PreservedAbi::SysvAmd64;
    let body = analyze_preserved_body(&image, 0x1020, abi, &|addr| {
        image.is_executable_code_address(addr).then_some(addr)
    })
    .expect("leaf callee must analyze");
    struct Proved(u64);
    impl CalleeSource for Proved {
        fn callee_preserved(&self, address: u64, req_abi: PreservedAbi, wanted: u64) -> u64 {
            if address == 0x1020 && req_abi.strict() == PreservedAbi::SysvAmd64.strict() {
                self.0 & wanted
            } else {
                0
            }
        }
    }
    let graph = crate::analysis::analyze_function(
        &image,
        0x1000,
        Limits {
            max_instructions: 64,
            max_blocks: 16,
        },
    )
    .unwrap();
    let after = pipeline::run_with(
        &graph,
        &pipeline::Context::current(),
        &Proved(body.unwritten_kept),
    );
    let text: String = after
        .decompilation
        .lines
        .iter()
        .map(|l| l.text.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        !text.contains("uint64_t r9") && !text.contains("uint64_t rsi"),
        "unmentioned entry registers must not leak as phantom parameters:\n{text}"
    );
    drop(image);
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn callee_saved_layout_proves_saved_r12_and_frame_pointer_while_an_unsaved_write_is_refused() {
    let abi = PreservedAbi::SysvAmd64CalleeSaved;
    let kept = |code: &[u8], name: &str| {
        let (path, image) = temp_image(name, &minimal_elf64(62, code));
        let body = analyze_preserved_body(&image, 0x1000, abi, &|addr| {
            image.is_executable_code_address(addr).then_some(addr)
        })
        .expect(name);
        drop(image);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
        body.upper_bound()
    };
    // push r12; mov r12, rdi; call rax (unproven); pop r12; ret: r12 is
    // saved and restored around a call that may clobber it; rbx, never
    // written but not saved, is not proved across that call.
    let saved = kept(
        &[
            0x41, 0x54, // push r12
            0x49, 0x89, 0xfc, // mov r12, rdi
            0xff, 0xd0, // call rax
            0x41, 0x5c, // pop r12
            0xc3, // ret
        ],
        "callee_saved_r12",
    );
    assert_ne!(saved & bit(abi, "r12"), 0, "push r12 / pop r12 keeps r12");
    assert_eq!(
        saved & bit(abi, "rbx"),
        0,
        "an unsaved rbx crosses an unproven call"
    );
    // push rbp; mov rbp, rsp; call rax; leave; ret: the frame pointer is
    // saved, written, and restored from its slot by `leave`.
    let frame = kept(
        &[
            0x55, // push rbp
            0x48, 0x89, 0xe5, // mov rbp, rsp
            0xff, 0xd0, // call rax
            0xc9, // leave
            0xc3, // ret
        ],
        "callee_saved_rbp",
    );
    assert_ne!(frame & bit(abi, "rbp"), 0, "push rbp / leave keeps rbp");
    // mov r12, rdi; ret: r12 is written and not restored; rbx is kept.
    let clobbered = kept(
        &[
            0x49, 0x89, 0xfc, // mov r12, rdi
            0xc3, // ret
        ],
        "callee_saved_clobbered",
    );
    assert_eq!(
        clobbered & bit(abi, "r12"),
        0,
        "an unsaved write of r12 is refused"
    );
    assert_ne!(clobbered & bit(abi, "rbx"), 0, "rbx is never written");
    // The caller-saved layout of the same convention holds none of them.
    assert_eq!(PreservedAbi::SysvAmd64.bit_of_root("r12"), None);
    assert_eq!(PreservedAbi::from_wire_tag(abi.wire_tag()), Some(abi));
}

/// A caller keeps a jump table's base in r12 and its selector in ebx across
/// a call to `callee` (at 0x1100), then dispatches on them.
fn table_base_kept_across_call(callee: &[u8]) -> Vec<u8> {
    let mut code = vec![0xccu8; 0x120];
    let caller: &[u8] = &[
        0x41, 0x54, // 0x1000 push r12
        0x53, // 0x1002 push rbx
        0x89, 0xfb, // 0x1003 mov ebx, edi
        0x4c, 0x8d, 0x25, 0x74, 0x00, 0x00, 0x00, // 0x1005 lea r12, [rip + 0x74] (0x1080)
        0xe8, 0xef, 0x00, 0x00, 0x00, // 0x100c call 0x1100
        0x83, 0xfb, 0x03, // 0x1011 cmp ebx, 3
        0x77, 0x4a, // 0x1014 ja 0x1060
        0x49, 0x63, 0x04, 0x9c, // 0x1016 movsxd rax, dword ptr [r12 + rbx*4]
        0x4c, 0x01, 0xe0, // 0x101a add rax, r12
        0xff, 0xe0, // 0x101d jmp rax
    ];
    code[..caller.len()].copy_from_slice(caller);
    for (case, value) in [(0x20usize, 11u8), (0x30, 22), (0x40, 33), (0x50, 44)] {
        // mov eax, value; pop rbx; pop r12; ret
        code[case..case + 9].copy_from_slice(&[0xb8, value, 0, 0, 0, 0x5b, 0x41, 0x5c, 0xc3]);
    }
    // 0x1060 default: xor eax, eax; pop rbx; pop r12; ret
    code[0x60..0x66].copy_from_slice(&[0x31, 0xc0, 0x5b, 0x41, 0x5c, 0xc3]);
    // 0x1080 table: rows relative to the table.
    for (row, case) in [0x1020i64, 0x1030, 0x1040, 0x1050].into_iter().enumerate() {
        let entry = ((case - 0x1080) as i32).to_le_bytes();
        code[0x80 + row * 4..0x84 + row * 4].copy_from_slice(&entry);
    }
    code[0x100..0x100 + callee.len()].copy_from_slice(callee);
    minimal_elf64(62, &code)
}

struct TableImport;
impl CalleeSource for TableImport {
    fn is_import_stub(&self, address: u64) -> bool {
        address == 0x1100
    }
}

#[test]
fn import_table_base_requires_the_base_to_cross_the_import() {
    for mixed in [true, false] {
        let mut bytes = table_base_kept_across_call(&[0xc3]);
        if mixed {
            // Insert a call to the import before a second, unproved local
            // call. Keep the table aligned and its relative entries intact.
            bytes.copy_within(0x10c..0x190, 0x114);
            bytes[0x208] = 0xc3; // return from the second call at 0x1108
            bytes[0x10c..0x114].copy_from_slice(&[0xe8, 0xef, 0, 0, 0, 0x90, 0x90, 0x90]);
            bytes[0x108] += 8;
        } else {
            // Move the lea after the call. Only the selector now crosses it.
            bytes[0x105..0x111]
                .copy_from_slice(&[0xe8, 0xf6, 0, 0, 0, 0x4c, 0x8d, 0x25, 0x6f, 0, 0, 0]);
        }
        let (path, image) = temp_image("table_import_order", &bytes);
        let graph = crate::analysis::analyze_function(
            &image,
            0x1000,
            Limits {
                max_instructions: 64,
                max_blocks: 16,
            },
        )
        .unwrap();
        drop(image);
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
        let doc =
            pipeline::run_with(&graph, &pipeline::Context::current(), &TableImport).decompilation;
        assert_eq!(doc.status, crate::decompile::DecompilationStatus::Partial);
        assert_eq!(
            doc.confidence.unwrap().import_abi_table_bases,
            u32::from(mixed),
            "mixed={mixed}, {graph:#?}"
        );
    }
}

#[test]
fn import_table_base_is_visible_and_remains_partial() {
    let (path, image) = temp_image("table_import", &table_base_kept_across_call(&[0xc3]));
    let graph = crate::analysis::analyze_function(
        &image,
        0x1000,
        Limits {
            max_instructions: 64,
            max_blocks: 16,
        },
    )
    .unwrap();
    drop(image);
    std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    let recording = crate::decomp_store::Recording::new(&TableImport);
    let output = pipeline::run_with(&graph, &pipeline::Context::current(), &recording);
    let log = recording.into_log();
    let bytes = log.encode_v2(graph.entry).unwrap();
    let decoded = crate::decomp_store::CalleeLog::decode(&bytes, graph.entry).unwrap();
    assert!(decoded.imports_match(true) && !decoded.imports_match(false));
    let replay = pipeline::run_with(&graph, &pipeline::Context::current(), &decoded);
    assert_eq!(output.decompilation.text(), replay.decompilation.text());
    assert_eq!(
        output.decompilation.confidence,
        replay.decompilation.confidence
    );
    assert_eq!(output.decompilation.status, replay.decompilation.status);
    let doc = output.decompilation;
    assert_eq!(doc.status, crate::decompile::DecompilationStatus::Partial);
    assert!(doc.text().contains("import ABI"), "{}", doc.text());
    assert_eq!(doc.confidence.unwrap().import_abi_table_bases, 1);
    assert!(
        doc.unknowns
            .iter()
            .any(|issue| issue.address == Some(0x101d) && issue.reason.contains("import ABI"))
    );
}

#[test]
fn table_base_kept_in_r12_across_a_proved_callee_is_a_complete_switch_under_bit_51() {
    const UNPROVED_TABLE: &str = "indirect jump may continue outside its inferred destinations";
    struct Proved(u64);
    impl CalleeSource for Proved {
        fn callee_preserved(&self, address: u64, abi: PreservedAbi, wanted: u64) -> u64 {
            if address == 0x1100 && abi.strict() == PreservedAbi::SysvAmd64CalleeSavedStrict {
                self.0 & wanted
            } else {
                0
            }
        }
    }
    let run = |callee: &[u8], name: &str| {
        let (path, image) = temp_image(name, &table_base_kept_across_call(callee));
        let abi = PreservedAbi::SysvAmd64CalleeSaved;
        let mask = analyze_preserved_body(&image, 0x1100, abi, &|addr| {
            image.is_executable_code_address(addr).then_some(addr)
        })
        .expect("callee body")
        .upper_bound();
        let graph = crate::analysis::analyze_function(
            &image,
            0x1000,
            Limits {
                max_instructions: 64,
                max_blocks: 16,
            },
        )
        .unwrap();
        let table = graph
            .blocks
            .iter()
            .filter_map(|block| block.instructions.last()?.jump_table.as_ref())
            .next()
            .expect("the dispatch is a recovered table")
            .clone();
        let source = Proved(mask);
        let before = pipeline::run_with(
            &graph,
            &pipeline::Context::for_profile(profile::before_callee_saved_table_bases()),
            &source,
        );
        let after = pipeline::run_with(&graph, &pipeline::Context::current(), &source);
        drop(image);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
        (table, before.decompilation, after.decompilation)
    };
    let unproved = |decompilation: &crate::decompile::Decompilation| {
        decompilation
            .unknowns
            .iter()
            .any(|unknown| unknown.reason == UNPROVED_TABLE)
    };

    // push r12; mov r12, rdi; mov rax, r12; pop r12; ret: r12 is restored
    // and rbx never written.
    let (table, before, after) = run(
        &[
            0x41, 0x54, 0x49, 0x89, 0xfc, 0x4c, 0x89, 0xe0, 0x41, 0x5c, 0xc3,
        ],
        "table_base_saved",
    );
    assert_eq!(
        table.assumptions,
        [
            "rbx keeps its value across a call, as the System V AMD64 calling convention requires",
            "r12 keeps its value across a call, as the System V AMD64 calling convention requires",
        ]
    );
    assert_eq!(
        before.status,
        crate::decompile::DecompilationStatus::Partial
    );
    assert!(unproved(&before), "{:?}", before.unknowns);
    assert_eq!(after.confidence.as_ref().unwrap().import_abi_table_bases, 0);
    assert_eq!(
        after.status,
        crate::decompile::DecompilationStatus::Complete,
        "{:?}\n{}",
        after.unknowns,
        after.text()
    );
    assert!(after.text().contains("switch"), "{}", after.text());

    // mov r12, rdi; mov rax, r12; ret: the callee clobbers the base.
    let (_, _, clobbered) = run(
        &[0x49, 0x89, 0xfc, 0x4c, 0x89, 0xe0, 0xc3],
        "table_base_clobbered",
    );
    assert_eq!(
        clobbered.status,
        crate::decompile::DecompilationStatus::Partial
    );
    assert!(unproved(&clobbered), "{:?}", clobbered.unknowns);
}

#[test]
fn a_cold_part_below_the_entry_misleads_the_lowest_block_proof_but_not_the_entry_proof() {
    // 0x1000, a part split below the function: xor eax, eax; ret.
    // 0x1010, the entry: mov rsi, [rdi]; mov [rdx], rsi; test edi, edi;
    // je 0x1000; mov eax, 1; ret. rsi is written and never restored.
    let mut code = vec![0xccu8; 0x20];
    code[..3].copy_from_slice(&[0x31, 0xc0, 0xc3]);
    code[0x10..0x20].copy_from_slice(&[
        0x48, 0x8b, 0x37, // mov rsi, [rdi]
        0x48, 0x89, 0x32, // mov [rdx], rsi
        0x85, 0xff, // test edi, edi
        0x74, 0xe6, // je 0x1000
        0xb8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1
        0xc3, // ret
    ]);
    let (path, image) = temp_image("cold_below_entry", &minimal_elf64(62, &code));
    let lowest = PreservedAbi::SysvAmd64;
    let entry = lowest.entry_proved();
    assert!(!lowest.starts_at_entry() && entry.starts_at_entry());
    assert_eq!(PreservedAbi::from_wire_tag(entry.wire_tag()), Some(entry));
    let resolve = |addr: u64| image.is_executable_code_address(addr).then_some(addr);
    let from_lowest = analyze_preserved_body(&image, 0x1010, lowest, &resolve).unwrap();
    let from_entry = analyze_preserved_body(&image, 0x1010, entry, &resolve).unwrap();
    // Bit 57 keeps what it answered: started in the split part, which
    // returns at once, its save proof wrongly keeps rsi.
    assert_ne!(from_lowest.upper_bound() & bit(lowest, "rsi"), 0);
    assert_eq!(
        from_entry.upper_bound() & bit(entry, "rsi"),
        0,
        "rsi is clobbered"
    );
    assert_ne!(
        from_entry.upper_bound() & bit(entry, "rcx"),
        0,
        "rcx is never written"
    );

    // push r9; mov r9d, 7; call rax; test eax, eax; je 0x1000 (the split
    // part: xor eax, eax; jmp back); back: pop r9; ret. From the entry the
    // save of r9 is proved; from the split part it is not.
    let mut code = vec![0xccu8; 0x30];
    code[..4].copy_from_slice(&[0x31, 0xc0, 0xeb, 0x1a]); // xor eax, eax; jmp 0x101e
    code[0x10..0x21].copy_from_slice(&[
        0x41, 0x51, // 0x1010 push r9
        0x41, 0xb9, 0x07, 0x00, 0x00, 0x00, // 0x1012 mov r9d, 7
        0xff, 0xd0, // 0x1018 call rax
        0x85, 0xc0, // 0x101a test eax, eax
        0x74, 0xe2, // 0x101c je 0x1000
        0x41, 0x59, // 0x101e pop r9
        0xc3, // 0x1020 ret
    ]);
    drop(image);
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
    let (path, image) = temp_image("cold_below_entry_save", &minimal_elf64(62, &code));
    let resolve = |addr: u64| image.is_executable_code_address(addr).then_some(addr);
    let from_lowest = analyze_preserved_body(&image, 0x1010, lowest, &resolve).unwrap();
    let from_entry = analyze_preserved_body(&image, 0x1010, entry, &resolve).unwrap();
    assert_eq!(from_lowest.saved_across_calls & bit(lowest, "r9"), 0);
    assert_ne!(
        from_entry.saved_across_calls & bit(entry, "r9"),
        0,
        "push r9 / pop r9"
    );
    drop(image);
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn cpuid_writes_rbx_under_the_strict_rules_and_a_saved_rbx_survives_it() {
    let kept = |code: &[u8], abi: PreservedAbi, name: &str| {
        let (path, image) = temp_image(name, &minimal_elf64(62, code));
        let body = analyze_preserved_body(&image, 0x1000, abi, &|addr| {
            image.is_executable_code_address(addr).then_some(addr)
        })
        .expect(name);
        drop(image);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
        body.upper_bound()
    };
    // mov eax, 7; xor ecx, ecx; cpuid; mov eax, ebx; ret
    let reads_cpu: &[u8] = &[0xb8, 7, 0, 0, 0, 0x31, 0xc9, 0x0f, 0xa2, 0x89, 0xd8, 0xc3];
    let lenient = PreservedAbi::SysvAmd64CalleeSaved;
    let strict = lenient.strict();
    assert_eq!(strict, PreservedAbi::SysvAmd64CalleeSavedStrict);
    // Tag 5 keeps the answer it recorded, without `rbx` among the writes.
    assert_ne!(
        kept(reads_cpu, lenient, "cpuid_lenient") & bit(lenient, "rbx"),
        0
    );
    assert_eq!(
        kept(reads_cpu, strict, "cpuid_strict") & bit(strict, "rbx"),
        0,
        "cpuid writes rbx"
    );
    // push rbx; cpuid; pop rbx; ret
    let saved: &[u8] = &[0x53, 0x0f, 0xa2, 0x5b, 0xc3];
    assert_ne!(
        kept(saved, strict, "cpuid_saved") & bit(strict, "rbx"),
        0,
        "rbx saved around cpuid"
    );
}

#[test]
fn a_callee_table_taking_its_rows_for_granted_proves_nothing_under_the_strict_rules() {
    let insn = |address: u64, bytes: &str, flow: &str, successors: Vec<u64>| InstructionRecord {
        address,
        size: (bytes.len() / 2) as u32,
        bytes: crate::analysis::RecordBytes::from_hex(bytes).unwrap(),
        text: String::new(),
        flow: flow.to_owned().into(),
        successors: successors.into(),
        jump_table: None,
        go_call: None,
        thumb_it: None,
        pe_import: None,
        xbe_kernel_import: None,
    };
    let mut dispatch = insn(0x1000, "ffe0", "indirect_branch", vec![0x1010, 0x1020]);
    dispatch.jump_table = Some(Box::new(JumpTableEvidence {
        encoding: "x86_64_rip_relative_i32".to_owned(),
        selector: "rax".to_owned(),
        guard_address: 0x0ff0,
        alternate_guard_address: None,
        extra_guard_addresses: vec![],
        reentry_guards: vec![],
        default_address: None,
        table_address: 0x2000,
        table_file_offset: 0x2000,
        target_base: None,
        index_remap: None,
        selector_proof: None,
        entries: vec![],
        assumptions: vec![
            "no guard bounds the selector: rows are read while their \
            destinations stay inside the function extent the ELF function table declares, \
            up to another table the function addresses"
                .to_owned(),
        ],
    }));
    // Two cases, neither writing r9: a third, cut off with the rows the
    // table took for granted, may.
    let graph = FunctionGraph {
        schema_version: 2,
        stage: "reachable_disassembly".to_owned(),
        entry: 0x1000,
        format: "elf".to_owned(),
        architecture: "x86_64".to_owned(),
        arm_mode: None,
        limits: Limits {
            max_instructions: 64,
            max_blocks: 16,
        },
        status: AnalysisStatus::Complete,
        boundary_confidence: BoundaryConfidence::Verified,
        instruction_count: 3,
        blocks: vec![
            Block {
                start: 0x1000,
                instructions: vec![dispatch],
                successors: smallvec::smallvec![0x1010, 0x1020],
            },
            Block {
                start: 0x1010,
                instructions: vec![insn(0x1010, "c3", "return", vec![])],
                successors: smallvec::smallvec![],
            },
            Block {
                start: 0x1020,
                instructions: vec![insn(0x1020, "c3", "return", vec![])],
                successors: smallvec::smallvec![],
            },
        ],
        exception_cleanup: None,
        call_targets: vec![],
        warnings: vec![],
    };
    let lenient = PreservedAbi::SysvAmd64;
    assert!(
        analyze_preserved_graph(&graph, lenient, InstructionSet::X86, &Some)
            .is_some_and(|body| body.unwritten_kept & bit(lenient, "r9") != 0)
    );
    assert!(
        analyze_preserved_graph(&graph, lenient.strict(), InstructionSet::X86, &Some).is_none(),
        "a table with an assumption may miss cases"
    );
}

/// [`elf64_dso_with_exports`] with a `PT_INTERP`, as `libc.so.6` has.
fn with_interpreter(mut bytes: Vec<u8>) -> Vec<u8> {
    let interp = b"/lib64/ld-linux-x86-64.so.2\0";
    bytes[0x2600..0x2600 + interp.len()].copy_from_slice(interp);
    bytes[56..58].copy_from_slice(&4u16.to_le_bytes()); // e_phnum
    let ph = 64 + 3 * 56;
    bytes[ph..ph + 4].copy_from_slice(&3u32.to_le_bytes()); // PT_INTERP
    bytes[ph + 4..ph + 8].copy_from_slice(&4u32.to_le_bytes());
    for (offset, value) in [
        (8, 0x2600u64),
        (16, 0x2600),
        (24, 0x2600),
        (32, interp.len() as u64),
        (40, interp.len() as u64),
        (48, 1),
    ] {
        bytes[ph + offset..ph + offset + 8].copy_from_slice(&value.to_le_bytes());
    }
    bytes
}

#[test]
fn an_executable_shared_object_interposes_its_exports_under_the_strict_rules() {
    // `free` at 0x1000 (global, default visibility, a function), `pick` at
    // 0x1010 the resolver of a `gnu_ifunc`.
    let code = [0xc3u8; 0x20];
    let symbols = [("free", 1u8, 0u8, 0x1000u64), ("pick", 1, 0, 0x1010)];
    let ifunc = |mut bytes: Vec<u8>| {
        let row = 0x2100 + 2 * 24;
        bytes[row + 4] = (1 << 4) | 10; // STB_GLOBAL | STT_GNU_IFUNC
        bytes
    };
    // A shared object that names an interpreter, without DF_1_PIE.
    let (path, image) = temp_image(
        "dso_with_interp",
        &ifunc(with_interpreter(elf64_dso_with_exports(
            false, false, &code, &symbols,
        ))),
    );
    assert!(
        !image.is_interposable_elf_export(0x1000),
        "bit 57 and 58 rules"
    );
    assert!(
        image.is_interposable_elf_export_strict(0x1000),
        "executable or LD_PRELOAD interpose free"
    );
    assert!(
        image.is_interposable_elf_export_strict(0x1010),
        "a gnu_ifunc resolver"
    );
    drop(image);
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
    // A PIE executable (DF_1_PIE) with an interpreter comes first in the
    // lookup scope: its global function is not interposed, its resolver is
    // still no implementation.
    let (path, image) = temp_image(
        "pie_with_interp",
        &ifunc(with_interpreter(elf64_dso_with_exports(
            true, false, &code, &symbols,
        ))),
    );
    assert!(!image.is_interposable_elf_export_strict(0x1000));
    assert!(image.is_interposable_elf_export_strict(0x1010));
    drop(image);
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn a_plt_call_to_an_own_export_of_a_shared_object_proves_nothing_under_the_strict_rules() {
    // `free` at 0x1000: ret. Its PLT stub at 0x1020 binds to it.
    let code = [0xc3u8; 0x30];
    let bytes = with_interpreter(elf64_dso_with_exports(
        false,
        false,
        &code,
        &[("free", 1, 0, 0x1000)],
    ));
    let (path, image) = temp_image("dso_plt_own_export", &bytes);
    let reads = crate::decompile::callee_reads::StoredReads::with_image(image);
    struct Plt;
    impl CalleeSource for Plt {
        fn local_plt_target(&self, address: u64) -> Option<u64> {
            (address == 0x1020).then_some(0x1000)
        }
    }
    let lenient = PreservedAbi::SysvAmd64FromEntry;
    let all = lenient.valid_mask();
    assert_ne!(reads.callee_preserved(0x1020, lenient, all, &Plt), 0);
    assert_eq!(
        reads.callee_preserved(0x1020, lenient.strict(), all, &Plt),
        0
    );
    drop(reads);
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn a_preserved_answer_holds_the_asked_bits_whether_the_cache_is_empty_or_full() {
    // 0x1000: ret, which keeps every register.
    let (path, image) = temp_image("preserved_cache", &minimal_elf64(62, &[0xc3]));
    let reads = crate::decompile::callee_reads::StoredReads::with_image(image);
    let abi = PreservedAbi::SysvAmd64CalleeSavedStrict;
    let r12 = bit(abi, "r12");
    let rbx = bit(abi, "rbx");
    let source = crate::decompile::calls::NoCallees;
    // Cold cache, then warm: the same bits, those asked, as a replay of the
    // recorded answer (`stored & wanted`) gives them.
    assert_eq!(reads.callee_preserved(0x1000, abi, r12, &source), r12);
    assert_eq!(
        reads.callee_preserved(0x1000, abi, r12 | rbx, &source),
        r12 | rbx
    );
    assert_eq!(reads.callee_preserved(0x1000, abi, r12, &source), r12);
    assert_eq!(reads.callee_preserved(0x1000, abi, rbx, &source), rbx);
    drop(reads);
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
}

#[test]
fn every_tag_builds_its_callee_graph_under_the_rules_it_was_made_with() {
    for tag in 1..=16 {
        let abi = PreservedAbi::from_wire_tag(tag).unwrap();
        assert_eq!(abi.wire_tag(), tag);
        let frozen = if tag >= 11 {
            matches!(
                abi.graph_profile(),
                crate::analysis::AnalysisProfile::PreRowBounds
            )
        } else {
            matches!(
                abi.graph_profile(),
                crate::analysis::AnalysisProfile::PreRustTables
            )
        };
        assert!(frozen, "tag {tag}");
        assert_eq!(abi.is_strict(), tag >= 11, "tag {tag}");
    }
    assert_eq!(PreservedAbi::from_wire_tag(17), None);
}

/// The Microsoft x64 callee-saved layout keeps `rsi` and `rdi`, which a
/// string instruction writes: a callee that runs `rep movsb` keeps them only
/// when it saves and restores them.
#[test]
fn a_string_copy_writes_rsi_and_rdi_under_the_microsoft_callee_saved_layout() {
    let kept = |code: &[u8], name: &str| {
        let abi = PreservedAbi::MicrosoftX64CalleeSavedStrict;
        let (path, image) = temp_image(name, &minimal_elf64(62, code));
        let body = analyze_preserved_body(&image, 0x1000, abi, &|addr| {
            image.is_executable_code_address(addr).then_some(addr)
        })
        .expect(name);
        drop(image);
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
        let kept = body.upper_bound();
        (kept & bit(abi, "rsi") != 0, kept & bit(abi, "rdi") != 0)
    };
    // rep movsb; ret
    assert_eq!(kept(&[0xf3, 0xa4, 0xc3], "movsb_bare"), (false, false));
    // push rsi; push rdi; rep movsb; pop rdi; pop rsi; ret
    assert_eq!(
        kept(&[0x56, 0x57, 0xf3, 0xa4, 0x5f, 0x5e, 0xc3], "movsb_saved"),
        (true, true)
    );
}
