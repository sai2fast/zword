//! Discovery of PE32 i386 functions through the closure pass
//! (`DiscoveryPolicy::pe_i386_closure`, sweep v193 and function-index v20).
//!
//! The images are generated here: a small PE32 with `.text` and `.rdata`
//! whose code uses no standard frame prologue, so the old discovery paths
//! (entry traversal, direct calls from decoded code, prologue patterns)
//! leave the functions alone.

use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;

const BASE: u64 = 0x40_0000;
const TEXT_RVA: u32 = 0x1000;
const TEXT_SIZE: u32 = 0x1000;
const RDATA_RVA: u32 = 0x2000;
const RDATA_SIZE: u32 = 0x1000;
const TEXT_RAW: usize = 0x400;
const RDATA_RAW: usize = TEXT_RAW + TEXT_SIZE as usize;

fn put16(bytes: &mut [u8], at: usize, value: u16) {
    bytes[at..at + 2].copy_from_slice(&value.to_le_bytes());
}

fn put32(bytes: &mut [u8], at: usize, value: u32) {
    bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

fn va(rva: u32) -> u64 {
    BASE + u64::from(rva)
}

/// A PE32 i386 image with entry `0x401000`, `.text` at RVA 0x1000 and
/// `.rdata` at RVA 0x2000, both 0x1000 bytes. `code` and `rdata` start at
/// the beginning of their sections.
fn pe32_image(code: &[u8], rdata: &[u8]) -> Vec<u8> {
    assert!(code.len() <= TEXT_SIZE as usize);
    assert!(rdata.len() <= RDATA_SIZE as usize);
    let mut bytes = vec![0_u8; RDATA_RAW + RDATA_SIZE as usize];
    bytes[..2].copy_from_slice(b"MZ");
    put32(&mut bytes, 0x3c, 0x80);
    bytes[0x80..0x84].copy_from_slice(b"PE\0\0");
    put16(&mut bytes, 0x84, 0x14c); // IMAGE_FILE_MACHINE_I386
    put16(&mut bytes, 0x86, 2); // NumberOfSections
    put16(&mut bytes, 0x94, 224); // SizeOfOptionalHeader
    put16(&mut bytes, 0x96, 0x2102); // EXECUTABLE_IMAGE | 32BIT_MACHINE | DLL
    let opt = 0x98;
    put16(&mut bytes, opt, 0x10b); // PE32
    put32(&mut bytes, opt + 16, TEXT_RVA); // AddressOfEntryPoint
    put32(&mut bytes, opt + 20, TEXT_RVA); // BaseOfCode
    put32(&mut bytes, opt + 24, RDATA_RVA); // BaseOfData
    put32(&mut bytes, opt + 28, BASE as u32); // ImageBase
    put32(&mut bytes, opt + 32, 0x1000); // SectionAlignment
    put32(&mut bytes, opt + 36, 0x200); // FileAlignment
    put32(&mut bytes, opt + 56, 0x3000); // SizeOfImage
    put32(&mut bytes, opt + 60, 0x400); // SizeOfHeaders
    put16(&mut bytes, opt + 68, 3); // WINDOWS_CUI
    put32(&mut bytes, opt + 92, 16); // NumberOfRvaAndSizes
    let sections = opt + 224;
    for (index, (name, size, rva, raw, characteristics)) in [
        (
            &b".text\0\0\0"[..],
            TEXT_SIZE,
            TEXT_RVA,
            TEXT_RAW as u32,
            0x6000_0020_u32,
        ),
        (
            &b".rdata\0\0"[..],
            RDATA_SIZE,
            RDATA_RVA,
            RDATA_RAW as u32,
            0x4000_0040_u32,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let at = sections + index * 40;
        bytes[at..at + 8].copy_from_slice(name);
        for (field, value) in [(8, size), (12, rva), (16, size), (20, raw)] {
            put32(&mut bytes, at + field, value);
        }
        put32(&mut bytes, at + 36, characteristics);
    }
    bytes[TEXT_RAW..TEXT_RAW + TEXT_SIZE as usize].fill(0xcc);
    bytes[TEXT_RAW..TEXT_RAW + code.len()].copy_from_slice(code);
    bytes[RDATA_RAW..RDATA_RAW + rdata.len()].copy_from_slice(rdata);
    bytes
}

fn discover_bytes(bytes: &[u8], closure: bool) -> Discovery {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let path = std::env::temp_dir().join(format!(
        "zword-pe-i386-closure-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::File::create(&path)
        .unwrap()
        .write_all(bytes)
        .unwrap();
    let image = Image::open(&path).unwrap();
    let discovered = discover_with_policy(
        &image,
        DiscoveryLimits::default(),
        DiscoveryPolicy {
            pe_i386_closure: closure,
            ..DiscoveryPolicy::CURRENT
        },
    );
    drop(image);
    let _ = std::fs::remove_file(&path);
    discovered
}

fn candidate(discovery: &Discovery, address: u64) -> Option<&FunctionCandidate> {
    discovery
        .candidates
        .iter()
        .find(|candidate| candidate.address == address)
}

/// A 4-byte vtable-style pointer to a jump thunk and a direct code pointer
/// seed the thunk, the thunk's destination and the direct function; values
/// in data that merely fall in the code range and do not decode as a
/// function entry are rejected. Without the closure flag only the entry is
/// a candidate.
#[test]
fn pe32_data_pointers_seed_thunks_targets_and_functions() {
    let mut code = vec![0u8; 0x200];
    // Entry: xor eax, eax; ret.
    code[..3].copy_from_slice(&[0x31, 0xc0, 0xc3]);
    // 0x401040: jmp 0x401060.
    let thunk = 0x40_u32;
    let target = 0x60_u32;
    let displacement = target as i32 - (thunk as i32 + 5);
    code[thunk as usize..thunk as usize + 5]
        .copy_from_slice(&[0xe9, 0, 0, 0, 0]);
    code[thunk as usize + 1..thunk as usize + 5]
        .copy_from_slice(&displacement.to_le_bytes());
    // 0x401060: push 1; push 2; pop eax; ret (no standard prologue).
    code[target as usize..target as usize + 6]
        .copy_from_slice(&[0x6a, 0x01, 0x6a, 0x02, 0x58, 0xc3]);
    // 0x401080: mov eax, 7; ret.
    code[0x80..0x86].copy_from_slice(&[0xb8, 0x07, 0x00, 0x00, 0x00, 0xc3]);
    // 0x401100 stays int3 padding and must not become a candidate.
    let mut rdata = vec![0u8; 16];
    // 0x402004 is 4-byte aligned but not 8-byte aligned.
    put32(&mut rdata, 4, va(TEXT_RVA + thunk) as u32);
    put32(&mut rdata, 8, va(TEXT_RVA + 0x80) as u32);
    put32(&mut rdata, 12, va(TEXT_RVA + 0x100) as u32);

    let bytes = pe32_image(&code, &rdata);
    let closed = discover_bytes(&bytes, true);
    for (address, slot) in [
        (va(TEXT_RVA), None),
        (va(TEXT_RVA + thunk), Some(0x402004_u64)),
        (va(TEXT_RVA + target), Some(0x402004_u64)),
        (va(TEXT_RVA + 0x80), Some(0x402008_u64)),
    ] {
        let found = candidate(&closed, address)
            .unwrap_or_else(|| panic!("candidate {address:#x} missing: {closed:?}"));
        if let Some(slot) = slot {
            assert_eq!(found.confidence, CandidateConfidence::Inferred);
            assert!(
                found
                    .evidence
                    .contains(&CandidateEvidence::DataPointer { slot }),
                "{address:#x}: {found:?}"
            );
        }
    }
    assert!(
        candidate(&closed, va(TEXT_RVA + 0x100)).is_none(),
        "int3 padding seeded: {closed:?}"
    );

    let legacy = discover_bytes(&bytes, false);
    assert_eq!(
        legacy
            .candidates
            .iter()
            .map(|candidate| candidate.address)
            .collect::<Vec<_>>(),
        vec![va(TEXT_RVA)],
        "{legacy:?}"
    );
}

/// A call inside an undecoded gap, in a run that begins after padding and
/// decodes cleanly to a return, seeds its callee even when the caller has
/// no standard prologue and nothing else names the callee.
#[test]
fn pe32_gap_call_targets_seed_functions_after_unresolved_code() {
    let mut code = vec![0u8; 0x400];
    // Entry: xor eax, eax; ret.
    code[..3].copy_from_slice(&[0x31, 0xc0, 0xc3]);
    // Hidden caller at 0x401200 (after 0xCC padding): call 0x401300;
    // xor eax, eax; ret.
    let caller = 0x200_usize;
    let callee = 0x300_usize;
    code[caller] = 0xe8;
    code[caller + 1..caller + 5]
        .copy_from_slice(&((callee as i32 - (caller as i32 + 5)).to_le_bytes()));
    code[caller + 5..caller + 8].copy_from_slice(&[0x31, 0xc0, 0xc3]);
    // 0x401300: push 1; or eax, 1; ret (no standard prologue).
    code[callee..callee + 5].copy_from_slice(&[0x6a, 0x01, 0x83, 0xc8, 0x01]);
    code[callee + 5] = 0xc3;

    let bytes = pe32_image(&code, &[]);
    let closed = discover_bytes(&bytes, true);
    let target = va(TEXT_RVA + callee as u32);
    let found = candidate(&closed, target)
        .unwrap_or_else(|| panic!("gap call target {target:#x} missing: {closed:?}"));
    assert_eq!(found.confidence, CandidateConfidence::Inferred);
    assert!(
        found.evidence.contains(&CandidateEvidence::DirectCall {
            source: va(TEXT_RVA + caller as u32),
        }),
        "{found:?}"
    );

    let legacy = discover_bytes(&bytes, false);
    assert!(
        candidate(&legacy, target).is_none(),
        "legacy discovery seeded gap call target: {legacy:?}"
    );
}
