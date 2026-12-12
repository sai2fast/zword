//! Tests of the return-types layer: the caller index on hand-assembled
//! x86-64 bytes, and the layer's change to synthetic functions.

use std::sync::Arc;

use super::*;
use crate::decompile::calls::{Callee, CalleeSource, Prototype};
use crate::decompile::emit::tests::{check_citations, side};
use crate::decompile::pipeline::{self, Output};
use crate::decompile::profile;
use crate::decompile::ssa_build::tests::{
    absolute, constant, instruction, memory, read, straight_line, write,
};
use crate::ir::{CallConvention, ControlTarget, Effect, LiftStatus};

/// The function the tests ask about, at `base + 0x100`: `ret`.
const CALLEE: u64 = 0x100;

/// Executable bytes from `base`: a `call` of `base + CALLEE` at `base`
/// followed by `after`, the callee's `ret`, and `extra` bytes at offsets
/// from `base`; int3 everywhere else.
fn code(base: u64, after: &[u8], extra: &[(u64, &[u8])]) -> Vec<(u64, Vec<u8>)> {
    let mut bytes = vec![0xcc_u8; 0x200];
    // call rel32: the displacement from the call's end (base + 5).
    let displacement = (CALLEE as i64 - 5) as i32;
    bytes[0] = 0xe8;
    bytes[1..5].copy_from_slice(&displacement.to_le_bytes());
    bytes[5..5 + after.len()].copy_from_slice(after);
    bytes[CALLEE as usize] = 0xc3;
    for (offset, extra) in extra {
        let offset = *offset as usize;
        bytes[offset..offset + extra.len()].copy_from_slice(extra);
    }
    vec![(base, bytes)]
}

/// The unread-result answer for `base + CALLEE` of an ELF image at a
/// position-independent base.
fn answer(after: &[u8], extra: &[(u64, &[u8])]) -> Option<UnreadResult> {
    CallerIndex::scan(code(0x1000, after, extra), &[], None, 0).unread_result(0x1000 + CALLEE)
}

/// A `call` at `from` of `to`, as bytes.
fn call(from: u64, to: u64) -> [u8; 5] {
    let displacement = (to as i64 - (from as i64 + 5)) as i32;
    let mut bytes = [0xe8, 0, 0, 0, 0];
    bytes[1..].copy_from_slice(&displacement.to_le_bytes());
    bytes
}

#[test]
fn a_caller_that_overwrites_the_result_leaves_it_unread() {
    // call f; xor eax, eax; ret
    let unread = answer(&[0x31, 0xc0, 0xc3], &[]).expect("unread");
    assert_eq!(unread.calls, [0x1000]);
    assert!(unread.jumps.is_empty());
    // XMM0 may still hold what the callee left at the caller's return.
    assert!(unread.float_handed_on);
    // call f; mov eax, 1; ret
    assert!(answer(&[0xb8, 1, 0, 0, 0, 0xc3], &[]).is_some());
    // call f; nop dword [rax]; xor eax, eax; ret: a nop reads nothing.
    assert!(answer(&[0x0f, 0x1f, 0x00, 0x31, 0xc0, 0xc3], &[]).is_some());
    // call f; L: jmp L: no path reads.
    let looping = answer(&[0xeb, 0xfe], &[]).expect("unread");
    assert!(!looping.float_handed_on);
}

#[test]
fn any_read_of_a_result_register_is_a_use() {
    // call f; mov rbx, rax
    assert_eq!(answer(&[0x48, 0x89, 0xc3, 0xc3], &[]), None);
    // call f; test al, al: a part of RAX.
    assert_eq!(answer(&[0x84, 0xc0, 0xc3], &[]), None);
    // call f; mov rcx, rdx: the high half of a 128-bit result.
    assert_eq!(answer(&[0x48, 0x89, 0xd1, 0x31, 0xc0, 0xc3], &[]), None);
    // call f; movaps xmm1, xmm0: a floating-point result.
    assert_eq!(answer(&[0x0f, 0x28, 0xc8, 0x31, 0xc0, 0xc3], &[]), None);
    // call f; ret: the caller hands the result on.
    assert_eq!(answer(&[0xc3], &[]), None);
    // call f; syscall: the system call number is in RAX.
    assert_eq!(answer(&[0x0f, 0x05], &[]), None);
    // call f; jmp rcx: where it goes is not known.
    assert_eq!(answer(&[0xff, 0xe1], &[]), None);
    // call f; cmove eax, ecx; ret: a conditional move may keep RAX.
    assert_eq!(answer(&[0x0f, 0x44, 0xc1, 0xc3], &[]), None);
}

#[test]
fn every_path_after_the_call_is_followed() {
    // call f; test ecx, ecx; je +3; mov rbx, rax; xor eax, eax; ret
    assert_eq!(
        answer(
            &[0x85, 0xc9, 0x74, 0x03, 0x48, 0x89, 0xc3, 0x31, 0xc0, 0xc3],
            &[]
        ),
        None
    );
    // The branch skips the read instead: the fallthrough still reads.
    assert_eq!(
        answer(
            &[0x85, 0xc9, 0x75, 0x03, 0x48, 0x89, 0xc3, 0x31, 0xc0, 0xc3],
            &[]
        ),
        None
    );
    // Both arms overwrite RAX first.
    assert!(answer(&[0x85, 0xc9, 0x74, 0x02, 0x31, 0xc0, 0x31, 0xc0, 0xc3], &[]).is_some());
}

#[test]
fn a_callee_that_keeps_rax_hands_the_result_on() {
    // call f; call g; ret, where g overwrites RAX: the caller returns g's.
    let overwrite: &[u8] = &[0xb8, 1, 0, 0, 0, 0xc3];
    let after = call(0x1005, 0x1180);
    let mut caller = after.to_vec();
    caller.push(0xc3);
    assert!(answer(&caller, &[(0x180, overwrite)]).is_some());
    // g = `cmp rcx, 0; ret` keeps RAX (`__security_check_cookie`): the
    // caller returns f's result.
    let keep: &[u8] = &[0x48, 0x83, 0xf9, 0x00, 0xc3];
    assert_eq!(answer(&caller, &[(0x180, keep)]), None);
    // g = `mov [rcx], rax; ...`: g reads it.
    let read_it: &[u8] = &[0x48, 0x89, 0x01, 0x31, 0xc0, 0xc3];
    assert_eq!(answer(&caller, &[(0x180, read_it)]), None);
    // A call through a pointer overwrites it under the convention.
    let mut through = vec![0xff, 0x15, 0, 0, 0, 0];
    through.push(0xc3);
    assert!(answer(&through, &[]).is_some());
}

#[test]
fn data_scanned_in_pieces_takes_what_it_takes_whole() {
    let base = 0x1_4000_0000_u64;
    let code = vec![(base + 0x1000, vec![0xcc_u8; 0x200])];
    let ranges = code_ranges(&code);
    let executable = |address: u64| ranges.iter().any(|range| range.contains(&address));
    // Pointers and relative addresses into the code at shifting offsets,
    // ending with a word of four bytes.
    let mut bytes = Vec::new();
    for step in 0..40_u64 {
        bytes.extend_from_slice(&(base + 0x1000 + step * 8).to_le_bytes());
        bytes.extend_from_slice(&(0x1000 + step as u32 * 4).to_le_bytes());
        bytes.extend(std::iter::repeat_n(0, step as usize % 3));
    }
    bytes.extend_from_slice(&0x1010_u32.to_le_bytes());
    let start = base + 0x3000;
    let layout = PeLayout {
        image_base: base,
        exception_directory: Some(start + 0x10..start + 0x20),
    };
    // Every word of the segment, held whole.
    let mut whole = Vec::new();
    let mut offset = 0;
    while offset + 4 <= bytes.len() {
        let address = start + offset as u64;
        if let Some(value) = bytes.get(offset..offset + 8) {
            let value = u64::from_le_bytes(value.try_into().unwrap());
            if executable(value) {
                whole.push(value);
            }
        }
        if !(start + 0x10..start + 0x20).contains(&address) {
            let rva = u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap());
            if executable(base + u64::from(rva)) {
                whole.push(base + u64::from(rva));
            }
        }
        offset += 4;
    }
    assert!(whole.len() > 10);
    for piece in [1, 3, 4, 5, 7, 8, 13, 64, bytes.len()] {
        let mut taken = Vec::new();
        let mut words = DataWords::new(start, Some(&layout));
        for chunk in bytes.chunks(piece) {
            words.feed(chunk, &executable, &mut taken);
        }
        words.finish(&executable, &mut taken);
        assert_eq!(taken, whole, "pieces of {piece} bytes");
    }
}

#[test]
fn code_more_than_4_gib_apart_keeps_its_rows_whole() {
    let far = 0x2_0000_1000_u64;
    let mut segments = code(far, &[0x31, 0xc0, 0xc3], &[]);
    segments.insert(0, (0x1000, vec![0xcc_u8; 0x100]));
    let index = CallerIndex::scan(segments, &[], None, 0);
    assert!(matches!(index.calls, Sites::Wide(_)));
    let unread = index.unread_result(far + CALLEE).expect("unread");
    assert_eq!(unread.calls, [far]);
    assert!(index.is_direct_target(far + CALLEE) && !index.is_direct_target(far + 1));
    // Within 4 GiB the rows are offsets, with the same answers.
    let near = CallerIndex::scan(code(far, &[0x31, 0xc0, 0xc3], &[]), &[], None, 0);
    assert!(matches!(near.calls, Sites::Narrow { .. }));
    assert_eq!(near.unread_result(far + CALLEE), Some(unread));
}

#[test]
fn a_row_outside_its_code_keeps_every_row_whole() {
    let mut sites = Sites::for_code(0x1000, 0x2000);
    sites.push(0x1800, 0x1010);
    sites.push(0x1100, 0x1020);
    // Below the code's lowest address: no offset holds it.
    sites.push(0x1800, 0x10);
    sites.finish();
    assert!(matches!(sites, Sites::Wide(_)));
    let rows: Vec<(u64, u64)> = sites.all().iter().collect();
    assert_eq!(rows, [(0x1100, 0x1020), (0x1800, 0x10), (0x1800, 0x1010)]);
    let to: Vec<(u64, u64)> = sites.targeting(0x1800).iter().collect();
    assert_eq!(to, [(0x1800, 0x10), (0x1800, 0x1010)]);
}

#[test]
fn a_function_whose_address_may_be_taken_has_no_answer() {
    // lea rcx, [rip + f] at 0x1010.
    let displacement = (CALLEE as i64 - 0x17) as i32;
    let mut lea = vec![0x48, 0x8d, 0x0d];
    lea.extend_from_slice(&displacement.to_le_bytes());
    assert_eq!(answer(&[0x31, 0xc0, 0xc3], &[(0x10, &lea)]), None);
    // movabs rcx, f
    let mut movabs = vec![0x48, 0xb9];
    movabs.extend_from_slice(&(0x1000 + CALLEE).to_le_bytes());
    assert_eq!(answer(&[0x31, 0xc0, 0xc3], &[(0x10, &movabs)]), None);
    // A pointer in the data.
    let data = vec![(0x3000, (0x1000 + CALLEE).to_le_bytes().to_vec())];
    let index = CallerIndex::scan(code(0x1000, &[0x31, 0xc0, 0xc3], &[]), &data, None, 0);
    assert_eq!(index.unread_result(0x1000 + CALLEE), None);
}

#[test]
fn a_32_bit_immediate_takes_an_address_only_at_a_fixed_low_base() {
    // mov edi, f at a fixed base below 4 GiB.
    let base = 0x40_1000;
    let mut mov = vec![0xbf];
    mov.extend_from_slice(&((base + CALLEE) as u32).to_le_bytes());
    let fixed = CallerIndex::scan(
        code(base, &[0x31, 0xc0, 0xc3], &[(0x10, &mov)]),
        &[],
        None,
        0x40_0000,
    );
    assert_eq!(fixed.unread_result(base + CALLEE), None);
    // The same bytes in a position-independent image are a small number.
    let mut small = vec![0xbf];
    small.extend_from_slice(&((0x1000 + CALLEE) as u32).to_le_bytes());
    assert!(answer(&[0x31, 0xc0, 0xc3], &[(0x10, &small)]).is_some());
}

#[test]
fn a_pe_relative_address_takes_it_outside_the_exception_directory() {
    let base = 0x1_4000_0000_u64;
    let rva = (0x1000 + CALLEE) as u32;
    let layout = |directory: Option<std::ops::Range<u64>>| PeLayout {
        image_base: base,
        exception_directory: directory,
    };
    let data = vec![(base + 0x3000, rva.to_le_bytes().to_vec())];
    let code = || code(base + 0x1000, &[0x31, 0xc0, 0xc3], &[]);
    let entry = base + 0x1000 + CALLEE;
    // An export, an unwind handler, an exception table: unknown callers.
    let index = CallerIndex::scan(code(), &data, Some(&layout(None)), base);
    assert_eq!(index.unread_result(entry), None);
    // A row of the exception directory names the function's extent.
    let pdata = Some(base + 0x3000..base + 0x300c);
    let index = CallerIndex::scan(code(), &data, Some(&layout(pdata)), base);
    assert_eq!(
        index.unread_result(entry).map(|unread| unread.calls),
        Some(vec![base + 0x1000])
    );
}

#[test]
fn jumps_to_the_entry_are_listed() {
    // jmp f at 0x1040 (rel32) and jmp short f at 0x10f0.
    let jump = {
        let displacement = (CALLEE as i64 - 0x45) as i32;
        let mut bytes = vec![0xe9];
        bytes.extend_from_slice(&displacement.to_le_bytes());
        bytes
    };
    let short: &[u8] = &[0xeb, (CALLEE as i64 - 0xf2) as u8];
    let unread = answer(&[0x31, 0xc0, 0xc3], &[(0x40, &jump), (0xf0, short)]).expect("unread");
    assert_eq!(unread.jumps, [0x1040, 0x10f0]);
    // A function nothing calls has no answer.
    let index = CallerIndex::scan(code(0x1000, &[0x31, 0xc0, 0xc3], &[]), &[], None, 0);
    assert_eq!(index.unread_result(0x1180), None);
}

#[test]
fn too_many_call_sites_give_no_answer() {
    let mut bytes = vec![0xcc_u8; 0x1000];
    let target = 0xf00_u64;
    bytes[target as usize] = 0xc3;
    for site in 0..=MAX_CALL_SITES as u64 {
        let at = site * 8;
        bytes[at as usize..at as usize + 5].copy_from_slice(&call(at, target));
        bytes[at as usize + 5..at as usize + 8].copy_from_slice(&[0x31, 0xc0, 0xc3]);
    }
    let index = CallerIndex::scan(vec![(0, bytes.clone())], &[], None, 0);
    assert_eq!(index.unread_result(target), None);
    // One site fewer is answered.
    bytes[(MAX_CALL_SITES * 8)..(MAX_CALL_SITES * 8 + 5)].copy_from_slice(&[0xcc; 5]);
    let index = CallerIndex::scan(vec![(0, bytes)], &[], None, 0);
    assert_eq!(
        index.unread_result(target).map(|unread| unread.calls.len()),
        Some(MAX_CALL_SITES)
    );
}

#[test]
fn floating_point_result_registers_are_recognised() {
    let writes = |bytes: &[u8]| bytes_write_float(0x1000, bytes);
    // movaps xmm0, xmm1; cvtsi2sd xmm0, eax; vxorps ymm0, ymm0, ymm0; fldz
    assert!(writes(&[0x0f, 0x28, 0xc1]));
    assert!(writes(&[0xf2, 0x0f, 0x2a, 0xc0]));
    assert!(writes(&[0xc5, 0xfc, 0x57, 0xc0]));
    assert!(writes(&[0xd9, 0xee]));
    // movaps xmm1, xmm0 only reads it; mov eax, 1 is an integer.
    assert!(!writes(&[0x0f, 0x28, 0xc8]));
    assert!(!writes(&[0xb8, 1, 0, 0, 0]));
    // Bytes that do not decode count.
    assert!(writes(&[0x0f, 0xff]));
}

// The layer's change to a function (`forget_unread_result`).

/// A name source that answers the unread-result question, and documents
/// the function's own prototype when asked to.
struct Callers {
    unread: Option<UnreadResult>,
    documented: bool,
}

impl CalleeSource for Callers {
    fn prototype(&self, callee: &Callee<'_>) -> Option<Prototype> {
        if !self.documented || !matches!(callee, Callee::Address(_)) {
            return None;
        }
        let family = crate::decompile::protos::Family::for_format("elf")?;
        let found = crate::decompile::protos::lookup(family, None, "strlen")?;
        crate::decompile::callees::convert(found.prototype, "elf", "x86_64")
    }

    fn unread_result(&self, _address: u64) -> Option<Arc<UnreadResult>> {
        self.unread.clone().map(Arc::new)
    }
}

fn decompile(
    ir: &FunctionIr,
    source: &Callers,
    profile: &'static profile::SemanticProfile,
) -> Output {
    let options = crate::decompile::ssa_build::BuildOptions {
        call_results: true,
        ..Default::default()
    };
    pipeline::native(
        ir.clone(),
        Some(side("elf", "x86_64")),
        profile,
        &options,
        source,
    )
}

/// `rax = 0x4000; [0x6000] = rax; return`: what RAX holds at the return is
/// the last store's value.
fn leftover() -> FunctionIr {
    straight_line(vec![
        instruction(
            0x1000,
            LiftStatus::Exact,
            vec![write("rax", constant(0x4000))],
        ),
        instruction(
            0x1001,
            LiftStatus::Exact,
            vec![Effect::Write {
                destination: memory(absolute(0x6000), 64),
                value: read("rax"),
                zero_extend_upper: false,
            }],
        ),
        instruction(
            0x1002,
            LiftStatus::Exact,
            vec![Effect::Return { stack_pop_bytes: 0 }],
        ),
    ])
}

fn unread(calls: &[u64], jumps: &[u64]) -> Option<UnreadResult> {
    Some(UnreadResult {
        calls: calls.to_vec(),
        jumps: jumps.to_vec(),
        float_handed_on: false,
        vector: None,
        handed_on: Vec::new(),
    })
}

#[test]
fn a_result_no_caller_reads_is_no_result() {
    let ir = leftover();
    let source = Callers {
        unread: unread(&[0x5000, 0x5100], &[]),
        documented: false,
    };
    let before = decompile(&ir, &source, profile::before_return_types());
    let after = decompile(&ir, &source, profile::current());
    assert_eq!(after.decompilation.status, before.decompilation.status);
    check_citations("unread result", &after);
    let old = before.decompilation.text();
    let text = after.decompilation.text();
    assert!(old.contains("return 0x4000;"), "{old}");
    assert!(!old.contains("void sub_"), "{old}");
    assert!(text.contains("void sub_"), "{text}");
    assert!(!text.contains("return 0x4000"), "{text}");
    // The text says the value was dropped, with its evidence, on the
    // `// assumes:` line.
    assert!(
        text.contains(
            "the return value is not shown: every call in the image (2 sites) overwrites the \
             result registers before reading them"
        ),
        "{text}"
    );
    // The store stays.
    assert!(text.contains("0x4000"), "{text}");
    let returns = after
        .decompilation
        .library_types
        .as_ref()
        .and_then(|types| types.returns.as_ref())
        .expect("void reported");
    assert_eq!(returns.ty, "void");
    assert_eq!(returns.source, "callers");
    assert_eq!(returns.via, ["0x5000", "0x5100"]);
    assert_eq!(
        after.decompilation.library_types.as_ref().unwrap().basis,
        "inferred"
    );
}

#[test]
fn without_an_answer_the_result_stays() {
    let ir = leftover();
    let before = decompile(
        &ir,
        &Callers {
            unread: None,
            documented: false,
        },
        profile::before_return_types(),
    );
    for source in [
        // No caller evidence.
        Callers {
            unread: None,
            documented: false,
        },
        // A documented prototype of the function itself.
        Callers {
            unread: unread(&[0x5000], &[]),
            documented: true,
        },
        // A jump to the entry from code that is not the function's own:
        // that code's caller may read the result.
        Callers {
            unread: unread(&[0x5000], &[0x9000]),
            documented: false,
        },
    ] {
        let after = decompile(&ir, &source, profile::current());
        let text = after.decompilation.text();
        let strip_storage = |listing: &str| -> String {
            listing
                .lines()
                .map(|line| line.split(" // ").next().unwrap_or(line).trim_end())
                .collect::<Vec<_>>()
                .join("\n")
        };
        if !source.documented {
            assert_eq!(strip_storage(&text), before.decompilation.text());
        }
        assert!(text.contains("return 0x4000;"), "{text}");
    }
    // A jump from the function's own code (a loop back to its entry) is
    // no other way in.
    let own = decompile(
        &ir,
        &Callers {
            unread: unread(&[0x5000], &[0x1001]),
            documented: false,
        },
        profile::current(),
    );
    assert!(own.decompilation.text().contains("void sub_"));
}

#[test]
fn a_callee_result_no_caller_reads_leaves_the_call_as_a_statement() {
    // `return sub_7000();` under the layers before.
    let ir = straight_line(vec![
        instruction(
            0x1000,
            LiftStatus::Partial,
            vec![Effect::AbiCall {
                target: ControlTarget::Direct { address: 0x7000 },
                convention: CallConvention::SysvAmd64,
                link_address: None,
                go_evidence: None,
            }],
        ),
        instruction(
            0x1001,
            LiftStatus::Exact,
            vec![Effect::Return { stack_pop_bytes: 0 }],
        ),
    ]);
    let source = Callers {
        unread: unread(&[0x5000], &[]),
        documented: false,
    };
    let before = decompile(&ir, &source, profile::before_return_types());
    let after = decompile(&ir, &source, profile::current());
    check_citations("unread callee result", &after);
    let old = before.decompilation.text();
    let text = after.decompilation.text();
    assert!(old.contains("return sub_7000("), "{old}");
    assert!(text.contains("void sub_"), "{text}");
    assert!(text.contains("sub_7000("), "{text}");
    assert!(!text.contains("return sub_7000("), "{text}");
}

#[test]
fn a_float_a_caller_may_hand_on_keeps_the_result() {
    // The synthetic instructions are `nop`s: they write no floating-point
    // register, so a caller's return hands nothing of theirs on.
    let ir = leftover();
    let mut answer = unread(&[0x5000], &[]).unwrap();
    answer.float_handed_on = true;
    let source = Callers {
        unread: Some(answer.clone()),
        documented: false,
    };
    let after = decompile(&ir, &source, profile::current());
    assert!(after.decompilation.text().contains("void sub_"));
    // An instruction writing XMM0 could be making a floating-point result
    // such a caller returns: the layer leaves the function alone.
    let mut floating = leftover();
    floating.blocks[0].instructions[0].bytes = "0f28c1".into();
    let after = decompile(&floating, &source, profile::current());
    assert!(after.decompilation.text().contains("return 0x4000;"));
    // Without a caller that could, it does not matter.
    answer.float_handed_on = false;
    let source = Callers {
        unread: Some(answer),
        documented: false,
    };
    let after = decompile(&floating, &source, profile::current());
    assert!(after.decompilation.text().contains("void sub_"));
}

#[test]
fn the_return_types_layer_is_bit_36_over_array_types() {
    let before = profile::before_return_types();
    let now = profile::before_field_types();
    assert_eq!(now, profile::with_return_types(before));
    assert_eq!(
        profile::before_mba_add(),
        profile::with_use_types(profile::before_use_types())
    );
    assert_eq!(
        profile::before_aapcs64_float_results(),
        profile::with_mba_add(profile::before_mba_add())
    );
    assert_eq!(
        profile::before_recorded_answers(),
        profile::with_aapcs64_float_results(profile::before_aapcs64_float_results())
    );
    assert_eq!(
        profile::before_shown_arity(),
        profile::with_recorded_answers(profile::before_recorded_answers())
    );
    assert_eq!(
        profile::before_strict_shown_arity(),
        profile::with_shown_arity(profile::before_shown_arity())
    );
    assert_eq!(
        profile::before_unread_unknown_bits(),
        profile::with_strict_shown_arity(profile::before_strict_shown_arity())
    );
    assert_eq!(
        profile::before_callee_preserved_regs(),
        profile::with_unread_unknown_bits(profile::before_unread_unknown_bits())
    );
    assert_eq!(
        profile::before_callee_saved_table_bases(),
        profile::with_callee_preserved_regs(profile::before_callee_preserved_regs())
    );
    assert_eq!(
        profile::before_strict_callee_proofs(),
        profile::with_callee_saved_table_bases(profile::before_callee_saved_table_bases())
    );
    assert_eq!(
        profile::before_indirect_tail_targets(),
        profile::with_strict_callee_proofs(profile::before_strict_callee_proofs())
    );
    assert_eq!(
        profile::before_static_jump_targets(),
        profile::with_indirect_tail_targets(profile::before_indirect_tail_targets())
    );
    assert_eq!(
        profile::before_pair_results(),
        profile::with_static_jump_targets(profile::before_static_jump_targets())
    );
    assert_eq!(
        profile::before_valid_c(),
        profile::with_pair_results(profile::before_pair_results())
    );
    assert_eq!(
        profile::before_source_structure(),
        profile::with_valid_c(profile::before_valid_c())
    );
    assert_eq!(
        profile::before_source_returns(),
        profile::with_source_structure(profile::before_source_structure())
    );
    assert_eq!(
        profile::before_unoptimized_switches(),
        profile::with_source_returns(profile::before_source_returns())
    );
    assert_eq!(
        profile::before_mba_carry_add(),
        profile::with_unoptimized_switches(profile::before_unoptimized_switches())
    );
    assert_eq!(
        profile::before_loads_read_once(),
        profile::with_mba_carry_add(profile::before_mba_carry_add())
    );
    assert_eq!(
        profile::before_strict_tables(),
        profile::with_loads_read_once(profile::before_loads_read_once())
    );
    assert_eq!(now.id, before.id | (1 << 36));
    assert!(now.has_return_types() && !before.has_return_types());
    assert!(now.has_array_types() && now.has_callee_types());
    assert_eq!(profile::without_return_types(now), before);
    assert_eq!(profile::profile(now.id), Some(now));
    // The callee sources take the layer's own digest.
    assert_ne!(
        crate::decompile::callees::source_digest_for_profile(now.id),
        crate::decompile::callees::source_digest_for_profile(before.id)
    );
}

/// The stripped Cortex-M3 fixture's vector table names `reset_handler`
/// (`0x08000011`) and `spin_handler` twice; nothing in the code calls or
/// jumps to either, so neither result is read: exception return restores
/// R0. `scale`, which the reset handler calls, has no such answer.
#[test]
fn cortex_m_vector_only_handlers_have_unread_results() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/arm32_modes/cortex-m.elf");
    let image = crate::image::Image::open(&path).expect("open the fixture");
    let index = CallerIndex::build(&image).expect("a Cortex-M handler index");
    let reset = index.unread_result(0x0800_0010).expect("reset_handler");
    assert_eq!(reset.vector, Some(0x0800_0004));
    assert!(reset.calls.is_empty() && reset.jumps.is_empty());
    assert_eq!(index.unread_result(0x0800_0038), None);
    assert_eq!(index.unread_result(0x0800_0048), None);
}

/// `f` at the base calls the callee and returns at once, handing on what it
/// left in RAX; `h` at base + 0x20 calls `f` and overwrites RAX. Under the
/// source-structure layer the callee's result is unread through `f`, which
/// the unwind table's ranges name; without the ranges, or with the return
/// outside `f`, it is read.
#[test]
fn a_caller_that_hands_the_result_to_callers_that_ignore_it_does_not_read_it() {
    let extra: &[(u64, &[u8])] = &[(0x20, &call(0x1020, 0x1000)), (0x25, &[0x31, 0xc0, 0xc3])];
    let functions = vec![(0x1000, 0x1006), (0x1020, 0x1028), (0x1100, 0x1101)];
    let mut index = CallerIndex::scan(code(0x1000, &[0xc3], extra), &[], None, 0);
    let callee = 0x1000 + CALLEE;
    // The return-types layer's own answer: `f` hands the result on.
    assert_eq!(index.unread_result(callee), None);
    // Without the unwind table the caller is not known.
    assert_eq!(index.unread_result_handed_on(callee), None);
    index.set_functions(functions.clone());
    let unread = index.unread_result_handed_on(callee).expect("unread");
    assert_eq!(unread.calls, [0x1000]);
    assert_eq!(unread.handed_on, [0x1000]);
    assert!(unread.handed_on_clause().contains("0x1000"));
    // `f`'s own result is unread as before, and the plain answer about
    // the callee is unchanged.
    assert!(index.unread_result(0x1000).is_some());
    assert_eq!(index.unread_result(callee), None);
    // A return outside the function the call lies in is no evidence.
    index.set_functions(vec![(0x1000, 0x1005), (0x1020, 0x1028), (0x1100, 0x1101)]);
    assert_eq!(index.unread_result_handed_on(callee), None);
    // Overlapping rows leave no table.
    index.set_functions(vec![(0x1000, 0x1030), (0x1020, 0x1028), (0x1100, 0x1101)]);
    assert_eq!(index.unread_result_handed_on(callee), None);
    // A caller of `f` that hands its result on too, with no caller of its
    // own: read.
    let extra: &[(u64, &[u8])] = &[(0x20, &call(0x1020, 0x1000)), (0x25, &[0xc3])];
    let mut index = CallerIndex::scan(code(0x1000, &[0xc3], extra), &[], None, 0);
    index.set_functions(functions);
    assert_eq!(index.unread_result_handed_on(callee), None);
}

#[test]
fn callees_rank_before_their_callers() {
    let entries = [0x1000, 0x2000, 0x3000, 0x4000];
    // 0x1000 calls 0x3000, which jumps to 0x2000; 0x4000 calls itself, and
    // a call reaches 0x5000, which is no candidate.
    let calls = [(0x3000, 0x1015), (0x4000, 0x4015), (0x5000, 0x1025)];
    let jumps = [(0x2000, 0x3010)];
    let order = CallOrder::new(&entries, &calls, &jumps);
    assert!(order.rank(1) < order.rank(2) && order.rank(2) < order.rank(0));
    let mut ranks: Vec<u32> = (0..4).map(|index| order.rank(index)).collect();
    ranks.sort_unstable();
    assert_eq!(ranks, [0, 1, 2, 3]);
    // Each candidate with a caller awaits it until the caller starts.
    assert!(order.awaits_caller(1) && order.awaits_caller(2));
    assert!(!order.awaits_caller(0) && !order.awaits_caller(3));
    order.start(0);
    assert!(order.awaits_caller(1) && !order.awaits_caller(2));
    order.start(2);
    assert!(!order.awaits_caller(1));
}
