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
        if !source.documented {
            assert_eq!(text, before.decompilation.text());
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
    let now = profile::before_mba_add();
    assert_eq!(now, profile::with_return_types(before));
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
