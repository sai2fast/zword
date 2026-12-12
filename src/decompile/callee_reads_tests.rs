//! Tests of the argument registers a callee reads.
//!
//! Bit `i` stands for the `i`th integer argument register of the
//! convention as the conventions list them: Microsoft x64 RCX, RDX, R8,
//! R9; System V AMD64 RDI, RSI, RDX, RCX, R8, R9. The expected masks are
//! written from the instructions of each body by hand.

use super::*;
use crate::decompile::ssa_build::tests::{
    add, based, block, call, compare, constant, function, instruction, load, read, store,
    straight_line, write,
};
use crate::ir::{Effect, FunctionIr, LiftStatus};

fn ret() -> Effect {
    Effect::Return { stack_pop_bytes: 0 }
}

fn program(effects: Vec<Effect>) -> FunctionIr {
    straight_line(
        effects
            .into_iter()
            .enumerate()
            .map(|(index, effect)| {
                let status = match effect {
                    Effect::AbiCall { .. } => LiftStatus::Partial,
                    _ => LiftStatus::Exact,
                };
                instruction(0x1000 + index as u64, status, vec![effect])
            })
            .collect(),
    )
}

fn reads(ir: &FunctionIr, convention: CallConvention) -> BodyReads {
    jump_reads(ir, convention, &[])
}

fn jump_reads(ir: &FunctionIr, convention: CallConvention, tail_jumps: &[u64]) -> BodyReads {
    let options = BuildOptions {
        call_results: true,
        ..BuildOptions::default()
    };
    let build = ssa_build::build(ir, &options).expect("builds");
    body_reads(&build.function, convention, tail_jumps)
}

#[test]
fn registers_read_before_written_are_read() {
    // rax = rcx + r8: the first and third Microsoft x64 argument registers.
    let ir = program(vec![write("rax", add(read("rcx"), read("r8"))), ret()]);
    let found = reads(&ir, CallConvention::MicrosoftX64);
    assert_eq!(found.direct, 0b0101);
    assert!(found.forwarded.is_empty());
    // The same body under System V: RCX is the fourth register, R8 the
    // fifth.
    let found = reads(&ir, CallConvention::SysvAmd64);
    assert_eq!(found.direct, 0b1_1000);
}

#[test]
fn a_register_written_first_or_only_observed_is_not_read() {
    // RDX is set before it is read; RCX and R9 reach the return untouched.
    let ir = program(vec![
        write("rdx", constant(7)),
        write("rax", add(read("rdx"), constant(1))),
        ret(),
    ]);
    assert_eq!(
        reads(&ir, CallConvention::MicrosoftX64),
        BodyReads::default()
    );
    // A body that only returns reads nothing.
    let ir = program(vec![ret()]);
    assert_eq!(
        reads(&ir, CallConvention::MicrosoftX64),
        BodyReads::default()
    );
}

#[test]
fn zeroing_a_register_with_itself_is_not_a_read() {
    // xor r9, r9; sub r8, r8: both registers become zero whatever they
    // held. rax = r9 + r8 then reads only the zeros.
    let xor = |root: &str| crate::ir::Value::Binary {
        op: crate::ir::BinaryOp::Xor,
        left: Box::new(read(root)),
        right: Box::new(read(root)),
        bits: 64,
    };
    let sub = |root: &str| crate::ir::Value::Binary {
        op: crate::ir::BinaryOp::Subtract,
        left: Box::new(read(root)),
        right: Box::new(read(root)),
        bits: 64,
    };
    let ir = program(vec![
        write("r9", xor("r9")),
        write("r8", sub("r8")),
        write("rax", add(read("r9"), read("r8"))),
        ret(),
    ]);
    assert_eq!(reads(&ir, CallConvention::MicrosoftX64).direct, 0);
    // xor r9, rdx reads both.
    let ir = program(vec![
        write(
            "r9",
            crate::ir::Value::Binary {
                op: crate::ir::BinaryOp::Xor,
                left: Box::new(read("r9")),
                right: Box::new(read("rdx")),
                bits: 64,
            },
        ),
        write("rax", read("r9")),
        ret(),
    ]);
    assert_eq!(reads(&ir, CallConvention::MicrosoftX64).direct, 0b1010);
}

#[test]
fn a_variadic_prologue_saving_every_register_is_not_a_read_of_each() {
    // The System V variadic prologue: the register save area receives
    // RSI, RDX, RCX, R8 and R9, and AL (the vector register count) is
    // tested. The fixed parameter RDI is used as a pointer.
    let mut effects = vec![compare(read("rax"), constant(0))];
    for (slot, root) in ["rsi", "rdx", "rcx", "r8", "r9"].iter().enumerate() {
        effects.push(store(based("rsp", -0xa8 + 8 * slot as i64), read(root)));
    }
    effects.push(write("rax", load(based("rdi", 0))));
    effects.push(ret());
    let ir = program(effects.clone());
    assert_eq!(reads(&ir, CallConvention::SysvAmd64).direct, 0b1);
    // Without the AL test the stores are reads like any other.
    effects.remove(0);
    let ir = program(effects);
    assert_eq!(reads(&ir, CallConvention::SysvAmd64).direct, 0b11_1111);
}

#[test]
fn a_spill_of_an_argument_register_is_a_read() {
    // mov [rsp+8], rcx: the home-space spill MSVC writes for a parameter.
    let ir = program(vec![store(based("rsp", 8), read("rcx")), ret()]);
    assert_eq!(reads(&ir, CallConvention::MicrosoftX64).direct, 0b0001);
}

#[test]
fn registers_handed_unchanged_to_a_call_are_forwarded_not_read() {
    // RDX is set for the call; RCX, R8 and R9 still hold their entry
    // values when the call to 0x9000 reads its arguments.
    let ir = program(vec![
        write("rdx", constant(2)),
        call(CallConvention::MicrosoftX64, None),
        ret(),
    ]);
    let found = reads(&ir, CallConvention::MicrosoftX64);
    assert_eq!(found.direct, 0);
    assert_eq!(found.forwarded, vec![(0x9000, 0b1101)]);
    // Only what the destination reads of them counts: R8 and R9 here.
    assert_eq!(found.resolve(|_| Some(0b1110)), 0b1100);
    // A destination without an answer contributes nothing.
    assert_eq!(found.resolve(|_| None), 0);
    // A call under another convention hands nothing on.
    let found = reads(&ir, CallConvention::SysvAmd64);
    assert!(found.forwarded.is_empty());
}

#[test]
fn registers_in_place_at_a_jump_out_are_forwarded() {
    // rcx += 8, then a jump to 0x5000, which is not part of the body: RDX,
    // R8 and R9 reach it as they came, RCX does not (and was read).
    let ir = function(vec![block(
        0,
        &[],
        vec![
            write("rcx", add(read("rcx"), constant(8))),
            Effect::Branch {
                target: crate::ir::ControlTarget::Direct { address: 0x5000 },
                condition: None,
            },
        ],
    )]);
    // The jump (instruction 1) is one the graph names as a jump to a
    // function start.
    let found = jump_reads(&ir, CallConvention::MicrosoftX64, &[1]);
    assert_eq!(found.direct, 0b0001);
    assert_eq!(found.forwarded, vec![(0x5000, 0b1110)]);
    // An exit the graph does not name (a traversal cut short) continues
    // in the same function: nothing is handed on there.
    let found = reads(&ir, CallConvention::MicrosoftX64);
    assert_eq!(found.direct, 0b0001);
    assert!(found.forwarded.is_empty());
}

#[test]
fn forwarding_is_followed_through_chains_without_looping() {
    let body = |direct: u32, forwarded: Vec<(u64, u32)>| BodyReads {
        direct,
        forwarded,
        exact: false,
    };
    // A hands RCX and RDX to B; B reads RDX and hands RCX back to A. Only
    // RDX is read anywhere on the chain.
    let table = |address: u64| match address {
        0xa => Some(body(0, vec![(0xb, 0b11)])),
        0xb => Some(body(0b10, vec![(0xa, 0b01)])),
        _ => None,
    };
    assert_eq!(resolve_reads(0xa, table), Some(0b10));
    assert_eq!(resolve_reads(0xb, table), Some(0b10));
    assert_eq!(resolve_reads(0xc, table), None);
    // F0 -> F1 -> F2 -> F3 -> F4 forward RCX, and only F4 reads it: four
    // steps are past the depth, three are not.
    let chain = |reader: u64| {
        move |address: u64| {
            (address <= 4).then(|| {
                if address == reader {
                    body(1, Vec::new())
                } else {
                    body(0, vec![(address + 1, 1)])
                }
            })
        }
    };
    assert_eq!(MAX_DEPTH, 3);
    assert_eq!(resolve_reads(0, chain(4)), Some(0));
    assert_eq!(resolve_reads(0, chain(3)), Some(1));
}

#[test]
fn a_register_never_named_is_not_handed_on_after_an_unmodeled_instruction() {
    // An unmodeled instruction, then a jump to the function at 0x5000.
    // The body names no argument register; without the instruction all
    // four Microsoft x64 registers reach the jump as they came, after it
    // none is known to.
    let jump = |first: Vec<Effect>| {
        let mut effects = first;
        effects.push(Effect::Branch {
            target: crate::ir::ControlTarget::Direct { address: 0x5000 },
            condition: None,
        });
        let jump = effects.len() as u64 - 1;
        jump_reads(
            &function(vec![block(0, &[], effects)]),
            CallConvention::MicrosoftX64,
            &[jump],
        )
    };
    assert_eq!(jump(Vec::new()).forwarded, vec![(0x5000, 0b1111)]);
    let found = jump(vec![Effect::Opaque {
        reason: "not modeled".to_owned(),
    }]);
    assert_eq!(found, BodyReads::default());
}

#[test]
fn one_answer_looks_at_a_bounded_number_of_bodies() {
    // Function 0 hands RCX to the functions 1 to 200, and only `reader`
    // reads it. One answer looks at no more than MAX_BODIES bodies (64:
    // function 0 and the destinations 1 to 63, in order).
    fn body(
        reader: u64,
        asked: &std::cell::Cell<usize>,
    ) -> impl FnMut(u64) -> Option<BodyReads> + '_ {
        move |address: u64| {
            asked.set(asked.get() + 1);
            Some(if address == 0 {
                BodyReads {
                    direct: 0,
                    forwarded: (1..=200).map(|destination| (destination, 1)).collect(),
                    exact: false,
                }
            } else {
                BodyReads {
                    direct: u32::from(address == reader),
                    forwarded: Vec::new(),
                    exact: false,
                }
            })
        }
    }
    assert_eq!(MAX_BODIES, 64);
    let asked = std::cell::Cell::new(0);
    assert_eq!(resolve_reads(0, body(63, &asked)), Some(1));
    assert_eq!(asked.get(), 64);
    let asked = std::cell::Cell::new(0);
    assert_eq!(resolve_reads(0, body(64, &asked)), Some(0));
    assert_eq!(asked.get(), 64);
    let asked = std::cell::Cell::new(0);
    assert_eq!(resolve_reads(0, body(200, &asked)), Some(0));
    assert_eq!(asked.get(), 64);
}

fn single_segment_elf(code: &[u8]) -> Vec<u8> {
    // The snapshot owns both headers and code in one contiguous buffer.
    let mut bytes = vec![0_u8; 0x100 + code.len()];
    bytes[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
    bytes[16..18].copy_from_slice(&2_u16.to_le_bytes());
    bytes[18..20].copy_from_slice(&62_u16.to_le_bytes());
    bytes[24..32].copy_from_slice(&0x1000_u64.to_le_bytes());
    bytes[32..40].copy_from_slice(&64_u64.to_le_bytes());
    bytes[54..56].copy_from_slice(&56_u16.to_le_bytes());
    bytes[56..58].copy_from_slice(&1_u16.to_le_bytes());
    bytes[64..68].copy_from_slice(&1_u32.to_le_bytes());
    bytes[68..72].copy_from_slice(&5_u32.to_le_bytes());
    bytes[72..80].copy_from_slice(&0x100_u64.to_le_bytes());
    bytes[80..88].copy_from_slice(&0x1000_u64.to_le_bytes());
    bytes[96..104].copy_from_slice(&(code.len() as u64).to_le_bytes());
    bytes[104..112].copy_from_slice(&(code.len() as u64).to_le_bytes());
    bytes[0x100..].copy_from_slice(code);
    bytes
}

#[test]
fn an_independent_read_survives_an_arity_budget_miss() {
    let abi = CallConvention::SysvAmd64;
    for arity_first in [true, false] {
        let bytes = single_segment_elf(&[0x48, 0x8b, 0x07, 0xc3]);
        let image =
            Image::open_snapshot_bytes(std::path::Path::new("order.elf"), bytes.into()).unwrap();
        let reader = StoredReads::with_image(image);
        // Model a failed build of the SIMD profile without changing
        // either production budget or relying on a particular work cost.
        let miss = || {
            reader.arities.insert(
                0x1000,
                (0x1000, convention_key(abi), TailInputs::BranchWrites),
                None,
            )
        };
        if arity_first {
            miss();
        }
        assert_eq!(reader.argument_reads(0x1000, abi), Some(1));
        if !arity_first {
            miss();
        }
        assert_eq!(
            reader.callee_arity(0x1000, abi, &super::super::calls::NoCallees),
            None
        );
        assert_eq!(reader.argument_reads(0x1000, abi), Some(1));
    }
}

#[test]
fn a_body_read_while_the_capture_failed_is_not_remembered() {
    use sha2::{Digest, Sha256};
    use std::sync::atomic::{AtomicU64, Ordering};
    let bytes = single_segment_elf(&[0x48, 0x89, 0xf8, 0xc3]);
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let path = std::env::temp_dir().join(format!(
        "zword-callee-reads-{}-{}.elf",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::write(&path, &bytes).unwrap();
    let pages = crate::image::input::PagedSnapshot::capture(
        std::fs::File::open(&path).unwrap(),
        bytes.len() as u64,
        &format!("{:x}", Sha256::digest(&bytes)),
        16,
    )
    .unwrap();
    let handle = Image::open_paged_snapshot(&path, std::sync::Arc::clone(&pages)).unwrap();
    let _ = std::fs::remove_file(&path);

    let mut reads = StoredReads::new(PathBuf::from("unused"), "unused".to_owned());
    reads.use_owned_snapshot(handle.owned_snapshot().expect("a verified capture"));
    let convention = CallConvention::SysvAmd64;
    let key = (0x1000_u64, convention_key(convention));
    let remembered = |reads: &StoredReads| reads.bodies.contains_key(key.0, &key);
    // The reader's own handle opens while the capture reads well.
    assert!(reads.image().is_some());
    assert_eq!(handle.capture_failure(), None);

    // The function's bytes cannot be read: there is no answer, the capture
    // is marked, and "no answer" is not what later callers are told.
    pages.forget_resident_pages();
    pages.inject_read_failures(usize::MAX);
    assert!(reads.body(0x1000, convention).is_none());
    assert_eq!(reads.argument_reads(0x1000, convention), None);
    let cause = handle.capture_failure().expect("the capture is marked");
    assert!(cause.contains("injected page read failure"), "{cause}");
    assert!(!remembered(&reads));

    // Reads work again: the body is analyzed and answered, and still not
    // remembered for a capture that failed once.
    pages.inject_read_failures(0);
    assert!(reads.body(0x1000, convention).is_some());
    assert!(reads.argument_reads(0x1000, convention).is_some());
    assert!(!remembered(&reads));
}

#[test]
fn cross_register_call_forwarding_marks_source_register_read() {
    // find_item(name): moves rdi into rsi and passes a constant in rdi to
    // strcmp(stock, name). Even without analyzing strcmp, moving rdi into
    // another argument register proves rdi is read.
    let ir = program(vec![
        write("rsi", read("rdi")),
        write("rdi", constant(0x4080)),
        call(CallConvention::SysvAmd64, None),
        ret(),
    ]);
    let options = BuildOptions {
        call_results: true,
        ..BuildOptions::default()
    };
    let build = ssa_build::build(&ir, &options).expect("builds");
    let arity = body_arity(&build.function, CallConvention::SysvAmd64, &[], true);
    assert_eq!(arity.reads.direct, 0b1);
    assert!(arity.exact);
}

#[test]
fn zero_argument_closed_body_is_exact_and_stack_or_float_reads_are_not() {
    let options = BuildOptions {
        call_results: true,
        ..BuildOptions::default()
    };
    // Pure zero-argument function with sub-register self-xor (`xor ecx, ecx`
    // and `xor eax, eax`, which extract 32-bit slices before xoring): must
    // neither mark `rcx` read nor flag System V variadic (`rax` read).
    use crate::decompile::ssa_build::tests::read_bits;
    let xor32 = |root: &str| crate::ir::Value::Binary {
        op: crate::ir::BinaryOp::Xor,
        left: Box::new(read_bits(root, 32)),
        right: Box::new(read_bits(root, 32)),
        bits: 32,
    };
    let zero_xor = program(vec![
        write(
            "rcx",
            crate::ir::Value::Extend {
                value: Box::new(xor32("rcx")),
                bits: 64,
                signed: false,
            },
        ),
        write(
            "rax",
            crate::ir::Value::Extend {
                value: Box::new(xor32("rax")),
                bits: 64,
                signed: false,
            },
        ),
        ret(),
    ]);
    let build = ssa_build::build(&zero_xor, &options).expect("builds");
    let arity = body_arity(&build.function, CallConvention::SysvAmd64, &[], true);
    assert_eq!(arity.reads.direct, 0);
    assert!(arity.exact);

    // Pure zero-argument function: exact with mask 0.
    let zero = program(vec![write("rax", constant(42)), ret()]);
    let build = ssa_build::build(&zero, &options).expect("builds");
    let arity = body_arity(&build.function, CallConvention::SysvAmd64, &[], true);
    assert_eq!(arity.reads.direct, 0);
    assert!(arity.exact);

    // Reading a caller stack argument at [rsp + 8] clears `exact`.
    let stack_arg = program(vec![write("rax", load(based("rsp", 8))), ret()]);
    let build = ssa_build::build(&stack_arg, &options).expect("builds");
    let arity = body_arity(&build.function, CallConvention::SysvAmd64, &[], true);
    assert!(!arity.exact);

    // Reading an entry XMM register clears `exact`.
    let float_arg = program(vec![write("xmm0", add(read("xmm0"), constant(1))), ret()]);
    let build = ssa_build::build(&float_arg, &options).expect("builds");
    let arity = body_arity(&build.function, CallConvention::SysvAmd64, &[], true);
    assert!(!arity.exact);
}

#[test]
fn resolve_arity_tracks_exactness_across_forwarded_calls() {
    let found = resolve_arity(0x1000, |addr| match addr {
        0x1000 => Some(BodyArity {
            reads: BodyReads {
                exact: true,
                direct: 0,
                forwarded: vec![(0x2000, 0b11)],
            },
            exact: true,
            exact_extended: true,
            arg0_killed: false,
            killed_args: 0,
            ..BodyArity::default()
        }),
        0x2000 => Some(BodyArity {
            reads: BodyReads {
                exact: true,
                direct: 0b01,
                forwarded: Vec::new(),
            },
            exact: true,
            exact_extended: true,
            arg0_killed: false,
            killed_args: 0,
            ..BodyArity::default()
        }),
        _ => None,
    });
    assert_eq!(
        found,
        Some(CalleeArity {
            reads: 0b01,
            exact: true,
            exact_extended: true,
        })
    );

    // If the forwarded target is not exact and leaves a forwarded bit unread,
    // exactness drops to false while keeping the proved lower bound.
    let partial = resolve_arity(0x1000, |addr| match addr {
        0x1000 => Some(BodyArity {
            reads: BodyReads {
                exact: true,
                direct: 0,
                forwarded: vec![(0x2000, 0b11)],
            },
            exact: true,
            exact_extended: true,
            arg0_killed: false,
            killed_args: 0,
            ..BodyArity::default()
        }),
        0x2000 => Some(BodyArity {
            reads: BodyReads {
                exact: false,
                direct: 0b01,
                forwarded: Vec::new(),
            },
            exact: false,
            exact_extended: false,
            arg0_killed: false,
            killed_args: 0,
            ..BodyArity::default()
        }),
        _ => None,
    });
    assert_eq!(
        partial,
        Some(CalleeArity {
            reads: 0b01,
            exact: false,
            exact_extended: false,
        })
    );
}

#[test]
fn noreturn_helpers_and_arg0_killed_chains_recover_exact_extended_arity() {
    let options = BuildOptions {
        call_results: true,
        ..BuildOptions::default()
    };
    // A short helper that sets rdi and traps with `int3` (`Terminator::NoReturn`):
    // `exact` stays false for archived profiles, while `exact_extended` is true.
    let trap_helper = function(vec![block(
        0,
        &[],
        vec![
            write("rdi", constant(0x4000)),
            call(CallConvention::SysvAmd64, None),
            Effect::X86System {
                op: crate::ir::X86SystemOp::Breakpoint,
            },
        ],
    )]);
    let build = ssa_build::build(&trap_helper, &options).expect("builds");
    let helper_arity = body_arity(&build.function, CallConvention::SysvAmd64, &[], true);
    assert_eq!(helper_arity.reads.direct, 0);
    assert!(!helper_arity.exact);
    assert!(helper_arity.exact_extended);
    assert!(helper_arity.arg0_killed);

    // When the inner runtime helper is unanalyzed (`None`), overwriting `rdi`
    // (arg 0) does NOT prove `rsi..r9` are unread: `exact_extended` stays false
    // (never drop `arg1..arg5` on an unclosed callee).
    let resolved_unclosed = resolve_arity(0x1000, |addr| match addr {
        0x1000 => Some(helper_arity.clone()),
        _ => None,
    });
    assert_eq!(
        resolved_unclosed,
        Some(CalleeArity {
            reads: 0,
            exact: false,
            exact_extended: false,
        })
    );

    // When the inner runtime helper IS closed (`exact_extended = true`) and
    // reads only `rdi` (which the wrapper overwrote), `exact_extended` resolves
    // to exact 0 arguments.
    let resolved_closed = resolve_arity(0x1000, |addr| match addr {
        0x1000 => Some(helper_arity.clone()),
        0x9000 => Some(BodyArity {
            reads: BodyReads {
                exact: false,
                direct: 0b0001,
                forwarded: Vec::new(),
            },
            exact: false,
            exact_extended: true,
            arg0_killed: false,
            killed_args: 0,
            ..BodyArity::default()
        }),
        _ => None,
    });
    assert_eq!(
        resolved_closed,
        Some(CalleeArity {
            reads: 0,
            exact: false,
            exact_extended: true,
        })
    );

    // By contrast, a wrapper that forwards arg 0 untouched to an unanalyzed
    // callee keeps `exact_extended = false`.
    let forwarding = resolve_arity(0x1000, |addr| match addr {
        0x1000 => Some(BodyArity {
            reads: BodyReads {
                exact: true,
                direct: 0,
                forwarded: vec![(0x9000, 0b1111)],
            },
            exact: true,
            exact_extended: true,
            arg0_killed: false,
            killed_args: 0,
            ..BodyArity::default()
        }),
        _ => None,
    });
    assert_eq!(
        forwarding,
        Some(CalleeArity {
            reads: 0,
            exact: false,
            exact_extended: false,
        })
    );

    // An ordinary returning wrapper `f(unused, msg) { unknown(CONST, msg); }`
    // that overwrites arg 0 but forwards arg 1.. to an unanalyzed callee must
    // NOT be promoted to an exact 0-argument signature.
    let ordinary_arg1_forward = resolve_arity(0x1000, |addr| match addr {
        0x1000 => Some(BodyArity {
            reads: BodyReads {
                exact: true,
                direct: 0,
                forwarded: vec![(0x9000, 0b1110)],
            },
            exact: true,
            exact_extended: true,
            arg0_killed: true,
            killed_args: 1,
            ..BodyArity::default()
        }),
        _ => None,
    });
    assert_eq!(
        ordinary_arg1_forward,
        Some(CalleeArity {
            reads: 0,
            exact: false,
            exact_extended: false,
        })
    );

    // A nested throw wrapper calling a closed inner noreturn helper whose own
    // callee is unanalyzed (`0x9000` -> `None`) must NOT guess `arg1..arg5`
    // are unused: `exact_extended` stays false.
    let nested_noreturn = resolve_arity(0x1000, |addr| match addr {
        0x1000 => Some(BodyArity {
            reads: BodyReads {
                exact: true,
                direct: 0,
                forwarded: vec![(0x2000, 0b1110)],
            },
            exact: true,
            exact_extended: true,
            arg0_killed: true,
            killed_args: 1,
            ..BodyArity::default()
        }),
        0x2000 => Some(BodyArity {
            reads: BodyReads {
                exact: false,
                direct: 0,
                forwarded: vec![(0x9000, 0b1110)],
            },
            exact: false,
            exact_extended: true,
            arg0_killed: true,
            killed_args: 1,
            ..BodyArity::default()
        }),
        _ => None,
    });
    assert_eq!(
        nested_noreturn,
        Some(CalleeArity {
            reads: 0,
            exact: false,
            exact_extended: false,
        })
    );
}

#[test]
fn noreturn_propagation_rejects_truncated_and_mixed_tail_jump_functions() {
    // 1. A budget-truncated function (`exact_extended = false`, `has_return = false`)
    //    that calls a cold panic helper must NOT become `noreturn_or_trap` and must
    //    NOT fan out into its forwarded callees just to check noreturn.
    let mut visited = Vec::new();
    let truncated = resolve_arity(0x1000, |addr| {
        visited.push(addr);
        match addr {
            0x1000 => Some(BodyArity {
                reads: BodyReads {
                    exact: false,
                    direct: 0,
                    forwarded: vec![(0x2000, 0)],
                },
                exact: false,
                exact_extended: false,
                arg0_killed: true,
                killed_args: 1,
                ..BodyArity::default()
            }),
            0x2000 => Some(BodyArity {
                reads: BodyReads::default(),
                exact: false,
                exact_extended: true,
                arg0_killed: true,
                killed_args: 1,
                ..BodyArity::default()
            }),
            _ => None,
        }
    });
    assert_eq!(
        truncated,
        Some(CalleeArity {
            reads: 0,
            exact: false,
            exact_extended: false,
        })
    );
    assert_eq!(
        visited,
        vec![0x1000],
        "truncated function must not fan out to check noreturn"
    );

    // 2. A complete function with a cold panic branch AND a returning tail-jump
    //    must NOT become `noreturn_or_trap` (universal ALL semantics, never ANY).
    let mixed_exits = resolve_arity(0x1000, |addr| match addr {
        0x1000 => Some(BodyArity {
            reads: BodyReads {
                exact: false,
                direct: 0,
                forwarded: vec![(0x2000, 0b1110), (0x3000, 0b1110)],
            },
            exact: false,
            exact_extended: true,
            arg0_killed: true,
            killed_args: 1,
            ..BodyArity::default()
        }),
        0x2000 => Some(BodyArity {
            reads: BodyReads::default(),
            exact: false,
            exact_extended: true,
            arg0_killed: true,
            killed_args: 1,
            ..BodyArity::default()
        }),
        0x3000 => Some(BodyArity {
            reads: BodyReads {
                exact: false,
                direct: 0,
                forwarded: vec![(0x9000, 0b1110)],
            },
            exact: false,
            exact_extended: true,
            arg0_killed: false,
            killed_args: 0,
            ..BodyArity::default()
        }),
        _ => None,
    });
    assert_eq!(
        mixed_exits,
        Some(CalleeArity {
            reads: 0,
            exact: false,
            exact_extended: false,
        })
    );

    // 3. A complete function whose two exits both forward `arg1..` to an
    //    unanalyzed target (`0x9000` -> `None`) must NOT promote `exact_extended`
    //    (`die(unused, msg)` must never silently drop `msg`).
    let all_noreturn = resolve_arity(0x1000, |addr| match addr {
        0x1000 => Some(BodyArity {
            reads: BodyReads {
                exact: false,
                direct: 0,
                forwarded: vec![(0x2000, 0b1110), (0x3000, 0b1110)],
            },
            exact: false,
            exact_extended: true,
            arg0_killed: true,
            killed_args: 1,
            ..BodyArity::default()
        }),
        0x2000 | 0x3000 => Some(BodyArity {
            reads: BodyReads {
                exact: false,
                direct: 0,
                forwarded: vec![(0x9000, 0b1110)],
            },
            exact: false,
            exact_extended: true,
            arg0_killed: true,
            killed_args: 1,
            ..BodyArity::default()
        }),
        _ => None,
    });
    assert_eq!(
        all_noreturn,
        Some(CalleeArity {
            reads: 0,
            exact: false,
            exact_extended: false,
        })
    );
}

#[test]
fn killed_prefix_tail_jump_wrapper_resolves_exact_zero_arity() {
    // 1. Short tail-jump wrapper: kills rdi, rsi, rdx (bits 0..3) before
    //    jumping to a closed helper that reads only rdi, rsi, rdx and calls a
    //    closed callee reading rdi, rsi. No uncertain register is forwarded,
    //    so arity is exact 0.
    let tail_wrapper = resolve_arity(0x1000, |addr| match addr {
        0x1000 => Some(BodyArity {
            reads: BodyReads {
                exact: true,
                direct: 0,
                forwarded: vec![(0x2000, 0b11_1000)],
            },
            exact: true,
            exact_extended: true,
            arg0_killed: true,
            killed_args: 0b00_0111,
            ..BodyArity::default()
        }),
        0x2000 => Some(BodyArity {
            reads: BodyReads {
                exact: true,
                direct: 0b00_0111,
                forwarded: vec![(0x3000, 0b11_1000)],
            },
            exact: true,
            exact_extended: true,
            arg0_killed: false,
            killed_args: 0,
            ..BodyArity::default()
        }),
        0x3000 => Some(BodyArity {
            reads: BodyReads {
                exact: true,
                direct: 0b00_0011,
                forwarded: Vec::new(),
            },
            exact: true,
            exact_extended: true,
            arg0_killed: false,
            killed_args: 0,
            ..BodyArity::default()
        }),
        _ => None,
    });
    assert_eq!(
        tail_wrapper,
        Some(CalleeArity {
            reads: 0,
            exact: true,
            exact_extended: true,
        })
    );

    // 1b. Counterexample: wrapper P kills rdi (0b1) and tail-jumps to
    //     closed child C which reads rdi (0b1) and forwards unkilled rsi (0b10)
    //     to uncertain grandchild G. Because G may read rsi, P MUST NOT be
    //     promoted to exact 0 arguments.
    let unkilled_grandchild = resolve_arity(0x1000, |addr| match addr {
        0x1000 => Some(BodyArity {
            reads: BodyReads {
                exact: true,
                direct: 0,
                forwarded: vec![(0x2000, 0b11_1110)],
            },
            exact: true,
            exact_extended: true,
            arg0_killed: true,
            killed_args: 0b00_0001,
            ..BodyArity::default()
        }),
        0x2000 => Some(BodyArity {
            reads: BodyReads {
                exact: true,
                direct: 0b00_0001,
                forwarded: vec![(0x3000, 0b11_1110)],
            },
            exact: true,
            exact_extended: true,
            arg0_killed: false,
            killed_args: 0,
            ..BodyArity::default()
        }),
        0x3000 => Some(BodyArity {
            reads: BodyReads {
                exact: false,
                direct: 0,
                forwarded: Vec::new(),
            },
            exact: false,
            exact_extended: false,
            arg0_killed: false,
            killed_args: 0,
            ..BodyArity::default()
        }),
        _ => None,
    });
    assert_eq!(
        unkilled_grandchild,
        Some(CalleeArity {
            reads: 0,
            exact: false,
            exact_extended: false,
        })
    );

    // 2. If the immediate tail-jump target itself is NOT closed (e.g. contains
    //    an indirect call directly or was truncated), do NOT promote.
    let unclosed_target = resolve_arity(0x1000, |addr| match addr {
        0x1000 => Some(BodyArity {
            reads: BodyReads {
                exact: true,
                direct: 0,
                forwarded: vec![(0x2000, 0b11_1000)],
            },
            exact: true,
            exact_extended: true,
            arg0_killed: true,
            killed_args: 0b00_0111,
            ..BodyArity::default()
        }),
        0x2000 => Some(BodyArity {
            reads: BodyReads {
                exact: false,
                direct: 0b00_0111,
                forwarded: Vec::new(),
            },
            exact: false,
            exact_extended: false,
            arg0_killed: false,
            killed_args: 0,
            ..BodyArity::default()
        }),
        _ => None,
    });
    assert_eq!(
        unclosed_target,
        Some(CalleeArity {
            reads: 0,
            exact: false,
            exact_extended: false,
        })
    );

    // 3. If the closed target reads an argument register NOT killed by the
    //    wrapper (e.g. rsi), that bit propagates into `reads` and is NOT
    //    collapsed to 0 arguments.
    let reads_unwritten = resolve_arity(0x1000, |addr| match addr {
        0x1000 => Some(BodyArity {
            reads: BodyReads {
                exact: true,
                direct: 0,
                forwarded: vec![(0x2000, 0b11_1110)],
            },
            exact: true,
            exact_extended: true,
            arg0_killed: true,
            killed_args: 0b00_0001,
            ..BodyArity::default()
        }),
        0x2000 => Some(BodyArity {
            reads: BodyReads {
                exact: true,
                direct: 0b00_0011,
                forwarded: vec![(0x3000, 0b11_1100)],
            },
            exact: true,
            exact_extended: true,
            arg0_killed: false,
            killed_args: 0,
            ..BodyArity::default()
        }),
        0x3000 => Some(BodyArity {
            reads: BodyReads::default(),
            exact: false,
            exact_extended: false,
            arg0_killed: false,
            killed_args: 0,
            ..BodyArity::default()
        }),
        _ => None,
    });
    assert_eq!(
        reads_unwritten,
        Some(CalleeArity {
            reads: 0b00_0010,
            exact: false,
            exact_extended: false,
        })
    );
}

#[test]
fn rang4_post_call_indirect_and_zero_arg_c_bodies_prove_exact_extended_arity() {
    let options = BuildOptions {
        call_results: true,
        ..BuildOptions::default()
    };

    let indirect_call = |value: crate::ir::Value| Effect::AbiCall {
        target: crate::ir::ControlTarget::Indirect { value },
        convention: CallConvention::SysvAmd64,
        link_address: None,
        go_evidence: None,
    };
    let fn_ptr = || load(crate::decompile::ssa_build::tests::absolute(0x7000));

    // 1. Post-call indirect call (`zmalloc` pattern): reads rdi, calls a direct
    //    allocator (`0x9000`), then on OOM calls an indirect handler (`*[0x7000]`)
    //    passing a computed value in rdi. Because the prior call clobbered all
    //    caller-saved entry registers on every path from entry, the post-call
    //    indirect call cannot read unread entry arguments: `exact_extended` stays
    //    true with `reads.direct = 0b1`, while archived `exact` stays false.
    let zmalloc_ir = program(vec![
        write("rbx", read("rdi")),
        write("rdi", add(read("rbx"), constant(8))),
        call(CallConvention::SysvAmd64, None),
        write("rdi", read("rbx")),
        indirect_call(fn_ptr()),
        ret(),
    ]);
    let zmalloc_build = ssa_build::build(&zmalloc_ir, &options).expect("builds");
    let zmalloc_arity = body_arity_with(
        &zmalloc_build.function,
        CallConvention::SysvAmd64,
        &[],
        true,
        true,
        false,
        &|_| None,
    );
    assert_eq!(zmalloc_arity.reads.direct, 0b0001);
    assert!(!zmalloc_arity.exact);
    assert!(zmalloc_arity.exact_extended);

    // 1b. Negative counterexample: a first-wave indirect call that DOES read
    //     rdi and leaves rsi..r9 unclobbered MUST NOT keep `exact_extended`.
    let first_wave_ir = program(vec![
        write("rdi", add(read("rdi"), constant(1))),
        indirect_call(fn_ptr()),
        ret(),
    ]);
    let first_wave_build = ssa_build::build(&first_wave_ir, &options).expect("builds");
    let first_wave_arity = body_arity_with(
        &first_wave_build.function,
        CallConvention::SysvAmd64,
        &[],
        true,
        true,
        false,
        &|_| None,
    );
    assert!(!first_wave_arity.exact_extended);

    // 2. Callback wrapper `int wrapper(int unused, void *ctx) { return g_cb(2, ctx); }`:
    //    overwriting `rdi` before an unresolved first-wave indirect call must
    //    NOT set `exact_extended = true` (`ctx` in `rsi` may be read by `g_cb`).
    let init_ir = program(vec![
        write("rdi", constant(2)),
        indirect_call(fn_ptr()),
        ret(),
    ]);
    let init_build = ssa_build::build(&init_ir, &options).expect("builds");
    let init_arity = body_arity_with(
        &init_build.function,
        CallConvention::SysvAmd64,
        &[],
        true,
        true,
        false,
        &|_| None,
    );
    assert_eq!(init_arity.reads.direct, 0);
    assert!(init_arity.arg0_killed);
    assert!(!init_arity.exact);
    assert!(!init_arity.exact_extended);

    // 2b. Direct callee that actually reads rsi still surfaces bit 1 (not
    //     dropped to 0 args!).
    let forwards_real_rsi = resolve_arity(0x1000, |addr| match addr {
        0x1000 => Some(BodyArity {
            reads: BodyReads {
                exact: true,
                direct: 0,
                forwarded: vec![(0x2000, 0b11_1110)],
            },
            exact: true,
            exact_extended: true,
            arg0_killed: true,
            killed_args: 0b00_0001,
            ..BodyArity::default()
        }),
        0x2000 => Some(BodyArity {
            reads: BodyReads {
                exact: false,
                direct: 0b00_0011,
                forwarded: Vec::new(),
            },
            exact: false,
            exact_extended: false,
            arg0_killed: false,
            killed_args: 0,
            ..BodyArity::default()
        }),
        _ => None,
    });
    assert_eq!(
        forwards_real_rsi,
        Some(CalleeArity {
            reads: 0b00_0010,
            exact: false,
            exact_extended: false,
        })
    );

    // 2c. Method/adapter `log(&self, msg) { log_impl(TAG, msg); }` calling an
    //     unclosed callee (`None`) must NOT promote `exact_extended`.
    let zero_arg_with_big_callee = resolve_arity(0x1000, |addr| match addr {
        0x1000 => Some(BodyArity {
            reads: BodyReads {
                exact: true,
                direct: 0,
                forwarded: vec![(0x2000, 0b11_1110)],
            },
            exact: true,
            exact_extended: true,
            arg0_killed: true,
            killed_args: 0b00_0001,
            ..BodyArity::default()
        }),
        _ => None,
    });
    assert_eq!(
        zero_arg_with_big_callee,
        Some(CalleeArity {
            reads: 0,
            exact: false,
            exact_extended: false,
        })
    );
}

#[test]
fn rang4_got_slot_resolution_and_noreturn_panic_helpers_recover_exact_arity() {
    let options = BuildOptions {
        call_results: true,
        ..BuildOptions::default()
    };
    // 1. GOT/RELRO local slot resolution inside `callee_reads` (`panic_bounds_check`
    //    calling `*GOT[0x6000]` -> `0x2000` `panic_fmt` with rdi, rsi stored and
    //    overwritten, rdx forwarded unchanged, ending in NoReturn).
    let panic_bounds_ir = function(vec![block(
        0,
        &[],
        vec![
            store(based("rsp", -8), read("rdi")),
            store(based("rsp", -16), read("rsi")),
            write("rdi", constant(0x8000)),
            write("rsi", add(read("rsp"), constant(0x10))),
            Effect::AbiCall {
                target: crate::ir::ControlTarget::Indirect {
                    value: load(crate::decompile::ssa_build::tests::absolute(0x6000)),
                },
                convention: CallConvention::SysvAmd64,
                link_address: None,
                go_evidence: None,
            },
        ],
    )]);
    let pb_build = ssa_build::build(&panic_bounds_ir, &options).expect("builds");
    let pb_without_slot = body_arity_with(
        &pb_build.function,
        CallConvention::SysvAmd64,
        &[],
        false,
        true,
        true,
        &|_| None,
    );
    assert!(!pb_without_slot.exact_extended);
    assert!(pb_without_slot.reads.forwarded.is_empty());

    let pb_with_slot = body_arity_with(
        &pb_build.function,
        CallConvention::SysvAmd64,
        &[],
        false,
        true,
        true,
        &|slot| (slot == 0x6000).then_some(0x2000),
    );
    assert!(pb_with_slot.exact_extended);
    assert_eq!(pb_with_slot.reads.direct, 0b0011);
    assert!(
        pb_with_slot
            .reads
            .forwarded
            .iter()
            .any(|&(dst, handed)| dst == 0x2000
                && (handed & 0b0100) != 0
                && (handed & 0b0001) == 0),
        "expected GOT slot call to forward rdx while overwriting rdi: {:?}",
        pb_with_slot.reads.forwarded
    );

    // 2. Closed panic chain: `panic_bounds_check` (0x1000) -> `panic_fmt`
    //    (0x2000, reads 0b111) -> `rust_begin_unwind` (0x3000, closed, reads 0b1).
    //    Resolves to exact 3 args (`0b111`). If `0x3000` instead forwards to an
    //    unclosed `0x4000`, `exact_extended` stays false (never drop `arg1..`).
    let panic_chain_closed = resolve_arity(0x1000, |addr| match addr {
        0x1000 => Some(pb_with_slot.clone()),
        0x2000 => Some(BodyArity {
            reads: BodyReads {
                exact: false,
                direct: 0b0111,
                forwarded: vec![(0x3000, 0b11_1110)],
            },
            exact: false,
            exact_extended: true,
            arg0_killed: false,
            killed_args: 0,
            ..BodyArity::default()
        }),
        0x3000 => Some(BodyArity {
            reads: BodyReads {
                exact: false,
                direct: 0b0001,
                forwarded: Vec::new(),
            },
            exact: false,
            exact_extended: true,
            arg0_killed: false,
            killed_args: 0,
            ..BodyArity::default()
        }),
        _ => None,
    });
    assert_eq!(
        panic_chain_closed,
        Some(CalleeArity {
            reads: 0b0111,
            exact: false,
            exact_extended: true,
        })
    );

    let fail_at_unclosed = resolve_arity(0x1000, |addr| match addr {
        0x1000 => Some(BodyArity {
            reads: BodyReads {
                exact: false,
                direct: 0b0001,
                forwarded: vec![(0x4000, 0b11_1110)],
            },
            exact: false,
            exact_extended: true,
            arg0_killed: false,
            killed_args: 0,
            ..BodyArity::default()
        }),
        _ => None,
    });
    assert_eq!(
        fail_at_unclosed,
        Some(CalleeArity {
            reads: 0b0001,
            exact: false,
            exact_extended: false,
        })
    );

    // 3. Negative counterexamples for `noreturn_rebound`:
    // 3a. A noreturn helper that forwards LiveIn(rdi) unchanged (`handed & 1 != 0`)
    //     to an unclosed callee MUST NOT be promoted.
    let forwards_arg0 = resolve_arity(0x1000, |addr| match addr {
        0x1000 => Some(BodyArity {
            reads: BodyReads {
                exact: false,
                direct: 0b0001,
                forwarded: vec![(0x2000, 0b00_0011)],
            },
            exact: false,
            exact_extended: true,
            arg0_killed: false,
            killed_args: 0,
            ..BodyArity::default()
        }),
        _ => None,
    });
    assert_eq!(
        forwards_arg0,
        Some(CalleeArity {
            reads: 0b0001,
            exact: false,
            exact_extended: false,
        })
    );

    // 3b. A gapped read mask (`0b10` without `0b01`) MUST NOT be promoted.
    let gapped_noreturn = resolve_arity(0x1000, |addr| match addr {
        0x1000 => Some(BodyArity {
            reads: BodyReads {
                exact: false,
                direct: 0b0010,
                forwarded: vec![(0x2000, 0b11_1100)],
            },
            exact: false,
            exact_extended: true,
            arg0_killed: true,
            killed_args: 0b0001,
            ..BodyArity::default()
        }),
        _ => None,
    });
    assert_eq!(
        gapped_noreturn,
        Some(CalleeArity {
            reads: 0b0010,
            exact: false,
            exact_extended: false,
        })
    );

    // 3c. A noreturn tail-jump wrapper (`positional_no_tail_jump == false`)
    //     with `reads.direct != 0` MUST NOT be promoted.
    let tail_jump_noreturn = resolve_arity(0x1000, |addr| match addr {
        0x1000 => Some(BodyArity {
            reads: BodyReads {
                exact: false,
                direct: 0b0001,
                forwarded: vec![(0x2000, 0b11_1110)],
            },
            exact: false,
            exact_extended: true,
            arg0_killed: false,
            killed_args: 0,
            ..BodyArity::default()
        }),
        _ => None,
    });
    assert_eq!(
        tail_jump_noreturn,
        Some(CalleeArity {
            reads: 0b0001,
            exact: false,
            exact_extended: false,
        })
    );
}

#[test]
fn body_arity_resolves_import_slot_calls_tail_jumps_zeroing_and_sdsempty() {
    use crate::ir::{BinaryOp, ControlTarget, Effect, Location, RegisterSlice, Value};

    let options = BuildOptions {
        call_results: true,
        ..BuildOptions::default()
    };
    let slot_value = |addr: u64| load(crate::decompile::ssa_build::tests::absolute(addr));

    // 1. `Timespec::now`-shaped body: overwrites `rsi` with a local address,
    //    forwards `rdi` unchanged into `call *0x5000` (2-arg import `clock_gettime`,
    //    mask `0b11`), then returns. Must report `reads = 0b01` (`rdi` NOT dropped!)
    //    and `exact_extended = true`, while archived `exact` stays `false`.
    let timespec_now_ir = function(vec![block(
        0,
        &[],
        vec![
            write("rsi", constant(0x100)),
            Effect::AbiCall {
                target: ControlTarget::Indirect {
                    value: slot_value(0x5000),
                },
                convention: CallConvention::SysvAmd64,
                link_address: None,
                go_evidence: None,
            },
            Effect::Return { stack_pop_bytes: 0 },
        ],
    )]);
    let timespec_now = ssa_build::build(&timespec_now_ir, &options).expect("builds");
    let ts_arity = body_arity_with_slots(
        &timespec_now.function,
        CallConvention::SysvAmd64,
        &[],
        false,
        true,
        false,
        &|_| None,
        &|slot| (slot == 0x5000).then_some(0b11),
    );
    assert_eq!(ts_arity.reads.direct, 0b01);
    assert!(!ts_arity.exact);
    assert!(ts_arity.exact_extended);

    // Negative counterexample: without a known prototype for slot `0x5000`,
    // the indirect call is unresolved and `exact_extended` must be `false`.
    let ts_unknown = body_arity_with_slots(
        &timespec_now.function,
        CallConvention::SysvAmd64,
        &[],
        false,
        true,
        false,
        &|_| None,
        &|_| None,
    );
    assert!(!ts_unknown.exact_extended);

    // 2. Indirect tail jump through an import slot (`yield_now` -> `sched_yield` 0-arg,
    //    `___rdl_dealloc` -> `free` 1-arg, and unresolved slot negative test).
    let import_tail_jmp_ir = function(vec![block(
        0,
        &[],
        vec![Effect::Branch {
            target: ControlTarget::Indirect {
                value: slot_value(0x6000),
            },
            condition: None,
        }],
    )]);
    let import_tail_jmp = ssa_build::build(&import_tail_jmp_ir, &options).expect("builds");
    let yield_arity = body_arity_with_slots(
        &import_tail_jmp.function,
        CallConvention::SysvAmd64,
        &[],
        false,
        true,
        false,
        &|_| None,
        &|slot| (slot == 0x6000).then_some(0),
    );
    assert_eq!(yield_arity.reads.direct, 0);
    assert!(yield_arity.exact_extended);

    let free_arity = body_arity_with_slots(
        &import_tail_jmp.function,
        CallConvention::SysvAmd64,
        &[],
        false,
        true,
        false,
        &|_| None,
        &|slot| (slot == 0x6000).then_some(0b01),
    );
    assert_eq!(free_arity.reads.direct, 0b01);
    assert!(free_arity.exact_extended);

    let unresolved_tail_jmp = body_arity_with_slots(
        &import_tail_jmp.function,
        CallConvention::SysvAmd64,
        &[],
        false,
        true,
        false,
        &|_| None,
        &|_| None,
    );
    assert!(!unresolved_tail_jmp.exact_extended);

    // 3. `xor edi, edi` zeroing idiom kills `arg0` (`sqlite3Initialize` / `invalid_raw_value`),
    //    while reading `rdi` before `xor edi, edi` must NOT mark `arg0_killed` and must keep `rdi`.
    let xor_zero_reg = |root: &str| Effect::Write {
        destination: Location::Register {
            slice: RegisterSlice {
                root: root.into(),
                low_bit: 0,
                bits: 32,
            },
        },
        value: Value::Binary {
            op: BinaryOp::Xor,
            left: Box::new(Value::Read {
                location: Box::new(Location::Register {
                    slice: RegisterSlice {
                        root: root.into(),
                        low_bit: 0,
                        bits: 32,
                    },
                }),
            }),
            right: Box::new(Value::Read {
                location: Box::new(Location::Register {
                    slice: RegisterSlice {
                        root: root.into(),
                        low_bit: 0,
                        bits: 32,
                    },
                }),
            }),
            bits: 32,
        },
        zero_extend_upper: true,
    };
    let init_xor_rdi_ir = function(vec![block(
        0,
        &[],
        vec![
            xor_zero_reg("rdi"),
            Effect::AbiCall {
                target: ControlTarget::Indirect {
                    value: slot_value(0x7000),
                },
                convention: CallConvention::SysvAmd64,
                link_address: None,
                go_evidence: None,
            },
            Effect::Return { stack_pop_bytes: 0 },
        ],
    )]);
    let init_xor_rdi = ssa_build::build(&init_xor_rdi_ir, &options).expect("builds");
    let init_xor_arity = body_arity_with_slots(
        &init_xor_rdi.function,
        CallConvention::SysvAmd64,
        &[],
        false,
        true,
        false,
        &|_| None,
        &|_| None,
    );
    assert_eq!(init_xor_arity.reads.direct, 0);
    assert!(init_xor_arity.arg0_killed);
    // Unresolved first-wave indirect call keeps `exact_extended = false`.
    assert!(!init_xor_arity.exact_extended);
    // When the slot has a known 1-arg prototype (using only the zeroed `rdi`),
    // `exact_extended` IS proved true with 0 args.
    let init_xor_known_slot = body_arity_with_slots(
        &init_xor_rdi.function,
        CallConvention::SysvAmd64,
        &[],
        false,
        true,
        false,
        &|_| None,
        &|slot| (slot == 0x7000).then_some(0b01),
    );
    assert_eq!(init_xor_known_slot.reads.direct, 0);
    assert!(init_xor_known_slot.arg0_killed);
    assert!(init_xor_known_slot.exact_extended);

    let read_then_xor_rdi_ir = function(vec![block(
        0,
        &[],
        vec![
            write("rax", read("rdi")),
            xor_zero_reg("rdi"),
            Effect::AbiCall {
                target: ControlTarget::Indirect {
                    value: slot_value(0x7000),
                },
                convention: CallConvention::SysvAmd64,
                link_address: None,
                go_evidence: None,
            },
            Effect::Return { stack_pop_bytes: 0 },
        ],
    )]);
    let read_then_xor_rdi = ssa_build::build(&read_then_xor_rdi_ir, &options).expect("builds");
    let read_then_xor_arity = body_arity_with_slots(
        &read_then_xor_rdi.function,
        CallConvention::SysvAmd64,
        &[],
        false,
        true,
        false,
        &|_| None,
        &|_| None,
    );
    assert_eq!(read_then_xor_arity.reads.direct, 0b01);
    assert!(!read_then_xor_arity.arg0_killed);
    assert!(!read_then_xor_arity.exact_extended);

    // 4. `sdsempty` (`xor edx, edx; xor esi, esi; lea rdi, ...; jmp _sdsnewlen`):
    //    - Positive: `_sdsnewlen` reads 0b111 and is `exact_extended` -> `sdsempty` is 0-arg exact.
    //    - Negative 4a: `_sdsnewlen` reads `rcx` (0b1111) -> `sdsempty` MUST keep `rcx` (0b1000).
    //    - Negative 4b: `_sdsnewlen` is unclosed (`exact_extended = false`) -> `sdsempty` stays unclosed.
    let sdsempty_ir = function(vec![block(
        0,
        &[],
        vec![
            xor_zero_reg("rdx"),
            xor_zero_reg("rsi"),
            write("rdi", constant(0x9000)),
            Effect::Branch {
                target: ControlTarget::Direct { address: 0x2000 },
                condition: None,
            },
        ],
    )]);
    let sdsempty_built = ssa_build::build(&sdsempty_ir, &options).expect("builds");
    let sdsempty_body = body_arity_with_slots(
        &sdsempty_built.function,
        CallConvention::SysvAmd64,
        &[3],
        true,
        true,
        false,
        &|_| None,
        &|_| None,
    );
    assert_eq!(sdsempty_body.killed_args & 0b111, 0b111);
    assert!(sdsempty_body.arg0_killed);
    assert!(sdsempty_body.exact_extended);

    // Negative: a jump leaving recovered blocks that is NOT in `tail_jumps`
    // (truncated CFG edge) must still keep `exact_extended == false`.
    let truncated_edge = body_arity_with_slots(
        &sdsempty_built.function,
        CallConvention::SysvAmd64,
        &[],
        true,
        true,
        false,
        &|_| None,
        &|_| None,
    );
    assert!(!truncated_edge.exact_extended);

    let sdsnewlen_exact = BodyArity {
        reads: BodyReads {
            exact: false,
            direct: 0b0111,
            forwarded: Vec::new(),
        },
        exact: false,
        exact_extended: true,
        arg0_killed: false,
        killed_args: 0,
        ..BodyArity::default()
    };
    let resolved_empty = resolve_arity(0x1000, |addr| match addr {
        0x1000 => Some(sdsempty_body.clone()),
        0x2000 => Some(sdsnewlen_exact.clone()),
        _ => None,
    });
    assert_eq!(
        resolved_empty,
        Some(CalleeArity {
            reads: 0,
            exact: false,
            exact_extended: true,
        })
    );

    let sdsnewlen_reads_rcx = BodyArity {
        reads: BodyReads {
            exact: false,
            direct: 0b1111,
            forwarded: Vec::new(),
        },
        ..sdsnewlen_exact.clone()
    };
    let resolved_rcx = resolve_arity(0x1000, |addr| match addr {
        0x1000 => Some(sdsempty_body.clone()),
        0x2000 => Some(sdsnewlen_reads_rcx.clone()),
        _ => None,
    });
    assert_eq!(
        resolved_rcx,
        Some(CalleeArity {
            reads: 0b1000,
            exact: false,
            exact_extended: true,
        })
    );

    let sdsnewlen_unclosed = BodyArity {
        exact_extended: false,
        ..sdsnewlen_exact
    };
    let resolved_unclosed = resolve_arity(0x1000, |addr| match addr {
        0x1000 => Some(sdsempty_body.clone()),
        0x2000 => Some(sdsnewlen_unclosed.clone()),
        _ => None,
    });
    assert_eq!(
        resolved_unclosed,
        Some(CalleeArity {
            reads: 0,
            exact: false,
            exact_extended: false,
        })
    );

    // 5. End-to-end `analyze_arity_with` on a real x86-64 ELF machine-code function
    //    (`mov edi, 2; call *[rip+0x100]; ret`): without a known slot prototype
    //    `exact_extended` stays false (cannot assume `rsi..` are unused),
    //    while with a known 1-arg slot prototype it resolves to 0-arg exact.
    let code: [u8; 12] = [
        0xbf, 0x02, 0x00, 0x00, 0x00, // mov edi, 2
        0xff, 0x15, 0x00, 0x01, 0x00, 0x00, // call qword ptr [rip + 0x100]
        0xc3, // ret
    ];
    let mut elf = vec![0_u8; 0x200];
    elf[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
    elf[16..18].copy_from_slice(&2_u16.to_le_bytes());
    elf[18..20].copy_from_slice(&62_u16.to_le_bytes());
    elf[24..32].copy_from_slice(&0x1000_u64.to_le_bytes());
    elf[32..40].copy_from_slice(&64_u64.to_le_bytes());
    elf[54..56].copy_from_slice(&56_u16.to_le_bytes());
    elf[56..58].copy_from_slice(&1_u16.to_le_bytes());
    elf[64..68].copy_from_slice(&1_u32.to_le_bytes());
    elf[68..72].copy_from_slice(&5_u32.to_le_bytes());
    elf[72..80].copy_from_slice(&0x100_u64.to_le_bytes());
    elf[80..88].copy_from_slice(&0x1000_u64.to_le_bytes());
    elf[96..104].copy_from_slice(&(code.len() as u64).to_le_bytes());
    elf[104..112].copy_from_slice(&(code.len() as u64).to_le_bytes());
    elf[112..120].copy_from_slice(&0x1000_u64.to_le_bytes());
    elf[0x100..0x100 + code.len()].copy_from_slice(&code);
    let temp = std::env::temp_dir().join(format!(
        "zword-callee-reads-indirect-{}.elf",
        std::process::id()
    ));
    std::fs::write(&temp, &elf).expect("writes temp elf");
    let image = crate::image::Image::open(&temp).expect("opens temp elf");
    let _ = std::fs::remove_file(&temp);
    let init_elf =
        analyze_arity_with(&image, 0x1000, CallConvention::SysvAmd64, &|_| None).expect("analyzes");
    assert_eq!(init_elf.reads.direct, 0);
    assert!(init_elf.arg0_killed);
    assert!(!init_elf.exact);
    assert!(!init_elf.exact_extended);
    let init_elf_known = analyze_arity_with(&image, 0x1000, CallConvention::SysvAmd64, &|slot| {
        (slot == 0x110b).then_some(0b01)
    })
    .expect("analyzes");
    assert_eq!(init_elf_known.reads.direct, 0);
    assert!(init_elf_known.arg0_killed);
    assert!(init_elf_known.exact_extended);
}

#[test]
fn phi_insert_incomplete_cfg_aarch64_and_tail_jumps() {
    use crate::ir::{BinaryOp, ControlTarget, Effect, Location, RegisterSlice, Value};

    let options = BuildOptions {
        call_results: true,
        ..BuildOptions::default()
    };

    // B5a: `void f(int x) { if (flag) x = 0; bar(x); }` -> `Op::Phi` forwarding
    // `LiveIn(rdi)` into `bar` MUST forward bit 0 and NEVER yield `reads=0, exact=true`.
    let phi_forward_ir = function(vec![
        block(
            0,
            &[2, 0x20],
            vec![
                compare(read("rbx"), constant(0)),
                Effect::Branch {
                    target: ControlTarget::Direct { address: 0x20 },
                    condition: Some("ne".to_string()),
                },
            ],
        ),
        block(
            2,
            &[0x20],
            vec![
                write("rdi", constant(0)),
                Effect::Branch {
                    target: ControlTarget::Direct { address: 0x20 },
                    condition: None,
                },
            ],
        ),
        block(
            0x20,
            &[],
            vec![
                call(CallConvention::SysvAmd64, None),
                Effect::Return { stack_pop_bytes: 0 },
            ],
        ),
    ]);
    let phi_built = ssa_build::build(&phi_forward_ir, &options).expect("builds");
    let phi_arity = body_arity(&phi_built.function, CallConvention::SysvAmd64, &[], true);
    assert!(
        phi_arity
            .reads
            .forwarded
            .iter()
            .any(|&(dst, handed)| dst == 0x9000 && (handed & 0b01) != 0),
        "expected Phi-joined rdi to be forwarded to callee: {:?}",
        phi_arity.reads.forwarded
    );
    let resolved_phi = resolve_arity(0x1000, |addr| match addr {
        0x1000 => Some(phi_arity.clone()),
        0x9000 => Some(BodyArity {
            reads: BodyReads {
                exact: true,
                direct: 0b01,
                forwarded: Vec::new(),
            },
            exact: true,
            exact_extended: true,
            ..BodyArity::default()
        }),
        _ => None,
    });
    assert_eq!(
        resolved_phi,
        Some(CalleeArity {
            reads: 0b01,
            exact: true,
            exact_extended: true,
        })
    );

    // B5b: partial write `mov dil, 1; call bar` keeps upper bits of `LiveIn(rdi)`
    // in `Op::Insert.into`; `rdi` must still be forwarded to `bar`.
    let partial_write_ir = function(vec![block(
        0,
        &[],
        vec![
            Effect::Write {
                destination: Location::Register {
                    slice: RegisterSlice {
                        root: "rdi".into(),
                        low_bit: 0,
                        bits: 8,
                    },
                },
                value: Value::Constant { value: 1, bits: 8 },
                zero_extend_upper: false,
            },
            call(CallConvention::SysvAmd64, None),
            Effect::Return { stack_pop_bytes: 0 },
        ],
    )]);
    let partial_built = ssa_build::build(&partial_write_ir, &options).expect("builds");
    let partial_arity = body_arity(
        &partial_built.function,
        CallConvention::SysvAmd64,
        &[],
        true,
    );
    assert!(
        partial_arity
            .reads
            .forwarded
            .iter()
            .any(|&(dst, handed)| dst == 0x9000 && (handed & 0b01) != 0),
        "expected partial write `mov dil, 1` to preserve LiveIn(rdi) in forwarded: {:?}",
        partial_arity.reads.forwarded
    );

    // B6a: incomplete CFG (`graph_complete_extended = false`) that overwrites
    // `rdi` only in block 1 MUST NOT set `arg0_killed = true` via `no_live_in`.
    let incomplete_cfg_ir = function(vec![
        block(
            0,
            &[0x10],
            vec![Effect::Branch {
                target: ControlTarget::Direct { address: 0x10 },
                condition: Some("e".to_string()),
            }],
        ),
        block(
            0x10,
            &[],
            vec![
                write("rdi", constant(1)),
                Effect::Return { stack_pop_bytes: 0 },
            ],
        ),
    ]);
    let incomplete_built = ssa_build::build(&incomplete_cfg_ir, &options).expect("builds");
    let incomplete_arity = body_arity_with(
        &incomplete_built.function,
        CallConvention::SysvAmd64,
        &[],
        false,
        false,
        false,
        &|_| None,
    );
    assert!(
        !incomplete_arity.arg0_killed,
        "incomplete CFG must not mark arg0_killed via no_live_in"
    );

    // B6b: 3-operand AArch64 `eor x1, x0, x0` does NOT overwrite `x0`;
    // `zeroed_in_entry` must return false and `arg0_killed` must be false.
    let aarch64_3op_ir = function(vec![block(
        0,
        &[],
        vec![
            Effect::Write {
                destination: Location::Register {
                    slice: RegisterSlice {
                        root: "x1".into(),
                        low_bit: 0,
                        bits: 64,
                    },
                },
                value: Value::Binary {
                    op: BinaryOp::Xor,
                    left: Box::new(read("x0")),
                    right: Box::new(read("x0")),
                    bits: 64,
                },
                zero_extend_upper: false,
            },
            Effect::Return { stack_pop_bytes: 0 },
        ],
    )]);
    let aarch64_3op_built = ssa_build::build(&aarch64_3op_ir, &options).expect("builds");
    let aarch64_3op_arity = body_arity(
        &aarch64_3op_built.function,
        CallConvention::Aapcs64,
        &[],
        true,
    );
    assert!(
        !aarch64_3op_arity.arg0_killed,
        "AArch64 `eor x1, x0, x0` must not mark x0 killed"
    );

    // `convention_key` keeps i386 calling convention variants distinct.
    let i386_key = |kind: crate::ir::I386Kind| {
        convention_key(CallConvention::I386(crate::ir::I386Call {
            kind,
            callee_pops: 0,
            stack_words: Some(0),
            basis: crate::ir::I386Basis::CalleeCode,
        }))
    };
    assert_ne!(
        i386_key(crate::ir::I386Kind::Fastcall),
        i386_key(crate::ir::I386Kind::Thiscall)
    );
    assert_ne!(
        i386_key(crate::ir::I386Kind::Cdecl),
        i386_key(crate::ir::I386Kind::Stdcall)
    );

    // I8a: unforwarded tail jump overwriting all 4 Win64 integer regs must NOT
    // mark `exact` or `exact_extended` true (target may read 5th stack arg).
    let win64_tail_ir = function(vec![block(
        0,
        &[],
        vec![
            write("rcx", constant(1)),
            write("rdx", constant(2)),
            write("r8", constant(3)),
            write("r9", constant(4)),
            Effect::Branch {
                target: ControlTarget::Direct { address: 0x2000 },
                condition: None,
            },
        ],
    )]);
    let win64_tail_built = ssa_build::build(&win64_tail_ir, &options).expect("builds");
    let win64_tail_arity = body_arity_with(
        &win64_tail_built.function,
        CallConvention::MicrosoftX64,
        &[4],
        true,
        true,
        false,
        &|_| None,
    );
    assert!(win64_tail_arity.reads.forwarded.is_empty());
    assert!(!win64_tail_arity.exact);
    assert!(!win64_tail_arity.exact_extended);

    // I8b: SysV first-wave direct call overwriting all 6 integer regs must NOT
    // mark `exact`/`exact_extended` true (callee may read unobserved `xmm0`).
    let sysv_6int_ir = function(vec![block(
        0,
        &[],
        vec![
            write("rdi", constant(1)),
            write("rsi", constant(2)),
            write("rdx", constant(3)),
            write("rcx", constant(4)),
            write("r8", constant(5)),
            write("r9", constant(6)),
            call(CallConvention::SysvAmd64, None),
            Effect::Return { stack_pop_bytes: 0 },
        ],
    )]);
    let sysv_6int_built = ssa_build::build(&sysv_6int_ir, &options).expect("builds");
    let sysv_6int_arity = body_arity(
        &sysv_6int_built.function,
        CallConvention::SysvAmd64,
        &[],
        true,
    );
    assert!(!sysv_6int_arity.exact);
    assert!(!sysv_6int_arity.exact_extended);
    // Once `0x9000` is resolved as exact (no `xmm0` read), `resolve_arity` proves 0-arg exact.
    let sysv_6int_resolved_ok = resolve_arity(0x1000, |addr| match addr {
        0x1000 => Some(sysv_6int_arity.clone()),
        0x9000 => Some(BodyArity {
            reads: BodyReads {
                exact: true,
                direct: 0b11_1111,
                forwarded: Vec::new(),
            },
            exact: true,
            exact_extended: true,
            ..BodyArity::default()
        }),
        _ => None,
    });
    assert_eq!(
        sysv_6int_resolved_ok,
        Some(CalleeArity {
            reads: 0,
            exact: false,
            exact_extended: true,
        })
    );
    // Counterexample: if `0x9000` is not exact (e.g. reads `xmm0`), `exact_extended` stays false.
    let sysv_6int_resolved_float = resolve_arity(0x1000, |addr| match addr {
        0x1000 => Some(sysv_6int_arity.clone()),
        0x9000 => Some(BodyArity {
            reads: BodyReads {
                exact: false,
                direct: 0b11_1111,
                forwarded: Vec::new(),
            },
            exact: false,
            exact_extended: false,
            ..BodyArity::default()
        }),
        _ => None,
    });
    assert_eq!(
        sysv_6int_resolved_float,
        Some(CalleeArity {
            reads: 0,
            exact: false,
            exact_extended: false,
        })
    );
}

#[test]
fn noreturn_int3_tail_jump_variadic_printf_and_no_phantom_4arg_caller() {
    use crate::decompile::calls::{Callee, CalleeSource, Prototype};
    use crate::ir::{ControlTarget, Effect};

    let options = BuildOptions {
        call_results: true,
        ..BuildOptions::default()
    };

    // 1. 0-arg noreturn helper (`lea rdi, [rip+...]; call 0x2000; trap`) where
    //    `0x2000` is a 1-arg exact noreturn callee (Throw*Exception / exit shape),
    //    and direct tail-jump `jmp abort` via prototype.
    let throw_helper_ir = function(vec![block(
        0,
        &[],
        vec![
            write("rdi", constant(0x4000)),
            Effect::AbiCall {
                target: ControlTarget::Direct { address: 0x2000 },
                convention: CallConvention::SysvAmd64,
                link_address: None,
                go_evidence: None,
            },
            Effect::X86System {
                op: crate::ir::X86SystemOp::UndefinedOpcode,
            },
        ],
    )]);
    let throw_built = ssa_build::build(&throw_helper_ir, &options).expect("builds");
    let throw_body = body_arity_full(
        &throw_built.function,
        CallConvention::SysvAmd64,
        &[],
        false,
        true,
        TailInputs::BranchWrites,
        &|_| None,
        &|_| None,
        None,
    );
    let throw_resolved = resolve_arity(0x1000, |addr| match addr {
        0x1000 => Some(throw_body.clone()),
        0x2000 => Some(BodyArity {
            reads: BodyReads {
                exact: false,
                direct: 0b01,
                forwarded: Vec::new(),
            },
            exact: false,
            exact_extended: true,
            ..BodyArity::default()
        }),
        _ => None,
    });
    assert_eq!(
        throw_resolved,
        Some(CalleeArity {
            reads: 0,
            exact: false,
            exact_extended: true,
        })
    );

    // Negative counterexample: if the noreturn callee actually reads `rsi`
    // (`0b11`) while the helper only overwrote `rdi`, `rsi` MUST be reported read!
    let throw_reads_rsi = resolve_arity(0x1000, |addr| match addr {
        0x1000 => Some(throw_body.clone()),
        0x2000 => Some(BodyArity {
            reads: BodyReads {
                exact: false,
                direct: 0b11,
                forwarded: Vec::new(),
            },
            exact: false,
            exact_extended: true,
            ..BodyArity::default()
        }),
        _ => None,
    });
    assert_eq!(
        throw_reads_rsi,
        Some(CalleeArity {
            reads: 0b10,
            exact: false,
            exact_extended: true,
        })
    );

    // 2. Direct `jmp abort` and variadic `fprintf(stderr, "Error: out of memory\n")`
    //    vs float variadic `fprintf(stderr, "%f")` (must stay unexact).
    struct LibcProtos;
    impl CalleeSource for LibcProtos {
        fn prototype(&self, callee: &Callee<'_>) -> Option<Prototype> {
            let find = |name: &str| {
                let row = crate::decompile::protos::lookup_exact(
                    crate::decompile::protos::Family::Posix,
                    name,
                )?;
                Some(Prototype {
                    parameters: row.params().len() as u8,
                    variadic: row.is_variadic(),
                    row: row.row_id().0,
                })
            };
            match callee {
                Callee::Address(0x3000) => find("abort"),
                Callee::Address(0x3010) => find("fprintf"),
                Callee::Address(0x3020) => find("exit"),
                _ => None,
            }
        }
        fn string_at(&self, address: u64) -> Option<(String, bool)> {
            match address {
                0x8000 => Some(("Error: out of memory\n".into(), false)),
                0x8010 => Some(("val=%f\n".into(), false)),
                0x8020 => Some(("%*d\n".into(), false)),
                _ => None,
            }
        }
    }

    let jmp_abort_ir = function(vec![block(
        0,
        &[],
        vec![Effect::Branch {
            target: ControlTarget::Direct { address: 0x3000 },
            condition: None,
        }],
    )]);
    let jmp_abort = ssa_build::build(&jmp_abort_ir, &options).expect("builds");
    let abort_arity = body_arity_full(
        &jmp_abort.function,
        CallConvention::SysvAmd64,
        &[0],
        true,
        true,
        TailInputs::BranchWrites,
        &|_| None,
        &|_| None,
        Some(&LibcProtos),
    );
    assert_eq!(abort_arity.reads.direct, 0);
    assert!(abort_arity.exact_extended);

    let oom_ir = function(vec![block(
        0,
        &[],
        vec![
            write("rdi", constant(0x9000)),
            write("rsi", constant(0x8000)),
            write("rax", constant(0)),
            Effect::AbiCall {
                target: ControlTarget::Direct { address: 0x3010 },
                convention: CallConvention::SysvAmd64,
                link_address: None,
                go_evidence: None,
            },
            write("rdi", constant(1)),
            Effect::AbiCall {
                target: ControlTarget::Direct { address: 0x3020 },
                convention: CallConvention::SysvAmd64,
                link_address: None,
                go_evidence: None,
            },
            Effect::X86System {
                op: crate::ir::X86SystemOp::UndefinedOpcode,
            },
        ],
    )]);
    let oom = ssa_build::build(&oom_ir, &options).expect("builds");
    let oom_arity = body_arity_full(
        &oom.function,
        CallConvention::SysvAmd64,
        &[],
        false,
        true,
        TailInputs::BranchWrites,
        &|_| None,
        &|_| None,
        Some(&LibcProtos),
    );
    assert_eq!(oom_arity.reads.direct, 0);
    assert!(oom_arity.reads.forwarded.is_empty());
    assert!(oom_arity.exact_extended);

    // Negative: float format `"val=%f\n"` or dynamic width `"%*d\n"` must NOT prove exactness.
    for bad_fmt in [0x8010_u64, 0x8020] {
        let bad_ir = function(vec![block(
            0,
            &[],
            vec![
                write("rdi", constant(0x9000)),
                write("rsi", constant(bad_fmt)),
                Effect::AbiCall {
                    target: ControlTarget::Direct { address: 0x3010 },
                    convention: CallConvention::SysvAmd64,
                    link_address: None,
                    go_evidence: None,
                },
                Effect::Return { stack_pop_bytes: 0 },
            ],
        )]);
        let bad = ssa_build::build(&bad_ir, &options).expect("builds");
        let bad_arity = body_arity_full(
            &bad.function,
            CallConvention::SysvAmd64,
            &[],
            true,
            true,
            TailInputs::BranchWrites,
            &|_| None,
            &|_| None,
            Some(&LibcProtos),
        );
        let bad_resolved =
            resolve_arity(0x1000, |addr| (addr == 0x1000).then(|| bad_arity.clone()));
        assert!(
            !bad_resolved.unwrap().exact_extended,
            "format 0x{bad_fmt:x} must not prove exact_extended"
        );
    }

    // 3. 6-hop Rust panic chain (`panic_bounds_check` -> `panic_fmt` ->
    //    `rust_begin_unwind` -> `__rust_end_short_backtrace` -> `panic_handler`
    //    -> `panic_with_hook` -> `panic_count::increase`): resolves to exact 3 args (0b111).
    let panic_chain = resolve_arity(0x1000, |addr| match addr {
        0x1000 => Some(BodyArity {
            reads: BodyReads {
                exact: false,
                direct: 0b0011,
                forwarded: vec![(0x2000, 0b11_1100)],
            },
            exact_extended: true,
            ..BodyArity::default()
        }),
        0x2000 => Some(BodyArity {
            reads: BodyReads {
                exact: false,
                direct: 0b0111,
                forwarded: vec![(0x3000, 0b11_1110)],
            },
            exact_extended: true,
            ..BodyArity::default()
        }),
        0x3000 => Some(BodyArity {
            reads: BodyReads {
                exact: false,
                direct: 0b0001,
                forwarded: vec![(0x4000, 0b11_1110)],
            },
            exact_extended: true,
            ..BodyArity::default()
        }),
        0x4000 => Some(BodyArity {
            reads: BodyReads {
                exact: false,
                direct: 0,
                forwarded: vec![(0x5000, 0b11_1111)],
            },
            exact_extended: true,
            ..BodyArity::default()
        }),
        0x5000 => Some(BodyArity {
            reads: BodyReads {
                exact: false,
                direct: 0b0001,
                forwarded: vec![(0x6000, 0b10_0000)],
            },
            exact_extended: true,
            ..BodyArity::default()
        }),
        0x6000 => Some(BodyArity {
            reads: BodyReads {
                exact: false,
                direct: 0b01_1111,
                forwarded: vec![(0x7000, 0b10_0000)],
            },
            exact_extended: true,
            ..BodyArity::default()
        }),
        0x7000 => Some(BodyArity {
            reads: BodyReads {
                exact: false,
                direct: 0b0001,
                forwarded: Vec::new(),
            },
            exact_extended: true,
            ..BodyArity::default()
        }),
        _ => None,
    });
    assert_eq!(
        panic_chain,
        Some(CalleeArity {
            reads: 0b0111,
            exact: false,
            exact_extended: true,
        })
    );

    // 4. `g_cb(ctx, v)` where `rdi = ctx` is an unread entry
    //    parameter passed straight through and `rsi = v` was tested in an `if`
    //    must keep BOTH arguments (`rdi`, `rsi`), never truncating to `g_cb()`.
    //   mov rsi, [rbx] ; 48 8b 33
    //   test rsi, rsi  ; 48 85 f6
    //   jz +3          ; 74 03
    //   call r12       ; 41 ff d4
    //   ret            ; c3
    let cb_bytes: &[u8] = &[
        0x48, 0x8b, 0x33, 0x48, 0x85, 0xf6, 0x74, 0x03, 0x41, 0xff, 0xd4, 0xc3,
    ];
    let cb_graph = crate::analysis::test_x64_graph(cb_bytes, 0x401000, 0x401000);
    let cb_ctx =
        crate::decompile::pipeline::Context::for_profile(crate::decompile::profile::current());
    let cb_out = crate::decompile::pipeline::run_owned_with(
        cb_graph,
        &cb_ctx,
        &crate::decompile::calls::NoCallees,
    );
    let cb_text: String = cb_out
        .decompilation
        .lines
        .iter()
        .map(|l| l.text.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        cb_text.contains("(rdi, ") || cb_text.contains("(arg0, ") || cb_text.contains(", rsi)"),
        "B4: g_cb(ctx, v) must preserve both rdi (entry ctx) and rsi (tested v), got:\n{cb_text}"
    );
    assert!(
        !cb_text.contains("r12()"),
        "B4: g_cb(ctx, v) must never truncate to 0 args, got:\n{cb_text}"
    );

    // 5. `wrapper(int a, double b)` forwards `rdi` to `callee(int, double)`
    //    which has `reads: 0b1, exact: false, exact_extended: false` (reads xmm0).
    //    `wrapper.exact` and `wrapper.exact_extended` MUST BOTH become `false`.
    let b3_wrapper_ir = program(vec![
        write("rsi", constant(0)),
        write("rdx", constant(0)),
        write("rcx", constant(0)),
        write("r8", constant(0)),
        write("r9", constant(0)),
        Effect::AbiCall {
            target: ControlTarget::Direct { address: 0x2000 },
            convention: CallConvention::SysvAmd64,
            link_address: None,
            go_evidence: None,
        },
        ret(),
    ]);
    let b3_wrapper_built = ssa_build::build(&b3_wrapper_ir, &options).expect("builds");
    let b3_wrapper_body = body_arity(
        &b3_wrapper_built.function,
        CallConvention::SysvAmd64,
        &[],
        true,
    );
    assert!(b3_wrapper_body.checked_callees.contains(&0x2000));
    let b3_resolved = resolve_arity(0x1000, |addr| match addr {
        0x1000 => Some(b3_wrapper_body.clone()),
        0x2000 => Some(BodyArity {
            reads: BodyReads {
                exact: false,
                direct: 0b1,
                forwarded: Vec::new(),
            },
            exact: false,
            exact_extended: false,
            ..BodyArity::default()
        }),
        _ => None,
    })
    .expect("resolves");
    assert_eq!(b3_resolved.reads, 0b1);
    assert!(!b3_resolved.exact, "B3: wrapper.exact must be false");
    assert!(
        !b3_resolved.exact_extended,
        "B3: wrapper.exact_extended must be false"
    );

    // 6. Microsoft x64 `wrapper(double x)` clobbers rcx..r9 and calls
    //    `callee(x)` (which reads xmm0 -> exact=false). `callee` must be in
    //    `checked_callees` and `wrapper` must NOT prove exact 0-arg.
    let win64_wrapper_ir = program(vec![
        write("rcx", constant(0)),
        write("rdx", constant(0)),
        write("r8", constant(0)),
        write("r9", constant(0)),
        Effect::AbiCall {
            target: ControlTarget::Direct { address: 0x2100 },
            convention: CallConvention::MicrosoftX64,
            link_address: None,
            go_evidence: None,
        },
        ret(),
    ]);
    let win64_built = ssa_build::build(&win64_wrapper_ir, &options).expect("builds");
    let win64_body = body_arity(
        &win64_built.function,
        CallConvention::MicrosoftX64,
        &[],
        true,
    );
    assert!(win64_body.checked_callees.contains(&0x2100));
    let win64_resolved = resolve_arity(0x1100, |addr| match addr {
        0x1100 => Some(win64_body.clone()),
        0x2100 => Some(BodyArity {
            reads: BodyReads::default(),
            exact: false,
            exact_extended: false,
            ..BodyArity::default()
        }),
        _ => None,
    })
    .expect("resolves");
    assert!(!win64_resolved.exact);
    assert!(!win64_resolved.exact_extended);

    // 7. DAG memoization: a depth-6 diamond graph (2 nodes per level = 13 nodes)
    //    would take 2^6 = 64+ visits without memoization and blow MAX_BODIES,
    //    but with per-query DAG memoization resolves cleanly to exact_extended = true.
    let mut visits = 0_usize;
    let diamond = resolve_arity(0x100, |addr| {
        visits += 1;
        let level = (addr - 0x100) / 0x10;
        if level < 6 {
            let next_base = 0x100 + (level + 1) * 0x10;
            Some(BodyArity {
                reads: BodyReads {
                    exact: false,
                    direct: 0b1,
                    forwarded: vec![(next_base, 0b10), (next_base + 1, 0b10)],
                },
                exact_extended: true,
                checked_callees: vec![next_base, next_base + 1],
                ..BodyArity::default()
            })
        } else {
            Some(BodyArity {
                reads: BodyReads {
                    exact: false,
                    direct: 0b11,
                    forwarded: Vec::new(),
                },
                exact_extended: true,
                ..BodyArity::default()
            })
        }
    })
    .expect("diamond resolves inside budget");
    assert_eq!(diamond.reads, 0b11);
    assert!(diamond.exact_extended);
    assert!(
        visits <= 16,
        "DAG memoization should visit each node at most once per depth, got {visits}"
    );
}

/// The arity facts of one built body, with what `body_arity` sees.
fn arity_of(ir: &FunctionIr, convention: CallConvention) -> BodyArity {
    let options = BuildOptions {
        call_results: true,
        ..BuildOptions::default()
    };
    let build = ssa_build::build(ir, &options).expect("builds");
    body_arity(&build.function, convention, &[], true)
}

#[test]
fn shown_arity_reads_a_call_cycle_as_its_least_fixpoint() {
    // 0x1000 reads RDI and hands RSI to 0x2000, which hands it back: a
    // cycle of two closed bodies. RSI is read only if a member reads it.
    let cycle = |second_reads: u32| {
        move |address: u64| match address {
            0x1000 => Some(BodyArity {
                reads: BodyReads {
                    exact: false,
                    direct: 0b01,
                    forwarded: vec![(0x2000, 0b10)],
                },
                exact_extended: true,
                shown_direct: 0b01,
                shown_forwarded: vec![(0x2000, 0b10)],
                shown_closed: true,
                ..BodyArity::default()
            }),
            0x2000 => Some(BodyArity {
                reads: BodyReads {
                    exact: false,
                    direct: second_reads,
                    forwarded: vec![(0x1000, 0b10)],
                },
                exact_extended: true,
                shown_direct: second_reads,
                shown_forwarded: vec![(0x1000, 0b10)],
                shown_closed: true,
                ..BodyArity::default()
            }),
            _ => None,
        }
    };
    let shown = resolve_shown_arity(0x1000, false, cycle(0)).expect("answers");
    assert_eq!(shown.reads, 0b01);
    assert!(shown.exact_extended);
    // The archived answer leaves what goes around the cycle uncertain.
    let archived = resolve_arity(0x1000, cycle(0)).expect("answers");
    assert!(!archived.exact_extended);
    // A member that reads RSI makes the cycle read it.
    let shown = resolve_shown_arity(0x1000, false, cycle(0b10)).expect("answers");
    assert_eq!(shown.reads, 0b11);
    assert!(shown.exact_extended);
}

#[test]
fn an_aapcs64_variadic_save_area_is_no_read_of_the_registers_it_saves() {
    // `printf_like(p, fmt, ...)`: x2..x7 and v0..v7 saved for `va_arg`,
    // x0 and x1 used.
    let body = |vectors: bool| {
        let mut effects = vec![compare(read("x0"), constant(0)), write("x19", read("x1"))];
        for index in 2..8 {
            effects.push(store(
                based("sp", 0xe0 + 8 * index),
                read(&format!("x{index}")),
            ));
        }
        if vectors {
            for index in 0..8 {
                effects.push(Effect::Write {
                    destination: crate::decompile::ssa_build::tests::memory(
                        based("sp", 0x60 + 16 * index),
                        128,
                    ),
                    value: crate::decompile::ssa_build::tests::read_bits(&format!("v{index}"), 128),
                    zero_extend_upper: false,
                });
            }
        }
        effects.push(store(based("sp", 0x10), read("x19")));
        effects.push(ret());
        program(effects)
    };
    let arity = arity_of(&body(true), CallConvention::Aapcs64);
    assert_eq!(arity.reads.direct, 0xff);
    assert_eq!(arity.shown_direct, 0b11);
    assert!(!arity.shown_closed);
    // Without the vector saves the stores are spills like any other.
    let arity = arity_of(&body(false), CallConvention::Aapcs64);
    assert_eq!(arity.shown_direct, 0xff);
    assert!(arity.shown_closed);
}

#[test]
fn a_microsoft_x64_variadic_home_save_is_no_read_when_its_address_is_taken() {
    // `mprintf(fmt, ...)`: RDX, R8 and R9 spilled to their home slots and
    // `va_start` taking the address of the first, RCX used.
    let mut effects = vec![
        store(based("rsp", 0x10), read("rdx")),
        store(based("rsp", 0x18), read("r8")),
        store(based("rsp", 0x20), read("r9")),
        compare(read("rcx"), constant(0)),
        store(based("rsp", -8), add(read("rsp"), constant(0x10))),
        ret(),
    ];
    let arity = arity_of(&program(effects.clone()), CallConvention::MicrosoftX64);
    assert_eq!(arity.reads.direct, 0b1111);
    assert_eq!(arity.shown_direct, 0b0001);
    assert!(!arity.shown_closed);
    // Spills alone are a function keeping its parameters.
    effects.remove(4);
    let arity = arity_of(&program(effects), CallConvention::MicrosoftX64);
    assert_eq!(arity.shown_direct, 0b1111);
    assert!(arity.shown_closed);
}

#[test]
fn an_unresolved_first_wave_indirect_call_reads_the_arguments_it_shows() {
    let indirect_call = Effect::AbiCall {
        target: crate::ir::ControlTarget::Indirect {
            value: load(crate::decompile::ssa_build::tests::absolute(0x7000)),
        },
        convention: CallConvention::SysvAmd64,
        link_address: None,
        go_evidence: None,
    };
    // `handler(size_from_table)`: RDI set for the call, RSI..R9 untouched.
    let arity = arity_of(
        &program(vec![
            write(
                "rdi",
                load(crate::decompile::ssa_build::tests::absolute(0x8000)),
            ),
            indirect_call.clone(),
            ret(),
        ]),
        CallConvention::SysvAmd64,
    );
    assert!(!arity.exact_extended);
    assert!(arity.shown_closed);
    assert_eq!(arity.shown_direct, 0);
    // RSI..R9 still hold the entry values the handler may read: the strict
    // rules leave the body open.
    assert!(arity.shown_entry_open);
    // An entry value moved into a shown argument is read.
    let arity = arity_of(
        &program(vec![
            write("rdi", read("rsi")),
            indirect_call.clone(),
            ret(),
        ]),
        CallConvention::SysvAmd64,
    );
    assert!(arity.shown_closed);
    assert_eq!(arity.shown_direct, 0b10);
    // A call shown as `(?)` leaves the body open.
    let arity = arity_of(
        &program(vec![indirect_call, ret()]),
        CallConvention::SysvAmd64,
    );
    assert!(!arity.shown_closed);
}

#[test]
fn an_argument_written_over_its_own_entry_value_hands_on_only_those_bits() {
    // `setne cl; call f`: RCX's low byte over its entry value.
    let ir = program(vec![
        write("rdi", constant(1)),
        compare(read("rdx"), constant(0)),
        Effect::Write {
            destination: crate::decompile::ssa_build::tests::location("rcx", 0, 8),
            value: crate::ir::Value::Constant { value: 1, bits: 8 },
            zero_extend_upper: false,
        },
        call(CallConvention::SysvAmd64, None),
        ret(),
    ]);
    let arity = arity_of(&ir, CallConvention::SysvAmd64);
    let handed = |forwarded: &[(u64, u32)]| {
        forwarded
            .iter()
            .find(|&&(address, _)| address == 0x9000)
            .map_or(0, |&(_, mask)| mask)
    };
    assert_ne!(handed(&arity.reads.forwarded) & 0b1000, 0);
    assert_eq!(handed(&arity.shown_forwarded) & 0b1000, 0);
}

#[test]
fn an_unresolved_indirect_tail_jump_reads_the_arguments_it_shows() {
    use crate::ir::ControlTarget;
    // `free(p) { if (p) hook->release(p); }` ending in `jmp *[hook]`: RDI
    // read and handed on, RSI..R9 untouched.
    let jump = |effects: Vec<Effect>| {
        let mut effects = effects;
        effects.push(Effect::Branch {
            target: ControlTarget::Indirect {
                value: load(crate::decompile::ssa_build::tests::absolute(0x6000)),
            },
            condition: None,
        });
        function(vec![block(0, &[], effects)])
    };
    let arity = arity_of(
        &jump(vec![compare(read("rdi"), constant(0))]),
        CallConvention::SysvAmd64,
    );
    assert!(!arity.exact_extended);
    // Nothing is set for the jump: its text shows `(?)`.
    assert!(!arity.shown_closed);
    let arity = arity_of(
        &jump(vec![write(
            "rdi",
            load(crate::decompile::ssa_build::tests::absolute(0x8000)),
        )]),
        CallConvention::SysvAmd64,
    );
    assert!(!arity.exact_extended);
    assert!(arity.shown_closed);
    assert_eq!(arity.shown_direct, 0);
    assert!(arity.shown_entry_open);
}

#[test]
fn strict_shown_arity_keeps_a_wrapper_open_while_later_arguments_hold_entry_values() {
    use crate::ir::ControlTarget;
    // `wrap(self, x, y) { return self->ops->method(self->inner, x, y); }`:
    // `mov rdi, [rdi+8]; jmp [table]`, with RSI and RDX untouched.
    let wrapper = |effects: Vec<Effect>| {
        let mut effects = effects;
        effects.push(Effect::Branch {
            target: ControlTarget::Indirect {
                value: load(crate::decompile::ssa_build::tests::absolute(0x6000)),
            },
            condition: None,
        });
        function(vec![block(0, &[], effects)])
    };
    let arity = arity_of(
        &wrapper(vec![write("rdi", load(based("rdi", 8)))]),
        CallConvention::SysvAmd64,
    );
    assert!(arity.shown_closed && arity.shown_entry_open);
    let resolve =
        |strict| resolve_shown_arity(0x1000, strict, |_| Some(arity.clone())).expect("answers");
    // The earlier arity proof closed it at one argument, and its callers dropped x
    // and y.
    let plain = resolve(false);
    assert!(plain.exact);
    assert_eq!(plain.reads, 0b1);
    // The strict rules keep it open: its callers keep what they pass.
    let strict = resolve(true);
    assert!(!strict.exact);
    assert_eq!(strict.reads, 0b1);
    // A wrapper that writes every argument register it hands on shows them
    // all, and closes under both.
    let arity = arity_of(
        &wrapper(vec![
            write("rdi", load(based("rdi", 8))),
            write("rsi", constant(1)),
            write("rdx", constant(2)),
            write("rcx", constant(3)),
            write("r8", constant(4)),
            write("r9", constant(5)),
        ]),
        CallConvention::SysvAmd64,
    );
    assert!(!arity.shown_entry_open);
    assert!(
        resolve_shown_arity(0x1000, true, |_| Some(arity.clone()))
            .expect("answers")
            .exact
    );
}

/// An exact empty answer needs every body on the way to be exact: one
/// that only hands its registers on to a function reading none of them
/// reads none; an inexact body anywhere leaves no exact answer.
#[test]
fn exact_reads_follow_only_exact_bodies() {
    let body = |direct: u32, forwarded: Vec<(u64, u32)>, exact: bool| BodyReads {
        direct,
        forwarded,
        exact,
    };
    let table = |inexact: u64| {
        move |address: u64| {
            Some(match address {
                // Hands r1 and r2 to 2 and r0 to 3.
                1 => body(0, vec![(2, 0b0110), (3, 0b0001)], inexact != 1),
                // Reads nothing and hands r1 back to 1 (a cycle).
                2 => body(0, vec![(1, 0b0010)], inexact != 2),
                3 => body(0, Vec::new(), inexact != 3),
                _ => return None,
            })
        }
    };
    assert_eq!(resolve_exact_reads(1, table(0)), Some(0));
    for inexact in [1, 2, 3] {
        assert_eq!(resolve_exact_reads(1, table(inexact)), None, "{inexact}");
    }
    // A read anywhere on the chain is in the answer.
    let reads_r2 = |address: u64| {
        Some(match address {
            1 => body(0, vec![(2, 0b0110)], true),
            _ => body(0b0100, Vec::new(), true),
        })
    };
    assert_eq!(resolve_exact_reads(1, reads_r2), Some(0b0100));
    // A destination without an answer leaves none.
    let missing = |address: u64| (address == 1).then(|| body(0, vec![(9, 1)], true));
    assert_eq!(resolve_exact_reads(1, missing), None);
}
