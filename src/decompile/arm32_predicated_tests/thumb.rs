//! Arm DDI 0403E.e A7.3 and A7.7.38. Generate the two straight-line
//! programs described by Table A7-3 independently of the IT decoder.
use super::*;
use crate::analysis::AnalysisStatus;
use crate::decompile::dom::tests::Rng;
use crate::decompile::shared_returns_tests::{BASE, CODE, Cpu, elf};
use crate::ssa::Variable;

const BX_LR: u16 = 0x4770;

fn analyze(code: &[u16]) -> FunctionGraph {
    analyze_with(code, AnalysisProfile::Current)
}

fn analyze_with(code: &[u16], profile: AnalysisProfile) -> FunctionGraph {
    let bytes = code
        .iter()
        .flat_map(|h| h.to_le_bytes())
        .collect::<Vec<_>>();
    let file = elf(Cpu::Thumb, &bytes);
    let image = Image::open_snapshot_bytes("it.elf".as_ref(), file.into()).unwrap();
    analyze_function_with_profile(
        &image,
        u64::from(BASE + CODE),
        Limits {
            max_instructions: 32,
            max_blocks: 16,
        },
        profile,
        None,
    )
    .unwrap()
}

fn exact(code: &[u16]) -> FunctionIr {
    let g = analyze(code);
    assert_eq!(
        g.status,
        AnalysisStatus::Complete,
        "{code:x?} {:?}",
        g.warnings
    );
    let ir = lift_function_for_profile(&g, profile::for_graph(profile::current(), &g));
    assert_eq!(ir.exact_count, g.instruction_count, "{code:x?} {ir:#?}");
    let mut addresses: Vec<_> = ir
        .blocks
        .iter()
        .flat_map(|b| b.instructions.iter().map(|i| i.address))
        .collect();
    addresses.sort_unstable();
    assert!(
        addresses.into_iter().eq(g
            .blocks
            .iter()
            .flat_map(|b| b.instructions.iter().map(|i| i.address))),
        "{code:x?}"
    );
    ir
}

// One seed for each assignment of NZCV. This model uses the flags directly,
// without calling the evaluator's condition code or ThumbItState.
fn flag_seeds() -> [u64; 16] {
    let mut seeds = [None; 16];
    for seed in 0..256 {
        let f = eval::initial_nzcv(seed);
        let bits = [f.n, f.z, f.c, f.v]
            .into_iter()
            .fold(0, |acc, b| 2 * acc + usize::from(b.unwrap()));
        seeds[bits].get_or_insert(seed);
    }
    seeds.map(Option::unwrap)
}

fn passed(cc: u16, flags: usize) -> bool {
    let [n, z, c, v] = [8, 4, 2, 1].map(|bit| flags & bit != 0);
    let base = [z, c, n, v, c && !z, n == v, n == v && !z, true];
    base[usize::from(cc / 2)] ^ !cc.is_multiple_of(2)
}

// None of these transfers uses PC, so deleting the unselected instructions
// cannot change the addresses computed by the selected ones.
fn transfer(rng: &mut Rng) -> Vec<u16> {
    let bits = rng.next() as u16;
    match rng.below(6) {
        0 => vec![0x5000 | (bits & 0xfff)],  // register offset
        1 => vec![0x6000 + (bits % 0x3000)], // scaled immediate
        2 => vec![0x9000 | (bits & 0xfff)],  // SP relative
        3 => vec![0xf840 | (bits & 0x10), 0x1b00 | (bits & 255)], // post-index r0
        4 => vec![0xe9c0 | (bits & 0x10), 0x2300 | (bits & 255)], // STRD/LDRD
        _ => vec![0xb400 | (bits & 0x800) | (bits & 255).max(1)], // PUSH/POP without PC
    }
}

fn check_groups(rounds: usize) {
    let seeds = flag_seeds();
    let mut rng = Rng(0xbff0_4770);
    for cc in 0..=14u16 {
        for mask in 1..16u16 {
            if cc == 14 && !mask.is_power_of_two() {
                continue;
            }
            let count = 4 - mask.trailing_zeros();
            for round in 0..rounds {
                let mut code = vec![0xbf00 | cc << 4 | mask];
                let mut paths = [Vec::new(), Vec::new()];
                for i in 0..count {
                    let then = i == 0 || (mask >> (4 - i)) & 1 == cc & 1;
                    if i + 1 == count && i > 0 && round % 2 == 1 {
                        // B skips the last STR only on its selected path.
                        code.extend([0xe000, 0x603e]);
                        paths[usize::from(!then)].push(0x603e);
                    } else {
                        let op = transfer(&mut rng);
                        paths[usize::from(then)].extend_from_slice(&op);
                        code.extend(op);
                    }
                }
                code.push(BX_LR);
                let ir = exact(&code);
                let expected = paths.map(|mut p| {
                    p.push(BX_LR);
                    exact(&p)
                });
                for (flags, seed) in seeds.into_iter().enumerate() {
                    let path = &expected[usize::from(passed(cc, flags))];
                    let want = eval::run_ir(path, seed, 16).unwrap();
                    let got = eval::run_ir(&ir, seed, 16).unwrap();
                    assert!(matches!(want.exit, Exit::Return { .. }));
                    assert_eq!(got.exit, want.exit, "{code:x?} {flags:x}");
                    assert_eq!(got.events, want.events, "{code:x?} {flags:x}");
                    assert_eq!(
                        got.machine.variable(&Variable::Nzcv),
                        want.machine.variable(&Variable::Nzcv)
                    );
                    for r in 0..=14 {
                        let reg = format!("arm_r{r}");
                        assert_eq!(
                            got.machine.register(&reg),
                            want.machine.register(&reg),
                            "{code:x?} {flags:x} {reg}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn thumb_it_masks_match_selected_transfers() {
    check_groups(2);
}

#[test]
#[ignore = "larger deterministic Thumb transfer corpus"]
fn thumb_it_transfer_fuzz() {
    check_groups(64);
}

#[test]
fn thumb_it_skips_loads_even_when_the_next_load_hides_the_result() {
    // Every LDR writes r1. Only the last value is visible at exit, so
    // check each load's effects against the unguarded form, then replace
    // it with a store to the same address to observe the executed slots.
    let loads = [0x6801, 0x6841, 0x6881, 0x68c1, BX_LR];
    let reads = exact(&loads);
    let probes = exact(&[0x6001, 0x6041, 0x6081, 0x60c1, BX_LR]);
    let seeds = flag_seeds();
    for cc in 0..=14u16 {
        for mask in 1..16u16 {
            if cc == 14 && !mask.is_power_of_two() {
                continue;
            }
            let count = 4 - mask.trailing_zeros() as usize;
            let mut code = vec![0xbf00 | cc << 4 | mask];
            code.extend_from_slice(&loads[..count]);
            code.push(BX_LR);
            let mut ir = exact(&code);
            for insn in ir.blocks.iter_mut().flat_map(|b| &mut b.instructions) {
                let slot = ((insn.address - ir.entry) / 2) as usize;
                if (1..=count).contains(&slot) {
                    assert_eq!(insn.effects, reads.blocks[0].instructions[slot - 1].effects);
                    insn.effects
                        .clone_from(&probes.blocks[0].instructions[slot - 1].effects);
                }
            }
            for (flags, seed) in seeds.into_iter().enumerate() {
                let base = eval::initial_register(seed, "arm_r0") as u32;
                let expected = (0..count)
                    .filter(|&i| {
                        let low = if i == 0 {
                            cc & 1
                        } else {
                            (mask >> (4 - i)) & 1
                        };
                        passed((cc & !1) | low, flags)
                    })
                    .map(|i| Event::Store {
                        address: base.wrapping_add(4 * i as u32).into(),
                        bits: 32,
                        value: Some(eval::initial_register(seed, "arm_r1")),
                    })
                    .collect::<Vec<_>>();
                let got = eval::run_ir(&ir, seed, 16).unwrap();
                assert_eq!(got.events, expected, "{code:x?} {flags:x}");
            }
        }
    }
}

// A7.7.99, POP T1/T2/T3, and BX LR. Check actual stack slots and the
// skipped return, not just whether the analyzer found two successors.
#[test]
fn thumb_it_return_uses_the_original_sp_and_the_correct_exit() {
    let seeds = flag_seeds();
    let mut rng = Rng(0x4770_bd00);
    for cc in 0..14u16 {
        for len in 1..=4 {
            let bit = 16 >> len;
            let mask = if cc & 1 == 0 { bit } else { 16 - bit };
            let low = rng.next() as u16 & 0xff;
            let wide = rng.next() as u16 & 0x1fff | 0x100;
            for (ret, list) in [
                (&[BX_LR][..], 0),
                (&[0xbd00 | low], 0x8000 | low),
                (&[0xe8bd, 0x8000 | wide], 0x8000 | wide),
                (&[0xf85d, 0xfb04], 0x8000),
            ] {
                let mut code = vec![0xbf00 | cc << 4 | mask];
                // STR r1,[r0] repeated before the return. The other side
                // stores r2 instead, then returns through LR.
                code.resize(len, 0x6001);
                code.extend(ret);
                code.extend([0x6002, BX_LR]);
                let ir = exact(&code);
                for (flags, seed) in seeds.into_iter().enumerate() {
                    let taken = passed(cc, flags);
                    let before = eval::Machine::new(seed);
                    let trace = eval::run_ir(&ir, seed, 16).unwrap();
                    let store = Event::Store {
                        address: before.register("arm_r0").unwrap() as u64,
                        bits: 32,
                        value: before.register(if taken { "arm_r1" } else { "arm_r2" }),
                    };
                    assert_eq!(
                        trace.events,
                        vec![store; if taken { len - 1 } else { 1 }],
                        "{code:x?} {flags:x}"
                    );
                    let mut sp = before.register("arm_r13").unwrap() as u32;
                    let mut target = before.register("arm_r14");
                    for r in 0..=15 {
                        if taken && list & (1 << r) != 0 {
                            let value = before.load(u64::from(sp), 32);
                            if r == 15 {
                                target = value;
                            } else {
                                assert_eq!(trace.machine.register(&format!("arm_r{r}")), value);
                            }
                            sp = sp.wrapping_add(4);
                        }
                    }
                    assert_eq!(
                        trace.machine.register("arm_r13"),
                        Some(sp.into()),
                        "{code:x?} {flags:x}"
                    );
                    assert_eq!(
                        trace.exit,
                        Exit::Return {
                            target: Some(target),
                            stack_pop_bytes: 0
                        },
                        "{code:x?} {flags:x}"
                    );
                }
            }
        }
    }
}

#[test]
fn thumb_it_multiple_groups_keep_implicit_flags_and_citations() {
    // CMP r0,r0 forces EQ. CMP r0,r1 covers the other path on these
    // seeds. MOV in IT must leave the earlier Z flag for the next IT.
    for cmp in [0x4280, 0x4288] {
        let code = [cmp, 0xbf0c, 0x2201, 0x600a, 0xbf18, 0x680a, 0x4610, BX_LR];
        let mut graph = analyze(&code);
        let mut previous = analyze_with(&code, AnalysisProfile::PreOutputs027);
        for format in ["elf", "raw_firmware"] {
            graph.format = format.to_owned();
            let (ir, out) = decompile(&graph, profile::current());
            assert!(out.profile.has_outputs_027());
            assert!(!out.profile.has_outputs_026());
            assert_eq!(ir.exact_count, graph.instruction_count, "{ir:#?}");
            check_citations("multiple Thumb IT groups", &out);
            assert_eq!(check_traces("multiple Thumb IT groups", &ir, &out), 6);
            for seed in 1..=6 {
                let trace = eval::run_ir(&ir, seed, 16).unwrap();
                let eq = cmp == 0x4280;
                assert_eq!(trace.events.len(), usize::from(!eq));
                let value = if eq {
                    1
                } else {
                    eval::initial_register(seed, "arm_r2")
                };
                assert_eq!(trace.machine.register("arm_r0"), Some(value));
            }
            previous.format = format.to_owned();
            let prior = profile::for_graph(profile::before_outputs_027(), &previous);
            assert!(!prior.has_outputs_027());
            let old = lift_function_for_profile(&previous, prior);
            assert!(old.partial_count + old.opaque_count > 0);
        }
    }
}

#[test]
fn thumb_it_return_keeps_the_link_on_a_register_branch() {
    use crate::ir::ControlTarget;
    // CMP r1, #0; IT EQ; BX LR; BX Rm. The return names the caller's
    // LR. Only the target mode of the other exit is uncertain.
    for rm in 0..=12 {
        let graph = analyze(&[0x2900, 0xbf08, BX_LR, 0x4700 | rm << 3]);
        for (requested, bounded) in [
            (profile::current(), true),
            (profile::before_outputs_027(), false),
        ] {
            let ir = lift_function_for_profile(&graph, profile::for_graph(requested, &graph));
            let jump = ir
                .blocks
                .iter()
                .flat_map(|b| &b.instructions)
                .find(|i| i.address == ir.entry + 6)
                .unwrap();
            assert_eq!(jump.status, LiftStatus::Partial);
            let [
                Effect::Branch {
                    target: ControlTarget::Indirect { .. },
                    condition: None,
                },
                gap,
            ] = jump.effects.as_slice()
            else {
                panic!("{jump:?}")
            };
            if bounded {
                assert!(
                    matches!(gap, Effect::BoundedOpaque { registers, segment_bases, flags: false, direction_flag: false, memory: false, .. } if registers.is_empty() && segment_bases.is_empty()),
                    "{jump:?}"
                );
            } else {
                assert!(matches!(gap, Effect::Opaque { .. }), "{jump:?}");
            }
        }
    }

    // A guarded return by itself, a branch through SP, a register call
    // and a BX without a guard all keep their original effects. In raw
    // firmware these cases also keep the earlier profile.
    for (code, pc) in [
        (&[0x4708][..], 0),
        (&[0x2900, 0xbf08, BX_LR, BX_LR][..], 6),
        (&[0x2900, 0xbf08, BX_LR, 0x4768][..], 6),
        (&[0x2900, 0xbf08, BX_LR, 0x4788, BX_LR][..], 6),
    ] {
        let mut graph = analyze(code);
        let selected = profile::for_graph(profile::current(), &graph);
        assert!(!crate::ir::needs_thumb_guard_pass(&graph), "{code:x?}");
        let ir = lift_function_for_profile(&graph, selected);
        let other = ir
            .blocks
            .iter()
            .flat_map(|b| &b.instructions)
            .find(|i| i.address == ir.entry + pc)
            .unwrap();
        assert!(
            !other
                .effects
                .iter()
                .any(|e| matches!(e, Effect::BoundedOpaque { .. })),
            "{other:?}"
        );
        graph.format = "raw_firmware".to_owned();
        assert_eq!(
            profile::for_graph(profile::current(), &graph),
            profile::for_graph(profile::before_outputs_027(), &graph),
            "{code:x?}"
        );
    }
}
