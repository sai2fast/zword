//! Measurement of the native pipeline over the functions of a stored sweep.
//!
//! This is not a pass/fail fixture. It reads a real store named by the
//! environment, so it is ignored by default; the checks it does make hold
//! for every function it visits.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::{Duration, Instant};

use super::*;
use crate::decompile::eval::{self, HirError};
use crate::decompile::hir::{self, Op};
use crate::ir::{IR_SCHEMA_VERSION, lift_function_for_schema};
use crate::ssa::{DefinitionOrigin, build_ssa};

struct ZeroArgFailStub;

impl CalleeSource for ZeroArgFailStub {
    fn name(&self, address: u64) -> Option<String> {
        (address == 0x100034284).then(|| "__stack_chk_fail".to_owned())
    }

    fn prototype(&self, callee: &calls::Callee<'_>) -> Option<calls::Prototype> {
        match callee {
            calls::Callee::Address(0x100034284) => Some(calls::Prototype {
                parameters: 0,
                variadic: false,
                row: 7337,
            }),
            _ => None,
        }
    }
}

struct OneArgFailStub;

impl CalleeSource for OneArgFailStub {
    fn prototype(&self, callee: &calls::Callee<'_>) -> Option<calls::Prototype> {
        match callee {
            calls::Callee::Address(0x100034284) => Some(calls::Prototype {
                parameters: 1,
                variadic: false,
                row: 7337,
            }),
            _ => None,
        }
    }
}

fn terminal_fail_graph() -> FunctionGraph {
    let mut graph = super::super::macho_cleanup::tests::fixture();
    graph.entry = 0x10001d270;
    graph.exception_cleanup = None;
    graph.blocks[0].start = graph.entry;
    let call = &mut graph.blocks[0].instructions[0];
    call.address = graph.entry;
    call.bytes = crate::analysis::RecordBytes::from_hex("055c0094").unwrap(); // bl 0x100034284
    call.flow = "call".into();
    call.successors.clear();
    graph.instruction_count = 1;
    graph.call_targets = vec![0x100034284];
    graph.warnings = vec!["noreturn: call at 0x10001d270 to 0x100034284: it is the import stub of slot 0x100050a10, and __stack_chk_fail does not return".to_owned()];
    graph
}

#[test]
fn terminal_noreturn_abi_requires_byte_target_and_exact_binding() {
    let source = ZeroArgFailStub;
    let graph = terminal_fail_graph();
    assert_eq!(
        terminal_noreturn_zero_args(&graph, &source),
        vec![(graph.entry, 0x100034284)]
    );
    assert!(terminal_noreturn_zero_args(&graph, &OneArgFailStub).is_empty());
    let mut false_target = graph.clone();
    false_target.blocks[0].instructions[0].bytes =
        crate::analysis::RecordBytes::from_hex("045c0094").unwrap();
    assert!(terminal_noreturn_zero_args(&false_target, &source).is_empty());
    let mut false_binding = graph.clone();
    false_binding.warnings[0] = false_binding.warnings[0].replace("__stack_chk_fail", "abort");
    assert!(terminal_noreturn_zero_args(&false_binding, &source).is_empty());
    let mut fallthrough = graph.clone();
    fallthrough.blocks[0].successors.push(graph.entry + 4);
    assert!(terminal_noreturn_zero_args(&fallthrough, &source).is_empty());
}

#[test]
fn terminal_noreturn_abi_discharges_only_unobservable_call_effect() {
    let source = ZeroArgFailStub;
    let graph = terminal_fail_graph();
    let prior = profile::with_precise_noreturn(profile::native());
    let versioned = profile::with_terminal_noreturn_abi(prior);
    assert_ne!(prior.id, versioned.id);
    let options = BuildOptions {
        call_results: true,
        ..BuildOptions::default()
    };
    let run = |profile: &'static SemanticProfile| {
        let ir = lift_function_for_schema(&graph, profile.ir_schema);
        let side = GraphSideInfo::for_semantics(&graph, profile, &source);
        native(ir, side, profile, &options, &source)
    };
    let older = run(prior);
    let newer = run(versioned);
    assert_eq!(older.decompilation.text(), newer.decompilation.text());
    assert_eq!(older.decompilation.status, newer.decompilation.status);
    assert_eq!(
        older
            .decompilation
            .confidence
            .as_ref()
            .unwrap()
            .abi_assumed_calls,
        1
    );
    assert_eq!(
        newer
            .decompilation
            .confidence
            .as_ref()
            .unwrap()
            .abi_assumed_calls,
        0
    );
    let [call] = newer.emitted.as_ref().unwrap().calls.calls.as_slice() else {
        panic!("expected exactly one call")
    };
    assert_eq!(call.arity, Source::Prototype);
    assert!(call.args.is_empty());
    assert!(call.assumption.is_none());
}

#[test]
fn qualified_abi_header_counts_only_remaining_call_assumptions() {
    let source = ZeroArgFailStub;
    let graph = terminal_fail_graph();
    let prior =
        profile::with_terminal_noreturn_abi(profile::with_precise_noreturn(profile::native()));
    let qualified = profile::with_qualified_abi_header(prior);
    assert_ne!(qualified.id, prior.id);
    let options = BuildOptions {
        call_results: true,
        ..BuildOptions::default()
    };
    let run = |selected: &'static SemanticProfile| {
        let ir = lift_function_for_schema(&graph, selected.ir_schema);
        let side = GraphSideInfo::for_semantics(&graph, selected, &source);
        native(ir, side, selected, &options, &source).decompilation
    };
    let old = run(prior);
    let new = run(qualified);
    assert!(old.text().contains("aapcs64 at 1 call"), "{}", old.text());
    assert!(!new.text().contains("aapcs64 at 1 call"), "{}", new.text());
    assert_eq!(new.confidence.as_ref().unwrap().abi_assumed_calls, 0);
    assert_eq!(old.confidence.as_ref().unwrap().abi_assumed_calls, 0);
    assert_eq!(new.status, old.status);
}

/// Best of several runs, to damp scheduling noise on a shared host.
fn best_of<T>(runs: usize, mut work: impl FnMut() -> T) -> (Duration, T) {
    let mut best: Option<(Duration, T)> = None;
    for _ in 0..runs {
        let start = Instant::now();
        let result = work();
        let elapsed = start.elapsed();
        if best.as_ref().is_none_or(|(known, _)| elapsed < *known) {
            best = Some((elapsed, result));
        }
    }
    best.expect("at least one run")
}

#[test]
#[ignore = "measures a real stored sweep: set ZWORD_HIR_STATS_STORE, _BINARY and _SWEEP"]
fn hir_statistics_for_a_stored_sweep() {
    let variable = |name: &str| {
        std::env::var(name).unwrap_or_else(|_| panic!("set {name} to run this measurement"))
    };
    let store = variable("ZWORD_HIR_STATS_STORE");
    let binary = variable("ZWORD_HIR_STATS_BINARY");
    let sweep = variable("ZWORD_HIR_STATS_SWEEP");
    let root = Path::new(&store);

    let mut functions = 0usize;
    let mut instructions = 0usize;
    let mut fallbacks = 0usize;
    let (mut legacy_phis, mut native_phis) = (0usize, 0usize);
    let (mut legacy_definitions, mut native_definitions) = (0usize, 0usize);
    let (mut legacy_unknowns, mut native_unknowns) = (0usize, 0usize);
    let (mut legacy_ssa_bytes, mut native_ssa_bytes) = (0usize, 0usize);
    let (mut legacy_lines, mut native_lines) = (0usize, 0usize);
    let (mut legacy_time, mut native_time) = (Duration::ZERO, Duration::ZERO);
    let mut slowest = Duration::ZERO;
    let mut native_values = 0usize;
    let mut intrinsic_effects = 0usize;
    let mut work = 0u64;
    let mut most_work = 0u64;
    let mut most_variables = 0usize;
    let mut over_legacy_variable_cap = 0usize;
    let (mut compared, mut skipped) = (0usize, BTreeMap::<String, usize>::new());
    let mut unknown_phis = 0usize;
    let mut phis_by_variable = BTreeMap::<String, usize>::new();
    let mut unknowns_by_variable = BTreeMap::<String, usize>::new();
    let mut statuses = BTreeMap::<String, usize>::new();
    let mut offset = 0;
    loop {
        let page = crate::sweep::read_sweep_page(root, &binary, &sweep, offset, 128).unwrap();
        for entry in &page.entries {
            let Some(result) = &entry.result else {
                continue;
            };
            let Some(graph_id) = &result.graph_artifact_id else {
                continue;
            };
            let (graph, _) = crate::store::load_function_graph(
                root,
                &binary,
                result.address,
                Some(graph_id),
                65_536,
                4_096,
            )
            .unwrap();
            let ir = lift_function_for_schema(&graph, IR_SCHEMA_VERSION);
            functions += 1;
            instructions += ir
                .blocks
                .iter()
                .map(|block| block.instructions.len())
                .sum::<usize>();

            let (elapsed, legacy) = best_of(5, || build_ssa(&ir));
            legacy_time += elapsed;
            legacy_phis += legacy
                .blocks
                .iter()
                .map(|block| block.phis.len())
                .sum::<usize>();
            legacy_definitions += legacy.definitions.len();
            legacy_unknowns += legacy
                .definitions
                .iter()
                .filter(|definition| matches!(definition.origin, DefinitionOrigin::Unknown { .. }))
                .count();
            legacy_ssa_bytes += serde_json::to_vec(&legacy).unwrap().len();
            legacy_lines += render(&ir, &legacy).lines.len();

            let options = BuildOptions::default();
            let (elapsed, built) = best_of(5, || ssa_build::build(&ir, &options));
            native_time += elapsed;
            slowest = slowest.max(elapsed);
            let output = native(
                ir.clone(),
                None,
                profile::native(),
                &options,
                &crate::decompile::calls::NoCallees,
            );
            *statuses
                .entry(format!("{:?}", output.decompilation.status))
                .or_default() += 1;
            let build = match built {
                Ok(build) => build,
                Err(error) => {
                    fallbacks += 1;
                    eprintln!("{:#x}: fallback {error:?}", result.address);
                    assert!(output.fallback.is_some());
                    continue;
                }
            };
            assert!(output.fallback.is_none());
            let function = &build.function;
            function
                .validate()
                .unwrap_or_else(|error| panic!("{:#x}: {error}", result.address));
            for (id, value) in function.values.iter().enumerate() {
                if matches!(value.op, Op::Unknown { .. }) {
                    assert!(
                        value.uses > 0,
                        "{:#x}: unknown v{id} unused",
                        result.address
                    );
                }
            }
            // Phis that merge nothing but unknown values, directly or
            // through other such phis: the greatest fixed point.
            let mut only_unknown: Vec<bool> = function
                .values
                .iter()
                .map(|value| matches!(value.op, Op::Unknown { .. } | Op::Phi { .. }))
                .collect();
            loop {
                let mut changed = false;
                for (id, value) in function.values.iter().enumerate() {
                    if let Op::Phi { inputs, .. } = &value.op
                        && only_unknown[id]
                        && inputs
                            .iter()
                            .any(|&(_, input)| !only_unknown[input as usize])
                    {
                        only_unknown[id] = false;
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
            for (id, value) in function.values.iter().enumerate() {
                if let Op::Phi { var, .. } = &value.op {
                    *phis_by_variable.entry(function.var_name(*var)).or_default() += 1;
                    if only_unknown[id] {
                        unknown_phis += 1;
                    }
                }
                if let Op::Unknown { var, .. } = &value.op {
                    *unknowns_by_variable
                        .entry(function.var_name(*var))
                        .or_default() += 1;
                }
            }
            native_phis += build.stats.phis;
            native_definitions += build.stats.definitions();
            native_unknowns += build.stats.unknowns;
            native_values += build.stats.values;
            intrinsic_effects += build.stats.intrinsic_effects;
            work += build.stats.work;
            most_work = most_work.max(build.stats.work);
            most_variables = most_variables.max(build.stats.variables);
            over_legacy_variable_cap += usize::from(build.stats.variables > 128);
            let SsaDocument::Pruned(document) = &output.ssa else {
                panic!("expected pruned SSA");
            };
            native_ssa_bytes += serde_json::to_vec(document.as_ref()).unwrap().len();
            native_lines += output.decompilation.lines.len();

            for seed in 1..3 {
                let expected = match eval::run_ir(&ir, seed, 64) {
                    Ok(trace) => trace,
                    Err(eval::Unmodeled(what)) => {
                        *skipped.entry(what).or_default() += 1;
                        continue;
                    }
                };
                let actual = match eval::run_hir(function, seed, 64) {
                    Ok(trace) => trace,
                    Err(HirError::Unmodeled(eval::Unmodeled(what))) => {
                        *skipped.entry(what).or_default() += 1;
                        continue;
                    }
                    Err(HirError::Invalid(what)) => panic!("{:#x}: {what}", result.address),
                };
                eval::check_refines(&expected, &actual).unwrap_or_else(|error| {
                    panic!(
                        "{:#x}, seed {seed}: {error}\n{}",
                        result.address,
                        output.decompilation.text()
                    )
                });
                compared += 1;
            }
        }
        match page.next_offset {
            Some(next) => offset = next,
            None => break,
        }
    }
    let ratio = |part: usize, whole: usize| 100.0 * part as f64 / whole.max(1) as f64;
    let per_function = |total: Duration| total.as_secs_f64() * 1e6 / functions.max(1) as f64;
    println!("functions {functions}, instructions {instructions}");
    println!(
        "phis: legacy {legacy_phis}, pruned {native_phis} ({:.2}%)",
        ratio(native_phis, legacy_phis)
    );
    println!(
        "definitions: legacy {legacy_definitions}, pruned {native_definitions} ({:.2}%)",
        ratio(native_definitions, legacy_definitions)
    );
    println!(
        "unknown definitions: legacy {legacy_unknowns}, pruned {native_unknowns} ({:.2}%)",
        ratio(native_unknowns, legacy_unknowns)
    );
    println!("HIR values {native_values}, effects kept as intrinsics {intrinsic_effects}");
    println!("phis that merge only unknown values: {unknown_phis}");
    println!("phis by variable: {phis_by_variable:?}");
    println!("unknowns by variable: {unknowns_by_variable:?}");
    println!(
        "SSA document JSON bytes: legacy {legacy_ssa_bytes}, pruned {native_ssa_bytes} ({:.2}%)",
        ratio(native_ssa_bytes, legacy_ssa_bytes)
    );
    println!("listing lines: legacy {legacy_lines}, flat HIR listing {native_lines}");
    println!(
        "SSA build, best of 5 per function: legacy {:.1} us/function, pruned {:.1} us/function, slowest pruned {:.1} us",
        per_function(legacy_time),
        per_function(native_time),
        slowest.as_secs_f64() * 1e6
    );
    println!(
        "work units: total {work}, largest function {most_work} of {} allowed",
        crate::decompile::limits::WORK_BUDGET
    );
    println!(
        "functions falling back at a cap: {fallbacks}; most variables in one function \
         {most_variables}; functions over the legacy 128-variable cap {over_legacy_variable_cap}"
    );
    println!("native decompilation status: {statuses:?}");
    println!("evaluator: {compared} traces compared, skipped {skipped:?}");
}

fn cc_name(cc: hir::CondCode) -> String {
    match cc {
        hir::CondCode::X86(code) => code.name().to_owned(),
        hir::CondCode::Aarch64(code) => format!("a64:{code}"),
        hir::CondCode::Arm32(code) => format!("arm:{code}"),
    }
}

/// What simplification and condition recovery do to every function of a
/// stored sweep: value counts before and after, the share of surviving
/// values that are flag tuples, and how each conditional branch is stated.
#[test]
#[ignore = "measures a real stored sweep: set ZWORD_HIR_STATS_STORE, _BINARY and _SWEEP"]
fn simplification_statistics_for_a_stored_sweep() {
    use crate::decompile::conditions::{self, FlagSource, Shape};
    use crate::decompile::hir::{Class, Elimination, Fate, Terminator};
    use crate::decompile::{rules, simplify};

    let variable = |name: &str| {
        std::env::var(name).unwrap_or_else(|_| panic!("set {name} to run this measurement"))
    };
    let store = variable("ZWORD_HIR_STATS_STORE");
    let binary = variable("ZWORD_HIR_STATS_BINARY");
    let sweep = variable("ZWORD_HIR_STATS_SWEEP");
    let root = Path::new(&store);

    let placed = |function: &hir::Function| -> usize {
        function
            .blocks
            .iter()
            .map(|block| block.phis.len() + block.body.len())
            .sum()
    };
    let flag_values = |function: &hir::Function| -> (usize, usize) {
        let mut tuples = 0;
        let mut rules = 0;
        for block in &function.blocks {
            for &id in block.phis.iter().chain(&block.body) {
                let value = function.value(id);
                tuples += usize::from(value.class == Class::Flags);
                rules += usize::from(matches!(value.op, Op::Flags { .. }));
            }
        }
        (tuples, rules)
    };
    let branches = |function: &hir::Function| -> Vec<u32> {
        function
            .blocks
            .iter()
            .filter_map(|block| match &block.term {
                Terminator::Branch { cond, .. } => Some(*cond),
                _ => None,
            })
            .collect()
    };

    let (mut functions, mut instructions, mut fallbacks) = (0usize, 0usize, 0usize);
    let (mut values_before, mut values_after) = (0usize, 0usize);
    let (mut placed_before, mut placed_after) = (0usize, 0usize);
    let (mut flags_before, mut flags_after) = ((0usize, 0usize), (0usize, 0usize));
    let (mut phis_before, mut phis_after) = (0usize, 0usize);
    let (mut unknowns_before, mut unknowns_after) = (0usize, 0usize);
    let (mut lines_before, mut lines_after, mut lines_legacy) = (0usize, 0usize, 0usize);
    let (mut bytes_before, mut bytes_after) = (0usize, 0usize);
    let (mut branches_before, mut branches_after) = (0usize, 0usize);
    let (mut relational_before, mut relational_after) = (0usize, 0usize);
    let mut residual = BTreeMap::<String, usize>::new();
    let mut fired = vec![0u64; rules::RULE_ID_LIMIT];
    let (mut folded, mut removed_blocks) = (0u32, 0u32);
    let mut eliminated = BTreeMap::<&str, usize>::new();
    let mut limits = 0usize;
    let mut statuses = BTreeMap::<String, (usize, usize)>::new();
    let (mut build_time, mut simplify_time) = (Duration::ZERO, Duration::ZERO);
    let mut slowest = Duration::ZERO;
    let (mut work, mut most_work) = (0u64, 0u64);
    let mut most_work_at = (0u64, 0usize, 0usize);
    let (mut rounds, mut most_rounds) = (0u64, 0u32);
    let (mut compared, mut skipped) = (0usize, BTreeMap::<String, usize>::new());
    let mut per_function_ratio: Vec<f64> = Vec::new();
    let mut with_folds: Vec<(usize, u64)> = Vec::new();
    let mut offset = 0;
    loop {
        let page = crate::sweep::read_sweep_page(root, &binary, &sweep, offset, 128).unwrap();
        for entry in &page.entries {
            let Some(result) = &entry.result else {
                continue;
            };
            let Some(graph_id) = &result.graph_artifact_id else {
                continue;
            };
            let (graph, _) = crate::store::load_function_graph(
                root,
                &binary,
                result.address,
                Some(graph_id),
                65_536,
                4_096,
            )
            .unwrap();
            let ir = lift_function_for_schema(&graph, IR_SCHEMA_VERSION);
            functions += 1;
            instructions += ir
                .blocks
                .iter()
                .map(|block| block.instructions.len())
                .sum::<usize>();
            let options = BuildOptions::default();
            let (elapsed, built) = best_of(3, || ssa_build::build(&ir, &options));
            build_time += elapsed;
            let Ok(build) = built else {
                fallbacks += 1;
                continue;
            };
            let before = build.function;
            let simplify_options = simplify::Options {
                work_budget: options.work_budget - build.stats.work,
                ..simplify::Options::default()
            };
            // Cloning the function is part of the measured time. It is
            // small beside the pass and paid by every function alike.
            let (elapsed, (after, stats)) = best_of(3, || {
                let mut after = before.clone();
                let stats = simplify::run(&mut after, &simplify_options);
                (after, stats)
            });
            simplify_time += elapsed;
            slowest = slowest.max(elapsed);
            after
                .validate()
                .unwrap_or_else(|error| panic!("{:#x}: {error}", result.address));
            limits += usize::from(stats.limit.is_some());
            work += stats.work;
            if stats.work > most_work {
                most_work = stats.work;
                most_work_at = (result.address, before.values.len(), before.blocks.len());
            }
            rounds += u64::from(stats.rounds);
            most_rounds = most_rounds.max(stats.rounds);
            values_before += before.values.len();
            values_after += after.values.len();
            let (function_before, function_after) = (placed(&before), placed(&after));
            placed_before += function_before;
            placed_after += function_after;
            if function_before > 0 {
                per_function_ratio.push(function_after as f64 / function_before as f64);
            }
            let (tuples, rule_tuples) = flag_values(&before);
            flags_before = (flags_before.0 + tuples, flags_before.1 + rule_tuples);
            let (tuples, rule_tuples) = flag_values(&after);
            flags_after = (flags_after.0 + tuples, flags_after.1 + rule_tuples);
            phis_before += before.phi_count();
            phis_after += after.phi_count();
            unknowns_before += before.unknown_count();
            unknowns_after += after.unknown_count();
            folded += stats.folded_branches;
            removed_blocks += stats.removed_blocks;
            if stats.folded_branches > 0 {
                with_folds.push((before.values.len(), result.address));
            }
            for (id, count) in stats.fired.iter().enumerate() {
                fired[id] += count;
            }
            for insn in &after.insns {
                if let Fate::Eliminated { reason } = insn.fate {
                    *eliminated
                        .entry(match reason {
                            Elimination::Dead => "dead",
                            Elimination::Forwarded => "forwarded",
                            Elimination::NeverExecuted => "never_executed",
                            Elimination::Unobserved => "unobserved",
                            Elimination::Structured => "structured",
                            Elimination::OutputLimit => "output_limit",
                        })
                        .or_default() += 1;
                }
            }
            statuses
                .entry(format!("{:?}", before.status))
                .or_default()
                .0 += 1;
            statuses.entry(format!("{:?}", after.status)).or_default().1 += 1;

            for cond in branches(&before) {
                branches_before += 1;
                relational_before +=
                    usize::from(conditions::shape(&before, cond) == Shape::Relational);
            }
            for cond in branches(&after) {
                branches_after += 1;
                let key = match conditions::shape(&after, cond) {
                    Shape::Relational => {
                        relational_after += 1;
                        continue;
                    }
                    Shape::Flags { source, cc } => {
                        let source = match source {
                            FlagSource::Rule(rule) => format!("{rule:?}"),
                            other => format!("<{other:?}>").to_ascii_lowercase(),
                        };
                        format!("{source} / {}", cc_name(cc))
                    }
                    Shape::Bit => {
                        let text = format!("{:?}", after.value(cond).op);
                        let end = text
                            .find(|c: char| !c.is_ascii_alphanumeric())
                            .unwrap_or(text.len());
                        format!("<bit: {}>", &text[..end])
                    }
                };
                *residual.entry(key).or_default() += 1;
            }

            let profile = profile::native();
            let listing_before = listing::render(&ir, &before, profile);
            let listing_after = listing::render(&ir, &after, profile);
            // ZWORD_HIR_STATS_PRINT=<hex entry> prints one function.
            if std::env::var("ZWORD_HIR_STATS_PRINT")
                .ok()
                .and_then(|text| u64::from_str_radix(text.trim_start_matches("0x"), 16).ok())
                == Some(result.address)
            {
                println!(
                    "as built:
{}
simplified:
{}",
                    listing_before.text(),
                    listing_after.text()
                );
            }
            lines_before += listing_before.lines.len();
            lines_after += listing_after.lines.len();
            lines_legacy += render(&ir, &build_ssa(&ir)).lines.len();
            bytes_before += serde_json::to_vec(&before).unwrap().len();
            bytes_after += serde_json::to_vec(&after).unwrap().len();

            for seed in 1..3 {
                let expected = match eval::run_hir(&before, seed, 64) {
                    Ok(trace) => trace,
                    Err(HirError::Unmodeled(eval::Unmodeled(what))) => {
                        *skipped.entry(what).or_default() += 1;
                        continue;
                    }
                    Err(HirError::Invalid(what)) => panic!("{:#x}: {what}", result.address),
                };
                let actual = eval::run_hir(&after, seed, 64).unwrap_or_else(|error| {
                    panic!(
                        "{:#x}, seed {seed}: {error:?}\n{}",
                        result.address,
                        listing_after.text()
                    )
                });
                eval::check_refines_hir(&expected, &actual).unwrap_or_else(|error| {
                    panic!(
                        "{:#x}, seed {seed}: {error}\nbefore:\n{}\nafter:\n{}",
                        result.address,
                        listing_before.text(),
                        listing_after.text()
                    )
                });
                compared += 1;
            }
        }
        match page.next_offset {
            Some(next) => offset = next,
            None => break,
        }
    }
    let ratio = |part: usize, whole: usize| 100.0 * part as f64 / whole.max(1) as f64;
    let per_function = |total: Duration| total.as_secs_f64() * 1e6 / functions.max(1) as f64;
    per_function_ratio.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = per_function_ratio
        .get(per_function_ratio.len() / 2)
        .copied()
        .unwrap_or(0.0);
    println!("functions {functions}, instructions {instructions}, build fallbacks {fallbacks}");
    println!(
        "HIR values (arena): before {values_before}, after {values_after} ({:.2}%)",
        ratio(values_after, values_before)
    );
    println!(
        "HIR values listed in blocks: before {placed_before}, after {placed_after} ({:.2}%); \
         median per function {:.2}%",
        ratio(placed_after, placed_before),
        100.0 * median
    );
    println!(
        "flag-class values among listed values: before {} ({:.2}%), after {} ({:.2}%)",
        flags_before.0,
        ratio(flags_before.0, placed_before),
        flags_after.0,
        ratio(flags_after.0, placed_after)
    );
    println!(
        "flag-rule tuples among listed values: before {} ({:.2}%), after {} ({:.2}%)",
        flags_before.1,
        ratio(flags_before.1, placed_before),
        flags_after.1,
        ratio(flags_after.1, placed_after)
    );
    println!("phis: before {phis_before}, after {phis_after}");
    println!("unknown values: before {unknowns_before}, after {unknowns_after}");
    println!(
        "conditional branches: before {branches_before}, after {branches_after}; \
         folded {folded}, blocks removed {removed_blocks}"
    );
    println!(
        "branches stated as relations: before {relational_before} ({:.2}%), after \
         {relational_after} ({:.2}%)",
        ratio(relational_before, branches_before),
        ratio(relational_after, branches_after)
    );
    let mut residual: Vec<(String, usize)> = residual.into_iter().collect();
    residual.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    println!("residual conditions by (flag source, condition code):");
    for (key, count) in &residual {
        println!("  {count:>6}  {key}");
    }
    println!("rules fired:");
    let mut fired: Vec<(u64, &str)> = fired
        .iter()
        .enumerate()
        .filter(|(_, count)| **count > 0)
        .map(|(id, count)| (*count, rules::rule_name(id as u16)))
        .collect();
    fired.sort_by(|a, b| b.cmp(a));
    for (count, name) in &fired {
        println!("  {count:>7}  {name}");
    }
    println!("instructions recorded as eliminated: {eliminated:?}");
    with_folds.sort_unstable();
    println!(
        "functions with a folded branch: {}; the smallest: {:x?}",
        with_folds.len(),
        with_folds
            .iter()
            .take(8)
            .map(|&(_, address)| address)
            .collect::<Vec<_>>()
    );
    println!("functions stopped at a resource cap: {limits}");
    println!("status (before, after): {statuses:?}");
    println!(
        "listing lines: legacy {lines_legacy}, HIR as built {lines_before}, simplified \
         {lines_after} ({:.2}% of legacy)",
        ratio(lines_after, lines_legacy)
    );
    println!(
        "function JSON bytes: as built {bytes_before}, simplified {bytes_after} ({:.2}%)",
        ratio(bytes_after, bytes_before)
    );
    println!(
        "time, best of 3 per function: build {:.1} us/function, simplify {:.1} us/function, \
         slowest simplify {:.1} us",
        per_function(build_time),
        per_function(simplify_time),
        slowest.as_secs_f64() * 1e6
    );
    println!(
        "simplify work units: total {work}, largest function {most_work} (at {:#x}: {} values \
         in {} blocks); rounds total {rounds}, most {most_rounds}",
        most_work_at.0, most_work_at.1, most_work_at.2
    );
    println!("evaluator: {compared} traces compared before/after, skipped {skipped:?}");
}

/// The emitter on every function of a stored sweep: the emitted tree is
/// run against the IR on two seeds, every instruction must be cited or
/// have a recorded fate, and the shape of the output is counted.
#[test]
#[ignore = "measures a real stored sweep: set ZWORD_HIR_STATS_STORE, _BINARY and _SWEEP"]
fn emitter_statistics_for_a_stored_sweep() {
    use crate::decompile::DecompilationStatus;
    use crate::decompile::calls::CalleeKind;

    let variable = |name: &str| {
        std::env::var(name).unwrap_or_else(|_| panic!("set {name} to run this measurement"))
    };
    let store = variable("ZWORD_HIR_STATS_STORE");
    let binary = variable("ZWORD_HIR_STATS_BINARY");
    let sweep = variable("ZWORD_HIR_STATS_SWEEP");
    let root = Path::new(&store);
    let context = Context::for_profile(profile::native());

    let (mut functions, mut fallbacks) = (0usize, 0usize);
    let (mut compared, mut skipped) = (0usize, BTreeMap::<String, usize>::new());
    let mut failures: Vec<String> = Vec::new();
    let mut statuses = BTreeMap::<String, usize>::new();
    let (mut zero, mut under) = (0usize, 0usize);
    let (mut lines, mut tokens) = (0usize, 0usize);
    let (mut no_goto, mut gotos, mut ifs, mut loops, mut repeated) =
        (0usize, 0u64, 0u64, 0u64, 0u64);
    let (mut calls, mut named, mut import, mut with_arguments, mut tail) = (0usize, 0, 0, 0, 0);
    let (mut hidden, mut live_unknowns) = (0usize, 0u64);
    let mut fates = BTreeMap::<u8, usize>::new();
    let mut emit_time = Duration::ZERO;
    // ZWORD_HIR_STATS_DUMP=<path> writes every function's text as one JSON
    // object per line, for the quality parser of the comparison gate.
    let mut dump = std::env::var("ZWORD_HIR_STATS_DUMP")
        .ok()
        .map(|path| std::io::BufWriter::new(std::fs::File::create(path).unwrap()));
    let mut offset = 0;
    loop {
        let page = crate::sweep::read_sweep_page(root, &binary, &sweep, offset, 128).unwrap();
        for entry in &page.entries {
            let Some(result) = &entry.result else {
                continue;
            };
            let Some(graph_id) = &result.graph_artifact_id else {
                continue;
            };
            let (graph, _) = crate::store::load_function_graph(
                root,
                &binary,
                result.address,
                Some(graph_id),
                65_536,
                4_096,
            )
            .unwrap();
            functions += 1;
            let started = Instant::now();
            let output = run(&graph, &context);
            emit_time += started.elapsed();
            if let Some(dump) = dump.as_mut() {
                use std::io::Write as _;
                let row = serde_json::json!({
                    "address": format!("{:#x}", result.address),
                    "instruction_count": output.decompilation.coverage.recorded_instructions,
                    "blocks": output.ir.blocks.len(),
                    "status": format!("{:?}", output.decompilation.status),
                    "lines": output
                        .decompilation
                        .lines
                        .iter()
                        .map(|line| line.text.as_str())
                        .collect::<Vec<_>>(),
                });
                writeln!(dump, "{row}").unwrap();
            }
            // ZWORD_HIR_STATS_PRINT=<hex entry> prints one function.
            if std::env::var("ZWORD_HIR_STATS_PRINT")
                .ok()
                .and_then(|text| u64::from_str_radix(text.trim_start_matches("0x"), 16).ok())
                == Some(result.address)
            {
                println!("{}", output.decompilation.text());
                if let Some(function) = output.ssa.hir() {
                    println!(
                        "simplified HIR:
{}",
                        listing::render(&output.ir, function, output.profile).text()
                    );
                }
            }
            *statuses
                .entry(format!("{:?}", output.decompilation.status))
                .or_default() += 1;
            let (Some(emitted), Some(function), Some(provenance)) =
                (&output.emitted, output.ssa.hir(), &output.provenance)
            else {
                fallbacks += 1;
                continue;
            };
            if let Some(address) = provenance.uncited(&output.decompilation.lines) {
                failures.push(format!(
                    "{:#x}: instruction {address:#x} is neither cited nor recorded",
                    result.address
                ));
            }
            for &(_, _, fate) in &provenance.instructions {
                *fates.entry(fate).or_default() += 1;
            }
            let confidence = output.decompilation.confidence.as_ref().unwrap();
            if output.decompilation.status == DecompilationStatus::Complete {
                if confidence.abi_assumed_calls + confidence.alias_assumptions == 0 {
                    zero += 1;
                } else {
                    under += 1;
                }
            }
            lines += output.decompilation.lines.len();
            tokens += emitted.stats.tokens as usize;
            let tree = emitted.stats.tree;
            no_goto += usize::from(tree.gotos == 0);
            gotos += u64::from(tree.gotos);
            ifs += u64::from(tree.ifs);
            loops += u64::from(tree.loops);
            repeated += u64::from(tree.repeated_returns);
            hidden += emitted.tree.hidden_saves.len();
            live_unknowns += u64::from(emitted.stats.live_unknowns);
            for call in &emitted.calls.calls {
                calls += 1;
                named += usize::from(matches!(call.kind, CalleeKind::Import | CalleeKind::Symbol));
                import += usize::from(call.kind == CalleeKind::Import);
                with_arguments += usize::from(!call.args.is_empty());
                tail += usize::from(call.tail);
            }
            for seed in 1..3 {
                let expected = match eval::run_ir(&output.ir, seed, 64) {
                    Ok(trace) => trace,
                    Err(eval::Unmodeled(what)) => {
                        *skipped.entry(what).or_default() += 1;
                        continue;
                    }
                };
                let actual =
                    match eval::run_tree(function, &emitted.tree, &emitted.calls, seed, 200_000) {
                        Ok(trace) => trace,
                        Err(HirError::Unmodeled(eval::Unmodeled(what))) => {
                            *skipped.entry(what).or_default() += 1;
                            continue;
                        }
                        Err(HirError::Invalid(what)) => {
                            failures.push(format!("{:#x} seed {seed}: {what}", result.address));
                            continue;
                        }
                    };
                match eval::check_refines_tree(&expected, &actual) {
                    Ok(()) => compared += 1,
                    Err(error) => {
                        let error: String = error.chars().take(400).collect();
                        failures.push(format!("{:#x} seed {seed}: {error}", result.address));
                    }
                }
            }
        }
        match page.next_offset {
            Some(next) => offset = next,
            None => break,
        }
    }
    println!("functions {functions}, emitter fallbacks {fallbacks}");
    println!(
        "status {statuses:?}; complete with zero assumptions {zero}, under assumptions {under}"
    );
    println!("lines {lines}, tokens {tokens}");
    println!(
        "without goto {no_goto}; gotos {gotos}, ifs {ifs}, loops {loops}, repeated returns {repeated}"
    );
    println!(
        "calls {calls}: named {named} (import {import}), with arguments {with_arguments}, tail {tail}"
    );
    println!("hidden register saves {hidden}, unknown values read {live_unknowns}");
    println!("instruction fates by code {fates:?}");
    println!(
        "traces compared {compared}, skipped {skipped:?}, pipeline time {emit_time:?} for all functions"
    );
    for failure in failures.iter().take(20) {
        println!("FAILURE {failure}");
    }
    assert!(failures.is_empty(), "{} failures", failures.len());
}

/// Only calls lifted under an assumed convention may leave the IR inexact
/// without making the function partial, and only when nothing but the
/// target check of an authenticated call precedes the call. A Go stack
/// growth call is such a call; an instruction with any other effect in
/// front of the call is a real gap, whatever the convention.
#[test]
fn only_a_bare_assumed_call_leaves_the_function_exact() {
    use crate::analysis::{AnalysisStatus, BoundaryConfidence};
    use crate::ir::{ControlTarget, InstructionIr, IrBlock};
    let function = |convention: CallConvention, before: Vec<Effect>| {
        let mut effects = before;
        effects.push(Effect::AbiCall {
            target: ControlTarget::Direct { address: 0x2000 },
            convention,
            link_address: None,
            go_evidence: None,
        });
        FunctionIr {
            delphi: None,
            x87: None,
            x87_numbers: Vec::new(),
            float_args: 0,
            result_read: false,
            schema_version: IR_SCHEMA_VERSION,
            source_schema_version: 2,
            entry: 0x1000,
            status: AnalysisStatus::Complete,
            boundary_confidence: BoundaryConfidence::Unknown,
            blocks: vec![IrBlock {
                start: 0x1000,
                successors: Vec::new(),
                instructions: vec![InstructionIr {
                    address: 0x1000,
                    size: 5,
                    bytes: "e8fb0f0000".into(),
                    status: LiftStatus::Partial,
                    effects,
                    pe_import: None,
                }],
            }],
            exact_count: 0,
            partial_count: 1,
            opaque_count: 0,
            lift_coverage: Vec::new(),
        }
    };
    let side = GraphSideInfo::default();
    let gap = || {
        vec![Effect::Opaque {
            reason: "unmodeled".to_owned(),
        }]
    };
    for convention in [
        CallConvention::SysvAmd64,
        CallConvention::GoInternalAmd64,
        CallConvention::GoMorestackAmd64,
        CallConvention::GoWriteBarrierArm64,
    ] {
        assert!(
            only_assumed_calls_are_inexact(&function(convention, Vec::new()), Some(&side)),
            "{convention:?}"
        );
        assert!(
            !only_assumed_calls_are_inexact(&function(convention, gap()), Some(&side)),
            "{convention:?} after an unmodeled effect"
        );
    }
    // A convention with no result register is not an assumed call.
    assert!(!only_assumed_calls_are_inexact(
        &function(CallConvention::GoUnresolved, Vec::new()),
        Some(&side)
    ));
}

#[test]
fn a_pointer_converted_to_an_integer_leaves_the_mask() {
    let registers = ["rdi", "rsi", "rdx"];
    let kept = |text: &str| super::without_cast_pointers(text.lines(), &registers, 0x0307);
    for (text, mask) in [
        ("return (uint64_t)rdi;", 0x0206),
        ("f((uint32_t)rsi, (int64_t)rdx);", 0x0101),
        ("x = (a + 1) * (uint64_t)(uint32_t)rsi", 0x0105),
        ("(uint64_t)rdi", 0x0206),
        // No conversion of the value itself.
        ("f(rdi, (uint8_t *)rsi, *(uint64_t*)(rdx));", 0x0307),
        (
            "(uint32_t)rdi[1] + (int32_t)rsi->field_1c + (int8_t)rdx.x",
            0x0307,
        ),
        ("(uint64_t)rdi_1 + (uint64_t)\nrsi", 0x0307),
    ] {
        assert_eq!(kept(text), mask, "{text}");
    }
}
