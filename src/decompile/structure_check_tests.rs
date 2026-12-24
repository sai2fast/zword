//! Tests of the check of the printed text: it passes the emitter's output
//! on fixtures and random programs, and it fails text whose control
//! structure is changed by hand.

use super::*;
use crate::decompile::emit::tests::{run as emit_run, side, text};
use crate::decompile::ssa_build::tests::{
    block, branch, compare, constant, function, legacy_fixtures, read, shaped_fixtures, write,
};
use crate::ir::{BinaryOp, Effect, Value};

fn passed(name: &str, ir: &FunctionIr, output: &Output) -> usize {
    match check(ir, output, 1..9) {
        TextCheck::Passed { compared } => compared,
        TextCheck::Skipped(_) => 0,
        TextCheck::Failed(error) => panic!("{name}: {error}\n{}", text(output)),
    }
}

#[test]
fn the_text_of_every_fixture_runs_as_its_ir_does() {
    let mut compared = 0;
    let mut functions = 0;
    let mut fixtures: Vec<(String, FunctionIr)> = legacy_fixtures();
    fixtures.extend(shaped_fixtures());
    for (name, ir) in &fixtures {
        for image in [
            None,
            Some(side("pe", "x86_64")),
            Some(side("elf", "x86_64")),
        ] {
            let output = emit_run(ir, image);
            functions += 1;
            compared += passed(name, ir, &output);
        }
    }
    // The switch fixtures, whose cases fall into one another.
    use crate::decompile::switch::tests::{
        defaulted_dispatch, evidence, joined_dispatch, looped_dispatch, pe_side, table_dispatch,
        table_side,
    };
    for (name, ir, image) in [
        ("table_dispatch", table_dispatch(), table_side()),
        (
            "looped_dispatch",
            looped_dispatch(),
            pe_side(0x14, evidence(&[0x20, 0x30])),
        ),
        (
            "defaulted_dispatch",
            defaulted_dispatch(),
            pe_side(3, evidence(&[0x10, 0x100, 0x20])),
        ),
        (
            "joined_dispatch with a join variable",
            joined_dispatch(true).0,
            pe_side(joined_dispatch(true).1, evidence(&[0x10, 0x20])),
        ),
        (
            "joined_dispatch without",
            joined_dispatch(false).0,
            pe_side(joined_dispatch(false).1, evidence(&[0x10, 0x20])),
        ),
    ] {
        let output = emit_run(&ir, Some(image));
        assert!(text(&output).contains("switch ("), "{name}");
        let checked = passed(name, &ir, &output);
        assert_eq!(checked, 8, "{name}: every seed is compared");
        compared += checked;
        functions += 1;
    }
    assert_eq!(functions, 89);
    assert!(
        compared >= 400,
        "only {compared} runs of the text were compared"
    );
}

#[test]
fn the_text_of_random_programs_runs_as_their_ir_does() {
    use crate::decompile::dom::tests::Rng;
    use crate::decompile::ssa_build::tests::Generator;

    let mut generator = Generator {
        rng: Rng(0x7e47_c4ec),
    };
    let (mut compared, mut skipped) = (0, 0);
    for round in 0..400 {
        let ir = generator.function();
        let image = if round % 2 == 0 { "pe" } else { "elf" };
        let output = emit_run(&ir, Some(side(image, "x86_64")));
        let name = format!("random program {round}");
        match check(&ir, &output, 1..7) {
            TextCheck::Passed { compared: count } => compared += count,
            TextCheck::Skipped(_) => skipped += 1,
            TextCheck::Failed(error) => panic!("{name}: {error}\n{}", text(&output)),
        }
    }
    eprintln!("text runs compared {compared}, functions skipped {skipped}");
    assert!(
        compared >= 1_500,
        "only {compared} runs of the text were compared"
    );
}

fn masked(root: &str, mask: u64) -> Effect {
    write(
        root,
        Value::Binary {
            op: BinaryOp::And,
            left: Box::new(read(root)),
            right: Box::new(constant(mask)),
            bits: 64,
        },
    )
}

/// `rcx &= 7; rdx &= 7; if (rcx < 4 || rdx < 4) return 1; return 2;`
fn two_tests() -> FunctionIr {
    function(vec![
        block(
            0,
            &[0x20, 4],
            vec![
                masked("rcx", 7),
                masked("rdx", 7),
                compare(read("rcx"), constant(4)),
                branch(0x20, Some("b")),
            ],
        ),
        block(
            4,
            &[0x20, 6],
            vec![compare(read("rdx"), constant(4)), branch(0x20, Some("b"))],
        ),
        block(
            6,
            &[],
            vec![
                write("rax", constant(2)),
                Effect::Return { stack_pop_bytes: 0 },
            ],
        ),
        block(
            0x20,
            &[],
            vec![
                write("rax", constant(1)),
                Effect::Return { stack_pop_bytes: 0 },
            ],
        ),
    ])
}

/// The program of `recorded` with `from` replaced by `to` on the first line
/// holding it, run on seeds 1 to 16 against the IR: the first error.
fn mutated(ir: &FunctionIr, output: &Output, from: &str, to: &str) -> Option<String> {
    let emitted = output.emitted.as_ref().unwrap();
    let function = output.ssa.hir().unwrap();
    let (_, mut recorded) = emit_text::emit_recorded(
        &output.ir,
        function,
        &emitted.calls,
        &emitted.summary,
        output.profile,
        &[],
        Budget::new(CHECK_BUDGET),
        emitted.types.as_ref(),
    )
    .unwrap();
    let line = recorded
        .lines
        .iter()
        .position(|line| line.text.contains(from))
        .expect("the text to change");
    // Same length, so that the recorded byte ranges still hold.
    assert_eq!(from.len(), to.len());
    recorded.lines[line].text = recorded.lines[line].text.replacen(from, to, 1);
    let program = match parse(&recorded) {
        Ok(program) => program,
        Err(error) => return Some(error),
    };
    for seed in 1..17 {
        let expected = eval::run_ir(ir, seed, 16).unwrap();
        match run(function, output, &program, seed, 10_000) {
            Ok(actual) => {
                if let Err(error) = eval::check_refines_tree(&expected, &actual) {
                    return Some(error);
                }
            }
            Err(error) => return Some(error),
        }
    }
    None
}

#[test]
fn text_whose_logic_is_changed_by_hand_fails_the_check() {
    let ir = two_tests();
    let output = emit_run(&ir, Some(side("pe", "x86_64")));
    let printed = text(&output);
    assert!(printed.contains(" || "), "{printed}");
    assert_eq!(passed("two_tests", &ir, &output), 8);
    // `a && b` instead of `a || b`: rcx = 0, rdx = 5 returns 1 in the IR
    // and 2 in the changed text.
    assert!(mutated(&ir, &output, " || ", " && ").is_some(), "{printed}");
    // `!(a || b)`-like changes do not parse: an operator the text cannot
    // hold between conditions.
    assert!(mutated(&ir, &output, " || ", " |& ").is_some(), "{printed}");
}

#[test]
fn a_negated_condition_must_print_as_a_negation() {
    // By hand: `!` before the condition, bracketed or not, or the
    // comparison inverted at the same place.
    assert!(negation_of("x == 1", "x != 1", true));
    assert!(negation_of("a < b", "a >= b", true));
    assert!(negation_of("a <= b", "a > b", true));
    assert!(negation_of("(int32_t)a > 5", "(int32_t)a <= 5", true));
    assert!(negation_of("v3", "!v3", true));
    assert!(negation_of("a + b", "!(a + b)", true));
    assert!(!negation_of("a == b", "a == b", true));
    assert!(!negation_of("a < b", "a > b", true));
    assert!(!negation_of("a < b", "a <= b", true));
    assert!(!negation_of("a << b", "a >= b", true));
    assert!(!negation_of("x == 1", "!x == 1", true));
    // A floating-point comparison is false on a NaN either way round:
    // `!(a < b)` is not `a >= b` (IEEE 754-2008 5.11, C11 F.9.3), so only
    // `!` states its negation.
    assert!(!negation_of("a < b", "a >= b", false));
    assert!(negation_of("a < b", "!(a < b)", false));
}

/// Count the `goto` nodes of a tree by where they stand: outside any loop,
/// inside one, or to the header of a loop that encloses the innermost one.
fn classify_gotos(
    nodes: &[crate::decompile::emit::Node],
    loops: &mut Vec<BlockId>,
    kinds: &mut std::collections::BTreeMap<&'static str, u64>,
) {
    use crate::decompile::emit::Node;
    for node in nodes {
        match node {
            Node::Goto { target, .. } => {
                let kind = match loops.iter().rposition(|header| header == target) {
                    Some(index) if index + 1 < loops.len() => "goto_outer_header",
                    Some(_) => "goto_own_header",
                    None if loops.is_empty() => "goto_outside_loops",
                    None => "goto_inside_loop",
                };
                *kinds.entry(kind).or_default() += 1;
            }
            Node::If { then_, else_, .. } => {
                classify_gotos(then_, loops, kinds);
                classify_gotos(else_, loops, kinds);
            }
            Node::While {
                header,
                prelude,
                body,
                ..
            } => {
                classify_gotos(prelude, loops, kinds);
                loops.push(*header);
                classify_gotos(body, loops, kinds);
                loops.pop();
            }
            Node::Loop { header, body } => {
                loops.push(*header);
                classify_gotos(body, loops, kinds);
                loops.pop();
            }
            Node::DoWhile { latch, body, .. } => {
                let header = body.iter().find_map(|node| match node {
                    Node::Label(block) => Some(*block),
                    _ => None,
                });
                loops.push(header.unwrap_or(*latch));
                classify_gotos(body, loops, kinds);
                loops.pop();
            }
            Node::Switch { cases, default, .. } => {
                for case in cases {
                    classify_gotos(&case.body, loops, kinds);
                }
                if let Some(default) = default {
                    classify_gotos(default, loops, kinds);
                }
            }
            _ => {}
        }
    }
}

/// Measurement over real binaries, not run by default: for each binary in
/// `ZWORD_STRUCTURE_PATHS` (separated by `;`), discover its functions with
/// the default discovery limits, decompile each under the current profile,
/// and run both the tree (`eval::run_tree`) and the printed text against
/// the IR on seeds 1 to 3. Prints a JSON report, or writes it to
/// `ZWORD_STRUCTURE_OUT`; fails when any function fails either check.
///
/// `cargo test --release --lib structure_check_of_real_binaries -- --ignored --nocapture`
#[test]
#[ignore = "measurement over real binaries named in ZWORD_STRUCTURE_PATHS"]
fn structure_check_of_real_binaries() {
    use crate::analysis::{Limits, analyze_function};
    use crate::decompile::pipeline::{self, Context};
    use crate::discovery::{DiscoveryLimits, discover};
    use crate::image::Image;
    use std::collections::BTreeMap;

    let Ok(paths) = std::env::var("ZWORD_STRUCTURE_PATHS") else {
        return;
    };
    let limits = Limits {
        max_instructions: 8192,
        max_blocks: 2048,
    };
    let context = Context::current();
    let only = std::env::var("ZWORD_STRUCTURE_ONLY")
        .ok()
        .and_then(|value| u64::from_str_radix(value.trim_start_matches("0x"), 16).ok());
    let mut reports = Vec::new();
    let mut failures = Vec::new();
    for path in paths.split(';').filter(|path| !path.is_empty()) {
        let image = Image::open(std::path::Path::new(path)).expect("open image");
        let discovery = discover(&image, DiscoveryLimits::default());
        let mut counts: BTreeMap<&str, u64> = BTreeMap::new();
        let mut skips: BTreeMap<String, u64> = BTreeMap::new();
        for candidate in &discovery.candidates {
            if only.is_some_and(|only| only != candidate.address) {
                continue;
            }
            let Ok(graph) = analyze_function(&image, candidate.address, limits) else {
                *counts.entry("analysis_error").or_default() += 1;
                continue;
            };
            let output = pipeline::run(&graph, &context);
            if only.is_some() {
                eprintln!("{}", dump(&output));
                if let Some(emitted) = output.emitted.as_ref() {
                    eprintln!("{:#?}", emitted.tree.nodes);
                }
                if let Some(function) = output.ssa.hir() {
                    for (index, value) in function.values.iter().enumerate().take(64) {
                        eprintln!("value {index}: {:?}", value.op);
                    }
                }
            }
            *counts.entry("functions").or_default() += 1;
            let printed = output.decompilation.text();
            *counts.entry("jump_indirect_lines").or_default() +=
                printed.matches("__jump_indirect").count() as u64;
            *counts.entry("goto_lines").or_default() += printed.matches("goto ").count() as u64;
            *counts.entry("lines").or_default() += output.decompilation.lines.len() as u64;
            let Some(emitted) = output.emitted.as_ref() else {
                *counts.entry("not_emitted").or_default() += 1;
                continue;
            };
            let stats = emitted.stats.tree;
            *counts.entry("switches").or_default() += u64::from(stats.switches);
            let mut kinds = BTreeMap::new();
            classify_gotos(&emitted.tree.nodes, &mut Vec::new(), &mut kinds);
            for (kind, count) in kinds {
                *counts.entry(kind).or_default() += count;
            }
            *counts.entry("functions_with_goto").or_default() += u64::from(stats.gotos > 0);
            let function = output.ssa.hir().expect("native HIR");
            // The tree.
            let mut tree_compared = 0;
            for seed in 1..4 {
                let Ok(expected) =
                    eval::run_ir_with_image(&output.ir, seed, 16, &emitted.tree.image, false)
                else {
                    continue;
                };
                match eval::run_tree(function, &emitted.tree, &emitted.calls, seed, 100_000) {
                    Ok(actual) => {
                        if let Err(error) = eval::check_refines_tree(&expected, &actual) {
                            failures.push(format!(
                                "{path} 0x{:x} tree seed {seed}: {error}",
                                candidate.address
                            ));
                        } else {
                            tree_compared += 1;
                        }
                    }
                    Err(eval::HirError::Unmodeled(_)) => {}
                    Err(error) => failures.push(format!(
                        "{path} 0x{:x} tree seed {seed}: {error:?}",
                        candidate.address
                    )),
                }
            }
            *counts.entry("tree_traces_compared").or_default() += tree_compared;
            match check(&output.ir, &output, 1..4) {
                TextCheck::Passed { compared } => {
                    *counts.entry("text_functions_passed").or_default() += 1;
                    *counts.entry("text_traces_compared").or_default() += compared as u64;
                }
                TextCheck::Skipped(reason) => {
                    *counts.entry("text_functions_skipped").or_default() += 1;
                    let reason: String = reason
                        .chars()
                        .map(|c| if c.is_ascii_digit() { 'N' } else { c })
                        .collect();
                    *skips.entry(reason).or_default() += 1;
                }
                TextCheck::Failed(error) => {
                    *counts.entry("text_functions_failed").or_default() += 1;
                    failures.push(format!("{path} 0x{:x} text: {error}", candidate.address));
                }
            }
        }
        reports.push(serde_json::json!({
            "path": path,
            "candidates": discovery.candidates.len(),
            "counts": counts,
            "text_skip_reasons": skips,
        }));
    }
    let report = serde_json::json!({
        "reports": reports,
        "failures": failures.iter().take(200).collect::<Vec<_>>(),
        "failure_count": failures.len(),
    });
    let text = serde_json::to_string_pretty(&report).unwrap();
    match std::env::var("ZWORD_STRUCTURE_OUT") {
        Ok(out) => std::fs::write(out, &text).unwrap(),
        Err(_) => println!("{text}"),
    }
    assert!(failures.is_empty(), "{} failures", failures.len());
}

/// What the semantic bits from 90 on change on real binaries
/// (`ZWORD_BITS_PATHS`, `;`-separated): every discovered function is
/// decompiled with the image's callee source under the profile before
/// each bit and under the profile with it, and the functions whose text or
/// status differ are counted. Each binary is imported into a scratch store
/// first, so the callee source has the callers' evidence a stored binary
/// has (the caller index of `return_uses`). Writes a JSON report with up to
/// `ZWORD_BITS_EXAMPLES` (default 12) changed functions per bit, each with
/// the lines that differ, to `ZWORD_BITS_OUT`, or prints it. Nothing of
/// the binaries is executed.
///
/// `cargo test --release --lib semantic_bits_on_real_binaries -- --ignored --nocapture`
#[test]
#[ignore = "measurement over real binaries named in ZWORD_BITS_PATHS"]
fn semantic_bits_on_real_binaries() {
    use crate::analysis::{Limits, analyze_function};
    use crate::decompile::pipeline::{self, Context};
    use crate::decompile::profile;
    use crate::discovery::{DiscoveryLimits, discover};
    use crate::image::Image;
    use std::collections::BTreeMap;

    let Ok(paths) = std::env::var("ZWORD_BITS_PATHS") else {
        return;
    };
    let examples: usize = std::env::var("ZWORD_BITS_EXAMPLES")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(12);
    let limits = Limits {
        max_instructions: 8192,
        max_blocks: 2048,
    };
    let steps = profile::bits_from_90();
    let mut reports = Vec::new();
    for path in paths.split(';').filter(|path| !path.is_empty()) {
        let root = crate::strings::fixtures::Scratch::new("semantic-bits");
        let binary = crate::store::snapshot_input(std::path::Path::new(path), &root.0, 1 << 30)
            .expect("import")
            .binary_id;
        let snapshot = crate::store::open_snapshot(&root.0, &binary).expect("snapshot");
        let image = Image::open(&snapshot).expect("open image");
        let callees = crate::decompile::callees::for_binary(&root.0, &binary, Some(&image));
        let callees: &dyn crate::decompile::calls::CalleeSource = &*callees;
        let discovery = discover(&image, DiscoveryLimits::default());
        let mut functions = 0u64;
        let mut per_bit: Vec<serde_json::Value> = Vec::new();
        let mut changed: Vec<u64> = vec![0; steps.len()];
        let mut lines: Vec<(u64, u64)> = vec![(0, 0); steps.len()];
        let mut statuses: Vec<BTreeMap<String, u64>> = vec![BTreeMap::new(); steps.len()];
        let mut shown: Vec<Vec<serde_json::Value>> = vec![Vec::new(); steps.len()];
        for candidate in &discovery.candidates {
            let Ok(graph) = analyze_function(&image, candidate.address, limits) else {
                continue;
            };
            functions += 1;
            let run = |semantic| {
                let output = pipeline::run_with(&graph, &Context::for_profile(semantic), callees);
                (output.decompilation.status, output.decompilation.text())
            };
            let mut before = run(steps[0].1);
            for (index, &(_, _, with)) in steps.iter().enumerate() {
                let after = run(with);
                if after != before {
                    changed[index] += 1;
                    lines[index].0 += before.1.lines().count() as u64;
                    lines[index].1 += after.1.lines().count() as u64;
                    if after.0 != before.0 {
                        *statuses[index]
                            .entry(format!("{:?} -> {:?}", before.0, after.0))
                            .or_default() += 1;
                    }
                    if shown[index].len() < examples {
                        let old: Vec<&str> = before.1.lines().collect();
                        let new: Vec<&str> = after.1.lines().collect();
                        let head = old.iter().zip(&new).take_while(|(a, b)| a == b).count();
                        let tail = old[head..]
                            .iter()
                            .rev()
                            .zip(new[head..].iter().rev())
                            .take_while(|(a, b)| a == b)
                            .count();
                        shown[index].push(serde_json::json!({
                            "entry": format!("0x{:x}", candidate.address),
                            "status": [format!("{:?}", before.0), format!("{:?}", after.0)],
                            "before": old[head..old.len() - tail],
                            "after": new[head..new.len() - tail],
                        }));
                    }
                }
                before = after;
            }
        }
        for (index, &(bit, _, _)) in steps.iter().enumerate() {
            per_bit.push(serde_json::json!({
                "bit": bit,
                "functions_changed": changed[index],
                "status_changes": statuses[index],
                "lines_of_changed_functions": [lines[index].0, lines[index].1],
                "examples": shown[index],
            }));
        }
        reports.push(serde_json::json!({
            "path": path,
            "functions": functions,
            "bits": per_bit,
        }));
    }
    let text = serde_json::to_string_pretty(&serde_json::json!({ "reports": reports })).unwrap();
    match std::env::var("ZWORD_BITS_OUT") {
        Ok(out) => std::fs::write(out, &text).unwrap(),
        Err(_) => println!("{text}"),
    }
}

#[test]
fn case_lines_list_their_values() {
    assert_eq!(case_values("case 0: case 2:"), Some(vec![0, 2]));
    assert_eq!(
        case_values("case 3 ... 5: case 0x10:"),
        Some(vec![3, 4, 5, 16])
    );
    assert_eq!(case_values("case 5 ... 3:"), None);
    assert_eq!(case_values("case x:"), None);
}
