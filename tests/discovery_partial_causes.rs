//! Measurement harness, not a correctness test: for each binary named in
//! `ZWORD_CAUSES_PATHS` (separated by `;`), discover its functions with the
//! limits the Borer gate gives `sweep-prepare`, analyze and decompile every
//! candidate as sweep profile v47 does, and report why functions end
//! partial, how many jump tables were recovered and how much of the
//! translation-validation trace check runs. The report is JSON on stdout,
//! or in `ZWORD_CAUSES_OUT` when that is set.
//!
//! Run with `cargo test --release --test discovery_partial_causes -- --ignored --nocapture`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use zword::analysis::{FunctionGraph, Limits, analyze_function};
use zword::decompile::DecompilationStatus;
use zword::decompile::eval::{self, HirError};
use zword::decompile::hir::Op;
use zword::decompile::pipeline::{self, Context};
use zword::decompile::ssa_build::{self, BuildOptions};
use zword::discovery::{DiscoveryLimits, discover};
use zword::image::Image;
use zword::ir::LiftStatus;

const FUNCTION_LIMITS: Limits = Limits {
    max_instructions: 8192,
    max_blocks: 2048,
};

fn normalize(reason: &str) -> String {
    let mut out = String::new();
    let mut digits = false;
    let mut chars = reason.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '0' && chars.peek() == Some(&'x') {
            chars.next();
            while chars.peek().is_some_and(|c| c.is_ascii_hexdigit()) {
                chars.next();
            }
            out.push('N');
            digits = false;
            continue;
        }
        if c.is_ascii_digit() {
            if !digits {
                out.push('N');
            }
            digits = true;
            continue;
        }
        digits = false;
        out.push(c);
    }
    out
}

/// The shape of a pseudocode line that reads an unknown value: each
/// unknown token kept with its register, everything else around it cut to
/// the operator next to it.
fn unknown_shape(line: &str) -> String {
    let mut shape = Vec::new();
    for (index, _) in line
        .match_indices("unknown_")
        .chain(line.match_indices("undefined_"))
    {
        let before: String = line[..index]
            .chars()
            .rev()
            .take(12)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        let rest = &line[index..];
        let end = rest
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .unwrap_or(rest.len());
        let token = &rest[..end];
        let register = token.split('_').nth(1).unwrap_or("");
        let after: String = rest[end..].chars().take(14).collect();
        shape.push(normalize(&format!("{before}<{register}>{after}")));
    }
    shape.join(" ; ")
}

fn mnemonic(text: &str) -> String {
    let mut words = text.split_whitespace();
    let mut first = words.next().unwrap_or("").to_owned();
    while matches!(
        first.as_str(),
        "lock" | "rep" | "repe" | "repne" | "notrack" | "bnd" | "xacquire" | "xrelease"
    ) {
        first = format!("{first} {}", words.next().unwrap_or(""));
    }
    first
}

fn bump(map: &mut BTreeMap<String, usize>, key: impl Into<String>) {
    *map.entry(key.into()).or_default() += 1;
}

fn top(map: &BTreeMap<String, usize>, n: usize) -> Vec<(String, usize)> {
    let mut rows: Vec<_> = map.iter().map(|(k, v)| (k.clone(), *v)).collect();
    rows.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    rows.truncate(n);
    rows
}

fn record_text(graph: &FunctionGraph) -> BTreeMap<u64, &str> {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .map(|record| (record.address, record.text.as_str()))
        .collect()
}

fn measure(path: &Path, trace_check: bool) -> serde_json::Value {
    let image = Image::open(path).expect("open image");
    let limits = DiscoveryLimits::default();
    let discovery = discover(&image, limits);
    if let Ok(list) = std::env::var("ZWORD_CAUSES_LIST") {
        let text: Vec<String> = discovery
            .candidates
            .iter()
            .map(|candidate| {
                format!(
                    "0x{:x} {:?} end=0x{:x}",
                    candidate.address,
                    candidate
                        .evidence
                        .first()
                        .map(|evidence| format!("{evidence:?}")),
                    candidate.extent.map_or(0, |extent| extent.end)
                )
            })
            .collect();
        std::fs::write(list, text.join("\n")).unwrap();
    }
    let context = Context::current();
    // The sweep names callees from the binary's own tables; so does this
    // harness, so noreturn callees and tail targets resolve the same way.
    let callees = zword::decompile::callees::CalleeNames::build(&image, None);
    let mut statuses = BTreeMap::<String, usize>::new();
    let mut reasons = BTreeMap::<String, usize>::new();
    let mut sole_reasons = BTreeMap::<String, usize>::new();
    let mut partial_reasons = BTreeMap::<String, usize>::new();
    let mut unknown_lines = BTreeMap::<String, usize>::new();
    let mut signature_examples = BTreeMap::<String, Vec<String>>::new();
    let mut unknown_classes = BTreeMap::<String, usize>::new();
    let mut unknown_class_sets = BTreeMap::<String, usize>::new();
    let mut unknown_line_examples = BTreeMap::<String, Vec<String>>::new();
    let mut unmodeled = BTreeMap::<String, usize>::new();
    let mut unknown_causes = BTreeMap::<String, usize>::new();
    let mut unknown_vars = BTreeMap::<String, usize>::new();
    let mut unmodeled_examples = BTreeMap::<String, BTreeSet<String>>::new();
    let mut partial_examples = BTreeMap::<String, Vec<String>>::new();
    let mut signatures = BTreeMap::<String, usize>::new();
    let mut inexact = BTreeMap::<String, usize>::new();
    let mut graph_warnings = BTreeMap::<String, usize>::new();
    let mut skipped = BTreeMap::<String, usize>::new();
    let mut unresolved_jumps = BTreeMap::<String, usize>::new();
    let (mut tables, mut table_functions, mut compared, mut trace_functions) = (0, 0, 0, 0);
    let mut skipped_functions = 0;
    let mut failed = 0;
    let dump_jumps = std::env::var("ZWORD_DUMP_JUMPS").is_ok_and(|value| value == "1");
    let mut dumped = 0;
    let only = std::env::var("ZWORD_CAUSES_ONLY")
        .ok()
        .and_then(|value| u64::from_str_radix(value.trim_start_matches("0x"), 16).ok());
    for candidate in &discovery.candidates {
        if only.is_some_and(|only| only != candidate.address) {
            continue;
        }
        let graph = match analyze_function(&image, candidate.address, FUNCTION_LIMITS) {
            Ok(graph) => graph,
            Err(error) => {
                failed += 1;
                bump(&mut statuses, "analysis_error");
                bump(&mut reasons, normalize(&format!("analysis error: {error}")));
                continue;
            }
        };
        let texts = record_text(&graph);
        let mut function_tables = 0;
        for block in &graph.blocks {
            for record in &block.instructions {
                if record.jump_table.is_some() {
                    function_tables += 1;
                }
                if record.flow == "indirect_branch"
                    && record.jump_table.is_none()
                    && record.pe_import.is_none()
                {
                    bump(&mut unresolved_jumps, normalize(&record.text));
                    let slot_jump = record.text.contains("ptr [")
                        && !record.text.contains('+')
                        && !record.text.contains('*');
                    if dump_jumps && dumped < 400 && !slot_jump {
                        dumped += 1;
                        let mut lines = Vec::new();
                        for other in &graph.blocks {
                            if other.successors.contains(&block.start) {
                                for record in other.instructions.iter().rev().take(4).rev() {
                                    lines.push(format!(
                                        "  pred {:x}: {}",
                                        record.address, record.text
                                    ));
                                }
                            }
                        }
                        for record in block.instructions.iter().rev().take(10).rev() {
                            lines.push(format!("  {:x}: {}", record.address, record.text));
                        }
                        eprintln!(
                            "UNRESOLVED fn {:x} block {:x}\n{}",
                            candidate.address,
                            block.start,
                            lines.join("\n")
                        );
                    }
                }
            }
        }
        tables += function_tables;
        table_functions += usize::from(function_tables > 0);
        for warning in &graph.warnings {
            bump(&mut graph_warnings, normalize(warning));
        }
        let output = pipeline::run_with(&graph, &context, &callees);
        let status = output.decompilation.status;
        if only.is_some() {
            for block in &graph.blocks {
                eprintln!("block {:x} -> {:x?}", block.start, block.successors);
                for record in &block.instructions {
                    eprintln!(
                        "  {:x}: {} [{}] {:x?}",
                        record.address, record.text, record.flow, record.successors
                    );
                }
            }
            eprintln!("warnings {:?}", graph.warnings);
            eprintln!("{}", output.decompilation.text());
            eprintln!("unknowns {:x?}", output.decompilation.unknowns);
        }
        bump(&mut statuses, format!("{status:?}"));
        let mut function_reasons = BTreeSet::new();
        let mut function_unmodeled = BTreeSet::new();
        for unknown in &output.decompilation.unknowns {
            let reason = normalize(&unknown.reason);
            if reason.starts_with("instruction is not modeled") {
                if let Some(text) = unknown.address.and_then(|address| texts.get(&address)) {
                    function_unmodeled.insert(mnemonic(text));
                    bump(&mut unmodeled, mnemonic(text));
                    let examples = unmodeled_examples.entry(mnemonic(text)).or_default();
                    if examples.len() < 4 {
                        examples.insert(text.to_string());
                    }
                }
            }
            function_reasons.insert(reason);
        }
        for reason in &function_reasons {
            bump(&mut reasons, reason.clone());
        }
        if status == DecompilationStatus::Partial {
            let key = function_reasons
                .iter()
                .cloned()
                .collect::<Vec<_>>()
                .join(", ");
            let examples = partial_examples.entry(key).or_default();
            if examples.len() < 6 {
                examples.push(format!("0x{:x}", candidate.address));
            }
            let short: Vec<String> = function_reasons
                .iter()
                .map(|reason| {
                    reason
                        .split_whitespace()
                        .take(3)
                        .collect::<Vec<_>>()
                        .join(" ")
                })
                .collect();
            let unmodeled: Vec<String> = function_unmodeled.iter().cloned().collect();
            let signature = format!("{} | {}", short.join(", "), unmodeled.join(" "));
            let examples = signature_examples.entry(signature.clone()).or_default();
            if examples.len() < 4 {
                examples.push(format!("0x{:x}", candidate.address));
            }
            bump(&mut signatures, signature);
        }
        if status == DecompilationStatus::Partial {
            let text = output.decompilation.text();
            for line in text.lines() {
                if line.contains("unknown_") || line.contains("undefined_") {
                    let shape = unknown_shape(line);
                    let examples = unknown_line_examples.entry(shape.clone()).or_default();
                    if examples.len() < 3 {
                        examples.push(format!("0x{:x}: {}", candidate.address, line.trim()));
                    }
                    bump(&mut unknown_lines, shape);
                }
            }
            for reason in &function_reasons {
                bump(&mut partial_reasons, reason.clone());
            }
            if function_reasons.is_empty() {
                let side_partial = output.side.as_ref().is_some_and(|side| side.graph_partial);
                bump(
                    &mut partial_reasons,
                    format!(
                        "no unknown; fallback={:?} graph_partial={side_partial} warnings={:?}",
                        output.fallback,
                        graph
                            .warnings
                            .iter()
                            .map(|w| normalize(w))
                            .collect::<Vec<_>>()
                    ),
                );
            }
        }
        if status == DecompilationStatus::Partial && function_reasons.len() == 1 {
            let reason = function_reasons.iter().next().unwrap().clone();
            bump(&mut sole_reasons, reason);
        }
        for block in &output.ir.blocks {
            for instruction in &block.instructions {
                if instruction.status != LiftStatus::Exact {
                    if let Some(text) = texts.get(&instruction.address) {
                        bump(
                            &mut inexact,
                            format!("{:?} {}", instruction.status, mnemonic(text)),
                        );
                    }
                }
            }
        }
        if let Some(function) = output.ssa.hir()
            && status == DecompilationStatus::Partial
        {
            // Of each value an unknown flows into: whether it only keeps
            // the low bits another write replaced (`x & mask`, `Insert`).
            let mut merge_only = vec![true; function.values.len()];
            let mut used = vec![false; function.values.len()];
            for value in &function.values {
                let merge = match value.op {
                    Op::Bin(zword::ir::BinaryOp::And, _, other) => {
                        matches!(function.value(other).op, Op::Const(_))
                    }
                    Op::Insert { .. } => true,
                    _ => false,
                };
                value.op.for_each_operand(|operand| {
                    if let Some(slot) = merge_only.get_mut(operand as usize) {
                        *slot &= merge;
                        used[operand as usize] = true;
                    }
                });
            }
            for block in &function.blocks {
                block.term.for_each_operand(|operand| {
                    if let Some(slot) = merge_only.get_mut(operand as usize) {
                        *slot = false;
                        used[operand as usize] = true;
                    }
                });
            }
            let mut classes = BTreeSet::new();
            for (id, value) in function.values.iter().enumerate() {
                let Op::Unknown { cause, var } = value.op else {
                    continue;
                };
                if value.uses == 0 {
                    continue;
                }
                let text = function
                    .insns
                    .get(cause as usize)
                    .and_then(|insn| texts.get(&insn.address))
                    .copied()
                    .unwrap_or("?");
                let name = mnemonic(text);
                let operand = text.split_whitespace().nth(1).unwrap_or("");
                let direct = operand.trim_start_matches("0x").ends_with('h')
                    || operand.starts_with("0x")
                    || operand.starts_with('#');
                let class = if used[id] && merge_only[id] {
                    "narrow write merge".to_owned()
                } else if matches!(name.as_str(), "call" | "bl") && direct {
                    format!("direct call:{}", normalize(&function.var_name(var)))
                } else if name.starts_with("call") || name.starts_with("bl") {
                    "indirect call".to_owned()
                } else {
                    format!("other:{name}")
                };
                classes.insert(class);
            }
            let only_unknowns = function_reasons.len() == 1
                && function_reasons
                    .iter()
                    .all(|reason| reason.ends_with("unknown values are read"));
            let key = if only_unknowns {
                "only unknowns"
            } else {
                "with other reasons"
            };
            for class in &classes {
                bump(&mut unknown_classes, format!("{key} | {class}"));
            }
            let joined: Vec<_> = classes
                .iter()
                .map(|class| class.split(':').next().unwrap_or("").to_owned())
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            bump(
                &mut unknown_class_sets,
                format!("{key} | {}", joined.join(" + ")),
            );
        }
        if let Some(function) = output.ssa.hir() {
            let mut seen = BTreeSet::new();
            for value in &function.values {
                if let Op::Unknown { cause, var } = value.op
                    && value.uses > 0
                {
                    let text = function
                        .insns
                        .get(cause as usize)
                        .and_then(|insn| texts.get(&insn.address))
                        .map_or("?".to_owned(), |text| mnemonic(text));
                    bump(
                        &mut unknown_vars,
                        format!("{text}:{}", normalize(&function.var_name(var))),
                    );
                    if seen.insert(cause) {
                        bump(&mut unknown_causes, text);
                    }
                }
            }
        }
        if trace_check {
            let options = BuildOptions {
                call_results: true,
                ..BuildOptions::default()
            };
            let Ok(build) = ssa_build::build(&output.ir, &options) else {
                bump(&mut skipped, "build failed");
                skipped_functions += 1;
                continue;
            };
            let mut built = build.function;
            zword::decompile::calls::prepare(
                &mut built,
                output.side.as_ref(),
                output.ir.schema_version,
            );
            zword::decompile::structure_tail::indirect_tail_calls(
                &mut built,
                output.side.as_ref(),
                false,
                None,
                output.ir.schema_version,
            );
            trace_functions += 1;
            let mut any = false;
            let mut skip = None;
            for seed in 1..4 {
                let expected = match eval::run_ir(&output.ir, seed, 16) {
                    Ok(trace) => trace,
                    Err(eval::Unmodeled(what)) => {
                        skip = Some(normalize(&what));
                        break;
                    }
                };
                let actual = match eval::run_hir(&built, seed, 16) {
                    Ok(trace) => trace,
                    Err(HirError::Unmodeled(eval::Unmodeled(what))) => {
                        skip = Some(normalize(&what));
                        break;
                    }
                    Err(HirError::Invalid(what)) => {
                        skip = Some(format!("INVALID {}", normalize(&what)));
                        break;
                    }
                };
                if let Err(error) = eval::check_refines(&expected, &actual) {
                    bump(
                        &mut skipped,
                        format!("MISMATCH 0x{:x}: {}", candidate.address, error),
                    );
                }
                any = true;
            }
            if let Some(skip) = skip {
                bump(&mut skipped, skip);
            }
            if any {
                compared += 1;
            } else {
                skipped_functions += 1;
            }
        }
    }
    let total = discovery.candidates.len();
    serde_json::json!({
        "path": path.display().to_string(),
        "candidates": total,
        "discovery_status": format!("{:?}", discovery.status),
        "unexplored_bytes": discovery
            .unexplored_ranges
            .iter()
            .map(|range| range.end - range.start)
            .sum::<u64>(),
        "unexplored_ranges": discovery
            .unexplored_ranges
            .iter()
            .take(40)
            .map(|range| format!("0x{:x}..0x{:x}", range.start, range.end))
            .collect::<Vec<_>>(),
        "analysis_failed": failed,
        "statuses": statuses,
        "jump_tables": tables,
        "functions_with_tables": table_functions,
        "unresolved_indirect_jumps": top(&unresolved_jumps, 30),
        "unresolved_indirect_jump_total": unresolved_jumps.values().sum::<usize>(),
        "reasons_by_function": top(&reasons, 40),
        "reasons_of_partial_functions": top(&partial_reasons, 60),
        "sole_reason_of_partial": top(&sole_reasons, 40),
        "unknown_classes": top(&unknown_classes, 60),
        "unknown_class_sets": top(&unknown_class_sets, 40),
        "unknown_line_shapes": top(&unknown_lines, 60),
        "unknown_line_examples": top(&unknown_lines, 60)
            .iter()
            .map(|(shape, _)| (shape.clone(), unknown_line_examples[shape].clone()))
            .collect::<BTreeMap<_, _>>(),
        "unmodeled_mnemonics": top(&unmodeled, 40),
        "inexact_lift": top(&inexact, 40),
        "live_unknown_causes": top(&unknown_causes, 40),
        "live_unknown_variables": top(&unknown_vars, 40),
        "unmodeled_examples": unmodeled_examples,
        "sole_reason_examples": partial_examples,
        "partial_signatures": top(&signatures, 40),
        "signature_examples": top(&signatures, 40)
            .iter()
            .map(|(signature, _)| (signature.clone(), signature_examples[signature].clone()))
            .collect::<BTreeMap<_, _>>(),
        "graph_warnings": top(&graph_warnings, 20),
        "trace_functions": trace_functions,
        "trace_compared_functions": compared,
        "trace_skipped_functions": skipped_functions,
        "trace_skip_reasons": top(&skipped, 40),
    })
}

#[test]
#[ignore = "measurement over real binaries named in ZWORD_CAUSES_PATHS"]
fn partial_causes_of_real_binaries() {
    let Ok(paths) = std::env::var("ZWORD_CAUSES_PATHS") else {
        return;
    };
    let trace_check = std::env::var("ZWORD_CAUSES_TRACE").is_ok_and(|value| value == "1");
    let reports: Vec<_> = paths
        .split(';')
        .filter(|path| !path.is_empty())
        .map(|path| measure(Path::new(path), trace_check))
        .collect();
    let text = serde_json::to_string_pretty(&reports).unwrap();
    match std::env::var("ZWORD_CAUSES_OUT") {
        Ok(out) => std::fs::write(out, text).unwrap(),
        Err(_) => println!("{text}"),
    }
}
