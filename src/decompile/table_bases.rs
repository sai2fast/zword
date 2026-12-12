//! Jump tables whose base or selector a caller keeps in a register the
//! calling convention has a callee preserve (`PassSet::CALLEE_SAVED_TABLE_BASES`,
//! profile bit 58).
//!
//! GCC and Clang hoist a table's base (`lea r12, [rip + table]`) out of a
//! loop and keep it in a callee-saved register across the calls of the loop
//! body. The graph's recovery of such a table records that it takes the
//! register's value across those calls from the convention
//! (`jump_table::kept_registers`), and the dispatch is then not shown as a
//! switch: its rows rest on more than the table's bytes.
//!
//! The assumption is discharged, not dropped, where it is proved: every
//! direct call from whose blocks control reaches the dispatch is asked which
//! of those registers its local, non-interposable callee is proved to keep
//! (`CalleeSource::callee_preserved` under the callee-saved layout of
//! [`PreservedAbi`], the proof of `PassSet::CALLEE_PRESERVED_REGS`: never
//! written on a returning path, or saved full-width to a private frame slot
//! and restored before every return). The register facts at every guard are
//! computed again with the proved calls keeping those registers as they
//! were; when each fact the table rests on is then the same fact with no
//! assumption, the table's evidence takes nothing beyond its bytes for
//! granted. An import, an indirect call or an unproved callee on the way
//! leaves the assumption, and the function as it was.

use crate::analysis::FunctionGraph;
use crate::callee_effects::PreservedAbi;
use crate::fast_hash::FastHashMap;
use crate::jump_table::{CallPreservation, JumpTableEvidence, TableBasis};

pub(super) const IMPORT_ABI: &str = "table base assumed preserved by the import ABI";

pub(super) fn uses_import_abi(table: &JumpTableEvidence) -> bool {
    table
        .assumptions
        .last()
        .is_some_and(|note| note == IMPORT_ABI)
}

use super::calls::CalleeSource;

/// The x86-64 general-purpose registers by number (`rax` first), as the
/// jump-table recovery numbers them.
const GPR_NAMES: [&str; 16] = [
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13",
    "r14", "r15",
];

/// Clear the assumptions of each table in `tables` whose only assumption,
/// registers kept across calls, the callees on its way are proved to honour.
///
/// Under `strict` (profile bit 59) the callees are asked under the strict
/// layouts for every callee-saved register, so that a proof never depends
/// on which registers this function happens to want (a copy of another
/// kept register into a table base is then proved the same way whatever
/// was asked before), and only a dispatch whose every entry is a guard
/// (`cmp` then a conditional jump) is read.
pub(super) fn discharge(
    graph: &FunctionGraph,
    tables: &mut [(u64, JumpTableEvidence)],
    callees: &dyn CalleeSource,
    profile: &super::profile::SemanticProfile,
) {
    let strict = profile.has_strict_callee_proofs();
    if graph.architecture != "x86_64" {
        return;
    }
    let (format, abi) = match graph.format.as_str() {
        "elf" => ("elf", PreservedAbi::SysvAmd64CalleeSaved),
        "pe" => ("pe", PreservedAbi::MicrosoftX64CalleeSaved),
        _ => return,
    };
    let abi = if strict { abi.strict() } else { abi };
    // The tables that take registers as kept, with those registers: most
    // functions have none, and pay for nothing more than this scan.
    let assumed: Vec<(u64, u16, u64)> = tables
        .iter()
        .filter_map(|(jump, evidence)| {
            let registers = crate::jump_table::kept_registers(format, evidence)?;
            (abi_bits(abi, registers) != 0).then_some((*jump, registers, evidence.table_address))
        })
        .collect();
    if assumed.is_empty() {
        return;
    }
    let wanted = if strict {
        abi.valid_mask()
    } else {
        abi_bits(
            abi,
            assumed
                .iter()
                .fold(0, |registers, &(_, more, _)| registers | more),
        )
    };
    // The calls on the way to any of them, each callee asked once: a proof
    // of more registers than one table needs is still a proof.
    let calls = crate::jump_table::calls_reaching(graph, assumed.iter().map(|&(jump, _, _)| jump));
    // Cache one answer per target, with a separate map for instruction
    // addresses so loop joins can replay the same call without a query.
    let mut answers = FastHashMap::default();
    let mut kept = FastHashMap::default();
    for (call, target) in calls {
        let answer = *answers.entry(target).or_insert_with(|| {
            if profile.has_strict_tables()
                && callees.is_import_stub(target)
                && callees.local_plt_target(target).is_none()
            {
                return CallPreservation::Import;
            }
            CallPreservation::Proven(gpr_bits(abi, callees.callee_preserved(target, abi, wanted)))
        });
        if !matches!(answer, CallPreservation::Proven(0)) {
            kept.insert(call, answer);
        }
    }
    let bases = crate::jump_table::proves_kept(format, graph, &assumed, kept, strict);
    for (&(jump, _, _), basis) in assumed.iter().zip(bases) {
        if let Some((_, evidence)) = tables.iter_mut().find(|(at, _)| *at == jump) {
            match basis {
                TableBasis::Proven => evidence.assumptions.clear(),
                // Evidence owns the note through emission and offline replay.
                TableBasis::ImportAbi => evidence.assumptions.push(IMPORT_ABI.to_owned()),
                TableBasis::Unknown => {}
            }
        }
    }
}

/// The bits of `abi` for the general-purpose registers in `registers` (bit
/// `n` for register `n`); a register the layout does not hold has none.
fn abi_bits(abi: PreservedAbi, registers: u16) -> u64 {
    GPR_NAMES
        .iter()
        .enumerate()
        .filter(|&(index, _)| registers & (1 << index) != 0)
        .filter_map(|(_, name)| abi.bit_of_root(name))
        .fold(0, |bits, bit| bits | (1 << bit))
}

/// The general-purpose registers (bit `n` for register `n`) of the bits of
/// `abi` in `mask`.
fn gpr_bits(abi: PreservedAbi, mask: u64) -> u16 {
    GPR_NAMES
        .iter()
        .enumerate()
        .filter(|(_, name)| {
            abi.bit_of_root(name)
                .is_some_and(|bit| mask & (1 << bit) != 0)
        })
        .fold(0, |registers, (index, _)| registers | (1 << index))
}
