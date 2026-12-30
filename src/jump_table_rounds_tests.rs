//! How many rounds of refinement a chain of jump tables gets, each of them in a
//! case of the one before.

use super::tests::{RODATA, TEXT, build_elf, image_of};
use crate::analysis::{AnalysisProfile, FunctionGraph, Limits, analyze_function_with_profile};
use crate::decompile::{DecompilationStatus, pipeline};

const LIMITS: Limits = Limits {
    max_instructions: 2048,
    max_blocks: 512,
};

/// The code of a function and its tables.
#[derive(Default)]
struct Parts {
    code: Vec<u8>,
    rodata: Vec<u8>,
}

impl Parts {
    fn at(&self) -> u64 {
        TEXT + self.code.len() as u64
    }

    /// `lea rcx, [rip + table]; movsxd rdx, [rcx + rax*4]; add rdx, rcx;
    /// jmp rdx` through a table of its own.
    fn dispatch(&mut self, rows: &[u64]) {
        let table = RODATA + self.rodata.len() as u64;
        let next = self.at() + 7;
        self.code.extend([0x48, 0x8d, 0x0d]);
        self.code
            .extend((table.wrapping_sub(next) as i32).to_le_bytes());
        self.code
            .extend([0x48, 0x63, 0x14, 0x81, 0x48, 0x01, 0xca, 0xff, 0xe2]);
        for row in rows {
            self.rodata
                .extend((row.wrapping_sub(table) as i32).to_le_bytes());
        }
    }

    /// `levels` times: `cmp edi, 1`; `ja` to the `ret` at the end;
    /// `mov eax, edi`; the dispatch; `nop; ret`. The first case is the `ret`
    /// and the second one the next level.
    fn chain(&mut self, levels: usize) {
        for _ in 0..levels {
            let ret = self.at() + 0x18;
            self.code.extend([0x83, 0xff, 0x01, 0x77, 0x13, 0x89, 0xf8]);
            self.dispatch(&[ret, ret + 1]);
            self.code.extend([0x90, 0xc3]);
        }
        self.code.extend([0xff, 0xc7, 0xc3]);
    }

    /// The same with `jmp [rax*8 + table]`, which has its guard as the
    /// default.
    fn chain_of_addresses(&mut self, levels: usize) {
        for _ in 0..levels {
            let ret = self.at() + 0x0f;
            let table = RODATA + self.rodata.len() as u64;
            self.code
                .extend([0x83, 0xff, 0x01, 0x77, 0x0a, 0x89, 0xf8, 0xff, 0x24, 0xc5]);
            self.code.extend((table as u32).to_le_bytes());
            self.code.extend([0x90, 0xc3]);
            self.rodata
                .extend([ret, ret + 1].iter().flat_map(|row| row.to_le_bytes()));
        }
        self.code.extend([0xff, 0xc7, 0xc3]);
    }

    /// The same with a row of eight values: `mov eax, edi; shr eax, 3; cmp edi,
    /// 15; ja`. Such a table names no row, so it gets no later rounds.
    fn chain_of_shifted_rows(&mut self, levels: usize) {
        for _ in 0..levels {
            let ret = self.at() + 0x1b;
            self.code
                .extend([0x89, 0xf8, 0xc1, 0xe8, 0x03, 0x83, 0xff, 0x0f, 0x77, 0x11]);
            self.dispatch(&[ret, ret + 1]);
            self.code.extend([0x90, 0xc3]);
        }
        self.code.extend([0xff, 0xc7, 0xc3]);
    }

    /// `count` times: `test esi, esi`; `je` to what follows; a dispatch behind
    /// a guard of two rows, whose second case comes back behind the load of
    /// the row with `mov edx, esi`. The table is proposed in every round, and
    /// given up each time for that way in.
    fn refused(&mut self, count: usize) {
        for _ in 0..count {
            let back = self.at() + 4 + 7;
            let ret = back + 0x10;
            self.code.extend([0x85, 0xf6, 0x74, 0x1c]);
            self.code.extend([0x83, 0xff, 0x01, 0x77, 0x12, 0x89, 0xf8]);
            self.dispatch(&[ret, ret + 1]);
            self.code.extend([0xc3, 0x89, 0xf2, 0xeb, 0xf6]);
            assert_eq!(self.at(), ret + 5);
        }
    }

    fn image(mut self, name: &str) -> anyhow::Result<crate::image::Image> {
        let size = self.code.len() as u64;
        self.rodata.extend([0; 8]);
        image_of(&build_elf(&self.code, size, &self.rodata), name)
    }
}

fn chain(levels: usize) -> anyhow::Result<crate::image::Image> {
    let mut parts = Parts::default();
    parts.chain(levels);
    parts.image("chain")
}

/// The tables and the jumps without one.
fn jumps(graph: &FunctionGraph) -> (usize, usize) {
    let last = graph
        .blocks
        .iter()
        .filter_map(|block| block.instructions.last());
    let (read, open): (Vec<_>, Vec<_>) = last
        .filter(|jump| jump.flow == "indirect_branch")
        .partition(|jump| jump.jump_table.is_some());
    (read.len(), open.len())
}

/// A round sees one more level, and the last one has no round behind it that
/// could find it wrong: that is left to the check of all tables at the end.
#[test]
fn a_chain_of_sixteen_tables_is_read() -> anyhow::Result<()> {
    for (levels, now, before) in [
        (8, (8, 0), (8, 0)),
        (9, (9, 0), (8, 1)),
        (16, (16, 0), (8, 1)),
        (17, (16, 1), (8, 1)),
    ] {
        let image = chain(levels)?;
        for (number, (profile, found)) in [
            (AnalysisProfile::Current, now),
            (AnalysisProfile::PreOutputs027, before),
            (AnalysisProfile::PreOutputs026, before),
            (AnalysisProfile::PreOutputs025, before),
        ]
        .into_iter()
        .enumerate()
        {
            let graph = analyze_function_with_profile(&image, TEXT, LIMITS, profile, None)?;
            assert_eq!(jumps(&graph), found, "{levels} {number}");
        }
        let graph =
            analyze_function_with_profile(&image, TEXT, LIMITS, AnalysisProfile::Current, None)?;
        let text = pipeline::run(&graph, &pipeline::Context::current()).decompilation;
        assert_eq!(
            text.status == DecompilationStatus::Complete,
            now.1 == 0,
            "{levels}: {}",
            text.text()
        );
    }
    Ok(())
}

/// The later rounds are for the tables the current profile adds. A chain of
/// tables of another kind ends where it did before.
#[test]
fn a_chain_of_other_tables_gets_no_more_rounds() -> anyhow::Result<()> {
    // Tables of addresses are read as those of distances are.
    let mut addresses = Parts::default();
    addresses.chain_of_addresses(12);
    let image = addresses.image("addresses")?;
    for (profile, found) in [
        (AnalysisProfile::Current, (12, 0)),
        (AnalysisProfile::PreOutputs027, (8, 1)),
    ] {
        let graph = analyze_function_with_profile(&image, TEXT, LIMITS, profile, None)?;
        assert_eq!(jumps(&graph), found);
    }
    for (levels, found) in [(8, (8, 0)), (12, (8, 1))] {
        let mut parts = Parts::default();
        parts.chain_of_shifted_rows(levels);
        let image = parts.image("shifted")?;
        for profile in [AnalysisProfile::Current, AnalysisProfile::PreOutputs027] {
            let graph = analyze_function_with_profile(&image, TEXT, LIMITS, profile, None)?;
            assert_eq!(jumps(&graph), found, "{levels}");
        }
    }
    Ok(())
}

/// The bound on tables read and given up is one for all rounds. Two readers
/// propose each of these, so 16 use it up in the first eight rounds: the
/// chain then has the eight tables of those, and never fewer.
#[test]
fn tables_given_up_in_the_later_rounds_take_none_from_the_first() -> anyhow::Result<()> {
    for (refused, found, stopped) in [
        (1, 14, false),
        (8, 14, false),
        (12, 11, true),
        (16, 8, true),
    ] {
        let mut parts = Parts::default();
        parts.refused(refused);
        parts.chain(14);
        let image = parts.image("refused")?;
        let graph =
            analyze_function_with_profile(&image, TEXT, LIMITS, AnalysisProfile::Current, None)?;
        assert_eq!(
            jumps(&graph),
            (found, refused + usize::from(found < 14)),
            "{refused}"
        );
        let says = |warning: &String| warning.contains("proposed tables were rejected");
        assert_eq!(graph.warnings.iter().any(says), stopped, "{refused}");
    }
    Ok(())
}
