//! Original-byte proof for the bounded selector of a PE x64 vector-tail switch.

use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
};

use iced_x86::{
    Code, FlowControl, Instruction, InstructionInfoFactory, OpAccess, OpKind, Register,
};

use crate::{
    analysis::{Block, FunctionGraph, InstructionRecord},
    image::Image,
};

use super::{Dispatch, JumpTableEntry, JumpTableEvidence, SelectorProof, decode, decode_any};

const ROW_BYTES: u64 = 4;
const MAX_INPUTS: u64 = 512;

/// `maps` holds the whole-function maps across the guard candidates of one
/// graph: they are built on the first candidate that reaches them.
pub(super) fn infer<'a>(
    image: &Image,
    graph: &'a FunctionGraph,
    guard_block: &Block,
    maps: &mut Option<Option<Maps<'a>>>,
    pe_unwind: crate::image::PeUnwindRule,
) -> Option<Dispatch> {
    if image.info.format != "pe" || image.info.architecture != "x86_64" {
        return None;
    }
    let setup = guarded_setup(graph, guard_block)?;
    let owner = image.pe_x64_unwind_owner_extent_under(graph.entry, pe_unwind)?;
    let maps = maps.get_or_insert_with(|| Maps::new(graph)).as_ref()?;
    finish(
        graph,
        maps,
        &setup,
        owner,
        |address, length| image.read_static_dispatch_table(address, length).ok(),
        |address| image.is_executable_address(address),
    )
}

struct Setup<'a> {
    compare: Instruction,
    guard: Instruction,
    calculations: [u64; 4],
    setup: &'a Block,
    jump: Instruction,
    index: Register,
    base: Register,
    limit: u64,
    addend: u64,
    mask: u64,
    shift: u8,
    table_displacement: u64,
}

fn guarded_setup<'a>(graph: &'a FunctionGraph, block: &Block) -> Option<Setup<'a>> {
    let [.., compare_record, guard_record] = block.instructions.as_slice() else {
        return None;
    };
    if guard_record.flow != "conditional_branch"
        || !(guard_record.bytes.as_slice().starts_with(&[0x73])
            || guard_record.bytes.as_slice().starts_with(&[0x0f, 0x83]))
    {
        return None;
    }
    let compare = decode(compare_record)?;
    let guard = decode(guard_record)?;
    if !matches!(compare.code(), Code::Cmp_rm64_imm8 | Code::Cmp_rm64_imm32)
        || compare.op0_kind() != OpKind::Register
        || compare.next_ip() != guard.ip()
        || compare_record.successors[..] != [guard.ip()]
        || !matches!(guard.code(), Code::Jae_rel8_64 | Code::Jae_rel32_64)
        || guard.near_branch_target() >= compare.ip()
        || !exact_guard_edges(&guard_record.successors, &guard)
        || !exact_guard_edges(&block.successors, &guard)
    {
        return None;
    }
    let limit = compare.immediate(1);
    if !(1..=MAX_INPUTS).contains(&limit) {
        return None;
    }
    let setup = graph
        .blocks
        .iter()
        .find(|next| next.start == guard.next_ip())?;
    let records: &[_; 7] = setup.instructions.as_slice().try_into().ok()?;
    let [
        Some(lea),
        Some(and),
        Some(copy),
        Some(shr),
        Some(load),
        Some(add),
        Some(jump),
    ] = records.each_ref().map(decode)
    else {
        return None;
    };
    let mut expected = guard.next_ip();
    for (record, instruction) in records.iter().zip([lea, and, copy, shr, load, add, jump]) {
        if instruction.ip() != expected {
            return None;
        }
        expected = instruction.next_ip();
        if instruction.flow_control() == FlowControl::Next && record.successors[..] != [expected] {
            return None;
        }
    }
    if shr.code() != Code::Shr_rm64_imm8 || !(1..=7).contains(&shr.immediate8()) {
        return None;
    }
    let shift = shr.immediate8();
    let addend = (1_u64 << shift) - 1;
    let mask = !addend;
    let source = compare.op0_register();
    let rounded = lea.op0_register();
    let index = copy.op0_register();
    let base = load.memory_base();
    let mut registers = [source, rounded, index, base];
    registers.sort_unstable();
    if registers.windows(2).any(|pair| pair[0] == pair[1])
        || registers.into_iter().any(|reg| !is_gpr64(reg))
        || lea.code() != Code::Lea_r64_m
        || lea.op1_kind() != OpKind::Memory
        || lea.memory_base() != source
        || lea.memory_index() != Register::None
        || lea.memory_displacement64() != addend
        || and.code() != Code::And_rm64_imm8
        || and.op0_kind() != OpKind::Register
        || and.op0_register() != rounded
        || and.immediate8to64() as u64 != mask
        || !matches!(copy.code(), Code::Mov_r64_rm64 | Code::Mov_rm64_r64)
        || !register_pair(&copy, index, rounded)
        || shr.op0_kind() != OpKind::Register
        || shr.op0_register() != index
        || load.code() != Code::Mov_r32_rm32
        || load.op0_kind() != OpKind::Register
        || load.op0_register().full_register() != index
        || load.op1_kind() != OpKind::Memory
        || load.memory_index() != index
        || load.memory_index_scale() != ROW_BYTES as u32
        || !matches!(add.code(), Code::Add_r64_rm64 | Code::Add_rm64_r64)
        || !register_pair(&add, index, base)
        || jump.code() != Code::Jmp_rm64
        || jump.op0_kind() != OpKind::Register
        || jump.op0_register() != index
    {
        return None;
    }
    Some(Setup {
        compare,
        guard,
        calculations: [lea.ip(), and.ip(), copy.ip(), shr.ip()],
        setup,
        jump,
        index,
        base,
        limit,
        addend,
        mask,
        shift,
        table_displacement: load.memory_displacement64(),
    })
}

fn finish(
    graph: &FunctionGraph,
    maps: &Maps<'_>,
    setup: &Setup<'_>,
    owner: Range<u64>,
    read_table: impl Fn(u64, usize) -> Option<(u64, Vec<u8>)>,
    executable: impl Fn(u64) -> bool,
) -> Option<Dispatch> {
    let protected = setup.compare.ip().checked_add(1)?..setup.jump.next_ip();
    if !owner.contains(&setup.compare.ip())
        || !owner.contains(&setup.guard.near_branch_target())
        || protected.end > owner.end
        || protected.contains(&graph.entry)
        || !maps
            .block_starts
            .contains(&setup.guard.near_branch_target())
    {
        return None;
    }
    check_protected(maps, setup, &protected)?;
    let (records, incoming) = (&maps.records, &maps.incoming);
    let base = prove_base(maps, &owner, graph.entry, setup.compare.ip(), setup.base)?;
    let table_address = base.checked_add_signed(setup.table_displacement as i64)?;
    // The fallthrough proves an unsigned value below limit. Addition cannot
    // wrap, so the rounded and shifted value stays in this exact row range.
    let last_row = ((setup.limit - 1).checked_add(setup.addend)? & setup.mask) >> setup.shift;
    let count = last_row.checked_add(1)?;
    let length = count.checked_mul(ROW_BYTES)?;
    let table_end = table_address.checked_add(length)?;
    if !table_address.is_multiple_of(ROW_BYTES)
        || maps.overlapping(table_address..table_end).next().is_some()
        || maps
            .call_targets
            .range(table_address..table_end)
            .next()
            .is_some()
        || incoming.range(table_address..table_end).next().is_some()
    {
        return None;
    }

    let (file_offset, bytes) = read_table(table_address, length.try_into().ok()?)?;
    if bytes.len() as u64 != length {
        return None;
    }
    let cases = bytes
        .chunks_exact(ROW_BYTES as usize)
        .enumerate()
        .map(|(index, row)| {
            let target_address =
                base.checked_add(u32::from_le_bytes(row.try_into().ok()?).into())?;
            if !owner.contains(&target_address)
                || !executable(target_address)
                || (table_address..table_end).contains(&target_address)
                || protected.contains(&target_address)
                || records
                    .range(..target_address)
                    .next_back()
                    .is_some_and(|(address, record)| {
                        address.saturating_add(u64::from(record.size)) > target_address
                    })
            {
                return None;
            }
            let offset = index as u64 * ROW_BYTES;
            Some(JumpTableEntry {
                index: index.try_into().ok()?,
                entry_address: table_address.checked_add(offset)?,
                file_offset: file_offset.checked_add(offset)?,
                bytes: row.iter().map(|byte| format!("{byte:02x}")).collect(),
                target_address,
            })
        })
        .collect::<Option<Vec<_>>>()?;
    let terminal = setup.setup.instructions.last()?;
    if !terminal.successors.is_empty() {
        let actual: BTreeSet<_> = terminal.successors.iter().copied().collect();
        let expected: BTreeSet<_> = cases.iter().map(|row| row.target_address).collect();
        if actual != expected
            || setup
                .setup
                .successors
                .iter()
                .copied()
                .collect::<BTreeSet<_>>()
                != expected
        {
            return None;
        }
    } else if !setup.setup.successors.is_empty() {
        return None;
    }

    Some(Dispatch {
        compare_address: setup.compare.ip(),
        protected_start: protected.start,
        jump_address: setup.jump.ip(),
        evidence: JumpTableEvidence {
            encoding: "x86_64_pe_rounded_rva_u32".to_owned(),
            selector: register_name(setup.index),
            guard_address: setup.guard.ip(),
            alternate_guard_address: None,
            extra_guard_addresses: Vec::new(),
            reentry_guards: Vec::new(),
            default_address: Some(setup.guard.near_branch_target()),
            table_address,
            table_file_offset: file_offset,
            target_base: Some(base),
            index_remap: None,
            selector_proof: Some(SelectorProof::RoundedUnsigned {
                compare_address: setup.compare.ip(),
                source: register_name(setup.compare.op0_register()),
                input_upper_bound: setup.limit - 1,
                addend: setup.addend,
                mask: setup.mask,
                shift: setup.shift,
                calculation_addresses: setup.calculations.to_vec(),
            }),
            entries: cases,
            assumptions: Vec::new(),
        },
    })
}

#[cfg(test)]
thread_local! {
    /// Instruction records visited on this thread: one per record put into
    /// a whole-function map and one per step of the base walk.
    static WORK: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

type Records<'a> = BTreeMap<u64, &'a InstructionRecord>;
type Incoming = BTreeMap<u64, Vec<u64>>;

/// No x86-64 instruction is longer than this; longer records (only in a
/// tampered graph) are kept apart so overlap queries stay ranged.
const MAX_INSTRUCTION_BYTES: u64 = 15;

/// Whole-function maps that do not depend on the guard candidate. Before
/// P2-M7 they were rebuilt for every candidate, which made a function with
/// many guarded setups quadratic.
pub(super) struct Maps<'a> {
    records: Records<'a>,
    incoming: Incoming,
    block_starts: BTreeSet<u64>,
    call_targets: BTreeSet<u64>,
    /// Records longer than any instruction.
    long: Vec<(u64, u64)>,
}

impl<'a> Maps<'a> {
    /// `None` when the graph is not consistent enough for any proof: a
    /// block whose edges differ from its last instruction's, a repeated
    /// instruction address or an instruction end past the address space.
    fn new(graph: &'a FunctionGraph) -> Option<Self> {
        let mut records = BTreeMap::new();
        let mut incoming: Incoming = BTreeMap::new();
        let mut block_starts = BTreeSet::new();
        let mut long = Vec::new();
        for block in &graph.blocks {
            if block.instructions.last()?.successors != block.successors {
                return None;
            }
            block_starts.insert(block.start);
            for record in &block.instructions {
                #[cfg(test)]
                WORK.with(|work| work.set(work.get() + 1));
                let end = record.address.checked_add(u64::from(record.size))?;
                if records.insert(record.address, record).is_some() {
                    return None;
                }
                if u64::from(record.size) > MAX_INSTRUCTION_BYTES {
                    long.push((record.address, end));
                }
                for &target in &record.successors {
                    incoming.entry(target).or_default().push(record.address);
                }
            }
        }
        Some(Self {
            records,
            incoming,
            block_starts,
            call_targets: graph.call_targets.iter().copied().collect(),
            long,
        })
    }

    fn end(record: &InstructionRecord) -> u64 {
        // Checked in `new`.
        record.address + u64::from(record.size)
    }

    /// The addresses of the records that overlap `range`.
    fn overlapping(&self, range: Range<u64>) -> impl Iterator<Item = u64> + '_ {
        let short = self
            .records
            .range(range.start.saturating_sub(MAX_INSTRUCTION_BYTES)..range.end)
            .filter(move |(_, record)| Self::end(record) > range.start)
            .map(|(&address, _)| address);
        let long = self
            .long
            .iter()
            .filter(move |&&(start, end)| start < range.end && end > range.start)
            .map(|&(start, _)| start);
        short.chain(long)
    }
}

/// No alternate transfer may enter the guard branch or table setup, even
/// at a byte between recorded instruction starts.
fn check_protected(maps: &Maps<'_>, setup: &Setup<'_>, protected: &Range<u64>) -> Option<()> {
    let allowed: BTreeSet<_> = setup
        .setup
        .instructions
        .iter()
        .map(|r| r.address)
        .chain([setup.guard.ip()])
        .collect();
    let permitted = |address: u64| address == setup.compare.ip() || allowed.contains(&address);
    if maps.call_targets.range(protected.clone()).next().is_some()
        || maps
            .block_starts
            .range(protected.clone())
            .any(|&start| start != setup.setup.start)
        || maps
            .overlapping(protected.clone())
            .any(|address| !permitted(address))
    {
        return None;
    }
    for (&target, sources) in maps.incoming.range(protected.clone()) {
        for &source in sources {
            #[cfg(test)]
            WORK.with(|work| work.set(work.get() + 1));
            let end = Maps::end(maps.records.get(&source)?);
            if !allowed.contains(&target)
                || !permitted(source)
                || source == setup.jump.ip()
                || end != target
            {
                return None;
            }
        }
    }
    Some(())
}

/// Track the table's base backwards to an exact RIP-relative LEA on every
/// incoming path. The reverse walk visits each decoded instruction once.
/// A second LEA is accepted only if it proves the same address.
fn prove_base(
    maps: &Maps<'_>,
    owner: &Range<u64>,
    entry: u64,
    start: u64,
    base: Register,
) -> Option<u64> {
    let (records, incoming, call_targets) = (&maps.records, &maps.incoming, &maps.call_targets);
    let mut work = vec![start];
    let mut visited = BTreeSet::new();
    let mut proved = None;
    let mut used = InstructionInfoFactory::new();
    while let Some(address) = work.pop() {
        if !visited.insert(address) {
            continue;
        }
        #[cfg(test)]
        WORK.with(|work| work.set(work.get() + 1));
        let record = records.get(&address)?;
        let instruction = decode_any(record)?;
        let end = instruction.next_ip();
        if !owner.contains(&address)
            || end > owner.end
            || incoming
                .range(address.checked_add(1)?..end)
                .next()
                .is_some()
            || call_targets
                .range(address.checked_add(1)?..end)
                .next()
                .is_some()
        {
            return None;
        }
        if instruction.code() == Code::Lea_r64_m
            && instruction.op0_register() == base
            && instruction.memory_base() == Register::RIP
            && decode(record).is_some()
        {
            let resolved = instruction.ip_rel_memory_address();
            if proved.is_some_and(|old| old != resolved) {
                return None;
            }
            proved = Some(resolved);
            continue;
        }
        if matches!(
            instruction.flow_control(),
            FlowControl::Call | FlowControl::IndirectCall
        ) || entry == address
            || call_targets.contains(&address)
            || used
                .info(&instruction)
                .used_registers()
                .iter()
                .any(|access| {
                    access.register().full_register() == base
                        && !matches!(
                            access.access(),
                            OpAccess::Read | OpAccess::CondRead | OpAccess::None
                        )
                })
        {
            return None;
        }
        work.extend(incoming.get(&address)?);
    }
    proved
}

fn exact_guard_edges(successors: &[u64], guard: &Instruction) -> bool {
    successors.len() == 2
        && successors.contains(&guard.next_ip())
        && successors.contains(&guard.near_branch_target())
}

fn is_gpr64(register: Register) -> bool {
    (Register::RAX..=Register::R15).contains(&register)
}

fn register_pair(instruction: &Instruction, destination: Register, source: Register) -> bool {
    instruction.op0_kind() == OpKind::Register
        && instruction.op1_kind() == OpKind::Register
        && instruction.op0_register() == destination
        && instruction.op1_register() == source
}

fn register_name(register: Register) -> String {
    format!("{register:?}").to_ascii_lowercase()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{AnalysisStatus, BoundaryConfidence, Limits};

    const ENTRY: u64 = 0x2000;
    const LOOP: u64 = 0x2007;
    const COMPARE: u64 = 0x200a;
    const GUARD: u64 = 0x2011;
    const SETUP: u64 = 0x2013;
    const CASE: u64 = 0x2060;
    const BASE: u64 = 0x1000;
    const TABLE: u64 = BASE + 0x14fca4;

    fn record(address: u64, bytes: &[u8], successors: &[u64]) -> InstructionRecord {
        InstructionRecord {
            address,
            size: bytes.len() as u32,
            bytes: crate::analysis::RecordBytes::new(&bytes),
            text: String::new(),
            flow: Default::default(),
            successors: successors.into(),
            thumb_it: None,
            jump_table: None,
            go_call: None,
            pe_import: None,
            xbe_kernel_import: None,
        }
    }

    fn next(address: u64, bytes: &[u8]) -> InstructionRecord {
        record(address, bytes, &[address + bytes.len() as u64])
    }

    fn block(instructions: Vec<InstructionRecord>) -> Block {
        Block {
            start: instructions[0].address,
            successors: instructions.last().unwrap().successors.clone(),
            instructions,
        }
    }

    fn fixture() -> FunctionGraph {
        let entry = block(vec![next(
            ENTRY,
            &[0x4c, 0x8d, 0x15, 0xf9, 0xef, 0xff, 0xff],
        )]);
        let mut guard = record(GUARD, &[0x73, 0xf4], &[LOOP, SETUP]);
        guard.flow = "conditional_branch".into();
        let loop_block = block(vec![
            next(LOOP, &[0x0f, 0x1f, 0x00]),
            next(COMPARE, &[0x49, 0x81, 0xf8, 0, 1, 0, 0]),
            guard,
        ]);
        let mut address = SETUP;
        let mut instructions: Vec<_> = [
            &[0x4d, 0x8d, 0x48, 0x1f][..],                  // lea r9,[r8+31]
            &[0x49, 0x83, 0xe1, 0xe0],                      // and r9,-32
            &[0x4d, 0x8b, 0xd9],                            // mov r11,r9
            &[0x49, 0xc1, 0xeb, 0x05],                      // shr r11,5
            &[0x47, 0x8b, 0x9c, 0x9a, 0xa4, 0xfc, 0x14, 0], // mov r11d,[r10+r11*4+0x14fca4]
            &[0x4d, 0x03, 0xda],                            // add r11,r10
        ]
        .into_iter()
        .map(|bytes| {
            let r = next(address, bytes);
            address += u64::from(r.size);
            r
        })
        .collect();
        instructions.push(record(address, &[0x41, 0xff, 0xe3], &[]));
        FunctionGraph {
            schema_version: 1,
            stage: String::new(),
            format: "pe".to_owned(),
            architecture: "x86_64".to_owned(),
            arm_mode: None,
            entry: ENTRY,
            limits: Limits {
                max_instructions: 128,
                max_blocks: 32,
            },
            status: AnalysisStatus::Partial,
            boundary_confidence: BoundaryConfidence::Verified,
            instruction_count: 12,
            blocks: vec![
                entry,
                loop_block,
                block(instructions),
                block(vec![record(CASE, &[0xc3], &[])]),
            ],
            exception_cleanup: None,
            call_targets: Vec::new(),
            warnings: Vec::new(),
        }
    }

    fn prove(graph: &FunctionGraph) -> Option<Dispatch> {
        prove_with(graph, &Maps::new(graph)?)
    }

    fn prove_with(graph: &FunctionGraph, maps: &Maps<'_>) -> Option<Dispatch> {
        let setup = guarded_setup(graph, &graph.blocks[1])?;
        finish(
            graph,
            maps,
            &setup,
            ENTRY..0x2100,
            |address, length| {
                (address == TABLE).then(|| {
                    (
                        0x100,
                        ((CASE - BASE) as u32).to_le_bytes().repeat(length / 4),
                    )
                })
            },
            |address| address == CASE,
        )
    }

    #[test]
    fn proves_rounded_input_range_and_rechecks_the_expanded_graph() {
        let mut graph = fixture();
        let first = prove(&graph).unwrap();
        assert_eq!(first.evidence.entries.len(), 9);
        assert!(
            first
                .evidence
                .entries
                .iter()
                .enumerate()
                .all(|(index, row)| row.index as usize == index
                    && row.entry_address == TABLE + index as u64 * ROW_BYTES
                    && row.target_address == CASE)
        );
        assert_eq!(first.evidence.guard_address, GUARD);
        assert_eq!(first.evidence.default_address, Some(LOOP));
        assert!(matches!(
            first.evidence.selector_proof,
            Some(SelectorProof::RoundedUnsigned {
                input_upper_bound: 255,
                addend: 31,
                shift: 5,
                ..
            })
        ));
        let setup = &mut graph.blocks[2];
        setup.instructions.last_mut().unwrap().successors = smallvec::smallvec![CASE];
        setup.successors = smallvec::smallvec![CASE];
        assert!(prove(&graph).is_some());

        let mut modified = fixture();
        modified.blocks[1].instructions[1].bytes =
            crate::analysis::RecordBytes::from_hex("4981f821000000").unwrap();
        assert_eq!(prove(&modified).unwrap().evidence.entries.len(), 2);
    }

    #[test]
    fn rejects_wrong_bounds_arithmetic_and_entry_seeds() {
        for (block, instruction, bytes) in [
            (1, 1, "4981f801020000"),   // bounded work limit exceeded
            (1, 2, "7df4"),             // signed JGE
            (2, 0, "4d8d481e"),         // wrong rounding addend
            (2, 1, "4983e1f0"),         // inconsistent mask
            (2, 2, "4d8bda"),           // MOV from base instead of rounded selector
            (2, 3, "49c1fb05"),         // arithmetic shift
            (2, 4, "478b9c5aa4fc1400"), // wrong scale
            (1, 0, "4d31d2"),           // XOR clears the base on loop ingress
        ] {
            let mut graph = fixture();
            graph.blocks[block].instructions[instruction].bytes =
                crate::analysis::RecordBytes::from_hex(bytes).unwrap();
            assert!(prove(&graph).is_none(), "{block}/{instruction}: {bytes}");
        }
        for target in [COMPARE, GUARD, GUARD + 1, SETUP, SETUP + 1] {
            let mut graph = fixture();
            graph.call_targets.push(target);
            assert!(prove(&graph).is_none(), "{target:#x}");
        }
        let mut graph = fixture();
        graph.blocks[0].instructions[0].successors.push(SETUP);
        graph.blocks[0].successors.push(SETUP);
        assert!(prove(&graph).is_none());

        let mut graph = fixture();
        graph.blocks[2].instructions.last_mut().unwrap().successors = smallvec::smallvec![CASE + 1];
        graph.blocks[2].successors = smallvec::smallvec![CASE + 1];
        assert!(prove(&graph).is_none());
    }

    #[test]
    fn rejects_a_table_overlapping_code_or_a_non_executable_case() {
        let mut graph = fixture();
        graph
            .blocks
            .push(block(vec![record(TABLE - 1, &[0xeb, 0], &[])]));
        assert!(prove(&graph).is_none());

        let graph = fixture();
        let setup = guarded_setup(&graph, &graph.blocks[1]).unwrap();
        assert!(
            finish(
                &graph,
                &Maps::new(&graph).unwrap(),
                &setup,
                ENTRY..0x2100,
                |_, length| { Some((0, ((CASE - BASE) as u32).to_le_bytes().repeat(length / 4))) },
                |_| false
            )
            .is_none()
        );
    }
    /// The fixture with `extra` one-instruction blocks away from the switch.
    fn padded_fixture(extra: u64) -> FunctionGraph {
        let mut graph = fixture();
        for index in 0..extra {
            graph
                .blocks
                .push(block(vec![record(0x4000 + index, &[0xc3], &[])]));
        }
        graph
    }

    /// P2-M7: the guard candidates of one function share its instruction
    /// maps instead of rebuilding them.
    #[test]
    fn guard_candidates_share_the_whole_function_maps() {
        const EXTRA: u64 = 2000;
        const CANDIDATES: u64 = 50;
        let graph = padded_fixture(EXTRA);
        WORK.with(|work| work.set(0));
        // As `jump_table::infer_all` does: one set of maps per graph.
        let maps = Maps::new(&graph).unwrap();
        for _ in 0..CANDIDATES {
            assert!(prove_with(&graph, &maps).is_some());
        }
        let work = WORK.with(std::cell::Cell::get);
        // One pass over the function, then a few instructions per candidate.
        assert!(
            work <= EXTRA + 64 + CANDIDATES * 32,
            "{work} records visited"
        );
    }
}
