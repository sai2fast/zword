//! The loads-read-once layer (`PassSet::LOADS_READ_ONCE`, profile bit 45,
//! issue #46): a load whose value the text writes out to a temporary is
//! read once, and every reader reads the variable. Each case is a PE or ELF
//! x86-64 function given by its instruction bytes, printed under the
//! dispatcher before the layer and under `current()`.

use super::pipeline;
use super::profile;
use crate::analysis::{AnalysisStatus, Block, FunctionGraph};

const ENTRY: u64 = 0x1_8000_1000;
const RET: &[u8] = &[0xc3];

/// One block of instruction bytes from `ENTRY`, ending in `ret`.
fn block(format: &str, instructions: &[&[u8]]) -> FunctionGraph {
    let mut graph = super::macho_cleanup::tests::fixture();
    graph.architecture = "x86_64".to_owned();
    graph.format = format.to_owned();
    graph.exception_cleanup = None;
    graph.status = AnalysisStatus::Complete;
    graph.entry = ENTRY;
    graph.warnings.clear();
    graph.call_targets.clear();
    let template = graph.blocks[0].instructions[0].clone();
    let mut records = Vec::new();
    let mut address = ENTRY;
    for &bytes in instructions {
        let mut record = template.clone();
        record.address = address;
        record.size = bytes.len() as u32;
        record.bytes = crate::analysis::RecordBytes::new(bytes);
        record.text = String::new();
        record.successors.clear();
        address += bytes.len() as u64;
        if bytes == RET {
            record.flow = "return".into();
        } else {
            record.flow = "next".into();
            record.successors.push(address);
        }
        records.push(record);
    }
    graph.instruction_count = records.len();
    graph.blocks = vec![Block {
        start: ENTRY,
        instructions: records,
        successors: smallvec::SmallVec::new(),
    }];
    graph.limits.max_instructions = 4096;
    graph.limits.max_blocks = 256;
    graph
}

/// The text before the layer and with it.
fn texts(format: &str, instructions: &[&[u8]]) -> (String, String) {
    let graph = block(format, instructions);
    let before = pipeline::run(
        &graph,
        &pipeline::Context::for_profile(profile::before_loads_read_once()),
    );
    let after = pipeline::run(&graph, &pipeline::Context::current());
    assert!(after.profile.has_loads_read_once(), "{:?}", after.profile);
    assert!(
        !before.profile.has_loads_read_once(),
        "{:?}",
        before.profile
    );
    assert_eq!(
        profile::without_loads_read_once(profile::without_strict_tables(
            profile::without_argument_evidence(after.profile)
        )),
        before.profile
    );
    assert_eq!(after.decompilation.status, before.decompilation.status);
    (before.decompilation.text(), after.decompilation.text())
}

fn body(text: &str) -> Vec<&str> {
    text.lines()
        .map(str::trim)
        .skip_while(|line| !line.contains("sub_180001000("))
        .skip(1)
        .take_while(|&line| line != "}")
        .collect()
}

fn reads(text: &str, field: &str) -> usize {
    body(text)
        .iter()
        .map(|line| line.matches(field).count())
        .sum()
}

/// The reproducer of issue #46 (`copy_last`, MASM encodings):
/// `xor eax, eax; mov [rdx], rax; mov eax, [r8]; mov [rdx], eax;
/// mov eax, [r8+4]; mov [rdx+4], eax; ret`.
const COPY_LAST: &[&[u8]] = &[
    &[0x33, 0xc0],
    &[0x48, 0x89, 0x02],
    &[0x41, 0x8b, 0x00],
    &[0x89, 0x02],
    &[0x41, 0x8b, 0x40, 0x04],
    &[0x89, 0x42, 0x04],
    RET,
];

#[test]
fn a_load_written_out_to_a_temporary_is_not_read_again() {
    // `mov eax, [r8+4]` is read by the store to `[rdx+4]` and by the
    // return. The return reads it after that store, which may write the
    // loaded bytes, so the returned value is written out to a temporary
    // before the store; the store must read that one load too, not
    // memory again.
    let (before, after) = texts("pe", COPY_LAST);
    // Before the layer: the field is read twice.
    assert_eq!(reads(&before, "field_4"), 2, "{before}");
    assert!(body(&before).contains(&"rdx[1] = r8->field_4;"), "{before}");
    // With it: once, into the variable both readers read.
    assert_eq!(reads(&after, "field_4"), 1, "{after}");
    assert_eq!(
        body(&after),
        [
            "*(uint64_t*)rdx = 0;",
            "*rdx = r8->field_0;",
            "uint32_t v1 = r8->field_4; // eax",
            "rdx[1] = v1;",
            "return v1;",
        ],
        "{after}"
    );
    // The same bytes in an ELF image.
    let (before, after) = texts("elf", COPY_LAST);
    assert_eq!(reads(&before, "field_4"), 2, "{before}");
    assert_eq!(reads(&after, "field_4"), 1, "{after}");
}

#[test]
fn a_load_whose_readers_are_all_in_place_is_still_read_at_each() {
    // `mov eax, [r8]; mov ecx, eax; shl ecx, 3; add eax, ecx; ret`: both
    // readers are folded into the returned expression and nothing writes
    // memory before it, so no reader is written out and the text is the
    // same as before the layer: the load is read at each reader.
    let (before, after) = texts(
        "pe",
        &[
            &[0x41, 0x8b, 0x00],
            &[0x8b, 0xc8],
            &[0xc1, 0xe1, 0x03],
            &[0x03, 0xc1],
            RET,
        ],
    );
    assert_eq!(before, after);
    assert_eq!(body(&after), ["return *r8 + (*r8 << 3);"], "{after}");
}

#[test]
fn a_load_with_one_reader_written_out_is_unchanged() {
    // `mov eax, [r8+4]; mov [rdx], ecx; ret`: the returned load is written
    // out before the store, but nothing else reads it, so the text reads
    // it once either way.
    let (before, after) = texts("pe", &[&[0x41, 0x8b, 0x40, 0x04], &[0x89, 0x0a], RET]);
    assert_eq!(before, after);
    assert_eq!(
        body(&after),
        ["uint64_t v1 = r8[1]; // eax", "*rdx = rcx;", "return v1;"],
        "{after}"
    );
}
