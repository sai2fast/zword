//! Globals and data symbols under the use-types layer (`PassSet::USE_TYPES`,
//! profile bit 37): each case is a synthetic function printed under the
//! dispatcher before the layer and under `current()`. The expected text is
//! worked out from the listing beside the case: what C computes from the
//! new text is the value the old text states.

use super::calls::{Callee, CalleeSource, Prototype};
use super::emit::tests::{check_citations, side};
use super::pipeline::{self, Output};
use super::profile::{self, SemanticProfile};
use super::protos;
use super::ssa_build::tests::{
    absolute, add, constant, instruction, load, read, straight_line, write,
};
use crate::ir::CallConvention;
use crate::ir::{ControlTarget, Effect, FunctionIr, LiftStatus};
use crate::pe_import_calls::{PeImportTransfer, PeImportUse};
use crate::pe_metadata::{PeImportTable, PeImportTarget, PeString};

/// A PE image's imports, typed by the embedded prototype database.
struct Imports;

impl CalleeSource for Imports {
    fn prototype(&self, callee: &Callee<'_>) -> Option<Prototype> {
        let Callee::Import {
            library,
            name: Some(name),
            ..
        } = *callee
        else {
            return None;
        };
        let family = protos::Family::for_format("pe")?;
        let found = protos::lookup(family, Some(library), name)?;
        super::callees::convert(found.prototype, "pe", "x86_64")
    }
}

fn import(slot: u64, library: &str, name: &str) -> PeImportTransfer {
    PeImportTransfer {
        use_site: PeImportUse {
            slot_address: slot,
            load_address: 0,
            setup_address: None,
        },
        target: PeImportTarget {
            slot_address: slot,
            iat_file_offset: 0x800,
            descriptor_file_offset: 0x700,
            lookup_file_offset: 0x780,
            library: PeString {
                text: library.to_owned(),
                file_offset: 0x900,
            },
            name: Some(PeString {
                text: name.to_owned(),
                file_offset: 0x910,
            }),
            ordinal: None,
            table: PeImportTable::Ordinary,
        },
    }
}

/// Instructions at consecutive addresses from 0x1000.
#[derive(Default)]
struct Program {
    instructions: Vec<crate::ir::InstructionIr>,
}

impl Program {
    fn next(&self) -> u64 {
        0x1000 + self.instructions.len() as u64
    }

    fn push(&mut self, effect: Effect) -> &mut Self {
        let address = self.next();
        self.instructions
            .push(instruction(address, LiftStatus::Exact, vec![effect]));
        self
    }

    fn set(&mut self, root: &str, value: u64) -> &mut Self {
        self.push(write(root, constant(value)))
    }

    fn adjust(&mut self, root: &str, by: i64) -> &mut Self {
        self.push(write(root, add(read(root), constant(by as u64))))
    }

    /// `*(uint64_t*)(base + offset) = root`.
    fn store64(&mut self, base: &str, offset: i64, root: &str) -> &mut Self {
        self.push(Effect::Write {
            destination: super::ssa_build::tests::memory(
                super::ssa_build::tests::based(base, offset),
                64,
            ),
            value: read(root),
            zero_extend_upper: false,
        })
    }

    /// `to = *(uint64_t*)address`.
    fn load64(&mut self, to: &str, address: u64) -> &mut Self {
        self.push(write(to, load(absolute(address))))
    }

    fn import_call(&mut self, slot: u64, library: &str, name: &str) -> &mut Self {
        let address = self.next();
        let mut call = instruction(
            address,
            LiftStatus::Partial,
            vec![Effect::AbiCall {
                target: ControlTarget::Indirect {
                    value: load(absolute(slot)),
                },
                convention: CallConvention::MicrosoftX64,
                link_address: None,
                go_evidence: None,
            }],
        );
        call.pe_import = Some(Box::new(import(slot, library, name)));
        self.instructions.push(call);
        self
    }

    fn ret(&mut self) -> &mut Self {
        self.push(Effect::Return { stack_pop_bytes: 0 })
    }

    fn ir(&self) -> FunctionIr {
        straight_line(self.instructions.clone())
    }
}

fn decompile(ir: &FunctionIr, dispatcher: &'static SemanticProfile) -> Output {
    let options = super::ssa_build::BuildOptions {
        call_results: true,
        ..Default::default()
    };
    pipeline::native(
        ir.clone(),
        Some(side("pe", "x86_64")),
        dispatcher,
        &options,
        &Imports,
    )
}

/// The text before the layer and with it.
fn texts(name: &str, ir: &FunctionIr) -> (String, String) {
    let before = decompile(ir, profile::before_use_types_alone());
    let after = decompile(ir, profile::current_alone());
    assert!(after.profile.has_use_types());
    assert!(!before.profile.has_use_types());
    assert_eq!(after.decompilation.status, before.decompilation.status);
    check_citations(name, &after);
    (before.decompilation.text(), after.decompilation.text())
}

fn has(text: &str, line: &str) {
    assert!(
        text.lines().any(|candidate| candidate.trim() == line),
        "missing `{line}` in:\n{text}"
    );
}

/// G1: a global only read, and read only as the `LPARAM` argument of
/// `SendMessageW`, holds an `LPARAM`: it is declared so, and the call
/// passes the same 64 bits.
#[test]
fn a_global_passed_only_as_lparam_is_an_lparam() {
    let mut program = Program::default();
    program
        .adjust("rsp", -0x28)
        .set("rdx", 0x143)
        .set("r8", 0)
        .load64("r9", 0x1_4000_5000)
        .import_call(0x1_4000_3000, "USER32.dll", "SendMessageW")
        .adjust("rsp", 0x28)
        .ret();
    let (before, after) = texts("lparam", &program.ir());
    has(&before, "extern uint64_t g_140005000;");
    has(&after, "extern LPARAM g_140005000;");
    assert!(
        after.contains("SendMessageW(rcx, 0x143, 0, g_140005000)"),
        "{after}"
    );
    assert!(!after.contains("uint64_t g_"), "{after}");
}

/// G1: the `LPARAM` of `SendDlgItemMessageW` is its fifth argument, which
/// the caller stores to the stack: a global stored there only is an
/// `LPARAM` too (notepad's 0x14000cec0).
#[test]
fn a_global_passed_as_a_stack_lparam_is_an_lparam() {
    let mut program = Program::default();
    program
        .adjust("rsp", -0x38)
        .set("rdx", 0x101)
        .set("r8", 0x143)
        .set("r9", 0)
        .load64("rax", 0x1_4000_5000)
        .store64("rsp", 0x20, "rax")
        .import_call(0x1_4000_3000, "USER32.dll", "SendDlgItemMessageW")
        .adjust("rsp", 0x38)
        .ret();
    let (before, after) = texts("stack-lparam", &program.ir());
    has(&before, "extern uint64_t g_140005000;");
    has(&after, "extern LPARAM g_140005000;");
    assert!(after.contains("0x143, 0, g_140005000)"), "{after}");
}

/// G1: a global read once as an `LPARAM` argument and once as an integer
/// operand keeps its width-only type: the second read is no `LPARAM`.
#[test]
fn a_global_also_read_as_a_number_keeps_its_width() {
    let mut program = Program::default();
    program
        .adjust("rsp", -0x28)
        .set("rdx", 0x143)
        .set("r8", 0)
        .load64("r9", 0x1_4000_5000)
        .import_call(0x1_4000_3000, "USER32.dll", "SendMessageW")
        .load64("rax", 0x1_4000_5000)
        .push(write("rax", add(read("rax"), constant(1))))
        .adjust("rsp", 0x28)
        .ret();
    let (_, after) = texts("lparam-number", &program.ir());
    assert!(!after.contains("LPARAM g_"), "{after}");
}

/// One ELF x86-64 block of instruction bytes from 0x1000, without calls.
fn elf_block(rest: &[&[u8]]) -> crate::analysis::FunctionGraph {
    let mut graph = super::macho_cleanup::tests::fixture();
    graph.architecture = "x86_64".to_owned();
    graph.format = "elf".to_owned();
    graph.exception_cleanup = None;
    graph.status = crate::analysis::AnalysisStatus::Complete;
    graph.entry = 0x1000;
    graph.warnings.clear();
    graph.call_targets.clear();
    let template = graph.blocks[0].instructions[0].clone();
    let mut records = Vec::new();
    let mut address = 0x1000;
    for bytes in rest {
        let mut record = template.clone();
        record.address = address;
        record.size = bytes.len() as u32;
        record.bytes = crate::analysis::RecordBytes::new(&bytes);
        record.flow = "next".into();
        record.text = String::new();
        record.successors.clear();
        address += bytes.len() as u64;
        records.push(record);
    }
    graph.instruction_count = records.len();
    graph.blocks = vec![crate::analysis::Block {
        start: 0x1000,
        instructions: records,
        successors: smallvec::SmallVec::new(),
    }];
    graph.limits.max_instructions = 4096;
    graph.limits.max_blocks = 256;
    graph
}

/// The text of an ELF block before the layer and with it.
fn elf_texts(rest: &[&[u8]]) -> (String, String) {
    let graph = elf_block(rest);
    let run = |dispatcher: &'static SemanticProfile| {
        let selected = profile::for_graph(dispatcher, &graph);
        let options = super::ssa_build::BuildOptions {
            call_results: true,
            ..Default::default()
        };
        let ir = crate::ir::lift_function_for_schema(&graph, selected.ir_schema);
        let side = pipeline::GraphSideInfo::for_semantics(&graph, selected, &Imports);
        pipeline::native(ir, side, selected, &options, &Imports)
    };
    let before = run(profile::before_use_types_alone());
    let after = run(profile::current_alone());
    assert!(after.profile.has_use_types());
    assert_eq!(after.decompilation.status, before.decompilation.status);
    (before.decompilation.text(), after.decompilation.text())
}

const RET: &[u8] = &[0xc3];

/// G8: a 32-bit global read only by a signed comparison is `int32_t`, and
/// the comparison reads it without a cast.
#[test]
fn a_global_read_as_a_signed_number_is_int32() {
    let (before, after) = elf_texts(&[
        &[0x83, 0x3c, 0x25, 0x00, 0x30, 0x00, 0x00, 0x01], // cmp dword [0x3000], 1
        &[0x0f, 0x9f, 0xc0],                               // setg al
        &[0x0f, 0xb6, 0xc0],                               // movzx eax, al
        RET,
    ]);
    has(&before, "extern uint32_t g_3000;");
    assert!(before.contains("(int32_t)g_3000 > 1"), "{before}");
    has(&after, "extern int32_t g_3000;");
    assert!(after.contains("g_3000 > 1"), "{after}");
    assert!(!after.contains("(int32_t)g_3000"), "{after}");
}

/// G8: a global also added to keeps `uint32_t`: a signed addition could
/// overflow, which C leaves undefined.
#[test]
fn a_signed_global_also_added_to_stays_unsigned() {
    let (_, after) = elf_texts(&[
        &[0x83, 0x3c, 0x25, 0x00, 0x30, 0x00, 0x00, 0x01], // cmp dword [0x3000], 1
        &[0x0f, 0x9f, 0xc0],                               // setg al
        &[0x0f, 0xb6, 0xc0],                               // movzx eax, al
        &[0x8b, 0x14, 0x25, 0x00, 0x30, 0x00, 0x00],       // mov edx, [0x3000]
        &[0x83, 0xc2, 0x01],                               // add edx, 1
        &[0x89, 0x14, 0x25, 0x00, 0x30, 0x00, 0x00],       // mov [0x3000], edx
        RET,
    ]);
    has(&after, "extern uint32_t g_3000;");
}

/// G7: a list's tail kept in a global (`g_6b918` of tar's 0x2a4c0): the
/// node appended is stored to the global, and the old tail loaded from it
/// is a node too (its `next` is written). The global joins both into one
/// structure pointer group and is declared that pointer, so its loads and
/// stores print no casts.
#[test]
fn a_list_tail_global_is_a_structure_pointer() {
    let (before, after) = elf_texts(&[
        &[0x48, 0x8b, 0x04, 0x25, 0x00, 0x30, 0x00, 0x00], // mov rax, [0x3000]
        &[0x48, 0xc7, 0x07, 0x00, 0x00, 0x00, 0x00],       // mov qword [rdi], 0
        &[0x48, 0x89, 0x47, 0x08],                         // mov [rdi+8], rax
        &[0xc7, 0x47, 0x10, 0x01, 0x00, 0x00, 0x00],       // mov dword [rdi+0x10], 1
        &[0x48, 0x89, 0x38],                               // mov [rax], rdi
        &[0x48, 0x89, 0x3c, 0x25, 0x00, 0x30, 0x00, 0x00], // mov [0x3000], rdi
        RET,
    ]);
    assert!(before.contains("extern uint64_t g_3000;"), "{before}");
    has(&after, "extern struct s_1000_1 *g_3000;");
    has(&after, "g_3000 = rdi;");
    assert!(!after.contains("g_3000 = (uint64_t)"), "{after}");
}
