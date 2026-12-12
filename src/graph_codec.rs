//! Compact binary encoding of one function graph for batch containers.
//!
//! A graph's artifact ID is the SHA-256 of its JSON manifest, which records
//! the SHA-256 of every JSON block. This encoding keeps the values those
//! documents are made of and nothing derivable from them; the reader decodes
//! the graph, writes its JSON manifest and blocks again, and serves them only
//! if the manifest has the pinned ID. Nothing is read from the input binary.
//!
//! The values are split into four streams, each stored under its own
//! container column so that similar bytes of neighbouring functions deflate
//! together:
//!
//! ```text
//! structure  LEB128 varints and flag bytes: counts, addresses as zigzag
//!            deltas from the address they are expected at, the fields of
//!            an instruction its model does not predict, and the length of
//!            every string
//! bytes      the original instruction bytes, back to back
//! text       the instruction texts the model does not predict
//! extra      the other strings (stage, format, architecture, warnings,
//!            any flow label outside the table) and the rare evidence
//!            records (Thumb IT slots, jump tables, Go calls, PE imports)
//!            as JSON. Version 3 also stores the exception evidence here;
//!            its ordinary block count partitions the unchanged block stream.
//! ```
//!
//! An instruction is expected where the previous one of its block ends, the
//! first one at its block's start, and a block where the previous block's
//! last instruction ends. A successor list is one of a few patterns relative
//! to the instruction's own address and end, or listed explicitly.
//!
//! An x86 or AArch64 graph has an instruction model: the reader decodes
//! each instruction's bytes with a decoder pinned outside this crate
//! (iced-x86, or yaxpeax-arm for A64), and takes the instruction's size,
//! text (iced's MASM formatter with default options, or yaxpeax's display,
//! as the analyzer spells them), flow, and successors from the decoded
//! instruction unless the instruction's flags say the field is stored. The
//! mapping from a decoded instruction to a flow label is this module's own
//! copy, fixed with the model. The writer stores every field the model does not reproduce
//! exactly, so the model only ever saves bytes; zword's own decoders are
//! never used, so a change to them cannot change what a stored graph
//! decodes to. Every graph encodes; the writer still decodes what it
//! encoded and checks that it reproduces the graph's ID before relying on
//! the encoding, and the reader checks the ID again.

use anyhow::{Context, Result, bail, ensure};
use iced_x86::{Decoder, DecoderOptions, FlowControl, Formatter, MasmFormatter, OpKind};
use yaxpeax_arch::{Decoder as _, U8Reader};
use yaxpeax_arm::armv8::a64::{InstDecoder, Opcode, Operand};

use crate::analysis::{
    AnalysisStatus, Block, BoundaryConfidence, ExceptionCleanup, ExceptionCleanupEvidence, Flow,
    FunctionGraph, InstructionRecord, InstructionSet, Limits, RecordBytes, Successors,
};
use crate::arm32::ArmMode;

/// First byte of the header a container keeps beside the artifact ID.
pub(crate) const GRAPH_CODEC_VERSION: u8 = 2;
const EXCEPTION_GRAPH_CODEC_VERSION: u8 = 3;
/// The most instructions and blocks one decoded graph may hold. Analysis
/// limits are far lower; these bound what a hostile stream can request.
const MAX_INSTRUCTIONS: usize = 1 << 20;
const MAX_BLOCKS: usize = 1 << 20;
const MAX_LIST: usize = 1 << 20;
/// The longest string one field may hold.
const MAX_STRING_BYTES: usize = 1 << 20;
/// The longest instruction of any model: x86's.
const MAX_INSTRUCTION_BYTES: usize = 15;

/// Flow labels the analyzer writes, by code. Code 0 spells the label out.
const FLOWS: [&str; 14] = [
    "next",
    "call",
    "indirect_call",
    "conditional_branch",
    "branch",
    "indirect_branch",
    "return",
    "trap",
    "transaction",
    "thumb_it",
    "thumb_it_invalid",
    "thumb_it_conflict",
    "opaque",
    "invalid",
];

/// Instruction flags. A field whose flag is clear is the model's.
const ADDRESS_MOVED: u8 = 1;
/// An evidence byte follows, then the JSON of each record it names.
const HAS_EVIDENCE: u8 = 2;
/// The `bytes` text is not lowercase hexadecimal and is stored as text.
const BYTES_LITERAL: u8 = 4;
const SIZE_LITERAL: u8 = 8;
/// The size differs from the byte count, which follows the size.
const SIZE_DIFFERS: u8 = 16;
const TEXT_LITERAL: u8 = 32;
const FLOW_LITERAL: u8 = 64;
const SUCCESSORS_LITERAL: u8 = 128;
/// Every field stored: an instruction of a graph without a model.
const ALL_LITERAL: u8 = SIZE_LITERAL | TEXT_LITERAL | FLOW_LITERAL | SUCCESSORS_LITERAL;

const EVIDENCE_THUMB_IT: u8 = 1;
const EVIDENCE_JUMP_TABLE: u8 = 2;
const EVIDENCE_GO_CALL: u8 = 4;
const EVIDENCE_PE_IMPORT: u8 = 8;
const EVIDENCE_XBE_KERNEL_IMPORT: u8 = 16;
/// Set on the per-instruction evidence mask byte when the attached evidence
/// records use the compact binary encoding instead of JSON.
const EVIDENCE_BINARY: u8 = 1 << 7;
/// Leading magic byte of binary-encoded [`ExceptionCleanupEvidence`]. Valid
/// JSON objects begin with `{` (or whitespace), never `0x01`.
const EXCEPTION_CLEANUP_BINARY_MAGIC: u8 = 0x01;

/// Successor patterns of an instruction that ends at `next`.
const SUCCESSORS_NONE: u8 = 0;
const SUCCESSORS_NEXT: u8 = 1;
const SUCCESSORS_TARGET: u8 = 2;
const SUCCESSORS_TARGET_NEXT: u8 = 3;
const SUCCESSORS_LISTED: u8 = 4;

/// A block's successors are its last instruction's, or listed.
const BLOCK_SUCCESSORS_LAST: u8 = 0;
const BLOCK_SUCCESSORS_LISTED: u8 = 1;

/// Instruction models.
const MODEL_NONE: u8 = 0;
/// 64-bit x86 code decoded by iced-x86.
const MODEL_X86_64: u8 = 1;
/// 32-bit x86 code decoded by iced-x86.
const MODEL_X86_32: u8 = 2;
/// A64 code decoded by yaxpeax-arm.
const MODEL_A64: u8 = 3;
/// The size of every A64 instruction.
const A64_BYTES: usize = 4;

/// The four streams of one encoded graph.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct Encoded {
    pub structure: Vec<u8>,
    pub bytes: Vec<u8>,
    pub text: Vec<u8>,
    pub extra: Vec<u8>,
    has_exception_cleanup: bool,
}

/// A block's independent starting point in the unchanged graph streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BlockCheckpoint {
    /// Offsets in structure, bytes, text, and extra, in that order.
    pub offsets: [u32; 4],
    /// The seed for the block's first address delta.
    pub expected_block: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BlockIndex {
    pub model: u8,
    /// Ordinary and detached blocks in their original encoding order.
    pub blocks: Vec<BlockCheckpoint>,
}

impl Encoded {
    pub(crate) fn version(&self) -> u8 {
        if self.has_exception_cleanup {
            EXCEPTION_GRAPH_CODEC_VERSION
        } else {
            GRAPH_CODEC_VERSION
        }
    }

    /// The header: the codec version and the length of each stream, in
    /// stream order.
    pub(crate) fn header(&self) -> Vec<u8> {
        let mut header = vec![self.version()];
        for stream in [&self.structure, &self.bytes, &self.text, &self.extra] {
            push_varint(&mut header, stream.len() as u64);
        }
        header
    }
}

/// The stream lengths a header records. Their sum is bounded by `max_total`.
pub(crate) fn parse_header(header: &[u8], max_total: u64) -> Result<[u64; 4]> {
    let mut cursor = Reader::new(header);
    ensure!(
        matches!(
            cursor.byte()?,
            GRAPH_CODEC_VERSION | EXCEPTION_GRAPH_CODEC_VERSION
        ),
        "unsupported graph encoding version"
    );
    let mut lengths = [0_u64; 4];
    let mut total = 0_u64;
    for length in &mut lengths {
        *length = cursor.varint()?;
        total = total
            .checked_add(*length)
            .context("graph encoding stream lengths overflow")?;
    }
    ensure!(
        cursor.is_empty() && total <= max_total,
        "invalid graph encoding header"
    );
    Ok(lengths)
}

/// What the model says about one instruction.
struct Prediction {
    len: usize,
    /// iced decoded no instruction from the bytes.
    invalid: bool,
    flow: &'static str,
    successors: PredictedSuccessors,
}

enum PredictedSuccessors {
    None,
    One([u64; 1]),
    Two([u64; 2]),
}

impl PredictedSuccessors {
    fn as_slice(&self) -> &[u64] {
        match self {
            Self::None => &[],
            Self::One(addresses) => addresses,
            Self::Two(addresses) => addresses,
        }
    }
}

/// Decodes instructions as the analyzer does and spells them.
struct Model {
    /// 64 or 32 for x86, 0 for A64.
    bitness: u32,
    formatter: Option<MasmFormatter>,
    text: String,
    /// Whether to spell the text. A writer that has compared every
    /// predicted text already checks the rest of its encoding without it.
    spell: bool,
}

impl Model {
    fn for_graph(format: &str, architecture: &str) -> u8 {
        match InstructionSet::for_format(format, architecture) {
            Some(InstructionSet::X86) => MODEL_X86_64,
            Some(InstructionSet::X86_32) => MODEL_X86_32,
            Some(InstructionSet::Aarch64) => MODEL_A64,
            _ => MODEL_NONE,
        }
    }

    fn new(model: u8, spell: bool) -> Result<Option<Self>> {
        let bitness = match model {
            MODEL_NONE => return Ok(None),
            MODEL_X86_64 => 64,
            MODEL_X86_32 => 32,
            MODEL_A64 => 0,
            _ => bail!("graph encoding has an unknown instruction model"),
        };
        Ok(Some(Self {
            bitness,
            formatter: (bitness != 0 && spell).then(MasmFormatter::new),
            text: String::new(),
            spell,
        }))
    }

    /// Decode the instruction at the start of `window`, at `address`. Its
    /// text is left in `self.text`.
    fn predict(&mut self, address: u64, window: &[u8]) -> Prediction {
        use PredictedSuccessors::{None as NoSuccessors, One, Two};

        if self.bitness == 0 {
            return self.predict_a64(address, window);
        }
        let mut decoder = Decoder::with_ip(self.bitness, window, address, DecoderOptions::NONE);
        let instruction = decoder.decode();
        self.text.clear();
        if let Some(formatter) = &mut self.formatter {
            formatter.format(&instruction, &mut self.text);
        }
        // The analyzer's next address: 32-bit code wraps at 4 GiB.
        let next = if self.bitness == 32 {
            u64::from(instruction.next_ip32())
        } else {
            instruction.next_ip()
        };
        let target = matches!(
            instruction.op0_kind(),
            OpKind::NearBranch16 | OpKind::NearBranch32 | OpKind::NearBranch64
        )
        .then(|| instruction.near_branch_target());
        let (flow, successors) = if instruction.is_invalid() {
            ("invalid", NoSuccessors)
        } else {
            match instruction.flow_control() {
                FlowControl::Next => ("next", One([next])),
                FlowControl::Call => ("call", One([next])),
                FlowControl::IndirectCall => ("indirect_call", One([next])),
                FlowControl::ConditionalBranch => (
                    "conditional_branch",
                    target.map_or(One([next]), |target| Two([target, next])),
                ),
                FlowControl::UnconditionalBranch => (
                    "branch",
                    target.map_or(NoSuccessors, |target| One([target])),
                ),
                FlowControl::IndirectBranch => ("indirect_branch", NoSuccessors),
                FlowControl::Return => ("return", NoSuccessors),
                FlowControl::Interrupt | FlowControl::Exception => ("trap", NoSuccessors),
                FlowControl::XbeginXabortXend => ("transaction", NoSuccessors),
            }
        };
        Prediction {
            len: instruction.len(),
            invalid: instruction.is_invalid(),
            flow,
            successors,
        }
    }

    /// An A64 word: the analyzer decodes at most four bytes, and spells a
    /// word the decoder rejects by its error. Its flow labels follow the
    /// analyzer's table of A64 opcodes as of this model.
    fn predict_a64(&mut self, address: u64, window: &[u8]) -> Prediction {
        use PredictedSuccessors::{None as NoSuccessors, One, Two};
        use std::fmt::Write;
        let len = window.len().min(A64_BYTES);
        let decoded = InstDecoder::default().decode(&mut U8Reader::new(&window[..len]));
        self.text.clear();
        let next = address.wrapping_add(len as u64);
        let (flow, successors) = match &decoded {
            Ok(instruction) => {
                if self.spell {
                    let _ = write!(self.text, "{instruction}");
                }
                let target = instruction
                    .operands
                    .iter()
                    .find_map(|operand| match operand {
                        Operand::PCOffset(offset) => Some(address.wrapping_add_signed(*offset)),
                        _ => None,
                    });
                match instruction.opcode {
                    Opcode::B | Opcode::Bcc(14..=15) | Opcode::BCcc(14..=15) => (
                        "branch",
                        target.map_or(NoSuccessors, |target| One([target])),
                    ),
                    Opcode::BL => ("call", One([next])),
                    Opcode::Bcc(_)
                    | Opcode::BCcc(_)
                    | Opcode::CBZ
                    | Opcode::CBNZ
                    | Opcode::TBZ
                    | Opcode::TBNZ => (
                        "conditional_branch",
                        target.map_or(One([next]), |target| Two([target, next])),
                    ),
                    Opcode::BR
                    | Opcode::BRAA
                    | Opcode::BRAAZ
                    | Opcode::BRAB
                    | Opcode::BRABZ
                    | Opcode::ERET
                    | Opcode::ERETAA
                    | Opcode::ERETAB
                    | Opcode::DRPS => ("indirect_branch", NoSuccessors),
                    Opcode::BLR
                    | Opcode::BLRAA
                    | Opcode::BLRAAZ
                    | Opcode::BLRAB
                    | Opcode::BLRABZ => ("indirect_call", One([next])),
                    Opcode::RET
                    | Opcode::RETAA
                    | Opcode::RETAB
                    | Opcode::RETAASPPC
                    | Opcode::RETABSPPC
                    | Opcode::RETAASPPCR
                    | Opcode::RETABSPPCR => ("return", NoSuccessors),
                    Opcode::UDF
                    | Opcode::SVC
                    | Opcode::HVC
                    | Opcode::SMC
                    | Opcode::BRK
                    | Opcode::HLT
                    | Opcode::DCPS1
                    | Opcode::DCPS2
                    | Opcode::DCPS3 => ("trap", NoSuccessors),
                    Opcode::Invalid => (Self::a64_unknown(len), NoSuccessors),
                    _ => ("next", One([next])),
                }
            }
            Err(error) => {
                if self.spell {
                    let _ = write!(self.text, "{error}");
                }
                (Self::a64_unknown(len), NoSuccessors)
            }
        };
        Prediction {
            len,
            // Every A64 instruction is one word, so its size never depends
            // on how it decodes.
            invalid: len < A64_BYTES,
            flow,
            successors,
        }
    }

    /// The label of a word without a known flow: a whole word may hold an
    /// instruction of an optional extension, a truncated one is invalid.
    fn a64_unknown(len: usize) -> &'static str {
        if len == A64_BYTES {
            "opaque"
        } else {
            "invalid"
        }
    }
}

fn push_varint(out: &mut Vec<u8>, mut value: u64) {
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}

fn zigzag(value: i64) -> u64 {
    ((value << 1) ^ (value >> 63)) as u64
}

fn unzigzag(value: u64) -> i64 {
    ((value >> 1) as i64) ^ -((value & 1) as i64)
}

/// The signed distance from `expected` to `actual`, modulo 2^64.
fn delta(actual: u64, expected: u64) -> u64 {
    zigzag(actual.wrapping_sub(expected) as i64)
}

fn undelta(code: u64, expected: u64) -> u64 {
    expected.wrapping_add(unzigzag(code) as u64)
}

struct Writer<'a> {
    out: &'a mut Encoded,
}

/// Returned by [`encode`] / [`encode_indexed`] when a graph string, record,
/// or list exceeds the decoder's anti-DoS bounds (`MAX_STRING_BYTES`,
/// `MAX_LIST`, `MAX_BLOCKS`) so callers fall back cleanly to raw storage.
#[derive(Debug)]
pub(crate) struct CodecLimitExceeded;

impl std::fmt::Display for CodecLimitExceeded {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("graph encoding exceeds compact codec string or list limit")
    }
}

impl std::error::Error for CodecLimitExceeded {}

impl Writer<'_> {
    fn varint(&mut self, value: u64) {
        push_varint(&mut self.out.structure, value);
    }

    fn byte(&mut self, value: u8) {
        self.out.structure.push(value);
    }

    fn extra(&mut self, value: &[u8]) -> Result<()> {
        if value.len() > MAX_STRING_BYTES {
            return Err(anyhow::Error::new(CodecLimitExceeded));
        }
        self.varint(value.len() as u64);
        self.out.extra.extend_from_slice(value);
        Ok(())
    }

    fn extra_binary(&mut self, encode: impl FnOnce(&mut Vec<u8>)) -> Result<()> {
        let start = self.out.extra.len();
        encode(&mut self.out.extra);
        let len = self.out.extra.len() - start;
        if len > MAX_STRING_BYTES {
            self.out.extra.truncate(start);
            return Err(anyhow::Error::new(CodecLimitExceeded));
        }
        self.varint(len as u64);
        Ok(())
    }

    /// A list of addresses as zigzag deltas, each from the one before,
    /// the first from `base`.
    fn addresses(&mut self, values: &[u64], base: u64) -> Result<()> {
        if values.len() > MAX_LIST {
            return Err(anyhow::Error::new(CodecLimitExceeded));
        }
        self.varint(values.len() as u64);
        let mut previous = base;
        for &value in values {
            self.varint(delta(value, previous));
            previous = value;
        }
        Ok(())
    }

    fn successors(&mut self, successors: &[u64], address: u64, next: u64) -> Result<()> {
        match successors {
            [] => self.byte(SUCCESSORS_NONE),
            [only] if *only == next => self.byte(SUCCESSORS_NEXT),
            [target] => {
                self.byte(SUCCESSORS_TARGET);
                self.varint(delta(*target, address));
            }
            [target, after] if *after == next => {
                self.byte(SUCCESSORS_TARGET_NEXT);
                self.varint(delta(*target, address));
            }
            _ => {
                self.byte(SUCCESSORS_LISTED);
                self.addresses(successors, address)?;
            }
        }
        Ok(())
    }
}

/// Encode a graph. Every graph encodes; [`decode`] restores it exactly.
pub(crate) fn encode(graph: &FunctionGraph) -> Result<Encoded> {
    encode_as(graph, None)
}

/// Record each block's position during the same pass that produces the streams.
pub(crate) fn encode_indexed(graph: &FunctionGraph) -> Result<(Encoded, BlockIndex)> {
    let mut index = BlockIndex {
        model: MODEL_NONE,
        blocks: Vec::new(),
    };
    let encoded = encode_as(graph, Some(&mut index))?;
    Ok((encoded, index))
}

struct EncodeScratch {
    model_id: u8,
    model: Option<Model>,
}

thread_local! {
    // iced-x86's MasmFormatter is not Send and expensive to construct per
    // function. Reuse one encoder model and byte buffer per worker thread.
    static ENCODE_SCRATCH: std::cell::RefCell<Option<EncodeScratch>> =
        const { std::cell::RefCell::new(None) };
}

fn encode_as(graph: &FunctionGraph, mut index: Option<&mut BlockIndex>) -> Result<Encoded> {
    let mut encoded = Encoded {
        structure: Vec::with_capacity(graph.instruction_count.saturating_mul(2).min(64 * 1024)),
        bytes: Vec::with_capacity(graph.instruction_count.saturating_mul(4).min(128 * 1024)),
        text: Vec::new(),
        extra: Vec::new(),
        has_exception_cleanup: graph.exception_cleanup.is_some(),
    };
    let mut out = Writer { out: &mut encoded };
    out.varint(u64::from(graph.schema_version));
    out.byte(
        match graph.arm_mode {
            None => 0,
            Some(ArmMode::Arm) => 1,
            Some(ArmMode::Thumb) => 2,
        } | match graph.status {
            AnalysisStatus::Complete => 0,
            AnalysisStatus::Partial => 4,
        } | match graph.boundary_confidence {
            BoundaryConfidence::Unknown => 0,
            BoundaryConfidence::Inferred => 8,
            BoundaryConfidence::Verified => 16,
        },
    );
    out.varint(graph.entry);
    out.varint(graph.limits.max_instructions as u64);
    out.varint(graph.limits.max_blocks as u64);
    out.varint(graph.instruction_count as u64);
    for text in [&graph.stage, &graph.format, &graph.architecture] {
        out.extra(text.as_bytes())?;
    }
    let model_id = Model::for_graph(&graph.format, &graph.architecture);
    if let Some(index) = &mut index {
        index.model = model_id;
        index.blocks.reserve_exact(graph.block_count());
    }
    out.byte(model_id);
    out.addresses(&graph.call_targets, graph.entry)?;
    if graph.warnings.len() > MAX_LIST || graph.block_count() > MAX_BLOCKS {
        return Err(anyhow::Error::new(CodecLimitExceeded));
    }
    out.varint(graph.warnings.len() as u64);
    for warning in &graph.warnings {
        out.extra(warning.as_bytes())?;
    }
    out.varint(graph.block_count() as u64);
    if let Some(cleanup) = &graph.exception_cleanup {
        ensure!(
            cleanup.evidence.ordinary_block_count == graph.blocks.len(),
            "exception cleanup has an inconsistent block partition"
        );
        out.extra_binary(|buf| evidence_codec::encode_exception_cleanup(&cleanup.evidence, buf))?;
    }
    let mut scratch = ENCODE_SCRATCH
        .with(|slot| slot.borrow_mut().take())
        .unwrap_or_else(|| EncodeScratch {
            model_id: u8::MAX,
            model: None,
        });
    if scratch.model_id != model_id {
        scratch.model = Model::new(model_id, true)?;
        scratch.model_id = model_id;
    }
    let encode_result = (|| -> Result<()> {
        let mut expected_block = graph.entry;
        for block in graph.all_blocks() {
            if let Some(index) = &mut index {
                index.blocks.push(BlockCheckpoint {
                    offsets: [
                        u32::try_from(out.out.structure.len())?,
                        u32::try_from(out.out.bytes.len())?,
                        u32::try_from(out.out.text.len())?,
                        u32::try_from(out.out.extra.len())?,
                    ],
                    expected_block,
                });
            }
            out.varint(delta(block.start, expected_block));
            if block.instructions.len() > MAX_LIST {
                return Err(anyhow::Error::new(CodecLimitExceeded));
            }
            out.varint(block.instructions.len() as u64);
            let mut expected = block.start;
            for record in &block.instructions {
                let bytes = record.bytes.as_slice();
                let size = record.size as usize;
                // The model decodes exactly the bytes the record holds.
                let prediction = match &mut scratch.model {
                    Some(model) => {
                        let prediction = model.predict(record.address, bytes);
                        (prediction.len == bytes.len()).then_some((prediction, &model.text))
                    }
                    _ => None,
                };
                let next = record.address.wrapping_add(u64::from(record.size));
                let mut flags = 0;
                if record.address != expected {
                    flags |= ADDRESS_MOVED;
                }
                let evidence = [
                    (record.thumb_it.is_some(), EVIDENCE_THUMB_IT),
                    (record.jump_table.is_some(), EVIDENCE_JUMP_TABLE),
                    (record.go_call.is_some(), EVIDENCE_GO_CALL),
                    (record.pe_import.is_some(), EVIDENCE_PE_IMPORT),
                    (
                        record.xbe_kernel_import.is_some(),
                        EVIDENCE_XBE_KERNEL_IMPORT,
                    ),
                ]
                .into_iter()
                .filter(|(present, _)| *present)
                .fold(0, |bits, (_, bit)| bits | bit);
                if evidence != 0 {
                    flags |= HAS_EVIDENCE;
                }
                if bytes.len() != size {
                    flags |= SIZE_DIFFERS;
                }
                // The reader learns the size by decoding the bytes that follow,
                // which only a valid instruction of exactly this size spells.
                let predicted_size = prediction
                    .as_ref()
                    .is_some_and(|(prediction, _)| !prediction.invalid && prediction.len == size);
                if !predicted_size {
                    flags |= SIZE_LITERAL;
                }
                if !prediction
                    .as_ref()
                    .is_some_and(|(_, text)| **text == record.text)
                {
                    flags |= TEXT_LITERAL;
                }
                if !prediction
                    .as_ref()
                    .is_some_and(|(prediction, _)| prediction.flow == record.flow)
                {
                    flags |= FLOW_LITERAL;
                }
                if !prediction.as_ref().is_some_and(|(prediction, _)| {
                    prediction.successors.as_slice() == record.successors.as_slice()
                }) {
                    flags |= SUCCESSORS_LITERAL;
                }
                out.byte(flags);
                if flags & ADDRESS_MOVED != 0 {
                    out.varint(delta(record.address, expected));
                }
                if flags & SIZE_LITERAL != 0 {
                    out.varint(u64::from(record.size));
                    if flags & SIZE_DIFFERS != 0 {
                        out.varint(bytes.len() as u64);
                    }
                }
                out.out.bytes.extend_from_slice(bytes);
                if flags & TEXT_LITERAL != 0 {
                    if record.text.len() > MAX_STRING_BYTES {
                        return Err(anyhow::Error::new(CodecLimitExceeded));
                    }
                    out.varint(record.text.len() as u64);
                    out.out.text.extend_from_slice(record.text.as_bytes());
                }
                if flags & FLOW_LITERAL != 0 {
                    let flow = FLOWS
                        .iter()
                        .position(|label| *label == record.flow)
                        .map_or(0, |code| code as u8 + 1);
                    out.byte(flow);
                    if flow == 0 {
                        out.extra(record.flow.as_bytes())?;
                    }
                }
                if flags & SUCCESSORS_LITERAL != 0 {
                    out.successors(&record.successors, record.address, next)?;
                }
                if evidence != 0 {
                    out.byte(evidence | EVIDENCE_BINARY);
                    if let Some(slot) = &record.thumb_it {
                        out.extra_binary(|buf| evidence_codec::encode_thumb_it(slot, buf))?;
                    }
                    if let Some(table) = &record.jump_table {
                        out.extra_binary(|buf| evidence_codec::encode_jump_table(table, buf))?;
                    }
                    if let Some(call) = &record.go_call {
                        out.extra_binary(|buf| evidence_codec::encode_go_call(call, buf))?;
                    }
                    if let Some(import) = &record.pe_import {
                        out.extra_binary(|buf| evidence_codec::encode_pe_import(import, buf))?;
                    }
                    if let Some(import) = &record.xbe_kernel_import {
                        out.extra_binary(|buf| {
                            evidence_codec::encode_xbe_kernel_import(import, buf)
                        })?;
                    }
                }
                expected = next;
            }
            let last = block
                .instructions
                .last()
                .map(|record| record.successors.as_slice());
            if last == Some(block.successors.as_slice()) {
                out.byte(BLOCK_SUCCESSORS_LAST);
            } else {
                out.byte(BLOCK_SUCCESSORS_LISTED);
                out.addresses(&block.successors, block.start)?;
            }
            expected_block = expected;
        }
        Ok(())
    })();
    ENCODE_SCRATCH.with(|slot| *slot.borrow_mut() = Some(scratch));
    encode_result?;
    Ok(encoded)
}

/// Whether two graphs hold the same values, and so serialize to the same
/// JSON. Evidence records are compared by their JSON. With `spelled`
/// false, an empty text of `left` (from [`decode_unspelled`]) stands for
/// the model's spelling, which [`encode`] compared already.
#[cfg(any(debug_assertions, test))]
pub(crate) fn same_graph(left: &FunctionGraph, right: &FunctionGraph, spelled: bool) -> bool {
    fn same_json<T: serde::Serialize>(left: Option<&T>, right: Option<&T>) -> bool {
        match (left, right) {
            (None, None) => true,
            (Some(left), Some(right)) => matches!(
                (serde_json::to_vec(left), serde_json::to_vec(right)),
                (Ok(a), Ok(b)) if a == b
            ),
            _ => false,
        }
    }
    // Every field is named, without `..`: a field added to a graph type
    // fails to compile here until this module encodes and compares it.
    let same_record = |a: &InstructionRecord, b: &InstructionRecord| {
        let InstructionRecord {
            address,
            size,
            bytes,
            text,
            flow,
            successors,
            thumb_it,
            jump_table,
            go_call,
            pe_import,
            xbe_kernel_import,
        } = a;
        *address == b.address
            && *size == b.size
            && *bytes == b.bytes
            && (*text == b.text || (!spelled && text.is_empty()))
            && *flow == b.flow
            && *successors == b.successors
            && same_json(thumb_it.as_ref(), b.thumb_it.as_ref())
            && same_json(jump_table.as_ref(), b.jump_table.as_ref())
            && same_json(go_call.as_deref(), b.go_call.as_deref())
            && same_json(pe_import.as_deref(), b.pe_import.as_deref())
            && same_json(xbe_kernel_import.as_deref(), b.xbe_kernel_import.as_deref())
    };
    let same_block = |a: &Block, b: &Block| {
        let Block {
            start,
            instructions,
            successors,
        } = a;
        *start == b.start
            && *successors == b.successors
            && instructions.len() == b.instructions.len()
            && instructions
                .iter()
                .zip(&b.instructions)
                .all(|(a, b)| same_record(a, b))
    };
    let same_blocks = |left: &[Block], right: &[Block]| {
        left.len() == right.len() && left.iter().zip(right).all(|(a, b)| same_block(a, b))
    };
    match (&left.exception_cleanup, &right.exception_cleanup) {
        (None, None) => {}
        (Some(left), Some(right)) => {
            let ExceptionCleanup { evidence, blocks } = left.as_ref();
            if evidence != &right.evidence || !same_blocks(blocks, &right.blocks) {
                return false;
            }
        }
        _ => return false,
    }
    let FunctionGraph {
        exception_cleanup: _,
        schema_version,
        stage,
        format,
        architecture,
        arm_mode,
        entry,
        limits,
        status,
        boundary_confidence,
        instruction_count,
        blocks,
        call_targets,
        warnings,
    } = left;
    *schema_version == right.schema_version
        && *stage == right.stage
        && *format == right.format
        && *architecture == right.architecture
        && *arm_mode == right.arm_mode
        && *entry == right.entry
        && *limits == right.limits
        && *status == right.status
        && *boundary_confidence == right.boundary_confidence
        && *instruction_count == right.instruction_count
        && *call_targets == right.call_targets
        && *warnings == right.warnings
        && same_blocks(blocks, &right.blocks)
}

struct Reader<'a> {
    bytes: &'a [u8],
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes }
    }

    fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    fn take(&mut self, count: usize) -> Result<&'a [u8]> {
        ensure!(self.bytes.len() >= count, "graph encoding is truncated");
        let (head, tail) = self.bytes.split_at(count);
        self.bytes = tail;
        Ok(head)
    }

    fn byte(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn varint(&mut self) -> Result<u64> {
        let mut value = 0_u64;
        for shift in (0..64).step_by(7) {
            let byte = self.byte()?;
            let bits = u64::from(byte & 0x7f);
            ensure!(shift < 63 || bits <= 1, "graph encoding varint overflows");
            value |= bits << shift;
            if byte & 0x80 == 0 {
                ensure!(
                    byte != 0 || shift == 0,
                    "graph encoding varint is not minimal"
                );
                return Ok(value);
            }
        }
        bail!("graph encoding varint is too long")
    }

    /// A count of items that each take at least `min_item_bytes` of this
    /// stream, bounded by `max`.
    fn count(&mut self, max: usize, min_item_bytes: usize) -> Result<usize> {
        let count = self.varint()?;
        let bound = self.bytes.len() / min_item_bytes.max(1);
        ensure!(
            count <= max as u64 && count <= bound as u64,
            "graph encoding declares too many items"
        );
        Ok(count as usize)
    }

    fn usize(&mut self) -> Result<usize> {
        usize::try_from(self.varint()?).context("graph encoding value exceeds this host")
    }

    fn size(&mut self) -> Result<u32> {
        u32::try_from(self.varint()?).context("instruction size is too large")
    }
}

struct Decoding<'a> {
    structure: Reader<'a>,
    bytes: Reader<'a>,
    text: Reader<'a>,
    extra: Reader<'a>,
}

impl<'a> Decoding<'a> {
    fn new(structure: &'a [u8], bytes: &'a [u8], text: &'a [u8], extra: &'a [u8]) -> Self {
        Self {
            structure: Reader::new(structure),
            bytes: Reader::new(bytes),
            text: Reader::new(text),
            extra: Reader::new(extra),
        }
    }

    fn finish(self) -> Result<()> {
        ensure!(
            self.structure.is_empty()
                && self.bytes.is_empty()
                && self.text.is_empty()
                && self.extra.is_empty(),
            "graph encoding has trailing bytes"
        );
        Ok(())
    }

    fn string_from(&mut self, from_text: bool) -> Result<String> {
        let length = self.structure.varint()?;
        ensure!(
            length <= MAX_STRING_BYTES as u64,
            "graph encoding string is too long"
        );
        let stream = if from_text {
            &mut self.text
        } else {
            &mut self.extra
        };
        let bytes = stream.take(length as usize)?;
        String::from_utf8(bytes.to_vec()).context("graph encoding string is not UTF-8")
    }

    fn extra_string(&mut self) -> Result<String> {
        self.string_from(false)
    }

    fn json<T: serde::de::DeserializeOwned>(&mut self) -> Result<T> {
        let bytes = self.extra_record()?;
        serde_json::from_slice(bytes).context("decoding a graph evidence record")
    }

    fn extra_record(&mut self) -> Result<&'a [u8]> {
        let length = self.structure.varint()?;
        ensure!(
            length <= MAX_STRING_BYTES as u64,
            "graph encoding record is too long"
        );
        self.extra.take(length as usize)
    }

    fn addresses(&mut self, base: u64) -> Result<Vec<u64>> {
        let count = self.structure.count(MAX_LIST, 1)?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(count)
            .context("allocating decoded graph addresses")?;
        let mut previous = base;
        for _ in 0..count {
            previous = undelta(self.structure.varint()?, previous);
            values.push(previous);
        }
        Ok(values)
    }

    fn successors(&mut self, address: u64, next: u64) -> Result<Successors> {
        Ok(match self.structure.byte()? {
            SUCCESSORS_NONE => Successors::new(),
            SUCCESSORS_NEXT => smallvec::smallvec![next],
            SUCCESSORS_TARGET => smallvec::smallvec![undelta(self.structure.varint()?, address)],
            SUCCESSORS_TARGET_NEXT => {
                smallvec::smallvec![undelta(self.structure.varint()?, address), next]
            }
            SUCCESSORS_LISTED => self.addresses(address)?.into(),
            _ => bail!("graph encoding has an unknown successor pattern"),
        })
    }
}

/// Decode the four streams of one graph. Every stream must be consumed.
pub(crate) fn decode(
    structure: &[u8],
    bytes: &[u8],
    text: &[u8],
    extra: &[u8],
) -> Result<FunctionGraph> {
    decode_as(GRAPH_CODEC_VERSION, structure, bytes, text, extra, true)
}

/// Decode the streams using the version authenticated by their batch header.
pub(crate) fn decode_versioned(
    version: u8,
    structure: &[u8],
    bytes: &[u8],
    text: &[u8],
    extra: &[u8],
) -> Result<FunctionGraph> {
    match version {
        GRAPH_CODEC_VERSION => decode(structure, bytes, text, extra),
        EXCEPTION_GRAPH_CODEC_VERSION => decode_as(version, structure, bytes, text, extra, true),
        _ => bail!("unsupported graph encoding version"),
    }
}

/// [`decode`] with every text the model would spell left empty: what a
/// writer checks after [`encode`] compared each predicted text itself.
#[cfg(any(debug_assertions, test))]
pub(crate) fn decode_unspelled(
    structure: &[u8],
    bytes: &[u8],
    text: &[u8],
    extra: &[u8],
) -> Result<FunctionGraph> {
    decode_as(GRAPH_CODEC_VERSION, structure, bytes, text, extra, false)
}

#[cfg(any(debug_assertions, test))]
pub(crate) fn decode_unspelled_versioned(
    version: u8,
    structure: &[u8],
    bytes: &[u8],
    text: &[u8],
    extra: &[u8],
) -> Result<FunctionGraph> {
    match version {
        GRAPH_CODEC_VERSION => decode_unspelled(structure, bytes, text, extra),
        EXCEPTION_GRAPH_CODEC_VERSION => decode_as(version, structure, bytes, text, extra, false),
        _ => bail!("unsupported graph encoding version"),
    }
}

fn decode_as(
    version: u8,
    structure: &[u8],
    bytes: &[u8],
    text: &[u8],
    extra: &[u8],
    spell: bool,
) -> Result<FunctionGraph> {
    let mut input = Decoding::new(structure, bytes, text, extra);
    let schema_version =
        u32::try_from(input.structure.varint()?).context("graph schema version is too large")?;
    let modes = input.structure.byte()?;
    ensure!(modes & !31 == 0, "graph encoding has unknown modes");
    let arm_mode = match modes & 3 {
        0 => None,
        1 => Some(ArmMode::Arm),
        2 => Some(ArmMode::Thumb),
        _ => bail!("graph encoding has an unknown instruction mode"),
    };
    let status = if modes & 4 == 0 {
        AnalysisStatus::Complete
    } else {
        AnalysisStatus::Partial
    };
    let boundary_confidence = match modes >> 3 {
        0 => BoundaryConfidence::Unknown,
        1 => BoundaryConfidence::Inferred,
        2 => BoundaryConfidence::Verified,
        _ => bail!("graph encoding has an unknown boundary confidence"),
    };
    let entry = input.structure.varint()?;
    let limits = Limits {
        max_instructions: input.structure.usize()?,
        max_blocks: input.structure.usize()?,
    };
    let instruction_count = input.structure.usize()?;
    ensure!(
        instruction_count <= MAX_INSTRUCTIONS,
        "graph encoding declares too many instructions"
    );
    let stage = input.extra_string()?;
    let format = input.extra_string()?;
    let architecture = input.extra_string()?;
    // The model the writer chose is recorded and used as recorded. It is
    // not chosen again from the architecture here: a later build may map an
    // architecture to another model (or to one where there was none), and
    // a stored graph must keep decoding as it was written. A model that
    // spells another architecture's instructions cannot reproduce the
    // pinned artifact ID, which the reader checks.
    let model_id = input.structure.byte()?;
    let mut model = Model::new(model_id, spell)?;
    let call_targets = input.addresses(entry)?;
    let warning_count = input.structure.count(MAX_LIST, 1)?;
    let mut warnings = Vec::new();
    warnings
        .try_reserve_exact(warning_count)
        .context("allocating decoded graph warnings")?;
    for _ in 0..warning_count {
        warnings.push(input.extra_string()?);
    }
    let block_count = input.structure.count(MAX_BLOCKS, 3)?;
    let cleanup_evidence = if version == EXCEPTION_GRAPH_CODEC_VERSION {
        ensure!(
            block_count <= limits.max_blocks && instruction_count <= limits.max_instructions,
            "exception graph encoding exceeds its traversal limits"
        );
        let raw = input.extra_record()?;
        let evidence = decode_exception_cleanup(raw)?;
        ensure!(
            evidence.ordinary_block_count <= block_count,
            "exception graph encoding has an inconsistent block partition"
        );
        Some(evidence)
    } else {
        None
    };
    let instruction_limit = if cleanup_evidence.is_some() {
        instruction_count
    } else {
        MAX_INSTRUCTIONS
    };
    let mut blocks = Vec::new();
    blocks
        .try_reserve_exact(block_count)
        .context("allocating decoded graph blocks")?;
    let mut decoded_instructions = 0_usize;
    let mut expected_block = entry;
    for _ in 0..block_count {
        let (block, next_expected) = decode_block_from(
            &mut input,
            &mut model,
            expected_block,
            instruction_limit - decoded_instructions,
        )?;
        decoded_instructions += block.instructions.len();
        blocks.push(block);
        expected_block = next_expected;
    }
    input.finish()?;
    let exception_cleanup = if let Some(evidence) = cleanup_evidence {
        ensure!(
            decoded_instructions == instruction_count,
            "exception graph encoding has an inconsistent instruction count"
        );
        Some(Box::new(ExceptionCleanup {
            blocks: blocks.split_off(evidence.ordinary_block_count),
            evidence,
        }))
    } else {
        None
    };
    Ok(FunctionGraph {
        exception_cleanup,
        schema_version,
        stage,
        format,
        architecture,
        arm_mode,
        entry,
        limits,
        status,
        boundary_confidence,
        instruction_count,
        blocks,
        call_targets,
        warnings,
    })
}

pub(crate) fn model_supported(model: u8) -> bool {
    matches!(model, MODEL_NONE | MODEL_X86_64 | MODEL_X86_32 | MODEL_A64)
}

/// Reuse the instruction formatter while decoding independently indexed blocks.
pub(crate) struct BlockDecoder {
    model: Option<Model>,
}

impl BlockDecoder {
    pub(crate) fn new(model: u8) -> Result<Self> {
        Ok(Self {
            model: Model::new(model, true)?,
        })
    }

    /// Decode exactly one block without reading its graph header or any other block.
    pub(crate) fn decode(
        &mut self,
        expected_block: u64,
        max_instructions: usize,
        structure: &[u8],
        bytes: &[u8],
        text: &[u8],
        extra: &[u8],
    ) -> Result<Block> {
        let mut input = Decoding::new(structure, bytes, text, extra);
        let (block, _) = decode_block_from(
            &mut input,
            &mut self.model,
            expected_block,
            max_instructions.min(MAX_INSTRUCTIONS),
        )?;
        input.finish()?;
        Ok(block)
    }
}

#[cfg(test)]
fn decode_block(
    model: u8,
    expected_block: u64,
    max_instructions: usize,
    structure: &[u8],
    bytes: &[u8],
    text: &[u8],
    extra: &[u8],
) -> Result<Block> {
    BlockDecoder::new(model)?.decode(
        expected_block,
        max_instructions,
        structure,
        bytes,
        text,
        extra,
    )
}

fn decode_block_from(
    input: &mut Decoding<'_>,
    model: &mut Option<Model>,
    expected_block: u64,
    max_instructions: usize,
) -> Result<(Block, u64)> {
    let start = undelta(input.structure.varint()?, expected_block);
    let count = input.structure.count(max_instructions, 1)?;
    let mut instructions = Vec::new();
    instructions
        .try_reserve_exact(count)
        .context("allocating decoded block instructions")?;
    let mut expected = start;
    for _ in 0..count {
        let flags = input.structure.byte()?;
        ensure!(
            model.is_some() || flags & ALL_LITERAL == ALL_LITERAL,
            "graph encoding predicts an instruction without a model"
        );
        ensure!(
            flags & BYTES_LITERAL == 0 || flags & SIZE_LITERAL != 0,
            "graph encoding predicts the size of literal bytes"
        );
        let address = if flags & ADDRESS_MOVED != 0 {
            undelta(input.structure.varint()?, expected)
        } else {
            expected
        };
        // The instruction's bytes, and the model's prediction when a
        // field needs it.
        let needs_model = flags & ALL_LITERAL != ALL_LITERAL;
        let (size, raw, prediction) = if flags & BYTES_LITERAL != 0 {
            let size = input.structure.size()?;
            (size, None, None)
        } else if flags & SIZE_LITERAL != 0 {
            let size = input.structure.size()?;
            let count = if flags & SIZE_DIFFERS != 0 {
                input.structure.usize()?
            } else {
                size as usize
            };
            let raw = input.bytes.take(count)?;
            let prediction = match (model.as_mut(), needs_model) {
                (Some(model), true) => {
                    let prediction = model.predict(address, raw);
                    ensure!(
                        prediction.len == raw.len(),
                        "the stored bytes do not decode to one instruction"
                    );
                    Some(prediction)
                }
                _ => None,
            };
            (size, Some(raw), prediction)
        } else {
            ensure!(
                flags & SIZE_DIFFERS == 0,
                "graph encoding predicts a size that differs from its bytes"
            );
            let model = model.as_mut().context("a predicted size needs a model")?;
            let window = &input.bytes.bytes[..input.bytes.bytes.len().min(MAX_INSTRUCTION_BYTES)];
            let prediction = model.predict(address, window);
            ensure!(
                !prediction.invalid && prediction.len > 0,
                "the stored bytes do not decode to an instruction"
            );
            let raw = input.bytes.take(prediction.len)?;
            (prediction.len as u32, Some(raw), Some(prediction))
        };
        let bytes = match raw {
            Some(raw) => RecordBytes::new(raw),
            None => RecordBytes::from_hex(&input.extra_string()?)
                .context("graph encoding has instruction bytes that are not hexadecimal")?,
        };
        let predicted = |field: &str| {
            prediction
                .as_ref()
                .with_context(|| format!("a predicted {field} needs decodable bytes"))
        };
        let text = if flags & TEXT_LITERAL != 0 {
            input.string_from(true)?
        } else {
            predicted("text")?;
            model
                .as_ref()
                .context("a predicted text needs a model")?
                .text
                .clone()
        };
        let next = address.wrapping_add(u64::from(size));
        let flow = if flags & FLOW_LITERAL != 0 {
            match input.structure.byte()? {
                0 => Flow::from(input.extra_string()?),
                code => Flow::from_static(
                    FLOWS
                        .get(usize::from(code) - 1)
                        .context("graph encoding has an unknown flow code")?,
                ),
            }
        } else {
            Flow::from_static(predicted("flow")?.flow)
        };
        let successors = if flags & SUCCESSORS_LITERAL != 0 {
            input.successors(address, next)?
        } else {
            Successors::from_slice(predicted("successor list")?.successors.as_slice())
        };
        let (mut thumb_it, mut jump_table, mut go_call, mut pe_import) = (None, None, None, None);
        let mut xbe_kernel_import = None;
        if flags & HAS_EVIDENCE != 0 {
            let raw_evidence = input.structure.byte()?;
            let binary = raw_evidence & EVIDENCE_BINARY != 0;
            let evidence = raw_evidence & !EVIDENCE_BINARY;
            let known = EVIDENCE_THUMB_IT
                | EVIDENCE_JUMP_TABLE
                | EVIDENCE_GO_CALL
                | EVIDENCE_PE_IMPORT
                | EVIDENCE_XBE_KERNEL_IMPORT;
            ensure!(
                evidence != 0 && evidence & !known == 0,
                "graph encoding has unknown evidence"
            );
            if evidence & EVIDENCE_THUMB_IT != 0 {
                thumb_it = Some(if binary {
                    evidence_codec::decode_thumb_it(input.extra_record()?)?
                } else {
                    input.json()?
                });
            }
            if evidence & EVIDENCE_JUMP_TABLE != 0 {
                jump_table = Some(if binary {
                    evidence_codec::decode_jump_table(input.extra_record()?)?
                } else {
                    input.json()?
                });
            }
            if evidence & EVIDENCE_GO_CALL != 0 {
                go_call = Some(Box::new(if binary {
                    evidence_codec::decode_go_call(input.extra_record()?)?
                } else {
                    input.json()?
                }));
            }
            if evidence & EVIDENCE_PE_IMPORT != 0 {
                pe_import = Some(Box::new(if binary {
                    evidence_codec::decode_pe_import(input.extra_record()?)?
                } else {
                    input.json()?
                }));
            }
            if evidence & EVIDENCE_XBE_KERNEL_IMPORT != 0 {
                xbe_kernel_import = Some(Box::new(if binary {
                    evidence_codec::decode_xbe_kernel_import(input.extra_record()?)?
                } else {
                    input.json()?
                }));
            }
        }
        instructions.push(InstructionRecord {
            address,
            size,
            bytes,
            text,
            flow,
            successors,
            thumb_it,
            jump_table: jump_table.map(Box::new),
            go_call,
            pe_import,
            xbe_kernel_import,
        });
        expected = next;
    }
    let successors = match input.structure.byte()? {
        BLOCK_SUCCESSORS_LAST => instructions
            .last()
            .map(|record| record.successors.clone())
            .context("an empty graph block has no last instruction")?,
        BLOCK_SUCCESSORS_LISTED => input.addresses(start)?.into(),
        _ => bail!("graph encoding has an unknown block successor pattern"),
    };
    Ok((
        Block {
            start,
            instructions,
            successors,
        },
        expected,
    ))
}

pub(crate) fn encode_exception_cleanup(evidence: &ExceptionCleanupEvidence, out: &mut Vec<u8>) {
    evidence_codec::encode_exception_cleanup(evidence, out);
}

pub(crate) fn decode_exception_cleanup(bytes: &[u8]) -> Result<ExceptionCleanupEvidence> {
    if bytes.first() == Some(&EXCEPTION_CLEANUP_BINARY_MAGIC) {
        evidence_codec::decode_exception_cleanup(bytes)
    } else {
        serde_json::from_slice(bytes).context("decoding a graph exception cleanup record")
    }
}

/// Compact binary encoders and decoders for graph evidence records. Every
/// struct and enum is destructured exhaustively so adding a field causes a
/// compile error until the binary codec is updated.
mod evidence_codec {
    use std::num::NonZeroU64;
    use std::ops::Range;

    use anyhow::{Context, Result, bail, ensure};

    use super::{
        EXCEPTION_CLEANUP_BINARY_MAGIC, MAX_LIST, MAX_STRING_BYTES, Reader, delta, push_varint,
        undelta,
    };
    use crate::analysis::{
        AnalysisStatus, ExceptionCallSite, ExceptionCleanupEvidence, GoAbiEvidence, GoCallEvidence,
        GoCallTargetEvidence, GoFunctionRow, GoPanicRecoveryEvidence, GoStackCallTargetEvidence,
        MachoLsdaPersonalityEvidence, MachoLsdaTypeTableEvidence, PeExceptionScopeEvidence,
        PeExceptionScopeWitness, PeExceptionTermination, PeFh4Catch, PeFh4Evidence,
        PeFh4UnwindAction,
    };
    use crate::go_pclntab::GoPclnLayout;
    use crate::jump_table::{
        IndexRemapEvidence, JumpTableEntry, JumpTableEvidence, ReentryGuardEvidence, SelectorProof,
    };
    use crate::pe_import_calls::{PeImportTransfer, PeImportUse};
    use crate::pe_metadata::{PeImportTable, PeImportTarget, PeString};
    use crate::thumb_it::ThumbItSlot;
    use crate::xbe::XbeKernelImport;

    fn push_str(out: &mut Vec<u8>, text: &str) {
        push_varint(out, text.len() as u64);
        out.extend_from_slice(text.as_bytes());
    }

    fn push_hex_or_str(out: &mut Vec<u8>, text: &str) {
        if text.len().is_multiple_of(2)
            && text
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        {
            out.push(0);
            push_varint(out, (text.len() / 2) as u64);
            for pair in text.as_bytes().chunks_exact(2) {
                let nibble = |b: u8| if b <= b'9' { b - b'0' } else { b - b'a' + 10 };
                out.push((nibble(pair[0]) << 4) | nibble(pair[1]));
            }
        } else {
            out.push(1);
            push_str(out, text);
        }
    }

    fn push_opt_u64(out: &mut Vec<u8>, value: Option<u64>, base: u64) {
        match value {
            None => out.push(0),
            Some(v) => {
                out.push(1);
                push_varint(out, delta(v, base));
            }
        }
    }

    fn push_opt_str(out: &mut Vec<u8>, value: Option<&str>) {
        match value {
            None => out.push(0),
            Some(s) => {
                out.push(1);
                push_str(out, s);
            }
        }
    }

    fn push_u64_list(out: &mut Vec<u8>, values: &[u64], base: u64) {
        push_varint(out, values.len() as u64);
        let mut prev = base;
        for &v in values {
            push_varint(out, delta(v, prev));
            prev = v;
        }
    }

    fn push_pe_string(out: &mut Vec<u8>, value: &PeString) {
        let PeString { text, file_offset } = value;
        push_str(out, text);
        push_varint(out, *file_offset);
    }

    fn push_go_function_row(out: &mut Vec<u8>, row: &GoFunctionRow) {
        let GoFunctionRow {
            address,
            table_entry_file_offset,
            function_id,
            function_id_file_offset,
            function_flags,
            function_flags_file_offset,
            name,
        } = row;
        push_varint(out, *address);
        push_varint(out, *table_entry_file_offset);
        out.push(*function_id);
        push_varint(
            out,
            delta(*function_id_file_offset, *table_entry_file_offset),
        );
        out.push(*function_flags);
        push_varint(
            out,
            delta(*function_flags_file_offset, *table_entry_file_offset),
        );
        push_opt_str(out, name.as_deref());
    }

    fn push_pe_witness(out: &mut Vec<u8>, witness: &PeExceptionScopeWitness) {
        let PeExceptionScopeWitness {
            address,
            file_offset,
            bytes,
        } = witness;
        push_varint(out, *address);
        push_varint(out, *file_offset);
        push_hex_or_str(out, bytes);
    }

    pub(super) fn encode_thumb_it(slot: &ThumbItSlot, out: &mut Vec<u8>) {
        let ThumbItSlot {
            origin,
            condition,
            last,
        } = *slot;
        push_varint(out, origin);
        out.push(condition);
        out.push(u8::from(last));
    }

    pub(super) fn encode_xbe_kernel_import(import: &XbeKernelImport, out: &mut Vec<u8>) {
        let XbeKernelImport {
            address,
            file_offset,
            raw,
            ordinal,
        } = *import;
        push_varint(out, address);
        push_varint(out, file_offset);
        push_varint(out, u64::from(raw));
        push_varint(out, u64::from(ordinal));
    }

    pub(super) fn encode_pe_import(transfer: &PeImportTransfer, out: &mut Vec<u8>) {
        let PeImportTransfer {
            use_site:
                PeImportUse {
                    slot_address,
                    load_address,
                    setup_address,
                },
            target:
                PeImportTarget {
                    slot_address: target_slot,
                    iat_file_offset,
                    descriptor_file_offset,
                    lookup_file_offset,
                    library,
                    name,
                    ordinal,
                    table,
                },
        } = transfer;
        let mut flags = 0_u8;
        if setup_address.is_some() {
            flags |= 1 << 0;
        }
        if target_slot != slot_address {
            flags |= 1 << 1;
        }
        if name.is_some() {
            flags |= 1 << 2;
        }
        if ordinal.is_some() {
            flags |= 1 << 3;
        }
        if matches!(table, PeImportTable::DelayLoad) {
            flags |= 1 << 4;
        }
        out.push(flags);
        push_varint(out, *slot_address);
        push_varint(out, delta(*load_address, *slot_address));
        if let Some(setup) = setup_address {
            push_varint(out, delta(*setup, *load_address));
        }
        if target_slot != slot_address {
            push_varint(out, *target_slot);
        }
        push_varint(out, *iat_file_offset);
        push_varint(out, delta(*descriptor_file_offset, *iat_file_offset));
        push_varint(out, delta(*lookup_file_offset, *iat_file_offset));
        push_pe_string(out, library);
        if let Some(name) = name {
            push_pe_string(out, name);
        }
        if let Some(ordinal) = ordinal {
            push_varint(out, u64::from(*ordinal));
        }
    }

    pub(super) fn encode_go_call(call: &GoCallEvidence, out: &mut Vec<u8>) {
        let GoCallEvidence {
            layout,
            caller_entry,
            caller_table_entry_file_offset,
            callee,
            stack_callee,
            abi,
        } = call;
        let mut flags = match layout {
            GoPclnLayout::Go118 => 0_u8,
            GoPclnLayout::Go120 => 1_u8,
        };
        if callee.is_some() {
            flags |= 1 << 1;
        }
        if stack_callee.is_some() {
            flags |= 1 << 2;
        }
        if abi.is_some() {
            flags |= 1 << 3;
        }
        out.push(flags);
        push_varint(out, *caller_entry);
        push_varint(out, *caller_table_entry_file_offset);
        if let Some(GoCallTargetEvidence {
            address,
            table_entry_file_offset,
            function_flags,
            arg_live_reference_file_offset,
            arg_live_reference,
        }) = callee
        {
            push_varint(out, delta(*address, *caller_entry));
            push_varint(
                out,
                delta(*table_entry_file_offset, *caller_table_entry_file_offset),
            );
            out.push(*function_flags);
            push_varint(
                out,
                delta(*arg_live_reference_file_offset, *table_entry_file_offset),
            );
            push_varint(out, u64::from(*arg_live_reference));
        }
        if let Some(GoStackCallTargetEvidence {
            address,
            go_version,
            table_entry_file_offset,
            function_id,
            function_id_file_offset,
            function_flags,
            function_flags_file_offset,
            args_size,
            args_size_file_offset,
        }) = stack_callee
        {
            push_varint(out, delta(*address, *caller_entry));
            push_str(out, go_version);
            push_varint(
                out,
                delta(*table_entry_file_offset, *caller_table_entry_file_offset),
            );
            out.push(*function_id);
            push_varint(
                out,
                delta(*function_id_file_offset, *table_entry_file_offset),
            );
            out.push(*function_flags);
            push_varint(
                out,
                delta(*function_flags_file_offset, *table_entry_file_offset),
            );
            push_varint(out, u64::from(*args_size));
            push_varint(out, delta(*args_size_file_offset, *table_entry_file_offset));
        }
        if let Some(abi) = abi {
            let GoAbiEvidence {
                compiled_caller,
                compiled_callee,
                morestack_callee,
                abi_internal_assembly_callee,
                write_barrier_callee,
            } = abi.as_ref();
            let mut mask = 0_u8;
            if compiled_caller.is_some() {
                mask |= 1 << 0;
            }
            if compiled_callee.is_some() {
                mask |= 1 << 1;
            }
            if morestack_callee.is_some() {
                mask |= 1 << 2;
            }
            if abi_internal_assembly_callee.is_some() {
                mask |= 1 << 3;
            }
            if write_barrier_callee.is_some() {
                mask |= 1 << 4;
            }
            out.push(mask);
            for row in [
                compiled_caller,
                compiled_callee,
                morestack_callee,
                abi_internal_assembly_callee,
                write_barrier_callee,
            ]
            .into_iter()
            .flatten()
            {
                push_go_function_row(out, row);
            }
        }
    }

    pub(super) fn encode_jump_table(table: &JumpTableEvidence, out: &mut Vec<u8>) {
        let JumpTableEvidence {
            encoding,
            selector,
            guard_address,
            alternate_guard_address,
            extra_guard_addresses,
            reentry_guards,
            default_address,
            table_address,
            table_file_offset,
            target_base,
            index_remap,
            selector_proof,
            entries,
            assumptions,
        } = table;
        push_str(out, encoding);
        push_str(out, selector);
        push_varint(out, *guard_address);
        push_opt_u64(out, *alternate_guard_address, *guard_address);
        push_u64_list(out, extra_guard_addresses, *guard_address);
        push_varint(out, reentry_guards.len() as u64);
        for ReentryGuardEvidence {
            compare_address,
            guard_address: rg_guard,
            bridge_start,
            reentry_address,
        } in reentry_guards
        {
            push_varint(out, delta(*compare_address, *guard_address));
            push_varint(out, delta(*rg_guard, *compare_address));
            push_varint(out, delta(*bridge_start, *rg_guard));
            push_varint(out, delta(*reentry_address, *bridge_start));
        }
        push_opt_u64(out, *default_address, *guard_address);
        push_varint(out, *table_address);
        push_varint(out, *table_file_offset);
        push_opt_u64(out, *target_base, *table_address);
        match index_remap {
            None => out.push(0),
            Some(IndexRemapEvidence {
                address,
                file_offset,
                bytes,
            }) => {
                out.push(1);
                push_varint(out, delta(*address, *table_address));
                push_varint(out, delta(*file_offset, *table_file_offset));
                push_hex_or_str(out, bytes);
            }
        }
        match selector_proof {
            None => out.push(0),
            Some(SelectorProof::RegisterBound {
                compare_address,
                bound_register,
                upper_bound,
                definition_addresses,
            }) => {
                out.push(1);
                push_varint(out, delta(*compare_address, *guard_address));
                push_str(out, bound_register);
                push_varint(out, u64::from(*upper_bound));
                push_u64_list(out, definition_addresses, *compare_address);
            }
            Some(SelectorProof::RoundedUnsigned {
                compare_address,
                source,
                input_upper_bound,
                addend,
                mask,
                shift,
                calculation_addresses,
            }) => {
                out.push(2);
                push_varint(out, delta(*compare_address, *guard_address));
                push_str(out, source);
                push_varint(out, *input_upper_bound);
                push_varint(out, *addend);
                out.extend_from_slice(&mask.to_le_bytes());
                out.push(*shift);
                push_u64_list(out, calculation_addresses, *compare_address);
            }
        }
        push_varint(out, entries.len() as u64);
        let (mut prev_entry, mut prev_off, mut prev_target) =
            (*table_address, *table_file_offset, *guard_address);
        for JumpTableEntry {
            index,
            entry_address,
            file_offset,
            bytes,
            target_address,
        } in entries
        {
            push_varint(out, u64::from(*index));
            push_varint(out, delta(*entry_address, prev_entry));
            push_varint(out, delta(*file_offset, prev_off));
            push_hex_or_str(out, bytes);
            push_varint(out, delta(*target_address, prev_target));
            prev_entry = *entry_address;
            prev_off = *file_offset;
            prev_target = *target_address;
        }
        push_varint(out, assumptions.len() as u64);
        for assumption in assumptions {
            push_str(out, assumption);
        }
    }

    pub(super) fn encode_exception_cleanup(evidence: &ExceptionCleanupEvidence, out: &mut Vec<u8>) {
        let ExceptionCleanupEvidence {
            ordinary_block_count,
            code_end,
            descriptor_file_offset,
            descriptor_bytes,
            lsda_address,
            lsda_file_offset,
            macho_lsda_type_table,
            pe_scope_table,
            go_recovery,
            call_sites,
            status,
            call_targets,
        } = evidence;
        out.push(EXCEPTION_CLEANUP_BINARY_MAGIC);
        let mut flags = match status {
            AnalysisStatus::Complete => 0_u8,
            AnalysisStatus::Partial => 1_u8,
        };
        if lsda_address.is_some() {
            flags |= 1 << 1;
        }
        if lsda_file_offset.is_some() {
            flags |= 1 << 2;
        }
        if macho_lsda_type_table.is_some() {
            flags |= 1 << 3;
        }
        if pe_scope_table.is_some() {
            flags |= 1 << 4;
        }
        if go_recovery.is_some() {
            flags |= 1 << 5;
        }
        out.push(flags);
        push_varint(out, *ordinary_block_count as u64);
        push_varint(out, *code_end);
        push_varint(out, *descriptor_file_offset);
        push_hex_or_str(out, descriptor_bytes);
        if let Some(addr) = lsda_address {
            push_varint(out, *addr);
        }
        if let Some(off) = lsda_file_offset {
            push_varint(out, *off);
        }
        if let Some(MachoLsdaTypeTableEvidence {
            base_file_offset,
            header_bytes,
            personality:
                MachoLsdaPersonalityEvidence {
                    slot_address,
                    slot_file_offset,
                    table_file_offset,
                    table_bytes,
                    fixup_format,
                    fixup_import,
                    binding_file_offset,
                    symbol_file_offset,
                    name,
                    name_file_offset,
                    library,
                    library_file_offset,
                },
        }) = macho_lsda_type_table
        {
            push_varint(out, *base_file_offset);
            push_hex_or_str(out, header_bytes);
            push_varint(out, *slot_address);
            push_varint(out, *slot_file_offset);
            push_varint(out, *table_file_offset);
            push_hex_or_str(out, table_bytes);
            push_varint(out, u64::from(*fixup_format));
            push_varint(out, u64::from(*fixup_import));
            push_varint(out, *binding_file_offset);
            push_varint(out, *symbol_file_offset);
            push_str(out, name);
            push_varint(out, *name_file_offset);
            push_str(out, library);
            push_varint(out, *library_file_offset);
        }
        if let Some(PeExceptionScopeEvidence {
            kind,
            language_data_address,
            language_data_file_offset,
            language_handler_address,
            handler_slot_address,
            termination_callbacks,
            witnesses,
            fh4,
        }) = pe_scope_table
        {
            push_str(out, kind);
            push_varint(out, *language_data_address);
            push_varint(out, *language_data_file_offset);
            push_varint(out, *language_handler_address);
            push_opt_u64(out, *handler_slot_address, *language_handler_address);
            push_varint(out, termination_callbacks.len() as u64);
            for PeExceptionTermination {
                protected_start,
                protected_end,
                callback_address,
                file_offset,
                bytes,
            } in termination_callbacks
            {
                push_varint(out, *protected_start);
                push_varint(out, delta(*protected_end, *protected_start));
                push_varint(out, *callback_address);
                push_varint(out, *file_offset);
                push_hex_or_str(out, bytes);
            }
            push_varint(out, witnesses.len() as u64);
            for witness in witnesses {
                push_pe_witness(out, witness);
            }
            match fh4 {
                None => out.push(0),
                Some(PeFh4Evidence {
                    function_info_address,
                    unwind_actions,
                    catch_continuations,
                    unsupported,
                }) => {
                    out.push(1);
                    push_varint(out, *function_info_address);
                    push_varint(out, unwind_actions.len() as u64);
                    for PeFh4UnwindAction {
                        callback_address,
                        record,
                        body_end,
                    } in unwind_actions
                    {
                        push_varint(out, *callback_address);
                        push_pe_witness(out, record);
                        push_opt_u64(out, *body_end, *callback_address);
                    }
                    push_varint(out, catch_continuations.len() as u64);
                    for PeFh4Catch {
                        catch_function_address,
                        continuation_address,
                        protected_ranges,
                        record,
                    } in catch_continuations
                    {
                        push_varint(out, *catch_function_address);
                        push_varint(out, delta(*continuation_address, *catch_function_address));
                        push_varint(out, protected_ranges.len() as u64);
                        for range in protected_ranges {
                            push_varint(out, range.start);
                            push_varint(out, delta(range.end, range.start));
                        }
                        push_pe_witness(out, record);
                    }
                    push_varint(out, unsupported.len() as u64);
                    for item in unsupported {
                        push_str(out, item);
                    }
                }
            }
        }
        if let Some(GoPanicRecoveryEvidence {
            entry,
            end,
            entry_file_offset,
            runtime_deferreturn,
        }) = go_recovery
        {
            push_varint(out, *entry);
            push_varint(out, delta(*end, *entry));
            push_varint(out, *entry_file_offset);
            push_go_function_row(out, runtime_deferreturn);
        }
        push_varint(out, call_sites.len() as u64);
        for ExceptionCallSite {
            protected_start,
            protected_end,
            landing_pad,
            action,
            file_offset,
            bytes,
        } in call_sites
        {
            push_varint(out, *protected_start);
            push_varint(out, delta(*protected_end, *protected_start));
            push_opt_u64(out, *landing_pad, *protected_start);
            push_varint(out, action.map_or(0, NonZeroU64::get));
            push_varint(out, *file_offset);
            push_hex_or_str(out, bytes);
        }
        push_u64_list(out, call_targets, *code_end);
    }

    fn read_str(r: &mut Reader<'_>) -> Result<String> {
        let len = r.usize()?;
        ensure!(
            len <= MAX_STRING_BYTES,
            "binary graph evidence string too long"
        );
        let raw = r.take(len)?;
        Ok(std::str::from_utf8(raw)
            .context("binary graph evidence string is not UTF-8")?
            .to_owned())
    }

    fn read_hex_or_str(r: &mut Reader<'_>) -> Result<String> {
        match r.byte()? {
            0 => {
                let len = r.usize()?;
                ensure!(
                    len <= MAX_STRING_BYTES / 2,
                    "binary graph evidence hex bytes too long"
                );
                Ok(crate::analysis::hex(r.take(len)?))
            }
            1 => read_str(r),
            _ => bail!("invalid binary graph evidence bytes tag"),
        }
    }

    fn read_opt_u64(r: &mut Reader<'_>, base: u64) -> Result<Option<u64>> {
        match r.byte()? {
            0 => Ok(None),
            1 => Ok(Some(undelta(r.varint()?, base))),
            _ => bail!("invalid binary graph evidence option flag"),
        }
    }

    fn read_opt_str(r: &mut Reader<'_>) -> Result<Option<String>> {
        match r.byte()? {
            0 => Ok(None),
            1 => Ok(Some(read_str(r)?)),
            _ => bail!("invalid binary graph evidence string option flag"),
        }
    }

    fn read_u64_list(r: &mut Reader<'_>, base: u64) -> Result<Vec<u64>> {
        let count = r.count(MAX_LIST, 1)?;
        let mut out = Vec::new();
        out.try_reserve_exact(count)
            .context("allocating binary graph evidence address list")?;
        let mut prev = base;
        for _ in 0..count {
            prev = undelta(r.varint()?, prev);
            out.push(prev);
        }
        Ok(out)
    }

    fn read_pe_string(r: &mut Reader<'_>) -> Result<PeString> {
        Ok(PeString {
            text: read_str(r)?,
            file_offset: r.varint()?,
        })
    }

    fn read_go_function_row(r: &mut Reader<'_>) -> Result<GoFunctionRow> {
        let address = r.varint()?;
        let table_entry_file_offset = r.varint()?;
        let function_id = r.byte()?;
        let function_id_file_offset = undelta(r.varint()?, table_entry_file_offset);
        let function_flags = r.byte()?;
        let function_flags_file_offset = undelta(r.varint()?, table_entry_file_offset);
        let name = read_opt_str(r)?;
        Ok(GoFunctionRow {
            address,
            table_entry_file_offset,
            function_id,
            function_id_file_offset,
            function_flags,
            function_flags_file_offset,
            name,
        })
    }

    fn read_pe_witness(r: &mut Reader<'_>) -> Result<PeExceptionScopeWitness> {
        Ok(PeExceptionScopeWitness {
            address: r.varint()?,
            file_offset: r.varint()?,
            bytes: read_hex_or_str(r)?,
        })
    }

    pub(super) fn decode_thumb_it(bytes: &[u8]) -> Result<ThumbItSlot> {
        let mut r = Reader::new(bytes);
        let origin = r.varint()?;
        let condition = r.byte()?;
        let last = match r.byte()? {
            0 => false,
            1 => true,
            _ => bail!("invalid binary thumb_it last flag"),
        };
        ensure!(r.is_empty(), "binary thumb_it has trailing bytes");
        Ok(ThumbItSlot {
            origin,
            condition,
            last,
        })
    }

    pub(super) fn decode_xbe_kernel_import(bytes: &[u8]) -> Result<XbeKernelImport> {
        let mut r = Reader::new(bytes);
        let address = r.varint()?;
        let file_offset = r.varint()?;
        let raw = u32::try_from(r.varint()?).context("binary xbe raw overflow")?;
        let ordinal = u32::try_from(r.varint()?).context("binary xbe ordinal overflow")?;
        ensure!(r.is_empty(), "binary xbe kernel import has trailing bytes");
        Ok(XbeKernelImport {
            address,
            file_offset,
            raw,
            ordinal,
        })
    }

    pub(super) fn decode_pe_import(bytes: &[u8]) -> Result<PeImportTransfer> {
        let mut r = Reader::new(bytes);
        let flags = r.byte()?;
        ensure!(flags & !0x1f == 0, "invalid binary pe_import flags");
        let slot_address = r.varint()?;
        let load_address = undelta(r.varint()?, slot_address);
        let setup_address = if flags & (1 << 0) != 0 {
            Some(undelta(r.varint()?, load_address))
        } else {
            None
        };
        let target_slot = if flags & (1 << 1) != 0 {
            r.varint()?
        } else {
            slot_address
        };
        let iat_file_offset = r.varint()?;
        let descriptor_file_offset = undelta(r.varint()?, iat_file_offset);
        let lookup_file_offset = undelta(r.varint()?, iat_file_offset);
        let library = read_pe_string(&mut r)?;
        let name = if flags & (1 << 2) != 0 {
            Some(read_pe_string(&mut r)?)
        } else {
            None
        };
        let ordinal = if flags & (1 << 3) != 0 {
            Some(u16::try_from(r.varint()?).context("binary pe_import ordinal overflow")?)
        } else {
            None
        };
        let table = if flags & (1 << 4) != 0 {
            PeImportTable::DelayLoad
        } else {
            PeImportTable::Ordinary
        };
        ensure!(r.is_empty(), "binary pe_import has trailing bytes");
        Ok(PeImportTransfer {
            use_site: PeImportUse {
                slot_address,
                load_address,
                setup_address,
            },
            target: PeImportTarget {
                slot_address: target_slot,
                iat_file_offset,
                descriptor_file_offset,
                lookup_file_offset,
                library,
                name,
                ordinal,
                table,
            },
        })
    }

    pub(super) fn decode_go_call(bytes: &[u8]) -> Result<GoCallEvidence> {
        let mut r = Reader::new(bytes);
        let flags = r.byte()?;
        ensure!(flags & !0x0f == 0, "invalid binary go_call flags");
        let layout = if flags & 1 == 0 {
            GoPclnLayout::Go118
        } else {
            GoPclnLayout::Go120
        };
        let caller_entry = r.varint()?;
        let caller_table_entry_file_offset = r.varint()?;
        let callee = if flags & (1 << 1) != 0 {
            let address = undelta(r.varint()?, caller_entry);
            let table_entry_file_offset = undelta(r.varint()?, caller_table_entry_file_offset);
            let function_flags = r.byte()?;
            let arg_live_reference_file_offset = undelta(r.varint()?, table_entry_file_offset);
            let arg_live_reference =
                u32::try_from(r.varint()?).context("binary go_call arg_live_reference overflow")?;
            Some(GoCallTargetEvidence {
                address,
                table_entry_file_offset,
                function_flags,
                arg_live_reference_file_offset,
                arg_live_reference,
            })
        } else {
            None
        };
        let stack_callee = if flags & (1 << 2) != 0 {
            let address = undelta(r.varint()?, caller_entry);
            let go_version = read_str(&mut r)?;
            let table_entry_file_offset = undelta(r.varint()?, caller_table_entry_file_offset);
            let function_id = r.byte()?;
            let function_id_file_offset = undelta(r.varint()?, table_entry_file_offset);
            let function_flags = r.byte()?;
            let function_flags_file_offset = undelta(r.varint()?, table_entry_file_offset);
            let args_size =
                u32::try_from(r.varint()?).context("binary go_call args_size overflow")?;
            let args_size_file_offset = undelta(r.varint()?, table_entry_file_offset);
            Some(GoStackCallTargetEvidence {
                address,
                go_version,
                table_entry_file_offset,
                function_id,
                function_id_file_offset,
                function_flags,
                function_flags_file_offset,
                args_size,
                args_size_file_offset,
            })
        } else {
            None
        };
        let abi = if flags & (1 << 3) != 0 {
            let mask = r.byte()?;
            ensure!(mask & !0x1f == 0, "invalid binary go_call abi mask");
            let compiled_caller = (mask & (1 << 0) != 0)
                .then(|| read_go_function_row(&mut r))
                .transpose()?;
            let compiled_callee = (mask & (1 << 1) != 0)
                .then(|| read_go_function_row(&mut r))
                .transpose()?;
            let morestack_callee = (mask & (1 << 2) != 0)
                .then(|| read_go_function_row(&mut r))
                .transpose()?;
            let abi_internal_assembly_callee = (mask & (1 << 3) != 0)
                .then(|| read_go_function_row(&mut r))
                .transpose()?;
            let write_barrier_callee = (mask & (1 << 4) != 0)
                .then(|| read_go_function_row(&mut r))
                .transpose()?;
            Some(Box::new(GoAbiEvidence {
                compiled_caller,
                compiled_callee,
                morestack_callee,
                abi_internal_assembly_callee,
                write_barrier_callee,
            }))
        } else {
            None
        };
        ensure!(r.is_empty(), "binary go_call has trailing bytes");
        Ok(GoCallEvidence {
            layout,
            caller_entry,
            caller_table_entry_file_offset,
            callee,
            stack_callee,
            abi,
        })
    }

    pub(super) fn decode_jump_table(bytes: &[u8]) -> Result<JumpTableEvidence> {
        let mut r = Reader::new(bytes);
        let encoding = read_str(&mut r)?;
        let selector = read_str(&mut r)?;
        let guard_address = r.varint()?;
        let alternate_guard_address = read_opt_u64(&mut r, guard_address)?;
        let extra_guard_addresses = read_u64_list(&mut r, guard_address)?;
        let rg_count = r.count(MAX_LIST, 4)?;
        let mut reentry_guards = Vec::new();
        reentry_guards
            .try_reserve_exact(rg_count)
            .context("allocating binary reentry guards")?;
        for _ in 0..rg_count {
            let compare_address = undelta(r.varint()?, guard_address);
            let rg_guard = undelta(r.varint()?, compare_address);
            let bridge_start = undelta(r.varint()?, rg_guard);
            let reentry_address = undelta(r.varint()?, bridge_start);
            reentry_guards.push(ReentryGuardEvidence {
                compare_address,
                guard_address: rg_guard,
                bridge_start,
                reentry_address,
            });
        }
        let default_address = read_opt_u64(&mut r, guard_address)?;
        let table_address = r.varint()?;
        let table_file_offset = r.varint()?;
        let target_base = read_opt_u64(&mut r, table_address)?;
        let index_remap = match r.byte()? {
            0 => None,
            1 => Some(IndexRemapEvidence {
                address: undelta(r.varint()?, table_address),
                file_offset: undelta(r.varint()?, table_file_offset),
                bytes: read_hex_or_str(&mut r)?,
            }),
            _ => bail!("invalid binary jump_table index_remap tag"),
        };
        let selector_proof = match r.byte()? {
            0 => None,
            1 => {
                let compare_address = undelta(r.varint()?, guard_address);
                let bound_register = read_str(&mut r)?;
                let upper_bound =
                    u32::try_from(r.varint()?).context("binary jump_table upper_bound overflow")?;
                let definition_addresses = read_u64_list(&mut r, compare_address)?;
                Some(SelectorProof::RegisterBound {
                    compare_address,
                    bound_register,
                    upper_bound,
                    definition_addresses,
                })
            }
            2 => {
                let compare_address = undelta(r.varint()?, guard_address);
                let source = read_str(&mut r)?;
                let input_upper_bound = r.varint()?;
                let addend = r.varint()?;
                let mask = u64::from_le_bytes(r.take(8)?.try_into()?);
                let shift = r.byte()?;
                let calculation_addresses = read_u64_list(&mut r, compare_address)?;
                Some(SelectorProof::RoundedUnsigned {
                    compare_address,
                    source,
                    input_upper_bound,
                    addend,
                    mask,
                    shift,
                    calculation_addresses,
                })
            }
            _ => bail!("invalid binary jump_table selector_proof tag"),
        };
        let entry_count = r.count(MAX_LIST, 6)?;
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(entry_count)
            .context("allocating binary jump table entries")?;
        let (mut prev_entry, mut prev_off, mut prev_target) =
            (table_address, table_file_offset, guard_address);
        for _ in 0..entry_count {
            let index = u32::try_from(r.varint()?).context("binary jump_table index overflow")?;
            let entry_address = undelta(r.varint()?, prev_entry);
            let file_offset = undelta(r.varint()?, prev_off);
            let bytes = read_hex_or_str(&mut r)?;
            let target_address = undelta(r.varint()?, prev_target);
            entries.push(JumpTableEntry {
                index,
                entry_address,
                file_offset,
                bytes,
                target_address,
            });
            prev_entry = entry_address;
            prev_off = file_offset;
            prev_target = target_address;
        }
        let assumption_count = r.count(MAX_LIST, 1)?;
        let mut assumptions = Vec::new();
        assumptions
            .try_reserve_exact(assumption_count)
            .context("allocating binary jump table assumptions")?;
        for _ in 0..assumption_count {
            assumptions.push(read_str(&mut r)?);
        }
        ensure!(r.is_empty(), "binary jump_table has trailing bytes");
        Ok(JumpTableEvidence {
            encoding,
            selector,
            guard_address,
            alternate_guard_address,
            extra_guard_addresses,
            reentry_guards,
            default_address,
            table_address,
            table_file_offset,
            target_base,
            index_remap,
            selector_proof,
            entries,
            assumptions,
        })
    }

    pub(super) fn decode_exception_cleanup(bytes: &[u8]) -> Result<ExceptionCleanupEvidence> {
        let mut r = Reader::new(bytes);
        ensure!(
            r.byte()? == EXCEPTION_CLEANUP_BINARY_MAGIC,
            "invalid binary exception cleanup magic"
        );
        let flags = r.byte()?;
        ensure!(flags & !0x3f == 0, "invalid binary exception cleanup flags");
        let status = if flags & 1 == 0 {
            AnalysisStatus::Complete
        } else {
            AnalysisStatus::Partial
        };
        let ordinary_block_count = r.usize()?;
        let code_end = r.varint()?;
        let descriptor_file_offset = r.varint()?;
        let descriptor_bytes = read_hex_or_str(&mut r)?;
        let lsda_address = (flags & (1 << 1) != 0).then(|| r.varint()).transpose()?;
        let lsda_file_offset = (flags & (1 << 2) != 0).then(|| r.varint()).transpose()?;
        let macho_lsda_type_table = if flags & (1 << 3) != 0 {
            let base_file_offset = r.varint()?;
            let header_bytes = read_hex_or_str(&mut r)?;
            let slot_address = r.varint()?;
            let slot_file_offset = r.varint()?;
            let table_file_offset = r.varint()?;
            let table_bytes = read_hex_or_str(&mut r)?;
            let fixup_format = u16::try_from(r.varint()?)
                .context("binary macho personality fixup_format overflow")?;
            let fixup_import = u32::try_from(r.varint()?)
                .context("binary macho personality fixup_import overflow")?;
            let binding_file_offset = r.varint()?;
            let symbol_file_offset = r.varint()?;
            let name = read_str(&mut r)?;
            let name_file_offset = r.varint()?;
            let library = read_str(&mut r)?;
            let library_file_offset = r.varint()?;
            Some(MachoLsdaTypeTableEvidence {
                base_file_offset,
                header_bytes,
                personality: MachoLsdaPersonalityEvidence {
                    slot_address,
                    slot_file_offset,
                    table_file_offset,
                    table_bytes,
                    fixup_format,
                    fixup_import,
                    binding_file_offset,
                    symbol_file_offset,
                    name,
                    name_file_offset,
                    library,
                    library_file_offset,
                },
            })
        } else {
            None
        };
        let pe_scope_table = if flags & (1 << 4) != 0 {
            let kind = read_str(&mut r)?;
            let language_data_address = r.varint()?;
            let language_data_file_offset = r.varint()?;
            let language_handler_address = r.varint()?;
            let handler_slot_address = read_opt_u64(&mut r, language_handler_address)?;
            let term_count = r.count(MAX_LIST, 6)?;
            let mut termination_callbacks = Vec::new();
            termination_callbacks
                .try_reserve_exact(term_count)
                .context("allocating binary pe termination callbacks")?;
            for _ in 0..term_count {
                let protected_start = r.varint()?;
                let protected_end = undelta(r.varint()?, protected_start);
                let callback_address = r.varint()?;
                let file_offset = r.varint()?;
                let bytes = read_hex_or_str(&mut r)?;
                termination_callbacks.push(PeExceptionTermination {
                    protected_start,
                    protected_end,
                    callback_address,
                    file_offset,
                    bytes,
                });
            }
            let witness_count = r.count(MAX_LIST, 3)?;
            let mut witnesses = Vec::new();
            witnesses
                .try_reserve_exact(witness_count)
                .context("allocating binary pe scope witnesses")?;
            for _ in 0..witness_count {
                witnesses.push(read_pe_witness(&mut r)?);
            }
            let fh4 = match r.byte()? {
                0 => None,
                1 => {
                    let function_info_address = r.varint()?;
                    let action_count = r.count(MAX_LIST, 5)?;
                    let mut unwind_actions = Vec::new();
                    unwind_actions
                        .try_reserve_exact(action_count)
                        .context("allocating binary fh4 unwind actions")?;
                    for _ in 0..action_count {
                        let callback_address = r.varint()?;
                        let record = read_pe_witness(&mut r)?;
                        let body_end = read_opt_u64(&mut r, callback_address)?;
                        unwind_actions.push(PeFh4UnwindAction {
                            callback_address,
                            record,
                            body_end,
                        });
                    }
                    let catch_count = r.count(MAX_LIST, 6)?;
                    let mut catch_continuations = Vec::new();
                    catch_continuations
                        .try_reserve_exact(catch_count)
                        .context("allocating binary fh4 catch continuations")?;
                    for _ in 0..catch_count {
                        let catch_function_address = r.varint()?;
                        let continuation_address = undelta(r.varint()?, catch_function_address);
                        let range_count = r.count(MAX_LIST, 2)?;
                        let mut protected_ranges = Vec::new();
                        protected_ranges
                            .try_reserve_exact(range_count)
                            .context("allocating binary fh4 protected ranges")?;
                        for _ in 0..range_count {
                            let start = r.varint()?;
                            let end = undelta(r.varint()?, start);
                            protected_ranges.push(Range { start, end });
                        }
                        let record = read_pe_witness(&mut r)?;
                        catch_continuations.push(PeFh4Catch {
                            catch_function_address,
                            continuation_address,
                            protected_ranges,
                            record,
                        });
                    }
                    let unsup_count = r.count(MAX_LIST, 1)?;
                    let mut unsupported = Vec::new();
                    unsupported
                        .try_reserve_exact(unsup_count)
                        .context("allocating binary fh4 unsupported list")?;
                    for _ in 0..unsup_count {
                        unsupported.push(read_str(&mut r)?);
                    }
                    Some(PeFh4Evidence {
                        function_info_address,
                        unwind_actions,
                        catch_continuations,
                        unsupported,
                    })
                }
                _ => bail!("invalid binary pe_scope_table fh4 flag"),
            };
            Some(PeExceptionScopeEvidence {
                kind,
                language_data_address,
                language_data_file_offset,
                language_handler_address,
                handler_slot_address,
                termination_callbacks,
                witnesses,
                fh4,
            })
        } else {
            None
        };
        let go_recovery = if flags & (1 << 5) != 0 {
            let entry = r.varint()?;
            let end = undelta(r.varint()?, entry);
            let entry_file_offset = r.varint()?;
            let runtime_deferreturn = read_go_function_row(&mut r)?;
            Some(GoPanicRecoveryEvidence {
                entry,
                end,
                entry_file_offset,
                runtime_deferreturn,
            })
        } else {
            None
        };
        let site_count = r.count(MAX_LIST, 3)?;
        let mut call_sites = Vec::new();
        call_sites
            .try_reserve_exact(site_count)
            .context("allocating binary exception call sites")?;
        for _ in 0..site_count {
            let protected_start = r.varint()?;
            let protected_end = undelta(r.varint()?, protected_start);
            let landing_pad = read_opt_u64(&mut r, protected_start)?;
            let action = NonZeroU64::new(r.varint()?);
            let file_offset = r.varint()?;
            let bytes = read_hex_or_str(&mut r)?;
            call_sites.push(ExceptionCallSite {
                protected_start,
                protected_end,
                landing_pad,
                action,
                file_offset,
                bytes,
            });
        }
        let call_targets = read_u64_list(&mut r, code_end)?;
        ensure!(r.is_empty(), "binary exception cleanup has trailing bytes");
        Ok(ExceptionCleanupEvidence {
            ordinary_block_count,
            code_end,
            descriptor_file_offset,
            descriptor_bytes,
            lsda_address,
            lsda_file_offset,
            macho_lsda_type_table,
            pe_scope_table,
            go_recovery,
            call_sites,
            status,
            call_targets,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::strings::fixtures;

    fn record(
        address: u64,
        bytes: &str,
        text: &str,
        flow: &str,
        successors: Vec<u64>,
    ) -> InstructionRecord {
        InstructionRecord {
            address,
            size: (bytes.len() / 2) as u32,
            bytes: crate::analysis::RecordBytes::from_hex(&bytes.to_owned()).unwrap(),
            text: text.to_owned(),
            flow: flow.to_owned().into(),
            successors: successors.into(),
            thumb_it: None,
            jump_table: None,
            go_call: None,
            pe_import: None,
            xbe_kernel_import: None,
        }
    }

    fn graph(format: &str, architecture: &str, entry: u64, blocks: Vec<Block>) -> FunctionGraph {
        FunctionGraph {
            schema_version: 2,
            exception_cleanup: None,
            stage: "reachable_disassembly".to_owned(),
            format: format.to_owned(),
            architecture: architecture.to_owned(),
            arm_mode: None,
            entry,
            limits: Limits {
                max_instructions: 64,
                max_blocks: 16,
            },
            status: AnalysisStatus::Complete,
            boundary_confidence: BoundaryConfidence::Unknown,
            instruction_count: blocks.iter().map(|block| block.instructions.len()).sum(),
            blocks,
            call_targets: Vec::new(),
            warnings: Vec::new(),
        }
    }

    fn round_trip(graph: &FunctionGraph) -> Encoded {
        let encoded = encode(graph).unwrap();
        let decoded = decode_versioned(
            encoded.version(),
            &encoded.structure,
            &encoded.bytes,
            &encoded.text,
            &encoded.extra,
        )
        .unwrap();
        assert_eq!(
            serde_json::to_string(&decoded).unwrap(),
            serde_json::to_string(graph).unwrap()
        );
        encoded
    }

    /// The x86-64 model spells instructions as iced's MASM formatter does
    /// with default options. The texts below are written out from the
    /// Intel SDM encodings and the MASM operand order (destination first,
    /// operands joined by a bare comma): a graph that spells them so needs
    /// no stored text, size, flow, or successor list.
    #[test]
    fn the_x86_model_spells_simple_instructions_and_stores_only_bytes() {
        let entry = 0x1000;
        let instructions = vec![
            record(0x1000, "55", "push rbp", "next", vec![0x1001]),
            record(0x1001, "4889e5", "mov rbp,rsp", "next", vec![0x1004]),
            record(0x1004, "31c0", "xor eax,eax", "next", vec![0x1006]),
            record(0x1006, "90", "nop", "next", vec![0x1007]),
            record(0x1007, "5d", "pop rbp", "next", vec![0x1008]),
            record(0x1008, "c3", "ret", "return", vec![]),
        ];
        let block = Block {
            start: entry,
            instructions,
            successors: smallvec::smallvec![],
        };
        let encoded = round_trip(&graph("elf", "x86_64", entry, vec![block]));
        assert!(
            encoded.text.is_empty(),
            "{:?}",
            String::from_utf8_lossy(&encoded.text)
        );
        assert_eq!(
            encoded.bytes,
            [0x55, 0x48, 0x89, 0xe5, 0x31, 0xc0, 0x90, 0x5d, 0xc3]
        );
        // Header fields, one block, and one flag byte per instruction.
        assert!(encoded.structure.len() < 32, "{}", encoded.structure.len());
    }

    /// Graphs the analyzer writes decode exactly. The x86 fixture's branches,
    /// fall-throughs, and returns are all predicted from the bytes.
    #[test]
    fn analyzed_x86_graphs_decode_exactly_from_their_bytes() {
        let scratch = fixtures::Scratch::new("graph-codec");
        for code in [
            fixtures::branchy_code(6),
            // call rel32 to the ret after it, jmp rel8 over an int3, ret.
            vec![0xe8, 0x03, 0, 0, 0, 0xeb, 0x01, 0xcc, 0xc3],
            // jmp rax: an unresolved indirect branch.
            vec![0xff, 0xe0],
        ] {
            let path = fixtures::write(&scratch.0, &fixtures::elf64_code(&code));
            let image = crate::image::Image::open(&path).unwrap();
            let graph = crate::analysis::analyze_function_with_profile(
                &image,
                0x1000,
                Limits {
                    max_instructions: 256,
                    max_blocks: 64,
                },
                crate::analysis::AnalysisProfile::Current,
                None,
            )
            .unwrap();
            let encoded = round_trip(&graph);
            assert!(encoded.text.is_empty());
            let bytes: usize = graph
                .blocks
                .iter()
                .flat_map(|block| &block.instructions)
                .map(|record| record.size as usize)
                .sum();
            assert_eq!(encoded.bytes.len(), bytes);
        }
    }

    /// Graphs the analyzer writes for A64 code decode exactly with no stored
    /// text: the yaxpeax-arm display spells every decoded word as the
    /// analyzer does, a rejected whole word by its error, and a truncated
    /// word at the end of the code by its error too. The words are taken
    /// from the Arm ARM encodings: STP x29, x30, [sp, #-16]! (0xa9bf7bfd),
    /// MOV x29, sp (0x910003fd), CBZ x0, +12 (0xb4000060), BL +8
    /// (0x94000002), NOP (0xd503201f), LDP x29, x30, [sp], #16
    /// (0xa8c17bfd), RET (0xd65f03c0); 0xffffffff is unallocated.
    #[test]
    fn analyzed_a64_graphs_decode_exactly_from_their_bytes() {
        let words = |words: &[u32]| -> Vec<u8> {
            words.iter().flat_map(|word| word.to_le_bytes()).collect()
        };
        let scratch = fixtures::Scratch::new("graph-codec-a64");
        let mut truncated = words(&[0xd503201f]);
        truncated.extend_from_slice(&[0x1f, 0x20]);
        for (code, instructions) in [
            (
                words(&[
                    0xa9bf7bfd, 0x910003fd, 0xb4000060, 0x94000002, 0xd503201f, 0xa8c17bfd,
                    0xd65f03c0,
                ]),
                7,
            ),
            (words(&[0xd503201f, 0xffffffff]), 2),
            (truncated, 2),
        ] {
            let mut elf = fixtures::elf64_code(&code);
            // e_machine EM_AARCH64 (183).
            elf[18..20].copy_from_slice(&183_u16.to_le_bytes());
            let path = fixtures::write(&scratch.0, &elf);
            let image = crate::image::Image::open(&path).unwrap();
            let graph = crate::analysis::analyze_function_with_profile(
                &image,
                0x1000,
                Limits {
                    max_instructions: 256,
                    max_blocks: 64,
                },
                crate::analysis::AnalysisProfile::Current,
                None,
            )
            .unwrap();
            assert_eq!(graph.architecture, "aarch64");
            assert_eq!(graph.instruction_count, instructions);
            let encoded = round_trip(&graph);
            assert!(
                encoded.text.is_empty(),
                "{:?}",
                String::from_utf8_lossy(&encoded.text)
            );
            assert_eq!(encoded.bytes, code);
        }
    }

    /// Every field the patterns and models do not cover is stored and
    /// restored: moved addresses, bytes that are not lowercase hex, a size
    /// that differs from the byte count, unknown flow labels, texts no
    /// decoder spells, listed successor and block successor lists, an
    /// empty block, warnings, call targets, and a graph without a model.
    #[test]
    fn values_outside_the_patterns_are_stored_and_restored() {
        let mut odd = vec![
            record(0x2000, "55", "spelled otherwise", "next", vec![0x2001]),
            record(
                0x2010,
                "4889e5",
                "mov rbp,rsp",
                "custom_flow",
                vec![0x1fff, 0x2013, 7],
            ),
            record(0x2013, "0f", "truncated", "invalid", vec![]),
            record(0x2014, "c3", "ret", "return", vec![0x3000]),
        ];
        odd[1].size = 9;
        odd[2].size = 1;
        let blocks = vec![
            Block {
                start: 0x2000,
                instructions: odd,
                successors: smallvec::smallvec![0x5000, 0x10],
            },
            Block {
                start: 0x1000,
                instructions: Vec::new(),
                successors: smallvec::smallvec![],
            },
            Block {
                start: u64::MAX - 1,
                instructions: vec![record(u64::MAX - 1, "c3", "ret", "return", vec![])],
                successors: smallvec::smallvec![],
            },
        ];
        for (format, architecture) in [("elf", "x86_64"), ("pe", "i386"), ("elf", "mips")] {
            let mut graph = graph(format, architecture, 0x2000, blocks.clone());
            graph.warnings = vec![
                "unresolved indirect call at 0x2010".to_owned(),
                String::new(),
            ];
            graph.call_targets = vec![0x1000, 0x9000, 0x1000];
            graph.status = AnalysisStatus::Partial;
            graph.boundary_confidence = BoundaryConfidence::Verified;
            graph.arm_mode = Some(ArmMode::Thumb);
            let encoded = round_trip(&graph);
            assert!(!encoded.text.is_empty());
        }
        // An A64 graph whose texts are not the decoder's keeps them.
        let a64 = vec![Block {
            start: 0x4000,
            instructions: vec![record(
                0x4000,
                "c0035fd6",
                "return somehow",
                "return",
                vec![],
            )],
            successors: smallvec::smallvec![],
        }];
        let encoded = round_trip(&graph("elf", "aarch64", 0x4000, a64));
        assert_eq!(encoded.text, b"return somehow");
    }

    /// A stored graph decodes with the instruction model its writer
    /// recorded, whatever model this build would choose for its
    /// architecture. Here the architecture text is changed in place to one
    /// that has no model ("x86_6X", the same length, so no recorded length
    /// changes): the graph still decodes, with every instruction field the
    /// x86-64 model predicted when it was written.
    #[test]
    fn the_recorded_model_decodes_even_when_the_architecture_maps_elsewhere() {
        let block = Block {
            start: 0x1000,
            instructions: vec![
                record(0x1000, "55", "push rbp", "next", vec![0x1001]),
                record(0x1001, "c3", "ret", "return", vec![]),
            ],
            successors: smallvec::smallvec![],
        };
        let graph = graph("elf", "x86_64", 0x1000, vec![block]);
        let encoded = encode(&graph).unwrap();
        assert!(encoded.text.is_empty());
        // Extra holds the stage, format, and architecture, in that order.
        let at = encoded
            .extra
            .windows(6)
            .position(|window| window == b"x86_64")
            .unwrap();
        let mut extra = encoded.extra.clone();
        extra[at..at + 6].copy_from_slice(b"x86_6X");
        assert_eq!(Model::for_graph("elf", "x86_6X"), MODEL_NONE);
        let decoded = decode(&encoded.structure, &encoded.bytes, &encoded.text, &extra).unwrap();
        assert_eq!(decoded.architecture, "x86_6X");
        let mut expected = graph.clone();
        expected.architecture = "x86_6X".to_owned();
        assert_eq!(
            serde_json::to_string(&decoded).unwrap(),
            serde_json::to_string(&expected).unwrap()
        );
        // An unknown model is still refused. The model byte follows the
        // schema (1 byte), modes (1), entry 0x1000 (2), the two limits and
        // the instruction count (1 each), and the three string lengths.
        let model_at = 1 + 1 + 2 + 1 + 1 + 1 + 3;
        assert_eq!(encoded.structure[model_at], MODEL_X86_64);
        let mut structure = encoded.structure.clone();
        structure[model_at] = 9;
        let error = decode(&structure, &encoded.bytes, &encoded.text, &extra).unwrap_err();
        assert!(format!("{error:#}").contains("unknown instruction model"));
    }

    /// Damaged streams are rejected or decode to some graph; they never
    /// panic or allocate beyond their own size. Counts are bounded by the
    /// bytes that remain, so a huge declared count fails at once.
    #[test]
    fn damaged_streams_are_rejected_without_panicking() {
        let block = Block {
            start: 0x1000,
            instructions: vec![
                record(0x1000, "55", "push rbp", "next", vec![0x1001]),
                record(0x1001, "c3", "ret", "return", vec![]),
            ],
            successors: smallvec::smallvec![],
        };
        let mut graph = graph("elf", "x86_64", 0x1000, vec![block]);
        graph.warnings = vec!["w".to_owned()];
        let encoded = encode(&graph).unwrap();
        let streams = [
            encoded.structure.clone(),
            encoded.bytes.clone(),
            encoded.text.clone(),
            encoded.extra.clone(),
        ];
        for stream in 0..4 {
            for cut in 0..streams[stream].len() {
                let mut damaged = streams.clone();
                damaged[stream].truncate(cut);
                assert!(decode(&damaged[0], &damaged[1], &damaged[2], &damaged[3]).is_err());
            }
            for at in 0..streams[stream].len() {
                for value in [0, 0x7f, 0x80, 0xff] {
                    let mut damaged = streams.clone();
                    damaged[stream][at] = value;
                    let _ = decode(&damaged[0], &damaged[1], &damaged[2], &damaged[3]);
                }
            }
            let mut longer = streams.clone();
            longer[stream].push(0);
            assert!(decode(&longer[0], &longer[1], &longer[2], &longer[3]).is_err());
        }
        // Schema 2, no modes, entry 0, limits 1 and 1, no instructions,
        // three empty strings, no model, no call targets or warnings, and
        // then a block count of 2^60 with nothing after it.
        let mut huge = vec![2, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0];
        push_varint(&mut huge, 1 << 60);
        let error = decode(&huge, &[], &[], &[]).unwrap_err();
        assert!(format!("{error:#}").contains("too many"), "{error:#}");
    }

    #[test]
    fn an_ordinary_graph_keeps_the_version_two_streams() {
        let encoded = round_trip(&graph("test", "none", 1, vec![]));
        assert_eq!(encoded.version(), GRAPH_CODEC_VERSION);
        assert_eq!(
            encoded.structure,
            [2, 0, 1, 64, 16, 0, 21, 4, 4, 0, 0, 0, 0]
        );
        assert_eq!(encoded.extra, b"reachable_disassemblytestnone");
        assert!(encoded.bytes.is_empty() && encoded.text.is_empty());
    }

    #[test]
    fn compact_xbe_graph_retains_kernel_import_evidence_in_block_pages() {
        let entry = 0x11414;
        let mut call = record(
            entry,
            "ff15e4401f00",
            "call dword ptr ds:[1F40E4h]",
            "indirect_call",
            vec![entry + 6],
        );
        call.xbe_kernel_import = Some(Box::new(crate::xbe::XbeKernelImport {
            address: 0x1f40e4,
            file_offset: 0x1e40e4,
            raw: 0x8000_0018,
            ordinal: 24,
        }));
        let graph = graph(
            "xbe",
            "i386",
            entry,
            vec![Block {
                start: entry,
                instructions: vec![call],
                successors: smallvec::smallvec![entry + 6],
            }],
        );
        let (encoded, index) = encode_indexed(&graph).unwrap();
        assert_eq!(encoded, round_trip(&graph));
        let checkpoint = index.blocks[0];
        let starts = checkpoint.offsets.map(|offset| offset as usize);
        let block = BlockDecoder::new(index.model)
            .unwrap()
            .decode(
                checkpoint.expected_block,
                1,
                &encoded.structure[starts[0]..],
                &encoded.bytes[starts[1]..],
                &encoded.text[starts[2]..],
                &encoded.extra[starts[3]..],
            )
            .unwrap();
        assert_eq!(
            block.instructions[0].xbe_kernel_import,
            graph.blocks[0].instructions[0].xbe_kernel_import
        );
        assert_eq!(block.instructions[0].successors[..], [entry + 6]);
    }

    fn exception_fixture() -> FunctionGraph {
        use crate::analysis::{
            PeExceptionScopeEvidence, PeExceptionScopeWitness, PeFh4Catch, PeFh4Evidence,
            PeFh4UnwindAction,
        };

        let block = |address, text| Block {
            start: address,
            instructions: vec![record(address, "c3", text, "return", vec![])],
            successors: smallvec::smallvec![],
        };
        let mut graph = graph("pe", "x86_64", 0x1000, vec![block(0x1000, "ret")]);
        let record = PeExceptionScopeWitness {
            address: 0x4800,
            file_offset: 0x3800,
            bytes: "101820".to_owned(),
        };
        graph.status = AnalysisStatus::Partial;
        graph.instruction_count = 3;
        graph.exception_cleanup = Some(Box::new(ExceptionCleanup {
            blocks: vec![block(0x1004, "ret"), block(0x0800, "literal callback")],
            evidence: ExceptionCleanupEvidence {
                ordinary_block_count: 1,
                code_end: 0x1010,
                descriptor_file_offset: 0x280,
                descriptor_bytes: "001000001010000044400000".to_owned(),
                lsda_address: None,
                lsda_file_offset: None,
                macho_lsda_type_table: None,
                go_recovery: None,
                pe_scope_table: Some(PeExceptionScopeEvidence {
                    kind: "fh4".to_owned(),
                    language_data_address: 0x4448,
                    language_data_file_offset: 0x3448,
                    language_handler_address: 0x1700,
                    handler_slot_address: None,
                    termination_callbacks: Vec::new(),
                    witnesses: vec![record.clone()],
                    fh4: Some(PeFh4Evidence {
                        function_info_address: 0x4488,
                        unwind_actions: vec![PeFh4UnwindAction {
                            callback_address: 0x0800,
                            record: record.clone(),
                            body_end: Some(0x0801),
                        }],
                        catch_continuations: vec![PeFh4Catch {
                            catch_function_address: 0x0900,
                            continuation_address: 0x1004,
                            protected_ranges: vec![0x1000..0x1004],
                            record,
                        }],
                        unsupported: vec!["exception entry state is unmodeled".to_owned()],
                    }),
                }),
                call_sites: Vec::new(),
                status: AnalysisStatus::Partial,
                call_targets: vec![0x0f00, 0x1800],
            },
        }));
        graph
    }

    #[test]
    fn an_exception_graph_round_trips_evidence_detached_order_and_spelling() {
        let graph = exception_fixture();
        let encoded = round_trip(&graph);
        let version = encoded.version();
        assert_eq!(version, EXCEPTION_GRAPH_CODEC_VERSION);
        assert_eq!(encoded.header()[0], version);
        assert!(parse_header(&encoded.header(), u64::MAX).is_ok());

        let unspelled = decode_unspelled_versioned(
            version,
            &encoded.structure,
            &encoded.bytes,
            &encoded.text,
            &encoded.extra,
        )
        .unwrap();
        assert!(same_graph(&unspelled, &graph, false));
        assert!(!same_graph(&unspelled, &graph, true));
        let cleanup = unspelled.exception_cleanup.unwrap();
        assert_eq!(cleanup.evidence.ordinary_block_count, 1);
        assert_eq!(cleanup.blocks[0].start, 0x1004);
        assert_eq!(cleanup.blocks[0].instructions[0].text, "");
        assert_eq!(cleanup.blocks[1].start, 0x0800);
        assert_eq!(cleanup.blocks[1].instructions[0].text, "literal callback");
    }

    #[test]
    fn indexed_encoding_keeps_both_existing_codec_versions() {
        let mut graph = exception_fixture();
        for version in [EXCEPTION_GRAPH_CODEC_VERSION, GRAPH_CODEC_VERSION] {
            let ordinary = encode(&graph).unwrap();
            let (indexed, index) = encode_indexed(&graph).unwrap();
            assert_eq!(indexed, ordinary);
            assert_eq!(indexed.header(), ordinary.header());
            assert_eq!(indexed.version(), version);
            assert_eq!(index.model, MODEL_X86_64);
            assert_eq!(index.blocks.len(), graph.block_count());

            graph.exception_cleanup = None;
            graph.instruction_count = 1;
        }
    }

    #[test]
    fn checkpoints_decode_only_their_block_in_original_order() {
        let mut graph = exception_fixture();
        let ordinary = &mut graph.blocks[0];
        ordinary.instructions[0].address += 1;
        ordinary
            .instructions
            .insert(0, record(0x1000, "90", "nop", "next", vec![0x1001]));
        graph.instruction_count += 1;
        let detached = &mut graph.exception_cleanup.as_mut().unwrap().blocks;
        detached[1].instructions[0].flow = "callback_return".into();
        let (encoded, index) = encode_indexed(&graph).unwrap();
        let streams = [
            encoded.structure.as_slice(),
            encoded.bytes.as_slice(),
            encoded.text.as_slice(),
            encoded.extra.as_slice(),
        ];
        let whole = decode_versioned(
            encoded.version(),
            streams[0],
            streams[1],
            streams[2],
            streams[3],
        )
        .unwrap();
        assert_eq!(index.blocks[0].expected_block, 0x1000);
        assert_eq!(index.blocks[1].expected_block, 0x1002);
        assert_eq!(index.blocks[2].expected_block, 0x1005);
        let whole_blocks = whole.all_blocks().collect::<Vec<_>>();
        let mut decoder = BlockDecoder::new(index.model).unwrap();
        for ordinal in [2, 0, 1] {
            let checkpoint = &index.blocks[ordinal];
            let expected = whole_blocks[ordinal];
            let slices: [&[u8]; 4] = std::array::from_fn(|stream| {
                let start = checkpoint.offsets[stream] as usize;
                let end = index
                    .blocks
                    .get(ordinal + 1)
                    .map_or(streams[stream].len(), |next| next.offsets[stream] as usize);
                &streams[stream][start..end]
            });
            let decode_slice = |limit, extra| {
                decode_block(
                    index.model,
                    checkpoint.expected_block,
                    limit,
                    slices[0],
                    slices[1],
                    slices[2],
                    extra,
                )
            };
            let actual = decoder
                .decode(
                    checkpoint.expected_block,
                    expected.instructions.len(),
                    slices[0],
                    slices[1],
                    slices[2],
                    slices[3],
                )
                .unwrap();
            assert_eq!(
                serde_json::to_vec(&actual).unwrap(),
                serde_json::to_vec(expected).unwrap()
            );
            assert!(decode_slice(expected.instructions.len() - 1, slices[3]).is_err());
            let mut extra = slices[3].to_vec();
            extra.push(0);
            assert!(decode_slice(expected.instructions.len(), &extra).is_err());
        }
    }

    #[test]
    fn exception_decoding_rejects_inconsistent_counts_and_truncated_evidence() {
        let graph = exception_fixture();
        let encoded = encode(&graph).unwrap();
        let version = encoded.version();
        let decode_fixture = |extra| {
            decode_versioned(
                version,
                &encoded.structure,
                &encoded.bytes,
                &encoded.text,
                extra,
            )
        };
        // Binary ExceptionCleanupEvidence starts with [0x01, flags, ordinary_block_count].
        let mut wrong_count = encoded.extra.clone();
        let prefix_len = graph.stage.len()
            + graph.format.len()
            + graph.architecture.len()
            + graph.warnings.iter().map(String::len).sum::<usize>();
        assert_eq!(wrong_count[prefix_len], EXCEPTION_CLEANUP_BINARY_MAGIC);
        assert_eq!(wrong_count[prefix_len + 2], 1);
        wrong_count[prefix_len + 2] = 9;
        assert!(decode_fixture(&wrong_count).is_err());
        assert!(decode_fixture(&encoded.extra[..encoded.extra.len() - 1]).is_err());

        let mut graph = graph;
        graph.instruction_count -= 1;
        let encoded = encode(&graph).unwrap();
        assert!(
            decode_versioned(
                version,
                &encoded.structure,
                &encoded.bytes,
                &encoded.text,
                &encoded.extra
            )
            .is_err()
        );
    }

    #[test]
    fn headers_record_the_version_and_bounded_stream_lengths() {
        let encoded = Encoded {
            structure: vec![1; 3],
            bytes: vec![2; 200],
            text: Vec::new(),
            extra: vec![4],
            ..Encoded::default()
        };
        let header = encoded.header();
        assert_eq!(header, [GRAPH_CODEC_VERSION, 3, 0xc8, 0x01, 0, 1]);
        assert_eq!(parse_header(&header, 204).unwrap(), [3, 200, 0, 1]);
        assert!(parse_header(&header, 203).is_err());
        assert!(parse_header(&[1, 3, 0, 0, 0], 1 << 20).is_err());
        assert!(parse_header(&header[..5], 1 << 20).is_err());
        let mut trailing = header.clone();
        trailing.push(0);
        assert!(parse_header(&trailing, 1 << 20).is_err());
    }

    #[test]
    fn binary_evidence_codecs_round_trip_keep_legacy_json_readable_and_reject_hostile() {
        use crate::analysis::{GoAbiEvidence, GoCallEvidence, GoCallTargetEvidence, GoFunctionRow};
        use crate::go_pclntab::GoPclnLayout;
        use crate::jump_table::{
            IndexRemapEvidence, JumpTableEntry, JumpTableEvidence, ReentryGuardEvidence,
            SelectorProof,
        };
        use crate::pe_import_calls::{PeImportTransfer, PeImportUse};
        use crate::pe_metadata::{PeImportTable, PeImportTarget, PeString};
        use crate::thumb_it::ThumbItSlot;
        use crate::xbe::XbeKernelImport;

        // 1. ThumbItSlot
        let thumb = ThumbItSlot {
            origin: 0x1000,
            condition: 5,
            last: true,
        };
        let mut buf = Vec::new();
        evidence_codec::encode_thumb_it(&thumb, &mut buf);
        assert_eq!(evidence_codec::decode_thumb_it(&buf).unwrap(), thumb);
        assert!(evidence_codec::decode_thumb_it(&buf[..buf.len() - 1]).is_err());

        // 2. XbeKernelImport
        let xbe = XbeKernelImport {
            address: 0x11000,
            file_offset: 0x200,
            raw: 0x8000_002a,
            ordinal: 42,
        };
        buf.clear();
        evidence_codec::encode_xbe_kernel_import(&xbe, &mut buf);
        assert_eq!(evidence_codec::decode_xbe_kernel_import(&buf).unwrap(), xbe);

        // 3. PeImportTransfer
        let pe = PeImportTransfer {
            use_site: PeImportUse {
                slot_address: 0x14000_5000,
                load_address: 0x14000_1010,
                setup_address: Some(0x14000_1008),
            },
            target: PeImportTarget {
                slot_address: 0x14000_5000,
                iat_file_offset: 0x4000,
                descriptor_file_offset: 0x4100,
                lookup_file_offset: 0x4200,
                library: PeString {
                    text: "KERNEL32.dll".to_owned(),
                    file_offset: 0x4300,
                },
                name: Some(PeString {
                    text: "ExitProcess".to_owned(),
                    file_offset: 0x4320,
                }),
                ordinal: None,
                table: PeImportTable::Ordinary,
            },
        };
        buf.clear();
        evidence_codec::encode_pe_import(&pe, &mut buf);
        assert!(buf.len() < serde_json::to_vec(&pe).unwrap().len());
        assert_eq!(evidence_codec::decode_pe_import(&buf).unwrap(), pe);

        // 4. GoCallEvidence
        let go = GoCallEvidence {
            layout: GoPclnLayout::Go120,
            caller_entry: 0x450000,
            caller_table_entry_file_offset: 0x12000,
            callee: Some(GoCallTargetEvidence {
                address: 0x450100,
                table_entry_file_offset: 0x12040,
                function_flags: 0,
                arg_live_reference_file_offset: 0x12058,
                arg_live_reference: 7,
            }),
            stack_callee: None,
            abi: Some(Box::new(GoAbiEvidence {
                compiled_caller: Some(GoFunctionRow {
                    address: 0x450000,
                    table_entry_file_offset: 0x12000,
                    function_id: 0,
                    function_id_file_offset: 0x12020,
                    function_flags: 0,
                    function_flags_file_offset: 0x12021,
                    name: Some("main.main".to_owned()),
                }),
                ..GoAbiEvidence::default()
            })),
        };
        buf.clear();
        evidence_codec::encode_go_call(&go, &mut buf);
        assert!(buf.len() < serde_json::to_vec(&go).unwrap().len());
        assert_eq!(evidence_codec::decode_go_call(&buf).unwrap(), go);

        // 5. JumpTableEvidence
        let jt = JumpTableEvidence {
            encoding: "relative_i32".to_owned(),
            selector: "eax".to_owned(),
            guard_address: 0x401010,
            alternate_guard_address: Some(0x401004),
            extra_guard_addresses: vec![0x401000],
            reentry_guards: vec![ReentryGuardEvidence {
                compare_address: 0x401008,
                guard_address: 0x40100c,
                bridge_start: 0x40100e,
                reentry_address: 0x401014,
            }],
            default_address: Some(0x401080),
            table_address: 0x404000,
            table_file_offset: 0x3000,
            target_base: Some(0x404000),
            index_remap: Some(IndexRemapEvidence {
                address: 0x404100,
                file_offset: 0x3100,
                bytes: "000102".to_owned(),
            }),
            selector_proof: Some(SelectorProof::RoundedUnsigned {
                compare_address: 0x40100c,
                source: "rdi".to_owned(),
                input_upper_bound: 15,
                addend: 3,
                mask: 0xffff_ffff_ffff_fffc,
                shift: 2,
                calculation_addresses: vec![0x401002, 0x401006],
            }),
            entries: vec![JumpTableEntry {
                index: 0,
                entry_address: 0x404000,
                file_offset: 0x3000,
                bytes: "10000000".to_owned(),
                target_address: 0x401020,
            }],
            assumptions: vec!["callee_saved_rbx".to_owned()],
        };
        buf.clear();
        evidence_codec::encode_jump_table(&jt, &mut buf);
        assert!(buf.len() < serde_json::to_vec(&jt).unwrap().len());
        let decoded_jt = evidence_codec::decode_jump_table(&buf).unwrap();
        assert_eq!(
            serde_json::to_vec(&decoded_jt).unwrap(),
            serde_json::to_vec(&jt).unwrap()
        );
        // Hostile: trailing byte and unknown flag rejected.
        let mut trailing = buf.clone();
        trailing.push(0);
        assert!(evidence_codec::decode_jump_table(&trailing).is_err());

        // 6. ExceptionCleanupEvidence: both binary and legacy JSON decode identically.
        let fixture = exception_fixture();
        let cleanup = &fixture.exception_cleanup.as_ref().unwrap().evidence;
        buf.clear();
        encode_exception_cleanup(cleanup, &mut buf);
        let json = serde_json::to_vec(cleanup).unwrap();
        assert!(buf.len() < json.len());
        assert_eq!(decode_exception_cleanup(&buf).unwrap(), *cleanup);
        assert_eq!(decode_exception_cleanup(&json).unwrap(), *cleanup);
    }

    #[test]
    fn writer_rejects_oversized_string_with_limit_error_for_raw_fallback() {
        let mut graph = exception_fixture();
        graph.warnings.push("w".repeat(MAX_STRING_BYTES + 16));
        let err = encode(&graph).expect_err("oversized warning must not seal unreadable graph");
        assert!(
            err.is::<CodecLimitExceeded>(),
            "expected CodecLimitExceeded, got {err:?}"
        );
    }
}
