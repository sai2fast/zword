use std::collections::{BTreeMap, BTreeSet, VecDeque};

use anyhow::{Context, Result, bail, ensure};
use iced_x86::{
    Code, CodeSize, Decoder, DecoderOptions, FlowControl, Formatter, MasmFormatter, Mnemonic,
    OpKind,
};
use serde::{Deserialize, Serialize};
use yaxpeax_arm::armv8::a64::{DecodeError as ArmDecodeError, Instruction as ArmInstruction};

use crate::aarch64;
use crate::arm32::{self, ArmLocation, ArmMode, DecodeProfile};
use crate::go_pclntab::GoPclnLayout;
use crate::image::{GoImageFunctions, Image, PeUnwindRule};
use crate::pe_import_calls::{self, PeImportTransfer};
pub use crate::thumb_it::ThumbItSlot;
use crate::thumb_it::{ThumbItState, ThumbItStep};

const READ_CHUNK: usize = 16 * 1024;
const MAX_CACHED_WINDOWS: usize = 4;
const MAX_X86_INSTRUCTION_BYTES: u64 = 15;
const MAX_INSTRUCTIONS_PER_BLOCK: usize = 256;
const HARD_MAX_INSTRUCTIONS: usize = 250_000;
const HARD_MAX_BLOCKS: usize = 20_000;
const MAX_WARNINGS: usize = 128;
/// Prefix of the warning that records why a call has no fallthrough edge.
pub const NORETURN_WARNING_PREFIX: &str = "noreturn: ";
/// Prefix of the warning that records why a direct jump's target is not
/// traversed: it is the start of another function.
pub const TAIL_JUMP_WARNING_PREFIX: &str = "tail jump: ";
/// Prefix of the warning that records why the code after a call is not
/// traversed although nothing proves that the callee does not return: the
/// bytes there belong to another function, by the image's own tables. The
/// call either does not return there or control continues outside this
/// function, and the graph is partial for it (issue #24).
pub const FUNCTION_END_WARNING_PREFIX: &str = "function end: ";
/// Bounds of the traversal that looks for a return path in a callee.
const NORETURN_PROOF_LIMITS: Limits = Limits {
    max_instructions: 256,
    max_blocks: 64,
};
/// Callees examined below the analyzed function for a return path.
const MAX_NORETURN_DEPTH: u32 = 2;
/// Rounds of refinement by noreturn calls and recovered tables.
const MAX_REFINEMENTS: usize = 8;
/// Dispatch tables recovered in one function.
const MAX_FUNCTION_TABLES: usize = 64;
/// Jump tables proposed for one function and then rejected before recovery
/// stops proposing. Every proposal costs one traversal of the whole
/// function, and only accepted tables count toward
/// [`MAX_FUNCTION_TABLES`]: without this bound a function of thousands of
/// dispatch-shaped jumps that fail verification paid thousands of
/// traversals. A rejected proposal is unusual in compiled code (the guard
/// was bypassed or a destination rewrote the selector), and a proposal
/// rejected in every one of the [`MAX_REFINEMENTS`] rounds counts once per
/// round, so this allows 32 such jumps in one function.
const MAX_REJECTED_TABLES: usize = 4 * MAX_FUNCTION_TABLES;
/// Prefix of the warning left when [`MAX_REJECTED_TABLES`] stopped
/// jump-table recovery in a function.
const TABLE_PROPOSALS_WARNING_PREFIX: &str = "jump-table recovery stopped: ";

/// The count of rejected jump-table proposals of one function.
#[derive(Debug, Default)]
struct TableProposals {
    rejected: usize,
    /// A proposal was not tried because the limit was reached.
    refused: bool,
}

impl TableProposals {
    /// Whether one more proposal may be traversed. A refusal is remembered
    /// for the function's warning.
    fn may_try(&mut self) -> bool {
        if self.rejected >= MAX_REJECTED_TABLES {
            self.refused = true;
            return false;
        }
        true
    }

    fn rejected(&mut self) {
        self.rejected += 1;
    }

    /// The warning for a function whose recovery stopped at the limit.
    fn warning(&self) -> Option<String> {
        self.refused.then(|| {
            format!(
                "{TABLE_PROPOSALS_WARNING_PREFIX}{} proposed tables were rejected; indirect \
                 jumps not yet resolved were left unresolved",
                self.rejected
            )
        })
    }
}

/// Whether a symbol or import name is a well-known function that does not
/// return to its caller. The list is evidence, not proof: a program can
/// define its own function with one of these names.
///
/// `defined` says the name belongs to a function defined in the image (a
/// symbol or runtime table row) rather than to an import. Short names that
/// programs commonly give their own, returning, helpers are trusted only
/// for imports; a defined function that really never returns is still found
/// by the bounded return-path traversal.
pub(crate) fn is_noreturn_name(name: &str, defined: bool) -> bool {
    /// `err(3)` and friends of BSD libc, and the C++ `terminate`.
    const IMPORT_ONLY: &[&str] = &["err", "errx", "verr", "verrx", "terminate"];
    if defined && IMPORT_ONLY.contains(&name) {
        return false;
    }
    // Go bounds, nil and arithmetic panics: `runtime.panicIndex`,
    // `runtime.goPanicSliceAcap`, `runtime.panicdivide`. Not a method or
    // closure (a further `.`), and not `runtime.panicCheck1` or
    // `runtime.panicCheck2`, which return to the panic helper that called
    // them unless the fault is inside the runtime.
    let go_panic = ["runtime.panic", "runtime.goPanic"].iter().any(|prefix| {
        name.strip_prefix(prefix)
            .is_some_and(|rest| !rest.contains('.') && !rest.starts_with("Check"))
    });
    const EXACT: &[&str] = &[
        // C and POSIX
        "exit",
        "_exit",
        "_Exit",
        "abort",
        "quick_exit",
        "pthread_exit",
        "longjmp",
        "_longjmp",
        "siglongjmp",
        "__longjmp_chk",
        "err",
        "errx",
        "verr",
        "verrx",
        // Compiler and libc support
        "__stack_chk_fail",
        "__stack_chk_fail_local",
        "__assert_fail",
        "__assert_rtn",
        "__assert",
        "__assert_perror_fail",
        "__fortify_fail",
        "__chk_fail",
        "__libc_fatal",
        // C++ runtime
        "__cxa_throw",
        "__cxa_rethrow",
        "__cxa_bad_cast",
        "__cxa_bad_typeid",
        "__cxa_pure_virtual",
        "__cxa_call_unexpected",
        "__cxa_throw_bad_array_new_length",
        "_Unwind_Resume",
        "_ZSt9terminatev",
        "_ZSt10unexpectedv",
        "?terminate@@YAXXZ",
        "terminate",
        "__std_terminate",
        "_CxxThrowException",
        "__ExceptionPtrRethrow",
        // Objective-C runtime (declared `__attribute__((noreturn))` in
        // `objc/objc-exception.h`)
        "objc_exception_throw",
        "objc_exception_rethrow",
        "objc_terminate",
        // Windows
        "ExitProcess",
        "ExitThread",
        // Not FatalAppExitA/W: the SDK does not declare them noreturn and
        // documents a debug kernel that lets the caller continue.
        "FatalExit",
        "RaiseFailFastException",
        "RtlRaiseStatus",
        "RtlExitUserProcess",
        "RtlExitUserThread",
        "_invoke_watson",
        "_invalid_parameter_noinfo_noreturn",
        "__report_rangecheckfailure",
        "__report_gsfailure",
        "_amsg_exit",
        // Rust
        "rust_begin_unwind",
        "__rust_start_panic",
        "rust_panic",
        // Go
        "runtime.throw",
        "runtime.fatal",
        "runtime.fatalthrow",
        "runtime.fatalpanic",
        "runtime.gopanic",
        "runtime.exit",
        "runtime.abort",
        "runtime.Goexit",
        "os.Exit",
        "runtime.throwinit",
        "runtime.sigpanic",
    ];
    EXACT.contains(&name)
        // libstdc++ throw helpers, such as std::__throw_bad_alloc().
        || (name.starts_with("_ZSt") && name.contains("__throw_"))
        // core::panicking::* and std::process::{abort, exit}, legacy and v0
        // mangling. `<core::panicking::AssertKind as Debug>::fmt` returns.
        || (name.contains("4core9panicking") && !name.contains("AssertKind"))
        || name.contains("3std7process5abort")
        || name.contains("3std7process4exit")
        || name.contains("5alloc5alloc18handle_alloc_error")
        || go_panic
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum InstructionSet {
    X86,
    X86_32,
    Aarch64,
    Arm32(ArmMode),
    MipsI,
    R5900,
    Cell(crate::cell_decode::CellIsa),
    Riscv(crate::riscv::Xlen),
    Power(crate::power::Variant),
    Sparc(crate::sparc::Variant),
    Avr,
    Xtensa,
    Mips(crate::mips64::Variant),
}

impl InstructionSet {
    pub(crate) fn for_image(image: &Image) -> Option<Self> {
        if image.info.architecture == "arm" && !image.is_arm32_elf() {
            return None;
        }
        if crate::cell_decode::CellIsa::for_architecture(&image.info.architecture).is_some()
            && image.cell_code_ranges().is_none()
        {
            return None;
        }
        Self::for_format(&image.info.format, &image.info.architecture)
    }

    pub(crate) fn for_format(format: &str, architecture: &str) -> Option<Self> {
        match architecture {
            "x86_64" => Some(Self::X86),
            "i386" if matches!(format, "elf" | "pe" | crate::xbe::FORMAT) => Some(Self::X86_32),
            // Raw ARM32 firmware views (raw_firmware) decode like ARM ELF code.
            "arm" if matches!(format, "elf" | "raw_firmware") => Some(Self::Arm32(ArmMode::Arm)),
            "mipsel" if matches!(format, "elf" | "ps-x-exe") => Some(Self::MipsI),
            crate::mips::R5900_ARCHITECTURE if format == "elf" => Some(Self::R5900),
            architecture if aarch64::is_aarch64(architecture) => Some(Self::Aarch64),
            crate::riscv::RV64_ARCHITECTURE | crate::riscv::RV32_ARCHITECTURE
                if format == "elf" =>
            {
                crate::riscv::Xlen::for_architecture(architecture).map(Self::Riscv)
            }
            crate::power::PPC32_ARCHITECTURE
            | crate::power::PPC64_ARCHITECTURE
            | crate::power::PPC64LE_ARCHITECTURE
                if format == "elf" =>
            {
                crate::power::Variant::for_architecture(architecture).map(Self::Power)
            }
            crate::sparc::SPARC32_ARCHITECTURE | crate::sparc::SPARC64_ARCHITECTURE
                if format == "elf" =>
            {
                crate::sparc::Variant::for_architecture(architecture).map(Self::Sparc)
            }
            crate::avr::ARCHITECTURE if format == "elf" => Some(Self::Avr),
            architecture if format == "elf" && crate::xtensa::is_xtensa(architecture) => {
                Some(Self::Xtensa)
            }
            architecture
                if format == "elf"
                    && crate::mips64::Variant::for_architecture(architecture).is_some() =>
            {
                crate::mips64::Variant::for_architecture(architecture).map(Self::Mips)
            }
            architecture if format == "elf" => {
                crate::cell_decode::CellIsa::for_architecture(architecture).map(Self::Cell)
            }
            _ => None,
        }
    }

    pub(crate) fn max_instruction_bytes(self) -> usize {
        match self {
            Self::X86 | Self::X86_32 => MAX_X86_INSTRUCTION_BYTES as usize,
            Self::Aarch64 => aarch64::INSTRUCTION_BYTES,
            Self::Arm32(_)
            | Self::MipsI
            | Self::R5900
            | Self::Cell(_)
            | Self::Riscv(_)
            | Self::Sparc(_)
            // 32-bit AVR instructions (`lds`, `sts`, `jmp`, `call`).
            | Self::Avr => 4,
            Self::Xtensa => 3,
            Self::Mips(_) => 4,
            // Power10 prefixed instructions are 8 bytes.
            Self::Power(_) => 8,
        }
    }

    pub(crate) fn is_aligned(self, address: u64) -> bool {
        match self {
            Self::Aarch64
            | Self::Arm32(ArmMode::Arm)
            | Self::MipsI
            | Self::R5900
            | Self::Cell(_)
            | Self::Power(_)
            | Self::Sparc(_) => address.is_multiple_of(4),
            Self::Mips(_) => address.is_multiple_of(4),
            // Compressed instructions align every instruction to 2 bytes.
            Self::Arm32(ArmMode::Thumb) | Self::Riscv(_) | Self::Avr => address.is_multiple_of(2),
            _ => true,
        }
    }

    pub(crate) fn address_space_end(self) -> u64 {
        match self {
            Self::X86_32 | Self::Arm32(_) | Self::MipsI | Self::R5900 => 1 << 32,
            Self::Cell(isa) => isa.address_space_end(),
            Self::Riscv(xlen) => xlen.address_space_end(),
            Self::Power(variant) => variant.address_space_end(),
            Self::Sparc(variant) => variant.address_space_end(),
            Self::Avr => crate::avr::PROGRAM_END,
            Self::Xtensa => 1 << 32,
            Self::Mips(variant) => variant.address_space_end(),
            _ => u64::MAX,
        }
    }

    pub(crate) fn is_mips(self) -> bool {
        matches!(self, Self::MipsI | Self::R5900)
    }

    pub(crate) fn decode_mips(self, address: u64, bytes: &[u8]) -> Option<crate::mips::Decoded> {
        match self {
            Self::MipsI => crate::mips::decode(address, bytes),
            Self::R5900 => crate::r5900::decode(address, bytes),
            _ => None,
        }
    }

    pub(crate) fn arm_mode(self) -> Option<ArmMode> {
        match self {
            Self::Arm32(mode) => Some(mode),
            _ => None,
        }
    }
}

/// PowerPC conditional return (`bclr` with a condition, no link, no hint):
/// its taken path returns through LR, exactly as executing a `blr` does.
/// The nearest `blr` word after it (within 16 KiB of the same mapped code)
/// stands for that path, so the graph has a block that returns. The
/// equivalence holds whatever precedes that `blr`: control enters it at the
/// `blr` itself.
fn power_return_site(instruction: &DecodedInstruction, rest: &[u8], address: u64) -> Option<u64> {
    const MAX_SCAN: usize = 16 * 1024;
    let DecodedInstruction::Power(compact) = instruction else {
        return None;
    };
    let word = compact.words[0];
    // bclr: primary 19, XO 16, LK clear, BH zero, BO not "always".
    if word >> 26 != 19
        || (word >> 1) & 0x3ff != 16
        || word & 1 != 0
        || (word >> 11) & 3 != 0
        || crate::power::decode::bo_always(((word >> 21) & 31) as u8)
    {
        return None;
    }
    rest.chunks_exact(4)
        .take(MAX_SCAN / 4)
        .skip(1)
        .position(|chunk| {
            compact.variant.word(chunk.try_into().expect("four bytes")) == 0x4e80_0020
        })
        .map(|index| address.wrapping_add(4 * (index as u64 + 1)))
}

/// The ARM32 mode the image's own metadata gives `address`: mapping and
/// function symbols, a raw flash view's Thumb-only core, the entry point's
/// bit 0, and with `elf_core` also the Thumb-only core a linked ARM ELF
/// declares in its own metadata ([`Image::arm32_elf_core_mode`]):
/// `AnalysisProfile::Current` (one-function commands, sweep v134) and v134
/// discovery. Earlier profiles pass `false`, so their graphs and plans stay
/// as they were saved.
pub(crate) fn observed_arm_mode_with(
    image: &Image,
    address: u64,
    elf_core: bool,
) -> Option<ArmMode> {
    if image.info.format == "macho" && image.info.architecture == "arm" {
        return image
            .armv7_macho_entry_window()
            .filter(|&(start, end)| address.is_multiple_of(2) && (start..end).contains(&address))
            .map(|_| ArmMode::Thumb);
    }
    match image.arm32_location(address) {
        Some(ArmLocation::Code(mode)) => Some(mode),
        Some(ArmLocation::Data) => None,
        None => image
            .arm32_symbol_mode(address)
            .or_else(|| image.arm32_core_mode(address))
            .or_else(|| {
                elf_core
                    .then(|| image.arm32_elf_core_mode(address))
                    .flatten()
            })
            .or_else(|| {
                (image.info.entry == Some(address))
                    .then(|| image.arm32_entry_mode())
                    .flatten()
            }),
    }
}

/// A32 conditional return (`BXcc LR`, `POPcc {..., pc}` and the like,
/// `DecodeProfile::System`): its taken path returns exactly as executing
/// the same return without the condition does. The nearest such word after
/// it (within 16 KiB of the same mapped code, before `read_end`) stands for
/// that path, so the graph has a block that returns, as for a PowerPC
/// conditional `bclr`.
fn arm32_return_site(
    source: &impl CodeSource,
    instruction: &DecodedInstruction,
    address: u64,
    read_end: u64,
) -> Option<u64> {
    const MAX_SCAN: u64 = 16 * 1024;
    let DecodedInstruction::Arm32(decoded) = instruction else {
        return None;
    };
    let wanted = decoded.a32_return_word()?.to_le_bytes();
    let start = address.checked_add(4)?;
    let length = read_end.saturating_sub(start).min(MAX_SCAN);
    let bytes = source.read_code(start, length as usize).ok()?;
    bytes
        .chunks_exact(4)
        .position(|word| word == wanted)
        .map(|index| start + 4 * index as u64)
}

pub(crate) enum DecodedInstruction {
    X86(iced_x86::Instruction),
    Aarch64(Result<ArmInstruction, ArmDecodeError>, usize),
    Arm32(arm32::Decoded),
    MipsI(Option<crate::mips::Decoded>, usize),
    R5900(Option<crate::mips::Decoded>, usize, bool),
    Cell(
        Option<crate::cell_decode::Decoded>,
        usize,
        crate::cell_decode::CellIsa,
    ),
    /// A compact copy of the decode: the full instruction is decoded again
    /// from `raw` only for its text, so this variant stays as small as the
    /// others and needs no drop.
    Riscv(crate::riscv::Compact),
    Power(crate::power::Compact),
    Sparc(crate::sparc::Compact),
    Avr(crate::avr::Compact),
    Xtensa(crate::xtensa::Compact),
    /// MIPS32/MIPS64 (`crate::mips64`): the decode, its length and the
    /// variant (for register names and address wrap).
    Mips(Option<crate::mips64::Insn>, usize, crate::mips64::Variant),
}

impl DecodedInstruction {
    #[inline]
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::X86(instruction) => instruction.len(),
            Self::Aarch64(_, size) => *size,
            Self::Arm32(instruction) => instruction.len(),
            Self::MipsI(_, len) | Self::R5900(_, len, _) => *len,
            Self::Cell(_, len, _) => *len,
            Self::Riscv(compact) => usize::from(compact.len),
            Self::Power(compact) => usize::from(compact.len),
            Self::Sparc(compact) => usize::from(compact.len),
            Self::Avr(compact) => usize::from(compact.len),
            Self::Xtensa(compact) => usize::from(compact.len),
            Self::Mips(_, len, _) => *len,
        }
    }

    #[inline]
    pub(crate) fn next_ip(&self, address: u64) -> u64 {
        match self {
            Self::X86(instruction) if instruction.code_size() == CodeSize::Code32 => {
                u64::from(instruction.next_ip32())
            }
            Self::X86(instruction) => instruction.next_ip(),
            Self::Aarch64(..) => address.wrapping_add(self.len() as u64),
            Self::Cell(_, len, isa) => {
                address.wrapping_add(*len as u64) & (isa.address_space_end() - 1)
            }
            Self::Riscv(compact) => compact.next_ip(address),
            Self::Power(compact) => compact.next_ip(address),
            Self::Sparc(compact) => compact.next_ip(address),
            Self::Avr(compact) => compact.next_ip(address),
            Self::Xtensa(compact) => compact.next_ip(address),
            Self::Mips(_, len, variant) => variant.advance(address, *len as u64),
            Self::Arm32(..) | Self::MipsI(..) | Self::R5900(..) => {
                u64::from((address as u32).wrapping_add(self.len() as u32))
            }
        }
    }

    #[inline]
    pub(crate) fn flow(&self) -> Option<FlowControl> {
        match self {
            Self::X86(instruction) if !instruction.is_invalid() => Some(instruction.flow_control()),
            Self::Aarch64(Ok(instruction), _) => aarch64::flow(instruction),
            Self::Arm32(instruction) => instruction.flow(),
            Self::MipsI(Some(instruction), _) | Self::R5900(Some(instruction), _, _) => {
                Some(instruction.flow)
            }
            Self::Cell(Some(instruction), _, _) => Some(instruction.flow),
            Self::Riscv(compact) => compact.flow(),
            Self::Power(compact) => compact.flow(),
            Self::Sparc(compact) => compact.flow(),
            Self::Avr(compact) => compact.flow(),
            Self::Xtensa(compact) => compact.flow(),
            Self::Mips(Some(instruction), _, _) => Some(crate::mips64::flow_control(instruction)),
            _ => None,
        }
    }

    #[inline]
    pub(crate) fn direct_target(&self, address: u64) -> Option<u64> {
        match self {
            Self::X86(instruction)
                if matches!(
                    instruction.op0_kind(),
                    OpKind::NearBranch16 | OpKind::NearBranch32 | OpKind::NearBranch64
                ) =>
            {
                Some(instruction.near_branch_target())
            }
            Self::Aarch64(Ok(instruction), _) => aarch64::direct_target(address, instruction),
            Self::Arm32(instruction) => instruction.direct_target(address),
            Self::MipsI(Some(instruction), _) | Self::R5900(Some(instruction), _, _) => {
                instruction.target
            }
            Self::Cell(Some(instruction), _, _) => instruction.target,
            Self::Riscv(compact) => compact.target,
            Self::Power(compact) => compact.target,
            Self::Sparc(compact) => compact.target,
            Self::Avr(compact) => compact.target(),
            Self::Xtensa(compact) => compact.target(),
            Self::Mips(Some(instruction), _, _) => instruction.target,
            _ => None,
        }
    }

    #[inline]
    pub(crate) fn unknown_flow(&self) -> bool {
        // A complete word rejected by the decoder may be an instruction from
        // an optional architecture extension, so its flow stays unknown.
        match self {
            Self::Arm32(instruction) => instruction.unknown_flow(),
            Self::MipsI(None, 4) | Self::R5900(None, 4, _) | Self::Cell(None, 4, _) => true,
            Self::Riscv(compact) => compact.unknown_flow(),
            Self::Power(compact) => compact.unknown_flow(),
            Self::Sparc(compact) => compact.unknown_flow(),
            Self::Avr(compact) => compact.unknown_flow(),
            Self::Xtensa(compact) => compact.unknown_flow(),
            Self::Mips(None, 4, _) => true,
            _ => {
                matches!(self, Self::Aarch64(_, aarch64::INSTRUCTION_BYTES))
                    && self.flow().is_none()
            }
        }
    }

    pub(crate) fn arm_target_mode(&self) -> Option<ArmMode> {
        match self {
            Self::Arm32(instruction) => instruction.target_mode(),
            _ => None,
        }
    }

    pub(crate) fn has_delay_slot(&self) -> bool {
        if let Self::Sparc(compact) = self {
            return compact.has_delay_slot();
        }
        matches!(self, Self::MipsI(Some(instruction), _) | Self::R5900(Some(instruction), _, _) if instruction.control.is_some())
            || matches!(self, Self::Mips(Some(instruction), _, _) if instruction.delay)
    }

    pub(crate) fn annuls_delay_slot(&self) -> bool {
        if let Self::Sparc(compact) = self {
            return compact.decoded && compact.delay == crate::sparc::Delay::IfTaken;
        }
        matches!(self, Self::R5900(Some(instruction), _, true) if instruction.flow == FlowControl::ConditionalBranch)
            || matches!(self, Self::Mips(Some(instruction), _, _)
                if instruction.likely && crate::mips64::flow_control(instruction) == FlowControl::ConditionalBranch)
    }

    /// A conditional call (R5900 and MIPS32/64 `bltzal`/`bgezal` on a
    /// register): discovery names its target as a call.
    pub(crate) fn is_r5900_conditional_call(&self) -> bool {
        matches!(self, Self::R5900(Some(instruction), _, _)
            if instruction.flow == FlowControl::ConditionalBranch
                && matches!(instruction.control, Some(crate::mips::Control::Conditional { link: Some(_), .. })))
            || matches!(self, Self::Mips(Some(instruction), _, _) if crate::mips64::is_conditional_call(instruction))
    }

    /// [`Self::text`] through `scratch`, so the returned `String` is
    /// allocated once at its final length instead of growing while the
    /// formatter writes it.
    pub(crate) fn text_with(
        &self,
        formatter: &mut Option<MasmFormatter>,
        scratch: &mut String,
    ) -> String {
        use std::fmt::Write as _;
        scratch.clear();
        match self {
            Self::X86(instruction) => {
                formatter
                    .get_or_insert_with(MasmFormatter::new)
                    .format(instruction, scratch);
            }
            Self::Aarch64(Ok(instruction), _) => {
                let _ = write!(scratch, "{instruction}");
            }
            Self::Aarch64(Err(error), _) => {
                let _ = write!(scratch, "{error}");
            }
            _ => return self.text(formatter),
        }
        scratch.as_str().to_owned()
    }

    pub(crate) fn text(&self, formatter: &mut Option<MasmFormatter>) -> String {
        match self {
            Self::X86(instruction) => {
                let mut text = String::new();
                formatter
                    .get_or_insert_with(MasmFormatter::new)
                    .format(instruction, &mut text);
                text
            }
            Self::Aarch64(Ok(instruction), _) => instruction.to_string(),
            Self::Aarch64(Err(error), _) => error.to_string(),
            Self::Arm32(instruction) => instruction.text(),
            Self::MipsI(Some(instruction), _) | Self::R5900(Some(instruction), _, _) => {
                instruction.text.clone()
            }
            Self::MipsI(None, _) => "unrecognized MIPS-I word".to_owned(),
            Self::R5900(None, _, _) => "unrecognized R5900 word".to_owned(),
            Self::Cell(Some(instruction), _, _) => instruction.text.clone(),
            Self::Cell(None, _, isa) => format!("unrecognized {} word", isa.architecture()),
            Self::Riscv(compact) => compact.text(),
            Self::Power(compact) => compact.text(),
            Self::Sparc(compact) => compact.text(),
            Self::Avr(compact) => compact.text(),
            Self::Xtensa(compact) => compact.text(),
            Self::Mips(Some(instruction), _, variant) => instruction.text(variant.names()),
            Self::Mips(None, _, variant) => {
                format!("unrecognized {} word", variant.architecture())
            }
        }
    }
}

pub(crate) enum InstructionDecoder<'a> {
    X86(Decoder<'a>),
    Aarch64 {
        remaining: &'a [u8],
        ip: u64,
        position: usize,
    },
    Mips {
        remaining: &'a [u8],
        ip: u64,
        position: usize,
        isa: InstructionSet,
    },
    Cell {
        remaining: &'a [u8],
        ip: u64,
        position: usize,
        isa: crate::cell_decode::CellIsa,
    },
    Riscv {
        remaining: &'a [u8],
        ip: u64,
        position: usize,
        xlen: crate::riscv::Xlen,
        pairing: crate::riscv::Pairing,
    },
    Power {
        remaining: &'a [u8],
        ip: u64,
        position: usize,
        variant: crate::power::Variant,
    },
    Sparc {
        remaining: &'a [u8],
        ip: u64,
        position: usize,
        variant: crate::sparc::Variant,
    },
    Avr {
        remaining: &'a [u8],
        ip: u64,
        position: usize,
    },
    Xtensa {
        remaining: &'a [u8],
        ip: u64,
        position: usize,
    },
    Mips64 {
        remaining: &'a [u8],
        ip: u64,
        position: usize,
        variant: crate::mips64::Variant,
    },
    Arm32 {
        remaining: &'a [u8],
        ip: u64,
        position: usize,
        mode: ArmMode,
        profile: DecodeProfile,
    },
}

impl<'a> InstructionDecoder<'a> {
    pub(crate) fn new(isa: InstructionSet, bytes: &'a [u8], ip: u64) -> Self {
        Self::with_arm32_profile(isa, bytes, ip, DecodeProfile::Parallel)
    }

    pub(crate) fn with_arm32_profile(
        isa: InstructionSet,
        bytes: &'a [u8],
        ip: u64,
        profile: DecodeProfile,
    ) -> Self {
        match isa {
            InstructionSet::X86 => Self::X86(Decoder::with_ip(64, bytes, ip, DecoderOptions::NONE)),
            InstructionSet::X86_32 => {
                Self::X86(Decoder::with_ip(32, bytes, ip, DecoderOptions::NONE))
            }
            InstructionSet::Aarch64 => Self::Aarch64 {
                remaining: bytes,
                ip,
                position: 0,
            },
            InstructionSet::MipsI | InstructionSet::R5900 => Self::Mips {
                remaining: bytes,
                ip,
                position: 0,
                isa,
            },
            InstructionSet::Cell(isa) => Self::Cell {
                remaining: bytes,
                ip,
                position: 0,
                isa,
            },
            InstructionSet::Riscv(xlen) => Self::Riscv {
                remaining: bytes,
                ip,
                position: 0,
                xlen,
                pairing: crate::riscv::Pairing::default(),
            },
            InstructionSet::Power(variant) => Self::Power {
                remaining: bytes,
                ip,
                position: 0,
                variant,
            },
            InstructionSet::Sparc(variant) => Self::Sparc {
                remaining: bytes,
                ip,
                position: 0,
                variant,
            },
            InstructionSet::Mips(variant) => Self::Mips64 {
                remaining: bytes,
                ip,
                position: 0,
                variant,
            },
            InstructionSet::Avr => Self::Avr {
                remaining: bytes,
                ip,
                position: 0,
            },
            InstructionSet::Xtensa => Self::Xtensa {
                remaining: bytes,
                ip,
                position: 0,
            },
            InstructionSet::Arm32(mode) => Self::Arm32 {
                remaining: bytes,
                ip,
                position: 0,
                mode,
                profile,
            },
        }
    }

    fn can_decode(&self) -> bool {
        match self {
            Self::X86(decoder) => decoder.can_decode(),
            Self::Aarch64 { remaining, .. }
            | Self::Arm32 { remaining, .. }
            | Self::Mips { remaining, .. }
            | Self::Cell { remaining, .. }
            | Self::Riscv { remaining, .. }
            | Self::Power { remaining, .. }
            | Self::Sparc { remaining, .. }
            | Self::Avr { remaining, .. }
            | Self::Xtensa { remaining, .. } => !remaining.is_empty(),
            Self::Mips64 { remaining, .. } => !remaining.is_empty(),
        }
    }

    fn position(&self) -> usize {
        match self {
            Self::X86(decoder) => decoder.position(),
            Self::Aarch64 { position, .. }
            | Self::Arm32 { position, .. }
            | Self::Mips { position, .. }
            | Self::Cell { position, .. }
            | Self::Riscv { position, .. }
            | Self::Power { position, .. }
            | Self::Sparc { position, .. }
            | Self::Avr { position, .. }
            | Self::Xtensa { position, .. } => *position,
            Self::Mips64 { position, .. } => *position,
        }
    }

    fn ip(&self) -> u64 {
        match self {
            Self::X86(decoder) => decoder.ip(),
            Self::Aarch64 { ip, .. }
            | Self::Arm32 { ip, .. }
            | Self::Mips { ip, .. }
            | Self::Cell { ip, .. }
            | Self::Riscv { ip, .. }
            | Self::Power { ip, .. }
            | Self::Sparc { ip, .. }
            | Self::Avr { ip, .. }
            | Self::Xtensa { ip, .. } => *ip,
            Self::Mips64 { ip, .. } => *ip,
        }
    }

    pub(crate) fn decode(&mut self) -> DecodedInstruction {
        match self {
            Self::X86(decoder) => DecodedInstruction::X86(decoder.decode()),
            Self::Aarch64 {
                remaining,
                ip,
                position,
            } => {
                let len = remaining.len().min(aarch64::INSTRUCTION_BYTES);
                let (bytes, rest) = remaining.split_at(len);
                *remaining = rest;
                *position += len;
                *ip = ip.wrapping_add(len as u64);
                DecodedInstruction::Aarch64(aarch64::decode(bytes), len)
            }
            Self::Mips {
                remaining,
                ip,
                position,
                isa,
            } => {
                let len = remaining.len().min(4);
                let (bytes, rest) = remaining.split_at(len);
                let decoded = isa.decode_mips(*ip, bytes);
                *remaining = rest;
                *position += len;
                *ip = u64::from((*ip as u32).wrapping_add(len as u32));
                if *isa == InstructionSet::R5900 {
                    let likely = <[u8; 4]>::try_from(bytes).ok().is_some_and(|word| {
                        crate::r5900::is_branch_likely(u32::from_le_bytes(word))
                    });
                    DecodedInstruction::R5900(decoded, len, likely)
                } else {
                    DecodedInstruction::MipsI(decoded, len)
                }
            }
            Self::Cell {
                remaining,
                ip,
                position,
                isa,
            } => {
                let len = remaining.len().min(4);
                let (bytes, rest) = remaining.split_at(len);
                let (decoded, width) = isa.decode(*ip, bytes);
                debug_assert_eq!(width, len);
                *remaining = rest;
                *position += len;
                let instruction = DecodedInstruction::Cell(decoded, len, *isa);
                *ip = instruction.next_ip(*ip);
                instruction
            }
            Self::Riscv {
                remaining,
                ip,
                position,
                xlen,
                pairing,
            } => {
                let compact = crate::riscv::Compact::decode(*xlen, *ip, remaining, pairing);
                let len = usize::from(compact.len);
                *remaining = &remaining[len..];
                *position += len;
                *ip = compact.next_ip(*ip);
                DecodedInstruction::Riscv(compact)
            }
            Self::Power {
                remaining,
                ip,
                position,
                variant,
            } => {
                let compact = crate::power::Compact::decode(*variant, *ip, remaining);
                let len = usize::from(compact.len).min(remaining.len());
                *remaining = &remaining[len..];
                *position += len;
                *ip = compact.next_ip(*ip);
                DecodedInstruction::Power(compact)
            }
            Self::Sparc {
                remaining,
                ip,
                position,
                variant,
            } => {
                let compact = crate::sparc::Compact::decode(*variant, *ip, remaining);
                let len = usize::from(compact.len).min(remaining.len());
                *remaining = &remaining[len..];
                *position += len;
                *ip = compact.next_ip(*ip);
                DecodedInstruction::Sparc(compact)
            }
            Self::Avr {
                remaining,
                ip,
                position,
            } => {
                let compact = crate::avr::Compact::decode(*ip, remaining);
                let len = usize::from(compact.len).clamp(1, remaining.len().max(1));
                *remaining = &remaining[len.min(remaining.len())..];
                *position += len;
                *ip = compact.next_ip(*ip);
                DecodedInstruction::Avr(compact)
            }
            Self::Xtensa {
                remaining,
                ip,
                position,
            } => {
                let compact = crate::xtensa::Compact::decode(*ip, remaining);
                let len = usize::from(compact.len).clamp(1, remaining.len().max(1));
                *remaining = &remaining[len.min(remaining.len())..];
                *position += len;
                *ip = compact.next_ip(*ip);
                DecodedInstruction::Xtensa(compact)
            }
            Self::Mips64 {
                remaining,
                ip,
                position,
                variant,
            } => {
                let len = remaining.len().min(4);
                let (bytes, rest) = remaining.split_at(len);
                let decoded = crate::mips64::decode(*variant, *ip, bytes);
                *remaining = rest;
                *position += len;
                *ip = variant.advance(*ip, len as u64);
                DecodedInstruction::Mips(decoded, len, *variant)
            }
            Self::Arm32 {
                remaining,
                ip,
                position,
                mode,
                profile,
            } => {
                let decoded = arm32::decode_with_profile(*mode, remaining, *ip, *profile);
                let len = decoded.len();
                *remaining = &remaining[len..];
                *position += len;
                *ip = ip.wrapping_add(len as u64);
                DecodedInstruction::Arm32(decoded)
            }
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct Limits {
    pub max_instructions: usize,
    pub max_blocks: usize,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AnalysisStatus {
    /// Every directly reachable edge supported by this traversal was visited.
    /// This does not prove the extent of the containing function.
    Complete,
    Partial,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum BoundaryConfidence {
    /// No independent symbol, unwind, or debug boundary has been verified.
    Unknown,
    Inferred,
    Verified,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InstructionRecord {
    pub address: u64,
    pub size: u32,
    /// Original file bytes, serialized as lower-case hexadecimal.
    pub bytes: RecordBytes,
    pub text: String,
    pub flow: Flow,
    /// Explicit instruction-level successors, including targets not recovered locally.
    pub successors: Successors,
    /// Predicate supplied by the contiguous Thumb IT instruction at the origin.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thumb_it: Option<ThumbItSlot>,
    /// File-backed evidence for inferred destinations of an indirect jump.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jump_table: Option<Box<crate::jump_table::JumpTableEvidence>>,
    /// Runtime table evidence for the call site and any verified Go target.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub go_call: Option<Box<GoCallEvidence>>,
    /// Import identity for this instruction's slot use, independent of its runtime target.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pe_import: Option<Box<PeImportTransfer>>,
    /// Observed XBE kernel thunk slot used by a statically addressed transfer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xbe_kernel_import: Option<Box<crate::xbe::XbeKernelImport>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GoCallEvidence {
    pub layout: GoPclnLayout,
    pub caller_entry: u64,
    pub caller_table_entry_file_offset: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub callee: Option<GoCallTargetEvidence>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stack_callee: Option<GoStackCallTargetEvidence>,
    /// Runtime table rows that fix the Go ABI of this call where no
    /// argument-liveness proof does. Added only by sweep profiles from v46.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub abi: Option<Box<GoAbiEvidence>>,
}

/// `_func` rows of a Go 1.20+ runtime table (`GoPclnLayout::Go120`) that
/// decide a call's convention on amd64 and arm64, where Go 1.17 and later
/// compile every Go function for the register ABI (`ABIInternal`):
///
/// - a callee row with no flags is a function the Go compiler built (not
///   assembly, not a stack-pointer writer, not a top frame), so a direct
///   call to it from a caller row of the same kind uses `ABIInternal`
///   (assembly calls such a row only as the `ABI0` wrapper of a Go
///   function, whose entry takes stack arguments);
/// - a caller row of the same kind makes an indirect call through a Go
///   function value, which by the Go internal ABI is always `ABIInternal`;
/// - a callee named `runtime.morestack` or `runtime.morestack_noctxt` is
///   the stack-growth entry of a function prologue, whose register contract
///   is [`crate::ir::CallConvention::GoMorestackArm64`] (on arm64 the
///   instruction before the call must copy the link register to R3).
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct GoAbiEvidence {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compiled_caller: Option<GoFunctionRow>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compiled_callee: Option<GoFunctionRow>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub morestack_callee: Option<GoFunctionRow>,
    /// An assembly callee the Go runtime declares `<ABIInternal>` (see
    /// [`GO_ABI_INTERNAL_ASSEMBLY`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub abi_internal_assembly_callee: Option<GoFunctionRow>,
    /// A `runtime.gcWriteBarrierN` callee, whose convention is
    /// [`crate::ir::CallConvention::GoWriteBarrierArm64`] or its amd64 form.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub write_barrier_callee: Option<GoFunctionRow>,
}

/// Assembly functions of the Go runtime whose `TEXT` declarations carry
/// `<ABIInternal>` on amd64 and arm64, so Go code calls them directly with
/// the register ABI (`memmove_*.s`, `memclr_*.s`, `equal` in
/// `internal/bytealg`, and the bounds-check entry `panicBounds` of Go 1.25).
pub(crate) const GO_ABI_INTERNAL_ASSEMBLY: &[&str] = &[
    "runtime.memmove",
    "runtime.memclrNoHeapPointers",
    "runtime.memequal",
    "runtime.panicBounds",
];

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GoFunctionRow {
    pub address: u64,
    pub table_entry_file_offset: u64,
    pub function_id: u8,
    pub function_id_file_offset: u64,
    pub function_flags: u8,
    pub function_flags_file_offset: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GoCallTargetEvidence {
    pub address: u64,
    pub table_entry_file_offset: u64,
    pub function_flags: u8,
    pub arg_live_reference_file_offset: u64,
    /// The encoded Go runtime reference, relative to its function data base.
    pub arg_live_reference: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct GoStackCallTargetEvidence {
    pub address: u64,
    pub go_version: String,
    pub table_entry_file_offset: u64,
    pub function_id: u8,
    pub function_id_file_offset: u64,
    pub function_flags: u8,
    pub function_flags_file_offset: u64,
    /// Go runtime `_func.args`, the combined argument and result area in bytes.
    pub args_size: u32,
    pub args_size_file_offset: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Block {
    pub start: u64,
    pub instructions: Vec<InstructionRecord>,
    pub successors: Successors,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionGraph {
    pub schema_version: u32,
    pub stage: String,
    pub format: String,
    pub architecture: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arm_mode: Option<ArmMode>,
    pub entry: u64,
    pub limits: Limits,
    /// Reachable traversal status only; tail jumps may cross function boundaries.
    pub status: AnalysisStatus,
    pub boundary_confidence: BoundaryConfidence,
    pub instruction_count: usize,
    pub blocks: Vec<Block>,
    /// Exceptional continuations reached through image unwind metadata. These blocks
    /// have a different entry state and do not feed the ordinary CFG.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exception_cleanup: Option<Box<ExceptionCleanup>>,
    pub call_targets: Vec<u64>,
    pub warnings: Vec<String>,
}

mod go_recovery;
mod hybrid_scope;
mod record_fields;
pub(crate) use record_fields::HexArg;
pub use record_fields::{Flow, HexText, RecordBytes, Successors};
mod macho_cleanup;
mod mips_delay;
mod noreturn_closure;
mod pe_seh;
mod sparc_delay;
pub(crate) use go_recovery::MAX_INSTRUCTIONS as MAX_GO_RECOVERY_INSTRUCTIONS;
pub(crate) use macho_cleanup::MAX_CLEANUP_ROWS;
pub(crate) use macho_cleanup::supported_personality as supported_macho_lsda_personality;
pub use macho_cleanup::{
    ExceptionCallSite, ExceptionCleanup, ExceptionCleanupEvidence, GoPanicRecoveryEvidence,
    MachoLsdaPersonalityEvidence, MachoLsdaTypeTableEvidence, PeExceptionScopeEvidence,
    PeExceptionScopeWitness, PeExceptionTermination, PeFh4Catch, PeFh4Evidence, PeFh4UnwindAction,
};
pub(crate) use mips_delay::{
    BEFORE_SLOT as MIPS_BEFORE_SLOT, LOCAL_CALL as MIPS_LOCAL_CALL, SLOT_END as MIPS_SLOT_END,
};
#[cfg(test)]
pub(crate) use pe_seh::HANDLER_KINDS_IN_CURRENT;
pub(crate) use pe_seh::HANDLER_PROVENANCE_PREFIX;
pub(crate) use pe_seh::{CONTINUATION_ENTRY_WARNING, DETACHED_WARNING_PREFIX};
pub(crate) use sparc_delay::{BEFORE_SLOT as SPARC_BEFORE_SLOT, SLOT_END as SPARC_SLOT_END};

/// Whether the analysis of an ARM32 ELF function runs under the current
/// profile (one-function commands, sweep v134): set for one
/// `analyze_function_as` call, on the analysing thread. Then an `SVC`
/// continues at the next instruction, and A32 code decodes with
/// `DecodeProfile::System` (coprocessor, `SVC` and media encodings).
/// Earlier profiles and raw firmware views keep `SVC` a trap that ends the
/// path and those A32 encodings without a flow.
mod arm32_elf_current {
    use std::cell::Cell;

    use super::{ArmMode, InstructionSet};

    thread_local! {
        static ACTIVE: Cell<bool> = const { Cell::new(false) };
    }

    /// Restores the previous setting when dropped.
    pub(super) struct Guard(bool);

    impl Drop for Guard {
        fn drop(&mut self) {
            let previous = self.0;
            ACTIVE.with(|active| active.set(previous));
        }
    }

    pub(super) fn enter(returns: bool) -> Guard {
        Guard(ACTIVE.with(|active| active.replace(returns)))
    }

    pub(super) fn active() -> bool {
        ACTIVE.with(Cell::get)
    }

    /// `SVC #imm`: Thumb `DF imm8`, or an unconditional A32 `EF imm24`.
    pub(super) fn is_svc(isa: InstructionSet, bytes: &[u8]) -> bool {
        match (isa, bytes) {
            (InstructionSet::Arm32(ArmMode::Thumb), [_, 0xdf]) => true,
            (InstructionSet::Arm32(ArmMode::Arm), [_, _, _, 0xef]) => true,
            _ => false,
        }
    }
}

trait CodeSource {
    fn is_executable_address(&self, address: u64) -> bool;
    fn read_code(&self, address: u64, max_len: usize) -> Result<Vec<u8>>;

    /// [`Self::read_code`], free to reuse the allocation of `spare`.
    fn read_code_reusing(&self, address: u64, max_len: usize, spare: Vec<u8>) -> Result<Vec<u8>> {
        drop(spare);
        self.read_code(address, max_len)
    }

    fn already_decoded(&self, _address: u64) -> bool {
        false
    }

    /// A hard reachability bound, when verified bytes cover only one window.
    fn reachability_window(&self) -> Option<(u64, u64)> {
        None
    }

    /// Limit a single contiguous decode run, without excluding separate
    /// graph edges into or across that boundary.
    fn decode_window_end(&self, _address: u64) -> Option<u64> {
        None
    }

    /// Exclusive end from a sized ELF function symbol at this PPU entry.
    fn ppu_symbol_end(&self, _entry: u64) -> Option<u64> {
        None
    }

    fn arm32_location(&self, _address: u64) -> Option<ArmLocation> {
        None
    }

    fn arm32_mode_boundary(&self, _address: u64) -> Option<u64> {
        None
    }

    fn can_reuse_code_windows(&self) -> bool {
        true
    }

    /// Whether `INT 2Eh` is the Windows system service interrupt here: the
    /// code comes from a PE image.
    fn windows_system_services(&self) -> bool {
        false
    }
}

impl CodeSource for Image {
    fn windows_system_services(&self) -> bool {
        self.info.format == "pe"
    }

    fn is_executable_address(&self, address: u64) -> bool {
        self.is_executable_address(address)
    }

    fn read_code(&self, address: u64, max_len: usize) -> Result<Vec<u8>> {
        self.read_code(address, max_len)
    }

    fn read_code_reusing(&self, address: u64, max_len: usize, spare: Vec<u8>) -> Result<Vec<u8>> {
        self.read_code_reusing(address, max_len, spare)
    }

    fn ppu_symbol_end(&self, entry: u64) -> Option<u64> {
        // The PPU ELF profile has no other source of sized function ranges.
        self.function_extents().get(&entry).copied().flatten()
    }

    fn arm32_location(&self, address: u64) -> Option<ArmLocation> {
        self.arm32_location(address)
    }

    fn arm32_mode_boundary(&self, address: u64) -> Option<u64> {
        self.arm32_mode_boundary(address)
    }

    fn can_reuse_code_windows(&self) -> bool {
        // A read starting at an overlapping segment can select a different
        // file offset, even when the address is in a cached window.
        let mut ranges: Vec<_> = self
            .info
            .segments
            .iter()
            .filter_map(|segment| {
                let start = segment.address;
                let end = start.saturating_add(segment.file_size.min(segment.memory_size));
                (segment.executable && start < end).then_some((start, end))
            })
            .collect();
        ranges.sort_unstable();
        ranges.windows(2).all(|pair| pair[0].1 <= pair[1].0)
    }
}

struct MachoArmv7Code<'a, S> {
    source: &'a S,
    start: u64,
    end: u64,
}

impl<S: CodeSource> MachoArmv7Code<'_, S> {
    fn contains(&self, address: u64) -> bool {
        (self.start..self.end).contains(&address)
    }
}

impl<S: CodeSource> CodeSource for MachoArmv7Code<'_, S> {
    fn is_executable_address(&self, address: u64) -> bool {
        self.contains(address) && self.source.is_executable_address(address)
    }

    fn read_code(&self, address: u64, max_len: usize) -> Result<Vec<u8>> {
        ensure!(
            self.contains(address),
            "code read outside the verified Thumb entry window"
        );
        let max_len = max_len.min(usize::try_from(self.end - address).unwrap_or(usize::MAX));
        let mut bytes = self.source.read_code(address, max_len)?;
        bytes.truncate(max_len);
        Ok(bytes)
    }

    fn reachability_window(&self) -> Option<(u64, u64)> {
        Some((self.start, self.end))
    }

    fn decode_window_end(&self, address: u64) -> Option<u64> {
        self.contains(address).then_some(self.end)
    }

    fn arm32_location(&self, address: u64) -> Option<ArmLocation> {
        self.contains(address)
            .then_some(ArmLocation::Code(ArmMode::Thumb))
    }

    fn can_reuse_code_windows(&self) -> bool {
        self.source.can_reuse_code_windows()
    }
}

struct CodeWindow {
    start: u64,
    bytes: Vec<u8>,
}

thread_local! {
    /// Window buffers of finished traversals, for the next one to read into.
    static SPARE_WINDOWS: std::cell::RefCell<Vec<Vec<u8>>> = const {
        std::cell::RefCell::new(Vec::new())
    };
}

/// Returns a traversal's window buffers for the next traversal to reuse.
fn recycle_code_windows(windows: &mut VecDeque<CodeWindow>) {
    SPARE_WINDOWS.with_borrow_mut(|spare| {
        for window in windows.drain(..) {
            if spare.len() >= MAX_CACHED_WINDOWS {
                break;
            }
            if window.bytes.capacity() <= READ_CHUNK {
                spare.push(window.bytes);
            }
        }
    });
}

impl CodeWindow {
    fn offset(&self, address: u64) -> Option<usize> {
        usize::try_from(address.checked_sub(self.start)?).ok()
    }
}

fn code_window<'a>(
    source: &impl CodeSource,
    windows: &'a mut VecDeque<CodeWindow>,
    cursor: u64,
    cache_capacity: usize,
    max_instruction_bytes: usize,
) -> Result<&'a [u8]> {
    let cached = if cache_capacity == 0 {
        None
    } else {
        windows.iter().position(|window| {
            window.offset(cursor).is_some_and(|offset| {
                window.bytes.len().saturating_sub(offset) >= max_instruction_bytes
            })
        })
    };
    if let Some(index) = cached {
        let window = windows.remove(index).expect("cached window index exists");
        windows.push_front(window);
    } else {
        let spare = if windows.len() >= cache_capacity {
            windows.pop_back().map(|window| window.bytes)
        } else {
            None
        }
        .or_else(|| SPARE_WINDOWS.with_borrow_mut(Vec::pop))
        .unwrap_or_default();
        let bytes = source.read_code_reusing(cursor, READ_CHUNK, spare)?;
        windows.push_front(CodeWindow {
            start: cursor,
            bytes,
        });
    }
    let window = &windows[0];
    let offset = window.offset(cursor).expect("window contains cursor");
    Ok(&window.bytes[offset..])
}

pub fn supports(image: &Image) -> bool {
    InstructionSet::for_image(image).is_some()
}

/// Whether the image can be analyzed at this entry. ARMv7 Mach-O supports
/// only its canonical, loader-proven Thumb entry.
pub fn supports_entry(image: &Image, entry: u64) -> bool {
    if image.info.format == "macho" && image.info.architecture == "arm" {
        return image
            .armv7_macho_entry_window()
            .is_some_and(|(start, _)| entry == start);
    }
    supports(image)
}

pub fn analyze_function(image: &Image, entry: u64, limits: Limits) -> Result<FunctionGraph> {
    analyze_function_with_profile(image, entry, limits, AnalysisProfile::Current, None)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum AnalysisProfile {
    Direct,
    X86Tables,
    ElfTables,
    MachoTables,
    PreGoCalls,
    PrePeGoCalls,
    PrePeImports,
    PreI386GoCalls,
    PreThumbIt,
    PreArm32Transfers,
    PreArm32Parallel,
    /// Sweep profiles v40 to v45: calls always fall through, a table guard
    /// is the entry block's branch, and boundaries are never classified.
    PreFunctionBounds,
    /// Sweep profiles v46 to v48, before bit-extract bounded dispatches.
    PreBoundedDispatch,
    /// Sweep profile v49, before masked AND and Prospero dispatches.
    PreExtendedDispatch,
    /// Sweep profile v50, before Mach-O cleanup recovery.
    PreMachoCleanup,
    /// Sweep profile v53, before MIPS local O32 call evidence.
    PreMipsO32,
    /// Sweep profiles v54 and v55, before Windows exception continuations.
    PrePeExceptionScopes,
    /// Sweep profile v56, before verification of additional PE handlers.
    PreVerifiedPeHandlers,
    /// Sweep profile v57, before verified PE x64 dispatch re-entry.
    PrePeDispatchReentry,
    /// Sweep profile v58, before verified PE x64 byte-remapped dispatch.
    PrePeRemappedSwitches,
    /// Sweep profile v59, before additional PE x64 selector bounds.
    PrePeSwitchBounds,
    /// Sweep profile v60, before compressed PE x64 exception metadata.
    PrePeFh4,
    /// Sweep profile v61, before Go runtime panic-recovery paths.
    PreGoPanicRecovery,
    /// Sweep profiles v62 and v63, before typed Mach-O LSDA cleanup rows.
    PreMachoTypedLsda,
    /// XBE sweeps before kernel import attribution.
    PreXbeKernelImports,
    /// Sweep v88, with a loader-verified Intel stack-failure edge cut.
    MachoEarlyStackFailure,
    /// Mach-O graphs before nonstandard preserved-register call evidence.
    PreAarch64CalleeWrites,
    /// PE x64 by-kind graphs before proof of FH4 rethrowing catches.
    PrePeFh4Rethrows,
    /// `Current` as sweep profiles v112 to v123 (and v121 for ARM64X x64
    /// ranges) saved it: PE x64 unwind records are read only from read-only
    /// data, never from read-only code. Identical to `Current` for every
    /// other format and architecture.
    PrePeUnwindInCode,
    /// `Current` before AArch64 callee summaries included `x18`, schema 62
    /// lifting, `noreturn`/jump-table callee analysis, and `NoReturn` path
    /// filtering (sweeps up to v141). Identical to `Current` on non-AArch64.
    PreAarch64CalleeEffects,
    /// `Current` as sweep v142 saved it for ELF AArch64 (schema 62 callee
    /// summaries before `BoundedOpaque` consumption, partial-with-trap graphs,
    /// direct tail-jump propagation, and v2 nesting/callee caps). Identical to
    /// `Current` on non-ELF-AArch64.
    PreAarch64CalleeEffectsV2,
    /// `Current` as sweeps up to v145 saved it for ELF x86-64 (v144 and
    /// earlier) and ELF AArch64 (v145): noreturn proofs under
    /// `NoReturnRules::Archived` and the `v145` AArch64 callee summaries.
    /// Identical to `Current` for every other format and architecture.
    PreTrapNoReturn,
    /// `Current` as sweeps v146 (ELF x86-64) and v147 (ELF AArch64) saved
    /// it: noreturn proofs under `NoReturnRules::TrapAfterCallV1` and the
    /// `v147` AArch64 callee summaries (`SummaryMode::TrapChecked`).
    /// Identical to `Current` for every other format and architecture.
    PreStrictTraps,
    /// `Current` as sweep v148 saved it for ELF x86-64: an unguarded table's
    /// rows are read while their destinations stay inside the function's
    /// extent (`jump_table::UnguardedRows::Extent`), so rows past a table
    /// that lead into its cases' instructions leave it unresolved.
    /// Identical to `Current` for every other format and architecture.
    PreRustTables,
    /// `Current` as sweep v150 saved it for ELF x86-64: an unguarded table's
    /// rows are read under `jump_table::UnguardedRows::Proved`. The strict
    /// callee proofs of profile bit 59 build their callees' graphs under it,
    /// whatever `Current` later becomes. Identical to `Current` for every
    /// other format and architecture.
    PreRowBounds,
    /// Sweeps v149 and v151 already bound tables and check traps, but do not close call chains.
    PreElfClosure,
    /// From sweep v124 for PE32+ x64, v151 for ELF x86-64, v149 for ELF
    /// AArch64, and one-function commands.
    /// `Current` as sweep profiles v130 and v131 saved it for ELF x86-64
    /// and AArch64: without the evidence that names a PLT stub of one of
    /// the image's own exports (issue #25, [`PLT_EXPORT_WARNING_PREFIX`]).
    /// Identical to `Current` for every other format and architecture.
    PreElfPltExports,
    /// `Current` as sweep v132 saves it for ELF x86-64: without the jump
    /// tables of unoptimized code that one-function commands and sweep v137
    /// recover (analyzer `+reachable-disassembly-unoptimized-dispatch-v1`),
    /// so its graphs keep the PLT export analyzer's name. Identical to `Current`
    /// for every other format and architecture.
    PreUnoptimizedDispatch,
    /// ELF v137 and v152. Includes unoptimized dispatch, PLT exports,
    /// noreturn closure and the speculative row rules in force at v152.
    PreStrictTables,
    /// `Current` as sweep v124 saved it: a PE x64 exception directory is
    /// read under the limits of every reader up to then, which leave a
    /// directory of more than 65,536 rows unindexed (each function of the
    /// image partial) and, past about 32,000 rows, give no function an
    /// unwind owner extent. Identical to `Current` for every image those
    /// limits do not reach (`Image::pe_x64_large_exception_directory`) and
    /// for every other format and architecture; keeps analyzer
    /// `+reachable-disassembly-pe-unwind-in-code-v1`.
    PrePeAnySizeDirectory,
    /// Sweep v129, which only an image with a large PE x64 exception
    /// directory plans: the directory is read whatever its row count
    /// (`PeUnwindRule::any_size`; analyzer
    /// `+reachable-disassembly-pe-any-size-directory-v1`). `Current` is this
    /// profile on such an image.
    PeAnySizeDirectory,
    /// From sweep v124 for PE32+ x64, and one-function commands: PE x64
    /// unwind records are also read from read-only code where no loader
    /// write reaches them (analyzer `+reachable-disassembly-pe-unwind-in-code-v1`).
    /// A PE x64 image whose exception directory is larger than the readers
    /// of sweep v124 read in full is analyzed as under `PeAnySizeDirectory`,
    /// and every other one as under `PrePeAnySizeDirectory`.
    /// A PE i386 function is analyzed as under `I386Abi`.
    Current,
    /// Sweep v120 for PE i386 inputs, and one-function commands on them
    /// (`Current`): the graphs of v70
    /// (`PreXbeKernelImports`) with import slots and callee stack evidence
    /// for 32-bit calls (`crate::x86_32_abi::annotate`).
    I386Abi,
}

impl AnalysisProfile {
    /// Whether this profile classifies boundaries, follows evidence of
    /// calls that do not return, and accepts a table guard in any block.
    pub(crate) fn recovers_function_bounds(self) -> bool {
        matches!(
            self,
            Self::PreBoundedDispatch
                | Self::PreExtendedDispatch
                | Self::PreMachoCleanup
                | Self::PrePeExceptionScopes
                | Self::PreVerifiedPeHandlers
                | Self::PrePeFh4
                | Self::PrePeSwitchBounds
                | Self::PrePeRemappedSwitches
                | Self::PrePeDispatchReentry
                | Self::PreGoPanicRecovery
                | Self::PreXbeKernelImports
                | Self::MachoEarlyStackFailure
                | Self::PrePeFh4Rethrows
                | Self::PrePeUnwindInCode
                | Self::PreAarch64CalleeEffects
                | Self::PreAarch64CalleeEffectsV2
                | Self::PreTrapNoReturn
                | Self::PreStrictTraps
                | Self::PreRustTables
                | Self::PreRowBounds
                | Self::PreElfClosure
                | Self::PreElfPltExports
                | Self::PreUnoptimizedDispatch
                | Self::PreStrictTables
                | Self::PrePeAnySizeDirectory
                | Self::PeAnySizeDirectory
                | Self::Current
        )
    }

    /// The profile whose decoding and annotation rules this one shares.
    fn decoding(self) -> Self {
        match self {
            Self::PreFunctionBounds
            | Self::PreBoundedDispatch
            | Self::PreExtendedDispatch
            | Self::PreMachoCleanup
            | Self::PrePeExceptionScopes
            | Self::PreVerifiedPeHandlers
            | Self::PrePeFh4
            | Self::PrePeSwitchBounds
            | Self::PrePeRemappedSwitches
            | Self::PreGoPanicRecovery
            | Self::PreXbeKernelImports
            | Self::MachoEarlyStackFailure
            | Self::PrePeFh4Rethrows
            | Self::PrePeUnwindInCode
            | Self::PreAarch64CalleeEffects
            | Self::PreAarch64CalleeEffectsV2
            | Self::PreTrapNoReturn
            | Self::PreStrictTraps
            | Self::PreRustTables
            | Self::PreRowBounds
            | Self::PreElfClosure
            | Self::PreElfPltExports
            | Self::PreUnoptimizedDispatch
            | Self::PreStrictTables
            | Self::PrePeAnySizeDirectory
            | Self::PeAnySizeDirectory
            | Self::PrePeDispatchReentry => Self::Current,
            other => other,
        }
    }

    pub(crate) fn enables_go_calls_for(self, format: &str, architecture: &str) -> bool {
        let this = self.decoding();
        if architecture == "i386" {
            return matches!(
                this,
                Self::Current | Self::PreThumbIt | Self::PreArm32Transfers | Self::PreArm32Parallel
            ) && matches!(format, "elf" | "pe");
        }
        matches!(
            this,
            Self::Current
                | Self::PrePeImports
                | Self::PreI386GoCalls
                | Self::PreThumbIt
                | Self::PreArm32Transfers
                | Self::PreArm32Parallel
        ) || (matches!(this, Self::PrePeGoCalls) && format != "pe")
    }

    /// How this profile reads the exception metadata of a PE x64 image.
    ///
    /// Only `Current` and the sweeps from v124 read unwind records in
    /// read-only code. An exception directory larger than the readers of
    /// sweep v124 read in full is read whatever its size by sweep v129
    /// (`PeAnySizeDirectory`) and by `Current` on such an image; sweep v124
    /// arrives as `PrePeAnySizeDirectory` and keeps the limits its plans
    /// were saved with. On every other image the two rules read the same
    /// rows.
    pub(crate) fn pe_unwind_rule(self, image: &Image) -> PeUnwindRule {
        match self {
            Self::Current | Self::PreUnoptimizedDispatch => PeUnwindRule {
                in_code: true,
                any_size: image.pe_x64_large_exception_directory(),
            },
            Self::PeAnySizeDirectory => PeUnwindRule::ANY_SIZE,
            Self::PrePeAnySizeDirectory => PeUnwindRule::from(true),
            _ => PeUnwindRule::from(false),
        }
    }

    pub(crate) fn enables_pe_imports(self, format: &str) -> bool {
        matches!(
            self.decoding(),
            Self::Current
                | Self::PreI386GoCalls
                | Self::PreThumbIt
                | Self::PreArm32Transfers
                | Self::PreArm32Parallel
        ) && format == "pe"
    }
}

pub(crate) const AARCH64_REGISTER_OFFSET_SCHEMA: u32 = 3;
pub(crate) const AARCH64_LITERAL_LOAD_SCHEMA: u32 = 4;
pub(crate) const MACHO_ARMV7_THUMB_SCHEMA: u32 = 5;

fn go_call_evidence(
    index: &GoImageFunctions,
    address: u64,
    next: u64,
    target: Option<u64>,
    isa: InstructionSet,
    instruction: &DecodedInstruction,
) -> Option<GoCallEvidence> {
    let functions = &index.table.entries;
    let caller_index = functions
        .partition_point(|function| function.address <= address)
        .checked_sub(1)?;
    let caller = &functions[caller_index];
    if next <= address
        || next > caller.end
        || index
            .build_id_range
            .as_ref()
            .is_some_and(|range| range.contains(&address))
    {
        return None;
    }
    let target = target.and_then(|address| {
        let entry = functions
            .binary_search_by_key(&address, |function| function.address)
            .ok()?;
        Some(&functions[entry])
    });
    let file_offset = |offset| index.table_file_offset.checked_add(offset);
    let callee = target
        .filter(|_| isa != InstructionSet::X86_32)
        .and_then(|function| {
            let proof = function.arg_liveness?;
            Some(GoCallTargetEvidence {
                address: function.address,
                table_entry_file_offset: file_offset(function.table_offset)?,
                function_flags: proof.flag,
                arg_live_reference_file_offset: file_offset(proof.reference_offset)?,
                arg_live_reference: proof.reference,
            })
        });
    let stack_callee = target
        .filter(|function| {
            isa == InstructionSet::X86_32
                && function.address != next
                && matches!(instruction, DecodedInstruction::X86(instruction) if instruction.code() == Code::Call_rel32_32)
                && function.name.as_deref().is_some_and(|name| name != "go:buildid")
                // A normal compiler function has no special runtime ID or flags.
                && function.func_id == 0
                && function.flag == 0
        })
        .and_then(|function| {
            Some(GoStackCallTargetEvidence {
                address: function.address,
                go_version: index.stack_abi_version.as_ref()?.clone(),
                table_entry_file_offset: file_offset(function.table_offset)?,
                function_id: function.func_id,
                function_id_file_offset: file_offset(function.func_id_offset)?,
                function_flags: function.flag,
                function_flags_file_offset: file_offset(function.flag_offset)?,
                args_size: function.args_size?,
                args_size_file_offset: file_offset(function.args_size_offset)?,
            })
        });
    Some(GoCallEvidence {
        layout: index.table.layout,
        caller_entry: caller.address,
        caller_table_entry_file_offset: file_offset(caller.table_offset)?,
        callee,
        stack_callee,
        abi: None,
    })
}

/// Add [`GoAbiEvidence`] to the Go call sites of a graph (sweep profiles
/// from v46 only).
fn annotate_go_abi(graph: &mut FunctionGraph, index: &GoImageFunctions, isa: InstructionSet) {
    if index.table.layout != GoPclnLayout::Go120
        || !matches!(isa, InstructionSet::X86 | InstructionSet::Aarch64)
    {
        return;
    }
    let functions = &index.table.entries;
    let row = |function: &crate::go_pclntab::GoFunction| -> Option<GoFunctionRow> {
        let offset = |value: u64| index.table_file_offset.checked_add(value);
        Some(GoFunctionRow {
            address: function.address,
            table_entry_file_offset: offset(function.table_offset)?,
            function_id: function.func_id,
            function_id_file_offset: offset(function.func_id_offset)?,
            function_flags: function.flag,
            function_flags_file_offset: offset(function.flag_offset)?,
            name: function.name.clone(),
        })
    };
    // No flag: not assembly (`FuncFlagAsm`), not a stack-pointer writer and
    // not a top frame. A nonzero function ID alone (`runtime.gopanic`,
    // ABI wrappers) marks a compiled function the traceback treats
    // specially, not another convention.
    let compiled = |function: &&crate::go_pclntab::GoFunction| function.flag == 0;
    let find = |address: u64| {
        functions
            .binary_search_by_key(&address, |function| function.address)
            .ok()
            .map(|position| &functions[position])
    };
    for block in &mut graph.blocks {
        for position in 0..block.instructions.len() {
            let record = &block.instructions[position];
            let Some(evidence) = record.go_call.as_deref() else {
                continue;
            };
            let target = (record.flow == "call")
                .then(|| direct_record_target(isa, record))
                .flatten();
            let caller = find(evidence.caller_entry).filter(compiled).and_then(row);
            let callee = target.and_then(find);
            // Only compiled Go code calls a compiled function at its
            // `ABIInternal` entry. Assembly reaches a Go function through
            // its `ABI0` wrapper, compiled code without flags whose entry
            // takes its arguments on the stack.
            let compiled_callee = callee
                .filter(compiled)
                .and_then(row)
                .filter(|_| evidence.callee.is_none() && caller.is_some());
            let compiled_caller =
                caller.filter(|_| record.flow == "indirect_call" || compiled_callee.is_some());
            // On arm64 the prologue hands morestack its link register in R3
            // (`MOV R3, R30` directly before the call).
            let link_copied = isa != InstructionSet::Aarch64
                || position.checked_sub(1).is_some_and(|previous| {
                    let previous = &block.instructions[previous];
                    previous.bytes == "e3031eaa"
                        && previous.address.checked_add(4) == Some(record.address)
                });
            let morestack_callee = callee
                .filter(|function| link_copied && function.is_stack_growth())
                .and_then(row);
            // Assembly (`FuncFlagAsm`) with the runtime's own name.
            let assembly = |function: &&crate::go_pclntab::GoFunction, names: &[&str]| {
                function.flag & 4 != 0
                    && function
                        .name
                        .as_deref()
                        .is_some_and(|name| names.contains(&name))
            };
            let abi_internal_assembly_callee = callee
                .filter(|function| assembly(function, GO_ABI_INTERNAL_ASSEMBLY))
                .and_then(row);
            let write_barrier_callee = callee
                .filter(|function| {
                    assembly(
                        function,
                        &[
                            "runtime.gcWriteBarrier1",
                            "runtime.gcWriteBarrier2",
                            "runtime.gcWriteBarrier3",
                            "runtime.gcWriteBarrier4",
                            "runtime.gcWriteBarrier5",
                            "runtime.gcWriteBarrier6",
                            "runtime.gcWriteBarrier7",
                            "runtime.gcWriteBarrier8",
                        ],
                    )
                })
                .and_then(row);
            let abi = GoAbiEvidence {
                compiled_caller,
                compiled_callee,
                morestack_callee,
                abi_internal_assembly_callee,
                write_barrier_callee,
            };
            if abi == GoAbiEvidence::default() {
                continue;
            }
            if let Some(evidence) = block.instructions[position].go_call.as_deref_mut() {
                evidence.abi = Some(Box::new(abi));
            }
        }
    }
}

fn analyze_macho_armv7_entry(
    source: &impl CodeSource,
    (start, end): (u64, u64),
    limits: Limits,
) -> Result<FunctionGraph> {
    let isa = InstructionSet::Arm32(ArmMode::Thumb);
    ensure!(
        start < end
            && end <= isa.address_space_end()
            && isa.is_aligned(start)
            && isa.is_aligned(end),
        "invalid verified ARMv7 Mach-O Thumb entry window"
    );
    // Do not apply image-wide refinement or inspect callees in this view.
    let bounded = MachoArmv7Code { source, start, end };
    let mut graph = analyze_with_isa(
        &bounded,
        start,
        limits,
        isa,
        None,
        None,
        AnalysisProfile::Current,
    )?;
    graph.schema_version = MACHO_ARMV7_THUMB_SCHEMA;
    graph.format = "macho".to_owned();
    graph.architecture = "arm".to_owned();
    graph.arm_mode = Some(ArmMode::Thumb);
    // The loader bounds the decoded bytes. That does not independently
    // establish the function's semantic extent.
    graph.boundary_confidence = BoundaryConfidence::Inferred;
    Ok(graph)
}

/// What the limit checks of one analysis read, for the question whether
/// the same analysis under smaller limits would have stopped anywhere (see
/// [`analyze_function_tracking_limits`]).
pub(crate) mod limit_use {
    use std::cell::Cell;

    use super::{Limits, NORETURN_PROOF_LIMITS};

    /// The largest counts the limit checks of the traversals under the
    /// tracked limits compared, and whether a traversal under other
    /// limits ran.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) struct LimitUse {
        limits: Limits,
        instructions: usize,
        leaders: usize,
        blocks: usize,
        /// A traversal under the tracked limits ran.
        seen: bool,
        other: bool,
    }

    impl LimitUse {
        /// Whether the analysis would have run exactly as it did under
        /// `smaller` limits: every traversal it made was one under the
        /// tracked limits (or a no-return proof's, whose limits are fixed),
        /// and none of their limit checks would have stopped under
        /// `smaller`. The graph is then the same but for its `limits`.
        pub(crate) fn fits(&self, smaller: Limits) -> bool {
            self.seen
                && !self.other
                && smaller.max_instructions <= self.limits.max_instructions
                && smaller.max_blocks <= self.limits.max_blocks
                && self.instructions < smaller.max_instructions
                && self.leaders <= smaller.max_blocks
                && self.blocks <= smaller.max_blocks
        }
    }

    thread_local! {
        static TRACKED: Cell<Option<LimitUse>> = const { Cell::new(None) };
        /// Analyses of whole functions running on this thread.
        static DEPTH: Cell<u32> = const { Cell::new(0) };
    }

    /// Run one analysis of a whole function. An analysis inside another
    /// (a callee's summary, under limits of its own that are constants) is
    /// not tracked: the outer analysis's limits do not change it.
    pub(super) fn whole<T>(analyze: impl FnOnce() -> T) -> T {
        struct Leave(Option<Option<LimitUse>>);
        impl Drop for Leave {
            fn drop(&mut self) {
                DEPTH.with(|depth| depth.set(depth.get().saturating_sub(1)));
                if let Some(tracked) = self.0 {
                    TRACKED.with(|cell| cell.set(tracked));
                }
            }
        }
        let nested = DEPTH.with(|depth| {
            let outer = depth.get();
            depth.set(outer.saturating_add(1));
            outer > 0
        });
        let _leave = Leave(nested.then(|| TRACKED.with(Cell::take)));
        analyze()
    }

    fn note(limits: Limits, update: impl FnOnce(&mut LimitUse)) {
        TRACKED.with(|tracked| {
            if let Some(mut used) = tracked.get() {
                if limits == used.limits {
                    update(&mut used);
                } else if limits != NORETURN_PROOF_LIMITS {
                    // A traversal whose limits derive from the graph's (an
                    // exception continuation's remaining blocks).
                    used.other = true;
                }
                tracked.set(Some(used));
            }
        });
    }

    /// One traversal under `limits` decoded `instructions` and queued
    /// `leaders` block starts. A repaired Thumb IT block may have removed
    /// instructions after a check read them: such a traversal is not
    /// tracked.
    pub(super) fn traversed(limits: Limits, instructions: usize, leaders: usize, repaired: bool) {
        note(limits, |used| {
            used.instructions = used.instructions.max(instructions);
            used.leaders = used.leaders.max(leaders);
            used.seen = true;
            used.other |= repaired;
        });
    }

    /// The analysis traverses with code of its own, which reports nothing.
    pub(super) fn untracked() {
        TRACKED.with(|tracked| {
            if let Some(mut used) = tracked.get() {
                used.other = true;
                tracked.set(Some(used));
            }
        });
    }

    /// One traversal under `limits` split its instructions into `blocks`.
    pub(super) fn split(limits: Limits, blocks: usize) {
        note(limits, |used| used.blocks = used.blocks.max(blocks));
    }

    /// Run `analyze` with the traversals under `limits` tracked.
    pub(crate) fn track<T>(limits: Limits, analyze: impl FnOnce() -> T) -> (T, LimitUse) {
        struct Reset(Option<LimitUse>);
        impl Drop for Reset {
            fn drop(&mut self) {
                TRACKED.with(|tracked| tracked.set(self.0));
            }
        }
        let start = LimitUse {
            limits,
            instructions: 0,
            leaders: 0,
            blocks: 0,
            seen: false,
            other: false,
        };
        let reset = Reset(TRACKED.with(|tracked| tracked.replace(Some(start))));
        let result = analyze();
        let used = TRACKED.with(Cell::get).unwrap_or(LimitUse {
            other: true,
            ..start
        });
        drop(reset);
        (result, used)
    }
}

/// [`analyze_function_with_profile`], with what its limit checks read.
/// Only the traversals shared by every instruction set but MIPS, R5900,
/// SPARC and ARMv7 Mach-O entries report to the tracker; for those the
/// answer never fits (see [`limit_use::LimitUse::fits`]).
pub(crate) fn analyze_function_tracking_limits(
    image: &Image,
    entry: u64,
    limits: Limits,
    profile: AnalysisProfile,
    inferred_arm_mode: Option<ArmMode>,
) -> (Result<FunctionGraph>, limit_use::LimitUse) {
    limit_use::track(limits, || {
        analyze_function_with_profile(image, entry, limits, profile, inferred_arm_mode)
    })
}

pub(crate) fn analyze_function_with_profile(
    image: &Image,
    entry: u64,
    limits: Limits,
    profile: AnalysisProfile,
    inferred_arm_mode: Option<ArmMode>,
) -> Result<FunctionGraph> {
    let mut scratch = AnalysisScratch::default();
    analyze_function_with_profile_scratch(
        image,
        entry,
        limits,
        profile,
        inferred_arm_mode,
        &mut scratch,
    )
}

pub(crate) fn analyze_function_with_profile_scratch(
    image: &Image,
    entry: u64,
    limits: Limits,
    profile: AnalysisProfile,
    inferred_arm_mode: Option<ArmMode>,
    scratch: &mut AnalysisScratch,
) -> Result<FunctionGraph> {
    limit_use::whole(|| {
        analyze_whole_function(image, entry, limits, profile, inferred_arm_mode, scratch)
    })
}

fn analyze_whole_function(
    image: &Image,
    entry: u64,
    limits: Limits,
    profile: AnalysisProfile,
    inferred_arm_mode: Option<ArmMode>,
    scratch: &mut AnalysisScratch,
) -> Result<FunctionGraph> {
    // Select before normalizing the shared decoder. These choices belong
    // to the stored graph key, including for ELF profiles older than v137.
    use AnalysisProfile as Policy;
    let unguarded_rows = unguarded_rows_of(image, profile);
    let unoptimized_dispatch = matches!(profile, Policy::Current | Policy::PreStrictTables)
        && image.info.format == "elf"
        && image.info.architecture == "x86_64";
    let plt_exports = matches!(
        profile,
        Policy::Current | Policy::PreStrictTables | Policy::PreUnoptimizedDispatch
    ) && settles_noreturn_closure(image);
    let noreturn_closure = matches!(
        profile,
        Policy::Current
            | Policy::PreStrictTables
            | Policy::PreUnoptimizedDispatch
            | Policy::PreElfPltExports
    ) && settles_noreturn_closure(image);
    let profile = match profile {
        Policy::PreRustTables
        | Policy::PreRowBounds
        | Policy::PreElfClosure
        | Policy::PreElfPltExports
        | Policy::PreUnoptimizedDispatch
        | Policy::PreStrictTables => Policy::Current,
        profile => profile,
    };
    // One-function commands analyze a PE i386 function as sweeps v120 and
    // v128 do (tester report H6): `Current` and `PreXbeKernelImports` build
    // the same PE i386 graph, and `I386Abi` adds its import slots and callee
    // stack evidence. No sweep analyzes a PE i386 image under `Current` or
    // `PrePeUnwindInCode` (which is `Current` outside PE x64), and
    // `store::analyzer_version` names such a graph as `I386Abi`'s.
    if matches!(
        profile,
        AnalysisProfile::Current
            | AnalysisProfile::PrePeUnwindInCode
            | AnalysisProfile::PreTrapNoReturn
            | AnalysisProfile::PreStrictTraps
            | AnalysisProfile::PrePeAnySizeDirectory
            | AnalysisProfile::PeAnySizeDirectory
    ) && image.info.format == "pe"
        && image.info.architecture == "i386"
    {
        return analyze_function_with_profile_scratch(
            image,
            entry,
            limits,
            AnalysisProfile::I386Abi,
            inferred_arm_mode,
            scratch,
        );
    }
    let elf_aarch64 =
        image.info.format == "elf" && crate::aarch64::is_aarch64(&image.info.architecture);
    // Select the ELF AArch64 callee-effects summary mode matching
    // `store::analyzer_version`: `Current` uses v4 (`v149`), `PreStrictTraps`
    // keeps v3 (`v147`), `PreTrapNoReturn` keeps v2 (`v145`),
    // `PreAarch64CalleeEffectsV2` keeps v1 (`v142`), and earlier profiles
    // plus Mach-O/PE AArch64 keep `Legacy`.
    let aarch64_callee_mode = if !elf_aarch64 {
        crate::callee_effects::SummaryMode::Legacy
    } else {
        match profile {
            AnalysisProfile::Current => crate::callee_effects::SummaryMode::TrapCheckedStrict,
            AnalysisProfile::PreStrictTraps => crate::callee_effects::SummaryMode::TrapChecked,
            AnalysisProfile::PreTrapNoReturn => crate::callee_effects::SummaryMode::Current,
            AnalysisProfile::PreAarch64CalleeEffectsV2 => {
                crate::callee_effects::SummaryMode::BoundedV1
            }
            _ => crate::callee_effects::SummaryMode::Legacy,
        }
    };
    // `Current` for ELF x86-64 images without Go functions (sweep v148,
    // one-function commands) proves calls that end in a trap noreturn
    // (`NoReturnRules::TrapAfterCall`), and `PreStrictTraps` (sweep v146)
    // as v146 did (`NoReturnRules::TrapAfterCallV1`); every earlier profile
    // keeps the archived rules, `PreTrapNoReturn` among them. Only x86-64
    // ELF images read the unwind facts that ground such a proof.
    let rules = noreturn_rules(
        profile,
        &image.info.format,
        &image.info.architecture,
        || image.go_call_index().is_some(),
    );
    // Stack-verified AArch64 tail-jump splitting was introduced for ELF AArch64
    // in sweep v140 (`PreAarch64CalleeEffects`) and kept in v142 (`PreAarch64CalleeEffectsV2`)
    // and `Current`. Earlier sweeps (`PrePeUnwindInCode` and older) and Mach-O/PE AArch64
    // did not enable it and share their archived `analyzer_version`.
    let aarch64_tail_jumps = matches!(
        profile,
        AnalysisProfile::Current
            | AnalysisProfile::PreStrictTraps
            | AnalysisProfile::PreTrapNoReturn
            | AnalysisProfile::PreAarch64CalleeEffectsV2
            | AnalysisProfile::PreAarch64CalleeEffects
    ) && elf_aarch64;
    // Only `Current` and its two any-size directory profiles read PE x64
    // unwind records in read-only code (`AnalysisProfile::pe_unwind_rule`).
    // Sweeps v112 to v123 arrive as `PrePeUnwindInCode` and keep every
    // other rule of `Current`.
    let unwind_in_code = profile.pe_unwind_rule(image);
    // Only `Current` itself (one-function commands, sweep v134 for ARM32
    // ELF) reads the Thumb-only core a linked ARM ELF declares in its own
    // metadata. ARM32 ELF sweeps v70 and earlier arrive under older
    // profiles and keep the graphs they were saved with; the profiles that
    // are `Current` only outside their own images (`PrePeAnySizeDirectory`,
    // `PeAnySizeDirectory`, `PreElfPltExports`) do not read it either.
    let arm32_elf_core = matches!(profile, AnalysisProfile::Current);
    let profile = match profile {
        AnalysisProfile::PrePeUnwindInCode
        | AnalysisProfile::PreAarch64CalleeEffects
        | AnalysisProfile::PreAarch64CalleeEffectsV2
        | AnalysisProfile::PreTrapNoReturn
        | AnalysisProfile::PreStrictTraps
        | AnalysisProfile::PrePeAnySizeDirectory
        | AnalysisProfile::PeAnySizeDirectory => AnalysisProfile::Current,
        profile => profile,
    };
    // Earlier PE x64 sweeps reach this function as `PreXbeKernelImports` or
    // an older profile and keep the reader they were made with. Sweep v92
    // uses the by-kind reader with the original continuation rules.
    let pe_handler_kinds = matches!(
        profile,
        AnalysisProfile::Current | AnalysisProfile::PrePeFh4Rethrows
    ) && pe_seh::HANDLER_KINDS_IN_CURRENT;
    let mut graph = analyze_function_as(
        image,
        entry,
        limits,
        profile,
        inferred_arm_mode,
        pe_handler_kinds,
        matches!(profile, AnalysisProfile::Current),
        unwind_in_code,
        aarch64_callee_mode,
        aarch64_tail_jumps,
        rules,
        unguarded_rows,
        scratch,
        noreturn_closure,
        arm32_elf_core,
        unoptimized_dispatch,
    )?;
    if plt_exports {
        annotate_plt_exports(image, &mut graph);
    }
    Ok(graph)
}

/// Prefix of the warning that says a direct call or jump of the function
/// goes to a PLT stub of one of the image's own exports (issue #25). It is
/// evidence about the callee, not a gap of the graph.
pub const PLT_EXPORT_WARNING_PREFIX: &str = "plt export: ";

/// What a [`PLT_EXPORT_WARNING_PREFIX`] warning says.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PltExport<'a> {
    /// The PLT stub a call or jump of the function goes to.
    pub stub: u64,
    /// The import slot the stub jumps through.
    pub slot: u64,
    /// The symbol the slot's relocation names.
    pub name: &'a str,
    /// Where the image defines that symbol.
    pub definition: u64,
}

/// The fields of a [`PLT_EXPORT_WARNING_PREFIX`] warning.
pub(crate) fn parse_plt_export(warning: &str) -> Option<PltExport<'_>> {
    let hex = |text: &str| u64::from_str_radix(text, 16).ok();
    let rest = warning
        .strip_prefix(PLT_EXPORT_WARNING_PREFIX)?
        .strip_prefix("stub 0x")?;
    let (stub, rest) = rest.split_once(" jumps through slot 0x")?;
    let (slot, rest) = rest.split_once(", bound to the symbol ")?;
    let (name, rest) = rest.rsplit_once(", which this image defines at 0x")?;
    let definition = rest.split(|c: char| !c.is_ascii_hexdigit()).next()?;
    Some(PltExport {
        stub: hex(stub)?,
        slot: hex(slot)?,
        name,
        definition: hex(definition)?,
    })
}

/// Record, for every direct call or jump of `graph` to a PLT stub of one of
/// the image's own exports, which symbol the stub's slot is bound to: an
/// ELF shared object calls its own default-visibility functions through the
/// PLT like any import, because another object's definition of the symbol
/// may come first at run time (see [`Image::elf_slot_definitions`]). The
/// stub's jump and the relocation are observed; that the symbol is the one
/// called follows from them. The call is a call to the symbol, not provably
/// to the image's own definition, and the warning says so.
fn annotate_plt_exports(image: &Image, graph: &mut FunctionGraph) {
    let definitions = image.elf_slot_definitions();
    if definitions.is_empty() {
        return;
    }
    let Some(isa) = InstructionSet::for_image(image) else {
        return;
    };
    let mut targets: Vec<u64> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .filter(|record| matches!(record.flow.as_str(), "call" | "branch"))
        .filter_map(|record| direct_record_target(isa, record))
        .collect();
    targets.sort_unstable();
    targets.dedup();
    for stub in targets {
        let Some(slot) = stub_slot(image, stub, isa) else {
            continue;
        };
        let Some(definition) = definitions.get(&slot) else {
            continue;
        };
        let binding = if definition.interposable {
            "; the call is a call to the symbol: another object's definition may answer it at \
             run time"
        } else {
            "; the symbol's visibility binds the call to that definition"
        };
        push_warning(
            &mut graph.warnings,
            format!(
                "{PLT_EXPORT_WARNING_PREFIX}stub 0x{stub:x} jumps through slot 0x{slot:x}, bound \
                 to the symbol {}, which this image defines at 0x{:x}{binding}",
                definition.name, definition.address
            ),
        );
    }
}

/// The images whose `AnalysisProfile::Current` graphs settle calls that do
/// not return over the direct-call graph (`noreturn_closure`) and end a
/// path at a call whose fallthrough leaves the function
/// ([`function_end_calls`]): x86-64 and AArch64 ELF. Their graphs are saved
/// under an analyzer id of their own
/// (`store::ELF_NORETURN_CLOSURE_ANALYZER`); every other image keeps the
/// graphs and the analyzer id it had.
pub(crate) fn settles_noreturn_closure(image: &Image) -> bool {
    noreturn_closure_applies(&image.info.format, &image.info.architecture)
}

/// Whether `AnalysisProfile::Current` analyzes `image` with rules that
/// `PrePeUnwindInCode` and `PreXbeKernelImports` (`Current` outside PE,
/// Xbe and Mach-O images) do not apply: the jump tables of unoptimized
/// ELF x86-64 code (one-function commands and sweep v137), the no-return
/// closure and the PLT export evidence of [`settles_noreturn_closure`], and
/// the Thumb-only core a linked ARM32 ELF declares. A graph of such an
/// image under `Current` (or `PreUnoptimizedDispatch`, sweep v132) may
/// differ from theirs.
pub(crate) fn current_adds_rules(image: &Image) -> bool {
    image.info.format == "elf"
        && (settles_noreturn_closure(image)
            || InstructionSet::for_image(image).is_some_and(|isa| isa.arm_mode().is_some()))
}

/// [`settles_noreturn_closure`] by format and architecture name, for the
/// analyzer id of a stored graph.
pub(crate) fn noreturn_closure_applies(format: &str, architecture: &str) -> bool {
    format == "elf" && matches!(architecture, "x86_64" | "aarch64")
}

/// Non-recursive AArch64 graph analysis used by [`crate::callee_effects`] under
/// `SummaryMode::Current`: runs `noreturn` and jump-table refinement without
/// invoking `annotate_callee_preserves`, preventing infinite recursion.
pub(crate) fn analyze_for_callee_summary(
    image: &Image,
    entry: u64,
    limits: Limits,
) -> Result<FunctionGraph> {
    let Some(isa) = InstructionSet::for_image(image) else {
        bail!(
            "instruction analysis does not support {} images for {}",
            image.info.format,
            image.info.architecture
        );
    };
    ensure!(
        isa == InstructionSet::Aarch64,
        "analyze_for_callee_summary supports AArch64 images only"
    );
    let go = AnalysisProfile::Current
        .enables_go_calls_for(&image.info.format, &image.info.architecture)
        .then(|| image.go_call_index())
        .flatten();
    let mut scratch = AnalysisScratch::default();
    let initial = traverse_for_refinement_scratch(
        image,
        entry,
        limits,
        isa,
        &[],
        &BTreeMap::new(),
        go,
        AnalysisProfile::Current,
        false,
        None,
        &mut scratch,
    )?;
    let mut graph = refine(
        image,
        entry,
        limits,
        isa,
        go,
        AnalysisProfile::Current,
        initial,
        MAX_NORETURN_DEPTH,
        false,
        false,
        None,
        image.info.format == "elf",
        NoReturnRules::Archived,
        crate::jump_table::UnguardedRows::Extent,
        &mut scratch,
        PeUnwindRule::from(false),
        false,
    )?;
    graph.format = image.info.format.clone();
    graph.architecture = image.info.architecture.clone();
    graph.schema_version = if matches!(graph.format.as_str(), "macho" | "pe") {
        AARCH64_LITERAL_LOAD_SCHEMA
    } else {
        AARCH64_REGISTER_OFFSET_SCHEMA
    };
    Ok(graph)
}

/// The row policy is fixed before reducing a profile to its decoder.
fn unguarded_rows_of(image: &Image, profile: AnalysisProfile) -> crate::jump_table::UnguardedRows {
    use crate::jump_table::UnguardedRows;
    if image.info.format != "elf" || image.info.architecture != "x86_64" {
        return UnguardedRows::Extent;
    }
    match profile {
        AnalysisProfile::Current => UnguardedRows::Strict,
        AnalysisProfile::PreStrictTables
        | AnalysisProfile::PreUnoptimizedDispatch
        | AnalysisProfile::PreElfPltExports
        | AnalysisProfile::PreElfClosure => UnguardedRows::Bounded,
        AnalysisProfile::PreRowBounds => UnguardedRows::Proved,
        _ => UnguardedRows::Extent,
    }
}

/// Non-recursive graph analysis for the preserved-register prover
/// (`PassSet::CALLEE_PRESERVED_REGS`): supports x86-64 and AArch64 across
/// ELF, PE, and Mach-O with jump-table and noreturn refinement, import/slot
/// annotations, and no `annotate_callee_preserves` recursion.
///
/// `frozen` names the rules the graph is built under, fixed by the callee
/// log tag that asks (`PreservedAbi::graph_profile`), never the rules of
/// whatever build runs: `PreRustTables` is `Current` with the extent rule
/// for unguarded tables, `PreRowBounds` with the proved rule of sweep v150.
pub(crate) fn analyze_for_preserved_summary(
    image: &Image,
    entry: u64,
    limits: Limits,
    frozen: AnalysisProfile,
) -> Result<FunctionGraph> {
    let unguarded_rows = unguarded_rows_of(image, frozen);
    // Preserved tags use neither closure, PLT export annotation nor
    // unoptimized dispatch. Pin their refinement and trap rules too.
    let profile = frozen.decoding();
    let Some(isa) = InstructionSet::for_image(image) else {
        bail!(
            "instruction analysis does not support {} images for {}",
            image.info.format,
            image.info.architecture
        );
    };
    ensure!(
        (isa == InstructionSet::X86 && image.info.architecture == "x86_64")
            || isa == InstructionSet::Aarch64,
        "analyze_for_preserved_summary supports x86-64 and AArch64 images only"
    );
    let go = profile
        .enables_go_calls_for(&image.info.format, &image.info.architecture)
        .then(|| image.go_call_index())
        .flatten();
    let rules = if image.info.format == "elf" && image.info.architecture == "x86_64" && go.is_none()
    {
        NoReturnRules::TrapAfterCall
    } else {
        NoReturnRules::Archived
    };
    let aarch64_tail_jumps = image.info.format == "elf" && isa == InstructionSet::Aarch64;
    let mut scratch = AnalysisScratch::default();
    let initial = traverse_for_refinement_scratch(
        image,
        entry,
        limits,
        isa,
        &[],
        &BTreeMap::new(),
        go,
        profile,
        false,
        None,
        &mut scratch,
    )?;
    let mut graph = refine(
        image,
        entry,
        limits,
        isa,
        go,
        profile,
        initial,
        MAX_NORETURN_DEPTH,
        false,
        false,
        None,
        aarch64_tail_jumps,
        rules,
        unguarded_rows,
        &mut scratch,
        PeUnwindRule::from(false),
        false,
    )?;
    graph.format = image.info.format.clone();
    graph.architecture = image.info.architecture.clone();
    if isa == InstructionSet::Aarch64 {
        graph.schema_version = if matches!(graph.format.as_str(), "macho" | "pe") {
            AARCH64_LITERAL_LOAD_SCHEMA
        } else {
            AARCH64_REGISTER_OFFSET_SCHEMA
        };
    }
    if image.info.format == "pe" {
        annotate_pe_imports(image, &mut graph, isa);
        if isa == InstructionSet::X86 {
            annotate_guard_dispatch_jumps(image, &mut graph);
            annotate_delay_load_jump(image, &mut graph);
        }
    } else if matches!(image.info.format.as_str(), "elf" | "macho") {
        annotate_slot_jumps(image, &mut graph, isa);
    }
    if let Some(go) = go {
        annotate_go_abi(&mut graph, go, isa);
    }
    Ok(graph)
}

/// `analyze_function` with PE x64 language handlers read by kind, whatever
/// [`pe_seh::HANDLER_KINDS_IN_CURRENT`] says.
#[cfg(test)]
pub(crate) fn analyze_function_by_handler_kind(
    image: &Image,
    entry: u64,
    limits: Limits,
) -> Result<FunctionGraph> {
    let mut scratch = AnalysisScratch::default();
    analyze_function_as(
        image,
        entry,
        limits,
        AnalysisProfile::Current,
        None,
        true,
        false,
        PeUnwindRule::from(false),
        crate::callee_effects::SummaryMode::Legacy,
        false,
        NoReturnRules::Archived,
        crate::jump_table::UnguardedRows::Extent,
        &mut scratch,
        false,
        false,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn analyze_function_as(
    image: &Image,
    entry: u64,
    limits: Limits,
    profile: AnalysisProfile,
    inferred_arm_mode: Option<ArmMode>,
    pe_handler_kinds: bool,
    prove_fh4_rethrows: bool,
    unwind_in_code: PeUnwindRule,
    aarch64_callee_mode: crate::callee_effects::SummaryMode,
    aarch64_tail_jumps: bool,
    rules: NoReturnRules,
    unguarded_rows: crate::jump_table::UnguardedRows,
    scratch: &mut AnalysisScratch,
    noreturn_closure: bool,
    arm32_elf_core: bool,
    unoptimized_dispatch: bool,
) -> Result<FunctionGraph> {
    if matches!(profile, AnalysisProfile::I386Abi) {
        let mut graph = analyze_function_as(
            image,
            entry,
            limits,
            AnalysisProfile::PreXbeKernelImports,
            inferred_arm_mode,
            pe_handler_kinds,
            prove_fh4_rethrows,
            unwind_in_code,
            crate::callee_effects::SummaryMode::Legacy,
            false,
            NoReturnRules::Archived,
            crate::jump_table::UnguardedRows::Extent,
            scratch,
            noreturn_closure,
            arm32_elf_core,
            unoptimized_dispatch,
        )?;
        crate::x86_32_abi::annotate(image, &mut graph);
        return Ok(graph);
    }
    let profile = match profile {
        AnalysisProfile::PrePeFh4Rethrows => AnalysisProfile::Current,
        profile => profile,
    };
    let record_preserved_writes = matches!(profile, AnalysisProfile::Current)
        && image.info.format == "macho"
        && image.info.architecture == "aarch64";
    // PE ARM64 under the current profile (sweep v121, one-function
    // commands): literal loads, and an ARM64X image's code map choosing the
    // instruction set. v70 sweeps arrive as `PreXbeKernelImports`.
    let pe_aarch64_current = matches!(profile, AnalysisProfile::Current)
        && image.info.format == "pe"
        && image.info.architecture == "aarch64";
    let hybrid = pe_aarch64_current
        .then(|| image.pe_hybrid())
        .flatten()
        .filter(|hybrid| hybrid.kind == crate::image::pe_hybrid::HybridKind::Arm64x);
    let profile = match profile {
        AnalysisProfile::PreAarch64CalleeWrites => AnalysisProfile::Current,
        profile => profile,
    };
    if image.info.format == "macho" && image.info.architecture == "arm" {
        let window = image
            .armv7_macho_entry_window()
            .context("ARMv7 Mach-O has no verified Thumb entry window")?;
        ensure!(
            entry == window.0
                && matches!(profile, AnalysisProfile::Current)
                && inferred_arm_mode.is_none_or(|mode| mode == ArmMode::Thumb),
            "ARMv7 Mach-O supports only its canonical verified Thumb entry"
        );
        limit_use::untracked();
        return analyze_macho_armv7_entry(image, window, limits);
    }
    let xbe_kernel_imports =
        matches!(profile, AnalysisProfile::Current) && image.info.format == crate::xbe::FORMAT;
    // Mach-O arm64 sweeps before v93 reach this function as
    // `PreXbeKernelImports` or an older profile and keep the detached
    // traversal they were made with, seeded by cleanup-only landing pads.
    let macho_action_pads = matches!(profile, AnalysisProfile::Current);
    let early_stack_failure = if matches!(profile, AnalysisProfile::MachoEarlyStackFailure) {
        let slots = image.macho_early_stack_failure_slots();
        ensure!(
            !slots.is_empty(),
            "early Mach-O analysis has no verified loader evidence"
        );
        Some(slots)
    } else {
        None
    };
    let profile = match profile {
        AnalysisProfile::PreXbeKernelImports | AnalysisProfile::MachoEarlyStackFailure => {
            AnalysisProfile::Current
        }
        profile => profile,
    };
    let recover_go_panic = matches!(
        profile,
        AnalysisProfile::Current | AnalysisProfile::PreMachoTypedLsda
    );
    let recover_typed_lsda = matches!(profile, AnalysisProfile::Current);
    let profile = if matches!(
        profile,
        AnalysisProfile::PreGoPanicRecovery | AnalysisProfile::PreMachoTypedLsda
    ) {
        AnalysisProfile::Current
    } else {
        profile
    };
    let Some(isa) = InstructionSet::for_image(image) else {
        bail!(
            "instruction analysis does not support {} images for {}",
            image.info.format,
            image.info.architecture
        );
    };
    let _hybrid_scope = hybrid_scope::enter(hybrid);
    let isa = match hybrid_scope::row_at(entry) {
        Some(None) => bail!(
            "0x{entry:x} is outside the ARM64X code map, which declares no instruction set there"
        ),
        Some(Some((_, _, architecture))) if !architecture.is_arm64() => InstructionSet::X86,
        _ => isa,
    };
    let _elf_current_scope = arm32_elf_current::enter(
        arm32_elf_core && image.info.format == "elf" && isa.arm_mode().is_some(),
    );
    let isa = if isa.arm_mode().is_some() {
        let observed = observed_arm_mode_with(image, entry, arm32_elf_core);
        if image.arm32_location(entry) == Some(ArmLocation::Data)
            || observed
                .is_some_and(|mode| inferred_arm_mode.is_some_and(|inferred| mode != inferred))
        {
            bail!("0x{entry:x} conflicts with verified ARM32 code mode");
        }
        let Some(mode) = observed.or(inferred_arm_mode) else {
            bail!("0x{entry:x} has no verified ARM32 code mode");
        };
        InstructionSet::Arm32(mode)
    } else {
        isa
    };
    if matches!(
        isa,
        InstructionSet::Mips(_)
            | InstructionSet::R5900
            | InstructionSet::Sparc(_)
            | InstructionSet::MipsI
    ) {
        limit_use::untracked();
    }
    if let InstructionSet::Mips(variant) = isa {
        let mut graph = mips_delay::analyze_mips(image, entry, limits, variant)?;
        graph.format = image.info.format.clone();
        graph.architecture = image.info.architecture.clone();
        graph.boundary_confidence = boundary_confidence(image, &graph);
        return Ok(graph);
    }
    if isa == InstructionSet::R5900 {
        let mut graph = mips_delay::analyze_r5900(image, entry, limits)?;
        graph.format = image.info.format.clone();
        graph.architecture = image.info.architecture.clone();
        graph.boundary_confidence = boundary_confidence(image, &graph);
        return Ok(graph);
    }
    if let InstructionSet::Sparc(variant) = isa {
        let mut graph = sparc_delay::analyze(image, entry, limits, variant)?;
        graph.format = image.info.format.clone();
        graph.architecture = image.info.architecture.clone();
        graph.boundary_confidence = boundary_confidence(image, &graph);
        return Ok(graph);
    }
    if isa == InstructionSet::MipsI {
        let mut graph = mips_delay::analyze(
            image,
            entry,
            limits,
            matches!(
                profile,
                AnalysisProfile::Current
                    | AnalysisProfile::PrePeExceptionScopes
                    | AnalysisProfile::PreVerifiedPeHandlers
                    | AnalysisProfile::PrePeFh4
                    | AnalysisProfile::PrePeSwitchBounds
                    | AnalysisProfile::PrePeRemappedSwitches
                    | AnalysisProfile::PrePeDispatchReentry
            ),
        )?;
        graph.format = image.info.format.clone();
        graph.architecture = image.info.architecture.clone();
        graph.boundary_confidence = boundary_confidence(image, &graph);
        return Ok(graph);
    }
    let pe_exception_scopes = matches!(
        profile,
        AnalysisProfile::Current
            | AnalysisProfile::PreVerifiedPeHandlers
            | AnalysisProfile::PrePeFh4
            | AnalysisProfile::PrePeSwitchBounds
            | AnalysisProfile::PrePeRemappedSwitches
            | AnalysisProfile::PrePeDispatchReentry
    );
    let verified_local_handlers = matches!(
        profile,
        AnalysisProfile::Current
            | AnalysisProfile::PrePeFh4
            | AnalysisProfile::PrePeSwitchBounds
            | AnalysisProfile::PrePeRemappedSwitches
            | AnalysisProfile::PrePeDispatchReentry
    );
    let profile = if matches!(
        profile,
        AnalysisProfile::PreMipsO32
            | AnalysisProfile::PrePeExceptionScopes
            | AnalysisProfile::PreVerifiedPeHandlers
    ) {
        AnalysisProfile::PrePeDispatchReentry
    } else {
        profile
    };
    let go = if profile.enables_go_calls_for(&image.info.format, &image.info.architecture) {
        image.go_call_index()
    } else {
        None
    };
    let annotate_imports =
        isa != InstructionSet::X86_32 && profile.enables_pe_imports(&image.info.format);
    let function_bounds = profile.recovers_function_bounds();
    let analysis_profile = profile;
    let profile = profile.decoding();
    let decode_profile = profile;
    let profile = match profile {
        AnalysisProfile::PrePeGoCalls
        | AnalysisProfile::PrePeImports
        | AnalysisProfile::PreI386GoCalls
        | AnalysisProfile::PreThumbIt
        | AnalysisProfile::PreArm32Transfers
        | AnalysisProfile::PreArm32Parallel => AnalysisProfile::Current,
        other => other,
    };
    let mut graph = if function_bounds {
        let analyze = |defer_x86_text, scratch: &mut AnalysisScratch| {
            let graph = traverse_for_refinement_scratch(
                image,
                entry,
                limits,
                isa,
                &[],
                &BTreeMap::new(),
                go,
                decode_profile,
                defer_x86_text,
                early_stack_failure,
                scratch,
            )?;
            refine(
                image,
                entry,
                limits,
                isa,
                go,
                analysis_profile,
                graph,
                MAX_NORETURN_DEPTH,
                noreturn_closure && noreturn_closure::applies(isa),
                defer_x86_text,
                early_stack_failure,
                aarch64_tail_jumps,
                rules,
                unguarded_rows,
                scratch,
                unwind_in_code,
                unoptimized_dispatch,
            )
        };
        // x86-64 refinement can discard preliminary instruction records across
        // Mach-O, PE, and ELF. Their bytes and control flow still guide
        // refinement, and nothing there reads their assembly text.
        let defer_x86_text = isa == InstructionSet::X86
            && matches!(image.info.format.as_str(), "macho" | "pe" | "elf");
        let mut graph = analyze(defer_x86_text, scratch)?;
        if defer_x86_text
            && !render_retained_x86_text_with(&mut graph, &mut scratch.formatter, &mut scratch.text)
        {
            graph = analyze(false, scratch)?;
        }
        graph
    } else {
        analyze_with_isa(image, entry, limits, isa, None, go, decode_profile)?
    };
    // Function-bounds profiles already infer dispatches during refinement.
    // The entry-only inference is used by the older profiles.
    if !function_bounds {
        let dispatch = match (
            profile,
            image.info.format.as_str(),
            image.info.architecture.as_str(),
        ) {
            (
                AnalysisProfile::Current
                | AnalysisProfile::PreGoCalls
                | AnalysisProfile::MachoTables
                | AnalysisProfile::ElfTables
                | AnalysisProfile::X86Tables,
                "elf",
                "x86_64",
            )
            | (AnalysisProfile::Current | AnalysisProfile::PreGoCalls, "pe", "x86_64") => {
                crate::jump_table::infer(image, &graph)
            }
            (
                AnalysisProfile::Current
                | AnalysisProfile::PreGoCalls
                | AnalysisProfile::MachoTables
                | AnalysisProfile::ElfTables,
                "elf",
                "aarch64",
            )
            | (
                AnalysisProfile::Current
                | AnalysisProfile::PreGoCalls
                | AnalysisProfile::MachoTables,
                "macho",
                "aarch64",
            )
            | (AnalysisProfile::Current | AnalysisProfile::PreGoCalls, "pe", "aarch64") => {
                crate::aarch64_jump_table::infer(image, &graph)
            }
            _ => None,
        };
        if let Some(dispatch) = dispatch
            && let Ok(candidate) = analyze_with_isa(
                image,
                entry,
                limits,
                isa,
                Some(&dispatch),
                go,
                decode_profile,
            )
            && verified_dispatch(&candidate, &dispatch, false, false, None).is_some()
        {
            graph = candidate;
        }
    }
    graph.format = image.info.format.clone();
    graph.architecture = image.info.architecture.clone();
    if hybrid.is_some() && isa == InstructionSet::X86 {
        // An x64 range of an ARM64X image's code map.
        graph.architecture = "x86_64".to_owned();
    }
    graph.arm_mode = isa.arm_mode();
    if function_bounds {
        graph.boundary_confidence = boundary_confidence(image, &graph);
    }
    if graph.arm_mode.is_some()
        && let Err(error) = image.arm32_modes_status()
    {
        graph.status = AnalysisStatus::Partial;
        push_warning(
            &mut graph.warnings,
            format!("ARM32 mode metadata skipped: {error}"),
        );
    }
    if matches!(
        profile,
        AnalysisProfile::Current
            | AnalysisProfile::PreGoCalls
            | AnalysisProfile::MachoTables
            | AnalysisProfile::ElfTables
    ) && graph.architecture == "aarch64"
    {
        graph.schema_version = if (matches!(
            profile,
            AnalysisProfile::Current | AnalysisProfile::PreGoCalls | AnalysisProfile::MachoTables
        ) && graph.format == "macho")
            || (pe_aarch64_current && graph.format == "pe")
        {
            AARCH64_LITERAL_LOAD_SCHEMA
        } else {
            AARCH64_REGISTER_OFFSET_SCHEMA
        };
    }
    if annotate_imports {
        annotate_pe_imports(image, &mut graph, isa);
    }
    if xbe_kernel_imports {
        annotate_xbe_kernel_imports(image, &mut graph);
    }
    if function_bounds && matches!(image.info.format.as_str(), "elf" | "macho") {
        annotate_slot_jumps(image, &mut graph, isa);
    }
    if function_bounds && annotate_imports && isa == InstructionSet::X86 {
        annotate_guard_dispatch_jumps(image, &mut graph);
        annotate_delay_load_jump(image, &mut graph);
    }
    if function_bounds && let Some(go) = go {
        annotate_go_abi(&mut graph, go, isa);
    }
    if function_bounds {
        annotate_callee_preserves(
            image,
            &mut graph,
            isa,
            record_preserved_writes,
            aarch64_callee_mode,
        );
    }
    if matches!(
        analysis_profile,
        AnalysisProfile::Current
            | AnalysisProfile::PrePeFh4
            | AnalysisProfile::PrePeSwitchBounds
            | AnalysisProfile::PrePeRemappedSwitches
            | AnalysisProfile::PrePeDispatchReentry
    ) && graph.format == "macho"
        && isa == InstructionSet::Aarch64
    {
        macho_cleanup::append(
            image,
            &mut graph,
            decode_profile,
            recover_typed_lsda,
            macho_action_pads,
        );
    }
    if pe_handler_kinds && graph.format == "pe" && isa == InstructionSet::X86 {
        pe_seh::append_by_kind(
            image,
            &mut graph,
            decode_profile,
            prove_fh4_rethrows,
            unwind_in_code,
        );
    } else if pe_exception_scopes && graph.format == "pe" && isa == InstructionSet::X86 {
        pe_seh::append(
            image,
            &mut graph,
            decode_profile,
            verified_local_handlers,
            matches!(analysis_profile, AnalysisProfile::Current),
        );
    }
    if recover_go_panic
        && isa == InstructionSet::Aarch64
        && matches!(graph.format.as_str(), "elf" | "macho")
        && let Some(index) = go
        && index.table.layout == GoPclnLayout::Go120
    {
        append_go_panic_recovery(image, &mut graph, index);
    }
    Ok(graph)
}

fn append_go_panic_recovery(image: &Image, graph: &mut FunctionGraph, index: &GoImageFunctions) {
    let entries = &index.table.entries;
    let Ok(position) = entries.binary_search_by_key(&graph.entry, |row| row.address) else {
        return;
    };
    let owner = &entries[position];
    let Some(field) = owner.defer_return else {
        return;
    };
    let recovery = (|| {
        let Some(path) = go_recovery::recover(image, graph, index, owner, field.offset)? else {
            return Ok::<_, anyhow::Error>(None);
        };
        if graph.exception_cleanup.is_some() {
            bail!("function already has another exception entry partition");
        }
        let descriptor_file_offset = index
            .table_file_offset
            .checked_add(field.table_offset)
            .context("Go panic recovery field file offset overflow")?;
        let entry = path.block.start;
        let end = entry
            .checked_add(path.epilogue_bytes.len() as u64)
            .context("Go panic recovery epilogue end overflow")?;
        let call_targets = vec![path.callee.address];
        Ok(Some(ExceptionCleanup {
            evidence: ExceptionCleanupEvidence {
                ordinary_block_count: graph.blocks.len(),
                code_end: owner.end,
                descriptor_file_offset,
                descriptor_bytes: hex(&field.offset.to_le_bytes()),
                lsda_address: None,
                lsda_file_offset: None,
                macho_lsda_type_table: None,
                pe_scope_table: None,
                go_recovery: Some(GoPanicRecoveryEvidence {
                    entry,
                    end,
                    entry_file_offset: path.entry_file_offset,
                    runtime_deferreturn: path.callee,
                }),
                call_sites: Vec::new(),
                status: AnalysisStatus::Complete,
                call_targets,
            },
            blocks: vec![path.block],
        }))
    })();
    let warning = match recovery {
        Ok(None) => return,
        Ok(Some(recovery)) => {
            graph.instruction_count += recovery.blocks[0].instructions.len();
            graph.exception_cleanup = Some(Box::new(recovery));
            "Go panic recovery entry state is unmodeled".to_owned()
        }
        Err(error) => format!("Go panic recovery metadata: {error}"),
    };
    graph.status = AnalysisStatus::Partial;
    push_warning(&mut graph.warnings, warning);
}

/// Record which registers outside the image convention's preserved set
/// each direct callee hands back unchanged (see [`crate::callee_effects`]),
/// for the registers this function's own instructions name. The summary is
/// one warning; it marks nothing partial.
fn annotate_callee_preserves(
    image: &Image,
    graph: &mut FunctionGraph,
    isa: InstructionSet,
    record_preserved_writes: bool,
    mode: crate::callee_effects::SummaryMode,
) {
    if !matches!(isa, InstructionSet::X86 | InstructionSet::Aarch64) {
        return;
    }
    use crate::ir::CallConvention;
    let convention = match (image.info.format.as_str(), image.info.architecture.as_str()) {
        ("pe", "x86_64") => CallConvention::MicrosoftX64,
        ("elf" | "macho", "x86_64") => CallConvention::SysvAmd64,
        ("elf" | "macho" | "pe", "aarch64") => CallConvention::Aapcs64,
        _ => return,
    };
    let instructions = || graph.blocks.iter().flat_map(|block| &block.instructions);
    let mut targets = BTreeSet::new();
    for record in instructions() {
        if record.flow == "call"
            && !record.successors.is_empty()
            && let Some(target) = direct_record_target(isa, record)
            && image.is_executable_code_address(target)
        {
            targets.insert(target);
        }
    }
    if targets.is_empty() {
        return;
    }

    // Only registers named by the caller can be read after a call. Flags
    // are implicit; they count even when no instruction spells their names.
    // Scan ASCII identifier words directly on raw instruction bytes and track
    // seen registers in bitmasks to avoid per-function String/BTreeSet churn.
    let (arm, x86) = match image.info.architecture.as_str() {
        "aarch64" => {
            const ALL_AARCH64: u32 = (1_u32 << 29) - 1;
            let mut named = 0_u32;
            'scan_arm: for record in instructions() {
                if for_each_ascii_word(record.text.as_bytes(), |word| {
                    if let Some(register) = aarch64_callee_register_bytes(word) {
                        named |= 1_u32 << register;
                        if named == ALL_AARCH64 {
                            return std::ops::ControlFlow::Break(());
                        }
                    }
                    std::ops::ControlFlow::Continue(())
                })
                .is_break()
                {
                    break 'scan_arm;
                }
            }
            (named, 0_u16)
        }
        "x86_64" => {
            const ALL_X86: u16 = (1_u16 << 15) - 1;
            let mut named = 0_u16;
            'scan_x86: for record in instructions() {
                if for_each_ascii_word(record.text.as_bytes(), |word| {
                    if let Some(bit) = x86_callee_register_bit(word) {
                        named |= 1_u16 << bit;
                        if named == ALL_X86 {
                            return std::ops::ControlFlow::Break(());
                        }
                    }
                    std::ops::ControlFlow::Continue(())
                })
                .is_break()
                {
                    break 'scan_x86;
                }
            }
            (0_u32, named)
        }
        _ => return,
    };
    let named = |root: &str| {
        matches!(root, "flags" | "nzcv")
            || (x86 != 0
                && x86_callee_register_bit(root.as_bytes())
                    .is_some_and(|bit| x86 & (1_u16 << bit) != 0))
            || (arm != 0
                && root.starts_with('x')
                && aarch64_callee_register(root).is_some_and(|register| arm & (1 << register) != 0))
    };
    let mut kept = BTreeMap::new();
    let mut written = BTreeMap::new();
    let mut overwrites = BTreeMap::new();
    let max_callees = if mode.is_v2() {
        crate::callee_effects::MAX_SUMMARIZED_CALLEES_V2
    } else {
        crate::callee_effects::MAX_SUMMARIZED_CALLEES
    };
    let key = crate::callee_effects::image_key(image);
    for target in targets.into_iter().take(max_callees) {
        let summary = crate::callee_effects::summarize_with_mode(image, key, target, mode);
        kept.insert(
            target,
            summary
                .kept
                .iter()
                .filter(|root| named(root))
                .map(|root| (*root).to_owned())
                .collect::<Vec<_>>(),
        );
        // A register the convention preserves is not left unknown by the
        // call, and the integer result register is the call's result.
        let mut outputs: Vec<_> = summary
            .written
            .into_iter()
            .filter(|root| {
                named(root)
                    && !convention.preserves_register(root)
                    && !matches!(root.as_str(), "rax" | "x0" | "x30")
            })
            .collect();
        if record_preserved_writes {
            let mut changed = Vec::new();
            for (root, all_returns) in summary.preserved_writes {
                if named(root) {
                    changed.push(root.to_owned());
                    if all_returns {
                        outputs.push(root.to_owned());
                    }
                }
            }
            if !changed.is_empty() {
                overwrites.insert(target, changed);
            }
        }
        written.insert(target, outputs);
    }
    use crate::callee_effects::{
        CALLEE_OVERWRITES_PRESERVED_WARNING_PREFIX, CALLEE_PRESERVES_WARNING_PREFIX,
        CALLEE_WRITES_WARNING_PREFIX,
    };
    for (prefix, summaries) in [
        (CALLEE_PRESERVES_WARNING_PREFIX, &kept),
        (CALLEE_WRITES_WARNING_PREFIX, &written),
        (CALLEE_OVERWRITES_PRESERVED_WARNING_PREFIX, &overwrites),
    ] {
        for warning in crate::callee_effects::warnings(prefix, summaries) {
            push_warning(&mut graph.warnings, warning);
        }
    }
}

/// Visit every maximal contiguous ASCII alphanumeric slice in `bytes`.
/// Because non-ASCII UTF-8 bytes all have bit 7 set, splitting on
/// `!b.is_ascii_alphanumeric()` yields the exact same slices as splitting the
/// UTF-8 `&str` on `!c.is_ascii_alphanumeric()`.
fn for_each_ascii_word(
    bytes: &[u8],
    mut visit: impl FnMut(&[u8]) -> std::ops::ControlFlow<()>,
) -> std::ops::ControlFlow<()> {
    let mut index = 0;
    while index < bytes.len() {
        while index < bytes.len() && !bytes[index].is_ascii_alphanumeric() {
            index += 1;
        }
        let start = index;
        while index < bytes.len() && bytes[index].is_ascii_alphanumeric() {
            index += 1;
        }
        if start < index && visit(&bytes[start..index]).is_break() {
            return std::ops::ControlFlow::Break(());
        }
    }
    std::ops::ControlFlow::Continue(())
}

/// The caller's exact lowercase register spellings, with no leading zero.
fn aarch64_callee_register(word: &str) -> Option<u32> {
    aarch64_callee_register_bytes(word.as_bytes())
}

fn aarch64_callee_register_bytes(word: &[u8]) -> Option<u32> {
    match word {
        [b'x' | b'w', ones @ b'0'..=b'9'] => Some(u32::from(ones - b'0')),
        [b'x' | b'w', tens @ b'1'..=b'2', ones @ b'0'..=b'9'] => {
            let register = 10 * u32::from(tens - b'0') + u32::from(ones - b'0');
            (register < 29).then_some(register)
        }
        _ => None,
    }
}

/// Match the exact x86_64 register spellings returned by
/// `callee_effects::text_names` for the 15 general-purpose roots.
fn x86_callee_register_bit(word: &[u8]) -> Option<u8> {
    match word {
        b"rax" | b"raxd" | b"raxw" | b"raxb" => Some(0),
        b"rbx" | b"rbxd" | b"rbxw" | b"rbxb" => Some(1),
        b"rcx" | b"ecx" | b"cx" | b"cl" | b"ch" => Some(2),
        b"rdx" | b"edx" | b"dx" | b"dl" | b"dh" => Some(3),
        b"rsi" | b"esi" | b"si" | b"sil" => Some(4),
        b"rdi" | b"edi" | b"di" | b"dil" => Some(5),
        b"rbp" | b"rbpd" | b"rbpw" | b"rbpb" => Some(6),
        b"r8" | b"r8d" | b"r8w" | b"r8b" => Some(7),
        b"r9" | b"r9d" | b"r9w" | b"r9b" => Some(8),
        b"r10" | b"r10d" | b"r10w" | b"r10b" => Some(9),
        b"r11" | b"r11d" | b"r11w" | b"r11b" => Some(10),
        b"r12" | b"r12d" | b"r12w" | b"r12b" => Some(11),
        b"r13" | b"r13d" | b"r13w" | b"r13b" => Some(12),
        b"r14" | b"r14d" | b"r14w" | b"r14b" => Some(13),
        b"r15" | b"r15d" | b"r15w" | b"r15b" => Some(14),
        _ => None,
    }
}

/// Attribute every jump through a loader-bound import slot of an ELF or
/// Mach-O image (see [`Image::import_slots`]): the jump of a PLT entry, a
/// Mach-O symbol stub, or a tail jump through a GOT slot. The slot address
/// is computed from the decoded bytes of the jump and the instructions
/// directly before it in its block; the binding is read from the image's
/// relocation or indirect symbol table. Only jumps are attributed: they are
/// the transfers whose continuation was otherwise unknown.
fn annotate_slot_jumps(image: &Image, graph: &mut FunctionGraph, isa: InstructionSet) {
    let mut slots = None;
    for block in &mut graph.blocks {
        for index in 0..block.instructions.len() {
            if block.instructions[index].flow != "indirect_branch"
                || block.instructions[index].pe_import.is_some()
            {
                continue;
            }
            let use_site = match isa {
                InstructionSet::X86 => x86_slot_jump(&block.instructions[index]),
                InstructionSet::Aarch64 => aarch64_slot_jump(block, index),
                _ => None,
            };
            let Some(use_site) = use_site else {
                continue;
            };
            let slots = slots.get_or_insert_with(|| image.import_slots());
            let Some(slot) = slots.get(&use_site.slot_address) else {
                continue;
            };
            let string = |value: Option<(&str, u64)>| {
                value.map(|(text, file_offset)| crate::pe_metadata::PeString {
                    text: text.to_owned(),
                    file_offset,
                })
            };
            let library = slot
                .library
                .as_ref()
                .map(|(text, file_offset)| (&**text, *file_offset));
            let name = slot
                .name
                .as_ref()
                .map(|(text, file_offset)| (text.as_str(), *file_offset));
            block.instructions[index].pe_import = Some(Box::new(PeImportTransfer {
                target: crate::pe_metadata::PeImportTarget {
                    slot_address: use_site.slot_address,
                    iat_file_offset: slot.slot_file_offset,
                    descriptor_file_offset: slot.binding_file_offset,
                    lookup_file_offset: slot.symbol_file_offset.unwrap_or(0),
                    library: string(library).unwrap_or(crate::pe_metadata::PeString {
                        text: String::new(),
                        file_offset: 0,
                    }),
                    name: string(name),
                    ordinal: None,
                    table: crate::pe_metadata::PeImportTable::Ordinary,
                },
                use_site,
            }));
        }
    }
}

/// Attribute the final `jmp rax` of a PE x86-64 delay-load thunk to the
/// delay-load import it reaches. The MSVC thunk for an import loads the
/// address of the import's address table row (`lea rax, [__imp_X]`) and
/// jumps to the module's tail-merge code, which saves the argument
/// registers, calls the delay-load helper with the module's delay import
/// descriptor in RCX and the row in RDX (`__delayLoadHelper2(pidd,
/// ppfnIATEntry)` in `delayimp.h`), restores the registers and jumps to the
/// address the helper returns: the bound import, also stored in the row.
/// Each step is checked on the decoded path from the function entry: one
/// straight path without branches, the row is a delay-load row of the
/// import directory, RCX holds that row's descriptor, and RAX is not
/// written between the helper call and the jump.
fn annotate_delay_load_jump(image: &Image, graph: &mut FunctionGraph) {
    use iced_x86::{InstructionInfoFactory, OpAccess, Register};
    const MAX_PATH: usize = 96;
    let decode = |record: &InstructionRecord| {
        let mut buffer = [0; 15];
        let bytes = record_bytes(record, &mut buffer)?;
        let instruction =
            Decoder::with_ip(64, bytes, record.address, DecoderOptions::NONE).decode();
        (!instruction.is_invalid() && instruction.len() == bytes.len()).then_some(instruction)
    };
    let starts: BTreeMap<u64, usize> = graph
        .blocks
        .iter()
        .enumerate()
        .map(|(index, block)| (block.start, index))
        .collect();
    let Some(&first_block) = starts.get(&graph.entry) else {
        return;
    };
    let Some(first) = graph.blocks[first_block].instructions.first() else {
        return;
    };
    let Some(lea) = decode(first) else {
        return;
    };
    if lea.code() != Code::Lea_r64_m
        || lea.op0_register() != Register::RAX
        || !lea.is_ip_rel_memory_operand()
    {
        return;
    }
    let slot = lea.ip_rel_memory_address();
    let Ok(Some(imports)) = image.pe_import_index() else {
        return;
    };
    let Some(target) = imports
        .get(&slot)
        .filter(|target| target.table == crate::pe_metadata::PeImportTable::DelayLoad)
    else {
        return;
    };
    let mut factory = InstructionInfoFactory::new();
    let mut writes = |instruction: &iced_x86::Instruction, register: Register| {
        factory
            .info(instruction)
            .used_registers()
            .iter()
            .any(|used| {
                used.register().full_register() == register
                    && !matches!(used.access(), OpAccess::Read | OpAccess::CondRead)
            })
    };
    // RAX holds the row until the helper call, then the helper's result.
    let (mut rdx_row, mut rcx_descriptor, mut called) = (false, false, None);
    let (mut block, mut position) = (first_block, 1);
    for _ in 0..MAX_PATH {
        let Some(record) = graph.blocks[block].instructions.get(position) else {
            // A block end that is not a transfer falls through to its one
            // successor.
            match graph.blocks[block].successors.as_slice() {
                [next] => match starts.get(next) {
                    Some(&next) => (block, position) = (next, 0),
                    None => return,
                },
                _ => return,
            }
            continue;
        };
        let Some(instruction) = decode(record) else {
            return;
        };
        match record.flow.as_str() {
            "next" => {
                if writes(&instruction, Register::RAX) {
                    return;
                }
                if writes(&instruction, Register::RDX) {
                    rdx_row = called.is_none()
                        && instruction.code() == Code::Mov_r64_rm64
                        && instruction.op0_register() == Register::RDX
                        && instruction.op1_kind() == OpKind::Register
                        && instruction.op1_register() == Register::RAX;
                }
                if writes(&instruction, Register::RCX) {
                    rcx_descriptor = called.is_none()
                        && instruction.code() == Code::Lea_r64_m
                        && instruction.op0_register() == Register::RCX
                        && instruction.is_ip_rel_memory_operand()
                        && image.pe_file_offset(instruction.ip_rel_memory_address())
                            == Some(target.descriptor_file_offset);
                }
                position += 1;
            }
            "branch" => match record.successors.as_slice() {
                [next] => match starts.get(next) {
                    Some(&next) => (block, position) = (next, 0),
                    None => return,
                },
                _ => return,
            },
            "call" => {
                if called.is_some()
                    || !rdx_row
                    || !rcx_descriptor
                    || instruction.op0_kind() != OpKind::NearBranch64
                {
                    return;
                }
                called = Some(record.address);
                position += 1;
            }
            "indirect_branch" => {
                let Some(call) = called else {
                    return;
                };
                if instruction.code() != Code::Jmp_rm64
                    || instruction.op0_kind() != OpKind::Register
                    || instruction.op0_register() != Register::RAX
                {
                    return;
                }
                let target = target.clone();
                graph.blocks[block].instructions[position].pe_import =
                    Some(Box::new(PeImportTransfer {
                        use_site: pe_import_calls::PeImportUse {
                            slot_address: slot,
                            load_address: graph.entry,
                            setup_address: Some(call),
                        },
                        target,
                    }));
                return;
            }
            _ => return,
        }
    }
}

/// Attribute every jump through the PE control-flow guard dispatch slot
/// ([`Image::pe_guard_dispatch_slot`]). Such a jump hands its target in RAX
/// to the routine the loader stores in the slot, so it is a tail call
/// through a loader-bound slot like a jump through an import address table
/// row. The transfer is named after the load configuration field that
/// declares the slot, `_guard_dispatch_icall` as call naming names a call
/// through it; the name's file offset is that field's.
fn annotate_guard_dispatch_jumps(image: &Image, graph: &mut FunctionGraph) {
    let mut dispatch = None;
    for block in &mut graph.blocks {
        for record in &mut block.instructions {
            if record.flow != "indirect_branch" || record.pe_import.is_some() {
                continue;
            }
            let Some(use_site) = x86_slot_jump(record) else {
                continue;
            };
            let Some((slot, field_file_offset, slot_file_offset)) =
                *dispatch.get_or_insert_with(|| image.pe_guard_dispatch_slot())
            else {
                return;
            };
            if use_site.slot_address != slot {
                continue;
            }
            record.pe_import = Some(Box::new(PeImportTransfer {
                target: crate::pe_metadata::PeImportTarget {
                    slot_address: slot,
                    iat_file_offset: slot_file_offset,
                    descriptor_file_offset: field_file_offset,
                    lookup_file_offset: 0,
                    library: crate::pe_metadata::PeString {
                        text: String::new(),
                        file_offset: 0,
                    },
                    name: Some(crate::pe_metadata::PeString {
                        text: "_guard_dispatch_icall".to_owned(),
                        file_offset: field_file_offset,
                    }),
                    ordinal: None,
                    table: crate::pe_metadata::PeImportTable::Ordinary,
                },
                use_site,
            }));
        }
    }
}

/// `jmp qword ptr [rip+disp32]`, optionally with a BND prefix as in
/// `.plt.sec` entries: the slot is the decoded RIP-relative address.
fn x86_slot_jump(record: &InstructionRecord) -> Option<pe_import_calls::PeImportUse> {
    let mut buffer = [0; 15];
    let bytes = record_bytes(record, &mut buffer)?;
    let instruction = Decoder::with_ip(64, bytes, record.address, DecoderOptions::NONE).decode();
    if instruction.is_invalid()
        || instruction.len() != bytes.len()
        || instruction.code() != Code::Jmp_rm64
        || instruction.op0_kind() != OpKind::Memory
        || instruction.memory_base() != iced_x86::Register::RIP
        || instruction.memory_index() != iced_x86::Register::None
        || instruction.segment_prefix() != iced_x86::Register::None
        || instruction.has_lock_prefix()
        || instruction.has_rep_prefix()
    {
        return None;
    }
    Some(pe_import_calls::PeImportUse {
        slot_address: instruction.ip_rel_memory_address(),
        load_address: record.address,
        setup_address: None,
    })
}

/// A register branch (`BR`, `BRAA`, `BRAAZ`, `BRAB`, `BRABZ`) whose target
/// register was loaded from a constant address by the instructions directly
/// before it: `ADRP` to a page, optional `ADD` of an immediate, then a
/// 64-bit `LDR` with an unsigned immediate offset. Other instructions may
/// sit between them only when they write neither register. This covers ELF
/// PLT entries and Mach-O `__stubs` and `__auth_stubs` entries.
fn aarch64_slot_jump(block: &Block, index: usize) -> Option<pe_import_calls::PeImportUse> {
    const WINDOW: usize = 4;
    if index == 0 {
        return None;
    }
    let word = |record: &InstructionRecord| -> Option<u32> {
        if record.size != 4 {
            return None;
        }
        let mut buffer = [0; 15];
        let bytes = record_bytes(record, &mut buffer)?;
        Some(u32::from_le_bytes(bytes.try_into().ok()?))
    };
    let branch = word(&block.instructions[index])?;
    let target = match branch {
        // BR Xn
        _ if branch & 0xffff_fc1f == 0xd61f_0000 => (branch >> 5) & 31,
        // BRAAZ / BRABZ Xn
        _ if branch & 0xffff_fbff == 0xd61f_081f => (branch >> 5) & 31,
        // BRAA / BRAB Xn, Xm
        _ if branch & 0xffff_f800 == 0xd71f_0800 => (branch >> 5) & 31,
        _ => return None,
    };
    let first = index.saturating_sub(WINDOW);
    // Walk forward through the adjacent instructions before the branch,
    // tracking registers that hold a constant address or a slot load.
    #[derive(Clone, Copy)]
    enum Known {
        Address(u64, u64),
        Loaded { slot: u64, load: u64, setup: u64 },
    }
    let mut known: [Option<Known>; 32] = [None; 32];
    for position in first..index {
        let record = &block.instructions[position];
        if record.address.checked_add(4) != block.instructions.get(position + 1).map(|r| r.address)
        {
            known = [None; 32];
            continue;
        }
        let Some(insn) = word(record) else {
            known = [None; 32];
            continue;
        };
        let rd = (insn & 31) as usize;
        let rn = ((insn >> 5) & 31) as usize;
        if insn & 0x9f00_0000 == 0x9000_0000 {
            // ADRP Xd, page
            let immediate = ((insn >> 29) & 3) | (((insn >> 5) & 0x7ffff) << 2);
            let pages = i64::from((immediate << 11) as i32 >> 11);
            known[rd] = (record.address & !0xfff)
                .checked_add_signed(pages.checked_mul(4096)?)
                .map(|page| Known::Address(page, record.address));
        } else if insn & 0xff80_0000 == 0x9100_0000 && rd != 31 {
            // ADD Xd, Xn, #imm{, LSL #12} (64-bit, no flags)
            let shift = if insn & (1 << 22) != 0 { 12 } else { 0 };
            let immediate = u64::from((insn >> 10) & 0xfff) << shift;
            known[rd] = match (rn != 31).then(|| known[rn]).flatten() {
                Some(Known::Address(base, setup)) => base
                    .checked_add(immediate)
                    .map(|address| Known::Address(address, setup)),
                _ => None,
            };
        } else if insn & 0xffc0_0000 == 0xf940_0000 && rd != 31 {
            // LDR Xt, [Xn, #imm] (64-bit, unsigned offset)
            let offset = u64::from((insn >> 10) & 0xfff) * 8;
            known[rd] = match (rn != 31).then(|| known[rn]).flatten() {
                Some(Known::Address(base, setup)) => {
                    base.checked_add(offset).map(|slot| Known::Loaded {
                        slot,
                        load: record.address,
                        setup,
                    })
                }
                _ => None,
            };
        } else {
            // Anything else: forget the registers it may write. Without a
            // full decoder, forget every tracked register.
            known = [None; 32];
        }
    }
    if block.instructions[index - 1].address.checked_add(4)
        != Some(block.instructions[index].address)
    {
        return None;
    }
    match known[target as usize]? {
        Known::Loaded { slot, load, setup } => Some(pe_import_calls::PeImportUse {
            slot_address: slot,
            load_address: load,
            setup_address: Some(setup),
        }),
        Known::Address(..) => None,
    }
}

fn annotate_pe_imports(image: &Image, graph: &mut FunctionGraph, isa: InstructionSet) {
    for block in &mut graph.blocks {
        for index in 0..block.instructions.len() {
            if !matches!(
                block.instructions[index].flow.as_str(),
                "indirect_call" | "indirect_branch"
            ) {
                continue;
            }
            let Some(use_site) = pe_import_calls::find_slot(isa, block, index) else {
                continue;
            };
            let imports = match image.pe_import_index() {
                Ok(Some(imports)) => imports,
                Ok(None) => return,
                Err(error) => {
                    push_warning(
                        &mut graph.warnings,
                        format!("PE import attribution skipped: {error}"),
                    );
                    return;
                }
            };
            if let Some(target) = imports.get(&use_site.slot_address) {
                block.instructions[index].pe_import = Some(Box::new(PeImportTransfer {
                    use_site,
                    target: target.clone(),
                }));
            }
        }
    }
}

fn annotate_xbe_kernel_imports(image: &Image, graph: &mut FunctionGraph) {
    for record in graph
        .blocks
        .iter_mut()
        .flat_map(|block| &mut block.instructions)
        .filter(|record| matches!(record.flow.as_str(), "indirect_call" | "indirect_branch"))
    {
        let slot = crate::ir::decode_hex(&record.bytes)
            .as_deref()
            .and_then(crate::xbe::transfer_slot)
            .and_then(|address| image.xbe_kernel_import(address));
        record.xbe_kernel_import = slot.cloned().map(Box::new);
    }
}

/// Apply the evidence sweep profile v46 adds to a function graph: calls
/// that do not return lose their fallthrough edge, and every guarded
/// dispatch table in the function is recovered, wherever its guard is.
#[allow(clippy::too_many_arguments)]
fn refine(
    image: &Image,
    entry: u64,
    limits: Limits,
    isa: InstructionSet,
    go: Option<&GoImageFunctions>,
    analysis_profile: AnalysisProfile,
    mut graph: FunctionGraph,
    depth: u32,
    closure: bool,
    defer_x86_text: bool,
    early_stack_failure: Option<&BTreeMap<u64, u64>>,
    aarch64_tail_jumps: bool,
    rules: NoReturnRules,
    unguarded_rows: crate::jump_table::UnguardedRows,
    scratch: &mut AnalysisScratch,
    pe_unwind: PeUnwindRule,
    unoptimized_dispatch: bool,
) -> Result<FunctionGraph> {
    let profile = analysis_profile.decoding();
    let mut analyze = |tables: &[crate::jump_table::Dispatch], noreturn: &BTreeMap<u64, String>| {
        traverse_for_refinement_tracked_scratch(
            image,
            entry,
            limits,
            isa,
            tables,
            noreturn,
            go,
            profile,
            defer_x86_text,
            early_stack_failure,
            scratch,
        )
    };
    let reentry_image = (matches!(
        analysis_profile,
        AnalysisProfile::Current
            | AnalysisProfile::PrePeFh4
            | AnalysisProfile::PrePeSwitchBounds
            | AnalysisProfile::PrePeRemappedSwitches
    ) && image.info.format == "pe"
        && isa == InstructionSet::X86)
        .then_some((image, pe_unwind));
    let mut omitted_non_relaxed = false;
    let mut noreturn = BTreeMap::new();
    let mut tables: Vec<crate::jump_table::Dispatch> = Vec::new();
    let mut proposals = TableProposals::default();
    for _ in 0..MAX_REFINEMENTS {
        let mut changed = false;
        if closure {
            for (address, evidence) in noreturn_closure::calls(image, &graph, isa) {
                if let std::collections::btree_map::Entry::Vacant(slot) = noreturn.entry(address) {
                    slot.insert(evidence);
                    changed = true;
                }
            }
        }
        for (address, evidence) in noreturn_calls(image, &graph, isa, depth, rules) {
            changed |= noreturn.insert(address, evidence).is_none();
        }
        if closure {
            // After the calls proved not to return: a call whose callee is
            // not proven, and whose fallthrough is another function's.
            for (address, evidence) in function_end_calls(image, &graph, isa) {
                if let std::collections::btree_map::Entry::Vacant(entry) = noreturn.entry(address) {
                    entry.insert(evidence);
                    changed = true;
                }
            }
        }
        if changed {
            (graph, omitted_non_relaxed) = analyze(&tables, &noreturn)?;
        }
        // The table readers of an image follow its machine: an x64 range
        // of an ARM64X image recovers no tables.
        let foreign = hybrid_scope::active() && isa == InstructionSet::X86;
        let inferred = if foreign {
            Vec::new()
        } else {
            infer_dispatches(
                image,
                &graph,
                analysis_profile,
                go.is_some(),
                unguarded_rows,
                pe_unwind,
                unoptimized_dispatch,
            )
        };
        for dispatch in inferred {
            if tables.len() == MAX_FUNCTION_TABLES
                || tables
                    .iter()
                    .any(|known| known.jump_address == dispatch.jump_address)
            {
                continue;
            }
            if !proposals.may_try() {
                break;
            }
            tables.push(dispatch);
            let mut proposed = None;
            for _ in 0..=MAX_UNGUARDED_RETRIES {
                let Ok((candidate, candidate_omitted)) = analyze(&tables, &noreturn) else {
                    break;
                };
                let guards = tables
                    .iter()
                    .map(|table| {
                        verified_dispatch(&candidate, table, true, candidate_omitted, reentry_image)
                    })
                    .collect::<Option<Vec<_>>>();
                if let Some(guards) = guards {
                    proposed = Some((candidate, candidate_omitted, guards));
                    break;
                }
                // Under the proved rows of an unguarded table, the graph
                // its rows gave decodes their destinations: read on it, the
                // table ends at the first row that leads inside one of
                // those instructions. Try it again with fewer rows.
                let Some(shorter) = shorter_unguarded(
                    image,
                    &candidate,
                    analysis_profile,
                    go.is_some(),
                    unguarded_rows,
                    tables.last(),
                    pe_unwind,
                    unoptimized_dispatch,
                ) else {
                    break;
                };
                if let Some(last) = tables.last_mut() {
                    *last = shorter;
                }
            }
            if let Some((candidate, candidate_omitted, guards)) = proposed {
                for (table, guards) in tables.iter_mut().zip(guards) {
                    table.evidence.reentry_guards = guards;
                }
                graph = candidate;
                omitted_non_relaxed = candidate_omitted;
                changed = true;
            } else {
                tables.pop();
                proposals.rejected();
            }
        }
        if !changed {
            break;
        }
    }
    // Each table was inferred on a graph that did not yet contain its own
    // destinations, nor those of tables added after it. Those paths may
    // reach the guard or the dispatch again with other register contents
    // (the general x86-64 recovery reads register facts gathered over the
    // whole function, and a destination may also split the guard's block).
    // A table is kept only when the graph it completes still yields it with
    // the same rows; the rest are dropped, which leaves their jumps
    // unresolved. A kept table takes the assumptions of its recovery on the
    // final graph (a path through a call may now lead to the dispatch).
    let mut settled = tables.is_empty();
    for _ in 0..=MAX_FUNCTION_TABLES + 1 {
        if settled {
            break;
        }
        let current = infer_dispatches(
            image,
            &graph,
            analysis_profile,
            go.is_some(),
            unguarded_rows,
            pe_unwind,
            unoptimized_dispatch,
        );
        let mut changed = false;
        tables.retain_mut(
            |table| match current.iter().find(|again| same_dispatch(again, table)) {
                Some(again) => {
                    if again.evidence.assumptions != table.evidence.assumptions {
                        table.evidence.assumptions = again.evidence.assumptions.clone();
                        changed = true;
                    }
                    true
                }
                None => {
                    changed = true;
                    false
                }
            },
        );
        if changed {
            (graph, omitted_non_relaxed) = analyze(&tables, &noreturn)?;
        }
        settled = !changed || tables.is_empty();
    }
    if !settled {
        // Not settled within the bound: keep no table rather than one that
        // was not confirmed on the graph it completes.
        tables.clear();
        (graph, omitted_non_relaxed) = analyze(&tables, &noreturn)?;
    }
    let tail = tail_jumps(image, &graph, isa, aarch64_tail_jumps);
    if !tail.is_empty() {
        noreturn.extend(tail);
        (graph, omitted_non_relaxed) = analyze(&tables, &noreturn)?;
    }
    // A compiler-split part is followed into the function it belongs to,
    // as any jump is. Where that function's code, entered in its middle,
    // does not resolve (a dispatch whose bounds check ran before the part
    // was entered), the part is cut at its exits instead: they continue in
    // that function, and the part's own code is then all there is to show.
    let unresolved = graph
        .warnings
        .iter()
        .any(|warning| warning.starts_with("unresolved indirect branch at "));
    let exits = if unresolved {
        fragment_exits(image, &graph, isa)
    } else {
        Vec::new()
    };
    if !exits.is_empty() {
        noreturn.extend(exits);
        (graph, omitted_non_relaxed) = analyze(&tables, &noreturn)?;
    }
    if reentry_image.is_some()
        && tables
            .iter()
            .any(|table| !table.evidence.reentry_guards.is_empty())
    {
        // Later passes can remove predecessors. Revalidate and save only
        // the re-entry proofs observed on the final published graph.
        loop {
            let count = tables.len();
            tables.retain_mut(|table| {
                let Some(guards) =
                    verified_dispatch(&graph, table, true, omitted_non_relaxed, reentry_image)
                else {
                    return false;
                };
                table.evidence.reentry_guards = guards;
                true
            });
            if count == tables.len() {
                break;
            }
            (graph, omitted_non_relaxed) = analyze(&tables, &noreturn)?;
        }
        for record in graph
            .blocks
            .iter_mut()
            .filter_map(|block| block.instructions.last_mut())
        {
            if let Some(table) = tables
                .iter()
                .find(|table| table.jump_address == record.address)
                && let Some(evidence) = &mut record.jump_table
            {
                evidence
                    .reentry_guards
                    .clone_from(&table.evidence.reentry_guards);
            }
        }
    }
    // Last, on the graph that is returned: the checks above read the
    // warnings of the graphs they verify.
    if let Some(warning) = proposals.warning() {
        push_warning(&mut graph.warnings, warning);
    }
    // A path cut where it leaves the function is a gap of the graph: what
    // runs after the call, if anything does, is not in it.
    if noreturn
        .values()
        .any(|evidence| evidence.starts_with(FUNCTION_END_WARNING_PREFIX))
    {
        graph.status = AnalysisStatus::Partial;
    }
    Ok(graph)
}

/// Calls of `graph` that still fall through, where the image's own tables
/// say the bytes after the call are not this function's: with the evidence
/// as the text of the warning the refined graph carries. Nothing proves
/// that such a callee does not return, so the warning says both things the
/// bytes allow: the call does not return there, or control continues
/// outside this function. Either way the code after it is not presented as
/// this function's (issue #24).
///
/// The evidence, in this order:
/// - no executable byte is mapped after the call;
/// - a table declares a function start there, or after alignment padding
///   (a symbol, an unwind row, Go's function table);
/// - the range a table declares around the call (a symbol's size, an
///   unwind row's range) ends with the call;
/// - the address after the call, or after alignment padding, is one this
///   function itself calls, other than by that very call.
///
/// A trap after the call is left to the traversal, which shows it.
fn function_end_calls(
    image: &Image,
    graph: &FunctionGraph,
    isa: InstructionSet,
) -> Vec<(u64, String)> {
    let extents = image.function_extents();
    let cover = image.unwind_cover();
    let mut found = Vec::new();
    for record in graph.blocks.iter().flat_map(|block| &block.instructions) {
        if !matches!(record.flow.as_str(), "call" | "indirect_call") || record.successors.is_empty()
        {
            continue;
        }
        let address = record.address;
        let Some(next) = address.checked_add(u64::from(record.size)) else {
            continue;
        };
        let declared = |start: u64| extents.contains_key(&start);
        let evidence = match after_call(image, isa, next, &declared) {
            Some(AfterCall::Trap(_)) => continue,
            Some(AfterCall::NotExecutable) => {
                Some(format!("no executable byte follows it at 0x{next:x}"))
            }
            Some(AfterCall::DeclaredStart(start)) => Some(format!(
                "a declared function starts at 0x{start:x}, after it"
            )),
            None => None,
        }
        .or_else(|| {
            let (&start, &end) = extents.range(..=address).next_back()?;
            let end = end.filter(|&end| address < end && end <= next)?;
            Some(format!(
                "the range 0x{start:x}..0x{end:x} that a table of the image declares ends with it"
            ))
        })
        .or_else(|| {
            let (start, end) = cover?.range(address)?;
            (end <= next).then(|| format!("the unwind row 0x{start:x}..0x{end:x} ends with it"))
        })
        .or_else(|| {
            let own = direct_record_target(isa, record);
            let called = |start: u64| {
                start != graph.entry && Some(start) != own && graph.call_targets.contains(&start)
            };
            match after_call(image, isa, next, &called)? {
                AfterCall::DeclaredStart(start) => Some(format!(
                    "this function calls 0x{start:x}, which starts after it"
                )),
                _ => None,
            }
        });
        if let Some(evidence) = evidence {
            found.push((
                address,
                format!(
                    "{FUNCTION_END_WARNING_PREFIX}call at 0x{address:x}: {evidence}; the call does not return here, or control continues outside this function"
                ),
            ));
        }
    }
    found
}

/// Prefix of the warning naming a jump by which a compiler-split part of a
/// function continues in the function whose frame it runs in.
pub const FRAGMENT_EXIT_WARNING_PREFIX: &str = "fragment exit: ";

/// The direct jumps of a graph whose entry starts a compiler-split part of
/// another function (an unwind row whose frame description already holds
/// that function's frame at its first instruction, see
/// [`crate::unwind_fragments`]) to an address outside the range the row
/// covers: by them the part continues in the function it belongs to, in
/// that function's frame. The graph does not follow them; the decompiler
/// shows each as that continuation.
fn fragment_exits(image: &Image, graph: &FunctionGraph, isa: InstructionSet) -> Vec<(u64, String)> {
    if isa != InstructionSet::X86 {
        return Vec::new();
    }
    let Some(&end) = image.unwind_facts().fragments.get(&graph.entry) else {
        return Vec::new();
    };
    let own = graph.entry..end;
    let mut found = Vec::new();
    for record in graph.blocks.iter().flat_map(|block| &block.instructions) {
        let [target] = record.successors[..] else {
            continue;
        };
        if record.flow != "branch"
            || own.contains(&target)
            || !image.is_executable_code_address(target)
            || direct_record_target(isa, record) != Some(target)
        {
            continue;
        }
        found.push((
            record.address,
            format!(
                "{FRAGMENT_EXIT_WARNING_PREFIX}jump at 0x{:x} to 0x{target:x} leaves the part 0x{:x}..0x{end:x}, whose unwind row describes a frame entered elsewhere",
                record.address, graph.entry
            ),
        ));
    }
    found
}

/// Unconditional direct jumps of an x86-64 graph to the start of another
/// function the image declares (an exception-directory row, a symbol, an
/// unwind index row), with the evidence as the warning text. Such a jump
/// leaves the function: the target's code belongs to the declared function.
/// From a PE leaf function, a padded and aligned target is inferred to be
/// another leaf function's start, and so is the target of a function whose
/// first instruction jumps below its entry (the warning says so). A target
/// that the graph also reaches by a conditional branch or by
/// falling through, from outside the target's own range, is not taken: a
/// separated cold part of this function is entered that way. Whether the
/// jump is a tail call, with the stack as at entry, is for the decompiler
/// to show; it leaves the jump unrecovered otherwise.
fn tail_jumps(
    image: &Image,
    graph: &FunctionGraph,
    isa: InstructionSet,
    aarch64_tail_jumps: bool,
) -> Vec<(u64, String)> {
    let enabled = match isa {
        InstructionSet::X86 => true,
        InstructionSet::Aarch64 => aarch64_tail_jumps,
        _ => false,
    };
    if !enabled {
        return Vec::new();
    }
    select_tail_jumps(
        graph,
        image.function_extents(),
        image.info.format == "pe",
        |address| image.read_code(address, 1).ok(),
        isa,
    )
}

/// `tail_jumps` over the image's declared extents and a byte reader.
fn select_tail_jumps(
    graph: &FunctionGraph,
    extents: &BTreeMap<u64, Option<u64>>,
    pe: bool,
    read: impl Fn(u64) -> Option<Vec<u8>>,
    isa: InstructionSet,
) -> Vec<(u64, String)> {
    let range_of = |start: u64| {
        let end = extents
            .get(&start)
            .copied()
            .flatten()
            .or_else(|| {
                extents
                    .range(start.saturating_add(1)..)
                    .next()
                    .map(|(&next, _)| next)
            })
            .unwrap_or(u64::MAX);
        start..end
    };
    let own = range_of(graph.entry);
    // A PE leaf function has no exception-directory row. When this
    // function has none either, a jump target that starts 16-byte aligned
    // right after int3 padding is taken as another leaf function's start:
    // MSVC pads between functions with int3 and aligns them so.
    let pe_leaf = pe && !extents.contains_key(&graph.entry);
    let padded_start = |target: u64| {
        target.is_multiple_of(16)
            && target
                .checked_sub(1)
                .and_then(&read)
                .is_some_and(|bytes| bytes.first() == Some(&0xcc))
    };
    let records = || graph.blocks.iter().flat_map(|block| &block.instructions);
    // Only a jump that leaves with the stack pointer as at entry returns
    // to this function's caller from wherever it goes. A jump with this
    // function's frame still allocated continues this function: a
    // separated cold part (a GCC `.cold` block, an MSVC chained unwind
    // fragment) has an unwind row of its own, and it is followed.
    let mut offsets = None;
    let mut found = Vec::new();
    for record in records() {
        let [target] = record.successors[..] else {
            continue;
        };
        let declared = extents.contains_key(&target);
        // A function whose first instruction jumps below its entry is a
        // jump thunk: its body is elsewhere, in another function.
        let thunk = record.address == graph.entry && target < graph.entry;
        if record.flow != "branch"
            || target == graph.entry
            || own.contains(&target)
            || !(declared
                || thunk
                || (isa == InstructionSet::X86 && pe_leaf && padded_start(target)))
            || offsets
                .get_or_insert_with(|| match isa {
                    InstructionSet::X86 => x86_stack_offsets(graph),
                    InstructionSet::Aarch64 => aarch64_stack_offsets(graph),
                    _ => BTreeMap::new(),
                })
                .get(&record.address)
                != Some(&0)
            || direct_record_target(isa, record) != Some(target)
        {
            continue;
        }
        let range = range_of(target);
        let entered_otherwise = records().any(|other| {
            other.flow != "branch"
                && !range.contains(&other.address)
                && other.successors.contains(&target)
        });
        if !entered_otherwise {
            let evidence = if declared {
                "a function start the image declares"
            } else if thunk {
                "inferred: the function's first instruction jumps below its entry"
            } else {
                "inferred: from a PE leaf function to a 16-byte aligned start after int3 padding"
            };
            found.push((
                record.address,
                format!(
                    "{TAIL_JUMP_WARNING_PREFIX}jump at 0x{:x} to 0x{target:x}, {evidence}",
                    record.address
                ),
            ));
        }
    }
    found
}

/// Most times one block is visited when following the stack pointer, past
/// the first: each block's state can only lose known values, and it has
/// 16 of them.
const MAX_STACK_REVISITS: usize = 16;

/// The x86-64 stack pointer before each instruction of `graph` that every
/// path reaches with one known value, as an offset from its value at
/// entry. Each 64-bit general register that holds the entry stack pointer
/// plus a constant is followed through pushes, pops, constant additions
/// and subtractions, register copies, `lea r, [base + d]` and `leave`
/// (MSVC restores it with `lea r11, [rsp + d]; mov rsp, r11`, GCC with
/// `leave`); a call returns with the stack pointer unchanged and keeps
/// only the registers both x86-64 conventions preserve. Any other write
/// makes a register unknown, and so do paths that disagree.
fn x86_stack_offsets(graph: &FunctionGraph) -> BTreeMap<u64, i64> {
    use iced_x86::{InstructionInfoFactory, OpAccess, Register};
    type State = [Option<i64>; 16];
    const SP: usize = 4;
    const BP: usize = 5;
    // rbx, rbp, r12-r15: preserved by both the SysV and Microsoft x64 calls.
    const PRESERVED: [usize; 6] = [3, 5, 12, 13, 14, 15];
    let gpr = |register: Register| register.is_gpr64().then(|| register.number());
    let index: BTreeMap<u64, usize> = graph
        .blocks
        .iter()
        .enumerate()
        .map(|(at, block)| (block.start, at))
        .collect();
    let Some(&first) = index.get(&graph.entry) else {
        return BTreeMap::new();
    };
    let mut entry_state: Vec<Option<State>> = vec![None; graph.blocks.len()];
    let mut start = [None; 16];
    start[SP] = Some(0);
    entry_state[first] = Some(start);
    let mut factory = InstructionInfoFactory::new();
    let mut offsets = BTreeMap::new();
    let mut queue = VecDeque::from([first]);
    let budget = graph
        .blocks
        .len()
        .saturating_mul(MAX_STACK_REVISITS + 1)
        .saturating_add(1);
    let mut visits = 0usize;
    while let Some(at) = queue.pop_front() {
        visits += 1;
        if visits > budget {
            // Not settled within the bound: claim nothing.
            return BTreeMap::new();
        }
        let Some(mut state) = entry_state[at] else {
            continue;
        };
        for record in &graph.blocks[at].instructions {
            match state[SP] {
                Some(offset) => offsets.insert(record.address, offset),
                None => offsets.remove(&record.address),
            };
            let mut buffer = [0; 15];
            let instruction = match record_bytes(record, &mut buffer) {
                Some(bytes) => {
                    Decoder::with_ip(64, bytes, record.address, DecoderOptions::NONE).decode()
                }
                None => iced_x86::Instruction::default(),
            };
            if instruction.is_invalid() {
                state = [None; 16];
                continue;
            }
            let operand = |at: u32| {
                (instruction.op_kind(at) == OpKind::Register)
                    .then(|| instruction.op_register(at))
                    .unwrap_or(Register::None)
            };
            let (to, from) = (gpr(operand(0)), gpr(operand(1)));
            let immediate = match instruction.op1_kind() {
                OpKind::Immediate8to64 | OpKind::Immediate32to64 => {
                    Some(instruction.immediate(1) as i64)
                }
                _ => None,
            };
            let before = state;
            // Every general register the instruction writes is unknown
            // unless a rule below says what it holds.
            let info = factory.info(&instruction);
            for used in info.used_registers() {
                if matches!(
                    used.access(),
                    OpAccess::Write
                        | OpAccess::CondWrite
                        | OpAccess::ReadWrite
                        | OpAccess::ReadCondWrite
                ) && let Some(number) = gpr(used.register().full_register())
                {
                    state[number] = None;
                }
            }
            match (instruction.mnemonic(), to, from, immediate) {
                (Mnemonic::Call, ..) => {
                    state = [None; 16];
                    state[SP] = before[SP];
                    for number in PRESERVED {
                        state[number] = before[number];
                    }
                }
                (Mnemonic::Leave, ..) => {
                    state[SP] = before[BP].and_then(|bp| bp.checked_add(8));
                }
                (Mnemonic::Add, Some(to), _, Some(value)) => {
                    state[to] = before[to].and_then(|old| old.checked_add(value));
                }
                (Mnemonic::Sub, Some(to), _, Some(value)) => {
                    state[to] = before[to].and_then(|old| old.checked_sub(value));
                }
                (Mnemonic::Mov, Some(to), Some(from), _) => state[to] = before[from],
                (Mnemonic::Lea, Some(to), ..) => {
                    let base = gpr(instruction.memory_base()).and_then(|base| before[base]);
                    state[to] = (instruction.memory_index() == Register::None)
                        .then_some(base)
                        .flatten()
                        .and_then(|base| {
                            base.checked_add(instruction.memory_displacement64() as i64)
                        });
                }
                (Mnemonic::Push | Mnemonic::Pop | Mnemonic::Pushfq | Mnemonic::Popfq, ..)
                    if to != Some(SP) =>
                {
                    let increment = i64::from(instruction.stack_pointer_increment());
                    state[SP] = before[SP].and_then(|sp| sp.checked_add(increment));
                }
                _ => {}
            }
        }
        for successor in &graph.blocks[at].successors {
            let Some(&next) = index.get(successor) else {
                continue;
            };
            let merged = match entry_state[next] {
                None => state,
                Some(old) => {
                    std::array::from_fn(|at| (old[at] == state[at]).then_some(old[at]).flatten())
                }
            };
            if entry_state[next] != Some(merged) {
                entry_state[next] = Some(merged);
                queue.push_back(next);
            }
        }
    }
    offsets
}

/// The AArch64 stack pointer offset before each instruction of `graph` that
/// every path reaches with one known value relative to entry `sp`.
fn aarch64_stack_offsets(graph: &FunctionGraph) -> BTreeMap<u64, i64> {
    type State = [Option<i64>; 32];
    const SP: usize = 31;
    let index: BTreeMap<u64, usize> = graph
        .blocks
        .iter()
        .enumerate()
        .map(|(at, block)| (block.start, at))
        .collect();
    let Some(&first) = index.get(&graph.entry) else {
        return BTreeMap::new();
    };
    let mut entry_state: Vec<Option<State>> = vec![None; graph.blocks.len()];
    let mut start = [None; 32];
    start[SP] = Some(0);
    entry_state[first] = Some(start);
    let mut offsets = BTreeMap::new();
    let mut queue = VecDeque::from([first]);
    let budget = graph
        .blocks
        .len()
        .saturating_mul(MAX_STACK_REVISITS + 1)
        .saturating_add(1);
    let mut visits = 0usize;
    while let Some(at) = queue.pop_front() {
        visits += 1;
        if visits > budget {
            return BTreeMap::new();
        }
        let Some(mut state) = entry_state[at] else {
            continue;
        };
        for record in &graph.blocks[at].instructions {
            match state[SP] {
                Some(offset) => offsets.insert(record.address, offset),
                None => offsets.remove(&record.address),
            };
            let mut buffer = [0; 15];
            let Some(bytes) = record_bytes(record, &mut buffer) else {
                state = [None; 32];
                continue;
            };
            let Ok(word_bytes): std::result::Result<[u8; 4], _> = bytes.try_into() else {
                state = [None; 32];
                continue;
            };
            let word = u32::from_le_bytes(word_bytes);
            let before = state;
            if matches!(record.flow.as_str(), "call" | "indirect_call") {
                state = [None; 32];
                state[SP] = before[SP];
                for reg in 19..=29 {
                    state[reg] = before[reg];
                }
                continue;
            }
            // Pure control transfers and hint instructions write no GPR or SP.
            if matches!(
                record.flow.as_str(),
                "branch" | "conditional_branch" | "return" | "indirect_branch"
            ) || (word & 0xffff_f000 == 0xd503_2000)
            {
                continue;
            }
            // ADD/SUB (immediate) 64-bit, S=0 (including `mov x29, sp` / `mov sp, x29`).
            if word & 0xff80_0000 == 0x9100_0000 || word & 0xff80_0000 == 0xd100_0000 {
                let rd = (word & 31) as usize;
                let rn = ((word >> 5) & 31) as usize;
                let imm12 = i64::from((word >> 10) & 0xfff);
                let imm = if (word >> 22) & 1 != 0 {
                    imm12 << 12
                } else {
                    imm12
                };
                state[rd] = if word & 0x4000_0000 != 0 {
                    before[rn].and_then(|v| v.checked_sub(imm))
                } else {
                    before[rn].and_then(|v| v.checked_add(imm))
                };
                continue;
            }
            // MOV Xd, Xm (`orr Xd, XZR, Xm`).
            if word & 0xffe0_ffe0 == 0xaa00_03e0 {
                let rd = (word & 31) as usize;
                let rm = ((word >> 16) & 31) as usize;
                if rd < SP {
                    state[rd] = if rm == SP { None } else { before[rm] };
                }
                continue;
            }
            // LDP/STP (integer V=0 and SIMD/FP V=1), all modes (non-temporal, post, signed, pre).
            if word & 0x3a00_0000 == 0x2800_0000 {
                let is_simd = word & (1 << 26) != 0;
                let load = word & (1 << 22) != 0;
                let mode = (word >> 23) & 3;
                let rn = ((word >> 5) & 31) as usize;
                let rt = (word & 31) as usize;
                let rt2 = ((word >> 10) & 31) as usize;
                if !is_simd && load {
                    if rt < SP {
                        state[rt] = None;
                    }
                    if rt2 < SP {
                        state[rt2] = None;
                    }
                }
                if mode == 1 || mode == 3 {
                    let opc = word >> 30;
                    let scale = if is_simd {
                        2 + opc
                    } else if opc == 1 && !load {
                        4
                    } else {
                        2 + (opc >> 1)
                    };
                    if scale <= 4 {
                        let imm7 = ((((word >> 15) & 0x7f) as i32) << 25) >> 25;
                        let delta = i64::from(imm7) << scale;
                        state[rn] = before[rn].and_then(|v| v.checked_add(delta));
                    } else {
                        state[rn] = None;
                    }
                }
                continue;
            }
            // LDR/STR immediate pre-index / post-index (integer V=0 and SIMD V=1).
            if word & 0x3b20_0400 == 0x3800_0400 {
                let is_simd = word & (1 << 26) != 0;
                let opc = (word >> 22) & 3;
                let rn = ((word >> 5) & 31) as usize;
                let rt = (word & 31) as usize;
                if !is_simd && opc != 0 && rt < SP {
                    state[rt] = None;
                }
                let imm9 = ((((word >> 12) & 0x1ff) as i32) << 23) >> 23;
                state[rn] = before[rn].and_then(|v| v.checked_add(i64::from(imm9)));
                continue;
            }
            // Unsigned-offset, unscaled, or register-offset stores (no writeback): no GPR written.
            let is_non_wb_store = (word & 0x3bc0_0000 == 0x3900_0000)
                || (word & 0x3be0_0c00 == 0x3800_0000)
                || (word & 0x3be0_0c00 == 0x3820_0800);
            if is_non_wb_store {
                continue;
            }
            // SIMD vector instructions with bit 26 set (except AdvSIMD post-index writeback)
            // do not write GPRs unless UMOV/SMOV/FMOV-to-GPR. Conservatively clear Rd < SP,
            // and clear SP only for instructions architecturally capable of writing SP.
            let rd = (word & 31) as usize;
            if rd < SP {
                state[rd] = None;
            } else {
                // 32-bit ADD/SUB immediate (`WSP`), ADD/SUB extended register,
                // logical immediate (`AND`/`ORR`/`EOR`), and MTE `ADDG`/`SUBG`
                // can all write `SP`/`WSP`.
                let writes_sp = matches!(word & 0x7fe0_0000, 0x0b20_0000 | 0x4b20_0000)
                    || matches!(word & 0x7f80_0000, 0x1100_0000 | 0x5100_0000)
                    || matches!(word & 0x7f80_0000, 0x1200_0000 | 0x3200_0000 | 0x5200_0000)
                    || matches!(word & 0xffc0_0000, 0x9180_0000 | 0xd180_0000);
                if writes_sp {
                    state[SP] = None;
                }
            }
            if word & 0x3f00_0000 == 0x0800_0000 {
                let rt2 = ((word >> 10) & 31) as usize;
                if rt2 < SP {
                    state[rt2] = None;
                }
            }
            if (word & 0xbfa0_0000 == 0x0c80_0000 || word & 0xbfa0_0000 == 0x0d80_0000)
                && ((word >> 5) & 31) as usize == SP
            {
                state[SP] = None;
            }
            // MTE STG/STZG/ST2G/STZ2G pre/post-index writeback updates Rn.
            if word & 0xff20_0400 == 0xd920_0400 {
                let rn = ((word >> 5) & 31) as usize;
                state[rn] = None;
            }
        }
        for successor in &graph.blocks[at].successors {
            let Some(&next) = index.get(successor) else {
                continue;
            };
            let merged = match entry_state[next] {
                None => state,
                Some(old) => {
                    std::array::from_fn(|at| (old[at] == state[at]).then_some(old[at]).flatten())
                }
            };
            if entry_state[next] != Some(merged) {
                entry_state[next] = Some(merged);
                queue.push_back(next);
            }
        }
    }
    offsets
}

/// Most times an unguarded table proposal is read again with fewer rows.
const MAX_UNGUARDED_RETRIES: usize = 3;

/// The unguarded table that ends at the jump of `table`, read again on the
/// graph its proposal gave, when the proved or bounded rows rule reads
/// fewer rows there (and at least two).
fn shorter_unguarded(
    image: &Image,
    candidate: &FunctionGraph,
    profile: AnalysisProfile,
    has_go_table: bool,
    unguarded_rows: crate::jump_table::UnguardedRows,
    table: Option<&crate::jump_table::Dispatch>,
    pe_unwind: PeUnwindRule,
    unoptimized_dispatch: bool,
) -> Option<crate::jump_table::Dispatch> {
    let table = table?;
    if !matches!(
        unguarded_rows,
        crate::jump_table::UnguardedRows::Proved
            | crate::jump_table::UnguardedRows::Bounded
            | crate::jump_table::UnguardedRows::Strict
    ) || table.evidence.default_address.is_some()
    {
        return None;
    }
    infer_dispatches(
        image,
        candidate,
        profile,
        has_go_table,
        unguarded_rows,
        pe_unwind,
        unoptimized_dispatch,
    )
    .into_iter()
    .find(|again| {
        again.jump_address == table.jump_address
            && again.evidence.default_address.is_none()
            && again.evidence.table_address == table.evidence.table_address
            && (2..table.evidence.entries.len()).contains(&again.evidence.entries.len())
    })
}

fn infer_dispatches(
    image: &Image,
    graph: &FunctionGraph,
    profile: AnalysisProfile,
    has_go_table: bool,
    unguarded_rows: crate::jump_table::UnguardedRows,
    pe_unwind: PeUnwindRule,
    unoptimized_dispatch: bool,
) -> Vec<crate::jump_table::Dispatch> {
    let extended = matches!(
        profile,
        AnalysisProfile::PreMachoCleanup
            | AnalysisProfile::Current
            | AnalysisProfile::PrePeFh4
            | AnalysisProfile::PrePeSwitchBounds
            | AnalysisProfile::PrePeRemappedSwitches
            | AnalysisProfile::PrePeDispatchReentry
    );
    let bounded_dispatch =
        has_go_table && (extended || matches!(profile, AnalysisProfile::PreExtendedDispatch));
    match (image.info.format.as_str(), image.info.architecture.as_str()) {
        ("elf" | "pe", "x86_64") => {
            use crate::jump_table::PeSwitchProfile;
            let pe_profile = match profile {
                AnalysisProfile::Current | AnalysisProfile::PrePeFh4 => PeSwitchProfile::Bounds,
                AnalysisProfile::PrePeSwitchBounds => PeSwitchProfile::Remapped,
                AnalysisProfile::PrePeRemappedSwitches => PeSwitchProfile::Reentry,
                _ => PeSwitchProfile::Original,
            };
            crate::jump_table::infer_all(
                image,
                graph,
                extended,
                pe_profile,
                unguarded_rows,
                pe_unwind,
                unoptimized_dispatch,
            )
        }
        ("elf" | "macho" | "pe", "aarch64") => {
            let mut tables = crate::aarch64_jump_table::infer_all(image, graph, bounded_dispatch);
            if bounded_dispatch {
                tables.extend(crate::aarch64_jump_table::infer_bounded_absolute(
                    image, graph, extended,
                ));
            }
            tables
        }
        ("elf", crate::riscv::RV64_ARCHITECTURE | crate::riscv::RV32_ARCHITECTURE) => {
            crate::riscv_jump_table::infer_all(image, graph)
        }
        _ => Vec::new(),
    }
}

/// Whether two recoveries describe the same dispatch: the same jump, guard,
/// default, table and destinations.
fn same_dispatch(a: &crate::jump_table::Dispatch, b: &crate::jump_table::Dispatch) -> bool {
    let (x, y) = (&a.evidence, &b.evidence);
    a.jump_address == b.jump_address
        && a.protected_start == b.protected_start
        && a.compare_address == b.compare_address
        && x.encoding == y.encoding
        && x.guard_address == y.guard_address
        && x.alternate_guard_address == y.alternate_guard_address
        && x.extra_guard_addresses == y.extra_guard_addresses
        && x.default_address == y.default_address
        && x.table_address == y.table_address
        && x.target_base == y.target_base
        && x.index_remap == y.index_remap
        && x.selector_proof == y.selector_proof
        && x.entries.len() == y.entries.len()
        && x.entries
            .iter()
            .zip(&y.entries)
            .all(|(p, q)| p.target_address == q.target_address && p.bytes == q.bytes)
}

fn record_bytes<'a>(record: &InstructionRecord, buffer: &'a mut [u8; 15]) -> Option<&'a [u8]> {
    let size = record.size as usize;
    if !(1..=buffer.len()).contains(&size) || record.bytes.byte_len() != size {
        return None;
    }
    let decoded = crate::ir::decode_hex_into(&record.bytes, buffer)?;
    (decoded == size).then_some(&buffer[..size])
}

pub(crate) fn direct_record_target(isa: InstructionSet, record: &InstructionRecord) -> Option<u64> {
    let mut buffer = [0; 15];
    let bytes = record_bytes(record, &mut buffer)?;
    InstructionDecoder::new(isa, bytes, record.address)
        .decode()
        .direct_target(record.address)
}

/// Calls in `graph` that evidence says do not return, with the evidence as
/// the text of the warning the refined graph carries.
fn noreturn_calls_by(
    image: &Image,
    graph: &FunctionGraph,
    isa: InstructionSet,
    target_evidence: &mut dyn FnMut(u64) -> Option<(String, bool)>,
) -> Vec<(u64, String, bool)> {
    let mut found = Vec::new();
    for block in &graph.blocks {
        for (index, record) in block.instructions.iter().enumerate() {
            if record.successors.is_empty() {
                continue;
            }
            let address = record.address;
            let evidence = match record.flow.as_str() {
                "call" => {
                    direct_record_target(isa, record).and_then(|target| {
                        if let Some(reason) = exiting_error_call(image, block, index, target, isa)
                        {
                            return Some((
                                format!(
                                    "{NORETURN_WARNING_PREFIX}call at 0x{address:x} to 0x{target:x}: {reason}"
                                ),
                                true,
                            ));
                        }
                        let (reason, needs_call_site) = target_evidence(target)?;
                        let evidence = if needs_call_site {
                            let next = address.checked_add(u64::from(record.size))?;
                            format!(
                                "{NORETURN_WARNING_PREFIX}call at 0x{address:x} to 0x{target:x}: {reason}, and {}",
                                dead_fallthrough(image, isa, next)?
                            )
                        } else {
                            format!(
                                "{NORETURN_WARNING_PREFIX}call at 0x{address:x} to 0x{target:x}: {reason}"
                            )
                        };
                        Some((evidence, !needs_call_site))
                    })
                }
                "indirect_call" => {
                    pe_import_calls::find_slot(isa, block, index).and_then(|slot| {
                        image.noreturn_slot_name(slot.slot_address).map(|name| {
                            (
                                format!(
                                    "{NORETURN_WARNING_PREFIX}call at 0x{address:x} through import slot 0x{:x}: {name} does not return",
                                    slot.slot_address
                                ),
                                true,
                            )
                        })
                    })
                }
                _ => None,
            };
            if let Some((evidence, strong)) = evidence {
                // A callee that throws or unwinds may be caught in the very
                // function that calls it, which then returns: such evidence
                // never stands for that function on its own. The evidence
                // is spelled with its warning prefix in one allocation.
                let strong =
                    strong && !raises_catchable(&evidence[NORETURN_WARNING_PREFIX.len()..]);
                found.push((address, evidence, strong));
            }
        }
    }
    found
}

fn noreturn_calls(
    image: &Image,
    graph: &FunctionGraph,
    isa: InstructionSet,
    depth: u32,
    rules: NoReturnRules,
) -> Vec<(u64, String)> {
    noreturn_calls_with_strength(image, graph, isa, depth, rules)
        .into_iter()
        .map(|(address, evidence, _)| (address, evidence))
        .collect()
}

/// [`noreturn_calls`], each with whether its evidence stands without the
/// call site: a noreturn name, an import stub of one, or a callee proof
/// that [`NoReturnProof::stands_alone`].
fn noreturn_calls_with_strength(
    image: &Image,
    graph: &FunctionGraph,
    isa: InstructionSet,
    depth: u32,
    rules: NoReturnRules,
) -> Vec<(u64, String, Strength)> {
    let mut found = Vec::new();
    for block in &graph.blocks {
        for (index, record) in block.instructions.iter().enumerate() {
            if record.successors.is_empty() {
                continue;
            }
            let address = record.address;
            let evidence = match record.flow.as_str() {
                "call" => {
                    direct_record_target(isa, record).and_then(|target| {
                        if let Some(reason) = exiting_error_call(image, block, index, target, isa)
                        {
                            return Some((
                                format!(
                                    "call at 0x{address:x} to 0x{target:x}: {reason}"
                                ),
                                true,
                            ));
                        }
                        if let Some((mut reason, needs_call_site)) =
                            noreturn_target(image, target, isa, depth, rules)
                        {
                            if needs_call_site {
                                let next = address.checked_add(u64::from(record.size))?;
                                reason =
                                    format!("{reason}, and {}", dead_fallthrough(image, isa, next)?);
                            }
                            return Some((
                                format!("call at 0x{address:x} to 0x{target:x}: {reason}"),
                                !needs_call_site,
                            ));
                        }
                        let (mut reason, needs_call_site) =
                            conditional_noreturn_call(image, block, index, target, isa, depth, rules)?;
                        if needs_call_site {
                            let next = address.checked_add(u64::from(record.size))?;
                            reason =
                                format!("{reason}, and {}", dead_fallthrough(image, isa, next)?);
                        }
                        Some((
                            format!("call at 0x{address:x} to 0x{target:x}: {reason}"),
                            !needs_call_site,
                        ))
                    })
                }
                "indirect_call" => pe_import_calls::find_slot(isa, block, index).and_then(|slot| {
                    if let Some(name) = image.noreturn_slot_name(slot.slot_address) {
                        return Some((
                            format!(
                                "call at 0x{address:x} through import slot 0x{:x}: {name} does not return",
                                slot.slot_address
                            ),
                            true,
                        ));
                    }
                    let local_target = image
                        .elf_relro_code_slots()
                        .get(&slot.slot_address)
                        .copied()
                        .or_else(|| image.local_plt_slot_target(slot.slot_address))?;
                    let (mut reason, needs_call_site) =
                        noreturn_target(image, local_target, isa, depth, rules)?;
                    if needs_call_site {
                        let next = address.checked_add(u64::from(record.size))?;
                        reason = format!("{reason}, and {}", dead_fallthrough(image, isa, next)?);
                    }
                    Some((
                        format!(
                            "call at 0x{address:x} through slot 0x{:x} to 0x{local_target:x}: {reason}",
                            slot.slot_address
                        ),
                        !needs_call_site,
                    ))
                }),
                _ => None,
            };
            if let Some((evidence, standalone)) = evidence {
                // A callee that throws or unwinds may be caught in the very
                // function that calls it, which then returns: such evidence
                // never stands for that function on its own.
                let catchable = raises_catchable(&evidence);
                found.push((
                    address,
                    format!("{NORETURN_WARNING_PREFIX}{evidence}"),
                    Strength {
                        standalone,
                        catchable,
                    },
                ));
            }
        }
    }
    found
}

/// How far the evidence that a call does not return goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Strength {
    /// The callee's own proof stands alone: no evidence at the call site
    /// was needed.
    standalone: bool,
    /// The evidence names a routine that raises something a handler may
    /// catch ([`raises_catchable`]).
    catchable: bool,
}

impl Strength {
    /// The archived reading: evidence grounds a proof only if it stands
    /// alone and raises nothing catchable.
    const fn strong(self) -> bool {
        self.standalone && !self.catchable
    }
}

/// Whether noreturn evidence names a routine that raises something a
/// handler may catch (a C++, Objective-C, SEH or Rust exception, an
/// unwind resumption, a Go panic) rather than one that ends the process.
fn raises_catchable(evidence: &str) -> bool {
    [
        "throw",
        "Unwind",
        "Raise",
        "rust",
        "panic",
        "bad_cast",
        "bad_typeid",
        "unexpected",
        "pure_virtual",
        "objc_exception",
        "Goexit",
    ]
    .iter()
    .any(|word| evidence.contains(word))
}

/// Why a call to `target` does not return, if evidence says so, and whether
/// that evidence also needs the call site to show that nothing continues
/// after the call (see [`NoReturnProof::call_free`]).
fn noreturn_target(
    image: &Image,
    target: u64,
    isa: InstructionSet,
    depth: u32,
    rules: NoReturnRules,
) -> Option<(String, bool)> {
    if let Some(named) = named_noreturn_target(image, target, isa) {
        return Some(named);
    }
    if depth == 0 {
        return None;
    }
    let resolved = stub_slot(image, target, isa)
        .and_then(|slot| image.local_plt_slot_target(slot))
        .filter(|&local| local != target)
        .unwrap_or(target);
    if resolved != target
        && let Some(name) = image.noreturn_names().entries.get(&resolved)
    {
        return Some((format!("{name} does not return"), false));
    }
    proves_no_return(image, resolved, isa, depth - 1, rules).map(|proof| {
        let reason = if !proof.call_free && proof.grounded && proof.trap_after_call {
            format!(
                "every path of the {} instructions reachable from it ends in a call that does not return or that a trap follows",
                proof.instructions
            )
        } else if !proof.call_free && proof.grounded {
            format!(
                "every path of the {} instructions reachable from it ends in a call that does not return",
                proof.instructions
            )
        } else {
            format!(
                "none of the {} instructions reachable from it returns",
                proof.instructions
            )
        };
        (reason, !proof.stands_alone())
    })
}

/// The evidence a well-known name gives that a call to `target` does not
/// return: the name of the function there, or of the import its stub jumps
/// to. It stands without the call site.
fn named_noreturn_target(
    image: &Image,
    target: u64,
    isa: InstructionSet,
) -> Option<(String, bool)> {
    if let Some(name) = image.noreturn_names().entries.get(&target) {
        return Some((format!("{name} does not return"), false));
    }
    import_stub(image, target, isa).map(|(slot, name)| (noreturn_import_reason(slot, &name), false))
}

/// The evidence a callee's proof gives, and whether it also needs the call
/// site to show that nothing continues after the call.
fn proof_evidence(proof: NoReturnProof) -> (String, bool) {
    let reason = if !proof.call_free && proof.grounded {
        format!(
            "every path of the {} instructions reachable from it ends in a call that does not return",
            proof.instructions
        )
    } else {
        format!(
            "none of the {} instructions reachable from it returns",
            proof.instructions
        )
    };
    (reason, !proof.stands_alone())
}

fn noreturn_import_reason(slot: u64, name: &str) -> String {
    format!("it is the import stub of slot 0x{slot:x}, and {name} does not return")
}

/// A traversal of a callee that found no path to a return.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct NoReturnProof {
    pub instructions: usize,
    /// The traversed code makes no call of any kind, so nothing it runs can
    /// hand control back to its caller.
    ///
    /// A callee that does make calls can have no return path and still
    /// resume its caller at the instruction after the call: it saves its
    /// return address and something it calls jumps there later. Go's
    /// `runtime.morestack` ends in `BL runtime.newstack; UNDEF` and
    /// `runtime.mcall` in an indirect call and a branch to a fatal error,
    /// yet every Go function continues after its call to `morestack` and
    /// `runtime.Gosched` continues after `mcall`. Such a proof therefore
    /// removes a fallthrough only where the call site itself shows that
    /// nothing was meant to run after the call.
    pub call_free: bool,
    /// Every path of the traversed code ends in a call whose own evidence
    /// stands without a call site (a noreturn name, an import stub of one,
    /// or a callee proof that stands alone), and the code holds no trap and
    /// no indirect transfer. What `call_free` guards against is a callee
    /// that ends in a trap after a call that does return (Go's
    /// `BL runtime.newstack; UNDEF`), where control comes back another
    /// way. Here no path ends in a trap: every path hands control to a
    /// function that itself never returns (GNU `xalloc_die`: `error`,
    /// then `abort`).
    pub grounded: bool,
    /// Under [`NoReturnRules::TrapAfterCall`], a path the proof grounds ends
    /// in a trap (or `int3` padding) right after a call.
    pub trap_after_call: bool,
}

/// Which evidence a noreturn proof accepts, by analysis profile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NoReturnRules {
    /// As archived profiles saved their graphs: a trap after a call
    /// grounds nothing (Go's `BL runtime.newstack; UNDEF` returns to its
    /// caller another way), and `int3` ends no path.
    Archived,
    /// The rules of sweep v146 (`AnalysisProfile::PreStrictTraps`), kept so
    /// its graphs keep their bytes: any instruction that ends a path as a
    /// trap right after a call grounds the proof, and a nested call that
    /// needs its call site's evidence counts as one that stands alone.
    TrapAfterCallV1,
    /// `AnalysisProfile::Current` for ELF x86-64 images without Go
    /// functions (sweep v148): a trap that never returns (`ud2`,
    /// `int 0x29`) or `int3` padding right after a call ends that path and
    /// grounds the proof as a call that does not return does. The compiler
    /// of the callee put it there because the call does not return: LLVM
    /// emits nothing after such a call, so the bytes that follow are the
    /// padding before the next function (Rust's `core::panicking` helpers end
    /// in `call panic_fmt`, then `int3` up to the next function), and C's
    /// `__builtin_trap` after it is a `ud2`. An `int3` inside the function's
    /// declared extent (`__builtin_debugtrap`, which resumes) and an
    /// `int n` (a system call or a handler that returns) end no path. A
    /// nested call whose callee raises something catchable still grounds
    /// the proof, one that needs its call site's evidence does not. Go
    /// images keep the archived rules: Go pads its functions with `int3`
    /// too, and its stack growth path calls `runtime.newstack`, which
    /// resumes the goroutine another way.
    TrapAfterCall,
}

impl NoReturnProof {
    /// Whether the proof removes a call's fallthrough without evidence at
    /// the call site.
    pub fn stands_alone(self) -> bool {
        self.call_free || self.grounded
    }
}

/// Evidence at a call site that the bytes after the call, at `next`, are not
/// a continuation of the calling function: no executable byte is there, or
/// a table of the image declares a function start there, or a trap is
/// there. Alignment padding (NOPs) before the start or the trap is skipped.
fn dead_fallthrough(image: &Image, isa: InstructionSet, next: u64) -> Option<String> {
    let extents = image.function_extents();
    let declared = |start: u64| extents.contains_key(&start);
    Some(match after_call(image, isa, next, &declared)? {
        AfterCall::NotExecutable => format!("no executable byte follows the call at 0x{next:x}"),
        AfterCall::DeclaredStart(start) => {
            format!("a declared function starts at 0x{start:x}, after the call")
        }
        AfterCall::Trap(trap) => format!("a trap follows the call at 0x{trap:x}"),
    })
}

/// What [`after_call`] found at the address after a call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AfterCall {
    /// No executable byte is mapped there.
    NotExecutable,
    /// A function start is there, or after alignment padding.
    DeclaredStart(u64),
    /// A trap is there, or after alignment padding.
    Trap(u64),
}

/// The bytes at `next`, the address after a call, when they are not a
/// continuation of the calling function (see [`dead_fallthrough`]).
/// `is_start` says which addresses start a function.
fn after_call(
    image: &Image,
    isa: InstructionSet,
    next: u64,
    is_start: &dyn Fn(u64) -> bool,
) -> Option<AfterCall> {
    /// Padding skipped: one alignment unit of either architecture.
    const MAX_PADDING: u64 = 16;
    if !image.is_executable_address(next) {
        return Some(AfterCall::NotExecutable);
    }
    let mut buffer = [0; MAX_PADDING as usize + 15];
    let bytes = image.read_code_into(next, &mut buffer).ok()?;
    let mut offset = 0_u64;
    while offset <= MAX_PADDING {
        let cursor = next.checked_add(offset)?;
        if is_start(cursor) {
            return Some(AfterCall::DeclaredStart(cursor));
        }
        let rest = bytes.get(offset as usize..)?;
        match isa {
            InstructionSet::X86 | InstructionSet::X86_32 => {
                let DecodedInstruction::X86(instruction) =
                    InstructionDecoder::new(isa, rest, cursor).decode()
                else {
                    return None;
                };
                match instruction.mnemonic() {
                    Mnemonic::Int3 | Mnemonic::Ud2 => {
                        return Some(AfterCall::Trap(cursor));
                    }
                    Mnemonic::Nop if instruction.len() != 0 => offset += instruction.len() as u64,
                    _ => return None,
                }
            }
            InstructionSet::Aarch64 => {
                let word = u32::from_le_bytes(rest.get(..4)?.try_into().ok()?);
                // UDF #imm16, or BRK #imm16.
                if word >> 16 == 0 || word & 0xffe0_001f == 0xd420_0000 {
                    return Some(AfterCall::Trap(cursor));
                }
                if word != 0xd503_201f {
                    return None;
                }
                offset += 4;
            }
            InstructionSet::Power(variant) => {
                let word = variant.word(rest.get(..4)?.try_into().ok()?);
                // `trap` (tw 31,0,0), as compilers emit for unreachable code.
                if word == 0x7fe0_0008 {
                    return Some(AfterCall::Trap(cursor));
                }
                // The TOC restore slot after a 64-bit call: nop, or
                // ld r2,24(r1) (ELFv2) or ld r2,40(r1) (ELFv1).
                if !matches!(word, 0x6000_0000 | 0xe841_0018 | 0xe841_0028) {
                    return None;
                }
                offset += 4;
            }
            InstructionSet::Arm32(_)
            | InstructionSet::MipsI
            | InstructionSet::R5900
            | InstructionSet::Cell(_)
            | InstructionSet::Riscv(_)
            | InstructionSet::Sparc(_)
            | InstructionSet::Avr
            | InstructionSet::Xtensa
            | InstructionSet::Mips(_) => {
                return None;
            }
        }
    }
    None
}

/// The import slot a stub at `target` jumps through, when that slot is
/// bound to a well-known noreturn name.
fn import_stub(image: &Image, target: u64, isa: InstructionSet) -> Option<(u64, String)> {
    let slot = stub_slot(image, target, isa)?;
    image
        .noreturn_stub_name(target, slot)
        .map(|name| (slot, name))
}

/// Why a call at `block.instructions[index]` to `target` does not return
/// when the callee is glibc's `error` or `error_at_line` (an ELF or Mach-O
/// import stub of that name) and the block sets the first argument, the
/// status, to a nonzero constant before the call: with a nonzero status
/// both call `exit` (glibc manual, "Error Messages"). x86-64 only.
fn exiting_error_call(
    image: &Image,
    block: &Block,
    index: usize,
    target: u64,
    isa: InstructionSet,
) -> Option<String> {
    use iced_x86::{InstructionInfoFactory, OpAccess, Register};
    if isa != InstructionSet::X86 || !matches!(image.info.format.as_str(), "elf" | "macho") {
        return None;
    }
    let slot = stub_slot(image, target, isa)?;
    let (name, _) = image.import_slots().get(&slot)?.name.as_ref()?;
    let name = name.split('@').next().unwrap_or(name);
    let name = name
        .strip_prefix('_')
        .filter(|_| image.info.format == "macho")
        .unwrap_or(name);
    if !matches!(name, "error" | "error_at_line") {
        return None;
    }
    let mut factory = InstructionInfoFactory::new();
    for record in block.instructions[..index].iter().rev() {
        if matches!(record.flow.as_str(), "call" | "indirect_call") {
            return None;
        }
        let mut buffer = [0; 15];
        let bytes = record_bytes(record, &mut buffer)?;
        let DecodedInstruction::X86(instruction) =
            InstructionDecoder::new(isa, bytes, record.address).decode()
        else {
            return None;
        };
        let writes_rdi = factory
            .info(&instruction)
            .used_registers()
            .iter()
            .any(|used| {
                used.register().full_register() == Register::RDI
                    && !matches!(
                        used.access(),
                        OpAccess::Read | OpAccess::CondRead | OpAccess::None
                    )
            });
        if !writes_rdi {
            continue;
        }
        let constant = (instruction.mnemonic() == Mnemonic::Mov
            && instruction.op0_kind() == OpKind::Register
            && matches!(instruction.op0_register(), Register::EDI | Register::RDI)
            && matches!(
                instruction.op1_kind(),
                OpKind::Immediate32 | OpKind::Immediate32to64 | OpKind::Immediate64
            ))
        .then(|| instruction.immediate(1) as u32)?;
        return (constant != 0).then(|| {
            format!("{name} with the nonzero status {constant} does not return (it calls exit)")
        });
    }
    None
}

/// The import slot the code at `address` jumps through, when its first
/// instructions are a PLT entry or an import stub of the image's
/// instruction set.
pub(crate) fn import_stub_slot(image: &Image, address: u64) -> Option<u64> {
    stub_slot(image, address, InstructionSet::for_image(image)?)
}

/// The import slot a stub at `target` jumps through.
fn stub_slot(image: &Image, target: u64, isa: InstructionSet) -> Option<u64> {
    if !image.is_executable_address(target) {
        return None;
    }
    let mut buffer = [0; 20];
    let bytes = image.read_code_into(target, &mut buffer).ok()?;
    let slot = match isa {
        InstructionSet::X86 => {
            let mut decoder = Decoder::with_ip(64, bytes, target, DecoderOptions::NONE);
            let mut instruction = decoder.decode();
            if instruction.code() == Code::Endbr64 {
                instruction = decoder.decode();
            }
            (instruction.code() == Code::Jmp_rm64
                && instruction.op0_kind() == OpKind::Memory
                && instruction.is_ip_rel_memory_operand())
            .then(|| instruction.ip_rel_memory_address())?
        }
        InstructionSet::Aarch64 => {
            let word = |index: usize| {
                bytes
                    .get(index * 4..index * 4 + 4)
                    .map(|raw| u32::from_le_bytes(raw.try_into().expect("four bytes")))
            };
            // An optional BTI landing pad, then ADRP x16 and LDR x17, [x16, #offset]
            // (an ELF PLT entry) or LDR x16, [x16, #offset] (a Mach-O
            // `__stubs` entry), or ADRP x17, ADD x17, x17, #offset and
            // LDR x16, [x17] (a Mach-O `__auth_stubs` entry).
            let first = usize::from(word(0)? & 0xffff_ff3f == 0xd503_241f);
            let (adrp, second) = (word(first)?, word(first + 1)?);
            let immediate = (((adrp >> 5) & 0x7ffff) << 2) | ((adrp >> 29) & 3);
            let pages = i64::from(((immediate << 11) as i32) >> 11);
            let pc = target.checked_add(first as u64 * 4)?;
            let page = (pc & !0xfff).checked_add_signed(pages << 12)?;
            let macho = image.info.format == "macho";
            if adrp & 0x9f00_001f == 0x9000_0010
                && (second & 0xffc0_03ff == 0xf940_0211
                    || (macho && second & 0xffc0_03ff == 0xf940_0210))
            {
                page.checked_add(u64::from((second >> 10) & 0xfff) * 8)?
            } else if macho
                && adrp & 0x9f00_001f == 0x9000_0011
                && second & 0xffc0_03ff == 0x9100_0231
                && word(first + 2)? == 0xf940_0230
            {
                page.checked_add(u64::from((second >> 10) & 0xfff))?
            } else {
                return None;
            }
        }
        _ => return None,
    };
    Some(slot)
}

fn noreturn_proof_key(isa: InstructionSet, depth: u32, rules: NoReturnRules) -> u32 {
    let depth = depth
        | u32::from(rules == NoReturnRules::TrapAfterCallV1) << 29
        | u32::from(rules == NoReturnRules::TrapAfterCall) << 28;
    if hybrid_scope::active() {
        depth | 1 << 31 | u32::from(isa == InstructionSet::X86) << 30
    } else {
        depth
    }
}

#[derive(Debug, Clone, Copy)]
struct KnownFlags {
    zf: bool,
    sf: bool,
    cf: bool,
    of: bool,
}

fn x86_gpr_index(reg: iced_x86::Register) -> Option<usize> {
    use iced_x86::Register;
    match reg.full_register() {
        Register::RAX => Some(0),
        Register::RCX => Some(1),
        Register::RDX => Some(2),
        Register::RBX => Some(3),
        Register::RSP => Some(4),
        Register::RBP => Some(5),
        Register::RSI => Some(6),
        Register::RDI => Some(7),
        Register::R8 => Some(8),
        Register::R9 => Some(9),
        Register::R10 => Some(10),
        Register::R11 => Some(11),
        Register::R12 => Some(12),
        Register::R13 => Some(13),
        Register::R14 => Some(14),
        Register::R15 => Some(15),
        _ => None,
    }
}

fn x86_gpr_width_bits(reg: iced_x86::Register) -> Option<u8> {
    use iced_x86::Register;
    if reg.is_gpr64() {
        Some(64)
    } else if reg.is_gpr32() {
        Some(32)
    } else if reg.is_gpr16() {
        Some(16)
    } else if reg.is_gpr8()
        && !matches!(
            reg,
            Register::AH | Register::CH | Register::DH | Register::BH
        )
    {
        Some(8)
    } else {
        None
    }
}

fn x86_mask_for_width(bits: u8) -> u64 {
    match bits {
        8 => 0xff,
        16 => 0xffff,
        32 => 0xffff_ffff,
        _ => u64::MAX,
    }
}

fn x86_read_gpr(state: &[Option<u64>; 16], reg: iced_x86::Register) -> Option<(u64, u8)> {
    let idx = x86_gpr_index(reg)?;
    let bits = x86_gpr_width_bits(reg)?;
    let val = state[idx]? & x86_mask_for_width(bits);
    Some((val, bits))
}

fn x86_sign_extend(val: u64, from_bits: u8) -> u64 {
    match from_bits {
        8 => (val as u8 as i8 as i64) as u64,
        16 => (val as u16 as i16 as i64) as u64,
        32 => (val as u32 as i32 as i64) as u64,
        _ => val,
    }
}

fn x86_compute_cmp_flags(a: u64, b: u64, bits: u8) -> KnownFlags {
    let mask = x86_mask_for_width(bits);
    let a = a & mask;
    let b = b & mask;
    let res = a.wrapping_sub(b) & mask;
    let sign_bit = 1_u64 << (bits - 1);
    let sa = (a & sign_bit) != 0;
    let sb = (b & sign_bit) != 0;
    let sr = (res & sign_bit) != 0;
    KnownFlags {
        zf: res == 0,
        sf: sr,
        cf: a < b,
        of: (sa != sb) && (sa != sr),
    }
}

fn x86_eval_condition(cc: iced_x86::ConditionCode, f: KnownFlags) -> Option<bool> {
    use iced_x86::ConditionCode;
    match cc {
        ConditionCode::e => Some(f.zf),
        ConditionCode::ne => Some(!f.zf),
        ConditionCode::b => Some(f.cf),
        ConditionCode::ae => Some(!f.cf),
        ConditionCode::be => Some(f.cf || f.zf),
        ConditionCode::a => Some(!f.cf && !f.zf),
        ConditionCode::s => Some(f.sf),
        ConditionCode::ns => Some(!f.sf),
        ConditionCode::l => Some(f.sf != f.of),
        ConditionCode::ge => Some(f.sf == f.of),
        ConditionCode::le => Some(f.zf || (f.sf != f.of)),
        ConditionCode::g => Some(!f.zf && (f.sf == f.of)),
        _ => None,
    }
}

fn x86_step_const_state(
    record: &InstructionRecord,
    instruction: &iced_x86::Instruction,
    factory: &mut iced_x86::InstructionInfoFactory,
    state: &mut [Option<u64>; 16],
    flags: &mut Option<KnownFlags>,
    windows_abi: bool,
) {
    use iced_x86::OpAccess;
    if matches!(record.flow.as_str(), "call" | "indirect_call") {
        // Clear caller-saved registers; preserve callee-saved registers.
        for idx in [0usize, 1, 2, 8, 9, 10, 11] {
            state[idx] = None;
        }
        if !windows_abi {
            state[6] = None; // RSI
            state[7] = None; // RDI
        }
        *flags = None;
        return;
    }
    if instruction.is_invalid() {
        *state = [None; 16];
        *flags = None;
        return;
    }
    match instruction.mnemonic() {
        Mnemonic::Xor | Mnemonic::Sub
            if instruction.op_count() == 2
                && instruction.op0_kind() == OpKind::Register
                && instruction.op1_kind() == OpKind::Register
                && instruction.op0_register() == instruction.op1_register() =>
        {
            if let (Some(idx), Some(bits)) = (
                x86_gpr_index(instruction.op0_register()),
                x86_gpr_width_bits(instruction.op0_register()),
            ) && matches!(bits, 32 | 64)
            {
                state[idx] = Some(0);
                *flags = Some(KnownFlags {
                    zf: true,
                    sf: false,
                    cf: false,
                    of: false,
                });
                return;
            }
        }
        Mnemonic::Mov
            if instruction.op_count() == 2 && instruction.op0_kind() == OpKind::Register =>
        {
            if let (Some(dst), Some(bits)) = (
                x86_gpr_index(instruction.op0_register()),
                x86_gpr_width_bits(instruction.op0_register()),
            ) && matches!(bits, 32 | 64)
            {
                match instruction.op1_kind() {
                    OpKind::Immediate8
                    | OpKind::Immediate16
                    | OpKind::Immediate32
                    | OpKind::Immediate64
                    | OpKind::Immediate8to16
                    | OpKind::Immediate8to32
                    | OpKind::Immediate8to64
                    | OpKind::Immediate32to64 => {
                        let imm = instruction.immediate(1);
                        state[dst] = Some(if bits == 32 { imm as u32 as u64 } else { imm });
                        return;
                    }
                    OpKind::Register => {
                        if let Some((val, src_bits)) =
                            x86_read_gpr(state, instruction.op1_register())
                            && src_bits == bits
                        {
                            state[dst] = Some(val);
                            return;
                        }
                        state[dst] = None;
                        return;
                    }
                    _ => {}
                }
            }
        }
        Mnemonic::Movzx
            if instruction.op_count() == 2
                && instruction.op0_kind() == OpKind::Register
                && instruction.op1_kind() == OpKind::Register =>
        {
            if let (Some(dst), Some(dst_bits)) = (
                x86_gpr_index(instruction.op0_register()),
                x86_gpr_width_bits(instruction.op0_register()),
            ) && matches!(dst_bits, 32 | 64)
            {
                state[dst] = x86_read_gpr(state, instruction.op1_register()).map(|(v, _)| v);
                return;
            }
        }
        Mnemonic::Movsx | Mnemonic::Movsxd
            if instruction.op_count() == 2
                && instruction.op0_kind() == OpKind::Register
                && instruction.op1_kind() == OpKind::Register =>
        {
            if let (Some(dst), Some(dst_bits)) = (
                x86_gpr_index(instruction.op0_register()),
                x86_gpr_width_bits(instruction.op0_register()),
            ) && matches!(dst_bits, 32 | 64)
            {
                state[dst] =
                    x86_read_gpr(state, instruction.op1_register()).map(|(v, src_bits)| {
                        let ext = x86_sign_extend(v, src_bits);
                        if dst_bits == 32 {
                            ext as u32 as u64
                        } else {
                            ext
                        }
                    });
                return;
            }
        }
        Mnemonic::Test
            if instruction.op_count() == 2 && instruction.op0_kind() == OpKind::Register =>
        {
            if let Some((a, bits)) = x86_read_gpr(state, instruction.op0_register()) {
                let b = match instruction.op1_kind() {
                    OpKind::Register => x86_read_gpr(state, instruction.op1_register())
                        .filter(|&(_, b_bits)| b_bits == bits)
                        .map(|(v, _)| v),
                    OpKind::Immediate8
                    | OpKind::Immediate16
                    | OpKind::Immediate32
                    | OpKind::Immediate8to16
                    | OpKind::Immediate8to32
                    | OpKind::Immediate8to64
                    | OpKind::Immediate32to64 => Some(instruction.immediate(1)),
                    _ => None,
                };
                if let Some(b) = b {
                    let mask = x86_mask_for_width(bits);
                    let res = (a & b) & mask;
                    let sign_bit = 1_u64 << (bits - 1);
                    *flags = Some(KnownFlags {
                        zf: res == 0,
                        sf: (res & sign_bit) != 0,
                        cf: false,
                        of: false,
                    });
                    return;
                }
            }
            *flags = None;
            return;
        }
        Mnemonic::Cmp
            if instruction.op_count() == 2 && instruction.op0_kind() == OpKind::Register =>
        {
            if let Some((a, bits)) = x86_read_gpr(state, instruction.op0_register()) {
                let b = match instruction.op1_kind() {
                    OpKind::Register => x86_read_gpr(state, instruction.op1_register())
                        .filter(|&(_, b_bits)| b_bits == bits)
                        .map(|(v, _)| v),
                    OpKind::Immediate8
                    | OpKind::Immediate16
                    | OpKind::Immediate32
                    | OpKind::Immediate8to16
                    | OpKind::Immediate8to32
                    | OpKind::Immediate8to64
                    | OpKind::Immediate32to64 => Some(instruction.immediate(1)),
                    _ => None,
                };
                if let Some(b) = b {
                    *flags = Some(x86_compute_cmp_flags(a, b, bits));
                    return;
                }
            }
            *flags = None;
            return;
        }
        _ => {}
    }
    if instruction.rflags_modified() != 0 {
        *flags = None;
    }
    for used in factory.info(instruction).used_registers() {
        if !matches!(
            used.access(),
            OpAccess::Read | OpAccess::CondRead | OpAccess::None
        ) && let Some(idx) = x86_gpr_index(used.register())
        {
            state[idx] = None;
        }
    }
}

/// Extract known constant integer argument register values at a direct call site.
fn call_site_const_args(
    image: &Image,
    isa: InstructionSet,
    block: &Block,
    index: usize,
) -> Option<([Option<u64>; 16], crate::image::ConstArgKey)> {
    if isa != InstructionSet::X86 {
        return None;
    }
    let windows_abi = image.info.format == "pe";
    let mut state = [None; 16];
    let mut flags = None;
    let mut factory = iced_x86::InstructionInfoFactory::new();
    for record in &block.instructions[..index] {
        if matches!(record.flow.as_str(), "call" | "indirect_call") {
            x86_step_const_state(
                record,
                &iced_x86::Instruction::default(),
                &mut factory,
                &mut state,
                &mut flags,
                windows_abi,
            );
            continue;
        }
        let mut buffer = [0; 15];
        let Some(bytes) = record_bytes(record, &mut buffer) else {
            state = [None; 16];
            flags = None;
            continue;
        };
        let DecodedInstruction::X86(instruction) =
            InstructionDecoder::new(isa, bytes, record.address).decode()
        else {
            state = [None; 16];
            flags = None;
            continue;
        };
        x86_step_const_state(
            record,
            &instruction,
            &mut factory,
            &mut state,
            &mut flags,
            windows_abi,
        );
    }
    let arg_indices: &[usize] = if windows_abi {
        &[1, 2, 8, 9] // RCX, RDX, R8, R9
    } else {
        &[7, 6, 2, 1, 8, 9] // RDI, RSI, RDX, RCX, R8, R9
    };
    let mut arg_state = [None; 16];
    let mut arg_key: crate::image::ConstArgKey = [None; 6];
    let mut any = false;
    for (slot, &idx) in arg_indices.iter().enumerate() {
        arg_state[idx] = state[idx];
        arg_key[slot] = state[idx];
        if state[idx].is_some() {
            any = true;
        }
    }
    any.then_some((arg_state, arg_key))
}

/// Forward constant-value reachability over an x86-64 proof graph, pruning
/// conditional branches whose condition is statically decided by known GPR
/// constants. Returns `(reachable_blocks, pruned_any_edge, active_edges_closed)`.
fn x86_pruned_reachability(
    graph: &FunctionGraph,
    initial_state: [Option<u64>; 16],
    windows_abi: bool,
) -> (Vec<bool>, bool, bool) {
    let n = graph.blocks.len();
    if n == 0 {
        return (Vec::new(), false, false);
    }
    let Ok(entry_idx) = graph
        .blocks
        .binary_search_by_key(&graph.entry, |block| block.start)
    else {
        return (vec![true; n], false, false);
    };
    let mut states: Vec<Option<[Option<u64>; 16]>> = vec![None; n];
    let mut queue = VecDeque::with_capacity(n.min(64));
    let mut in_queue = vec![false; n];
    let mut pruned_any = false;
    let mut active_edges_closed = true;
    states[entry_idx] = Some(initial_state);
    queue.push_back(entry_idx);
    in_queue[entry_idx] = true;
    let mut factory = iced_x86::InstructionInfoFactory::new();
    let max_visits = n.saturating_mul(16).max(64);
    let mut visits = 0usize;
    while let Some(block_idx) = queue.pop_front() {
        in_queue[block_idx] = false;
        visits += 1;
        if visits > max_visits {
            return (vec![true; n], false, false);
        }
        let Some(mut state) = states[block_idx] else {
            continue;
        };
        let block = &graph.blocks[block_idx];
        let mut flags = None;
        let mut decided_successor: Option<u64> = None;
        for (i, record) in block.instructions.iter().enumerate() {
            let is_last = i + 1 == block.instructions.len();
            if is_last && record.flow == "conditional_branch" {
                if let Some(known_flags) = flags {
                    let mut buffer = [0; 15];
                    if let Some(bytes) = record_bytes(record, &mut buffer)
                        && let DecodedInstruction::X86(insn) =
                            InstructionDecoder::new(InstructionSet::X86, bytes, record.address)
                                .decode()
                        && let Some(taken) = x86_eval_condition(insn.condition_code(), known_flags)
                    {
                        let chosen = if taken {
                            Some(insn.near_branch_target())
                        } else {
                            record.address.checked_add(u64::from(record.size))
                        };
                        if let Some(addr) = chosen
                            && block.successors.contains(&addr)
                        {
                            decided_successor = Some(addr);
                            if block.successors.len() > 1 {
                                pruned_any = true;
                            }
                        }
                    }
                }
                break;
            }
            if matches!(record.flow.as_str(), "call" | "indirect_call") {
                x86_step_const_state(
                    record,
                    &iced_x86::Instruction::default(),
                    &mut factory,
                    &mut state,
                    &mut flags,
                    windows_abi,
                );
                continue;
            }
            let mut buffer = [0; 15];
            let Some(bytes) = record_bytes(record, &mut buffer) else {
                state = [None; 16];
                flags = None;
                continue;
            };
            let DecodedInstruction::X86(instruction) =
                InstructionDecoder::new(InstructionSet::X86, bytes, record.address).decode()
            else {
                state = [None; 16];
                flags = None;
                continue;
            };
            x86_step_const_state(
                record,
                &instruction,
                &mut factory,
                &mut state,
                &mut flags,
                windows_abi,
            );
        }
        let succ_iter = block
            .successors
            .iter()
            .copied()
            .filter(|&succ| decided_successor.is_none_or(|chosen| chosen == succ));
        for succ in succ_iter {
            let Ok(succ_idx) = graph.blocks.binary_search_by_key(&succ, |b| b.start) else {
                active_edges_closed = false;
                continue;
            };
            let changed = match &mut states[succ_idx] {
                None => {
                    states[succ_idx] = Some(state);
                    true
                }
                Some(existing) => {
                    let mut updated = false;
                    for (slot, &incoming) in existing.iter_mut().zip(&state) {
                        if *slot != incoming && slot.is_some() {
                            *slot = None;
                            updated = true;
                        }
                    }
                    updated
                }
            };
            if changed && !in_queue[succ_idx] {
                in_queue[succ_idx] = true;
                queue.push_back(succ_idx);
            }
        }
    }
    let reachable = states.iter().map(Option::is_some).collect();
    (reachable, pruned_any, active_edges_closed)
}

/// Whether the instruction of `graph` at `address` is a trap that never
/// returns ([`is_true_noreturn_trap`]): `brk` or `udf` on AArch64, `ud2` on
/// x86-64.
pub(crate) fn is_noreturn_trap_at(
    graph: &FunctionGraph,
    isa: InstructionSet,
    address: u64,
) -> bool {
    instruction_at(graph, address).is_some_and(|record| is_true_noreturn_trap(isa, record))
}

/// The instruction of `graph` at `address`: found by its block's start in
/// the ordered blocks, else by a scan of every block (overlapping blocks of
/// a graph that warns about them, and the detached cleanup blocks).
pub(crate) fn instruction_at(graph: &FunctionGraph, address: u64) -> Option<&InstructionRecord> {
    let in_blocks = graph
        .blocks
        .partition_point(|block| block.start <= address)
        .checked_sub(1)
        .and_then(|index| graph.blocks.get(index))
        .and_then(|block| {
            block
                .instructions
                .binary_search_by_key(&address, |record| record.address)
                .ok()
                .map(|at| &block.instructions[at])
        });
    in_blocks.or_else(|| {
        graph
            .all_blocks()
            .flat_map(|block| block.instructions.iter())
            .find(|record| record.address == address)
    })
}

/// The noreturn rules of `profile` for an image of `format` and
/// `architecture`; `has_go` says whether it holds Go functions, and is asked
/// only for an ELF x86-64 image under a trap profile.
fn noreturn_rules(
    profile: AnalysisProfile,
    format: &str,
    architecture: &str,
    has_go: impl FnOnce() -> bool,
) -> NoReturnRules {
    let trap_profile = matches!(
        profile,
        AnalysisProfile::Current | AnalysisProfile::PreStrictTraps
    );
    if !trap_profile || format != "elf" || architecture != "x86_64" || has_go() {
        return NoReturnRules::Archived;
    }
    if matches!(profile, AnalysisProfile::Current) {
        NoReturnRules::TrapAfterCall
    } else {
        NoReturnRules::TrapAfterCallV1
    }
}

/// The ends of the calls of `blocks`: where a trap right after a call sits.
fn call_ends<'a>(blocks: impl Iterator<Item = &'a Block>) -> crate::fast_hash::FastHashSet<u64> {
    blocks
        .flat_map(|block| block.instructions.iter())
        .filter(|record| matches!(record.flow.as_str(), "call" | "indirect_call"))
        .filter_map(|record| record.address.checked_add(u64::from(record.size)))
        .collect()
}

/// Whether the `int3` at `address` pads between functions rather than sits
/// in one: the function the image declares before it ends at or before
/// `address`, or, where no end is declared, only `int3` bytes run from it to
/// the next declared function start. An `int3` inside a declared extent is
/// a breakpoint the code resumes after (`__builtin_debugtrap`).
fn is_int3_padding(image: &Image, address: u64) -> bool {
    /// The longest run of padding read: a few alignment units.
    const MAX_PADDING: u64 = 64;
    let extents = image.function_extents();
    if let Some((_, &Some(end))) = extents.range(..=address).next_back() {
        return address >= end;
    }
    let Some((&next, _)) = extents.range(address.saturating_add(1)..).next() else {
        return false;
    };
    let length = next - address;
    length <= MAX_PADDING
        && image
            .read_code(address, length as usize)
            .is_ok_and(|bytes| {
                bytes.len() as u64 == length && bytes.iter().all(|&byte| byte == 0xcc)
            })
}

/// Whether an AArch64 trap never returns, under the strict trap check of
/// callee summaries (`callee_effects::SummaryMode::TrapCheckedStrict`): any
/// `brk #imm16` (LLVM's `brk #1`, GCC's `brk #1000`, the checks' own
/// immediates) or `udf #imm16`, as [`dead_fallthrough`] reads them.
pub(crate) fn is_aarch64_noreturn_trap(record: &InstructionRecord) -> bool {
    let Ok(bytes) = record.bytes.as_slice().try_into() else {
        return false;
    };
    let word = u32::from_le_bytes(bytes);
    word >> 16 == 0 || word & 0xffe0_001f == 0xd420_0000
}

/// Whether an x86-64 trap never returns (`ud2` or `int 0x29` fast-fail).
/// `int3` inside a body (`__builtin_debugtrap`), `int 0x80`, and `syscall`
/// may resume and are excluded.
pub(crate) fn is_x86_noreturn_trap(record: &InstructionRecord) -> bool {
    matches!(record.bytes.as_slice(), [0x0f, 0x0b] | [0xcd, 0x29])
}

fn is_true_noreturn_trap(isa: InstructionSet, record: &InstructionRecord) -> bool {
    match isa {
        InstructionSet::X86 | InstructionSet::X86_32 => {
            matches!(record.bytes.as_slice(), [0x0f, 0x0b] | [0xcd, 0x29])
        }
        InstructionSet::Aarch64 => {
            record.bytes.as_slice() == [0x20, 0, 0x20, 0xd4]
                || record.bytes.as_slice().ends_with(&[0, 0])
        }
        InstructionSet::Arm32(_)
        | InstructionSet::MipsI
        | InstructionSet::R5900
        | InstructionSet::Cell(_)
        | InstructionSet::Sparc(_)
        | InstructionSet::Avr
        | InstructionSet::Mips(_) => false,
        InstructionSet::Xtensa => matches!(record.bytes.as_slice(), [0, 0, 0] | [0x6d, 0xf0]),
        InstructionSet::Riscv(_) => {
            matches!(record.bytes.as_slice(), [0, 0] | [0x73, 0x10, 0, 0xc0])
        }
        InstructionSet::Power(_) => matches!(
            record.bytes.as_slice(),
            [0x7f, 0xe0, 0, 8] | [8, 0, 0xe0, 0x7f]
        ),
    }
}

/// Try proving a direct call does not return given constant integer arguments
/// set at the call site. Runs only when the callee was already observed as a
/// conditional-noreturn candidate (zero extra traversals on ordinary callees).
fn conditional_noreturn_call(
    image: &Image,
    block: &Block,
    index: usize,
    target: u64,
    isa: InstructionSet,
    depth: u32,
    rules: NoReturnRules,
) -> Option<(String, bool)> {
    if depth == 0 || isa != InstructionSet::X86 {
        return None;
    }
    let resolved = stub_slot(image, target, isa)
        .and_then(|slot| image.local_plt_slot_target(slot))
        .filter(|&local| local != target)
        .unwrap_or(target);
    let sub_depth = depth - 1;
    let key = noreturn_proof_key(isa, sub_depth, rules);
    if !image.noreturn_conditional_candidate(resolved, key) {
        return None;
    }
    let (arg_state, arg_key) = call_site_const_args(image, isa, block, index)?;
    let proof = if let Some(cached) = image.noreturn_arg_proof(resolved, key, arg_key) {
        cached
    } else {
        let (computed, _) =
            proves_no_return_inner(image, resolved, isa, sub_depth, Some(arg_state), rules);
        image.record_noreturn_arg_proof(resolved, key, arg_key, computed);
        computed
    }?;
    let reason = if !proof.call_free && proof.grounded && proof.trap_after_call {
        format!(
            "with constant argument(s), every reachable path of the {} instructions ends in a call that does not return or that a trap follows",
            proof.instructions
        )
    } else if !proof.call_free && proof.grounded {
        format!(
            "with constant argument(s), every reachable path of the {} instructions ends in a call that does not return",
            proof.instructions
        )
    } else {
        format!(
            "with constant argument(s), none of the {} reachable instructions returns",
            proof.instructions
        )
    };
    Some((reason, !proof.stands_alone()))
}

/// Traverse the function at `target` within small bounds and report its
/// instruction count when nothing reachable from it returns: every path ends
/// in a call that does not return or in an instruction that always faults.
/// `depth` is how many calls below `target` may be examined in turn. The
/// answer depends only on the image, `target` and `depth`, and is remembered
/// under all three: a traversal that could look less deep must not answer
/// for one that can look deeper, or graphs would depend on analysis order.
/// The recursion ends because every nested examination has a smaller depth.
fn proves_no_return(
    image: &Image,
    target: u64,
    isa: InstructionSet,
    depth: u32,
    rules: NoReturnRules,
) -> Option<NoReturnProof> {
    let key = noreturn_proof_key(isa, depth, rules);
    if let Some(known) = image.noreturn_proof(target, key) {
        return known;
    }
    let (proof, conditional_candidate) =
        proves_no_return_inner(image, target, isa, depth, None, rules);
    image.record_noreturn_proof_with_candidate(target, key, proof, conditional_candidate);
    proof
}

fn proves_no_return_inner(
    image: &Image,
    target: u64,
    isa: InstructionSet,
    depth: u32,
    initial_gprs: Option<[Option<u64>; 16]>,
    rules: NoReturnRules,
) -> (Option<NoReturnProof>, bool) {
    let mut conditional_candidate = false;
    let proof = (|| {
        if isa.arm_mode().is_some() || !isa.is_aligned(target) {
            return None;
        }
        // These private graphs are inspected only for bytes, flow and
        // edges. A published graph always uses the rendering traversal.
        let analyze = |noreturn: &BTreeMap<u64, String>| {
            analyze_seeded_with_text::<false, false>(
                image,
                target,
                &[],
                NORETURN_PROOF_LIMITS,
                isa,
                &[],
                noreturn,
                None,
                AnalysisProfile::Current,
                None,
            )
            .map(|(graph, _)| graph)
        };
        let mut graph = analyze(&BTreeMap::new()).ok()?;
        let strengths = noreturn_calls_with_strength(image, &graph, isa, depth, rules);
        let strong_calls: BTreeMap<u64, Strength> = strengths
            .iter()
            .map(|&(address, _, strength)| (address, strength))
            .collect();
        let noreturn: BTreeMap<u64, String> = strengths
            .into_iter()
            .map(|(address, evidence, _)| (address, evidence))
            .collect();
        if !noreturn.is_empty() {
            graph = analyze(&noreturn).ok()?;
        }
        let explained = graph.warnings.iter().all(|warning| {
            warning.starts_with(NORETURN_WARNING_PREFIX)
                || warning.starts_with("unresolved indirect call at")
                || warning.starts_with("interrupt or exception at")
        });
        if !explained || graph.instruction_count == 0 {
            return None;
        }
        let has_cond_branch = graph.blocks.iter().any(|block| {
            block
                .instructions
                .last()
                .is_some_and(|record| record.flow == "conditional_branch")
        });
        let has_noreturn_or_trap = !noreturn.is_empty()
            || graph.blocks.iter().any(|block| {
                block
                    .instructions
                    .iter()
                    .any(|record| record.flow == "trap" && is_true_noreturn_trap(isa, record))
            });
        let has_return = graph.blocks.iter().any(|block| {
            block
                .instructions
                .iter()
                .any(|record| record.flow == "return")
        });
        let (reachable, used_pruning, active_edges_closed) = if isa == InstructionSet::X86
            && (initial_gprs.is_some() || (has_cond_branch && has_noreturn_or_trap && has_return))
        {
            let windows_abi = image.info.format == "pe";
            x86_pruned_reachability(&graph, initial_gprs.unwrap_or([None; 16]), windows_abi)
        } else {
            (vec![true; graph.blocks.len()], false, true)
        };
        let mut reached_instructions = 0usize;
        let mut reached_noreturn_count = 0usize;
        let mut reached_all_strong = true;
        // Under `NoReturnRules::TrapAfterCall`: every reached nested call
        // stands alone, whatever it raises.
        let mut reached_all_standalone = true;
        let mut call_free = true;
        let mut has_trap = false;
        // Under the trap rules, a trap (or `int3` padding) right after a
        // call: the compiler placed it there because the call does not
        // return.
        let mut trap_after_call = false;
        // The ends of the calls, built once per proof (a few hundred
        // instructions at most): a trap may start a block of its own, so the
        // previous record in its block is not enough. The v146 rules take
        // every block; the strict rules only the reached ones, and only when
        // a reached block holds a trap.
        let call_ends: crate::fast_hash::FastHashSet<u64> = match rules {
            NoReturnRules::TrapAfterCallV1 => call_ends(graph.blocks.iter()),
            NoReturnRules::TrapAfterCall
                if graph.blocks.iter().enumerate().any(|(index, block)| {
                    reachable[index]
                        && block
                            .instructions
                            .iter()
                            .any(|record| record.flow == "trap")
                }) =>
            {
                call_ends(
                    graph
                        .blocks
                        .iter()
                        .enumerate()
                        .filter(|&(index, _)| reachable[index])
                        .map(|(_, block)| block),
                )
            }
            _ => crate::fast_hash::FastHashSet::default(),
        };
        let mut closed = active_edges_closed;
        for (block_idx, block) in graph.blocks.iter().enumerate() {
            if !reachable[block_idx] {
                continue;
            }
            reached_instructions += block.instructions.len();
            // When branch pruning was active, a pruned successor does not need
            // to be reached, but any successor still outside `graph.blocks`
            // (other than a pruned edge) means the traversal was incomplete.
            if !used_pruning
                && !block.successors.iter().all(|successor| {
                    graph
                        .blocks
                        .binary_search_by_key(successor, |b| b.start)
                        .is_ok()
                })
            {
                closed = false;
                break;
            }
            for record in &block.instructions {
                if let Some(&strength) = strong_calls.get(&record.address) {
                    reached_noreturn_count += 1;
                    reached_all_strong &= strength.strong();
                    reached_all_standalone &= strength.standalone;
                }
                match record.flow.as_str() {
                    "next" | "conditional_branch" | "branch" => {}
                    "call" | "indirect_call" => {
                        call_free = false;
                    }
                    "trap"
                        if rules == NoReturnRules::TrapAfterCallV1
                            && call_ends.contains(&record.address) =>
                    {
                        trap_after_call = true;
                    }
                    "trap"
                        if rules == NoReturnRules::TrapAfterCall
                            && call_ends.contains(&record.address)
                            && (is_true_noreturn_trap(isa, record)
                                || (record.bytes == "cc"
                                    && is_int3_padding(image, record.address))) =>
                    {
                        trap_after_call = true;
                    }
                    "trap" if is_true_noreturn_trap(isa, record) => {
                        has_trap = true;
                    }
                    _ => {
                        closed = false;
                        break;
                    }
                }
            }
            if !closed {
                break;
            }
        }
        if used_pruning && closed {
            // Confirm every active (unpruned) successor of every reached block
            // landed inside `graph.blocks` (never off into unmapped code).
            let entry_ok = graph
                .blocks
                .binary_search_by_key(&graph.entry, |b| b.start)
                .is_ok();
            if !entry_ok || reached_instructions == 0 {
                closed = false;
            }
        }
        if !closed
            && initial_gprs.is_none()
            && isa == InstructionSet::X86
            && has_cond_branch
            && has_noreturn_or_trap
        {
            conditional_candidate = true;
        }
        // A nested call whose callee raises something a handler may catch
        // (`raises_catchable`: a Rust panic, a C++ throw) is weak evidence
        // because a handler in `target` may catch it and return. Under the
        // trap rules it grounds the proof as well: the proof also requires
        // that no handler covers `target` (`without_handlers` below), so
        // nothing raised below it is caught in it. Without this, a named
        // `core::panicking::panic_fmt` would leave
        // `core::result::unwrap_failed` unproved in a binary with symbols,
        // which its stripped twin proves. The strict rules lift only that:
        // a nested call whose evidence needs its own call site still
        // grounds nothing. The v146 rules lifted both.
        let nested_grounded = match rules {
            NoReturnRules::Archived => reached_all_strong,
            NoReturnRules::TrapAfterCallV1 => true,
            NoReturnRules::TrapAfterCall => reached_all_standalone,
        };
        let grounded = nested_grounded
            && (reached_noreturn_count > 0 || trap_after_call)
            && !has_trap
            && image.go_call_index().is_none()
            && image.unwind_facts().without_handlers.contains(&target);
        (closed && reached_instructions != 0).then_some(NoReturnProof {
            instructions: reached_instructions,
            call_free,
            grounded,
            trap_after_call,
        })
    })();
    (proof, conditional_candidate)
}

/// The graph a no-return proof inspects: the code reachable from `target`
/// within small bounds, with the calls named in `noreturn` not falling
/// through. These private graphs are inspected only for bytes, flow and
/// edges. A published graph always uses the rendering traversal.
fn proof_graph(
    image: &Image,
    target: u64,
    isa: InstructionSet,
    noreturn: &BTreeMap<u64, String>,
) -> Result<FunctionGraph> {
    analyze_seeded_with_text::<false, false>(
        image,
        target,
        &[],
        NORETURN_PROOF_LIMITS,
        isa,
        &[],
        noreturn,
        None,
        AnalysisProfile::Current,
        None,
    )
    .map(|(graph, _)| graph)
}

/// Whether nothing reachable from `target` returns, given `first`, its
/// [`proof_graph`] with every call falling through, and `strengths`, the
/// calls of that graph that do not return with whether the evidence of each
/// stands without its call site. `handler_free` says, of the graph that is
/// judged, that no exception handler covers the function (see
/// [`NoReturnProof::grounded`]).
fn examine_no_return(
    image: &Image,
    target: u64,
    isa: InstructionSet,
    first: &FunctionGraph,
    strengths: Vec<(u64, String, bool)>,
    handler_free: impl FnOnce(&FunctionGraph) -> bool,
) -> Option<NoReturnProof> {
    let all_strong = strengths.iter().all(|(_, _, strong)| *strong);
    let noreturn: BTreeMap<u64, String> = strengths
        .into_iter()
        .map(|(address, evidence, _)| (address, evidence))
        .collect();
    let cut;
    let graph = if noreturn.is_empty() {
        first
    } else {
        cut = proof_graph(image, target, isa, &noreturn).ok()?;
        &cut
    };
    let explained = graph.warnings.iter().all(|warning| {
        warning.starts_with(NORETURN_WARNING_PREFIX)
            || warning.starts_with("unresolved indirect call at")
            || warning.starts_with("interrupt or exception at")
    });
    let closed = graph.blocks.iter().all(|block| {
        block.successors.iter().all(|successor| {
            graph
                .blocks
                .binary_search_by_key(successor, |block| block.start)
                .is_ok()
        }) && block.instructions.iter().all(|record| {
            match record.flow.as_str() {
                "next" | "call" | "indirect_call" | "conditional_branch" | "branch" => true,
                // UD2 and INT 29h (__fastfail) on x86; UDF and BRK #1 on
                // AArch64. A breakpoint can be continued and proves nothing.
                "trap" => match isa {
                    InstructionSet::X86 | InstructionSet::X86_32 => {
                        matches!(&*record.bytes.as_str(), "0f0b" | "cd29")
                    }
                    InstructionSet::Aarch64 => {
                        record.bytes == "200020d4" || record.bytes.as_str().ends_with("0000")
                    }
                    // A MIPS `break` can be continued by its handler.
                    InstructionSet::Arm32(_)
                    | InstructionSet::MipsI
                    | InstructionSet::R5900
                    | InstructionSet::Cell(_)
                    | InstructionSet::Sparc(_) => false,
                    // `break` stops the core only under a debugger.
                    InstructionSet::Avr => false,
                    // `ill` and `ill.n` (illegal by definition).
                    InstructionSet::Xtensa => {
                        matches!(&*record.bytes.as_str(), "000000" | "6df0")
                    }
                    InstructionSet::Mips(_) => false,
                    // UNIMP (C.UNIMP, or CSRRW zero, cycle, zero) is
                    // illegal by definition; EBREAK can be continued.
                    InstructionSet::Riscv(_) => {
                        matches!(&*record.bytes.as_str(), "0000" | "731000c0")
                    }
                    // `trap` (tw 31,0,0) in either byte order.
                    InstructionSet::Power(_) => {
                        matches!(&*record.bytes.as_str(), "7fe00008" | "0800e07f")
                    }
                },
                _ => false,
            }
        })
    });
    let call_free = graph
        .blocks
        .iter()
        .flat_map(|block| &block.instructions)
        .all(|record| !matches!(record.flow.as_str(), "call" | "indirect_call"));
    // Grounded: every path ends in a call with evidence of its own; no
    // trap and no indirect branch is reachable. (A call on the way may
    // return or not; either way the path ends in one that does not.)
    // Only where the unwind table shows that no handler covers the
    // function (an x86-64 ELF row without a language-specific data
    // area): a function with a landing pad or an exception filter may
    // catch what a call on its way raises and return, and a Go function
    // that defers a recovering function returns after a panic through
    // its own deferred return. None of that is in the graph.
    let grounded = all_strong
        && !noreturn.is_empty()
        && image.go_call_index().is_none()
        && handler_free(graph)
        && graph
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .all(|record| {
                matches!(
                    record.flow.as_str(),
                    "next" | "call" | "indirect_call" | "conditional_branch" | "branch"
                )
            });
    (explained && closed && graph.instruction_count != 0).then_some(NoReturnProof {
        instructions: graph.instruction_count,
        call_free,
        grounded,
        trap_after_call: false,
    })
}

/// Classify the function's boundary from the image's own tables. `verified`
/// means a table declares the range `[entry, end)` and every block lies in
/// it. `inferred` means a declared range or the next declared start bounds
/// some but not all of the blocks, or only a neighbouring start bounds them.
fn boundary_confidence(image: &Image, graph: &FunctionGraph) -> BoundaryConfidence {
    let extents = image.function_extents();
    let Some(&declared) = extents.get(&graph.entry) else {
        return BoundaryConfidence::Unknown;
    };
    let within = |end: u64| {
        graph.blocks.iter().all(|block| {
            block.start >= graph.entry
                && block.instructions.last().is_some_and(|last| {
                    last.address
                        .checked_add(u64::from(last.size))
                        .is_some_and(|block_end| block_end <= end)
                })
        })
    };
    match declared {
        Some(end) if within(end) => BoundaryConfidence::Verified,
        Some(_) => BoundaryConfidence::Inferred,
        None => {
            let next = extents
                .range(graph.entry.saturating_add(1)..)
                .next()
                .map(|(&start, _)| start);
            if next.is_some_and(within) {
                BoundaryConfidence::Inferred
            } else {
                BoundaryConfidence::Unknown
            }
        }
    }
}

impl FunctionGraph {
    /// Ordinary and separately discovered exceptional blocks, in page order.
    pub fn all_blocks(&self) -> impl Iterator<Item = &Block> {
        self.blocks.iter().chain(
            self.exception_cleanup
                .iter()
                .flat_map(|cleanup| cleanup.blocks.iter()),
        )
    }

    pub(crate) fn block_count(&self) -> usize {
        self.blocks.len()
            + self
                .exception_cleanup
                .as_ref()
                .map_or(0, |cleanup| cleanup.blocks.len())
    }

    /// The address ranges the function's blocks cover, merged and sorted.
    pub fn extents(&self) -> Vec<std::ops::Range<u64>> {
        let mut ranges: Vec<std::ops::Range<u64>> = Vec::new();
        for block in &self.blocks {
            let Some(last) = block.instructions.last() else {
                continue;
            };
            let end = last.address.saturating_add(u64::from(last.size));
            match ranges.last_mut() {
                Some(previous) if previous.end >= block.start => {
                    previous.end = previous.end.max(end);
                }
                _ => ranges.push(block.start..end),
            }
        }
        ranges
    }

    /// Calls whose fallthrough edge was removed because evidence says the
    /// callee does not return. The evidence is in `warnings`, each starting
    /// with [`NORETURN_WARNING_PREFIX`].
    pub fn noreturn_calls(&self) -> Vec<u64> {
        self.blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .filter(|record| {
                matches!(record.flow.as_str(), "call" | "indirect_call")
                    && record.successors.is_empty()
            })
            .map(|record| record.address)
            .collect()
    }
}

fn is_relaxed_warning(warning: &str) -> bool {
    warning.starts_with(NORETURN_WARNING_PREFIX)
        || warning.starts_with(FUNCTION_END_WARNING_PREFIX)
        || warning.starts_with("unresolved indirect call at")
        || warning.starts_with("unresolved indirect branch at")
        || warning.starts_with("interrupt or exception at")
}

/// Reject reachable transfers that can bypass the guard, including ones found
/// only after traversing the inferred successors. `relaxed` accepts a graph
/// that is partial only because other indirect transfers stay unresolved
/// (including when > `MAX_WARNINGS` relaxed warnings overflowed the cap,
/// provided no non-relaxed warning was omitted).
fn verified_dispatch(
    graph: &FunctionGraph,
    dispatch: &crate::jump_table::Dispatch,
    relaxed: bool,
    omitted_non_relaxed: bool,
    reentry_image: Option<(&Image, PeUnwindRule)>,
) -> Option<Vec<crate::jump_table::ReentryGuardEvidence>> {
    let acceptable = graph.status == AnalysisStatus::Complete
        || (relaxed
            && !omitted_non_relaxed
            && graph.warnings.iter().all(|warning| {
                is_relaxed_warning(warning) || warning == "additional warnings omitted after limit"
            }));
    if !acceptable {
        return None;
    }
    let is_block_start = |address| {
        graph
            .blocks
            .binary_search_by_key(&address, |block| block.start)
            .is_ok()
    };
    let (dispatch_start, jump) = graph.blocks.iter().find_map(|block| {
        let last = block.instructions.last()?;
        (last.address == dispatch.jump_address && last.jump_table.is_some())
            .then_some((block.start, last))
    })?;
    let end = jump.address.checked_add(u64::from(jump.size))?;
    let protected = dispatch.protected_start..end;
    let admitted_guard_entry = |record_address: u64, target: u64| {
        if target != dispatch_start {
            return false;
        }
        (dispatch.protected_start == dispatch_start
            && record_address == dispatch.evidence.guard_address)
            || dispatch.evidence.alternate_guard_address == Some(record_address)
            || dispatch
                .evidence
                .extra_guard_addresses
                .contains(&record_address)
    };
    if graph
        .call_targets
        .iter()
        .any(|target| protected.contains(target))
    {
        return None;
    }
    let mut reentries = Vec::new();
    let mut owner = None;
    for block in &graph.blocks {
        if !block.successors.iter().copied().all(is_block_start) {
            return None;
        }
        for record in &block.instructions {
            for &target in &record.successors {
                if !protected.contains(&target)
                    || admitted_guard_entry(record.address, target)
                    || ((record.address == graph.entry
                        || record.address == dispatch.compare_address
                        || protected.contains(&record.address))
                        && record.address.checked_add(u64::from(record.size)) == Some(target))
                {
                    continue;
                }
                if reentries.len() == MAX_FUNCTION_TABLES {
                    return None;
                }
                let (image, pe_unwind) = reentry_image?;
                if owner.is_none() {
                    let range = image.pe_x64_unwind_owner_extent_under(graph.entry, pe_unwind)?;
                    if !range.contains(&dispatch.compare_address)
                        || end > range.end
                        || dispatch
                            .evidence
                            .entries
                            .iter()
                            .any(|row| !range.contains(&row.target_address))
                        || !range.contains(&dispatch.evidence.default_address?)
                        || !crate::jump_table::replays_guarded_setup(graph, dispatch)
                    {
                        return None;
                    }
                    owner = Some(range);
                }
                let proof =
                    crate::jump_table::reentry::prove(graph, dispatch, record.address, target)?;
                let range = owner.as_ref()?;
                if record.address.checked_add(u64::from(record.size))? > range.end
                    || [
                        proof.compare_address,
                        proof.guard_address,
                        proof.bridge_start,
                        proof.reentry_address,
                    ]
                    .iter()
                    .any(|address| !range.contains(address))
                {
                    return None;
                }
                reentries.push(proof);
            }
        }
    }
    Some(reentries)
}

#[cfg(test)]
fn analyze_with_source(
    source: &impl CodeSource,
    entry: u64,
    limits: Limits,
) -> Result<FunctionGraph> {
    analyze_with_isa(
        source,
        entry,
        limits,
        InstructionSet::X86,
        None,
        None,
        AnalysisProfile::Direct,
    )
}

fn analyze_with_isa(
    source: &impl CodeSource,
    entry: u64,
    limits: Limits,
    isa: InstructionSet,
    dispatch: Option<&crate::jump_table::Dispatch>,
    go: Option<&GoImageFunctions>,
    profile: AnalysisProfile,
) -> Result<FunctionGraph> {
    analyze_refined(
        source,
        entry,
        limits,
        isa,
        dispatch.map_or(&[], std::slice::from_ref),
        &BTreeMap::new(),
        go,
        profile,
    )
}

/// Render valid deferred records from their exact original bytes and
/// address. Invalid and truncated decodes already have their eager text.
#[cfg(test)]
fn render_retained_x86_text(graph: &mut FunctionGraph) -> bool {
    let mut formatter = None;
    render_retained_x86_text_with(graph, &mut formatter, &mut String::new())
}

fn render_retained_x86_text_with(
    graph: &mut FunctionGraph,
    formatter: &mut Option<MasmFormatter>,
    scratch: &mut String,
) -> bool {
    let mut buffer = [0; 15];
    for record in graph
        .blocks
        .iter_mut()
        .flat_map(|block| &mut block.instructions)
        .filter(|record| record.text.is_empty())
    {
        let Some(bytes) = record_bytes(record, &mut buffer) else {
            return false;
        };
        let mut decoder = InstructionDecoder::new(InstructionSet::X86, bytes, record.address);
        let instruction = decoder.decode();
        if instruction.flow().is_none() || instruction.len() != bytes.len() {
            return false;
        }
        record.text = instruction.text_with(formatter, scratch);
    }
    true
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn traverse_for_refinement(
    source: &impl CodeSource,
    entry: u64,
    limits: Limits,
    isa: InstructionSet,
    tables: &[crate::jump_table::Dispatch],
    noreturn: &BTreeMap<u64, String>,
    go: Option<&GoImageFunctions>,
    profile: AnalysisProfile,
    defer_x86_text: bool,
    early_stack_failure: Option<&BTreeMap<u64, u64>>,
) -> Result<FunctionGraph> {
    let mut scratch = AnalysisScratch::default();
    traverse_for_refinement_scratch(
        source,
        entry,
        limits,
        isa,
        tables,
        noreturn,
        go,
        profile,
        defer_x86_text,
        early_stack_failure,
        &mut scratch,
    )
}

#[allow(clippy::too_many_arguments)]
fn traverse_for_refinement_scratch(
    source: &impl CodeSource,
    entry: u64,
    limits: Limits,
    isa: InstructionSet,
    tables: &[crate::jump_table::Dispatch],
    noreturn: &BTreeMap<u64, String>,
    go: Option<&GoImageFunctions>,
    profile: AnalysisProfile,
    defer_x86_text: bool,
    early_stack_failure: Option<&BTreeMap<u64, u64>>,
    scratch: &mut AnalysisScratch,
) -> Result<FunctionGraph> {
    traverse_for_refinement_tracked_scratch(
        source,
        entry,
        limits,
        isa,
        tables,
        noreturn,
        go,
        profile,
        defer_x86_text,
        early_stack_failure,
        scratch,
    )
    .map(|(graph, _)| graph)
}

#[allow(clippy::too_many_arguments)]
fn traverse_for_refinement_tracked_scratch(
    source: &impl CodeSource,
    entry: u64,
    limits: Limits,
    isa: InstructionSet,
    tables: &[crate::jump_table::Dispatch],
    noreturn: &BTreeMap<u64, String>,
    go: Option<&GoImageFunctions>,
    profile: AnalysisProfile,
    defer_x86_text: bool,
    early_stack_failure: Option<&BTreeMap<u64, u64>>,
    scratch: &mut AnalysisScratch,
) -> Result<(FunctionGraph, bool)> {
    if defer_x86_text {
        analyze_seeded_with_text_scratch::<true, true>(
            source,
            entry,
            &[],
            limits,
            isa,
            tables,
            noreturn,
            go,
            profile,
            early_stack_failure,
            scratch,
        )
    } else {
        analyze_seeded_with_text_scratch::<true, false>(
            source,
            entry,
            &[],
            limits,
            isa,
            tables,
            noreturn,
            go,
            profile,
            early_stack_failure,
            scratch,
        )
    }
}

/// Traverse from `entry`. `tables` gives the successors of the indirect
/// jumps it names, a call named in `noreturn` does not fall through, and a
/// direct jump named there is a tail jump whose target is not traversed.
#[allow(clippy::too_many_arguments)]
fn analyze_refined(
    source: &impl CodeSource,
    entry: u64,
    limits: Limits,
    isa: InstructionSet,
    tables: &[crate::jump_table::Dispatch],
    noreturn: &BTreeMap<u64, String>,
    go: Option<&GoImageFunctions>,
    profile: AnalysisProfile,
) -> Result<FunctionGraph> {
    analyze_seeded(
        source,
        entry,
        &[],
        limits,
        isa,
        tables,
        noreturn,
        go,
        profile,
    )
}

#[allow(clippy::too_many_arguments)]
fn analyze_seeded(
    source: &impl CodeSource,
    entry: u64,
    extra_entries: &[u64],
    limits: Limits,
    isa: InstructionSet,
    tables: &[crate::jump_table::Dispatch],
    noreturn: &BTreeMap<u64, String>,
    go: Option<&GoImageFunctions>,
    profile: AnalysisProfile,
) -> Result<FunctionGraph> {
    analyze_seeded_with_text::<true, false>(
        source,
        entry,
        extra_entries,
        limits,
        isa,
        tables,
        noreturn,
        go,
        profile,
        None,
    )
    .map(|(graph, _)| graph)
}

/// Fast hash index over decoded instruction slots with an O(1) ascending
/// fast path for linear functions. Keeping only slot numbers in the map avoids
/// moving instruction records during insertions, and bounded delta probing in
/// `covering_instruction` replaces `BTreeMap::range` on every decoded address.
struct DecodedInstructions {
    slots: crate::fast_hash::FastHashMap<u64, usize>,
    records: Vec<Option<InstructionRecord>>,
    max_size: u64,
    highest_byte: Option<u64>,
    ascending: bool,
    last_address: Option<u64>,
}

impl Default for DecodedInstructions {
    fn default() -> Self {
        Self {
            slots: crate::fast_hash::FastHashMap::default(),
            records: Vec::new(),
            max_size: 0,
            highest_byte: None,
            ascending: true,
            last_address: None,
        }
    }
}

/// Reusable working buffers for [`analyze_function_with_profile_scratch`].
/// Call [`Self::reset_capped`] after each function so a giant function cannot
/// leave oversized heap allocations pinned on a worker thread.
#[derive(Default)]
pub(crate) struct AnalysisScratch {
    queue: VecDeque<u64>,
    leaders: crate::fast_hash::FastHashSet<u64>,
    decoded: DecodedInstructions,
    order: Vec<(u64, usize)>,
    calls: crate::fast_hash::FastHashMap<u64, u64>,
    // Iced initializes its x86 formatting tables once per worker thread.
    formatter: Option<MasmFormatter>,
    text: String,
    windows: VecDeque<CodeWindow>,
}

impl AnalysisScratch {
    pub(crate) fn reset_capped(&mut self) {
        use crate::decompile::scratch::{
            MAX_SCRATCH_BLOCKS, MAX_SCRATCH_MAP_CAP, MAX_SCRATCH_VALUES, clear_deque_capped,
            clear_map_capped, clear_set_capped, clear_vec_capped,
        };
        clear_deque_capped(&mut self.queue, MAX_SCRATCH_BLOCKS);
        clear_set_capped(&mut self.leaders, MAX_SCRATCH_BLOCKS);
        self.decoded
            .clear_capped(MAX_SCRATCH_MAP_CAP, MAX_SCRATCH_VALUES);
        clear_vec_capped(&mut self.order, MAX_SCRATCH_VALUES);
        clear_map_capped(&mut self.calls, MAX_SCRATCH_BLOCKS);
        recycle_code_windows(&mut self.windows);
        if self.windows.capacity() > MAX_CACHED_WINDOWS * 2 {
            self.windows = VecDeque::new();
        }
    }
}

#[cfg(test)]
enum SortedDecoded {
    Ascending(std::vec::IntoIter<Option<InstructionRecord>>),
    Ordered {
        order: std::vec::IntoIter<(u64, usize)>,
        records: Vec<Option<InstructionRecord>>,
    },
}

#[cfg(test)]
impl Iterator for SortedDecoded {
    type Item = (u64, InstructionRecord);

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Ascending(iter) => iter.find_map(|slot| slot.map(|rec| (rec.address, rec))),
            Self::Ordered { order, records } => order.next().map(|(address, slot)| {
                (
                    address,
                    records[slot].take().expect("live instruction slot"),
                )
            }),
        }
    }
}

enum DrainedDecoded<'a> {
    Ascending(std::vec::Drain<'a, Option<InstructionRecord>>),
    Ordered {
        order: std::vec::Drain<'a, (u64, usize)>,
        records: &'a mut Vec<Option<InstructionRecord>>,
    },
}

impl Iterator for DrainedDecoded<'_> {
    type Item = (u64, InstructionRecord);

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Ascending(iter) => iter.find_map(|slot| slot.map(|rec| (rec.address, rec))),
            Self::Ordered { order, records } => order.next().map(|(address, slot)| {
                (
                    address,
                    records[slot].take().expect("live instruction slot"),
                )
            }),
        }
    }
}

impl DecodedInstructions {
    fn clear(&mut self) {
        self.slots.clear();
        self.records.clear();
        self.max_size = 0;
        self.highest_byte = None;
        self.ascending = true;
        self.last_address = None;
    }

    fn clear_capped(&mut self, max_slots: usize, max_records: usize) {
        crate::decompile::scratch::clear_map_capped(&mut self.slots, max_slots);
        crate::decompile::scratch::clear_vec_capped(&mut self.records, max_records);
        self.max_size = 0;
        self.highest_byte = None;
        self.ascending = true;
        self.last_address = None;
    }

    fn len(&self) -> usize {
        self.slots.len()
    }

    fn contains_key(&self, address: &u64) -> bool {
        self.highest_byte.is_some_and(|hi| *address <= hi) && self.slots.contains_key(address)
    }

    fn insert(&mut self, record: InstructionRecord) {
        let address = record.address;
        let size = u64::from(record.size);
        if size > self.max_size {
            self.max_size = size;
        }
        let last_byte = address.saturating_add(size.saturating_sub(1));
        self.highest_byte = Some(self.highest_byte.map_or(last_byte, |hi| hi.max(last_byte)));
        match self.slots.entry(address) {
            std::collections::hash_map::Entry::Occupied(entry) => {
                self.records[*entry.get()] = Some(record);
            }
            std::collections::hash_map::Entry::Vacant(entry) => {
                if self.ascending {
                    if self.last_address.is_some_and(|prev| address <= prev) {
                        self.ascending = false;
                    }
                    self.last_address = Some(address);
                }
                entry.insert(self.records.len());
                self.records.push(Some(record));
            }
        }
    }

    #[cfg(test)]
    fn into_sorted(self) -> SortedDecoded {
        let Self {
            slots,
            records,
            ascending,
            ..
        } = self;
        if ascending {
            return SortedDecoded::Ascending(records.into_iter());
        }
        // Only out-of-order functions allocate a small `(address, slot)` table
        // to restore deterministic ascending address order.
        let mut order: Vec<(u64, usize)> = slots.into_iter().collect();
        order.sort_unstable_by_key(|&(address, _)| address);
        SortedDecoded::Ordered {
            order: order.into_iter(),
            records,
        }
    }

    fn drain_sorted<'a>(&'a mut self, order_buf: &'a mut Vec<(u64, usize)>) -> DrainedDecoded<'a> {
        let ascending = self.ascending;
        self.max_size = 0;
        self.highest_byte = None;
        self.ascending = true;
        self.last_address = None;
        if ascending {
            self.slots.clear();
            return DrainedDecoded::Ascending(self.records.drain(..));
        }
        order_buf.clear();
        order_buf.extend(self.slots.drain());
        order_buf.sort_unstable_by_key(|&(address, _)| address);
        DrainedDecoded::Ordered {
            order: order_buf.drain(..),
            records: &mut self.records,
        }
    }

    fn get(&self, address: &u64) -> Option<&InstructionRecord> {
        self.records[*self.slots.get(address)?].as_ref()
    }

    fn get_mut(&mut self, address: &u64) -> Option<&mut InstructionRecord> {
        self.records[*self.slots.get(address)?].as_mut()
    }
}

#[allow(clippy::too_many_arguments)]
fn analyze_seeded_with_text<const RENDER_TEXT: bool, const DEFER_X86_TEXT: bool>(
    source: &impl CodeSource,
    entry: u64,
    extra_entries: &[u64],
    limits: Limits,
    isa: InstructionSet,
    tables: &[crate::jump_table::Dispatch],
    noreturn: &BTreeMap<u64, String>,
    go: Option<&GoImageFunctions>,
    profile: AnalysisProfile,
    early_stack_failure: Option<&BTreeMap<u64, u64>>,
) -> Result<(FunctionGraph, bool)> {
    let mut scratch = AnalysisScratch::default();
    analyze_seeded_with_text_scratch::<RENDER_TEXT, DEFER_X86_TEXT>(
        source,
        entry,
        extra_entries,
        limits,
        isa,
        tables,
        noreturn,
        go,
        profile,
        early_stack_failure,
        &mut scratch,
    )
}

#[allow(clippy::too_many_arguments)]
fn analyze_seeded_with_text_scratch<const RENDER_TEXT: bool, const DEFER_X86_TEXT: bool>(
    source: &impl CodeSource,
    entry: u64,
    extra_entries: &[u64],
    limits: Limits,
    isa: InstructionSet,
    tables: &[crate::jump_table::Dispatch],
    noreturn: &BTreeMap<u64, String>,
    go: Option<&GoImageFunctions>,
    profile: AnalysisProfile,
    early_stack_failure: Option<&BTreeMap<u64, u64>>,
    scratch: &mut AnalysisScratch,
) -> Result<(FunctionGraph, bool)> {
    if limits.max_instructions == 0 || limits.max_blocks == 0 {
        bail!("analysis limits must be positive");
    }
    if limits.max_instructions > HARD_MAX_INSTRUCTIONS || limits.max_blocks > HARD_MAX_BLOCKS {
        bail!(
            "analysis limits exceed hard ceilings of {HARD_MAX_INSTRUCTIONS} instructions and {HARD_MAX_BLOCKS} blocks"
        );
    }
    if entry >= isa.address_space_end() || !source.is_executable_address(entry) {
        bail!("0x{entry:x} is not in file-backed executable memory");
    }
    if !isa.is_aligned(entry) {
        if isa == InstructionSet::Aarch64 {
            bail!("0x{entry:x} is not aligned to an AArch64 instruction boundary");
        }
        bail!("0x{entry:x} is not aligned to its ARM32 instruction mode");
    }

    let reachability_window = source.reachability_window();
    let outside_window_warning = |address| {
        reachability_window.and_then(|(start, end)| {
            (!(start..end).contains(&address)).then(|| {
                format!(
                    "control flow reaches 0x{address:x} outside the verified Thumb entry window [0x{start:x}, 0x{end:x})"
                )
            })
        })
    };
    let queue = &mut scratch.queue;
    queue.clear();
    queue.push_back(entry);
    queue.extend(extra_entries.iter().copied());
    let leaders = &mut scratch.leaders;
    leaders.clear();
    leaders.insert(entry);
    leaders.extend(extra_entries.iter().copied());
    let decoded = &mut scratch.decoded;
    decoded.clear();
    // Instructions starting above this byte cannot intersect an existing record.
    let mut highest_decoded_byte = 0;
    let calls = &mut scratch.calls;
    calls.clear();
    let mut warnings = TrackedWarnings::default();
    let mut partial = false;
    // Iced initializes its x86 formatting tables on first use and keeps them in scratch.
    let formatter = &mut scratch.formatter;
    let cache_capacity = if source.can_reuse_code_windows() {
        MAX_CACHED_WINDOWS
    } else {
        0
    };
    let windows = &mut scratch.windows;
    if !windows.is_empty() {
        recycle_code_windows(windows);
    }
    let max_instruction_bytes = isa.max_instruction_bytes();
    let ppu_symbol_end = if matches!(isa, InstructionSet::Cell(crate::cell_decode::CellIsa::Ppu)) {
        source
            .ppu_symbol_end(entry)
            .filter(|&end| end > entry && end <= isa.address_space_end() && isa.is_aligned(end))
    } else {
        None
    };
    let arm_mode = isa.arm_mode();
    let enable_thumb_it = arm_mode == Some(ArmMode::Thumb)
        && matches!(
            profile,
            AnalysisProfile::Current
                | AnalysisProfile::PreArm32Transfers
                | AnalysisProfile::PreArm32Parallel
        );
    let arm32_profile = match profile {
        AnalysisProfile::Current | AnalysisProfile::PreAarch64CalleeWrites
            if arm32_elf_current::active() =>
        {
            DecodeProfile::System
        }
        AnalysisProfile::Current | AnalysisProfile::PreAarch64CalleeWrites => {
            DecodeProfile::Parallel
        }
        AnalysisProfile::PreArm32Parallel => DecodeProfile::Transfers,
        _ => DecodeProfile::Legacy,
    };
    let mut saw_thumb_it = false;

    'work: while let Some(start) = queue.pop_front() {
        if decoded.contains_key(&start) || source.already_decoded(start) {
            continue;
        }
        if let Some(owner) = covering_instruction(decoded, start) {
            partial = true;
            push_warning(
                &mut warnings,
                format!("branch target 0x{start:x} enters instruction at 0x{owner:x}"),
            );
            continue;
        }
        if leaders.len() > limits.max_blocks {
            partial = true;
            push_warning(
                &mut warnings,
                format!("block limit {} reached", limits.max_blocks),
            );
            break;
        }
        if !source.is_executable_address(start) {
            partial = true;
            push_warning(
                &mut warnings,
                format!("branch target 0x{start:x} is outside file-backed executable memory"),
            );
            continue;
        }

        let mut cursor = start;
        let mut thumb_it = ThumbItState::default();
        loop {
            if source.already_decoded(cursor) {
                break;
            }
            if decoded.contains_key(&cursor) {
                if let Some(slot) = thumb_it.slot_at(cursor) {
                    mark_thumb_it_conflict(decoded, calls, cursor, slot, &mut warnings);
                    partial = true;
                }
                break;
            }
            if let Some(owner) = covering_instruction(decoded, cursor) {
                partial = true;
                push_warning(
                    &mut warnings,
                    format!("control flow at 0x{cursor:x} enters instruction at 0x{owner:x}"),
                );
                break;
            }
            if decoded.len() >= limits.max_instructions {
                partial = true;
                push_warning(
                    &mut warnings,
                    format!("instruction limit {} reached", limits.max_instructions),
                );
                break 'work;
            }
            if let Some(end) = ppu_symbol_end
                && !(entry..end).contains(&cursor)
            {
                // Keep the observed outgoing edge without absorbing another
                // symbol's instructions or assuming a call does not return.
                partial = true;
                push_warning(
                    &mut warnings,
                    format!(
                        "control flow reaches 0x{cursor:x} outside the PPU symbol extent [0x{entry:x}, 0x{end:x})"
                    ),
                );
                break;
            }
            if cursor >= isa.address_space_end() || !source.is_executable_address(cursor) {
                partial = true;
                push_warning(
                    &mut warnings,
                    format!("control flow left file-backed executable memory at 0x{cursor:x}"),
                );
                break;
            }
            let mut read_end = source
                .decode_window_end(cursor)
                .map_or(isa.address_space_end(), |end| {
                    end.min(isa.address_space_end())
                });
            if let Some(end) = ppu_symbol_end {
                read_end = read_end.min(end);
            }
            match hybrid_scope::check(cursor, isa == InstructionSet::Aarch64) {
                Ok(end) => read_end = end.map_or(read_end, |end| read_end.min(end)),
                Err(warning) => {
                    partial = true;
                    push_warning(&mut warnings, warning);
                    break;
                }
            }
            if let Some(mode) = arm_mode {
                if let Some(location) = source.arm32_location(cursor)
                    && location != ArmLocation::Code(mode)
                {
                    partial = true;
                    push_warning(
                        &mut warnings,
                        format!("ARM32 control flow at 0x{cursor:x} reaches data or changes mode"),
                    );
                    break;
                }
                if let Some(end) = source.arm32_mode_boundary(cursor) {
                    read_end = read_end.min(end);
                }
            }

            let bytes = code_window(
                source,
                windows,
                cursor,
                cache_capacity,
                max_instruction_bytes,
            )?;
            if bytes.is_empty() {
                partial = true;
                push_warning(
                    &mut warnings,
                    format!("no file bytes available at 0x{cursor:x}"),
                );
                break;
            }
            let bytes = &bytes[..(bytes.len() as u64).min(read_end - cursor) as usize];
            let mut decoder =
                InstructionDecoder::with_arm32_profile(isa, bytes, cursor, arm32_profile);
            let mut advanced = false;
            let mut stop_path = false;

            while decoder.can_decode() {
                let position = decoder.position();
                let current = decoder.ip();
                // Refresh the buffer before decoding a potentially split instruction.
                if bytes.len() - position < max_instruction_bytes
                    && ((!matches!(isa, InstructionSet::X86_32 | InstructionSet::Arm32(_)))
                        || position != 0)
                    && current
                        .checked_add(max_instruction_bytes as u64 - 1)
                        .is_some_and(|last| last < read_end && source.is_executable_address(last))
                {
                    break;
                }
                if source.already_decoded(current) {
                    stop_path = true;
                    break;
                }
                if current <= highest_decoded_byte {
                    if decoded.contains_key(&current) {
                        if let Some(slot) = thumb_it.slot_at(current) {
                            mark_thumb_it_conflict(decoded, calls, current, slot, &mut warnings);
                            partial = true;
                        }
                        stop_path = true;
                        break;
                    }
                    if let Some(owner) = covering_instruction(decoded, current) {
                        partial = true;
                        push_warning(
                            &mut warnings,
                            format!(
                                "control flow at 0x{current:x} enters instruction at 0x{owner:x}"
                            ),
                        );
                        stop_path = true;
                        break;
                    }
                }
                if decoded.len() >= limits.max_instructions {
                    partial = true;
                    push_warning(
                        &mut warnings,
                        format!("instruction limit {} reached", limits.max_instructions),
                    );
                    break 'work;
                }

                let instruction = decoder.decode();
                let length = instruction.len();
                if length == 0 || position + length > bytes.len() {
                    partial = true;
                    push_warning(&mut warnings, format!("decoder stopped at 0x{current:x}"));
                    stop_path = true;
                    break;
                }
                if current < highest_decoded_byte
                    && length > 1
                    && let Some(owner) = (1..length as u64)
                        .map(|delta| current.saturating_add(delta))
                        .find(|&addr| decoded.slots.contains_key(&addr))
                {
                    if let Some(slot) = thumb_it.slot_at(current) {
                        mark_thumb_it_conflict(decoded, calls, owner, slot, &mut warnings);
                    }
                    partial = true;
                    push_warning(
                        &mut warnings,
                        format!("instruction at 0x{current:x} overlaps instruction at 0x{owner:x}"),
                    );
                    stop_path = true;
                    break;
                }
                let next = instruction.next_ip(current);
                let original_flow = instruction.flow();
                let source_bytes = &bytes[position..position + length];
                let (slot, flow, it_start, invalid_it) = if enable_thumb_it {
                    let expected_slot = thumb_it.slot_at(current);
                    match thumb_it.step(current, source_bytes, original_flow) {
                        ThumbItStep::Instruction {
                            slot,
                            flow,
                            it_start,
                        } => (slot, flow, it_start, false),
                        ThumbItStep::Invalid => (expected_slot, None, false, true),
                    }
                } else {
                    (None, original_flow, false, false)
                };
                let mut successors = Successors::new();
                let mut jump_table = None;
                let mut stop = false;
                let mut leaves = false;
                let label = match flow {
                    Some(flow) => match flow {
                        FlowControl::Next => {
                            successors.push(next);
                            if it_start {
                                saw_thumb_it = true;
                                "thumb_it"
                            } else {
                                "next"
                            }
                        }
                        // SYSCALL (sweep profile v46 and later): the decoder
                        // reports a call, but the instruction enters the
                        // kernel, which returns to the next instruction. It
                        // has no target in the image.
                        FlowControl::Call
                            if profile.recovers_function_bounds()
                                && isa == InstructionSet::X86
                                && source_bytes == [0x0f, 0x05] =>
                        {
                            successors.push(next);
                            "next"
                        }
                        FlowControl::Call => {
                            let target = instruction.direct_target(current);
                            if let Some(target) = target {
                                calls.insert(current, target);
                                if let Some(mode) = instruction.arm_target_mode()
                                    && let Some(location) = source.arm32_location(target)
                                    && location != ArmLocation::Code(mode)
                                {
                                    partial = true;
                                    push_warning(
                                        &mut warnings,
                                        format!(
                                            "ARM32 call at 0x{current:x} conflicts with mapped target mode at 0x{target:x}"
                                        ),
                                    );
                                }
                            } else {
                                partial = true;
                                push_warning(
                                    &mut warnings,
                                    format!("unrepresentable direct call target at 0x{current:x}"),
                                );
                            }
                            if let Some(evidence) = noreturn.get(&current) {
                                push_warning(&mut warnings, evidence.clone());
                                stop = true;
                            } else if let Some(slots) = early_stack_failure
                                && isa == InstructionSet::X86
                                && matches!(source_bytes, [0xe8, _, _, _, _])
                                && let Some(target) = target
                                && let Some(&slot) = slots.get(&target)
                            {
                                let reason = noreturn_import_reason(slot, "__stack_chk_fail");
                                push_warning(
                                    &mut warnings,
                                    format!(
                                        "{NORETURN_WARNING_PREFIX}call at 0x{current:x} to 0x{target:x}: {reason}"
                                    ),
                                );
                                stop = true;
                            } else {
                                successors.push(next);
                            }
                            "call"
                        }
                        FlowControl::IndirectCall => {
                            partial = true;
                            push_warning(
                                &mut warnings,
                                format!("unresolved indirect call at 0x{current:x}"),
                            );
                            if let Some(evidence) = noreturn.get(&current) {
                                push_warning(&mut warnings, evidence.clone());
                                stop = true;
                            } else {
                                successors.push(next);
                            }
                            "indirect_call"
                        }
                        FlowControl::ConditionalBranch => {
                            if let Some(target) = instruction
                                .direct_target(current)
                                .or_else(|| {
                                    power_return_site(&instruction, &bytes[position..], current)
                                })
                                .or_else(|| {
                                    arm32_return_site(source, &instruction, current, read_end)
                                })
                            {
                                successors.push(target);
                            } else {
                                partial = true;
                                push_warning(
                                    &mut warnings,
                                    format!("unrepresentable branch target at 0x{current:x}"),
                                );
                            }
                            successors.push(next);
                            stop = true;
                            "conditional_branch"
                        }
                        FlowControl::UnconditionalBranch => {
                            if let Some(target) = instruction.direct_target(current) {
                                successors.push(target);
                            } else {
                                partial = true;
                                push_warning(
                                    &mut warnings,
                                    format!("unrepresentable branch target at 0x{current:x}"),
                                );
                            }
                            // A tail jump keeps its target as the
                            // instruction's successor, but the other
                            // function's code is not traversed.
                            if let Some(evidence) = noreturn.get(&current) {
                                push_warning(&mut warnings, evidence.clone());
                                leaves = true;
                            }
                            stop = true;
                            "branch"
                        }
                        FlowControl::IndirectBranch => {
                            if let Some(dispatch) = tables
                                .iter()
                                .find(|dispatch| dispatch.jump_address == current)
                            {
                                successors.extend(
                                    dispatch
                                        .evidence
                                        .entries
                                        .iter()
                                        .map(|entry| entry.target_address),
                                );
                                successors.sort_unstable();
                                successors.dedup();
                                jump_table = Some(Box::new(dispatch.evidence.clone()));
                            } else {
                                partial = true;
                                push_warning(
                                    &mut warnings,
                                    format!("unresolved indirect branch at 0x{current:x}"),
                                );
                            }
                            stop = true;
                            "indirect_branch"
                        }
                        FlowControl::Return => {
                            stop = true;
                            "return"
                        }
                        // `INT 2Eh` in an x86-64 PE image (sweep profile
                        // v46 and later): the Windows system service
                        // interrupt, which returns to the next instruction
                        // like SYSCALL. The decompiler models it as a call
                        // into the kernel (`X86SystemOp::WindowsSystemCall`).
                        FlowControl::Interrupt
                            if profile.recovers_function_bounds()
                                && isa == InstructionSet::X86
                                && source.windows_system_services()
                                && source_bytes == [0xcd, 0x2e] =>
                        {
                            successors.push(next);
                            "next"
                        }
                        // `SVC` in an ARM32 ELF function under the current
                        // profile (`arm32_elf_current`): the handler returns
                        // to the next instruction. The decompiler models it
                        // as a call into the supervisor (`Arm32SystemOp`).
                        FlowControl::Exception
                            if arm32_elf_current::active()
                                && arm32_elf_current::is_svc(isa, source_bytes) =>
                        {
                            successors.push(next);
                            "next"
                        }
                        FlowControl::Interrupt | FlowControl::Exception => {
                            partial = true;
                            push_warning(
                                &mut warnings,
                                format!("interrupt or exception at 0x{current:x}"),
                            );
                            stop = true;
                            "trap"
                        }
                        FlowControl::XbeginXabortXend => {
                            partial = true;
                            push_warning(
                                &mut warnings,
                                format!("transactional control flow at 0x{current:x}"),
                            );
                            stop = true;
                            "transaction"
                        }
                    },
                    None => {
                        partial = true;
                        stop = true;
                        if invalid_it {
                            push_warning(
                                &mut warnings,
                                format!("malformed Thumb IT state at 0x{current:x}"),
                            );
                            "thumb_it_invalid"
                        } else if instruction.unknown_flow() {
                            push_warning(
                                &mut warnings,
                                format!("unsupported instruction control flow at 0x{current:x}"),
                            );
                            "opaque"
                        } else {
                            push_warning(
                                &mut warnings,
                                format!("invalid or truncated instruction at 0x{current:x}"),
                            );
                            "invalid"
                        }
                    }
                };
                if stop && !leaves {
                    for &target in &successors {
                        if let Some(warning) = outside_window_warning(target) {
                            partial = true;
                            push_warning(&mut warnings, warning);
                            continue;
                        }
                        if leaders.insert(target) {
                            queue.push_back(target);
                        }
                    }
                }
                let record = InstructionRecord {
                    address: current,
                    size: length as u32,
                    bytes: RecordBytes::new(source_bytes),
                    text: if RENDER_TEXT && (!DEFER_X86_TEXT || original_flow.is_none()) {
                        instruction.text_with(formatter, &mut scratch.text)
                    } else {
                        String::new()
                    },
                    flow: Flow::from_static(label),
                    successors,
                    thumb_it: slot,
                    jump_table,
                    go_call: if matches!(label, "call" | "indirect_call") {
                        go.and_then(|index| {
                            go_call_evidence(
                                index,
                                current,
                                next,
                                calls.get(&current).copied(),
                                isa,
                                &instruction,
                            )
                        })
                        .map(Box::new)
                    } else {
                        None
                    },
                    pe_import: None,
                    xbe_kernel_import: None,
                };
                decoded.insert(record);
                highest_decoded_byte =
                    highest_decoded_byte.max(current.saturating_add(length as u64 - 1));
                advanced = true;
                cursor = next;

                if stop {
                    stop_path = true;
                    break;
                }
                if !source.is_executable_address(cursor) {
                    partial = true;
                    push_warning(
                        &mut warnings,
                        outside_window_warning(cursor).unwrap_or_else(|| {
                            format!(
                                "control flow left file-backed executable memory at 0x{cursor:x}"
                            )
                        }),
                    );
                    stop_path = true;
                    break;
                }
                if matches!(isa, InstructionSet::X86_32 | InstructionSet::Arm32(_))
                    && next < current
                {
                    // The next instruction is in a different code window after EIP wraps.
                    if leaders.insert(next) {
                        queue.push_back(next);
                    }
                    stop_path = true;
                    break;
                }
            }

            if stop_path {
                break;
            }
            if !advanced {
                partial = true;
                push_warning(
                    &mut warnings,
                    format!("could not advance decoder at 0x{cursor:x}"),
                );
                break;
            }
            // A nonterminal path continues from cursor with a fresh bounded read.
        }
        if thumb_it.active() {
            partial = true;
            push_warning(
                &mut warnings,
                format!("Thumb IT block ended before its remaining slots at 0x{cursor:x}"),
            );
        }
    }

    if saw_thumb_it {
        partial |= remove_illegal_it_entries(entry, decoded, calls, &mut warnings);
    }
    // Every limit check above read a count no larger than these: neither
    // set shrinks during the traversal (a Thumb IT repair may, see
    // `limit_use`).
    recycle_code_windows(windows);
    limit_use::traversed(limits, decoded.slots.len(), leaders.len(), saw_thumb_it);
    let result = finalize_tracked(
        entry,
        extra_entries,
        decoded.drain_sorted(&mut scratch.order),
        |address| leaders.contains(&address),
        |address| calls.get(&address).copied(),
        warnings,
        partial,
        limits,
    );
    decoded.clear();
    Ok(result)
}

fn mark_thumb_it_conflict(
    decoded: &mut DecodedInstructions,
    calls: &mut crate::fast_hash::FastHashMap<u64, u64>,
    address: u64,
    slot: ThumbItSlot,
    warnings: &mut TrackedWarnings,
) {
    if let Some(instruction) = decoded.get_mut(&address) {
        instruction.flow = Flow::from_static("thumb_it_conflict");
        instruction.thumb_it = Some(slot);
        instruction.successors.clear();
        calls.remove(&address);
    }
    push_warning(
        warnings,
        format!("conflicting Thumb IT context at 0x{address:x}"),
    );
}

fn remove_illegal_it_entries(
    entry: u64,
    decoded: &mut DecodedInstructions,
    calls: &mut crate::fast_hash::FastHashMap<u64, u64>,
    warnings: &mut TrackedWarnings,
) -> bool {
    let slots: BTreeMap<_, _> = decoded
        .slots
        .iter()
        .filter_map(|(addr, slot)| {
            let row = decoded.records[*slot]
                .as_ref()
                .expect("live instruction slot");
            row.thumb_it.map(|slot| (*addr, row.size, slot.origin))
        })
        .flat_map(|(addr, size, origin)| {
            std::iter::once((addr, Some(origin))).chain((size == 4).then_some((addr + 2, None)))
        })
        .collect();
    if slots.is_empty() {
        return false;
    }
    // Sort slots by address so Thumb IT conflict warnings stay deterministic.
    let mut ordered_slots: Vec<(u64, usize)> = decoded
        .slots
        .iter()
        .map(|(&addr, &slot)| (addr, slot))
        .collect();
    ordered_slots.sort_unstable_by_key(|&(addr, _)| addr);
    let mut changed = false;
    for (_, slot) in ordered_slots {
        let instruction = decoded.records[slot]
            .as_mut()
            .expect("live instruction slot");
        changed |= instruction.flow == "thumb_it_conflict";
        let next = instruction.address + u64::from(instruction.size);
        let origin = instruction
            .thumb_it
            .map(|slot| slot.origin)
            .or_else(|| (instruction.flow == "thumb_it").then_some(instruction.address));
        let previous_len = instruction.successors.len();
        instruction.successors.retain(|target| {
            slots
                .get(target)
                .is_none_or(|&required| required.is_some() && *target == next && origin == required)
        });
        let call_into_slot = calls
            .get(&instruction.address)
            .is_some_and(|target| slots.contains_key(target));
        if previous_len != instruction.successors.len() || call_into_slot {
            changed = true;
            calls.remove(&instruction.address);
            instruction.flow = Flow::from_static("thumb_it_conflict");
            push_warning(
                warnings,
                format!(
                    "control flow at 0x{:x} enters a Thumb IT slot",
                    instruction.address
                ),
            );
        }
    }
    if changed {
        // A slot may have been traversed before its IT instruction was reached.
        // Once that path is cut, keep only rows with a surviving path from entry.
        let mut reachable = BTreeSet::new();
        let mut pending = vec![entry];
        while let Some(address) = pending.pop() {
            if let Some(instruction) = decoded.get(&address)
                && reachable.insert(address)
            {
                pending.extend(&instruction.successors);
            }
        }
        let records = &mut decoded.records;
        decoded.slots.retain(|address, slot| {
            let keep = reachable.contains(address);
            if !keep {
                records[*slot] = None;
            }
            keep
        });
    }
    changed
}

fn finalize(
    entry: u64,
    extra_entries: &[u64],
    decoded: impl IntoIterator<Item = (u64, InstructionRecord)>,
    leaders: BTreeSet<u64>,
    calls: BTreeMap<u64, u64>,
    warnings: Vec<String>,
    partial: bool,
    limits: Limits,
) -> FunctionGraph {
    finalize_tracked(
        entry,
        extra_entries,
        decoded,
        |address| leaders.contains(&address),
        |address| calls.get(&address).copied(),
        TrackedWarnings {
            list: warnings,
            omitted_non_relaxed: false,
        },
        partial,
        limits,
    )
    .0
}

#[allow(clippy::too_many_arguments)]
fn finalize_tracked(
    entry: u64,
    extra_entries: &[u64],
    decoded: impl IntoIterator<Item = (u64, InstructionRecord)>,
    is_leader: impl Fn(u64) -> bool,
    call_target_at: impl Fn(u64) -> Option<u64>,
    mut warnings: TrackedWarnings,
    mut partial: bool,
    limits: Limits,
) -> (FunctionGraph, bool) {
    let mut blocks = Vec::new();
    let mut current = Vec::new();
    let mut expected_next = None;

    for (address, record) in decoded {
        let starts_new =
            !current.is_empty() && (is_leader(address) || expected_next != Some(address));
        if starts_new {
            push_block(&mut blocks, &mut current);
        }
        expected_next = address.checked_add(record.size as u64);
        let terminal = matches!(
            record.flow.as_str(),
            "conditional_branch"
                | "branch"
                | "indirect_branch"
                | "return"
                | "trap"
                | "transaction"
                | "invalid"
                | "thumb_it_invalid"
                | "thumb_it_conflict"
                | "mips_delay_end"
                | "sparc_delay_end"
        ) || (record.thumb_it.is_some() && record.flow == "opaque")
            // A call without a fallthrough edge does not return.
            || (matches!(record.flow.as_str(), "call" | "indirect_call")
                && record.successors.is_empty());
        current.push(record);
        if terminal {
            push_block(&mut blocks, &mut current);
            expected_next = None;
        } else if current.len() == MAX_INSTRUCTIONS_PER_BLOCK {
            push_block(&mut blocks, &mut current);
        }
    }
    push_block(&mut blocks, &mut current);
    limit_use::split(limits, blocks.len());
    if blocks.len() > limits.max_blocks {
        let by_start: BTreeMap<u64, usize> = blocks
            .iter()
            .enumerate()
            .map(|(index, block)| (block.start, index))
            .collect();
        let mut selected = BTreeSet::new();
        let mut frontier = VecDeque::from([entry]);
        frontier.extend(extra_entries.iter().copied());
        while let Some(start) = frontier.pop_front() {
            let Some(&index) = by_start.get(&start) else {
                continue;
            };
            if !selected.insert(index) {
                continue;
            }
            if selected.len() == limits.max_blocks {
                break;
            }
            frontier.extend(blocks[index].successors.iter().copied());
        }
        blocks = blocks
            .into_iter()
            .enumerate()
            .filter_map(|(index, block)| selected.contains(&index).then_some(block))
            .collect();
        partial = true;
        push_warning(
            &mut warnings,
            format!(
                "block limit {} reached while splitting graph",
                limits.max_blocks
            ),
        );
    }
    let instruction_count = blocks.iter().map(|block| block.instructions.len()).sum();
    // Single contiguous allocation instead of BTreeSet node allocations.
    let mut call_targets: Vec<u64> = blocks
        .iter()
        .flat_map(|block| block.instructions.iter())
        .filter_map(|instruction| call_target_at(instruction.address))
        .collect();
    call_targets.sort_unstable();
    call_targets.dedup();
    if call_targets.len() > crate::store::MAX_CALL_TARGETS {
        call_targets.truncate(crate::store::MAX_CALL_TARGETS);
        partial = true;
        // Push directly rather than through `push_warning` so the 128-warning
        // cap cannot silently evict the truncation sentinel that `store.rs`
        // inspects to record `call_targets_truncated: true` (store allows 256).
        warnings
            .list
            .push(crate::store::CALL_TARGETS_TRUNCATED_WARNING.to_owned());
    }
    warnings.list.sort();
    warnings.list.dedup();
    let omitted_non_relaxed = warnings.omitted_non_relaxed;
    (
        FunctionGraph {
            schema_version: 2,
            exception_cleanup: None,
            stage: "reachable_disassembly".to_owned(),
            format: String::new(),
            architecture: "x86_64".to_owned(),
            arm_mode: None,
            entry,
            limits,
            status: if partial {
                AnalysisStatus::Partial
            } else {
                AnalysisStatus::Complete
            },
            boundary_confidence: BoundaryConfidence::Unknown,
            instruction_count,
            blocks,
            call_targets,
            warnings: warnings.list,
        },
        omitted_non_relaxed,
    )
}

fn covering_instruction(decoded: &DecodedInstructions, address: u64) -> Option<u64> {
    if decoded.highest_byte.is_none_or(|hi| address > hi) {
        return None;
    }
    for delta in 0..decoded.max_size {
        let Some(start) = address.checked_sub(delta) else {
            break;
        };
        if let Some(instruction) = decoded.get(&start) {
            return (delta != 0 && address < start.saturating_add(u64::from(instruction.size)))
                .then_some(start);
        }
    }
    None
}

#[derive(Default)]
struct TrackedWarnings {
    list: Vec<String>,
    omitted_non_relaxed: bool,
}

trait WarningSink {
    fn push_msg(&mut self, message: String);
}

impl WarningSink for Vec<String> {
    fn push_msg(&mut self, message: String) {
        if self.len() < MAX_WARNINGS {
            self.push(message);
        } else if self.len() == MAX_WARNINGS {
            self.push("additional warnings omitted after limit".to_owned());
        }
    }
}

impl WarningSink for TrackedWarnings {
    fn push_msg(&mut self, message: String) {
        if self.list.len() < MAX_WARNINGS {
            self.list.push(message);
        } else {
            if !is_relaxed_warning(&message) {
                self.omitted_non_relaxed = true;
            }
            if self.list.len() == MAX_WARNINGS {
                self.list
                    .push("additional warnings omitted after limit".to_owned());
            }
        }
    }
}

fn push_warning(warnings: &mut impl WarningSink, message: String) {
    warnings.push_msg(message);
}

fn push_block(blocks: &mut Vec<Block>, current: &mut Vec<InstructionRecord>) {
    if current.is_empty() {
        return;
    }
    // Keep the assembly buffer for the next block and size the retained
    // allocation to this block's instruction count.
    let instructions: Vec<_> = current.drain(..).collect();
    let start = instructions[0].address;
    let successors = instructions
        .last()
        .map(|i| i.successors.clone())
        .unwrap_or_default();
    blocks.push(Block {
        start,
        instructions,
        successors,
    });
}

pub(crate) fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push(DIGITS[(byte >> 4) as usize] as char);
        out.push(DIGITS[(byte & 0x0f) as usize] as char);
    }
    out
}

/// The x86-64 graph of `bytes` placed at `base`, entered at `entry`, as an
/// ELF image's graph, with every jump followed (no tail jump cut). For tests
/// of stored and derived artifacts that need a real graph.
#[cfg(test)]
pub(crate) fn test_x64_graph(bytes: &[u8], base: u64, entry: u64) -> FunctionGraph {
    struct Bytes(Vec<u8>, u64);

    impl CodeSource for Bytes {
        fn is_executable_address(&self, address: u64) -> bool {
            address >= self.1 && address - self.1 < self.0.len() as u64
        }

        fn read_code(&self, address: u64, max_len: usize) -> Result<Vec<u8>> {
            let offset = (address - self.1) as usize;
            Ok(self.0[offset..(offset + max_len).min(self.0.len())].to_vec())
        }
    }

    let mut graph = analyze_with_isa(
        &Bytes(bytes.to_vec(), base),
        entry,
        Limits {
            max_instructions: 64,
            max_blocks: 16,
        },
        InstructionSet::X86,
        None,
        None,
        AnalysisProfile::Direct,
    )
    .expect("the test bytes analyze");
    graph.format = "elf".to_owned();
    graph
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aarch64_callee_registers_match_the_existing_aliases() {
        let aliases: Vec<_> = (0..29)
            .map(|root| crate::callee_effects::text_names(&format!("x{root}")))
            .collect();
        let mut words: Vec<_> = [
            "", "flags", "nzcv", "sp", "lr", "fp", "xzr", "wzr", "x+1", "w-1", "x1_hi", "x１２",
            "x123", "ax1",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        for index in 0..100 {
            for prefix in ['x', 'w', 'X', 'W', 's', 'r'] {
                words.push(format!("{prefix}{index}"));
                words.push(format!("{prefix}{index:02}"));
            }
        }
        for word in words {
            let prior = aliases
                .iter()
                .position(|names| names.contains(&word))
                .map(|register| register as u32);
            assert_eq!(aarch64_callee_register(&word), prior, "{word:?}");
        }
    }

    #[test]
    fn x86_callee_registers_match_the_existing_aliases() {
        let roots = [
            "rax", "rbx", "rcx", "rdx", "rsi", "rdi", "rbp", "r8", "r9", "r10", "r11", "r12",
            "r13", "r14", "r15",
        ];
        let aliases: Vec<_> = roots
            .iter()
            .map(|root| crate::callee_effects::text_names(root))
            .collect();
        let mut words: Vec<String> = [
            "", "eax", "ax", "al", "ah", "ebx", "bx", "bl", "bh", "ebp", "bp", "bpl", "rsp", "esp",
            "sp", "spl", "rip", "flags", "r0", "r7", "r16", "r8l", "r15q", "RAX", "ECX", "rcx1",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        for names in &aliases {
            words.extend(names.iter().cloned());
        }
        for word in words {
            let prior = aliases
                .iter()
                .position(|names| names.contains(&word))
                .map(|bit| bit as u8);
            assert_eq!(x86_callee_register_bit(word.as_bytes()), prior, "{word:?}");
        }
    }

    #[test]
    fn decoded_instructions_track_order_overwrites_and_interior_overlap() {
        let mk = |address: u64, size: u32| InstructionRecord {
            address,
            size,
            bytes: crate::analysis::RecordBytes::new(&[]),
            text: String::new(),
            flow: "fallthrough".into(),
            successors: smallvec::SmallVec::new(),
            thumb_it: None,
            jump_table: None,
            go_call: None,
            pe_import: None,
            xbe_kernel_import: None,
        };

        let mut linear = DecodedInstructions::default();
        linear.insert(mk(0x1000, 4));
        linear.insert(mk(0x1004, 3));
        linear.insert(mk(0x1004, 5));
        assert!(linear.ascending);
        assert!(linear.contains_key(&0x1000));
        assert!(!linear.contains_key(&0x1009));
        assert_eq!(covering_instruction(&linear, 0x1000), None);
        assert_eq!(covering_instruction(&linear, 0x1002), Some(0x1000));
        assert_eq!(covering_instruction(&linear, 0x1004), None);
        assert_eq!(covering_instruction(&linear, 0x1008), Some(0x1004));
        assert_eq!(covering_instruction(&linear, 0x1009), None);
        let linear_addrs: Vec<(u64, u32)> = linear
            .into_sorted()
            .map(|(addr, rec)| (addr, rec.size))
            .collect();
        assert_eq!(linear_addrs, vec![(0x1000, 4), (0x1004, 5)]);

        let mut scrambled = DecodedInstructions::default();
        scrambled.insert(mk(0x2008, 4));
        scrambled.insert(mk(0x2000, 6));
        scrambled.insert(mk(0x2006, 2));
        assert!(!scrambled.ascending);
        assert_eq!(covering_instruction(&scrambled, 0x2005), Some(0x2000));
        assert_eq!(covering_instruction(&scrambled, 0x2006), None);
        assert_eq!(covering_instruction(&scrambled, 0x2007), Some(0x2006));
        assert_eq!(covering_instruction(&scrambled, 0x200b), Some(0x2008));
        assert_eq!(covering_instruction(&scrambled, 0x200c), None);
        let scrambled_addrs: Vec<u64> = scrambled.into_sorted().map(|(addr, _)| addr).collect();
        assert_eq!(scrambled_addrs, vec![0x2000, 0x2006, 0x2008]);
    }

    #[test]
    fn analysis_scratch_reuse_matches_fresh_and_caps_allocations() -> Result<()> {
        // Large function with >5,000 instructions (past MAX_SCRATCH_VALUES) and
        // out-of-order block targets, followed by a tiny function reusing the same scratch.
        let mut large_code = Vec::with_capacity(5_200 * 4);
        // Jump over a cold block at 0x1005..0x1010 to force non-ascending decode order.
        // 0x1000: jmp +10 (to 0x100c)
        large_code.extend_from_slice(&[0xe9, 0x07, 0x00, 0x00, 0x00]);
        // 0x1005: cold block: xor eax, eax; ret (7 bytes)
        large_code.extend_from_slice(&[0x31, 0xc0, 0xc3, 0x90, 0x90, 0x90, 0x90]);
        // 0x100c: test rdi, rdi; jz 0x1005 (backward jump!)
        large_code.extend_from_slice(&[0x48, 0x85, 0xff, 0x0f, 0x84, 0xf0, 0xff, 0xff, 0xff]);
        // 5,000 NOPs + add eax, 1 + ret
        large_code.resize(large_code.len() + 5_000, 0x90);
        large_code.extend_from_slice(&[0x83, 0xc0, 0x01, 0xc3]);

        let small_code = vec![
            0x48, 0x8d, 0x04, 0x37, // lea rax, [rdi + rsi]
            0xc3, // ret
        ];
        let limits = Limits {
            max_instructions: 10_000,
            max_blocks: 1_024,
        };
        let mut scratch = AnalysisScratch::default();
        let (large_reused, _) = analyze_seeded_with_text_scratch::<true, false>(
            &TestCode(large_code.clone()),
            0x1000,
            &[],
            limits,
            InstructionSet::X86,
            &[],
            &BTreeMap::new(),
            None,
            AnalysisProfile::Current,
            None,
            &mut scratch,
        )?;
        let (large_fresh, _) = analyze_seeded_with_text::<true, false>(
            &TestCode(large_code),
            0x1000,
            &[],
            limits,
            InstructionSet::X86,
            &[],
            &BTreeMap::new(),
            None,
            AnalysisProfile::Current,
            None,
        )?;
        assert_eq!(
            serde_json::to_vec(&large_reused)?,
            serde_json::to_vec(&large_fresh)?
        );

        scratch.reset_capped();
        assert!(
            scratch.decoded.records.capacity() <= crate::decompile::scratch::MAX_SCRATCH_VALUES
        );
        assert!(scratch.order.capacity() <= crate::decompile::scratch::MAX_SCRATCH_VALUES);

        let (small_reused, _) = analyze_seeded_with_text_scratch::<true, false>(
            &TestCode(small_code.clone()),
            0x1000,
            &[],
            limits,
            InstructionSet::X86,
            &[],
            &BTreeMap::new(),
            None,
            AnalysisProfile::Current,
            None,
            &mut scratch,
        )?;
        let (small_fresh, _) = analyze_seeded_with_text::<true, false>(
            &TestCode(small_code),
            0x1000,
            &[],
            limits,
            InstructionSet::X86,
            &[],
            &BTreeMap::new(),
            None,
            AnalysisProfile::Current,
            None,
        )?;
        assert_eq!(
            serde_json::to_vec(&small_reused)?,
            serde_json::to_vec(&small_fresh)?
        );
        Ok(())
    }

    struct TestCode(Vec<u8>);

    impl CodeSource for TestCode {
        fn is_executable_address(&self, address: u64) -> bool {
            address >= 0x1000 && (address - 0x1000) < self.0.len() as u64
        }

        fn read_code(&self, address: u64, max_len: usize) -> Result<Vec<u8>> {
            let offset = (address - 0x1000) as usize;
            Ok(self.0[offset..(offset + max_len).min(self.0.len())].to_vec())
        }
    }

    #[test]
    fn macho_armv7_preserves_external_blx_target_without_lifting_a_callee_abi() -> Result<()> {
        use crate::ir::{ControlTarget, Effect, LiftStatus, lift_function_for_schema};

        // Thumb BLX 0x1008; bx lr. The ARM-state destination is outside
        // the proven Thumb entry window, despite real backing bytes.
        let code = TestCode(vec![
            0x00, 0xf0, 0x02, 0xe8, 0x70, 0x47, 0, 0, 0x1e, 0xff, 0x2f, 0xe1,
        ]);
        let graph = analyze_macho_armv7_entry(&code, (0x1000, 0x1006), NORETURN_PROOF_LIMITS)?;
        assert_eq!(graph.schema_version, MACHO_ARMV7_THUMB_SCHEMA);
        assert_eq!(graph.arm_mode, Some(ArmMode::Thumb));
        assert_eq!(graph.status, AnalysisStatus::Complete);
        assert_eq!(graph.call_targets, [0x1008]);
        let instructions = &graph.blocks[0].instructions;
        assert_eq!(instructions.len(), 2);
        assert_eq!(instructions[0].bytes, "00f002e8");
        assert_eq!(instructions[0].flow, "call");
        assert_eq!(instructions[0].successors[..], [0x1004]);
        assert_eq!(instructions[1].address, 0x1004);
        assert_eq!(instructions[1].flow, "return");

        let ir = lift_function_for_schema(&graph, crate::ir::NATIVE_IR_SCHEMA_VERSION);
        let call = &ir.blocks[0].instructions[0];
        assert_eq!(call.status, LiftStatus::Partial);
        assert!(call.effects.iter().any(|effect| matches!(
            effect,
            Effect::Call {
                target: ControlTarget::Direct { address: 0x1008 }
            }
        )));
        assert!(
            call.effects.iter().any(
                |effect| matches!(effect, Effect::Opaque { reason } if reason.contains("ABI"))
            )
        );
        assert!(
            call.effects
                .iter()
                .all(|effect| !matches!(effect, Effect::AbiCall { .. }))
        );
        let unmarked = FunctionGraph {
            schema_version: 2,
            ..graph
        };
        let ir = lift_function_for_schema(&unmarked, crate::ir::NATIVE_IR_SCHEMA_VERSION);
        assert_eq!(ir.blocks[0].instructions[0].status, LiftStatus::Opaque);
        Ok(())
    }

    #[test]
    fn macho_armv7_does_not_enqueue_or_decode_beyond_the_entry_window() -> Result<()> {
        // beq 0x1004, the exclusive bound; bx lr in the local fallthrough.
        let code = TestCode(vec![0x00, 0xd0, 0x70, 0x47, 0x70, 0x47]);
        let graph = analyze_macho_armv7_entry(
            &code,
            (0x1000, 0x1004),
            Limits {
                max_instructions: 8,
                max_blocks: 2,
            },
        )?;
        assert_eq!(graph.status, AnalysisStatus::Partial);
        assert_eq!(
            graph
                .blocks
                .iter()
                .map(|block| block.start)
                .collect::<Vec<_>>(),
            [0x1000, 0x1002]
        );
        assert!(graph.blocks[0].instructions[0].successors.contains(&0x1004));
        assert!(
            graph
                .warnings
                .iter()
                .any(|warning| warning.contains("outside the verified Thumb entry window"))
        );
        assert!(
            !graph
                .warnings
                .iter()
                .any(|warning| warning.contains("block limit"))
        );

        // The second halfword exists in the underlying file. A Thumb32
        // instruction that crosses the proved bound still cannot be read.
        let split = TestCode(vec![0x00, 0xf0, 0x02, 0xe8]);
        let graph = analyze_macho_armv7_entry(&split, (0x1000, 0x1002), NORETURN_PROOF_LIMITS)?;
        assert_eq!(graph.status, AnalysisStatus::Partial);
        assert_eq!(graph.instruction_count, 0);
        assert!(graph.call_targets.is_empty());
        Ok(())
    }

    fn analyze_i386(bytes: &[u8]) -> FunctionGraph {
        analyze_with_isa(
            &TestCode(bytes.to_vec()),
            0x1000,
            Limits {
                max_instructions: 32,
                max_blocks: 16,
            },
            InstructionSet::X86_32,
            None,
            None,
            AnalysisProfile::Direct,
        )
        .unwrap()
    }

    #[test]
    fn ppu_symbol_extent_preserves_call_and_external_fallthrough() {
        struct PpuCode(TestCode);

        impl CodeSource for PpuCode {
            fn is_executable_address(&self, address: u64) -> bool {
                self.0.is_executable_address(address)
            }

            fn read_code(&self, address: u64, max_len: usize) -> Result<Vec<u8>> {
                self.0.read_code(address, max_len)
            }

            fn ppu_symbol_end(&self, entry: u64) -> Option<u64> {
                (entry == 0x1000).then_some(0x1008)
            }
        }

        let code = PpuCode(TestCode(
            [0x4800_0009_u32, 0x6000_0000, 0x4e80_0020]
                .into_iter()
                .flat_map(u32::to_be_bytes)
                .collect(),
        ));
        let graph = analyze_with_isa(
            &code,
            0x1000,
            Limits {
                max_instructions: 32,
                max_blocks: 16,
            },
            InstructionSet::Cell(crate::cell_decode::CellIsa::Ppu),
            None,
            None,
            AnalysisProfile::Current,
        )
        .unwrap();
        assert_eq!(graph.status, AnalysisStatus::Partial);
        assert_eq!(graph.instruction_count, 2);
        assert_eq!(graph.call_targets, [0x1008]);
        assert_eq!(graph.blocks[0].instructions[0].flow, "call");
        assert_eq!(graph.blocks[0].instructions[0].successors[..], [0x1004]);
        assert_eq!(graph.blocks[0].successors[..], [0x1008]);
        assert!(
            graph
                .warnings
                .iter()
                .any(|warning| warning.contains("outside the PPU symbol extent"))
        );
    }

    fn analyze_x64(code: &TestCode, entry: u64, cut: &BTreeMap<u64, String>) -> FunctionGraph {
        analyze_refined(
            code,
            entry,
            Limits {
                max_instructions: 64,
                max_blocks: 16,
            },
            InstructionSet::X86,
            &[],
            cut,
            None,
            AnalysisProfile::Current,
        )
        .unwrap()
    }

    /// Test code that reads as the code of a PE image.
    struct PeCode(TestCode);

    impl CodeSource for PeCode {
        fn is_executable_address(&self, address: u64) -> bool {
            self.0.is_executable_address(address)
        }

        fn read_code(&self, address: u64, max_len: usize) -> Result<Vec<u8>> {
            self.0.read_code(address, max_len)
        }

        fn windows_system_services(&self) -> bool {
            true
        }
    }

    #[test]
    fn system_calls_return_to_the_next_instruction_only_from_profile_v46() {
        // An ntdll stub (Windows 10 layout):
        // 0x1000: mov r10, rcx            4c 8b d1
        // 0x1003: mov eax, 0x55           b8 55 00 00 00
        // 0x1008: syscall                 0f 05
        // 0x100a: int 2Eh                 cd 2e
        // 0x100c: ret                     c3
        let bytes = vec![
            0x4c, 0x8b, 0xd1, 0xb8, 0x55, 0, 0, 0, 0x0f, 0x05, 0xcd, 0x2e, 0xc3,
        ];
        let flows = |graph: &FunctionGraph| {
            graph
                .blocks
                .iter()
                .flat_map(|block| &block.instructions)
                .map(|record| (record.address, record.flow.clone()))
                .collect::<Vec<_>>()
        };
        fn run(code: &impl CodeSource, profile: AnalysisProfile) -> FunctionGraph {
            analyze_refined(
                code,
                0x1000,
                Limits {
                    max_instructions: 16,
                    max_blocks: 8,
                },
                InstructionSet::X86,
                &[],
                &BTreeMap::new(),
                None,
                profile,
            )
            .unwrap()
        }
        let pe = PeCode(TestCode(bytes.clone()));
        let current = run(&pe, AnalysisProfile::Current);
        // Both kernel entries continue; the stub ends at its RET.
        assert_eq!(
            flows(&current),
            [
                (0x1000, "next".into()),
                (0x1003, "next".into()),
                (0x1008, "next".into()),
                (0x100a, "next".into()),
                (0x100c, "return".into()),
            ]
        );
        assert_eq!(current.status, AnalysisStatus::Complete);
        // Outside a PE image INT 2Eh is a plain software interrupt.
        let elf = run(&TestCode(bytes.clone()), AnalysisProfile::Current);
        assert_eq!(flows(&elf)[3], (0x100a, "trap".into()));
        assert_eq!(elf.status, AnalysisStatus::Partial);
        // Profiles up to v45 keep their shipped graphs: SYSCALL is a call
        // without a target and INT 2Eh a trap.
        let shipped = run(&pe, AnalysisProfile::PreFunctionBounds);
        let shipped_flows = flows(&shipped);
        assert_eq!(shipped_flows[2], (0x1008, "call".into()));
        assert_eq!(shipped_flows[3], (0x100a, "trap".into()));
        assert_eq!(shipped.status, AnalysisStatus::Partial);
    }

    #[test]
    fn a_jump_to_another_declared_function_is_a_tail_jump_and_not_followed() {
        // 0x1000: mov ecx, 7 ; jmp 0x1010 (e9 rel32 = 0x1010 - 0x100a = 6)
        // 0x1010: xor eax, eax ; ret      (another function, declared)
        let mut bytes = vec![0xcc; 0x20];
        bytes[..10].copy_from_slice(&[0xb9, 7, 0, 0, 0, 0xe9, 6, 0, 0, 0]);
        bytes[0x10..0x13].copy_from_slice(&[0x31, 0xc0, 0xc3]);
        let code = TestCode(bytes);
        let inlined = analyze_x64(&code, 0x1000, &BTreeMap::new());
        assert_eq!(inlined.blocks.len(), 2);
        let declared = BTreeMap::from([(0x1000, Some(0x100a)), (0x1010, Some(0x1013))]);
        let read = |address: u64| {
            code.is_executable_address(address)
                .then(|| code.read_code(address, 1).ok())
                .flatten()
        };
        let found = select_tail_jumps(&inlined, &declared, false, read, InstructionSet::X86);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].0, 0x1005);
        assert!(found[0].1.starts_with(TAIL_JUMP_WARNING_PREFIX));
        let cut: BTreeMap<u64, String> = found.into_iter().collect();
        let graph = analyze_x64(&code, 0x1000, &cut);
        assert_eq!(graph.blocks.len(), 1);
        // The jump keeps its target as its successor; no block holds it.
        assert_eq!(graph.blocks[0].successors[..], [0x1010]);
        assert_eq!(graph.status, AnalysisStatus::Complete);
        assert!(
            graph
                .warnings
                .iter()
                .any(|w| w.starts_with(TAIL_JUMP_WARNING_PREFIX))
        );
        // Undeclared, the target is part of this function as before.
        let none = select_tail_jumps(&inlined, &BTreeMap::new(), false, read, InstructionSet::X86);
        assert!(none.is_empty());
    }

    #[test]
    fn a_declared_start_also_entered_by_a_conditional_branch_is_followed() {
        // 0x1000: test ecx, ecx ; je 0x1010 ; jmp 0x1010 â€” a cold part is
        // entered by a conditional branch too.
        let mut bytes = vec![0xcc; 0x20];
        bytes[..9].copy_from_slice(&[0x85, 0xc9, 0x74, 0x0c, 0xe9, 0x07, 0, 0, 0]);
        bytes[0x10] = 0xc3;
        let code = TestCode(bytes);
        let graph = analyze_x64(&code, 0x1000, &BTreeMap::new());
        let declared = BTreeMap::from([(0x1010, Some(0x1011))]);
        let read = |address: u64| {
            code.is_executable_address(address)
                .then(|| code.read_code(address, 1).ok())
                .flatten()
        };
        assert!(select_tail_jumps(&graph, &declared, false, read, InstructionSet::X86).is_empty());
    }

    /// Whether the jump that ends `code` (at 0x1000, entry) to the declared
    /// start 0x1040 (a `ret`) is taken as a tail jump.
    fn tail_jump_after(code: &[u8]) -> bool {
        let mut bytes = vec![0xcc; 0x48];
        bytes[..code.len()].copy_from_slice(code);
        let jump = 0x1000 + code.len() as u64;
        let rel = 0x1040 - (jump + 5);
        bytes[code.len()] = 0xe9;
        bytes[code.len() + 1..code.len() + 5].copy_from_slice(&(rel as u32).to_le_bytes());
        bytes[0x40] = 0xc3;
        let code = TestCode(bytes);
        let graph = analyze_x64(&code, 0x1000, &BTreeMap::new());
        let declared = BTreeMap::from([(0x1000, Some(jump + 5)), (0x1040, Some(0x1041))]);
        let read = |address: u64| {
            code.is_executable_address(address)
                .then(|| code.read_code(address, 1).ok())
                .flatten()
        };
        let found = select_tail_jumps(&graph, &declared, true, read, InstructionSet::X86);
        assert!(found.iter().all(|(address, _)| *address == jump));
        !found.is_empty()
    }

    #[test]
    fn only_a_jump_with_the_stack_pointer_as_at_entry_is_a_tail_jump() {
        // With this function's frame still allocated, the code at the
        // target continues this function (a separated cold part with an
        // unwind row of its own): it is followed, not cut.
        // push rbx ; sub rsp, 0x20
        assert!(!tail_jump_after(&[0x53, 0x48, 0x83, 0xec, 0x20]));
        // push rbx ; sub rsp, 0x20 ; add rsp, 0x20 (the push stays)
        assert!(!tail_jump_after(&[
            0x53, 0x48, 0x83, 0xec, 0x20, 0x48, 0x83, 0xc4, 0x20
        ]));
        // push rbx ; sub rsp, 0x20 ; add rsp, 0x20 ; pop rbx
        assert!(tail_jump_after(&[
            0x53, 0x48, 0x83, 0xec, 0x20, 0x48, 0x83, 0xc4, 0x20, 0x5b
        ]));
        // MSVC: push rbx ; sub rsp, 0x20 ; lea r11, [rsp+0x20] ;
        // mov rsp, r11 ; pop rbx
        assert!(tail_jump_after(&[
            0x53, 0x48, 0x83, 0xec, 0x20, 0x4c, 0x8d, 0x5c, 0x24, 0x20, 0x49, 0x8b, 0xe3, 0x5b
        ]));
        // GCC: push rbp ; mov rbp, rsp ; sub rsp, 0x10 ; leave
        assert!(tail_jump_after(&[
            0x55, 0x48, 0x89, 0xe5, 0x48, 0x83, 0xec, 0x10, 0xc9
        ]));
        // A call returns with the stack pointer as it was: push rbx ;
        // call 0x1046 (e8 rel32: 0x1046 - 0x1006) ; pop rbx
        assert!(tail_jump_after(&[0x53, 0xe8, 0x40, 0, 0, 0, 0x5b]));
        // An unknown write to the stack pointer: and rsp, -16
        assert!(!tail_jump_after(&[0x48, 0x83, 0xe4, 0xf0]));
        // `leave` without a known frame pointer: mov rbp, rax ; leave
        assert!(!tail_jump_after(&[0x48, 0x89, 0xc5, 0xc9]));
    }

    #[test]
    fn a_thunk_and_a_padded_pe_leaf_target_are_inferred_tail_jumps() {
        // 0x1000: ret (16 bytes of int3 after it); 0x1010: jmp 0x1000 as
        // the first instruction (eb ee: 0x1012 - 0x12).
        let mut bytes = vec![0xcc; 0x30];
        bytes[0] = 0xc3;
        bytes[0x10..0x12].copy_from_slice(&[0xeb, 0xee]);
        // 0x1020: mov eax, 1 ; jmp 0x1010 (eb e9: 0x1027 - 0x17), a start
        // 16-byte aligned right after int3 padding.
        bytes[0x20..0x27].copy_from_slice(&[0xb8, 1, 0, 0, 0, 0xeb, 0xe9]);
        let code = TestCode(bytes);
        let read = |address: u64| {
            code.is_executable_address(address)
                .then(|| code.read_code(address, 1).ok())
                .flatten()
        };
        let thunk = analyze_x64(&code, 0x1010, &BTreeMap::new());
        let found = select_tail_jumps(&thunk, &BTreeMap::new(), false, read, InstructionSet::X86);
        assert_eq!(found.len(), 1);
        assert!(
            found[0]
                .1
                .contains("inferred: the function's first instruction")
        );
        // A jump later in a PE leaf to a 16-byte aligned start after int3.
        let leaf = analyze_x64(&code, 0x1020, &BTreeMap::new());
        let found = select_tail_jumps(&leaf, &BTreeMap::new(), true, read, InstructionSet::X86);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].0, 0x1025);
        assert!(found[0].1.contains("int3 padding"));
        // Not from an ELF function, and not when the target follows code.
        assert!(
            select_tail_jumps(&leaf, &BTreeMap::new(), false, read, InstructionSet::X86).is_empty()
        );
    }

    #[test]
    fn aarch64_tail_jump_requires_restored_stack_and_cuts_declared_callee() {
        // 0x1000: stp x29, x30, [sp, #-16]!  (0xa9bf7bfd)
        // 0x1004: mov x29, sp                (0x910003fd)
        // 0x1008: ldp x29, x30, [sp], #16    (0xa8c17bfd)
        // 0x100c: b 0x1020                   (0x14000005)
        // 0x1010: stp x29, x30, [sp, #-16]!  (0xa9bf7bfd) -- stack NOT restored before jump
        // 0x1014: b 0x1020                   (0x14000003)
        // 0x1018: nop; nop
        // 0x1020: ret                        (0xd65f03c0)
        let words: [u32; 9] = [
            0xa9bf_7bfd,
            0x9100_03fd,
            0xa8c1_7bfd,
            0x1400_0005,
            0xa9bf_7bfd,
            0x1400_0003,
            0xd503_201f,
            0xd503_201f,
            0xd65f_03c0,
        ];
        let bytes: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        let code = TestCode(bytes);
        let declared = BTreeMap::from([
            (0x1000, Some(0x1010)),
            (0x1010, Some(0x1020)),
            (0x1020, Some(0x1024)),
        ]);
        let limits = Limits {
            max_instructions: 64,
            max_blocks: 16,
        };
        let restored = analyze_seeded(
            &code,
            0x1000,
            &[],
            limits,
            InstructionSet::Aarch64,
            &[],
            &BTreeMap::new(),
            None,
            AnalysisProfile::Current,
        )
        .expect("analyzes restored AArch64 tail jump");
        let found = select_tail_jumps(
            &restored,
            &declared,
            false,
            |_| None,
            InstructionSet::Aarch64,
        );
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].0, 0x100c);
        assert!(found[0].1.starts_with(TAIL_JUMP_WARNING_PREFIX));

        let unpopped = analyze_seeded(
            &code,
            0x1010,
            &[],
            limits,
            InstructionSet::Aarch64,
            &[],
            &BTreeMap::new(),
            None,
            AnalysisProfile::Current,
        )
        .expect("analyzes unpopped AArch64 jump");
        let none = select_tail_jumps(
            &unpopped,
            &declared,
            false,
            |_| None,
            InstructionSet::Aarch64,
        );
        assert!(none.is_empty());
    }

    #[test]
    fn aarch64_stack_offsets_clears_sp_on_wsp_addg_and_mte_writeback() {
        // Each snippet starts at SP=0, runs a single SP-mutating instruction
        // that does not preserve a known offset, then executes `ret`.
        let cases: [(&str, u32); 4] = [
            // add wsp, wsp, #16 (32-bit immediate, zeroes upper 32 bits of SP)
            ("add wsp", 0x1100_43ff),
            // sub wsp, wsp, #16
            ("sub wsp", 0x5100_43ff),
            // addg sp, sp, #16, #1 (MTE tagged pointer arithmetic)
            ("addg sp", 0x9181_07ff),
            // stg x0, [sp, #-16]! (MTE pre-index writeback on SP)
            ("stg pre-index", 0xd921_ffe0),
        ];
        let limits = Limits {
            max_instructions: 16,
            max_blocks: 8,
        };
        for (label, word) in cases {
            let bytes: Vec<u8> = [word, 0xd65f_03c0_u32]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect();
            let code = TestCode(bytes);
            let graph = analyze_seeded(
                &code,
                0x1000,
                &[],
                limits,
                InstructionSet::Aarch64,
                &[],
                &BTreeMap::new(),
                None,
                AnalysisProfile::Current,
            )
            .expect(label);
            let offsets = aarch64_stack_offsets(&graph);
            assert_eq!(offsets.get(&0x1000), Some(&0), "{label} entry");
            assert_eq!(
                offsets.get(&0x1004),
                None,
                "{label} must clear tracked SP offset"
            );
        }
    }

    #[test]
    fn aarch64_tail_jumps_respect_archived_profiles() {
        // Minimal ELF AArch64 image with a thunk at 0x1008 jumping below its
        // entry to 0x1000:
        // 0x1000: ret (0xd65f_03c0)
        // 0x1004: nop (0xd503_201f)
        // 0x1008: b 0x1000 (0x17ff_fffe)
        let words: [u32; 4] = [0xd65f_03c0, 0xd503_201f, 0x17ff_fffe, 0xd503_201f];
        let code: Vec<u8> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        let mut bytes = vec![0_u8; 0x100 + code.len()];
        bytes[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
        bytes[16..18].copy_from_slice(&2_u16.to_le_bytes());
        bytes[18..20].copy_from_slice(&183_u16.to_le_bytes()); // EM_AARCH64
        bytes[24..32].copy_from_slice(&0x1000_u64.to_le_bytes());
        bytes[32..40].copy_from_slice(&64_u64.to_le_bytes());
        bytes[54..56].copy_from_slice(&56_u16.to_le_bytes());
        bytes[56..58].copy_from_slice(&1_u16.to_le_bytes());
        bytes[64..68].copy_from_slice(&1_u32.to_le_bytes());
        bytes[68..72].copy_from_slice(&5_u32.to_le_bytes());
        bytes[72..80].copy_from_slice(&0x100_u64.to_le_bytes());
        bytes[80..88].copy_from_slice(&0x1000_u64.to_le_bytes());
        bytes[96..104].copy_from_slice(&(code.len() as u64).to_le_bytes());
        bytes[104..112].copy_from_slice(&(code.len() as u64).to_le_bytes());
        bytes[0x100..].copy_from_slice(&code);
        let path = std::env::temp_dir().join(format!(
            "zword-analysis-aarch64-tail-profiles-{}.elf",
            std::process::id()
        ));
        std::fs::write(&path, bytes).unwrap();
        let image = Image::open(&path).expect("opens synthetic aarch64 elf");
        let limits = Limits {
            max_instructions: 64,
            max_blocks: 16,
        };
        let current =
            analyze_function_with_profile(&image, 0x1008, limits, AnalysisProfile::Current, None)
                .unwrap();
        assert!(
            current
                .warnings
                .iter()
                .any(|w| w.starts_with(TAIL_JUMP_WARNING_PREFIX)),
            "Current ELF AArch64 splits tail jump: {:?}",
            current.warnings
        );
        let v140 = analyze_function_with_profile(
            &image,
            0x1008,
            limits,
            AnalysisProfile::PreAarch64CalleeEffects,
            None,
        )
        .unwrap();
        assert!(
            v140.warnings
                .iter()
                .any(|w| w.starts_with(TAIL_JUMP_WARNING_PREFIX)),
            "PreAarch64CalleeEffects (v140) keeps ELF AArch64 tail jump: {:?}",
            v140.warnings
        );
        let pre_v128 = analyze_function_with_profile(
            &image,
            0x1008,
            limits,
            AnalysisProfile::PrePeUnwindInCode,
            None,
        )
        .unwrap();
        assert!(
            !pre_v128
                .warnings
                .iter()
                .any(|w| w.starts_with(TAIL_JUMP_WARNING_PREFIX)),
            "PrePeUnwindInCode must not split AArch64 tail jump: {:?}",
            pre_v128.warnings
        );
        drop(image);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn private_proof_traversal_omits_only_instruction_text() {
        for (isa, bytes) in [
            // A call followed by UD2 and RET.
            (
                InstructionSet::X86,
                vec![0xe8, 2, 0, 0, 0, 0x0f, 0x0b, 0xc3],
            ),
            // BL +8, BRK #1, RET.
            (
                InstructionSet::Aarch64,
                vec![2, 0, 0, 0x94, 0x20, 0, 0x20, 0xd4, 0xc0, 3, 0x5f, 0xd6],
            ),
        ] {
            let source = TestCode(bytes);
            let unchanged = BTreeMap::new();
            let cut = BTreeMap::from([(0x1000, format!("{NORETURN_WARNING_PREFIX}test call"))]);
            for noreturn in [&unchanged, &cut] {
                let mut rendered = analyze_seeded(
                    &source,
                    0x1000,
                    &[],
                    NORETURN_PROOF_LIMITS,
                    isa,
                    &[],
                    noreturn,
                    None,
                    AnalysisProfile::Current,
                )
                .unwrap();
                let (private, _) = analyze_seeded_with_text::<false, false>(
                    &source,
                    0x1000,
                    &[],
                    NORETURN_PROOF_LIMITS,
                    isa,
                    &[],
                    noreturn,
                    None,
                    AnalysisProfile::Current,
                    None,
                )
                .unwrap();
                assert!(rendered.instruction_count > 0);
                for record in rendered
                    .blocks
                    .iter_mut()
                    .flat_map(|block| &mut block.instructions)
                {
                    assert!(!record.text.is_empty());
                    record.text.clear();
                }
                assert_eq!(
                    serde_json::to_value(&rendered).unwrap(),
                    serde_json::to_value(&private).unwrap(),
                );
            }
        }
    }

    #[test]
    fn early_stack_failure_requires_a_decoded_direct_call_to_the_proven_target() {
        let slots = BTreeMap::from([(0x1006, 0x2000)]);
        let analyze = |source: &TestCode, early_stack_failure: Option<&BTreeMap<u64, u64>>| {
            traverse_for_refinement(
                source,
                0x1000,
                NORETURN_PROOF_LIMITS,
                InstructionSet::X86,
                &[],
                &BTreeMap::new(),
                None,
                AnalysisProfile::Current,
                false,
                early_stack_failure,
            )
            .unwrap()
        };
        let source = TestCode(vec![0xe8, 1, 0, 0, 0, 0xc3, 0xc3]);
        let old = analyze(&source, None);
        let new = analyze(&source, Some(&slots));
        assert_eq!(old.instruction_count, 2);
        assert_eq!(new.instruction_count, 1);
        assert_eq!(new.call_targets, vec![0x1006]);
        assert!(new.blocks[0].instructions[0].successors.is_empty());
        assert_eq!(
            new.warnings,
            vec![
                "noreturn: call at 0x1000 to 0x1006: it is the import stub of slot 0x2000, and __stack_chk_fail does not return"
            ],
        );
        let other_slots = BTreeMap::from([(0x1007, 0x2000)]);
        let other = analyze(&source, Some(&other_slots));
        assert_eq!(
            serde_json::to_value(old).unwrap(),
            serde_json::to_value(other).unwrap()
        );

        // The conditional branch independently reaches the instruction after the call.
        let shared = TestCode(vec![0x75, 5, 0xe8, 1, 0, 0, 0, 0xc3, 0xc3]);
        let shared_slots = BTreeMap::from([(0x1008, 0x2000)]);
        let shared_new = analyze(&shared, Some(&shared_slots));
        let records: Vec<_> = shared_new
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .collect();
        assert!(
            records
                .iter()
                .any(|record| record.address == 0x1007 && record.flow == "return")
        );
        assert!(
            records
                .iter()
                .any(|record| record.address == 0x1002 && record.successors.is_empty())
        );

        let clipped = TestCode(vec![0xe8, 1, 0, 0]);
        let invalid = analyze(&clipped, Some(&slots));
        assert!(
            !invalid
                .warnings
                .iter()
                .any(|warning| warning.starts_with(NORETURN_WARNING_PREFIX))
        );
    }

    #[test]
    fn deferred_x86_assembly_preserves_original_ip_and_invalid_text() {
        // The first instruction uses its original IP to render the memory
        // operand. The last byte is a truncated two-byte opcode.
        let source = TestCode(vec![0x48, 0x8b, 0x05, 0x22, 0, 0, 0, 0x0f]);
        let traverse = |defer_x86_text| {
            traverse_for_refinement(
                &source,
                0x1000,
                NORETURN_PROOF_LIMITS,
                InstructionSet::X86,
                &[],
                &BTreeMap::new(),
                None,
                AnalysisProfile::Current,
                defer_x86_text,
                None,
            )
            .unwrap()
        };
        let eager = traverse(false);
        let mut deferred = traverse(true);
        let instructions = &deferred.blocks[0].instructions;
        assert_eq!(instructions.len(), 2);
        assert!(instructions[0].text.is_empty());
        assert_eq!(instructions[1].flow, "invalid");
        assert!(!instructions[1].text.is_empty());
        assert_eq!(instructions[1].text, eager.blocks[0].instructions[1].text);

        let mut inconsistent = deferred.clone();
        inconsistent.blocks[0].instructions[0].bytes =
            crate::analysis::RecordBytes::from_hex("00").unwrap();
        assert!(!render_retained_x86_text(&mut inconsistent));

        assert!(render_retained_x86_text(&mut deferred));
        assert_eq!(
            serde_json::to_vec(&deferred).unwrap(),
            serde_json::to_vec(&eager).unwrap()
        );
    }

    #[test]
    fn noreturn_names_leave_out_functions_that_return() {
        // Go panic helpers, as the runtime function table names them.
        for name in [
            "runtime.panicdivide",
            "runtime.panicIndex",
            "runtime.goPanicSliceAcap",
            "runtime.panicBounds64",
            "runtime.gopanic",
            "runtime.throw",
        ] {
            assert!(is_noreturn_name(name, true), "{name}");
        }
        // panicCheck1 and panicCheck2 return unless the fault is inside the
        // runtime; a closure of a noreturn function is its own function.
        for name in [
            "runtime.panicCheck1",
            "runtime.panicCheck2",
            "runtime.throw.func1",
            "runtime.panicmem.func1",
            "runtime.printpanics",
        ] {
            assert!(!is_noreturn_name(name, true), "{name}");
        }
        // Names a program gives its own helpers are import evidence only.
        for name in ["err", "errx", "verr", "verrx", "terminate"] {
            assert!(is_noreturn_name(name, false), "{name}");
            assert!(!is_noreturn_name(name, true), "{name}");
        }
        for name in ["abort", "exit", "__stack_chk_fail", "ExitProcess"] {
            assert!(is_noreturn_name(name, false), "{name}");
            assert!(is_noreturn_name(name, true), "{name}");
        }
        // The SDK does not declare FatalAppExit noreturn: its caller's
        // fallthrough is real code.
        assert!(!is_noreturn_name("FatalAppExitA", false));
        assert!(!is_noreturn_name("FatalAppExitW", false));
        assert!(is_noreturn_name("RaiseFailFastException", false));
        // core::panicking::panic_fmt does not return; the Debug
        // implementation of core::panicking::AssertKind does.
        assert!(is_noreturn_name(
            "_ZN4core9panicking9panic_fmt17h0123456789abcdefE",
            true
        ));
        assert!(!is_noreturn_name(
            "_RNvXs_NtCs1234_4core9panickingNtB5_10AssertKindNtNtB7_3fmt5Debug3fmt",
            true
        ));
    }

    #[test]
    fn thumb_it_tracks_fallthrough_and_rejects_conflicting_entry() {
        let run = |bytes: &[u8], it| {
            analyze_with_isa(
                &TestCode(bytes.to_vec()),
                0x1000,
                Limits {
                    max_instructions: 32,
                    max_blocks: 16,
                },
                InstructionSet::Arm32(ArmMode::Thumb),
                None,
                None,
                if it {
                    AnalysisProfile::PreArm32Transfers
                } else {
                    AnalysisProfile::PreThumbIt
                },
            )
            .unwrap()
        };
        let branch = [0x08, 0xbf, 0x01, 0xe0, 0x70, 0x47, 0x00, 0xbf, 0x70, 0x47];
        let old = run(&branch, false);
        assert_eq!(old.status, AnalysisStatus::Partial);
        assert_eq!(old.instruction_count, 1);
        let graph = run(&branch, true);
        assert_eq!(graph.status, AnalysisStatus::Complete);
        assert_eq!(graph.instruction_count, 4);
        assert_eq!(graph.blocks[0].instructions[0].flow, "thumb_it");
        let predicated = &graph.blocks[0].instructions[1];
        assert_eq!(predicated.flow, "conditional_branch");
        assert_eq!(predicated.successors[..], [0x1008, 0x1004]);
        assert_eq!(
            predicated.thumb_it,
            Some(ThumbItSlot {
                origin: 0x1000,
                condition: 0,
                last: true
            })
        );

        let overlap = [0x00, 0xd0, 0x08, 0xbf, 0x08, 0x46, 0x70, 0x47];
        let graph = run(&overlap, true);
        assert_eq!(graph.status, AnalysisStatus::Partial);
        assert_eq!(graph.instruction_count, 3);
        assert_eq!(graph.blocks[0].successors[..], [0x1002]);
        assert!(
            graph
                .warnings
                .iter()
                .any(|row| row.contains("conflicting Thumb IT context"))
        );
        assert!(graph.blocks.iter().any(|block| {
            block.successors.is_empty()
                && block.instructions.last().is_some_and(|row| {
                    row.address == 0x1004
                        && row.flow == "thumb_it_conflict"
                        && row.thumb_it.is_some_and(|slot| slot.origin == 0x1002)
                })
        }));

        let nested = [0x08, 0xbf, 0x08, 0xbf, 0x70, 0x47];
        let graph = run(&nested, true);
        assert_eq!(graph.status, AnalysisStatus::Partial);
        assert_eq!(graph.instruction_count, 2);
        assert_eq!(graph.blocks[0].instructions[1].flow, "thumb_it_invalid");
        assert!(graph.blocks[0].successors.is_empty());

        let wide_overlap = [0x01, 0xd0, 0x08, 0xbf, 0xaf, 0xf3, 0x00, 0x80, 0x70, 0x47];
        let graph = run(&wide_overlap, true);
        assert_eq!(graph.status, AnalysisStatus::Partial);
        assert_eq!(graph.instruction_count, 2);
        assert_eq!(graph.blocks[0].successors[..], [0x1002]);
    }

    #[test]
    fn i386_go_stack_evidence_requires_an_ordinary_exact_call_target() {
        use crate::go_pclntab::{GoFunction, GoTable};

        let caller = 0x1000;
        let target = 0x1010;
        let entry = |address, table_offset, name: &str| GoFunction {
            address,
            end: address + 0x10,
            table_offset,
            name: Some(name.to_owned()),
            func_id: 0,
            func_id_offset: table_offset + 8,
            flag: 0,
            flag_offset: table_offset + 9,
            args_size: Some(12),
            args_size_offset: table_offset + 12,
            defer_return: None,
            arg_liveness: None,
            input_groups: None,
            stack_pair: None,
            legacy_groups: None,
            legacy_stack_pair: None,
        };
        let mut index = GoImageFunctions {
            table_file_offset: 0x200,
            table: GoTable {
                layout: GoPclnLayout::Go120,
                entries: vec![
                    entry(caller, 0x40, "main.caller"),
                    entry(target, 0x48, "main.callee"),
                ],
                total: 2,
                truncated: false,
                invalid_names: false,
            },
            build_id_range: None,
            recovery_non_code: Ok(Vec::new()),
            stack_abi_version: Some("go1.27.4".to_owned()),
        };
        let evidence = |index: &GoImageFunctions, address, bytes: &[u8]| {
            let isa = InstructionSet::X86_32;
            let mut decoder = InstructionDecoder::new(isa, bytes, address);
            let instruction = decoder.decode();
            go_call_evidence(
                index,
                address,
                instruction.next_ip(address),
                instruction.direct_target(address),
                isa,
                &instruction,
            )
        };
        let direct = &[0xe8, 0x0b, 0, 0, 0];
        let proof = evidence(&index, caller, direct)
            .unwrap()
            .stack_callee
            .unwrap();
        assert_eq!(
            (proof.address, proof.args_size, proof.args_size_file_offset),
            (target, 12, 0x254)
        );
        for (address, bytes) in [
            (caller, &[0xe8, 0x0c, 0, 0, 0][..]), // Into the target.
            (caller, &[0xff, 0xd0]),              // Indirect call.
            (caller, &[0x66, 0xe8, 0x0c, 0]),     // Operand-size override.
            (target - 5, &[0xe8, 0, 0, 0, 0]),    // Call to the next instruction.
        ] {
            assert!(
                evidence(&index, address, bytes)
                    .unwrap()
                    .stack_callee
                    .is_none()
            );
        }
        for flag in [1, 2, 4] {
            index.table.entries[1].flag = flag;
            assert!(
                evidence(&index, caller, direct)
                    .unwrap()
                    .stack_callee
                    .is_none()
            );
        }
        index.table.entries[1].flag = 0;
        index.table.entries[1].func_id = 1;
        assert!(
            evidence(&index, caller, direct)
                .unwrap()
                .stack_callee
                .is_none()
        );
        index.table.entries[1].func_id = 0;
        index.table.entries[1].args_size = None;
        assert!(
            evidence(&index, caller, direct)
                .unwrap()
                .stack_callee
                .is_none()
        );
        index.table.entries[1].args_size = Some(0);
        assert_eq!(
            evidence(&index, caller, direct)
                .unwrap()
                .stack_callee
                .unwrap()
                .args_size,
            0
        );
        index.stack_abi_version = None;
        assert!(
            evidence(&index, caller, direct)
                .unwrap()
                .stack_callee
                .is_none()
        );
        index.build_id_range = Some(caller..target);
        assert!(evidence(&index, caller, direct).is_none());
    }

    #[test]
    fn i386_decodes_legacy_opcodes_and_direct_control_flow() {
        let graph = analyze_i386(&[
            0x40, // inc eax (a REX prefix in 64-bit mode)
            0x75, 0x07, // jne 0x100a
            0xe8, 0x05, 0, 0, 0, // call 0x100d
            0xeb, 0x02, // jmp 0x100c
            0x90, 0x90, 0xc3, 0xc3,
        ]);
        assert_eq!(graph.status, AnalysisStatus::Complete);
        assert_eq!(graph.blocks[0].instructions[0].text, "inc eax");
        assert_eq!(graph.blocks[0].successors[..], [0x100a, 0x1003]);
        assert_eq!(graph.blocks[1].successors[..], [0x100c]);
        assert_eq!(graph.call_targets, [0x100d]);
        assert!(!graph.blocks.iter().any(|block| block.start == 0x100d));
    }

    #[test]
    fn i386_preserves_operand_width_and_rejects_unbacked_decode() {
        let narrow = analyze_i386(&[0x66, 0xe9, 0xfd, 0xef]);
        assert_eq!(narrow.status, AnalysisStatus::Partial);
        assert_eq!(narrow.blocks[0].successors[..], [1]);
        assert!(narrow.warnings[0].contains("outside file-backed executable memory"));

        let truncated = analyze_i386(&[0xe8, 0, 0, 0]);
        assert_eq!(truncated.status, AnalysisStatus::Partial);
        assert_eq!(truncated.blocks[0].instructions[0].flow, "invalid");
        assert!(truncated.call_targets.is_empty());

        let decoded =
            InstructionDecoder::new(InstructionSet::X86_32, &[0xeb, 0x0e], 0xffff_ffff - 1)
                .decode();
        assert_eq!(decoded.direct_target(0xffff_fffe), Some(0x0e));
        assert_eq!(decoded.next_ip(0xffff_fffe), 0);
    }

    #[test]
    fn rejects_table_dispatch_when_a_case_jumps_past_the_guard() {
        use crate::jump_table::{Dispatch, JumpTableEntry, JumpTableEvidence};

        let dispatch = Dispatch {
            jump_address: 0x1001,
            protected_start: 0x1001,
            compare_address: 0x1000,
            evidence: JumpTableEvidence {
                encoding: "x86_64_rip_relative_i32".to_owned(),
                selector: "edi".to_owned(),
                guard_address: 0x1000,
                alternate_guard_address: None,
                extra_guard_addresses: Vec::new(),
                index_remap: None,
                selector_proof: None,
                reentry_guards: Vec::new(),
                default_address: Some(0x1003),
                table_address: 0x2000,
                table_file_offset: 0x2000,
                target_base: None,
                entries: [0x1003, 0x1004]
                    .into_iter()
                    .enumerate()
                    .map(|(index, target_address)| JumpTableEntry {
                        index: index as u32,
                        entry_address: 0x2000 + index as u64 * 4,
                        file_offset: 0x2000 + index as u64 * 4,
                        bytes: String::new(),
                        target_address,
                    })
                    .collect(),
                assumptions: Vec::new(),
            },
        };
        let run = |bytes| {
            analyze_with_isa(
                &TestCode(bytes),
                0x1000,
                Limits {
                    max_instructions: 32,
                    max_blocks: 16,
                },
                InstructionSet::X86,
                Some(&dispatch),
                None,
                AnalysisProfile::Direct,
            )
            .unwrap()
        };
        assert!(
            verified_dispatch(
                &run(vec![0x90, 0xff, 0xe0, 0xc3, 0xc3]),
                &dispatch,
                false,
                false,
                None,
            )
            .is_some()
        );
        let bypass = run(vec![0x90, 0xff, 0xe0, 0xc3, 0xeb, 0xfb]);
        assert_eq!(bypass.status, AnalysisStatus::Complete);
        assert!(verified_dispatch(&bypass, &dispatch, false, false, None).is_none());
        assert!(verified_dispatch(&bypass, &dispatch, true, false, None).is_none());

        // A large function overflowing MAX_WARNINGS with only relaxed
        // warnings ("unresolved indirect call at ...") still verifies its
        // jump table, whereas omitting any non-relaxed warning rejects it.
        let mut overflow_graph = run(vec![0x90, 0xff, 0xe0, 0xc3, 0xc3]);
        overflow_graph.status = AnalysisStatus::Partial;
        let mut tracked = TrackedWarnings::default();
        for i in 0..(MAX_WARNINGS + 8) {
            push_warning(
                &mut tracked,
                format!("unresolved indirect call at 0x{:x}", 0x3000 + i),
            );
        }
        assert!(!tracked.omitted_non_relaxed);
        overflow_graph.warnings = tracked.list;
        assert!(
            verified_dispatch(&overflow_graph, &dispatch, true, false, None).is_some(),
            "relaxed warning overflow must not reject verified jump tables"
        );
        assert!(
            verified_dispatch(&overflow_graph, &dispatch, true, true, None).is_none(),
            "omitting a non-relaxed warning past MAX_WARNINGS must still reject jump tables"
        );
        let mut tracked_bad = TrackedWarnings::default();
        for i in 0..MAX_WARNINGS {
            push_warning(
                &mut tracked_bad,
                format!("unresolved indirect call at 0x{:x}", 0x3000 + i),
            );
        }
        push_warning(&mut tracked_bad, "decoder stopped at 0x4000".to_owned());
        assert!(tracked_bad.omitted_non_relaxed);
    }

    fn analyze_aarch64(words: &[u32]) -> FunctionGraph {
        let bytes = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        analyze_with_isa(
            &TestCode(bytes),
            0x1000,
            Limits {
                max_instructions: 32,
                max_blocks: 16,
            },
            InstructionSet::Aarch64,
            None,
            None,
            AnalysisProfile::Direct,
        )
        .unwrap()
    }

    #[test]
    fn aarch64_graph_tracks_signed_branches_calls_and_returns() {
        let graph = analyze_aarch64(&[
            0x9400_0004, // BL +16, direct call recorded separately
            0xb400_0040, // CBZ x0, +8
            0x17ff_ffff, // B -4
            0xd65f_03c0, // RET
            0xd503_201f, // NOP, callee is outside this graph
        ]);
        assert_eq!(graph.status, AnalysisStatus::Complete);
        assert_eq!(graph.call_targets, [0x1010]);
        assert_eq!(graph.instruction_count, 4);
        assert_eq!(graph.blocks[1].start, 0x1004);
        assert_eq!(graph.blocks[1].successors[..], [0x100c, 0x1008]);
        assert_eq!(graph.blocks[2].successors[..], [0x1004]);
        assert_eq!(graph.blocks[3].instructions[0].bytes, "c0035fd6");
        assert_eq!(graph.blocks[3].instructions[0].flow, "return");
    }

    #[test]
    fn aarch64_graph_marks_indirect_calls_and_branches_partial() {
        let graph = analyze_aarch64(&[
            0xd63f_0000, // BLR x0
            0xd61f_0020, // BR x1
            0xd65f_03c0, // RET, unreachable
        ]);
        assert_eq!(graph.status, AnalysisStatus::Partial);
        assert_eq!(graph.instruction_count, 2);
        assert_eq!(graph.blocks[0].instructions[0].flow, "indirect_call");
        assert_eq!(graph.blocks[0].instructions[1].flow, "indirect_branch");
        assert!(graph.blocks[0].successors.is_empty());
        assert_eq!(graph.warnings.len(), 2);
    }

    #[test]
    fn aarch64_graph_preserves_unsupported_word_and_stops_path() {
        let graph = analyze_aarch64(&[0x04bf_5020, 0xd65f_03c0]); // RDVL x0, #1 (SVE); RET
        assert_eq!(graph.status, AnalysisStatus::Partial);
        assert_eq!(graph.instruction_count, 1);
        assert_eq!(graph.blocks[0].instructions[0].bytes, "2050bf04");
        assert_eq!(graph.blocks[0].instructions[0].flow, "opaque");
    }

    #[test]
    fn nearby_branch_paths_reuse_bounded_reads() {
        use std::cell::Cell;

        struct CountedCode {
            code: TestCode,
            reads: Cell<usize>,
        }

        impl CodeSource for CountedCode {
            fn is_executable_address(&self, address: u64) -> bool {
                self.code.is_executable_address(address)
            }

            fn read_code(&self, address: u64, max_len: usize) -> Result<Vec<u8>> {
                self.reads.set(self.reads.get() + 1);
                self.code.read_code(address, max_len)
            }
        }

        // Each JNE skips two NOPs. Both edges stay inside one read window.
        let mut bytes = [0x75, 2, 0x90, 0x90].repeat(128);
        bytes.push(0xc3);
        // Keep enough bytes after RET to reuse the window on the final paths.
        bytes.extend([0xcc; 15]);
        let source = CountedCode {
            code: TestCode(bytes),
            reads: Cell::new(0),
        };
        let graph = analyze_with_source(
            &source,
            0x1000,
            Limits {
                max_instructions: 512,
                max_blocks: 300,
            },
        )
        .unwrap();
        assert_eq!(graph.status, AnalysisStatus::Complete);
        assert_eq!(graph.instruction_count, 385);
        assert_eq!(graph.blocks.len(), 257);
        assert_eq!(source.reads.get(), 1);
    }

    #[test]
    fn splits_conditional_branch_and_keeps_both_paths() {
        // test eax,eax; je +2; ret; nop; ret
        let code = TestCode(vec![0x85, 0xc0, 0x74, 0x02, 0xc3, 0x90, 0xc3]);
        let graph = analyze_with_source(
            &code,
            0x1000,
            Limits {
                max_instructions: 32,
                max_blocks: 8,
            },
        )
        .unwrap();
        assert_eq!(graph.status, AnalysisStatus::Complete);
        assert!(graph.blocks.iter().any(|b| b.start == 0x1004));
        assert!(graph.blocks.iter().any(|b| b.start == 0x1006));
        assert_eq!(graph.blocks[0].successors[..], [0x1006, 0x1004]);
    }

    #[test]
    fn instruction_limit_is_explicit() {
        let code = TestCode(vec![0x90; 64]);
        let graph = analyze_with_source(
            &code,
            0x1000,
            Limits {
                max_instructions: 4,
                max_blocks: 8,
            },
        )
        .unwrap();
        assert_eq!(graph.status, AnalysisStatus::Partial);
        assert_eq!(graph.instruction_count, 4);
        assert!(
            graph
                .warnings
                .iter()
                .any(|w| w.contains("instruction limit"))
        );
    }

    #[test]
    fn unconditional_jump_does_not_decode_fallthrough() {
        // jmp +2; unreachable int3; unreachable int3; ret
        let code = TestCode(vec![0xeb, 0x02, 0xcc, 0xcc, 0xc3]);
        let graph = analyze_with_source(
            &code,
            0x1000,
            Limits {
                max_instructions: 32,
                max_blocks: 8,
            },
        )
        .unwrap();
        assert_eq!(graph.status, AnalysisStatus::Complete);
        assert_eq!(graph.instruction_count, 2);
        assert_eq!(graph.blocks[0].successors[..], [0x1004]);
    }

    #[test]
    fn long_straight_line_is_paged_into_bounded_blocks() {
        let mut bytes = vec![0x90; 600];
        bytes.push(0xc3);
        let graph = analyze_with_source(
            &TestCode(bytes),
            0x1000,
            Limits {
                max_instructions: 1000,
                max_blocks: 8,
            },
        )
        .unwrap();
        assert_eq!(graph.status, AnalysisStatus::Complete);
        assert_eq!(graph.blocks.len(), 3);
        assert!(
            graph
                .blocks
                .iter()
                .all(|block| block.instructions.len() <= MAX_INSTRUCTIONS_PER_BLOCK)
        );
        assert_eq!(graph.blocks[0].successors[..], [0x1100]);
    }

    #[test]
    fn overlapping_branch_target_is_partial() {
        // je into the middle of the following three-byte MOV.
        let code = TestCode(vec![0x74, 0x01, 0x48, 0x89, 0xc0, 0xc3]);
        let graph = analyze_with_source(
            &code,
            0x1000,
            Limits {
                max_instructions: 32,
                max_blocks: 8,
            },
        )
        .unwrap();
        assert_eq!(graph.status, AnalysisStatus::Partial);
        assert!(
            graph
                .warnings
                .iter()
                .any(|warning| warning.contains("overlap"))
        );
    }

    #[test]
    fn block_limit_keeps_entry_and_consistent_counts() {
        let mut bytes = vec![0x90; 256];
        bytes.extend_from_slice(&[0xe8, 0, 0, 0, 0]); // call after first block
        bytes.push(0xc3);
        let graph = analyze_with_source(
            &TestCode(bytes),
            0x1000,
            Limits {
                max_instructions: 1000,
                max_blocks: 1,
            },
        )
        .unwrap();
        assert_eq!(graph.status, AnalysisStatus::Partial);
        assert_eq!(graph.blocks.len(), 1);
        assert_eq!(graph.blocks[0].start, 0x1000);
        assert_eq!(graph.instruction_count, 256);
        assert!(graph.call_targets.is_empty());
    }

    #[test]
    fn caller_limits_have_hard_ceiling() {
        let code = TestCode(vec![0xc3]);
        assert!(
            analyze_with_source(
                &code,
                0x1000,
                Limits {
                    max_instructions: HARD_MAX_INSTRUCTIONS + 1,
                    max_blocks: 1
                },
            )
            .is_err()
        );
        assert!(
            analyze_with_source(
                &code,
                0x1000,
                Limits {
                    max_instructions: 1,
                    max_blocks: HARD_MAX_BLOCKS + 1
                },
            )
            .is_err()
        );
    }

    #[test]
    fn warning_inventory_is_bounded() {
        let mut bytes = vec![0xff, 0xd0].repeat(MAX_WARNINGS + 20); // call rax
        bytes.push(0xc3);
        let graph = analyze_with_source(
            &TestCode(bytes),
            0x1000,
            Limits {
                max_instructions: 1000,
                max_blocks: 8,
            },
        )
        .unwrap();
        assert_eq!(graph.status, AnalysisStatus::Partial);
        assert!(graph.warnings.len() <= MAX_WARNINGS + 1);
        assert!(
            graph
                .warnings
                .iter()
                .any(|warning| warning.contains("additional warnings omitted"))
        );
    }

    fn slot_block(start: u64, words: &[u32]) -> Block {
        let instructions = words
            .iter()
            .enumerate()
            .map(|(index, word)| InstructionRecord {
                address: start + index as u64 * 4,
                size: 4,
                bytes: crate::analysis::RecordBytes::from_hex(&hex(&word.to_le_bytes())).unwrap(),
                text: String::new(),
                flow: Default::default(),
                successors: smallvec::SmallVec::new(),
                thumb_it: None,
                jump_table: None,
                go_call: None,
                pe_import: None,
                xbe_kernel_import: None,
            })
            .collect();
        Block {
            start,
            instructions,
            successors: smallvec::SmallVec::new(),
        }
    }

    /// The three AArch64 stub shapes, encoded by hand from the A64
    /// instruction tables (ADRP, ADD immediate, LDR unsigned offset, BR,
    /// BRAA). The slot is the page ADRP computes plus the offsets.
    #[test]
    fn aarch64_slot_jumps_follow_plt_and_mach_o_stub_shapes() {
        // adrp x16, +1 page; ldr x17, [x16, #0x18]; add x16, x16, #0x18; br x17
        // (an ELF PLT entry at 0x1000: page 0x2000, slot 0x2018).
        let adrp_x16 = 0x9000_0010 | (1 << 29);
        let ldr_x17 = 0xf940_0000 | (3 << 10) | (16 << 5) | 17;
        let add_x16 = 0x9100_0000 | (0x18 << 10) | (16 << 5) | 16;
        let br_x17 = 0xd61f_0000 | (17 << 5);
        let plt = slot_block(0x1000, &[adrp_x16, ldr_x17, add_x16, br_x17]);
        let found = aarch64_slot_jump(&plt, 3).expect("PLT slot");
        assert_eq!(found.slot_address, 0x2018);
        assert_eq!(found.load_address, 0x1004);
        assert_eq!(found.setup_address, Some(0x1000));
        // __stubs: adrp x16, +2 pages; ldr x16, [x16, #0x20]; br x16.
        let adrp = 0x9000_0010 | (2 << 29);
        let ldr_x16 = 0xf940_0000 | (4 << 10) | (16 << 5) | 16;
        let br_x16 = 0xd61f_0000 | (16 << 5);
        let stub = slot_block(0x5ff8, &[adrp, ldr_x16, br_x16]);
        // 0x5ff8 is on page 0x5000: two pages on is 0x7000, plus 0x20.
        assert_eq!(
            aarch64_slot_jump(&stub, 2).map(|found| found.slot_address),
            Some(0x7020)
        );
        // __auth_stubs: adrp x17, +1 page; add x17, x17, #0xb78;
        // ldr x16, [x17]; braa x16, x17.
        let adrp_x17 = 0x9000_0011 | (1 << 29);
        let add_x17 = 0x9100_0000 | (0xb78 << 10) | (17 << 5) | 17;
        let ldr_x16_x17 = 0xf940_0000 | (17 << 5) | 16;
        let braa = 0xd71f_0800 | (16 << 5) | 17;
        let auth = slot_block(0x3000, &[adrp_x17, add_x17, ldr_x16_x17, braa]);
        assert_eq!(
            aarch64_slot_jump(&auth, 3).map(|found| found.slot_address),
            Some(0x4b78)
        );
        // The branch must use the loaded register, and the chain must be
        // unbroken.
        let wrong = slot_block(0x1000, &[adrp_x16, ldr_x17, add_x16, br_x16]);
        assert_eq!(aarch64_slot_jump(&wrong, 3), None);
        let other = 0xaa01_03e0; // mov x0, x1
        let broken = slot_block(0x1000, &[adrp_x16, other, ldr_x17, br_x17]);
        assert_eq!(aarch64_slot_jump(&broken, 3), None);
        let mut gap = slot_block(0x1000, &[adrp_x16, ldr_x17, add_x16, br_x17]);
        gap.instructions[3].address += 4;
        assert_eq!(aarch64_slot_jump(&gap, 3), None);
    }

    /// `jmp qword ptr [rip+disp32]` with and without the BND prefix that
    /// `.plt.sec` entries carry; the slot is the next address plus disp32.
    #[test]
    fn x86_slot_jumps_accept_bnd_and_reject_other_forms() {
        let record = |address: u64, bytes: &[u8]| InstructionRecord {
            address,
            size: bytes.len() as u32,
            bytes: crate::analysis::RecordBytes::from_hex(&hex(bytes)).unwrap(),
            text: String::new(),
            flow: "indirect_branch".into(),
            successors: smallvec::SmallVec::new(),
            thumb_it: None,
            jump_table: None,
            go_call: None,
            pe_import: None,
            xbe_kernel_import: None,
        };
        // 0xad94: bnd jmp [rip+0x5cb66] -> 0xad94 + 7 + 0x5cb66 = 0x67901.
        let found = x86_slot_jump(&record(0xad94, &[0xf2, 0xff, 0x25, 0x66, 0xcb, 0x05, 0x00]));
        assert_eq!(found.map(|found| found.slot_address), Some(0x67901));
        // jmp [rip-0x10] at 0x3000 -> 0x3006 - 0x10 = 0x2ff6.
        let found = x86_slot_jump(&record(0x3000, &[0xff, 0x25, 0xf0, 0xff, 0xff, 0xff]));
        assert_eq!(found.map(|found| found.slot_address), Some(0x2ff6));
        for bytes in [
            &[0xff, 0xe0][..],               // jmp rax
            &[0xff, 0x24, 0xc5, 0, 0, 0, 0], // jmp [rax*8+0]
            &[0x64, 0xff, 0x25, 0, 0, 0, 0], // fs: segment override
            &[0xff, 0x2d, 0, 0, 0, 0],       // far jump
        ] {
            assert_eq!(x86_slot_jump(&record(0x3000, bytes)), None, "{bytes:x?}");
        }
    }

    /// Go ABI evidence from runtime table rows: a flagless callee is
    /// compiled Go, an assembly callee is not unless the runtime declares it
    /// `<ABIInternal>`, morestack needs the LR copy before it, and the write
    /// barriers are named. Flags follow `internal/abi.FuncFlag`: TopFrame 1,
    /// SPWrite 2, Asm 4.
    #[test]
    fn go_abi_evidence_names_compiled_assembly_and_runtime_callees() {
        use crate::go_pclntab::{GoFunction, GoTable};
        let row = |address: u64, name: &str, flag: u8| GoFunction {
            address,
            end: address + 0x40,
            table_offset: address / 4,
            name: Some(name.to_owned()),
            func_id: 0,
            func_id_offset: address / 4 + 1,
            flag,
            flag_offset: address / 4 + 2,
            args_size: Some(0),
            args_size_offset: address / 4 + 3,
            defer_return: None,
            arg_liveness: None,
            input_groups: None,
            stack_pair: None,
            legacy_groups: None,
            legacy_stack_pair: None,
        };
        let index = GoImageFunctions {
            table_file_offset: 0x10000,
            table: GoTable {
                layout: GoPclnLayout::Go120,
                entries: vec![
                    row(0x1000, "main.caller", 0),
                    row(0x2000, "main.callee", 0),
                    row(0x3000, "runtime.morestack_noctxt", 6),
                    row(0x4000, "runtime.gcWriteBarrier2", 4),
                    row(0x5000, "runtime.memmove", 4),
                    row(0x6000, "runtime.systemstack", 6),
                    // An assembly caller and the ABI0 wrapper it calls: the
                    // wrapper is compiled code without flags whose entry
                    // takes stack arguments (Go internal ABI document).
                    row(0x7000, "runtime.cgocallback", 4),
                    row(0x8000, "runtime.cgocallbackg.abi0", 0),
                ],
                total: 8,
                truncated: false,
                invalid_names: false,
            },
            build_id_range: None,
            recovery_non_code: Ok(Vec::new()),
            stack_abi_version: None,
        };
        // bl from 0x1000 + 4 * index to each target, after `mov x3, x30`.
        let bl = |from: u64, to: u64| 0x9400_0000 | (((to - from) / 4) as u32 & 0x03ff_ffff);
        let mov_x3_x30 = 0xaa1e_03e3;
        let blr_x1 = 0xd63f_0020;
        let words = [
            bl(0x1000, 0x2000),
            bl(0x1004, 0x4000),
            bl(0x1008, 0x5000),
            bl(0x100c, 0x6000),
            mov_x3_x30,
            bl(0x1014, 0x3000),
            bl(0x1018, 0x3000), // morestack without the LR copy before it
            blr_x1,
        ];
        let mut block = slot_block(0x1000, &words);
        for (index, record) in block.instructions.iter_mut().enumerate() {
            record.flow = if index == 4 {
                "next"
            } else if index == 7 {
                "indirect_call"
            } else {
                "call"
            }
            .into();
            if index != 4 {
                record.go_call = Some(Box::new(GoCallEvidence {
                    layout: GoPclnLayout::Go120,
                    caller_entry: 0x1000,
                    caller_table_entry_file_offset: 0,
                    callee: None,
                    stack_callee: None,
                    abi: None,
                }));
            }
        }
        let mut graph = FunctionGraph {
            schema_version: 2,
            exception_cleanup: None,
            stage: String::new(),
            format: "elf".to_owned(),
            architecture: "aarch64".to_owned(),
            arm_mode: None,
            entry: 0x1000,
            limits: Limits {
                max_instructions: 64,
                max_blocks: 8,
            },
            status: AnalysisStatus::Complete,
            boundary_confidence: BoundaryConfidence::Unknown,
            instruction_count: words.len(),
            blocks: vec![block],
            call_targets: Vec::new(),
            warnings: Vec::new(),
        };
        annotate_go_abi(&mut graph, &index, InstructionSet::Aarch64);
        let abi = |position: usize| {
            graph.blocks[0].instructions[position]
                .go_call
                .as_ref()
                .and_then(|evidence| evidence.abi.as_deref())
                .cloned()
        };
        let address = |row: &Option<GoFunctionRow>| row.as_ref().map(|row| row.address);
        let callee = abi(0).expect("compiled callee");
        assert_eq!(address(&callee.compiled_callee), Some(0x2000));
        // 0x10000 + 0x2000 / 4 + 2: the flag byte of the callee's row.
        assert_eq!(
            callee
                .compiled_callee
                .as_ref()
                .map(|row| row.function_flags_file_offset),
            Some(0x10802)
        );
        let barrier = abi(1).expect("write barrier");
        assert_eq!(address(&barrier.write_barrier_callee), Some(0x4000));
        assert_eq!(barrier.compiled_callee, None);
        assert_eq!(
            address(&abi(2).expect("memmove").abi_internal_assembly_callee),
            Some(0x5000)
        );
        assert_eq!(abi(3), None, "an assembly callee without a known ABI");
        assert_eq!(
            address(&abi(5).expect("morestack").morestack_callee),
            Some(0x3000)
        );
        assert_eq!(abi(6), None, "morestack without the link register copy");
        assert_eq!(
            address(&abi(7).expect("indirect").compiled_caller),
            Some(0x1000)
        );
        // From the assembly caller, neither the flagless callee nor an
        // indirect call is ABIInternal by these rows.
        let mut block = slot_block(0x7000, &[bl(0x7000, 0x8000), blr_x1]);
        for (index, record) in block.instructions.iter_mut().enumerate() {
            record.flow = if index == 0 { "call" } else { "indirect_call" }.into();
            record.go_call = Some(Box::new(GoCallEvidence {
                layout: GoPclnLayout::Go120,
                caller_entry: 0x7000,
                caller_table_entry_file_offset: 0,
                callee: None,
                stack_callee: None,
                abi: None,
            }));
        }
        graph.entry = 0x7000;
        graph.blocks = vec![block];
        annotate_go_abi(&mut graph, &index, InstructionSet::Aarch64);
        let abi = |position: usize| {
            graph.blocks[0].instructions[position]
                .go_call
                .as_ref()
                .and_then(|evidence| evidence.abi.clone())
        };
        assert_eq!(abi(0), None, "an ABI0 wrapper called from assembly");
        assert_eq!(abi(1), None, "an indirect call from assembly");
    }
}

#[cfg(test)]
mod table_proposal_tests {
    use super::*;

    #[test]
    fn rejected_jump_table_proposals_are_bounded_and_the_stop_is_stated() {
        // Finding 2-M3: only accepted tables were counted, so every rejected
        // proposal was one more traversal of the whole function.
        let mut proposals = TableProposals::default();
        let mut traversals = 0;
        for _ in 0..10_000 {
            if !proposals.may_try() {
                break;
            }
            traversals += 1;
            proposals.rejected();
        }
        assert_eq!(traversals, MAX_REJECTED_TABLES);
        let warning = proposals.warning().expect("the stop is reported");
        assert!(
            warning.starts_with(TABLE_PROPOSALS_WARNING_PREFIX),
            "{warning}"
        );
        assert!(
            warning.contains("256 proposed tables were rejected"),
            "{warning}"
        );
        // Below the limit nothing is refused and nothing is reported: the
        // limit covers the accepted-table limit several times over.
        let mut quiet = TableProposals::default();
        for _ in 0..MAX_FUNCTION_TABLES {
            assert!(quiet.may_try());
            quiet.rejected();
        }
        assert!(quiet.may_try());
        assert_eq!(quiet.warning(), None);
    }

    #[test]
    fn high_fanout_call_targets_analyze_and_cap_gracefully() {
        struct FlatCode {
            base: u64,
            bytes: Vec<u8>,
        }
        impl CodeSource for FlatCode {
            fn is_executable_address(&self, address: u64) -> bool {
                address >= self.base && (address - self.base) < self.bytes.len() as u64
            }
            fn read_code(&self, address: u64, max_len: usize) -> Result<Vec<u8>> {
                let offset = (address - self.base) as usize;
                Ok(self.bytes[offset..(offset + max_len).min(self.bytes.len())].to_vec())
            }
        }
        // Synthetic x86-64 function with 1100 distinct direct call targets (> legacy 1024).
        let base = 0x10000_u64;
        let target_base = 0x20_0000_u64;
        let build_fanout = |count: usize| -> Vec<u8> {
            let mut code = Vec::with_capacity(count * 5 + 1);
            for i in 0..count {
                let pc = base + (i * 5) as u64;
                let target = target_base + (i as u64) * 0x10;
                let rel = (target as i64 - (pc + 5) as i64) as i32;
                code.push(0xe8);
                code.extend_from_slice(&rel.to_le_bytes());
            }
            code.push(0xc3);
            code
        };

        let code_1100 = build_fanout(1100);
        let graph = analyze_with_source(
            &FlatCode {
                base,
                bytes: code_1100,
            },
            base,
            Limits {
                max_instructions: 2048,
                max_blocks: 64,
            },
        )
        .expect("1100-callee graph should analyze");
        assert_eq!(graph.status, AnalysisStatus::Complete);
        assert_eq!(graph.call_targets.len(), 1100);
        assert!(graph.warnings.is_empty());

        // Exceeding MAX_CALL_TARGETS degrades to Partial with bounded targets instead of failing.
        let overflow_count = crate::store::MAX_CALL_TARGETS + 5;
        let code_overflow = build_fanout(overflow_count);
        let capped = analyze_with_source(
            &FlatCode {
                base,
                bytes: code_overflow,
            },
            base,
            Limits {
                max_instructions: overflow_count + 16,
                max_blocks: 64,
            },
        )
        .expect("overflow-callee graph should degrade gracefully");
        assert_eq!(capped.status, AnalysisStatus::Partial);
        assert_eq!(capped.call_targets.len(), crate::store::MAX_CALL_TARGETS);
        assert!(
            capped
                .warnings
                .iter()
                .any(|w| w == crate::store::CALL_TARGETS_TRUNCATED_WARNING),
            "expected truncation warning, got {:?}",
            capped.warnings
        );

        // Even when MAX_WARNINGS (128) warnings are already accumulated before
        // finalization, CALL_TARGETS_TRUNCATED_WARNING must not be evicted.
        let mut many_warnings = Vec::new();
        for i in 0..(MAX_WARNINGS + 4) {
            push_warning(&mut many_warnings, format!("synthetic warning {i}"));
        }
        assert_eq!(many_warnings.len(), MAX_WARNINGS + 1);
        let mut decoded = Vec::with_capacity(overflow_count);
        let mut calls = std::collections::BTreeMap::new();
        let mut pc = base;
        for i in 0..overflow_count {
            let target = base + 0x20000 + (i as u64) * 4;
            decoded.push((
                pc,
                InstructionRecord {
                    address: pc,
                    size: 5,
                    bytes: crate::analysis::RecordBytes::from_hex("e800000000").unwrap(),
                    text: format!("call 0x{target:x}"),
                    flow: "call".into(),
                    successors: smallvec::smallvec![pc + 5],
                    thumb_it: None,
                    jump_table: None,
                    go_call: None,
                    pe_import: None,
                    xbe_kernel_import: None,
                },
            ));
            calls.insert(pc, target);
            pc += 5;
        }
        let capped_many = finalize(
            base,
            &[],
            decoded,
            std::collections::BTreeSet::from([base]),
            calls,
            many_warnings,
            false,
            Limits {
                max_instructions: overflow_count + 16,
                max_blocks: 64,
            },
        );
        assert_eq!(capped_many.status, AnalysisStatus::Partial);
        assert_eq!(
            capped_many.call_targets.len(),
            crate::store::MAX_CALL_TARGETS
        );
        assert!(
            capped_many
                .warnings
                .iter()
                .any(|w| w == crate::store::CALL_TARGETS_TRUNCATED_WARNING),
            "CALL_TARGETS_TRUNCATED_WARNING was evicted after MAX_WARNINGS"
        );
    }

    #[test]
    fn constant_argument_proves_conditional_noreturn_and_keeps_returning_call_open() -> Result<()> {
        // Synthetic ELF64 x86-64 image with 3 functions:
        // 0x1000: caller_zero:   xor edi, edi; call 0x1040; ret
        // 0x1020: caller_one:    mov edi, 1;   call 0x1040; ret
        // 0x1040: maybe_die:     push rbp; mov ebp, edi; test ebp, ebp; je 0x104c; pop rbp; ret;
        //                        0x104c: ud2
        let mut code = vec![0x90_u8; 0x80];
        // caller_zero at 0x1000: xor edi, edi (31 ff); call +0x39 (e8 39 00 00 00 -> 0x1040); ret (c3)
        code[0x00..0x08].copy_from_slice(&[0x31, 0xff, 0xe8, 0x39, 0x00, 0x00, 0x00, 0xc3]);
        // caller_one at 0x1020: mov edi, 1 (bf 01 00 00 00); call +0x16 (e8 16 00 00 00 -> 0x1040); ret (c3)
        code[0x20..0x2b].copy_from_slice(&[
            0xbf, 0x01, 0x00, 0x00, 0x00, 0xe8, 0x16, 0x00, 0x00, 0x00, 0xc3,
        ]);
        // maybe_die at 0x1040:
        //   0x1040: 55       push rbp
        //   0x1041: 89 fd    mov ebp, edi
        //   0x1043: 85 ed    test ebp, ebp
        //   0x1045: 74 02    je 0x1049
        //   0x1047: 5d       pop rbp
        //   0x1048: c3       ret
        //   0x1049: 0f 0b    ud2
        code[0x40..0x4b].copy_from_slice(&[
            0x55, 0x89, 0xfd, 0x85, 0xed, 0x74, 0x02, 0x5d, 0xc3, 0x0f, 0x0b,
        ]);

        let elf = crate::strings::fixtures::elf64_code(&code);
        let dir = crate::store::trust::tests::scratch("const-arg-noreturn");
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("sample.elf");
        std::fs::write(&path, &elf)?;
        let image = Image::open(&path)?;
        let base = image
            .info
            .segments
            .iter()
            .find(|s| s.executable)
            .expect("exec segment")
            .address;
        let limits = Limits {
            max_instructions: 256,
            max_blocks: 64,
        };

        // Calling maybe_die with edi == 0 prunes the trailing dead `ret` (proved noreturn).
        let zero_graph = analyze_function(&image, base, limits)?;
        assert!(
            zero_graph
                .warnings
                .iter()
                .any(|w| w.starts_with(NORETURN_WARNING_PREFIX) && w.contains("constant argument")),
            "expected constant-argument noreturn warning, got {:?}",
            zero_graph.warnings
        );
        assert!(
            !zero_graph
                .blocks
                .iter()
                .flat_map(|b| &b.instructions)
                .any(|i| i.flow == "return"),
            "dead ret after maybe_die(0) must be pruned"
        );

        // Calling maybe_die with edi == 1 keeps the fallthrough `ret` reachable.
        let one_graph = analyze_function(&image, base + 0x20, limits)?;
        assert!(
            !one_graph
                .warnings
                .iter()
                .any(|w| w.starts_with(NORETURN_WARNING_PREFIX)),
            "maybe_die(1) must NOT be proved noreturn, got {:?}",
            one_graph.warnings
        );
        assert!(
            one_graph
                .blocks
                .iter()
                .flat_map(|b| &b.instructions)
                .any(|i| i.flow == "return"),
            "ret after maybe_die(1) must stay reachable"
        );

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    /// An ELF x86-64 image of `code` at 0x1000 with an `.eh_frame_hdr` index
    /// and one FDE without a language-specific data area for each of
    /// `functions` (start, length), as GCC, Clang and rustc write them, and a
    /// `.symtab` naming `symbols` (name, start, length) when there are any.
    fn elf64_with_unwind(
        code: &[u8],
        functions: &[(u64, u32)],
        symbols: &[(&str, u64, u64)],
    ) -> Vec<u8> {
        const CODE: u64 = 0x1000;
        let header = CODE + code.len() as u64;
        let header_len = 12 + 8 * functions.len();
        let frame = header + header_len as u64;
        // CIE: version 1, "zR", code alignment 1, data alignment -8, return
        // column 16, pcrel|sdata4; def_cfa rsp+8, offset r16 at cfa-8.
        let cie_body = [
            0, 0, 0, 0, 1, b'z', b'R', 0, 1, 0x78, 16, 1, 0x1b, 0x0c, 7, 8, 0x90, 1, 0, 0,
        ];
        let mut tables = vec![1, 0x1b, 0x03, 0x3b];
        tables.extend(((frame - (header + 4)) as i32).to_le_bytes());
        tables.extend((functions.len() as u32).to_le_bytes());
        let mut frames = (cie_body.len() as u32).to_le_bytes().to_vec();
        frames.extend(cie_body);
        let mut rows = Vec::new();
        for &(start, length) in functions {
            let fde = frame + frames.len() as u64;
            rows.extend(((start as i64 - header as i64) as i32).to_le_bytes());
            rows.extend(((fde - header) as i32).to_le_bytes());
            let mut body = ((fde + 4 - frame) as u32).to_le_bytes().to_vec();
            body.extend(((start as i64 - (fde + 8) as i64) as i32).to_le_bytes());
            body.extend(length.to_le_bytes());
            body.extend([0, 0, 0, 0]); // no augmentation data, then nops
            frames.extend((body.len() as u32).to_le_bytes());
            frames.extend(body);
        }
        tables.extend(rows);
        tables.extend(frames);
        tables.extend([0, 0, 0, 0]);
        let mut loaded = code.to_vec();
        loaded.extend(&tables);
        let mut b = vec![0_u8; 0x100];
        b[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
        b[16..18].copy_from_slice(&2_u16.to_le_bytes());
        b[18..20].copy_from_slice(&62_u16.to_le_bytes());
        b[20..24].copy_from_slice(&1_u32.to_le_bytes());
        b[24..32].copy_from_slice(&CODE.to_le_bytes());
        b[32..40].copy_from_slice(&64_u64.to_le_bytes());
        b[52..54].copy_from_slice(&64_u16.to_le_bytes());
        b[54..56].copy_from_slice(&56_u16.to_le_bytes());
        b[56..58].copy_from_slice(&2_u16.to_le_bytes());
        for (at, kind, flags, offset, address, size) in [
            (64, 1_u32, 5_u32, 0x100_u64, CODE, loaded.len() as u64),
            (
                120,
                0x6474_e550,
                4,
                0x100 + code.len() as u64,
                header,
                header_len as u64,
            ),
        ] {
            b[at..at + 4].copy_from_slice(&kind.to_le_bytes());
            b[at + 4..at + 8].copy_from_slice(&flags.to_le_bytes());
            b[at + 8..at + 16].copy_from_slice(&offset.to_le_bytes());
            b[at + 16..at + 24].copy_from_slice(&address.to_le_bytes());
            b[at + 24..at + 32].copy_from_slice(&address.to_le_bytes());
            b[at + 32..at + 40].copy_from_slice(&size.to_le_bytes());
            b[at + 40..at + 48].copy_from_slice(&size.to_le_bytes());
            b[at + 48..at + 56].copy_from_slice(&0x1000_u64.to_le_bytes());
        }
        b.extend(loaded);
        if symbols.is_empty() {
            return b;
        }
        let mut names = vec![0_u8];
        let mut table = vec![0_u8; 24];
        for &(name, start, length) in symbols {
            table.extend((names.len() as u32).to_le_bytes());
            table.extend([0x12, 0]); // STB_GLOBAL | STT_FUNC, STV_DEFAULT
            table.extend(1_u16.to_le_bytes()); // .text
            table.extend(start.to_le_bytes());
            table.extend(length.to_le_bytes());
            names.extend(name.as_bytes());
            names.push(0);
        }
        let section_names = b"\0.text\0.symtab\0.strtab\0.shstrtab\0";
        let (symtab, strtab, shstrtab) = (
            b.len(),
            b.len() + table.len(),
            b.len() + table.len() + names.len(),
        );
        let headers = shstrtab + section_names.len();
        b.extend(&table);
        b.extend(&names);
        b.extend(section_names);
        b[40..48].copy_from_slice(&(headers as u64).to_le_bytes());
        b[58..60].copy_from_slice(&64_u16.to_le_bytes());
        b[60..62].copy_from_slice(&5_u16.to_le_bytes());
        b[62..64].copy_from_slice(&4_u16.to_le_bytes());
        b.extend([0_u8; 64]);
        // (name, type, flags, address, offset, size, link, info, entry size)
        for (name, kind, flags, address, offset, size, link, info, entry) in [
            (
                1_u32,
                1_u32,
                6_u64,
                CODE,
                0x100_u64,
                code.len() as u64,
                0_u32,
                0_u32,
                0_u64,
            ),
            (7, 2, 0, 0, symtab as u64, table.len() as u64, 3, 1, 24),
            (15, 3, 0, 0, strtab as u64, names.len() as u64, 0, 0, 0),
            (
                23,
                3,
                0,
                0,
                shstrtab as u64,
                section_names.len() as u64,
                0,
                0,
                0,
            ),
        ] {
            b.extend(name.to_le_bytes());
            b.extend(kind.to_le_bytes());
            b.extend(flags.to_le_bytes());
            b.extend(address.to_le_bytes());
            b.extend(offset.to_le_bytes());
            b.extend(size.to_le_bytes());
            b.extend(link.to_le_bytes());
            b.extend(info.to_le_bytes());
            b.extend(1_u64.to_le_bytes());
            b.extend(entry.to_le_bytes());
        }
        b
    }

    #[test]
    fn a_call_that_int3_padding_or_ud2_follows_does_not_return_under_current_only() -> Result<()> {
        // 0x1000 panic_helper: call rax; int3 padding (as rustc's
        //                      `core::panicking` helpers end, a call to the
        //                      panic hook that the linker pads with int3)
        // 0x1010 abort_helper: call rax; ud2 (C after a noreturn call)
        // 0x1020 caller:       test edi, edi; jne 0x102f; call 0x1000;
        //                      mov eax, 1; ret; 0x102f: xor eax, eax; ret
        // 0x1040 caller2:      the same shape around a call of 0x1010.
        let mut code = vec![0xcc_u8; 0x60];
        code[0x00..0x02].copy_from_slice(&[0xff, 0xd0]);
        code[0x10..0x14].copy_from_slice(&[0xff, 0xd0, 0x0f, 0x0b]);
        let caller = |target: u64, at: u64| {
            let rel = (target as i64 - (at + 9) as i64) as i32;
            let mut bytes = vec![0x85, 0xff, 0x75, 0x0b, 0xe8];
            bytes.extend(rel.to_le_bytes());
            bytes.extend([0xb8, 1, 0, 0, 0, 0xc3, 0x31, 0xc0, 0xc3]);
            bytes
        };
        code[0x20..0x32].copy_from_slice(&caller(0x1000, 0x1020));
        code[0x40..0x52].copy_from_slice(&caller(0x1010, 0x1040));
        // As compilers write them, each FDE ends after the function's last
        // instruction; the `int3` bytes after it pad to the next function.
        let functions = [(0x1000, 2), (0x1010, 4), (0x1020, 0x12), (0x1040, 0x12)];
        let bytes = elf64_with_unwind(&code, &functions, &[]);
        let limits = Limits {
            max_instructions: 64,
            max_blocks: 16,
        };
        for (entry, call, after) in [(0x1020, 0x1024, 0x1029), (0x1040, 0x1044, 0x1049)] {
            let reaches = |graph: &FunctionGraph, address: u64| {
                graph
                    .blocks
                    .iter()
                    .flat_map(|block| &block.instructions)
                    .any(|record| record.address == address)
            };
            let noreturn_at = |graph: &FunctionGraph| {
                graph.warnings.iter().any(|warning| {
                    warning.starts_with(NORETURN_WARNING_PREFIX)
                        && warning.contains(&format!("0x{call:x}"))
                        && warning.contains("that a trap follows")
                })
            };
            // A fresh image per profile: proofs are remembered per image.
            let image = Image::open_snapshot_bytes(
                std::path::Path::new("trap.elf"),
                std::sync::Arc::from(bytes.clone()),
            )?;
            let current = analyze_function_with_profile(
                &image,
                entry,
                limits,
                AnalysisProfile::Current,
                None,
            )?;
            assert!(noreturn_at(&current), "{:?}", current.warnings);
            assert!(!reaches(&current, after), "{entry:x}: {:?}", current.blocks);
            let image = Image::open_snapshot_bytes(
                std::path::Path::new("trap.elf"),
                std::sync::Arc::from(bytes.clone()),
            )?;
            let archived = analyze_function_with_profile(
                &image,
                entry,
                limits,
                AnalysisProfile::PreTrapNoReturn,
                None,
            )?;
            assert!(!noreturn_at(&archived), "{:?}", archived.warnings);
            assert!(
                reaches(&archived, after),
                "{entry:x}: {:?}",
                archived.blocks
            );
        }
        Ok(())
    }

    #[test]
    fn a_named_panic_grounds_the_helper_that_calls_it_under_current_only() -> Result<()> {
        // With symbols, as rustc leaves them unless stripped:
        // 0x1000 core::panicking::panic_fmt: call rax; int3 padding. Its
        //        name says it does not return, and that it raises a panic
        //        a handler may catch.
        // 0x1010 core::result::unwrap_failed (a name not known to be
        //        noreturn): call 0x1000; int3 padding
        // 0x1020 caller: test edi, edi; jne 0x102f; call 0x1010;
        //        mov eax, 1; ret; 0x102f: xor eax, eax; ret
        let mut code = vec![0xcc_u8; 0x40];
        code[0x00..0x02].copy_from_slice(&[0xff, 0xd0]);
        code[0x10..0x15].copy_from_slice(&[0xe8, 0xeb, 0xff, 0xff, 0xff]);
        code[0x20..0x32].copy_from_slice(&[
            0x85, 0xff, 0x75, 0x0b, 0xe8, 0xe7, 0xff, 0xff, 0xff, 0xb8, 1, 0, 0, 0, 0xc3, 0x31,
            0xc0, 0xc3,
        ]);
        let bytes = elf64_with_unwind(
            &code,
            &[(0x1000, 2), (0x1010, 5), (0x1020, 0x12)],
            &[
                (
                    "_ZN4core9panicking9panic_fmt17h0123456789abcdefE",
                    0x1000,
                    2,
                ),
                (
                    "_ZN4core6result13unwrap_failed17h0123456789abcdefE",
                    0x1010,
                    5,
                ),
                ("caller", 0x1020, 0x12),
            ],
        );
        let limits = Limits {
            max_instructions: 64,
            max_blocks: 16,
        };
        let reaches_fallthrough = |profile: AnalysisProfile| -> Result<bool> {
            let image = Image::open_snapshot_bytes(
                std::path::Path::new("named.elf"),
                std::sync::Arc::from(bytes.clone()),
            )?;
            assert!(image.noreturn_names().entries.contains_key(&0x1000));
            let graph = analyze_function_with_profile(&image, 0x1020, limits, profile, None)?;
            Ok(graph
                .blocks
                .iter()
                .flat_map(|block| &block.instructions)
                .any(|record| record.address == 0x1029))
        };
        assert!(!reaches_fallthrough(AnalysisProfile::Current)?);
        assert!(reaches_fallthrough(AnalysisProfile::PreTrapNoReturn)?);
        Ok(())
    }

    /// Whether the fallthrough after the call of a [`caller_of`] at `caller`
    /// (at `caller + 9`) is still reached, under `profile`.
    fn reaches_after_call(bytes: &[u8], caller: u64, profile: AnalysisProfile) -> Result<bool> {
        let image = Image::open_snapshot_bytes(
            std::path::Path::new("trap.elf"),
            std::sync::Arc::from(bytes.to_vec()),
        )?;
        let limits = Limits {
            max_instructions: 64,
            max_blocks: 16,
        };
        let graph = analyze_function_with_profile(&image, caller, limits, profile, None)?;
        Ok(graph
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .any(|record| record.address == caller + 9))
    }

    /// A caller at `at` of `target`: test edi, edi; jne +11; call target;
    /// mov eax, 1; ret; xor eax, eax; ret.
    fn caller_of(target: u64, at: u64) -> Vec<u8> {
        let rel = (target as i64 - (at + 9) as i64) as i32;
        let mut bytes = vec![0x85, 0xff, 0x75, 0x0b, 0xe8];
        bytes.extend(rel.to_le_bytes());
        bytes.extend([0xb8, 1, 0, 0, 0, 0xc3, 0x31, 0xc0, 0xc3]);
        bytes
    }

    #[test]
    fn an_interrupt_that_returns_or_a_breakpoint_inside_a_function_proves_nothing() -> Result<()> {
        // 0x1000: call rax; int 0x80; ret (a 32-bit system call, which
        //         returns to the next instruction)
        // 0x1010: call rax; int3; mov eax, 1; ret (`__builtin_debugtrap`,
        //         inside the function's declared extent)
        let mut code = vec![0xcc_u8; 0x60];
        code[0x00..0x05].copy_from_slice(&[0xff, 0xd0, 0xcd, 0x80, 0xc3]);
        code[0x10..0x19].copy_from_slice(&[0xff, 0xd0, 0xcc, 0xb8, 1, 0, 0, 0, 0xc3]);
        code[0x20..0x32].copy_from_slice(&caller_of(0x1000, 0x1020));
        code[0x40..0x52].copy_from_slice(&caller_of(0x1010, 0x1040));
        let functions = [(0x1000, 5), (0x1010, 9), (0x1020, 0x12), (0x1040, 0x12)];
        let bytes = elf64_with_unwind(&code, &functions, &[]);
        for caller in [0x1020, 0x1040] {
            // Both helpers return: their callers go on after the call.
            assert!(
                reaches_after_call(&bytes, caller, AnalysisProfile::Current)?,
                "{caller:x}"
            );
            // As v146 printed them, they did not.
            assert!(
                !reaches_after_call(&bytes, caller, AnalysisProfile::PreStrictTraps)?,
                "{caller:x}"
            );
        }
        Ok(())
    }

    #[test]
    fn a_nested_call_that_needs_its_call_site_grounds_no_proof_under_current() -> Result<()> {
        // 0x1000 inner: call rax; int3 padding. No unwind entry covers it,
        //        so its proof does not stand alone: a call of it needs the
        //        evidence of its call site.
        // 0x1010 helper: call 0x1000, then `int3` padding (that evidence).
        // 0x1020 caller: calls 0x1010.
        let mut code = vec![0xcc_u8; 0x40];
        code[0x00..0x02].copy_from_slice(&[0xff, 0xd0]);
        code[0x10..0x15].copy_from_slice(&[0xe8, 0xeb, 0xff, 0xff, 0xff]);
        code[0x20..0x32].copy_from_slice(&caller_of(0x1010, 0x1020));
        let bytes = elf64_with_unwind(&code, &[(0x1010, 5), (0x1020, 0x12)], &[]);
        // The helper's proof rests on a nested call that needs its call
        // site: it does not stand alone, and its caller keeps the
        // fallthrough. v146 lifted that too.
        assert!(reaches_after_call(
            &bytes,
            0x1020,
            AnalysisProfile::Current
        )?);
        assert!(!reaches_after_call(
            &bytes,
            0x1020,
            AnalysisProfile::PreStrictTraps
        )?);
        Ok(())
    }

    #[test]
    fn trap_rules_apply_to_elf_x86_64_without_go_functions_only() {
        let rules = |profile, format, architecture, go| {
            noreturn_rules(profile, format, architecture, || go)
        };
        assert_eq!(
            rules(AnalysisProfile::Current, "elf", "x86_64", false),
            NoReturnRules::TrapAfterCall
        );
        assert_eq!(
            rules(AnalysisProfile::PreStrictTraps, "elf", "x86_64", false),
            NoReturnRules::TrapAfterCallV1
        );
        for (profile, format, architecture, go) in [
            (AnalysisProfile::Current, "elf", "x86_64", true),
            (AnalysisProfile::PreStrictTraps, "elf", "x86_64", true),
            (AnalysisProfile::Current, "elf", "aarch64", false),
            (AnalysisProfile::Current, "pe", "x86_64", false),
            (AnalysisProfile::PreTrapNoReturn, "elf", "x86_64", false),
        ] {
            assert_eq!(
                rules(profile, format, architecture, go),
                NoReturnRules::Archived,
                "{format} {architecture} {go}"
            );
        }
    }
}

#[cfg(test)]
pub(crate) mod unoptimized_dispatch_tests {
    use super::*;
    use crate::strings::fixtures;

    const LIMITS: Limits = Limits {
        max_instructions: 256,
        max_blocks: 64,
    };

    /// GCC's dispatch without optimization, hand-assembled at 0x1000 with
    /// its table at 0x1048 in the same read-only segment:
    ///
    /// ```text
    /// 0x00  83 3f 02            cmp  dword [rdi], 2
    /// 0x03  77 2b               ja   0x30
    /// 0x05  8b 07               mov  eax, [rdi]
    /// 0x07  48 8d 14 85 0*4     lea  rdx, [rax*4+0]
    /// 0x0f  48 8d 05 d32        lea  rax, [rip+0x1048]
    /// 0x16  8b 04 02            mov  eax, [rdx+rax]
    /// 0x19  48 98               cdqe
    /// 0x1b  48 8d 15 d32        lea  rdx, [rip+0x1048]
    /// 0x22  48 01 d0            add  rax, rdx
    /// 0x25  3e ff e0            notrack jmp rax
    /// 0x28  b8 01 0 0 0  c3     case 0: mov eax, 1; ret
    /// 0x30  31 c0 c3            default: xor eax, eax; ret
    /// 0x38  b8 02 0 0 0  c3     case 1
    /// 0x40  b8 03 0 0 0  c3     case 2
    /// 0x48  e0ffffff f0ffffff f8ffffff   rows: -0x20, -0x10, -0x8
    /// ```
    pub(crate) fn code() -> Vec<u8> {
        let mut code = vec![0xcc_u8; 0x54];
        let mut put = |offset: usize, bytes: &[u8]| {
            code[offset..offset + bytes.len()].copy_from_slice(bytes);
        };
        put(0x00, &[0x83, 0x3f, 0x02, 0x77, 0x2b, 0x8b, 0x07]);
        put(0x07, &[0x48, 0x8d, 0x14, 0x85, 0, 0, 0, 0]);
        put(0x0f, &[0x48, 0x8d, 0x05]);
        put(0x12, &(0x1048_i32 - 0x1016).to_le_bytes());
        put(0x16, &[0x8b, 0x04, 0x02, 0x48, 0x98]);
        put(0x1b, &[0x48, 0x8d, 0x15]);
        put(0x1e, &(0x1048_i32 - 0x1022).to_le_bytes());
        put(0x22, &[0x48, 0x01, 0xd0, 0x3e, 0xff, 0xe0]);
        put(0x28, &[0xb8, 1, 0, 0, 0, 0xc3]);
        put(0x30, &[0x31, 0xc0, 0xc3]);
        put(0x38, &[0xb8, 2, 0, 0, 0, 0xc3]);
        put(0x40, &[0xb8, 3, 0, 0, 0, 0xc3]);
        for (row, case) in [0x28_i32, 0x38, 0x40].into_iter().enumerate() {
            put(0x48 + 4 * row, &(case - 0x48).to_le_bytes());
        }
        code
    }

    fn table_of(graph: &FunctionGraph) -> Option<&crate::jump_table::JumpTableEvidence> {
        graph
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .find(|record| record.address == 0x1025)
            .and_then(|record| record.jump_table.as_deref())
    }

    /// One-function commands (`Current`) on ELF x86-64 recover the table
    /// and its three cases; the profiles saved sweeps and callee reads
    /// analyze under keep the graph they had, with the jump unresolved.
    #[test]
    fn only_current_elf_x64_graphs_recover_unoptimized_dispatches() -> Result<()> {
        let scratch = fixtures::Scratch::new("unoptimized-dispatch");
        let path = fixtures::write(&scratch.0, &fixtures::elf64_code(&code()));
        let image = Image::open(&path)?;
        let graph =
            analyze_function_with_profile(&image, 0x1000, LIMITS, AnalysisProfile::Current, None)?;
        let table = table_of(&graph).expect("the unoptimized table is recovered");
        assert_eq!(table.table_address, 0x1048);
        assert_eq!(table.encoding, "x86_64_rip_relative_i32");
        assert_eq!(table.selector, "memory");
        assert_eq!(table.default_address, Some(0x1030));
        assert_eq!(
            table
                .entries
                .iter()
                .map(|row| row.target_address)
                .collect::<Vec<_>>(),
            [0x1028, 0x1038, 0x1040]
        );
        assert_eq!(table.assumptions.len(), 1);
        assert_eq!(
            graph.status,
            AnalysisStatus::Complete,
            "{:?}",
            graph.warnings
        );
        for (name, profile) in [
            ("ELF x86-64 sweeps", AnalysisProfile::PreXbeKernelImports),
            ("sweep v132", AnalysisProfile::PreUnoptimizedDispatch),
            ("callee reads", AnalysisProfile::PrePeUnwindInCode),
        ] {
            let graph = analyze_function_with_profile(&image, 0x1000, LIMITS, profile, None)?;
            assert!(table_of(&graph).is_none(), "{name}");
            assert_ne!(graph.status, AnalysisStatus::Complete, "{name}");
        }
        Ok(())
    }
}
