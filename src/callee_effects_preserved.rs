//! Bitmask-based preserved-register proof for local, non-interposable direct
//! callees (`PassSet::CALLEE_PRESERVED_REGS`, profile bit 57).
//!
//! Compilers with interprocedural register allocation (such as GCC `-fipa-ra`
//! or link-time code generation) keep caller values live in caller-saved
//! integer or vector registers across a call to a local function known not to
//! clobber them. This module proves which candidate registers a direct callee
//! leaves intact along every returning path:
//!
//! - The target must be a local, executable, non-interposable function in the
//!   same image (never an interposable ELF shared-library `.dynsym` export,
//!   never an external import or PLT stub, never an unresolved indirect call).
//! - The callee's CFG must be complete or strictly explained (only proven
//!   non-returning calls, local direct tail jumps, unresolved indirect calls
//!   whose ABI clobber is applied on their path, or proven non-returning traps:
//!   `brk #imm16`/`udf #imm16` on AArch64, `ud2`/`int 0x29` on x86-64). Every
//!   jump table on a returning path must be complete and internal.
//! - Every instruction on a return-reaching path is lifted under the full
//!   current IR schema (`51` for x86-64, `61` for AArch64) and checked
//!   exhaustively: any write to a candidate root or any of its sub-registers,
//!   VEX/EVEX upper-lane zero-extension (`ymmh*`), or bounded-opaque write
//!   clears that register's bit unless the register is proved saved full-width
//!   to a private non-escaped stack slot and restored full-width before every
//!   return or tail exit.
//! - Transitive direct calls, local direct tail calls, and call cycles
//!   (direct or mutual recursion) are solved as a bounded greatest fixed point
//!   over `u64` bitmasks; any callee outside the budget or unproven defaults
//!   conservatively to `0`.

use std::sync::Arc;

use crate::analysis::{AnalysisStatus, FunctionGraph, InstructionSet, Limits};
use crate::decompile::calls::{self, CallTable, RecoveredCall};
use crate::decompile::hir::{
    self, BlockId, IssueKind, Op, RetLoc, Target, Terminator, ValueId, VarId,
};
use crate::decompile::origin::InsnIx;
use crate::fast_hash::{FastHashMap, FastHashSet};
use crate::ir::{
    Aarch64SystemOp, BinaryOp, CallConvention, ControlTarget, Effect, EffectiveAddress, FunctionIr,
    LiftStatus, Location, RegisterSlice, Value, X86FloatOp, X86Repeat, X86StringOp, X86SystemOp,
};
use crate::ssa::Variable;

use super::{
    CALLEE_OVERWRITES_PRESERVED_WARNING_PREFIX, CALLEE_PRESERVES_WARNING_PREFIX,
    CALLEE_WRITES_WARNING_PREFIX, keeps, kept_registers, whole_register,
};

/// Traversal limits for one callee's preserved-register proof. Covers large
/// local helpers with switches (such as `ZSTD_cParam_getBounds`,
/// `sqlite3GetToken`, and `HUF_compress1X_usingCTable_internal`) while
/// remaining strictly bounded.
pub(crate) const PRESERVED_LIMITS: Limits = Limits {
    max_instructions: 1536,
    max_blocks: 256,
};

/// Maximum distinct callee bodies visited while solving one greatest fixed
/// point. Any callee beyond this bound is conservatively treated as clobbering
/// every candidate register (`0`).
pub(crate) const MAX_PRESERVED_BODIES: usize = 64;

/// Maximum stack slots tracked simultaneously by the private save/restore
/// verifier.
const MAX_TRACKED_SLOTS: usize = 32;

/// Platform calling-convention candidate layout for `u64` preserved-register
/// bitmasks, with where the proof of a callee starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PreservedAbi {
    /// ELF or Mach-O x86-64 (`CallConvention::SysvAmd64`): 8 GPRs, 16 XMM,
    /// 16 YMM upper halves (40 bits).
    SysvAmd64,
    /// PE x86-64 (`CallConvention::MicrosoftX64`): 6 GPRs, 6 volatile XMM,
    /// 16 volatile YMM upper halves (28 bits).
    MicrosoftX64,
    /// ELF AArch64 (`CallConvention::Aapcs64`): `x1..x15`, `x18`, `v0..v31`
    /// (48 bits).
    ElfAapcs64,
    /// Mach-O or PE AArch64 (`CallConvention::Aapcs64`): `x1..x15`, `v0..v31`
    /// (47 bits; `x18` is reserved by the platform).
    PlatformAapcs64,
    /// ELF or Mach-O x86-64 (`CallConvention::SysvAmd64`), the registers the
    /// convention has a callee preserve: `rbx`, `rbp`, `r12..r15` (6 bits).
    /// Proved, not assumed, for the jump-table bases a caller keeps in them
    /// (`PassSet::CALLEE_SAVED_TABLE_BASES`, profile bit 58).
    SysvAmd64CalleeSaved,
    /// PE x86-64 (`CallConvention::MicrosoftX64`), the registers the
    /// convention has a callee preserve: `rbx`, `rbp`, `rsi`, `rdi`,
    /// `r12..r15` (8 bits), as [`Self::SysvAmd64CalleeSaved`].
    MicrosoftX64CalleeSaved,
    /// [`Self::SysvAmd64`], its save proof started at the callee's entry
    /// block (profile bit 58) rather than at its lowest block.
    SysvAmd64FromEntry,
    /// [`Self::MicrosoftX64`] from the entry block (profile bit 58).
    MicrosoftX64FromEntry,
    /// [`Self::ElfAapcs64`] from the entry block (profile bit 58).
    ElfAapcs64FromEntry,
    /// [`Self::PlatformAapcs64`] from the entry block (profile bit 58).
    PlatformAapcs64FromEntry,
    /// [`Self::SysvAmd64`] under the strict rules of profile bit 59
    /// ([`PreservedAbi::strict`]).
    SysvAmd64Strict,
    /// [`Self::MicrosoftX64`] under the strict rules of profile bit 59.
    MicrosoftX64Strict,
    /// [`Self::ElfAapcs64`] under the strict rules of profile bit 59.
    ElfAapcs64Strict,
    /// [`Self::PlatformAapcs64`] under the strict rules of profile bit 59.
    PlatformAapcs64Strict,
    /// [`Self::SysvAmd64CalleeSaved`] under the strict rules of profile bit
    /// 52.
    SysvAmd64CalleeSavedStrict,
    /// [`Self::MicrosoftX64CalleeSaved`] under the strict rules of profile
    /// bit 59.
    MicrosoftX64CalleeSavedStrict,
}

/// The rules a [`PreservedAbi`] proves under, each with its own callee log
/// tags so that the answers of one never stand for another's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PreservedRules {
    /// Profile bit 57 (tags 1 to 4): the save proof starts at the lowest
    /// block of the callee's graph.
    LowestBlock,
    /// Profile bit 58 (tags 5 to 10): it starts at the entry block.
    Entry,
    /// Profile bit 59 (tags 11 to 16): from the entry block, with every
    /// register `cpuid`, `rdtsc` and `xgetbv` write, no callee jump table
    /// whose evidence takes anything beyond its bytes for granted, and the
    /// stricter ELF interposition of
    /// [`crate::image::Image::is_interposable_elf_export_strict`].
    Strict,
}

/// The register layouts of [`PreservedAbi`], each with its candidates in bit
/// order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Layout {
    SysvAmd64,
    MicrosoftX64,
    ElfAapcs64,
    PlatformAapcs64,
    SysvAmd64CalleeSaved,
    MicrosoftX64CalleeSaved,
}

const SYSV_CANDIDATES: [&str; 40] = [
    "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4",
    "xmm5", "xmm6", "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15",
    "ymmh0", "ymmh1", "ymmh2", "ymmh3", "ymmh4", "ymmh5", "ymmh6", "ymmh7", "ymmh8", "ymmh9",
    "ymmh10", "ymmh11", "ymmh12", "ymmh13", "ymmh14", "ymmh15",
];

const WIN64_CANDIDATES: [&str; 28] = [
    "rcx", "rdx", "r8", "r9", "r10", "r11", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5",
    "ymmh0", "ymmh1", "ymmh2", "ymmh3", "ymmh4", "ymmh5", "ymmh6", "ymmh7", "ymmh8", "ymmh9",
    "ymmh10", "ymmh11", "ymmh12", "ymmh13", "ymmh14", "ymmh15",
];

const ELF_AAPCS64_CANDIDATES: [&str; 48] = [
    "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13", "x14", "x15",
    "x18", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13",
    "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26",
    "v27", "v28", "v29", "v30", "v31",
];

const SYSV_CALLEE_SAVED_CANDIDATES: [&str; 6] = ["rbx", "rbp", "r12", "r13", "r14", "r15"];

const WIN64_CALLEE_SAVED_CANDIDATES: [&str; 8] =
    ["rbx", "rbp", "rsi", "rdi", "r12", "r13", "r14", "r15"];

const PLATFORM_AAPCS64_CANDIDATES: [&str; 47] = [
    "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13", "x14", "x15",
    "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14",
    "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
    "v28", "v29", "v30", "v31",
];

impl PreservedAbi {
    /// Stable wire tag (`1..=16`) stored in `CalleeLog`.
    pub(crate) const fn wire_tag(self) -> u8 {
        match self {
            Self::SysvAmd64 => 1,
            Self::MicrosoftX64 => 2,
            Self::ElfAapcs64 => 3,
            Self::PlatformAapcs64 => 4,
            Self::SysvAmd64CalleeSaved => 5,
            Self::MicrosoftX64CalleeSaved => 6,
            Self::SysvAmd64FromEntry => 7,
            Self::MicrosoftX64FromEntry => 8,
            Self::ElfAapcs64FromEntry => 9,
            Self::PlatformAapcs64FromEntry => 10,
            Self::SysvAmd64Strict => 11,
            Self::MicrosoftX64Strict => 12,
            Self::ElfAapcs64Strict => 13,
            Self::PlatformAapcs64Strict => 14,
            Self::SysvAmd64CalleeSavedStrict => 15,
            Self::MicrosoftX64CalleeSavedStrict => 16,
        }
    }

    /// Decode a wire tag from `CalleeLog`.
    pub(crate) const fn from_wire_tag(tag: u8) -> Option<Self> {
        match tag {
            1 => Some(Self::SysvAmd64),
            2 => Some(Self::MicrosoftX64),
            3 => Some(Self::ElfAapcs64),
            4 => Some(Self::PlatformAapcs64),
            5 => Some(Self::SysvAmd64CalleeSaved),
            6 => Some(Self::MicrosoftX64CalleeSaved),
            7 => Some(Self::SysvAmd64FromEntry),
            8 => Some(Self::MicrosoftX64FromEntry),
            9 => Some(Self::ElfAapcs64FromEntry),
            10 => Some(Self::PlatformAapcs64FromEntry),
            11 => Some(Self::SysvAmd64Strict),
            12 => Some(Self::MicrosoftX64Strict),
            13 => Some(Self::ElfAapcs64Strict),
            14 => Some(Self::PlatformAapcs64Strict),
            15 => Some(Self::SysvAmd64CalleeSavedStrict),
            16 => Some(Self::MicrosoftX64CalleeSavedStrict),
            _ => None,
        }
    }

    /// Select the candidate layout for an image's format, architecture, and
    /// call convention.
    pub(crate) fn for_image(
        format: &str,
        architecture: &str,
        convention: CallConvention,
    ) -> Option<Self> {
        match (format, architecture, convention) {
            ("elf" | "macho", "x86_64", CallConvention::SysvAmd64) => Some(Self::SysvAmd64),
            ("pe", "x86_64", CallConvention::MicrosoftX64) => Some(Self::MicrosoftX64),
            ("elf", arch, CallConvention::Aapcs64) if crate::aarch64::is_aarch64(arch) => {
                Some(Self::ElfAapcs64)
            }
            ("macho" | "pe", arch, CallConvention::Aapcs64) if crate::aarch64::is_aarch64(arch) => {
                Some(Self::PlatformAapcs64)
            }
            _ => None,
        }
    }

    const fn layout(self) -> Layout {
        match self {
            Self::SysvAmd64 | Self::SysvAmd64FromEntry | Self::SysvAmd64Strict => Layout::SysvAmd64,
            Self::MicrosoftX64 | Self::MicrosoftX64FromEntry | Self::MicrosoftX64Strict => {
                Layout::MicrosoftX64
            }
            Self::ElfAapcs64 | Self::ElfAapcs64FromEntry | Self::ElfAapcs64Strict => {
                Layout::ElfAapcs64
            }
            Self::PlatformAapcs64
            | Self::PlatformAapcs64FromEntry
            | Self::PlatformAapcs64Strict => Layout::PlatformAapcs64,
            Self::SysvAmd64CalleeSaved | Self::SysvAmd64CalleeSavedStrict => {
                Layout::SysvAmd64CalleeSaved
            }
            Self::MicrosoftX64CalleeSaved | Self::MicrosoftX64CalleeSavedStrict => {
                Layout::MicrosoftX64CalleeSaved
            }
        }
    }

    /// The rules this layout proves under.
    pub(crate) const fn rules(self) -> PreservedRules {
        match self {
            Self::SysvAmd64 | Self::MicrosoftX64 | Self::ElfAapcs64 | Self::PlatformAapcs64 => {
                PreservedRules::LowestBlock
            }
            Self::SysvAmd64CalleeSaved
            | Self::MicrosoftX64CalleeSaved
            | Self::SysvAmd64FromEntry
            | Self::MicrosoftX64FromEntry
            | Self::ElfAapcs64FromEntry
            | Self::PlatformAapcs64FromEntry => PreservedRules::Entry,
            Self::SysvAmd64Strict
            | Self::MicrosoftX64Strict
            | Self::ElfAapcs64Strict
            | Self::PlatformAapcs64Strict
            | Self::SysvAmd64CalleeSavedStrict
            | Self::MicrosoftX64CalleeSavedStrict => PreservedRules::Strict,
        }
    }

    /// The same layout under the strict rules of profile bit 59
    /// ([`PreservedRules::Strict`]).
    pub(crate) const fn strict(self) -> Self {
        match self.layout() {
            Layout::SysvAmd64 => Self::SysvAmd64Strict,
            Layout::MicrosoftX64 => Self::MicrosoftX64Strict,
            Layout::ElfAapcs64 => Self::ElfAapcs64Strict,
            Layout::PlatformAapcs64 => Self::PlatformAapcs64Strict,
            Layout::SysvAmd64CalleeSaved => Self::SysvAmd64CalleeSavedStrict,
            Layout::MicrosoftX64CalleeSaved => Self::MicrosoftX64CalleeSavedStrict,
        }
    }

    pub(crate) const fn is_strict(self) -> bool {
        matches!(self.rules(), PreservedRules::Strict)
    }

    /// The analysis profile a callee's graph is built under for this
    /// layout: fixed per tag, so that a later change of
    /// `AnalysisProfile::Current` never changes the answers a plan of an
    /// earlier layer recorded or resumes with. Tags 1 to 10 read the graph
    /// the build that made them built: `Current` with the extent rule for
    /// unguarded tables (`PreRustTables`). The strict tags (11 to 16) read
    /// the rules of sweep v150 (`PreRowBounds`), under which a table whose
    /// selector is masked is bounded without assumption. A later rule
    /// takes new tags.
    pub(crate) const fn graph_profile(self) -> crate::analysis::AnalysisProfile {
        if self.is_strict() {
            crate::analysis::AnalysisProfile::PreRowBounds
        } else {
            crate::analysis::AnalysisProfile::PreRustTables
        }
    }

    /// The same layout, its save proof started at the callee's entry block
    /// (profile bit 58). The layouts of bit 57 start at the lowest block, as
    /// their recorded answers did: a compiler-split part laid out below the
    /// function (a GCC `.cold` block in `.text.unlikely`) is then where the
    /// proof starts, which proves too little, and can prove a register
    /// saved that the path from the entry does not restore.
    pub(crate) const fn entry_proved(self) -> Self {
        match self {
            Self::SysvAmd64 => Self::SysvAmd64FromEntry,
            Self::MicrosoftX64 => Self::MicrosoftX64FromEntry,
            Self::ElfAapcs64 => Self::ElfAapcs64FromEntry,
            Self::PlatformAapcs64 => Self::PlatformAapcs64FromEntry,
            other => other,
        }
    }

    /// Whether the save proof starts at the callee's entry block rather than
    /// at its lowest block.
    pub(crate) const fn starts_at_entry(self) -> bool {
        !matches!(self.rules(), PreservedRules::LowestBlock)
    }

    /// Whether the layout holds the registers the convention has a callee
    /// preserve (rather than those a call may clobber).
    pub(crate) const fn is_callee_saved(self) -> bool {
        matches!(
            self.layout(),
            Layout::SysvAmd64CalleeSaved | Layout::MicrosoftX64CalleeSaved
        )
    }

    pub(crate) const fn convention(self) -> CallConvention {
        match self.layout() {
            Layout::SysvAmd64 | Layout::SysvAmd64CalleeSaved => CallConvention::SysvAmd64,
            Layout::MicrosoftX64 | Layout::MicrosoftX64CalleeSaved => CallConvention::MicrosoftX64,
            Layout::ElfAapcs64 | Layout::PlatformAapcs64 => CallConvention::Aapcs64,
        }
    }

    pub(crate) const fn is_x86(self) -> bool {
        !matches!(self.layout(), Layout::ElfAapcs64 | Layout::PlatformAapcs64)
    }

    pub(crate) const fn candidates(self) -> &'static [&'static str] {
        match self.layout() {
            Layout::SysvAmd64 => &SYSV_CANDIDATES,
            Layout::MicrosoftX64 => &WIN64_CANDIDATES,
            Layout::ElfAapcs64 => &ELF_AAPCS64_CANDIDATES,
            Layout::PlatformAapcs64 => &PLATFORM_AAPCS64_CANDIDATES,
            Layout::SysvAmd64CalleeSaved => &SYSV_CALLEE_SAVED_CANDIDATES,
            Layout::MicrosoftX64CalleeSaved => &WIN64_CALLEE_SAVED_CANDIDATES,
        }
    }

    pub(crate) const fn valid_mask(self) -> u64 {
        (1u64 << self.candidates().len()) - 1
    }

    /// Bitmask covering all `ymmh0..ymmh15` candidate bits on x86-64 (`0` on
    /// AArch64 and in the callee-saved layouts).
    pub(crate) const fn ymmh_mask(self) -> u64 {
        match self.layout() {
            Layout::SysvAmd64 => ((1u64 << 16) - 1) << 24,
            Layout::MicrosoftX64 => ((1u64 << 16) - 1) << 12,
            Layout::ElfAapcs64
            | Layout::PlatformAapcs64
            | Layout::SysvAmd64CalleeSaved
            | Layout::MicrosoftX64CalleeSaved => 0,
        }
    }

    /// Bitmask covering all vector/FP candidate bits for this ABI (`xmm*` and
    /// `ymmh*` on x86-64, `v0..v31` on AArch64).
    pub(crate) const fn vector_mask(self) -> u64 {
        match self.layout() {
            Layout::SysvAmd64 => ((1u64 << 32) - 1) << 8,
            Layout::MicrosoftX64 => ((1u64 << 22) - 1) << 6,
            Layout::ElfAapcs64 => ((1u64 << 32) - 1) << 16,
            Layout::PlatformAapcs64 => ((1u64 << 32) - 1) << 15,
            Layout::SysvAmd64CalleeSaved | Layout::MicrosoftX64CalleeSaved => 0,
        }
    }

    /// Map a canonical IR register root name to its bit index in `0..64` in
    /// constant time.
    pub(crate) fn bit_of_root(self, root: &str) -> Option<u32> {
        let bytes = root.as_bytes();
        match self.layout() {
            Layout::SysvAmd64 => match bytes {
                b"rcx" => Some(0),
                b"rdx" => Some(1),
                b"rsi" => Some(2),
                b"rdi" => Some(3),
                b"r8" => Some(4),
                b"r9" => Some(5),
                b"r10" => Some(6),
                b"r11" => Some(7),
                _ => parse_prefixed_index(bytes, b"xmm", 16)
                    .map(|idx| 8 + idx)
                    .or_else(|| parse_prefixed_index(bytes, b"ymmh", 16).map(|idx| 24 + idx)),
            },
            Layout::MicrosoftX64 => match bytes {
                b"rcx" => Some(0),
                b"rdx" => Some(1),
                b"r8" => Some(2),
                b"r9" => Some(3),
                b"r10" => Some(4),
                b"r11" => Some(5),
                _ => parse_prefixed_index(bytes, b"xmm", 6)
                    .map(|idx| 6 + idx)
                    .or_else(|| parse_prefixed_index(bytes, b"ymmh", 16).map(|idx| 12 + idx)),
            },
            Layout::ElfAapcs64 => {
                if let Some(idx) = parse_prefixed_index(bytes, b"x", 19) {
                    match idx {
                        1..=15 => Some(idx - 1),
                        18 => Some(15),
                        _ => None,
                    }
                } else {
                    parse_prefixed_index(bytes, b"v", 32).map(|idx| 16 + idx)
                }
            }
            Layout::PlatformAapcs64 => {
                if let Some(idx) = parse_prefixed_index(bytes, b"x", 16) {
                    (idx >= 1).then_some(idx - 1)
                } else {
                    parse_prefixed_index(bytes, b"v", 32).map(|idx| 15 + idx)
                }
            }
            Layout::SysvAmd64CalleeSaved => match bytes {
                b"rbx" => Some(0),
                b"rbp" => Some(1),
                b"r12" => Some(2),
                b"r13" => Some(3),
                b"r14" => Some(4),
                b"r15" => Some(5),
                _ => None,
            },
            Layout::MicrosoftX64CalleeSaved => match bytes {
                b"rbx" => Some(0),
                b"rbp" => Some(1),
                b"rsi" => Some(2),
                b"rdi" => Some(3),
                b"r12" => Some(4),
                b"r13" => Some(5),
                b"r14" => Some(6),
                b"r15" => Some(7),
                _ => None,
            },
        }
    }

    pub(crate) fn root_of_bit(self, bit: u32) -> Option<&'static str> {
        self.candidates().get(bit as usize).copied()
    }

    /// Full architectural width in bits of the register at `bit`.
    pub(crate) const fn bit_width(self, bit: u32) -> u8 {
        let scalar = match self.layout() {
            Layout::SysvAmd64 => 8,
            Layout::MicrosoftX64 => 6,
            Layout::ElfAapcs64 => 16,
            Layout::PlatformAapcs64 => 15,
            Layout::SysvAmd64CalleeSaved | Layout::MicrosoftX64CalleeSaved => u32::MAX,
        };
        if bit < scalar { 64 } else { 128 }
    }
}

fn parse_prefixed_index(bytes: &[u8], prefix: &[u8], limit: u32) -> Option<u32> {
    let rest = bytes.strip_prefix(prefix)?;
    let value = match rest {
        [ones @ b'0'..=b'9'] => u32::from(ones - b'0'),
        [tens @ b'1'..=b'9', ones @ b'0'..=b'9'] => {
            10 * u32::from(tens - b'0') + u32::from(ones - b'0')
        }
        _ => return None,
    };
    (value < limit).then_some(value)
}

/// Per-body summary of one local callee before solving transitive direct/tail
/// calls and call cycles.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct PreservedBody {
    /// Candidate registers never written on any return-reaching path (`0` when
    /// a return-reaching path contains an indirect, external, or interposable
    /// call). Preserved iff every callee in `direct_callees` and
    /// `tail_callees` also preserves them.
    pub unwritten_kept: u64,
    /// Candidate registers proved saved full-width to a private non-escaped
    /// stack slot before any write or call and restored full-width before
    /// every return or tail exit. Preserved regardless of `direct_callees` or
    /// unproven calls; still requires every callee in `tail_callees` to
    /// preserve them.
    pub saved_across_calls: u64,
    /// Local non-interposable direct calls on return-reaching paths (sorted,
    /// deduplicated).
    pub direct_callees: Vec<u64>,
    /// Local non-interposable direct tail calls / tail jumps (sorted,
    /// deduplicated).
    pub tail_callees: Vec<u64>,
}

impl PreservedBody {
    const fn upper_bound(&self) -> u64 {
        self.unwritten_kept | self.saved_across_calls
    }
}

/// Whether every warning on a partial graph is strictly explained so no
/// returning path is missing.
fn partial_graph_is_explained_preserved(graph: &FunctionGraph, isa: InstructionSet) -> bool {
    !graph.warnings.is_empty()
        && graph.warnings.iter().all(|warning| {
            warning.starts_with(crate::analysis::NORETURN_WARNING_PREFIX)
                || warning.starts_with(crate::analysis::TAIL_JUMP_WARNING_PREFIX)
                || warning.starts_with("unresolved indirect call at 0x")
                || warning.starts_with(CALLEE_PRESERVES_WARNING_PREFIX)
                || warning.starts_with(CALLEE_WRITES_WARNING_PREFIX)
                || warning.starts_with(CALLEE_OVERWRITES_PRESERVED_WARNING_PREFIX)
                || warning
                    .strip_prefix("interrupt or exception at 0x")
                    .and_then(|hex| u64::from_str_radix(hex, 16).ok())
                    .and_then(|address| crate::analysis::instruction_at(graph, address))
                    .is_some_and(|record| match isa {
                        InstructionSet::Aarch64 => {
                            crate::analysis::is_aarch64_noreturn_trap(record)
                        }
                        InstructionSet::X86 => crate::analysis::is_x86_noreturn_trap(record),
                        _ => false,
                    })
        })
}

/// Analyze one local, non-interposable callee body at `entry` under `abi`.
///
/// `resolve_local` maps a raw direct call/tail-jump target to a proven local
/// non-interposable entry address in the same image, or returns `None` for
/// external imports, PLT stubs without a non-interposable binding, or
/// interposable ELF dynamic exports.
pub(crate) fn analyze_preserved_body(
    image: &crate::image::Image,
    entry: u64,
    abi: PreservedAbi,
    resolve_local: &dyn Fn(u64) -> Option<u64>,
) -> Option<PreservedBody> {
    let target = resolve_local(entry)?;
    if target != entry {
        return None;
    }
    let isa = if abi.is_x86() {
        InstructionSet::X86
    } else {
        InstructionSet::Aarch64
    };
    let graph = crate::analysis::analyze_for_preserved_summary(
        image,
        entry,
        PRESERVED_LIMITS,
        abi.graph_profile(),
    )
    .ok()?;
    analyze_preserved_graph(&graph, abi, isa, resolve_local)
}

/// Pure graph-level preserved-register body analyzer, shared by production
/// (`analyze_preserved_body`) and synthetic unit tests.
pub(crate) fn analyze_preserved_graph(
    graph: &FunctionGraph,
    abi: PreservedAbi,
    isa: InstructionSet,
    resolve_local: &dyn Fn(u64) -> Option<u64>,
) -> Option<PreservedBody> {
    if graph.blocks.is_empty() {
        return None;
    }
    if graph.status != AnalysisStatus::Complete && !partial_graph_is_explained_preserved(graph, isa)
    {
        return None;
    }

    let n = graph.blocks.len();
    // Index block starts once to validate internal edges and build reverse CFG.
    let mut block_index: FastHashMap<u64, usize> =
        FastHashMap::with_capacity_and_hasher(n, Default::default());
    for (idx, block) in graph.blocks.iter().enumerate() {
        block_index.insert(block.start, idx);
    }

    // Parse proven noreturn call addresses from graph warnings so only
    // explicitly proven noreturn calls may have empty successors.
    let mut noreturn_calls: FastHashSet<u64> = FastHashSet::default();
    for warning in &graph.warnings {
        if let Some(rest) = warning.strip_prefix(crate::analysis::NORETURN_WARNING_PREFIX)
            && let Some(hex) = rest.strip_prefix("call at 0x")
            && let Some(end) = hex.find(' ')
            && let Ok(addr) = u64::from_str_radix(&hex[..end], 16)
        {
            noreturn_calls.insert(addr);
        }
    }

    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut is_return = vec![false; n];
    let mut is_tail_exit = vec![false; n];
    let mut block_tails: Vec<Vec<u64>> = vec![Vec::new(); n];

    for (idx, block) in graph.blocks.iter().enumerate() {
        let last = block.instructions.last()?;
        match last.flow.as_str() {
            "return" => {
                is_return[idx] = true;
            }
            "indirect_branch" => {
                // Only a verified complete jump table whose every target lands
                // in a recovered block of this function is safe.
                if last.jump_table.is_none() || last.successors.is_empty() {
                    return None;
                }
                // Under the strict rules a table whose evidence takes
                // anything beyond its bytes for granted (an unguarded row
                // count, a register kept across a call) may miss cases.
                if abi.is_strict()
                    && last
                        .jump_table
                        .as_ref()
                        .is_some_and(|table| !table.assumptions.is_empty())
                {
                    return None;
                }
                for &succ_addr in &last.successors {
                    let &s = block_index.get(&succ_addr)?;
                    succs[idx].push(s);
                    preds[s].push(idx);
                }
            }
            "branch" => {
                if !last.successors.is_empty()
                    && last.successors.iter().all(|s| block_index.contains_key(s))
                {
                    for &succ_addr in &last.successors {
                        let s = block_index[&succ_addr];
                        succs[idx].push(s);
                        preds[s].push(idx);
                    }
                } else {
                    // Direct tail jump leaving this function's blocks.
                    let raw = crate::analysis::direct_record_target(isa, last)?;
                    let local = resolve_local(raw)?;
                    is_tail_exit[idx] = true;
                    block_tails[idx].push(local);
                }
            }
            "conditional_branch" => {
                if last.successors.is_empty() {
                    return None;
                }
                for &succ_addr in &last.successors {
                    if let Some(&s) = block_index.get(&succ_addr) {
                        succs[idx].push(s);
                        preds[s].push(idx);
                    } else {
                        // Conditional tail jump out of the function.
                        let local = resolve_local(succ_addr)?;
                        is_tail_exit[idx] = true;
                        block_tails[idx].push(local);
                    }
                }
                // Check if the taken target was omitted from successors (tail
                // jump split): it must still resolve locally.
                if let Some(raw) = crate::analysis::direct_record_target(isa, last)
                    && !block_index.contains_key(&raw)
                    && !last.successors.contains(&raw)
                {
                    let local = resolve_local(raw)?;
                    is_tail_exit[idx] = true;
                    block_tails[idx].push(local);
                }
            }
            "call" | "indirect_call" => {
                if last.successors.is_empty() {
                    if !noreturn_calls.contains(&last.address) {
                        return None;
                    }
                } else {
                    for &succ_addr in &last.successors {
                        let &s = block_index.get(&succ_addr)?;
                        succs[idx].push(s);
                        preds[s].push(idx);
                    }
                }
            }
            "trap" => {
                if !last.successors.is_empty() {
                    return None;
                }
                let ok = match isa {
                    InstructionSet::Aarch64 => crate::analysis::is_aarch64_noreturn_trap(last),
                    InstructionSet::X86 => crate::analysis::is_x86_noreturn_trap(last),
                    _ => false,
                };
                if !ok {
                    return None;
                }
            }
            "next" => {
                if last.successors.is_empty() {
                    return None;
                }
                for &succ_addr in &last.successors {
                    let &s = block_index.get(&succ_addr)?;
                    succs[idx].push(s);
                    preds[s].push(idx);
                }
            }
            _ => return None,
        }
    }

    // Reverse BFS from return and tail-exit blocks to find return-reaching blocks.
    let mut reaches_return = vec![false; n];
    let mut worklist = Vec::with_capacity(n.min(32));
    for idx in 0..n {
        if is_return[idx] || is_tail_exit[idx] {
            reaches_return[idx] = true;
            worklist.push(idx);
        }
    }
    while let Some(b) = worklist.pop() {
        for &p in &preds[b] {
            if !reaches_return[p] {
                reaches_return[p] = true;
                worklist.push(p);
            }
        }
    }
    // The block control enters by (`PreservedAbi::entry_proved`). The layouts
    // of bit 57 keep reading block 0, the lowest address, as their entry, as
    // their recorded answers did.
    let entry_block = if abi.starts_at_entry() {
        *block_index.get(&graph.entry)?
    } else {
        0
    };
    if !reaches_return[entry_block] {
        return None;
    }

    let ir_schema = if abi.is_x86() {
        crate::ir::X86_AVX512_X87_IR_SCHEMA_VERSION
    } else {
        crate::ir::AARCH64_BOUNDED_OPAQUE_IR_SCHEMA_VERSION
    };
    let ir = crate::ir::lift_function_for_schema(graph, ir_schema);
    if ir.blocks.len() != n {
        return None;
    }

    let mut written_mask = 0u64;
    let mut maybe_saved_mask = 0u64;
    let mut has_unproven_call = false;
    let mut direct_callees: Vec<u64> = Vec::new();
    let mut tail_callees: Vec<u64> = Vec::new();

    for idx in 0..n {
        if !reaches_return[idx] {
            continue;
        }
        if is_tail_exit[idx] {
            tail_callees.extend_from_slice(&block_tails[idx]);
        }
        for insn in &ir.blocks[idx].instructions {
            let mut has_call = false;
            let mut has_bounded = false;
            for effect in &insn.effects {
                match effect {
                    Effect::Write {
                        destination,
                        value,
                        zero_extend_upper,
                    } => match destination {
                        Location::Register { slice } => {
                            if let Some(bit) = abi.bit_of_root(&slice.root)
                                && !is_full_self_copy(slice, value, *zero_extend_upper, abi, bit)
                            {
                                written_mask |= 1u64 << bit;
                            }
                        }
                        Location::Memory { .. } => {
                            if let Some(bit) = full_register_read_bit(value, abi) {
                                maybe_saved_mask |= 1u64 << bit;
                            }
                        }
                    },
                    Effect::StorePair { first, second, .. } => {
                        if let Some(bit) = full_register_read_bit(first, abi) {
                            maybe_saved_mask |= 1u64 << bit;
                        }
                        if let Some(bit) = full_register_read_bit(second, abi) {
                            maybe_saved_mask |= 1u64 << bit;
                        }
                    }
                    Effect::StoreMemoryLanes { values, .. }
                    | Effect::StoreWords32 { values, .. } => {
                        for val in values {
                            if let Some(bit) = full_register_read_bit(val, abi) {
                                maybe_saved_mask |= 1u64 << bit;
                            }
                        }
                    }
                    Effect::DiscardLoad { .. }
                    | Effect::Flags { .. }
                    | Effect::Arm32GuardedFlags { .. }
                    | Effect::Branch { .. }
                    | Effect::Aarch64Branch { .. }
                    | Effect::Arm32Branch { .. }
                    | Effect::MipsDelaySlot { .. }
                    | Effect::MipsBranch { .. }
                    | Effect::MipsReturn { .. }
                    | Effect::RiscvBranch { .. }
                    | Effect::Return { .. }
                    | Effect::RegisterReturn { .. }
                    | Effect::Arm32Return { .. }
                    | Effect::Nop
                    | Effect::X86Lock
                    | Effect::X86FlagUpdate { .. }
                    | Effect::X86LoadAh
                    | Effect::X86Endbranch
                    | Effect::X86CountBranch { .. }
                    | Effect::Aarch64Bti { .. }
                    | Effect::Aarch64ConditionalCompare { .. } => {}
                    Effect::X86Divide { bits, .. } | Effect::X86WideMultiply { bits, .. } => {
                        if *bits >= 16
                            && let Some(bit) = abi.bit_of_root("rdx")
                        {
                            written_mask |= 1u64 << bit;
                        }
                    }
                    Effect::X86BitTest {
                        target,
                        update: Some(_),
                        ..
                    } => {
                        if let Location::Register { slice } = target
                            && let Some(bit) = abi.bit_of_root(&slice.root)
                        {
                            written_mask |= 1u64 << bit;
                        }
                    }
                    Effect::X86BitTest { update: None, .. } => {}
                    Effect::X86BitCount { destination, .. }
                    | Effect::Aarch64VectorFloat { destination, .. }
                    | Effect::Aarch64Divide { destination, .. }
                    | Effect::Aarch64ReverseBits { destination, .. } => {
                        if let Some(bit) = abi.bit_of_root(&destination.root) {
                            written_mask |= 1u64 << bit;
                        }
                    }
                    Effect::Aarch64CompareAndSwap { compare, .. } => {
                        if let Some(bit) = abi.bit_of_root(&compare.root) {
                            written_mask |= 1u64 << bit;
                        }
                    }
                    Effect::Aarch64StoreExclusive { status, .. } => {
                        if let Some(bit) = abi.bit_of_root(&status.root) {
                            written_mask |= 1u64 << bit;
                        }
                    }
                    Effect::X86Float { op, register, .. } => {
                        if !matches!(
                            op,
                            X86FloatOp::CompareOrdered | X86FloatOp::CompareUnordered
                        ) && let Some(bit) = abi.bit_of_root(&register.root)
                        {
                            written_mask |= 1u64 << bit;
                        }
                    }
                    Effect::Aarch64Float { destination, .. }
                    | Effect::Aarch64FloatFixed { destination, .. }
                    | Effect::Aarch64PointerAuth { destination, .. } => {
                        if let Some(slice) = destination
                            && let Some(bit) = abi.bit_of_root(&slice.root)
                        {
                            written_mask |= 1u64 << bit;
                        }
                    }
                    Effect::X86RotateCarry { destination, .. }
                    | Effect::X86DoubleShift { destination, .. }
                    | Effect::X86CompareExchange { destination, .. } => {
                        if let Location::Register { slice } = destination
                            && let Some(bit) = abi.bit_of_root(&slice.root)
                        {
                            written_mask |= 1u64 << bit;
                        }
                    }
                    Effect::X86CompareExchange16B { .. } => {
                        if let Some(bit) = abi.bit_of_root("rdx") {
                            written_mask |= 1u64 << bit;
                        }
                    }
                    Effect::X86PackedStringIndex { .. } => {
                        if let Some(bit) = abi.bit_of_root("rcx") {
                            written_mask |= 1u64 << bit;
                        }
                    }
                    Effect::X86String { op, repeat, .. } => {
                        if matches!(
                            op,
                            X86StringOp::Move
                                | X86StringOp::Store
                                | X86StringOp::Compare
                                | X86StringOp::Scan
                        ) && let Some(bit) = abi.bit_of_root("rdi")
                        {
                            written_mask |= 1u64 << bit;
                        }
                        if matches!(
                            op,
                            X86StringOp::Move | X86StringOp::Load | X86StringOp::Compare
                        ) && let Some(bit) = abi.bit_of_root("rsi")
                        {
                            written_mask |= 1u64 << bit;
                        }
                        if *repeat != X86Repeat::None
                            && let Some(bit) = abi.bit_of_root("rcx")
                        {
                            written_mask |= 1u64 << bit;
                        }
                    }
                    Effect::X86System { op }
                        if abi.is_strict() && !op.register_writes().is_empty() =>
                    {
                        for reg in op.register_writes() {
                            if let Some(bit) = abi.bit_of_root(reg) {
                                written_mask |= 1u64 << bit;
                            }
                        }
                    }
                    Effect::X86System { op } => match op {
                        X86SystemOp::Cpuid => {
                            for reg in ["rcx", "rdx"] {
                                if let Some(bit) = abi.bit_of_root(reg) {
                                    written_mask |= 1u64 << bit;
                                }
                            }
                        }
                        X86SystemOp::Rdtsc | X86SystemOp::Xgetbv => {
                            if let Some(bit) = abi.bit_of_root("rdx") {
                                written_mask |= 1u64 << bit;
                            }
                        }
                        X86SystemOp::Syscall
                        | X86SystemOp::LinuxSystemCall
                        | X86SystemOp::WindowsSystemCall
                        | X86SystemOp::Breakpoint
                        | X86SystemOp::UndefinedOpcode
                        | X86SystemOp::Halt
                        | X86SystemOp::FastFail => return None,
                    },
                    Effect::Aarch64System {
                        op, destination, ..
                    } => match op {
                        Aarch64SystemOp::SupervisorCall
                        | Aarch64SystemOp::HypervisorCall
                        | Aarch64SystemOp::SecureMonitorCall => return None,
                        Aarch64SystemOp::ReadRegister
                        | Aarch64SystemOp::WriteRegister
                        | Aarch64SystemOp::WritePstate
                        | Aarch64SystemOp::Instruction
                        | Aarch64SystemOp::InstructionResult
                        | Aarch64SystemOp::Barrier
                        | Aarch64SystemOp::Hint => {
                            if let Some(slice) = destination
                                && let Some(bit) = abi.bit_of_root(&slice.root)
                            {
                                written_mask |= 1u64 << bit;
                            }
                        }
                    },
                    Effect::AbiCall {
                        target, convention, ..
                    } => {
                        has_call = true;
                        if *convention == abi.convention()
                            && let ControlTarget::Direct { address } = target
                            && let Some(local) = resolve_local(*address)
                        {
                            direct_callees.push(local);
                        } else {
                            has_unproven_call = true;
                        }
                    }
                    Effect::BoundedOpaque { registers, .. } => {
                        has_bounded = true;
                        for root in registers {
                            if let Some(bit) = abi.bit_of_root(root) {
                                written_mask |= 1u64 << bit;
                            }
                        }
                        // On x86-64, `x86_core::bounded_opaque` lists written
                        // `xmmN` roots without tracking VEX/EVEX `ymmhN`
                        // zero-extension, so clobber all `ymmh` conservatively.
                        if abi.is_x86() {
                            written_mask |= abi.ymmh_mask();
                        }
                    }
                    Effect::Arm32Float { .. }
                    | Effect::Arm32System { .. }
                    | Effect::Opaque { .. }
                    | Effect::Call { .. }
                    | Effect::Aarch64Trap { .. }
                    | Effect::SpuLocalStoreQuadword { .. }
                    | Effect::R5900Quadword { .. } => return None,
                }
            }
            if insn.status != LiftStatus::Exact && !has_call && !has_bounded {
                return None;
            }
        }
    }

    direct_callees.sort_unstable();
    direct_callees.dedup();
    tail_callees.sort_unstable();
    tail_callees.dedup();

    let unwritten_kept = if has_unproven_call {
        0
    } else {
        abi.valid_mask() & !written_mask
    };

    // Only run the private stack-slot save/restore verifier when at least one
    // written candidate register is stored full-width to memory. A register
    // the convention has a callee preserve is saved by a callee that calls
    // out, written or not: a call may clobber it as far as the proof knows.
    let saved_candidates = if abi.is_callee_saved() {
        maybe_saved_mask
    } else {
        written_mask & maybe_saved_mask
    };
    let saved_across_calls = if saved_candidates != 0 {
        prove_saved_and_restored(
            &ir,
            entry_block,
            &succs,
            &reaches_return,
            &is_return,
            &is_tail_exit,
            abi,
            saved_candidates,
        )
    } else {
        0
    };

    Some(PreservedBody {
        unwritten_kept,
        saved_across_calls,
        direct_callees,
        tail_callees,
    })
}

fn is_full_self_copy(
    slice: &RegisterSlice,
    value: &Value,
    zero_extend_upper: bool,
    abi: PreservedAbi,
    bit: u32,
) -> bool {
    !zero_extend_upper
        && slice.low_bit == 0
        && slice.bits == abi.bit_width(bit)
        && matches!(
            value,
            Value::Read { location }
                if matches!(location.as_ref(), Location::Register { slice: src } if src == slice)
        )
}

fn full_register_read_bit(value: &Value, abi: PreservedAbi) -> Option<u32> {
    let Value::Read { location } = value else {
        return None;
    };
    let Location::Register { slice } = location.as_ref() else {
        return None;
    };
    let bit = abi.bit_of_root(&slice.root)?;
    (slice.low_bit == 0 && slice.bits == abi.bit_width(bit)).then_some(bit)
}

/// Forward dataflow state for proving that a caller-saved register is saved
/// full-width to a private non-escaped stack slot before any clobber or call
/// and restored full-width before every return or tail exit.
/// Copied before every instruction (the snapshot multi-effect instructions
/// read) and at every edge, so it holds its slots inline: a copy is a few
/// hundred bytes and never an allocation.
#[derive(Clone, Copy)]
struct SaveState {
    sp_delta: i64,
    fp_delta: Option<i64>,
    /// Candidate registers currently holding their entry value.
    reg_holds_entry: u64,
    /// Private frame slots holding the entry value of a candidate.
    slots: Slots,
}

/// A private frame slot `(offset < 0, byte_width, candidate_bit)`.
type Slot = (i64, u8, u32);

/// At most [`MAX_TRACKED_SLOTS`] slots, sorted, none overlapping another.
#[derive(Clone, Copy)]
struct Slots {
    len: u8,
    items: [Slot; MAX_TRACKED_SLOTS],
}

impl Slots {
    const EMPTY: Self = Self {
        len: 0,
        items: [(0, 0, 0); MAX_TRACKED_SLOTS],
    };

    fn as_slice(&self) -> &[Slot] {
        &self.items[..usize::from(self.len)]
    }

    fn clear(&mut self) {
        self.len = 0;
    }

    /// Keep the slots `keep` accepts, in order.
    fn retain(&mut self, mut keep: impl FnMut(&Slot) -> bool) {
        let mut kept = 0;
        for index in 0..usize::from(self.len) {
            let slot = self.items[index];
            if keep(&slot) {
                self.items[kept] = slot;
                kept += 1;
            }
        }
        // `kept` is at most `len`, a `u8`.
        self.len = kept as u8;
    }

    /// Insert `slot` at its sorted place; a full set takes nothing more.
    fn insert(&mut self, slot: Slot) {
        let len = usize::from(self.len);
        if len == MAX_TRACKED_SLOTS {
            return;
        }
        let at = self.as_slice().partition_point(|&held| held < slot);
        self.items.copy_within(at..len, at + 1);
        self.items[at] = slot;
        self.len += 1;
    }
}

impl SaveState {
    fn invalidate_overlap(&mut self, start: i64, width: u8) {
        let Some(end) = start.checked_add(i64::from(width)) else {
            self.slots.clear();
            return;
        };
        self.slots.retain(|&(slot_off, slot_w, _)| {
            let Some(slot_end) = slot_off.checked_add(i64::from(slot_w)) else {
                return false;
            };
            slot_end <= start || end <= slot_off
        });
    }

    fn record_slot(&mut self, offset: i64, width: u8, bit: u32) {
        self.invalidate_overlap(offset, width);
        if offset < 0 {
            self.slots.insert((offset, width, bit));
        }
    }

    fn lookup_slot(&self, offset: i64, width: u8) -> Option<u32> {
        self.slots
            .as_slice()
            .iter()
            .find(|&&(slot_off, slot_w, _)| slot_off == offset && slot_w == width)
            .map(|&(_, _, bit)| bit)
    }

    fn join(&mut self, other: &Self) -> Option<bool> {
        if self.sp_delta != other.sp_delta {
            return None;
        }
        let mut changed = false;
        let next_fp = if self.fp_delta == other.fp_delta {
            self.fp_delta
        } else {
            None
        };
        if next_fp != self.fp_delta {
            self.fp_delta = next_fp;
            changed = true;
        }
        let next_regs = self.reg_holds_entry & other.reg_holds_entry;
        if next_regs != self.reg_holds_entry {
            self.reg_holds_entry = next_regs;
            changed = true;
        }
        // Both sets are sorted: one pass keeps the slots `other` holds too.
        let old_len = self.slots.len;
        let theirs = other.slots.as_slice();
        let mut next = 0;
        self.slots.retain(|slot| {
            while theirs.get(next).is_some_and(|held| held < slot) {
                next += 1;
            }
            theirs.get(next) == Some(slot)
        });
        if self.slots.len != old_len {
            changed = true;
        }
        Some(changed)
    }
}

fn value_mentions_register(value: &Value, name: &str) -> bool {
    match value {
        Value::Read { location } => location_mentions_register(location, name),
        Value::ReadMemoryLanes { address, .. } | Value::Address { address, .. } => {
            ea_mentions_register(address, name)
        }
        Value::Constant { .. } => false,
        Value::Extend { value, .. }
        | Value::ByteSwap { value, .. }
        | Value::CountLeadingZeros { value, .. }
        | Value::RepeatLane { value, .. }
        | Value::PackedShiftLeft { value, .. } => value_mentions_register(value, name),
        Value::MultiplyHigh { left, right, .. }
        | Value::MipsDivide { left, right, .. }
        | Value::Arm32Add8Ge { left, right }
        | Value::Binary { left, right, .. }
        | Value::PackedBinary { left, right, .. } => {
            value_mentions_register(left, name) || value_mentions_register(right, name)
        }
        Value::Arm32Select8 { left, right, ge } => {
            value_mentions_register(left, name)
                || value_mentions_register(right, name)
                || value_mentions_register(ge, name)
        }
        Value::Aarch64Aes {
            state, round_key, ..
        } => state.root == name || round_key.as_deref().is_some_and(|rk| rk.root == name),
        Value::Aarch64Intrinsic { operands, .. } | Value::X86Intrinsic { operands, .. } => {
            operands.iter().any(|op| value_mentions_register(op, name))
        }
        Value::Select {
            condition,
            when_true,
            when_false,
            ..
        } => {
            let cond_mentions = match condition {
                crate::ir::SelectCondition::Compare { operands, .. } => {
                    value_mentions_register(&operands[0], name)
                        || value_mentions_register(&operands[1], name)
                }
                _ => false,
            };
            cond_mentions
                || value_mentions_register(when_true, name)
                || value_mentions_register(when_false, name)
        }
    }
}

fn ea_mentions_register(address: &EffectiveAddress, name: &str) -> bool {
    address.base.as_ref().is_some_and(|s| s.root == name)
        || address.index.as_ref().is_some_and(|s| s.root == name)
}

fn location_mentions_register(loc: &Location, name: &str) -> bool {
    match loc {
        Location::Register { slice } => slice.root == name,
        Location::Memory { address, .. } => ea_mentions_register(address, name),
    }
}

fn stack_address_offset(
    address: &EffectiveAddress,
    sp_name: &str,
    fp_name: &str,
    state: &SaveState,
) -> Option<i64> {
    if address.index.is_some() || address.segment.is_some() || address.absolute.is_some() {
        return None;
    }
    let base = address.base.as_ref()?;
    if base.low_bit != 0 || base.bits != 64 {
        return None;
    }
    let base_delta = if base.root == sp_name {
        state.sp_delta
    } else if base.root == fp_name {
        state.fp_delta?
    } else {
        return None;
    };
    base_delta.checked_add(address.displacement)
}

fn eval_sp_or_fp_update(
    value: &Value,
    sp_name: &str,
    fp_name: &str,
    state: &SaveState,
) -> Option<i64> {
    match value {
        Value::Read { location } => {
            let Location::Register { slice } = location.as_ref() else {
                return None;
            };
            if slice.low_bit != 0 || slice.bits != 64 {
                return None;
            }
            if slice.root == sp_name {
                Some(state.sp_delta)
            } else if slice.root == fp_name {
                state.fp_delta
            } else {
                None
            }
        }
        Value::Address { address, bits: 64 } => {
            stack_address_offset(address, sp_name, fp_name, state)
        }
        Value::Binary {
            op, left, right, ..
        } => {
            let base = eval_sp_or_fp_update(left, sp_name, fp_name, state)?;
            let Value::Constant { value: imm, .. } = right.as_ref() else {
                return None;
            };
            let delta = *imm as i64;
            match op {
                BinaryOp::Add => base.checked_add(delta),
                BinaryOp::Subtract => base.checked_sub(delta),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Follow a register write for the candidate it may hit: a full-width copy
/// of itself keeps whether it holds its entry value, a full-width load of the
/// private slot that holds its entry value restores it, and any other write
/// loses it.
fn track_candidate_write(
    state: &mut SaveState,
    pre: &SaveState,
    slice: &RegisterSlice,
    value: &Value,
    zero_extend_upper: bool,
    abi: PreservedAbi,
    (sp_name, fp_name): (&str, &str),
) {
    let Some(bit) = abi.bit_of_root(&slice.root) else {
        return;
    };
    if is_full_self_copy(slice, value, zero_extend_upper, abi, bit) {
        // Preserves current `reg_holds_entry` bit.
    } else if let Value::Read { location } = value
        && let Location::Memory { address, bits } = location.as_ref()
        && slice.low_bit == 0
        && slice.bits == abi.bit_width(bit)
        && *bits == u16::from(abi.bit_width(bit))
        && let Some(off) = stack_address_offset(address, sp_name, fp_name, pre)
        && pre.lookup_slot(off, (*bits / 8) as u8) == Some(bit)
    {
        state.reg_holds_entry |= 1u64 << bit;
    } else {
        state.reg_holds_entry &= !(1u64 << bit);
    }
}

#[allow(clippy::too_many_arguments)]
fn prove_saved_and_restored(
    ir: &FunctionIr,
    entry_block: usize,
    succs: &[Vec<usize>],
    reaches_return: &[bool],
    is_return: &[bool],
    is_tail_exit: &[bool],
    abi: PreservedAbi,
    interesting_mask: u64,
) -> u64 {
    let (sp_name, fp_name) = if abi.is_x86() {
        ("rsp", "rbp")
    } else {
        ("sp", "x29")
    };
    let n = ir.blocks.len();
    let mut entry_states: Vec<Option<SaveState>> = vec![None; n];
    entry_states[entry_block] = Some(SaveState {
        sp_delta: 0,
        fp_delta: None,
        reg_holds_entry: interesting_mask,
        slots: Slots::EMPTY,
    });
    let mut worklist = Vec::with_capacity(n.min(32));
    worklist.push(entry_block);
    let mut steps = 0usize;
    let max_steps = n.saturating_mul(8).max(64);
    let mut result_mask = interesting_mask;
    let mut saw_exit = false;

    while let Some(idx) = worklist.pop() {
        steps += 1;
        if steps > max_steps {
            return 0;
        }
        let Some(mut state) = entry_states[idx] else {
            continue;
        };
        for insn in &ir.blocks[idx].instructions {
            // Snapshot pre-instruction state for simultaneous multi-effect
            // instructions (such as `push`, `pop`, `stp`, `ldp`).
            let pre = state;
            for effect in &insn.effects {
                match effect {
                    Effect::Write {
                        destination,
                        value,
                        zero_extend_upper,
                    } => match destination {
                        Location::Register { slice } => {
                            if slice.root == sp_name {
                                if slice.low_bit != 0 || slice.bits != 64 {
                                    return 0;
                                }
                                let Some(next_sp) =
                                    eval_sp_or_fp_update(value, sp_name, fp_name, &pre)
                                else {
                                    return 0;
                                };
                                state.sp_delta = next_sp;
                            } else if slice.root == fp_name {
                                state.fp_delta = if slice.low_bit == 0 && slice.bits == 64 {
                                    eval_sp_or_fp_update(value, sp_name, fp_name, &pre)
                                } else {
                                    None
                                };
                                // The frame pointer is itself a candidate of
                                // the callee-saved layouts (`rbp`).
                                track_candidate_write(
                                    &mut state,
                                    &pre,
                                    slice,
                                    value,
                                    *zero_extend_upper,
                                    abi,
                                    (sp_name, fp_name),
                                );
                            } else {
                                // Writing SP/FP address into any other register
                                // escapes the stack frame: bail out.
                                if value_mentions_register(value, sp_name)
                                    || (pre.fp_delta.is_some()
                                        && value_mentions_register(value, fp_name))
                                {
                                    // Allow a load *from* `[sp+off]` / `[fp+off]`;
                                    // only reject computing the address itself.
                                    let is_direct_stack_load = matches!(
                                        value,
                                        Value::Read { location }
                                            if matches!(location.as_ref(), Location::Memory { .. })
                                    );
                                    if !is_direct_stack_load {
                                        return 0;
                                    }
                                }
                                track_candidate_write(
                                    &mut state,
                                    &pre,
                                    slice,
                                    value,
                                    *zero_extend_upper,
                                    abi,
                                    (sp_name, fp_name),
                                );
                            }
                        }
                        Location::Memory { address, bits } => {
                            // Storing SP/FP value into memory escapes the frame.
                            if value_mentions_register(value, sp_name)
                                || (pre.fp_delta.is_some()
                                    && value_mentions_register(value, fp_name))
                            {
                                return 0;
                            }
                            let width = (*bits / 8) as u8;
                            if width == 0 {
                                return 0;
                            }
                            if let Some(off) = stack_address_offset(address, sp_name, fp_name, &pre)
                            {
                                if let Some(bit) = full_register_read_bit(value, abi)
                                    && *bits == u16::from(abi.bit_width(bit))
                                    && (pre.reg_holds_entry & (1u64 << bit)) != 0
                                {
                                    state.record_slot(off, width, bit);
                                } else {
                                    state.invalidate_overlap(off, width);
                                }
                            } else if ea_mentions_register(address, sp_name)
                                || (pre.fp_delta.is_some()
                                    && ea_mentions_register(address, fp_name))
                            {
                                // Indexed stack store could overwrite any slot.
                                return 0;
                            }
                        }
                    },
                    Effect::StorePair {
                        address,
                        element_bits,
                        first,
                        second,
                    } => {
                        if value_mentions_register(first, sp_name)
                            || value_mentions_register(second, sp_name)
                            || (pre.fp_delta.is_some()
                                && (value_mentions_register(first, fp_name)
                                    || value_mentions_register(second, fp_name)))
                        {
                            return 0;
                        }
                        let width = (*element_bits / 8) as u8;
                        if width == 0 {
                            return 0;
                        }
                        if let Some(off0) = stack_address_offset(address, sp_name, fp_name, &pre) {
                            let Some(off1) = off0.checked_add(i64::from(width)) else {
                                return 0;
                            };
                            for (off, val) in [(off0, first), (off1, second.as_ref())] {
                                if let Some(bit) = full_register_read_bit(val, abi)
                                    && *element_bits == u16::from(abi.bit_width(bit))
                                    && (pre.reg_holds_entry & (1u64 << bit)) != 0
                                {
                                    state.record_slot(off, width, bit);
                                } else {
                                    state.invalidate_overlap(off, width);
                                }
                            }
                        } else if ea_mentions_register(address, sp_name)
                            || (pre.fp_delta.is_some() && ea_mentions_register(address, fp_name))
                        {
                            return 0;
                        }
                    }
                    Effect::StoreMemoryLanes { address, .. }
                    | Effect::StoreWords32 { address, .. } => {
                        if ea_mentions_register(address, sp_name)
                            || (pre.fp_delta.is_some() && ea_mentions_register(address, fp_name))
                        {
                            return 0;
                        }
                    }
                    Effect::AbiCall { .. } => {
                        // Any slot below current SP (red zone) is clobbered by
                        // the call; private slots at or above current SP stay
                        // intact because SP/FP never escaped.
                        state
                            .slots
                            .retain(|&(slot_off, _, _)| slot_off >= pre.sp_delta);
                        // Clear all candidate registers conservatively so
                        // `saved_across_calls` holds even across external calls.
                        state.reg_holds_entry = 0;
                    }
                    Effect::BoundedOpaque {
                        registers, memory, ..
                    } => {
                        if *memory {
                            return 0;
                        }
                        for root in registers {
                            if root == sp_name {
                                return 0;
                            }
                            if root == fp_name {
                                state.fp_delta = None;
                            }
                            if let Some(bit) = abi.bit_of_root(root) {
                                state.reg_holds_entry &= !(1u64 << bit);
                            }
                        }
                        if abi.is_x86() {
                            state.reg_holds_entry &= !abi.ymmh_mask();
                        }
                    }
                    Effect::X86Divide { bits, .. } | Effect::X86WideMultiply { bits, .. } => {
                        if *bits >= 16
                            && let Some(bit) = abi.bit_of_root("rdx")
                        {
                            state.reg_holds_entry &= !(1u64 << bit);
                        }
                    }
                    Effect::X86BitTest {
                        target,
                        update: Some(_),
                        ..
                    } => {
                        if let Location::Register { slice } = target
                            && let Some(bit) = abi.bit_of_root(&slice.root)
                        {
                            state.reg_holds_entry &= !(1u64 << bit);
                        } else if matches!(target, Location::Memory { .. }) {
                            return 0;
                        }
                    }
                    Effect::X86BitCount { destination, .. }
                    | Effect::Aarch64VectorFloat { destination, .. }
                    | Effect::Aarch64Divide { destination, .. }
                    | Effect::Aarch64ReverseBits { destination, .. } => {
                        if let Some(bit) = abi.bit_of_root(&destination.root) {
                            state.reg_holds_entry &= !(1u64 << bit);
                        }
                    }
                    Effect::Aarch64CompareAndSwap { compare, .. } => {
                        if let Some(bit) = abi.bit_of_root(&compare.root) {
                            state.reg_holds_entry &= !(1u64 << bit);
                        }
                    }
                    Effect::Aarch64StoreExclusive { status, .. } => {
                        if let Some(bit) = abi.bit_of_root(&status.root) {
                            state.reg_holds_entry &= !(1u64 << bit);
                        }
                    }
                    Effect::X86Float { op, register, .. } => {
                        if !matches!(
                            op,
                            X86FloatOp::CompareOrdered | X86FloatOp::CompareUnordered
                        ) && let Some(bit) = abi.bit_of_root(&register.root)
                        {
                            state.reg_holds_entry &= !(1u64 << bit);
                        }
                    }
                    Effect::Aarch64Float { destination, .. }
                    | Effect::Aarch64FloatFixed { destination, .. }
                    | Effect::Aarch64PointerAuth { destination, .. }
                    | Effect::Aarch64System { destination, .. } => {
                        if let Some(slice) = destination
                            && let Some(bit) = abi.bit_of_root(&slice.root)
                        {
                            state.reg_holds_entry &= !(1u64 << bit);
                        }
                    }
                    Effect::X86RotateCarry { destination, .. }
                    | Effect::X86DoubleShift { destination, .. }
                    | Effect::X86CompareExchange { destination, .. } => match destination {
                        Location::Register { slice } => {
                            if let Some(bit) = abi.bit_of_root(&slice.root) {
                                state.reg_holds_entry &= !(1u64 << bit);
                            }
                        }
                        Location::Memory { .. } => return 0,
                    },
                    Effect::X86CompareExchange16B { .. } => return 0,
                    Effect::X86PackedStringIndex { .. } => {
                        if let Some(bit) = abi.bit_of_root("rcx") {
                            state.reg_holds_entry &= !(1u64 << bit);
                        }
                    }
                    Effect::X86String { op, repeat, .. } => {
                        if matches!(op, X86StringOp::Move | X86StringOp::Store) {
                            // String store could write anywhere if address aliased,
                            // though SP never escaped; still clear index regs.
                        }
                        if matches!(
                            op,
                            X86StringOp::Move
                                | X86StringOp::Store
                                | X86StringOp::Compare
                                | X86StringOp::Scan
                        ) && let Some(bit) = abi.bit_of_root("rdi")
                        {
                            state.reg_holds_entry &= !(1u64 << bit);
                        }
                        if matches!(
                            op,
                            X86StringOp::Move | X86StringOp::Load | X86StringOp::Compare
                        ) && let Some(bit) = abi.bit_of_root("rsi")
                        {
                            state.reg_holds_entry &= !(1u64 << bit);
                        }
                        if *repeat != X86Repeat::None
                            && let Some(bit) = abi.bit_of_root("rcx")
                        {
                            state.reg_holds_entry &= !(1u64 << bit);
                        }
                    }
                    Effect::X86System { op }
                        if abi.is_strict() && !op.register_writes().is_empty() =>
                    {
                        for reg in op.register_writes() {
                            if let Some(bit) = abi.bit_of_root(reg) {
                                state.reg_holds_entry &= !(1u64 << bit);
                            }
                        }
                    }
                    Effect::X86System { op } => match op {
                        X86SystemOp::Cpuid => {
                            for reg in ["rcx", "rdx"] {
                                if let Some(bit) = abi.bit_of_root(reg) {
                                    state.reg_holds_entry &= !(1u64 << bit);
                                }
                            }
                        }
                        X86SystemOp::Rdtsc | X86SystemOp::Xgetbv => {
                            if let Some(bit) = abi.bit_of_root("rdx") {
                                state.reg_holds_entry &= !(1u64 << bit);
                            }
                        }
                        _ => return 0,
                    },
                    Effect::Return { stack_pop_bytes } => {
                        // A `ret` pops the 8-byte return address on x86-64
                        // (`stack_pop_bytes` is extra callee-popped bytes);
                        // require `sp_delta == 0` right before `ret`.
                        if *stack_pop_bytes != 0 {
                            return 0;
                        }
                    }
                    Effect::DiscardLoad { .. }
                    | Effect::Flags { .. }
                    | Effect::Arm32GuardedFlags { .. }
                    | Effect::Branch { .. }
                    | Effect::Aarch64Branch { .. }
                    | Effect::Arm32Branch { .. }
                    | Effect::MipsDelaySlot { .. }
                    | Effect::MipsBranch { .. }
                    | Effect::MipsReturn { .. }
                    | Effect::RiscvBranch { .. }
                    | Effect::RegisterReturn { .. }
                    | Effect::Arm32Return { .. }
                    | Effect::Nop
                    | Effect::X86Lock
                    | Effect::X86FlagUpdate { .. }
                    | Effect::X86LoadAh
                    | Effect::X86Endbranch
                    | Effect::X86CountBranch { .. }
                    | Effect::X86BitTest { update: None, .. }
                    | Effect::Aarch64Bti { .. }
                    | Effect::Aarch64ConditionalCompare { .. } => {}
                    Effect::Arm32Float { .. }
                    | Effect::Arm32System { .. }
                    | Effect::Opaque { .. }
                    | Effect::Call { .. }
                    | Effect::Aarch64Trap { .. }
                    | Effect::SpuLocalStoreQuadword { .. }
                    | Effect::R5900Quadword { .. } => return 0,
                }
            }
        }
        if is_return[idx] || is_tail_exit[idx] {
            if state.sp_delta != 0 {
                return 0;
            }
            saw_exit = true;
            result_mask &= state.reg_holds_entry;
            if result_mask == 0 {
                return 0;
            }
        }
        for &s in &succs[idx] {
            if !reaches_return[s] {
                continue;
            }
            match &mut entry_states[s] {
                None => {
                    entry_states[s] = Some(state);
                    worklist.push(s);
                }
                Some(existing) => match existing.join(&state) {
                    None => return 0,
                    Some(true) => worklist.push(s),
                    Some(false) => {}
                },
            }
        }
    }

    if saw_exit { result_mask } else { 0 }
}

/// Solve the greatest fixed point of preserved registers starting at `entry`,
/// following direct and tail callees up to [`MAX_PRESERVED_BODIES`] distinct
/// bodies.
///
/// Direct recursion (`A -> A`) and mutual recursion (`A -> B -> A`) converge
/// soundly to the exact set of registers preserved by all paths through the
/// cycle; any unproven callee or callee beyond `MAX_PRESERVED_BODIES`
/// conservatively contributes `0`.
#[cfg(test)]
pub(crate) fn solve_preserved_fixpoint(
    entry: u64,
    fetch: impl FnMut(u64) -> Option<Arc<PreservedBody>>,
) -> u64 {
    solve_preserved_fixpoint_for(entry, u64::MAX, fetch).0
}

/// Greatest fixed point of preserved registers starting at `entry`, pruning
/// the transitive BFS early whenever no bit in `wanted` can survive.
///
/// Returns `(mask, is_full)`:
/// - When `is_full` is `true`, `mask` is the exact full greatest fixed point
///   for `entry` across all candidate bits and may be cached globally.
/// - When `is_full` is `false`, `mask` is `0` because the search proved that
///   no bit in `wanted` can survive (bits outside `wanted` were not solved).
pub(crate) fn solve_preserved_fixpoint_for(
    entry: u64,
    wanted: u64,
    mut fetch: impl FnMut(u64) -> Option<Arc<PreservedBody>>,
) -> (u64, bool) {
    if wanted == 0 {
        return (0, false);
    }
    let Some(root_body) = fetch(entry) else {
        return (0, true);
    };
    let root_upper = root_body.upper_bound();
    if root_upper == 0 {
        return (0, true);
    }
    if (root_upper & wanted) == 0 {
        return (0, false);
    }
    if root_body.direct_callees.is_empty() && root_body.tail_callees.is_empty() {
        return (root_upper, true);
    }

    // BFS over reachable local callees, bounded by `MAX_PRESERVED_BODIES`.
    let mut nodes: Vec<(u64, Option<Arc<PreservedBody>>)> = Vec::with_capacity(8);
    let mut index_of: FastHashMap<u64, usize> =
        FastHashMap::with_capacity_and_hasher(8, Default::default());
    index_of.insert(entry, 0);
    nodes.push((entry, Some(Arc::clone(&root_body))));

    // Depth-1 fast prune: tighten `root_body`'s own upper bound against its
    // immediate direct and tail callees before expanding deeper layers.
    let mut root_saved = root_body.saved_across_calls;
    let mut root_unwritten = root_body.unwritten_kept;
    for &callee in &root_body.direct_callees {
        let upper = if let Some(&idx) = index_of.get(&callee) {
            nodes[idx].1.as_ref().map_or(0, |b| b.upper_bound())
        } else if nodes.len() < MAX_PRESERVED_BODIES {
            let idx = nodes.len();
            index_of.insert(callee, idx);
            let fetched = fetch(callee);
            let u = fetched.as_ref().map_or(0, |b| b.upper_bound());
            nodes.push((callee, fetched));
            u
        } else {
            0
        };
        root_unwritten &= upper;
        if ((root_saved | root_unwritten) & wanted) == 0 {
            return (0, false);
        }
    }
    for &tail in &root_body.tail_callees {
        let upper = if let Some(&idx) = index_of.get(&tail) {
            nodes[idx].1.as_ref().map_or(0, |b| b.upper_bound())
        } else if nodes.len() < MAX_PRESERVED_BODIES {
            let idx = nodes.len();
            index_of.insert(tail, idx);
            let fetched = fetch(tail);
            let u = fetched.as_ref().map_or(0, |b| b.upper_bound());
            nodes.push((tail, fetched));
            u
        } else {
            0
        };
        root_saved &= upper;
        root_unwritten &= upper;
        if ((root_saved | root_unwritten) & wanted) == 0 {
            return (0, false);
        }
    }

    let mut cursor = 1usize;
    while cursor < nodes.len() {
        let deps: Vec<u64> = match &nodes[cursor].1 {
            Some(body) => body
                .direct_callees
                .iter()
                .chain(&body.tail_callees)
                .copied()
                .collect(),
            None => Vec::new(),
        };
        cursor += 1;
        for target in deps {
            if index_of.contains_key(&target) {
                continue;
            }
            if nodes.len() >= MAX_PRESERVED_BODIES {
                // Beyond budget: leave out of `index_of` so lookup returns 0.
                continue;
            }
            let idx = nodes.len();
            index_of.insert(target, idx);
            let fetched = fetch(target);
            nodes.push((target, fetched));
        }
    }

    // Greatest fixed point: start at each node's local upper bound and
    // monotonically tighten until stable.
    let mut masks: Vec<u64> = nodes
        .iter()
        .map(|(_, body)| body.as_ref().map_or(0, |b| b.upper_bound()))
        .collect();

    loop {
        let mut changed = false;
        for (idx, (_, body)) in nodes.iter().enumerate() {
            let Some(body) = body else {
                continue;
            };
            let mut unwritten = body.unwritten_kept;
            if unwritten != 0 {
                for &callee in &body.direct_callees {
                    let m = index_of.get(&callee).map_or(0, |&c| masks[c]);
                    unwritten &= m;
                    if unwritten == 0 {
                        break;
                    }
                }
            }
            let mut next = body.saved_across_calls | unwritten;
            if next != 0 {
                for &tail in &body.tail_callees {
                    let m = index_of.get(&tail).map_or(0, |&c| masks[c]);
                    next &= m;
                    if next == 0 {
                        break;
                    }
                }
            }
            if next != masks[idx] {
                masks[idx] = next;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    (masks[0], true)
}

/// Preserved-register bits actually demanded by shown HIR values or undischarged
/// floating-point issues, grouped by direct call instruction address.
#[derive(Default)]
pub(crate) struct NeededPreservedCalls {
    /// `(call_instruction_address, candidate_bit_mask)` pairs.
    by_call_addr: Vec<(u64, u64)>,
    /// True when the function still carries an undischarged floating-point
    /// return/argument issue (`FloatReturnNotRendered` or
    /// `FloatCallArgumentNotRendered`), so direct calls are checked for
    /// preserved vector registers.
    need_all_vectors: bool,
}

impl NeededPreservedCalls {
    pub(crate) fn is_empty(&self) -> bool {
        self.by_call_addr.is_empty() && !self.need_all_vectors
    }

    fn mask_for(&self, call_addr: u64) -> u64 {
        self.by_call_addr
            .iter()
            .find_map(|&(addr, mask)| (addr == call_addr).then_some(mask))
            .unwrap_or(0)
    }

    fn insert(&mut self, call_addr: u64, mask: u64) {
        if mask == 0 {
            return;
        }
        if let Some((_, existing)) = self.by_call_addr.iter_mut().find(|(a, _)| *a == call_addr) {
            *existing |= mask;
        } else {
            self.by_call_addr.push((call_addr, mask));
        }
    }
}

fn var_abi_bit(function: &hir::Function, var: VarId, abi: PreservedAbi) -> Option<u32> {
    match function.vars.get(usize::from(var)).map(|v| &v.variable) {
        Some(Variable::Register { root }) => abi.bit_of_root(root),
        _ => None,
    }
}

fn shown_call(table: &CallTable, call: Option<ValueId>, block: BlockId) -> Option<&RecoveredCall> {
    let recovered = match call {
        Some(id) => table.of_value(id),
        None => table.of_block(block),
    }?;
    // A call whose arguments are hidden, incomplete, or unknown (`(?)`) may
    // still read any candidate argument; a recovered zero-argument heuristic
    // call already prints `f()` without unknown arguments.
    let unknown = recovered.hide_arguments
        || recovered.incomplete_arguments
        || matches!(
            recovered.arity,
            calls::Source::Unknown | calls::Source::AbiDefault
        );
    (!unknown).then_some(recovered)
}

fn record_insn_bit(
    needed: &mut NeededPreservedCalls,
    function: &hir::Function,
    ix: InsnIx,
    mask: u64,
) {
    if let Some(insn) = function.insns.get(ix as usize) {
        needed.insert(insn.address, mask);
    }
}

/// Inspect the simplified, call-recovered HIR to find only the `(call_addr,
/// reg_mask)` pairs that actually produce a shown-live `Op::Unknown` or
/// vector/extra `Op::CallResult` (or an undischarged XMM issue).
///
/// Functions with no remaining candidate unknown or float issue bail out after
/// a single zero-allocation scan over `function.values`, keeping cost
/// negligible on the vast majority of functions.
pub(crate) fn collect_needed_preserved_calls(
    function: &hir::Function,
    table: &CallTable,
    abi: PreservedAbi,
) -> NeededPreservedCalls {
    let need_all_vectors = function.issues.iter().any(|issue| {
        matches!(
            issue.kind,
            IssueKind::FloatReturnNotRendered | IssueKind::FloatCallArgumentNotRendered
        )
    });
    let has_candidate = need_all_vectors
        || function.values.iter().any(|value| {
            value.uses > 0
                && match value.op {
                    Op::Unknown { var, .. } => var_abi_bit(function, var, abi).is_some(),
                    Op::CallResult {
                        loc: RetLoc::Vector(var) | RetLoc::Live(var),
                        ..
                    } => var_abi_bit(function, var, abi)
                        .is_some_and(|bit| ((1u64 << bit) & abi.vector_mask()) != 0),
                    _ => false,
                }
        });
    if !has_candidate {
        return NeededPreservedCalls::default();
    }

    let mut needed = NeededPreservedCalls {
        by_call_addr: Vec::new(),
        need_all_vectors,
    };

    let count = function.values.len();
    let mut visited = vec![false; count];
    let mut stack: Vec<ValueId> = Vec::with_capacity(32);
    let push_val = |visited: &mut [bool], stack: &mut Vec<ValueId>, id: ValueId| {
        let idx = id as usize;
        if idx < visited.len() && !visited[idx] {
            visited[idx] = true;
            stack.push(id);
        }
    };

    for (block_idx, block) in function.blocks.iter().enumerate() {
        for &id in &block.body {
            if function.is_root(id) {
                push_val(&mut visited, &mut stack, id);
            }
        }
        match &block.term {
            Terminator::TailCall { site, values } => {
                if let Target::Indirect { value } = site.target {
                    push_val(&mut visited, &mut stack, value);
                }
                push_val(&mut visited, &mut stack, site.mem);
                match shown_call(table, None, block_idx as BlockId) {
                    Some(recovered) => {
                        for arg in &recovered.args {
                            push_val(&mut visited, &mut stack, arg.value);
                        }
                    }
                    None => {
                        for arg in &site.args {
                            push_val(&mut visited, &mut stack, arg.value);
                        }
                    }
                }
                for &(_, value) in values {
                    push_val(&mut visited, &mut stack, value);
                }
            }
            term => term.for_each_operand(|op| push_val(&mut visited, &mut stack, op)),
        }
    }

    while let Some(id) = stack.pop() {
        let value = &function.values[id as usize];
        match &value.op {
            Op::Unknown { var, cause } => {
                if let Some(bit) = var_abi_bit(function, *var, abi) {
                    let mask = 1u64 << bit;
                    record_insn_bit(&mut needed, function, *cause, mask);
                    for &ix in function.origins.members(value.origin) {
                        record_insn_bit(&mut needed, function, ix, mask);
                    }
                }
            }
            Op::CallResult {
                call,
                loc: RetLoc::Vector(var) | RetLoc::Live(var),
            } => {
                if let Some(bit) = var_abi_bit(function, *var, abi) {
                    let mask = 1u64 << bit;
                    if (mask & abi.vector_mask()) != 0 {
                        let call_val = function.value(*call);
                        for &ix in function.origins.members(call_val.origin) {
                            record_insn_bit(&mut needed, function, ix, mask);
                        }
                    }
                }
                push_val(&mut visited, &mut stack, *call);
            }
            Op::Call(site) => {
                if let Target::Indirect { value } = site.target {
                    push_val(&mut visited, &mut stack, value);
                }
                push_val(&mut visited, &mut stack, site.mem);
                match shown_call(table, Some(id), 0) {
                    Some(recovered) => {
                        for arg in &recovered.args {
                            push_val(&mut visited, &mut stack, arg.value);
                        }
                    }
                    None => {
                        for arg in &site.args {
                            push_val(&mut visited, &mut stack, arg.value);
                        }
                    }
                }
            }
            op => op.for_each_operand(|operand| push_val(&mut visited, &mut stack, operand)),
        }
    }

    needed
}

/// Attach proved preserved-register self-writes to direct calls in `ir` under
/// `abi` ONLY for the `(call_addr, bit_mask)` entries requested by `needed`.
///
/// `local_cache` stores `(target, queried_bits, proved_bits)` across retry
/// rounds of the same caller. `rollback` records `(block_idx, insn_idx,
/// prev_effect_len)` for every modified call so the caller can restore `ir`
/// without cloning it if a retry hits the work budget.
pub(crate) fn apply_proved_needed_calls(
    ir: &mut FunctionIr,
    abi: PreservedAbi,
    needed: &NeededPreservedCalls,
    local_cache: &mut Vec<(u64, u64, u64)>,
    rollback: &mut Vec<(usize, usize, usize)>,
    mut query: impl FnMut(u64, u64) -> u64,
) -> u32 {
    rollback.clear();
    if needed.is_empty() {
        return 0;
    }
    let expected_convention = abi.convention();
    let all_vec = if needed.need_all_vectors {
        abi.vector_mask()
    } else {
        0
    };
    let mut changed = 0u32;

    for (b_idx, block) in ir.blocks.iter_mut().enumerate() {
        for (i_idx, instruction) in block.instructions.iter_mut().enumerate() {
            let [
                Effect::AbiCall {
                    target: ControlTarget::Direct { address },
                    convention,
                    ..
                },
                kept @ ..,
            ] = instruction.effects.as_slice()
            else {
                continue;
            };
            if *convention != expected_convention || !kept.iter().all(keeps) {
                continue;
            }
            let target = *address;
            let wanted_raw = all_vec | needed.mask_for(instruction.address);
            if wanted_raw == 0 {
                continue;
            }
            let mut already_kept = 0u64;
            for root in kept_registers(&instruction.effects) {
                if let Some(bit) = abi.bit_of_root(root) {
                    already_kept |= 1u64 << bit;
                }
            }
            let wanted = wanted_raw & !already_kept;
            if wanted == 0 {
                continue;
            }
            let proved = if let Some((_, queried, proved)) =
                local_cache.iter_mut().find(|(a, _, _)| *a == target)
            {
                let missing = wanted & !*queried;
                if missing != 0 {
                    let mask = query(target, missing) & abi.valid_mask();
                    *queried |= missing;
                    *proved |= mask;
                }
                *proved
            } else {
                let mask = query(target, wanted) & abi.valid_mask();
                local_cache.push((target, wanted, mask));
                mask
            };
            let mut add_mask = proved & wanted;
            if add_mask == 0 {
                continue;
            }
            let prev_len = instruction.effects.len();
            while add_mask != 0 {
                let bit = add_mask.trailing_zeros();
                add_mask &= add_mask - 1;
                if let Some(root) = abi.root_of_bit(bit)
                    && let Some(slice) = whole_register(root)
                {
                    instruction.effects.push(Effect::Write {
                        destination: Location::Register {
                            slice: slice.clone(),
                        },
                        value: Value::Read {
                            location: Box::new(Location::Register { slice }),
                        },
                        zero_extend_upper: false,
                    });
                }
            }
            if instruction.effects.len() > prev_len {
                rollback.push((b_idx, i_idx, prev_len));
                changed += 1;
            }
        }
    }
    changed
}

/// Revert every self-write pushed by the last [`apply_proved_needed_calls`].
pub(crate) fn rollback_proved_calls(ir: &mut FunctionIr, rollback: &[(usize, usize, usize)]) {
    for &(b_idx, i_idx, prev_len) in rollback {
        ir.blocks[b_idx].instructions[i_idx]
            .effects
            .truncate(prev_len);
    }
}

#[cfg(test)]
#[path = "callee_effects_preserved_tests.rs"]
mod tests;
