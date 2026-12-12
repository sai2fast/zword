//! Registers a direct callee hands back unchanged, read from the callee's
//! own code.
//!
//! A call under the image's convention leaves every register the
//! convention does not preserve unknown at its continuation. Compilers
//! that allocate registers across functions (MSVC with link-time code
//! generation, GCC's `-fipa-ra`) let a caller keep a value in such a
//! register over a call to a callee they know does not write it, and read
//! it after the call. Under the convention alone that read is unknown.
//!
//! The summary here is an inference from the callee's bytes: the callee is
//! analyzed on its own (sweep profile v45 rules, a small bound), lifted and
//! built into SSA, and a register counts as handed back only when every
//! normal return of the callee holds the value the register had at its
//! entry, and the callee has no exit whose continuation is not recovered
//! (a tail jump, an unresolved jump), no instruction the lifter does not
//! model, and no call that may change the register. A callee that is not
//! understood that completely gives no summary, and the caller keeps the
//! convention's assumption.
//!
//! A callee that calls nothing and is understood completely also defines
//! every register it writes: a caller that reads such a register after the
//! call (code the compiler outlined into a shared tail, as LLVM's machine
//! outliner does) reads the callee's output, not an unknown. A register the
//! callee reloads from its own stack frame is not counted: the SSA form does
//! not follow the stack, so the reload may be the caller's value restored.
//!
//! The summaries are recorded in the caller's graph as warnings with
//! [`CALLEE_PRESERVES_WARNING_PREFIX`] and [`CALLEE_WRITES_WARNING_PREFIX`],
//! for the decompiler to read (see [`keep_across_calls`] and
//! `decompile::call_results`). They are evidence, not gaps: a graph is not
//! partial for them.

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::analysis::{AnalysisStatus, Limits};
use crate::decompile::hir::{Op, Terminator, VarId};
use crate::decompile::ssa_build::{self, BuildOptions};
use crate::ir::{
    CallConvention, ControlTarget, Effect, FunctionIr, LiftStatus, Location, RegisterSlice, Value,
};
use crate::ssa::Variable;

/// Prefix of the warning that lists, per direct callee, the registers
/// outside the image convention's preserved set that the callee hands back
/// unchanged.
pub const CALLEE_PRESERVES_WARNING_PREFIX: &str = "callee preserves: ";

/// Prefix of the warning that lists, per direct callee that calls nothing,
/// the registers and flags it leaves a value of its own in that this
/// function reads after a call (see [`Summary::written`]).
pub const CALLEE_WRITES_WARNING_PREFIX: &str = "callee writes: ";

/// Registers overwritten on a witnessed return despite the normal ABI.
pub const CALLEE_OVERWRITES_PRESERVED_WARNING_PREFIX: &str = "callee overwrites preserved: ";

const AARCH64_PRESERVED_GPRS: [&str; 10] = [
    "x19", "x20", "x21", "x22", "x23", "x24", "x25", "x26", "x27", "x28",
];

/// Bound of the callee analysis behind one summary: small functions are
/// the ones whose callers keep values in scratch registers over a call.
pub(crate) const SUMMARY_LIMITS: Limits = Limits {
    max_instructions: 512,
    max_blocks: 64,
};

/// Expanded callee analysis bound for ELF AArch64 under `SummaryMode::Current`
/// (`v145`), covering medium helpers with jump tables or stack-canary checks.
pub(crate) const SUMMARY_LIMITS_V2: Limits = Limits {
    max_instructions: 1024,
    max_blocks: 128,
};

/// Distinct callees summarized per function, in address order.
pub(crate) const MAX_SUMMARIZED_CALLEES: usize = 64;

/// Expanded per-function callee budget for ELF AArch64 under
/// `SummaryMode::Current` (`v145`).
pub(crate) const MAX_SUMMARIZED_CALLEES_V2: usize = 256;

/// Selects between the historical pre-v142 callee-summary rules (`Legacy`),
/// the archived v142 ELF AArch64 rules (`BoundedV1`), and the current v145
/// ELF AArch64 rules (`Current`: consumes `Effect::BoundedOpaque` register sets,
/// summarizes `Partial` graphs whose `Return`-reaching paths are complete with
/// trap-only off-path blocks, follows local direct tail jumps `b target`, and
/// raises nesting/callee caps).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum SummaryMode {
    Legacy,
    BoundedV1,
    /// The ELF AArch64 summaries of sweep `v145` (`AnalysisProfile::PreTrapNoReturn`).
    Current,
    /// `Current` with a partial graph summarized only when every trap that
    /// ends one of its paths is `brk #1` or `udf`
    /// (`partial_graph_traps_never_return`): the ELF AArch64 summaries of
    /// sweep `v147` (`AnalysisProfile::PreStrictTraps`).
    TrapChecked,
    /// `Current` with a partial graph summarized only when every warning it
    /// carries is one a summary explains (`partial_graph_is_explained`): a
    /// call that does not return, a tail jump, an unresolved indirect call,
    /// a nested callee's effects, or a trap that never returns, any
    /// `brk #imm16` (GCC's `brk #1000` among them) or `udf #imm16`. ELF
    /// AArch64 under `AnalysisProfile::Current` (sweep `v149`).
    TrapCheckedStrict,
}

impl SummaryMode {
    /// The v2 rules (`v145` and later): `x18`, bounded opaque register
    /// sets, partial graphs, direct tail jumps and the raised caps.
    pub(crate) const fn is_v2(self) -> bool {
        matches!(
            self,
            Self::Current | Self::TrapChecked | Self::TrapCheckedStrict
        )
    }

    /// The extended AArch64 analysis (`v142` and later).
    pub(crate) const fn is_extended(self) -> bool {
        matches!(
            self,
            Self::BoundedV1 | Self::Current | Self::TrapChecked | Self::TrapCheckedStrict
        )
    }
}

/// The registers a summary is computed for: the general-purpose registers
/// the platform convention does not preserve, except the integer result
/// register (the call's result), and on AArch64 the intra-procedure-call
/// registers x16 and x17 (a linker veneer may change them) and the link
/// register. Under `SummaryMode::Current`, ELF AArch64 also includes `x18`: on
/// Linux ELF GCC `-fipa-ra` allocates it as an ordinary temporary across
/// local calls, while Darwin and Windows ARM64 reserve `x18` as the platform
/// register and keep `x1..x15` under their archived analyzer version.
fn candidates_for(architecture: &str, format: &str, mode: SummaryMode) -> &'static [&'static str] {
    match (format, architecture, mode) {
        ("pe", "x86_64", _) => &["rcx", "rdx", "r8", "r9", "r10", "r11"],
        ("elf" | "macho", "x86_64", _) => &["rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11"],
        (
            "elf",
            "aarch64",
            SummaryMode::BoundedV1
            | SummaryMode::Current
            | SummaryMode::TrapChecked
            | SummaryMode::TrapCheckedStrict,
        ) => &[
            "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13",
            "x14", "x15", "x18",
        ],
        ("elf" | "macho" | "pe", "aarch64", _) => &[
            "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13",
            "x14", "x15",
        ],
        _ => &[],
    }
}

/// The names under which an instruction's text may mention a register of
/// [`candidates`]: its whole-register and narrower names.
#[cfg(test)]
pub(crate) fn text_names(root: &str) -> Vec<String> {
    match root {
        "rcx" => ["rcx", "ecx", "cx", "cl", "ch"].map(str::to_owned).to_vec(),
        "rdx" => ["rdx", "edx", "dx", "dl", "dh"].map(str::to_owned).to_vec(),
        "rsi" => ["rsi", "esi", "si", "sil"].map(str::to_owned).to_vec(),
        "rdi" => ["rdi", "edi", "di", "dil"].map(str::to_owned).to_vec(),
        x86 if x86.starts_with('r') => ["", "d", "w", "b"]
            .iter()
            .map(|suffix| format!("{x86}{suffix}"))
            .collect(),
        arm => match arm.strip_prefix('x') {
            Some(number) => vec![arm.to_owned(), format!("w{number}")],
            None => vec![arm.to_owned()],
        },
    }
}

/// What a callee does to the registers of its caller, as far as its code
/// shows it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct Summary {
    /// Registers of [`candidates`] every normal return hands back with the
    /// value they had at entry.
    pub kept: Vec<&'static str>,
    /// For a callee that calls nothing: the registers and flags every
    /// normal return holds a value the callee's own code defined in. A
    /// caller that reads one after the call reads the callee's output.
    pub written: Vec<String>,
    /// Observed nonstandard writes and whether every normal return defines one.
    pub preserved_writes: Vec<(&'static str, bool)>,
}

/// Summaries one capture keeps, for one image at a time.
const MAX_CACHED_SUMMARIES: usize = 1 << 16;
/// Fingerprint bytes one capture keeps; the cache starts over beyond it, so
/// that callees of hostile size cannot grow it without bound.
const MAX_CACHED_BYTES: usize = 16 << 20;
/// Bytes at a callee's start read for the cache's image key.
const CHECKED_BYTES: usize = 64;

/// The bytes a summary was computed from: every instruction of the callee
/// graph, as runs of consecutive addresses. A cached summary is reused only
/// when the image still holds exactly these bytes there.
///
/// An image that reads a paged verified capture cannot come to hold other
/// bytes (see [`crate::image::Image::verified_capture_id`]): its summaries
/// are cached under the capture's identity with an empty fingerprint, and
/// the cache does not keep a second copy of the callees' code.
type Fingerprint = Vec<(u64, Vec<u8>)>;

#[derive(Default)]
pub(crate) struct Cache {
    image: u64,
    /// The verified capture the summaries were computed from, for an image
    /// that reads one.
    capture: Option<u64>,
    /// By callee, nested depth, and summary mode.
    summaries: crate::fast_hash::FastHashMap<(u64, u32, SummaryMode), (Arc<Fingerprint>, Summary)>,
    /// Fingerprint bytes held in `summaries`.
    bytes: usize,
}

/// The fingerprint of every summary of a verified capture.
fn no_fingerprint() -> Arc<Fingerprint> {
    static EMPTY: std::sync::OnceLock<Arc<Fingerprint>> = std::sync::OnceLock::new();
    Arc::clone(EMPTY.get_or_init(Arc::default))
}

impl Cache {
    /// Keep `summary` of `target`, within [`MAX_CACHED_SUMMARIES`] and
    /// [`MAX_CACHED_BYTES`]: the cache starts over when either would be
    /// exceeded, and a fingerprint larger than the byte bound is not kept.
    fn remember(
        &mut self,
        target: (u64, u32, SummaryMode),
        fingerprint: Arc<Fingerprint>,
        summary: Summary,
    ) {
        let size = fingerprint_bytes(&fingerprint);
        if size > MAX_CACHED_BYTES {
            return;
        }
        if let Some((old, _)) = self.summaries.remove(&target) {
            self.bytes -= fingerprint_bytes(&old);
        }
        if self.summaries.len() >= MAX_CACHED_SUMMARIES || self.bytes + size > MAX_CACHED_BYTES {
            self.summaries.clear();
            self.bytes = 0;
        }
        self.summaries.insert(target, (fingerprint, summary));
        self.bytes += size;
    }
}

fn fingerprint_bytes(fingerprint: &Fingerprint) -> usize {
    fingerprint
        .iter()
        .map(|(_, bytes)| bytes.len() + std::mem::size_of::<(u64, Vec<u8>)>())
        .sum()
}

/// What identifies an image for the cache: its layout and the bytes at its
/// entry, so that every handle a sweep opens on one binary shares the
/// summaries. Two binaries can share a key (a patched copy of a binary has
/// its layout and usually its entry bytes): a summary is therefore reused
/// only after every byte of the callee code it was computed from is read
/// again and found equal ([`Fingerprint`]).
pub(crate) fn image_key(image: &crate::image::Image) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = crate::fast_hash::FxHasher::default();
    if let Some(entry) = image.info.entry {
        image
            .read_code(entry, CHECKED_BYTES)
            .unwrap_or_default()
            .hash(&mut hasher);
    }
    image.info.format.hash(&mut hasher);
    image.info.architecture.hash(&mut hasher);
    image.info.entry.hash(&mut hasher);
    for segment in &image.info.segments {
        (
            segment.address,
            segment.memory_size,
            segment.file_offset,
            segment.file_size,
            segment.executable,
        )
            .hash(&mut hasher);
    }
    hasher.finish()
}

/// Whether `image` holds the bytes of `fingerprint`.
fn still_holds(image: &crate::image::Image, fingerprint: &Fingerprint) -> bool {
    fingerprint.iter().all(|(address, bytes)| {
        image
            .read_code(*address, bytes.len())
            .is_ok_and(|read| read == *bytes)
    })
}

/// How many levels of direct callees below a summarized callee are
/// summarized in turn, so that a callee that only calls functions which
/// hand registers back (an MSVC constructor calling member constructors)
/// hands them back too.
pub(crate) const NESTED_DEPTH: u32 = 2;
/// Nesting depth for ELF AArch64 under `SummaryMode::Current` (`v145`).
const NESTED_DEPTH_V2: u32 = 3;
/// Distinct direct callees of one summarized callee summarized in turn.
const MAX_NESTED_CALLEES: usize = 4;
/// Distinct direct callees/tail-callees summarized in turn under `v145`.
const MAX_NESTED_CALLEES_V2: usize = 12;
/// Instructions of a callee whose own callees are summarized in turn: the
/// callees that hand registers back through further calls are short
/// wrappers and constructors, and summarizing the callees of every callee
/// would cost more than all the rest of a sweep's callee summaries.
const MAX_NESTING_INSTRUCTIONS: usize = 32;
/// Expanded nesting bound under `SummaryMode::BoundedV1` (`v142`) for local
/// AArch64 helpers.
const MAX_NESTING_INSTRUCTIONS_CURRENT: usize = 128;
/// Expanded nesting bound under `SummaryMode::Current` (`v145`) for local
/// AArch64 helpers.
const MAX_NESTING_INSTRUCTIONS_V2: usize = 512;

/// The [`Summary`] of `target` under the historical rules (`SummaryMode::Legacy`).
#[cfg(test)]
pub(crate) fn summarize(image: &crate::image::Image, key: u64, target: u64) -> Summary {
    summarize_with_mode(image, key, target, SummaryMode::Legacy)
}

/// The [`Summary`] of `target` under `mode`, or an empty one when the callee
/// is not understood completely. The summary is a function of the image's
/// bytes alone; a thread reuses it for later callers of the same callee.
/// `key` is the image's [`image_key`].
pub(crate) fn summarize_with_mode(
    image: &crate::image::Image,
    key: u64,
    target: u64,
    mode: SummaryMode,
) -> Summary {
    let depth = if mode.is_v2()
        && image.info.format == "elf"
        && crate::aarch64::is_aarch64(&image.info.architecture)
    {
        NESTED_DEPTH_V2
    } else {
        NESTED_DEPTH
    };
    summarize_at(image, key, target, depth, mode).0
}

/// [`summarize_with_mode`] looking `depth` levels into nested direct callees,
/// with the bytes the summary rests on when it may be cached. The cache is
/// keyed by depth and mode too so summaries never leak across profiles or
/// depend on analysis order.
fn summarize_at(
    image: &crate::image::Image,
    key: u64,
    target: u64,
    depth: u32,
    mode: SummaryMode,
) -> (Summary, Option<Arc<Fingerprint>>) {
    let capture = image.verified_capture_id();
    let cache_key = (target, depth, mode);
    let candidate = {
        let cache = image
            .callee_summaries()
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if cache.image == key && cache.capture == capture {
            cache
                .summaries
                .get(&cache_key)
                .map(|(fp, summary)| (summary.clone(), Arc::clone(fp)))
        } else {
            None
        }
    };
    let cached = match candidate {
        Some((summary, fp)) if capture.is_some() || still_holds(image, &fp) => Some((summary, fp)),
        Some(_) => {
            crate::io_stats::count(crate::io_stats::Event::SummaryStale);
            None
        }
        None => None,
    };
    if let Some((summary, fingerprint)) = cached {
        crate::io_stats::count(crate::io_stats::Event::SummaryHit);
        return (summary, Some(fingerprint));
    }
    let (summary, fingerprint) = summarize_uncached_at(image, key, target, depth, mode);
    let fingerprint = fingerprint.map(|fingerprint| {
        if fingerprint.is_empty() {
            no_fingerprint()
        } else {
            Arc::new(fingerprint)
        }
    });
    crate::io_stats::count(if fingerprint.is_some() {
        crate::io_stats::Event::SummaryMiss
    } else {
        crate::io_stats::Event::SummaryUncached
    });
    // A capture's summaries are reused without reading the callee again, so
    // none is kept once a read of the capture failed: the analysis above may
    // have seen an unreadable callee as an empty or shorter one.
    if let Some(fingerprint) = &fingerprint
        && image.capture_failure().is_none()
    {
        let mut cache = image
            .callee_summaries()
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if cache.image != key || cache.capture != capture {
            cache.image = key;
            cache.capture = capture;
            cache.summaries.clear();
            cache.bytes = 0;
        }
        cache.remember(cache_key, Arc::clone(fingerprint), summary.clone());
    }
    (summary, fingerprint)
}

/// Whether every trap that ends a path of a partial AArch64 graph never
/// returns (`brk`, `udf`; `SummaryMode::TrapChecked`). Any other exception
/// (a system call `svc`, `hvc` or `smc`, which returns to the next
/// instruction) leaves the graph unsummarized: the summary would miss what
/// the function does after it.
fn partial_graph_traps_never_return(graph: &crate::analysis::FunctionGraph) -> bool {
    graph.warnings.iter().all(|warning| {
        warning
            .strip_prefix("interrupt or exception at 0x")
            .is_none_or(|hex| {
                u64::from_str_radix(hex, 16).is_ok_and(|address| {
                    crate::analysis::is_noreturn_trap_at(
                        graph,
                        crate::analysis::InstructionSet::Aarch64,
                        address,
                    )
                })
            })
    })
}

/// Whether every warning of a partial AArch64 graph is one a callee summary
/// explains (`SummaryMode::TrapCheckedStrict`): a call that does not return,
/// a tail jump, an unresolved indirect call (the convention's clobbers
/// stand for it), a nested callee's preserved or written registers, or a
/// trap that never returns (any `brk #imm16` or `udf #imm16`). A graph that
/// warns of nothing yet is partial, or whose warnings were cut at their
/// limit, or that warns of anything else (an instruction that does not
/// decode, a control flow it cannot follow, a system call that returns, a
/// limit) is left unsummarized.
fn partial_graph_is_explained(graph: &crate::analysis::FunctionGraph) -> bool {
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
                    .is_some_and(crate::analysis::is_aarch64_noreturn_trap)
        })
}

/// The summary of `target` and, when it may be cached, the bytes it was
/// computed from. A summary that also rests on bytes other than the
/// callee's instructions (a jump table's entries), or on an analysis that
/// failed, is not cached.
#[cfg(test)]
fn summarize_uncached(image: &crate::image::Image, target: u64) -> (Summary, Option<Fingerprint>) {
    summarize_uncached_at(image, image_key(image), target, 0, SummaryMode::Legacy)
}

/// [`summarize_uncached`] with nested direct callees summarized `depth`
/// levels deep: a call of the callee to a function whose own summary hands
/// a register back keeps that register across the call. The fingerprint
/// then covers the nested callees' bytes as well.
fn summarize_uncached_at(
    image: &crate::image::Image,
    key: u64,
    target: u64,
    depth: u32,
    mode: SummaryMode,
) -> (Summary, Option<Fingerprint>) {
    let candidates = candidates_for(&image.info.architecture, &image.info.format, mode);
    if candidates.is_empty() {
        return (Summary::default(), Some(Vec::new()));
    }
    let aarch64_extended =
        mode.is_extended() && crate::aarch64::is_aarch64(&image.info.architecture);
    let aarch64_v2 = mode.is_v2() && crate::aarch64::is_aarch64(&image.info.architecture);
    let aarch64 = crate::aarch64::is_aarch64(&image.info.architecture);
    let trap_checked = mode == SummaryMode::TrapChecked && aarch64;
    let trap_checked_strict = mode == SummaryMode::TrapCheckedStrict && aarch64;
    let limits = if aarch64_v2 {
        SUMMARY_LIMITS_V2
    } else {
        SUMMARY_LIMITS
    };
    let Ok(graph) = (if aarch64_extended {
        crate::analysis::analyze_for_callee_summary(image, target, limits)
    } else {
        crate::analysis::analyze_function_with_profile(
            image,
            target,
            limits,
            crate::analysis::AnalysisProfile::PreFunctionBounds,
            None,
        )
    }) else {
        return (Summary::default(), None);
    };
    let keep_fp = image.verified_capture_id().is_none();
    let mut fingerprint = if keep_fp
        && aarch64_extended
        && graph
            .warnings
            .iter()
            .any(|warning| warning.starts_with(crate::analysis::NORETURN_WARNING_PREFIX))
    {
        // A noreturn cut may depend on bytes of another function in a mutable image.
        None
    } else {
        fingerprint(&graph, keep_fp)
    };
    let check_preserved = image.info.format == "macho" && image.info.architecture == "aarch64";
    // Under `SummaryMode::Current` (`v145`), a `Partial` AArch64 graph none
    // of whose warnings names a limit, an unresolved indirect branch, code
    // outside the executable range, an overlap or a decoding failure is
    // still summarized: its `Unrecovered` exits (a trap or a system call)
    // then give the default summary below, as `v145` was published.
    // Under `SummaryMode::TrapChecked` (`v147`) a trap warning is accepted
    // only for `brk #1` or `udf` (`partial_graph_traps_never_return`).
    // Under `SummaryMode::TrapCheckedStrict` (`v149`) the check is positive:
    // every warning must be one a summary explains
    // (`partial_graph_is_explained`).
    if graph.status != AnalysisStatus::Complete {
        let partial_safe_candidate = if trap_checked_strict {
            partial_graph_is_explained(&graph)
        } else {
            aarch64_v2
                && !graph.warnings.iter().any(|warning| {
                    warning.contains("limit")
                        || warning.starts_with("unresolved indirect branch")
                        || warning.contains("outside executable")
                        || warning.contains("overlaps")
                        || warning.contains("decode")
                        || warning.contains("unreadable")
                })
                && (!trap_checked || partial_graph_traps_never_return(&graph))
        };
        if !partial_safe_candidate {
            let summary = Summary {
                preserved_writes: if check_preserved {
                    return_suffix_writes(&graph)
                } else {
                    Vec::new()
                },
                ..Summary::default()
            };
            return (summary, fingerprint);
        }
    }
    let ir_schema = if aarch64_extended {
        crate::ir::AARCH64_BOUNDED_OPAQUE_IR_SCHEMA_VERSION
    } else {
        crate::decompile::profile::native().ir_schema
    };
    let mut ir = crate::ir::lift_function_for_schema(&graph, ir_schema);
    let max_nesting = if aarch64_v2 {
        MAX_NESTING_INSTRUCTIONS_V2
    } else if aarch64_extended {
        MAX_NESTING_INSTRUCTIONS_CURRENT
    } else {
        MAX_NESTING_INSTRUCTIONS
    };
    let max_nested_callees = if aarch64_v2 {
        MAX_NESTED_CALLEES_V2
    } else {
        MAX_NESTED_CALLEES
    };
    let mut tail_summaries: BTreeMap<u64, Summary> = BTreeMap::new();
    if depth > 0 && graph.instruction_count <= max_nesting {
        let mut nested: Vec<(u64, Vec<String>)> = Vec::new();
        let mut callees = std::collections::BTreeSet::new();
        let mut tail_callees = std::collections::BTreeSet::new();
        let block_starts: crate::fast_hash::FastHashSet<u64> = if aarch64_v2 {
            ir.blocks.iter().map(|block| block.start).collect()
        } else {
            crate::fast_hash::FastHashSet::default()
        };
        for block in &ir.blocks {
            // Under BoundedV1/Current, skip noreturn-only call blocks (empty
            // successors) so `bl __stack_chk_fail` / `bl abort` do not consume
            // nested slots. Under Current, collect local direct tail jumps
            // (`b target` leaving `ir.blocks`) to propagate their summaries.
            let is_noreturn_tail = aarch64_extended && block.successors.is_empty();
            let last_addr = block.instructions.last().map_or(0, |last| last.address);
            for instruction in &block.instructions {
                if aarch64_v2
                    && instruction.address == last_addr
                    && let [
                        Effect::Branch {
                            target: ControlTarget::Direct { address },
                            condition: None,
                        },
                    ] = instruction.effects.as_slice()
                    && !block_starts.contains(address)
                    && *address != target
                    && image.is_executable_address(*address)
                {
                    tail_callees.insert(*address);
                    continue;
                }
                if is_noreturn_tail && instruction.address == last_addr {
                    continue;
                }
                if let [
                    Effect::AbiCall {
                        target: ControlTarget::Direct { address },
                        ..
                    },
                ] = instruction.effects.as_slice()
                    && *address != target
                    && image.is_executable_address(*address)
                {
                    callees.insert(*address);
                }
            }
        }
        if callees.len().saturating_add(tail_callees.len()) <= max_nested_callees {
            for callee in callees {
                let (summary, bytes) = summarize_at(image, key, callee, depth - 1, mode);
                match (&mut fingerprint, bytes) {
                    (Some(own), Some(bytes)) => own.extend(bytes.iter().cloned()),
                    _ => fingerprint = None,
                }
                if !summary.kept.is_empty() {
                    nested.push((
                        callee,
                        summary.kept.iter().map(|root| (*root).to_owned()).collect(),
                    ));
                }
            }
            keep_across_calls(&mut ir, &nested);
            for tail_target in tail_callees {
                let (summary, bytes) = summarize_at(image, key, tail_target, depth - 1, mode);
                match (&mut fingerprint, bytes) {
                    (Some(own), Some(bytes)) => own.extend(bytes.iter().cloned()),
                    _ => fingerprint = None,
                }
                if !summary.kept.is_empty() {
                    tail_summaries.insert(tail_target, summary);
                }
            }
        }
    }
    (
        summarize_ir_with_context(&ir, candidates, check_preserved, mode, &tail_summaries),
        fingerprint,
    )
}

/// An incomplete callee can still show a possible overwrite: a normal
/// return has a decoded suffix that writes the register and does not
/// restore it afterwards. Never name an output from this local witness.
fn return_suffix_writes(graph: &crate::analysis::FunctionGraph) -> Vec<(&'static str, bool)> {
    let mut observed = [false; AARCH64_PRESERVED_GPRS.len()];
    for block in &graph.blocks {
        let Some((last, suffix)) = block.instructions.split_last() else {
            continue;
        };
        if last.flow != "return" {
            continue;
        }
        let mut decided = [false; AARCH64_PRESERVED_GPRS.len()];
        for record in suffix.iter().rev().take(24) {
            if record.flow != "next" {
                break;
            }
            let lifted = crate::ir::lift_aarch64_record(
                graph,
                record,
                // The schema current() had before row 80 (sweep v121): the
                // summaries, recorded as callee answers in every profile's
                // artifacts, keep their bytes. An instruction only schema 60
                // lifts ends the scan here, which is the conservative answer.
                crate::ir::X86_PACKED_CONVERT_IR_SCHEMA_VERSION,
            );
            if lifted.status != LiftStatus::Exact {
                break;
            }
            for effect in lifted.effects.iter().rev() {
                let Effect::Write {
                    destination: Location::Register { slice },
                    value,
                    ..
                } = effect
                else {
                    continue;
                };
                let Some(index) = AARCH64_PRESERVED_GPRS
                    .iter()
                    .position(|&root| root == slice.root)
                else {
                    continue;
                };
                if std::mem::replace(&mut decided[index], true) {
                    continue;
                }
                observed[index] |= is_local_register_value(value, &slice.root);
            }
        }
    }
    AARCH64_PRESERVED_GPRS
        .into_iter()
        .zip(observed)
        .filter_map(|(root, changed)| changed.then_some((root, false)))
        .collect()
}

/// An exact register expression from the decoded suffix, excluding reads
/// of memory or the register's own prior value.
fn is_local_register_value(value: &Value, destination: &str) -> bool {
    match value {
        Value::Constant { .. } => true,
        Value::Read { location } => matches!(
            location.as_ref(),
            Location::Register { slice } if slice.root != destination
        ),
        Value::Binary { left, right, .. } => {
            is_local_register_value(left, destination)
                && is_local_register_value(right, destination)
        }
        Value::Extend { value, .. } => is_local_register_value(value, destination),
        _ => false,
    }
}

/// The instruction bytes of `graph` as runs of consecutive addresses; none
/// when the graph also rests on table data or holds an instruction without
/// its bytes. Without `keep` the same graphs have a fingerprint, and it is
/// empty: the caller's image cannot change.
fn fingerprint(graph: &crate::analysis::FunctionGraph, keep: bool) -> Option<Fingerprint> {
    let mut instructions: Vec<(u64, Vec<u8>)> = Vec::new();
    let mut any = false;
    for record in graph.blocks.iter().flat_map(|block| &block.instructions) {
        if record.jump_table.is_some() {
            return None;
        }
        let bytes = crate::ir::decode_hex(&record.bytes)?;
        if bytes.len() != record.size as usize || bytes.is_empty() {
            return None;
        }
        any = true;
        if keep {
            instructions.push((record.address, bytes));
        }
    }
    if !keep {
        return any.then(Vec::new);
    }
    instructions.sort_by_key(|(address, _)| *address);
    instructions.dedup_by_key(|(address, _)| *address);
    let mut runs: Fingerprint = Vec::new();
    for (address, bytes) in instructions {
        match runs.last_mut() {
            Some((start, run))
                if start.checked_add(run.len() as u64) == Some(address)
                    && run.len() + bytes.len() <= 64 * 1024 =>
            {
                run.extend(bytes);
            }
            _ => runs.push((address, bytes)),
        }
    }
    if runs.is_empty() {
        return None;
    }
    Some(runs)
}

/// [`summarize`] over a lifted callee under historical rules.
#[cfg(test)]
pub(crate) fn summarize_ir(
    ir: &FunctionIr,
    candidates: &[&'static str],
    check_preserved: bool,
) -> Summary {
    summarize_ir_with_mode(ir, candidates, check_preserved, SummaryMode::Legacy)
}

/// [`summarize_with_mode`] over a lifted callee.
#[cfg(test)]
pub(crate) fn summarize_ir_with_mode(
    ir: &FunctionIr,
    candidates: &[&'static str],
    check_preserved: bool,
    mode: SummaryMode,
) -> Summary {
    summarize_ir_with_context(ir, candidates, check_preserved, mode, &BTreeMap::new())
}

fn summarize_ir_with_context(
    ir: &FunctionIr,
    candidates: &[&'static str],
    check_preserved: bool,
    mode: SummaryMode,
    tail_summaries: &BTreeMap<u64, Summary>,
) -> Summary {
    let options = BuildOptions {
        observe_all_exits: true,
        ..BuildOptions::default()
    };
    let extended = mode.is_extended();
    let v2 = mode.is_v2();
    let mut bounded_clobbered: crate::fast_hash::FastHashSet<&str> =
        crate::fast_hash::FastHashSet::default();
    let (function, conventions) = if extended {
        let Ok(build) = ssa_build::build(ir, &options) else {
            return Summary::default();
        };
        let function = build.function;
        let block_count = function.blocks.len();
        let mut reaches_return = vec![false; block_count];
        let mut worklist = Vec::new();
        for (index, block) in function.blocks.iter().enumerate() {
            match &block.term {
                Terminator::Return { .. } => {
                    reaches_return[index] = true;
                    worklist.push(index);
                }
                Terminator::TailCall { site, .. }
                    if v2
                        && matches!(
                            site.target,
                            crate::decompile::hir::Target::Direct { address }
                                if tail_summaries.contains_key(&address)
                        ) =>
                {
                    reaches_return[index] = true;
                    worklist.push(index);
                }
                Terminator::Unrecovered {
                    target: Some(address),
                    targets,
                    ..
                } if v2 && targets.is_empty() && tail_summaries.contains_key(address) => {
                    reaches_return[index] = true;
                    worklist.push(index);
                }
                Terminator::Jump(_)
                | Terminator::Branch { .. }
                | Terminator::Switch { .. }
                | Terminator::NoReturn => {}
                Terminator::TailCall { .. }
                | Terminator::IndirectJump { .. }
                | Terminator::Unrecovered { .. } => return Summary::default(),
            }
        }
        if worklist.is_empty() {
            return Summary::default();
        }
        while let Some(block_idx) = worklist.pop() {
            for &pred in &function.blocks[block_idx].preds {
                let p = pred as usize;
                if !reaches_return[p] {
                    reaches_return[p] = true;
                    worklist.push(p);
                }
            }
        }
        let mut return_insns = crate::fast_hash::FastHashSet::default();
        for (index, block) in function.blocks.iter().enumerate() {
            if !reaches_return[index] {
                continue;
            }
            let first = block.first_insn as usize;
            let end = first.saturating_add(block.insn_count as usize);
            for insn in &function.insns[first..end.min(function.insns.len())] {
                return_insns.insert(insn.address);
            }
        }
        let mut conventions: Vec<CallConvention> = Vec::new();
        for instruction in ir.blocks.iter().flat_map(|block| &block.instructions) {
            if !return_insns.contains(&instruction.address) {
                continue;
            }
            let mut has_bounded = false;
            for effect in &instruction.effects {
                match effect {
                    Effect::AbiCall { convention, .. } => conventions.push(*convention),
                    Effect::BoundedOpaque { registers, .. } if v2 => {
                        has_bounded = true;
                        for root in registers {
                            bounded_clobbered.insert(root.as_str());
                        }
                    }
                    Effect::Opaque { .. } | Effect::Call { .. } | Effect::BoundedOpaque { .. } => {
                        return Summary::default();
                    }
                    _ => {}
                }
            }
            let call = instruction
                .effects
                .iter()
                .any(|effect| matches!(effect, Effect::AbiCall { .. }));
            if instruction.status != LiftStatus::Exact && !call && !has_bounded {
                return Summary::default();
            }
        }
        (function, conventions)
    } else {
        let mut conventions: Vec<CallConvention> = Vec::new();
        for instruction in ir.blocks.iter().flat_map(|block| &block.instructions) {
            for effect in &instruction.effects {
                match effect {
                    Effect::AbiCall { convention, .. } => conventions.push(*convention),
                    Effect::Opaque { .. } | Effect::Call { .. } | Effect::BoundedOpaque { .. } => {
                        return Summary::default();
                    }
                    _ => {}
                }
            }
            let call = instruction
                .effects
                .iter()
                .any(|effect| matches!(effect, Effect::AbiCall { .. }));
            if instruction.status != LiftStatus::Exact && !call {
                return Summary::default();
            }
        }
        let Ok(build) = ssa_build::build(ir, &options) else {
            return Summary::default();
        };
        (build.function, conventions)
    };
    let mut returns = 0usize;
    let mut has_tail_call = false;
    let mut tail_kept_allowed: Option<Vec<&'static str>> = None;
    // By variable: whether every return seen so far holds its entry value,
    // and whether every one holds a value the callee defined.
    let mut kept: BTreeMap<VarId, bool> = BTreeMap::new();
    let mut defined: BTreeMap<VarId, bool> = BTreeMap::new();
    let mut preserved_returns = [0; AARCH64_PRESERVED_GPRS.len()];
    let check_preserved = check_preserved && conventions.is_empty();
    for block in &function.blocks {
        match &block.term {
            Terminator::Return { values, .. } => {
                returns += 1;
                let mut seen = Vec::new();
                for &(loc, value) in values {
                    let var = loc.var();
                    seen.push(var);
                    let op = &function.value(value).op;
                    let entry = matches!(op, Op::LiveIn(of) if *of == var);
                    *kept.entry(var).or_insert(true) &= entry;
                    *defined.entry(var).or_insert(true) &= !entry && defines(&function, value);
                    if check_preserved
                        && !entry
                        && let Variable::Register { root } =
                            &function.vars[usize::from(var)].variable
                        && let Some(index) =
                            AARCH64_PRESERVED_GPRS.iter().position(|&name| name == root)
                        && defines_preserved(&function, value, var)
                    {
                        preserved_returns[index] += 1;
                    }
                }
                // A tracked register a return does not list is not known
                // to be handed back there.
                for (index, _) in function.vars.iter().enumerate() {
                    let var = index as VarId;
                    if !seen.contains(&var) {
                        kept.insert(var, false);
                        defined.insert(var, false);
                    }
                }
            }
            Terminator::TailCall { site, values } if v2 => {
                let crate::decompile::hir::Target::Direct { address } = site.target else {
                    return Summary::default();
                };
                let Some(tail_summary) = tail_summaries.get(&address) else {
                    return Summary::default();
                };
                returns += 1;
                has_tail_call = true;
                match &mut tail_kept_allowed {
                    None => tail_kept_allowed = Some(tail_summary.kept.clone()),
                    Some(allowed) => allowed.retain(|root| tail_summary.kept.contains(root)),
                }
                let mut seen = Vec::new();
                for &(loc, value) in values {
                    let var = loc.var();
                    seen.push(var);
                    let op = &function.value(value).op;
                    let entry = matches!(op, Op::LiveIn(of) if *of == var);
                    *kept.entry(var).or_insert(true) &= entry;
                    defined.insert(var, false);
                }
                for (index, _) in function.vars.iter().enumerate() {
                    let var = index as VarId;
                    if !seen.contains(&var) {
                        kept.insert(var, false);
                        defined.insert(var, false);
                    }
                }
            }
            Terminator::Unrecovered {
                target: Some(address),
                targets,
                values,
            } if v2 && targets.is_empty() && tail_summaries.contains_key(address) => {
                let Some(tail_summary) = tail_summaries.get(address) else {
                    return Summary::default();
                };
                returns += 1;
                has_tail_call = true;
                match &mut tail_kept_allowed {
                    None => tail_kept_allowed = Some(tail_summary.kept.clone()),
                    Some(allowed) => allowed.retain(|root| tail_summary.kept.contains(root)),
                }
                let mut seen = Vec::new();
                for &(loc, value) in values {
                    let var = loc.var();
                    seen.push(var);
                    let op = &function.value(value).op;
                    let entry = matches!(op, Op::LiveIn(of) if *of == var);
                    *kept.entry(var).or_insert(true) &= entry;
                    defined.insert(var, false);
                }
                for (index, _) in function.vars.iter().enumerate() {
                    let var = index as VarId;
                    if !seen.contains(&var) {
                        kept.insert(var, false);
                        defined.insert(var, false);
                    }
                }
            }
            Terminator::Jump(_)
            | Terminator::Branch { .. }
            | Terminator::Switch { .. }
            | Terminator::NoReturn => {}
            Terminator::TailCall { .. }
            | Terminator::IndirectJump { .. }
            | Terminator::Unrecovered { .. } => return Summary::default(),
        }
    }
    if returns == 0 {
        return Summary::default();
    }
    let kept_registers = candidates
        .iter()
        .copied()
        .filter(|root| {
            if bounded_clobbered.contains(root) {
                return false;
            }
            if let Some(allowed) = &tail_kept_allowed
                && !allowed.contains(root)
            {
                return false;
            }
            let tracked = function.vars.iter().position(
                |var| matches!(&var.variable, Variable::Register { root: name } if name == root),
            );
            match tracked {
                Some(index) => kept.get(&(index as VarId)).copied().unwrap_or(false),
                // Untracked: no instruction names it, and no call may
                // change it.
                None => conventions
                    .iter()
                    .all(|convention| convention.preserves_register(root)),
            }
        })
        .collect();
    let written = if conventions.is_empty() && !has_tail_call && bounded_clobbered.is_empty() {
        function
            .vars
            .iter()
            .enumerate()
            .filter(|(index, _)| defined.get(&(*index as VarId)).copied().unwrap_or(false))
            .filter_map(|(_, var)| match &var.variable {
                Variable::Register { root } if root != "sp" && root != "rsp" => Some(root.clone()),
                Variable::Flags => Some("flags".to_owned()),
                Variable::Nzcv => Some("nzcv".to_owned()),
                _ => None,
            })
            .collect()
    } else {
        Vec::new()
    };
    Summary {
        kept: kept_registers,
        written,
        preserved_writes: AARCH64_PRESERVED_GPRS
            .into_iter()
            .zip(preserved_returns)
            .filter_map(|(root, count)| (count != 0).then_some((root, count == returns)))
            .collect(),
    }
}

/// Prove the returned value comes from modeled register computations
/// independent of the entry value. A reload, including a wrapped load or
/// one through a frame pointer, may restore the ABI-preserved register.
fn defines_preserved(
    function: &crate::decompile::hir::Function,
    value: crate::decompile::hir::ValueId,
    register: VarId,
) -> bool {
    let mut pending = vec![value];
    let mut seen = std::collections::BTreeSet::new();
    while let Some(id) = pending.pop() {
        if !seen.insert(id) {
            continue;
        }
        let op = &function.value(id).op;
        match op {
            Op::Const(_) => {}
            Op::LiveIn(var) if *var != register => {}
            Op::Phi { .. }
            | Op::Bin(..)
            | Op::Cmp { .. }
            | Op::Not(_)
            | Op::Neg(_)
            | Op::Ext { .. }
            | Op::Extract { .. }
            | Op::Insert { .. }
            | Op::Select { .. }
            | Op::Flags { .. }
            | Op::FlagBit { .. }
            | Op::Cond { .. } => op.for_each_operand(|operand| pending.push(operand)),
            _ => return false,
        }
    }
    true
}

/// Whether `value`, held at a return, is one the callee's own code defined:
/// not unknown, not a call's result, and not a reload from the callee's
/// stack frame. A reload (`push rcx; ...; pop rcx`, `ldp x19, x20, [sp]`)
/// may restore the caller's value or load something else; the SSA form
/// does not tell which, so such a register is neither kept nor written.
/// Phis are followed to every input.
fn defines(
    function: &crate::decompile::hir::Function,
    value: crate::decompile::hir::ValueId,
) -> bool {
    let mut pending = vec![value];
    let mut seen = std::collections::BTreeSet::new();
    while let Some(id) = pending.pop() {
        if !seen.insert(id) {
            continue;
        }
        match &function.value(id).op {
            Op::Unknown { .. } | Op::CallResult { .. } => return false,
            Op::Load { addr, .. } if stack_based(function, *addr) => return false,
            Op::Phi { inputs, .. } => pending.extend(inputs.iter().map(|&(_, input)| input)),
            _ => {}
        }
    }
    true
}

/// Whether the address `value` is the entry stack pointer, a stack slot, or
/// either plus or minus constants.
fn stack_based(
    function: &crate::decompile::hir::Function,
    value: crate::decompile::hir::ValueId,
) -> bool {
    use crate::ir::BinaryOp;
    let mut current = value;
    for _ in 0..64 {
        match &function.value(current).op {
            Op::SlotAddr(_) => return true,
            Op::LiveIn(var) => {
                return function.vars.get(usize::from(*var)).is_some_and(|info| {
                    matches!(&info.variable, Variable::Register { root } if root == "rsp" || root == "sp")
                });
            }
            Op::Bin(op @ (BinaryOp::Add | BinaryOp::Subtract), left, right) => {
                let constant = |id| matches!(function.value(id).op, Op::Const(_));
                current = if constant(*right) {
                    *left
                } else if *op == BinaryOp::Add && constant(*left) {
                    *right
                } else {
                    return false;
                };
            }
            _ => return false,
        }
    }
    false
}

/// Bytes of one summary warning at most: the store keeps warnings of up to
/// 512 bytes (`store::MAX_WARNING_BYTES`), and a graph whose warning is
/// longer cannot be stored at all.
pub(crate) const MAX_SUMMARY_WARNING_BYTES: usize = 480;

/// The texts of the summary warnings: `prefix`, then per callee its address
/// and the registers listed, split over as many warnings as keep each
/// within [`MAX_SUMMARY_WARNING_BYTES`]; none when no callee lists one.
pub(crate) fn warnings(prefix: &str, summaries: &BTreeMap<u64, Vec<String>>) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut current = String::new();
    for (target, registers) in summaries
        .iter()
        .filter(|(_, registers)| !registers.is_empty())
    {
        let part = format!("0x{target:x} {}", registers.join(" "));
        if prefix.len() + part.len() > MAX_SUMMARY_WARNING_BYTES {
            // No register list is this long (at most 15 names); skip it
            // rather than store a warning the store refuses.
            continue;
        }
        if !current.is_empty() && current.len() + 2 + part.len() > MAX_SUMMARY_WARNING_BYTES {
            out.push(std::mem::take(&mut current));
        }
        if current.is_empty() {
            current.push_str(prefix);
        } else {
            current.push_str("; ");
        }
        current.push_str(&part);
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}

/// The summaries a [`warning`] lists. Malformed parts are skipped.
pub fn parse_warning(prefix: &str, warning: &str) -> Vec<(u64, Vec<String>)> {
    let Some(rest) = warning.strip_prefix(prefix) else {
        return Vec::new();
    };
    rest.split("; ")
        .filter_map(|part| {
            let mut words = part.split(' ');
            let target = u64::from_str_radix(words.next()?.strip_prefix("0x")?, 16).ok()?;
            let kept: Vec<String> = words
                .filter(|word| !word.is_empty())
                .map(str::to_owned)
                .collect();
            (!kept.is_empty()).then_some((target, kept))
        })
        .collect()
}

fn whole_register(root: &str) -> Option<RegisterSlice> {
    let bits = if root.starts_with('r') || root.starts_with('x') {
        64
    } else if root.starts_with("xmm")
        || root.starts_with("ymmh")
        || crate::ir::aarch64_vector_index(root).is_some()
    {
        128
    } else {
        return None;
    };
    Some(RegisterSlice {
        root: root.into(),
        low_bit: 0,
        bits,
    })
}

/// A write that leaves a register as it was before the instruction.
fn keeps(effect: &Effect) -> bool {
    match effect {
        Effect::Write {
            destination: Location::Register { slice },
            value: Value::Read { location },
            zero_extend_upper: false,
        } => matches!(location.as_ref(), Location::Register { slice: read } if read == slice),
        _ => false,
    }
}

/// The convention of a call instruction whose effects are a call followed
/// only by what [`keep_across_calls`] adds: the registers the callee hands
/// back.
pub(crate) fn kept_call(effects: &[Effect]) -> Option<CallConvention> {
    match effects {
        // A 32-bit x86 call whose callee removes its arguments, or the
        // stack probe: the stack pointer it returns with (IR schema 49,
        // `crate::x86_32_abi`).
        [
            Effect::AbiCall {
                convention: convention @ CallConvention::I386(_),
                ..
            },
            adjustment,
        ] if crate::x86_32_abi::is_stack_adjustment(adjustment) => Some(*convention),
        [Effect::AbiCall { convention, .. }, kept @ ..] if !kept.is_empty() => {
            kept.iter().all(keeps).then_some(*convention)
        }
        _ => None,
    }
}

/// The registers a [`kept_call`] instruction hands back, or sets as the
/// call's convention says (the stack pointer of a 32-bit call).
pub(crate) fn kept_registers(effects: &[Effect]) -> Vec<&str> {
    effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::Write {
                destination: Location::Register { slice },
                ..
            } if keeps(effect) || crate::x86_32_abi::is_stack_adjustment(effect) => {
                Some(slice.root.as_str())
            }
            _ => None,
        })
        .collect()
}

/// Add to every direct call of `ir` to a callee of `kept` a write of each
/// register the callee hands back with its value from before the call.
/// Returns how many calls changed.
pub(crate) fn keep_across_calls(ir: &mut FunctionIr, kept: &[(u64, Vec<String>)]) -> u32 {
    let mut changed = 0;
    for instruction in ir
        .blocks
        .iter_mut()
        .flat_map(|block| &mut block.instructions)
    {
        let [Effect::AbiCall { target, .. }] = instruction.effects.as_slice() else {
            continue;
        };
        let mut added = Vec::new();
        if let ControlTarget::Direct { address } = target
            && let Some((_, registers)) = kept.iter().find(|(callee, _)| callee == address)
        {
            for root in registers {
                if let Some(slice) = whole_register(root) {
                    added.push(Effect::Write {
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
        }
        if !added.is_empty() {
            instruction.effects.extend(added);
            changed += 1;
        }
    }
    changed
}

/// Add to every direct call of `ir` under `convention` whose callee
/// `keeps_all` accepts a write of each register of `roots` with its value
/// from before the call, beside those [`keep_across_calls`] added. The
/// callee is one whose code shows that it hands every one of them back (the
/// Microsoft x64 stack probe, `decompile::pe_stack_probe`). Returns how
/// many calls changed.
pub(crate) fn keep_registers_across(
    ir: &mut FunctionIr,
    convention: CallConvention,
    roots: &[&str],
    mut keeps_all: impl FnMut(u64) -> bool,
) -> u32 {
    let mut changed = 0;
    for instruction in ir
        .blocks
        .iter_mut()
        .flat_map(|block| &mut block.instructions)
    {
        let [
            Effect::AbiCall {
                target: ControlTarget::Direct { address },
                convention: called,
                ..
            },
            kept @ ..,
        ] = instruction.effects.as_slice()
        else {
            continue;
        };
        if *called != convention || !kept.iter().all(keeps) || !keeps_all(*address) {
            continue;
        }
        let present = kept_registers(&instruction.effects)
            .into_iter()
            .map(str::to_owned)
            .collect::<Vec<_>>();
        let mut added = Vec::new();
        for root in roots {
            if present.iter().any(|known| known == root) {
                continue;
            }
            if let Some(slice) = whole_register(root) {
                added.push(Effect::Write {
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
        if !added.is_empty() {
            instruction.effects.extend(added);
            changed += 1;
        }
    }
    changed
}

#[path = "callee_effects_preserved.rs"]
mod preserved;
pub use preserved::PreservedAbi;
pub(crate) use preserved::PreservedRules;
pub(crate) use preserved::{
    PreservedBody, analyze_preserved_body, apply_proved_needed_calls,
    collect_needed_preserved_calls, rollback_proved_calls, solve_preserved_fixpoint_for,
};

#[cfg(test)]
#[path = "callee_effects_tests.rs"]
mod tests;
