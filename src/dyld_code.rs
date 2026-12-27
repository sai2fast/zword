//! Code-level facts for cache images: stub and branch island decoding,
//! cross-image call target resolution, and bounded scans of an image's code
//! for direct branches and address references.
//!
//! Stub patterns follow the encodings dyld's cache builder emits
//! ([stub optimizer]): `ADRP x16; LDR x16, [x16, #off]; BR x16` (GOT load),
//! `ADRP x17; ADD x17, x17, #off; LDR x16, [x17]; BRAA x16, x17` (arm64e
//! authenticated GOT load), `ADRP x16; ADD x16, x16, #off; BR x16` (direct
//! stub or branch island), `ADRP x16; LDR w16, [x16, #off]; BR x16`
//! (arm64_32), and `JMP [rip+disp32]` / `JMP rel32` on x86_64.
//!
//! An Objective-C selector stub (`objc_msgSend$<selector>`, the cache's
//! shared `__objc_stubs` region on arm64 and arm64e) loads the selector
//! reference first, `ADRP x1; LDR x1, [x1, #selref]`, and then branches to
//! `objc_msgSend` through one of the stub forms above.
//!
//! [stub optimizer]: https://github.com/apple-oss-distributions/dyld/blob/main/cache-builder/OptimizerBranches.cpp

use std::ops::Range;

use anyhow::{Result, ensure};
use iced_x86::{Decoder, DecoderOptions, FlowControl};
use serde::Serialize;

use crate::{
    dyld_macho::{self, ImageLayout, S_SYMBOL_STUBS},
    dyld_reader::{DyldFiles, le_u32},
    dyld_sparse::{SparseReadError, sparse_read_error},
    dyld_symbols::NameSource,
};

/// Code bytes one scan reads per section.
const MAX_SCAN_SECTION: u64 = 64 << 20;
const MAX_HOPS: usize = 6;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum StubKind {
    /// Loads the target from a pointer slot (GOT).
    GotLoad { slot: u64 },
    /// arm64e: loads a signed target from a slot and branches with BRAA.
    AuthGotLoad { slot: u64 },
    /// Branches to a fixed address (optimized stub or branch island).
    Direct { target: u64 },
}

fn sign_extend(value: u64, bits: u32) -> i64 {
    let shift = 64 - bits;
    ((value << shift) as i64) >> shift
}

pub fn adrp(insn: u32, pc: u64) -> Option<(u32, u64)> {
    if insn & 0x9f00_0000 != 0x9000_0000 {
        return None;
    }
    let immlo = u64::from((insn >> 29) & 3);
    let immhi = u64::from((insn >> 5) & 0x7ffff);
    let imm = sign_extend((immhi << 2) | immlo, 21) << 12;
    Some((insn & 31, (pc & !0xfff).wrapping_add_signed(imm)))
}

/// `ADD Xd, Xn, #imm{, LSL #12}`: `(rd, rn, imm)`.
pub fn add_imm(insn: u32) -> Option<(u32, u32, u64)> {
    if insn & 0xff80_0000 != 0x9100_0000 {
        return None;
    }
    let imm = u64::from((insn >> 10) & 0xfff);
    let imm = if (insn >> 22) & 1 != 0 {
        imm << 12
    } else {
        imm
    };
    Some((insn & 31, (insn >> 5) & 31, imm))
}

/// `LDR Xt, [Xn, #imm]` (64-bit) or `LDR Wt, [Xn, #imm]` (32-bit).
pub fn ldr_imm(insn: u32) -> Option<(u32, u32, u64, usize)> {
    let (scale, width) = match insn & 0xffc0_0000 {
        0xf940_0000 => (8, 8),
        0xb940_0000 => (4, 4),
        _ => return None,
    };
    Some((
        insn & 31,
        (insn >> 5) & 31,
        u64::from((insn >> 10) & 0xfff) * scale,
        width,
    ))
}

/// `BL` or `B` with a 26-bit offset: `(target, is_call)`.
pub fn branch(insn: u32, pc: u64) -> Option<(u64, bool)> {
    let call = match insn & 0xfc00_0000 {
        0x9400_0000 => true,
        0x1400_0000 => false,
        _ => return None,
    };
    let offset = sign_extend(u64::from(insn & 0x03ff_ffff), 26) << 2;
    Some((pc.wrapping_add_signed(offset), call))
}

fn br(insn: u32) -> Option<u32> {
    (insn & 0xffff_fc1f == 0xd61f_0000).then_some((insn >> 5) & 31)
}

fn braa(insn: u32) -> Option<(u32, u32)> {
    (insn & 0xffff_fc00 == 0xd71f_0800).then_some(((insn >> 5) & 31, insn & 31))
}

/// Decode a stub at `address` from its first 16 bytes.
/// `ldar w16, [x16]`.
const LDAR_W16_X16: u32 = 0x88df_fe10;
/// Offset of the branching tail in a 64-byte delay-init stub.
pub const DELAY_STUB_TAIL: u64 = 48;
/// Bytes read to decode one stub (a delay-init stub is the longest).
pub const STUB_BYTES: usize = 64;

pub fn decode_stub(arm64: bool, address: u64, bytes: &[u8]) -> Option<StubKind> {
    if !arm64 {
        return match bytes {
            [0xff, 0x25, d0, d1, d2, d3, ..] => {
                let disp = i32::from_le_bytes([*d0, *d1, *d2, *d3]);
                Some(StubKind::GotLoad {
                    slot: (address + 6).wrapping_add_signed(i64::from(disp)),
                })
            }
            [0xe9, d0, d1, d2, d3, ..] => {
                let disp = i32::from_le_bytes([*d0, *d1, *d2, *d3]);
                Some(StubKind::Direct {
                    target: (address + 5).wrapping_add_signed(i64::from(disp)),
                })
            }
            _ => None,
        };
    }
    let word = |index: usize| le_u32(bytes, index * 4);
    let (first, second, third) = (word(0)?, word(1)?, word(2)?);
    let (page_reg, page) = adrp(first, address)?;
    // Delay-init stub (`__delay_stubs`, iOS 27 caches), 64 bytes:
    //   adrp x16, flag@PAGE; add x16, x16, flag@PAGEOFF; ldar w16, [x16]
    //   cbnz w16, tail; <call the image's lazy helper once>; tail (+48):
    //   adrp x17; add x17; ldr x16, [x17]; braa x16, x17
    // Once initialized it branches through the tail's slot like an auth stub.
    if page_reg == 16
        && third == LDAR_W16_X16
        && let Some(fourth) = word(3)
        && fourth & 0xff00_001f == 0x3500_0010
        && (address + 12)
            .wrapping_add_signed(sign_extend(u64::from((fourth >> 5) & 0x7ffff), 19) * 4)
            == address + DELAY_STUB_TAIL
        && let Some(tail) = bytes.get(DELAY_STUB_TAIL as usize..)
    {
        return decode_stub(arm64, address + DELAY_STUB_TAIL, tail);
    }
    if let Some((rt, rn, offset, _)) = ldr_imm(second)
        && rn == page_reg
        && br(third) == Some(rt)
    {
        return Some(StubKind::GotLoad {
            slot: page + offset,
        });
    }
    if let Some((rd, rn, offset)) = add_imm(second)
        && rn == page_reg
    {
        if br(third) == Some(rd) {
            return Some(StubKind::Direct {
                target: page + offset,
            });
        }
        let fourth = word(3)?;
        if let Some((rt, rn2, 0, 8)) = ldr_imm(third)
            && rn2 == rd
            && braa(fourth) == Some((rt, rd))
        {
            return Some(StubKind::AuthGotLoad {
                slot: page + offset,
            });
        }
    }
    None
}

/// Where a selector stub's selector is: a selector reference slot it
/// loads, or the selector string whose address it forms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SelectorAt {
    /// `ADRP x1; LDR x1, [x1, #off]`: a slot holding the selector.
    Reference(u64),
    /// `ADRP x1; ADD x1, x1, #off`: the selector string itself (the cache's
    /// selectors are uniqued, so its address is the selector).
    String(u64),
}

/// An Objective-C selector stub at `address`: where its selector is, and
/// how its third instruction branches on to `objc_msgSend`: a stub form
/// above or a direct `B` (the 16-byte form of iOS 27 caches, `adrp x1; add
/// x1; b objc_msgSend; brk #1`).
pub fn decode_objc_stub(arm64: bool, address: u64, bytes: &[u8]) -> Option<(SelectorAt, StubKind)> {
    if !arm64 {
        return None;
    }
    let (first, second, third) = (le_u32(bytes, 0)?, le_u32(bytes, 4)?, le_u32(bytes, 8)?);
    let (1, page) = adrp(first, address)? else {
        return None;
    };
    let selector = if let Some((1, 1, offset, 8)) = ldr_imm(second) {
        SelectorAt::Reference(page + offset)
    } else if let Some((1, 1, offset)) = add_imm(second) {
        SelectorAt::String(page + offset)
    } else {
        return None;
    };
    let tail = match branch(third, address + 8) {
        Some((target, false)) => StubKind::Direct { target },
        Some((_, true)) => return None,
        None => decode_stub(arm64, address + 8, bytes.get(8..)?)?,
    };
    Some((selector, tail))
}

#[derive(Debug, Clone, Serialize)]
pub struct Hop {
    pub address: u64,
    #[serde(flatten)]
    pub stub: StubKind,
    /// Where the stub sits: an image stub section or code outside any image.
    pub location: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pointer_provenance: Option<String>,
}

/// Where a branch target leads after following stubs and islands.
#[derive(Debug, Clone, Serialize)]
pub struct ResolvedTarget {
    pub address: u64,
    pub final_address: u64,
    pub hops: Vec<Hop>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image_index: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub symbol: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub symbol_source: Option<NameSource>,
    /// Bytes past the named symbol; zero for an exact match.
    pub offset: u64,
    /// `libsystem_kernel.dylib!_read`, or the address when nothing names it.
    pub display: String,
    /// `observed` when instruction bytes, slide info, and a symbol at the
    /// exact address establish the result; `inferred` otherwise.
    pub evidence: &'static str,
    /// The selector an Objective-C selector stub passes to the target
    /// (`objc_msgSend`), read from its selector reference.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub selector: Option<String>,
    pub issues: Vec<String>,
}

pub(crate) fn is_stub_section(layout: &ImageLayout, address: u64) -> bool {
    layout
        .section_at(address)
        .is_some_and(|section| section.kind() == S_SYMBOL_STUBS || section.name.contains("stub"))
}

/// Follow stubs and islands from `address` to a final target and name it.
/// A selector stub's target `objc_msgSend` is named `objc_msgSend$<selector>`
/// in `display`, as the cache's own local symbols name the stub.
pub fn resolve_target(files: &DyldFiles, address: u64) -> Result<ResolvedTarget> {
    let mut result = resolve_chain(files, address)?;
    if let Some(selector) = &result.selector
        && result.offset == 0
        && result
            .symbol
            .as_deref()
            .is_some_and(|symbol| symbol.trim_start_matches('_') == "objc_msgSend")
    {
        result.display = format!("{}${selector}", result.display);
    }
    Ok(result)
}

fn resolve_chain(files: &DyldFiles, address: u64) -> Result<ResolvedTarget> {
    let arm64 = files.is_arm64();
    let mut result = ResolvedTarget {
        address,
        final_address: address,
        hops: Vec::new(),
        image_index: None,
        image: None,
        symbol: None,
        symbol_source: None,
        offset: 0,
        display: format!("0x{address:x}"),
        evidence: "observed",
        selector: None,
        issues: Vec::new(),
    };
    let mut current = address;
    for _ in 0..=MAX_HOPS {
        let image = files.image_for_address(current)?;
        let layout = match image {
            Some(index) => Some(files.layout(index)?),
            None => None,
        };
        let stub_here = match &layout {
            Some(layout) => is_stub_section(layout, current),
            None => files
                .mapping(current)
                .is_some_and(|(_, mapping)| mapping.executable()),
        };
        if stub_here {
            let mut bytes = [0; STUB_BYTES];
            let read = match files.read_vm(current, &mut bytes) {
                Ok(()) => true,
                Err(first_error) => match files.read_vm(current, &mut bytes[..16]) {
                    Ok(()) => true,
                    Err(second_error) if files.is_sparse() => {
                        return Err(second_error.context(format!(
                            "stub bytes at 0x{current:x} unavailable; full read also failed: {first_error:#}"
                        )));
                    }
                    Err(_) => false,
                },
            };
            // A selector stub: the selector, then its branch to objc_msgSend.
            let objc = (read && result.selector.is_none())
                .then(|| decode_objc_stub(arm64, current, &bytes))
                .flatten();
            if let Some((selector, _)) = objc {
                let string = match selector {
                    SelectorAt::Reference(slot) => files
                        .resolved_pointer(slot)
                        .map(|target| target & 0x00ff_ffff_ffff_ffff),
                    SelectorAt::String(address) => Ok(address),
                };
                match string.and_then(|address| files.read_cstring(address)) {
                    Ok(Some(selector)) if !selector.is_empty() => result.selector = Some(selector),
                    Ok(_) => result
                        .issues
                        .push("selector stub's selector is not a string".to_owned()),
                    Err(error) => result
                        .issues
                        .push(format!("selector stub's selector unreadable: {error:#}")),
                }
            }
            let decoded = match objc {
                Some((_, tail)) => Some(tail),
                None if read => decode_stub(arm64, current, &bytes),
                None => None,
            };
            if let Some(stub) = decoded {
                let (next, provenance) = match stub {
                    StubKind::Direct { target } => (Some(target), None),
                    StubKind::GotLoad { slot } | StubKind::AuthGotLoad { slot } => {
                        match files.pointer_at(slot) {
                            Ok(read) => {
                                if files.is_sparse()
                                    && let Some(issue) = &read.issue
                                {
                                    anyhow::bail!(
                                        "sparse stub slot at 0x{slot:x} is partial: {issue}"
                                    );
                                }
                                if let Some(issue) = &read.issue {
                                    result.issues.push(format!(
                                        "incomplete stub slide info at 0x{slot:x}: {issue}"
                                    ));
                                }
                                let target = read.target.unwrap_or(read.raw);
                                (Some(target & 0x00ff_ffff_ffff_ffff), Some(read.provenance))
                            }
                            Err(error)
                                if files.is_sparse() && sparse_read_error(&error).is_some() =>
                            {
                                return Err(error);
                            }
                            Err(error) => {
                                result
                                    .issues
                                    .push(format!("stub slot unreadable: {error:#}"));
                                (None, None)
                            }
                        }
                    }
                };
                result.hops.push(Hop {
                    address: current,
                    stub,
                    location: match (objc.is_some(), layout.is_some()) {
                        (true, _) => "objc_selector_stub",
                        (false, true) => "image_stub_section",
                        (false, false) => "outside_images",
                    },
                    pointer_provenance: provenance,
                });
                match next {
                    Some(0) => {
                        result
                            .issues
                            .push("stub slot holds zero: bound outside the cache".to_owned());
                        result.evidence = "inferred";
                        break;
                    }
                    Some(next) => {
                        current = next;
                        continue;
                    }
                    None => break,
                }
            } else if layout.is_none() {
                result.issues.push(
                    "target lies outside every image and is not a recognized stub".to_owned(),
                );
            }
        }
        result.final_address = current;
        if let (Some(index), Some(layout)) = (image, layout) {
            result.image_index = Some(index);
            let base = layout.basename();
            result.image = layout.install_name.clone().or_else(|| layout.path.clone());
            // Other images bind to exports: name from the export trie alone
            // when it has the address, so the target image's whole symbol
            // tables are read only for local targets (islands, own code).
            let exports = match files.export_names(index) {
                Ok(exports) => Some(exports),
                Err(error) if files.is_sparse() => return Err(error),
                Err(_) => None,
            };
            if let Some(exports) = exports
                && let Some(name) = exports.by_address.get(&current)
            {
                result.symbol = Some(name.clone());
                result.symbol_source = Some(NameSource::ExportTrie);
                result.display = format!("{base}!{name}");
                return Ok(result);
            }
            let symbols = files.image_symbols(index)?;
            if files.is_sparse() && !symbols.complete {
                anyhow::bail!(
                    "sparse target image symbols are partial: {}",
                    symbols.issues.join("; ")
                );
            }
            if let Some(named) = symbols.name_at(current) {
                result.symbol = Some(named.name.clone());
                result.symbol_source = Some(named.source);
                result.display = format!("{base}!{}", named.name);
            } else if let Some((named, offset)) = symbols.name_containing(current) {
                result.symbol = Some(named.name.clone());
                result.symbol_source = Some(named.source);
                result.offset = offset;
                result.display = format!("{base}!{}+0x{offset:x}", named.name);
                result.evidence = "inferred";
            } else {
                result.display = format!("{base}!0x{current:x}");
                result.evidence = "inferred";
            }
        }
        return Ok(result);
    }
    result
        .issues
        .push("stub chain exceeds the hop limit".to_owned());
    result.evidence = "inferred";
    Ok(result)
}

/// One instruction-level fact found by a scan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CodeFact {
    /// A direct call or jump.
    Branch { site: u64, target: u64, call: bool },
    /// An address formed by `ADRP`+`ADD`/`LDR` or a RIP-relative operand.
    Reference { site: u64, target: u64 },
}

/// Visit the direct branches and address references of an image's code
/// sections. `visit` returns false to stop. Returns whether the scan
/// covered every code byte.
pub fn scan_code(
    files: &DyldFiles,
    layout: &ImageLayout,
    mut visit: impl FnMut(CodeFact) -> bool,
) -> Result<bool> {
    let arm64 = files.is_arm64();
    let mut complete = true;
    for section in layout.code_sections() {
        if section.size == 0 {
            continue;
        }
        if section.size > MAX_SCAN_SECTION {
            complete = false;
            continue;
        }
        let bytes = match files.read_vm_vec(section.address, section.size as usize) {
            Ok(bytes) => bytes,
            Err(error) if files.is_sparse() => return Err(error),
            Err(_) => {
                complete = false;
                continue;
            }
        };
        if arm64 {
            let mut pages: [Option<u64>; 32] = [None; 32];
            for (index, word) in bytes.chunks_exact(4).enumerate() {
                let pc = section.address + index as u64 * 4;
                let insn = u32::from_le_bytes(word.try_into().unwrap());
                if let Some((target, call)) = branch(insn, pc) {
                    if !visit(CodeFact::Branch {
                        site: pc,
                        target,
                        call,
                    }) {
                        return Ok(complete);
                    }
                    pages = [None; 32];
                    continue;
                }
                if let Some((rd, page)) = adrp(insn, pc) {
                    pages[rd as usize] = Some(page);
                    continue;
                }
                if let Some((rd, rn, imm)) = add_imm(insn)
                    && let Some(page) = pages[rn as usize]
                {
                    if !visit(CodeFact::Reference {
                        site: pc,
                        target: page + imm,
                    }) {
                        return Ok(complete);
                    }
                    pages[rd as usize] = None;
                    continue;
                }
                if let Some((rt, rn, offset, _)) = ldr_imm(insn)
                    && let Some(page) = pages[rn as usize]
                {
                    if !visit(CodeFact::Reference {
                        site: pc,
                        target: page + offset,
                    }) {
                        return Ok(complete);
                    }
                    pages[rt as usize] = None;
                    continue;
                }
                // Returns and indirect branches end straight-line flow.
                if insn & 0xfe1f_fc1f == 0xd61f_0000 || insn == 0xd65f_03c0 {
                    pages = [None; 32];
                }
            }
        } else {
            let mut decoder = Decoder::with_ip(64, &bytes, section.address, DecoderOptions::NONE);
            while decoder.can_decode() {
                let instruction = decoder.decode();
                if instruction.is_invalid() {
                    continue;
                }
                let fact = match instruction.flow_control() {
                    FlowControl::Call | FlowControl::UnconditionalBranch
                        if instruction.near_branch_target() != 0 =>
                    {
                        Some(CodeFact::Branch {
                            site: instruction.ip(),
                            target: instruction.near_branch_target(),
                            call: instruction.flow_control() == FlowControl::Call,
                        })
                    }
                    _ if instruction.is_ip_rel_memory_operand() => Some(CodeFact::Reference {
                        site: instruction.ip(),
                        target: instruction.ip_rel_memory_address(),
                    }),
                    _ => None,
                };
                if let Some(fact) = fact
                    && !visit(fact)
                {
                    return Ok(complete);
                }
            }
        }
    }
    Ok(complete)
}

/// Function entry points of an image: LC_FUNCTION_STARTS plus named
/// addresses in code, sorted and deduplicated.
pub fn function_entries(files: &DyldFiles, layout: &ImageLayout) -> Result<Vec<u64>> {
    let mut starts = match dyld_macho::function_starts(files, layout, 4 << 20) {
        Ok(starts) => starts,
        Err(error) if files.is_sparse() => return Err(error),
        Err(_) => Vec::new(),
    };
    let code: Vec<Range<u64>> = layout.code_sections().map(|s| s.range()).collect();
    let symbols = files.image_symbols(layout.index);
    if files.is_sparse() {
        let symbols = symbols
            .as_ref()
            .map_err(|error| anyhow::anyhow!("{error:#}"))?;
        if !symbols.complete {
            anyhow::bail!(
                "sparse image symbols are partial: {}",
                symbols.issues.join("; ")
            );
        }
    }
    if let Ok(symbols) = symbols {
        starts.extend(
            symbols
                .addresses()
                .filter(|address| code.iter().any(|range| range.contains(address))),
        );
    }
    starts.sort_unstable();
    starts.dedup();
    Ok(starts)
}

/// The function entry at or below `address` among `entries`.
pub fn containing(entries: &[u64], address: u64) -> Option<u64> {
    let position = entries.partition_point(|entry| *entry <= address);
    position.checked_sub(1).map(|index| entries[index])
}

/// Every stub of an image with its resolved target (bounded).
pub fn image_stubs(
    files: &DyldFiles,
    layout: &ImageLayout,
    max: usize,
) -> Result<(Vec<ResolvedTarget>, bool)> {
    let (stubs, complete, _) = image_stubs_with_issues(files, layout, max)?;
    Ok((stubs, complete))
}

#[derive(Debug, Clone)]
pub(crate) struct StubScanIssue {
    #[allow(dead_code)]
    pub address: u64,
    #[allow(dead_code)]
    pub missing_range: Option<SparseReadError>,
    pub message: String,
}

/// Keep covered V3 stubs when another stub or target crosses an unpinned
/// source range. V2 read failures retain their existing error behavior.
pub(crate) fn image_stubs_with_issues(
    files: &DyldFiles,
    layout: &ImageLayout,
    max: usize,
) -> Result<(Vec<ResolvedTarget>, bool, Vec<StubScanIssue>)> {
    let arm64 = files.is_arm64();
    let mut out = Vec::new();
    let mut complete = true;
    let mut issues = Vec::new();
    for section in layout
        .sections
        .iter()
        .filter(|section| section.kind() == S_SYMBOL_STUBS || section.name.contains("stub"))
    {
        let stride = if section.reserved2 != 0 {
            u64::from(section.reserved2)
        } else if arm64 && section.name == "__delay_stubs" {
            STUB_BYTES as u64
        } else if arm64 {
            if section.name.contains("auth") {
                16
            } else {
                12
            }
        } else {
            6
        };
        ensure!(
            stride >= 4 && stride <= 64,
            "stub stride {stride} is invalid"
        );
        if section.size > MAX_SCAN_SECTION {
            complete = false;
            continue;
        }
        let bytes = match files.read_vm_vec(section.address, section.size as usize) {
            Ok(bytes) => Some(bytes),
            Err(error) if files.is_sparse() && sparse_read_error(&error).is_some() => {
                complete = false;
                if issues.len() < 32 {
                    issues.push(StubScanIssue {
                        address: section.address,
                        missing_range: sparse_read_error(&error).cloned(),
                        message: format!(
                            "stub section at 0x{:x} was read partially: {error:#}",
                            section.address
                        ),
                    });
                }
                None
            }
            Err(error) => return Err(error),
        };
        let mut offset = 0;
        while offset + stride <= section.size {
            if out.len() >= max {
                return Ok((out, false, issues));
            }
            let address = section.address + offset;
            let mut scratch = [0; STUB_BYTES];
            let chunk = if let Some(bytes) = &bytes {
                &bytes[offset as usize..(offset as usize + STUB_BYTES).min(bytes.len())]
            } else {
                match files.read_vm(address, &mut scratch[..stride as usize]) {
                    Ok(()) => &scratch[..stride as usize],
                    Err(error) if files.is_sparse() && sparse_read_error(&error).is_some() => {
                        complete = false;
                        if issues.len() < 32 {
                            issues.push(StubScanIssue {
                                address,
                                missing_range: sparse_read_error(&error).cloned(),
                                message: format!(
                                    "stub at 0x{address:x} has no verified bytes: {error:#}"
                                ),
                            });
                        }
                        offset += stride;
                        continue;
                    }
                    Err(error) => return Err(error),
                }
            };
            if decode_stub(arm64, address, chunk).is_some() {
                match resolve_target(files, address) {
                    Ok(target) => out.push(target),
                    Err(error) if files.is_sparse() && sparse_read_error(&error).is_some() => {
                        complete = false;
                        if issues.len() < 32 {
                            issues.push(StubScanIssue {
                                address,
                                missing_range: sparse_read_error(&error).cloned(),
                                message: format!(
                                    "stub target at 0x{address:x} was not resolved: {error:#}"
                                ),
                            });
                        }
                    }
                    Err(error) => return Err(error),
                }
            } else {
                complete = false;
            }
            offset += stride;
        }
    }
    Ok((out, complete, issues))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(text: &str) -> Vec<u8> {
        (0..text.len() / 2)
            .map(|i| u8::from_str_radix(&text[2 * i..2 * i + 2], 16).unwrap())
            .collect()
    }

    /// A 64-byte `__delay_stubs` entry from the iOS 27 cache (Foundation):
    /// a one-time initialization check, then an auth GOT load at +48.
    #[test]
    fn delay_init_stubs_resolve_through_their_tail() {
        let bytes = hex(concat!(
            "503936b010420d9110fedf88300100357f2303d5fd7bbfa932020094fd7bc1a8",
            "ff2303d5d0071eca5000f0b6208e38d4314430d031a20791300240f9110a1fd7"
        ));
        assert!(matches!(
            decode_stub(true, 0x1_816e_33d0, &bytes),
            Some(StubKind::AuthGotLoad {
                slot: 0x1_e1f6_91e8
            })
        ));
        // Without the tail (a 16-byte read) it is not mistaken for a stub.
        assert!(decode_stub(true, 0x1_816e_33d0, &bytes[..16]).is_none());
        // The tail alone is an ordinary arm64e auth stub.
        assert!(decode_stub(true, 0x1_816e_3400, &bytes[48..]).is_some());
    }

    /// `ADRP Xd, target@PAGE` at `pc` (Arm ARM C6.2.10).
    fn adrp_word(rd: u32, pc: u64, target: u64) -> u32 {
        let pages = ((target >> 12) as i64 - (pc >> 12) as i64) as u32;
        0x9000_0000 | ((pages & 3) << 29) | (((pages >> 2) & 0x7ffff) << 5) | rd
    }

    /// `LDR Xt, [Xn, #offset]` (unsigned offset, C6.2.132).
    fn ldr_word(rt: u32, rn: u32, offset: u64) -> u32 {
        0xf940_0000 | (((offset / 8) as u32) << 10) | (rn << 5) | rt
    }

    fn bytes_of(words: &[u32]) -> Vec<u8> {
        let mut bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        bytes.resize(STUB_BYTES, 0);
        bytes
    }

    #[test]
    fn objc_selector_stubs_load_the_selector_then_branch_to_objc_msgsend() {
        let stub = 0x1_8800_2690;
        let (selref, got) = (0x1_e000_0128, 0x1_e100_0040);
        // arm64: adrp x1; ldr x1, [x1]; adrp x16; ldr x16, [x16]; br x16.
        let arm64 = bytes_of(&[
            adrp_word(1, stub, selref),
            ldr_word(1, 1, selref & 0xfff),
            adrp_word(16, stub + 8, got),
            ldr_word(16, 16, got & 0xfff),
            0xd61f_0200,
        ]);
        assert!(matches!(
            decode_objc_stub(true, stub, &arm64),
            Some((SelectorAt::Reference(slot), StubKind::GotLoad { slot: tail }))
                if slot == selref && tail == got
        ));
        // It is not an ordinary stub, and x86_64 has none.
        assert!(decode_stub(true, stub, &arm64).is_none());
        assert!(decode_objc_stub(false, stub, &arm64).is_none());
        // arm64e: the branch is an authenticated GOT load.
        let arm64e = bytes_of(&[
            adrp_word(1, stub, selref),
            ldr_word(1, 1, selref & 0xfff),
            adrp_word(17, stub + 8, got),
            0x9100_0000 | (((got & 0xfff) as u32) << 10) | (17 << 5) | 17,
            ldr_word(16, 17, 0),
            0xd71f_0a11,
        ]);
        assert!(matches!(
            decode_objc_stub(true, stub, &arm64e),
            Some((SelectorAt::Reference(slot), StubKind::AuthGotLoad { slot: tail }))
                if slot == selref && tail == got
        ));
        // The 16-byte form of the iOS 27 arm64e cache (bytes read from it,
        // at 0x188002690): adrp x1; add x1, x1, #0x480; b; brk #1. The
        // selector string's own address is formed, and B goes on.
        let small = bytes_of(&[0xd037_1061, 0x9112_0021, 0x17ff_f85a, 0xd420_0020]);
        let string = adrp(0xd037_1061, stub).unwrap().1 + 0x480;
        let target = stub + 8 - 4 * 0x7a6;
        assert!(matches!(
            decode_objc_stub(true, stub, &small),
            Some((SelectorAt::String(at), StubKind::Direct { target: to }))
                if at == string && to == target
        ));
        // The selector must be loaded into x1; an ordinary stub is not one.
        let other = bytes_of(&[
            adrp_word(2, stub, selref),
            ldr_word(2, 2, selref & 0xfff),
            adrp_word(16, stub + 8, got),
            ldr_word(16, 16, got & 0xfff),
            0xd61f_0200,
        ]);
        assert!(decode_objc_stub(true, stub, &other).is_none());
        let plain = bytes_of(&[
            adrp_word(16, stub, got),
            ldr_word(16, 16, got & 0xfff),
            0xd61f_0200,
        ]);
        assert!(decode_objc_stub(true, stub, &plain).is_none());
    }
}
