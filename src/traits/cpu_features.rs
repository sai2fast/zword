//! The instruction set extensions the code of a program holds, and whether it
//! asks the processor for them.
//!
//! zword's own function discovery follows the code from the starts the file
//! names (entry, exports, symbols, unwind tables) and tells which addresses
//! are instructions. An extension met there is observed. Executable bytes
//! that no such path reaches are decoded in a row; they can be tables inside
//! the code, so what is met only there is inferred.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs::File;

use anyhow::{Context, Result, ensure};
use iced_x86::{CpuidFeature, FlowControl, Mnemonic};
use serde_json::json;

use super::{Criterion, Evidence, Finding, Kind, Subject};
use crate::analysis::{InstructionSet, decode_x86};
use crate::discovery::{
    DecodedSet, Discovery, DiscoveryLimitReached, DiscoveryLimits, DiscoveryStatus,
    discover_with_decoded, user_start_code_ranges,
};
use crate::image::Image;

pub(super) const CRITERION: Criterion = Criterion {
    id: "cpu-features",
    title: "Instruction set extensions in the code, and whether the program asks for them",
    kinds: &[Kind::Pe, Kind::Elf, Kind::MachO],
    run,
};

/// Code read at once.
const PIECE: usize = 1 << 15;
/// Finds of one row of unreached code kept before they are counted.
const PENDING: usize = 1 << 20;
/// The longest x86 instruction.
const LONGEST: usize = 15;
const EVIDENCE: usize = 4;
const MNEMONICS: usize = 24;
/// Instructions without a break before unreached bytes count as code.
const ROW: usize = 16;
/// Processors of one universal file.
const MAX_SLICES: usize = 16;
/// Words of ARM64 code followed past what discovery decodes.
const MAX_FOLLOWED: usize = 1 << 24;

/// Functions whose answer says what the processor can do.
const ASKING: &[&str] = &[
    "getauxval",
    "__getauxval",
    "elf_aux_info",
    "sysctlbyname",
    "IsProcessorFeaturePresent",
    "GetEnabledXStateFeatures",
];
/// Names given to `sysctlbyname` on macOS.
const QUESTIONS: &[&[u8]] = &[b"hw.optional.", b"machdep.cpu."];

/// What was met of one extension.
#[derive(Default)]
struct Met {
    count: u64,
    mnemonics: BTreeSet<String>,
    places: Vec<(String, u64)>,
}

#[derive(Default)]
struct Tally(BTreeMap<String, Met>);

impl Tally {
    fn add(&mut self, extension: &str, mnemonic: impl FnOnce() -> String, address: u64) {
        if !self.0.contains_key(extension) {
            self.0.insert(extension.to_owned(), Met::default());
        }
        let Some(met) = self.0.get_mut(extension) else {
            return;
        };
        met.count += 1;
        if met.places.len() < EVIDENCE || met.mnemonics.len() < MNEMONICS {
            let mnemonic = mnemonic();
            if met.places.len() < EVIDENCE {
                met.places.push((mnemonic.clone(), address));
            }
            if met.mnemonics.len() < MNEMONICS {
                met.mnemonics.insert(mnemonic);
            }
        }
    }
}

/// Extensions and questions in the code of one processor.
#[derive(Default)]
struct Code {
    reached: Tally,
    asked: Tally,
    unreached: Tally,
}

fn run(subject: &Subject) -> Result<Vec<Finding>> {
    let mut findings = Vec::new();
    let head = subject.bytes(0, 4)?;
    let universal = subject.kind() == Kind::MachO
        && head.is_some_and(|head| {
            matches!(
                head[..],
                [0xca, 0xfe, 0xba, 0xbe] | [0xca, 0xfe, 0xba, 0xbf]
            )
        });
    if universal {
        let slices = crate::artifact::read_macho_slices(&mut File::open(subject.path())?)?;
        ensure!(
            slices.len() <= MAX_SLICES,
            "the file names {} processors",
            slices.len()
        );
        for slice in slices {
            let (image, _) = Image::open_macho_slice(subject.path(), slice.index)?;
            examine(&image, Some(slice.index), &mut findings)?;
        }
    } else {
        examine(&Image::open(subject.path())?, None, &mut findings)?;
    }
    findings.extend(asking_functions(subject)?);
    Ok(findings)
}

fn examine(image: &Image, slice: Option<usize>, findings: &mut Vec<Finding>) -> Result<()> {
    let architecture = image.info.architecture.as_str();
    // A Mach-O for 32-bit x86 has no instruction set of its own in zword.
    let isa = InstructionSet::for_image(image);
    let bits = match isa {
        Some(InstructionSet::X86) => 64,
        Some(InstructionSet::X86_32) => 32,
        Some(InstructionSet::Aarch64) => 0,
        _ => anyhow::bail!("code for {architecture} is not looked at, only x86 and ARM64"),
    };
    // A library of resources, for instance.
    if user_start_code_ranges(image)?.is_empty() {
        return Ok(());
    }
    // Without the search for function starts by pattern: what counts as
    // reached is reached from a start the file names.
    let limits = DiscoveryLimits {
        max_scan_bytes: 0,
        ..DiscoveryLimits::default()
    };
    let (discovery, decoded) = discover_with_decoded(image, limits);
    ensure!(
        !matches!(
            discovery.status,
            DiscoveryStatus::Unsupported | DiscoveryStatus::Failed
        ),
        "the code for {architecture} cannot be followed: {}",
        discovery
            .warnings
            .first()
            .map_or("no reason given", String::as_str)
    );
    let mut code = Code::default();
    // Intermediate language lies in the executable section of a .NET program.
    let managed = image.info.cli_directory.is_some();
    if bits == 0 {
        arm64(image, &discovery, &decoded, managed, &mut code)?;
    } else {
        x86(image, bits, &discovery, &decoded, managed, &mut code)?;
    }
    let cut = discovery
        .limits_reached
        .iter()
        .any(|limit| *limit != DiscoveryLimitReached::GapScanBytes);
    let place = |address: u64| -> Option<u64> {
        image
            .read_mapped_bytes(address, 1)
            .ok()
            .map(|bytes| bytes.file_offset)
    };
    let evidence = |met: &Met| -> Vec<Evidence> {
        met.places
            .iter()
            .filter_map(|(mnemonic, address)| {
                Some(Evidence::at(
                    format!("{mnemonic} at {address:#x}"),
                    place(*address)?,
                ))
            })
            .collect()
    };
    // Slices of one universal file can be for the same processor family.
    let described = |mut facts: serde_json::Value| {
        if let Some(slice) = slice {
            facts["slice"] = json!(slice);
        }
        facts
    };
    for (extension, met) in &code.reached.0 {
        let mut facts = json!({
            "architecture": architecture,
            "count": met.count,
            "instructions": met.mnemonics,
        });
        // The targets of jump tables, for instance.
        if let Some(further) = code.unreached.0.get(extension) {
            facts["count_not_reached"] = json!(further.count);
        }
        if cut {
            facts["incomplete"] = json!(true);
        }
        findings.push(
            Finding::observed(format!("{extension} instructions"), evidence(met))
                .with(described(facts)),
        );
    }
    for (extension, met) in &code.unreached.0 {
        if code.reached.0.contains_key(extension) {
            continue;
        }
        findings.push(
            Finding::inferred(
                format!("{extension} instructions in code that is not reached"),
                evidence(met),
            )
            .with(described(json!({
                "architecture": architecture,
                "count": met.count,
                "instructions": met.mnemonics,
                "may_be_data": true,
            }))),
        );
    }
    if !code.asked.0.is_empty() {
        let mut all = Vec::new();
        let mut asked = BTreeMap::new();
        for (question, met) in &code.asked.0 {
            asked.insert(question.clone(), met.count);
            all.extend(evidence(met));
        }
        findings.push(
            Finding::observed("asks the processor what it can do", all).with(described(json!({
                "architecture": architecture,
                "instructions": asked,
            }))),
        );
    }
    ensure!(
        !cut || !code.reached.0.is_empty(),
        "the code for {architecture} is too large to be followed to its end"
    );
    Ok(())
}

/// Call `visit` with every executable piece of the image: its address, its
/// bytes and how many of them belong to the piece (the others follow it).
fn pieces(
    image: &Image,
    start: u64,
    end: u64,
    mut visit: impl FnMut(u64, &[u8], usize) -> Result<()>,
) -> Result<()> {
    let mut at = start;
    while at < end {
        let own = (end - at).min(PIECE as u64) as usize;
        let read = (end - at).min((PIECE + LONGEST) as u64) as usize;
        let bytes = image.read_code(at, read)?;
        ensure!(!bytes.is_empty(), "no bytes at {at:#x} in the code");
        let own = own.min(bytes.len());
        visit(at, &bytes, own)?;
        at += own as u64;
    }
    Ok(())
}

fn x86(
    image: &Image,
    bits: u32,
    discovery: &Discovery,
    decoded: &DecodedSet,
    managed: bool,
    code: &mut Code,
) -> Result<()> {
    for range in user_start_code_ranges(image)? {
        pieces(image, range.start, range.end, |base, bytes, own| {
            for index in 0..own {
                let address = base + index as u64;
                if !decoded.is_start(address) {
                    continue;
                }
                let rest = &bytes[index..bytes.len().min(index + LONGEST)];
                let instruction = decode_x86(bits, rest, address);
                if matches!(instruction.mnemonic(), Mnemonic::Cpuid | Mnemonic::Xgetbv) {
                    let name = mnemonic(&instruction);
                    code.asked.add(&name, || name.clone(), address);
                }
                x86_extensions(bits, &instruction, |extension| {
                    code.reached
                        .add(extension, || mnemonic(&instruction), address);
                });
            }
            Ok(())
        })?;
    }
    if managed {
        return Ok(());
    }
    for range in &discovery.unexplored_ranges {
        let mut row = Vec::new();
        let mut length = 0usize;
        // A row can go on in the next piece, an instruction as well.
        let mut skip = 0usize;
        pieces(image, range.start, range.end, |base, bytes, own| {
            let mut index = std::mem::take(&mut skip);
            while index < own {
                let address = base + index as u64;
                let rest = &bytes[index..bytes.len().min(index + LONGEST)];
                let instruction = decode_x86(bits, rest, address);
                // Zeros decode as well, and are no code.
                let good = !instruction.is_invalid()
                    && !rest.starts_with(&[0, 0])
                    && instruction.mnemonic() != Mnemonic::Int3;
                if good {
                    length += 1;
                    index += instruction.len();
                    x86_extensions(bits, &instruction, |extension| {
                        row.push((extension, instruction));
                    });
                } else {
                    index += 1;
                }
                if !good || row.len() >= PENDING {
                    settle(&mut row, length, &mut code.unreached);
                    length = if good { length } else { 0 };
                }
            }
            skip = index - own;
            Ok(())
        })?;
        settle(&mut row, length, &mut code.unreached);
    }
    Ok(())
}

/// Count what a row of unreached instructions holds, if it is long enough.
fn settle(
    row: &mut Vec<(&'static str, iced_x86::Instruction)>,
    length: usize,
    unreached: &mut Tally,
) {
    for (extension, instruction) in row.drain(..) {
        if length >= ROW {
            unreached.add(extension, || mnemonic(&instruction), instruction.ip());
        }
    }
}

fn mnemonic(instruction: &iced_x86::Instruction) -> String {
    format!("{:?}", instruction.mnemonic()).to_lowercase()
}

/// The extensions an x86 instruction needs beyond what every processor of
/// that width has. Prefetches, `endbr` and other encodings that older
/// processors skip are left out.
fn x86_extensions(
    bits: u32,
    instruction: &iced_x86::Instruction,
    mut met: impl FnMut(&'static str),
) {
    if instruction.is_invalid() || instruction.mnemonic() == Mnemonic::Xgetbv {
        return;
    }
    for feature in instruction.cpuid_features() {
        let name = match feature {
            CpuidFeature::MMX if bits == 32 => "MMX",
            CpuidFeature::SSE if bits == 32 => "SSE",
            CpuidFeature::SSE2 if bits == 32 => "SSE2",
            CpuidFeature::D3NOW => "3DNow!",
            CpuidFeature::SSE3 => "SSE3",
            CpuidFeature::SSSE3 => "SSSE3",
            CpuidFeature::SSE4_1 => "SSE4.1",
            CpuidFeature::SSE4_2 => "SSE4.2",
            CpuidFeature::SSE4A => "SSE4a",
            CpuidFeature::POPCNT => "POPCNT",
            CpuidFeature::LZCNT => "LZCNT",
            CpuidFeature::BMI1 => "BMI1",
            CpuidFeature::BMI2 => "BMI2",
            CpuidFeature::ADX => "ADX",
            CpuidFeature::MOVBE => "MOVBE",
            CpuidFeature::AES => "AES",
            CpuidFeature::VAES => "VAES",
            CpuidFeature::PCLMULQDQ => "PCLMULQDQ",
            CpuidFeature::VPCLMULQDQ => "VPCLMULQDQ",
            CpuidFeature::SHA => "SHA",
            CpuidFeature::SHA512 => "SHA512",
            CpuidFeature::SM3 => "SM3",
            CpuidFeature::SM4 => "SM4",
            CpuidFeature::GFNI => "GFNI",
            CpuidFeature::RDRAND => "RDRAND",
            CpuidFeature::RDSEED => "RDSEED",
            CpuidFeature::RTM => "RTM",
            CpuidFeature::F16C => "F16C",
            CpuidFeature::FMA => "FMA",
            CpuidFeature::FMA4 => "FMA4",
            CpuidFeature::XOP => "XOP",
            CpuidFeature::AVX => "AVX",
            CpuidFeature::AVX2 => "AVX2",
            CpuidFeature::AVX_VNNI => "AVX-VNNI",
            CpuidFeature::AVX_IFMA => "AVX-IFMA",
            CpuidFeature::AVX512F => "AVX512F",
            CpuidFeature::AVX512VL => "AVX512VL",
            CpuidFeature::AVX512BW => "AVX512BW",
            CpuidFeature::AVX512DQ => "AVX512DQ",
            CpuidFeature::AVX512CD => "AVX512CD",
            CpuidFeature::AVX512ER => "AVX512ER",
            CpuidFeature::AVX512PF => "AVX512PF",
            CpuidFeature::AVX512_VBMI => "AVX512-VBMI",
            CpuidFeature::AVX512_VBMI2 => "AVX512-VBMI2",
            CpuidFeature::AVX512_VNNI => "AVX512-VNNI",
            CpuidFeature::AVX512_BITALG => "AVX512-BITALG",
            CpuidFeature::AVX512_IFMA => "AVX512-IFMA",
            CpuidFeature::AVX512_VPOPCNTDQ => "AVX512-VPOPCNTDQ",
            CpuidFeature::AVX512_BF16 => "AVX512-BF16",
            CpuidFeature::AVX512_FP16 => "AVX512-FP16",
            CpuidFeature::AMX_TILE => "AMX",
            CpuidFeature::AMX_INT8 => "AMX-INT8",
            CpuidFeature::AMX_BF16 => "AMX-BF16",
            CpuidFeature::XSAVE => "XSAVE",
            CpuidFeature::CMPXCHG16B => "CMPXCHG16B",
            _ => continue,
        };
        met(name);
    }
}

/// An ARM64 word is of an extension if its bits under the mask are the value.
/// The first row that fits decides, so the narrow ones stand first.
const ARM64: &[(u32, u32, &str)] = &[
    (0xffff_cc00, 0x4e28_4800, "AES"),
    (0xbfe0_fc00, 0x0ee0_e000, "PMULL"),
    (0xffe0_cc00, 0x5e00_0000, "SHA1"),
    (0xffff_ec00, 0x5e28_0800, "SHA1"),
    (0xffe0_ec00, 0x5e00_4000, "SHA256"),
    (0xffe0_fc00, 0x5e00_6000, "SHA256"),
    (0xffff_fc00, 0x5e28_2800, "SHA256"),
    (0xffe0_f800, 0xce60_8000, "SHA512"),
    (0xffe0_fc00, 0xce60_8800, "SHA512"),
    (0xffff_fc00, 0xcec0_8000, "SHA512"),
    (0xffe0_fc00, 0xce60_8c00, "SHA3"),
    (0xffc0_8000, 0xce00_0000, "SHA3"),
    (0xffe0_0000, 0xce80_0000, "SHA3"),
    (0xffe0_8000, 0xce40_0000, "SM3"),
    (0xffe0_c000, 0xce40_8000, "SM3"),
    (0xffe0_f800, 0xce60_c000, "SM3"),
    (0xffff_fc00, 0xcec0_8400, "SM4"),
    (0xffe0_fc00, 0xce60_c800, "SM4"),
    (0x7fe0_e000, 0x1ac0_4000, "CRC32"),
    (0x3fff_fc00, 0x38bf_c000, "RCPC"),
    (0x3f20_0c00, 0x1900_0000, "RCPC"),
    (0x3b20_0c00, 0x1900_0400, "MOPS"),
    (0x3f20_8c00, 0x3820_0000, "LSE"),
    (0x3f20_fc00, 0x3820_8000, "LSE"),
    (0x3fa0_7c00, 0x08a0_7c00, "LSE"),
    (0xbfa0_7c00, 0x0820_7c00, "LSE"),
    (0x9fe0_fc00, 0x0e80_9400, "DotProd"),
    (0x9fc0_f400, 0x0f80_e000, "DotProd"),
    (0xbfe0_fc00, 0x0e80_9c00, "I8MM"),
    (0xdfe0_fc00, 0x4e80_a400, "I8MM"),
    (0xffe0_fc00, 0x4e80_ac00, "I8MM"),
    (0xbf40_f400, 0x0f00_f000, "I8MM"),
    (0xbf60_fc00, 0x2e40_fc00, "BF16"),
    (0xffe0_fc00, 0x6e40_ec00, "BF16"),
    (0xbf40_f400, 0x0f40_f000, "BF16"),
    (0xbfff_fc00, 0x0ea1_6800, "BF16"),
    (0xffff_fc00, 0x1e63_4000, "BF16"),
    (0xbf20_ec00, 0x2e00_e400, "FCMA"),
    (0xbf20_e400, 0x2e00_c400, "FCMA"),
    (0xbf00_9400, 0x2f00_1000, "FCMA"),
    (0x9f20_f400, 0x0e00_8400, "RDM"),
    (0xdf20_f400, 0x5e00_8400, "RDM"),
    (0xbf60_fc00, 0x0e20_ec00, "FHM"),
    (0xbf60_fc00, 0x2e20_cc00, "FHM"),
    // A conversion from half precision is older than the extension.
    (0xffff_7c00, 0x1ee2_4000, ""),
    (0x7fc0_0000, 0x1ec0_0000, "FP16"),
    (0xffc0_0000, 0x1fc0_0000, "FP16"),
    (0x9f60_c400, 0x0e40_0400, "FP16"),
    (0x9f7e_0c00, 0x0e78_0800, "FP16"),
    (0xffff_fc00, 0x1e7e_0000, "JSCVT"),
    (0xffff_0000, 0xdac1_0000, "PAuth"),
    (0xffe0_fc00, 0x9ac0_3000, "PAuth"),
    (0xfe1f_f800, 0xd61f_0800, "PAuth"),
    (0xff20_0400, 0xf820_0400, "PAuth"),
    (0xbfc0_c000, 0x9180_0000, "MTE"),
    (0xffe0_f800, 0x9ac0_1000, "MTE"),
    (0xdfe0_fc00, 0x9ac0_0000, "MTE"),
    (0xff20_0000, 0xd920_0000, "MTE"),
    (0xfe40_0000, 0x6800_0000, "MTE"),
    // The switch into streaming mode, and what is only encoded for it.
    (0xffff_f8ff, 0xd503_407f, "SME"),
    (0x9e00_0000, 0x8000_0000, "SME"),
    (0xff20_dc00, 0x4500_9800, "SVE"),
    (0xff00_0000, 0x4500_0000, "SVE2"),
    (0x1e00_0000, 0x0400_0000, "SVE"),
    (0x9e00_0000, 0x0e00_0000, "NEON"),
    (0xde00_0000, 0x5e00_0000, "NEON"),
    (0xbe00_0000, 0x0c00_0000, "NEON"),
];

fn arm64_extension(word: u32) -> Option<&'static str> {
    ARM64
        .iter()
        .find(|(mask, value, _)| word & mask == *value)
        .map(|(_, _, name)| *name)
        .filter(|name| !name.is_empty())
}

/// `mrs` of a register that describes the processor, by its name.
fn arm64_question(word: u32) -> Option<String> {
    if word & 0xffff_f000 != 0xd538_0000 {
        return None;
    }
    let (group, number) = (word >> 8 & 15, word >> 5 & 7);
    let name = match (group, number) {
        (0, 0) => "MIDR_EL1",
        (4, 0) => "ID_AA64PFR0_EL1",
        (4, 1) => "ID_AA64PFR1_EL1",
        (4, 4) => "ID_AA64ZFR0_EL1",
        (4, 5) => "ID_AA64SMFR0_EL1",
        (5, 0) => "ID_AA64DFR0_EL1",
        (6, 0) => "ID_AA64ISAR0_EL1",
        (6, 1) => "ID_AA64ISAR1_EL1",
        (6, 2) => "ID_AA64ISAR2_EL1",
        (7, 0) => "ID_AA64MMFR0_EL1",
        (7, 1) => "ID_AA64MMFR1_EL1",
        (7, 2) => "ID_AA64MMFR2_EL1",
        (1..=7, _) => return Some(format!("S3_0_C0_C{group}_{number}")),
        _ => return None,
    };
    Some(name.to_owned())
}

/// An instruction of an extension that the decoder does not know. Discovery
/// ends its path there.
fn undecoded(word: u32) -> bool {
    arm64_extension(word).is_some()
        && crate::aarch64::decode(&word.to_le_bytes()).map_or(true, |instruction| {
            crate::aarch64::flow(&instruction).is_none()
        })
}

fn arm64_name(word: u32) -> String {
    match crate::aarch64::decode(&word.to_le_bytes()) {
        Ok(instruction) if crate::aarch64::flow(&instruction).is_some() => {
            let text = instruction.to_string();
            text.split_whitespace().next().unwrap_or("").to_owned()
        }
        _ => format!(".inst {word:#010x}"),
    }
}

fn arm64(
    image: &Image,
    discovery: &Discovery,
    decoded: &DecodedSet,
    managed: bool,
    code: &mut Code,
) -> Result<()> {
    let ranges = user_start_code_ranges(image)?;
    let starts: HashSet<u64> = discovery
        .candidates
        .iter()
        .map(|candidate| candidate.address)
        .collect();
    // Where the flow runs from a decoded instruction into one it cannot decode.
    let mut next = Vec::new();
    for range in &ranges {
        let mut before = false;
        pieces(image, range.start, range.end, |base, bytes, own| {
            for (index, word) in words(&bytes[..own]) {
                let address = base + index as u64;
                let start = decoded.is_start(address);
                if start {
                    count_arm64(word, address, &mut code.reached, Some(&mut code.asked));
                } else if undecoded(word) && (before || starts.contains(&address)) {
                    next.push(address);
                }
                before = start && goes_on(word);
            }
            Ok(())
        })?;
    }
    let mut followed = HashSet::new();
    while let Some(address) = next.pop() {
        if address % 4 != 0
            || decoded.is_start(address)
            || followed.len() >= MAX_FOLLOWED
            || !ranges
                .iter()
                .any(|range| (range.start..range.end).contains(&address))
            || !followed.insert(address)
        {
            continue;
        }
        let bytes = image.read_code(address, 4)?;
        let Ok(bytes) = <[u8; 4]>::try_from(bytes) else {
            continue;
        };
        let word = u32::from_le_bytes(bytes);
        let instruction = crate::aarch64::decode(&bytes);
        if instruction.is_err() && arm64_extension(word).is_none() {
            continue;
        }
        count_arm64(word, address, &mut code.reached, Some(&mut code.asked));
        if let Ok(instruction) = &instruction
            && let Some(target) = crate::aarch64::direct_target(address, instruction)
            && crate::aarch64::flow(instruction).is_some_and(|flow| flow != FlowControl::Next)
        {
            next.push(target);
        }
        if goes_on(word) {
            next.push(address + 4);
        }
    }
    if managed {
        return Ok(());
    }
    for range in &discovery.unexplored_ranges {
        let mut row = Vec::new();
        let mut length = 0usize;
        let start = range.start.next_multiple_of(4);
        pieces(image, start, range.end, |base, bytes, own| {
            for (index, word) in words(&bytes[..own]) {
                let address = base + index as u64;
                let good = !followed.contains(&address)
                    && (arm64_extension(word).is_some()
                        || crate::aarch64::decode(&word.to_le_bytes()).is_ok_and(|instruction| {
                            crate::aarch64::flow(&instruction)
                                .is_some_and(|flow| flow != FlowControl::Exception)
                        }));
                if good {
                    length += 1;
                    if arm64_extension(word).is_some() {
                        row.push((word, address));
                    }
                }
                if !good || row.len() >= PENDING {
                    settle_arm64(&mut row, length, &mut code.unreached);
                    length = if good { length } else { 0 };
                }
            }
            Ok(())
        })?;
        settle_arm64(&mut row, length, &mut code.unreached);
    }
    Ok(())
}

fn settle_arm64(row: &mut Vec<(u32, u64)>, length: usize, unreached: &mut Tally) {
    for (word, address) in row.drain(..) {
        if length >= ROW {
            count_arm64(word, address, unreached, None);
        }
    }
}

fn count_arm64(word: u32, address: u64, tally: &mut Tally, asked: Option<&mut Tally>) {
    if let Some(extension) = arm64_extension(word) {
        tally.add(extension, || arm64_name(word), address);
    } else if let Some(asked) = asked
        && let Some(register) = arm64_question(word)
    {
        asked.add(
            &format!("mrs {register}"),
            || format!("mrs {register}"),
            address,
        );
    }
}

fn words(bytes: &[u8]) -> impl Iterator<Item = (usize, u32)> + '_ {
    let (words, _) = bytes.as_chunks::<4>();
    words
        .iter()
        .enumerate()
        .map(|(index, word)| (index * 4, u32::from_le_bytes(*word)))
}

/// Whether the word after this one is run next.
fn goes_on(word: u32) -> bool {
    match crate::aarch64::decode(&word.to_le_bytes()) {
        Ok(instruction) if crate::aarch64::flow(&instruction).is_some() => matches!(
            crate::aarch64::flow(&instruction),
            Some(
                FlowControl::Next
                    | FlowControl::ConditionalBranch
                    | FlowControl::Call
                    | FlowControl::IndirectCall
            )
        ),
        _ => arm64_extension(word).is_some(),
    }
}

/// Functions of the system that say what the processor can do.
fn asking_functions(subject: &Subject) -> Result<Vec<Finding>> {
    let mut taken = Vec::new();
    if subject.kind() == Kind::Pe {
        for name in ASKING {
            if let Some((_, offset)) = subject.imports(name)? {
                taken.push(((*name).to_owned(), offset));
            }
        }
    } else {
        for (name, offset) in subject.undefined_symbols()? {
            // Mach-O puts one underscore before every name of C.
            let plain = match subject.kind() {
                Kind::MachO => name.strip_prefix('_').unwrap_or(&name),
                _ => &name,
            };
            if ASKING.contains(&plain) && taken.iter().all(|(known, _)| known != plain) {
                taken.push((plain.to_owned(), offset));
            }
        }
    }
    if taken.is_empty() {
        return Ok(Vec::new());
    }
    let mut evidence: Vec<_> = taken
        .iter()
        .map(|(name, offset)| Evidence::at(format!("import {name}"), *offset))
        .collect();
    let mut texts = Vec::new();
    if taken.iter().any(|(name, _)| name == "sysctlbyname") {
        for (question, place) in QUESTIONS.iter().zip(subject.find(QUESTIONS)?) {
            if let Some(offset) = place {
                let text = subject
                    .text(offset, 64)
                    .with_context(|| String::from_utf8_lossy(question).into_owned())?;
                evidence.push(Evidence::at(format!("text {text}"), offset));
                texts.push(text);
            }
        }
    }
    let names: Vec<_> = taken.into_iter().map(|(name, _)| name).collect();
    Ok(vec![
        Finding::observed(
            "takes a function that tells what the processor can do",
            evidence,
        )
        .with(json!({ "functions": names, "texts": texts })),
    ])
}
