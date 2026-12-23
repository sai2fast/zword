//! Windows CE MIPS indirect calls. Keep an import only when every observed
//! path agrees on its loader slot. For multiple equivalent paths the use
//! site records one deterministic setup/load witness from the graph.
use super::InstructionRecord;
use crate::mips64::{self, Flow, Variant};
use crate::pe_import_calls::{PeImportTransfer, PeImportUse};
use crate::pe_metadata::{PeImportIndex, PeImportTable};
use std::collections::{BTreeMap, VecDeque};

type Records = BTreeMap<u64, InstructionRecord>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Fact {
    Unknown,
    // Address of the actual load, not a guessed target or class.
    Pointer { load: u32, base_load: Option<u32> },
    // Two distinct (base load, method load) paths reaching one call.
    Paths([(u32, u32); 2]),
    Loads([u32; 4]),
    Targets(u32, u32),
    Argument(u8),
    Base { address: u32, setup: u32 },
    Import { slot: u32, setup: u32, load: u32 },
}
impl Fact {
    fn load(self) -> Option<u32> {
        match self {
            Self::Pointer { load, .. } | Self::Import { load, .. } => Some(load),
            _ => None,
        }
    }

    fn loads(self) -> Option<[u32; 4]> {
        let none = u32::MAX;
        Some(match self {
            Self::Paths([(_, a), (_, b)]) => [a, b, none, none],
            Self::Loads(v) => v,
            _ => [self.load()?, none, none, none],
        })
    }

    fn intersect(self, other: Self) -> Self {
        if self == other {
            return self;
        }
        // Preserve the loader identity, retaining a whole witness from
        // one arm. Never pair a setup on one arm with a load on another.
        match (self, other) {
            (
                Self::Base {
                    address: a,
                    setup: x,
                },
                Self::Base {
                    address: b,
                    setup: y,
                },
            ) => {
                if a == b {
                    return Self::Base {
                        address: a,
                        setup: x.min(y),
                    };
                }
                return Self::Targets(a.min(b), a.max(b));
            }
            (Self::Targets(a, b), Self::Base { address: x, .. })
            | (Self::Base { address: x, .. }, Self::Targets(a, b))
                if x == a || x == b =>
            {
                return Self::Targets(a, b);
            }
            (
                Self::Import { slot, setup, load },
                Self::Import {
                    slot: other_slot,
                    setup: b,
                    load: a,
                },
            ) if slot == other_slot => {
                return if (load, setup) < (a, b) { self } else { other };
            }
            (
                Self::Pointer {
                    load: a,
                    base_load: Some(x),
                },
                Self::Pointer {
                    load: b,
                    base_load: Some(y),
                },
            ) if a != b => {
                let mut paths = [(x, a), (y, b)];
                paths.sort_unstable();
                return Self::Paths(paths);
            }
            (
                Self::Paths(paths),
                Self::Pointer {
                    load,
                    base_load: Some(base),
                },
            )
            | (
                Self::Pointer {
                    load,
                    base_load: Some(base),
                },
                Self::Paths(paths),
            ) if paths.contains(&(base, load)) => return Self::Paths(paths),
            _ => {}
        }
        // A common LW remains the source even when predecessor paths disagree
        // about its base. Discard both the IAT attribution and any parent.
        if let Some(load) = self.load()
            && other.load() == Some(load)
        {
            return Self::Pointer {
                load,
                base_load: None,
            };
        }
        // Preserve a bounded set of actual LW sites, without assigning a
        // shared offset or import identity where there is none.
        if let (Some(mut sites), Some(incoming)) = (self.loads(), other.loads()) {
            for addr in incoming {
                if addr != u32::MAX && !sites.contains(&addr) {
                    let Some(empty) = sites.iter_mut().find(|x| **x == u32::MAX) else {
                        return Self::Unknown;
                    };
                    *empty = addr;
                }
            }
            sites.sort_unstable();
            return Self::Loads(sites);
        }
        Self::Unknown
    }
}
type State = [Fact; 32];
const UNKNOWN: State = [Fact::Unknown; 32];

fn word(i: &InstructionRecord) -> Option<u32> {
    Some(u32::from_le_bytes(i.bytes.as_slice().try_into().ok()?))
}

fn update(
    input: &State,
    insn: &InstructionRecord,
    variant: Variant,
    imports: &PeImportIndex,
) -> State {
    let Some(decoded) = mips64::decode(variant, insn.address, insn.bytes.as_slice()) else {
        return UNKNOWN;
    };
    let Some(w) = word(insn) else { return UNKNOWN };
    let mut next = *input;
    let mut writes = decoded.writes;
    while writes != 0 {
        next[writes.trailing_zeros() as usize] = Fact::Unknown;
        writes &= writes - 1;
    }
    let rt = (w >> 16 & 31) as usize;
    let rs = (w >> 21 & 31) as usize;
    let rd = (w >> 11 & 31) as usize;
    if w >> 26 == 0x23 && rt != 0 {
        let base_load = match input[rs] {
            Fact::Pointer { load, .. } => Some(load),
            _ => None,
        };
        next[rt] = Fact::Pointer {
            load: insn.address as u32,
            base_load,
        };
    }
    if w >> 21 == 0x1e0 && rt != 0 {
        next[rt] = Fact::Base {
            address: w << 16,
            setup: insn.address as u32,
        };
    } else if matches!(w & 0xfc1f_07ff, 0x21 | 0x25) && rd != 0 {
        next[rd] = input[rs];
    } else if rt != 0
        && let Fact::Base { address, setup } = input[rs]
    {
        let address = address.wrapping_add_signed(i32::from(w as i16));
        match w >> 26 {
            9 => next[rt] = Fact::Base { address, setup },
            0x23 if imports
                .get(&u64::from(address))
                .is_some_and(|t| t.table == PeImportTable::Ordinary) =>
            {
                next[rt] = Fact::Import {
                    slot: address,
                    setup,
                    load: insn.address as u32,
                };
            }
            _ => {}
        }
    }
    // A call writes the link before the slot. The callee can only
    // clobber argument registers after the slot has read them.
    if matches!(
        decoded.flow,
        Flow::Call | Flow::CallRegister | Flow::CallBranch
    ) {
        next[usize::from(decoded.link.unwrap_or(31))] = Fact::Unknown;
    }
    next
}

pub(super) enum Transfer {
    Import(PeImportTransfer),
    Dynamic(String),
}

/// Bounded forward must-analysis. Each merge can only lose register facts.
/// Return no evidence if the traversal exceeds the work budget.
pub(super) fn transfers(
    image: &Image,
    entry: u64,
    records: &Records,
    variant: Variant,
    imports: &PeImportIndex,
) -> BTreeMap<u64, Transfer> {
    if records.len() > 65536 {
        return BTreeMap::new();
    }
    let mut initial = UNKNOWN;
    for (n, reg) in initial[4..8].iter_mut().enumerate() {
        *reg = Fact::Argument(n as u8);
    }
    let mut inputs = BTreeMap::from([(entry, initial)]);
    let mut queue = VecDeque::from([entry]);
    let mut budget = records.len() * 16;
    while let Some(pc) = queue.pop_front() {
        let Some(record) = records.get(&pc) else {
            continue;
        };
        if budget == 0 {
            return BTreeMap::new();
        }
        budget -= 1;
        let mut next = update(&inputs[&pc], record, variant, imports);
        if record.flow == super::MIPS_SLOT_END
            && let Some(prev) = pc.checked_sub(4).and_then(|a| records.get(&a))
            && let Some(decoded) = mips64::decode(variant, prev.address, prev.bytes.as_slice())
            && matches!(
                decoded.flow,
                Flow::Call | Flow::CallRegister | Flow::CallBranch
            )
        {
            next[..16].fill(Fact::Unknown);
            next[24..30].fill(Fact::Unknown);
            next[31] = Fact::Unknown;
        }
        for &dest in &record.successors {
            if !records.contains_key(&dest) {
                continue;
            }
            if let Some(old) = inputs.get_mut(&dest) {
                let mut changed = false;
                for (prior, incoming) in old.iter_mut().zip(next) {
                    let merged = prior.intersect(incoming);
                    if *prior != merged {
                        *prior = merged;
                        changed = true;
                    }
                }
                if !changed {
                    continue;
                }
            } else {
                inputs.insert(dest, next);
            }
            queue.push_back(dest);
        }
    }
    inputs
        .into_iter()
        .filter_map(|(pc, state)| {
            let record = records.get(&pc)?;
            if record.flow != super::MIPS_BEFORE_SLOT {
                return None;
            }
            let jump = word(record)?;
            if !matches!(jump & !(31 << 21), 0xf809 | 8) {
                return None;
            }
            let reg = (jump >> 21 & 31) as usize;
            if matches!(reg, 0 | 31) {
                return None;
            }
            if jump & 63 == 9 {
                let origin = match state[reg] {
                    Fact::Loads(sites) => {
                        let list = sites.iter().filter(|&&a| a != u32::MAX)
                            .map(|a| format!("0x{a:x}")).collect::<Vec<_>>().join(", ");
                        Some(format!("alternative pointer reads {list}"))
                    }
                    Fact::Targets(a,b) if [a,b].iter().all(|&x| x % 4 == 0 &&
                        image.is_executable_address(u64::from(x))) =>
                        Some(format!("alternative code addresses 0x{a:x}, 0x{b:x}")),
                    Fact::Paths([(p, a), (q, b)]) => {
                        let x = word(records.get(&u64::from(a))?)? as i16;
                        let y = word(records.get(&u64::from(b))?)? as i16;
                        // The same offset does not prove a specific method.
                        Some(if x == y && x >= 0 && x % 4 == 0 { format!(
                            "slot {} (+0x{x:x}) via loads 0x{p:x}/0x{a:x} or 0x{q:x}/0x{b:x}", x / 4)
                        } else { format!("alternative pointer reads 0x{a:x}, 0x{b:x}") })
                    }
                    Fact::Argument(n) => Some(format!("entry argument register a{n}")),
                    Fact::Pointer { load, base_load } => {
                        let op = word(records.get(&u64::from(load))?)?;
                        let displacement = op as i16;
                        Some(match base_load {
                            Some(parent) if displacement >= 0 && displacement % 4 == 0 =>
                                format!("pointer loaded at 0x{parent:x}, slot {} (+0x{displacement:x}) loaded at 0x{load:x}", displacement / 4),
                            _ => format!("function pointer loaded at 0x{load:x}"),
                        })
                    }
                    _ => None,
                };
                if let Some(origin) = origin {
                    return Some((pc, Transfer::Dynamic(origin)));
                }
            }
            let Fact::Import { slot, setup, load } = state[reg] else {
                return None;
            };
            let slot_address = u64::from(slot);
            Some((
                pc,
                Transfer::Import(PeImportTransfer {
                    use_site: PeImportUse {
                        slot_address,
                        load_address: u64::from(load),
                        setup_address: Some(u64::from(setup)),
                    },
                    target: imports.get(&slot_address)?.clone(),
                }),
            ))
        })
        .collect()
}

// Recognize the CE compiler's guarded inline signed-offset switch. Rows are
// relative to the table VA, and a byte or halfword load sign-extends the row.
use crate::image::Image;
use crate::jump_table::{JumpTableEntry, JumpTableEvidence};

pub(super) fn switch(
    entry: u64,
    image: &Image,
    records: &Records,
    pc: u64,
    variant: Variant,
) -> Option<JumpTableEvidence> {
    let get = |back: u64| word(records.get(&pc.checked_sub(4 * back)?)?);
    let load = get(2)?;
    let width = match load >> 26 {
        0x20 => 1usize,
        0x21 => 2,
        _ => return None,
    };
    let high = if width == 2 { 6 } else { 5 };
    let setup = pc.checked_sub(high * 4)?;
    // Some small dispatchers take their index directly from the caller.
    // Infer only candidate destinations, preserving the unproved domain
    // as an explicit assumption and keeping the graph partial.
    let caller = matches!(setup.checked_sub(entry), Some(8 | 12))
        && get(high + 2 + u64::from(setup - entry == 12))? >> 16 == 0x27bd;
    let (selector, count, guard_address, default_address, first) = if caller {
        let reg = if width == 2 {
            (get(4)? >> 16) & 31
        } else {
            let base = (get(high)? >> 16) & 31;
            let a = get(3)? >> 21 & 31;
            if a == base { get(3)? >> 16 & 31 } else { a }
        };
        if !(4..=7).contains(&reg) {
            return None;
        }
        for at in (entry..setup).step_by(4) {
            let r = records.get(&at)?;
            let d = mips64::decode(variant, at, r.bytes.as_slice())?;
            if r.flow != "next" || d.flow != Flow::Next || d.writes & (1 << reg) != 0 {
                return None;
            }
        }
        let count = inferred_rows(image, pc + 8, width)?;
        (reg, count, entry, None, entry)
    } else {
        // A compiler can schedule independent work after the guard slot or
        // between SLTIU and BEQZ. Allow no transfer or selector redefinition.
        let mut branch = high + 2;
        while branch < high + 6 && get(branch)? >> 26 != 4 {
            branch += 1;
        }
        let guard = get(branch)?;
        let compare_at = if get(branch + 1)? >> 26 == 11 {
            branch + 1
        } else {
            branch + 2
        };
        let compare = get(compare_at)?;
        let selector = (compare >> 21) & 31;
        let flag = (compare >> 16) & 31;
        let count = (compare & 65535) as usize;
        if compare >> 26 != 11
            || !(2..=128).contains(&count)
            || flag == 0
            || selector == 0
            || selector == flag
            || guard >> 16 != (0x1000 | (flag << 5))
        {
            return None;
        }
        let guard_address = pc - branch * 4;
        for back in (high + 1..branch - 1).chain(branch + 1..compare_at) {
            let at = pc - back * 4;
            let r = records.get(&at)?;
            let decoded = mips64::decode(variant, at, r.bytes.as_slice())?;
            let preserve = (1 << selector) | if back > branch { 1 << flag } else { 0 };
            if r.flow != "next" || decoded.flow != Flow::Next || decoded.writes & preserve != 0 {
                return None;
            }
        }
        let guard_slot = guard_address + 4;
        let slot = mips64::decode(
            variant,
            guard_slot,
            records.get(&guard_slot)?.bytes.as_slice(),
        )?;
        if slot.flow != Flow::Next || slot.writes & (1 << selector) != 0 {
            return None;
        }
        let default_address = guard_slot.checked_add_signed(i64::from(guard as i16) * 4)?;
        (
            selector,
            count,
            guard_address,
            Some(default_address),
            pc - compare_at * 4,
        )
    };
    let lui = get(high)?;
    let add = get(high - 1)?;
    let base = (lui >> 16) & 31;
    if lui >> 21 != 0x1e0
        || base == 0
        || base == selector
        || add >> 16 != (0x2400 | (base << 5) | base)
    {
        return None;
    }
    let table_address = u64::from((lui << 16).wrapping_add_signed(i32::from(add as i16)));
    if table_address != pc + 8 || default_address.is_some_and(|a| !image.is_executable_address(a)) {
        return None;
    }
    let shift = if width == 2 { get(4)? } else { 0 };
    let scaled = if width == 2 {
        (shift >> 11) & 31
    } else {
        selector
    };
    if scaled == 0
        || scaled == base
        || (width == 2 && shift != ((selector << 16) | (scaled << 11) | 64))
    {
        return None;
    }
    let addu = |w: u32, dst: u32, a: u32, b: u32| {
        let pattern = |s: u32, t: u32| (s << 21) | (t << 16) | (dst << 11) | 0x21;
        w == pattern(a, b) || w == pattern(b, a)
    };
    let addr = (get(3)? >> 11) & 31;
    let offset = (load >> 16) & 31;
    let dest = (get(1)? >> 11) & 31;
    if addr == 0
        || addr == base
        || !addu(get(3)?, addr, scaled, base)
        || offset == 0
        || offset == base
        || (load & 0x03e0_ffff) != addr << 21
        || !addu(get(1)?, dest, base, offset)
        || dest == 0
        || dest == 31
        || get(0)? != ((dest << 21) | 8)
        || word(records.get(&(pc + 4))?)? != 0
    {
        return None;
    }
    let end = table_address + (width * count) as u64;
    let segment = image.info.segments.iter().find(|s| {
        s.executable
            && !s.writable
            && s.address <= first
            && end - s.address <= s.memory_size.min(s.file_size)
    })?;
    let valid = |a: u64| {
        a.is_multiple_of(4)
            && (a >= end || (a >= segment.address && a < first))
            && a - segment.address < segment.file_size.min(segment.memory_size)
    };
    if default_address.is_some_and(|a| !valid(a)) {
        return None;
    }
    let data = image.read_mapped_bytes(table_address, width * count).ok()?;
    let mut entries = Vec::new();
    for (index, row) in data.bytes.chunks_exact(width).enumerate() {
        let signed = if width == 1 {
            i64::from(row[0] as i8)
        } else {
            i64::from(i16::from_le_bytes([row[0], row[1]]))
        };
        let target_address = table_address.checked_add_signed(signed)?;
        if !valid(target_address) {
            return None;
        }
        let delta = (index * width) as u64;
        entries.push(JumpTableEntry {
            index: index as u32,
            entry_address: table_address + delta,
            file_offset: data.file_offset + delta,
            bytes: crate::analysis::RecordBytes::new(row).as_str().to_string(),
            target_address,
        });
    }
    Some(JumpTableEvidence {
        encoding: if caller {
            format!("wince_mips_caller_rel{}le", width * 8)
        } else {
            format!("wince_mips_rel{}le", width * 8)
        },
        selector: format!("mips32_r{selector}"),
        guard_address,
        alternate_guard_address: None,
        reentry_guards: vec![],
        default_address,
        table_address,
        table_file_offset: data.file_offset,
        target_base: None,
        index_remap: None,
        selector_proof: None,
        entries,
        assumptions: if caller {
            vec![format!(
                "caller must supply unsigned a{} < {count}",
                selector - 4
            )]
        } else {
            vec![]
        },
    })
}

// Positive relative rows end at the first destination, after at most
// three zero padding bytes. This is a layout hypothesis, not a bound.
fn inferred_rows(image: &Image, table: u64, width: usize) -> Option<usize> {
    let mut limit = usize::MAX;
    let mut n = 0;
    while n * width < limit {
        if n == 128 {
            return None;
        }
        let row = image
            .read_mapped_bytes(table + (n * width) as u64, width)
            .ok()?;
        let delta = if width == 1 {
            i16::from(row.bytes[0] as i8)
        } else {
            i16::from_le_bytes([row.bytes[0], row.bytes[1]])
        };
        if delta == 0 {
            break;
        }
        if delta < 0 || delta % 4 != 0 {
            return None;
        }
        limit = limit.min(delta as usize);
        n += 1;
    }
    if n < 2 || n * width > limit || (n * width).next_multiple_of(4) != limit {
        return None;
    }
    let data = image.read_mapped_bytes(table, limit).ok()?;
    if data.bytes[n * width..].iter().any(|&b| b != 0) {
        return None;
    }
    Some(n)
}

/// An alternate predecessor anywhere after the compare could bypass the bound.
pub(super) fn guarded(records: &Records, entry: u64, table: &JumpTableEvidence) -> bool {
    let guard = table.guard_address;
    let caller = table.default_address.is_none();
    let first = if caller {
        entry
    } else {
        match records.get(&(guard - 4)).and_then(word) {
            Some(op) if op >> 26 == 11 => guard,
            _ => guard - 4,
        }
    };
    let end = table.table_address;
    let inside = |pc| (first..end).contains(&pc);
    let data_end = table
        .entries
        .last()
        .map_or(end, |row| row.entry_address + (row.bytes.len() / 2) as u64);
    (caller || !inside(entry))
        && records.range(end..data_end).next().is_none()
        && table.default_address.is_none_or(|a| a >= entry)
        && table.entries.iter().all(|row| row.target_address >= entry)
        && records.values().all(|r| {
            r.successors
                .iter()
                .all(|&dst| !inside(dst) || (dst != entry && r.address + 4 == dst))
        })
}

// Each site is checked against the actual caller graph. Require a single
// straight-line predecessor chain from the definition through both slots.
// An edge entering after SLTIU or the constant bypasses the bound.
fn call_bound(
    graph: &super::FunctionGraph,
    site: u64,
    entry: u64,
    reg: u32,
) -> Option<crate::jump_table::WinCeCall> {
    let instructions = || graph.blocks.iter().flat_map(|b| &b.instructions);
    let at = |pc| instructions().find(|i| i.address == pc);
    let read = |pc| word(at(pc)?);
    let jal = read(site)?;
    let slot = read(site + 4)?;
    if jal >> 26 != 3
        || ((site + 4) & 0xf0000000) | (u64::from(jal & 0x03ffffff) << 2) != entry
        || at(site)?.flow != super::MIPS_BEFORE_SLOT
        || at(site + 4)?.flow != super::MIPS_SLOT_END
    {
        return None;
    }
    let prev = read(site.checked_sub(4)?)?;
    let (setup, first, last) =
        if prev >> 16 == (0x2400 | reg) && (slot == 0 || (reg != 4 && slot == 0x24040000)) {
            let value = prev as i16 as u32;
            (site - 4, value, value)
        } else {
            let setup = site.checked_sub(12)?;
            let cmp = read(setup)?;
            let src = cmp >> 21 & 31;
            let flag = cmp >> 16 & 31;
            let n = cmp & 65535;
            // SLTIU flag,src,n / BEQZ flag,skip / NOP or SW / JAL / NOP or OR.
            // JAL overwrites ra before the slot reads its operands.
            if cmp >> 26 != 11
                || flag == 0
                || src == flag
                || matches!(src, 0 | 31)
                || !(1..=128).contains(&n)
                || read(site - 8)? != (0x10000005 | flag << 21)
                || (prev != 0 && prev >> 26 != 43)
                || !(slot == (src << 21 | reg << 11 | 0x25) || (slot == 0 && src == reg))
            {
                return None;
            }
            (setup, 0, n - 1)
        };
    if at(setup)?.flow != "next" {
        return None;
    }
    for pc in (setup + 4..=site + 4).step_by(4) {
        if graph.entry == pc
            || !at(pc - 4)?.successors.contains(&pc)
            || instructions().any(|i| i.address != pc - 4 && i.successors.contains(&pc))
        {
            return None;
        }
    }
    Some(crate::jump_table::WinCeCall {
        caller: graph.entry,
        site,
        setup,
        first,
        last,
    })
}

pub(super) fn prove_calls(
    image: &crate::image::Image,
    entry: u64,
    limits: super::Limits,
    calls: &[(u64, u64)],
    table: &mut JumpTableEvidence,
) -> anyhow::Result<()> {
    use anyhow::{Context, ensure};
    use std::collections::BTreeSet;
    ensure!(
        table.guard_address == entry
            && table.default_address.is_none()
            && table.assumptions.len() == 1
            && table.encoding.starts_with("wince_mips_caller_rel"),
        "expected entry dispatch"
    );
    let reg = table
        .selector
        .strip_prefix("mips32_r")
        .context("missing selector")?
        .parse::<u32>()?;
    let mut groups = BTreeMap::<_, Vec<_>>::new();
    let mut seen = BTreeSet::new();
    for &(caller, site) in calls {
        ensure!(seen.insert(site), "duplicate call at 0x{site:x}");
        groups.entry(caller).or_default().push(site);
    }
    let mut proofs = Vec::new();
    let mut covered = BTreeSet::new();
    for (caller, sites) in groups {
        let graph = super::analyze_function(image, caller, limits)?;
        // Unresolved returning calls have explicit continuations. Reject
        // missing local edges, truncation and speculative dispatches.
        ensure!(
            graph.status == super::AnalysisStatus::Complete
                || (!graph.warnings.is_empty()
                    && graph
                        .warnings
                        .iter()
                        .all(|w| w.starts_with("unresolved indirect call at "))),
            "incomplete caller CFG at 0x{caller:x}"
        );
        for site in sites {
            let proof = call_bound(&graph, site, entry, reg)
                .with_context(|| format!("unproved index at 0x{site:x} in 0x{caller:x}"))?;
            ensure!(
                (proof.last as usize) < table.entries.len(),
                "out of range at 0x{site:x}"
            );
            covered.extend(proof.first..=proof.last);
            proofs.push(proof);
        }
    }
    ensure!(
        covered.len() == table.entries.len(),
        "caller domains do not cover the table"
    );
    table.selector_proof = Some(crate::jump_table::SelectorProof::WinCeCalls { calls: proofs });
    table.assumptions.pop();
    Ok(())
}
