//! Bounded parsing of original MSVC x64 FH4 exception metadata.
//!
//! The caller identifies the language handler and authenticates the pointer to
//! FuncInfo4 and both address mappings. An unwind action is a metadata record,
//! and a catch continuation is a possible destination of the catch funclet.

use std::{
    cell::Cell,
    collections::{BTreeMap, BTreeSet},
    ops::Range,
};

use super::ScopeEvidence;

const MAX_TABLE_ROWS: usize = 512;
const MAX_TABLE_BYTES: u64 = 8 * 1024;
const MAX_READ_BYTES: u64 = 32 * 1024;
const MAX_TARGET_ROWS: usize = 128;
const MAX_PROTECTED_RANGES: usize = 128;
const MAX_WITNESS_BYTES: usize = 256;
const MAX_WITNESSES: usize = 64;
const NO_CONTINUATION: &str = "FH4 catch has no explicit continuation address";

type OriginalReader<'a, 'bytes> = &'a dyn Fn(u64, u64) -> Option<(u64, &'bytes [u8])>;
type Parsed<T> = Result<T, &'static str>;

#[derive(Debug)]
pub(crate) struct Fh4Data {
    pub function_info_address: u64,
    pub unwind_actions: Vec<UnwindAction>,
    pub catch_continuations: Vec<CatchContinuation>,
    /// Every catch funclet the try map names, with or without a recorded
    /// continuation address.
    pub catch_functions: Vec<u64>,
    /// Catch funclets with no normal return, proved from original code and
    /// an ordinary runtime import. Empty when this proof is disabled.
    pub rethrow_catches: Vec<u64>,
    /// Subset verified through a local CRT routine's noncontinuable raise.
    pub static_rethrow_catches: Vec<u64>,
    catches_without_continuations: BTreeMap<u64, bool>,
    pub witnesses: Vec<ScopeEvidence>,
    pub partial: Vec<&'static str>,
}

#[derive(Debug)]
pub(crate) struct UnwindAction {
    pub target: u64,
    pub evidence: ScopeEvidence,
    /// The record names an ordinary destructor the runtime calls with a
    /// frame-relative object, not a cleanup funclet.
    pub object_destructor: bool,
}

#[derive(Debug)]
pub(crate) struct CatchContinuation {
    pub target: u64,
    pub catch_function: u64,
    /// IP-to-state intervals whose states lie in this catch's try range.
    /// Empty if the metadata does not establish an owner-local interval.
    pub protected_ranges: Vec<Range<u64>>,
    pub evidence: ScopeEvidence,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum RethrowOrigin {
    Imported,
    Static,
}

impl Fh4Data {
    pub(super) fn prove_rethrows(
        &mut self,
        proof: impl Fn(u64) -> Option<(RethrowOrigin, Vec<ScopeEvidence>)>,
        owner_witness_budget: usize,
    ) {
        let catches = std::mem::take(&mut self.catches_without_continuations);
        if catches.is_empty() || catches.len() > MAX_TARGET_ROWS {
            return;
        }
        let mut remaining = owner_witness_budget
            .min(MAX_WITNESSES)
            .saturating_sub(self.witnesses.len());
        for (&catch, &protected) in &catches {
            if let Some((origin, witnesses)) = proof(catch)
                && !witnesses.is_empty()
                && witnesses.len() <= remaining
            {
                remaining -= witnesses.len();
                self.witnesses.extend(witnesses);
                self.rethrow_catches.push(catch);
                if origin == RethrowOrigin::Static {
                    self.static_rethrow_catches.push(catch);
                }
                if !protected {
                    self.note("FH4 rethrow catch has no verified protected state interval");
                }
            }
        }
        if self.rethrow_catches.len() == catches.len() {
            self.partial.retain(|reason| *reason != NO_CONTINUATION);
        }
    }

    fn note(&mut self, reason: &'static str) {
        if !self.partial.contains(&reason) {
            self.partial.push(reason);
        }
    }

    fn attach(&mut self, witnesses: Vec<ScopeEvidence>) -> bool {
        if witnesses.len() > MAX_WITNESSES - self.witnesses.len() {
            self.note("FH4 metadata exceeds its witness limit");
            return false;
        }
        self.witnesses.extend(witnesses);
        true
    }
}

/// Read a proven FuncInfo4 at an image-relative address. Both reader callbacks
/// accept RVAs, and `owner` and all reported code addresses are image VAs.
pub(super) fn parse<'bytes, 'code>(
    info_rva: u64,
    base: u64,
    owner: Range<u64>,
    read_metadata: impl Fn(u64, u64) -> Option<(u64, &'bytes [u8])>,
    read_code: impl Fn(u64, u64) -> Option<(u64, &'code [u8])>,
) -> Parsed<Fh4Data> {
    parse_with(info_rva, base, owner, read_metadata, read_code, false)
}

/// As [`parse`]. With `object_destructors` (the by-kind reader), unwind
/// records that name a destructor and a frame-relative object are reported
/// as actions instead of as an unsupported shape, and an unwind map of 128
/// rows or more, whose count takes two bytes, is read.
pub(super) fn parse_with<'bytes, 'code>(
    info_rva: u64,
    base: u64,
    owner: Range<u64>,
    read_metadata: impl Fn(u64, u64) -> Option<(u64, &'bytes [u8])>,
    read_code: impl Fn(u64, u64) -> Option<(u64, &'code [u8])>,
    object_destructors: bool,
) -> Parsed<Fh4Data> {
    if owner.start < base || owner.start >= owner.end || info_rva == 0 {
        return Err("invalid FH4 owner or FuncInfo address");
    }
    let budget = Cell::new(0);
    let cursor = |address| Cursor::new(&read_metadata, &budget, base, address);
    let mut info = cursor(info_rva);
    let header = info.byte()?;
    if header & 0x80 != 0 {
        return Err("unsupported FH4 FuncInfo header flags");
    }
    let is_catch = header & 1 != 0;
    let separated = header & 2 != 0;
    let has_bbt = header & 4 != 0;
    if has_bbt {
        info.uint()?;
    }
    let unwind = if header & 8 != 0 {
        Some(info.rva()?)
    } else {
        None
    };
    let tries = if header & 16 != 0 {
        Some(info.rva()?)
    } else {
        None
    };
    let ip = info.rva()?;
    if is_catch {
        info.uint()?;
    }
    let witnesses = info.witnesses()?;
    let mut out = Fh4Data {
        function_info_address: base
            .checked_add(info_rva)
            .ok_or("FH4 FuncInfo address overflow")?,
        unwind_actions: Vec::new(),
        catch_continuations: Vec::new(),
        catch_functions: Vec::new(),
        rethrow_catches: Vec::new(),
        static_rethrow_catches: Vec::new(),
        catches_without_continuations: BTreeMap::new(),
        witnesses,
        partial: Vec::new(),
    };
    if separated {
        out.note("FH4 separated IP-to-state maps are unsupported");
    }
    if has_bbt {
        out.note("FH4 basic block transformation semantics are unsupported");
    }

    let mut state_count = unwind.is_none().then_some(0);
    if let Some(map) = unwind {
        match parse_unwind(cursor(map), &read_code, object_destructors) {
            Ok(unwind) => {
                if out.attach(unwind.witnesses) {
                    state_count = Some(unwind.states);
                    out.unwind_actions = unwind.actions;
                    for reason in unwind.partial {
                        out.note(reason);
                    }
                }
            }
            Err(error) => out.note(error),
        }
    }

    let Some(tries) = tries else {
        return Ok(out);
    };
    let protected = match (separated, has_bbt, state_count) {
        (false, false, Some(states)) => match parse_ip(cursor(ip), &owner, states) {
            Ok((protected, witnesses)) => {
                if out.attach(witnesses) {
                    protected
                } else {
                    Vec::new()
                }
            }
            Err(error) => {
                out.note(error);
                Vec::new()
            }
        },
        _ => Vec::new(),
    };
    let blocks = match parse_try_map(cursor(tries), state_count) {
        Ok((blocks, witnesses)) => {
            if !out.attach(witnesses) {
                return Ok(out);
            }
            blocks
        }
        Err(error) => {
            out.note(error);
            return Ok(out);
        }
    };

    for block in blocks {
        let mut ranges: Vec<_> = protected
            .iter()
            .filter(|(state, _)| (block.low..=block.high).contains(state))
            .map(|(_, range)| range.clone())
            .take(MAX_PROTECTED_RANGES + 1)
            .collect();
        if ranges.len() > MAX_PROTECTED_RANGES {
            ranges.clear();
            out.note("FH4 protected ranges exceed their row limit");
        }
        let map = match parse_catch_map(cursor(block.handlers), &owner, &read_code) {
            Ok(map) => map,
            Err(error) => {
                out.note(error);
                continue;
            }
        };
        if !out.attach(map.witnesses) {
            continue;
        }
        for error in map.partial {
            out.note(error);
        }
        for catch in map.catches_without_continuations {
            if out.catches_without_continuations.len() > MAX_TARGET_ROWS {
                break;
            }
            out.catches_without_continuations
                .entry(catch)
                .and_modify(|verified| *verified &= !ranges.is_empty())
                .or_insert(!ranges.is_empty());
        }
        for function in map.functions {
            if !out.catch_functions.contains(&function)
                && out.catch_functions.len() < MAX_TARGET_ROWS
            {
                out.catch_functions.push(function);
            }
        }
        if !map.continuations.is_empty() && ranges.is_empty() {
            out.note("FH4 catch has no verified protected state interval");
        }
        for (target, catch_function, evidence) in map.continuations {
            if out.catch_continuations.len() == MAX_TARGET_ROWS {
                out.note("FH4 catch continuations exceed their row limit");
                return Ok(out);
            }
            out.catch_continuations.push(CatchContinuation {
                target,
                catch_function,
                protected_ranges: ranges.clone(),
                evidence,
            });
        }
    }
    Ok(out)
}

struct UnwindMap {
    states: u32,
    actions: Vec<UnwindAction>,
    witnesses: Vec<ScopeEvidence>,
    partial: BTreeSet<&'static str>,
}

fn parse_unwind(
    mut cursor: Cursor<'_, '_>,
    read_code: OriginalReader<'_, '_>,
    object_destructors: bool,
) -> Parsed<UnwindMap> {
    let count = cursor.count()?;
    // A row that leads to state -1 points back to the start of the map, the
    // first byte of its row count. The earlier reader took the byte before
    // the first row, which is the same byte only while the count fits one
    // byte (fewer than 128 rows), and keeps doing so for its stored sweeps.
    let sentinel = if object_destructors {
        cursor.start
    } else {
        cursor.position - 1
    };
    let mut origins = BTreeSet::from([sentinel]);
    let mut actions = Vec::new();
    let mut partial = BTreeSet::new();
    for _ in 0..count {
        let start = cursor.position;
        let packed = cursor.uint()?;
        let previous = start
            .checked_sub(u64::from(packed >> 2))
            .filter(|previous| origins.contains(previous))
            .ok_or("invalid FH4 unwind state backpointer")?;
        debug_assert!(previous < start);
        origins.insert(start);
        match packed & 3 {
            0 => {}
            1 | 2 => {
                let action = cursor.rva()?;
                cursor.uint()?; // Frame-relative object or pointer displacement.
                if !object_destructors {
                    partial.insert("FH4 object or pointer destructor actions are unsupported");
                } else if let Some(target) = code_address(cursor.base, action, read_code) {
                    if actions.len() == MAX_TARGET_ROWS {
                        partial.insert("FH4 inline cleanup actions exceed their row limit");
                    } else {
                        actions.push(UnwindAction {
                            target,
                            evidence: cursor.evidence(start, cursor.position)?,
                            object_destructor: true,
                        });
                    }
                } else {
                    partial.insert("FH4 destructor action has no original code mapping");
                }
            }
            3 => {
                let action = cursor.rva()?;
                let target = code_address(cursor.base, action, read_code);
                if let Some(target) = target {
                    if actions.len() == MAX_TARGET_ROWS {
                        partial.insert("FH4 inline cleanup actions exceed their row limit");
                    } else {
                        actions.push(UnwindAction {
                            target,
                            evidence: cursor.evidence(start, cursor.position)?,
                            object_destructor: false,
                        });
                    }
                } else {
                    partial.insert("FH4 inline cleanup action has no original code mapping");
                }
            }
            _ => unreachable!("the tag is two bits"),
        }
    }
    Ok(UnwindMap {
        states: count as u32,
        actions,
        witnesses: cursor.witnesses()?,
        partial,
    })
}

struct TryRow {
    low: u32,
    high: u32,
    handlers: u64,
}

fn parse_try_map(
    mut cursor: Cursor<'_, '_>,
    states: Option<u32>,
) -> Parsed<(Vec<TryRow>, Vec<ScopeEvidence>)> {
    let count = cursor.count()?;
    let mut rows = Vec::with_capacity(count);
    for _ in 0..count {
        let low = cursor.uint()?;
        let high = cursor.uint()?;
        let catch_high = cursor.uint()?;
        let handlers = cursor.rva()?;
        if low > high
            || high > catch_high
            || catch_high as usize >= MAX_TABLE_ROWS
            || states.is_some_and(|states| catch_high >= states)
        {
            return Err("invalid FH4 try-state range");
        }
        rows.push(TryRow {
            low,
            high,
            handlers,
        });
    }
    Ok((rows, cursor.witnesses()?))
}

type StateRanges = Vec<(u32, Range<u64>)>;

fn parse_ip(
    mut cursor: Cursor<'_, '_>,
    owner: &Range<u64>,
    states: u32,
) -> Parsed<(StateRanges, Vec<ScopeEvidence>)> {
    let count = cursor.count()?;
    let mut ranges = Vec::with_capacity(count);
    let mut start = owner.start;
    let mut encoded_state = 0_u32;
    for index in 0..count {
        let delta = u64::from(cursor.uint()?);
        let next_state = cursor.uint()?;
        let end = start
            .checked_add(delta)
            .ok_or("FH4 IP interval overflows")?;
        if (index != 0 && delta == 0) || end > owner.end || next_state > states {
            return Err("invalid FH4 IP-to-state interval");
        }
        if let Some(state) = encoded_state.checked_sub(1)
            && start < end
        {
            ranges.push((state, start..end));
        }
        start = end;
        encoded_state = next_state;
    }
    if let Some(state) = encoded_state.checked_sub(1)
        && start < owner.end
    {
        ranges.push((state, start..owner.end));
    }
    Ok((ranges, cursor.witnesses()?))
}

struct CatchMap {
    continuations: Vec<(u64, u64, ScopeEvidence)>,
    functions: Vec<u64>,
    catches_without_continuations: Vec<u64>,
    witnesses: Vec<ScopeEvidence>,
    partial: BTreeSet<&'static str>,
}

fn parse_catch_map(
    mut cursor: Cursor<'_, '_>,
    owner: &Range<u64>,
    read_code: OriginalReader<'_, '_>,
) -> Parsed<CatchMap> {
    let count = cursor.count()?;
    let mut continuations = Vec::new();
    let mut functions = Vec::new();
    let mut catches_without_continuations = Vec::new();
    let mut partial = BTreeSet::new();
    for _ in 0..count {
        let start = cursor.position;
        let flags = cursor.byte()?;
        let returns = (flags >> 4) & 3;
        if flags & 0xc0 != 0 || returns == 3 {
            return Err("unsupported FH4 catch-row flags");
        }
        if flags & 1 != 0 {
            cursor.uint()?; // Catch qualifiers.
        }
        if flags & 2 != 0 {
            cursor.rva()?; // TypeDescriptor RVA.
        }
        if flags & 4 != 0 {
            cursor.uint()?; // Catch object displacement.
        }
        let catch = cursor.rva()?;
        let catch = code_address(cursor.base, catch, read_code);
        let mut targets = Vec::with_capacity(usize::from(returns));
        for _ in 0..returns {
            let target_rva = if flags & 8 != 0 {
                cursor.rva()?
            } else {
                (owner.start - cursor.base)
                    .checked_add(u64::from(cursor.uint()?))
                    .ok_or("FH4 continuation offset overflows")?
            };
            let target = code_address(cursor.base, target_rva, read_code);
            if let Some(target) = target.filter(|target| owner.contains(target)) {
                targets.push(target);
            } else {
                partial.insert("FH4 catch continuation is outside its original owner code");
            }
        }
        let Some(catch) = catch else {
            partial.insert("FH4 catch funclet has no original code mapping");
            continue;
        };
        functions.push(catch);
        if returns == 0 {
            catches_without_continuations.push(catch);
            partial.insert(NO_CONTINUATION);
            continue;
        }
        for target in targets {
            if continuations.len() == MAX_TARGET_ROWS {
                partial.insert("FH4 catch continuations exceed their row limit");
            } else {
                continuations.push((target, catch, cursor.evidence(start, cursor.position)?));
            }
        }
    }
    Ok(CatchMap {
        continuations,
        functions,
        catches_without_continuations,
        witnesses: cursor.witnesses()?,
        partial,
    })
}

fn code_address<'bytes>(base: u64, rva: u64, read_code: OriginalReader<'_, 'bytes>) -> Option<u64> {
    if rva == 0 || read_code(rva, 1)?.1.len() != 1 {
        return None;
    }
    base.checked_add(rva)
}

struct Cursor<'a, 'bytes> {
    read: OriginalReader<'a, 'bytes>,
    budget: &'a Cell<u64>,
    base: u64,
    start: u64,
    position: u64,
    first_file_offset: Option<u64>,
}

impl<'a, 'bytes> Cursor<'a, 'bytes> {
    fn new(read: OriginalReader<'a, 'bytes>, budget: &'a Cell<u64>, base: u64, start: u64) -> Self {
        Self {
            read,
            budget,
            base,
            start,
            position: start,
            first_file_offset: None,
        }
    }

    fn checked_read(&self, rva: u64, size: u64) -> Parsed<(u64, &'bytes [u8])> {
        if rva == 0
            || rva < self.start
            || rva
                .checked_add(size)
                .is_none_or(|end| end - self.start > MAX_TABLE_BYTES)
        {
            return Err("invalid or oversized FH4 metadata span");
        }
        let work = self
            .budget
            .get()
            .checked_add(size)
            .filter(|work| *work <= MAX_READ_BYTES)
            .ok_or("FH4 metadata exceeds its read budget")?;
        self.budget.set(work);
        let (offset, bytes) =
            (self.read)(rva, size).ok_or("FH4 metadata lacks original file bytes")?;
        if bytes.len() as u64 != size
            || self
                .first_file_offset
                .is_some_and(|first| first.checked_add(rva - self.start) != Some(offset))
            || offset.checked_add(size).is_none()
        {
            return Err("FH4 metadata file mapping is discontinuous");
        }
        Ok((offset, bytes))
    }

    fn take(&mut self, size: u64) -> Parsed<&'bytes [u8]> {
        let (offset, bytes) = self.checked_read(self.position, size)?;
        if self.first_file_offset.is_none() {
            self.first_file_offset = Some(offset);
        }
        self.position += size;
        Ok(bytes)
    }

    fn byte(&mut self) -> Parsed<u8> {
        Ok(self.take(1)?[0])
    }

    fn rva(&mut self) -> Parsed<u64> {
        let word = i32::from_le_bytes(self.take(4)?.try_into().expect("checked four-byte span"));
        word.try_into()
            .map_err(|_| "negative FH4 image-relative address")
    }

    // MSVC encodes 1..4 bytes using a low marker with 0..3 one bits. The
    // 5-byte form carries a complete little-endian DWORD after its marker.
    fn uint(&mut self) -> Parsed<u32> {
        let first = self.byte()?;
        let trailing = (first & 0xf).trailing_ones();
        if trailing == 0 {
            return Ok(u32::from(first >> 1));
        }
        if trailing == 4 {
            return Ok(u32::from_le_bytes(
                self.take(4)?.try_into().expect("checked four-byte span"),
            ));
        }
        let mut raw = [first, 0, 0, 0];
        raw[1..=trailing as usize].copy_from_slice(self.take(u64::from(trailing))?);
        Ok(u32::from_le_bytes(raw) >> (trailing + 1))
    }

    fn count(&mut self) -> Parsed<usize> {
        let rows = self.uint()? as usize;
        (rows <= MAX_TABLE_ROWS)
            .then_some(rows)
            .ok_or("FH4 table exceeds its row limit")
    }

    fn evidence(&self, start: u64, end: u64) -> Parsed<ScopeEvidence> {
        let (file_offset, bytes) = self.checked_read(start, end - start)?;
        Ok(ScopeEvidence {
            address: self
                .base
                .checked_add(start)
                .ok_or("FH4 witness address overflow")?,
            file_offset,
            bytes: bytes.to_vec(),
        })
    }

    fn witnesses(&self) -> Parsed<Vec<ScopeEvidence>> {
        let (file_offset, bytes) = self.checked_read(self.start, self.position - self.start)?;
        let address = self
            .base
            .checked_add(self.start)
            .ok_or("FH4 witness address overflow")?;
        bytes
            .chunks(MAX_WITNESS_BYTES)
            .enumerate()
            .map(|(index, bytes)| {
                let offset = (index * MAX_WITNESS_BYTES) as u64;
                Ok(ScopeEvidence {
                    address: address
                        .checked_add(offset)
                        .ok_or("FH4 witness address overflow")?,
                    file_offset: file_offset + offset,
                    bytes: bytes.to_vec(),
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: u64 = 0x180000000;
    const OWNER: Range<u64> = BASE + 0x1000..BASE + 0x1080;
    const INFO: u64 = 0x300;
    const UNWIND: u64 = 0x380;
    const TRIES: u64 = 0x3c0;
    const HANDLERS: u64 = 0x3e0;
    const IP: u64 = 0x410;

    fn write(out: &mut [u8], at: u64, bytes: &[u8]) {
        out[at as usize..][..bytes.len()].copy_from_slice(bytes);
    }

    fn fixture() -> Vec<u8> {
        let mut out = vec![0; 0x500];
        let mut info = vec![0x18]; // Unwind and try maps.
        for rva in [UNWIND, TRIES, IP] {
            info.extend((rva as u32).to_le_bytes());
        }
        write(&mut out, INFO, &info);
        let u = [4, 14, 0x20, 0x11, 0, 0, 40];
        // Two states. State 0 has an inline action and ends at the -1
        // sentinel. State 1 moves back five bytes to state 0.
        write(&mut out, UNWIND, &u);
        let mut try_map = vec![2, 0, 0, 2];
        try_map.extend((HANDLERS as u32).to_le_bytes());
        write(&mut out, TRIES, &try_map);
        write(&mut out, IP, &[6, 0, 2, 0x40, 4, 0x20, 0]);

        let mut catch_map = vec![4, 0x18];
        catch_map.extend(0x1100_u32.to_le_bytes());
        catch_map.extend(0x1040_u32.to_le_bytes());
        catch_map.push(0x20);
        catch_map.extend(0x1110_u32.to_le_bytes());
        catch_map.extend([0xa0, 0xc0]); // Owner-relative offsets 0x50, 0x60.
        write(&mut out, HANDLERS, &catch_map);
        out
    }

    fn code(rva: u64, size: u64) -> Option<(u64, &'static [u8])> {
        ((0x1000..0x1180).contains(&rva) && size == 1).then_some((rva + 0x800, &[0xc3]))
    }

    fn original(bytes: &[u8], rva: u64, size: u64) -> Option<(u64, &[u8])> {
        let start = rva as usize;
        let end = start.checked_add(size as usize)?;
        Some((rva + 0x800, bytes.get(start..end)?))
    }

    fn check(bytes: &[u8]) -> Parsed<Fh4Data> {
        parse(
            INFO,
            BASE,
            OWNER,
            |rva, size| original(bytes, rva, size),
            code,
        )
    }

    #[test]
    fn clears_the_continuation_gap_only_with_witnesses_for_every_unencoded_catch() {
        let mut bytes = fixture();
        let mut catches = vec![4, 0];
        catches.extend(0x1100_u32.to_le_bytes());
        catches.push(0);
        catches.extend(0x1110_u32.to_le_bytes());
        write(&mut bytes, HANDLERS, &catches);
        let proof = |address| {
            (
                RethrowOrigin::Imported,
                vec![ScopeEvidence {
                    address,
                    file_offset: address - BASE + 0x800,
                    bytes: vec![0x90],
                }],
            )
        };
        let first = BASE + 0x1100;
        let second = BASE + 0x1110;
        let original = check(&bytes).unwrap();
        assert!(original.partial.contains(&NO_CONTINUATION));
        assert!(original.rethrow_catches.is_empty());
        assert!(original.catch_continuations.is_empty());

        let mut uncertain = check(&bytes).unwrap();
        uncertain.prove_rethrows(|address| (address == first).then(|| proof(address)), 64);
        assert_eq!(uncertain.rethrow_catches, [first]);
        assert!(uncertain.partial.contains(&NO_CONTINUATION));

        let mut bounded = check(&bytes).unwrap();
        bounded.prove_rethrows(|address| Some(proof(address)), original.witnesses.len() + 1);
        assert_eq!(bounded.rethrow_catches, [first]);
        assert!(bounded.partial.contains(&NO_CONTINUATION));

        let mut recovered = check(&bytes).unwrap();
        recovered.note("an independent metadata problem");
        recovered.prove_rethrows(|address| Some(proof(address)), 64);
        assert_eq!(recovered.rethrow_catches, [first, second]);
        assert_eq!(recovered.catch_functions, [first, second]);
        assert!(recovered.catch_continuations.is_empty());
        assert_eq!(recovered.partial, ["an independent metadata problem"]);
        assert_eq!(recovered.witnesses.len(), original.witnesses.len() + 2);
    }

    #[test]
    fn proves_inline_actions_absolute_and_relative_continuations_and_exact_bytes() {
        let bytes = fixture();
        let data = check(&bytes).unwrap();
        assert_eq!(data.function_info_address, BASE + INFO);
        assert!(data.partial.is_empty(), "{:?}", data.partial);
        let [action] = data.unwind_actions.as_slice() else {
            panic!("expected one action")
        };
        assert_eq!(action.target, BASE + 0x1120);
        assert_eq!(action.evidence.address, BASE + UNWIND + 1);
        assert_eq!(action.evidence.file_offset, 0x800 + UNWIND + 1);
        assert_eq!(action.evidence.bytes, [14, 0x20, 0x11, 0, 0]);
        assert_eq!(
            data.catch_continuations
                .iter()
                .map(|row| (row.target, row.catch_function))
                .collect::<Vec<_>>(),
            [
                (BASE + 0x1040, BASE + 0x1100),
                (BASE + 0x1050, BASE + 0x1110),
                (BASE + 0x1060, BASE + 0x1110),
            ]
        );
        for row in &data.catch_continuations {
            assert_eq!(row.protected_ranges, vec![BASE + 0x1000..BASE + 0x1020]);
            let at = (row.evidence.file_offset - 0x800) as usize;
            assert_eq!(row.evidence.bytes, bytes[at..][..row.evidence.bytes.len()]);
        }
        assert_eq!(data.witnesses.len(), 5);
        for witness in &data.witnesses {
            let offset = (witness.file_offset - 0x800) as usize;
            assert_eq!(witness.address, BASE + offset as u64);
            assert_eq!(witness.bytes, bytes[offset..][..witness.bytes.len()]);
        }
    }

    #[test]
    fn keeps_independent_cleanup_and_continuation_evidence_when_a_map_fails() {
        let mut bytes = fixture();
        // State 1's object destructor is well-formed, but has a different
        // calling convention from the state 0 frame action.
        write(&mut bytes, UNWIND + 6, &[42, 0x40, 0x11, 0, 0, 0x40]);
        let data = check(&bytes).unwrap();
        assert_eq!(data.unwind_actions.len(), 1);
        assert_eq!(data.catch_continuations.len(), 3);
        assert!(
            data.partial
                .contains(&"FH4 object or pointer destructor actions are unsupported")
        );

        let mut bytes = fixture();
        // Give the first catch a foreign continuation. A valid sibling stays.
        write(&mut bytes, HANDLERS + 6, &0x1130_u32.to_le_bytes());
        let data = check(&bytes).unwrap();
        assert_eq!(data.unwind_actions.len(), 1);
        assert_eq!(data.catch_continuations.len(), 2);
        assert!(
            data.partial
                .contains(&"FH4 catch continuation is outside its original owner code")
        );

        // A positive state beyond the unwind map provides no protected range.
        write(&mut bytes, IP + 2, &[6]);
        let data = check(&bytes).unwrap();
        assert_eq!(data.unwind_actions.len(), 1);
        assert_eq!(data.catch_continuations.len(), 2);
        assert!(
            data.catch_continuations
                .iter()
                .all(|row| row.protected_ranges.is_empty())
        );
        assert!(data.partial.contains(&"invalid FH4 IP-to-state interval"));

        let mut bytes = fixture();
        write(&mut bytes, HANDLERS + 1, &[0x38]); // Reserved continuation count.
        let data = check(&bytes).unwrap();
        assert_eq!(data.unwind_actions.len(), 1);
        assert!(data.catch_continuations.is_empty());
        assert!(data.partial.contains(&"unsupported FH4 catch-row flags"));

        let mut bytes = fixture();
        write(&mut bytes, UNWIND + 1, &[6]); // State backpointer to itself.
        let data = check(&bytes).unwrap();
        assert!(data.unwind_actions.is_empty());
        assert_eq!(data.catch_continuations.len(), 3);
        assert!(
            data.catch_continuations
                .iter()
                .all(|row| row.protected_ranges.is_empty())
        );
        assert!(
            data.partial
                .contains(&"invalid FH4 unwind state backpointer")
        );
    }

    #[test]
    fn bounds_compressed_integers_row_counts_and_original_file_mapping() {
        let bytes = [
            0xfe, 0x01, 0x02, 0x03, 0, 0x02, 0x07, 0, 0, 0x10, 0x0f, 0xff, 0xff, 0xff, 0xff,
        ];
        let read = |rva, size| original(&bytes, rva - 1, size);
        let budget = Cell::new(0);
        let mut cursor = Cursor::new(&read, &budget, BASE, 1);
        for n in [127, 128, 16384, 0x1000000, u32::MAX] {
            assert_eq!(cursor.uint().unwrap(), n);
        }
        assert!(cursor.uint().is_err());

        let mut bytes = fixture();
        write(&mut bytes, UNWIND, &[0x05, 8]); // A 513-row unwind count.
        let data = check(&bytes).unwrap();
        assert!(data.unwind_actions.is_empty());
        assert!(data.partial.contains(&"FH4 table exceeds its row limit"));

        let bytes = fixture();
        let data = parse(
            INFO,
            BASE,
            OWNER,
            |rva, size| {
                let (offset, mapped) = original(&bytes, rva, size)?;
                Some((offset + u64::from(rva == INFO + 1), mapped))
            },
            code,
        );
        assert!(matches!(
            data,
            Err("FH4 metadata file mapping is discontinuous")
        ));
    }

    fn actions(parsed: &Fh4Data) -> Vec<(u64, bool)> {
        parsed
            .unwind_actions
            .iter()
            .map(|action| (action.target - BASE, action.object_destructor))
            .collect()
    }

    #[test]
    fn synthetic_destructor_forms_and_their_catch_continuation_are_mapped() {
        use super::super::handler_fixtures::{
            SCOPE_ACTIONS, SCOPE_BEGIN, SCOPE_CATCH, SCOPE_CONTINUATION, SCOPE_DATA, SCOPE_END,
            SCOPE_INFO, scope_fh4,
        };

        let bytes = scope_fh4();
        let read = |rva: u64, len: u64| {
            let from = rva.checked_sub(SCOPE_DATA)?;
            Some((
                0x920 + from,
                bytes.get(from as usize..(from + len) as usize)?,
            ))
        };
        let read_code = |rva, size| {
            let known = SCOPE_ACTIONS.iter().any(|(target, _)| *target == rva)
                || [SCOPE_CATCH, SCOPE_CONTINUATION].contains(&rva);
            (known && size == 1).then_some((rva + 0x600, &[0xc3][..]))
        };
        let parse = |destructors| {
            parse_with(
                SCOPE_INFO,
                BASE,
                BASE + SCOPE_BEGIN..BASE + SCOPE_END,
                read,
                read_code,
                destructors,
            )
            .unwrap()
        };
        let parsed = parse(true);
        assert_eq!(parsed.function_info_address, BASE + SCOPE_INFO);
        assert_eq!(
            actions(&parsed),
            SCOPE_ACTIONS.map(|(rva, tag)| (rva, tag != 3))
        );
        assert_eq!(parsed.catch_functions, [BASE + SCOPE_CATCH]);
        let [continuation] = parsed.catch_continuations.as_slice() else {
            panic!("expected a single catch continuation");
        };
        assert_eq!(continuation.target, BASE + SCOPE_CONTINUATION);
        assert!(parsed.partial.is_empty(), "{:?}", parsed.partial);

        let earlier = parse(false);
        assert_eq!(actions(&earlier), [(SCOPE_ACTIONS[0].0, false)]);
        assert_eq!(
            earlier.partial,
            ["FH4 object or pointer destructor actions are unsupported"]
        );
    }

    #[test]
    fn a_synthetic_unwind_map_with_a_two_byte_row_count_is_read() {
        const ACTIONS: [(u32, u8); 11] = [
            (0x1100, 1),
            (0x1120, 2),
            (0x1140, 3),
            (0x1160, 1),
            (0x1180, 2),
            (0x11a0, 3),
            (0x1160, 1),
            (0x11c0, 2),
            (0x1120, 3),
            (0x1140, 1),
            (0x11e0, 2),
        ];
        let mut bytes = vec![0; 0x600];
        let mut info = vec![0x08]; // Unwind map with no try map.
        info.extend((UNWIND as u32).to_le_bytes());
        info.extend(0_u32.to_le_bytes()); // No IP-to-state map.
        write(&mut bytes, INFO, &info);

        let mut map = vec![0x09, 0x02]; // 130 rows; the two-byte count starts at the sentinel.
        let mut previous = 0;
        for index in 0..130 {
            let row_start = map.len();
            if let Some(&(rva, kind)) = ACTIONS.get(index) {
                let distance = (row_start - previous) as u8;
                map.push(((distance << 2) | kind) << 1);
                map.extend(rva.to_le_bytes());
                if kind != 3 {
                    map.push(0x20); // Frame displacement 0x10.
                }
            } else {
                map.push((row_start - previous) as u8 * 8);
            }
            previous = row_start;
        }
        write(&mut bytes, UNWIND, &map);
        let parse = |destructors| {
            parse_with(
                INFO,
                BASE,
                OWNER,
                |rva, size| original(&bytes, rva, size),
                |rva, size| {
                    (size == 1 && ACTIONS.iter().any(|(target, _)| u64::from(*target) == rva))
                        .then_some((rva + 0x800, &[0xc3][..]))
                },
                destructors,
            )
            .unwrap()
        };
        let parsed = parse(true);
        assert_eq!(
            actions(&parsed),
            ACTIONS.map(|(rva, tag)| (u64::from(rva), tag != 3))
        );
        assert!(parsed.partial.is_empty(), "{:?}", parsed.partial);
        let earlier = parse(false);
        assert!(earlier.unwind_actions.is_empty());
        assert_eq!(earlier.partial, ["invalid FH4 unwind state backpointer"]);
    }

    /// Hostile tables: every byte of a valid FuncInfo4, unwind map, try
    /// map, handler map and IP-to-state map replaced by every value, and
    /// maps that name themselves or each other. The reader must refuse or
    /// return a bounded result whose code addresses the caller mapped.
    #[test]
    fn hostile_tables_are_refused_or_bounded() {
        let bounded = |parsed: &Parsed<Fh4Data>| {
            let Ok(data) = parsed else {
                return;
            };
            assert!(data.unwind_actions.len() <= MAX_TABLE_ROWS);
            assert!(data.catch_continuations.len() <= MAX_TARGET_ROWS);
            assert!(data.catch_functions.len() <= MAX_TARGET_ROWS);
            assert!(data.witnesses.len() <= MAX_WITNESSES);
            assert!(
                data.witnesses
                    .iter()
                    .all(|piece| piece.bytes.len() <= MAX_WITNESS_BYTES)
            );
            for row in &data.catch_continuations {
                assert!(OWNER.contains(&row.target), "{:#x}", row.target);
                assert!(row.protected_ranges.len() <= MAX_PROTECTED_RANGES);
                for range in &row.protected_ranges {
                    assert!(
                        range.start < range.end
                            && OWNER.start <= range.start
                            && range.end <= OWNER.end,
                        "{range:?}"
                    );
                }
                // Code the caller's reader mapped.
                assert!((BASE + 0x1000..BASE + 0x1180).contains(&row.catch_function));
            }
            for action in &data.unwind_actions {
                assert!((BASE + 0x1000..BASE + 0x1180).contains(&action.target));
            }
            for function in &data.catch_functions {
                assert!((BASE + 0x1000..BASE + 0x1180).contains(function));
            }
        };
        let valid = fixture();
        let accepted = check(&valid);
        bounded(&accepted);
        assert!(!accepted.unwrap().catch_continuations.is_empty());

        let mut refused_or_partial = 0usize;
        for (start, length) in [(INFO, 13), (UNWIND, 8), (TRIES, 8), (HANDLERS, 20), (IP, 8)] {
            for offset in start..start + length {
                for value in 0..=u8::MAX {
                    let mut bytes = valid.clone();
                    bytes[offset as usize] = value;
                    let parsed = check(&bytes);
                    bounded(&parsed);
                    refused_or_partial += usize::from(
                        parsed
                            .as_ref()
                            .map_or(true, |data| !data.partial.is_empty()),
                    );
                }
            }
        }
        assert!(refused_or_partial > 0);

        // Each map address replaced by each other table, by itself, by the
        // FuncInfo, by the last mapped byte and by addresses past the end.
        for field in [INFO + 1, INFO + 5, INFO + 9, TRIES + 4] {
            for target in [
                0,
                1,
                INFO,
                UNWIND,
                TRIES,
                HANDLERS,
                IP,
                0x4ff,
                0x500,
                0x7fff_ffff,
                0xffff_ffff,
            ] {
                let mut bytes = valid.clone();
                write(&mut bytes, field, &(target as u32).to_le_bytes());
                bounded(&check(&bytes));
            }
        }

        // Tables of nothing but the largest compressed integers, and of
        // row counts with no rows behind them.
        for fill in [0xff, 0x0f, 0xfe, 0x7f, 0x80, 0x01] {
            for (start, length) in [(UNWIND, 0x40), (TRIES, 0x20), (HANDLERS, 0x30), (IP, 0xf0)] {
                let mut bytes = valid.clone();
                bytes[start as usize..(start + length) as usize].fill(fill);
                bounded(&check(&bytes));
            }
            let mut bytes = vec![fill; 0x500];
            write(&mut bytes, INFO, &valid[INFO as usize..INFO as usize + 13]);
            bounded(&check(&bytes));
        }

        // A reader that maps every address to the same bytes cannot make
        // the parser read without end: the read budget stops it.
        let page = [0x02_u8; 256];
        let parsed = parse(
            INFO,
            BASE,
            OWNER,
            |rva, size| {
                if (INFO..INFO + 13).contains(&rva) {
                    return original(&valid, rva, size);
                }
                Some((rva + 0x800, page.get(..size as usize)?))
            },
            code,
        );
        bounded(&parsed);
    }
}
