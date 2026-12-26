//! Emulator memory: regions with exact bounds over 4 KiB pages created on
//! first touch. Image pages are filled from the stored input with the
//! loader's effects (relocations, rebases, import slots) applied; every other
//! region starts zeroed.
//!
//! Host memory is bounded by the pages a run keeps, not by the bytes it
//! writes: a region of any declared size costs nothing until a page of it is
//! touched, pages the run did not change can be dropped and read again, and
//! a write that would keep more pages than the run's bound stops the run
//! ([`MemoryError::ResidentLimit`]).

use std::collections::{BTreeMap, HashMap};
use std::time::Instant;

use crate::image::Image;

pub(crate) const PAGE: u64 = 4096;
const PAGE_WORDS: usize = (PAGE / 64) as usize;

/// Fixed places of the emulator's own regions. None may overlap the image.
pub(crate) const STACK_TOP: u64 = 0x7ff0_0000_0000;
pub(crate) const RETURN_SENTINEL: u64 = 0x7fff_fff0_0000;
pub(crate) const IMPORT_BASE: u64 = 0x7ffe_0000_0000;
pub(crate) const IMPORT_STRIDE: u64 = 16;
pub(crate) const MAX_IMPORTS: u64 = 65_536;
pub(crate) const BUFFER_BASE: u64 = 0x7fd0_0000_0000;
pub(crate) const BUFFER_SPACING: u64 = 0x100_0000;
pub(crate) const HEAP_BASE: u64 = 0x7fc0_0000_0000;
pub(crate) const THREAD_BASE: u64 = 0x7fb0_0000_0000;
pub(crate) const THREAD_BYTES: u64 = 0x1_0000;
pub(crate) const PEB_BASE: u64 = 0x7fb0_0001_0000;
pub(crate) const PEB_BYTES: u64 = 0x1000;
/// Pages read from the image that one run keeps (64 MiB), when the run's
/// resident bound is not smaller.
const MAX_CLEAN_PAGES: usize = 16_384;
/// Host bytes one kept page holds: its data and its written-byte bitmap.
pub(crate) const PAGE_HOST_BYTES: u64 = PAGE + PAGE / 8;
/// Evaluator accesses between two looks at the clock.
const DEADLINE_STRIDE: u32 = 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum RegionKind {
    Image { name: String, executable: bool },
    Stack,
    Buffer { argument: usize },
    Heap { block: usize },
    Thread,
    Peb,
    Imports,
    Patch,
}

impl RegionKind {
    pub(crate) fn label(&self) -> String {
        match self {
            Self::Image { name, executable } => {
                if *executable {
                    format!("image {name} (code)")
                } else {
                    format!("image {name}")
                }
            }
            Self::Stack => "stack".to_owned(),
            Self::Buffer { argument } => format!("buffer arg:{argument}"),
            Self::Heap { block } => format!("heap block {block}"),
            Self::Thread => "thread block".to_owned(),
            Self::Peb => "process block".to_owned(),
            Self::Imports => "synthetic imports".to_owned(),
            Self::Patch => "patch".to_owned(),
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct Region {
    pub start: u64,
    pub end: u64,
    pub writable: bool,
    pub kind: RegionKind,
    /// A freed heap block: every access faults.
    pub freed: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Access {
    Read,
    Write,
    Execute,
}

impl Access {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Read => "read",
            Self::Write => "write",
            Self::Execute => "execute",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum MemoryError {
    Fault {
        address: u64,
        access: Access,
        why: &'static str,
    },
    /// More distinct bytes were written than the run allows.
    WriteLimit,
    /// The write needs one more kept page than the run allows.
    ResidentLimit,
    /// The run's wall-clock deadline passed. Not a property of the code:
    /// the same run may stop elsewhere, or not at all, another time.
    Deadline,
    ImageRead {
        address: u64,
        message: String,
    },
}

struct Page {
    data: Box<[u8; PAGE as usize]>,
    /// One bit per byte written by the run (or a patch).
    written: Box<[u64; PAGE_WORDS]>,
    dirty: bool,
}

/// A synthetic import: a 16-byte readable cell that names one import.
#[derive(Debug, Clone, Default)]
pub(crate) struct Imports {
    pub names: Vec<String>,
    by_name: HashMap<String, usize>,
}

impl Imports {
    pub(crate) fn address_for(&mut self, name: &str) -> Option<u64> {
        if let Some(&index) = self.by_name.get(name) {
            return Some(IMPORT_BASE + index as u64 * IMPORT_STRIDE);
        }
        if self.names.len() as u64 >= MAX_IMPORTS {
            return None;
        }
        let index = self.names.len();
        self.names.push(name.to_owned());
        self.by_name.insert(name.to_owned(), index);
        Some(IMPORT_BASE + index as u64 * IMPORT_STRIDE)
    }

    pub(crate) fn name_at(&self, address: u64) -> Option<&str> {
        let offset = address.checked_sub(IMPORT_BASE)?;
        if offset % IMPORT_STRIDE != 0 {
            return None;
        }
        self.names
            .get(usize::try_from(offset / IMPORT_STRIDE).ok()?)
            .map(String::as_str)
    }
}

/// Where image pages come from, and what the loader writes into them.
pub(crate) struct Loader<'a> {
    pub image: Option<&'a Image>,
    /// Readable image segments: start, end of file backing, end.
    segments: Vec<(u64, u64, u64)>,
    /// Non-overlapping read-only dyld shared-cache backing ranges outside the
    /// selected image's own segments (for cross-subcache GOT/data reads).
    cache_segments: Vec<(u64, u64)>,
    /// Slot to the value the loader writes there, and its width.
    fixups: BTreeMap<u64, (u64, u8)>,
    /// Names of import slots the image's tables give (PE IAT), checked on
    /// every aligned word of a loaded data page.
    slot_name: Option<&'a dyn Fn(u64) -> Option<String>>,
}

impl<'a> Loader<'a> {
    pub(crate) fn new(image: Option<&'a Image>) -> Self {
        Self {
            image,
            segments: Vec::new(),
            cache_segments: Vec::new(),
            fixups: BTreeMap::new(),
            slot_name: None,
        }
    }

    pub(crate) fn with_slot_names(mut self, names: &'a dyn Fn(u64) -> Option<String>) -> Self {
        self.slot_name = Some(names);
        self
    }

    pub(crate) fn add_fixup(&mut self, slot: u64, value: u64, width: u8) {
        self.fixups.insert(slot, (value, width));
    }
}

pub(crate) struct Memory<'a> {
    regions: Vec<Region>,
    pages: super::eval::AddressMap<u64, Page>,
    clean_pages: usize,
    pub loader: Loader<'a>,
    pub imports: Imports,
    pub written_bytes: u64,
    pub written_limit: u64,
    /// Most pages kept at once (changed pages cannot be dropped).
    resident_limit: usize,
    /// Most pages that were kept at once.
    pub resident_peak: usize,
    /// Steps charged to the run's instruction budget for work done on this
    /// memory outside instruction evaluation (the built-in stubs).
    pub charged_steps: u64,
    deadline: Option<Instant>,
    ticks: u32,
    last: std::cell::Cell<usize>,
}

fn region_order(regions: &mut [Region]) {
    regions.sort_by_key(|region| region.start);
}

impl<'a> Memory<'a> {
    /// `resident_limit` is in host bytes ([`PAGE_HOST_BYTES`] a page).
    pub(crate) fn new(loader: Loader<'a>, written_limit: u64, resident_limit: u64) -> Self {
        Self {
            regions: Vec::new(),
            pages: super::eval::AddressMap::default(),
            clean_pages: 0,
            loader,
            imports: Imports::default(),
            written_bytes: 0,
            written_limit,
            resident_limit: usize::try_from(resident_limit / PAGE_HOST_BYTES)
                .unwrap_or(usize::MAX)
                .max(1),
            resident_peak: 0,
            charged_steps: 0,
            deadline: None,
            ticks: 0,
            last: std::cell::Cell::new(0),
        }
    }

    /// Host bytes the run's bound on kept pages stands for.
    pub(crate) fn resident_limit_bytes(&self) -> u64 {
        (self.resident_limit as u64).saturating_mul(PAGE_HOST_BYTES)
    }

    /// Pages kept now.
    pub(crate) fn resident_pages(&self) -> usize {
        self.pages.len()
    }

    /// Stop evaluation with [`MemoryError::Deadline`] once `deadline` has
    /// passed; `None` disarms it (reads for the report never time out).
    pub(crate) fn set_deadline(&mut self, deadline: Option<Instant>) {
        self.deadline = deadline;
    }

    /// Whether the deadline has passed (reads the clock).
    pub(crate) fn deadline_passed(&self) -> bool {
        self.deadline
            .is_some_and(|deadline| Instant::now() >= deadline)
    }

    /// One evaluator access: every [`DEADLINE_STRIDE`]th looks at the clock,
    /// so an instruction that repeats is bounded in time as well as in steps.
    fn tick(&mut self) -> Result<(), MemoryError> {
        self.ticks = self.ticks.wrapping_add(1);
        if self.ticks % DEADLINE_STRIDE == 0 && self.deadline_passed() {
            return Err(MemoryError::Deadline);
        }
        Ok(())
    }

    /// Add a region. Fails when it overlaps one already mapped.
    pub(crate) fn map(&mut self, region: Region) -> Result<(), String> {
        if region.start >= region.end {
            return Err(format!("empty region at 0x{:x}", region.start));
        }
        let position = self
            .regions
            .partition_point(|other| other.start < region.start);
        let neighbours = position.saturating_sub(1)..(position + 1).min(self.regions.len());
        if let Some(other) = self.regions[neighbours]
            .iter()
            .find(|other| other.start < region.end && region.start < other.end)
        {
            return Err(format!(
                "0x{:x}..0x{:x} ({}) overlaps 0x{:x}..0x{:x} ({})",
                region.start,
                region.end,
                region.kind.label(),
                other.start,
                other.end,
                other.kind.label()
            ));
        }
        self.regions.insert(position, region);
        self.last.set(0);
        Ok(())
    }

    /// Map the image's readable segments. Overlapping segments keep the
    /// first one's bytes; the overlap is trimmed from the later one.
    pub(crate) fn map_image(&mut self) {
        let Some(image) = self.loader.image else {
            return;
        };
        let mut segments: Vec<&crate::image::Segment> = image
            .info
            .segments
            .iter()
            .filter(|segment| segment.readable && segment.memory_size > 0)
            .collect();
        segments.sort_by_key(|segment| segment.address);
        for segment in segments {
            let mut start = segment.address;
            let end = segment.address.saturating_add(segment.memory_size);
            if let Some(previous) = self.regions.last()
                && previous.end > start
            {
                start = previous.end;
            }
            if start >= end {
                continue;
            }
            let backed = segment
                .address
                .saturating_add(segment.file_size.min(segment.memory_size));
            self.loader.segments.push((start, backed.max(start), end));
            self.regions.push(Region {
                start,
                end,
                writable: segment.writable || segment.executable,
                kind: RegionKind::Image {
                    name: segment.name.clone().unwrap_or_else(|| "segment".to_owned()),
                    executable: segment.executable,
                },
                freed: false,
            });
        }
        // For dyld shared-cache views, expose non-overlapping readable cache
        // mappings read-only so cross-subcache GOT/data reads (such as
        // `__stack_chk_guard`) succeed without widening executable code bounds.
        if let Some(view) = image.dyld_cache_view() {
            let mut mappings: Vec<(u64, u64)> = view
                .files
                .mappings
                .iter()
                .filter(|m| m.size > 0 && m.initial_protection & 1 != 0)
                .filter_map(|m| {
                    let end = m.address.checked_add(m.size)?;
                    (end <= THREAD_BASE).then_some((m.address, end))
                })
                .collect();
            mappings.sort_unstable();
            region_order(&mut self.regions);
            let existing: Vec<(u64, u64)> = self.regions.iter().map(|r| (r.start, r.end)).collect();
            let mut last_cache_end = 0u64;
            for (mut start, end) in mappings {
                if start < last_cache_end {
                    start = last_cache_end;
                }
                if start >= end {
                    continue;
                }
                for &(ex_start, ex_end) in &existing {
                    if ex_end <= start {
                        continue;
                    }
                    if ex_start >= end {
                        break;
                    }
                    if start < ex_start {
                        self.loader.cache_segments.push((start, ex_start));
                        self.regions.push(Region {
                            start,
                            end: ex_start,
                            writable: false,
                            kind: RegionKind::Image {
                                name: "dyld_cache".to_owned(),
                                executable: false,
                            },
                            freed: false,
                        });
                    }
                    start = ex_end.max(start);
                    if start >= end {
                        break;
                    }
                }
                if start < end {
                    self.loader.cache_segments.push((start, end));
                    self.regions.push(Region {
                        start,
                        end,
                        writable: false,
                        kind: RegionKind::Image {
                            name: "dyld_cache".to_owned(),
                            executable: false,
                        },
                        freed: false,
                    });
                }
                last_cache_end = last_cache_end.max(end);
            }
        }
        region_order(&mut self.regions);
    }

    pub(crate) fn region_at(&self, address: u64) -> Option<&Region> {
        let last = self.last.get();
        if let Some(region) = self.regions.get(last)
            && region.start <= address
            && address < region.end
        {
            return Some(region);
        }
        let index = self.regions.partition_point(|region| region.end <= address);
        let region = self.regions.get(index)?;
        (region.start <= address).then(|| {
            self.last.set(index);
            region
        })
    }

    pub(crate) fn region_at_mut(&mut self, address: u64) -> Option<&mut Region> {
        let index = self.regions.partition_point(|region| region.end <= address);
        self.regions
            .get_mut(index)
            .filter(|region| region.start <= address)
    }

    /// Whether `length` bytes at `address` may be accessed.
    pub(crate) fn check(
        &self,
        address: u64,
        length: u64,
        access: Access,
    ) -> Result<(), MemoryError> {
        if length == 0 {
            return Ok(());
        }
        let Some(end) = address.checked_add(length) else {
            return Err(MemoryError::Fault {
                address,
                access,
                why: "the access wraps the address space",
            });
        };
        let mut at = address;
        while at < end {
            let Some(region) = self.region_at(at) else {
                return Err(MemoryError::Fault {
                    address: at,
                    access,
                    why: "no region is mapped there",
                });
            };
            if region.freed {
                return Err(MemoryError::Fault {
                    address: at,
                    access,
                    why: "the heap block was freed",
                });
            }
            match access {
                Access::Write if !region.writable => {
                    return Err(MemoryError::Fault {
                        address: at,
                        access,
                        why: "the region is read-only",
                    });
                }
                Access::Execute
                    if !matches!(
                        region.kind,
                        RegionKind::Image {
                            executable: true,
                            ..
                        }
                    ) =>
                {
                    return Err(MemoryError::Fault {
                        address: at,
                        access,
                        why: "the region is not executable image code",
                    });
                }
                _ => {}
            }
            at = region.end;
        }
        Ok(())
    }

    /// The kept page `number`, created on first touch. A `budgeted` touch
    /// fails when every kept page is changed and the bound is reached;
    /// initial contents are not budgeted (requests bound them).
    fn page(&mut self, number: u64, budgeted: bool) -> Result<&mut Page, MemoryError> {
        if !self.pages.contains_key(&number) {
            if self.clean_pages > 0
                && (self.clean_pages >= MAX_CLEAN_PAGES || self.pages.len() >= self.resident_limit)
            {
                // Clean pages can be read again; drop them all.
                self.pages.retain(|_, page| page.dirty);
                self.clean_pages = 0;
            }
            if budgeted && self.pages.len() >= self.resident_limit {
                return Err(MemoryError::ResidentLimit);
            }
            let data = self.fill(number)?;
            self.clean_pages += 1;
            self.resident_peak = self.resident_peak.max(self.pages.len() + 1);
            self.pages.insert(
                number,
                Page {
                    data,
                    written: Box::new([0; PAGE_WORDS]),
                    dirty: false,
                },
            );
        }
        Ok(self.pages.get_mut(&number).expect("page was just inserted"))
    }

    /// The bytes of one page before the run touched it.
    fn fill(&mut self, number: u64) -> Result<Box<[u8; PAGE as usize]>, MemoryError> {
        let mut data = Box::new([0_u8; PAGE as usize]);
        let start = number * PAGE;
        let end = start.saturating_add(PAGE);
        let Some(image) = self.loader.image else {
            return Ok(data);
        };
        for &(segment, backed, _) in &self.loader.segments {
            let from = segment.max(start);
            let to = backed.min(end);
            if from >= to {
                continue;
            }
            let read = image
                .read_mapped_bytes(from, (to - from) as usize)
                .map_err(|error| MemoryError::ImageRead {
                    address: from,
                    message: format!("{error:#}"),
                })?;
            let offset = (from - start) as usize;
            data[offset..offset + read.bytes.len()].copy_from_slice(&read.bytes);
        }
        if !self.loader.cache_segments.is_empty()
            && let Some(view) = image.dyld_cache_view()
        {
            for &(seg_start, seg_end) in &self.loader.cache_segments {
                let from = seg_start.max(start);
                let to = seg_end.min(end);
                if from >= to {
                    continue;
                }
                let offset = (from - start) as usize;
                let len = (to - from) as usize;
                let slice = &mut data[offset..offset + len];
                view.files
                    .read_vm(from, slice)
                    .map_err(|error| MemoryError::ImageRead {
                        address: from,
                        message: format!("{error:#}"),
                    })?;
                view.fix_data(from, slice)
                    .map_err(|error| MemoryError::ImageRead {
                        address: from,
                        message: format!("{error:#}"),
                    })?;
            }
        }
        for (&slot, &(value, width)) in self.loader.fixups.range(start..end) {
            let offset = (slot - start) as usize;
            let bytes = value.to_le_bytes();
            let width = usize::from(width).min(PAGE as usize - offset);
            data[offset..offset + width].copy_from_slice(&bytes[..width]);
        }
        if let Some(slot_name) = self.loader.slot_name {
            let data_page = self.regions.iter().any(|region| {
                region.start < end
                    && start < region.end
                    && matches!(
                        region.kind,
                        RegionKind::Image {
                            executable: false,
                            ..
                        }
                    )
            });
            if data_page {
                for offset in (0..PAGE).step_by(8) {
                    let slot = start + offset;
                    if self.loader.fixups.contains_key(&slot) {
                        continue;
                    }
                    if let Some(name) = slot_name(slot)
                        && let Some(address) = self.imports.address_for(&name)
                    {
                        let offset = offset as usize;
                        data[offset..offset + 8].copy_from_slice(&address.to_le_bytes());
                    }
                }
            }
        }
        Ok(data)
    }

    /// `address + done`, or a fault when that wraps the address space.
    fn offset(address: u64, done: usize, access: Access) -> Result<u64, MemoryError> {
        address.checked_add(done as u64).ok_or(MemoryError::Fault {
            address,
            access,
            why: "the access wraps the address space",
        })
    }

    /// Read bytes without permission checks beyond mapping (used by the
    /// evaluator after `check`).
    fn raw_read(&mut self, address: u64, buffer: &mut [u8]) -> Result<(), MemoryError> {
        let mut done = 0;
        while done < buffer.len() {
            let at = Self::offset(address, done, Access::Read)?;
            let number = at / PAGE;
            let offset = (at % PAGE) as usize;
            let take = (PAGE as usize - offset).min(buffer.len() - done);
            if let Some(page) = self.pages.get(&number) {
                buffer[done..done + take].copy_from_slice(&page.data[offset..offset + take]);
            } else if self
                .region_at(at)
                .is_some_and(|region| matches!(region.kind, RegionKind::Image { .. }))
            {
                match self.page(number, true) {
                    Ok(page) => {
                        buffer[done..done + take]
                            .copy_from_slice(&page.data[offset..offset + take]);
                    }
                    // Every kept page is changed: read without keeping.
                    Err(MemoryError::ResidentLimit) => {
                        let data = self.fill(number)?;
                        buffer[done..done + take].copy_from_slice(&data[offset..offset + take]);
                    }
                    Err(error) => return Err(error),
                }
            } else {
                buffer[done..done + take].fill(0);
            }
            done += take;
        }
        Ok(())
    }

    pub(crate) fn read(
        &mut self,
        address: u64,
        buffer: &mut [u8],
        access: Access,
    ) -> Result<(), MemoryError> {
        self.check(address, buffer.len() as u64, access)?;
        self.raw_read(address, buffer)
    }

    /// Read up to `limit` bytes for display: stops at the first unmapped or
    /// freed byte. Never fails.
    pub(crate) fn peek(&mut self, address: u64, limit: usize) -> Vec<u8> {
        let mut bytes = Vec::new();
        let mut at = address;
        while bytes.len() < limit {
            let Some(region) = self.region_at(at) else {
                break;
            };
            if region.freed {
                break;
            }
            let take = (region.end - at).min((limit - bytes.len()) as u64) as usize;
            let mut chunk = vec![0; take];
            if self.raw_read(at, &mut chunk).is_err() {
                break;
            }
            bytes.extend_from_slice(&chunk);
            at += take as u64;
        }
        bytes
    }

    pub(crate) fn read_u64(&mut self, address: u64) -> Result<u64, MemoryError> {
        let mut bytes = [0; 8];
        self.read(address, &mut bytes, Access::Read)?;
        Ok(u64::from_le_bytes(bytes))
    }

    pub(crate) fn read_value(&mut self, address: u64, bits: u16) -> Result<u128, MemoryError> {
        self.tick()?;
        let length = usize::from(bits.div_ceil(8)).min(16);
        let mut bytes = [0_u8; 16];
        self.read(address, &mut bytes[..length], Access::Read)?;
        Ok(u128::from_le_bytes(bytes))
    }

    /// Write bytes after checking every byte may be written. Bytes written
    /// count toward the limit once each.
    pub(crate) fn write(&mut self, address: u64, bytes: &[u8]) -> Result<(), MemoryError> {
        self.check(address, bytes.len() as u64, Access::Write)?;
        self.raw_write(address, bytes)
    }

    fn raw_write(&mut self, address: u64, bytes: &[u8]) -> Result<(), MemoryError> {
        let mut done = 0;
        let mut fresh = 0_u64;
        let mut cleaned = 0;
        let mut failed = None;
        while done < bytes.len() {
            let at = match Self::offset(address, done, Access::Write) {
                Ok(at) => at,
                Err(error) => {
                    failed = Some(error);
                    break;
                }
            };
            let number = at / PAGE;
            let offset = (at % PAGE) as usize;
            let take = (PAGE as usize - offset).min(bytes.len() - done);
            let page = match self.page(number, true) {
                Ok(page) => page,
                Err(error) => {
                    failed = Some(error);
                    break;
                }
            };
            if !page.dirty {
                page.dirty = true;
                cleaned += 1;
            }
            page.data[offset..offset + take].copy_from_slice(&bytes[done..done + take]);
            for index in offset..offset + take {
                let (word, bit) = (index / 64, index % 64);
                if page.written[word] & (1 << bit) == 0 {
                    page.written[word] |= 1 << bit;
                    fresh += 1;
                }
            }
            done += take;
        }
        self.clean_pages = self.clean_pages.saturating_sub(cleaned);
        self.written_bytes += fresh;
        if let Some(error) = failed {
            return Err(error);
        }
        if self.written_bytes > self.written_limit {
            return Err(MemoryError::WriteLimit);
        }
        Ok(())
    }

    /// Initial contents (argument buffers, patches, the entry stack): kept
    /// like written bytes but not reported as written by the run.
    pub(crate) fn init(&mut self, address: u64, bytes: &[u8]) {
        let mut done = 0;
        while done < bytes.len() {
            // Callers place initial contents inside mapped regions; bytes
            // that would wrap the address space are dropped, never a panic.
            let Ok(at) = Self::offset(address, done, Access::Write) else {
                break;
            };
            let number = at / PAGE;
            let offset = (at % PAGE) as usize;
            let take = (PAGE as usize - offset).min(bytes.len() - done);
            if self.page(number, false).is_err() {
                // The image bytes could not be read: start from zeroes.
                self.clean_pages += 1;
                self.resident_peak = self.resident_peak.max(self.pages.len() + 1);
                self.pages.insert(
                    number,
                    Page {
                        data: Box::new([0; PAGE as usize]),
                        written: Box::new([0; PAGE_WORDS]),
                        dirty: false,
                    },
                );
            }
            let page = self.pages.get_mut(&number).expect("page was just inserted");
            if !page.dirty {
                self.clean_pages = self.clean_pages.saturating_sub(1);
            }
            page.dirty = true;
            page.data[offset..offset + take].copy_from_slice(&bytes[done..done + take]);
            done += take;
        }
    }

    pub(crate) fn write_value(
        &mut self,
        address: u64,
        bits: u16,
        value: u128,
    ) -> Result<(), MemoryError> {
        self.tick()?;
        let length = usize::from(bits.div_ceil(8)).min(16);
        self.write(address, &value.to_le_bytes()[..length])
    }

    /// Whether any byte of the range was written by the run.
    pub(crate) fn was_written(&self, address: u64, length: u64) -> bool {
        (0..length).any(|index| {
            let at = address.wrapping_add(index);
            self.pages.get(&(at / PAGE)).is_some_and(|page| {
                let offset = (at % PAGE) as usize;
                page.written[offset / 64] & (1 << (offset % 64)) != 0
            })
        })
    }

    /// Every run of written bytes, ascending, with its final contents cut
    /// at region boundaries: `(address, bytes)`. At most `max_ranges` ranges
    /// and `max_bytes` bytes of each are returned; the count of all ranges
    /// and bytes is returned too.
    pub(crate) fn written_ranges(&self) -> Vec<(u64, u64)> {
        let mut numbers: Vec<u64> = self
            .pages
            .iter()
            .filter(|(_, page)| page.dirty)
            .map(|(number, _)| *number)
            .collect();
        numbers.sort_unstable();
        let mut ranges: Vec<(u64, u64)> = Vec::new();
        for number in numbers {
            let page = &self.pages[&number];
            for index in 0..PAGE as usize {
                if page.written[index / 64] & (1 << (index % 64)) == 0 {
                    continue;
                }
                let at = number * PAGE + index as u64;
                match ranges.last_mut() {
                    Some((start, length))
                        if *start + *length == at
                            && self.region_at(*start).map(|r| r.start)
                                == self.region_at(at).map(|r| r.start) =>
                    {
                        *length += 1;
                    }
                    _ => ranges.push((at, 1)),
                }
            }
        }
        ranges
    }

    /// Final bytes of a range the run wrote (no permission check).
    pub(crate) fn final_bytes(&mut self, address: u64, length: usize) -> Vec<u8> {
        let mut bytes = vec![0; length];
        let _ = self.raw_read(address, &mut bytes);
        bytes
    }
}

#[cfg(test)]
mod tests;
