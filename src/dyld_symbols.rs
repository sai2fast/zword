//! Names for cache images: the image's own symbol table, the cache-local
//! symbols that the cache builder moved out of each image (in the main
//! cache or the `.symbols` file), and the export trie, including re-exports
//! and stub-and-resolver entries. Every name records the table it came from.
//!
//! Layouts follow Apple's [dyld cache format] (`dyld_cache_local_symbols_info`
//! and its 32- and 64-bit entries) and the [export trie] encoding.
//!
//! [dyld cache format]: https://github.com/apple-oss-distributions/dyld/blob/main/include/mach-o/dyld_cache_format.h
//! [export trie]: https://github.com/apple-oss-distributions/dyld/blob/main/common/MachOLayout.cpp

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    sync::{Arc, Mutex, OnceLock},
};

use anyhow::{Context, Result, ensure};
use serde::Serialize;

use crate::{
    dyld_macho::{self, ImageLayout, read_uleb},
    dyld_reader::{
        DyldFiles, H_LOCAL_SYMBOLS_OFFSET, H_LOCAL_SYMBOLS_SIZE, H_SYMBOL_FILE_UUID, le_u16,
        le_u32, le_u64,
    },
};

/// Symbol table entries read for one image.
pub const MAX_IMAGE_SYMBOLS: usize = 1 << 20;
/// Export trie bytes read for one image.
pub const MAX_TRIE_BYTES: u32 = 32 << 20;
/// Exports decoded from one trie.
pub const MAX_EXPORTS: usize = 1 << 20;
/// Longest export name followed (long Swift symbols in iOS 27 caches exceed 4 KiB).
const MAX_NAME_BYTES: usize = 16 * 1024;
/// Name bytes kept for one image (symbol table, cache-local symbols, export
/// names and imports together). A name may be 16 KiB and a million symbol
/// rows may all name the same string, so the row limit alone allowed
/// 16 GiB. Real images hold a few megabytes of names (about 100 bytes a
/// symbol for the heaviest Swift images); names past the budget are not
/// kept, and the image's symbols are marked incomplete with the reason.
pub const MAX_IMAGE_NAME_BYTES: usize = 128 << 20;
/// Names kept at one address per image. More than a few aliases at one
/// address do not occur; without a bound, rows that all carry one address
/// made the duplicate check quadratic.
pub const MAX_NAMES_PER_ADDRESS: usize = 64;
/// Bytes of export names one trie walk builds, as a multiple of the trie
/// and in all. A trie shares prefixes, so names add up to a few times its
/// size in real images (under 10 MB of names for the largest); a 16 KiB
/// edge above many terminals would otherwise build 16 KiB per export.
const TRIE_NAME_FACTOR: usize = 32;
const TRIE_NAME_BASE: usize = 1 << 20;
const MAX_TRIE_NAME_BYTES: usize = 256 << 20;
const MAX_LOCAL_ENTRIES: u32 = 1 << 21;
const MAX_CACHED_SYMBOLS: usize = 16;
const MAX_CACHED_LAYOUTS: usize = 4096;
const STRING_BLOCK: u64 = 64 * 1024;
const MAX_STRING_BLOCKS: usize = 64;

const N_STAB: u8 = 0xe0;
const N_TYPE: u8 = 0x0e;
const N_SECT: u8 = 0x0e;
const N_UNDF: u8 = 0x00;
const N_EXT: u8 = 0x01;

const EXPORT_SYMBOL_FLAGS_KIND_MASK: u64 = 0x03;
const EXPORT_SYMBOL_FLAGS_KIND_ABSOLUTE: u64 = 0x02;
const EXPORT_SYMBOL_FLAGS_KIND_THREAD_LOCAL: u64 = 0x01;
const EXPORT_SYMBOL_FLAGS_REEXPORT: u64 = 0x08;
const EXPORT_SYMBOL_FLAGS_STUB_AND_RESOLVER: u64 = 0x10;

/// Which table named an address.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum NameSource {
    /// The image's export trie.
    ExportTrie,
    /// The image's own `LC_SYMTAB`.
    ImageSymtab,
    /// `dyld_cache_local_symbols_info` in the main cache or `.symbols` file.
    CacheLocalSymbols,
    /// An Objective-C method list entry (`-[Class selector]`).
    ObjcMethod,
}

#[derive(Debug, Clone, Serialize)]
pub struct NamedAddress {
    pub address: u64,
    pub name: String,
    pub source: NameSource,
    /// External (N_EXT or exported) rather than local.
    pub external: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ExportKind {
    Regular {
        address: u64,
    },
    ThreadLocal {
        address: u64,
    },
    Absolute {
        value: u64,
    },
    Reexport {
        library_ordinal: u64,
        #[serde(skip_serializing_if = "Option::is_none")]
        library: Option<String>,
        /// The name in the other library; the export's own name when empty.
        imported_name: String,
    },
    StubAndResolver {
        stub: u64,
        resolver: u64,
    },
}

#[derive(Debug, Clone, Serialize)]
pub struct Export {
    pub name: String,
    pub flags: u64,
    #[serde(flatten)]
    pub kind: ExportKind,
    /// Offset of the terminal node within the trie.
    #[serde(skip)]
    pub node: usize,
}

/// The outcome of a bounded trie walk.
#[derive(Debug, Default, Serialize)]
pub struct TrieWalk {
    pub exports: Vec<Export>,
    pub issues: Vec<String>,
    pub complete: bool,
}

/// Decode an export trie. `base` is the image's mach header address.
/// Every node is visited at most once, so cycles and shared nodes end
/// the walk of that branch with an issue instead of looping.
pub fn walk_export_trie(trie: &[u8], base: u64, dylibs: &[String], max: usize) -> TrieWalk {
    let mut walk = TrieWalk {
        complete: true,
        ..TrieWalk::default()
    };
    if trie.is_empty() {
        return walk;
    }
    // A node is queued at most once (marked when queued, not when
    // visited), and a queued node holds its name as a link to its parent's
    // name plus one edge of the trie, not as a copy: 255 children under a
    // 16 KiB edge cost 255 small records, where each used to get its own
    // 16 KiB copy before the walk noticed a node it had already seen.
    // `names[i]` is (parent record, edge start, edge length, name length).
    let mut visited = HashSet::new();
    visited.insert(0usize);
    let mut names: Vec<(usize, usize, usize, usize)> = vec![(0, 0, 0, 0)];
    let name_of = |names: &[(usize, usize, usize, usize)], mut record: usize| -> Vec<u8> {
        let mut name = vec![0u8; names[record].3];
        let mut end = name.len();
        while record != 0 {
            let (parent, start, length, _) = names[record];
            name[end - length..end].copy_from_slice(&trie[start..start + length]);
            end -= length;
            record = parent;
        }
        name
    };
    let name_budget = trie
        .len()
        .saturating_mul(TRIE_NAME_FACTOR)
        .saturating_add(TRIE_NAME_BASE)
        .min(MAX_TRIE_NAME_BYTES);
    let mut name_bytes = 0usize;
    let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
    let issue = |walk: &mut TrieWalk, message: String| {
        walk.complete = false;
        if walk.issues.len() < 16 {
            walk.issues.push(message);
        }
    };
    while let Some((node, name)) = stack.pop() {
        let Some((terminal, used)) = trie.get(node..).and_then(read_uleb) else {
            issue(
                &mut walk,
                format!("export trie node 0x{node:x} is truncated"),
            );
            continue;
        };
        let mut cursor = node + used;
        let terminal = terminal as usize;
        if terminal != 0 {
            let Some(info) = cursor
                .checked_add(terminal)
                .and_then(|end| trie.get(cursor..end))
            else {
                issue(
                    &mut walk,
                    format!("export trie terminal at 0x{node:x} overruns the trie"),
                );
                continue;
            };
            match decode_terminal(info, base, dylibs) {
                Some((flags, kind)) => {
                    if walk.exports.len() >= max {
                        issue(
                            &mut walk,
                            format!("export count exceeds the {max} entry limit"),
                        );
                        return walk;
                    }
                    name_bytes += names[name].3;
                    if name_bytes > name_budget {
                        issue(
                            &mut walk,
                            format!(
                                "export names exceed {name_budget} bytes ({TRIE_NAME_FACTOR} \
                                 times the trie plus 1 MiB, at most {} MiB); the rest of the \
                                 trie was not read",
                                MAX_TRIE_NAME_BYTES >> 20
                            ),
                        );
                        return walk;
                    }
                    walk.exports.push(Export {
                        name: String::from_utf8_lossy(&name_of(&names, name)).into_owned(),
                        flags,
                        kind,
                        node,
                    });
                }
                None => issue(
                    &mut walk,
                    format!("export trie terminal at 0x{node:x} is malformed"),
                ),
            }
            cursor += terminal;
        }
        let Some(&children) = trie.get(cursor) else {
            issue(
                &mut walk,
                format!("export trie node 0x{node:x} has no child count"),
            );
            continue;
        };
        cursor += 1;
        for _ in 0..children {
            // An edge longer than a name may be is not searched to the end
            // of the trie for its terminator (once per node, that search
            // was quadratic in the trie).
            let Some(end) = trie.get(cursor..).and_then(|rest| {
                rest[..rest.len().min(MAX_NAME_BYTES + 1)]
                    .iter()
                    .position(|b| *b == 0)
            }) else {
                issue(
                    &mut walk,
                    format!("export trie edge at 0x{cursor:x} is unterminated"),
                );
                break;
            };
            let (edge_start, edge_length) = (cursor, end);
            cursor += end + 1;
            let Some((child, used)) = trie.get(cursor..).and_then(read_uleb) else {
                issue(
                    &mut walk,
                    format!("export trie child offset at 0x{cursor:x} is truncated"),
                );
                break;
            };
            cursor += used;
            let child = child as usize;
            if child == 0 || child >= trie.len() {
                issue(
                    &mut walk,
                    format!("export trie child offset 0x{child:x} is outside the trie"),
                );
                continue;
            }
            let length = names[name].3 + edge_length;
            if length > MAX_NAME_BYTES {
                issue(
                    &mut walk,
                    format!("export name exceeds {MAX_NAME_BYTES} bytes"),
                );
                continue;
            }
            if !visited.insert(child) {
                issue(
                    &mut walk,
                    format!("export trie node 0x{child:x} is reached twice (cycle or shared node)"),
                );
                continue;
            }
            names.push((name, edge_start, edge_length, length));
            stack.push((child, names.len() - 1));
        }
    }
    walk.exports.sort_by(|a, b| a.name.cmp(&b.name));
    walk
}

fn decode_terminal(info: &[u8], base: u64, dylibs: &[String]) -> Option<(u64, ExportKind)> {
    let (flags, mut cursor) = read_uleb(info)?;
    if flags & EXPORT_SYMBOL_FLAGS_REEXPORT != 0 {
        let (ordinal, used) = read_uleb(&info[cursor..])?;
        cursor += used;
        let rest = info.get(cursor..)?;
        let end = rest.iter().position(|byte| *byte == 0)?;
        let imported_name = String::from_utf8_lossy(&rest[..end]).into_owned();
        let library = usize::try_from(ordinal)
            .ok()
            .and_then(|ordinal| ordinal.checked_sub(1))
            .and_then(|index| dylibs.get(index))
            .cloned();
        return Some((
            flags,
            ExportKind::Reexport {
                library_ordinal: ordinal,
                library,
                imported_name,
            },
        ));
    }
    let (value, used) = read_uleb(&info[cursor..])?;
    cursor += used;
    if flags & EXPORT_SYMBOL_FLAGS_STUB_AND_RESOLVER != 0 {
        let (resolver, _) = read_uleb(&info[cursor..])?;
        return Some((
            flags,
            ExportKind::StubAndResolver {
                stub: base.wrapping_add(value),
                resolver: base.wrapping_add(resolver),
            },
        ));
    }
    Some((
        flags,
        match flags & EXPORT_SYMBOL_FLAGS_KIND_MASK {
            EXPORT_SYMBOL_FLAGS_KIND_ABSOLUTE => ExportKind::Absolute { value },
            EXPORT_SYMBOL_FLAGS_KIND_THREAD_LOCAL => ExportKind::ThreadLocal {
                address: base.wrapping_add(value),
            },
            _ => ExportKind::Regular {
                address: base.wrapping_add(value),
            },
        },
    ))
}

/// Reads strings from a large string pool through a few cached blocks.
struct StringPool<'a> {
    files: &'a DyldFiles,
    /// Either a VM address (`file == None`) or a file offset.
    base: u64,
    file: Option<usize>,
    size: u64,
    blocks: HashMap<u64, Vec<u8>>,
}

impl<'a> StringPool<'a> {
    fn read(&mut self, offset: u64) -> Result<Option<String>> {
        if offset >= self.size {
            return Ok(None);
        }
        let mut name = Vec::new();
        let mut cursor = offset;
        while cursor < self.size && name.len() <= MAX_NAME_BYTES {
            let block = cursor / STRING_BLOCK;
            if !self.blocks.contains_key(&block) {
                if self.blocks.len() >= MAX_STRING_BLOCKS {
                    self.blocks.clear();
                }
                let start = block * STRING_BLOCK;
                let length = STRING_BLOCK.min(self.size - start) as usize;
                let mut bytes = vec![0; length];
                let read = match self.file {
                    Some(file) => self.files.read_file(file, self.base + start, &mut bytes),
                    None => self.files.read_vm(self.base + start, &mut bytes),
                };
                if let Err(error) = read {
                    return if self.files.is_sparse() {
                        Err(error)
                    } else {
                        Ok(None)
                    };
                }
                self.blocks.insert(block, bytes);
            }
            let bytes = &self.blocks[&block];
            let start = (cursor - block * STRING_BLOCK) as usize;
            // Only as far as a name may still grow: a longer one is not a
            // name, and the rest of the block (up to 64 KiB a symbol) need
            // not be searched or copied to find that out.
            let room = MAX_NAME_BYTES + 1 - name.len();
            let window = &bytes[start..];
            let window = &window[..window.len().min(room)];
            match window.iter().position(|byte| *byte == 0) {
                Some(end) => {
                    name.extend_from_slice(&window[..end]);
                    return Ok(String::from_utf8(name).ok());
                }
                None => {
                    name.extend_from_slice(window);
                    cursor += window.len() as u64;
                }
            }
        }
        Ok(None)
    }
}

/// One nlist entry: `(string index, type, section, value)`.
fn nlist(bytes: &[u8], is_64: bool) -> (u32, u8, u8, u64) {
    let strx = le_u32(bytes, 0).unwrap_or(0);
    let kind = bytes[4];
    let section = bytes[5];
    let value = if is_64 {
        le_u64(bytes, 8).unwrap_or(0)
    } else {
        u64::from(le_u32(bytes, 8).unwrap_or(0))
    };
    let _ = le_u16;
    (strx, kind, section, value)
}

/// The cache-local symbols table, indexed by image.
#[derive(Debug)]
pub struct LocalSymbols {
    pub file: usize,
    nlist_offset: u64,
    nlist_count: u32,
    strings_offset: u64,
    strings_size: u32,
    /// Image key (VM offset of the mach header from the cache base) to
    /// `(first nlist index, count)`.
    entries: HashMap<u64, (u32, u32)>,
    pub entry_width: u32,
}

impl LocalSymbols {
    fn open(files: &DyldFiles) -> Result<Option<Self>> {
        // A split cache keeps local symbols in the .symbols file.
        let file = match files.symbols_file {
            Some(index) => index,
            None => {
                if files.header_u64(H_SYMBOL_FILE_UUID).is_some()
                    && files
                        .main
                        .header
                        .as_ref()
                        .is_some_and(|header| header.symbol_file_uuid.is_some())
                {
                    return Ok(None);
                }
                0
            }
        };
        let offset = files
            .file_header_u64(file, H_LOCAL_SYMBOLS_OFFSET)
            .unwrap_or(0);
        let size = files
            .file_header_u64(file, H_LOCAL_SYMBOLS_SIZE)
            .unwrap_or(0);
        if offset == 0 || size == 0 {
            return Ok(None);
        }
        ensure!(
            offset
                .checked_add(size)
                .is_some_and(|end| end <= files.file_size(file)),
            "local symbols lie outside their cache file"
        );
        let mut info = [0; 24];
        files.read_file(file, offset, &mut info)?;
        let field = |at| u64::from(le_u32(&info, at).unwrap_or(0));
        let (
            nlist_offset,
            nlist_count,
            strings_offset,
            strings_size,
            entries_offset,
            entries_count,
        ) = (
            field(0),
            field(4),
            field(8),
            field(12),
            field(16),
            field(20),
        );
        let width = if files.is_64() { 16 } else { 12 };
        ensure!(
            nlist_offset
                .checked_add(nlist_count * width)
                .is_some_and(|end| end <= size)
                && strings_offset
                    .checked_add(strings_size)
                    .is_some_and(|end| end <= size),
            "local symbol nlist or string table lies outside the local symbols region"
        );
        ensure!(
            entries_count <= u64::from(MAX_LOCAL_ENTRIES),
            "local symbol entry count exceeds the limit"
        );
        // dyld uses 64-bit entries keyed by VM offset when the header is new
        // enough to have symbolFileUUID; older caches key by file offset.
        let entry64 = files.mapping_offset() as usize >= H_SYMBOL_FILE_UUID;
        let entry_width = if entry64 { 16 } else { 12 };
        ensure!(
            entries_offset
                .checked_add(entries_count * entry_width)
                .is_some_and(|end| end <= size),
            "local symbol entries lie outside the local symbols region"
        );
        let mut bytes = vec![0; (entries_count * entry_width) as usize];
        files.read_file(file, offset + entries_offset, &mut bytes)?;
        let mut entries = HashMap::with_capacity(entries_count as usize);
        for row in bytes.chunks_exact(entry_width as usize) {
            let (key, start, count) = if entry64 {
                (
                    le_u64(row, 0).unwrap_or(0),
                    le_u32(row, 8).unwrap_or(0),
                    le_u32(row, 12).unwrap_or(0),
                )
            } else {
                (
                    u64::from(le_u32(row, 0).unwrap_or(0)),
                    le_u32(row, 4).unwrap_or(0),
                    le_u32(row, 8).unwrap_or(0),
                )
            };
            entries.insert(key, (start, count));
        }
        Ok(Some(Self {
            file,
            nlist_offset: offset + nlist_offset,
            nlist_count: nlist_count as u32,
            strings_offset: offset + strings_offset,
            strings_size: strings_size as u32,
            entries,
            entry_width: entry_width as u32,
        }))
    }

    pub fn image_count(&self) -> usize {
        self.entries.len()
    }
}

/// Every name of one image, ordered for lookup by address.
#[derive(Debug, Serialize)]
pub struct ImageSymbols {
    pub image_index: u64,
    pub names: Vec<NamedAddress>,
    #[serde(skip)]
    by_address: BTreeMap<u64, Vec<usize>>,
    pub exports: Vec<Export>,
    /// Undefined external names in the image's symbol table.
    pub imports: Vec<String>,
    pub sources: BTreeMap<String, usize>,
    pub complete: bool,
    pub issues: Vec<String>,
    /// Name bytes kept so far (`MAX_IMAGE_NAME_BYTES`).
    #[serde(skip)]
    name_bytes: usize,
    #[serde(skip)]
    name_budget_reported: bool,
    #[serde(skip)]
    crowded_reported: bool,
}

impl ImageSymbols {
    /// An image's names, empty.
    pub fn new(image_index: u64) -> Self {
        Self {
            image_index,
            names: Vec::new(),
            by_address: BTreeMap::new(),
            exports: Vec::new(),
            imports: Vec::new(),
            sources: BTreeMap::new(),
            complete: true,
            issues: Vec::new(),
            name_bytes: 0,
            name_budget_reported: false,
            crowded_reported: false,
        }
    }

    /// Charge `bytes` of a kept name to the image's budget; false, with
    /// the image marked incomplete, when the budget does not cover them.
    fn charge_name(&mut self, bytes: usize) -> bool {
        if self.name_bytes.saturating_add(bytes) > MAX_IMAGE_NAME_BYTES {
            self.complete = false;
            if !self.name_budget_reported {
                self.name_budget_reported = true;
                self.issues.push(format!(
                    "names exceed {} MiB for this image; later names were not kept",
                    MAX_IMAGE_NAME_BYTES >> 20
                ));
            }
            return false;
        }
        self.name_bytes += bytes;
        true
    }

    /// Keep an undefined external name, inside the row and name budgets.
    pub(crate) fn add_import(&mut self, name: String) {
        if self.imports.len() < MAX_IMAGE_SYMBOLS && self.charge_name(name.len()) {
            self.imports.push(name);
        }
    }

    /// The preferred name at exactly `address`: exports, then external
    /// symbols, then cache-local symbols, then ObjC method names.
    pub fn name_at(&self, address: u64) -> Option<&NamedAddress> {
        self.by_address
            .get(&address)?
            .iter()
            .map(|index| &self.names[*index])
            .min_by_key(|name| (name.source, !name.external, name.name.len()))
    }

    /// The nearest name at or below `address`, with the offset from it.
    pub fn name_containing(&self, address: u64) -> Option<(&NamedAddress, u64)> {
        let (start, _) = self.by_address.range(..=address).next_back()?;
        let name = self.name_at(*start)?;
        Some((name, address - start))
    }

    pub fn find_name(&self, name: &str) -> impl Iterator<Item = &NamedAddress> {
        self.names.iter().filter(move |entry| entry.name == name)
    }

    pub fn addresses(&self) -> impl Iterator<Item = u64> + '_ {
        self.by_address.keys().copied()
    }

    pub(crate) fn add(&mut self, entry: NamedAddress) {
        if entry.name.is_empty() || entry.name == "<redacted>" {
            return;
        }
        let at_address = self.by_address.get(&entry.address);
        let duplicate = at_address.is_some_and(|indices| {
            indices.iter().any(|index| {
                self.names[*index].name == entry.name && self.names[*index].source == entry.source
            })
        });
        if duplicate {
            return;
        }
        if at_address.is_some_and(|indices| indices.len() >= MAX_NAMES_PER_ADDRESS) {
            self.complete = false;
            if !self.crowded_reported {
                self.crowded_reported = true;
                self.issues.push(format!(
                    "more than {MAX_NAMES_PER_ADDRESS} names at 0x{:x}; further names at an \
                     address that has that many were not kept",
                    entry.address
                ));
            }
            return;
        }
        if !self.charge_name(entry.name.len()) {
            return;
        }
        *self
            .sources
            .entry(
                serde_json::to_value(entry.source)
                    .ok()
                    .and_then(|v| v.as_str().map(str::to_owned))
                    .unwrap_or_default(),
            )
            .or_default() += 1;
        self.by_address
            .entry(entry.address)
            .or_default()
            .push(self.names.len());
        self.names.push(entry);
    }
}

/// Lazily filled per-cache tables shared by every query on one opened cache.
#[derive(Default)]
pub struct ImageCaches {
    layouts: Mutex<HashMap<u64, Arc<ImageLayout>>>,
    symbols: Mutex<HashMap<u64, Arc<ImageSymbols>>>,
    local: OnceLock<Result<Option<Arc<LocalSymbols>>, String>>,
    ranges: OnceLock<Result<Arc<Vec<(u64, u64, u64)>>, String>>,
    exports: Mutex<HashMap<u64, Arc<ExportNames>>>,
}

/// Maximum distinct export spellings kept at one address before marking it
/// ambiguous for cross-image provider verification.
const MAX_EXPORT_ALIASES_PER_ADDRESS: usize = 64;

/// Exported code and data addresses of one image: the names other images
/// bind to, so cross-image call targets are named without reading the
/// target image's whole symbol tables.
#[derive(Debug, Default)]
pub struct ExportNames {
    /// Additional export spellings beyond the primary shortest spelling in
    /// `by_address`. A resolver is never treated as a proven regular export.
    pub(crate) aliases: BTreeMap<u64, Vec<String>>,
    pub(crate) ambiguous: std::collections::BTreeSet<u64>,
    pub(crate) forwards: BTreeMap<String, BTreeMap<String, Vec<String>>>,
    pub by_address: BTreeMap<u64, String>,
    pub complete: bool,
}

/// Export name tables kept per opened cache before the cache is cleared.
const MAX_CACHED_EXPORTS: usize = 1024;

impl DyldFiles {
    /// The parsed layout of an image, cached.
    pub fn layout(&self, index: u64) -> Result<Arc<ImageLayout>> {
        let lock = || {
            self.caches
                .layouts
                .lock()
                .map_err(|_| anyhow::anyhow!("layout cache lock poisoned"))
        };
        if let Some(layout) = lock()?.get(&index) {
            return Ok(layout.clone());
        }
        let layout = Arc::new(dyld_macho::parse_image(self, index)?);
        let mut layouts = lock()?;
        if layouts.len() >= MAX_CACHED_LAYOUTS {
            layouts.clear();
        }
        layouts.insert(index, layout.clone());
        Ok(layout)
    }

    pub fn local_symbols(&self) -> Result<Option<Arc<LocalSymbols>>> {
        self.caches
            .local
            .get_or_init(|| {
                LocalSymbols::open(self)
                    .map(|local| local.map(Arc::new))
                    .map_err(|error| format!("{error:#}"))
            })
            .clone()
            .map_err(|error| anyhow::anyhow!("{error}"))
    }

    /// Sorted `(start, end, image index)` ranges of every image's `__TEXT`,
    /// from `imagesText` when present, else from each image's header.
    pub fn image_ranges(&self) -> Result<Arc<Vec<(u64, u64, u64)>>> {
        self.caches
            .ranges
            .get_or_init(|| {
                (|| {
                    let count = self.image_count();
                    ensure!(count <= 1_000_000, "image count exceeds the index limit");
                    let mut ranges = Vec::with_capacity(count as usize);
                    // imagesText when it is present and consistent; otherwise
                    // each image's own __TEXT segment.
                    let text = match self.images_text(1_000_000) {
                        Ok(text) => text,
                        Err(error) if self.is_sparse() => return Err(error),
                        Err(_) => None,
                    };
                    if let Some(text) = text {
                        for (index, (address, size)) in text.into_iter().enumerate() {
                            ranges.push((address, address.saturating_add(size), index as u64));
                        }
                    } else {
                        for index in 0..count {
                            match self.layout(index) {
                                Ok(layout) => {
                                    if let Some(range) = layout.text_range() {
                                        ranges.push((range.start, range.end, index));
                                    }
                                }
                                Err(error) if self.is_sparse() => return Err(error),
                                Err(_) => {}
                            }
                        }
                    }
                    ranges.sort_unstable();
                    Ok(Arc::new(ranges))
                })()
                .map_err(|error: anyhow::Error| format!("{error:#}"))
            })
            .clone()
            .map_err(|error| anyhow::anyhow!("{error}"))
    }

    /// The image whose `__TEXT` contains `address`.
    pub fn image_for_address(&self, address: u64) -> Result<Option<u64>> {
        let ranges = self.image_ranges()?;
        let position = ranges.partition_point(|range| range.0 <= address);
        Ok(position
            .checked_sub(1)
            .map(|index| ranges[index])
            .filter(|range| address < range.1)
            .map(|range| range.2))
    }

    /// The export trie of an image as an address-to-name map, cached.
    pub fn export_names(&self, index: u64) -> Result<Arc<ExportNames>> {
        let lock = || {
            self.caches
                .exports
                .lock()
                .map_err(|_| anyhow::anyhow!("export cache lock poisoned"))
        };
        if let Some(names) = lock()?.get(&index) {
            return Ok(names.clone());
        }
        let layout = self.layout(index)?;
        let mut names = ExportNames {
            aliases: BTreeMap::new(),
            ambiguous: std::collections::BTreeSet::new(),
            forwards: BTreeMap::new(),
            by_address: BTreeMap::new(),
            complete: true,
        };
        if let Some((offset, size)) = layout.exports_trie {
            let read = (|| -> Result<TrieWalk> {
                ensure!(
                    size <= MAX_TRIE_BYTES,
                    "export trie exceeds {MAX_TRIE_BYTES} bytes"
                );
                let address = layout.linkedit_address(u64::from(offset), u64::from(size))?;
                let trie = self.read_vm_vec(address, size as usize)?;
                let providers: Vec<String> = layout.dylibs.iter().map(|d| d.name.clone()).collect();
                Ok(walk_export_trie(
                    &trie,
                    layout.address,
                    &providers,
                    MAX_EXPORTS,
                ))
            })();
            match read {
                Ok(walk) => {
                    names.complete = walk.complete;
                    for export in walk.exports {
                        let address = match export.kind {
                            ExportKind::Regular { address } => address,
                            ExportKind::StubAndResolver { stub, resolver } => {
                                names.ambiguous.insert(stub);
                                names.ambiguous.insert(resolver);
                                stub
                            }
                            ExportKind::Reexport {
                                library: Some(provider),
                                imported_name,
                                ..
                            } => {
                                let imported = if imported_name.is_empty() {
                                    export.name.clone()
                                } else {
                                    imported_name
                                };
                                names
                                    .forwards
                                    .entry(provider)
                                    .or_default()
                                    .entry(imported)
                                    .or_default()
                                    .push(export.name);
                                continue;
                            }
                            _ => continue,
                        };
                        if let Some(prior) = names.by_address.get(&address) {
                            let extra = names.aliases.entry(address).or_default();
                            if extra.len() >= MAX_EXPORT_ALIASES_PER_ADDRESS - 1
                                || prior == &export.name
                            {
                                names.ambiguous.insert(address);
                            } else if prior.len() <= export.name.len() {
                                extra.push(export.name.clone());
                            } else {
                                extra.push(prior.clone());
                            }
                        }
                        // Keep the shortest name at an address, as name_at does.
                        match names.by_address.get(&address) {
                            Some(kept) if kept.len() <= export.name.len() => {}
                            _ => {
                                names.by_address.insert(address, export.name);
                            }
                        }
                    }
                }
                Err(_) => names.complete = false,
            }
        }
        let names = Arc::new(names);
        let mut cached = lock()?;
        if cached.len() >= MAX_CACHED_EXPORTS {
            cached.clear();
        }
        cached.insert(index, names.clone());
        Ok(names)
    }

    /// Every name of an image, cached for a few images at a time.
    pub fn image_symbols(&self, index: u64) -> Result<Arc<ImageSymbols>> {
        let lock = || {
            self.caches
                .symbols
                .lock()
                .map_err(|_| anyhow::anyhow!("symbol cache lock poisoned"))
        };
        if let Some(symbols) = lock()?.get(&index) {
            return Ok(symbols.clone());
        }
        let layout = self.layout(index)?;
        let symbols = Arc::new(load_image_symbols(self, &layout)?);
        let mut cached = lock()?;
        if cached.len() >= MAX_CACHED_SYMBOLS {
            cached.clear();
        }
        cached.insert(index, symbols.clone());
        Ok(symbols)
    }
}

/// Read the symtab, cache-local symbols, and export trie of one image.
pub fn load_image_symbols(files: &DyldFiles, layout: &ImageLayout) -> Result<ImageSymbols> {
    let mut symbols = ImageSymbols::new(layout.index);
    let issue = |symbols: &mut ImageSymbols, message: String| {
        symbols.complete = false;
        if symbols.issues.len() < 32 {
            symbols.issues.push(message);
        }
    };
    let width = if layout.is_64 { 16 } else { 12 };

    // The image's own symbol table.
    if let Some(symtab) = layout.symtab
        && symtab.nsyms != 0
    {
        let result = (|| -> Result<()> {
            let count = (symtab.nsyms as usize).min(MAX_IMAGE_SYMBOLS);
            if count < symtab.nsyms as usize {
                issue(
                    &mut symbols,
                    format!(
                        "symbol table holds {} entries; {count} were read",
                        symtab.nsyms
                    ),
                );
            }
            let address =
                layout.linkedit_address(u64::from(symtab.symoff), count as u64 * width)?;
            let strings =
                layout.linkedit_address(u64::from(symtab.stroff), u64::from(symtab.strsize))?;
            let table = files.read_vm_vec(address, count * width as usize)?;
            let mut pool = StringPool {
                files,
                base: strings,
                file: None,
                size: u64::from(symtab.strsize),
                blocks: HashMap::new(),
            };
            for entry in table.chunks_exact(width as usize) {
                let (strx, kind, _section, value) = nlist(entry, layout.is_64);
                if kind & N_STAB != 0 {
                    continue;
                }
                let Some(name) = pool.read(u64::from(strx))? else {
                    continue;
                };
                match kind & N_TYPE {
                    N_SECT => symbols.add(NamedAddress {
                        address: value,
                        name,
                        source: NameSource::ImageSymtab,
                        external: kind & N_EXT != 0,
                    }),
                    N_UNDF if kind & N_EXT != 0 && value == 0 => symbols.add_import(name),
                    _ => {}
                }
            }
            Ok(())
        })();
        if let Err(error) = result {
            issue(
                &mut symbols,
                format!("image symbol table was not read: {error:#}"),
            );
        }
    }

    // Cache-local symbols.
    match files.local_symbols() {
        Ok(Some(local)) => {
            let key = layout.address.wrapping_sub(files.base_address);
            let key = if local.entry_width == 12 {
                // Old caches key 32-bit entries by the header's file offset.
                files
                    .file_offset(layout.address)
                    .filter(|(file, _)| *file == 0)
                    .map_or(key, |(_, offset)| offset)
            } else {
                key
            };
            if let Some(&(start, count)) = local.entries.get(&key) {
                let result = (|| -> Result<()> {
                    let end = start
                        .checked_add(count)
                        .filter(|end| *end <= local.nlist_count)
                        .context("local symbol range exceeds the nlist table")?;
                    let count = ((end - start) as usize).min(MAX_IMAGE_SYMBOLS);
                    let mut table = vec![0; count * width as usize];
                    files.read_file(
                        local.file,
                        local.nlist_offset + u64::from(start) * width,
                        &mut table,
                    )?;
                    let mut pool = StringPool {
                        files,
                        base: local.strings_offset,
                        file: Some(local.file),
                        size: u64::from(local.strings_size),
                        blocks: HashMap::new(),
                    };
                    for entry in table.chunks_exact(width as usize) {
                        let (strx, kind, _, value) = nlist(entry, layout.is_64);
                        if kind & N_STAB != 0 || kind & N_TYPE != N_SECT {
                            continue;
                        }
                        if let Some(name) = pool.read(u64::from(strx))? {
                            symbols.add(NamedAddress {
                                address: value,
                                name,
                                source: NameSource::CacheLocalSymbols,
                                external: kind & N_EXT != 0,
                            });
                        }
                    }
                    Ok(())
                })();
                if let Err(error) = result {
                    issue(
                        &mut symbols,
                        format!("cache-local symbols were not read: {error:#}"),
                    );
                }
            }
        }
        Ok(None) => {
            if files.symbols_path().is_none()
                && files
                    .main
                    .header
                    .as_ref()
                    .is_some_and(|header| header.symbol_file_uuid.is_some())
            {
                issue(
                    &mut symbols,
                    "cache-local symbols live in the .symbols file, which is not available"
                        .to_owned(),
                );
            }
        }
        Err(error) => issue(
            &mut symbols,
            format!("cache-local symbols are unreadable: {error:#}"),
        ),
    }

    // The export trie.
    if let Some((offset, size)) = layout.exports_trie {
        let result = (|| -> Result<()> {
            ensure!(
                size <= MAX_TRIE_BYTES,
                "export trie exceeds {MAX_TRIE_BYTES} bytes"
            );
            let address = layout.linkedit_address(u64::from(offset), u64::from(size))?;
            let trie = files.read_vm_vec(address, size as usize)?;
            let dylibs: Vec<String> = layout.dylibs.iter().map(|d| d.name.clone()).collect();
            let walk = walk_export_trie(&trie, layout.address, &dylibs, MAX_EXPORTS);
            for message in walk.issues {
                issue(&mut symbols, message);
            }
            for export in &walk.exports {
                let address = match export.kind {
                    ExportKind::Regular { address } => Some(address),
                    ExportKind::StubAndResolver { stub, .. } => Some(stub),
                    _ => None,
                };
                if let Some(address) = address {
                    symbols.add(NamedAddress {
                        address,
                        name: export.name.clone(),
                        source: NameSource::ExportTrie,
                        external: true,
                    });
                }
                if let ExportKind::StubAndResolver { resolver, .. } = export.kind {
                    symbols.add(NamedAddress {
                        address: resolver,
                        name: format!("{}.resolver", export.name),
                        source: NameSource::ExportTrie,
                        external: false,
                    });
                }
            }
            symbols.exports = walk.exports;
            Ok(())
        })();
        if let Err(error) = result {
            issue(&mut symbols, format!("export trie was not read: {error:#}"));
        }
    }

    // Objective-C method implementations, when the image has class lists.
    match crate::dyld_objc::method_names(files, layout, MAX_IMAGE_SYMBOLS) {
        Ok((names, partial)) => {
            if let Some(reason) = partial {
                issue(
                    &mut symbols,
                    format!("Objective-C method lists were read partially: {reason}"),
                );
            }
            for (address, name) in names {
                symbols.add(NamedAddress {
                    address,
                    name,
                    source: NameSource::ObjcMethod,
                    external: false,
                });
            }
        }
        Err(error) => issue(
            &mut symbols,
            format!("Objective-C metadata was not read: {error:#}"),
        ),
    }
    Ok(symbols)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn named(address: u64, name: String) -> NamedAddress {
        NamedAddress {
            address,
            name,
            source: NameSource::CacheLocalSymbols,
            external: false,
        }
    }

    /// Security review H11: every symbol row may carry the same address
    /// (the duplicate check then compared each new name with all earlier
    /// ones) and a name of up to 16 KiB (a million rows: 16 GiB). Names at
    /// one address and name bytes of one image are bounded, and the image
    /// is marked incomplete with the reason.
    #[test]
    fn names_at_one_address_and_name_bytes_are_bounded() {
        let mut symbols = ImageSymbols::new(0);
        for index in 0..10_000 {
            symbols.add(named(0x1000, format!("alias{index}")));
        }
        assert_eq!(symbols.names.len(), MAX_NAMES_PER_ADDRESS);
        assert!(!symbols.complete);
        assert_eq!(symbols.issues.len(), 1, "{:?}", symbols.issues);
        assert!(symbols.issues[0].contains("names at 0x1000"));
        // Other addresses are unaffected, duplicates are still dropped.
        symbols.add(named(0x2000, "other".into()));
        symbols.add(named(0x2000, "other".into()));
        assert_eq!(symbols.names.len(), MAX_NAMES_PER_ADDRESS + 1);
        assert_eq!(symbols.name_at(0x2000).unwrap().name, "other");

        let mut symbols = ImageSymbols::new(0);
        let long = "n".repeat(MAX_NAME_BYTES);
        let fits = MAX_IMAGE_NAME_BYTES / MAX_NAME_BYTES;
        symbols.name_bytes = MAX_IMAGE_NAME_BYTES - 3 * MAX_NAME_BYTES;
        for index in 0..10u64 {
            symbols.add(named(0x1000 + index, long.clone()));
            symbols.add_import(long.clone());
        }
        assert_eq!(symbols.names.len() + symbols.imports.len(), 3);
        assert!(symbols.name_bytes <= MAX_IMAGE_NAME_BYTES);
        assert!(!symbols.complete);
        assert!(
            symbols
                .issues
                .iter()
                .any(|issue| issue.contains("names exceed"))
        );
        assert!(fits >= 8192, "the budget holds thousands of longest names");
    }
}
