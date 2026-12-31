//! Read-only APFS file access for operating-system images.
//!
//! Builds on the verified container and catalog traversal in [`crate::apfs`]
//! and adds what OS volumes need: volume roles and groups, sealed-volume
//! metadata (recorded, not verified), snapshots, path resolution with
//! firmlinks, and file data for ordinary, sparse, cloned, and
//! decmpfs-compressed files. Data is streamed extent by extent; memory is
//! bounded by the catalog node limit, one 1 MiB copy buffer, and one
//! decmpfs chunk.
//!
//! Observed: catalog records, extent addresses, attribute bytes, seal hashes.
//! Not claimed: seal or hash verification, decryption, case-folding beyond
//! Unicode simple lowercase for case-insensitive name lookup.

use std::collections::HashMap;
use std::io::{self, Read, Seek, SeekFrom, Write};

use anyhow::Result;
use serde::Serialize;

use crate::apfs::{
    self, APFS_ROOT_INODE, ApfsObject, ApfsReport, ApfsStatus, CATALOG_OID_MASK, Catalog,
    CatalogError, DIRECTORY_RECORD, FEXT_TREE_SUBTYPE, FILE_EXTENT_RECORD, INODE_FIXED_SIZE,
    INODE_RECORD, MAX_FILE_EXTENTS, SNAP_META_SUBTYPE, SnapshotRoot, TreeError, XATTR_RECORD,
    u16_at, u32_at, u64_at,
};
use crate::decmpfs::{self, DecmpfsError, DecmpfsHeader, ForkSource};

pub const MAX_LIST_PAGE: usize = 512;
pub const MAX_SNAPSHOT_PAGE: usize = 256;
pub const MAX_PATH_BYTES: usize = 4096;
const MAX_DIRECTORY_ENTRIES: usize = 200_000;
const MAX_XATTRS: usize = 256;
const MAX_XATTR_STREAM_BYTES: u64 = 16 * 1024 * 1024;
const MAX_LINK_HOPS: usize = 16;
/// Path components one resolution walks, the components of followed
/// symlink and firmlink targets included. A link target is an extended
/// attribute of up to about 64 KiB; sixteen hops of such targets were half
/// a million components, each loading a directory. Targets are now held to
/// the same `MAX_PATH_BYTES` as a requested path, and the walk to this many
/// components in all (a 4,096-byte path has at most 2,048).
const MAX_RESOLVE_COMPONENTS: usize = 4096;

/// The target a symlink or firmlink attribute names, or why it is not
/// followed: a target longer than a path may be is refused, not walked.
fn link_target(data: &[u8], what: &str) -> std::result::Result<String, String> {
    let data = data.strip_suffix(&[0]).unwrap_or(data);
    if data.len() > MAX_PATH_BYTES {
        return Err(format!(
            "{what} target is {} bytes, more than {MAX_PATH_BYTES}",
            data.len()
        ));
    }
    Ok(String::from_utf8_lossy(data).into_owned())
}
const COPY_BUFFER: usize = 1024 * 1024;
const UF_COMPRESSED: u32 = 0x20;
const INODE_WAS_CLONED: u64 = 0x10;
const INODE_IS_SPARSE: u64 = 0x200;
const INODE_WAS_EVER_CLONED: u64 = 0x400;
const XATTR_DATA_STREAM: u16 = 1;
const XATTR_DATA_EMBEDDED: u16 = 2;
const SNAP_METADATA_RECORD: u64 = 1;
const INTEGRITY_META_TYPE: u32 = 0x1e;
const FIRMLINK_XATTR: &str = "com.apple.fs.firmlink";
const SYMLINK_XATTR: &str = "com.apple.fs.symlink";

/// Live tree, or a snapshot selected by its transaction identifier.
#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
pub struct ApfsTarget {
    pub volume_oid: u64,
    pub snapshot_xid: Option<u64>,
}

#[derive(Debug, Serialize)]
pub struct ApfsVolumesReport {
    pub status: ApfsStatus,
    pub checkpoint_xid: Option<u64>,
    pub container_uuid: Option<String>,
    pub volumes: Vec<ApfsVolumeSummary>,
    /// Volumes that share a volume group identifier (macOS System/Data pairs).
    pub groups: Vec<ApfsVolumeGroup>,
    pub diagnostics: Vec<String>,
}

#[derive(Debug, Serialize)]
pub struct ApfsVolumeSummary {
    pub slot: u32,
    pub oid: u64,
    pub status: ApfsStatus,
    pub name: Option<String>,
    pub uuid: Option<String>,
    pub role: Option<u16>,
    pub role_names: Vec<&'static str>,
    pub volume_group_id: Option<String>,
    /// `none` when the volume is flagged unencrypted, otherwise `encrypted`.
    /// Encrypted volumes are never decrypted: no key recovery is attempted.
    pub encryption: &'static str,
    pub case_insensitive: bool,
    pub sealed: bool,
    pub seal: Option<ApfsSeal>,
    pub snapshot_count: Option<u64>,
    pub file_count: Option<u64>,
    pub directory_count: Option<u64>,
    pub reason: Option<String>,
}

/// Sealed (signed) system volume metadata. The root hash is observed bytes.
/// `verification` reports whether the root node's SHA-2 digest equals the
/// recorded root hash; reads also check every traversed node against its
/// parent's hash. The signature over the root hash (in the IPSW's IM4P and
/// manifest) is not verified here.
#[derive(Debug, Serialize)]
pub struct ApfsSeal {
    pub verification: &'static str,
    pub integrity_meta_oid: u64,
    pub integrity_meta: Option<ApfsObject>,
    pub version: Option<u32>,
    pub flags: Option<u32>,
    pub hash_type: Option<u32>,
    pub hash_name: Option<&'static str>,
    pub root_hash: Option<String>,
    pub broken_xid: Option<u64>,
    pub fext_tree_block: Option<u64>,
    pub reason: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct ApfsVolumeGroup {
    pub group_id: String,
    pub volume_oids: Vec<u64>,
    pub system_volume_oid: Option<u64>,
    pub data_volume_oid: Option<u64>,
}

#[derive(Debug, Serialize)]
pub struct ApfsSnapshotPage {
    pub status: ApfsStatus,
    pub volume_oid: u64,
    pub snapshots: Vec<ApfsSnapshot>,
    pub total: usize,
    pub next_offset: Option<usize>,
    pub reason: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ApfsSnapshot {
    pub xid: u64,
    pub name: String,
    pub superblock_block: u64,
    pub create_time_unix_ns: u64,
    pub change_time_unix_ns: u64,
    pub flags: u32,
    pub record: ApfsObject,
}

#[derive(Debug, Serialize)]
pub struct ApfsPathReport {
    pub status: ApfsStatus,
    pub requested_path: String,
    pub target: ApfsTarget,
    pub checkpoint_xid: Option<u64>,
    pub inode: Option<u64>,
    pub parent_inode: Option<u64>,
    pub file_type: Option<&'static str>,
    pub size: Option<u64>,
    pub compressed: Option<bool>,
    pub symlink_target: Option<String>,
    /// Firmlinks crossed while resolving, in order.
    pub firmlinks: Vec<ApfsFirmlink>,
    /// The canonical path inside `target` after following links.
    pub resolved_path: Option<String>,
    pub reason: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ApfsFirmlink {
    pub from_volume_oid: u64,
    pub from_path: String,
    pub to_volume_oid: u64,
    pub to_path: String,
}

#[derive(Debug, Serialize)]
pub struct ApfsListing {
    pub status: ApfsStatus,
    pub target: ApfsTarget,
    pub inode: u64,
    pub entries: Vec<ApfsListEntry>,
    pub total_entries: usize,
    pub offset: usize,
    pub next_offset: Option<usize>,
    /// Sealed-volume B-tree nodes whose SHA-2 hash matched the seal chain while listing.
    pub seal_verified_nodes: usize,
    pub reason: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct ApfsListEntry {
    pub name: String,
    pub inode: u64,
    pub file_type: &'static str,
}

#[derive(Debug, Serialize)]
pub struct ApfsReadReport {
    pub status: ApfsStatus,
    pub target: ApfsTarget,
    pub inode: u64,
    pub checkpoint_xid: Option<u64>,
    pub inode_object: Option<ApfsObject>,
    pub file_type: Option<&'static str>,
    pub size: Option<u64>,
    /// `extents`, `decmpfs`, or `empty`.
    pub storage: Option<&'static str>,
    pub private_id: Option<u64>,
    /// The inode records a clone (its data may share physical blocks with another file).
    pub cloned: bool,
    pub sparse: bool,
    pub compression: Option<DecmpfsHeader>,
    pub extent_count: usize,
    pub hole_bytes: u64,
    pub encryption: &'static str,
    pub bytes_written: u64,
    /// Sealed-volume B-tree nodes whose SHA-2 hash matched the seal chain while reading.
    pub seal_verified_nodes: usize,
    pub reason: Option<String>,
}

/// Inventory volumes with roles, groups, encryption and seal metadata.
pub fn volumes(source: &mut (impl Read + Seek)) -> Result<ApfsVolumesReport> {
    let inventory = apfs::inspect(source)?;
    let mut report = ApfsVolumesReport {
        status: inventory.status,
        checkpoint_xid: inventory
            .selected_checkpoint
            .as_ref()
            .map(|cp| cp.superblock.xid),
        container_uuid: inventory.geometry.as_ref().map(|g| g.uuid.clone()),
        volumes: Vec::new(),
        groups: Vec::new(),
        diagnostics: inventory.diagnostics.clone(),
    };
    let block_size = inventory
        .geometry
        .as_ref()
        .map_or(4096, |g| g.block_size as usize);
    let mut buffer = vec![0; block_size];
    for volume in &inventory.volumes {
        let mut summary = ApfsVolumeSummary {
            slot: volume.slot,
            oid: volume.oid,
            status: volume.status,
            name: None,
            uuid: None,
            role: None,
            role_names: Vec::new(),
            volume_group_id: None,
            encryption: "unknown",
            case_insensitive: false,
            sealed: false,
            seal: None,
            snapshot_count: None,
            file_count: None,
            directory_count: None,
            reason: volume.reason.clone(),
        };
        if let (Some(superblock), Some(metadata)) = (volume.superblock, &volume.metadata) {
            source.seek(SeekFrom::Start(superblock.byte_offset))?;
            source.read_exact(&mut buffer)?;
            summary.name = Some(metadata.name.clone());
            summary.uuid = Some(metadata.uuid.clone());
            summary.role = Some(metadata.role);
            summary.role_names = role_names(metadata.role);
            let group = &buffer[1008..1024];
            summary.volume_group_id = group.iter().any(|b| *b != 0).then(|| apfs::uuid(group));
            summary.encryption = if metadata.flags & 9 == 1 {
                "none"
            } else {
                "encrypted"
            };
            summary.case_insensitive = metadata.incompatible_features & 1 != 0;
            summary.sealed = metadata.incompatible_features & apfs::INCOMPAT_SEALED != 0;
            summary.snapshot_count = Some(metadata.snapshot_count);
            summary.file_count = Some(metadata.file_count);
            summary.directory_count = Some(metadata.directory_count);
            if summary.sealed {
                summary.seal = Some(seal(source, &inventory, volume.oid, &buffer)?);
            }
        }
        report.volumes.push(summary);
    }
    let mut groups: Vec<ApfsVolumeGroup> = Vec::new();
    for volume in &report.volumes {
        let Some(group_id) = &volume.volume_group_id else {
            continue;
        };
        let index = match groups.iter().position(|g| &g.group_id == group_id) {
            Some(index) => index,
            None => {
                groups.push(ApfsVolumeGroup {
                    group_id: group_id.clone(),
                    volume_oids: Vec::new(),
                    system_volume_oid: None,
                    data_volume_oid: None,
                });
                groups.len() - 1
            }
        };
        let group = &mut groups[index];
        group.volume_oids.push(volume.oid);
        if volume.role_names.contains(&"system") {
            group.system_volume_oid = Some(volume.oid);
        }
        if volume.role_names.contains(&"data") {
            group.data_volume_oid = Some(volume.oid);
        }
    }
    report.groups = groups;
    Ok(report)
}

/// Human-readable names of an `apfs_role` value.
pub fn role_names(role: u16) -> Vec<&'static str> {
    let mut names = Vec::new();
    for (bit, name) in [
        (0x1, "system"),
        (0x2, "user"),
        (0x4, "recovery"),
        (0x8, "vm"),
        (0x10, "preboot"),
        (0x20, "installer"),
    ] {
        if role & bit != 0 {
            names.push(name);
        }
    }
    match role >> 6 {
        0 => {}
        1 => names.push("data"),
        2 => names.push("baseband"),
        3 => names.push("update"),
        4 => names.push("xart"),
        5 => names.push("hardware"),
        6 => names.push("backup"),
        9 => names.push("enterprise"),
        11 => names.push("prelogin"),
        _ => names.push("reserved"),
    }
    names
}

fn hash_name(kind: u32) -> Option<(&'static str, usize)> {
    match kind {
        1 => Some(("sha256", 32)),
        2 => Some(("sha512_256", 32)),
        3 => Some(("sha384", 48)),
        4 => Some(("sha512", 64)),
        _ => None,
    }
}

fn seal(
    source: &mut (impl Read + Seek),
    inventory: &ApfsReport,
    volume_oid: u64,
    superblock: &[u8],
) -> Result<ApfsSeal> {
    let integrity_meta_oid = u64_at(superblock, 1024);
    let fext = u64_at(superblock, 1032);
    let mut seal = ApfsSeal {
        verification: "not_verified",
        integrity_meta_oid,
        integrity_meta: None,
        version: None,
        flags: None,
        hash_type: None,
        hash_name: None,
        root_hash: None,
        broken_xid: None,
        fext_tree_block: (fext != 0).then_some(fext),
        reason: None,
    };
    let block = match Catalog::open(source, inventory, volume_oid) {
        Ok(mut catalog) => {
            // Reading the root node checks it against the root hash recorded in the seal.
            let checked = catalog.visit(source, 0, &mut |_, _, _, _| Ok(false));
            seal.verification = match checked {
                Ok(_) if catalog.verified_nodes > 0 => "root_node_matches_seal",
                Ok(_) => "not_verified",
                Err(CatalogError::Io(error)) => return Err(error),
                Err(CatalogError::Structure((_, reason))) if reason.contains("recorded hash") => {
                    "root_node_mismatch"
                }
                Err(CatalogError::Structure(_)) => "not_verified",
            };
            match catalog.resolve_virtual(source, integrity_meta_oid) {
                Ok(block) => block,
                Err(CatalogError::Io(error)) => return Err(error),
                Err(CatalogError::Structure((_, reason))) => {
                    seal.reason = Some(reason.into());
                    None
                }
            }
        }
        Err(CatalogError::Io(error)) => return Err(error),
        Err(CatalogError::Structure((_, reason))) => {
            seal.reason = Some(reason.into());
            return Ok(seal);
        }
    };
    let Some(block) = block else {
        seal.reason
            .get_or_insert_with(|| "integrity metadata has no live object map entry".into());
        return Ok(seal);
    };
    let mut data = vec![0; superblock.len()];
    let geometry = inventory.geometry.as_ref().expect("opened catalog");
    if block >= geometry.block_count {
        seal.reason = Some("integrity metadata address is outside the container".into());
        return Ok(seal);
    }
    source.seek(SeekFrom::Start(block * u64::from(geometry.block_size)))?;
    if source.read_exact(&mut data).is_err() {
        seal.reason = Some("integrity metadata block is truncated".into());
        return Ok(seal);
    }
    let Some(object) = apfs::object(&data, block).filter(|obj| {
        obj.object_type & 0xffff == INTEGRITY_META_TYPE && obj.oid == integrity_meta_oid
    }) else {
        seal.reason =
            Some("integrity metadata has an invalid object header or Fletcher-64 checksum".into());
        return Ok(seal);
    };
    seal.integrity_meta = Some(object);
    seal.version = Some(u32_at(&data, 32));
    seal.flags = Some(u32_at(&data, 36));
    let hash_type = u32_at(&data, 40);
    seal.hash_type = Some(hash_type);
    seal.broken_xid = Some(u64_at(&data, 48));
    let offset = u32_at(&data, 44) as usize;
    match hash_name(hash_type) {
        Some((name, size)) if offset >= 56 && offset + size <= data.len() => {
            seal.hash_name = Some(name);
            seal.root_hash = Some(hex(&data[offset..offset + size]));
        }
        Some((name, _)) => {
            seal.hash_name = Some(name);
            seal.reason = Some("root hash offset lies outside the integrity object".into());
        }
        None => seal.reason = Some(format!("unknown seal hash type {hash_type}")),
    }
    Ok(seal)
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    bytes.iter().fold(String::new(), |mut out, byte| {
        let _ = write!(out, "{byte:02x}");
        out
    })
}

fn structure(error: CatalogError) -> Result<TreeError> {
    match error {
        CatalogError::Io(error) => Err(error),
        CatalogError::Structure(error) => Ok(error),
    }
}

/// Page the snapshots recorded in a volume's snapshot metadata tree.
pub fn snapshots(
    source: &mut (impl Read + Seek),
    volume_oid: u64,
    offset: usize,
    limit: usize,
) -> Result<ApfsSnapshotPage> {
    let mut page = ApfsSnapshotPage {
        status: ApfsStatus::Failed,
        volume_oid,
        snapshots: Vec::new(),
        total: 0,
        next_offset: None,
        reason: None,
    };
    if !(1..=MAX_SNAPSHOT_PAGE).contains(&limit) {
        page.reason = Some(format!(
            "snapshot page limit must be 1..={MAX_SNAPSHOT_PAGE}"
        ));
        return Ok(page);
    }
    let inventory = apfs::inspect(source)?;
    let all = match all_snapshots(source, &inventory, volume_oid) {
        Ok(all) => all,
        Err(error) => {
            let (status, reason) = structure(error)?;
            page.status = status;
            page.reason = Some(reason.into());
            return Ok(page);
        }
    };
    page.status = ApfsStatus::Complete;
    page.total = all.len();
    let end = offset.saturating_add(limit).min(all.len());
    if offset < all.len() {
        page.snapshots = all[offset..end].to_vec();
    }
    page.next_offset = (end < all.len()).then_some(end);
    Ok(page)
}

fn all_snapshots(
    source: &mut (impl Read + Seek),
    inventory: &ApfsReport,
    volume_oid: u64,
) -> std::result::Result<Vec<ApfsSnapshot>, CatalogError> {
    let catalog = Catalog::open(source, inventory, volume_oid)?;
    let Some((root, physical)) = catalog.trees.snap_meta_root else {
        return Ok(Vec::new());
    };
    let mut tree = catalog.sibling(root, SNAP_META_SUBTYPE, physical);
    let mut found = Vec::new();
    let invalid = (ApfsStatus::Failed, "invalid APFS snapshot metadata record");
    tree.visit_range(
        source,
        0,
        CATALOG_OID_MASK,
        &mut |object, kind, key, value| {
            if kind != SNAP_METADATA_RECORD {
                return Ok(false);
            }
            if key.len() != 8 || value.len() < 50 {
                return Err(invalid);
            }
            let name_len = usize::from(u16_at(value, 48));
            let name = value
                .get(50..50 + name_len)
                .and_then(|name| name.strip_suffix(&[0]))
                .and_then(|name| std::str::from_utf8(name).ok())
                .ok_or(invalid)?;
            if found.len() >= 4096 {
                return Err((ApfsStatus::Partial, "snapshot count limit exceeded"));
            }
            found.push(ApfsSnapshot {
                xid: u64_at(key, 0) & CATALOG_OID_MASK,
                name: name.into(),
                superblock_block: u64_at(value, 8),
                create_time_unix_ns: u64_at(value, 16),
                change_time_unix_ns: u64_at(value, 24),
                flags: u32_at(value, 44),
                record: object,
            });
            Ok(false)
        },
    )?;
    found.sort_by_key(|snapshot| snapshot.xid);
    Ok(found)
}

fn open_target(
    source: &mut (impl Read + Seek),
    inventory: &ApfsReport,
    target: ApfsTarget,
) -> std::result::Result<Catalog, CatalogError> {
    let Some(xid) = target.snapshot_xid else {
        return Catalog::open(source, inventory, target.volume_oid);
    };
    let snapshot = all_snapshots(source, inventory, target.volume_oid)?
        .into_iter()
        .find(|snapshot| snapshot.xid == xid)
        .ok_or((
            ApfsStatus::Failed,
            "no snapshot with the requested transaction identifier",
        ))?;
    Catalog::open_at(
        source,
        inventory,
        target.volume_oid,
        Some(SnapshotRoot {
            superblock_block: snapshot.superblock_block,
            xid,
        }),
    )
}

struct Xattr {
    name: String,
    flags: u16,
    data: Vec<u8>,
}

#[derive(Default)]
struct InodeRecords {
    object: Option<ApfsObject>,
    value: Vec<u8>,
    xattrs: Vec<Xattr>,
    entries: Vec<(String, u64, u16)>,
}

impl InodeRecords {
    fn mode(&self) -> u16 {
        u16_at(&self.value, 80)
    }

    fn xattr(&self, name: &str) -> Option<&Xattr> {
        self.xattrs.iter().find(|xattr| xattr.name == name)
    }
}

fn load(
    catalog: &mut Catalog,
    source: &mut (impl Read + Seek),
    inode: u64,
    with_entries: bool,
) -> std::result::Result<InodeRecords, CatalogError> {
    let mut records = InodeRecords::default();
    let hashed = catalog.hashed_names;
    let invalid_xattr = (ApfsStatus::Failed, "invalid APFS extended attribute record");
    catalog.visit(source, inode, &mut |object, kind, key, value| {
        match kind {
            INODE_RECORD => {
                if records.object.is_some() || key.len() != 8 || value.len() < INODE_FIXED_SIZE {
                    return Err((ApfsStatus::Failed, "invalid or duplicate APFS inode record"));
                }
                records.object = Some(object);
                records.value = value.to_vec();
            }
            XATTR_RECORD => {
                if key.len() < 12 || usize::from(u16_at(key, 8)) != key.len() - 10 {
                    return Err(invalid_xattr);
                }
                let name = key[10..].strip_suffix(&[0]).ok_or(invalid_xattr)?;
                let name = std::str::from_utf8(name).map_err(|_| invalid_xattr)?;
                if value.len() < 4 || usize::from(u16_at(value, 2)) != value.len() - 4 {
                    return Err(invalid_xattr);
                }
                if records.xattrs.len() >= MAX_XATTRS {
                    return Err((ApfsStatus::Partial, "extended attribute limit exceeded"));
                }
                records.xattrs.push(Xattr {
                    name: name.into(),
                    flags: u16_at(value, 0),
                    data: value[4..].to_vec(),
                });
            }
            DIRECTORY_RECORD if with_entries => {
                let entry = apfs::directory_entry(object, key, value, hashed)?;
                if records.entries.len() >= MAX_DIRECTORY_ENTRIES {
                    return Err((ApfsStatus::Partial, "directory entry limit exceeded"));
                }
                records
                    .entries
                    .push((entry.name, entry.inode, entry.file_type));
            }
            _ => {}
        }
        Ok(false)
    })?;
    if records.object.is_none() {
        return Err((ApfsStatus::Failed, "requested APFS inode was not found").into());
    }
    Ok(records)
}

pub fn file_type_name(mode_or_dtype: u16, from_mode: bool) -> &'static str {
    let kind = if from_mode {
        mode_or_dtype >> 12
    } else {
        mode_or_dtype & 0xf
    };
    match kind {
        1 => "fifo",
        2 => "character_device",
        4 => "directory",
        6 => "block_device",
        8 => "regular",
        10 => "symlink",
        12 => "socket",
        14 => "whiteout",
        _ => "unknown",
    }
}

/// List a directory selected by path, in on-disk order.
pub fn list_path(
    source: &mut (impl Read + Seek),
    target: ApfsTarget,
    path: &str,
    offset: usize,
    limit: usize,
) -> Result<ApfsListing> {
    let resolved = resolve_path(source, target, path, true)?;
    let mut listing = ApfsListing {
        status: ApfsStatus::Failed,
        target: resolved.target,
        inode: resolved.inode.unwrap_or(0),
        entries: Vec::new(),
        total_entries: 0,
        offset,
        next_offset: None,
        seal_verified_nodes: 0,
        reason: None,
    };
    let Some(inode) = resolved
        .inode
        .filter(|_| resolved.status == ApfsStatus::Complete)
    else {
        listing.status = resolved.status;
        listing.reason = resolved.reason;
        return Ok(listing);
    };
    if resolved.file_type != Some("directory") {
        listing.reason = Some("path does not name a directory".into());
        return Ok(listing);
    }
    list_inode(source, resolved.target, inode, offset, limit)
}

/// List a directory selected by inode.
pub fn list_inode(
    source: &mut (impl Read + Seek),
    target: ApfsTarget,
    inode: u64,
    offset: usize,
    limit: usize,
) -> Result<ApfsListing> {
    let mut listing = ApfsListing {
        status: ApfsStatus::Failed,
        target,
        inode,
        entries: Vec::new(),
        total_entries: 0,
        offset,
        next_offset: None,
        seal_verified_nodes: 0,
        reason: None,
    };
    if !(1..=MAX_LIST_PAGE).contains(&limit) {
        listing.reason = Some(format!("listing page limit must be 1..={MAX_LIST_PAGE}"));
        return Ok(listing);
    }
    let inventory = apfs::inspect(source)?;
    let mut verified = 0;
    let loaded = open_target(source, &inventory, target).and_then(|mut catalog| {
        let records = load(&mut catalog, source, inode, true);
        verified = catalog.verified_nodes;
        records
    });
    listing.seal_verified_nodes = verified;
    let records = match loaded {
        Ok(records) => records,
        Err(error) => {
            let (status, reason) = structure(error)?;
            listing.status = status;
            listing.reason = Some(reason.into());
            return Ok(listing);
        }
    };
    if records.mode() & 0xf000 != 0x4000 {
        listing.reason = Some("inode is not a directory".into());
        return Ok(listing);
    }
    listing.status = ApfsStatus::Complete;
    listing.total_entries = records.entries.len();
    let end = offset.saturating_add(limit).min(records.entries.len());
    if offset < records.entries.len() {
        listing.entries = records.entries[offset..end]
            .iter()
            .map(|(name, inode, dtype)| ApfsListEntry {
                name: name.clone(),
                inode: *inode,
                file_type: file_type_name(*dtype, false),
            })
            .collect();
    }
    listing.next_offset = (end < records.entries.len()).then_some(end);
    Ok(listing)
}

fn names_match(stored: &str, wanted: &str, case_insensitive: bool) -> bool {
    stored == wanted || (case_insensitive && stored.to_lowercase() == wanted.to_lowercase())
}

/// Resolve a slash-separated path from the volume root. Symlinks in
/// intermediate components are followed within the volume; firmlinks are
/// followed into the volume group's data volume when `follow_firmlinks`.
pub fn resolve_path(
    source: &mut (impl Read + Seek),
    target: ApfsTarget,
    path: &str,
    follow_firmlinks: bool,
) -> Result<ApfsPathReport> {
    let mut report = ApfsPathReport {
        status: ApfsStatus::Failed,
        requested_path: path.into(),
        target,
        checkpoint_xid: None,
        inode: None,
        parent_inode: None,
        file_type: None,
        size: None,
        compressed: None,
        symlink_target: None,
        firmlinks: Vec::new(),
        resolved_path: None,
        reason: None,
    };
    if path.len() > MAX_PATH_BYTES {
        report.reason = Some(format!("path exceeds {MAX_PATH_BYTES} bytes"));
        return Ok(report);
    }
    let inventory = apfs::inspect(source)?;
    report.checkpoint_xid = inventory
        .selected_checkpoint
        .as_ref()
        .map(|cp| cp.superblock.xid);
    let group_data_volume = data_volume_for(source, &inventory, target.volume_oid)?;
    let mut pending: Vec<String> = components(path).into_iter().rev().collect();
    let mut stack: Vec<(String, u64)> = Vec::new();
    let mut current = target;
    let mut catalog = match open_target(source, &inventory, current) {
        Ok(catalog) => catalog,
        Err(error) => {
            let (status, reason) = structure(error)?;
            report.status = status;
            report.reason = Some(reason.into());
            return Ok(report);
        }
    };
    let case_insensitive = |oid: u64| {
        inventory
            .volumes
            .iter()
            .find(|v| v.oid == oid)
            .and_then(|v| v.metadata.as_ref())
            .is_some_and(|m| m.incompatible_features & 1 != 0)
    };
    let mut hops = 0;
    let mut inode = APFS_ROOT_INODE;
    let mut records = match load(&mut catalog, source, inode, true) {
        Ok(records) => records,
        Err(error) => {
            let (status, reason) = structure(error)?;
            report.status = status;
            report.reason = Some(reason.into());
            return Ok(report);
        }
    };
    let mut walked = 0usize;
    while let Some(component) = pending.pop() {
        walked += 1;
        if walked > MAX_RESOLVE_COMPONENTS {
            report.reason = Some(format!(
                "path resolution exceeds {MAX_RESOLVE_COMPONENTS} components (links in the \
                 path expand it)"
            ));
            report.resolved_path = Some(join(&stack));
            return Ok(report);
        }
        if component == ".." {
            stack.pop();
            inode = stack.last().map_or(APFS_ROOT_INODE, |(_, i)| *i);
        } else {
            if records.mode() & 0xf000 != 0x4000 {
                report.reason = Some(format!("{component}: parent is not a directory"));
                return Ok(report);
            }
            let insensitive = case_insensitive(current.volume_oid);
            let found = records
                .entries
                .iter()
                .find(|(name, _, _)| name == &component)
                .or_else(|| {
                    records
                        .entries
                        .iter()
                        .find(|(name, _, _)| names_match(name, &component, insensitive))
                })
                .map(|(name, inode, _)| (name.clone(), *inode));
            let Some((name, child)) = found else {
                report.inode = None;
                report.reason = Some(format!("{component}: no such entry"));
                report.resolved_path = Some(join(&stack));
                return Ok(report);
            };
            stack.push((name, child));
            inode = child;
        }
        records = match load(&mut catalog, source, inode, true) {
            Ok(records) => records,
            Err(error) => {
                let (status, reason) = structure(error)?;
                report.status = status;
                report.reason = Some(reason.into());
                return Ok(report);
            }
        };
        let is_last = pending.is_empty();
        if records.mode() & 0xf000 == 0xa000 {
            let link = match records
                .xattr(SYMLINK_XATTR)
                .map(|x| link_target(&x.data, "symbolic link"))
                .transpose()
            {
                Ok(link) => link,
                Err(reason) => {
                    report.reason = Some(reason);
                    report.resolved_path = Some(join(&stack));
                    return Ok(report);
                }
            };
            if is_last {
                report.symlink_target = link;
                break;
            }
            let Some(link) = link else {
                report.reason = Some("symlink lacks its target attribute".into());
                return Ok(report);
            };
            hops += 1;
            if hops > MAX_LINK_HOPS {
                report.reason = Some("too many symbolic links".into());
                return Ok(report);
            }
            stack.pop();
            if link.starts_with('/') {
                stack.clear();
            }
            for part in components(&link).into_iter().rev() {
                pending.push(part);
            }
            inode = stack.last().map_or(APFS_ROOT_INODE, |(_, i)| *i);
            records = match load(&mut catalog, source, inode, true) {
                Ok(records) => records,
                Err(error) => {
                    let (status, reason) = structure(error)?;
                    report.status = status;
                    report.reason = Some(reason.into());
                    return Ok(report);
                }
            };
            continue;
        }
        if follow_firmlinks
            && records.mode() & 0xf000 == 0x4000
            && let Some(firmlink) = records.xattr(FIRMLINK_XATTR)
            && let Some(data_volume) = group_data_volume
            && current.snapshot_xid.is_none()
        {
            let to = match link_target(&firmlink.data, "firmlink") {
                Ok(to) => to,
                Err(reason) => {
                    report.reason = Some(reason);
                    report.resolved_path = Some(join(&stack));
                    return Ok(report);
                }
            };
            hops += 1;
            if hops > MAX_LINK_HOPS {
                report.reason = Some("too many firmlinks".into());
                return Ok(report);
            }
            report.firmlinks.push(ApfsFirmlink {
                from_volume_oid: current.volume_oid,
                from_path: join(&stack),
                to_volume_oid: data_volume,
                to_path: format!("/{}", components(&to).join("/")),
            });
            current = ApfsTarget {
                volume_oid: data_volume,
                snapshot_xid: None,
            };
            catalog = match open_target(source, &inventory, current) {
                Ok(catalog) => catalog,
                Err(error) => {
                    let (status, reason) = structure(error)?;
                    report.status = status;
                    report.reason = Some(reason.into());
                    return Ok(report);
                }
            };
            stack.clear();
            for part in components(&to).into_iter().rev() {
                pending.push(part);
            }
            inode = APFS_ROOT_INODE;
            records = match load(&mut catalog, source, inode, true) {
                Ok(records) => records,
                Err(error) => {
                    let (status, reason) = structure(error)?;
                    report.status = status;
                    report.reason = Some(reason.into());
                    return Ok(report);
                }
            };
        }
    }
    report.status = ApfsStatus::Complete;
    report.target = current;
    report.inode = Some(inode);
    report.parent_inode = Some(u64_at(&records.value, 0));
    report.file_type = Some(file_type_name(records.mode(), true));
    report.resolved_path = Some(join(&stack));
    if records.mode() & 0xf000 == 0x8000 {
        let compressed = u32_at(&records.value, 68) & UF_COMPRESSED != 0
            || records.xattr(decmpfs::DECMPFS_XATTR).is_some();
        report.compressed = Some(compressed);
        report.size = if compressed {
            records
                .xattr(decmpfs::DECMPFS_XATTR)
                .filter(|x| x.flags & XATTR_DATA_EMBEDDED != 0)
                .and_then(|x| decmpfs::parse_header(&x.data).ok())
                .map(|h| h.uncompressed_size)
        } else {
            parse_inode(inode, &records.value).ok().map(|i| i.size)
        };
    }
    Ok(report)
}

fn components(path: &str) -> Vec<String> {
    path.split('/')
        .filter(|part| !part.is_empty() && *part != ".")
        .map(str::to_owned)
        .collect()
}

fn join(stack: &[(String, u64)]) -> String {
    let mut path = String::from("/");
    path.push_str(
        &stack
            .iter()
            .map(|(name, _)| name.as_str())
            .collect::<Vec<_>>()
            .join("/"),
    );
    path
}

/// The data-role volume sharing `volume_oid`'s volume group, if any.
fn data_volume_for(
    source: &mut (impl Read + Seek),
    inventory: &ApfsReport,
    volume_oid: u64,
) -> Result<Option<u64>> {
    let Some(block_size) = inventory.geometry.as_ref().map(|g| g.block_size as usize) else {
        return Ok(None);
    };
    let mut groups: HashMap<u64, ([u8; 16], u16)> = HashMap::new();
    let mut buffer = vec![0; block_size];
    for volume in &inventory.volumes {
        let (Some(superblock), Some(metadata)) = (volume.superblock, &volume.metadata) else {
            continue;
        };
        source.seek(SeekFrom::Start(superblock.byte_offset))?;
        source.read_exact(&mut buffer)?;
        let mut group = [0; 16];
        group.copy_from_slice(&buffer[1008..1024]);
        groups.insert(volume.oid, (group, metadata.role));
    }
    let Some((group, _)) = groups.get(&volume_oid).copied() else {
        return Ok(None);
    };
    if group == [0; 16] {
        return Ok(None);
    }
    Ok(groups
        .iter()
        .filter(|(oid, (g, role))| **oid != volume_oid && *g == group && role >> 6 == 1)
        .map(|(oid, _)| *oid)
        .min())
}

#[derive(Clone, Copy)]
struct InodeInfo {
    private_id: u64,
    internal_flags: u64,
    bsd_flags: u32,
    mode: u16,
    size: u64,
    has_stream: bool,
}

fn parse_inode(inode: u64, value: &[u8]) -> std::result::Result<InodeInfo, TreeError> {
    let invalid = (ApfsStatus::Failed, "invalid APFS inode extended fields");
    let mut info = InodeInfo {
        private_id: u64_at(value, 8),
        internal_flags: u64_at(value, 48),
        bsd_flags: u32_at(value, 68),
        mode: u16_at(value, 80),
        size: 0,
        has_stream: false,
    };
    if info.private_id == 0 || info.private_id > CATALOG_OID_MASK {
        return Err((ApfsStatus::Failed, "invalid APFS inode private identifier"));
    }
    let _ = inode;
    let xfields = &value[INODE_FIXED_SIZE..];
    if xfields.is_empty() {
        return Ok(info);
    }
    if xfields.len() < 4 {
        return Err(invalid);
    }
    let count = usize::from(u16_at(xfields, 0));
    let data_start = 4 + 4 * count;
    let data = xfields.get(data_start..).ok_or(invalid)?;
    if usize::from(u16_at(xfields, 2)) > data.len() {
        return Err(invalid);
    }
    let mut cursor = 0;
    for field in xfields[4..data_start].chunks_exact(4) {
        let kind = field[0];
        let size = usize::from(u16_at(field, 2));
        let field_data = data.get(cursor..cursor + size).ok_or(invalid)?;
        cursor += size.next_multiple_of(8);
        if kind == 8 {
            if size != 40 {
                return Err(invalid);
            }
            info.size = u64_at(field_data, 0);
            info.has_stream = true;
        }
    }
    Ok(info)
}

#[derive(Clone, Copy, Debug)]
struct Extent {
    logical: u64,
    length: u64,
    /// Zero marks a hole.
    physical_block: u64,
    crypto_id: u64,
}

/// Collect the data extents of a stream identifier (a file's private ID or
/// an attribute stream's object ID).
fn stream_extents(
    catalog: &mut Catalog,
    source: &mut (impl Read + Seek),
    stream_id: u64,
) -> std::result::Result<Vec<Extent>, CatalogError> {
    let mut extents = Vec::new();
    let invalid = (ApfsStatus::Failed, "invalid APFS file extent record");
    let push = |extents: &mut Vec<Extent>, extent: Extent| {
        if extents.len() >= MAX_FILE_EXTENTS {
            return Err((ApfsStatus::Partial, "APFS file extent limit exceeded"));
        }
        extents.push(extent);
        Ok(false)
    };
    if let Some(fext_root) = catalog.trees.fext_root {
        let mut tree = catalog.sibling(fext_root, FEXT_TREE_SUBTYPE, true);
        tree.visit(source, stream_id, &mut |_, _, key, value| {
            if key.len() != 16 || value.len() != 16 {
                return Err(invalid);
            }
            let flags_len = u64_at(value, 0);
            push(
                &mut extents,
                Extent {
                    logical: u64_at(key, 8),
                    length: flags_len & ((1 << 56) - 1),
                    physical_block: u64_at(value, 8),
                    crypto_id: 0,
                },
            )
        })?;
    }
    catalog.visit(source, stream_id, &mut |_, kind, key, value| {
        if kind != FILE_EXTENT_RECORD {
            return Ok(false);
        }
        if key.len() != 16 || value.len() != 24 {
            return Err(invalid);
        }
        let flags_len = u64_at(value, 0);
        push(
            &mut extents,
            Extent {
                logical: u64_at(key, 8),
                length: flags_len & ((1 << 56) - 1),
                physical_block: u64_at(value, 8),
                crypto_id: u64_at(value, 16),
            },
        )
    })?;
    extents.sort_unstable_by_key(|extent| extent.logical);
    Ok(extents)
}

fn validate_extents(
    extents: &[Extent],
    geometry: apfs::Geometry,
) -> std::result::Result<(), TreeError> {
    let invalid = (
        ApfsStatus::Failed,
        "APFS data extents overlap or exceed the container",
    );
    let block = u64::from(geometry.block_size);
    let mut end = 0u64;
    for extent in extents {
        if extent.length == 0 || extent.logical < end || !extent.logical.is_multiple_of(block) {
            return Err(invalid);
        }
        end = extent.logical.checked_add(extent.length).ok_or(invalid)?;
        if extent.physical_block != 0 {
            let start = extent.physical_block.checked_mul(block).ok_or(invalid)?;
            if start
                .checked_add(extent.length)
                .is_none_or(|stop| stop > geometry.length)
            {
                return Err(invalid);
            }
        }
    }
    Ok(())
}

/// Bytes of output a stream may give for each distinct byte it reads from
/// the image, past [`OUTPUT_ALLOWANCE`]. Holes, and blocks that several
/// extents read, are output no stored byte stands for: without this bound
/// a KiB-scale image wrote and hashed tens of GiB per call (C1-F1).
const OUTPUT_PER_STORED_BYTE: u64 = 64;
/// Output any stream may give beyond its ratio, so sparse files of real
/// volumes (preallocated databases, disk-image bands) stay readable.
const OUTPUT_ALLOWANCE: u64 = 1 << 30;

/// Refuse a stream of `size` bytes whose output is out of proportion to
/// the distinct bytes of the image its extents read: each byte counted once,
/// and only bytes the image file actually holds.
fn check_proportion(
    source: &mut impl Seek,
    extents: &[Extent],
    size: u64,
    block_size: u64,
) -> std::result::Result<(), ReadError> {
    let image_end = source.seek(SeekFrom::End(0))?;
    let mut ranges: Vec<(u64, u64)> = extents
        .iter()
        .filter(|extent| extent.physical_block != 0 && extent.logical < size)
        .filter_map(|extent| {
            let length = extent.length.min(size - extent.logical);
            let start = extent.physical_block.checked_mul(block_size)?;
            let end = start.saturating_add(length).min(image_end);
            (start < end).then_some((start, end))
        })
        .collect();
    ranges.sort_unstable();
    let (mut stored, mut reach) = (0u64, 0u64);
    for (start, end) in ranges {
        if end > reach {
            stored += end - start.max(reach);
            reach = end;
        }
    }
    let bound = stored
        .saturating_mul(OUTPUT_PER_STORED_BYTE)
        .saturating_add(OUTPUT_ALLOWANCE);
    if size > bound {
        return Err((
            ApfsStatus::Unsupported,
            "APFS file is out of proportion to the bytes the image stores for it: holes and \
             blocks read more than once would exceed 64 output bytes per stored byte plus 1 GiB",
        )
            .into());
    }
    Ok(())
}

/// Random access to a logical stream assembled from extents; holes read as zeros.
struct ExtentReader<'a, S> {
    source: &'a mut S,
    extents: Vec<Extent>,
    size: u64,
    block_size: u64,
    hole_bytes: u64,
}

impl<S: Read + Seek> ForkSource for ExtentReader<'_, S> {
    fn fork_len(&self) -> u64 {
        self.size
    }

    fn read_fork(&mut self, offset: u64, buffer: &mut [u8]) -> io::Result<()> {
        let end = offset
            .checked_add(buffer.len() as u64)
            .filter(|end| *end <= self.size)
            .ok_or(io::ErrorKind::UnexpectedEof)?;
        let mut position = offset;
        while position < end {
            let index = self
                .extents
                .partition_point(|extent| extent.logical <= position);
            let current = index
                .checked_sub(1)
                .map(|i| self.extents[i])
                .filter(|extent| position < extent.logical + extent.length);
            let out = (position - offset) as usize;
            match current {
                Some(extent) if extent.physical_block != 0 => {
                    let stop = end.min(extent.logical + extent.length);
                    let within = position - extent.logical;
                    self.source.seek(SeekFrom::Start(
                        extent.physical_block * self.block_size + within,
                    ))?;
                    let count = (stop - position) as usize;
                    self.source.read_exact(&mut buffer[out..out + count])?;
                    position = stop;
                }
                other => {
                    let next = other
                        .map(|extent| extent.logical + extent.length)
                        .or_else(|| self.extents.get(index).map(|extent| extent.logical))
                        .unwrap_or(end);
                    let stop = end.min(next.max(position + 1));
                    buffer[out..out + (stop - position) as usize].fill(0);
                    self.hole_bytes += stop - position;
                    position = stop;
                }
            }
        }
        Ok(())
    }
}

/// Stream a file's contents: ordinary, sparse, cloned, or decmpfs-compressed.
/// Nothing is written unless the catalog records validate; an I/O error after
/// writing starts leaves a partial output that callers must discard.
pub fn read_file(
    source: &mut (impl Read + Seek),
    target: ApfsTarget,
    inode: u64,
    max_bytes: u64,
    output: &mut dyn Write,
) -> Result<ApfsReadReport> {
    let mut report = ApfsReadReport {
        status: ApfsStatus::Failed,
        target,
        inode,
        checkpoint_xid: None,
        inode_object: None,
        file_type: None,
        size: None,
        storage: None,
        private_id: None,
        cloned: false,
        sparse: false,
        compression: None,
        extent_count: 0,
        hole_bytes: 0,
        encryption: "none",
        bytes_written: 0,
        seal_verified_nodes: 0,
        reason: None,
    };
    if inode == 0 || inode > CATALOG_OID_MASK {
        report.reason = Some("invalid APFS inode identifier".into());
        return Ok(report);
    }
    let inventory = apfs::inspect(source)?;
    report.checkpoint_xid = inventory
        .selected_checkpoint
        .as_ref()
        .map(|cp| cp.superblock.xid);
    if let Some(metadata) = inventory
        .volumes
        .iter()
        .find(|v| v.oid == target.volume_oid)
        .and_then(|v| v.metadata.as_ref())
        && metadata.flags & 9 != 1
    {
        report.status = ApfsStatus::Unsupported;
        report.encryption = "encrypted";
        report.reason = Some(
            "volume is encrypted; data is not decrypted and no key recovery is attempted".into(),
        );
        return Ok(report);
    }
    let result = read_inner(
        source,
        &inventory,
        target,
        inode,
        max_bytes,
        output,
        &mut report,
    );
    match result {
        Ok(()) => report.status = ApfsStatus::Complete,
        Err(ReadError::Catalog(CatalogError::Io(error))) => return Err(error),
        Err(ReadError::Catalog(CatalogError::Structure((status, reason)))) => {
            report.status = status;
            report.reason = Some(reason.into());
        }
        Err(ReadError::Decmpfs(DecmpfsError::Io(error))) => return Err(error.into()),
        Err(ReadError::Decmpfs(DecmpfsError::Unsupported(reason))) => {
            report.status = ApfsStatus::Unsupported;
            report.reason = Some(reason);
        }
        Err(ReadError::Decmpfs(DecmpfsError::Limit(_))) => {
            report.status = ApfsStatus::Partial;
            report.reason = Some("file exceeds the extraction byte limit".into());
        }
        Err(ReadError::Decmpfs(DecmpfsError::Invalid(reason))) => {
            report.status = ApfsStatus::Failed;
            report.reason = Some(reason);
        }
        Err(ReadError::Io(error)) => return Err(error.into()),
    }
    Ok(report)
}

enum ReadError {
    Catalog(CatalogError),
    Decmpfs(DecmpfsError),
    Io(io::Error),
}

impl From<CatalogError> for ReadError {
    fn from(error: CatalogError) -> Self {
        Self::Catalog(error)
    }
}

impl From<TreeError> for ReadError {
    fn from(error: TreeError) -> Self {
        Self::Catalog(CatalogError::Structure(error))
    }
}

impl From<io::Error> for ReadError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

fn read_inner(
    source: &mut (impl Read + Seek),
    inventory: &ApfsReport,
    target: ApfsTarget,
    inode: u64,
    max_bytes: u64,
    output: &mut dyn Write,
    report: &mut ApfsReadReport,
) -> std::result::Result<(), ReadError> {
    let mut catalog = open_target(source, inventory, target)?;
    let geometry = catalog.geometry;
    let records = load(&mut catalog, source, inode, false)?;
    report.seal_verified_nodes = catalog.verified_nodes;
    report.inode_object = records.object;
    let info = parse_inode(inode, &records.value)?;
    report.file_type = Some(file_type_name(info.mode, true));
    report.private_id = Some(info.private_id);
    report.cloned = info.private_id != inode
        || info.internal_flags & (INODE_WAS_CLONED | INODE_WAS_EVER_CLONED) != 0;
    report.sparse = info.internal_flags & INODE_IS_SPARSE != 0;
    if info.mode & 0xf000 != 0x8000 {
        return Err((
            ApfsStatus::Unsupported,
            "file data can only be read from regular file inodes",
        )
            .into());
    }
    let compressed = info.bsd_flags & UF_COMPRESSED != 0;
    if let Some(attribute) = records.xattr(decmpfs::DECMPFS_XATTR).filter(|_| compressed) {
        report.storage = Some("decmpfs");
        let attribute_bytes = xattr_bytes(&mut catalog, source, attribute, geometry)?;
        let header = decmpfs::parse_header(&attribute_bytes).map_err(ReadError::Decmpfs)?;
        report.compression = Some(header);
        report.size = Some(header.uncompressed_size);
        let mut counted = CountingWriter {
            inner: output,
            count: 0,
        };
        let result = if header.storage == decmpfs::DecmpfsStorage::ResourceFork {
            let fork = records.xattr(decmpfs::RESOURCE_FORK_XATTR).ok_or((
                ApfsStatus::Failed,
                "compressed file lacks its resource fork",
            ))?;
            if fork.flags & XATTR_DATA_STREAM != 0 {
                let (stream_id, size) = xattr_stream(fork)?;
                let extents = stream_extents(&mut catalog, source, stream_id)?;
                check_crypto(&extents, report)?;
                validate_extents(&extents, geometry)?;
                check_proportion(source, &extents, size, u64::from(geometry.block_size))?;
                report.extent_count = extents.len();
                let mut reader = ExtentReader {
                    source,
                    extents,
                    size,
                    block_size: u64::from(geometry.block_size),
                    hole_bytes: 0,
                };
                decmpfs::decode(
                    &header,
                    &attribute_bytes,
                    Some(&mut reader as &mut dyn ForkSource),
                    max_bytes,
                    &mut counted,
                )
            } else {
                let mut bytes: &[u8] = &fork.data;
                decmpfs::decode(
                    &header,
                    &attribute_bytes,
                    Some(&mut bytes as &mut dyn ForkSource),
                    max_bytes,
                    &mut counted,
                )
            }
        } else {
            decmpfs::decode(&header, &attribute_bytes, None, max_bytes, &mut counted)
        };
        report.bytes_written = counted.count;
        result.map_err(ReadError::Decmpfs)?;
        return Ok(());
    }
    if compressed {
        return Err((
            ApfsStatus::Failed,
            "compressed file lacks its com.apple.decmpfs attribute",
        )
            .into());
    }
    report.size = Some(info.size);
    if !info.has_stream || info.size == 0 {
        report.storage = Some("empty");
        return Ok(());
    }
    report.storage = Some("extents");
    if info.size > max_bytes {
        return Err((
            ApfsStatus::Partial,
            "file exceeds the extraction byte limit",
        )
            .into());
    }
    let extents = stream_extents(&mut catalog, source, info.private_id)?;
    check_crypto(&extents, report)?;
    validate_extents(&extents, geometry)?;
    report.extent_count = extents.len();
    check_proportion(source, &extents, info.size, u64::from(geometry.block_size))?;
    let mut reader = ExtentReader {
        source,
        extents,
        size: info.size,
        block_size: u64::from(geometry.block_size),
        hole_bytes: 0,
    };
    let mut buffer = vec![0; COPY_BUFFER.min(info.size as usize)];
    let mut position = 0;
    while position < info.size {
        let count = (info.size - position).min(buffer.len() as u64) as usize;
        reader.read_fork(position, &mut buffer[..count])?;
        output.write_all(&buffer[..count])?;
        position += count as u64;
        report.bytes_written = position;
    }
    report.hole_bytes = reader.hole_bytes;
    Ok(())
}

fn check_crypto(
    extents: &[Extent],
    report: &mut ApfsReadReport,
) -> std::result::Result<(), TreeError> {
    if extents.iter().any(|extent| extent.crypto_id != 0) {
        report.encryption = "encrypted";
        return Err((
            ApfsStatus::Unsupported,
            "file extents are encrypted; no decryption or key recovery is attempted",
        ));
    }
    Ok(())
}

fn xattr_stream(xattr: &Xattr) -> std::result::Result<(u64, u64), TreeError> {
    if xattr.data.len() != 48 {
        return Err((
            ApfsStatus::Failed,
            "invalid extended attribute stream record",
        ));
    }
    Ok((u64_at(&xattr.data, 0), u64_at(&xattr.data, 8)))
}

/// Read an attribute's full value, embedded or from its data stream.
fn xattr_bytes(
    catalog: &mut Catalog,
    source: &mut (impl Read + Seek),
    xattr: &Xattr,
    geometry: apfs::Geometry,
) -> std::result::Result<Vec<u8>, ReadError> {
    if xattr.flags & XATTR_DATA_STREAM == 0 {
        return Ok(xattr.data.clone());
    }
    let (stream_id, size) = xattr_stream(xattr)?;
    if size > MAX_XATTR_STREAM_BYTES {
        return Err((
            ApfsStatus::Unsupported,
            "extended attribute stream is too large",
        )
            .into());
    }
    let extents = stream_extents(catalog, source, stream_id)?;
    validate_extents(&extents, geometry)?;
    check_proportion(source, &extents, size, u64::from(geometry.block_size))?;
    let mut reader = ExtentReader {
        source,
        extents,
        size,
        block_size: u64::from(geometry.block_size),
        hole_bytes: 0,
    };
    let mut bytes = vec![0; size as usize];
    reader.read_fork(0, &mut bytes)?;
    Ok(bytes)
}

struct CountingWriter<'a> {
    inner: &'a mut dyn Write,
    count: u64,
}

impl Write for CountingWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let written = self.inner.write(bytes)?;
        self.count += written as u64;
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

#[cfg(test)]
mod proportion_tests {
    use super::*;

    const BLOCK: u64 = 4096;

    fn extent(logical: u64, length: u64, physical_block: u64) -> Extent {
        Extent {
            logical,
            length,
            physical_block,
            crypto_id: 0,
        }
    }

    fn refused(result: std::result::Result<(), ReadError>) -> bool {
        matches!(
            result,
            Err(ReadError::Catalog(CatalogError::Structure((
                ApfsStatus::Unsupported,
                _
            ))))
        )
    }

    /// C1-F1 aliasing: 2,000 extents that all read the same 1 MiB of a
    /// 1 MiB image are 2 GiB of output from 1 MiB stored.
    #[test]
    fn extents_that_reuse_blocks_count_them_once() {
        let mut image = io::Cursor::new(vec![0u8; 1 << 20]);
        let length = 255 * BLOCK;
        let reused: Vec<Extent> = (0..2_000).map(|i| extent(i * length, length, 1)).collect();
        let size = 2_000 * length;
        assert!(refused(check_proportion(&mut image, &reused, size, BLOCK)));
        // The same extents over distinct blocks of a large enough image pass:
        // here 255 of them, each one block, 1,020 KiB stored and output.
        let distinct: Vec<Extent> = (0..255).map(|i| extent(i * BLOCK, BLOCK, i + 1)).collect();
        check_proportion(&mut image, &distinct, 255 * BLOCK, BLOCK).unwrap_or_else(|_| panic!());
        // Ranges that overlap only in part count their union.
        let overlapping = [extent(0, 8 * BLOCK, 1), extent(8 * BLOCK, 8 * BLOCK, 5)];
        let stored = 12 * BLOCK;
        let limit = stored * OUTPUT_PER_STORED_BYTE + OUTPUT_ALLOWANCE;
        // Holes after the extents fill the rest of `size`.
        assert!(check_proportion(&mut image, &overlapping, limit, BLOCK).is_ok());
        assert!(refused(check_proportion(
            &mut image,
            &overlapping,
            limit + 1,
            BLOCK
        )));
    }

    /// Holes, and extents that point past the end of the image file, are
    /// not stored bytes.
    #[test]
    fn holes_and_bytes_past_the_image_are_not_stored() {
        let mut image = io::Cursor::new(vec![0u8; 64 * BLOCK as usize]);
        assert!(check_proportion(&mut image, &[], OUTPUT_ALLOWANCE, BLOCK).is_ok());
        assert!(refused(check_proportion(
            &mut image,
            &[],
            OUTPUT_ALLOWANCE + 1,
            BLOCK
        )));
        let past = [extent(0, 1 << 30, 1 << 20)];
        assert!(refused(check_proportion(&mut image, &past, 4 << 30, BLOCK)));
        let hole = [extent(0, 1 << 40, 0)];
        assert!(refused(check_proportion(&mut image, &hole, 4 << 30, BLOCK)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Security review M11: a link target is an attribute of up to about
    /// 64 KiB and was walked whole, component by component, for each of 16
    /// hops. A target longer than a path may be is refused.
    #[test]
    fn link_targets_longer_than_a_path_are_refused() {
        assert_eq!(
            link_target(b"usr/lib\0", "symbolic link").unwrap(),
            "usr/lib"
        );
        assert_eq!(link_target(b"usr/lib", "firmlink").unwrap(), "usr/lib");
        let longest = vec![b'a'; MAX_PATH_BYTES];
        assert_eq!(
            link_target(&longest, "symbolic link").unwrap().len(),
            MAX_PATH_BYTES
        );
        let hostile = "a/".repeat(30_000).into_bytes();
        let reason = link_target(&hostile, "symbolic link").unwrap_err();
        assert_eq!(
            reason,
            "symbolic link target is 60000 bytes, more than 4096"
        );
        const { assert!(MAX_RESOLVE_COMPONENTS >= MAX_PATH_BYTES / 2) };
    }
}
