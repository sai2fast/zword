use std::{
    fs::{self, File, OpenOptions},
    io::{BufWriter, ErrorKind, Read, Seek, SeekFrom, Write},
    path::Path,
};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{
    cil_store::{checked_file, digest},
    semantic_pack,
    store::{self, Materialization, object_directory, trust, validate_binary_id},
};

use super::{Inventory, serialized_size};

const VERSION: u32 = 1;
const MAX_CHUNKS: usize = 4096;
const MAX_PAYLOAD: u64 = 512 * 1024 * 1024;
const MAX_CHUNK: u64 = 320 * 1024;
const MAX_MANIFEST: u64 = 2 * 1024 * 1024;

#[derive(Serialize, Deserialize)]
struct Chunk {
    first: usize,
    count: usize,
    offset: u64,
    length: u64,
    sha256: String,
}

#[derive(Serialize, Deserialize)]
struct Manifest {
    version: u32,
    binary_id: String,
    section: String,
    total: usize,
    availability: Option<String>,
    partial_reasons: Vec<String>,
    chunks: Vec<Chunk>,
}

/// Query pages from a verified store snapshot, publishing the requested section once.
pub fn query_store(
    root: &Path,
    binary_id: &str,
    section: &str,
    offset: usize,
    limit: usize,
) -> Result<Value> {
    validate_binary_id(binary_id)?;
    ensure!(
        matches!(
            section,
            "records" | "ranges" | "flags" | "functions" | "names" | "types"
        ),
        "unknown i64 section"
    );
    ensure!((1..=256).contains(&limit), "i64 page limit must be 1..=256");
    let snapshot = store::open_snapshot(root, binary_id)?;
    let directory = object_directory(root, binary_id, false)?;
    let stem = format!("i64-inventory-v{VERSION}-{section}");
    let lookup = directory.join(format!("{stem}.id"));
    if !trust::admits_named(root, "i64-inventory", &lookup) {
        return Inventory::default().query(&snapshot, section, offset, limit);
    }
    let id = match read_lookup(root, &lookup) {
        Ok(id) => id,
        Err(error)
            if error
                .downcast_ref::<std::io::Error>()
                .is_some_and(|e| e.kind() == ErrorKind::NotFound) =>
        {
            let lock_path = directory.join(format!("{stem}.lock"));
            let lock = match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&lock_path)
            {
                Ok(file) => file,
                Err(error) if error.kind() == ErrorKind::AlreadyExists => {
                    checked_file(&lock_path, OpenOptions::new().write(true))?
                }
                Err(error) => return Err(error.into()),
            };
            lock.lock()?;
            match read_lookup(root, &lookup) {
                Ok(id) => id,
                Err(error)
                    if error
                        .downcast_ref::<std::io::Error>()
                        .is_some_and(|e| e.kind() == ErrorKind::NotFound) =>
                {
                    publish(
                        root, &directory, &lookup, &stem, binary_id, section, &snapshot,
                    )?;
                    read_lookup(root, &lookup)?
                }
                Err(error) => return Err(error),
            }
        }
        Err(error) => return Err(error),
    };
    read_page(
        root, &directory, &stem, &id, binary_id, section, offset, limit,
    )
}

fn read_lookup(root: &Path, path: &Path) -> Result<String> {
    let mut input = checked_file(path, OpenOptions::new().read(true))?;
    trust::admit_local_cached_file(root, path, &input)?;
    let mut bytes = Vec::new();
    Read::by_ref(&mut input).take(65).read_to_end(&mut bytes)?;
    let id = String::from_utf8(bytes)?;
    validate_binary_id(&id)?;
    Ok(id)
}

fn publish(
    root: &Path,
    directory: &Path,
    lookup: &Path,
    stem: &str,
    binary_id: &str,
    section: &str,
    snapshot: &Path,
) -> Result<()> {
    let staging = Materialization::new(root)?;
    let temp = staging.directory().join("inventory");
    let mut output = BufWriter::new(
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp)?,
    );
    let mut inventory = Inventory::default();
    let mut manifest = Manifest {
        version: VERSION,
        binary_id: binary_id.into(),
        section: section.into(),
        total: 0,
        availability: None,
        partial_reasons: Vec::new(),
        chunks: Vec::new(),
    };
    let mut payload = 0u64;
    loop {
        let page = inventory.query(snapshot, section, manifest.total, 256)?;
        if let Some(availability) = page["availability"].as_str() {
            manifest.availability = Some(availability.into());
        }
        if let Some(reasons) = page["partial_reasons"].as_array() {
            manifest.partial_reasons = reasons
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect();
        }
        let rows = page["rows"].as_array().context("missing inventory rows")?;
        if rows.is_empty() {
            break;
        }
        let encoded = serde_json::to_vec(rows)?;
        ensure!(
            encoded.len() as u64 <= MAX_CHUNK,
            "inventory chunk exceeds size limit"
        );
        if manifest.chunks.len() == MAX_CHUNKS || payload + encoded.len() as u64 > MAX_PAYLOAD {
            manifest
                .partial_reasons
                .push("inventory_cache_size_limit".into());
            break;
        }
        output.write_all(&encoded)?;
        manifest.chunks.push(Chunk {
            first: manifest.total,
            count: rows.len(),
            offset: payload,
            length: encoded.len() as u64,
            sha256: digest(&encoded),
        });
        manifest.total += rows.len();
        payload += encoded.len() as u64;
        if page["next_offset"].is_null() {
            break;
        }
    }
    let encoded = serde_json::to_vec(&manifest)?;
    ensure!(
        encoded.len() as u64 <= MAX_MANIFEST,
        "inventory manifest exceeds size limit"
    );
    let id = digest(&encoded);
    semantic_pack::append_manifest(&mut output, payload, &encoded)?;
    output.flush()?;
    output.get_ref().sync_all()?;
    drop(output);
    let target = directory.join(format!("{stem}-{id}.bin"));
    match fs::hard_link(&temp, target) {
        Ok(()) => {}
        Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
        Err(error) => return Err(error.into()),
    }
    let temp_id = staging.directory().join("id");
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temp_id)?;
    file.write_all(id.as_bytes())?;
    file.sync_all()?;
    match fs::hard_link(&temp_id, lookup) {
        Ok(()) => {}
        Err(error) if error.kind() == ErrorKind::AlreadyExists => {}
        Err(error) => return Err(error.into()),
    }
    if let Ok(dir) = File::open(directory) {
        let _ = dir.sync_all();
    }
    trust::attest_named("i64-inventory", lookup);
    Ok(())
}

fn read_page(
    root: &Path,
    directory: &Path,
    stem: &str,
    id: &str,
    binary_id: &str,
    section: &str,
    offset: usize,
    limit: usize,
) -> Result<Value> {
    validate_binary_id(id)?;
    let path = directory.join(format!("{stem}-{id}.bin"));
    let mut file = checked_file(&path, OpenOptions::new().read(true))?;
    trust::admit_local_cached_file(root, &path, &file)?;
    let (payload, bytes) = semantic_pack::read_manifest(&mut file, MAX_MANIFEST)?;
    ensure!(digest(&bytes) == id, "inventory manifest digest mismatch");
    let manifest: Manifest = serde_json::from_slice(&bytes)?;
    ensure!(
        manifest.version == VERSION
            && manifest.binary_id == binary_id
            && manifest.section == section
            && manifest.chunks.len() <= MAX_CHUNKS
            && payload <= MAX_PAYLOAD,
        "invalid inventory manifest identity"
    );
    ensure!(
        manifest
            .availability
            .as_deref()
            .is_none_or(|a| a == "no_til_section")
            && manifest.partial_reasons.len() <= 8
            && manifest.partial_reasons.iter().all(|s| s.len() <= 128),
        "invalid inventory metadata"
    );
    let (mut expected_row, mut expected_offset) = (0usize, 0u64);
    for chunk in &manifest.chunks {
        validate_binary_id(&chunk.sha256)?;
        ensure!(
            chunk.first == expected_row
                && (1..=256).contains(&chunk.count)
                && chunk.offset == expected_offset
                && (1..=MAX_CHUNK).contains(&chunk.length),
            "invalid inventory chunk bounds"
        );
        expected_row = expected_row
            .checked_add(chunk.count)
            .context("inventory row count overflow")?;
        expected_offset = expected_offset
            .checked_add(chunk.length)
            .context("inventory size overflow")?;
    }
    ensure!(
        expected_row == manifest.total && expected_offset == payload,
        "incomplete inventory pack"
    );
    let start = offset.min(manifest.total);
    let mut rows = Vec::new();
    let mut size = 0usize;
    'chunks: for chunk in manifest
        .chunks
        .iter()
        .skip_while(|c| c.first + c.count <= start)
    {
        file.seek(SeekFrom::Start(chunk.offset))?;
        let mut bytes = vec![0; chunk.length as usize];
        file.read_exact(&mut bytes)?;
        ensure!(
            digest(&bytes) == chunk.sha256,
            "inventory chunk digest mismatch"
        );
        let decoded: Vec<Value> = serde_json::from_slice(&bytes)?;
        ensure!(
            decoded.len() == chunk.count,
            "inventory chunk row count mismatch"
        );
        for row in decoded.into_iter().skip(start.saturating_sub(chunk.first)) {
            let row_size =
                serialized_size(&row, 256 * 1024).context("inventory row exceeds size limit")?;
            if rows.len() == limit || (!rows.is_empty() && size + row_size > 256 * 1024) {
                break 'chunks;
            }
            size += row_size;
            rows.push(row);
        }
    }
    let next = start + rows.len();
    let mut page = json!({"source":"ida_database", "observation":"database_derived_not_original_file", "section":section, "offset":start, "total":manifest.total, "next_offset":(next < manifest.total).then_some(next), "rows":rows});
    if let Some(availability) = manifest.availability {
        page["availability"] = json!(availability);
    }
    if !manifest.partial_reasons.is_empty() {
        page["partial"] = json!(true);
        page["partial_reasons"] = json!(manifest.partial_reasons);
    }
    Ok(page)
}
