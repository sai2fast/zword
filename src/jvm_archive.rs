//! Class inventory in central-directory order for JVM sweeps.

use std::{
    fs::OpenOptions,
    io::{self, Read},
    path::Path,
};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use zip::{
    ZipReadOptions,
    read::{ArchiveOffset, Config as ZipConfig},
    result::ZipError,
    unstable::read::ZipIterable,
};

use crate::{
    artifact::{self, ArtifactKind, MAX_CLASS_BYTES},
    dex_store::checked_file,
    jvm::JvmError,
    jvm_store::{self, JvmInputCache},
    store::{self, Materialization},
};

const MAX_EXPANDED_CLASS_BYTES: u64 = 512 * 1024 * 1024;
pub(crate) const MAX_ARCHIVE_ENTRIES: usize = 1_000_000;
pub(crate) const MAX_CLASSES: usize = 4_096;
pub(crate) const MAX_ENTRY_NAME_BYTES: usize = 4_096;
pub(crate) const MAX_TOTAL_NAME_BYTES: usize = 2 * 1024 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct ClassMember {
    pub entry_index: Option<usize>,
    pub entry_name: Option<String>,
    pub binary_id: Option<String>,
    pub method_count: usize,
    pub issue: Option<MemberIssue>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum MemberIssue {
    Unsupported(String),
    Failed(String),
}

pub(crate) fn inventory(
    cache: &JvmInputCache,
    root: &Path,
    binary_id: &str,
    path: &Path,
) -> Result<Vec<ClassMember>> {
    let mut reader = checked_file(path, OpenOptions::new().read(true))?;
    let mut signature = [0; 4];
    let archive_offset = match reader.read_exact(&mut signature) {
        Ok(()) => match &signature {
            b"JM\x01\x00" => ArchiveOffset::Known(4),
            b"PK\x03\x04" | b"PK\x05\x06" | b"PK\x07\x08" => ArchiveOffset::Detect,
            b"\xca\xfe\xba\xbe" if artifact::kind(path)? == ArtifactKind::JavaClass => {
                let mut member = ClassMember {
                    entry_index: None,
                    entry_name: None,
                    binary_id: None,
                    method_count: 0,
                    issue: None,
                };
                inspect_class(&mut member, cache, root, binary_id, path)?;
                return Ok(vec![member]);
            }
            _ => {
                return Err(unsupported(
                    "input is outside JVM class, ZIP, and JMOD formats",
                ));
            }
        },
        Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => {
            return Err(unsupported(
                "input is too short for a JVM class, ZIP, or JMOD",
            ));
        }
        Err(error) => return Err(error.into()),
    };
    let mut archive = ZipIterable::try_new(reader, ZipConfig { archive_offset })?
        .enforce_header_consistency(true);
    if archive.len() > MAX_ARCHIVE_ENTRIES {
        return Err(unsupported(format!(
            "JVM archive exceeds {MAX_ARCHIVE_ENTRIES} directory entries"
        )));
    }
    let mut members = Vec::new();
    let mut expanded_bytes = 0;
    let mut name_bytes = 0;
    let entries = archive.files()?;
    let options = ZipReadOptions::default();
    for index in 0..entries.len() {
        let entry = entries
            .next()
            .context("ZIP directory ended before its declared entry count")?
            .with_context(|| format!("reading ZIP directory entry {index}"))?;
        if entry.is_dir() {
            continue;
        }
        let name = entry.name()?;
        if !name.ends_with(".class") {
            continue;
        }
        if name.len() > MAX_ENTRY_NAME_BYTES || entry.name_raw().len() > MAX_ENTRY_NAME_BYTES {
            return Err(unsupported(format!(
                "JVM archive member {index} path exceeds {MAX_ENTRY_NAME_BYTES} bytes"
            )));
        }
        name_bytes += name.len();
        if name_bytes > MAX_TOTAL_NAME_BYTES {
            return Err(unsupported(format!(
                "JVM archive class paths exceed {MAX_TOTAL_NAME_BYTES} bytes in total"
            )));
        }
        if members.len() == MAX_CLASSES {
            return Err(unsupported(format!(
                "JVM archive exceeds {MAX_CLASSES} class members"
            )));
        }
        let mut member = ClassMember {
            entry_index: Some(index),
            entry_name: Some(name.into_owned()),
            binary_id: None,
            method_count: 0,
            issue: None,
        };
        let size = entry.size();
        if size > MAX_CLASS_BYTES {
            return Err(unsupported(format!(
                "JVM archive member {index} exceeds {MAX_CLASS_BYTES} expanded bytes"
            )));
        }
        expanded_bytes += size;
        if expanded_bytes > MAX_EXPANDED_CLASS_BYTES {
            return Err(unsupported(format!(
                "JVM archive classes exceed {MAX_EXPANDED_CLASS_BYTES} expanded bytes in total"
            )));
        }
        match entry.with_reader(entries.reader_mut(), options.clone()) {
            Ok(mut reader) => {
                let staging = Materialization::new(root)?;
                let (_, size, digest) =
                    artifact::persist_stream(&mut reader, staging.directory(), size)
                        .with_context(|| format!("materializing JVM archive member {index}"))?;
                let snapshot = store::adopt_materialized(staging, &digest, size)?;
                inspect_class(
                    &mut member,
                    cache,
                    root,
                    &snapshot.binary_id,
                    &snapshot.path,
                )?;
            }
            Err(
                error @ (ZipError::UnsupportedArchive(_)
                | ZipError::CompressionMethodNotSupported(_)),
            ) => {
                member.issue = Some(MemberIssue::Unsupported(error.to_string()));
            }
            Err(error) => {
                return Err(error).with_context(|| format!("opening JVM archive member {index}"));
            }
        }
        members.push(member);
    }
    Ok(members)
}

fn inspect_class(
    member: &mut ClassMember,
    cache: &JvmInputCache,
    root: &Path,
    binary_id: &str,
    path: &Path,
) -> Result<()> {
    member.binary_id = Some(binary_id.to_owned());
    match jvm_store::sweep_method_count(cache, root, binary_id, path)? {
        Ok(count) => member.method_count = count,
        Err(JvmError::Unsupported(message)) => {
            member.issue = Some(MemberIssue::Unsupported(message))
        }
        Err(JvmError::Malformed(message)) => member.issue = Some(MemberIssue::Failed(message)),
    }
    Ok(())
}

fn unsupported(message: impl Into<String>) -> anyhow::Error {
    io::Error::new(io::ErrorKind::Unsupported, message.into()).into()
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        io::{Cursor, Write},
        time::SystemTime,
    };

    use anyhow::ensure;
    use zip::{ZipWriter, write::SimpleFileOptions};

    use super::*;
    use crate::jvm::tests::class_with_method;

    #[test]
    fn inventory_keeps_multi_release_and_duplicate_members() -> Result<()> {
        let class = class_with_method(b"()V", &[0xb1], &[0, 0, 0, 0]);
        let second_class = class_with_method(b"()I", &[3, 0xac], &[0, 0, 0, 0]);
        let mut zip = ZipWriter::new(Cursor::new(Vec::new()));
        for (name, body) in [
            ("ignored.jar", &b"PK\x03\x04"[..]),
            ("../A.class", &class),
            ("META-INF/versions/21/A.class", &second_class),
            ("../B.class", &second_class),
            ("Broken.class", &b"truncated"[..]),
        ] {
            zip.start_file(name, SimpleFileOptions::default())?;
            zip.write_all(body)?;
        }
        let mut bytes = zip.finish()?.into_inner();
        // The ZIP writer forbids duplicate names. Rename the second member in
        // both headers, leaving its distinct payload and archive index intact.
        let renamed: Vec<_> = bytes
            .windows(b"../B.class".len())
            .enumerate()
            .filter_map(|(offset, value)| (value == b"../B.class").then_some(offset))
            .collect();
        ensure!(
            renamed.len() == 2,
            "expected local and central fixture names"
        );
        for offset in renamed {
            bytes[offset + 3] = b'A';
        }

        let directory = std::env::temp_dir().join(format!(
            "zword-jvm-inventory-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(SystemTime::UNIX_EPOCH)?
                .as_nanos()
        ));
        fs::create_dir(&directory)?;
        let result = (|| -> Result<()> {
            let root = directory.join("store");
            let path = directory.join("fixture");
            let cache = JvmInputCache::default();
            for prefix in [&b""[..], &b"JM\x01\x00"[..]] {
                fs::write(&path, [prefix, &bytes].concat())?;
                let snapshot = store::snapshot_input(&path, &root, 1024 * 1024)?;
                let members = inventory(&cache, &root, &snapshot.binary_id, &snapshot.path)?;
                assert_eq!(
                    members
                        .iter()
                        .map(|member| (
                            member.entry_index,
                            member.entry_name.as_deref(),
                            member.method_count,
                        ))
                        .collect::<Vec<_>>(),
                    [
                        (Some(1), Some("../A.class"), 1),
                        (Some(2), Some("META-INF/versions/21/A.class"), 1),
                        (Some(3), Some("../A.class"), 1),
                        (Some(4), Some("Broken.class"), 0),
                    ],
                );
                assert_ne!(members[0].binary_id, members[2].binary_id);
                assert_eq!(members[1].binary_id, members[2].binary_id);
                assert!(matches!(&members[3].issue, Some(MemberIssue::Failed(_))));
                let broken_id = members[3]
                    .binary_id
                    .as_deref()
                    .context("broken member ID")?;
                assert_eq!(
                    fs::read(store::open_snapshot(&root, broken_id)?)?,
                    b"truncated"
                );
            }
            fs::write(&path, &class)?;
            let snapshot = store::snapshot_input(&path, &root, 1024 * 1024)?;
            let members = inventory(&cache, &root, &snapshot.binary_id, &snapshot.path)?;
            assert_eq!(members.len(), 1);
            assert_eq!(members[0].entry_index, None);
            assert_eq!(members[0].entry_name, None);
            assert_eq!(
                members[0].binary_id.as_deref(),
                Some(snapshot.binary_id.as_str())
            );
            assert_eq!(members[0].method_count, 1);
            Ok(())
        })();
        // The store publishes readonly snapshots, which need clearing on Windows.
        #[cfg(windows)]
        #[allow(clippy::permissions_set_readonly_false)]
        for shard in fs::read_dir(directory.join("store/objects"))?.flatten() {
            for object in fs::read_dir(shard.path())?.flatten() {
                for file in fs::read_dir(object.path())?.flatten() {
                    let mut permissions = file.metadata()?.permissions();
                    permissions.set_readonly(false);
                    fs::set_permissions(file.path(), permissions)?;
                }
            }
        }
        let _ = fs::remove_dir_all(directory);
        result
    }
}
