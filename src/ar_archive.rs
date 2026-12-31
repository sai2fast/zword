//! Static archives in the `ar` format: GNU and BSD `.a` libraries and MSVC
//! `.lib` files (static libraries with COFF object members, and import
//! libraries whose members are short import objects).
//!
//! An archive is a container: [`page`] lists its members (name, header and
//! data offsets, size, what the member's first bytes are) and [`member`]
//! locates one, which `materialize` copies out like a ZIP member so it can
//! be imported and analyzed on its own. The symbol index and long-name
//! members are listed with their role and are not analyzed. Short import
//! objects are decoded into the import they declare (`symbol` from `dll`).
//! Every value is read from the archive; nothing is inferred.

use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
};

use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;

pub const MAGIC: &[u8; 8] = b"!<arch>\n";
pub const THIN_MAGIC: &[u8; 8] = b"!<thin>\n";
const HEADER_BYTES: u64 = 60;
pub const MAX_MEMBERS: usize = 1 << 20;
pub const MAX_PAGE: usize = 1000;
const MAX_LONG_NAMES: u64 = 64 << 20;
const MAX_NAME_BYTES: usize = 4096;

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MemberRole {
    /// `/`, `/SYM64/` or `__.SYMDEF`: the archive symbol index.
    SymbolIndex,
    /// `//`: the long member name table.
    LongNames,
    /// An ELF relocatable object.
    ElfObject,
    /// A COFF object.
    CoffObject,
    /// A short import object of an import library.
    ImportObject,
    /// Any other member.
    Other,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct ImportDeclaration {
    pub symbol: String,
    pub dll: String,
    /// `code`, `data` or `const`.
    pub kind: &'static str,
    /// How the loader binds it: `ordinal`, `name`, `name_noprefix`,
    /// `name_undecorate` or `name_exportas`.
    pub name_type: &'static str,
    /// The ordinal (for `ordinal`) or the hint.
    pub ordinal_or_hint: u16,
    pub machine: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct ArMember {
    pub index: usize,
    pub name: String,
    pub header_offset: u64,
    pub data_offset: u64,
    pub size: u64,
    pub role: MemberRole,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub import: Option<ImportDeclaration>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ArPage {
    /// `gnu`, `bsd`, `msvc` (COFF members or a `/` linker member pair) or
    /// `unknown` (no special member).
    pub variant: &'static str,
    pub total_members: usize,
    /// Import objects among all members: an import library when every
    /// object member is one.
    pub import_members: usize,
    pub object_members: usize,
    pub offset: usize,
    pub members: Vec<ArMember>,
    pub has_more: bool,
    pub next_offset: Option<usize>,
}

pub fn has_magic(bytes: &[u8]) -> bool {
    bytes.starts_with(MAGIC) || bytes.starts_with(THIN_MAGIC)
}

struct RawMember {
    name_field: String,
    header_offset: u64,
    data_offset: u64,
    size: u64,
}

fn parse_decimal(field: &[u8]) -> Option<u64> {
    let text = std::str::from_utf8(field).ok()?.trim_end();
    if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    text.parse().ok()
}

/// Walk the member headers, calling `visit` for each until it returns false.
fn walk(
    file: &mut File,
    mut visit: impl FnMut(&mut File, RawMember) -> Result<bool>,
) -> Result<()> {
    let length = file.metadata()?.len();
    let mut magic = [0u8; 8];
    file.seek(SeekFrom::Start(0))?;
    file.read_exact(&mut magic)?;
    if &magic == THIN_MAGIC {
        bail!(
            "thin archive (!<thin>): members are stored in separate files that this archive \
             only names, so their bytes cannot be read from it"
        );
    }
    ensure!(&magic == MAGIC, "not an ar archive");
    let mut at = 8u64;
    let mut count = 0usize;
    while at < length {
        if length - at < HEADER_BYTES {
            // A trailing newline pad byte is allowed.
            if length - at == 1 {
                break;
            }
            bail!("archive member header at offset {at} is truncated");
        }
        let mut header = [0u8; HEADER_BYTES as usize];
        file.seek(SeekFrom::Start(at))?;
        file.read_exact(&mut header)?;
        ensure!(
            &header[58..60] == b"`\n",
            "archive member header at offset {at} has no terminator"
        );
        let size = parse_decimal(&header[48..58])
            .with_context(|| format!("archive member size at offset {at} is not a number"))?;
        let data_offset = at + HEADER_BYTES;
        ensure!(
            data_offset
                .checked_add(size)
                .is_some_and(|end| end <= length),
            "archive member at offset {at} extends past the end of the archive"
        );
        count += 1;
        ensure!(
            count <= MAX_MEMBERS,
            "archive has more than {MAX_MEMBERS} members"
        );
        let name_field = String::from_utf8_lossy(&header[..16]).into_owned();
        let raw = RawMember {
            name_field,
            header_offset: at,
            data_offset,
            size,
        };
        if !visit(file, raw)? {
            break;
        }
        at = data_offset + size + (size & 1);
    }
    Ok(())
}

fn read_at(file: &mut File, offset: u64, length: usize) -> Result<Vec<u8>> {
    let mut bytes = vec![0u8; length];
    file.seek(SeekFrom::Start(offset))?;
    let mut filled = 0;
    while filled < length {
        let read = file.read(&mut bytes[filled..])?;
        if read == 0 {
            break;
        }
        filled += read;
    }
    bytes.truncate(filled);
    Ok(bytes)
}

fn c_string(bytes: &[u8]) -> (String, usize) {
    let end = bytes
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(bytes.len());
    let end = end.min(MAX_NAME_BYTES);
    (String::from_utf8_lossy(&bytes[..end]).into_owned(), end)
}

/// Decode an `IMPORT_OBJECT_HEADER` and its two names.
pub fn import_declaration(bytes: &[u8]) -> Option<ImportDeclaration> {
    if bytes.len() < 20 || bytes[..4] != [0, 0, 0xff, 0xff] || bytes[4..6] != [0, 0] {
        return None;
    }
    let machine = u16::from_le_bytes([bytes[6], bytes[7]]);
    let ordinal_or_hint = u16::from_le_bytes([bytes[16], bytes[17]]);
    let flags = u16::from_le_bytes([bytes[18], bytes[19]]);
    let (symbol, used) = c_string(&bytes[20..]);
    let rest = bytes.get(20 + used + 1..).unwrap_or_default();
    let (dll, _) = c_string(rest);
    Some(ImportDeclaration {
        symbol,
        dll,
        kind: match flags & 3 {
            0 => "code",
            1 => "data",
            2 => "const",
            _ => "reserved",
        },
        name_type: match (flags >> 2) & 7 {
            0 => "ordinal",
            1 => "name",
            2 => "name_noprefix",
            3 => "name_undecorate",
            4 => "name_exportas",
            _ => "reserved",
        },
        ordinal_or_hint,
        machine: crate::coff_obj::machine_name(machine),
    })
}

fn role_of(name: &str, head: &[u8], length: u64) -> MemberRole {
    match name {
        "/"
        | "/SYM64/"
        | "/SYM/"
        | "__.SYMDEF"
        | "__.SYMDEF SORTED"
        | "__.SYMDEF_64"
        | "__.SYMDEF_64 SORTED" => return MemberRole::SymbolIndex,
        "//" | "ARFILENAMES/" => return MemberRole::LongNames,
        _ => {}
    }
    if head.starts_with(b"\x7fELF") {
        return MemberRole::ElfObject;
    }
    match crate::coff_obj::probe(head, length) {
        Some(crate::coff_obj::CoffKind::Import { .. }) => MemberRole::ImportObject,
        Some(crate::coff_obj::CoffKind::Object { .. } | crate::coff_obj::CoffKind::Linked { .. }) => MemberRole::CoffObject,
        None => MemberRole::Other,
    }
}

/// Members, resolved names and roles, for `[offset, offset + limit)` plus
/// totals over the whole archive.
pub fn page(file: &mut File, offset: usize, limit: usize) -> Result<ArPage> {
    ensure!(limit <= MAX_PAGE, "archive page limit exceeds {MAX_PAGE}");
    let mut long_names: Option<Vec<u8>> = None;
    let mut members = Vec::new();
    let mut total = 0usize;
    let mut imports = 0usize;
    let mut objects = 0usize;
    let mut gnu = false;
    let mut bsd = false;
    let mut msvc = false;
    walk(file, |file, raw| {
        let index = total;
        total += 1;
        let (name, data_offset, size) = resolve_name(file, &raw, &mut long_names)?;
        if raw.name_field.starts_with("#1/") {
            bsd = true;
        }
        let field = raw.name_field.trim_end();
        if field == "//" || field == "/SYM64/" || (field.len() > 1 && field.ends_with('/')) {
            gnu = true;
        }
        let head = read_at(file, data_offset, size.min(64) as usize)?;
        let role = role_of(&name, &head, size);
        if name.starts_with("__.SYMDEF") {
            bsd = true;
        }
        match role {
            MemberRole::ImportObject => {
                imports += 1;
                msvc = true;
            }
            MemberRole::CoffObject => {
                objects += 1;
                msvc = true;
            }
            MemberRole::ElfObject => objects += 1,
            _ => {}
        }
        if index >= offset && members.len() < limit {
            let import = if role == MemberRole::ImportObject {
                let bytes = read_at(file, data_offset, size.min(64 * 1024) as usize)?;
                import_declaration(&bytes)
            } else {
                None
            };
            members.push(ArMember {
                index,
                name,
                header_offset: raw.header_offset,
                data_offset,
                size,
                role,
                import,
            });
        }
        Ok(true)
    })?;
    let end = offset.saturating_add(limit).min(total);
    Ok(ArPage {
        variant: if msvc {
            "msvc"
        } else if bsd {
            "bsd"
        } else if gnu {
            "gnu"
        } else {
            "unknown"
        },
        total_members: total,
        import_members: imports,
        object_members: objects,
        offset,
        members,
        has_more: end < total,
        next_offset: (limit != 0 && end < total).then_some(end),
    })
}

/// The member name with GNU and MSVC long names and BSD `#1/` names
/// resolved, and the member's data range without an embedded BSD name.
fn resolve_name(
    file: &mut File,
    raw: &RawMember,
    long_names: &mut Option<Vec<u8>>,
) -> Result<(String, u64, u64)> {
    let field = raw.name_field.trim_end();
    if field == "//" || field == "ARFILENAMES/" {
        ensure!(
            raw.size <= MAX_LONG_NAMES,
            "long name table exceeds {} MiB",
            MAX_LONG_NAMES >> 20
        );
        *long_names = Some(read_at(file, raw.data_offset, raw.size as usize)?);
        return Ok((field.to_owned(), raw.data_offset, raw.size));
    }
    if let Some(length) = field.strip_prefix("#1/") {
        let length: u64 = length
            .parse()
            .with_context(|| format!("BSD member name length '{length}' is not a number"))?;
        ensure!(
            length <= raw.size && length as usize <= MAX_NAME_BYTES,
            "BSD member name is longer than its member"
        );
        let bytes = read_at(file, raw.data_offset, length as usize)?;
        let (name, _) = c_string(&bytes);
        return Ok((name, raw.data_offset + length, raw.size - length));
    }
    if field.len() > 1
        && let Some(digits) = field.strip_prefix('/')
        && digits.bytes().all(|byte| byte.is_ascii_digit())
    {
        let offset: usize = digits.parse()?;
        let table = long_names
            .as_deref()
            .context("member names a long name but the archive has no long name table")?;
        let rest = table
            .get(offset..)
            .context("long member name offset is past the long name table")?;
        let end = rest
            .iter()
            .position(|&byte| byte == 0 || byte == b'\n')
            .unwrap_or(rest.len())
            .min(MAX_NAME_BYTES);
        let name = String::from_utf8_lossy(&rest[..end]);
        return Ok((
            name.strip_suffix('/').unwrap_or(&name).to_owned(),
            raw.data_offset,
            raw.size,
        ));
    }
    let name = match field {
        "/" | "/SYM64/" => field.to_owned(),
        _ => field.strip_suffix('/').unwrap_or(field).to_owned(),
    };
    Ok((name, raw.data_offset, raw.size))
}

/// Locate member `index`.
pub fn member(file: &mut File, index: usize) -> Result<ArMember> {
    let mut long_names = None;
    let mut position = 0usize;
    let mut found = None;
    walk(file, |file, raw| {
        let (name, data_offset, size) = resolve_name(file, &raw, &mut long_names)?;
        if position == index {
            let head = read_at(file, data_offset, size.min(64) as usize)?;
            let role = role_of(&name, &head, size);
            let import = if role == MemberRole::ImportObject {
                import_declaration(&read_at(file, data_offset, size.min(64 * 1024) as usize)?)
            } else {
                None
            };
            found = Some(ArMember {
                index,
                name,
                header_offset: raw.header_offset,
                data_offset,
                size,
                role,
                import,
            });
            return Ok(false);
        }
        position += 1;
        Ok(true)
    })?;
    found.with_context(|| format!("archive member index {index} is out of range"))
}
