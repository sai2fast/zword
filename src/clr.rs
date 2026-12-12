use anyhow::{Context, Result, bail, ensure};
use serde::Serialize;
use std::sync::OnceLock;

pub const MAX_PAGE: usize = 256;
pub(crate) const CONTROL_FLOW_COVERAGE: &str = "syntactic_cil_transfers_and_exception_boundaries";
const MAX_NAME_BYTES: usize = 1024;
const MAX_CIL_SCAN_BYTES: usize = 16 * 1024 * 1024;
const MAX_EXCEPTION_REGIONS: usize = 32;

#[derive(Serialize)]
pub struct ClrMethodPage {
    pub status: &'static str,
    pub coverage: &'static str,
    pub cli_flags: u32,
    pub managed_native_header_rva: u32,
    pub total_methods: usize,
    pub start: usize,
    pub next: Option<usize>,
    pub methods: Vec<ClrMethod>,
}

#[derive(Serialize)]
pub struct ClrMethod {
    pub token: u32,
    pub name: Option<String>,
    pub name_status: &'static str,
    pub rva: u32,
    pub file_offset: Option<usize>,
    pub flags: u16,
    pub implementation_flags: u16,
    pub signature_blob_index: u32,
    pub body_status: &'static str,
    pub body_error: Option<String>,
    pub body: Option<ClrBody>,
}

#[derive(Serialize)]
pub struct ClrBody {
    pub format: &'static str,
    pub header_size: usize,
    pub code_file_offset: usize,
    pub code_size: usize,
    pub max_stack: u16,
    pub local_signature_token: u32,
    pub initializes_locals: bool,
    pub has_extra_sections: bool,
    pub exception_regions_status: &'static str,
    pub exception_regions_error: Option<String>,
    pub exception_regions: Vec<ClrExceptionRegion>,
}

#[derive(Serialize)]
pub struct ClrExceptionRegion {
    pub section_file_offset: usize,
    pub file_offset: usize,
    pub size: usize,
    pub kind: &'static str,
    pub flags: u32,
    pub try_il_offset: u32,
    pub try_length: u32,
    pub handler_il_offset: u32,
    pub handler_length: u32,
    pub catch_type_token: Option<u32>,
    pub filter_il_offset: Option<u32>,
}

#[derive(Serialize)]
pub struct ClrInstructionPage {
    pub method: ClrMethod,
    pub status: &'static str,
    pub error: Option<String>,
    pub start: usize,
    pub next: Option<usize>,
    pub instructions: Vec<ClrInstruction>,
}

#[derive(Serialize)]
pub struct ClrInstruction {
    pub il_offset: usize,
    pub file_offset: usize,
    pub size: usize,
    pub opcode: u16,
    pub mnemonic: &'static str,
    pub operand_kind: &'static str,
    pub operand_file_offset: usize,
    pub operand_size: usize,
    pub operand_value: Option<i64>,
    pub branch_target_il_offset: Option<i64>,
    pub switch_target_count: Option<u32>,
}

#[derive(Serialize)]
pub struct ClrControlFlowPage {
    pub method: ClrMethod,
    pub status: &'static str,
    pub error: Option<String>,
    pub coverage: &'static str,
    pub start: usize,
    pub next: Option<usize>,
    pub decoded_bytes: usize,
    pub edges: Vec<ClrControlFlowEdge>,
    pub exception_boundaries: Vec<ClrExceptionBoundary>,
}

#[derive(Serialize)]
pub struct ClrControlFlowEdge {
    pub source_il_offset: usize,
    pub source_file_offset: usize,
    pub opcode: u16,
    pub mnemonic: &'static str,
    pub kind: &'static str,
    pub provenance: &'static str,
    pub operand_file_offset: Option<usize>,
    pub switch_index: Option<usize>,
    pub target_il_offset: Option<i64>,
    pub target_file_offset: Option<usize>,
    pub target_status: &'static str,
}

#[derive(Serialize)]
pub struct ClrExceptionBoundary {
    pub clause_file_offset: usize,
    pub kind: &'static str,
    pub il_offset: usize,
    pub file_offset: Option<usize>,
    pub status: &'static str,
}

fn bytes_at(data: &[u8], offset: usize, size: usize) -> Option<&[u8]> {
    data.get(offset..offset.checked_add(size)?)
}

fn word(data: &[u8], offset: usize) -> Option<u16> {
    Some(u16::from_le_bytes(
        bytes_at(data, offset, 2)?.try_into().ok()?,
    ))
}

fn dword(data: &[u8], offset: usize) -> Option<u32> {
    Some(u32::from_le_bytes(
        bytes_at(data, offset, 4)?.try_into().ok()?,
    ))
}

fn qword(data: &[u8], offset: usize) -> Option<u64> {
    Some(u64::from_le_bytes(
        bytes_at(data, offset, 8)?.try_into().ok()?,
    ))
}

struct Pe<'a> {
    data: &'a [u8],
    sections: Option<&'a [u8]>,
    headers_size: u32,
    cli_rva: u32,
    cli_size: u32,
}

impl<'a> Pe<'a> {
    fn parse(data: &'a [u8]) -> Option<Self> {
        if !data.starts_with(b"MZ") {
            return None;
        }
        let signature = dword(data, 0x3c)? as usize;
        if bytes_at(data, signature, 4)? != b"PE\0\0" {
            return None;
        }
        let coff = bytes_at(data, signature.checked_add(4)?, 20)?;
        let section_count = word(coff, 2)? as usize;
        let optional_size = word(coff, 16)? as usize;
        let optional_start = signature.checked_add(24)?;
        let optional = bytes_at(data, optional_start, optional_size)?;
        let directories = match word(optional, 0)? {
            0x10b => 96,
            0x20b => 112,
            _ => return None,
        };
        if dword(optional, directories - 4)? <= 14 {
            return None;
        }
        let cli = directories + 14 * 8;
        Some(Self {
            data,
            sections: bytes_at(
                data,
                optional_start.checked_add(optional_size)?,
                section_count * 40,
            ),
            headers_size: dword(optional, 60)?,
            cli_rva: dword(optional, cli)?,
            cli_size: dword(optional, cli + 4)?,
        })
    }

    fn map(&self, rva: u32) -> Option<(usize, &'a [u8])> {
        let headers = (0, self.headers_size, self.headers_size, 0);
        let sections = self.sections?.chunks_exact(40).map(|section| {
            let virtual_size = dword(section, 8).unwrap();
            let base = dword(section, 12).unwrap();
            let raw_size = dword(section, 16).unwrap();
            let raw_start = dword(section, 20).unwrap();
            (base, virtual_size, raw_size, raw_start)
        });
        let mut selected = None;
        let mut next_start = None;
        for (base, virtual_size, raw_size, raw_start) in std::iter::once(headers).chain(sections) {
            let size = if virtual_size == 0 {
                raw_size
            } else {
                virtual_size
            };
            if size == 0 {
                continue;
            }
            match rva.checked_sub(base) {
                Some(delta) if delta < size => {
                    if selected
                        .replace((raw_start, delta, raw_size.min(size)))
                        .is_some()
                    {
                        return None;
                    }
                }
                None => {
                    let distance = base - rva;
                    next_start = Some(next_start.map_or(distance, |old: u32| old.min(distance)));
                }
                _ => {}
            }
        }
        let (raw_start, delta, file_backed_size) = selected?;
        let backed = file_backed_size.checked_sub(delta)?;
        if backed == 0 {
            return None;
        }
        let available = next_start.map_or(backed, |distance| distance.min(backed));
        let offset = (raw_start as usize).checked_add(delta as usize)?;
        let end = self.data.len().min(offset.checked_add(available as usize)?);
        (offset < end).then(|| (offset, &self.data[offset..end]))
    }
}

pub fn is_managed_pe(bytes: &[u8]) -> bool {
    Pe::parse(bytes).is_some_and(|pe| pe.cli_rva != 0 || pe.cli_size != 0)
}

#[derive(Debug)]
struct Unsupported(&'static str);

impl std::fmt::Display for Unsupported {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "unsupported: {}", self.0)
    }
}

impl std::error::Error for Unsupported {}

pub fn error_status(error: &anyhow::Error) -> &'static str {
    if error.is::<Unsupported>() {
        "unsupported"
    } else {
        "failed"
    }
}

struct Metadata<'a> {
    pe: Pe<'a>,
    cli_flags: u32,
    managed_native_header_rva: u32,
    methods: &'a [u8],
    strings: &'a [u8],
    row_width: usize,
    string_width: usize,
    blob_width: usize,
    blobs: Option<&'a [u8]>,
    standalone_signatures: Option<&'a [u8]>,
    token_metadata: Option<TokenMetadata<'a>>,
}

struct TokenMetadata<'a> {
    type_refs: Option<&'a [u8]>,
    type_ref_scope_width: usize,
    type_defs: Option<&'a [u8]>,
    type_def_width: usize,
    type_def_field_list_offset: usize,
    type_def_field_index_width: usize,
    type_def_method_list_offset: usize,
    type_def_method_index_width: usize,
    fields: Option<&'a [u8]>,
    member_refs: Option<&'a [u8]>,
    member_ref_parent_width: usize,
    member_ref_parent_counts: [usize; 5],
    module_refs: Option<&'a [u8]>,
    type_specs: Option<&'a [u8]>,
    method_specs: Option<&'a [u8]>,
    method_def_or_ref_width: usize,
    user_strings: Option<UserStrings<'a>>,
}

struct UserStrings<'a> {
    heap: &'a [u8],
    entry_offsets: OnceLock<Vec<u8>>,
}

impl UserStrings<'_> {
    fn valid_token(&self, token: u32) -> bool {
        let offset = (token & 0x00ff_ffff) as usize;
        token >> 24 == 0x70
            && offset != 0
            && offset < self.heap.len()
            && self.entry_offsets.get_or_init(|| self.scan_offsets())[offset / 8]
                & (1 << (offset % 8))
                != 0
    }

    fn scan_offsets(&self) -> Vec<u8> {
        let offset_limit = self.heap.len().min(0x0100_0000);
        let mut valid_offsets = vec![0; offset_limit.div_ceil(8)];
        if self.heap.first() != Some(&0) {
            return valid_offsets;
        }
        let mut offset = 1;
        while offset < offset_limit {
            let mut entry = Signature::new(&self.heap[offset..]);
            let Some(length) = entry.unsigned() else {
                break;
            };
            let Some(bytes) = entry.0.get(..length) else {
                break;
            };
            if length % 2 == 1 && matches!(bytes.last(), Some(0 | 1)) {
                valid_offsets[offset / 8] |= 1 << (offset % 8);
            }
            offset = self.heap.len() - entry.0.len() + length;
        }
        valid_offsets
    }
}

impl<'a> Metadata<'a> {
    fn parse(bytes: &'a [u8]) -> Result<Self> {
        Self::parse_with_signatures(bytes, false)
    }

    fn parse_with_signatures(bytes: &'a [u8], read_signatures: bool) -> Result<Self> {
        let pe = Pe::parse(bytes).context(Unsupported("no PE CLI data directory"))?;
        ensure!(
            pe.cli_rva != 0 || pe.cli_size != 0,
            Unsupported("native PE has no CLI header")
        );
        ensure!(
            pe.cli_rva != 0 && pe.cli_size >= 72,
            "failed: invalid CLI directory"
        );
        ensure!(pe.sections.is_some(), "failed: truncated PE section table");
        let (_, cli) = pe.map(pe.cli_rva).context("failed: unmapped CLI header")?;
        let cli = cli
            .get(..pe.cli_size as usize)
            .context("failed: truncated CLI directory")?;
        let header_size = dword(cli, 0).unwrap_or(0) as usize;
        ensure!(
            (72..=cli.len()).contains(&header_size),
            "failed: invalid CLI header size"
        );
        let (_, metadata) = pe
            .map(dword(cli, 8).unwrap())
            .context("failed: unmapped metadata")?;
        let metadata = metadata
            .get(..dword(cli, 12).unwrap() as usize)
            .context("failed: truncated metadata")?;
        ensure!(
            metadata.starts_with(b"BSJB"),
            "failed: invalid CLI metadata signature"
        );
        let version_size =
            dword(metadata, 12).context("failed: truncated metadata header")? as usize;
        let version_end = 16usize
            .checked_add(version_size)
            .context("failed: invalid metadata version size")?;
        let mut cursor = align4(version_end).context("failed: invalid metadata root alignment")?;
        let header = bytes_at(metadata, cursor, 4).context("failed: truncated stream count")?;
        let stream_count = word(header, 2).unwrap();
        cursor += 4;
        let mut strings = None;
        let mut tables = None;
        let mut blob_stream = None;
        let mut user_string_stream = None;
        let mut minimal_delta = false;
        for _ in 0..stream_count {
            let stream =
                bytes_at(metadata, cursor, 8).context("failed: truncated stream header")?;
            cursor += 8;
            let names = metadata
                .get(cursor..)
                .context("failed: truncated stream name")?;
            let name_end = names
                .iter()
                .take(32)
                .position(|&byte| byte == 0)
                .context("failed: unterminated stream name")?;
            let name = &names[..name_end];
            cursor =
                align4(cursor + name_end + 1).context("failed: invalid stream header alignment")?;
            let data = bytes_at(
                metadata,
                dword(stream, 0).unwrap() as usize,
                dword(stream, 4).unwrap() as usize,
            )
            .context("failed: metadata stream outside its root")?;
            let slot = match name {
                b"#Strings" => &mut strings,
                b"#~" | b"#-" => &mut tables,
                b"#Blob" if read_signatures => {
                    // Treat ambiguous heaps as unavailable without changing method inspection.
                    blob_stream = Some(if blob_stream.is_none() {
                        Some(data)
                    } else {
                        None
                    });
                    continue;
                }
                b"#US" if read_signatures => {
                    user_string_stream = Some(if user_string_stream.is_none() {
                        Some(data)
                    } else {
                        None
                    });
                    continue;
                }
                b"#JTD" => {
                    minimal_delta = true;
                    continue;
                }
                _ => continue,
            };
            ensure!(
                slot.replace(data).is_none(),
                "failed: duplicate metadata stream"
            );
        }
        ensure!(
            cursor <= metadata.len(),
            "failed: truncated stream header padding"
        );
        ensure!(!minimal_delta, Unsupported("minimal-delta metadata"));
        let strings = strings.unwrap_or_default();
        let tables = tables.context(Unsupported("no recognized metadata table stream"))?;
        let valid = qword(tables, 8).context("failed: truncated metadata table header")?;
        let heap_flags = tables[6];
        let mut rows = [0usize; 64];
        let mut cursor = 24;
        ensure!(
            tables.len() >= cursor,
            "failed: truncated metadata table header"
        );
        for (index, count) in rows.iter_mut().enumerate() {
            if valid & (1 << index) != 0 {
                *count = dword(tables, cursor)
                    .context("failed: truncated metadata table row count")?
                    as usize;
                ensure!(
                    *count <= 0x00ff_ffff,
                    "failed: metadata row count exceeds token width"
                );
                cursor += 4;
            }
        }
        if heap_flags & 0x40 != 0 {
            cursor += 4;
        }
        let string_width = if heap_flags & 1 == 0 { 2 } else { 4 };
        let guid_width = if heap_flags & 2 == 0 { 2 } else { 4 };
        let blob_width = if heap_flags & 4 == 0 { 2 } else { 4 };
        let index = |table: usize| if rows[table] < 1 << 16 { 2 } else { 4 };
        let coded = |tag_bits, targets: &[usize]| {
            if targets
                .iter()
                .all(|&table| rows[table] < (1usize << (16 - tag_bits)))
            {
                2
            } else {
                4
            }
        };
        let type_ref_scope_width = coded(2, &[0, 26, 35, 1]);
        let type_def_extends_width = coded(2, &[2, 1, 27]);
        let type_def_field_index_width = index(3).max(index(4));
        let type_def_method_index_width = index(5).max(index(6));
        let preceding_widths = [
            2 + string_width + 3 * guid_width,       // Module
            type_ref_scope_width + 2 * string_width, // TypeRef
            4 + 2 * string_width
                + type_def_extends_width
                + type_def_field_index_width
                + type_def_method_index_width, // TypeDef
            index(4),                                // FieldPtr
            2 + string_width + blob_width,           // Field
            index(6),                                // MethodPtr
        ];
        let mut type_ref_offset = 0;
        let mut type_def_offset = 0;
        let mut field_offset = 0;
        for (table, (count, width)) in rows.iter().zip(preceding_widths).enumerate() {
            match table {
                1 => type_ref_offset = cursor,
                2 => type_def_offset = cursor,
                4 => field_offset = cursor,
                _ => {}
            }
            cursor = cursor
                .checked_add(count * width)
                .context("failed: metadata table offset overflow")?;
        }
        let row_width = 8 + string_width + blob_width + index(7).max(index(8));
        let methods = bytes_at(tables, cursor, rows[6] * row_width)
            .context("failed: truncated MethodDef table")?;
        let parent_tables = [2, 1, 26, 6, 27];
        let parent_width = coded(3, &parent_tables);
        let member_ref_width = parent_width + string_width + blob_width;
        let after_method_widths = [
            index(8),                         // ParamPtr
            4 + string_width,                 // Param
            index(2) + coded(2, &[2, 1, 27]), // InterfaceImpl
            member_ref_width,                 // MemberRef
        ];
        let (token_metadata, standalone_signatures) = if read_signatures {
            let method_def_or_ref_width = coded(1, &[6, 10]);
            let following_widths: [usize; 43 - 7 + 1] = [
                after_method_widths[0],
                after_method_widths[1],
                after_method_widths[2],
                after_method_widths[3],
                2 + coded(2, &[4, 8, 23]) + blob_width, // Constant
                coded(
                    5,
                    &[
                        6, 4, 1, 2, 8, 9, 10, 0, 14, 23, 20, 17, 26, 27, 32, 35, 38, 39, 40, 42,
                        44, 43,
                    ],
                ) + coded(3, &[6, 10])
                    + blob_width, // CustomAttribute
                coded(1, &[4, 8]) + blob_width,         // FieldMarshal
                2 + coded(2, &[2, 6, 32]) + blob_width, // DeclSecurity
                6 + index(2),                           // ClassLayout
                4 + index(4),                           // FieldLayout
                blob_width,                             // StandAloneSig
                index(2) + index(19).max(index(20)),    // EventMap
                index(20),                              // EventPtr
                2 + string_width + coded(2, &[2, 1, 27]), // Event
                index(2) + index(22).max(index(23)),    // PropertyMap
                index(23),                              // PropertyPtr
                2 + string_width + blob_width,          // Property
                2 + index(6) + coded(1, &[20, 23]),     // MethodSemantics
                index(2) + 2 * method_def_or_ref_width, // MethodImpl
                string_width,                           // ModuleRef
                blob_width,                             // TypeSpec
                2 + coded(1, &[4, 6]) + string_width + index(26), // ImplMap
                4 + index(4),                           // FieldRVA
                8,                                      // EncLog
                4,                                      // EncMap
                16 + blob_width + 2 * string_width,     // Assembly
                4,                                      // AssemblyProcessor
                12,                                     // AssemblyOS
                12 + 2 * blob_width + 2 * string_width, // AssemblyRef
                4 + index(35),                          // AssemblyRefProcessor
                12 + index(35),                         // AssemblyRefOS
                4 + string_width + blob_width,          // File
                8 + 2 * string_width + coded(2, &[38, 35, 39]), // ExportedType
                8 + string_width + coded(2, &[38, 35, 39]), // ManifestResource
                2 * index(2),                           // NestedClass
                4 + coded(1, &[2, 6]) + string_width,   // GenericParam
                method_def_or_ref_width + blob_width,   // MethodSpec
            ];
            let table = |id: usize| {
                let offset = rows[7..id]
                    .iter()
                    .zip(following_widths)
                    .try_fold(cursor + methods.len(), |offset, (count, width)| {
                        offset.checked_add(count.checked_mul(width)?)
                    })?;
                bytes_at(tables, offset, rows[id] * following_widths[id - 7])
            };
            let tokens = TokenMetadata {
                type_refs: bytes_at(tables, type_ref_offset, rows[1] * preceding_widths[1]),
                type_ref_scope_width,
                type_defs: bytes_at(tables, type_def_offset, rows[2] * preceding_widths[2]),
                type_def_width: preceding_widths[2],
                type_def_field_list_offset: 4 + 2 * string_width + type_def_extends_width,
                type_def_field_index_width,
                type_def_method_list_offset: 4
                    + 2 * string_width
                    + type_def_extends_width
                    + type_def_field_index_width,
                type_def_method_index_width,
                fields: bytes_at(tables, field_offset, rows[4] * preceding_widths[4]),
                member_refs: table(10),
                member_ref_parent_width: parent_width,
                member_ref_parent_counts: parent_tables.map(|table| rows[table]),
                module_refs: table(26),
                type_specs: table(27),
                method_specs: (rows[43] != 0).then(|| table(43)).flatten(),
                method_def_or_ref_width,
                user_strings: user_string_stream.flatten().map(|heap| UserStrings {
                    heap,
                    entry_offsets: OnceLock::new(),
                }),
            };
            (Some(tokens), table(17))
        } else {
            (None, None)
        };
        Ok(Self {
            pe,
            cli_flags: dword(cli, 16).unwrap(),
            managed_native_header_rva: dword(cli, 64).unwrap(),
            methods,
            strings,
            row_width,
            string_width,
            blob_width,
            blobs: blob_stream.flatten(),
            standalone_signatures,
            token_metadata,
        })
    }

    fn total_methods(&self) -> usize {
        self.methods.len() / self.row_width
    }

    fn stack_signature(&self, method: &ClrMethod) -> Option<CilStackSignature> {
        let blobs = self.blobs?;
        let locals = method.body.as_ref()?.local_signature_token;
        let (argument_count, return_slots) =
            Signature::from_heap(blobs, method.signature_blob_index)?.method_shape(method.flags)?;
        let local_count = if locals == 0 {
            0
        } else {
            let row = metadata_row(self.standalone_signatures?, self.blob_width, locals, 0x11)?;
            let index = heap_index(row, 0, self.blob_width);
            Signature::from_heap(blobs, index)?.local_count()?
        };
        Some(CilStackSignature {
            argument_count,
            local_count,
            return_slots,
        })
    }

    fn call_signature(
        &self,
        token: u32,
        generic_arguments: Option<usize>,
    ) -> Option<CilCallSignature> {
        let (flags, name_index, signature) = match token >> 24 {
            6 => {
                let row = metadata_row(self.methods, self.row_width, token, 6)?;
                (
                    Some(word(row, 6)?),
                    heap_index(row, 8, self.string_width),
                    self.signature_at(row, 8 + self.string_width)?,
                )
            }
            10 => {
                let (name_index, signature) = self.member_ref(token)?;
                (None, name_index, signature)
            }
            _ => return None,
        };
        let name = self.token_name(name_index)?;
        let shape = signature.call_shape(flags, generic_arguments)?;
        let constructor = name == ".ctor";
        if constructor && (!shape.has_this || shape.return_slots != 0) {
            return None;
        }
        Some(CilCallSignature {
            constructor,
            ..shape
        })
    }

    fn instantiated_call_signature(&self, token: u32) -> Option<CilCallSignature> {
        let metadata = self.token_metadata.as_ref()?;
        let width = metadata.method_def_or_ref_width;
        let row = metadata_row(metadata.method_specs?, width + self.blob_width, token, 43)?;
        let encoded = heap_index(row, 0, width);
        let table = if encoded & 1 == 0 { 6 } else { 10 };
        let rid = encoded >> 1;
        if !(1..=0x00ff_ffff).contains(&rid) {
            return None;
        }
        let arguments = self.signature_at(row, width)?.method_instantiation()?;
        let shape = self.call_signature((table << 24) | rid, Some(arguments))?;
        (!shape.constructor).then_some(shape)
    }

    fn field_signature(&self, opcode: u16, token: u32) -> Option<()> {
        let static_opcode = match opcode {
            0x7b..=0x7d => false,
            0x7e..=0x80 => true,
            _ => return None,
        };
        let (name_index, signature) = match token >> 24 {
            4 => {
                let width = 2 + self.string_width + self.blob_width;
                let row = metadata_row(self.token_metadata.as_ref()?.fields?, width, token, 4)?;
                // A Field row carries the static attribute. A MemberRef does not.
                if (word(row, 0)? & 0x10 != 0) != static_opcode {
                    return None;
                }
                (
                    heap_index(row, 2, self.string_width),
                    self.signature_at(row, 2 + self.string_width)?,
                )
            }
            10 => self.member_ref(token)?,
            _ => return None,
        };
        self.token_name(name_index)?;
        signature.field_type()
    }

    fn member_ref(&self, token: u32) -> Option<(u32, Signature<'a>)> {
        let metadata = self.token_metadata.as_ref()?;
        let parent_width = metadata.member_ref_parent_width;
        let width = parent_width + self.string_width + self.blob_width;
        let row = metadata_row(metadata.member_refs?, width, token, 10)?;
        let parent = heap_index(row, 0, parent_width) as usize;
        let tag = parent & 7;
        let rid = parent >> 3;
        // MemberRefParent MethodDef denotes a vararg call site.
        if tag == 3 || !(1..=*metadata.member_ref_parent_counts.get(tag)?).contains(&rid) {
            return None;
        }
        Some((
            heap_index(row, parent_width, self.string_width),
            self.signature_at(row, parent_width + self.string_width)?,
        ))
    }

    fn signature_at(&self, row: &[u8], offset: usize) -> Option<Signature<'a>> {
        Signature::from_heap(self.blobs?, heap_index(row, offset, self.blob_width))
    }

    fn token_name(&self, index: u32) -> Option<&'a str> {
        let bytes = self.strings.get(index as usize..)?;
        let end = bytes
            .iter()
            .take(MAX_NAME_BYTES + 1)
            .position(|&byte| byte == 0)?;
        if end == 0 {
            return None;
        }
        std::str::from_utf8(&bytes[..end]).ok()
    }

    fn method(&self, index: usize) -> ClrMethod {
        let row = &self.methods[index * self.row_width..][..self.row_width];
        let rva = dword(row, 0).unwrap();
        let implementation_flags = word(row, 4).unwrap();
        let string_index = heap_index(row, 8, self.string_width);
        let (name, name_status) = self.method_name(string_index as usize);
        let range = if rva == 0 { None } else { self.pe.map(rva) };
        let mut body_error = None;
        let mut body = None;
        let flags = word(row, 6).unwrap();
        let body_status = if rva == 0 {
            "absent"
        } else if implementation_flags & 7 != 0
            || implementation_flags & 0x1000 != 0
            || flags & 0x2400 != 0
        {
            "unsupported"
        } else if let Some((offset, data)) = range {
            match parse_body(data, offset, rva) {
                Ok(parsed) => {
                    let status = if matches!(parsed.exception_regions_status, "absent" | "complete")
                    {
                        "complete"
                    } else {
                        body_error = parsed.exception_regions_error.clone();
                        "partial"
                    };
                    body = Some(parsed);
                    status
                }
                Err(error) => {
                    body_error = Some(error.to_string());
                    "failed"
                }
            }
        } else {
            body_error = Some("method RVA lies outside file-backed PE data".into());
            "failed"
        };
        ClrMethod {
            token: 0x0600_0000 | (index as u32 + 1),
            name,
            name_status,
            rva,
            file_offset: range.map(|(offset, _)| offset),
            flags,
            implementation_flags,
            signature_blob_index: heap_index(row, 8 + self.string_width, self.blob_width),
            body_status,
            body_error,
            body,
        }
    }

    fn method_name(&self, offset: usize) -> (Option<String>, &'static str) {
        let Some(bytes) = self.strings.get(offset..).filter(|bytes| !bytes.is_empty()) else {
            return (None, "failed");
        };
        match bytes
            .iter()
            .take(MAX_NAME_BYTES + 1)
            .position(|&byte| byte == 0)
        {
            Some(end) => match std::str::from_utf8(&bytes[..end]) {
                Ok(name) => (Some(name.into()), "complete"),
                Err(_) => (None, "failed"),
            },
            None if bytes.len() > MAX_NAME_BYTES => (None, "partial"),
            None => (None, "failed"),
        }
    }
}

fn heap_index(row: &[u8], offset: usize, width: usize) -> u32 {
    if width == 2 {
        u32::from(word(row, offset).unwrap())
    } else {
        dword(row, offset).unwrap()
    }
}

fn metadata_row(table: &[u8], width: usize, token: u32, table_id: u32) -> Option<&[u8]> {
    if token >> 24 != table_id {
        return None;
    }
    let rid = (token & 0x00ff_ffff) as usize;
    bytes_at(table, rid.checked_sub(1)?.checked_mul(width)?, width)
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct CilStackSignature {
    pub argument_count: usize,
    pub local_count: usize,
    pub return_slots: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CilCallSignature {
    pub(crate) parameter_count: usize,
    pub(crate) has_this: bool,
    pub(crate) return_slots: usize,
    pub(crate) constructor: bool,
}

#[cfg(test)]
thread_local! {
    /// Types the signature reader walked on this thread.
    static TYPE_STEPS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

// ECMA-335 II.23.2. The type grammar is only used to delimit supported
// signatures. Type resolution and verification are outside this reader.
//
// A call signature is read again for every call instruction that names it
// (P2-M11), so such a read is bounded: the second field counts the types it
// may still walk, and a reader that runs out reports the signature as
// unsupported. Method and local signatures are read once per method body
// and walk without that limit.
struct Signature<'a>(&'a [u8], u32);

/// Types one call-site signature read may walk. Compilers emit a few per
/// parameter; a signature needing more is reported unsupported.
const MAX_CALL_SIGNATURE_TYPES: u32 = 4096;

/// Parameters a call signature is checked for. Past this many no call can
/// pop its operands (cil_pseudocode allows 96), so only the count is used
/// and the parameter types are not walked.
const MAX_WALKED_PARAMETERS: usize = 1024;

impl<'a> Signature<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self(bytes, u32::MAX)
    }

    fn from_heap(heap: &'a [u8], index: u32) -> Option<Self> {
        if index == 0 {
            return None;
        }
        let mut entry = Self::new(heap.get(index as usize..)?);
        let size = entry.unsigned()?;
        Some(Self::new(entry.0.get(..size)?))
    }

    fn method_shape(mut self, flags: u16) -> Option<(usize, usize)> {
        let convention = self.byte()?;
        // MethodDef supports DEFAULT and VARARG. Explicit-this needs separate
        // call-site interpretation and is unexpected on a MethodDef.
        if !matches!(convention & 0x0f, 0 | 5) || convention & 0xc0 != 0 {
            return None;
        }
        let has_this = convention & 0x20 != 0;
        if has_this == (flags & 0x10 != 0) {
            return None;
        }
        if convention & 0x10 != 0 && self.unsigned()? == 0 {
            return None;
        }
        let (count, return_slots) = self.method_parameters(usize::MAX)?;
        Some((count + usize::from(has_this), return_slots))
    }

    fn call_shape(
        mut self,
        flags: Option<u16>,
        generic_arguments: Option<usize>,
    ) -> Option<CilCallSignature> {
        self.1 = MAX_CALL_SIGNATURE_TYPES;
        let convention = self.byte()?;
        // Only DEFAULT signatures with implicit or absent receivers are supported.
        if convention & !0x30 != 0 {
            return None;
        }
        let has_this = convention & 0x20 != 0;
        if flags.is_some_and(|flags| has_this == (flags & 0x10 != 0)) {
            return None;
        }
        let arity = if convention & 0x10 != 0 {
            Some(self.unsigned()?)
        } else {
            None
        };
        if arity != generic_arguments || arity == Some(0) {
            return None;
        }
        let (parameter_count, return_slots) = self.method_parameters(MAX_WALKED_PARAMETERS)?;
        Some(CilCallSignature {
            parameter_count,
            has_this,
            return_slots,
            constructor: false,
        })
    }

    fn method_instantiation(mut self) -> Option<usize> {
        self.1 = MAX_CALL_SIGNATURE_TYPES;
        if !self.consume(0x0a) {
            return None;
        }
        let count = self.unsigned()?;
        // Each argument takes at least one byte.
        if count == 0 || count > MAX_WALKED_PARAMETERS || count > self.0.len() {
            return None;
        }
        for _ in 0..count {
            self.ty(0)?;
        }
        self.0.is_empty().then_some(count)
    }

    fn field_type(mut self) -> Option<()> {
        if !self.consume(0x06) {
            return None;
        }
        self.ty(0)?;
        self.0.is_empty().then_some(())
    }

    /// The parameter count and return slots. Past `walked` parameters the
    /// count is returned without checking the parameter types (P2-M11).
    fn method_parameters(&mut self, walked: usize) -> Option<(usize, usize)> {
        let count = self.unsigned()?;
        // Each parameter takes at least one byte.
        if count > self.0.len() {
            return None;
        }
        self.modifiers()?;
        let return_slots = if self.consume(0x01) {
            0
        } else {
            self.parameter_type()?;
            1
        };
        if count > walked {
            return Some((count, return_slots));
        }
        for _ in 0..count {
            self.modifiers()?;
            self.parameter_type()?;
        }
        self.0.is_empty().then_some((count, return_slots))
    }

    fn local_count(mut self) -> Option<usize> {
        if !self.consume(0x07) {
            return None;
        }
        let count = self.unsigned()?;
        if !(1..=0xfffe).contains(&count) {
            return None;
        }
        for _ in 0..count {
            self.modifiers()?;
            self.consume(0x45); // PINNED
            self.parameter_type()?;
        }
        self.0.is_empty().then_some(count)
    }

    fn parameter_type(&mut self) -> Option<()> {
        if self.consume(0x16) {
            // TYPEDBYREF
            return Some(());
        }
        self.consume(0x10); // BYREF
        self.ty(0)
    }

    fn ty(&mut self, depth: u8) -> Option<()> {
        #[cfg(test)]
        TYPE_STEPS.with(|steps| steps.set(steps.get() + 1));
        if depth == 32 {
            return None;
        }
        self.1 = self.1.checked_sub(1)?;
        self.modifiers()?;
        match self.byte()? {
            0x02..=0x0e | 0x18 | 0x19 | 0x1c => Some(()), // Scalars, string, object
            0x0f => {
                // PTR allows void as its element type
                self.modifiers()?;
                if self.consume(0x01) {
                    Some(())
                } else {
                    self.ty(depth + 1)
                }
            }
            0x11 | 0x12 => self.type_reference(),
            0x13 | 0x1e => self.unsigned().map(|_| ()), // VAR or MVAR
            0x14 => {
                // ARRAY
                self.ty(depth + 1)?;
                let rank = self.unsigned()?;
                let sizes = self.unsigned()?;
                if rank == 0 || sizes > rank {
                    return None;
                }
                for _ in 0..sizes {
                    self.unsigned()?;
                }
                let lower_bounds = self.unsigned()?;
                if lower_bounds > rank {
                    return None;
                }
                for _ in 0..lower_bounds {
                    self.compressed()?; // Signed lower bound. Only its extent is needed.
                }
                Some(())
            }
            0x15 => {
                // GENERICINST
                if !matches!(self.byte()?, 0x11 | 0x12) {
                    return None;
                }
                self.type_reference()?;
                let arguments = self.unsigned()?;
                if arguments == 0 {
                    return None;
                }
                for _ in 0..arguments {
                    self.ty(depth + 1)?;
                }
                Some(())
            }
            0x1d => self.ty(depth + 1), // SZARRAY
            _ => None,
        }
    }

    fn type_reference(&mut self) -> Option<()> {
        let encoded = self.unsigned()?;
        (encoded & 3 != 3 && (1..=0x00ff_ffff).contains(&(encoded >> 2))).then_some(())
    }

    fn modifiers(&mut self) -> Option<()> {
        while matches!(self.0.first(), Some(0x1f | 0x20)) {
            self.byte()?;
            self.type_reference()?;
        }
        Some(())
    }

    fn byte(&mut self) -> Option<u8> {
        let (first, rest) = self.0.split_first()?;
        self.0 = rest;
        Some(*first)
    }

    fn consume(&mut self, expected: u8) -> bool {
        if self.0.first() != Some(&expected) {
            return false;
        }
        self.0 = &self.0[1..];
        true
    }

    fn unsigned(&mut self) -> Option<usize> {
        let (value, minimum) = self.compressed()?;
        (value >= minimum).then_some(value)
    }

    fn compressed(&mut self) -> Option<(usize, usize)> {
        let first = usize::from(self.byte()?);
        match first {
            0x00..=0x7f => Some((first, 0)),
            0x80..=0xbf => Some((((first & 0x3f) << 8) | usize::from(self.byte()?), 0x80)),
            0xc0..=0xdf => {
                let mut value = first & 0x1f;
                for _ in 0..3 {
                    value = (value << 8) | usize::from(self.byte()?);
                }
                Some((value, 0x4000))
            }
            _ => None,
        }
    }
}

fn align4(value: usize) -> Option<usize> {
    Some(value.checked_add(3)? & !3)
}

fn parse_body(data: &[u8], offset: usize, rva: u32) -> Result<ClrBody> {
    let first = *data.first().context("truncated body header")?;
    let (format, header_size, code_size, max_stack, local_signature_token, flags) = match first & 3
    {
        2 => ("tiny", 1, usize::from(first >> 2), 8, 0, 0),
        3 => {
            ensure!(rva.is_multiple_of(4), "unaligned fat body header");
            let flags = word(data, 0).context("truncated fat method flags")?;
            let header_size = usize::from(flags >> 12) * 4;
            ensure!(header_size >= 12, "invalid fat body header size");
            let max_stack = word(data, 2).context("truncated fat method max stack")?;
            let code_size = dword(data, 4).context("truncated fat method code size")? as usize;
            let locals = dword(data, 8).context("truncated fat method local signature token")?;
            ("fat", header_size, code_size, max_stack, locals, flags)
        }
        _ => bail!("unrecognized method body header"),
    };
    ensure!(
        bytes_at(data, header_size, code_size).is_some(),
        "method body extends beyond file-backed PE data"
    );
    let mut body = ClrBody {
        format,
        header_size,
        code_file_offset: offset + header_size,
        code_size,
        max_stack,
        local_signature_token,
        initializes_locals: flags & 0x10 != 0,
        has_extra_sections: flags & 8 != 0,
        exception_regions_status: "absent",
        exception_regions_error: None,
        exception_regions: Vec::new(),
    };
    if body.has_extra_sections {
        body.exception_regions_status = "failed";
        if let Err(error) = parse_exception_regions(data, offset, &mut body) {
            body.exception_regions_error = Some(format!("{error:#}"));
        }
    }
    Ok(body)
}

fn parse_exception_regions(data: &[u8], offset: usize, body: &mut ClrBody) -> Result<()> {
    // Fat method headers start on a four-byte RVA boundary.
    let end = body.header_size + body.code_size;
    let mut cursor = align4(end).context("exception section alignment overflow")?;
    loop {
        let section_offset = offset
            .checked_add(cursor)
            .context("exception section file offset overflow")?;
        let result = parse_exception_section(data, offset, cursor, body);
        let Some(next) = result
            .with_context(|| format!("exception section at file offset {section_offset:#x}"))?
        else {
            return Ok(());
        };
        cursor = next;
    }
}

fn parse_exception_section(
    data: &[u8],
    offset: usize,
    cursor: usize,
    body: &mut ClrBody,
) -> Result<Option<usize>> {
    let prefix = bytes_at(data, cursor, 2).context("truncated section header")?;
    let flags = prefix[0];
    if flags & 0x3f != 1 {
        body.exception_regions_status = "unsupported";
        bail!("unsupported section kind {:#x}", flags & 0x3f);
    }
    let header = bytes_at(data, cursor, 4).context("truncated exception section header")?;
    let (section_size, clause_size) = if flags & 0x40 != 0 {
        ((dword(header, 0).unwrap() >> 8) as usize, 24)
    } else {
        ensure!(
            word(header, 2) == Some(0),
            "nonzero small section reserved bytes"
        );
        (usize::from(header[1]), 12)
    };
    ensure!(
        section_size > 4 && (section_size - 4).is_multiple_of(clause_size),
        "invalid exception section size {section_size}"
    );
    let section = bytes_at(data, cursor, section_size).context("truncated exception section")?;
    for (index, clause) in section[4..].chunks_exact(clause_size).enumerate() {
        if body.exception_regions.len() == MAX_EXCEPTION_REGIONS {
            body.exception_regions_status = "partial";
            bail!("exception region limit of {MAX_EXCEPTION_REGIONS} reached");
        }
        let section_file_offset = offset + cursor;
        let file_offset = section_file_offset + 4 + index * clause_size;
        body.exception_regions.push(
            parse_exception_clause(
                clause,
                section_file_offset,
                file_offset,
                body.code_size as u32,
            )
            .map_err(|error| anyhow::anyhow!("clause at file offset {file_offset:#x}: {error}"))?,
        );
    }
    if flags & 0x80 != 0 {
        Ok(Some(
            align4(cursor + section_size).context("exception section alignment overflow")?,
        ))
    } else {
        body.exception_regions_status = "complete";
        Ok(None)
    }
}

fn parse_exception_clause(
    clause: &[u8],
    section_file_offset: usize,
    file_offset: usize,
    code_size: u32,
) -> Result<ClrExceptionRegion> {
    let (flags, try_il_offset, try_length, handler_il_offset, handler_length, token_or_filter) =
        if clause.len() == 24 {
            let field = |offset| dword(clause, offset).unwrap();
            (
                field(0),
                field(4),
                field(8),
                field(12),
                field(16),
                field(20),
            )
        } else {
            let field = |offset| u32::from(word(clause, offset).unwrap());
            (
                field(0),
                field(2),
                u32::from(clause[4]),
                field(5),
                u32::from(clause[7]),
                dword(clause, 8).unwrap(),
            )
        };
    for (name, start, length) in [
        ("try", try_il_offset, try_length),
        ("handler", handler_il_offset, handler_length),
    ] {
        ensure!(
            length > 0 && length <= code_size.saturating_sub(start),
            "{name} range lies outside method code or is empty"
        );
    }
    let (kind, catch_type_token, filter_il_offset) = match flags {
        0 => {
            ensure!(
                matches!(token_or_filter >> 24, 0x01 | 0x02 | 0x1b)
                    && token_or_filter & 0x00ff_ffff != 0,
                "invalid catch type token {token_or_filter:#010x}"
            );
            ("catch", Some(token_or_filter), None)
        }
        1 => {
            ensure!(
                token_or_filter < handler_il_offset,
                "filter must precede its handler"
            );
            ("filter", None, Some(token_or_filter))
        }
        2 => ("finally", None, None),
        4 => ("fault", None, None),
        _ => bail!("invalid exception clause flags {flags:#x}"),
    };
    Ok(ClrExceptionRegion {
        section_file_offset,
        file_offset,
        size: clause.len(),
        kind,
        flags,
        try_il_offset,
        try_length,
        handler_il_offset,
        handler_length,
        catch_type_token,
        filter_il_offset,
    })
}

pub fn inspect(bytes: &[u8], start: usize, limit: usize) -> Result<ClrMethodPage> {
    let metadata = Metadata::parse(bytes)?;
    let total_methods = metadata.total_methods();
    let start = start.min(total_methods);
    let end = start
        .saturating_add(limit.clamp(1, MAX_PAGE))
        .min(total_methods);
    let methods = (start..end)
        .map(|index| metadata.method(index))
        .collect::<Vec<_>>();
    let mixed = metadata.cli_flags & 1 == 0
        || metadata.cli_flags & 0x10 != 0
        || metadata.managed_native_header_rva != 0;
    let partial = mixed
        || methods.iter().any(|method| {
            method.name_status != "complete" || !matches!(method.body_status, "absent" | "complete")
        });
    Ok(ClrMethodPage {
        status: if partial { "partial" } else { "complete" },
        coverage: if mixed {
            "method_defs_with_native_content"
        } else {
            "method_defs"
        },
        cli_flags: metadata.cli_flags,
        managed_native_header_rva: metadata.managed_native_header_rva,
        total_methods,
        start,
        next: (end < total_methods).then_some(end),
        methods,
    })
}
fn method_by_token(bytes: &[u8], token: u32) -> Result<ClrMethod> {
    let metadata = Metadata::parse(bytes)?;
    checked_method(&metadata, token)
}

pub(crate) struct PseudocodeInput<'a>(Metadata<'a>);

impl<'a> PseudocodeInput<'a> {
    pub(crate) fn parse(bytes: &'a [u8]) -> Result<Self> {
        Ok(Self(Metadata::parse_with_signatures(bytes, true)?))
    }

    pub(crate) fn method(&self, token: u32) -> Result<(ClrMethod, Option<CilStackSignature>)> {
        let method = checked_method(&self.0, token)?;
        let signature = self.0.stack_signature(&method);
        Ok((method, signature))
    }

    pub(crate) fn call_signature(&self, token: u32) -> Option<CilCallSignature> {
        self.0.call_signature(token, None)
    }

    pub(crate) fn instantiated_call_signature(&self, token: u32) -> Option<CilCallSignature> {
        self.0.instantiated_call_signature(token)
    }

    pub(crate) fn valid_field(&self, opcode: u16, token: u32) -> bool {
        self.0.field_signature(opcode, token).is_some()
    }

    pub(crate) fn valid_method(&self, token: u32) -> bool {
        match token >> 24 {
            6 => metadata_row(self.0.methods, self.0.row_width, token, 6).is_some(),
            10 => self.0.call_signature(token, None).is_some(),
            43 => self.0.instantiated_call_signature(token).is_some(),
            _ => false,
        }
    }

    pub(crate) fn valid_type(&self, token: u32) -> bool {
        let Some(metadata) = &self.0.token_metadata else {
            return false;
        };
        let rid = (token & 0x00ff_ffff) as usize;
        match token >> 24 {
            1 => (1..=metadata.member_ref_parent_counts[1]).contains(&rid),
            2 => (1..=metadata.member_ref_parent_counts[0]).contains(&rid),
            27 => metadata
                .type_specs
                .and_then(|rows| metadata_row(rows, self.0.blob_width, token, 27))
                .and_then(|row| self.0.signature_at(row, 0))
                .is_some_and(|mut signature| signature.ty(0).is_some() && signature.0.is_empty()),
            _ => false,
        }
    }

    pub(crate) fn valid_runtime_handle(&self, token: u32) -> bool {
        match token >> 24 {
            4 => self
                .0
                .token_metadata
                .as_ref()
                .and_then(|metadata| {
                    let width = 2 + self.0.string_width + self.0.blob_width;
                    let row = metadata_row(metadata.fields?, width, token, 4)?;
                    self.0.token_name(heap_index(row, 2, self.0.string_width))?;
                    self.0
                        .signature_at(row, 2 + self.0.string_width)?
                        .field_type()
                })
                .is_some(),
            6 => metadata_row(self.0.methods, self.0.row_width, token, 6).is_some(),
            10 => self.0.member_ref(token).is_some(),
            43 => self.0.instantiated_call_signature(token).is_some(),
            _ => self.valid_type(token),
        }
    }

    pub(crate) fn valid_user_string(&self, token: u32) -> bool {
        self.0
            .token_metadata
            .as_ref()
            .and_then(|metadata| metadata.user_strings.as_ref())
            .is_some_and(|strings| strings.valid_token(token))
    }

    pub(crate) fn resolve_type_name(&self, token: u32) -> Option<String> {
        self.0.resolve_type_name(token, 0)
    }

    pub(crate) fn resolve_method_name(&self, token: u32) -> Option<String> {
        self.0.resolve_method_name(token)
    }

    pub(crate) fn resolve_field_name(&self, token: u32) -> Option<(Option<String>, String)> {
        self.0.resolve_field_name(token)
    }

    pub(crate) fn resolve_user_string(&self, token: u32) -> Option<String> {
        self.0.resolve_user_string(token)
    }

    pub(crate) fn resolve_runtime_handle(&self, token: u32) -> Option<String> {
        match token >> 24 {
            4 => self
                .resolve_field_name(token)
                .map(|(owner, name)| match owner {
                    Some(owner) => format!("{owner}.{name}"),
                    None => name,
                }),
            6 | 10 | 43 => self.resolve_method_name(token).or_else(|| {
                self.resolve_field_name(token).map(|(o, n)| match o {
                    Some(owner) => format!("{owner}.{n}"),
                    None => n,
                })
            }),
            _ => self.resolve_type_name(token),
        }
    }
}

const MAX_RESOLVED_TYPE_BYTES: usize = 200;
const MAX_USER_STRING_CHARS: usize = 160;

fn is_safe_clr_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MAX_RESOLVED_TYPE_BYTES
        && !name
            .chars()
            .any(crate::decompile::resource_calls::is_hidden_or_control)
}

fn push_sanitized_ident(out: &mut String, name: &str) -> bool {
    if !is_safe_clr_name(name) || out.len() + name.len() > MAX_RESOLVED_TYPE_BYTES {
        return false;
    }
    out.push_str(name);
    true
}

fn format_qualified_type(namespace: Option<&str>, name: &str) -> Option<String> {
    if !is_safe_clr_name(name) {
        return None;
    }
    if namespace.is_some_and(|ns| {
        ns.len() > MAX_RESOLVED_TYPE_BYTES
            || ns
                .chars()
                .any(crate::decompile::resource_calls::is_hidden_or_control)
    }) {
        return None;
    }
    let clean_name = name.split('`').next().unwrap_or(name);
    let clean_name = if clean_name.is_empty() {
        name
    } else {
        clean_name
    };
    match namespace.filter(|ns| !ns.is_empty()) {
        Some(ns) if ns.len() + 1 + clean_name.len() <= MAX_RESOLVED_TYPE_BYTES => {
            let mut out = String::with_capacity(ns.len() + 1 + clean_name.len());
            out.push_str(ns);
            out.push('.');
            out.push_str(clean_name);
            Some(out)
        }
        _ if clean_name.len() <= MAX_RESOLVED_TYPE_BYTES => Some(clean_name.to_owned()),
        _ => None,
    }
}

impl<'a> Metadata<'a> {
    fn resolve_type_name(&self, token: u32, depth: u8) -> Option<String> {
        if depth >= 8 {
            return None;
        }
        let metadata = self.token_metadata.as_ref()?;
        match token >> 24 {
            1 => {
                let width = metadata.type_ref_scope_width + 2 * self.string_width;
                let row = metadata_row(metadata.type_refs?, width, token, 1)?;
                let name = self.token_name(heap_index(
                    row,
                    metadata.type_ref_scope_width,
                    self.string_width,
                ))?;
                let ns = self.token_name(heap_index(
                    row,
                    metadata.type_ref_scope_width + self.string_width,
                    self.string_width,
                ));
                format_qualified_type(ns, name)
            }
            2 => {
                let row = metadata_row(metadata.type_defs?, metadata.type_def_width, token, 2)?;
                let name = self.token_name(heap_index(row, 4, self.string_width))?;
                let ns = self.token_name(heap_index(row, 4 + self.string_width, self.string_width));
                format_qualified_type(ns, name)
            }
            27 => {
                let row = metadata_row(metadata.type_specs?, self.blob_width, token, 27)?;
                let mut sig = self.signature_at(row, 0)?;
                let mut out = String::new();
                sig.format_type(self, depth + 1, &mut out)?;
                (!out.is_empty()).then_some(out)
            }
            _ => None,
        }
    }

    fn owning_type_for_list(
        &self,
        rid: u32,
        list_offset: usize,
        index_width: usize,
    ) -> Option<String> {
        let metadata = self.token_metadata.as_ref()?;
        let table = metadata.type_defs?;
        let width = metadata.type_def_width;
        if width == 0 || rid == 0 {
            return None;
        }
        let count = table.len() / width;
        if count == 0 {
            return None;
        }
        // TypeDef FieldList/MethodList starts are non-decreasing; binary search
        // finds the last TypeDef whose list start <= rid in O(log N).
        let mut lo = 0usize;
        let mut hi = count;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let row = &table[mid * width..(mid + 1) * width];
            let start = heap_index(row, list_offset, index_width);
            if start <= rid {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo == 0 {
            return None;
        }
        let owner_rid = lo as u32;
        let owner = self.resolve_type_name(0x0200_0000 | owner_rid, 0)?;
        (owner != "<Module>").then_some(owner)
    }

    fn resolve_member_ref_owner_and_name(&self, token: u32) -> Option<(Option<String>, &'a str)> {
        let metadata = self.token_metadata.as_ref()?;
        let parent_width = metadata.member_ref_parent_width;
        let width = parent_width + self.string_width + self.blob_width;
        let row = metadata_row(metadata.member_refs?, width, token, 10)?;
        let parent = heap_index(row, 0, parent_width) as usize;
        let tag = parent & 7;
        let rid = (parent >> 3) as u32;
        if tag == 3 || !(1..=*metadata.member_ref_parent_counts.get(tag)?).contains(&(rid as usize))
        {
            return None;
        }
        let name = self.token_name(heap_index(row, parent_width, self.string_width))?;
        if !is_safe_clr_name(name) {
            return None;
        }
        let owner = match tag {
            0 => self.resolve_type_name(0x0200_0000 | rid, 0),
            1 => self.resolve_type_name(0x0100_0000 | rid, 0),
            2 => {
                let mod_name = metadata
                    .module_refs
                    .and_then(|rows| metadata_row(rows, self.string_width, 0x1a00_0000 | rid, 26))
                    .and_then(|mrow| self.token_name(heap_index(mrow, 0, self.string_width)))?;
                if !is_safe_clr_name(mod_name) {
                    return None;
                }
                Some(mod_name.to_owned())
            }
            4 => self.resolve_type_name(0x1b00_0000 | rid, 0),
            _ => None,
        };
        if owner.as_deref().is_some_and(|o| !is_safe_clr_name(o)) {
            return None;
        }
        Some((owner, name))
    }

    fn resolve_method_name(&self, token: u32) -> Option<String> {
        let metadata = self.token_metadata.as_ref()?;
        match token >> 24 {
            6 => {
                let row = metadata_row(self.methods, self.row_width, token, 6)?;
                let name = self.token_name(heap_index(row, 8, self.string_width))?;
                if !is_safe_clr_name(name) {
                    return None;
                }
                let rid = token & 0x00ff_ffff;
                let owner = self.owning_type_for_list(
                    rid,
                    metadata.type_def_method_list_offset,
                    metadata.type_def_method_index_width,
                );
                Some(match owner {
                    Some(owner) => format!("{owner}.{name}"),
                    None => name.to_owned(),
                })
            }
            10 => {
                let (owner, name) = self.resolve_member_ref_owner_and_name(token)?;
                if !is_safe_clr_name(name) {
                    return None;
                }
                Some(match owner {
                    Some(owner) => format!("{owner}.{name}"),
                    None => name.to_owned(),
                })
            }
            43 => {
                let width = metadata.method_def_or_ref_width;
                let row = metadata_row(metadata.method_specs?, width + self.blob_width, token, 43)?;
                let encoded = heap_index(row, 0, width);
                let table = if encoded & 1 == 0 { 6 } else { 10 };
                let rid = encoded >> 1;
                if !(1..=0x00ff_ffff).contains(&rid) {
                    return None;
                }
                let base = self.resolve_method_name((table << 24) | rid)?;
                let mut sig = self.signature_at(row, width)?;
                let mut formatted = base;
                if sig.consume(0x0a)
                    && let Some(arg_count) = sig.unsigned()
                    && (1..=16).contains(&arg_count)
                {
                    let mut args = String::new();
                    let mut ok = true;
                    for index in 0..arg_count {
                        if index != 0 {
                            args.push_str(", ");
                        }
                        if sig.format_type(self, 1, &mut args).is_none() {
                            ok = false;
                            break;
                        }
                    }
                    if ok && formatted.len() + args.len() + 2 <= MAX_RESOLVED_TYPE_BYTES + 64 {
                        formatted.push('<');
                        formatted.push_str(&args);
                        formatted.push('>');
                    }
                }
                Some(formatted)
            }
            _ => None,
        }
    }

    fn resolve_field_name(&self, token: u32) -> Option<(Option<String>, String)> {
        let metadata = self.token_metadata.as_ref()?;
        match token >> 24 {
            4 => {
                let width = 2 + self.string_width + self.blob_width;
                let row = metadata_row(metadata.fields?, width, token, 4)?;
                let name = self.token_name(heap_index(row, 2, self.string_width))?;
                if !is_safe_clr_name(name) {
                    return None;
                }
                let rid = token & 0x00ff_ffff;
                let owner = self.owning_type_for_list(
                    rid,
                    metadata.type_def_field_list_offset,
                    metadata.type_def_field_index_width,
                );
                Some((owner, name.to_owned()))
            }
            10 => {
                let (owner, name) = self.resolve_member_ref_owner_and_name(token)?;
                if !is_safe_clr_name(name) {
                    return None;
                }
                Some((owner, name.to_owned()))
            }
            _ => None,
        }
    }

    fn resolve_user_string(&self, token: u32) -> Option<String> {
        let strings = self.token_metadata.as_ref()?.user_strings.as_ref()?;
        if !strings.valid_token(token) {
            return None;
        }
        let offset = (token & 0x00ff_ffff) as usize;
        let mut entry = Signature::new(strings.heap.get(offset..)?);
        let length = entry.unsigned()?;
        let raw = entry.0.get(..length.checked_sub(1)?)?;
        let units = raw
            .chunks_exact(2)
            .map(|pair| u16::from_le_bytes([pair[0], pair[1]]));
        let mut out = String::with_capacity(raw.len().min(MAX_USER_STRING_CHARS) + 4);
        out.push('"');
        let mut emitted = 0usize;
        let mut truncated = false;
        for decoded in std::char::decode_utf16(units) {
            if emitted >= MAX_USER_STRING_CHARS {
                truncated = true;
                break;
            }
            match decoded {
                Ok('\\') => out.push_str("\\\\"),
                Ok('"') => out.push_str("\\\""),
                Ok('\n') => out.push_str("\\n"),
                Ok('\r') => out.push_str("\\r"),
                Ok('\t') => out.push_str("\\t"),
                Ok('\0') => out.push_str("\\0"),
                Ok(ch) if crate::decompile::resource_calls::is_hidden_or_control(ch) => {
                    use std::fmt::Write;
                    let code = ch as u32;
                    if code <= 0xffff {
                        let _ = write!(out, "\\u{code:04x}");
                    } else {
                        let _ = write!(out, "\\u{{{code:x}}}");
                    }
                }
                Ok(ch) => out.push(ch),
                Err(unpaired) => {
                    use std::fmt::Write;
                    let _ = write!(out, "\\u{:04x}", unpaired.unpaired_surrogate());
                }
            }
            emitted += 1;
        }
        if truncated {
            out.push_str("...");
        }
        out.push('"');
        Some(out)
    }
}

impl<'a> Signature<'a> {
    fn format_type(&mut self, meta: &Metadata<'_>, depth: u8, out: &mut String) -> Option<()> {
        use std::fmt::Write;
        if depth >= 8 || out.len() >= MAX_RESOLVED_TYPE_BYTES {
            return None;
        }
        self.1 = self.1.checked_sub(1)?;
        self.modifiers()?;
        match self.byte()? {
            0x01 => push_sanitized_ident(out, "void").then_some(()),
            0x02 => push_sanitized_ident(out, "bool").then_some(()),
            0x03 => push_sanitized_ident(out, "char").then_some(()),
            0x04 => push_sanitized_ident(out, "sbyte").then_some(()),
            0x05 => push_sanitized_ident(out, "byte").then_some(()),
            0x06 => push_sanitized_ident(out, "short").then_some(()),
            0x07 => push_sanitized_ident(out, "ushort").then_some(()),
            0x08 => push_sanitized_ident(out, "int").then_some(()),
            0x09 => push_sanitized_ident(out, "uint").then_some(()),
            0x0a => push_sanitized_ident(out, "long").then_some(()),
            0x0b => push_sanitized_ident(out, "ulong").then_some(()),
            0x0c => push_sanitized_ident(out, "float").then_some(()),
            0x0d => push_sanitized_ident(out, "double").then_some(()),
            0x0e => push_sanitized_ident(out, "string").then_some(()),
            0x18 => push_sanitized_ident(out, "nint").then_some(()),
            0x19 => push_sanitized_ident(out, "nuint").then_some(()),
            0x1c => push_sanitized_ident(out, "object").then_some(()),
            0x0f => {
                self.modifiers()?;
                if self.consume(0x01) {
                    push_sanitized_ident(out, "void*").then_some(())
                } else {
                    self.format_type(meta, depth + 1, out)?;
                    push_sanitized_ident(out, "*").then_some(())
                }
            }
            0x10 => {
                push_sanitized_ident(out, "ref ").then_some(())?;
                self.format_type(meta, depth + 1, out)
            }
            0x11 | 0x12 => {
                let encoded = self.unsigned()?;
                let table = match encoded & 3 {
                    0 => 2u32,
                    1 => 1u32,
                    2 => 27u32,
                    _ => return None,
                };
                let rid = (encoded >> 2) as u32;
                let name = meta.resolve_type_name((table << 24) | rid, depth + 1)?;
                push_sanitized_ident(out, &name).then_some(())
            }
            0x13 => {
                let idx = self.unsigned()?;
                let _ = write!(out, "T{idx}");
                Some(())
            }
            0x1e => {
                let idx = self.unsigned()?;
                let _ = write!(out, "M{idx}");
                Some(())
            }
            0x14 => {
                self.format_type(meta, depth + 1, out)?;
                let rank = self.unsigned()?;
                let sizes = self.unsigned()?;
                if rank == 0 || sizes > rank {
                    return None;
                }
                for _ in 0..sizes {
                    self.unsigned()?;
                }
                let lower_bounds = self.unsigned()?;
                if lower_bounds > rank {
                    return None;
                }
                for _ in 0..lower_bounds {
                    self.compressed()?;
                }
                out.push('[');
                for _ in 1..rank.min(8) {
                    out.push(',');
                }
                out.push(']');
                Some(())
            }
            0x15 => {
                if !matches!(self.byte()?, 0x11 | 0x12) {
                    return None;
                }
                let encoded = self.unsigned()?;
                let table = match encoded & 3 {
                    0 => 2u32,
                    1 => 1u32,
                    2 => 27u32,
                    _ => return None,
                };
                let rid = (encoded >> 2) as u32;
                let base = meta.resolve_type_name((table << 24) | rid, depth + 1)?;
                push_sanitized_ident(out, &base).then_some(())?;
                let arguments = self.unsigned()?;
                if !(1..=16).contains(&arguments) {
                    return None;
                }
                out.push('<');
                for i in 0..arguments {
                    if i != 0 {
                        out.push_str(", ");
                    }
                    self.format_type(meta, depth + 1, out)?;
                }
                out.push('>');
                Some(())
            }
            0x1d => {
                self.format_type(meta, depth + 1, out)?;
                push_sanitized_ident(out, "[]").then_some(())
            }
            _ => None,
        }
    }
}

pub(crate) fn method_count(bytes: &[u8]) -> Result<usize> {
    Ok(Metadata::parse(bytes)?.total_methods())
}

fn checked_method(metadata: &Metadata<'_>, token: u32) -> Result<ClrMethod> {
    let row_id = (token & 0x00ff_ffff) as usize;
    ensure!(
        token >> 24 == 6 && (1..=metadata.total_methods()).contains(&row_id),
        "failed: invalid MethodDef token {token:#010x}"
    );
    Ok(metadata.method(row_id - 1))
}

pub fn instructions(
    bytes: &[u8],
    token: u32,
    start: usize,
    limit: usize,
) -> Result<ClrInstructionPage> {
    let method = method_by_token(bytes, token)?;
    let mut page = ClrInstructionPage {
        status: method.body_status,
        error: method.body_error.clone(),
        method,
        start,
        next: None,
        instructions: Vec::new(),
    };
    let Some(body) = &page.method.body else {
        return Ok(page);
    };
    let code = bytes_at(bytes, body.code_file_offset, body.code_size).unwrap();
    let limit = limit.clamp(1, MAX_PAGE);
    let mut offset = 0;
    let mut index = 0;
    while offset < code.len() {
        if offset >= MAX_CIL_SCAN_BYTES {
            page.status = "partial";
            page.error = Some("CIL scan reached the byte limit".into());
            break;
        }
        if page.instructions.len() == limit {
            page.next = Some(index);
            break;
        }
        match decode_instruction(code, offset, body.code_file_offset) {
            Ok(instruction) => {
                offset += instruction.size;
                if index >= start {
                    page.instructions.push(instruction);
                }
                index += 1;
            }
            Err(error) => {
                page.status = if index == 0 { "failed" } else { "partial" };
                page.error = Some(format!("IL offset {offset:#x}: {error}"));
                break;
            }
        }
    }
    Ok(page)
}

/// Pages syntactic transfers by record ordinal. Each switch case has its own
/// ordinal, followed by the default fallthrough. Exception boundaries repeat
/// on every page and describe clauses, without inferring dispatch edges.
pub fn control_flow(
    bytes: &[u8],
    token: u32,
    start: usize,
    limit: usize,
) -> Result<ClrControlFlowPage> {
    let method = method_by_token(bytes, token)?;
    let mut edges = Vec::new();
    let Ok(mut page) =
        control_flow_with_method(bytes, method, start, limit.clamp(1, MAX_PAGE), |edge| {
            edges.push(edge);
            Ok::<_, std::convert::Infallible>(())
        });
    page.edges = edges;
    Ok(page)
}

/// Decode boundary evidence once and visit a bounded prefix of transfer rows.
/// A callback failure is returned separately from CLR input errors.
pub(crate) fn visit_control_flow<E>(
    bytes: &[u8],
    token: u32,
    max_edges: usize,
    emit: impl FnMut(ClrControlFlowEdge) -> std::result::Result<(), E>,
) -> Result<std::result::Result<ClrControlFlowPage, E>> {
    let method = method_by_token(bytes, token)?;
    Ok(control_flow_with_method(bytes, method, 0, max_edges, emit))
}

fn control_flow_with_method<E>(
    bytes: &[u8],
    method: ClrMethod,
    start: usize,
    limit: usize,
    mut emit: impl FnMut(ClrControlFlowEdge) -> std::result::Result<(), E>,
) -> std::result::Result<ClrControlFlowPage, E> {
    let mut page = ClrControlFlowPage {
        status: method.body_status,
        error: method.body_error.clone(),
        method,
        coverage: CONTROL_FLOW_COVERAGE,
        start,
        next: None,
        decoded_bytes: 0,
        edges: Vec::new(),
        exception_boundaries: Vec::new(),
    };
    if let Some(body) = &page.method.body {
        let code = bytes_at(bytes, body.code_file_offset, body.code_size).unwrap();
        let boundaries = ControlFlowBoundaries::scan(code, body.code_file_offset);
        page.decoded_bytes = boundaries.decoded_end;
        if let Some(error) = &boundaries.error {
            page.status = if page.decoded_bytes == 0 {
                "failed"
            } else {
                "partial"
            };
            page.error = Some(error.clone());
        }
        let mut invalid_or_unresolved = false;
        page.next = boundaries.visit_edges(code, start, limit, |edge| {
            invalid_or_unresolved |=
                edge.target_il_offset.is_some() && edge.target_status != "valid";
            emit(edge)
        })?;
        for region in &body.exception_regions {
            for (kind, offset) in [
                ("try_start", Some(region.try_il_offset)),
                ("try_end", Some(region.try_il_offset + region.try_length)),
                ("handler_start", Some(region.handler_il_offset)),
                (
                    "handler_end",
                    Some(region.handler_il_offset + region.handler_length),
                ),
                ("filter_start", region.filter_il_offset),
            ] {
                let Some(offset) = offset else { continue };
                let (status, file_offset) = if offset as usize == code.len() {
                    // The exclusive range end can equal the method end.
                    let status = if boundaries.error.is_none() {
                        "valid"
                    } else {
                        "unresolved"
                    };
                    (status, Some(body.code_file_offset + code.len()))
                } else {
                    boundaries.target(i64::from(offset), code.len(), false)
                };
                page.exception_boundaries.push(ClrExceptionBoundary {
                    clause_file_offset: region.file_offset,
                    kind,
                    il_offset: offset as usize,
                    file_offset,
                    status,
                });
            }
        }
        if page.status == "complete"
            && (invalid_or_unresolved
                || page
                    .exception_boundaries
                    .iter()
                    .any(|boundary| boundary.status != "valid"))
        {
            page.status = "partial";
            page.error = Some(
                "page contains invalid or unresolved CIL targets or exception boundaries".into(),
            );
        }
    }
    Ok(page)
}

struct ControlFlowBoundaries {
    branch_starts: Vec<u8>,
    file_start: usize,
    decoded_end: usize,
    complete_prefix_end: usize,
    error: Option<String>,
}

impl ControlFlowBoundaries {
    fn scan(code: &[u8], file_start: usize) -> Self {
        let scan_end = code.len().min(MAX_CIL_SCAN_BYTES);
        let mut boundaries = Self {
            branch_starts: vec![0; scan_end.div_ceil(8)],
            file_start,
            decoded_end: 0,
            complete_prefix_end: 0,
            error: None,
        };
        let mut prefix_start = None;
        while boundaries.decoded_end < scan_end {
            let offset = boundaries.decoded_end;
            let instruction = match decode_instruction(code, offset, file_start) {
                Ok(instruction) if instruction.size <= scan_end - offset => instruction,
                Ok(_) => break,
                Err(error) => {
                    boundaries.error = Some(format!("IL offset {offset:#x}: {error}"));
                    break;
                }
            };
            boundaries.decoded_end += instruction.size;
            if is_cil_prefix(instruction.opcode) {
                prefix_start.get_or_insert(offset);
            } else {
                // ECMA-335 allows explicit transfers to the first prefix only.
                let start = prefix_start.take().unwrap_or(offset);
                boundaries.branch_starts[start / 8] |= 1 << (start % 8);
                boundaries.complete_prefix_end = boundaries.decoded_end;
            }
        }
        if boundaries.error.is_none() {
            boundaries.error = if boundaries.decoded_end < code.len() {
                Some("CIL scan reached the byte limit".into())
            } else if let Some(offset) = prefix_start {
                Some(format!(
                    "IL offset {offset:#x}: unterminated prefix sequence"
                ))
            } else if code.is_empty() {
                Some("empty CIL method body".into())
            } else {
                None
            };
        }
        boundaries
    }

    fn target(
        &self,
        offset: i64,
        code_size: usize,
        fallthrough: bool,
    ) -> (&'static str, Option<usize>) {
        let Ok(offset) = usize::try_from(offset) else {
            return ("invalid", None);
        };
        if offset >= code_size {
            return ("invalid", None);
        }
        let status = if fallthrough && offset < self.decoded_end {
            "valid"
        } else if offset >= self.complete_prefix_end {
            "unresolved"
        } else if self.branch_starts[offset / 8] & (1 << (offset % 8)) != 0 {
            "valid"
        } else {
            "invalid"
        };
        (status, Some(self.file_start + offset))
    }

    #[cfg(test)]
    fn edges(
        &self,
        code: &[u8],
        start: usize,
        limit: usize,
    ) -> (Vec<ClrControlFlowEdge>, Option<usize>) {
        let mut edges = Vec::new();
        let Ok(next) = self.visit_edges(code, start, limit, |edge| {
            edges.push(edge);
            Ok::<_, std::convert::Infallible>(())
        });
        (edges, next)
    }

    fn visit_edges<E>(
        &self,
        code: &[u8],
        start: usize,
        limit: usize,
        mut emit: impl FnMut(ClrControlFlowEdge) -> std::result::Result<(), E>,
    ) -> std::result::Result<Option<usize>, E> {
        let mut offset = 0;
        let mut index = 0;
        let end = start.saturating_add(limit);
        while offset < self.decoded_end {
            let instruction = decode_instruction(code, offset, self.file_start)
                .expect("instruction extent already decoded");
            let case_count = instruction.switch_target_count.unwrap_or(0) as usize;
            let extra_branch = usize::from(matches!(instruction.opcode, 0x2c..=0x37 | 0x39..=0x44));
            let count = case_count + 1 + extra_branch;
            for record in start.max(index)..end.min(index + count) {
                emit(self.edge(
                    code,
                    &instruction,
                    record - index,
                    case_count,
                    extra_branch != 0,
                ))?;
            }
            index += count;
            offset += instruction.size;
            if index > end || (index == end && offset < self.decoded_end) {
                return Ok(Some(end));
            }
        }
        Ok(None)
    }

    fn edge(
        &self,
        code: &[u8],
        instruction: &ClrInstruction,
        index: usize,
        case_count: usize,
        conditional: bool,
    ) -> ClrControlFlowEdge {
        let next = (instruction.il_offset + instruction.size) as i64;
        let operand = instruction.operand_file_offset;
        let mut switch_index = None;
        let (kind, target, operand_file_offset, no_target_status) = match instruction.opcode {
            0x45 if index < case_count => {
                let case_operand = operand + 4 + index * 4;
                let relative = dword(code, case_operand - self.file_start).unwrap() as i32;
                switch_index = Some(index);
                (
                    "switch_case",
                    Some(next + i64::from(relative)),
                    Some(case_operand),
                    "",
                )
            }
            0x45 => ("switch_default", Some(next), None, ""),
            0x38 | 0x2b => (
                "branch",
                instruction.branch_target_il_offset,
                Some(operand),
                "",
            ),
            0xdd | 0xde => (
                "leave_destination",
                instruction.branch_target_il_offset,
                Some(operand),
                "",
            ),
            _ if conditional && index == 0 => (
                "conditional_branch",
                instruction.branch_target_il_offset,
                Some(operand),
                "",
            ),
            0x27 => ("jmp", None, Some(operand), "unresolved"),
            0x2a => ("return", None, None, "not_applicable"),
            0x7a | 0xfe1a => ("exception_dispatch", None, None, "unresolved"),
            0xdc | 0xfe11 => ("exception_continuation", None, None, "unresolved"),
            opcode if is_cil_prefix(opcode) => ("prefix_continuation", Some(next), None, ""),
            _ => ("fallthrough", Some(next), None, ""),
        };
        let sequential = matches!(
            kind,
            "fallthrough" | "switch_default" | "prefix_continuation"
        );
        let (target_status, target_file_offset) = target
            .map_or((no_target_status, None), |offset| {
                self.target(offset, code.len(), sequential)
            });
        let provenance = if operand_file_offset.is_some() {
            "encoded_operand"
        } else if sequential {
            "instruction_extent"
        } else {
            "opcode"
        };
        ClrControlFlowEdge {
            source_il_offset: instruction.il_offset,
            source_file_offset: instruction.file_offset,
            opcode: instruction.opcode,
            mnemonic: instruction.mnemonic,
            kind,
            provenance,
            operand_file_offset,
            switch_index,
            target_il_offset: target,
            target_file_offset,
            target_status,
        }
    }
}

fn is_cil_prefix(opcode: u16) -> bool {
    matches!(opcode, 0xfe12..=0xfe14 | 0xfe16 | 0xfe19 | 0xfe1e)
}

pub(crate) fn decode_instruction(
    code: &[u8],
    offset: usize,
    file_start: usize,
) -> Result<ClrInstruction> {
    let first = code[offset];
    let (opcode, opcode_size) = if first == 0xfe {
        let second = *code.get(offset + 1).context("truncated two-byte opcode")?;
        (0xfe00 | u16::from(second), 2)
    } else {
        (u16::from(first), 1)
    };
    let (mnemonic, operand_kind, width) =
        opcode_info(opcode).with_context(|| format!("reserved or unknown opcode {opcode:#x}"))?;
    let operand = offset + opcode_size;
    let switch_target_count = if operand_kind == "switch" {
        Some(dword(code, operand).context("truncated switch count")?)
    } else {
        None
    };
    let operand_size = match switch_target_count {
        Some(count) => (count as usize)
            .checked_mul(4)
            .and_then(|size| size.checked_add(4))
            .context("switch target table size overflow")?,
        None => width,
    };
    let raw_operand = bytes_at(code, operand, operand_size).context("truncated operand")?;
    let size = opcode_size + operand_size;
    let operand_value = match (operand_kind, operand_size) {
        ("branch" | "integer", 1) => Some(i64::from(raw_operand[0] as i8)),
        ("branch" | "integer", 4) => Some(i64::from(dword(raw_operand, 0).unwrap() as i32)),
        ("integer", 8) => Some(qword(raw_operand, 0).unwrap() as i64),
        ("variable" | "alignment" | "prefix_mask", 1) => Some(i64::from(raw_operand[0])),
        ("variable", 2) => Some(i64::from(word(raw_operand, 0).unwrap())),
        (
            "field_token" | "method_token" | "signature_token" | "string_token" | "token"
            | "type_token",
            4,
        ) => Some(i64::from(dword(raw_operand, 0).unwrap())),
        _ => None,
    };
    let branch_target_il_offset = if operand_kind == "branch" {
        operand_value.map(|displacement| (offset + size) as i64 + displacement)
    } else {
        None
    };
    Ok(ClrInstruction {
        il_offset: offset,
        file_offset: file_start + offset,
        size,
        opcode,
        mnemonic,
        operand_kind,
        operand_file_offset: file_start + operand,
        operand_size,
        operand_value,
        branch_target_il_offset,
        switch_target_count,
    })
}

// Opcode encodings from ECMA-335 III, cross-checked against .NET CoreCLR opcode.def.
fn opcode_info(opcode: u16) -> Option<(&'static str, &'static str, usize)> {
    Some(match opcode {
        0x00 => ("nop", "none", 0),
        0x01 => ("break", "none", 0),
        0x02 => ("ldarg.0", "none", 0),
        0x03 => ("ldarg.1", "none", 0),
        0x04 => ("ldarg.2", "none", 0),
        0x05 => ("ldarg.3", "none", 0),
        0x06 => ("ldloc.0", "none", 0),
        0x07 => ("ldloc.1", "none", 0),
        0x08 => ("ldloc.2", "none", 0),
        0x09 => ("ldloc.3", "none", 0),
        0x0a => ("stloc.0", "none", 0),
        0x0b => ("stloc.1", "none", 0),
        0x0c => ("stloc.2", "none", 0),
        0x0d => ("stloc.3", "none", 0),
        0x0e => ("ldarg.s", "variable", 1),
        0x0f => ("ldarga.s", "variable", 1),
        0x10 => ("starg.s", "variable", 1),
        0x11 => ("ldloc.s", "variable", 1),
        0x12 => ("ldloca.s", "variable", 1),
        0x13 => ("stloc.s", "variable", 1),
        0x14 => ("ldnull", "none", 0),
        0x15 => ("ldc.i4.m1", "none", 0),
        0x16 => ("ldc.i4.0", "none", 0),
        0x17 => ("ldc.i4.1", "none", 0),
        0x18 => ("ldc.i4.2", "none", 0),
        0x19 => ("ldc.i4.3", "none", 0),
        0x1a => ("ldc.i4.4", "none", 0),
        0x1b => ("ldc.i4.5", "none", 0),
        0x1c => ("ldc.i4.6", "none", 0),
        0x1d => ("ldc.i4.7", "none", 0),
        0x1e => ("ldc.i4.8", "none", 0),
        0x1f => ("ldc.i4.s", "integer", 1),
        0x20 => ("ldc.i4", "integer", 4),
        0x21 => ("ldc.i8", "integer", 8),
        0x22 => ("ldc.r4", "float", 4),
        0x23 => ("ldc.r8", "float", 8),
        0x25 => ("dup", "none", 0),
        0x26 => ("pop", "none", 0),
        0x27 => ("jmp", "method_token", 4),
        0x28 => ("call", "method_token", 4),
        0x29 => ("calli", "signature_token", 4),
        0x2a => ("ret", "none", 0),
        0x2b => ("br.s", "branch", 1),
        0x2c => ("brfalse.s", "branch", 1),
        0x2d => ("brtrue.s", "branch", 1),
        0x2e => ("beq.s", "branch", 1),
        0x2f => ("bge.s", "branch", 1),
        0x30 => ("bgt.s", "branch", 1),
        0x31 => ("ble.s", "branch", 1),
        0x32 => ("blt.s", "branch", 1),
        0x33 => ("bne.un.s", "branch", 1),
        0x34 => ("bge.un.s", "branch", 1),
        0x35 => ("bgt.un.s", "branch", 1),
        0x36 => ("ble.un.s", "branch", 1),
        0x37 => ("blt.un.s", "branch", 1),
        0x38 => ("br", "branch", 4),
        0x39 => ("brfalse", "branch", 4),
        0x3a => ("brtrue", "branch", 4),
        0x3b => ("beq", "branch", 4),
        0x3c => ("bge", "branch", 4),
        0x3d => ("bgt", "branch", 4),
        0x3e => ("ble", "branch", 4),
        0x3f => ("blt", "branch", 4),
        0x40 => ("bne.un", "branch", 4),
        0x41 => ("bge.un", "branch", 4),
        0x42 => ("bgt.un", "branch", 4),
        0x43 => ("ble.un", "branch", 4),
        0x44 => ("blt.un", "branch", 4),
        0x45 => ("switch", "switch", 0),
        0x46 => ("ldind.i1", "none", 0),
        0x47 => ("ldind.u1", "none", 0),
        0x48 => ("ldind.i2", "none", 0),
        0x49 => ("ldind.u2", "none", 0),
        0x4a => ("ldind.i4", "none", 0),
        0x4b => ("ldind.u4", "none", 0),
        0x4c => ("ldind.i8", "none", 0),
        0x4d => ("ldind.i", "none", 0),
        0x4e => ("ldind.r4", "none", 0),
        0x4f => ("ldind.r8", "none", 0),
        0x50 => ("ldind.ref", "none", 0),
        0x51 => ("stind.ref", "none", 0),
        0x52 => ("stind.i1", "none", 0),
        0x53 => ("stind.i2", "none", 0),
        0x54 => ("stind.i4", "none", 0),
        0x55 => ("stind.i8", "none", 0),
        0x56 => ("stind.r4", "none", 0),
        0x57 => ("stind.r8", "none", 0),
        0x58 => ("add", "none", 0),
        0x59 => ("sub", "none", 0),
        0x5a => ("mul", "none", 0),
        0x5b => ("div", "none", 0),
        0x5c => ("div.un", "none", 0),
        0x5d => ("rem", "none", 0),
        0x5e => ("rem.un", "none", 0),
        0x5f => ("and", "none", 0),
        0x60 => ("or", "none", 0),
        0x61 => ("xor", "none", 0),
        0x62 => ("shl", "none", 0),
        0x63 => ("shr", "none", 0),
        0x64 => ("shr.un", "none", 0),
        0x65 => ("neg", "none", 0),
        0x66 => ("not", "none", 0),
        0x67 => ("conv.i1", "none", 0),
        0x68 => ("conv.i2", "none", 0),
        0x69 => ("conv.i4", "none", 0),
        0x6a => ("conv.i8", "none", 0),
        0x6b => ("conv.r4", "none", 0),
        0x6c => ("conv.r8", "none", 0),
        0x6d => ("conv.u4", "none", 0),
        0x6e => ("conv.u8", "none", 0),
        0x6f => ("callvirt", "method_token", 4),
        0x70 => ("cpobj", "type_token", 4),
        0x71 => ("ldobj", "type_token", 4),
        0x72 => ("ldstr", "string_token", 4),
        0x73 => ("newobj", "method_token", 4),
        0x74 => ("castclass", "type_token", 4),
        0x75 => ("isinst", "type_token", 4),
        0x76 => ("conv.r.un", "none", 0),
        0x79 => ("unbox", "type_token", 4),
        0x7a => ("throw", "none", 0),
        0x7b => ("ldfld", "field_token", 4),
        0x7c => ("ldflda", "field_token", 4),
        0x7d => ("stfld", "field_token", 4),
        0x7e => ("ldsfld", "field_token", 4),
        0x7f => ("ldsflda", "field_token", 4),
        0x80 => ("stsfld", "field_token", 4),
        0x81 => ("stobj", "type_token", 4),
        0x82 => ("conv.ovf.i1.un", "none", 0),
        0x83 => ("conv.ovf.i2.un", "none", 0),
        0x84 => ("conv.ovf.i4.un", "none", 0),
        0x85 => ("conv.ovf.i8.un", "none", 0),
        0x86 => ("conv.ovf.u1.un", "none", 0),
        0x87 => ("conv.ovf.u2.un", "none", 0),
        0x88 => ("conv.ovf.u4.un", "none", 0),
        0x89 => ("conv.ovf.u8.un", "none", 0),
        0x8a => ("conv.ovf.i.un", "none", 0),
        0x8b => ("conv.ovf.u.un", "none", 0),
        0x8c => ("box", "type_token", 4),
        0x8d => ("newarr", "type_token", 4),
        0x8e => ("ldlen", "none", 0),
        0x8f => ("ldelema", "type_token", 4),
        0x90 => ("ldelem.i1", "none", 0),
        0x91 => ("ldelem.u1", "none", 0),
        0x92 => ("ldelem.i2", "none", 0),
        0x93 => ("ldelem.u2", "none", 0),
        0x94 => ("ldelem.i4", "none", 0),
        0x95 => ("ldelem.u4", "none", 0),
        0x96 => ("ldelem.i8", "none", 0),
        0x97 => ("ldelem.i", "none", 0),
        0x98 => ("ldelem.r4", "none", 0),
        0x99 => ("ldelem.r8", "none", 0),
        0x9a => ("ldelem.ref", "none", 0),
        0x9b => ("stelem.i", "none", 0),
        0x9c => ("stelem.i1", "none", 0),
        0x9d => ("stelem.i2", "none", 0),
        0x9e => ("stelem.i4", "none", 0),
        0x9f => ("stelem.i8", "none", 0),
        0xa0 => ("stelem.r4", "none", 0),
        0xa1 => ("stelem.r8", "none", 0),
        0xa2 => ("stelem.ref", "none", 0),
        0xa3 => ("ldelem", "type_token", 4),
        0xa4 => ("stelem", "type_token", 4),
        0xa5 => ("unbox.any", "type_token", 4),
        0xb3 => ("conv.ovf.i1", "none", 0),
        0xb4 => ("conv.ovf.u1", "none", 0),
        0xb5 => ("conv.ovf.i2", "none", 0),
        0xb6 => ("conv.ovf.u2", "none", 0),
        0xb7 => ("conv.ovf.i4", "none", 0),
        0xb8 => ("conv.ovf.u4", "none", 0),
        0xb9 => ("conv.ovf.i8", "none", 0),
        0xba => ("conv.ovf.u8", "none", 0),
        0xc2 => ("refanyval", "type_token", 4),
        0xc3 => ("ckfinite", "none", 0),
        0xc6 => ("mkrefany", "type_token", 4),
        0xd0 => ("ldtoken", "token", 4),
        0xd1 => ("conv.u2", "none", 0),
        0xd2 => ("conv.u1", "none", 0),
        0xd3 => ("conv.i", "none", 0),
        0xd4 => ("conv.ovf.i", "none", 0),
        0xd5 => ("conv.ovf.u", "none", 0),
        0xd6 => ("add.ovf", "none", 0),
        0xd7 => ("add.ovf.un", "none", 0),
        0xd8 => ("mul.ovf", "none", 0),
        0xd9 => ("mul.ovf.un", "none", 0),
        0xda => ("sub.ovf", "none", 0),
        0xdb => ("sub.ovf.un", "none", 0),
        0xdc => ("endfinally", "none", 0),
        0xdd => ("leave", "branch", 4),
        0xde => ("leave.s", "branch", 1),
        0xdf => ("stind.i", "none", 0),
        0xe0 => ("conv.u", "none", 0),
        0xfe00 => ("arglist", "none", 0),
        0xfe01 => ("ceq", "none", 0),
        0xfe02 => ("cgt", "none", 0),
        0xfe03 => ("cgt.un", "none", 0),
        0xfe04 => ("clt", "none", 0),
        0xfe05 => ("clt.un", "none", 0),
        0xfe06 => ("ldftn", "method_token", 4),
        0xfe07 => ("ldvirtftn", "method_token", 4),
        0xfe09 => ("ldarg", "variable", 2),
        0xfe0a => ("ldarga", "variable", 2),
        0xfe0b => ("starg", "variable", 2),
        0xfe0c => ("ldloc", "variable", 2),
        0xfe0d => ("ldloca", "variable", 2),
        0xfe0e => ("stloc", "variable", 2),
        0xfe0f => ("localloc", "none", 0),
        0xfe11 => ("endfilter", "none", 0),
        0xfe12 => ("unaligned.", "alignment", 1),
        0xfe13 => ("volatile.", "none", 0),
        0xfe14 => ("tail.", "none", 0),
        0xfe15 => ("initobj", "type_token", 4),
        0xfe16 => ("constrained.", "type_token", 4),
        0xfe17 => ("cpblk", "none", 0),
        0xfe18 => ("initblk", "none", 0),
        0xfe19 => ("no.", "prefix_mask", 1),
        0xfe1a => ("rethrow", "none", 0),
        0xfe1c => ("sizeof", "type_token", 4),
        0xfe1d => ("refanytype", "none", 0),
        0xfe1e => ("readonly.", "none", 0),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::{
        CilCallSignature, ControlFlowBoundaries, Metadata, Pe, PseudocodeInput, Signature,
        TokenMetadata, UserStrings, decode_instruction, error_status, inspect, metadata_row,
        parse_body,
    };

    #[test]
    fn methoddef_signature_counts_arguments_and_return_slots() {
        assert_eq!(Signature::new(&[0, 0, 1]).method_shape(0x10), Some((0, 0)));
        assert_eq!(
            // Instance generic method. Modified void return, byref method generic argument
            // and an array of int32 parameters.
            Signature::new(&[0x30, 1, 2, 0x20, 5, 1, 0x10, 0x1e, 0, 0x1d, 8]).method_shape(0),
            Some((3, 0))
        );
        assert_eq!(
            Signature::new(&[5, 1, 0x0f, 1, 0x16]).method_shape(0x10),
            Some((1, 1))
        );
        for signature in [
            &[0x60, 0, 1][..],   // explicit this
            &[0x20, 0, 1],       // static flags disagree with has-this
            &[0, 0x80, 0, 1],    // noncanonical count
            &[0, 1, 1],          // missing parameter
            &[0, 1, 1, 1],       // void parameter
            &[0, 0, 1, 8],       // trailing payload
            &[0, 0, 0x1f, 3, 1], // reserved TypeDefOrRef tag
            &[0, 0, 0x10, 1],    // byref void
        ] {
            assert_eq!(Signature::new(signature).method_shape(0x10), None);
        }
    }

    #[test]
    fn standalone_signature_requires_a_local_blob_and_checked_table_row() {
        let heap = [0, 3, 0, 0, 1, 6, 7, 2, 0x45, 0x10, 8, 0x16];
        let signatures = [1, 0, 0, 0, 5, 0, 0, 0];
        let row = metadata_row(&signatures, 4, 0x1100_0002, 0x11).unwrap();
        let blob = super::heap_index(row, 0, 4);
        assert_eq!(
            Signature::from_heap(&heap, blob).unwrap().local_count(),
            Some(2)
        );
        assert_eq!(Signature::from_heap(&heap, 1).unwrap().local_count(), None);
        assert!(Signature::from_heap(&heap, 0).is_none());
        assert!(Signature::from_heap(&heap[..11], blob).is_none());
        for token in [0x0600_0002, 0x1100_0000, 0x1100_0003] {
            assert!(metadata_row(&signatures, 4, token, 0x11).is_none());
        }
        for signature in [&[7, 0][..], &[7, 2, 8], &[7, 1, 8, 8], &[7, 1, 0x10, 1]] {
            assert_eq!(Signature::new(signature).local_count(), None);
        }
    }

    #[test]
    fn pseudocode_resolves_bounded_and_distinct_call_and_field_tokens() {
        let blobs = [
            0, 4, 0x20, 1, 1, 8, // .ctor(int32)
            4, 0, 1, 8, 8, // static int32 Method(int32)
            2, 6, 8, // int32 Field
            3, 0, 1, 1, // method with missing parameter
        ];
        let methods = [
            0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, // .ctor
            0, 0, 0, 0, 0, 0, 0x10, 0, 7, 0, 6, 0, 0, 0, // static method
            0, 0, 0, 0, 0, 0, 0x10, 0, 1, 0, 1, 0, 0, 0, // flags conflict
        ];
        let fields = [0x10, 0, 14, 0, 11, 0, 0, 0, 14, 0, 11, 0];
        let member_refs = [
            9, 0, 1, 0, 1, 0, // instance constructor on TypeRef #1
            9, 0, 14, 0, 11, 0, // field on TypeRef #1
            17, 0, 1, 0, 1, 0, // missing TypeRef #2
            9, 0, 7, 0, 14, 0, // malformed method blob
            15, 0, 1, 0, 1, 0, // reserved parent tag
        ];
        let input = PseudocodeInput(Metadata {
            pe: Pe {
                data: &[],
                sections: None,
                headers_size: 0,
                cli_rva: 0,
                cli_size: 0,
            },
            cli_flags: 0,
            managed_native_header_rva: 0,
            methods: &methods,
            strings: b"\0.ctor\0Method\0Field\0",
            row_width: 14,
            string_width: 2,
            blob_width: 2,
            blobs: Some(&blobs),
            standalone_signatures: None,
            token_metadata: Some(TokenMetadata {
                type_refs: None,
                type_ref_scope_width: 2,
                type_defs: None,
                type_def_width: 14,
                type_def_field_list_offset: 10,
                type_def_field_index_width: 2,
                type_def_method_list_offset: 12,
                type_def_method_index_width: 2,
                module_refs: None,
                type_specs: None,
                method_specs: None,
                method_def_or_ref_width: 2,
                fields: Some(&fields),
                member_refs: Some(&member_refs),
                member_ref_parent_width: 2,
                member_ref_parent_counts: [0, 1, 0, 3, 0],
                user_strings: None,
            }),
        });
        let ctor = CilCallSignature {
            parameter_count: 1,
            has_this: true,
            return_slots: 0,
            constructor: true,
        };
        assert_eq!(input.call_signature(0x0600_0001), Some(ctor));
        assert_eq!(input.call_signature(0x0a00_0001), Some(ctor));
        assert_eq!(
            input.call_signature(0x0600_0002),
            Some(CilCallSignature {
                parameter_count: 1,
                has_this: false,
                return_slots: 1,
                constructor: false,
            }),
        );
        for token in [
            0x0600_0000,
            0x0600_0003,
            0x0600_0004,
            0x0a00_0002,
            0x0a00_0003,
            0x0a00_0004,
            0x0a00_0005,
            0x2b00_0001,
        ] {
            assert_eq!(input.call_signature(token), None, "{token:#010x}");
        }
        assert!(input.valid_field(0x80, 0x0400_0001));
        assert!(input.valid_field(0x7b, 0x0400_0002));
        assert!(input.valid_field(0x7c, 0x0a00_0002));
        assert!(input.valid_field(0x7f, 0x0a00_0002));
        assert!(!input.valid_field(0x7b, 0x0400_0001));
        assert!(!input.valid_field(0x80, 0x0400_0002));
        assert!(!input.valid_field(0x7c, 0x0a00_0001));
        assert!(!input.valid_field(0x7c, 0x0400_0003));
    }

    #[test]
    fn user_string_tokens_require_matching_entry_boundaries() {
        let strings = UserStrings {
            heap: &[0, 3, 1, 0, 1, 1, 0, 3, 2, 0, 2, 3, 0],
            entry_offsets: Default::default(),
        };
        assert!(strings.valid_token(0x7000_0001)); // UTF-16 payload
        assert!(strings.valid_token(0x7000_0005)); // Empty string
        for token in [
            0x7000_0000,
            0x7000_0002,
            0x7000_0007,
            0x7000_000b,
            0x7000_000d,
            0x0600_0001,
        ] {
            assert!(!strings.valid_token(token), "{token:#010x}");
        }
    }

    #[test]
    fn control_flow_pages_switch_cases_and_checks_operand_boundaries() {
        let code = [
            0x45, 3, 0, 0, 0, // switch with three signed offsets relative to IL 17
            0xef, 0xff, 0xff, 0xff, // IL 0 (valid backward target)
            3, 0, 0, 0, // IL 20 (inside an ldc.i4 operand)
            8, 0, 0, 0, // IL 25 (outside the body)
            0x2c, 0, // brfalse.s to IL 19 (ldc.i4 opcode)
            0x20, 0, 0, 0, 0, 0x2a,
        ];
        let boundaries = ControlFlowBoundaries::scan(&code, 0x100);
        assert!(boundaries.error.is_none());
        let (edges, next) = boundaries.edges(&code, 0, 2);
        assert_eq!(next, Some(2));
        assert_eq!(edges[0].switch_index, Some(0));
        assert_eq!(edges[0].operand_file_offset, Some(0x105));
        assert_eq!(edges[0].target_il_offset, Some(0));
        assert_eq!(edges[0].target_file_offset, Some(0x100));
        assert_eq!(edges[0].target_status, "valid");
        assert_eq!(edges[1].target_status, "invalid");
        assert_eq!(edges[1].target_file_offset, Some(0x114));

        let (edges, next) = boundaries.edges(&code, 2, 4);
        assert_eq!(next, Some(6));
        assert_eq!(edges[0].target_status, "invalid");
        assert_eq!(edges[0].target_file_offset, None);
        assert_eq!(edges[1].kind, "switch_default");
        assert_eq!(edges[1].target_il_offset, Some(17));
        assert_eq!(edges[2].kind, "conditional_branch");
        assert_eq!(edges[2].target_status, "valid");
        assert_eq!(edges[3].kind, "fallthrough");
        let (edges, next) = boundaries.edges(&code, 6, 2);
        assert_eq!(next, None);
        assert_eq!(edges.last().unwrap().kind, "return");
    }

    #[test]
    fn control_flow_distinguishes_prefix_interiors_and_undecoded_targets() {
        let code = [
            0x2c, 0, // valid target at start of prefix chain
            0xfe, 0x13, // volatile.
            0x4a, // ldind.i4
            0x2c, 0xfd, // invalid target at ldind.i4 following a prefix
            0x2b, 0, // unresolved target at the truncated opcode
            0xfe,
        ];
        let boundaries = ControlFlowBoundaries::scan(&code, 0x100);
        assert_eq!(boundaries.decoded_end, 9);
        assert!(boundaries.error.is_some());
        let (edges, next) = boundaries.edges(&code, 0, 10);
        assert_eq!(next, None);
        assert_eq!(edges[0].target_status, "valid");
        assert_eq!(edges[2].kind, "prefix_continuation");
        assert_eq!(edges[2].target_status, "valid");
        assert_eq!(edges[4].target_status, "invalid");
        assert_eq!(edges[6].target_status, "unresolved");
        assert_eq!(edges[6].target_file_offset, Some(0x109));
    }

    #[test]
    fn overlapping_virtual_ranges_reject_ambiguous_pe_mappings() {
        let data = [0; 0x100];
        let mut sections = [0; 80];
        for (index, base, raw_start) in [(0, 0x40u32, 0x80u32), (40, 0x70u32, 0xc0u32)] {
            sections[index + 8..index + 12].copy_from_slice(&0x30u32.to_le_bytes());
            sections[index + 12..index + 16].copy_from_slice(&base.to_le_bytes());
            sections[index + 16..index + 20].copy_from_slice(&0x30u32.to_le_bytes());
            sections[index + 20..index + 24].copy_from_slice(&raw_start.to_le_bytes());
        }
        let pe = Pe {
            data: &data,
            sections: Some(&sections),
            headers_size: 0x60,
            cli_rva: 0,
            cli_size: 0,
        };
        assert_eq!(pe.map(0x30).map(|(_, data)| data.len()), Some(0x10));
        assert!(pe.map(0x40).is_none());
        assert_eq!(
            pe.map(0x60).map(|(offset, data)| (offset, data.len())),
            Some((0xa0, 0x10))
        );

        let mut overlapping_sections = sections;
        overlapping_sections[52..56].copy_from_slice(&0x68u32.to_le_bytes());
        let pe = Pe {
            sections: Some(&overlapping_sections),
            ..pe
        };
        assert_eq!(pe.map(0x60).map(|(_, data)| data.len()), Some(8));
        assert!(pe.map(0x68).is_none());
        assert_eq!(
            error_status(&inspect(b"MZ", 0, 1).err().unwrap()),
            "unsupported"
        );
    }

    #[test]
    fn instruction_extents_preserve_switch_and_branch_operands() {
        let code = [
            0x45, 1, 0, 0, 0, 2, 0, 0, 0, // switch: one 32-bit displacement
            0x2b, 0xf5, // branch back to IL offset 0
            0xfe, 0x09, 0x34, 0x12, // ldarg with a 16-bit argument number
        ];
        let switch = decode_instruction(&code, 0, 0x100).unwrap();
        assert_eq!(switch.switch_target_count, Some(1));
        assert_eq!(
            (switch.operand_file_offset, switch.operand_size),
            (0x101, 8)
        );
        let branch = decode_instruction(&code, switch.size, 0x100).unwrap();
        assert_eq!(branch.operand_value, Some(-11));
        assert_eq!(branch.branch_target_il_offset, Some(0));
        let argument = decode_instruction(&code, branch.il_offset + branch.size, 0x100).unwrap();
        assert_eq!(argument.operand_value, Some(0x1234));
        assert!(decode_instruction(&code[..8], 0, 0x100).is_err());
        assert!(decode_instruction(&[0xfe], 0, 0x100).is_err());
    }

    #[test]
    fn body_extents_require_backed_and_aligned_bytes() {
        let tiny = parse_body(&[0x06, 0x2a], 0x203, 0x2003).unwrap();
        assert_eq!((tiny.code_file_offset, tiny.code_size), (0x204, 1));
        assert!(parse_body(&[0x06], 0x203, 0x2003).is_err());
        let fat = [0x1b, 0x30, 8, 0, 1, 0, 0, 0, 1, 0, 0, 0x11, 0x2a];
        let body = parse_body(&fat, 0x204, 0x2004).unwrap();
        assert!(body.has_extra_sections);
        assert_eq!(body.exception_regions_status, "failed");
        assert!(
            body.exception_regions_error
                .unwrap()
                .contains("truncated section header")
        );
        assert!(body.initializes_locals);
        assert_eq!(
            (body.local_signature_token, body.code_size),
            (0x1100_0001, 1)
        );
        assert!(parse_body(&fat, 0x203, 0x2003).is_err());
    }

    fn body_with_sections(sections: &[u8]) -> Vec<u8> {
        let mut body = vec![0x0b, 0x30, 8, 0, 7, 0, 0, 0, 0, 0, 0, 0];
        body.extend_from_slice(&[0; 8]);
        body.extend_from_slice(sections);
        body
    }

    #[test]
    fn chains_small_and_fat_exception_sections() {
        let mut sections = vec![0x81, 16, 0, 0, 0, 0, 0, 0, 2, 2, 0, 2, 1, 0, 0, 1];
        sections.extend_from_slice(&[0x41, 76, 0, 0]);
        for fields in [
            [1u32, 0, 1, 4, 2, 2],
            [2, 0, 2, 2, 2, 0],
            [4, 0, 1, 4, 2, 0],
        ] {
            sections.extend(fields.into_iter().flat_map(u32::to_le_bytes));
        }
        let data = body_with_sections(&sections);
        let body = parse_body(&data, 0x201, 0x2000).unwrap();
        assert_eq!(body.exception_regions_status, "complete");
        let regions = &body.exception_regions;
        assert_eq!(regions.len(), 4);
        let catch = &regions[0];
        assert_eq!(
            (catch.section_file_offset, catch.file_offset, catch.size),
            (0x215, 0x219, 12)
        );
        assert_eq!(
            (catch.kind, catch.catch_type_token),
            ("catch", Some(0x0100_0001))
        );
        let filter = &regions[1];
        assert_eq!(
            (filter.section_file_offset, filter.file_offset, filter.size),
            (0x225, 0x229, 24)
        );
        assert_eq!((filter.kind, filter.filter_il_offset), ("filter", Some(2)));
        assert_eq!((filter.handler_il_offset, filter.handler_length), (4, 2));
        assert_eq!(regions[2].kind, "finally");
        assert_eq!(regions[3].kind, "fault");
    }

    #[test]
    fn preserves_valid_exception_prefix_and_reports_failures() {
        let valid = [0x81, 16, 0, 0, 2, 0, 0, 0, 2, 2, 0, 2, 0, 0, 0, 0];
        for (suffix, status, message) in [
            (&[0x02, 2][..], "unsupported", "unsupported section kind"),
            (&[0x01, 16, 0, 0], "failed", "truncated exception section"),
            (
                &[0x01, 16, 0, 0, 2, 0, 0, 0, 2, 6, 0, 2, 0, 0, 0, 0],
                "failed",
                "handler range",
            ),
        ] {
            let data = body_with_sections(&[valid.as_slice(), suffix].concat());
            let body = parse_body(&data, 0x200, 0x2000).unwrap();
            assert_eq!(body.exception_regions_status, status);
            assert_eq!(body.exception_regions.len(), 1);
            assert!(body.exception_regions_error.unwrap().contains(message));
        }
    }

    #[test]
    fn exception_regions_are_bounded_across_sections() {
        let section = [0x81, 16, 0, 0, 2, 0, 0, 0, 2, 2, 0, 2, 0, 0, 0, 0];
        let data = body_with_sections(&section.repeat(super::MAX_EXCEPTION_REGIONS + 1));
        let body = parse_body(&data, 0x200, 0x2000).unwrap();
        assert_eq!(body.exception_regions_status, "partial");
        assert_eq!(body.exception_regions.len(), super::MAX_EXCEPTION_REGIONS);
    }
    /// P2-M11: the signature of a call is read again for every call
    /// instruction, so its walk is bounded before the parameter loop.
    #[test]
    fn call_signature_walk_is_bounded_per_call() {
        const PARAMETERS: usize = 100_000;
        // DEFAULT, a four-byte compressed count, void, then int32 each.
        let mut blob = vec![0x00, 0xc0, 0x01, 0x86, 0xa0, 0x01];
        blob.resize(blob.len() + PARAMETERS, 0x08);
        super::TYPE_STEPS.with(|steps| steps.set(0));
        let shape = Signature::new(&blob).call_shape(Some(0x10), None).unwrap();
        let steps = super::TYPE_STEPS.with(std::cell::Cell::get);
        // More parameters than a call may pop: the caller reports the
        // operand limit from the count alone.
        assert_eq!(shape.parameter_count, PARAMETERS);
        assert!(steps <= 2048, "{steps} types walked");
        // A count the blob cannot hold is not a signature.
        let short = [0x00, 0xc0, 0x01, 0x86, 0xa0, 0x01, 0x08];
        assert_eq!(Signature::new(&short).call_shape(Some(0x10), None), None);
        // Generic instantiations are bounded the same way.
        let mut arguments = vec![0x0a, 0xc0, 0x01, 0x86, 0xa0];
        arguments.resize(arguments.len() + PARAMETERS, 0x08);
        super::TYPE_STEPS.with(|steps| steps.set(0));
        assert_eq!(Signature::new(&arguments).method_instantiation(), None);
        let steps = super::TYPE_STEPS.with(std::cell::Cell::get);
        assert!(steps <= 2048, "{steps} types walked");
        // Signatures within the bound are validated as before.
        let mut wide = vec![0x00, 0x80, 0xc8, 0x01];
        wide.resize(wide.len() + 200, 0x08);
        let shape = Signature::new(&wide).call_shape(Some(0x10), None).unwrap();
        assert_eq!(shape.parameter_count, 200);
        *wide.last_mut().unwrap() = 0xff;
        assert_eq!(Signature::new(&wide).call_shape(Some(0x10), None), None);
    }

    #[test]
    fn resolves_csharp_names_and_user_strings_for_v4_while_preserving_v3() {
        // String heap layout (offsets):
        //   0: \0
        //   1: System.Text\0 (12 bytes) -> next 13
        //  13: StringBuilder\0 (14 bytes) -> next 27
        //  27: App\0 (4 bytes) -> next 31
        //  31: Worker\0 (7 bytes) -> next 38
        //  38: .ctor\0 (6 bytes) -> next 44
        //  44: Helper\0 (7 bytes) -> next 51
        //  51: count\0 (6 bytes) -> next 57
        //  57: s_flag\0 (7 bytes) -> next 64
        let strings = b"\0System.Text\0StringBuilder\0App\0Worker\0.ctor\0Helper\0count\0s_flag\0";
        // Blob heap:
        //   0: 0
        //   1: [4, 0x20, 1, 0x01, 0x0e] -> instance void .ctor(string) (len 5 -> next 6)
        //   6: [5, 0x10, 1, 1, 0x08, 0x1e, 0] -> static generic<1> int Helper(M0) (len 7 -> next 13)
        //  13: [2, 0x06, 0x08] -> field int (len 3 -> next 16)
        //  16: [3, 0x0a, 1, 0x08] -> MethodSpec<int> (len 4 -> next 20)
        let blobs = [
            0, 4, 0x20, 1, 0x01, 0x0e, 6, 0x10, 1, 1, 0x08, 0x1e, 0, 2, 0x06, 0x08, 3, 0x0a, 1,
            0x08,
        ];
        // TypeRef #1: scope=0 (2B), name=13 ("StringBuilder"), ns=1 ("System.Text")
        let type_refs = [0u8, 0, 13, 0, 1, 0];
        // TypeDef #1: flags=0 (4B), name=31 ("Worker"), ns=27 ("App"), extends=0 (2B), field_list=1 (2B), method_list=1 (2B)
        let type_defs = [0u8, 0, 0, 0, 31, 0, 27, 0, 0, 0, 1, 0, 1, 0];
        // Field #1: instance field `count` (flags=0, name=51, sig=13)
        // Field #2: static field `s_flag` (flags=0x10, name=57, sig=13)
        let fields = [0u8, 0, 51, 0, 13, 0, 0x10, 0, 57, 0, 13, 0];
        // MethodDef #1: static generic `Helper` (rva=0, impl=0, flags=0x10, name=44, sig=6, param_list=1)
        let methods = [0u8, 0, 0, 0, 0, 0, 0x10, 0, 44, 0, 6, 0, 1, 0];
        // MemberRef #1: parent = TypeRef #1 ((1 << 3) | 1 = 9), name=38 (".ctor"), sig=1
        let member_refs = [9u8, 0, 38, 0, 1, 0];
        // MethodSpec #1: method = MethodDef #1 ((1 << 1) | 0 = 2), instantiation=16
        let method_specs = [2u8, 0, 16, 0];
        // #US heap: offset 1 -> len=7 (3 UTF-16 chars "hi\n" + terminal 0)
        let us_heap = [0u8, 7, b'h', 0, b'i', 0, b'\n', 0, 0];

        let input = PseudocodeInput(Metadata {
            pe: Pe {
                data: &[],
                sections: None,
                headers_size: 0,
                cli_rva: 0,
                cli_size: 0,
            },
            cli_flags: 0,
            managed_native_header_rva: 0,
            methods: &methods,
            strings,
            row_width: 14,
            string_width: 2,
            blob_width: 2,
            blobs: Some(&blobs),
            standalone_signatures: None,
            token_metadata: Some(TokenMetadata {
                type_refs: Some(&type_refs),
                type_ref_scope_width: 2,
                type_defs: Some(&type_defs),
                type_def_width: 14,
                type_def_field_list_offset: 10,
                type_def_field_index_width: 2,
                type_def_method_list_offset: 12,
                type_def_method_index_width: 2,
                module_refs: None,
                type_specs: None,
                method_specs: Some(&method_specs),
                method_def_or_ref_width: 2,
                fields: Some(&fields),
                member_refs: Some(&member_refs),
                member_ref_parent_width: 2,
                member_ref_parent_counts: [1, 1, 0, 1, 0],
                user_strings: Some(UserStrings {
                    heap: &us_heap,
                    entry_offsets: Default::default(),
                }),
            }),
        });

        // IL sequence exercising ldstr (0x70), newobj MemberRef (0x0a), pop,
        // ldarg.0, ldfld FieldDef (0x04), call MethodSpec (0x2b), stsfld FieldDef (0x04),
        // ldtoken TypeRef (0x01), pop, ldarg.0, castclass TypeDef (0x02), pop, ret
        let mut code = Vec::new();
        code.push(0x72);
        code.extend_from_slice(&0x7000_0001u32.to_le_bytes()); // ldstr "hi\n"
        code.push(0x73);
        code.extend_from_slice(&0x0a00_0001u32.to_le_bytes()); // newobj StringBuilder..ctor
        code.push(0x26); // pop
        code.push(0x02); // ldarg.0
        code.push(0x7b);
        code.extend_from_slice(&0x0400_0001u32.to_le_bytes()); // ldfld App.Worker.count
        code.push(0x28);
        code.extend_from_slice(&0x2b00_0001u32.to_le_bytes()); // call App.Worker.Helper<int>
        code.push(0x80);
        code.extend_from_slice(&0x0400_0002u32.to_le_bytes()); // stsfld App.Worker.s_flag
        code.push(0xd0);
        code.extend_from_slice(&0x0100_0001u32.to_le_bytes()); // ldtoken StringBuilder
        code.push(0x26); // pop
        code.push(0x02); // ldarg.0
        code.push(0x74);
        code.extend_from_slice(&0x0200_0001u32.to_le_bytes()); // castclass App.Worker
        code.push(0x26); // pop
        code.push(0x2a); // ret

        let body = super::ClrBody {
            format: "fat",
            header_size: 12,
            code_file_offset: 0x200,
            code_size: code.len(),
            max_stack: 4,
            local_signature_token: 0,
            initializes_locals: false,
            has_extra_sections: false,
            exception_regions_status: "absent",
            exception_regions_error: None,
            exception_regions: Vec::new(),
        };
        let sig = Some(super::CilStackSignature {
            argument_count: 1,
            local_count: 0,
            return_slots: 0,
        });
        let v4 = crate::cil_pseudocode::render(&code, &body, sig, Some(&input), true, true);
        assert_eq!(v4.status, "complete", "{:?}", v4.diagnostics);
        let texts: Vec<&str> = v4.lines.iter().map(|line| line.text.as_str()).collect();
        assert!(
            texts.iter().any(|t| t.ends_with(r#"s0 = "hi\n""#)),
            "{texts:?}"
        );
        assert!(
            texts
                .iter()
                .any(|t| t.ends_with("s0 = new System.Text.StringBuilder(s0)")),
            "{texts:?}"
        );
        assert!(
            texts
                .iter()
                .any(|t| t.ends_with("s0 = s0.count /* App.Worker */")),
            "{texts:?}"
        );
        assert!(
            texts
                .iter()
                .any(|t| t.ends_with("s0 = App.Worker.Helper<int>(s0)")),
            "{texts:?}"
        );
        assert!(
            texts.iter().any(|t| t.ends_with("App.Worker.s_flag = s0")),
            "{texts:?}"
        );
        assert!(
            texts
                .iter()
                .any(|t| t.ends_with("s0 = typeof(System.Text.StringBuilder)")),
            "{texts:?}"
        );
        assert!(
            texts
                .iter()
                .any(|t| t.ends_with("s0 = cil.castclass<App.Worker>(s0)")),
            "{texts:?}"
        );

        // V3 keeps exact raw hex tokens without name resolution.
        let v3 = crate::cil_pseudocode::render(&code, &body, sig, Some(&input), true, false);
        assert_eq!(v3.status, "complete", "{:?}", v3.diagnostics);
        assert!(v3.lines[0].text.contains("cil.ldstr(0x70000001)"));
        assert!(v3.lines[1].text.contains("cil.newobj(0x0a000001, s0)"));
    }

    #[test]
    fn v4_resolves_ldftn_ldvirtftn_constrained_callvirt_and_localloc() {
        // Strings: 0:\0, 1:App\0, 5:Boxed\0, 11:ToString\0
        let strings = b"\0App\0Boxed\0ToString\0";
        // Blobs: 0:0, 1:[3, 0x20, 0, 0x0e] -> instance string ToString()
        let blobs = [0u8, 3, 0x20, 0, 0x0e];
        // TypeDef #1: App.Boxed (name=5, ns=1)
        let type_defs = [0u8, 0, 0, 0, 5, 0, 1, 0, 0, 0, 1, 0, 1, 0];
        // MethodDef #1: instance `ToString` (flags=0x00, name=11, sig=1)
        let methods = [0u8, 0, 0, 0, 0, 0, 0x00, 0, 11, 0, 1, 0, 1, 0];
        let input = PseudocodeInput(Metadata {
            pe: Pe {
                data: &[],
                sections: None,
                headers_size: 0,
                cli_rva: 0,
                cli_size: 0,
            },
            cli_flags: 0,
            managed_native_header_rva: 0,
            methods: &methods,
            strings,
            row_width: 14,
            string_width: 2,
            blob_width: 2,
            blobs: Some(&blobs),
            standalone_signatures: None,
            token_metadata: Some(TokenMetadata {
                type_refs: None,
                type_ref_scope_width: 2,
                type_defs: Some(&type_defs),
                type_def_width: 14,
                type_def_field_list_offset: 10,
                type_def_field_index_width: 2,
                type_def_method_list_offset: 12,
                type_def_method_index_width: 2,
                module_refs: None,
                type_specs: None,
                method_specs: None,
                method_def_or_ref_width: 2,
                fields: None,
                member_refs: None,
                member_ref_parent_width: 2,
                member_ref_parent_counts: [1, 0, 0, 0, 0],
                user_strings: None,
            }),
        });

        let mut code = Vec::new();
        // ldftn App.Boxed.ToString; pop
        code.extend_from_slice(&[0xfe, 0x06]);
        code.extend_from_slice(&0x0600_0001u32.to_le_bytes());
        code.push(0x26);
        // ldarg.0; ldvirtftn App.Boxed.ToString; pop
        code.push(0x02);
        code.extend_from_slice(&[0xfe, 0x07]);
        code.extend_from_slice(&0x0600_0001u32.to_le_bytes());
        code.push(0x26);
        // ldarg.0; constrained. App.Boxed; callvirt App.Boxed.ToString; pop
        code.push(0x02);
        code.extend_from_slice(&[0xfe, 0x16]);
        code.extend_from_slice(&0x0200_0001u32.to_le_bytes());
        code.push(0x6f);
        code.extend_from_slice(&0x0600_0001u32.to_le_bytes());
        code.push(0x26);
        // ldc.i4.8; localloc; pop; ret
        code.push(0x1e);
        code.extend_from_slice(&[0xfe, 0x0f]);
        code.push(0x26);
        code.push(0x2a);

        let body = super::ClrBody {
            format: "fat",
            header_size: 12,
            code_file_offset: 0x200,
            code_size: code.len(),
            max_stack: 4,
            local_signature_token: 0,
            initializes_locals: false,
            has_extra_sections: false,
            exception_regions_status: "absent",
            exception_regions_error: None,
            exception_regions: Vec::new(),
        };
        let sig = Some(super::CilStackSignature {
            argument_count: 1,
            local_count: 0,
            return_slots: 0,
        });
        let v4 = crate::cil_pseudocode::render(&code, &body, sig, Some(&input), true, true);
        assert_eq!(v4.status, "complete", "{:?}", v4.diagnostics);
        let texts: Vec<&str> = v4.lines.iter().map(|line| line.text.as_str()).collect();
        assert!(
            texts
                .iter()
                .any(|t| t.ends_with("s0 = &App.Boxed.ToString")),
            "{texts:?}"
        );
        assert!(
            texts
                .iter()
                .any(|t| t.ends_with("s0 = cil.ldvirtftn(s0, App.Boxed.ToString)")),
            "{texts:?}"
        );
        assert!(
            texts
                .iter()
                .any(|t| t.ends_with("s0 = App.Boxed.ToString(s0) /* constrained. App.Boxed */")),
            "{texts:?}"
        );
        assert!(
            texts.iter().any(|t| t.ends_with("s0 = stackalloc(s0)")),
            "{texts:?}"
        );

        // V3 stays unchanged (still marks these partial/unsupported).
        let v3 = crate::cil_pseudocode::render(&code, &body, sig, Some(&input), true, false);
        assert_eq!(v3.status, "partial");
    }

    #[test]
    fn sanitizes_hostile_module_ref_clr_names_and_user_strings() {
        // Build a string heap containing hostile ModuleRef, TypeDef, MethodDef, and FieldDef names.
        let mut strings: Vec<u8> = vec![0];
        let mut add_str = |s: &str| -> u16 {
            let off = strings.len() as u16;
            strings.extend_from_slice(s.as_bytes());
            strings.push(0);
            off
        };
        let s_mod_nl = add_str("evil\nfake();");
        let s_mod_cr = add_str("evil\rfake");
        let s_mod_osc = add_str("evil\x1b]0;pwn\x07");
        let s_mod_bidi = add_str("mod\u{202e}txt");
        let s_mod_comment = add_str("mod*/pwn/*end");
        let s_mod_long = add_str(&"m".repeat(300));
        let s_ok_member = add_str("Run");
        let s_ok_field = add_str("val");
        let s_type_bidi = add_str("Evil\u{2066}Type\u{202e}");
        let s_ns_lsep = add_str("App\u{2028}Ns");
        let s_method_zw = add_str("Bad\u{200b}Method");
        let s_field_psep = add_str("Bad\u{2029}Field");

        // Blobs:
        //   1: [3, 0x00, 0, 0x01] -> static void () (len 4 -> next 5)
        //   5: [2, 0x06, 0x08] -> field int (len 3 -> next 8)
        let blobs = [0u8, 3, 0x00, 0, 0x01, 2, 0x06, 0x08];

        // ModuleRef rows #1..#6 (1 string index each, 2 bytes)
        let mut module_refs = Vec::new();
        for off in [
            s_mod_nl,
            s_mod_cr,
            s_mod_osc,
            s_mod_bidi,
            s_mod_comment,
            s_mod_long,
        ] {
            module_refs.extend_from_slice(&off.to_le_bytes());
        }
        // MemberRef rows #1..#6: parent = ModuleRef #k ((k << 3) | 2), name = s_ok_member or s_ok_field
        let mut member_refs = Vec::new();
        for (idx, sig_off) in [
            (1u16, 1u16), // nl -> method
            (2, 1),       // cr -> method
            (3, 1),       // osc -> method
            (4, 1),       // bidi -> method
            (5, 5),       // comment -> field (ldfld)
            (6, 1),       // >200B -> method
        ] {
            let parent = (idx << 3) | 2;
            let name_off = if sig_off == 5 {
                s_ok_field
            } else {
                s_ok_member
            };
            member_refs.extend_from_slice(&parent.to_le_bytes());
            member_refs.extend_from_slice(&name_off.to_le_bytes());
            member_refs.extend_from_slice(&sig_off.to_le_bytes());
        }
        // TypeDef #1 with bidi name and U+2028 namespace
        let mut type_defs = Vec::new();
        type_defs.extend_from_slice(&0u32.to_le_bytes());
        type_defs.extend_from_slice(&s_type_bidi.to_le_bytes());
        type_defs.extend_from_slice(&s_ns_lsep.to_le_bytes());
        type_defs.extend_from_slice(&0u16.to_le_bytes());
        type_defs.extend_from_slice(&1u16.to_le_bytes());
        type_defs.extend_from_slice(&1u16.to_le_bytes());
        // MethodDef #1 with zero-width char
        let mut methods = Vec::new();
        methods.extend_from_slice(&0u32.to_le_bytes());
        methods.extend_from_slice(&0u16.to_le_bytes());
        methods.extend_from_slice(&0x10u16.to_le_bytes());
        methods.extend_from_slice(&s_method_zw.to_le_bytes());
        methods.extend_from_slice(&1u16.to_le_bytes());
        methods.extend_from_slice(&1u16.to_le_bytes());
        // Field #1 with U+2029 paragraph separator
        let mut fields = Vec::new();
        fields.extend_from_slice(&0u16.to_le_bytes());
        fields.extend_from_slice(&s_field_psep.to_le_bytes());
        fields.extend_from_slice(&5u16.to_le_bytes());

        // #US heap entry at offset 1: "a" + U+202E + U+061C + U+2028 + U+2029 + U+FEFF + "b"
        let us_units: [u16; 7] = [
            b'a' as u16,
            0x202e,
            0x061c,
            0x2028,
            0x2029,
            0xfeff,
            b'b' as u16,
        ];
        let mut us_heap = vec![0u8, (us_units.len() * 2 + 1) as u8];
        for unit in us_units {
            us_heap.extend_from_slice(&unit.to_le_bytes());
        }
        us_heap.push(1);

        let input = PseudocodeInput(Metadata {
            pe: Pe {
                data: &[],
                sections: None,
                headers_size: 0,
                cli_rva: 0,
                cli_size: 0,
            },
            cli_flags: 0,
            managed_native_header_rva: 0,
            methods: &methods,
            strings: &strings,
            row_width: 14,
            string_width: 2,
            blob_width: 2,
            blobs: Some(&blobs),
            standalone_signatures: None,
            token_metadata: Some(TokenMetadata {
                type_refs: None,
                type_ref_scope_width: 2,
                type_defs: Some(&type_defs),
                type_def_width: 14,
                type_def_field_list_offset: 10,
                type_def_field_index_width: 2,
                type_def_method_list_offset: 12,
                type_def_method_index_width: 2,
                module_refs: Some(&module_refs),
                type_specs: None,
                method_specs: None,
                method_def_or_ref_width: 2,
                fields: Some(&fields),
                member_refs: Some(&member_refs),
                member_ref_parent_width: 2,
                member_ref_parent_counts: [1, 0, 6, 1, 0],
                user_strings: Some(UserStrings {
                    heap: &us_heap,
                    entry_offsets: Default::default(),
                }),
            }),
        });

        // Hostile ModuleRef owners (\n, \r, OSC escape, U+202E, >200 bytes) are rejected.
        assert_eq!(input.resolve_method_name(0x0a00_0001), None);
        assert_eq!(input.resolve_method_name(0x0a00_0002), None);
        assert_eq!(input.resolve_method_name(0x0a00_0003), None);
        assert_eq!(input.resolve_method_name(0x0a00_0004), None);
        assert_eq!(input.resolve_method_name(0x0a00_0006), None);
        // Hostile TypeDef, MethodDef, and FieldDef names are rejected.
        assert_eq!(input.resolve_type_name(0x0200_0001), None);
        assert_eq!(input.resolve_method_name(0x0600_0001), None);
        assert_eq!(input.resolve_field_name(0x0400_0001), None);
        // `#US` escapes all bidi, line/paragraph separator, and BOM code points.
        let lit = input.resolve_user_string(0x7000_0001).expect("us string");
        assert_eq!(lit, r#""a\u202e\u061c\u2028\u2029\ufeffb""#);

        // Rendering `ldfld` with a ModuleRef containing `*/` and `/*` must break
        // both comment delimiters inside `/* ... */`.
        let mut code = Vec::new();
        code.push(0x02); // ldarg.0
        code.push(0x7b);
        code.extend_from_slice(&0x0a00_0005u32.to_le_bytes()); // ldfld MemberRef #5
        code.push(0x26); // pop
        code.push(0x2a); // ret
        let body = super::ClrBody {
            format: "fat",
            header_size: 12,
            code_file_offset: 0x200,
            code_size: code.len(),
            max_stack: 2,
            local_signature_token: 0,
            initializes_locals: false,
            has_extra_sections: false,
            exception_regions_status: "absent",
            exception_regions_error: None,
            exception_regions: Vec::new(),
        };
        let sig = Some(super::CilStackSignature {
            argument_count: 1,
            local_count: 0,
            return_slots: 0,
        });
        let rendered = crate::cil_pseudocode::render(&code, &body, sig, Some(&input), true, true);
        let ldfld_line = &rendered.lines[1].text;
        assert!(
            ldfld_line.contains("s0.val /* mod* /pwn/ *end */"),
            "{ldfld_line}"
        );
        // MemberRef #5 is a field signature (0x06): valid_field accepts it,
        // while valid_method must reject it.
        assert!(input.valid_field(0x7b, 0x0a00_0005));
        assert!(!input.valid_method(0x0a00_0005));
    }
}
