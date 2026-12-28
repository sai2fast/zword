use std::{
    fmt::{self, Write},
    fs::File,
    io::Read,
    path::Path,
};

use crate::wasm_pseudocode::{Control, Profile as PseudocodeProfile};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use wasmparser::{
    BinaryReader, Encoding, ExternalKind, FuncToValidate, FuncType, FuncValidator, FunctionBody,
    Operator, OperatorsReader, Parser, Payload, TypeRef, ValidPayload, Validator,
    ValidatorResources, WasmFeatures, WasmModuleResources, types::Types,
};

pub(crate) const MAX_MODULE_BYTES: u64 = 64 * 1024 * 1024;
// A scanned module is at most MAX_MODULE_BYTES long, so every byte offset
// a body table keeps fits in 32 bits.
const _: () = assert!(MAX_MODULE_BYTES <= u32::MAX as u64);
pub(crate) const MAX_PAGE_ITEMS: usize = 128;
pub(crate) const MAX_OPERATORS: usize = 1_000_000;
const MAX_TEXT_BYTES: usize = 256;
const MAX_PREVIEW_TYPES: usize = 16;
const MAX_SOURCE_BYTES_PER_LINE: u64 = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WasmStatus {
    Complete,
    Partial,
    Unsupported,
    Failed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WasmDiagnostic {
    pub message: String,
    pub byte_offset: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WasmSpan {
    pub byte_offset: u64,
    pub byte_size: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WasmSignature {
    pub parameter_count: usize,
    pub result_count: usize,
    pub parameters: Vec<String>,
    pub results: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WasmImport {
    pub byte_offset: u64,
    pub module: String,
    pub name: String,
    pub name_truncated: bool,
    pub module_truncated: bool,
    pub kind: String,
    pub type_index: Option<u32>,
    pub function_index: Option<u32>,
}

#[derive(Debug, Serialize)]
pub struct WasmExport {
    pub byte_offset: u64,
    pub name: String,
    pub name_truncated: bool,
    pub kind: String,
    pub index: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WasmFunction {
    pub index: u32,
    pub type_index: u32,
    pub declaration_offset: u64,
    pub import: Option<WasmImport>,
    pub signature: Option<WasmSignature>,
    pub body: Option<WasmSpan>,
}

#[derive(Debug, Serialize)]
pub struct WasmModulePage {
    pub path: String,
    pub status: WasmStatus,
    pub diagnostic: Option<WasmDiagnostic>,
    pub version: Option<u16>,
    pub function_bodies_validated: bool,
    pub offset: usize,
    pub limit: usize,
    pub function_count: usize,
    pub import_count: usize,
    pub export_count: usize,
    pub functions: Vec<WasmFunction>,
    pub imports: Vec<WasmImport>,
    pub exports: Vec<WasmExport>,
    pub next_offset: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WasmLocalGroup {
    pub byte_offset: u64,
    pub count: u32,
    pub value_type: String,
}

#[derive(Debug, Serialize, Deserialize)]
/// Stack state derived by the WebAssembly validator at an operator boundary.
pub struct WasmStack {
    pub operand_height: u32,
    pub operand_types_top_first: Vec<Option<String>>,
    pub control_height: u32,
    pub innermost_control_kind: Option<String>,
    pub innermost_control_unreachable: Option<bool>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct WasmOperator {
    pub index: usize,
    /// Exact byte range in the original WebAssembly module.
    pub source: WasmSpan,
    pub decoded: String,
    pub decoded_truncated: bool,
    pub direct_function_index: Option<u32>,
    pub stack_before: WasmStack,
    pub stack_after: WasmStack,
}

#[derive(Debug, Serialize)]
pub struct WasmFunctionPage {
    pub path: String,
    pub status: WasmStatus,
    pub diagnostic: Option<WasmDiagnostic>,
    pub index: u32,
    pub offset: usize,
    pub limit: usize,
    pub function: Option<WasmFunction>,
    pub total_local_groups: u32,
    pub local_groups_preview: Vec<WasmLocalGroup>,
    pub operators: Vec<WasmOperator>,
    pub next_offset: Option<usize>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct WasmPseudocodeLine {
    pub operator_index: usize,
    pub source: WasmSpan,
    /// Inline source bytes for short instructions. The source span is always exact.
    pub bytes: Option<String>,
    pub indent: usize,
    pub text: String,
    pub modeled: bool,
}

pub struct WasmPseudocodeSummary {
    pub status: WasmStatus,
    pub diagnostic: Option<WasmDiagnostic>,
    pub function_body_validated: bool,
    pub unmodeled_operator_count: usize,
    pub function: Option<WasmFunction>,
    pub total_local_groups: u32,
    pub local_groups_preview: Vec<WasmLocalGroup>,
}

fn load(path: &Path, limit: usize) -> Result<(Vec<u8>, usize)> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut bytes = Vec::new();
    file.take(MAX_MODULE_BYTES + 1).read_to_end(&mut bytes)?;
    Ok((bytes, limit.min(MAX_PAGE_ITEMS)))
}

type SelectedBody<'a> = (FuncToValidate<ValidatorResources>, FunctionBody<'a>);

struct Scan<'a> {
    selected_bodies: Vec<(u32, SelectedBody<'a>)>,
    imported_functions: usize,
    page: WasmModulePage,
    bodies: Option<BodyTable>,
}

/// Every local body one validating scan found, so a whole sweep scans its
/// module once instead of once per batch. A body costs 16 bytes here: its
/// reader, validator target and signature are rebuilt for its batch.
#[derive(Default)]
struct BodyTable {
    bodies: Vec<LocalBody>,
    shared: Option<SharedTarget>,
    types: Option<Types>,
    recorded: usize,
    mismatch: bool,
}

/// What the validator targets and body readers of one module share.
struct SharedTarget {
    resources: ValidatorResources,
    validator_features: WasmFeatures,
    reader_features: WasmFeatures,
}

/// One local function: its declared type and the byte ranges of its
/// declaration and body.
#[derive(Clone, Copy)]
struct LocalBody {
    type_index: u32,
    declaration_offset: u32,
    start: u32,
    end: u32,
}

impl BodyTable {
    fn record(
        &mut self,
        index: usize,
        first_body: usize,
        body: &FunctionBody<'_>,
        validated: &ValidPayload<'_>,
    ) {
        let ValidPayload::Func(target, _) = validated else {
            self.mismatch = true;
            return;
        };
        let range = body.range();
        let entry = index
            .checked_sub(first_body)
            .and_then(|local| self.bodies.get_mut(local));
        match entry {
            Some(entry) if entry.type_index == target.ty && target.index as usize == index => {
                entry.start = range.start as u32;
                entry.end = range.end as u32;
                self.recorded += 1;
            }
            _ => self.mismatch = true,
        }
        if self.shared.is_none() {
            self.shared = Some(SharedTarget {
                // A share of the validator's module state, not a copy.
                resources: target.resources.clone(),
                validator_features: target.features,
                reader_features: body.get_binary_reader().features(),
            });
        }
    }
}

/// A module scanned once, whose local bodies any number of batches reuse.
pub(crate) struct ModuleBodies<'a> {
    bytes: &'a [u8],
    page: WasmModulePage,
    first_body: u32,
    table: BodyTable,
}

/// Scan and validate a module's metadata once, keeping its local bodies.
pub(crate) fn prepare_module_bodies<'a>(path: &Path, bytes: &'a [u8]) -> Result<ModuleBodies<'a>> {
    let mut scan = scan_module(path, bytes, 0, 0, Some(&[]), Some(BodyTable::default()));
    require_complete_metadata(&scan.page)?;
    let table = scan
        .bodies
        .take()
        .context("WebAssembly scan returned no body table")?;
    ensure!(
        !table.mismatch
            && table.types.is_some()
            && table.recorded == table.bodies.len()
            && scan.imported_functions + table.bodies.len() == scan.page.function_count,
        "WebAssembly body table for {} is inconsistent with its validation",
        scan.page.path
    );
    Ok(ModuleBodies {
        bytes,
        first_body: u32::try_from(scan.imported_functions)
            .context("WebAssembly imported function count overflow")?,
        page: scan.page,
        table,
    })
}

impl<'a> ModuleBodies<'a> {
    /// Prepare strictly ascending function indices as
    /// `prepare_pseudocode_batch` would, without scanning the module again.
    /// A batch naming an imported or unknown index takes that path instead.
    pub(crate) fn prepare_batch(
        &self,
        path: &Path,
        indices: &[u32],
    ) -> Result<Vec<PreparedWasmFunction<'a>>> {
        ensure!(
            indices.windows(2).all(|pair| pair[0] < pair[1]),
            "WebAssembly batch indices must be strictly ascending",
        );
        let (Some(shared), Some(types)) = (&self.table.shared, &self.table.types) else {
            return prepare_pseudocode_batch(path, self.bytes, indices);
        };
        let mut prepared = Vec::with_capacity(indices.len());
        for &index in indices {
            let entry = index
                .checked_sub(self.first_body)
                .and_then(|local| self.table.bodies.get(local as usize));
            let Some((entry, bytes)) = entry.and_then(|entry| {
                let bytes = self.bytes.get(entry.start as usize..entry.end as usize)?;
                Some((entry, bytes))
            }) else {
                return prepare_pseudocode_batch(path, self.bytes, indices);
            };
            let start = u64::from(entry.start);
            let function = WasmFunction {
                index,
                type_index: entry.type_index,
                declaration_offset: u64::from(entry.declaration_offset),
                import: None,
                signature: signature(types, entry.type_index),
                body: Some(WasmSpan {
                    byte_offset: start,
                    byte_size: bytes.len() as u64,
                }),
            };
            let target = FuncToValidate {
                // A share of the validator's module state, not a copy.
                resources: shared.resources.clone(),
                index,
                ty: entry.type_index,
                features: shared.validator_features,
            };
            let body = FunctionBody::new(BinaryReader::new_features(
                bytes,
                start,
                shared.reader_features,
            ));
            prepared.push(prepare_function(
                &self.page,
                index,
                0,
                MAX_OPERATORS,
                Some(function),
                Some((target, body)),
            ));
        }
        Ok(prepared)
    }
}

pub(crate) struct PreparedWasmFunction<'a> {
    page: WasmFunctionPage,
    body: Option<SelectedBody<'a>>,
}

pub fn inspect(path: &Path, offset: usize, limit: usize) -> Result<WasmModulePage> {
    let (bytes, limit) = load(path, limit)?;
    Ok(scan(path, &bytes, offset, limit, None).page)
}

pub fn function(path: &Path, index: u32, offset: usize, limit: usize) -> Result<WasmFunctionPage> {
    ensure!(limit != 0, "WebAssembly page limit must be positive");
    let (bytes, limit) = load(path, limit)?;
    let end = offset.saturating_add(limit);
    let mut operators = Vec::new();
    let mut page = visit_function(path, &bytes, index, offset, end, |operator| {
        operators.push(operator);
        Ok(())
    })?;
    page.operators = operators;
    page.limit = limit;
    Ok(page)
}

pub(crate) fn visit_function(
    path: &Path,
    bytes: &[u8],
    index: u32,
    offset: usize,
    end: usize,
    emit: impl FnMut(WasmOperator) -> Result<()>,
) -> Result<WasmFunctionPage> {
    let PreparedWasmFunction { mut page, body } = select_function(path, bytes, index, offset, end);
    if let Some((target, body)) = body {
        if let Err(error) = walk_operators(&mut page, target, body, end, emit) {
            report_validation_error(&mut page, error)?;
        }
    }
    Ok(page)
}

fn select_function<'a>(
    path: &Path,
    bytes: &'a [u8],
    index: u32,
    offset: usize,
    end: usize,
) -> PreparedWasmFunction<'a> {
    let mut scan = scan(path, bytes, index as usize, 1, Some(&[index]));
    let function = scan.page.functions.pop();
    let body = scan.selected_bodies.pop().map(|(_, body)| body);
    prepare_function(&scan.page, index, offset, end, function, body)
}

fn prepare_function<'a>(
    module: &WasmModulePage,
    index: u32,
    offset: usize,
    end: usize,
    function: Option<WasmFunction>,
    body: Option<SelectedBody<'a>>,
) -> PreparedWasmFunction<'a> {
    let mut page = WasmFunctionPage {
        path: module.path.clone(),
        status: module.status,
        diagnostic: module.diagnostic.clone(),
        index,
        offset,
        limit: end.saturating_sub(offset),
        function,
        total_local_groups: 0,
        local_groups_preview: Vec::new(),
        operators: Vec::new(),
        next_offset: None,
    };
    if page.status != WasmStatus::Complete {
        return PreparedWasmFunction { page, body: None };
    }
    if body.is_none() {
        if page.function.is_some() {
            page.status = WasmStatus::Unsupported;
            page.diagnostic = Some(message("imported function has no body in this module"));
        } else {
            page.status = WasmStatus::Failed;
            page.diagnostic = Some(message(
                "function index is outside the module's function index space",
            ));
        }
    }
    PreparedWasmFunction { page, body }
}

fn require_complete_metadata(page: &WasmModulePage) -> Result<()> {
    let detail = page.diagnostic.as_ref().map(|diagnostic| {
        diagnostic.byte_offset.map_or_else(
            || diagnostic.message.clone(),
            |offset| format!("{} at byte {offset}", diagnostic.message),
        )
    });
    ensure!(
        page.status == WasmStatus::Complete,
        "WebAssembly metadata for {} is {:?}: {}",
        page.path,
        page.status,
        detail.as_deref().unwrap_or("no diagnostic"),
    );
    Ok(())
}

pub(crate) fn sweep_inventory(path: &Path, bytes: &[u8]) -> Result<(usize, usize)> {
    let scan = scan(path, bytes, 0, 0, Some(&[]));
    require_complete_metadata(&scan.page)?;
    Ok((scan.page.function_count, scan.imported_functions))
}

pub(crate) fn prepare_pseudocode_batch<'a>(
    path: &Path,
    bytes: &'a [u8],
    indices: &[u32],
) -> Result<Vec<PreparedWasmFunction<'a>>> {
    ensure!(
        indices.windows(2).all(|pair| pair[0] < pair[1]),
        "WebAssembly batch indices must be strictly ascending",
    );
    let mut scan = scan(path, bytes, 0, 0, Some(indices));
    require_complete_metadata(&scan.page)?;
    let mut functions = std::mem::take(&mut scan.page.functions)
        .into_iter()
        .peekable();
    let mut bodies = scan.selected_bodies.into_iter().peekable();
    Ok(indices
        .iter()
        .map(|&index| {
            let function = functions.next_if(|function| function.index == index);
            let body = bodies.next_if(|(body_index, _)| *body_index == index);
            prepare_function(
                &scan.page,
                index,
                0,
                MAX_OPERATORS,
                function,
                body.map(|(_, body)| body),
            )
        })
        .collect())
}

fn report_validation_error(page: &mut WasmFunctionPage, error: anyhow::Error) -> Result<()> {
    let error = error.downcast::<wasmparser::BinaryReaderError>()?;
    page.status = WasmStatus::Failed;
    page.diagnostic = Some(binary_diagnostic(error));
    Ok(())
}

pub(crate) fn visit_pseudocode(
    path: &Path,
    bytes: &[u8],
    index: u32,
    profile: PseudocodeProfile,
    emit: impl FnMut(WasmPseudocodeLine) -> Result<()>,
) -> Result<WasmPseudocodeSummary> {
    let prepared = select_function(path, bytes, index, 0, MAX_OPERATORS);
    visit_prepared_pseudocode(bytes, prepared, profile, emit)
}

pub(crate) fn visit_prepared_pseudocode(
    bytes: &[u8],
    prepared: PreparedWasmFunction<'_>,
    profile: PseudocodeProfile,
    mut emit: impl FnMut(WasmPseudocodeLine) -> Result<()>,
) -> Result<WasmPseudocodeSummary> {
    let PreparedWasmFunction { mut page, body } = prepared;
    let index = page.index;
    #[cfg(test)]
    if tests::PANIC_AT.with(|at| at.get()) == Some(index) {
        panic!("injected panic in function {index}");
    }
    let mut unmodeled_operator_count = 0;
    if let Some((target, body)) = body {
        let result = (|| -> Result<()> {
            let mut validator = target.into_validator(Default::default());
            let mut reader = prepare_operators(&mut page, &mut validator, body)?;
            let mut flow = Control::new(validator.resources(), index, profile)?;
            let mut operator_index = 0;
            while !reader.eof() && operator_index < MAX_OPERATORS {
                let (operator, byte_offset) = reader.read_with_offset()?;
                let before = validator.control_stack_height() as usize;
                validator.op(byte_offset, &operator)?;
                let after = validator.control_stack_height() as usize;
                let (indent, rendered) = flow.render(
                    &operator,
                    operator_index,
                    validator.resources(),
                    before,
                    after,
                )?;
                let modeled = rendered.is_some();
                let text = rendered.unwrap_or_else(|| {
                    let mut description = BoundedText(String::new());
                    let _ = write!(description, "{operator:?}");
                    format!("opaque({});", description.0)
                });
                if !modeled {
                    unmodeled_operator_count += 1;
                    if page.diagnostic.is_none() {
                        page.diagnostic = Some(WasmDiagnostic {
                            message: "one or more operators have unmodeled effects".to_owned(),
                            byte_offset: Some(byte_offset),
                        });
                    }
                }
                let end = reader.original_position();
                let byte_size = end - byte_offset;
                let inline_bytes = (byte_size <= MAX_SOURCE_BYTES_PER_LINE).then(|| {
                    let mut hex = String::with_capacity(byte_size as usize * 2);
                    for byte in &bytes[byte_offset as usize..end as usize] {
                        let _ = write!(hex, "{byte:02x}");
                    }
                    hex
                });
                emit(WasmPseudocodeLine {
                    operator_index,
                    source: WasmSpan {
                        byte_offset,
                        byte_size,
                    },
                    bytes: inline_bytes,
                    indent,
                    text,
                    modeled,
                })?;
                operator_index += 1;
            }
            if reader.eof() {
                reader.finish()?;
            } else {
                page.status = WasmStatus::Partial;
                page.diagnostic = Some(message(
                    "function exceeds the 1,000,000 operator analysis limit",
                ));
            }
            Ok(())
        })();
        if let Err(error) = result {
            report_validation_error(&mut page, error)?;
        }
    }
    let function_body_validated = page.status == WasmStatus::Complete;
    if function_body_validated && unmodeled_operator_count != 0 {
        page.status = WasmStatus::Partial;
    }
    Ok(WasmPseudocodeSummary {
        status: page.status,
        diagnostic: page.diagnostic,
        function_body_validated,
        unmodeled_operator_count,
        function: page.function,
        total_local_groups: page.total_local_groups,
        local_groups_preview: page.local_groups_preview,
    })
}

fn scan<'a>(
    path: &Path,
    bytes: &'a [u8],
    offset: usize,
    limit: usize,
    selected: Option<&[u32]>,
) -> Scan<'a> {
    scan_module(path, bytes, offset, limit, selected, None)
}

fn scan_module<'a>(
    path: &Path,
    bytes: &'a [u8],
    offset: usize,
    limit: usize,
    selected: Option<&[u32]>,
    bodies: Option<BodyTable>,
) -> Scan<'a> {
    #[cfg(test)]
    tests::SCANS.with(|count| count.set(count.get() + 1));
    let mut scan = Scan {
        bodies,
        selected_bodies: Vec::new(),
        imported_functions: 0,
        page: WasmModulePage {
            path: path.display().to_string(),
            status: WasmStatus::Complete,
            diagnostic: None,
            version: None,
            function_bodies_validated: false,
            offset,
            limit,
            function_count: 0,
            import_count: 0,
            export_count: 0,
            functions: Vec::new(),
            imports: Vec::new(),
            exports: Vec::new(),
            next_offset: None,
        },
    };
    if bytes.len() as u64 > MAX_MODULE_BYTES {
        scan.page.status = WasmStatus::Partial;
        scan.page.diagnostic = Some(message("module exceeds the 64 MiB input limit"));
    } else if let Err(error) = read_module(&mut scan, bytes, selected) {
        scan.page.status = WasmStatus::Failed;
        scan.page.diagnostic = Some(binary_diagnostic(error));
    }
    scan
}

fn read_module<'a>(
    scan: &mut Scan<'a>,
    bytes: &'a [u8],
    selected: Option<&[u32]>,
) -> wasmparser::Result<()> {
    let mut validator = Validator::new();
    let mut next_body = 0;
    let offset = scan.page.offset;
    let end = offset.saturating_add(scan.page.limit);
    let window = offset..end;
    let includes_function = |index: u32| match selected {
        Some(indices) => indices.binary_search(&index).is_ok(),
        None => window.contains(&(index as usize)),
    };
    for payload in Parser::new(0).parse_all(bytes) {
        let payload = payload?;
        if let Payload::Version { num, encoding, .. } = &payload {
            scan.page.version = Some(*num);
            if *encoding == Encoding::Component {
                scan.page.status = WasmStatus::Unsupported;
                scan.page.diagnostic = Some(message("WebAssembly component model is unsupported"));
                return Ok(());
            }
        }
        let validated = validator.payload(&payload)?;
        match payload {
            Payload::ImportSection(section) => {
                for import in section.into_imports_with_offsets() {
                    let (byte_offset, item) = import?;
                    let (kind, type_index) = match item.ty {
                        TypeRef::Func(index) => ("func", Some(index)),
                        TypeRef::FuncExact(index) => ("func_exact", Some(index)),
                        TypeRef::Table(_) => ("table", None),
                        TypeRef::Memory(_) => ("memory", None),
                        TypeRef::Global(_) => ("global", None),
                        TypeRef::Tag(tag) => ("tag", Some(tag.func_type_idx)),
                    };
                    let function_index = match item.ty {
                        TypeRef::Func(_) | TypeRef::FuncExact(_) => {
                            let index = scan.page.function_count;
                            scan.page.function_count += 1;
                            Some(index as u32)
                        }
                        _ => None,
                    };
                    let import = || WasmImport {
                        byte_offset,
                        module: clip(item.module).to_owned(),
                        name: clip(item.name).to_owned(),
                        name_truncated: item.name.len() > MAX_TEXT_BYTES,
                        module_truncated: item.module.len() > MAX_TEXT_BYTES,
                        kind: kind.to_owned(),
                        type_index,
                        function_index,
                    };
                    if let (Some(index), Some(type_index)) = (function_index, type_index)
                        && includes_function(index)
                    {
                        scan.page.functions.push(WasmFunction {
                            index,
                            type_index,
                            declaration_offset: byte_offset,
                            import: Some(import()),
                            signature: None,
                            body: None,
                        });
                    }
                    if selected.is_none() && window.contains(&scan.page.import_count) {
                        scan.page.imports.push(import());
                    }
                    scan.page.import_count += 1;
                }
                next_body = scan.page.function_count;
                scan.imported_functions = next_body;
            }
            Payload::FunctionSection(section) => {
                if let Some(table) = &mut scan.bodies {
                    // The validator has bounded this count by its function limit.
                    table.bodies.reserve_exact(section.count() as usize);
                }
                for item in section.into_iter_with_offsets() {
                    let (declaration_offset, type_index) = item?;
                    if let Some(table) = &mut scan.bodies {
                        table.bodies.push(LocalBody {
                            type_index,
                            declaration_offset: declaration_offset as u32,
                            start: 0,
                            end: 0,
                        });
                    }
                    let index = scan.page.function_count;
                    if includes_function(index as u32) {
                        scan.page.functions.push(WasmFunction {
                            index: index as u32,
                            type_index,
                            declaration_offset,
                            import: None,
                            signature: None,
                            body: None,
                        });
                    }
                    scan.page.function_count += 1;
                }
            }
            Payload::ExportSection(section) if selected.is_none() => {
                scan.page.export_count = section.count() as usize;
                for export in section
                    .into_iter_with_offsets()
                    .skip(offset)
                    .take(scan.page.limit)
                {
                    let (byte_offset, item) = export?;
                    let kind = match item.kind {
                        ExternalKind::Func => "func",
                        ExternalKind::FuncExact => "func_exact",
                        ExternalKind::Table => "table",
                        ExternalKind::Memory => "memory",
                        ExternalKind::Global => "global",
                        ExternalKind::Tag => "tag",
                    };
                    scan.page.exports.push(WasmExport {
                        byte_offset,
                        name: clip(item.name).to_owned(),
                        name_truncated: item.name.len() > MAX_TEXT_BYTES,
                        kind: kind.to_owned(),
                        index: item.index,
                    });
                }
            }
            Payload::CodeSectionEntry(body) => {
                if let Some(table) = &mut scan.bodies {
                    table.record(next_body, scan.imported_functions, &body, &validated);
                }
                if let Ok(slot) = scan
                    .page
                    .functions
                    .binary_search_by_key(&(next_body as u32), |entry| entry.index)
                {
                    let range = body.range();
                    scan.page.functions[slot].body = Some(WasmSpan {
                        byte_offset: range.start,
                        byte_size: range.end - range.start,
                    });
                    if selected.is_some()
                        && let ValidPayload::Func(target, body) = validated
                    {
                        scan.selected_bodies
                            .push((next_body as u32, (target, body)));
                    }
                }
                next_body += 1;
            }
            Payload::End(_) => {
                if let ValidPayload::End(types) = validated {
                    for entry in &mut scan.page.functions {
                        entry.signature = signature(&types, entry.type_index);
                    }
                    if let Some(table) = &mut scan.bodies {
                        table.types = Some(types);
                    }
                }
            }
            _ => {}
        }
    }
    let total = scan
        .page
        .function_count
        .max(scan.page.import_count)
        .max(scan.page.export_count);
    scan.page.next_offset = (scan.page.limit != 0 && end < total).then_some(end);
    Ok(())
}

fn signature(types: &Types, index: u32) -> Option<WasmSignature> {
    let types = types.as_ref();
    let ty = types.get(types.core_type_at_in_module(index))?;
    let signature: &FuncType = ty.unwrap_func();
    Some(WasmSignature {
        parameter_count: signature.params().len(),
        result_count: signature.results().len(),
        parameters: signature
            .params()
            .iter()
            .take(MAX_PREVIEW_TYPES)
            .map(ToString::to_string)
            .collect(),
        results: signature
            .results()
            .iter()
            .take(MAX_PREVIEW_TYPES)
            .map(ToString::to_string)
            .collect(),
    })
}

/// Validate operators `0..end` and record those from `page.offset` on.
///
/// Cost: a page at `offset` validates every operator before it, so paging a
/// whole function costs the square of its operator count over all pages.
/// One call is bounded by `MAX_OPERATORS` validator steps. The stack shapes
/// a page reports come from the validator, so a page cannot start at an
/// operator offset alone: it needs the validator state there, and resuming
/// would also need the operator reader's frame stack, which wasmparser
/// keeps private. A cache of both across calls would have to keep the
/// module bytes the reader borrows alive with it, so none is kept; callers
/// that need every operator build the function's persisted artifact once
/// (`wasm_store::build`) and page that instead.
fn walk_operators(
    page: &mut WasmFunctionPage,
    target: FuncToValidate<ValidatorResources>,
    body: FunctionBody<'_>,
    end: usize,
    mut emit: impl FnMut(WasmOperator) -> Result<()>,
) -> Result<()> {
    let mut validator = target.into_validator(Default::default());
    let mut reader = prepare_operators(page, &mut validator, body)?;
    let mut index = 0;
    while !reader.eof() && index < end.min(MAX_OPERATORS) {
        let (operator, byte_offset) = reader.read_with_offset()?;
        let record = index >= page.offset;
        let before = record.then(|| stack(&validator));
        validator.op(byte_offset, &operator)?;
        if let Some(stack_before) = before {
            let direct_function_index = match operator {
                Operator::Call { function_index }
                | Operator::ReturnCall { function_index }
                | Operator::RefFunc { function_index } => Some(function_index),
                _ => None,
            };
            let mut output = BoundedText(String::new());
            let decoded_truncated = if let Operator::BrTable { ref targets } = operator {
                let preview = targets
                    .targets()
                    .take(MAX_PREVIEW_TYPES)
                    .collect::<wasmparser::Result<Vec<_>>>()?;
                write!(
                    output,
                    "BrTable {{ count: {}, default: {}, targets: {preview:?} }}",
                    targets.len(),
                    targets.default()
                )
                .is_err()
                    || targets.len() as usize > preview.len()
            } else {
                write!(output, "{operator:?}").is_err()
            };
            emit(WasmOperator {
                index,
                source: WasmSpan {
                    byte_offset,
                    byte_size: reader.original_position() - byte_offset,
                },
                decoded: output.0,
                decoded_truncated,
                direct_function_index,
                stack_before,
                stack_after: stack(&validator),
            })?;
        }
        index += 1;
    }
    if reader.eof() {
        reader.finish()?;
    } else {
        page.status = WasmStatus::Partial;
        if index < MAX_OPERATORS {
            page.next_offset = Some(index);
        } else {
            page.diagnostic = Some(message(
                "function exceeds the 1,000,000 operator analysis limit",
            ));
        }
    }
    Ok(())
}

fn prepare_operators<'a>(
    page: &mut WasmFunctionPage,
    validator: &mut FuncValidator<ValidatorResources>,
    body: FunctionBody<'a>,
) -> Result<OperatorsReader<'a>> {
    let mut locals = body.get_locals_reader()?;
    page.total_local_groups = locals.get_count();
    for index in 0..locals.get_count() {
        let byte_offset = locals.original_position();
        let (count, ty) = locals.read()?;
        validator.define_locals(byte_offset, count, ty)?;
        if index < MAX_PAGE_ITEMS as u32 {
            page.local_groups_preview.push(WasmLocalGroup {
                byte_offset,
                count,
                value_type: ty.to_string(),
            });
        }
    }
    Ok(OperatorsReader::new(locals.get_binary_reader()))
}

fn stack<T: WasmModuleResources>(validator: &FuncValidator<T>) -> WasmStack {
    let operand_height = validator.operand_stack_height();
    let frame = validator.get_control_frame(0);
    WasmStack {
        operand_height,
        operand_types_top_first: (0..(operand_height as usize).min(MAX_PREVIEW_TYPES))
            .map(|depth| {
                validator
                    .get_operand_type(depth)
                    .flatten()
                    .map(|ty| ty.to_string())
            })
            .collect(),
        control_height: validator.control_stack_height(),
        innermost_control_kind: frame.map(|frame| format!("{:?}", frame.kind)),
        innermost_control_unreachable: frame.map(|frame| frame.unreachable),
    }
}

fn message(message: &str) -> WasmDiagnostic {
    WasmDiagnostic {
        message: message.to_owned(),
        byte_offset: None,
    }
}

fn binary_diagnostic(error: wasmparser::BinaryReaderError) -> WasmDiagnostic {
    WasmDiagnostic {
        message: clip(error.message()).to_owned(),
        byte_offset: Some(error.offset()),
    }
}

fn clip(text: &str) -> &str {
    &text[..text.floor_char_boundary(text.len().min(MAX_TEXT_BYTES))]
}

struct BoundedText(String);

impl Write for BoundedText {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        let remaining = MAX_TEXT_BYTES - self.0.len();
        if text.len() <= remaining {
            self.0.push_str(text);
            Ok(())
        } else {
            self.0
                .push_str(&text[..text.floor_char_boundary(remaining)]);
            Err(fmt::Error)
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    thread_local! {
        /// Module scans on this thread: a work count for tests.
        pub(crate) static SCANS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        /// A function whose pseudocode panics, to test isolation.
        pub(crate) static PANIC_AT: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
    }

    // (module
    //   (import "env" "f" (func (param i32) (result i32)))
    //   (func (export "run") (param i32) (result i32) local.get 0 call 0))
    const MODULE: &[u8] = &[
        0, 97, 115, 109, 1, 0, 0, 0, // header
        1, 6, 1, 0x60, 1, 0x7f, 1, 0x7f, // type
        2, 9, 1, 3, b'e', b'n', b'v', 1, b'f', 0, 0, // import
        3, 2, 1, 0, // function
        7, 7, 1, 3, b'r', b'u', b'n', 0, 1, // export
        10, 8, 1, 6, 0, 0x20, 0, 0x10, 0, 0x0b, // code
    ];

    #[test]
    fn inventory_tracks_module_function_indices_and_source_offsets() {
        let path = Path::new("fixture.wasm");
        let first = scan(path, MODULE, 0, 1, None).page;
        assert_eq!(first.status, WasmStatus::Complete);
        assert_eq!(first.function_count, 2);
        assert_eq!(first.next_offset, Some(1));
        assert_eq!(first.functions[0].index, 0);
        assert_eq!(first.functions[0].declaration_offset, 19);
        assert_eq!(first.imports[0].function_index, Some(0));
        assert!(first.functions[0].body.is_none());
        assert_eq!(first.exports[0].index, 1);

        let second = scan(path, MODULE, 1, 1, None).page;
        let local = &second.functions[0];
        assert_eq!(second.next_offset, None);
        assert_eq!(local.index, 1);
        assert_eq!(local.declaration_offset, 30);
        assert_eq!(local.signature.as_ref().unwrap().parameters, ["i32"]);
        assert_eq!(local.body.as_ref().unwrap().byte_offset, 44);
        assert_eq!(local.body.as_ref().unwrap().byte_size, 6);
    }

    fn analyze(bytes: &[u8], offset: usize, limit: usize) -> WasmFunctionPage {
        let mut operators = Vec::new();
        let mut page = visit_function(
            Path::new("fixture.wasm"),
            bytes,
            1,
            offset,
            offset + limit,
            |operator| {
                operators.push(operator);
                Ok(())
            },
        )
        .unwrap();
        page.operators = operators;
        page
    }

    #[test]
    fn selected_page_preserves_stack_and_call_evidence() {
        let first = analyze(MODULE, 0, 1);
        assert_eq!(first.status, WasmStatus::Partial);
        assert_eq!(first.next_offset, Some(1));
        assert_eq!(first.operators[0].stack_after.operand_height, 1);
        let rest = analyze(MODULE, 1, 2);
        assert_eq!(rest.status, WasmStatus::Complete);
        assert_eq!(rest.next_offset, None);
        let call = &rest.operators[0];
        assert_eq!(call.index, 1);
        assert_eq!(call.source.byte_offset, 47);
        assert_eq!(call.source.byte_size, 2);
        assert_eq!(call.direct_function_index, Some(0));
        assert_eq!(
            call.stack_before.operand_types_top_first,
            [Some("i32".into())]
        );
        assert_eq!(
            call.stack_after.operand_types_top_first,
            [Some("i32".into())]
        );
        assert_eq!(rest.operators[1].stack_after.control_height, 0);
    }

    #[test]
    fn invalid_operator_and_component_have_explicit_states() {
        let mut malformed = MODULE.to_vec();
        malformed[46] = 1;
        let result = analyze(&malformed, 0, 10);
        assert_eq!(result.status, WasmStatus::Failed);
        assert_eq!(result.diagnostic.unwrap().byte_offset, Some(45));
        let component = [0, 97, 115, 109, 13, 0, 1, 0];
        let result = scan(Path::new("component.wasm"), &component, 0, 10, None).page;
        assert_eq!(result.status, WasmStatus::Unsupported);
    }

    #[test]
    fn float_profile_keeps_original_bytes_and_legacy_opaque_line() {
        let path = Path::new("float.wasm");
        let module = [
            0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 0x60, 0, 1, 0x7c, 3, 2, 1, 0, 10, 13, 1, 11, 0,
            0x44, 0, 0, 0, 0, 0, 0, 0, 0x80, 0x0b,
        ];
        let build = |profile| {
            let mut lines = Vec::new();
            let summary = visit_pseudocode(path, &module, 0, profile, |line| {
                lines.push(line);
                Ok(())
            })
            .unwrap();
            (summary, lines)
        };
        let (old, before) = build(PseudocodeProfile::V1);
        let (new, after) = build(PseudocodeProfile::V2);
        assert_eq!(old.status, WasmStatus::Partial);
        assert_eq!(new.status, WasmStatus::Complete);
        assert_eq!(
            (old.unmodeled_operator_count, new.unmodeled_operator_count),
            (1, 0)
        );
        assert_eq!(before.len(), after.len());
        for (left, right) in before.iter().zip(&after) {
            assert_eq!(left.source.byte_offset, right.source.byte_offset);
            assert_eq!(left.source.byte_size, right.source.byte_size);
            assert_eq!(left.bytes, right.bytes);
        }
        assert_eq!(after[0].text, "push(f64_bits(0x8000000000000000));");
        assert_eq!(after[0].bytes.as_deref(), Some("440000000000000080"));
    }

    #[test]
    fn prepared_pseudocode_matches_single_function_visits() {
        let path = Path::new("fixture.wasm");
        assert_eq!(sweep_inventory(path, MODULE).unwrap(), (2, 1));
        let indices = [0, 1, 3];
        let mut malformed = MODULE.to_vec();
        malformed[46] = 1;
        for bytes in [MODULE, malformed.as_slice()] {
            let batch = prepare_pseudocode_batch(path, bytes, &indices).unwrap();
            for (index, prepared) in indices.into_iter().zip(batch) {
                let mut batch_lines = Vec::new();
                let batch_summary = visit_prepared_pseudocode(
                    bytes,
                    prepared,
                    PseudocodeProfile::CURRENT,
                    |line| {
                        batch_lines.push(line);
                        Ok(())
                    },
                )
                .unwrap();
                let mut single_lines = Vec::new();
                let single_summary =
                    visit_pseudocode(path, bytes, index, PseudocodeProfile::CURRENT, |line| {
                        single_lines.push(line);
                        Ok(())
                    })
                    .unwrap();
                let report = |summary: WasmPseudocodeSummary, lines| {
                    serde_json::json!([
                        summary.status,
                        summary.diagnostic,
                        summary.function_body_validated,
                        summary.unmodeled_operator_count,
                        summary.function,
                        summary.total_local_groups,
                        summary.local_groups_preview,
                        lines,
                    ])
                };
                assert_eq!(
                    report(batch_summary, batch_lines),
                    report(single_summary, single_lines)
                );
            }
        }
    }

    #[test]
    fn batch_requires_complete_metadata_and_keeps_sparse_body_indices() {
        let path = Path::new("fixture.wasm");
        let bytes = [
            0, 97, 115, 109, 1, 0, 0, 0, // header
            1, 4, 1, 0x60, 0, 0, // type
            2, 8, 1, 1, b'm', 1, b'n', 2, 0, 0, // memory import
            3, 4, 3, 0, 0, 0, // function
            10, 10, 3, 2, 0, 0x0b, 2, 0, 0xff, 2, 0, 0x0b, // code
        ];
        assert_eq!(sweep_inventory(path, &bytes).unwrap(), (3, 0));
        let batch = prepare_pseudocode_batch(path, &bytes, &[0, 2]).unwrap();
        for (index, prepared) in [0, 2].into_iter().zip(batch) {
            let summary =
                visit_prepared_pseudocode(&bytes, prepared, PseudocodeProfile::CURRENT, |_| Ok(()))
                    .unwrap();
            assert_eq!(summary.status, WasmStatus::Complete);
            assert_eq!(summary.function.unwrap().index, index);
        }
        assert!(prepare_pseudocode_batch(path, &bytes, &[2, 2]).is_err());
        assert!(sweep_inventory(path, &bytes[..bytes.len() - 1]).is_err());
        assert!(prepare_pseudocode_batch(path, &bytes[..bytes.len() - 1], &[0]).is_err());
    }

    #[test]
    fn reused_bodies_prepare_every_batch_as_its_own_scan_does() {
        let path = Path::new("fixture.wasm");
        // An import, then three local bodies of two types:
        // (func (param i32) (result i32) local.get 0 call 0)
        // (func (local i64) nop)
        // (func (param i32) (result i32) local.get 0)
        let module = [
            0, 97, 115, 109, 1, 0, 0, 0, // header
            1, 9, 2, 0x60, 1, 0x7f, 1, 0x7f, 0x60, 0, 0, // types
            2, 9, 1, 3, b'e', b'n', b'v', 1, b'f', 0, 0, // import
            3, 4, 3, 0, 1, 0, // functions
            10, 19, 3, 6, 0, 0x20, 0, 0x10, 0, 0x0b, 5, 1, 1, 0x7e, 0x01, 0x0b, 4, 0, 0x20, 0,
            0x0b, // code
        ];
        // The last body reads a local it does not have: only it fails.
        let mut malformed = module.to_vec();
        let operand = malformed.len() - 2;
        malformed[operand] = 5;
        let report = |bytes: &[u8], batch: Vec<PreparedWasmFunction<'_>>| {
            batch
                .into_iter()
                .map(|prepared| {
                    let mut lines = Vec::new();
                    let summary = visit_prepared_pseudocode(
                        bytes,
                        prepared,
                        PseudocodeProfile::CURRENT,
                        |line| {
                            lines.push(line);
                            Ok(())
                        },
                    )
                    .unwrap();
                    serde_json::json!([
                        summary.status,
                        summary.diagnostic,
                        summary.function_body_validated,
                        summary.unmodeled_operator_count,
                        summary.function,
                        summary.total_local_groups,
                        summary.local_groups_preview,
                        lines,
                    ])
                })
                .collect::<Vec<_>>()
        };
        for (bytes, last) in [
            (&module[..], WasmStatus::Complete),
            (&malformed[..], WasmStatus::Failed),
        ] {
            SCANS.with(|scans| scans.set(0));
            let bodies = prepare_module_bodies(path, bytes).unwrap();
            let batches: [&[u32]; 4] = [&[1, 2, 3], &[2], &[1, 3], &[3]];
            let reused: Vec<_> = batches
                .iter()
                .map(|indices| report(bytes, bodies.prepare_batch(path, indices).unwrap()))
                .collect();
            assert_eq!(
                SCANS.with(|scans| scans.get()),
                1,
                "one scan for all batches"
            );
            for (indices, reused) in batches.iter().zip(&reused) {
                let scanned = report(
                    bytes,
                    prepare_pseudocode_batch(path, bytes, indices).unwrap(),
                );
                assert_eq!(reused, &scanned, "{indices:?}");
            }
            assert_eq!(reused[3][0][0], serde_json::json!(last));
            assert_eq!(reused[1][0][4]["signature"]["parameter_count"], 0);
            assert_eq!(reused[1][0][6][0]["value_type"], "i64");

            // An imported index takes the scanning path and agrees with it.
            SCANS.with(|scans| scans.set(0));
            let mixed = report(bytes, bodies.prepare_batch(path, &[0, 1]).unwrap());
            assert_eq!(SCANS.with(|scans| scans.get()), 1);
            assert_eq!(
                mixed,
                report(
                    bytes,
                    prepare_pseudocode_batch(path, bytes, &[0, 1]).unwrap()
                )
            );
            assert!(bodies.prepare_batch(path, &[2, 1]).is_err());
        }
        let truncated = &module[..module.len() - 1];
        let error = prepare_module_bodies(path, truncated).err().unwrap();
        let scanned = prepare_pseudocode_batch(path, truncated, &[1])
            .err()
            .unwrap();
        assert_eq!(error.to_string(), scanned.to_string());
    }
}
