use std::{collections::VecDeque, fmt::Write};

use serde::{Deserialize, Serialize};

use crate::clr::{
    CilCallSignature, CilStackSignature, ClrBody, ClrInstruction, PseudocodeInput,
    decode_instruction,
};

const MAX_ROWS: usize = 16_384;
const MAX_SWITCH_TARGETS: usize = 96;
const MAX_CALL_OPERANDS: usize = 96;
// Leave room for the loader's body diagnostic in the persisted summary.
const MAX_DIAGNOSTICS: usize = 15;

pub(crate) struct CilPseudocode {
    pub status: &'static str,
    pub diagnostics: Vec<String>,
    pub decoded_bytes: usize,
    pub lines: Vec<CilPseudocodeLine>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct CilPseudocodeLine {
    pub il_offset: usize,
    pub file_offset: usize,
    pub size: usize,
    pub opcode: u16,
    pub mnemonic: String,
    pub bytes_hex: String,
    pub text: String,
    pub stack_before: Option<usize>,
    pub stack_after: Option<usize>,
}

#[cfg(test)]
thread_local! {
    /// Diagnostic messages formatted on this thread: a work count for tests.
    static FORMATTED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

impl CilPseudocode {
    /// Record a status and a diagnostic. The message is formatted only
    /// when it is kept: past the cap only a first failure is.
    fn diagnose(&mut self, status: &'static str, message: impl FnOnce() -> String) {
        let first_failure = self.status != "failed" && status == "failed";
        if self.status == "complete" || status == "failed" {
            self.status = status;
        }
        let message = || {
            #[cfg(test)]
            FORMATTED.with(|count| count.set(count.get() + 1));
            message()
        };
        if self.diagnostics.len() < MAX_DIAGNOSTICS {
            self.diagnostics.push(message());
        } else if first_failure {
            self.diagnostics[MAX_DIAGNOSTICS - 1] = message();
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Depth {
    Unreachable,
    Known(usize),
    Unknown,
}

#[derive(Clone, Copy)]
enum Effect {
    Noop,
    Load(&'static str, usize),
    Address(&'static str, usize),
    Store(&'static str, usize),
    Constant,
    Intrinsic {
        token: Option<u32>,
        pops: usize,
        pushes: usize,
    },
    Dup,
    Pop,
    Unary,
    Binary,
    Branch(usize),
    Leave,
    EndFinally,
    EndFilter,
    Rethrow,
    Constrained(u32),
    Switch,
    Return(usize),
    Throw,
    Opaque(&'static str),
    Invalid(&'static str),
}

impl Effect {
    fn shape(self) -> Option<(usize, usize)> {
        Some(match self {
            Self::Noop | Self::Constrained(_) => (0, 0),
            Self::Load(..) | Self::Address(..) | Self::Constant => (0, 1),
            Self::Intrinsic { pops, pushes, .. } => (pops, pushes),
            Self::Store(..) | Self::Pop | Self::Switch => (1, 0),
            Self::Dup => (1, 2),
            Self::Unary => (1, 1),
            Self::Binary => (2, 1),
            Self::Branch(count) | Self::Return(count) => (count, 0),
            Self::Throw | Self::EndFilter => (1, 0),
            Self::Leave | Self::EndFinally | Self::Rethrow => (0, 0),
            Self::Opaque(_) | Self::Invalid(_) => return None,
        })
    }

    fn apply(self, depth: Depth, max: usize) -> (Depth, Option<&'static str>) {
        let (Depth::Known(before), Some((pops, pushes))) = (depth, self.shape()) else {
            return (Depth::Unknown, None);
        };
        if matches!(self, Self::Return(_)) && before != pops {
            return (Depth::Unknown, Some("stack depth does not match ret arity"));
        }
        let Some(remaining) = before.checked_sub(pops) else {
            return (Depth::Unknown, Some("evaluation stack underflow"));
        };
        let after = if matches!(
            self,
            Self::Throw | Self::Leave | Self::EndFinally | Self::EndFilter | Self::Rethrow
        ) {
            0
        } else {
            remaining + pushes
        };
        if after > max {
            return (Depth::Unknown, Some("evaluation stack exceeds MaxStack"));
        }
        (Depth::Known(after), None)
    }
}

struct Node {
    instruction: ClrInstruction,
    effect: Effect,
    successors: Vec<usize>,
    constrained_type: Option<u32>,
}

pub(crate) fn render(
    code: &[u8],
    body: &ClrBody,
    signature: Option<CilStackSignature>,
    input: Option<&PseudocodeInput<'_>>,
    object_semantics: bool,
    resolve_names: bool,
) -> CilPseudocode {
    let mut result = CilPseudocode {
        status: "complete",
        diagnostics: Vec::new(),
        decoded_bytes: 0,
        lines: Vec::new(),
    };
    let exception_free = !body.has_extra_sections
        && body.exception_regions_status == "absent"
        && body.exception_regions.is_empty();
    let eh_supported =
        resolve_names && matches!(body.exception_regions_status, "absent" | "complete");
    if !exception_free && !eh_supported {
        result.diagnose("partial", || {
            "extra method sections or exception handling are unsupported".into()
        });
    }
    if signature.is_none() {
        result.diagnose("partial", || "CIL stack signature is unavailable".into());
    }
    if code.is_empty() || code.len() != body.code_size {
        result.diagnose("failed", || "missing or inconsistent CIL code span".into());
        return result;
    }

    let mut nodes = Vec::new();
    let mut previous_prefix = false;
    let mut constrained_prefix: Option<u32> = None;
    let mut bounded_cfg = true;
    while result.decoded_bytes < code.len() {
        let offset = result.decoded_bytes;
        if nodes.len() == MAX_ROWS {
            result.diagnose("partial", || {
                format!("IL_{offset:04x}: instruction row limit reached")
            });
            bounded_cfg = false;
            break;
        }
        let instruction = match decode_instruction(code, offset, body.code_file_offset) {
            Ok(instruction) => instruction,
            Err(error) => {
                result.diagnose("failed", || format!("IL_{offset:04x}: {error:#}"));
                bounded_cfg = false;
                break;
            }
        };
        result.decoded_bytes += instruction.size;
        if instruction.switch_target_count.unwrap_or_default() as usize > MAX_SWITCH_TARGETS {
            result.diagnose("partial", || {
                format!("IL_{offset:04x}: switch target limit reached; row bytes omitted")
            });
            bounded_cfg = false;
        }
        let mut constrained_type = None;
        let effect = if let Some(ty_token) = constrained_prefix.take() {
            if instruction.opcode == 0x6f {
                constrained_type = Some(ty_token);
                classify(
                    &instruction,
                    signature.as_ref(),
                    input,
                    object_semantics,
                    resolve_names,
                )
            } else {
                Effect::Opaque("prefixed instruction is unsupported")
            }
        } else if previous_prefix {
            Effect::Opaque("prefixed instruction is unsupported")
        } else if resolve_names && instruction.opcode == 0xfe16 {
            let token = instruction
                .operand_value
                .and_then(|value| u32::try_from(value).ok());
            match token {
                Some(token) if input.is_some_and(|i| i.valid_type(token)) => {
                    constrained_prefix = Some(token);
                    Effect::Constrained(token)
                }
                Some(_) => Effect::Opaque("type token unavailable"),
                None => Effect::Invalid("missing metadata token"),
            }
        } else {
            classify(
                &instruction,
                signature.as_ref(),
                input,
                object_semantics,
                resolve_names,
            )
        };
        previous_prefix = constrained_prefix.is_none() && instruction.mnemonic.ends_with('.');
        if (previous_prefix || constrained_prefix.is_some()) && result.decoded_bytes == code.len() {
            result.diagnose("failed", || {
                format!("IL_{offset:04x}: missing instruction after prefix")
            });
        }
        match effect {
            Effect::Invalid(message) => {
                result.diagnose("failed", || format!("IL_{offset:04x}: {message}"))
            }
            Effect::Opaque(message) => result.diagnose("partial", || {
                format!("IL_{offset:04x}: {}: {message}", instruction.mnemonic)
            }),
            _ => {}
        }
        nodes.push(Node {
            instruction,
            effect,
            successors: Vec::new(),
            constrained_type,
        });
    }

    let max_stack = usize::from(body.max_stack);
    let mut depths = vec![Depth::Unreachable; nodes.len()];
    let mut eh_seeds: Vec<(usize, usize)> = Vec::new();
    let mut eh_valid = true;
    if bounded_cfg && !exception_free && eh_supported {
        let valid_boundary = |offset: usize| -> Option<usize> {
            if offset == code.len() {
                Some(nodes.len())
            } else {
                nodes
                    .binary_search_by_key(&offset, |node| node.instruction.il_offset)
                    .ok()
            }
        };
        for region in &body.exception_regions {
            let try_start = region.try_il_offset as usize;
            let Some(try_end) = try_start.checked_add(region.try_length as usize) else {
                eh_valid = false;
                result.diagnose("failed", || {
                    format!("exception region at IL_{try_start:04x} overflows code length")
                });
                break;
            };
            let handler_start = region.handler_il_offset as usize;
            let Some(handler_end) = handler_start.checked_add(region.handler_length as usize)
            else {
                eh_valid = false;
                result.diagnose("failed", || {
                    format!("exception handler at IL_{handler_start:04x} overflows code length")
                });
                break;
            };
            let (Some(_), Some(_), Some(handler_idx), Some(_)) = (
                valid_boundary(try_start),
                valid_boundary(try_end),
                valid_boundary(handler_start).filter(|&idx| idx < nodes.len()),
                valid_boundary(handler_end),
            ) else {
                eh_valid = false;
                result.diagnose("failed", || {
                    format!(
                        "exception region at IL_{handler_start:04x} does not align with instruction boundaries"
                    )
                });
                break;
            };
            if handler_idx > 0 && nodes[handler_idx - 1].instruction.mnemonic.ends_with('.') {
                eh_valid = false;
                result.diagnose("failed", || {
                    format!("exception handler at IL_{handler_start:04x} enters a prefix sequence")
                });
                break;
            }
            match region.kind {
                "catch" => {
                    if max_stack == 0 {
                        eh_valid = false;
                        result.diagnose("failed", || {
                            format!("IL_{handler_start:04x}: catch handler requires MaxStack >= 1")
                        });
                        break;
                    }
                    eh_seeds.push((handler_idx, 1));
                }
                "filter" => {
                    let Some(filter_start) = region.filter_il_offset.map(|o| o as usize) else {
                        eh_valid = false;
                        result.diagnose("failed", || {
                            format!(
                                "exception filter at IL_{handler_start:04x} is missing filter offset"
                            )
                        });
                        break;
                    };
                    let Some(filter_idx) =
                        valid_boundary(filter_start).filter(|&idx| idx < nodes.len())
                    else {
                        eh_valid = false;
                        result.diagnose("failed", || {
                            format!(
                                "exception filter at IL_{filter_start:04x} does not align with instruction boundaries"
                            )
                        });
                        break;
                    };
                    if filter_idx > 0 && nodes[filter_idx - 1].instruction.mnemonic.ends_with('.') {
                        eh_valid = false;
                        result.diagnose("failed", || {
                            format!(
                                "exception filter at IL_{filter_start:04x} enters a prefix sequence"
                            )
                        });
                        break;
                    }
                    if max_stack == 0 {
                        eh_valid = false;
                        result.diagnose("failed", || {
                            format!("IL_{filter_start:04x}: filter handler requires MaxStack >= 1")
                        });
                        break;
                    }
                    eh_seeds.push((filter_idx, 1));
                    eh_seeds.push((handler_idx, 1));
                }
                "finally" | "fault" => {
                    eh_seeds.push((handler_idx, 0));
                }
                _ => {
                    eh_valid = false;
                    result.diagnose("failed", || {
                        format!(
                            "exception region at IL_{handler_start:04x} has unsupported kind {}",
                            region.kind
                        )
                    });
                    break;
                }
            }
        }
    }
    let run_cfg = bounded_cfg && (exception_free || (eh_supported && eh_valid));
    if run_cfg {
        connect(code, &mut nodes, &mut result);
        if !nodes.is_empty() {
            propagate(&nodes, &mut depths, max_stack, &eh_seeds, &mut result);
        }
    }

    // Precompute inline structured EH boundary annotations by IL offset (V4 only).
    // Gate on `run_cfg` so partial/failed EH tables or truncated CFGs never emit
    // unvalidated annotations.
    let eh_annotations: std::collections::BTreeMap<usize, String> =
        if resolve_names && run_cfg && !body.exception_regions.is_empty() {
            build_eh_annotations(&body.exception_regions, input)
        } else {
            std::collections::BTreeMap::new()
        };

    for (node, depth) in nodes.into_iter().zip(depths) {
        let instruction = &node.instruction;
        let il_offset = instruction.il_offset;
        let bytes = &code[il_offset..il_offset + instruction.size];
        let bytes_hex =
            if instruction.switch_target_count.unwrap_or_default() as usize <= MAX_SWITCH_TARGETS {
                bytes
                    .iter()
                    .fold(String::with_capacity(bytes.len() * 2), |mut hex, byte| {
                        let _ = write!(hex, "{byte:02x}");
                        hex
                    })
            } else {
                String::new()
            };
        let (rendered_body, stack_before, stack_after) = match depth {
            Depth::Known(before) => {
                let (after, problem) = node.effect.apply(depth, max_stack);
                if let Depth::Known(after) = after {
                    (
                        render_effect(
                            &node,
                            bytes,
                            before,
                            after,
                            resolve_names,
                            resolve_names.then_some(input).flatten(),
                        ),
                        Some(before),
                        Some(after),
                    )
                } else {
                    (
                        opaque(instruction, problem.unwrap_or(effect_reason(node.effect))),
                        Some(before),
                        None,
                    )
                }
            }
            Depth::Unknown => (
                opaque(instruction, "evaluation stack unavailable"),
                None,
                None,
            ),
            Depth::Unreachable => {
                let reason = if !exception_free && !eh_supported {
                    "exception control flow unsupported"
                } else if !run_cfg {
                    "control flow unavailable"
                } else {
                    "unreachable via method entry"
                };
                (opaque(instruction, reason), None, None)
            }
        };
        let text = match eh_annotations.get(&il_offset) {
            Some(prefix) => format!("IL_{il_offset:04x}: {prefix} {rendered_body}"),
            None => format!("IL_{il_offset:04x}: {rendered_body}"),
        };
        result.lines.push(CilPseudocodeLine {
            il_offset,
            file_offset: instruction.file_offset,
            size: instruction.size,
            opcode: instruction.opcode,
            mnemonic: instruction.mnemonic.to_owned(),
            bytes_hex,
            text,
            stack_before,
            stack_after,
        });
    }
    result
}

fn build_eh_annotations(
    regions: &[crate::clr::ClrExceptionRegion],
    input: Option<&PseudocodeInput<'_>>,
) -> std::collections::BTreeMap<usize, String> {
    const MAX_EH_ANNOTATION_BYTES: usize = 512;
    const TRUNCATED_NOTE: &str = "/* ... */";

    let mut map: std::collections::BTreeMap<usize, String> = std::collections::BTreeMap::new();
    let mut push_note = |offset: usize, note: &str| {
        let entry = map.entry(offset).or_default();
        if entry.ends_with(TRUNCATED_NOTE) {
            return;
        }
        let sep = usize::from(!entry.is_empty());
        // Reserve room for ` /* ... */` in case later clauses are omitted.
        let budget = MAX_EH_ANNOTATION_BYTES.saturating_sub(TRUNCATED_NOTE.len() + 1);
        if entry.len() + sep + note.len() > budget {
            if !entry.is_empty() {
                entry.push(' ');
            }
            entry.push_str(TRUNCATED_NOTE);
            return;
        }
        if !entry.is_empty() {
            entry.push(' ');
        }
        entry.push_str(note);
    };
    let mut seen_try = std::collections::BTreeSet::new();
    for region in regions {
        let try_off = region.try_il_offset as usize;
        if seen_try.insert((try_off, region.try_length)) {
            push_note(try_off, "/* try { */");
        }
        let handler_off = region.handler_il_offset as usize;
        match region.kind {
            "catch" => {
                let ty = region
                    .catch_type_token
                    .and_then(|token| {
                        input
                            .and_then(|i| i.resolve_type_name(token))
                            .or_else(|| Some(format!("{token:#010x}")))
                    })
                    .unwrap_or_else(|| "object".to_owned());
                let safe_ty = sanitize_comment_fragment(&ty);
                push_note(handler_off, &format!("/* catch ({safe_ty}) {{ */"));
            }
            "filter" => {
                if let Some(filter_off) = region.filter_il_offset {
                    push_note(filter_off as usize, "/* filter { */");
                }
                push_note(handler_off, "/* catch_filtered { */");
            }
            "finally" => push_note(handler_off, "/* finally { */"),
            "fault" => push_note(handler_off, "/* fault { */"),
            _ => {}
        }
    }
    map
}

fn classify(
    instruction: &ClrInstruction,
    signature: Option<&CilStackSignature>,
    input: Option<&PseudocodeInput<'_>>,
    object_semantics: bool,
    resolve_names: bool,
) -> Effect {
    let op = instruction.opcode;
    let encoded_index = instruction.operand_value.unwrap_or_default() as usize;
    let variable: Option<(fn(&'static str, usize) -> Effect, &str, usize)> = match op {
        0x02..=0x05 => Some((Effect::Load, "arg", usize::from(op - 0x02))),
        0x06..=0x09 => Some((Effect::Load, "local", usize::from(op - 0x06))),
        0x0a..=0x0d => Some((Effect::Store, "local", usize::from(op - 0x0a))),
        0x0e | 0xfe09 => Some((Effect::Load, "arg", encoded_index)),
        0x0f | 0xfe0a => Some((Effect::Address, "arg", encoded_index)),
        0x10 | 0xfe0b => Some((Effect::Store, "arg", encoded_index)),
        0x11 | 0xfe0c => Some((Effect::Load, "local", encoded_index)),
        0x12 | 0xfe0d => Some((Effect::Address, "local", encoded_index)),
        0x13 | 0xfe0e => Some((Effect::Store, "local", encoded_index)),
        _ => None,
    };
    if let Some((operation, space, index)) = variable {
        let Some(signature) = signature else {
            return Effect::Opaque("variable bounds unavailable");
        };
        let count = if space == "arg" {
            signature.argument_count
        } else {
            signature.local_count
        };
        return if index < count {
            operation(space, index)
        } else {
            Effect::Invalid("variable index out of range")
        };
    }
    if object_semantics && let Some(effect) = classify_object(instruction, input) {
        return effect;
    }
    match op {
        0x00 => Effect::Noop,
        0x14..=0x23 => Effect::Constant,
        0x25 => Effect::Dup,
        0x26 => Effect::Pop,
        0x2a => match signature {
            Some(signature) if signature.return_slots <= 1 => {
                Effect::Return(signature.return_slots)
            }
            Some(_) => Effect::Invalid("invalid return arity"),
            None => Effect::Opaque("return arity unavailable"),
        },
        0x2b | 0x38 => Effect::Branch(0),
        0x2c | 0x2d | 0x39 | 0x3a => Effect::Branch(1),
        0x2e..=0x37 | 0x3b..=0x44 => Effect::Branch(2),
        0x45 => Effect::Switch,
        0xdd | 0xde if resolve_names => Effect::Leave,
        0xdc if resolve_names => Effect::EndFinally,
        0xfe11 if resolve_names => Effect::EndFilter,
        0xfe1a if resolve_names => Effect::Rethrow,
        0xfe0f if resolve_names => Effect::Intrinsic {
            token: None,
            pops: 1,
            pushes: 1,
        },
        0xfe06 | 0xfe07 if resolve_names => {
            let Some(token) = instruction
                .operand_value
                .and_then(|value| u32::try_from(value).ok())
            else {
                return Effect::Invalid("missing metadata token");
            };
            if !input.is_some_and(|i| i.valid_method(token)) {
                return Effect::Opaque("method token unavailable");
            }
            Effect::Intrinsic {
                token: Some(token),
                pops: usize::from(op == 0xfe07),
                pushes: 1,
            }
        }
        0x58..=0x64 | 0xd6..=0xdb | 0xfe01..=0xfe05 => Effect::Binary,
        0x65..=0x6e | 0x76 | 0x82..=0x8b | 0xb3..=0xba | 0xc3 | 0xd1..=0xd5 | 0xe0 => Effect::Unary,
        0x28 | 0x6f | 0x72 | 0x73 | 0x7b..=0x80 => input
            .map_or(Effect::Opaque("opcode semantics unsupported"), |input| {
                classify_token(instruction, input, object_semantics)
            }),
        _ => Effect::Opaque("opcode semantics unsupported"),
    }
}

fn classify_object(
    instruction: &ClrInstruction,
    input: Option<&PseudocodeInput<'_>>,
) -> Option<Effect> {
    let (pops, pushes) = match instruction.opcode {
        0x46..=0x50 | 0x71 | 0x74 | 0x75 | 0x79 | 0x8c..=0x8e | 0xa5 => (1, 1),
        0x51..=0x57 | 0x70 | 0x81 | 0xdf => (2, 0),
        0x7a => return Some(Effect::Throw),
        0x8f..=0x9a | 0xa3 => (2, 1),
        0x9b..=0xa2 | 0xa4 => (3, 0),
        0xfe15 => (1, 0),
        0xd0 | 0xfe1c => (0, 1),
        _ => return None,
    };
    let token = match instruction.operand_kind {
        "type_token" | "token" => {
            let Some(token) = instruction
                .operand_value
                .and_then(|value| u32::try_from(value).ok())
            else {
                return Some(Effect::Invalid("missing metadata token"));
            };
            let valid = input.is_some_and(|input| {
                if instruction.opcode == 0xd0 {
                    input.valid_runtime_handle(token)
                } else {
                    input.valid_type(token)
                }
            });
            if !valid {
                let reason = if instruction.opcode == 0xd0 {
                    "runtime handle token unavailable or unsupported"
                } else {
                    "type token unavailable"
                };
                return Some(Effect::Opaque(reason));
            }
            Some(token)
        }
        _ => None,
    };
    Some(Effect::Intrinsic {
        token,
        pops,
        pushes,
    })
}

fn classify_token(
    instruction: &ClrInstruction,
    input: &PseudocodeInput<'_>,
    object_semantics: bool,
) -> Effect {
    let Some(token) = instruction
        .operand_value
        .and_then(|value| u32::try_from(value).ok())
    else {
        return Effect::Invalid("missing metadata token");
    };
    let opcode = instruction.opcode;
    let (pops, pushes) = match opcode {
        0x28 | 0x6f | 0x73 => {
            let signature = if object_semantics && token >> 24 == 43 {
                input.instantiated_call_signature(token)
            } else {
                input.call_signature(token)
            };
            return match signature {
                Some(signature) => classify_call(opcode, token, signature),
                None => Effect::Opaque("call signature unavailable"),
            };
        }
        0x72 if input.valid_user_string(token) => (0, 1),
        0x72 => return Effect::Opaque("user string token unavailable"),
        _ if !input.valid_field(opcode, token) => return Effect::Opaque("field token unavailable"),
        0x7b | 0x7c => (1, 1),
        0x7d => (2, 0),
        0x7e | 0x7f => (0, 1),
        0x80 => (1, 0),
        _ => unreachable!(),
    };
    Effect::Intrinsic {
        token: Some(token),
        pops,
        pushes,
    }
}

fn classify_call(opcode: u16, token: u32, signature: CilCallSignature) -> Effect {
    let CilCallSignature {
        parameter_count,
        has_this,
        return_slots,
        constructor,
    } = signature;
    if return_slots > 1 || (constructor && (!has_this || return_slots != 0)) {
        return Effect::Invalid("invalid call signature shape");
    }
    let (receiver, pushes) = match opcode {
        0x6f if !has_this || constructor => {
            return Effect::Invalid("callvirt requires a non-constructor instance signature");
        }
        0x73 if !constructor => return Effect::Invalid("newobj requires an instance constructor"),
        0x73 => (0, 1),
        _ => (usize::from(has_this), return_slots),
    };
    if parameter_count > MAX_CALL_OPERANDS - receiver {
        return Effect::Opaque("call operand limit reached");
    }
    Effect::Intrinsic {
        token: Some(token),
        pops: parameter_count + receiver,
        pushes,
    }
}

fn effect_reason(effect: Effect) -> &'static str {
    match effect {
        Effect::Opaque(message) | Effect::Invalid(message) => message,
        _ => "evaluation stack unavailable",
    }
}

fn opaque(instruction: &ClrInstruction, reason: &str) -> String {
    match instruction.operand_value {
        Some(value) => format!(
            "opaque cil.{}({value:#x}) /* {reason} */",
            instruction.mnemonic
        ),
        None => format!("opaque cil.{} /* {reason} */", instruction.mnemonic),
    }
}

fn switch_targets(bytes: &[u8], next: usize) -> impl Iterator<Item = i64> {
    // One opcode byte and four target-count bytes precede the displacements.
    bytes[5..]
        .chunks_exact(4)
        .map(move |raw| next as i64 + i64::from(i32::from_le_bytes(raw.try_into().unwrap())))
}

fn connect(code: &[u8], nodes: &mut [Node], result: &mut CilPseudocode) {
    for index in 0..nodes.len() {
        let instruction = &nodes[index].instruction;
        let opcode = instruction.opcode;
        let offset = instruction.il_offset;
        let next = offset + instruction.size;
        let mut successors = Vec::new();
        let mut invalid_target = false;
        let mut target_edge = |target: i64| {
            let resolved = usize::try_from(target).ok().and_then(|target| {
                nodes
                    .binary_search_by_key(&target, |node| node.instruction.il_offset)
                    .ok()
            });
            if let Some(target_index) = resolved {
                if target_index > 0 && nodes[target_index - 1].instruction.mnemonic.ends_with('.') {
                    invalid_target = true;
                    result.diagnose("failed", || {
                        format!(
                            "IL_{offset:04x}: branch target {target:#x} enters a prefix sequence"
                        )
                    });
                }
                successors.push(target_index);
            } else {
                invalid_target = true;
                result.diagnose("failed", || {
                    format!("IL_{offset:04x}: invalid branch target {target:#x}")
                });
            }
        };
        if let Some(target) = instruction.branch_target_il_offset {
            target_edge(target);
        } else if opcode == 0x45 {
            for target in switch_targets(&code[offset..next], next) {
                target_edge(target);
            }
        }
        if !matches!(
            opcode,
            0x27 | 0x2a | 0x2b | 0x38 | 0x7a | 0xdc..=0xde | 0xfe11 | 0xfe1a
        ) {
            // The end sentinel detects reachable fallthrough past the last row.
            successors.push(index + 1);
        }
        if invalid_target {
            nodes[index].effect = Effect::Invalid("invalid control flow target");
        }
        nodes[index].successors = successors;
    }
}

fn propagate(
    nodes: &[Node],
    depths: &mut [Depth],
    max: usize,
    eh_seeds: &[(usize, usize)],
    result: &mut CilPseudocode,
) {
    // Equal depths share the same numbered slots. Once an incoming depth becomes
    // unknown, a known edge cannot establish the stack layout at that join.
    depths[0] = Depth::Known(0);
    let mut queue = VecDeque::with_capacity(1 + eh_seeds.len());
    queue.push_back(0);
    let mut queued = vec![false; nodes.len()];
    queued[0] = true;
    for &(seed_idx, seed_depth) in eh_seeds {
        if seed_idx >= nodes.len() {
            continue;
        }
        let target_depth = Depth::Known(seed_depth);
        let incoming = match (depths[seed_idx], target_depth) {
            (Depth::Unreachable, next) => next,
            (Depth::Known(previous), Depth::Known(next)) if previous != next => {
                let target = nodes[seed_idx].instruction.il_offset;
                result.diagnose("failed", || {
                    format!(
                        "IL_{target:04x}: conflicting incoming stack depths {previous} and {next}"
                    )
                });
                Depth::Unknown
            }
            (current, _) => current,
        };
        if incoming != depths[seed_idx] {
            depths[seed_idx] = incoming;
            if !queued[seed_idx] {
                queue.push_back(seed_idx);
                queued[seed_idx] = true;
            }
        }
    }
    while let Some(index) = queue.pop_front() {
        queued[index] = false;
        let node = &nodes[index];
        let offset = node.instruction.il_offset;
        let (after, problem) = node.effect.apply(depths[index], max);
        if let Some(problem) = problem {
            result.diagnose("failed", || format!("IL_{offset:04x}: {problem}"));
        }
        for &successor in &node.successors {
            let Some(depth) = depths.get_mut(successor) else {
                result.diagnose("failed", || {
                    format!("IL_{offset:04x}: control falls past method end")
                });
                continue;
            };
            let incoming = match (*depth, after) {
                (Depth::Unreachable, after) => after,
                (Depth::Known(previous), Depth::Known(next)) if previous != next => {
                    let target = nodes[successor].instruction.il_offset;
                    result.diagnose("failed", || format!("IL_{target:04x}: conflicting incoming stack depths {previous} and {next}"));
                    Depth::Unknown
                }
                (Depth::Known(_), Depth::Unknown) => Depth::Unknown,
                (current, _) => current,
            };
            if incoming != *depth {
                *depth = incoming;
                if !queued[successor] {
                    queue.push_back(successor);
                    queued[successor] = true;
                }
            }
        }
    }
}

fn render_effect(
    node: &Node,
    bytes: &[u8],
    before: usize,
    after: usize,
    resolve_names: bool,
    names: Option<&PseudocodeInput<'_>>,
) -> String {
    let instruction = &node.instruction;
    let mnemonic = instruction.mnemonic;
    let next = instruction.il_offset + instruction.size;
    match node.effect {
        Effect::Noop => "nop".into(),
        Effect::Load(space, index) | Effect::Address(space, index) => {
            format!("s{before} = cil.{mnemonic}({space}[{index}])")
        }
        Effect::Store(space, index) => format!("{space}[{index}] = cil.{mnemonic}(s{after})"),
        Effect::Constant => {
            let value = match instruction.opcode {
                0x14 => "null".to_owned(),
                0x15..=0x1e => (i32::from(instruction.opcode) - 0x16).to_string(),
                0x22 => format!(
                    "bits32(0x{:08x})",
                    u32::from_le_bytes(bytes[1..].try_into().unwrap())
                ),
                0x23 => format!(
                    "bits64(0x{:016x})",
                    u64::from_le_bytes(bytes[1..].try_into().unwrap())
                ),
                _ => instruction.operand_value.unwrap_or_default().to_string(),
            };
            format!("s{before} = cil.{mnemonic}({value})")
        }
        Effect::Dup => format!("s{before} = s{}", before - 1),
        Effect::Intrinsic {
            token,
            pops,
            pushes,
        } => {
            let first = before - pops;
            if instruction.opcode == 0xfe0f && resolve_names {
                return format!("s{first} = stackalloc(s{first})");
            }
            if let (Some(token), Some(input)) = (token, names)
                && let Some(named) = render_named_intrinsic(
                    instruction.opcode,
                    mnemonic,
                    token,
                    first,
                    before,
                    pushes,
                    node.constrained_type,
                    input,
                )
            {
                return named;
            }
            let mut text = if pushes == 0 {
                String::new()
            } else {
                format!("s{first} = ")
            };
            let _ = write!(text, "cil.{mnemonic}(");
            if let Some(token) = token {
                let _ = write!(text, "{token:#010x}");
            }
            for slot in first..before {
                if token.is_some() || slot != first {
                    text.push_str(", ");
                }
                let _ = write!(text, "s{slot}");
            }
            text.push(')');
            if let Some(ty_token) = node.constrained_type {
                let ty = names
                    .and_then(|input| input.resolve_type_name(ty_token))
                    .unwrap_or_else(|| format!("{ty_token:#010x}"));
                let safe_ty = sanitize_comment_fragment(&ty);
                let _ = write!(text, " /* constrained. {safe_ty} */");
            }
            text
        }
        Effect::Pop => format!("discard s{after}"),
        Effect::Unary => format!(
            "s{after_minus_one} = cil.{mnemonic}(s{after_minus_one})",
            after_minus_one = after - 1
        ),
        Effect::Binary => format!(
            "s{left} = cil.{mnemonic}(s{left}, s{right})",
            left = after - 1,
            right = after
        ),
        Effect::Branch(count) => {
            let target = instruction.branch_target_il_offset.unwrap_or_default();
            match count {
                0 => format!("goto IL_{target:04x}"),
                1 => format!(
                    "if cil.{mnemonic}(s{after}) goto IL_{target:04x} else goto IL_{next:04x}"
                ),
                _ => format!(
                    "if cil.{mnemonic}(s{after}, s{}) goto IL_{target:04x} else goto IL_{next:04x}",
                    after + 1
                ),
            }
        }
        Effect::Leave => {
            let target = instruction.branch_target_il_offset.unwrap_or_default();
            format!("leave IL_{target:04x}")
        }
        Effect::EndFinally => "endfinally".into(),
        Effect::EndFilter => format!("endfilter(s{})", before - 1),
        Effect::Rethrow => "rethrow".into(),
        Effect::Constrained(token) => {
            let ty = names
                .and_then(|input| input.resolve_type_name(token))
                .unwrap_or_else(|| format!("{token:#010x}"));
            let safe_ty = sanitize_comment_fragment(&ty);
            format!("/* constrained. {safe_ty} */")
        }
        Effect::Switch => {
            let mut text = format!("switch cil.switch(s{after}) {{ ");
            for (index, target) in switch_targets(bytes, next).enumerate() {
                let _ = write!(text, "{index}: goto IL_{target:04x}, ");
            }
            let _ = write!(text, "default: goto IL_{next:04x} }}");
            text
        }
        Effect::Return(0) => "return".into(),
        Effect::Return(_) => format!("return s{after}"),
        Effect::Throw => format!("cil.throw(s{})", before - 1),
        Effect::Opaque(_) | Effect::Invalid(_) => unreachable!(),
    }
}

fn push_slot_args(text: &mut String, first: usize, before: usize) {
    for slot in first..before {
        if slot != first {
            text.push_str(", ");
        }
        let _ = write!(text, "s{slot}");
    }
}

/// Break any `/*` or `*/` sequences before interpolating untrusted metadata
/// names inside a C-style block comment.
fn sanitize_comment_fragment(text: &str) -> std::borrow::Cow<'_, str> {
    if !text.contains("/*") && !text.contains("*/") {
        return std::borrow::Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(text.len() + 4);
    let mut previous = '\0';
    for ch in text.chars() {
        if (previous == '*' && ch == '/') || (previous == '/' && ch == '*') {
            out.push(' ');
        }
        out.push(ch);
        previous = ch;
    }
    std::borrow::Cow::Owned(out)
}

#[allow(clippy::too_many_arguments)]
fn render_named_intrinsic(
    opcode: u16,
    mnemonic: &str,
    token: u32,
    first: usize,
    before: usize,
    pushes: usize,
    constrained_type: Option<u32>,
    input: &PseudocodeInput<'_>,
) -> Option<String> {
    let mut text = if pushes == 0 {
        String::new()
    } else {
        format!("s{first} = ")
    };
    match opcode {
        // call, callvirt (with optional constrained.<T> prefix)
        0x28 | 0x6f => {
            let callee = input.resolve_method_name(token)?;
            let _ = write!(text, "{callee}(");
            push_slot_args(&mut text, first, before);
            text.push(')');
            if let Some(ty_token) = constrained_type {
                let ty = input
                    .resolve_type_name(ty_token)
                    .unwrap_or_else(|| format!("{ty_token:#010x}"));
                let safe_ty = sanitize_comment_fragment(&ty);
                let _ = write!(text, " /* constrained. {safe_ty} */");
            }
            Some(text)
        }
        // ldftn
        0xfe06 => {
            let callee = input.resolve_method_name(token)?;
            let _ = write!(text, "&{callee}");
            Some(text)
        }
        // ldvirtftn
        0xfe07 => {
            let callee = input.resolve_method_name(token)?;
            let _ = write!(text, "cil.ldvirtftn(s{first}, {callee})");
            Some(text)
        }
        // newobj
        0x73 => {
            let callee = input.resolve_method_name(token)?;
            let ty = callee.strip_suffix("..ctor").unwrap_or(&callee);
            let _ = write!(text, "new {ty}(");
            push_slot_args(&mut text, first, before);
            text.push(')');
            Some(text)
        }
        // ldstr
        0x72 => {
            let literal = input.resolve_user_string(token)?;
            text.push_str(&literal);
            Some(text)
        }
        // ldfld
        0x7b => {
            let (owner, field) = input.resolve_field_name(token)?;
            match owner {
                Some(owner) => {
                    let owner = sanitize_comment_fragment(&owner);
                    let _ = write!(text, "s{first}.{field} /* {owner} */");
                }
                None => {
                    let _ = write!(text, "s{first}.{field}");
                }
            }
            Some(text)
        }
        // ldflda
        0x7c => {
            let (owner, field) = input.resolve_field_name(token)?;
            match owner {
                Some(owner) => {
                    let owner = sanitize_comment_fragment(&owner);
                    let _ = write!(text, "&s{first}.{field} /* {owner} */");
                }
                None => {
                    let _ = write!(text, "&s{first}.{field}");
                }
            }
            Some(text)
        }
        // stfld
        0x7d => {
            let (owner, field) = input.resolve_field_name(token)?;
            let value = first + 1;
            match owner {
                Some(owner) => {
                    let owner = sanitize_comment_fragment(&owner);
                    let _ = write!(text, "s{first}.{field} = s{value} /* {owner} */");
                }
                None => {
                    let _ = write!(text, "s{first}.{field} = s{value}");
                }
            }
            Some(text)
        }
        // ldsfld
        0x7e => {
            let (owner, field) = input.resolve_field_name(token)?;
            match owner {
                Some(owner) => {
                    let _ = write!(text, "{owner}.{field}");
                }
                None => text.push_str(&field),
            }
            Some(text)
        }
        // ldsflda
        0x7f => {
            let (owner, field) = input.resolve_field_name(token)?;
            match owner {
                Some(owner) => {
                    let _ = write!(text, "&{owner}.{field}");
                }
                None => {
                    let _ = write!(text, "&{field}");
                }
            }
            Some(text)
        }
        // stsfld
        0x80 => {
            let (owner, field) = input.resolve_field_name(token)?;
            match owner {
                Some(owner) => {
                    let _ = write!(text, "{owner}.{field} = s{first}");
                }
                None => {
                    let _ = write!(text, "{field} = s{first}");
                }
            }
            Some(text)
        }
        // ldtoken
        0xd0 => {
            let resolved = input.resolve_runtime_handle(token)?;
            if matches!(token >> 24, 1 | 2 | 27) {
                let _ = write!(text, "typeof({resolved})");
            } else {
                let _ = write!(text, "cil.ldtoken({resolved})");
            }
            Some(text)
        }
        // Type-token instructions (castclass, isinst, box, unbox, unbox.any,
        // newarr, ldelem, stelem, ldelema, ldobj, stobj, initobj, sizeof, etc.)
        _ => {
            let ty = input.resolve_type_name(token)?;
            let _ = write!(text, "cil.{mnemonic}<{ty}>(");
            push_slot_args(&mut text, first, before);
            text.push(')');
            Some(text)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn render_code(code: &[u8], arguments: usize, locals: usize, returns: usize) -> CilPseudocode {
        let body = ClrBody {
            format: "fat",
            header_size: 12,
            code_file_offset: 0x100,
            code_size: code.len(),
            max_stack: 3,
            local_signature_token: 0,
            initializes_locals: false,
            has_extra_sections: false,
            exception_regions_status: "absent",
            exception_regions_error: None,
            exception_regions: Vec::new(),
        };
        render(
            code,
            &body,
            Some(CilStackSignature {
                argument_count: arguments,
                local_count: locals,
                return_slots: returns,
            }),
            None,
            false,
            false,
        )
    }

    #[test]
    fn preserves_argument_local_and_binary_operand_order() {
        let code = [0x02, 0x0a, 0x06, 0x03, 0x59, 0x2a];
        let result = render_code(&code, 2, 1, 1);
        assert_eq!(result.status, "complete");
        assert_eq!(result.decoded_bytes, code.len());
        assert_eq!(result.lines[1].text, "IL_0001: local[0] = cil.stloc.0(s0)");
        assert_eq!(result.lines[4].text, "IL_0004: s0 = cil.sub(s0, s1)");
        assert_eq!(result.lines[4].stack_before, Some(2));
        assert_eq!(result.lines[4].stack_after, Some(1));
        assert_eq!(result.lines[4].file_offset, 0x104);
        assert_eq!(result.lines[4].bytes_hex, "59");
    }

    #[test]
    fn preserves_nonempty_join_and_loop_slots() {
        // Both branches place a different value in s0 before joining at IL_0008.
        let join = render_code(&[0x02, 0x2c, 3, 0x17, 0x2b, 2, 0x18, 0x00, 0x2a], 1, 0, 1);
        assert_eq!(join.status, "complete", "{:?}", join.diagnostics);
        assert_eq!(join.lines.last().unwrap().text, "IL_0008: return s0");

        // Keep the result in s0 and consume only the duplicate at the loop branch.
        let loop_result = render_code(&[0x02, 0x17, 0x59, 0x25, 0x2d, 0xfb, 0x2a], 1, 0, 1);
        assert_eq!(
            loop_result.status, "complete",
            "{:?}",
            loop_result.diagnostics
        );
        assert_eq!(loop_result.lines[1].stack_before, Some(1));
        assert_eq!(loop_result.lines[4].stack_after, Some(1));
        assert!(
            loop_result.lines[4]
                .text
                .contains("cil.brtrue.s(s1) goto IL_0001")
        );
    }

    #[test]
    fn switches_from_instruction_end_with_default_successor() {
        let code = [
            0x02, 0x45, 2, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 0x2a, 0x2a, 0x2a,
        ];
        let result = render_code(&code, 1, 0, 0);
        assert_eq!(result.status, "complete", "{:?}", result.diagnostics);
        assert_eq!(
            result.lines[1].text,
            "IL_0001: switch cil.switch(s0) { 0: goto IL_000f, 1: goto IL_0010, default: goto IL_000e }"
        );
        assert!(
            result.lines[2..]
                .iter()
                .all(|line| line.stack_before == Some(0))
        );
    }

    #[test]
    fn diagnostics_past_the_cap_are_not_formatted() {
        // Every call without a signature is opaque and diagnosed; only the
        // first MAX_DIAGNOSTICS are kept, so only those are formatted.
        let calls = 2_000;
        let mut code = Vec::new();
        for _ in 0..calls {
            code.extend([0x28, 1, 0, 0, 6]);
        }
        code.push(0x2a);
        FORMATTED.with(|count| count.set(0));
        let result = render_code(&code, 0, 0, 0);
        let formatted = FORMATTED.with(|count| count.get());
        eprintln!("cil formatted: {formatted}");
        assert_eq!(result.status, "partial", "{:?}", result.diagnostics);
        assert_eq!(result.diagnostics.len(), MAX_DIAGNOSTICS);
        assert!(
            formatted <= 2 * MAX_DIAGNOSTICS as u64,
            "{formatted} diagnostics formatted for {calls} opaque calls"
        );
    }

    #[test]
    fn opaque_call_clears_depth_through_a_join() {
        let code = [0x02, 0x2c, 5, 0x28, 1, 0, 0, 6, 0x2a];
        let result = render_code(&code, 1, 0, 0);
        assert_eq!(result.status, "partial");
        assert_eq!(result.lines[2].stack_before, Some(0));
        assert_eq!(result.lines[2].stack_after, None);
        assert_eq!(result.lines[2].bytes_hex, "2801000006");
        assert_eq!(
            result.diagnostics,
            ["IL_0003: call: opcode semantics unsupported"]
        );
        assert_eq!(
            result.lines[2].text,
            "IL_0003: opaque cil.call(0x6000001) /* opcode semantics unsupported */"
        );
        assert_eq!(result.lines[3].stack_before, None);
        assert_eq!(result.lines[3].stack_after, None);
    }

    #[test]
    fn call_shapes_keep_receiver_and_argument_order() {
        for (bytes, signature, before, after, expected) in [
            (
                [0x28, 1, 0, 0, 6],
                CilCallSignature {
                    parameter_count: 2,
                    has_this: false,
                    return_slots: 0,
                    constructor: false,
                },
                3,
                1,
                "cil.call(0x06000001, s1, s2)",
            ),
            (
                [0x6f, 1, 0, 0, 6],
                CilCallSignature {
                    parameter_count: 1,
                    has_this: true,
                    return_slots: 1,
                    constructor: false,
                },
                3,
                2,
                "s1 = cil.callvirt(0x06000001, s1, s2)",
            ),
            (
                [0x73, 1, 0, 0, 6],
                CilCallSignature {
                    parameter_count: 2,
                    has_this: true,
                    return_slots: 0,
                    constructor: true,
                },
                2,
                1,
                "s0 = cil.newobj(0x06000001, s0, s1)",
            ),
        ] {
            let instruction = decode_instruction(&bytes, 0, 0).unwrap();
            let effect = classify_call(instruction.opcode, 0x06000001, signature);
            assert!(
                matches!(effect.apply(Depth::Known(before), 3), (Depth::Known(depth), None) if depth == after)
            );
            let node = Node {
                instruction,
                effect,
                successors: Vec::new(),
                constrained_type: None,
            };
            assert_eq!(
                render_effect(&node, &bytes, before, after, false, None),
                expected
            );
        }
    }

    #[test]
    fn rejects_invalid_and_excessive_call_shapes() {
        let static_void = || CilCallSignature {
            parameter_count: 0,
            has_this: false,
            return_slots: 0,
            constructor: false,
        };
        assert!(matches!(
            classify_call(0x6f, 1, static_void()),
            Effect::Invalid(_)
        ));
        assert!(matches!(
            classify_call(0x73, 1, static_void()),
            Effect::Invalid(_)
        ));
        let constructor = CilCallSignature {
            has_this: true,
            constructor: true,
            ..static_void()
        };
        assert!(matches!(
            classify_call(0x6f, 1, constructor),
            Effect::Invalid(_)
        ));
        let nonvoid_constructor = CilCallSignature {
            has_this: true,
            return_slots: 1,
            constructor: true,
            ..static_void()
        };
        assert!(matches!(
            classify_call(0x73, 1, nonvoid_constructor),
            Effect::Invalid(_)
        ));
        let oversized = CilCallSignature {
            parameter_count: MAX_CALL_OPERANDS,
            has_this: true,
            ..static_void()
        };
        assert!(matches!(
            classify_call(0x28, 1, oversized),
            Effect::Opaque(_)
        ));
    }

    #[test]
    fn rejects_invalid_stack_and_interior_targets() {
        let failed_join = render_code(&[0x02, 0x2c, 1, 0x17, 0x2a], 1, 0, 0);
        assert_eq!(failed_join.status, "failed");
        assert!(
            failed_join
                .diagnostics
                .iter()
                .any(|message| message.contains("conflicting"))
        );
        assert_eq!(failed_join.lines.last().unwrap().stack_before, None);

        let invalid_target = render_code(&[0x2b, 0xff], 0, 0, 0);
        assert_eq!(invalid_target.status, "failed");
        assert!(
            invalid_target
                .diagnostics
                .iter()
                .any(|message| message.contains("invalid branch target"))
        );
    }

    #[test]
    fn comment_sanitizer_breaks_nested_and_closing_sequences() {
        for sample in ["a*/b", "a/*b", "*/*", "/*/", "**//", "/*/*/*/"] {
            let safe = sanitize_comment_fragment(sample);
            assert!(!safe.contains("/*"), "{sample} -> {safe}");
            assert!(!safe.contains("*/"), "{sample} -> {safe}");
        }
        assert_eq!(sanitize_comment_fragment("System.String"), "System.String");
    }

    #[test]
    fn v4_handles_try_catch_finally_leave_endfinally_rethrow_and_preserves_v3() {
        // IL layout:
        //   0x00: 0x00       nop             (try start)
        //   0x01: 0xde 0x05  leave.s IL_0008 (try end = 0x03)
        //   0x03: 0x26       pop             (catch handler start, stack=1 -> 0)
        //   0x04: 0xfe 0x1a  rethrow         (catch handler end = 0x06)
        //   0x06: 0x00       nop             (finally handler start, stack=0)
        //   0x07: 0xdc       endfinally      (finally handler end = 0x08)
        //   0x08: 0x2a       ret
        let code = [0x00, 0xde, 0x05, 0x26, 0xfe, 0x1a, 0x00, 0xdc, 0x2a];
        let body = ClrBody {
            format: "fat",
            header_size: 12,
            code_file_offset: 0x100,
            code_size: code.len(),
            max_stack: 2,
            local_signature_token: 0,
            initializes_locals: false,
            has_extra_sections: true,
            exception_regions_status: "complete",
            exception_regions_error: None,
            exception_regions: vec![
                crate::clr::ClrExceptionRegion {
                    section_file_offset: 0x120,
                    file_offset: 0x124,
                    size: 12,
                    kind: "catch",
                    flags: 0,
                    try_il_offset: 0,
                    try_length: 3,
                    handler_il_offset: 3,
                    handler_length: 3,
                    catch_type_token: Some(0x0100_0001),
                    filter_il_offset: None,
                },
                crate::clr::ClrExceptionRegion {
                    section_file_offset: 0x120,
                    file_offset: 0x130,
                    size: 12,
                    kind: "finally",
                    flags: 2,
                    try_il_offset: 0,
                    try_length: 6,
                    handler_il_offset: 6,
                    handler_length: 2,
                    catch_type_token: None,
                    filter_il_offset: None,
                },
            ],
        };
        let sig = Some(CilStackSignature {
            argument_count: 0,
            local_count: 0,
            return_slots: 0,
        });

        // V4 resolves try/catch/finally completely with exact stack depths.
        let v4 = render(&code, &body, sig, None, true, true);
        assert_eq!(v4.status, "complete", "{:?}", v4.diagnostics);
        assert!(v4.diagnostics.is_empty(), "{:?}", v4.diagnostics);
        assert!(
            v4.lines[0].text.contains("/* try { */"),
            "{}",
            v4.lines[0].text
        );
        assert!(
            v4.lines[1].text.ends_with("leave IL_0008"),
            "{}",
            v4.lines[1].text
        );
        assert_eq!(v4.lines[1].stack_after, Some(0));
        assert!(
            v4.lines[2].text.contains("/* catch (0x01000001) { */"),
            "{}",
            v4.lines[2].text
        );
        assert_eq!(v4.lines[2].stack_before, Some(1));
        assert_eq!(v4.lines[2].stack_after, Some(0));
        assert!(
            v4.lines[3].text.ends_with("rethrow"),
            "{}",
            v4.lines[3].text
        );
        assert!(
            v4.lines[4].text.contains("/* finally { */"),
            "{}",
            v4.lines[4].text
        );
        assert_eq!(v4.lines[4].stack_before, Some(0));
        assert!(
            v4.lines[5].text.ends_with("endfinally"),
            "{}",
            v4.lines[5].text
        );
        assert!(v4.lines[6].text.ends_with("return"), "{}", v4.lines[6].text);
        assert_eq!(v4.lines[6].stack_before, Some(0));

        // V3 keeps archived behavior (partial with unsupported EH diagnostic).
        let v3 = render(&code, &body, sig, None, true, false);
        assert_eq!(v3.status, "partial");
        assert!(
            v3.diagnostics
                .iter()
                .any(|d| d.contains("extra method sections or exception handling are unsupported"))
        );
    }

    #[test]
    fn hostile_misaligned_and_failed_exception_regions_degrade_cleanly() {
        // Handler offset 2 lands in the middle of `leave.s` (bytes 1..3).
        let code = [0x00, 0xde, 0x00, 0x2a];
        let sig = Some(CilStackSignature {
            argument_count: 0,
            local_count: 0,
            return_slots: 0,
        });
        let misaligned = ClrBody {
            format: "fat",
            header_size: 12,
            code_file_offset: 0x100,
            code_size: code.len(),
            max_stack: 2,
            local_signature_token: 0,
            initializes_locals: false,
            has_extra_sections: true,
            exception_regions_status: "complete",
            exception_regions_error: None,
            exception_regions: vec![crate::clr::ClrExceptionRegion {
                section_file_offset: 0x120,
                file_offset: 0x124,
                size: 12,
                kind: "finally",
                flags: 2,
                try_il_offset: 0,
                try_length: 2,
                handler_il_offset: 2,
                handler_length: 2,
                catch_type_token: None,
                filter_il_offset: None,
            }],
        };
        let res_misaligned = render(&code, &misaligned, sig, None, true, true);
        assert_eq!(res_misaligned.status, "failed");
        assert!(
            res_misaligned
                .diagnostics
                .iter()
                .any(|d| d.contains("does not align with instruction boundaries")),
            "{:?}",
            res_misaligned.diagnostics
        );

        // Failed/truncated EH section degrades to partial instead of complete.
        let failed_eh = ClrBody {
            exception_regions_status: "failed",
            exception_regions_error: Some("truncated exception section".into()),
            exception_regions: Vec::new(),
            ..misaligned
        };
        let res_failed = render(&code, &failed_eh, sig, None, true, true);
        assert_eq!(res_failed.status, "partial");

        let make_body = |code_size: usize,
                         status: &'static str,
                         err: Option<String>,
                         regions: Vec<crate::clr::ClrExceptionRegion>| {
            ClrBody {
                format: "fat",
                header_size: 12,
                code_file_offset: 0x100,
                code_size,
                max_stack: 2,
                local_signature_token: 0,
                initializes_locals: false,
                has_extra_sections: true,
                exception_regions_status: status,
                exception_regions_error: err,
                exception_regions: regions,
            }
        };

        // Partial EH table with non-empty clauses must NOT emit EH annotations.
        let partial_eh = make_body(
            code.len(),
            "partial",
            Some("truncated".into()),
            vec![crate::clr::ClrExceptionRegion {
                section_file_offset: 0x120,
                file_offset: 0x124,
                size: 12,
                kind: "finally",
                flags: 2,
                try_il_offset: 0,
                try_length: 1,
                handler_il_offset: 3,
                handler_length: 1,
                catch_type_token: None,
                filter_il_offset: None,
            }],
        );
        let res_partial = render(&code, &partial_eh, sig, None, true, true);
        assert_eq!(res_partial.status, "partial");
        assert!(
            res_partial
                .lines
                .iter()
                .all(|l| !l.text.contains("/* try { */") && !l.text.contains("/* finally { */")),
            "{:?}",
            res_partial.lines
        );

        // Filter targeting inside a prefix sequence (`volatile.` at offset 0, `nop` at offset 2)
        // must fail cleanly with a diagnostic.
        let prefix_code = [0xfe, 0x13, 0x00, 0x2a];
        let filter_prefix = make_body(
            prefix_code.len(),
            "complete",
            None,
            vec![crate::clr::ClrExceptionRegion {
                section_file_offset: 0x120,
                file_offset: 0x124,
                size: 12,
                kind: "filter",
                flags: 1,
                try_il_offset: 0,
                try_length: 2,
                handler_il_offset: 3,
                handler_length: 1,
                catch_type_token: None,
                filter_il_offset: Some(2),
            }],
        );
        let res_filter = render(&prefix_code, &filter_prefix, sig, None, true, true);
        assert_eq!(res_filter.status, "failed");
        assert!(
            res_filter
                .diagnostics
                .iter()
                .any(|d| d.contains("enters a prefix sequence")),
            "{:?}",
            res_filter.diagnostics
        );

        // 40 overlapping catch clauses at the same offset must cap annotations <= 512 bytes
        // (well below MAX_ROW_BYTES = 8192).
        let overlap_code = [0x00, 0x26, 0x2a];
        let many_catches = make_body(
            overlap_code.len(),
            "complete",
            None,
            (0..40u32)
                .map(|i| crate::clr::ClrExceptionRegion {
                    section_file_offset: 0x120,
                    file_offset: 0x124 + (i as usize) * 12,
                    size: 12,
                    kind: "catch",
                    flags: 0,
                    try_il_offset: 0,
                    try_length: 1,
                    handler_il_offset: 1,
                    handler_length: 2,
                    catch_type_token: Some(0x0100_0001 + i),
                    filter_il_offset: None,
                })
                .collect(),
        );
        let res_many = render(&overlap_code, &many_catches, sig, None, true, true);
        let handler_line = &res_many.lines[1].text;
        assert!(
            handler_line.len() < 700,
            "overlapping EH annotations grew unbounded: {} bytes: {handler_line}",
            handler_line.len()
        );
        assert!(
            handler_line.contains("/* ... */"),
            "expected truncation marker in bounded EH annotations: {handler_line}"
        );

        // localloc with resolve_names=true renders `stackalloc(...)` even without metadata input.
        let localloc_code = [0x17, 0xfe, 0x0f, 0x2a]; // ldc.i4.1; localloc; ret
        let localloc_body = make_body(localloc_code.len(), "absent", None, vec![]);
        let res_localloc = render(&localloc_code, &localloc_body, sig, None, true, true);
        assert!(
            res_localloc
                .lines
                .iter()
                .any(|l| l.text.contains("stackalloc(s0)")),
            "{:?}",
            res_localloc.lines
        );
    }
}
