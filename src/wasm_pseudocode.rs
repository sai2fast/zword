use std::fmt::Write;

use anyhow::{Context, Result};
use wasmparser::{BlockType, FuncType, MemArg, MemArgTarget, Operator, WasmModuleResources};

const MAX_NESTING: usize = 4096;
const MAX_TABLE_TARGETS: u32 = 64;
// Relative depths are at most four digits under MAX_NESTING, so even a
// chunk full of these tables fits the pack's existing byte bound.
const MAX_WIDE_TABLE_TARGETS: u32 = 512;
const MAX_FOLDED_EXPR_BYTES: usize = 72;
const MAX_FOLDED_EXPR_DEPTH: u8 = 5;
const MAX_PENDING_FOLDED_EXPRS: usize = 32;
const MAX_INLINE_LIST_ITEMS: usize = 32;
const MAX_INLINE_LIST_BYTES: usize = 2048;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Profile {
    V1,
    V2,
    V3,
    V4,
}

impl Profile {
    pub(crate) const CURRENT: Self = Self::V4;

    pub(crate) fn plan_name(self) -> &'static str {
        match self {
            Self::V1 => "wasm_pseudocode-v1",
            Self::V2 => "wasm_pseudocode-v2",
            Self::V3 => "wasm_pseudocode-v3",
            Self::V4 => "wasm_pseudocode-v4",
        }
    }

    pub(crate) fn from_plan(name: &str) -> Option<Self> {
        match name {
            "wasm_pseudocode-v1" => Some(Self::V1),
            "wasm_pseudocode-v2" => Some(Self::V2),
            "wasm_pseudocode-v3" => Some(Self::V3),
            "wasm_pseudocode-v4" => Some(Self::V4),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Function,
    Block,
    Loop,
    If,
}

struct Frame {
    kind: Kind,
    index: usize,
    base_depth: usize,
    params: usize,
    results: usize,
    param_vars: Vec<String>,
    result_vars: Vec<String>,
    has_else: bool,
    unreachable: bool,
}

impl Frame {
    fn label(&self) -> String {
        match self.kind {
            Kind::Function => "F".to_owned(),
            _ => format!("L{}", self.index),
        }
    }

    fn branch_vars(&self) -> &[String] {
        match self.kind {
            Kind::Loop => &self.param_vars,
            Kind::Block | Kind::If => &self.result_vars,
            Kind::Function => &[],
        }
    }
}

#[derive(Clone, Copy, Default)]
struct VarMask {
    low: u64,
    any_high: bool,
}

impl VarMask {
    fn single(index: u32) -> Self {
        if index < 64 {
            Self {
                low: 1u64 << index,
                any_high: false,
            }
        } else {
            Self {
                low: 0,
                any_high: true,
            }
        }
    }

    fn is_empty(self) -> bool {
        self.low == 0 && !self.any_high
    }

    fn contains(self, index: u32) -> bool {
        if index < 64 {
            (self.low & (1u64 << index)) != 0
        } else {
            self.any_high
        }
    }

    fn union(self, other: Self) -> Self {
        Self {
            low: self.low | other.low,
            any_high: self.any_high | other.any_high,
        }
    }
}

#[derive(Clone)]
struct FoldedExpr {
    text: String,
    reads_locals: VarMask,
    reads_globals: VarMask,
    depth: u8,
}

impl FoldedExpr {
    fn pure(text: String, depth: u8) -> Self {
        Self {
            text,
            reads_locals: VarMask::default(),
            reads_globals: VarMask::default(),
            depth,
        }
    }

    fn temp(name: String) -> Self {
        Self {
            text: name,
            reads_locals: VarMask::default(),
            reads_globals: VarMask::default(),
            depth: 0,
        }
    }
}

/// This models the same operand stack at a finer granularity than the rendered
/// statements. Each control frame records its identity while the validator
/// supplies arities and confirms nesting before any line is emitted.
pub(crate) struct Control {
    frames: Vec<Frame>,
    results: usize,
    opaque_control: bool,
    profile: Profile,
    exprs: Vec<FoldedExpr>,
    next_temp: usize,
}

impl Control {
    pub(crate) fn new(
        resources: &impl WasmModuleResources,
        index: u32,
        profile: Profile,
    ) -> Result<Self> {
        let results = function_type(resources, index)?.results().len();
        Ok(Self {
            frames: vec![Frame {
                kind: Kind::Function,
                index: 0,
                base_depth: 0,
                params: 0,
                results,
                param_vars: Vec::new(),
                result_vars: Vec::new(),
                has_else: false,
                unreachable: false,
            }],
            results,
            opaque_control: false,
            profile,
            exprs: Vec::new(),
            next_temp: 0,
        })
    }

    pub(crate) fn render(
        &mut self,
        op: &Operator<'_>,
        index: usize,
        resources: &impl WasmModuleResources,
        before: usize,
        after: usize,
    ) -> Result<(usize, Option<String>)> {
        if self.opaque_control || self.frames.len() != before {
            self.opaque_control = true;
            return Ok((0, None));
        }
        if self.profile == Profile::V4 {
            return self.render_folded(op, index, resources, before, after);
        }
        let mut indent = before.saturating_sub(1);
        let text = match op {
            Operator::Block { blockty } | Operator::Loop { blockty } | Operator::If { blockty } => {
                if before >= MAX_NESTING {
                    self.opaque_control = true;
                    return Ok((indent, None));
                }
                let (params, results) = block_arity(*blockty, resources)?;
                let (kind, name, condition) = match op {
                    Operator::Loop { .. } => (Kind::Loop, "loop", ""),
                    Operator::If { .. } => (Kind::If, "if", ", pop()"),
                    _ => (Kind::Block, "block", ""),
                };
                self.frames.push(Frame {
                    kind,
                    index,
                    base_depth: 0,
                    params,
                    results,
                    param_vars: Vec::new(),
                    result_vars: Vec::new(),
                    has_else: false,
                    unreachable: false,
                });
                Some(format!(
                    "{name} L{index}({params}, {results}{condition}) {{"
                ))
            }
            Operator::Else => {
                indent = indent.saturating_sub(1);
                Some("} else {".to_owned())
            }
            Operator::End => {
                self.frames.pop();
                if self.frames.is_empty() {
                    Some(self.return_values())
                } else {
                    indent = indent.saturating_sub(1);
                    Some("}".to_owned())
                }
            }
            Operator::Br { relative_depth } => Some(self.transfer(*relative_depth)?),
            Operator::BrIf { relative_depth } => {
                Some(format!("if (pop()) {}", self.transfer(*relative_depth)?))
            }
            Operator::BrTable { targets } if targets.len() <= MAX_TABLE_TARGETS => {
                let labels = targets
                    .targets()
                    .map(|depth| Ok(self.target(depth?)?.label()))
                    .collect::<Result<Vec<_>>>()?;
                let default = self.target(targets.default())?.label();
                Some(format!(
                    "branch_table(pop(), [{}], {default});",
                    labels.join(", ")
                ))
            }
            Operator::BrTable { targets }
                if self.profile == Profile::V3 && targets.len() <= MAX_WIDE_TABLE_TARGETS =>
            {
                let mut text = String::with_capacity(targets.len() as usize * 6 + 40);
                text.push_str("branch_table_depths(pop(), [");
                for (index, depth) in targets.targets().enumerate() {
                    if index != 0 {
                        text.push_str(", ");
                    }
                    write!(text, "{}", depth?)?;
                }
                write!(text, "], {});", targets.default())?;
                Some(text)
            }
            Operator::Return => Some(self.return_values()),
            Operator::Call { function_index } | Operator::ReturnCall { function_index } => {
                let ty = function_type(resources, *function_index)?;
                let name = if matches!(op, Operator::ReturnCall { .. }) {
                    "return_call"
                } else {
                    "call"
                };
                Some(format!(
                    "{name}(f_{function_index}, {}, {});",
                    ty.params().len(),
                    ty.results().len()
                ))
            }
            Operator::CallIndirect {
                type_index,
                table_index,
            }
            | Operator::ReturnCallIndirect {
                type_index,
                table_index,
            } => {
                let ty = indexed_type(resources, *type_index)?;
                let name = if matches!(op, Operator::ReturnCallIndirect { .. }) {
                    "return_call_indirect"
                } else {
                    "call_indirect"
                };
                Some(format!(
                    "{name}(table[{table_index}], {type_index}, {}, {});",
                    ty.params().len(),
                    ty.results().len()
                ))
            }
            Operator::MemoryCopy { dst_mem, src_mem } if self.profile == Profile::V3 => {
                // The intrinsic checks both ranges before copying and supports overlap.
                Some(format!(
                    "memory_copy(memory[{dst_mem}], memory[{src_mem}], top(2), top(1), top(0)); pop_n(3);"
                ))
            }
            Operator::MemoryFill { mem } if self.profile == Profile::V3 => Some(format!(
                "memory_fill(memory[{mem}], top(2), top(1), top(0)); pop_n(3);"
            )),
            Operator::Unreachable => Some("trap();".to_owned()),
            _ => crate::wasm_scalar::render(op).or_else(|| match self.profile {
                Profile::V1 => None,
                Profile::V2 | Profile::V3 | Profile::V4 => crate::wasm_scalar::render_float(op),
            }),
        };
        if self.frames.len() != after {
            self.opaque_control = true;
            return Ok((indent, None));
        }
        Ok((indent, text))
    }

    fn alloc_temp(&mut self) -> String {
        let id = self.next_temp;
        self.next_temp += 1;
        format!("v{id}")
    }

    fn current_base(&self) -> usize {
        self.frames.last().map_or(0, |frame| frame.base_depth)
    }

    fn pop_expr(&mut self) -> FoldedExpr {
        let base = self.current_base();
        if self.exprs.len() > base {
            self.exprs.pop().expect("non-empty frame stack")
        } else {
            FoldedExpr::temp("pop()".to_owned())
        }
    }

    fn pop_args(&mut self, count: usize) -> Vec<String> {
        let mut args = vec![String::new(); count];
        for slot in args.iter_mut().rev() {
            *slot = self.pop_expr().text;
        }
        args
    }

    fn peek_top_exprs(&self, count: usize) -> Vec<String> {
        let base = self.current_base();
        let available = self.exprs.len().saturating_sub(base);
        let mut vals = Vec::with_capacity(count);
        for offset in 0..count {
            let from_top = count - 1 - offset;
            if from_top < available {
                let idx = self.exprs.len() - 1 - from_top;
                vals.push(self.exprs[idx].text.clone());
            } else {
                vals.push(format!("top({from_top})"));
            }
        }
        vals
    }

    fn materialize_conflicting_local(&mut self, local_index: u32, prefix: &mut String) {
        for slot in &mut self.exprs {
            if slot.reads_locals.contains(local_index) {
                let tmp = format!("v{}", self.next_temp);
                self.next_temp += 1;
                let _ = write!(prefix, "{tmp} = {}; ", slot.text);
                *slot = FoldedExpr::temp(tmp);
            }
        }
    }

    fn materialize_conflicting_global(&mut self, global_index: u32, prefix: &mut String) {
        for slot in &mut self.exprs {
            if slot.reads_globals.contains(global_index) {
                let tmp = format!("v{}", self.next_temp);
                self.next_temp += 1;
                let _ = write!(prefix, "{tmp} = {}; ", slot.text);
                *slot = FoldedExpr::temp(tmp);
            }
        }
    }

    fn materialize_all_global_reads(&mut self, prefix: &mut String) {
        for slot in &mut self.exprs {
            if !slot.reads_globals.is_empty() {
                let tmp = format!("v{}", self.next_temp);
                self.next_temp += 1;
                let _ = write!(prefix, "{tmp} = {}; ", slot.text);
                *slot = FoldedExpr::temp(tmp);
            }
        }
    }

    fn materialize_var_reads_in_range(&mut self, start: usize, end: usize, prefix: &mut String) {
        for slot in &mut self.exprs[start..end] {
            if !slot.reads_locals.is_empty() || !slot.reads_globals.is_empty() {
                let tmp = format!("v{}", self.next_temp);
                self.next_temp += 1;
                let _ = write!(prefix, "{tmp} = {}; ", slot.text);
                *slot = FoldedExpr::temp(tmp);
            }
        }
    }

    fn push_or_materialize(&mut self, expr: FoldedExpr, pure: bool) -> String {
        if pure
            && self.exprs.len() < MAX_PENDING_FOLDED_EXPRS
            && expr.text.len() <= MAX_FOLDED_EXPR_BYTES
            && expr.depth <= MAX_FOLDED_EXPR_DEPTH
        {
            let comment = format!("// {}", expr.text);
            self.exprs.push(expr);
            comment
        } else {
            let tmp = self.alloc_temp();
            let stmt = format!("{tmp} = {};", expr.text);
            self.exprs.push(FoldedExpr::temp(tmp));
            stmt
        }
    }

    fn mark_current_unreachable(&mut self) {
        if let Some(frame) = self.frames.last_mut() {
            frame.unreachable = true;
        }
        self.exprs.truncate(self.current_base());
    }

    fn render_folded(
        &mut self,
        op: &Operator<'_>,
        index: usize,
        resources: &impl WasmModuleResources,
        before: usize,
        after: usize,
    ) -> Result<(usize, Option<String>)> {
        use Operator::*;

        let mut indent = before.saturating_sub(1);
        let text = match op {
            Nop => Some(";".to_owned()),
            Block { blockty } | Loop { blockty } | If { blockty } => {
                if before >= MAX_NESTING {
                    self.opaque_control = true;
                    return Ok((indent, None));
                }
                let (params, results) = block_arity(*blockty, resources)?;
                let cond = if matches!(op, If { .. }) {
                    Some(self.pop_expr().text)
                } else {
                    None
                };
                let param_exprs = self.pop_args(params);
                let base_depth = self.exprs.len();
                let mut prefix = String::new();
                // Materialize outer-frame local/global reads before entering a
                // structured block so mutations in any branch or loop iteration
                // cannot corrupt values already pushed on the outer stack.
                self.materialize_var_reads_in_range(0, base_depth, &mut prefix);
                let mut param_vars = Vec::with_capacity(params);
                for _ in 0..params {
                    let tmp = self.alloc_temp();
                    self.exprs.push(FoldedExpr::temp(tmp.clone()));
                    param_vars.push(tmp);
                }
                append_bounded_assignments(
                    &mut prefix,
                    &param_vars,
                    &param_exprs,
                    MAX_INLINE_LIST_ITEMS,
                    MAX_INLINE_LIST_BYTES,
                );
                let mut result_vars = Vec::with_capacity(results);
                for _ in 0..results {
                    result_vars.push(self.alloc_temp());
                }
                let kind = match op {
                    Loop { .. } => Kind::Loop,
                    If { .. } => Kind::If,
                    _ => Kind::Block,
                };
                self.frames.push(Frame {
                    kind,
                    index,
                    base_depth,
                    params,
                    results,
                    param_vars,
                    result_vars,
                    has_else: false,
                    unreachable: false,
                });
                let line = match (op, cond) {
                    (If { .. }, Some(cond)) => format!("{prefix}if ({cond}) {{ // L{index}"),
                    (Loop { .. }, _) => format!("{prefix}loop L{index} {{"),
                    _ => format!("{prefix}block L{index} {{"),
                };
                Some(line)
            }
            Else => {
                indent = indent.saturating_sub(1);
                let mut prefix = String::new();
                if let Some(frame) = self.frames.last()
                    && !frame.unreachable
                    && frame.results > 0
                {
                    let results = frame.results;
                    let result_vars = frame.result_vars.clone();
                    let vals = self.pop_args(results);
                    append_bounded_assignments(
                        &mut prefix,
                        &result_vars,
                        &vals,
                        MAX_INLINE_LIST_ITEMS,
                        MAX_INLINE_LIST_BYTES,
                    );
                }
                if let Some(frame) = self.frames.last_mut() {
                    let base = frame.base_depth;
                    let param_vars = frame.param_vars.clone();
                    frame.unreachable = false;
                    frame.has_else = true;
                    self.exprs.truncate(base);
                    for var in param_vars {
                        self.exprs.push(FoldedExpr::temp(var));
                    }
                }
                Some(format!("{prefix}}} else {{"))
            }
            End => {
                let popped = self.frames.pop().expect("validated frame");
                if self.frames.is_empty() {
                    if popped.unreachable {
                        Some("return;".to_owned())
                    } else {
                        Some(self.folded_return())
                    }
                } else {
                    indent = indent.saturating_sub(1);
                    let mut prefix = String::new();
                    if !popped.unreachable && popped.results > 0 {
                        let vals = self.pop_args_from_base(popped.base_depth, popped.results);
                        append_bounded_assignments(
                            &mut prefix,
                            &popped.result_vars,
                            &vals,
                            MAX_INLINE_LIST_ITEMS,
                            MAX_INLINE_LIST_BYTES,
                        );
                    }
                    self.exprs.truncate(popped.base_depth);
                    for var in &popped.result_vars {
                        self.exprs.push(FoldedExpr::temp(var.clone()));
                    }
                    if popped.kind == Kind::If && !popped.has_else && popped.results > 0 {
                        let mut fallback = String::new();
                        append_bounded_assignments(
                            &mut fallback,
                            &popped.result_vars,
                            &popped.param_vars,
                            MAX_INLINE_LIST_ITEMS,
                            MAX_INLINE_LIST_BYTES,
                        );
                        Some(format!("{prefix}}} else {{ {fallback}}}"))
                    } else {
                        Some(format!("{prefix}}}"))
                    }
                }
            }
            Br { relative_depth } => {
                let stmt = self.folded_branch(*relative_depth)?;
                self.mark_current_unreachable();
                Some(stmt)
            }
            BrIf { relative_depth } => {
                let cond = self.pop_expr().text;
                let stmt = self.folded_branch_if(*relative_depth, &cond)?;
                Some(stmt)
            }
            BrTable { targets } if targets.len() <= MAX_TABLE_TARGETS => {
                let selector = self.pop_expr().text;
                let mut target_depths = Vec::with_capacity(targets.len() as usize);
                let mut labels = Vec::with_capacity(targets.len() as usize);
                for depth in targets.targets() {
                    let depth = depth?;
                    target_depths.push(depth);
                    labels.push(self.target(depth)?.label());
                }
                let default_depth = targets.default();
                let default_target = self.target(default_depth)?;
                let default = default_target.label();
                let arity = match default_target.kind {
                    Kind::Function => self.results,
                    Kind::Loop => default_target.params,
                    Kind::Block | Kind::If => default_target.results,
                };
                let (prefix, vals) = if arity > 0 {
                    let vals = self.pop_args(arity);
                    let (prefix, bound_vals) =
                        self.emit_br_table_bindings(&target_depths, default_depth, &vals)?;
                    (prefix, Some(bound_vals))
                } else {
                    (String::new(), None)
                };
                self.mark_current_unreachable();
                Some(match vals {
                    Some(vals) => {
                        let vals_text = format_bounded_list(
                            &vals,
                            MAX_INLINE_LIST_ITEMS,
                            MAX_INLINE_LIST_BYTES,
                        );
                        format!(
                            "{prefix}branch_table({selector}, [{vals_text}], [{}], {default});",
                            labels.join(", ")
                        )
                    }
                    None => format!(
                        "{prefix}branch_table({selector}, [{}], {default});",
                        labels.join(", ")
                    ),
                })
            }
            BrTable { targets } if targets.len() <= MAX_WIDE_TABLE_TARGETS => {
                let selector = self.pop_expr().text;
                let default_depth = targets.default();
                let default_target = self.target(default_depth)?;
                let arity = match default_target.kind {
                    Kind::Function => self.results,
                    Kind::Loop => default_target.params,
                    Kind::Block | Kind::If => default_target.results,
                };
                let mut target_depths = Vec::with_capacity(targets.len() as usize);
                for depth in targets.targets() {
                    target_depths.push(depth?);
                }
                let prefix = if arity > 0 {
                    let vals = self.pop_args(arity);
                    self.emit_br_table_bindings(&target_depths, default_depth, &vals)?
                        .0
                } else {
                    String::new()
                };
                let mut text = String::with_capacity(prefix.len() + target_depths.len() * 6 + 48);
                text.push_str(&prefix);
                write!(text, "branch_table_depths({selector}, [")?;
                for (i, &depth) in target_depths.iter().enumerate() {
                    if i != 0 {
                        text.push_str(", ");
                    }
                    write!(text, "{depth}")?;
                }
                write!(text, "], {default_depth});")?;
                self.mark_current_unreachable();
                Some(text)
            }
            Return => {
                let stmt = self.folded_return();
                self.mark_current_unreachable();
                Some(stmt)
            }
            Unreachable => {
                self.mark_current_unreachable();
                Some("trap();".to_owned())
            }
            Call { function_index } | ReturnCall { function_index } => {
                let ty = function_type(resources, *function_index)?;
                let args = self.pop_args(ty.params().len());
                let arg_list =
                    format_bounded_list(&args, MAX_INLINE_LIST_ITEMS, MAX_INLINE_LIST_BYTES);
                let call = format!("f_{function_index}({arg_list})");
                if matches!(op, ReturnCall { .. }) {
                    self.mark_current_unreachable();
                    Some(format!("return {call};"))
                } else {
                    let mut prefix = String::new();
                    self.materialize_all_global_reads(&mut prefix);
                    let stmt = self.emit_call_results(call, ty.results().len());
                    Some(format!("{prefix}{stmt}"))
                }
            }
            CallIndirect {
                type_index,
                table_index,
            }
            | ReturnCallIndirect {
                type_index,
                table_index,
            } => {
                let ty = indexed_type(resources, *type_index)?;
                let callee = self.pop_expr().text;
                let args = self.pop_args(ty.params().len());
                let call = if args.is_empty() {
                    format!("call_indirect(table[{table_index}], {callee})")
                } else {
                    let arg_list =
                        format_bounded_list(&args, MAX_INLINE_LIST_ITEMS, MAX_INLINE_LIST_BYTES);
                    format!("call_indirect(table[{table_index}], {callee}, {arg_list})")
                };
                if matches!(op, ReturnCallIndirect { .. }) {
                    self.mark_current_unreachable();
                    Some(format!("return {call};"))
                } else {
                    let mut prefix = String::new();
                    self.materialize_all_global_reads(&mut prefix);
                    let stmt = self.emit_call_results(call, ty.results().len());
                    Some(format!("{prefix}{stmt}"))
                }
            }
            MemoryCopy { dst_mem, src_mem } => {
                let len = self.pop_expr().text;
                let src = self.pop_expr().text;
                let dst = self.pop_expr().text;
                Some(format!(
                    "memory_copy(memory[{dst_mem}], memory[{src_mem}], {dst}, {src}, {len});"
                ))
            }
            MemoryFill { mem } => {
                let len = self.pop_expr().text;
                let val = self.pop_expr().text;
                let dst = self.pop_expr().text;
                Some(format!("memory_fill(memory[{mem}], {dst}, {val}, {len});"))
            }
            MemorySize { mem } => {
                let tmp = self.alloc_temp();
                self.exprs.push(FoldedExpr::temp(tmp.clone()));
                Some(format!("{tmp} = memory_size(memory[{mem}]);"))
            }
            MemoryGrow { mem } => {
                let delta = self.pop_expr().text;
                let tmp = self.alloc_temp();
                self.exprs.push(FoldedExpr::temp(tmp.clone()));
                Some(format!("{tmp} = memory_grow(memory[{mem}], {delta});"))
            }
            I32Const { value } => {
                let lit = format_i32_const(*value);
                Some(self.push_or_materialize(FoldedExpr::pure(lit, 0), true))
            }
            I64Const { value } => {
                let lit = format_i64_const(*value);
                Some(self.push_or_materialize(FoldedExpr::pure(lit, 0), true))
            }
            F32Const { value } => {
                let lit = format!("f32_bits(0x{:08x})", value.bits());
                Some(self.push_or_materialize(FoldedExpr::pure(lit, 0), true))
            }
            F64Const { value } => {
                let lit = format!("f64_bits(0x{:016x})", value.bits());
                Some(self.push_or_materialize(FoldedExpr::pure(lit, 0), true))
            }
            LocalGet { local_index } => {
                let expr = FoldedExpr {
                    text: format!("local[{local_index}]"),
                    reads_locals: VarMask::single(*local_index),
                    reads_globals: VarMask::default(),
                    depth: 0,
                };
                Some(self.push_or_materialize(expr, true))
            }
            LocalSet { local_index } => {
                let value = self.pop_expr().text;
                let mut prefix = String::new();
                self.materialize_conflicting_local(*local_index, &mut prefix);
                Some(format!("{prefix}local[{local_index}] = {value};"))
            }
            LocalTee { local_index } => {
                let value = self.pop_expr().text;
                let mut prefix = String::new();
                self.materialize_conflicting_local(*local_index, &mut prefix);
                if self.exprs.len() < MAX_PENDING_FOLDED_EXPRS {
                    self.exprs.push(FoldedExpr {
                        text: format!("local[{local_index}]"),
                        reads_locals: VarMask::single(*local_index),
                        reads_globals: VarMask::default(),
                        depth: 0,
                    });
                    Some(format!("{prefix}local[{local_index}] = {value};"))
                } else {
                    let tmp = self.alloc_temp();
                    self.exprs.push(FoldedExpr::temp(tmp.clone()));
                    Some(format!(
                        "{prefix}local[{local_index}] = {value}; {tmp} = local[{local_index}];"
                    ))
                }
            }
            GlobalGet { global_index } => {
                let expr = FoldedExpr {
                    text: format!("global[{global_index}]"),
                    reads_locals: VarMask::default(),
                    reads_globals: VarMask::single(*global_index),
                    depth: 0,
                };
                Some(self.push_or_materialize(expr, true))
            }
            GlobalSet { global_index } => {
                let value = self.pop_expr().text;
                let mut prefix = String::new();
                self.materialize_conflicting_global(*global_index, &mut prefix);
                Some(format!("{prefix}global[{global_index}] = {value};"))
            }
            Drop => {
                let value = self.pop_expr().text;
                Some(format!("(void)({value});"))
            }
            Select | TypedSelect { .. } => {
                let cond = self.pop_expr();
                let rhs = self.pop_expr();
                let lhs = self.pop_expr();
                let depth = lhs.depth.max(rhs.depth).max(cond.depth).saturating_add(1);
                let reads_locals = lhs
                    .reads_locals
                    .union(rhs.reads_locals)
                    .union(cond.reads_locals);
                let reads_globals = lhs
                    .reads_globals
                    .union(rhs.reads_globals)
                    .union(cond.reads_globals);
                let expr = FoldedExpr {
                    text: format!("({} ? {} : {})", cond.text, lhs.text, rhs.text),
                    reads_locals,
                    reads_globals,
                    depth,
                };
                Some(self.push_or_materialize(expr, true))
            }
            _ => self.render_folded_scalar(op),
        };
        if self.frames.len() != after {
            self.opaque_control = true;
            return Ok((indent, None));
        }
        if text.is_none() {
            self.exprs.truncate(self.current_base());
        }
        Ok((indent, text))
    }

    fn emit_call_results(&mut self, call: String, result_count: usize) -> String {
        match result_count {
            0 => format!("{call};"),
            1 => {
                let tmp = self.alloc_temp();
                self.exprs.push(FoldedExpr::temp(tmp.clone()));
                format!("{tmp} = {call};")
            }
            count => {
                let mut names = Vec::with_capacity(count);
                for _ in 0..count {
                    let tmp = self.alloc_temp();
                    self.exprs.push(FoldedExpr::temp(tmp.clone()));
                    names.push(tmp);
                }
                let list =
                    format_bounded_list(&names, MAX_INLINE_LIST_ITEMS, MAX_INLINE_LIST_BYTES);
                format!("({list}) = {call};")
            }
        }
    }

    fn pop_args_from_base(&mut self, base: usize, count: usize) -> Vec<String> {
        let mut args = vec![String::new(); count];
        for slot in args.iter_mut().rev() {
            if self.exprs.len() > base {
                *slot = self.exprs.pop().expect("non-empty frame stack").text;
            } else {
                *slot = "pop()".to_owned();
            }
        }
        args
    }

    fn emit_br_table_bindings(
        &mut self,
        target_depths: &[u32],
        default_depth: u32,
        vals: &[String],
    ) -> Result<(String, Vec<String>)> {
        // Collect unique branch_vars lists across all non-Function targets.
        let mut seen_depths = Vec::new();
        let mut unique_vars: Vec<(Kind, Vec<String>)> = Vec::new();
        for &depth in target_depths.iter().chain(std::iter::once(&default_depth)) {
            if seen_depths.contains(&depth) {
                continue;
            }
            seen_depths.push(depth);
            let target = self.target(depth)?;
            let vars = target.branch_vars();
            if !vars.is_empty() {
                unique_vars.push((target.kind, vars.to_vec()));
            }
        }
        if unique_vars.is_empty() {
            return Ok((String::new(), vals.to_vec()));
        }
        let mut prefix = String::new();
        // When multiple targets receive the same values, or a multi-param loop
        // updates its own parameters, evaluate each value into a fresh temp
        // once so parallel updates never clobber an earlier parameter.
        let need_temps = unique_vars.len() > 1
            || unique_vars
                .iter()
                .any(|(kind, vars)| *kind == Kind::Loop && vars.len() > 1);
        let bound_vals: Vec<String> = if need_temps {
            let mut temps = Vec::with_capacity(vals.len());
            for _ in 0..vals.len() {
                temps.push(self.alloc_temp());
            }
            let shown = append_bounded_assignments(
                &mut prefix,
                &temps,
                vals,
                MAX_INLINE_LIST_ITEMS,
                MAX_INLINE_LIST_BYTES / 2,
            );
            temps.truncate(shown);
            temps
        } else {
            vals.to_vec()
        };
        for (_, vars) in &unique_vars {
            if prefix.len() >= MAX_INLINE_LIST_BYTES {
                if !prefix.ends_with("/* ... */ ") {
                    prefix.push_str("/* ... */ ");
                }
                break;
            }
            let remaining = MAX_INLINE_LIST_BYTES.saturating_sub(prefix.len());
            let bound_len = vars.len().min(bound_vals.len());
            let shown = append_bounded_assignments(
                &mut prefix,
                &vars[..bound_len],
                &bound_vals[..bound_len],
                MAX_INLINE_LIST_ITEMS,
                remaining,
            );
            if shown == bound_len && bound_len < vars.len() {
                let omitted = vars.len() - bound_len;
                let _ = write!(prefix, "/* ... {omitted} more */ ");
            }
        }
        Ok((prefix, bound_vals))
    }

    fn folded_branch(&mut self, depth: u32) -> Result<String> {
        let target = self.target(depth)?;
        let kind = target.kind;
        let label = target.label();
        let vars = target.branch_vars().to_vec();
        Ok(match kind {
            Kind::Function => self.folded_return(),
            Kind::Loop | Kind::Block | Kind::If => {
                let vals = self.pop_args(vars.len());
                let mut stmt = String::new();
                if kind == Kind::Loop && vars.len() > 1 {
                    let mut temps = Vec::with_capacity(vars.len());
                    for _ in 0..vars.len() {
                        temps.push(self.alloc_temp());
                    }
                    let shown = append_bounded_assignments(
                        &mut stmt,
                        &temps,
                        &vals,
                        MAX_INLINE_LIST_ITEMS,
                        MAX_INLINE_LIST_BYTES / 2,
                    );
                    let shown2 = append_bounded_assignments(
                        &mut stmt,
                        &vars[..shown],
                        &temps[..shown],
                        MAX_INLINE_LIST_ITEMS,
                        MAX_INLINE_LIST_BYTES / 2,
                    );
                    if shown2 == shown && shown < vars.len() {
                        let omitted = vars.len() - shown;
                        let _ = write!(stmt, "/* ... {omitted} more */ ");
                    }
                } else {
                    append_bounded_assignments(
                        &mut stmt,
                        &vars,
                        &vals,
                        MAX_INLINE_LIST_ITEMS,
                        MAX_INLINE_LIST_BYTES,
                    );
                }
                if kind == Kind::Loop {
                    let _ = write!(stmt, "continue_at({label});");
                } else {
                    let _ = write!(stmt, "break_to({label});");
                }
                stmt
            }
        })
    }

    fn folded_branch_if(&mut self, depth: u32, cond: &str) -> Result<String> {
        let target = self.target(depth)?;
        let kind = target.kind;
        let label = target.label();
        let vars = target.branch_vars().to_vec();
        Ok(match kind {
            Kind::Function => format!("if ({cond}) {}", self.folded_return_peek()),
            Kind::Loop | Kind::Block | Kind::If => {
                let transfer = if kind == Kind::Loop {
                    format!("continue_at({label});")
                } else {
                    format!("break_to({label});")
                };
                if vars.is_empty() {
                    format!("if ({cond}) {transfer}")
                } else {
                    let vals = self.peek_top_exprs(vars.len());
                    let mut body = String::new();
                    if kind == Kind::Loop && vars.len() > 1 {
                        let mut temps = Vec::with_capacity(vars.len());
                        for _ in 0..vars.len() {
                            temps.push(self.alloc_temp());
                        }
                        let shown = append_bounded_assignments(
                            &mut body,
                            &temps,
                            &vals,
                            MAX_INLINE_LIST_ITEMS,
                            MAX_INLINE_LIST_BYTES / 2,
                        );
                        let shown2 = append_bounded_assignments(
                            &mut body,
                            &vars[..shown],
                            &temps[..shown],
                            MAX_INLINE_LIST_ITEMS,
                            MAX_INLINE_LIST_BYTES / 2,
                        );
                        if shown2 == shown && shown < vars.len() {
                            let omitted = vars.len() - shown;
                            let _ = write!(body, "/* ... {omitted} more */ ");
                        }
                    } else {
                        append_bounded_assignments(
                            &mut body,
                            &vars,
                            &vals,
                            MAX_INLINE_LIST_ITEMS,
                            MAX_INLINE_LIST_BYTES,
                        );
                    }
                    format!("if ({cond}) {{ {body}{transfer} }}")
                }
            }
        })
    }

    fn folded_return_peek(&self) -> String {
        match self.results {
            0 => "return;".to_owned(),
            1 => {
                let val = self
                    .peek_top_exprs(1)
                    .into_iter()
                    .next()
                    .unwrap_or_else(|| "top(0)".to_owned());
                format!("return {val};")
            }
            n => {
                let vals = self.peek_top_exprs(n);
                let list = format_bounded_list(&vals, MAX_INLINE_LIST_ITEMS, MAX_INLINE_LIST_BYTES);
                format!("return ({list});")
            }
        }
    }

    fn folded_return(&mut self) -> String {
        match self.results {
            0 => "return;".to_owned(),
            1 => {
                let val = self.pop_expr().text;
                format!("return {val};")
            }
            n => {
                let vals = self.pop_args(n);
                let list = format_bounded_list(&vals, MAX_INLINE_LIST_ITEMS, MAX_INLINE_LIST_BYTES);
                format!("return ({list});")
            }
        }
    }

    fn render_folded_scalar(&mut self, op: &Operator<'_>) -> Option<String> {
        use Operator::*;
        // Memory loads (always materialized to preserve load-before-store order).
        let load_op: Option<(&str, &MemArg)> = match op {
            I32Load { memarg } => Some(("i32_load", memarg)),
            I64Load { memarg } => Some(("i64_load", memarg)),
            I32Load8S { memarg } => Some(("i32_load8_s", memarg)),
            I32Load8U { memarg } => Some(("i32_load8_u", memarg)),
            I32Load16S { memarg } => Some(("i32_load16_s", memarg)),
            I32Load16U { memarg } => Some(("i32_load16_u", memarg)),
            I64Load8S { memarg } => Some(("i64_load8_s", memarg)),
            I64Load8U { memarg } => Some(("i64_load8_u", memarg)),
            I64Load16S { memarg } => Some(("i64_load16_s", memarg)),
            I64Load16U { memarg } => Some(("i64_load16_u", memarg)),
            I64Load32S { memarg } => Some(("i64_load32_s", memarg)),
            I64Load32U { memarg } => Some(("i64_load32_u", memarg)),
            F32Load { memarg } => Some(("f32_load", memarg)),
            F64Load { memarg } => Some(("f64_load", memarg)),
            _ => None,
        };
        if let Some((name, memarg)) = load_op {
            let (mem, offset) = plain_memarg(memarg)?;
            let addr = self.pop_expr().text;
            let tmp = self.alloc_temp();
            self.exprs.push(FoldedExpr::temp(tmp.clone()));
            return Some(if offset == 0 {
                format!("{tmp} = {name}(memory[{mem}], {addr});")
            } else {
                format!("{tmp} = {name}(memory[{mem}], {addr}, 0x{offset:x});")
            });
        }
        // Memory stores.
        let store_op: Option<(&str, &MemArg)> = match op {
            I32Store { memarg } => Some(("i32_store", memarg)),
            I64Store { memarg } => Some(("i64_store", memarg)),
            I32Store8 { memarg } => Some(("i32_store8", memarg)),
            I32Store16 { memarg } => Some(("i32_store16", memarg)),
            I64Store8 { memarg } => Some(("i64_store8", memarg)),
            I64Store16 { memarg } => Some(("i64_store16", memarg)),
            I64Store32 { memarg } => Some(("i64_store32", memarg)),
            F32Store { memarg } => Some(("f32_store", memarg)),
            F64Store { memarg } => Some(("f64_store", memarg)),
            _ => None,
        };
        if let Some((name, memarg)) = store_op {
            let (mem, offset) = plain_memarg(memarg)?;
            let val = self.pop_expr().text;
            let addr = self.pop_expr().text;
            return Some(if offset == 0 {
                format!("{name}(memory[{mem}], {addr}, {val});")
            } else {
                format!("{name}(memory[{mem}], {addr}, 0x{offset:x}, {val});")
            });
        }
        // Pure infix binary ops.
        let infix: Option<&str> = match op {
            I32Add | I64Add | F32Add | F64Add => Some("+"),
            I32Sub | I64Sub | F32Sub | F64Sub => Some("-"),
            I32Mul | I64Mul | F32Mul | F64Mul => Some("*"),
            I32And | I64And => Some("&"),
            I32Or | I64Or => Some("|"),
            I32Xor | I64Xor => Some("^"),
            I32Shl | I64Shl => Some("<<"),
            I32ShrU | I64ShrU => Some(">>>"),
            I32ShrS | I64ShrS => Some(">>"),
            I32Eq | I64Eq | F32Eq | F64Eq => Some("=="),
            I32Ne | I64Ne | F32Ne | F64Ne => Some("!="),
            I32LtS | I64LtS | F32Lt | F64Lt => Some("<"),
            I32LeS | I64LeS | F32Le | F64Le => Some("<="),
            I32GtS | I64GtS | F32Gt | F64Gt => Some(">"),
            I32GeS | I64GeS | F32Ge | F64Ge => Some(">="),
            I32LtU | I64LtU => Some("<u"),
            I32LeU | I64LeU => Some("<=u"),
            I32GtU | I64GtU => Some(">u"),
            I32GeU | I64GeU => Some(">=u"),
            _ => None,
        };
        if let Some(sym) = infix {
            let rhs = self.pop_expr();
            let lhs = self.pop_expr();
            let expr = FoldedExpr {
                text: format!("({} {sym} {})", lhs.text, rhs.text),
                reads_locals: lhs.reads_locals.union(rhs.reads_locals),
                reads_globals: lhs.reads_globals.union(rhs.reads_globals),
                depth: lhs.depth.max(rhs.depth).saturating_add(1),
            };
            return Some(self.push_or_materialize(expr, true));
        }
        // Unary and named binary ops (trapping div/rem/trunc always materialized).
        let (name, arity, pure): (&str, usize, bool) = match op {
            I32Eqz | I64Eqz => {
                let arg = self.pop_expr();
                let expr = FoldedExpr {
                    text: format!("({} == 0)", arg.text),
                    reads_locals: arg.reads_locals,
                    reads_globals: arg.reads_globals,
                    depth: arg.depth.saturating_add(1),
                };
                return Some(self.push_or_materialize(expr, true));
            }
            I32DivS => ("i32_div_s", 2, false),
            I32DivU => ("i32_div_u", 2, false),
            I32RemS => ("i32_rem_s", 2, false),
            I32RemU => ("i32_rem_u", 2, false),
            I64DivS => ("i64_div_s", 2, false),
            I64DivU => ("i64_div_u", 2, false),
            I64RemS => ("i64_rem_s", 2, false),
            I64RemU => ("i64_rem_u", 2, false),
            F32Div => ("f32_div", 2, true),
            F64Div => ("f64_div", 2, true),
            I32Rotl => ("i32_rotl", 2, true),
            I32Rotr => ("i32_rotr", 2, true),
            I64Rotl => ("i64_rotl", 2, true),
            I64Rotr => ("i64_rotr", 2, true),
            F32Min => ("f32_min", 2, true),
            F32Max => ("f32_max", 2, true),
            F32Copysign => ("f32_copysign", 2, true),
            F64Min => ("f64_min", 2, true),
            F64Max => ("f64_max", 2, true),
            F64Copysign => ("f64_copysign", 2, true),
            I32Clz => ("i32_clz", 1, true),
            I32Ctz => ("i32_ctz", 1, true),
            I32Popcnt => ("i32_popcnt", 1, true),
            I32WrapI64 => ("i32_wrap_i64", 1, true),
            I32Extend8S => ("i32_extend8_s", 1, true),
            I32Extend16S => ("i32_extend16_s", 1, true),
            I64Clz => ("i64_clz", 1, true),
            I64Ctz => ("i64_ctz", 1, true),
            I64Popcnt => ("i64_popcnt", 1, true),
            I64ExtendI32S => ("i64_extend_i32_s", 1, true),
            I64ExtendI32U => ("i64_extend_i32_u", 1, true),
            I64Extend8S => ("i64_extend8_s", 1, true),
            I64Extend16S => ("i64_extend16_s", 1, true),
            I64Extend32S => ("i64_extend32_s", 1, true),
            F32Abs => ("f32_abs", 1, true),
            F32Neg => ("f32_neg", 1, true),
            F32Ceil => ("f32_ceil", 1, true),
            F32Floor => ("f32_floor", 1, true),
            F32Trunc => ("f32_trunc", 1, true),
            F32Nearest => ("f32_nearest", 1, true),
            F32Sqrt => ("f32_sqrt", 1, true),
            F64Abs => ("f64_abs", 1, true),
            F64Neg => ("f64_neg", 1, true),
            F64Ceil => ("f64_ceil", 1, true),
            F64Floor => ("f64_floor", 1, true),
            F64Trunc => ("f64_trunc", 1, true),
            F64Nearest => ("f64_nearest", 1, true),
            F64Sqrt => ("f64_sqrt", 1, true),
            I32TruncF32S => ("i32_trunc_f32_s", 1, false),
            I32TruncF32U => ("i32_trunc_f32_u", 1, false),
            I32TruncF64S => ("i32_trunc_f64_s", 1, false),
            I32TruncF64U => ("i32_trunc_f64_u", 1, false),
            I64TruncF32S => ("i64_trunc_f32_s", 1, false),
            I64TruncF32U => ("i64_trunc_f32_u", 1, false),
            I64TruncF64S => ("i64_trunc_f64_s", 1, false),
            I64TruncF64U => ("i64_trunc_f64_u", 1, false),
            I32TruncSatF32S => ("i32_trunc_sat_f32_s", 1, true),
            I32TruncSatF32U => ("i32_trunc_sat_f32_u", 1, true),
            I32TruncSatF64S => ("i32_trunc_sat_f64_s", 1, true),
            I32TruncSatF64U => ("i32_trunc_sat_f64_u", 1, true),
            I64TruncSatF32S => ("i64_trunc_sat_f32_s", 1, true),
            I64TruncSatF32U => ("i64_trunc_sat_f32_u", 1, true),
            I64TruncSatF64S => ("i64_trunc_sat_f64_s", 1, true),
            I64TruncSatF64U => ("i64_trunc_sat_f64_u", 1, true),
            F32ConvertI32S => ("f32_convert_i32_s", 1, true),
            F32ConvertI32U => ("f32_convert_i32_u", 1, true),
            F32ConvertI64S => ("f32_convert_i64_s", 1, true),
            F32ConvertI64U => ("f32_convert_i64_u", 1, true),
            F64ConvertI32S => ("f64_convert_i32_s", 1, true),
            F64ConvertI32U => ("f64_convert_i32_u", 1, true),
            F64ConvertI64S => ("f64_convert_i64_s", 1, true),
            F64ConvertI64U => ("f64_convert_i64_u", 1, true),
            F32DemoteF64 => ("f32_demote_f64", 1, true),
            F64PromoteF32 => ("f64_promote_f32", 1, true),
            I32ReinterpretF32 => ("i32_reinterpret_f32", 1, true),
            I64ReinterpretF64 => ("i64_reinterpret_f64", 1, true),
            F32ReinterpretI32 => ("f32_reinterpret_i32", 1, true),
            F64ReinterpretI64 => ("f64_reinterpret_i64", 1, true),
            _ => return None,
        };
        let expr = if arity == 1 {
            let arg = self.pop_expr();
            FoldedExpr {
                text: format!("{name}({})", arg.text),
                reads_locals: arg.reads_locals,
                reads_globals: arg.reads_globals,
                depth: arg.depth.saturating_add(1),
            }
        } else {
            let rhs = self.pop_expr();
            let lhs = self.pop_expr();
            FoldedExpr {
                text: format!("{name}({}, {})", lhs.text, rhs.text),
                reads_locals: lhs.reads_locals.union(rhs.reads_locals),
                reads_globals: lhs.reads_globals.union(rhs.reads_globals),
                depth: lhs.depth.max(rhs.depth).saturating_add(1),
            }
        };
        Some(self.push_or_materialize(expr, pure))
    }

    fn target(&self, depth: u32) -> Result<&Frame> {
        self.frames
            .iter()
            .rev()
            .nth(depth as usize)
            .context("validated branch target is missing")
    }

    fn transfer(&self, depth: u32) -> Result<String> {
        let target = self.target(depth)?;
        Ok(match target.kind {
            Kind::Function => self.return_values(),
            Kind::Loop => format!("continue_at({});", target.label()),
            Kind::Block | Kind::If => format!("break_to({});", target.label()),
        })
    }

    fn return_values(&self) -> String {
        format!("return_values({});", self.results)
    }
}

fn block_arity(ty: BlockType, resources: &impl WasmModuleResources) -> Result<(usize, usize)> {
    Ok(match ty {
        BlockType::Empty => (0, 0),
        BlockType::Type(_) => (0, 1),
        BlockType::FuncType(index) => {
            let ty = indexed_type(resources, index)?;
            (ty.params().len(), ty.results().len())
        }
    })
}

fn indexed_type(resources: &impl WasmModuleResources, index: u32) -> Result<&FuncType> {
    Ok(resources
        .sub_type_at(index)
        .context("validated function type is missing")?
        .unwrap_func())
}

fn function_type(resources: &impl WasmModuleResources, index: u32) -> Result<&FuncType> {
    let id = resources
        .type_id_of_function(index)
        .context("validated function type is missing")?;
    Ok(resources.sub_type_at_id(id).unwrap_func())
}

fn plain_memarg(memarg: &MemArg) -> Option<(u32, u64)> {
    match memarg {
        MemArg {
            target: MemArgTarget::Memory(memory),
            ordering: None,
            offset,
            ..
        } => Some((*memory, *offset)),
        _ => None,
    }
}

fn format_i32_const(value: i32) -> String {
    if (-16..=255).contains(&value) {
        value.to_string()
    } else {
        format!("0x{:x}", value as u32)
    }
}

fn format_i64_const(value: i64) -> String {
    if (-16..=255).contains(&value) {
        format!("{value}LL")
    } else {
        format!("0x{:x}ULL", value as u64)
    }
}

fn format_bounded_list(items: &[String], max_items: usize, max_bytes: usize) -> String {
    let mut out = String::new();
    let mut shown = 0usize;
    for item in items {
        let sep = if shown == 0 { 0 } else { 2 };
        if shown >= max_items || (shown > 0 && out.len() + sep + item.len() > max_bytes) {
            let omitted = items.len() - shown;
            if !out.is_empty() {
                out.push_str(", ");
            }
            let _ = write!(out, "/* ... {omitted} more */");
            return out;
        }
        if shown > 0 {
            out.push_str(", ");
        }
        out.push_str(item);
        shown += 1;
    }
    out
}

fn append_bounded_assignments(
    out: &mut String,
    vars: &[String],
    vals: &[String],
    max_items: usize,
    max_bytes: usize,
) -> usize {
    let total = vars.len().min(vals.len());
    let start_len = out.len();
    let mut shown = 0usize;
    for (var, val) in vars.iter().zip(vals.iter()) {
        let entry_len = var.len() + 3 + val.len() + 2;
        if shown >= max_items || (shown > 0 && out.len() - start_len + entry_len > max_bytes) {
            let omitted = total - shown;
            let _ = write!(out, "/* ... {omitted} more */ ");
            return shown;
        }
        let _ = write!(out, "{var} = {val}; ");
        shown += 1;
    }
    shown
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::Profile;
    use crate::wasm::visit_pseudocode;

    #[test]
    fn v4_folds_stack_expressions_while_v3_keeps_raw_stack_listing() {
        // Function (i32, i32) -> i32:
        //   local.get 0; i32.const 4; i32.add; local.set 1;
        //   local.get 1; local.get 0; i32.eq; if (empty) { local.get 1; return; }
        //   local.get 1; end
        let mut body: Vec<u8> = vec![
            0, // 0 local groups
            0x20, 0, // local.get 0
            0x41, 4,    // i32.const 4
            0x6a, // i32.add
            0x21, 1, // local.set 1
            0x20, 1, // local.get 1
            0x20, 0,    // local.get 0
            0x46, // i32.eq
            0x04, 0x40, // if (empty)
            0x20, 1,    // local.get 1
            0x0f, // return
            0x0b, // end if
            0x20, 1,    // local.get 1
            0x0b, // end fn
        ];
        let mut code_sec = vec![1u8, body.len() as u8];
        code_sec.append(&mut body);
        let mut module = vec![
            0,
            97,
            115,
            109,
            1,
            0,
            0,
            0, // magic + version
            1,
            7,
            1,
            0x60,
            2,
            0x7f,
            0x7f,
            1,
            0x7f, // type 0: (i32, i32) -> i32
            3,
            2,
            1,
            0, // func 0 -> type 0
            10,
            code_sec.len() as u8,
        ];
        module.extend_from_slice(&code_sec);

        let collect = |profile: Profile| {
            let mut lines = Vec::new();
            let summary = visit_pseudocode(Path::new("fold.wasm"), &module, 0, profile, |line| {
                lines.push(line);
                Ok(())
            })
            .unwrap();
            assert_eq!(summary.unmodeled_operator_count, 0);
            lines
        };
        let v4 = collect(Profile::V4);
        let v3 = collect(Profile::V3);
        assert_eq!(v4.len(), v3.len());
        let v4_texts: Vec<&str> = v4.iter().map(|l| l.text.as_str()).collect();
        assert!(
            v4_texts.contains(&"local[1] = (local[0] + 4);"),
            "{v4_texts:?}"
        );
        assert!(
            v4_texts.contains(&"if ((local[1] == local[0])) { // L7"),
            "{v4_texts:?}"
        );
        assert!(v4_texts.contains(&"return local[1];"), "{v4_texts:?}");
        // V3 stays untouched.
        assert_eq!(v3[0].text, "push(local[0]);");
        assert_eq!(v3[2].text, "replace(2, i32_add(top(1), top(0)));");
    }

    fn leb_u32(out: &mut Vec<u8>, mut v: u32) {
        loop {
            let mut b = (v & 0x7f) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            out.push(b);
            if v == 0 {
                break;
            }
        }
    }

    fn section(module: &mut Vec<u8>, id: u8, payload: &[u8]) {
        module.push(id);
        leb_u32(module, payload.len() as u32);
        module.extend_from_slice(payload);
    }

    fn build_single_func_module(
        types: &[(&[u8], &[u8])],
        globals: &[(u8, bool, i32)],
        func_types: &[u32],
        bodies: &[&[u8]],
    ) -> Vec<u8> {
        let mut module = vec![0, 97, 115, 109, 1, 0, 0, 0];
        let mut type_sec = Vec::new();
        leb_u32(&mut type_sec, types.len() as u32);
        for (params, results) in types {
            type_sec.push(0x60);
            leb_u32(&mut type_sec, params.len() as u32);
            type_sec.extend_from_slice(params);
            leb_u32(&mut type_sec, results.len() as u32);
            type_sec.extend_from_slice(results);
        }
        section(&mut module, 1, &type_sec);

        let mut func_sec = Vec::new();
        leb_u32(&mut func_sec, func_types.len() as u32);
        for &ty in func_types {
            leb_u32(&mut func_sec, ty);
        }
        section(&mut module, 3, &func_sec);

        if !globals.is_empty() {
            let mut glob_sec = Vec::new();
            leb_u32(&mut glob_sec, globals.len() as u32);
            for &(valtype, mutable, init) in globals {
                glob_sec.push(valtype);
                glob_sec.push(u8::from(mutable));
                glob_sec.push(0x41);
                glob_sec.push((init & 0x7f) as u8);
                glob_sec.push(0x0b);
            }
            section(&mut module, 6, &glob_sec);
        }

        let mut code_sec = Vec::new();
        leb_u32(&mut code_sec, bodies.len() as u32);
        for body in bodies {
            leb_u32(&mut code_sec, body.len() as u32);
            code_sec.extend_from_slice(body);
        }
        section(&mut module, 10, &code_sec);
        module
    }

    fn collect_v4_lines(module: &[u8], func_index: u32) -> Vec<crate::wasm::WasmPseudocodeLine> {
        let mut lines = Vec::new();
        let summary = visit_pseudocode(
            Path::new("i1.wasm"),
            module,
            func_index,
            Profile::V4,
            |line| {
                lines.push(line);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(summary.status, crate::wasm::WasmStatus::Complete);
        assert_eq!(summary.unmodeled_operator_count, 0);
        for (idx, line) in lines.iter().enumerate() {
            assert_eq!(line.operator_index, idx);
        }
        lines
    }

    #[test]
    fn v4_if_else_with_result_preserves_both_branch_values() {
        // (i32) -> i32: local.get 0; if (result i32) { i32.const 10 } else { i32.const 20 } end
        let body = [
            0, // 0 locals
            0x20, 0, // local.get 0
            0x04, 0x7f, // if (result i32)
            0x41, 10,   // i32.const 10
            0x05, // else
            0x41, 20,   // i32.const 20
            0x0b, // end if
            0x0b, // end fn
        ];
        let module = build_single_func_module(&[(&[0x7f], &[0x7f])], &[], &[0], &[&body]);
        let texts: Vec<String> = collect_v4_lines(&module, 0)
            .into_iter()
            .map(|l| l.text)
            .collect();
        assert!(texts.iter().any(|t| t == "v0 = 10; } else {"), "{texts:?}");
        assert!(texts.iter().any(|t| t == "v0 = 20; }"), "{texts:?}");
        assert!(texts.iter().any(|t| t == "return v0;"), "{texts:?}");
    }

    #[test]
    fn v4_block_with_result_and_br_br_if_assigns_result_variable() {
        // (i32) -> i32:
        // block (result i32) { i32.const 10; local.get 0; br_if 0; drop; i32.const 20; br 0; } end
        let body = [
            0, // 0 locals
            0x02, 0x7f, // block (result i32)
            0x41, 10, // i32.const 10
            0x20, 0, // local.get 0
            0x0d, 0,    // br_if 0
            0x1a, // drop
            0x41, 20, // i32.const 20
            0x0c, 0,    // br 0
            0x0b, // end block
            0x0b, // end fn
        ];
        let module = build_single_func_module(&[(&[0x7f], &[0x7f])], &[], &[0], &[&body]);
        let texts: Vec<String> = collect_v4_lines(&module, 0)
            .into_iter()
            .map(|l| l.text)
            .collect();
        assert!(
            texts
                .iter()
                .any(|t| t == "if (local[0]) { v0 = 10; break_to(L0); }"),
            "{texts:?}"
        );
        assert!(
            texts.iter().any(|t| t == "v0 = 20; break_to(L0);"),
            "{texts:?}"
        );
        assert!(texts.iter().any(|t| t == "return v0;"), "{texts:?}");
    }

    #[test]
    fn v4_if_with_param_and_result_assigns_entry_and_exit_variables() {
        // Type 0: (i32, i32) -> i32; Type 1: (i32) -> i32
        // local.get 0; local.get 1; if (type 1) { i32.const 1; i32.add } else { i32.const 2; i32.add } end
        let body = [
            0, // 0 locals
            0x20, 0, // param
            0x20, 1, // cond
            0x04, 1, // if (type 1: (i32) -> i32)
            0x41, 1,    // i32.const 1
            0x6a, // i32.add
            0x05, // else
            0x41, 2,    // i32.const 2
            0x6a, // i32.add
            0x0b, // end if
            0x0b, // end fn
        ];
        let module = build_single_func_module(
            &[(&[0x7f, 0x7f], &[0x7f]), (&[0x7f], &[0x7f])],
            &[],
            &[0],
            &[&body],
        );
        let texts: Vec<String> = collect_v4_lines(&module, 0)
            .into_iter()
            .map(|l| l.text)
            .collect();
        assert!(
            texts
                .iter()
                .any(|t| t == "v0 = local[0]; if (local[1]) { // L2"),
            "{texts:?}"
        );
        assert!(
            texts.iter().any(|t| t == "v1 = (v0 + 1); } else {"),
            "{texts:?}"
        );
        assert!(texts.iter().any(|t| t == "v1 = (v0 + 2); }"), "{texts:?}");
        assert!(texts.iter().any(|t| t == "return v1;"), "{texts:?}");

        // Also test `if (param i32) (result i32)` without `else`:
        let body_no_else = [0, 0x20, 0, 0x20, 1, 0x04, 1, 0x41, 1, 0x6a, 0x0b, 0x0b];
        let module_no_else = build_single_func_module(
            &[(&[0x7f, 0x7f], &[0x7f]), (&[0x7f], &[0x7f])],
            &[],
            &[0],
            &[&body_no_else],
        );
        let texts_no_else: Vec<String> = collect_v4_lines(&module_no_else, 0)
            .into_iter()
            .map(|l| l.text)
            .collect();
        assert!(
            texts_no_else
                .iter()
                .any(|t| t == "v1 = (v0 + 1); } else { v1 = v0; }"),
            "{texts_no_else:?}"
        );
    }

    #[test]
    fn v4_materializes_global_reads_before_call() {
        // func 0: () -> i32: global.get 0; call 1; i32.add; end
        // func 1: () -> i32: i32.const 5; global.set 0; i32.const 1; end
        let body0 = [0, 0x23, 0, 0x10, 1, 0x6a, 0x0b];
        let body1 = [0, 0x41, 5, 0x24, 0, 0x41, 1, 0x0b];
        let module = build_single_func_module(
            &[(&[], &[0x7f])],
            &[(0x7f, true, 0)],
            &[0, 0],
            &[&body0, &body1],
        );
        let texts: Vec<String> = collect_v4_lines(&module, 0)
            .into_iter()
            .map(|l| l.text)
            .collect();
        assert!(
            texts.iter().any(|t| t == "v0 = global[0]; v1 = f_1();"),
            "{texts:?}"
        );
        assert!(texts.iter().any(|t| t == "return (v0 + v1);"), "{texts:?}");
    }

    #[test]
    fn v4_materializes_outer_local_reads_across_nested_block() {
        // (i32) -> i32: local.get 0; block { i32.const 42; local.set 0; }; local.get 0; i32.add; end
        let body = [
            0, 0x20, 0, // local.get 0
            0x02, 0x40, // block (empty)
            0x41, 42, // i32.const 42
            0x21, 0,    // local.set 0
            0x0b, // end block
            0x20, 0,    // local.get 0
            0x6a, // i32.add
            0x0b, // end fn
        ];
        let module = build_single_func_module(&[(&[0x7f], &[0x7f])], &[], &[0], &[&body]);
        let texts: Vec<String> = collect_v4_lines(&module, 0)
            .into_iter()
            .map(|l| l.text)
            .collect();
        assert!(
            texts.iter().any(|t| t == "v0 = local[0]; block L1 {"),
            "{texts:?}"
        );
        assert!(
            texts.iter().any(|t| t == "return (v0 + local[0]);"),
            "{texts:?}"
        );
    }

    #[test]
    fn v4_bounds_line_length_on_deep_local_stack_and_persists_cleanly() {
        let depth = 20_000usize;
        let mut body = Vec::with_capacity(depth * 3 + 16);
        body.push(0); // 0 locals
        for _ in 0..depth {
            body.push(0x20);
            body.push(0); // local.get 0
        }
        body.extend_from_slice(&[0x41, 1, 0x21, 0]); // i32.const 1; local.set 0
        body.extend(std::iter::repeat_n(0x1a, depth)); // drop x 20_000
        body.push(0x0b); // end fn

        let module = build_single_func_module(&[(&[0x7f], &[])], &[], &[0], &[&body]);
        let lines = collect_v4_lines(&module, 0);
        assert_eq!(lines.len(), depth * 2 + 3);
        let max_line_bytes = lines.iter().map(|l| l.text.len()).max().unwrap_or(0);
        assert!(
            max_line_bytes < 4096,
            "deep local stack produced oversized line of {max_line_bytes} bytes"
        );

        // Verify the resulting pseudocode persists through wasm_store within MAX_CHUNK_BYTES.
        let root = crate::store::trust::tests::scratch("wasm-deep-stack");
        let staging = crate::store::Materialization::new(&root).unwrap();
        let store_root = staging.directory();
        let path = store_root.join("deep.wasm");
        std::fs::write(&path, &module).unwrap();
        let snap = crate::store::snapshot_input(
            &path,
            store_root,
            crate::store::default_max_input_bytes(),
        )
        .unwrap();
        let artifact = crate::wasm_store::build_pseudocode_with_snapshot(
            store_root,
            &snap.binary_id,
            0,
            &snap.path,
        )
        .unwrap();
        assert_eq!(artifact.metadata.status, crate::wasm::WasmStatus::Complete);
        assert_eq!(artifact.metadata.operator_count, depth * 2 + 3);
    }

    #[test]
    fn v4_loop_multi_param_uses_parallel_temps_and_br_table_binds_target_vars() {
        // Type 0: (i32, i32) -> i32 (function)
        // Type 1: (i32, i32) -> (i32) (loop taking 2 params)
        // Multi-param loop branch must assign via fresh temporaries before
        // updating loop param vars (v0, v1) so parallel updates cannot clobber.
        let swap_body = [
            0, // 0 locals
            0x20, 0, // local.get 0
            0x20, 1, // local.get 1
            0x03, 1, // loop (type 1: (i32, i32) -> (i32))
            0x41, 1,    // i32.const 1
            0x6a, // i32.add -> [v0, (v1 + 1)]
            0x0c, 0,    // br 0 -> parallel temp update of (v0, v1)
            0x0b, // end loop
            0x0b, // end fn
        ];
        let module = build_single_func_module(
            &[(&[0x7f, 0x7f], &[0x7f]), (&[0x7f, 0x7f], &[0x7f])],
            &[],
            &[0],
            &[&swap_body],
        );
        let texts: Vec<String> = collect_v4_lines(&module, 0)
            .into_iter()
            .map(|l| l.text)
            .collect();
        let br_line = texts
            .iter()
            .find(|t| t.contains("continue_at(L"))
            .unwrap_or_else(|| panic!("expected continue_at in {texts:?}"));
        assert!(
            br_line.contains("v3 = ")
                && br_line.contains("v4 = ")
                && br_line.contains("v0 = v3; v1 = v4;"),
            "expected parallel temporary assignment on multi-param loop branch, got: {br_line}"
        );

        // BrTable exiting a block (result i32) must bind the block's result var.
        let br_table_body = [
            0, // 0 locals
            0x02, 0x7f, // block (result i32) -> result_vars = [v0]
            0x41, 42, // i32.const 42 (block result)
            0x20, 0, // local.get 0 (selector)
            0x0e, 1, 0, 0,    // br_table [0], default 0
            0x0b, // end block
            0x0b, // end fn
        ];
        let br_table_mod =
            build_single_func_module(&[(&[0x7f], &[0x7f])], &[], &[0], &[&br_table_body]);
        let br_table_texts: Vec<String> = collect_v4_lines(&br_table_mod, 0)
            .into_iter()
            .map(|l| l.text)
            .collect();
        assert!(
            br_table_texts
                .iter()
                .any(|t| t.contains("v0 = 42;") && t.contains("branch_table(")),
            "expected BrTable to bind block result var v0, got: {br_table_texts:?}"
        );

        // folded_return_peek inside an unreachable inner block must NOT steal
        // outer-frame expressions (must emit `top(0)` instead).
        let peek_body = [
            0, // 0 locals
            0x41, 55, // i32.const 55 (pushed on outer function stack)
            0x02, 0x40, // block (empty, base_depth = 1)
            0x00, // unreachable (polymorphic stack, inner depth = 0)
            0x0d, 1,    // br_if 1 (targets Function with 1 result -> folded_return_peek)
            0x1a, // drop the i32 left on stack by br_if 1
            0x0b, // end block
            0x0b, // end fn (returns 55)
        ];
        let peek_mod = build_single_func_module(&[(&[], &[0x7f])], &[], &[0], &[&peek_body]);
        let peek_texts: Vec<String> = collect_v4_lines(&peek_mod, 0)
            .into_iter()
            .map(|l| l.text)
            .collect();
        assert!(
            peek_texts.iter().any(|t| t.contains("return top(0);")),
            "folded_return_peek must respect current_base() and emit top(0), got: {peek_texts:?}"
        );
        let br_if_line = peek_texts
            .iter()
            .find(|t| t.starts_with("if ("))
            .unwrap_or_else(|| panic!("expected br_if line in {peek_texts:?}"));
        assert!(
            !br_if_line.contains("55"),
            "folded_return_peek leaked outer-frame value 55 into inner block: {br_if_line}"
        );

        // High-arity call (64 params -> 64 results) must cap inline arg/result
        // lists so every line stays well below MAX_CHUNK_BYTES.
        let many_i32 = vec![0x7f; 64];
        let mut call_body = Vec::new();
        call_body.push(0); // 0 locals
        for _ in 0..64 {
            call_body.extend_from_slice(&[0x41, 7]);
        }
        call_body.extend_from_slice(&[0x10, 0]); // call f_0 (64 -> 64)
        for _ in 0..64 {
            call_body.push(0x1a); // drop
        }
        call_body.push(0x0b); // end
        let mut callee_body = Vec::new();
        callee_body.push(0);
        for i in 0..64u8 {
            callee_body.extend_from_slice(&[0x20, i]);
        }
        callee_body.push(0x0b);
        let call_mod = build_single_func_module(
            &[(&many_i32, &many_i32), (&[], &[])],
            &[],
            &[0, 1],
            &[&callee_body, &call_body],
        );
        let call_lines = collect_v4_lines(&call_mod, 1);
        let max_len = call_lines.iter().map(|l| l.text.len()).max().unwrap_or(0);
        assert!(
            max_len < 4096,
            "high-arity call exceeded line cap: {max_len} bytes"
        );
        assert!(
            call_lines
                .iter()
                .any(|l| l.text.contains("/* ... 32 more */")),
            "expected truncation comment on 64-arg call"
        );
    }

    #[test]
    fn v4_parallel_loop_truncation_is_symmetric_and_br_table_prints_bound_vals() {
        // BrTable targeting a 2-param loop with swapped args must print
        // the fresh parallel temp names (`bound_vals`) inside `branch_table(...)`,
        // not the already-overwritten loop variables.
        // Function (i32, i32, i32) -> (i32, i32):
        //   local.get 0; local.get 1;
        //   loop (type 1: (i32, i32) -> (i32, i32))
        //     local.get 1; local.get 0; local.get 2;
        //     br_table 0 1 (targets loop L0 and function return)
        //   end; end
        let br_table_body = vec![
            0, // 0 local groups
            0x20, 0, // local.get 0
            0x20, 1, // local.get 1
            0x03, 0x01, // loop (type 1: (i32, i32) -> (i32, i32))
            0x20, 1, // local.get 1
            0x20, 0, // local.get 0
            0x20, 2, // selector = local.get 2
            0x0e, 0x01, 0x00, 0x01, // br_table [0], default 1
            0x0b, // end loop
            0x0b, // end fn
        ];
        let br_mod = build_single_func_module(
            &[
                (&[0x7f, 0x7f, 0x7f], &[0x7f, 0x7f]),
                (&[0x7f, 0x7f], &[0x7f, 0x7f]),
            ],
            &[],
            &[0],
            &[&br_table_body],
        );
        let br_lines = collect_v4_lines(&br_mod, 0);
        let bt_line = br_lines
            .iter()
            .find(|l| l.text.contains("branch_table("))
            .unwrap_or_else(|| panic!("expected branch_table line in {br_lines:?}"));
        // Loop params are v0, v1; loop results are v2, v3; parallel temps are v4, v5.
        assert!(
            bt_line.text.contains("v4 = ") && bt_line.text.contains("v5 = "),
            "expected parallel temps v4 and v5 in {bt_line:?}"
        );
        assert!(
            bt_line.text.contains("[v4, v5]"),
            "branch_table must print bound_vals [v4, v5], not overwritten vars: {}",
            bt_line.text
        );

        // I5a: Direct check of symmetric truncation when pass 1 (`temps = long_vals`)
        // hits `MAX_INLINE_LIST_BYTES / 2` well before `MAX_INLINE_LIST_ITEMS`.
        let temps: Vec<String> = (20..40).map(|i| format!("v{i}")).collect();
        let vars: Vec<String> = (0..20).map(|i| format!("v{i}")).collect();
        let long_vals: Vec<String> = (0..20)
            .map(|i| format!("((((local[{i}] + 100000) + 200000) + 300000) + 400000)"))
            .collect();
        let mut parallel = String::new();
        let shown = super::append_bounded_assignments(
            &mut parallel,
            &temps,
            &long_vals,
            super::MAX_INLINE_LIST_ITEMS,
            super::MAX_INLINE_LIST_BYTES / 2,
        );
        assert!(
            shown > 0 && shown < temps.len(),
            "expected byte cutoff: {shown}"
        );
        let shown2 = super::append_bounded_assignments(
            &mut parallel,
            &vars[..shown],
            &temps[..shown],
            super::MAX_INLINE_LIST_ITEMS,
            super::MAX_INLINE_LIST_BYTES / 2,
        );
        assert_eq!(shown2, shown);
        assert!(
            !parallel.contains(&format!("v{}", 20 + shown)),
            "second pass must not reference undefined temp v{}: {parallel}",
            20 + shown
        );

        // I5b: End-to-end 40-param loop (> MAX_INLINE_LIST_ITEMS = 32) truncates
        // both passes symmetrically and never references an undefined temp.
        let n_params = 40usize;
        let many_i32 = vec![0x7f; n_params];
        let mut loop_body = Vec::new();
        loop_body.push(0); // 0 local groups
        for _ in 0..n_params {
            loop_body.extend_from_slice(&[0x41, 1]); // initial loop params
        }
        loop_body.extend_from_slice(&[0x03, 0x01]); // loop (type 1: 40 -> 0)
        for i in 0..n_params {
            loop_body.extend_from_slice(&[0x20, i as u8]); // local.get i
        }
        loop_body.extend_from_slice(&[0x0c, 0x00]); // br 0
        loop_body.push(0x0b); // end loop
        loop_body.push(0x0b); // end fn
        let loop_mod = build_single_func_module(
            &[(&many_i32, &[]), (&many_i32, &[])],
            &[],
            &[0],
            &[&loop_body],
        );
        let loop_lines = collect_v4_lines(&loop_mod, 0);
        let cont_line = loop_lines
            .iter()
            .find(|l| l.text.contains("continue_at("))
            .unwrap_or_else(|| panic!("expected continue_at line in {loop_lines:?}"));
        let mut defined = std::collections::BTreeSet::new();
        let mut loop_assigns = 0usize;
        for stmt in cont_line.text.split(';') {
            let s = stmt.trim();
            if let Some((lhs, rhs)) = s.split_once(" = ") {
                let lhs = lhs.trim();
                let rhs = rhs.trim();
                if lhs.starts_with('v')
                    && lhs[1..].chars().all(|c| c.is_ascii_digit())
                    && lhs[1..].parse::<usize>().unwrap() < n_params
                {
                    loop_assigns += 1;
                    assert!(
                        defined.contains(rhs),
                        "loop param {lhs} referenced undefined temp {rhs} in `{}`",
                        cont_line.text
                    );
                }
                defined.insert(lhs.to_string());
            }
        }
        assert!(
            loop_assigns > 0 && loop_assigns < n_params,
            "expected truncated parallel loop assignments (0 < {loop_assigns} < {n_params}) in `{}`",
            cont_line.text
        );
        assert!(
            cont_line.text.contains("/* ... "),
            "expected truncation comment in `{}`",
            cont_line.text
        );
    }
}
