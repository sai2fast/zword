//! The second status axis of a native decompilation: how much of the output
//! rests on assumptions or unknown values. Types only at this stage; the
//! stages that recover calls, memory and structure fill the counts in.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum Confidence {
    Low,
    Medium,
    High,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ConfidenceSummary {
    /// Calls whose effect assumes the convention inferred from the image.
    pub abi_assumed_calls: u32,
    /// Dispatches whose table base relies on an import preserving a register.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub import_abi_table_bases: u32,
    pub prototype_calls: u32,
    /// Prototype calls whose fixed arity follows an exact libobjc binding
    /// and the documented ARC runtime signature. Their ABI effects still
    /// contribute to `abi_assumed_calls`.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub documented_arc_signature_calls: u32,
    pub summary_calls: u32,
    pub heuristic_arity_calls: u32,
    pub alias_assumptions: u32,
    /// Unknown values that reach an emitted statement.
    pub live_unknown_values: u32,
    pub unstructured_edges: u32,
    pub min: Confidence,
}

fn is_zero(value: &u32) -> bool {
    *value == 0
}
