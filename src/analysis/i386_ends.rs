//! Calls that do not return in PE i386 code, for the graphs of
//! `AnalysisProfile::I386CallerCleanup` alone.

use std::cell::Cell;

use iced_x86::{Code, Mnemonic, OpKind, Register};

use super::{FunctionGraph, InstructionRecord, decode_x86, record_bytes};
use crate::image::Image;

/// Instructions in which a prologue calls its helper.
const MAX_PROLOGUE: usize = 4;

thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
}

/// Restores the previous setting when dropped.
pub(super) struct Guard(bool);

impl Drop for Guard {
    fn drop(&mut self) {
        ACTIVE.set(self.0);
    }
}

pub(super) fn enter(is_active: bool) -> Guard {
    Guard(ACTIVE.replace(is_active))
}

pub(super) fn active() -> bool {
    ACTIVE.get()
}

fn decode(record: &InstructionRecord) -> Option<iced_x86::Instruction> {
    let mut buffer = [0; 15];
    let bytes = record_bytes(record, &mut buffer)?;
    Some(decode_x86(32, bytes, record.address)).filter(|instruction| !instruction.is_invalid())
}

/// The slot `call dword ptr [slot]` or `jmp dword ptr [slot]` reads.
pub(super) fn slot(instruction: &iced_x86::Instruction) -> Option<u64> {
    (matches!(instruction.code(), Code::Call_rm32 | Code::Jmp_rm32)
        && instruction.op0_kind() == OpKind::Memory
        && instruction.memory_base() == Register::None
        && instruction.memory_index() == Register::None
        && !instruction.has_segment_prefix())
    .then(|| instruction.memory_displacement64())
}

/// The slot and name of the import an indirect call goes to, when that
/// import does not return.
pub(super) fn noreturn_import(image: &Image, record: &InstructionRecord) -> Option<(u64, String)> {
    if !active() {
        return None;
    }
    let slot = slot(&decode(record)?)?;
    Some((slot, image.noreturn_slot_name(slot)?))
}

/// Whether the function sets up no exception handler: it does not touch the
/// handler list (`fs:[0]`) and calls no prologue helper, which could.
pub(super) fn handler_free(graph: &FunctionGraph) -> bool {
    graph.blocks.iter().all(|block| {
        let mut given = false;
        block
            .instructions
            .iter()
            .enumerate()
            .all(|(index, record)| {
                let Some(instruction) = decode(record) else {
                    return false;
                };
                let is_helper = given
                    && block.start == graph.entry
                    && index < MAX_PROLOGUE
                    && instruction.mnemonic() == Mnemonic::Call;
                given |= matches!(instruction.code(), Code::Mov_r32_imm32 | Code::Pushd_imm32);
                !is_helper && instruction.segment_prefix() != Register::FS
            })
    })
}
