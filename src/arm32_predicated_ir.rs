//! A32 and Thumb forms that earlier releases leave partial, IR schema 61
//! only: those of A32 under the 0.2.5 output generation
//! (`PassSet::ARM32_PREDICATED_EFFECTS`), those of a Thumb `IT` block under
//! `SemanticProfile::has_thumb_predicated_effects`.
//!
//! - An instruction with a condition whose effects no value select can
//!   express, because it reads or writes memory, calls, or writes FPSCR
//!   state (`LDRNE`, `STRNE`, `LDMNE`, `VLDRNE`, `VSTRNE`, `BLNE`): the
//!   block is split at the instruction. A branch on the condition, read
//!   from the flags before the instruction, guards a block that holds the
//!   effects the same word has with the condition always. A failed
//!   condition so reads no memory, writes no memory and moves no base
//!   register. Consecutive instructions with this condition or its inverse
//!   share the one branch, as long as none of them writes the flags. A
//!   branch of the program right behind them that asks the same question
//!   (`VLDREQ d0, [sp]; BNE 1f`) is answered already: each side goes on
//!   where the branch leads it, and returns where it is a return
//!   ([`Layer::returns`]).
//! - A predicated data-processing instruction that sets the flags
//!   (`CMPNE`, `SUBSNE`): its result as a select and its flags as
//!   `Effect::Arm32GuardedFlags`, as a Thumb IT block has them.
//! - `BX Rm` with Rm other than LR and PC: a branch to the code pointer Rm
//!   holds. Bit 0 of the pointer selects the instruction set, as it does
//!   for `BLX Rm` and for a function pointer in C, so the pointer is the
//!   exact target. Whether the branch is a tail call is decided later.
//! - `STRD`: one store of two words, not two stores of one instruction.
//! - The data processing of `arm32_carry_ir`: `ADC`, `SBC`, `RSC`, `ORRS`,
//!   operands shifted by a register, and flags with the shifter's carry.
//!
//! A call under a condition right after `push {lr}` in a function with an
//! APCS frame, which saved LR already, stays partial: that is how the
//! profiling entry `__gnu_mcount_nc` is called, which pops the word and
//! keeps R0 to R3, so it is no call of the procedure call standard.
//!
//! In Thumb code `BX Rm` is the same branch, and the condition is that of the
//! slot of the `IT` block:
//!
//! - Data processing that the `IT` path of `arm32_ir` does not read
//!   (`UXTHNE`, `UBFXMI`, `MVNSNE.W`): the result as a select, the flags as
//!   above. A 16-bit form other than a compare writes no flags in a slot.
//! - Memory accesses, calls and results no select can express: behind a
//!   branch, as in A32. Slots of one block on the condition and its inverse
//!   (`ITE`) share it, up to a slot that writes the flags. So do those of a
//!   second block right behind the first.
//! - A return in the last slot (`BXEQ LR`, `POPEQ {R4, PC}`): a branch to
//!   the equal return the graph names for it. Where it names none, or right
//!   behind slots that stand behind a branch: in a block without a successor,
//!   and the return it names goes where nothing else leads to it.
//!
//! `BX Rm` stays partial there where Rm is a value with bit 0 set by `ORR`:
//! GCC does so for `goto *p`, and the label is in the function.
//!
//! Every form is the lift of the unconditional word (`lift_record_with`),
//! so a word that stays unmodeled with the condition always stays partial
//! with any other.

use std::collections::BTreeSet;

use super::super::{IrBlock, decode_hex_into};
use super::{
    Arm32Condition, ArmMode, ControlTarget, Effect, InstructionIr, InstructionRecord, LiftStatus,
    Location, SelectCondition, Value, carry, guard_thumb_flags, lift_record_with, read_location,
    thumb_it_register_value,
};
use crate::analysis::{FunctionGraph, RecordBytes};
use crate::ir::{ARM32_INDIRECT_IR_SCHEMA_VERSION, Arm32FloatOp};

const ALWAYS: u8 = 14;
const LR: u32 = 14;
const PC: u32 = 15;

/// `push {lr}` (`str lr, [sp, #-4]!`), with nothing else.
pub(in crate::ir) fn pushes_lr(record: &InstructionRecord) -> bool {
    word_of(record) == Some(0xe52d_e004)
}

/// How the layer lifts one record.
pub(in crate::ir) struct Predicated {
    pub(in crate::ir) ir: InstructionIr,
    /// The effects are those of the word with the condition always, and
    /// must run only under the record's condition ([`split_block`]).
    pub(in crate::ir) guarded: bool,
}

fn word_of(record: &InstructionRecord) -> Option<u32> {
    let mut bytes = [0; 4];
    (record.thumb_it.is_none() && decode_hex_into(&record.bytes, &mut bytes) == Some(4))
        .then(|| u32::from_le_bytes(bytes))
}

fn condition(word: u32) -> u8 {
    (word >> 28) as u8
}

/// How the function's records are lifted.
#[derive(Clone, Copy)]
pub(in crate::ir) struct Layer {
    pub(in crate::ir) mode: ArmMode,
    pub(in crate::ir) schema: u32,
    pub(in crate::ir) thumb_coprocessors: bool,
    pub(in crate::ir) apcs_frames: bool,
    /// Whether a conditional return behind guarded instructions stays one
    /// ([`decided`]).
    pub(in crate::ir) returns: bool,
}

impl Layer {
    /// The condition of `record`, where it has one that can fail.
    fn condition(self, record: &InstructionRecord) -> Option<u8> {
        match self.mode {
            ArmMode::Arm => word_of(record).map(condition),
            ArmMode::Thumb => record.thumb_it.map(|slot| slot.condition),
        }
        .filter(|&condition| condition < ALWAYS)
    }

    /// The lift of `record` as if its condition were always.
    fn unconditional(self, record: &InstructionRecord) -> Option<InstructionIr> {
        match self.mode {
            ArmMode::Arm => unconditional(record, word_of(record)?, self.schema, self.apcs_frames),
            ArmMode::Thumb => self.outside_it(record),
        }
    }

    /// Whether the register of `branch`, a `BX Rm`, can hold the address of a
    /// label: what its block last wrote there, or else any instruction of the
    /// function, is [`sets_bit_0`]. The address of a function has the bit.
    fn is_label(self, graph: &FunctionGraph, branch: &InstructionRecord, register: u32) -> bool {
        let root = format!("arm_r{register}");
        let writes = |record: &&InstructionRecord| {
            let ir = lift_record_with(record, self.mode, self.schema, false, false);
            ir.effects.iter().any(|effect| {
                matches!(effect, Effect::Write {
                    destination: Location::Register { slice }, ..
                } if slice.root == root)
            })
        };
        let sets = |record: &InstructionRecord| sets_bit_0(record) == Some(register);
        let mut blocks = graph.blocks.iter().map(|block| &block.instructions[..]);
        let own = blocks.clone().find(|records| {
            records
                .last()
                .is_some_and(|last| last.address == branch.address)
        });
        match own.and_then(|records| records.iter().rev().find(writes)) {
            Some(record) => sets(record),
            None => blocks.any(|records| records.iter().any(sets)),
        }
    }

    /// The lift of the Thumb `record` as if it stood outside its `IT` block,
    /// without the flags that a 16-bit form writes only there.
    fn outside_it(self, record: &InstructionRecord) -> Option<InstructionIr> {
        let mut always = record.clone();
        always.thumb_it = None;
        if record.flow == "conditional_branch" {
            always.flow = "return".into();
            always.successors = Default::default();
        }
        let mut ir = lift_record_with(
            &always,
            ArmMode::Thumb,
            self.schema,
            self.thumb_coprocessors,
            false,
        );
        if let Some(carried) = carry::lift(&always, ArmMode::Thumb, &ir) {
            ir = carried;
        }
        let mut bytes = [0; 4];
        if decode_hex_into(&record.bytes, &mut bytes)? == 2
            && !is_narrow_compare(u16::from_le_bytes([bytes[0], bytes[1]]))
        {
            ir.effects
                .retain(|effect| !matches!(effect, Effect::Flags { .. }));
        }
        Some(ir)
    }
}

/// The 16-bit Thumb forms that write the flags in an `IT` block as well:
/// `CMP Rn, #imm`, `TST`, `CMP` and `CMN` of low registers, and `CMP` of any.
fn is_narrow_compare(halfword: u16) -> bool {
    matches!(
        halfword,
        0x2800..=0x2fff | 0x4200..=0x423f | 0x4280..=0x42ff | 0x4500..=0x45ff
    )
}

fn next_of(record: &InstructionRecord) -> u64 {
    u64::from((record.address as u32).wrapping_add(record.size))
}

/// The lift of `record` as if its condition were always, with the bytes
/// of the record itself.
fn unconditional(
    record: &InstructionRecord,
    word: u32,
    schema: u32,
    apcs_frames: bool,
) -> Option<InstructionIr> {
    let mut always = record.clone();
    let word = word & 0x0fff_ffff | u32::from(ALWAYS) << 28;
    let hex: String = word
        .to_le_bytes()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    always.bytes = RecordBytes::from_hex(&hex)?;
    if record.flow == "conditional_branch" {
        always.flow = "return".into();
        always.successors = Default::default();
    }
    let mut ir = lift_record_with(&always, ArmMode::Arm, schema, false, apcs_frames);
    if let Some(carried) = carry::lift(&always, ArmMode::Arm, &ir) {
        ir = carried;
    }
    pair_store(word, &mut ir);
    ir.bytes = record.bytes.as_str().into();
    Some(ir)
}

/// The lift of the Thumb `record`, `BX Rm` or an instruction in a slot of an
/// `IT` block, where it differs from `lifted`, the lift without the layer.
/// `block_successors` are those of the record's block when it is the last
/// instruction there.
pub(in crate::ir) fn lift_thumb(
    graph: &FunctionGraph,
    record: &InstructionRecord,
    lifted: &InstructionIr,
    block_successors: Option<&[u64]>,
    layer: Layer,
) -> Option<Predicated> {
    if layer.schema < ARM32_INDIRECT_IR_SCHEMA_VERSION || lifted.status == LiftStatus::Exact {
        return None;
    }
    let Some(condition) = layer.condition(record) else {
        let mut ir = lifted.clone();
        let register = thumb_register_branch(record)?;
        return (!layer.is_label(graph, record, register) && register_branch(record, &mut ir))
            .then_some(Predicated { ir, guarded: false });
    };
    let next = [next_of(record)];
    // The graph calls a return under a condition a branch: to an equal
    // return and to what follows, or to what follows alone.
    let returns = record.flow == "conditional_branch";
    if let &[target, after] = &record.successors[..]
        && returns
        && after == next[0]
        && layer.unconditional(record).is_some_and(|ir| ends_path(&ir))
    {
        let mut ir = lifted.clone();
        ir.status = LiftStatus::Exact;
        ir.effects = vec![Effect::Arm32Branch {
            target,
            condition: Arm32Condition::Nzcv { code: condition },
        }];
        return Some(Predicated { ir, guarded: false });
    }
    if !returns && !matches!(record.flow.as_str(), "next" | "call" | "indirect_call")
        || record.successors[..] != next
        || block_successors.is_some_and(|successors| successors != next)
    {
        return None;
    }
    let mut ir = layer.unconditional(record)?;
    if matches!(record.flow.as_str(), "call" | "indirect_call") {
        return is_open_call(&ir).then_some(Predicated { ir, guarded: true });
    }
    if ir.status != LiftStatus::Exact || ir.effects.is_empty() || returns != ends_path(&ir) {
        return None;
    }
    // One result, and the flags that go with it.
    if let [_] | [_, Effect::Flags { .. }] = ir.effects.as_slice()
        && let Some(effects) = ir
            .effects
            .iter()
            .map(|effect| select(effect, condition))
            .collect::<Option<_>>()
    {
        ir.effects = effects;
        return Some(Predicated { ir, guarded: false });
    }
    let guarded = match ir.effects.as_slice() {
        [before @ .., Effect::Arm32Return { .. }] => before,
        effects => effects,
    };
    guarded
        .iter()
        .all(can_be_guarded)
        .then_some(Predicated { ir, guarded: true })
}

/// A call and the reason its link register, execution mode and ABI are open,
/// which the image's convention settles.
fn is_open_call(ir: &InstructionIr) -> bool {
    matches!(
        ir.effects.as_slice(),
        [Effect::Call { .. }, Effect::Opaque { .. }]
    )
}

/// The lift of the A32 `record` under the layer, where it differs from
/// `lifted`, the lift without it. `block_successors` are those of the
/// record's block when it is the last instruction there; `after_lr_push`
/// says that [`pushes_lr`] holds for the record before it in a function
/// with an APCS frame.
pub(in crate::ir) fn lift(
    record: &InstructionRecord,
    lifted: &InstructionIr,
    block_successors: Option<&[u64]>,
    after_lr_push: bool,
    schema: u32,
    apcs_frames: bool,
) -> Option<Predicated> {
    let word = word_of(record)?;
    if schema < ARM32_INDIRECT_IR_SCHEMA_VERSION {
        return None;
    }
    let plain = |ir| Predicated { ir, guarded: false };
    if condition(word) == ALWAYS {
        if let Some(ir) = carry::lift(record, ArmMode::Arm, lifted) {
            return Some(plain(ir));
        }
        let mut ir = lifted.clone();
        return (pair_store(word, &mut ir)
            || is_register_branch(word) && register_branch(record, &mut ir))
        .then(|| plain(ir));
    }
    let next = [next_of(record)];
    if condition(word) > ALWAYS
        || lifted.status == LiftStatus::Exact
        || !matches!(record.flow.as_str(), "next" | "call" | "indirect_call")
        || record.successors[..] != next
        || block_successors.is_some_and(|successors| successors != next)
    {
        return None;
    }
    let mut ir = unconditional(record, word, schema, apcs_frames)?;
    if record.flow != "next" {
        return (is_open_call(&ir) && !after_lr_push).then_some(Predicated { ir, guarded: true });
    }
    if ir.status != LiftStatus::Exact {
        return None;
    }
    if ir
        .effects
        .iter()
        .any(|effect| matches!(effect, Effect::Flags { .. }))
    {
        ir.effects = ir
            .effects
            .iter()
            .map(|effect| select(effect, condition(word)))
            .collect::<Option<_>>()?;
        return Some(plain(ir));
    }
    (!ir.effects.is_empty() && ir.effects.iter().all(can_be_guarded))
        .then_some(Predicated { ir, guarded: true })
}

/// Effects whose whole state change a branch around them prevents, and
/// that leave NZCV alone.
fn can_be_guarded(effect: &Effect) -> bool {
    match effect {
        Effect::Write { .. }
        | Effect::StorePair { .. }
        | Effect::StoreWords32 { .. }
        | Effect::DiscardLoad { .. } => true,
        Effect::Arm32Float { op, .. } => *op != Arm32FloatOp::TransferFlags,
        _ => false,
    }
}

/// A register write or flag effect under a condition, as values.
fn select(effect: &Effect, code: u8) -> Option<Effect> {
    match effect {
        Effect::Write {
            destination: destination @ Location::Register { .. },
            value,
            zero_extend_upper: false,
        } if thumb_it_register_value(value) => Some(Effect::Write {
            destination: destination.clone(),
            value: Value::Select {
                condition: SelectCondition::Arm32 { code },
                when_true: Box::new(value.clone()),
                when_false: Box::new(read_location(destination.clone())),
                bits: 32,
            },
            zero_extend_upper: false,
        }),
        effect => guard_thumb_flags(effect, code),
    }
}

/// `STRD` in any addressing mode: `cond 000 P U I W 0 Rn Rt .... 1111 ....`.
fn is_pair_store(word: u32) -> bool {
    word & 0x0e10_00f0 == 0x0000_00f0
}

/// Make the two word stores of an `STRD` one effect.
fn pair_store(word: u32, ir: &mut InstructionIr) -> bool {
    if !is_pair_store(word) || ir.status != LiftStatus::Exact {
        return false;
    }
    let [
        Effect::Write {
            destination: Location::Memory { address, bits: 32 },
            value: low,
            ..
        },
        Effect::Write {
            destination: Location::Memory { bits: 32, .. },
            value: high,
            ..
        },
        rest @ ..,
    ] = ir.effects.as_slice()
    else {
        return false;
    };
    let mut effects = vec![Effect::StoreWords32 {
        address: address.clone(),
        values: vec![low.clone(), high.clone()],
    }];
    effects.extend_from_slice(rest);
    ir.effects = effects;
    true
}

/// `BX Rm`, always, with Rm other than LR (a return) and PC.
fn is_register_branch(word: u32) -> bool {
    word & 0xffff_fff0 == 0xe12f_ff10 && !matches!(word & 15, LR | PC)
}

/// Rm of the Thumb `BX Rm`, other than LR (a return) and PC.
fn thumb_register_branch(record: &InstructionRecord) -> Option<u32> {
    let mut bytes = [0; 4];
    decode_hex_into(&record.bytes, &mut bytes).filter(|&length| length == 2)?;
    let halfword = u32::from(u16::from_le_bytes([bytes[0], bytes[1]]));
    let register = halfword >> 3 & 15;
    (halfword & 0xff87 == 0x4700 && !matches!(register, LR | PC)).then_some(register)
}

/// Rd of the Thumb `ORR.W Rd, Rn, #1`.
fn sets_bit_0(record: &InstructionRecord) -> Option<u32> {
    let mut bytes = [0; 4];
    decode_hex_into(&record.bytes, &mut bytes).filter(|&length| length == 4)?;
    let [first, second] = [[bytes[0], bytes[1]], [bytes[2], bytes[3]]].map(u16::from_le_bytes);
    // With PC as Rn it is a move of 1.
    (first & 0xffe0 == 0xf040 && first & 15 != 15 && second & 0xf0ff == 1)
        .then_some(u32::from(second >> 8))
}

/// Make the partial lift of a `BX Rm` exact: its target is the pointer Rm.
fn register_branch(record: &InstructionRecord, ir: &mut InstructionIr) -> bool {
    if record.flow != "indirect_branch" {
        return false;
    }
    let [
        branch @ Effect::Branch {
            target: ControlTarget::Indirect { .. },
            condition: None,
        },
        Effect::Opaque { .. },
    ] = ir.effects.as_slice()
    else {
        return false;
    };
    ir.effects = vec![branch.clone()];
    ir.status = LiftStatus::Exact;
    true
}

/// One instruction of a run that a branch on its condition can guard.
struct Member {
    condition: u8,
    /// The effects with the condition always, where `block` holds selects.
    always: Option<InstructionIr>,
    /// Nothing after it belongs to its run: a call, whose callee leaves the
    /// flags unknown, or an instruction that does not go on.
    last: bool,
}

/// Whether the instruction ends the path it runs on: a return, or a BIOS
/// call of a Game Boy Advance ROM that restarts the console.
fn ends_path(instruction: &InstructionIr) -> bool {
    match instruction.effects.as_slice() {
        [.., Effect::Arm32Return { .. }] => true,
        [Effect::Arm32System { name, .. }] => crate::gba::is_reset_effect(name),
        _ => false,
    }
}

/// The branch of the program behind a run, whose way each side of the run
/// knows.
struct Decided {
    /// The side of the run on which the branch is taken.
    taken: usize,
    /// The branch as that side meets it: always.
    branch: InstructionIr,
    target: u64,
    next: u64,
}

/// The branch `record`, right behind a run on the condition `held` and its
/// inverse, where it is on one of the two as well and ends a block with the
/// `successors` it names. `lifted` is its lift. A return is no jump to the
/// equal one the graph names: that one can be a whole function, which the jump
/// would call.
fn decided(
    layer: Layer,
    record: &InstructionRecord,
    lifted: &InstructionIr,
    successors: &[u64],
    held: u8,
) -> Option<Decided> {
    let [
        Effect::Arm32Branch {
            target,
            condition: Arm32Condition::Nzcv { code },
        },
    ] = lifted.effects.as_slice()
    else {
        return None;
    };
    let (target, next) = (*target, next_of(record));
    let ways = successors == [target, next] || successors == [next, target];
    if lifted.status != LiftStatus::Exact || code >> 1 != held >> 1 || !ways || target == next {
        return None;
    }
    let returned = layer
        .returns
        .then(|| layer.unconditional(record))
        .flatten()
        .filter(|ir| ir.status == LiftStatus::Exact && ends_path(ir));
    let branch = returned.unwrap_or_else(|| InstructionIr {
        effects: vec![Effect::Branch {
            target: ControlTarget::Direct { address: target },
            condition: None,
        }],
        ..lifted.clone()
    });
    Some(Decided {
        taken: usize::from(*code != held),
        branch,
        target,
        next,
    })
}

/// The address of the block that holds the effects of the predicated
/// instruction at `address`: inside its first halfword or word, where no
/// instruction of the mode and so no block of the graph starts.
fn body_start(mode: ArmMode, address: u64) -> u64 {
    match mode {
        ArmMode::Arm => address + 2,
        ArmMode::Thumb => address + 1,
    }
}

/// Drop the blocks that only a conditional return of `graph` led to and that
/// no block leads to since [`decided`] made it a return of its own.
pub(in crate::ir) fn drop_borrowed_returns(graph: &FunctionGraph, blocks: &mut Vec<IrBlock>) {
    let source = graph.blocks.iter().flat_map(|block| &block.successors);
    let source: BTreeSet<u64> = source.copied().collect();
    let now = blocks.iter().flat_map(|block| &block.successors);
    let now: BTreeSet<u64> = now.copied().collect();
    blocks.retain(|block| {
        let start = block.start;
        start == graph.entry || now.contains(&start) || !source.contains(&start)
    });
}

/// Split the lifted `block` at its guarded instructions (`guarded`, by
/// index): each run of them becomes a branch to one or two blocks that
/// meet again after the run, or go where a branch behind it leads them
/// ([`Decided`]). Predicated register writes of the same or the inverse
/// condition inside a run move into those blocks with them.
pub(in crate::ir) fn split_block(
    records: &[InstructionRecord],
    block: IrBlock,
    guarded: &[bool],
    layer: Layer,
) -> Vec<IrBlock> {
    let member = |index: usize| -> Option<Member> {
        let record = &records[index];
        let condition = layer.condition(record)?;
        if guarded[index] {
            return Some(Member {
                condition,
                always: None,
                last: record.flow != "next" || ends_path(&block.instructions[index]),
            });
        }
        if record.flow != "next" || block.instructions[index].status != LiftStatus::Exact {
            return None;
        }
        let always = layer.unconditional(record)?;
        (always.status == LiftStatus::Exact
            && !always.effects.is_empty()
            && always.effects.iter().all(can_be_guarded))
        .then_some(Member {
            condition,
            always: Some(always),
            last: false,
        })
    };
    // The `IT` instruction between two slots on the condition `held` or its
    // inverse does nothing of its own.
    let between = |index: usize, held: u8| -> Option<Member> {
        let follows = records[index].flow == "thumb_it"
            && index + 1 < records.len()
            && member(index + 1).is_some_and(|next| next.condition >> 1 == held >> 1);
        follows.then_some(Member {
            condition: held,
            always: None,
            last: false,
        })
    };
    let mut blocks = Vec::new();
    let mut start = block.start;
    let mut current = Vec::new();
    let mut index = 0;
    while index < records.len() {
        // The run that starts here: one condition and its inverse, up to its
        // last member.
        let mut run = Vec::new();
        while let Some(member) = (index + run.len() < records.len())
            .then(|| {
                let next = index + run.len();
                let first: Option<&Member> = run.first();
                member(next).or_else(|| between(next, first?.condition))
            })
            .flatten()
            .filter(|member| {
                run.first()
                    .is_none_or(|first: &Member| first.condition >> 1 == member.condition >> 1)
            })
        {
            let last = member.last;
            run.push(member);
            if last {
                break;
            }
        }
        let mut end = index + run.len();
        if !guarded[index..end].contains(&true) {
            let end = end.max(index + 1);
            current.extend_from_slice(&block.instructions[index..end]);
            index = end;
            continue;
        }
        let first = &records[index];
        let join = next_of(&records[end - 1]);
        let held = run[0].condition;
        // After a call the flags are the callee's.
        let known = run.last().is_some_and(|member| !member.last);
        let decided = (known && end + 1 == records.len())
            .then(|| {
                decided(
                    layer,
                    &records[end],
                    &block.instructions[end],
                    &block.successors,
                    held,
                )
            })
            .flatten();
        let mut sides = [Vec::new(), Vec::new()];
        for (offset, member) in run.into_iter().enumerate() {
            let side = usize::from(member.condition != held);
            sides[side].push(
                member
                    .always
                    .unwrap_or_else(|| block.instructions[index + offset].clone()),
            );
        }
        let mut exits = [join; 2];
        if let Some(decided) = decided {
            sides[decided.taken].push(decided.branch);
            exits = [decided.next; 2];
            exits[decided.taken] = decided.target;
            end += 1;
        }
        // The branch of the program alone has its own address.
        let start_of = |instruction: &InstructionIr| {
            if instruction.address == join {
                join
            } else {
                body_start(layer.mode, instruction.address)
            }
        };
        let otherwise = sides[1].first().map_or(exits[1], start_of);
        current.push(InstructionIr {
            address: first.address,
            size: (body_start(layer.mode, first.address) - first.address) as u32,
            bytes: first.bytes.as_str().into(),
            status: LiftStatus::Exact,
            effects: vec![Effect::Arm32Branch {
                target: otherwise,
                condition: Arm32Condition::Nzcv { code: held ^ 1 },
            }],
            pe_import: None,
        });
        blocks.push(IrBlock {
            start,
            successors: vec![body_start(layer.mode, first.address), otherwise],
            instructions: std::mem::take(&mut current),
        });
        for (side, exit) in sides.into_iter().zip(exits) {
            if let Some(first) = side.first() {
                let ends = side.last().is_some_and(ends_path);
                blocks.push(IrBlock {
                    start: start_of(first),
                    successors: if ends { Vec::new() } else { vec![exit] },
                    instructions: side,
                });
            }
        }
        start = join;
        index = end;
    }
    // A run at the end of the block falls through to the graph's own next
    // block.
    if !current.is_empty() || blocks.is_empty() {
        blocks.push(IrBlock {
            start,
            successors: block.successors,
            instructions: current,
        });
    }
    blocks
}
