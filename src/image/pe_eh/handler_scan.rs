//! A control-flow scan of one routine: every instruction reachable from its
//! entry, what leaves the routine, and what it writes.
//!
//! [`super::handler_flow`] follows each path and tracks values, so it cannot
//! read a routine with a data-dependent loop. This scan visits every
//! reachable instruction once and makes no claim about values. It reports
//! facts for a caller's policy: the transfers out, the memory writes by the
//! register they go through, and whether the routine keeps a plain stack
//! discipline. Anything it cannot classify ends the scan with a reason.

use std::collections::BTreeMap;

use iced_x86::{
    Code, Decoder, DecoderOptions, FlowControl, Instruction, InstructionInfoFactory, Mnemonic,
    OpKind, Register,
};

use super::handler_flow::routine_bytes;
use crate::ir::may_write;

const MAX_INSTRUCTIONS: usize = 512;
const MAX_DEPTH: i64 = 0x1_0000;
const HOME_SPACE: i64 = 0x20;

/// What the routine does with its stack, when the stack pointer changes only
/// by eight-byte pushes and pops and by adding or subtracting an immediate,
/// every join sees one depth, and every return finds the entry depth.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Stack {
    /// Every write through the stack pointer lands in the routine's own
    /// frame or in the home space above its return address.
    pub writes_in_frame: bool,
    /// The lowest stack address the routine takes as a value (LEA, or the
    /// stack pointer copied), as an entry displacement.
    pub lowest_address_taken: Option<i64>,
    /// The least room below the entry stack pointer at any call.
    pub shallowest_call: Option<i64>,
}

#[derive(Debug)]
pub(super) struct Scan {
    /// Direct calls and jumps that leave the routine: (target RVA, tail).
    pub direct: Vec<(u64, bool)>,
    /// Calls and jumps through an eight-byte slot at a RIP-relative
    /// address: (slot RVA, tail).
    pub slots: Vec<(u64, bool)>,
    /// Calls through a register or through other memory.
    pub computed_calls: u32,
    pub returns: bool,
    pub fast_fails: bool,
    /// Writes to RIP-relative addresses: (RVA, size).
    pub image_writes: Vec<(u64, u64)>,
    /// Writes through a register other than the stack pointer, to an
    /// absolute address, through a segment override, or implied by the
    /// instruction: (displacement, size).
    pub pointer_writes: Vec<(i64, u64)>,
    /// `None` when the routine does not keep the discipline [`Stack`] names.
    pub stack: Option<Stack>,
}

fn is_stack_pointer(register: Register) -> bool {
    register != Register::None && register.full_register() == Register::RSP
}

fn operand_size_prefix(bytes: &[u8]) -> bool {
    bytes
        .iter()
        .take_while(|byte| {
            matches!(
                **byte,
                0x66 | 0x67 | 0xf0 | 0xf2 | 0xf3 | 0x26 | 0x2e | 0x36 | 0x3e | 0x64 | 0x65
            )
        })
        .any(|byte| *byte == 0x66)
}

/// Scan the routine at `rva`. `unwind_end` is the end of its unwind row, if
/// it has one, and `max_body` the largest row accepted.
pub(super) fn scan<'data>(
    rva: u64,
    unwind_end: Option<u64>,
    max_body: u64,
    read_code: impl Fn(u64, u64) -> Option<(u64, &'data [u8])>,
) -> Result<Scan, &'static str> {
    let (_, bytes, end) = routine_bytes(rva, unwind_end, max_body, read_code)?;
    let inside = |target: u64| (rva..end).contains(&target);
    let mut found = Scan {
        direct: Vec::new(),
        slots: Vec::new(),
        computed_calls: 0,
        returns: false,
        fast_fails: false,
        image_writes: Vec::new(),
        pointer_writes: Vec::new(),
        stack: None,
    };
    let mut stack = Stack {
        writes_in_frame: true,
        lowest_address_taken: None,
        shallowest_call: None,
    };
    let mut disciplined = true;
    let mut info = InstructionInfoFactory::new();
    let mut depth_at: BTreeMap<u64, i64> = BTreeMap::new();
    let mut pending = vec![(rva, 0_i64)];
    while let Some((mut at, mut depth)) = pending.pop() {
        loop {
            if let Some(&seen) = depth_at.get(&at) {
                disciplined &= seen == depth;
                break;
            }
            depth_at.insert(at, depth);
            if depth_at.len() > MAX_INSTRUCTIONS {
                return Err("the routine exceeds the scan budget");
            }
            let offset = at
                .checked_sub(rva)
                .filter(|_| at < end)
                .ok_or("control leaves the routine without a transfer")?
                as usize;
            let mut decoder = Decoder::with_ip(64, &bytes[offset..], at, DecoderOptions::NONE);
            let instruction: Instruction = decoder.decode();
            if instruction.is_invalid() || instruction.next_ip() > end {
                return Err("an instruction is invalid or crosses the routine's end");
            }
            let next = instruction.next_ip();
            let flow = instruction.flow_control();
            if flow != FlowControl::Next
                && operand_size_prefix(&bytes[offset..offset + instruction.len()])
            {
                return Err("a control transfer carries an operand-size prefix");
            }
            match flow {
                FlowControl::Next => {}
                FlowControl::Return => {
                    if instruction.code() != Code::Retnq {
                        return Err("unsupported return");
                    }
                    disciplined &= depth == 0;
                    found.returns = true;
                    break;
                }
                FlowControl::ConditionalBranch => {
                    let target = instruction.near_branch_target();
                    if !instruction.code().is_jcc_short_or_near() || !inside(target) {
                        return Err("a conditional branch leaves the routine or is unsupported");
                    }
                    pending.push((target, depth));
                    at = next;
                    continue;
                }
                FlowControl::UnconditionalBranch | FlowControl::IndirectBranch => {
                    match instruction.op0_kind() {
                        OpKind::NearBranch64 => {
                            let target = instruction.near_branch_target();
                            if inside(target) {
                                at = target;
                                continue;
                            }
                            found.direct.push((target, true));
                        }
                        OpKind::Memory
                            if instruction.memory_base() == Register::RIP
                                && instruction.segment_prefix() == Register::None
                                && instruction.mnemonic() == Mnemonic::Jmp
                                && !instruction.is_jmp_far_indirect() =>
                        {
                            found
                                .slots
                                .push((instruction.memory_displacement64(), true));
                        }
                        _ => return Err("a computed jump"),
                    }
                    disciplined &= depth == 0;
                    break;
                }
                FlowControl::Call | FlowControl::IndirectCall => {
                    if instruction.mnemonic() != Mnemonic::Call
                        || instruction.is_call_far()
                        || instruction.is_call_far_indirect()
                    {
                        return Err("unsupported call");
                    }
                    match instruction.op0_kind() {
                        OpKind::NearBranch64 => {
                            found.direct.push((instruction.near_branch_target(), false));
                        }
                        OpKind::Memory
                            if instruction.memory_base() == Register::RIP
                                && instruction.segment_prefix() == Register::None =>
                        {
                            found
                                .slots
                                .push((instruction.memory_displacement64(), false));
                        }
                        OpKind::Register | OpKind::Memory => found.computed_calls += 1,
                        _ => return Err("unsupported call"),
                    }
                    stack.shallowest_call = Some(
                        stack
                            .shallowest_call
                            .map_or(depth, |least| least.min(depth)),
                    );
                    at = next;
                    continue;
                }
                FlowControl::Interrupt => {
                    if instruction.code() == Code::Int_imm8 && instruction.immediate8() == 0x29 {
                        found.fast_fails = true;
                    } else if instruction.code() != Code::Int3 {
                        return Err("unsupported interrupt");
                    }
                    break;
                }
                _ => return Err("unsupported control transfer"),
            }

            let used = info.info(&instruction);
            let mut writes_stack_pointer = false;
            for register in used.used_registers() {
                if !may_write(register.access()) {
                    continue;
                }
                let register = register.register();
                if register.is_segment_register()
                    || register.is_cr()
                    || register.is_dr()
                    || register.is_tr()
                {
                    return Err("the routine writes a register outside the general set");
                }
                writes_stack_pointer |= is_stack_pointer(register);
            }
            let explicit_memory = (0..instruction.op_count())
                .find(|&operand| instruction.op_kind(operand) == OpKind::Memory);
            let mnemonic = instruction.mnemonic();
            let register_operand = |operand: u32| {
                (instruction.op_kind(operand) == OpKind::Register)
                    .then(|| instruction.op_register(operand))
            };
            let immediate_operand = matches!(
                instruction.op_kind(1),
                OpKind::Immediate8
                    | OpKind::Immediate8to64
                    | OpKind::Immediate32
                    | OpKind::Immediate32to64
            );
            let before = depth;
            // The stack pointer.
            if mnemonic == Mnemonic::Push && instruction.stack_pointer_increment() == -8 {
                depth += 8;
            } else if mnemonic == Mnemonic::Pop
                && instruction.stack_pointer_increment() == 8
                && register_operand(0)
                    .is_some_and(|register| register.size() == 8 && !is_stack_pointer(register))
            {
                depth -= 8;
            } else if matches!(mnemonic, Mnemonic::Add | Mnemonic::Sub)
                && register_operand(0) == Some(Register::RSP)
                && immediate_operand
            {
                let by = instruction.immediate(1) as i64;
                let by = if mnemonic == Mnemonic::Sub {
                    by
                } else {
                    by.wrapping_neg()
                };
                depth = depth.saturating_add(by);
            } else if writes_stack_pointer {
                disciplined = false;
            }
            if !(0..=MAX_DEPTH).contains(&depth) {
                disciplined = false;
                depth = depth.clamp(0, MAX_DEPTH);
            }
            // The stack pointer taken as a value.
            let mut taken = None;
            if mnemonic == Mnemonic::Lea && is_stack_pointer(instruction.memory_base()) {
                taken = Some(if instruction.memory_index() == Register::None {
                    (instruction.memory_displacement64() as i64).saturating_sub(before)
                } else {
                    i64::MIN
                });
            } else if is_stack_pointer(instruction.memory_index())
                || (0..instruction.op_count()).any(|operand| {
                    register_operand(operand).is_some_and(is_stack_pointer)
                        && !(operand == 0
                            && matches!(mnemonic, Mnemonic::Add | Mnemonic::Sub)
                            && immediate_operand)
                })
            {
                taken = Some(-before);
            }
            if let Some(taken) = taken {
                stack.lowest_address_taken = Some(
                    stack
                        .lowest_address_taken
                        .map_or(taken, |least| least.min(taken)),
                );
            }
            // Memory writes. A push writes the slot it allocates.
            if mnemonic != Mnemonic::Push {
                let mut implied = used
                    .used_memory()
                    .iter()
                    .filter(|memory| may_write(memory.access()))
                    .count();
                if let Some(operand) = explicit_memory
                    && may_write(used.op_access(operand))
                {
                    implied = implied.saturating_sub(1);
                    let size = instruction.memory_size().size() as u64;
                    let displacement = instruction.memory_displacement64();
                    let base = instruction.memory_base();
                    if instruction.segment_prefix() != Register::None {
                        found.pointer_writes.push((displacement as i64, size));
                    } else if base == Register::RIP {
                        found.image_writes.push((displacement, size));
                    } else if is_stack_pointer(base) {
                        let start = (displacement as i64).saturating_sub(before);
                        let end = start.saturating_add(size as i64);
                        stack.writes_in_frame &= base == Register::RSP
                            && instruction.memory_index() == Register::None
                            && (end <= 0 || (start >= 8 && end <= 8 + HOME_SPACE));
                    } else {
                        found.pointer_writes.push((displacement as i64, size));
                    }
                }
                for _ in 0..implied {
                    found.pointer_writes.push((0, 0));
                }
            }
            at = next;
        }
    }
    found.stack = disciplined.then_some(stack);
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(code: &[u8]) -> Result<Scan, &'static str> {
        scan(
            0x1000,
            Some(0x1000 + code.len() as u64),
            512,
            |rva, length| {
                let at = rva.checked_sub(0x1000)? as usize;
                Some((0x400 + at as u64, code.get(at..at + length as usize)?))
            },
        )
    }

    #[test]
    fn a_loop_is_scanned_once_and_its_transfers_and_writes_are_listed() {
        // push rbx; sub rsp,0x20; xor ebx,ebx
        // top: mov [rsp+0x30],rbx; call [rip+0x100]; lea rcx,[rsp+0x38]
        //      call 0x3000; inc ebx; cmp ebx,2; jl top
        // mov [rip+0x200],eax; add rsp,0x20; pop rbx; ret
        let code = [
            0x53, 0x48, 0x83, 0xec, 0x20, 0x33, 0xdb, 0x48, 0x89, 0x5c, 0x24, 0x30, 0xff, 0x15,
            0x00, 0x01, 0x00, 0x00, 0x48, 0x8d, 0x4c, 0x24, 0x38, 0xe8, 0xe4, 0x1f, 0x00, 0x00,
            0xff, 0xc3, 0x83, 0xfb, 0x02, 0x7c, 0xe4, 0x89, 0x05, 0x00, 0x02, 0x00, 0x00, 0x48,
            0x83, 0xc4, 0x20, 0x5b, 0xc3,
        ];
        let found = run(&code).unwrap();
        assert_eq!(found.slots, [(0x1112, false)]);
        assert_eq!(found.direct, [(0x3000, false)]);
        assert_eq!(found.computed_calls, 0);
        assert!(found.returns && !found.fast_fails);
        assert_eq!(found.image_writes, [(0x1229, 4)]);
        assert!(found.pointer_writes.is_empty());
        // [rsp+0x30] at depth 0x28 is the home slot at entry+8, and the LEA
        // takes entry+0x10.
        assert_eq!(
            found.stack,
            Some(Stack {
                writes_in_frame: true,
                lowest_address_taken: Some(0x10),
                shallowest_call: Some(0x28),
            })
        );
    }

    #[test]
    fn writes_and_stack_use_outside_the_discipline_are_reported_not_assumed() {
        // mov [rcx+0x48],eax; ret
        assert_eq!(
            run(&[0x89, 0x41, 0x48, 0xc3]).unwrap().pointer_writes,
            [(0x48, 4)]
        );
        // mov [rsp],rax; ret: the return address
        assert!(
            !run(&[0x48, 0x89, 0x04, 0x24, 0xc3])
                .unwrap()
                .stack
                .unwrap()
                .writes_in_frame
        );
        // mov rsp,rbp; ret
        assert_eq!(run(&[0x48, 0x8b, 0xe5, 0xc3]).unwrap().stack, None);
        // push rax; ret: unbalanced
        assert_eq!(run(&[0x50, 0xc3]).unwrap().stack, None);
        // 66 50: push ax moves the stack pointer by two
        assert_eq!(run(&[0x66, 0x50, 0xc3]).unwrap().stack, None);
        // rep stosb; ret writes through RDI
        assert_eq!(run(&[0xf3, 0xaa, 0xc3]).unwrap().pointer_writes.len(), 1);
        // call rax; ret
        assert_eq!(run(&[0xff, 0xd0, 0xc3]).unwrap().computed_calls, 1);
        // jmp rax, syscall, mov cr0,rax, falling off the end
        assert_eq!(run(&[0xff, 0xe0]).unwrap_err(), "a computed jump");
        assert!(run(&[0x0f, 0x05, 0xc3]).is_err());
        assert!(run(&[0x0f, 0x22, 0xc0, 0xc3]).is_err());
        assert!(run(&[0x90]).is_err());
        // int 0x29 ends a path
        assert!(
            run(&[0xb9, 0x02, 0x00, 0x00, 0x00, 0xcd, 0x29])
                .unwrap()
                .fast_fails
        );
    }
}
