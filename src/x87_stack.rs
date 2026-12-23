//! The x87 register stack: what each x87 instruction reads and changes, and
//! the stack a routine takes from its caller and leaves for it.

use std::collections::HashMap;

use iced_x86::{CpuidFeature, Instruction, Mnemonic, OpKind, Register};

use crate::analysis::{Block, FunctionGraph};
use crate::x86_32_abi::decode;

/// What one x87 instruction reads and changes. `reads` is the depth it needs
/// (the deepest ST(i) it reads, plus one); `pops` and `pushes` change the
/// depth.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StackEffect {
    pub(crate) reads: u8,
    pub(crate) pops: u8,
    pub(crate) pushes: u8,
}

/// `None` when the instruction is not x87. `Some(None)` when it is, but its
/// effect on the stack is not modeled.
pub(crate) fn stack_effect(instruction: &Instruction) -> Option<Option<StackEffect>> {
    let st = st_depth(instruction);
    let one = st.max(1);
    // A register form with no operands names ST(1) (or ST(0), ST(1)) implicitly.
    let implicit = if instruction.op_count() == 0 { 2 } else { one };
    let (reads, pops, pushes) = match instruction.mnemonic() {
        Mnemonic::Wait
        | Mnemonic::Fnop
        | Mnemonic::Fnstcw
        | Mnemonic::Fstcw
        | Mnemonic::Fldcw
        | Mnemonic::Fnstsw
        | Mnemonic::Fstsw
        | Mnemonic::Fnclex
        | Mnemonic::Fclex
        | Mnemonic::Fnstenv
        | Mnemonic::Fstenv => (0, 0, 0),
        Mnemonic::Fninit
        | Mnemonic::Finit
        | Mnemonic::Fincstp
        | Mnemonic::Fdecstp
        | Mnemonic::Ffree
        | Mnemonic::Ffreep
        | Mnemonic::Frstor
        | Mnemonic::Fldenv
        | Mnemonic::Fnsave
        | Mnemonic::Fsave
        | Mnemonic::Fxrstor => return Some(None),
        Mnemonic::Fld
        | Mnemonic::Fild
        | Mnemonic::Fbld
        | Mnemonic::Fld1
        | Mnemonic::Fldz
        | Mnemonic::Fldpi
        | Mnemonic::Fldl2e
        | Mnemonic::Fldl2t
        | Mnemonic::Fldlg2
        | Mnemonic::Fldln2 => (st, 0, 1),
        Mnemonic::Fst | Mnemonic::Fist => (one, 0, 0),
        Mnemonic::Fstp | Mnemonic::Fistp | Mnemonic::Fisttp | Mnemonic::Fbstp => (one, 1, 0),
        Mnemonic::Fxch
        | Mnemonic::Fadd
        | Mnemonic::Fsub
        | Mnemonic::Fsubr
        | Mnemonic::Fmul
        | Mnemonic::Fdiv
        | Mnemonic::Fdivr
        | Mnemonic::Fcom
        | Mnemonic::Fucom
        | Mnemonic::Fcomi
        | Mnemonic::Fucomi
        | Mnemonic::Fcmovb
        | Mnemonic::Fcmove
        | Mnemonic::Fcmovbe
        | Mnemonic::Fcmovu
        | Mnemonic::Fcmovnb
        | Mnemonic::Fcmovne
        | Mnemonic::Fcmovnbe
        | Mnemonic::Fcmovnu => (implicit, 0, 0),
        Mnemonic::Faddp
        | Mnemonic::Fsubp
        | Mnemonic::Fsubrp
        | Mnemonic::Fmulp
        | Mnemonic::Fdivp
        | Mnemonic::Fdivrp
        | Mnemonic::Fcomp
        | Mnemonic::Fucomp
        | Mnemonic::Fcomip
        | Mnemonic::Fucomip => (implicit, 1, 0),
        Mnemonic::Fiadd
        | Mnemonic::Fisub
        | Mnemonic::Fisubr
        | Mnemonic::Fimul
        | Mnemonic::Fidiv
        | Mnemonic::Fidivr
        | Mnemonic::Ficom => (1, 0, 0),
        Mnemonic::Ficomp => (1, 1, 0),
        Mnemonic::Fcompp | Mnemonic::Fucompp => (2, 2, 0),
        Mnemonic::Fchs
        | Mnemonic::Fabs
        | Mnemonic::Fsqrt
        | Mnemonic::Fsin
        | Mnemonic::Fcos
        | Mnemonic::Frndint
        | Mnemonic::F2xm1
        | Mnemonic::Fxam
        | Mnemonic::Ftst => (1, 0, 0),
        Mnemonic::Fprem | Mnemonic::Fprem1 | Mnemonic::Fscale => (2, 0, 0),
        Mnemonic::Fptan | Mnemonic::Fxtract | Mnemonic::Fsincos => (1, 0, 1),
        Mnemonic::Fpatan | Mnemonic::Fyl2x | Mnemonic::Fyl2xp1 => (2, 1, 0),
        _ => {
            let x87 = instruction.cpuid_features().iter().any(|feature| {
                matches!(
                    feature,
                    CpuidFeature::FPU | CpuidFeature::FPU287 | CpuidFeature::FPU387
                )
            });
            return x87.then_some(None);
        }
    };
    Some(Some(StackEffect {
        reads,
        pops,
        pushes,
    }))
}

/// The depth the register operands of `instruction` need: the deepest ST(i)
/// among them, plus one. Zero when no operand is an ST register.
fn st_depth(instruction: &Instruction) -> u8 {
    (0..instruction.op_count())
        .filter(|&index| instruction.op_kind(index) == OpKind::Register)
        .filter_map(|index| st_index(instruction.op_register(index)))
        .map(|index| index + 1)
        .max()
        .unwrap_or(0)
}

pub(crate) fn st_index(register: Register) -> Option<u8> {
    const ST: [Register; 8] = [
        Register::ST0,
        Register::ST1,
        Register::ST2,
        Register::ST3,
        Register::ST4,
        Register::ST5,
        Register::ST6,
        Register::ST7,
    ];
    ST.iter()
        .position(|&st| st == register)
        .map(|index| index as u8)
}

/// The x87 stack a routine takes from its caller and leaves for it, as
/// `(takes, gives)`: a walk from the entry with depth 0 over the graph's
/// blocks. `nested` gives the same pair for a direct callee, `None` when it
/// is not proven. `None` for the routine when the walk cannot prove it: an
/// unknown effect, a flow it does not follow, depths that disagree at a join
/// or at a return, or a depth outside 0..=8.
pub(crate) fn summary(
    graph: &FunctionGraph,
    nested: &mut dyn FnMut(u64) -> Option<(u8, u8)>,
) -> Option<(u8, u8)> {
    let blocks: HashMap<u64, &Block> = graph
        .blocks
        .iter()
        .map(|block| (block.start, block))
        .collect();
    let mut depths: HashMap<u64, i32> = HashMap::from([(graph.entry, 0)]);
    let mut work = vec![graph.entry];
    // The lowest and highest depth seen, and the depth at every return.
    let (mut low, mut high, mut exit) = (0i32, 0i32, None::<i32>);
    while let Some(start) = work.pop() {
        let block = blocks.get(&start)?;
        let mut depth = depths[&start];
        for record in &block.instructions {
            let instruction = decode(record)?;
            match &*record.flow {
                "call" => {
                    let target = instruction.near_branch_target();
                    if instruction.op0_kind() != OpKind::NearBranch32
                        || target == instruction.next_ip()
                    {
                        return None;
                    }
                    let (takes, gives) = nested(target)?;
                    low = low.min(depth - i32::from(takes));
                    depth += i32::from(gives) - i32::from(takes);
                    high = high.max(depth);
                }
                "next" | "branch" | "conditional_branch" | "return" => {
                    if let Some(effect) = stack_effect(&instruction) {
                        let effect = effect?;
                        let needed = effect.reads.max(effect.pops);
                        low = low.min(depth - i32::from(needed));
                        depth += i32::from(effect.pushes) - i32::from(effect.pops);
                        high = high.max(depth);
                    }
                }
                _ => return None,
            }
        }
        let last = block.instructions.last()?;
        if &*last.flow == "return" {
            if exit.is_some_and(|known| known != depth) {
                return None;
            }
            exit = Some(depth);
            continue;
        }
        if block.successors.is_empty() {
            // A call that never returns ends its path; nothing else does.
            if &*last.flow == "call" {
                continue;
            }
            return None;
        }
        for successor in block.successors.iter() {
            match depths.get(successor) {
                Some(&known) if known != depth => return None,
                Some(_) => {}
                None => {
                    depths.insert(*successor, depth);
                    work.push(*successor);
                }
            }
        }
    }
    let exit = exit?;
    let takes = -low;
    let gives = exit - low;
    let height = high - low;
    let fits = |count: i32| (0..=8).contains(&count);
    (fits(takes) && fits(gives) && fits(height)).then_some((takes as u8, gives as u8))
}

#[cfg(test)]
mod tests {
    use iced_x86::{Decoder, DecoderOptions};

    use super::*;
    use crate::x86_32_abi::tests::{block, graph};

    fn effect(code: &[u8]) -> Option<Option<(u8, u8, u8)>> {
        let instruction = Decoder::with_ip(32, code, 0, DecoderOptions::NONE).decode();
        stack_effect(&instruction)
            .map(|found| found.map(|effect| (effect.reads, effect.pops, effect.pushes)))
    }

    /// An instruction's bytes and what it reads, pops and pushes.
    type Form = (&'static [u8], (u8, u8, u8));

    #[test]
    fn each_x87_form_reads_and_changes_the_stack_as_its_table_says() {
        let table: &[Form] = &[
            (&[0xd9, 0x45, 0x08], (0, 0, 1)), // fld dword [ebp+8]
            (&[0xdb, 0x45, 0x08], (0, 0, 1)), // fild dword [ebp+8]
            (&[0xdd, 0x45, 0x08], (0, 0, 1)), // fld qword [ebp+8]
            (&[0xd9, 0x5d, 0x08], (1, 1, 0)), // fstp dword [ebp+8]
            (&[0xd9, 0x55, 0x08], (1, 0, 0)), // fst dword [ebp+8]
            (&[0xd8, 0x45, 0x08], (1, 0, 0)), // fadd dword [ebp+8]
            (&[0xde, 0xc1], (2, 1, 0)),       // faddp st(1), st(0)
            (&[0xd8, 0xd9], (2, 1, 0)),       // fcomp st(1)
            (&[0xde, 0xd9], (2, 2, 0)),       // fcompp
            (&[0xd9, 0xc9], (2, 0, 0)),       // fxch st(1)
            (&[0xd9, 0xe0], (1, 0, 0)),       // fchs
            (&[0xd9, 0xee], (0, 0, 1)),       // fldz
            (&[0xd9, 0xff], (1, 0, 0)),       // fcos
            (&[0x9b], (0, 0, 0)),             // wait
            (&[0xdf, 0xe0], (0, 0, 0)),       // fnstsw ax
            (&[0xd9, 0x7d, 0x08], (0, 0, 0)), // fnstcw [ebp+8]
            (&[0xdb, 0xe2], (0, 0, 0)),       // fnclex
        ];
        for (code, expected) in table {
            assert_eq!(effect(code), Some(Some(*expected)), "{code:02x?}");
        }
    }

    #[test]
    fn unmodeled_x87_is_unknown_and_other_code_is_not_x87() {
        assert_eq!(effect(&[0xd9, 0xf7]), Some(None)); // fincstp
        assert_eq!(effect(&[0xdb, 0xe3]), Some(None)); // fninit
        assert_eq!(effect(&[0x89, 0xd8]), None); // mov eax, ebx
    }

    #[test]
    fn a_wait_and_a_popped_fistp_take_one_and_give_nothing() {
        // sub esp,8; fistp qword [esp]; wait; pop eax; pop edx; ret
        let code = [0x83, 0xec, 0x08, 0xdf, 0x3c, 0x24, 0x9b, 0x58, 0x5a, 0xc3];
        let graph = graph(vec![block(0x1000, &code, &[])]);
        assert_eq!(summary(&graph, &mut |_| None), Some((1, 0)));
    }

    #[test]
    fn a_load_from_an_absolute_address_gives_one() {
        // fld tbyte [0x00402000]; ret
        let code = [0xdb, 0x2d, 0x00, 0x20, 0x40, 0x00, 0xc3];
        let graph = graph(vec![block(0x1000, &code, &[])]);
        assert_eq!(summary(&graph, &mut |_| None), Some((0, 1)));
    }

    #[test]
    fn a_function_that_takes_and_gives_one_is_one_one() {
        // fcos; ret
        let code = [0xd9, 0xff, 0xc3];
        let graph = graph(vec![block(0x1000, &code, &[])]);
        assert_eq!(summary(&graph, &mut |_| None), Some((1, 1)));
    }

    #[test]
    fn a_function_without_x87_is_neutral() {
        // mov eax, ebx; ret
        let code = [0x89, 0xd8, 0xc3];
        let graph = graph(vec![block(0x1000, &code, &[])]);
        assert_eq!(summary(&graph, &mut |_| None), Some((0, 0)));
    }

    #[test]
    fn depths_that_join_unequally_are_unknown() {
        // 0x1000: jz 0x1004; 0x1002: fld1; 0x1004: ret
        let graph = graph(vec![
            block(0x1000, &[0x74, 0x02], &[0x1002, 0x1004]),
            block(0x1002, &[0xd9, 0xe8], &[0x1004]),
            block(0x1004, &[0xc3], &[]),
        ]);
        assert_eq!(summary(&graph, &mut |_| None), None);
    }
}
