//! What the Thumb continuation does first with each VFP result lane.
//!
//! The proof is local to a call site and assumes an ordinary return, successful
//! instructions and the recorded control flow. It never assumes that BLX's
//! target is known or that the set of callers is closed. A live lane at the
//! next call or return can still be passed on, including in a tail call.
//! Those boundaries, loops, unmodeled effects and incomplete edges cannot
//! justify a discarded result or a source-level prototype.

use std::collections::{BTreeMap, BTreeSet};

use crate::ir::{
    CallConvention, ControlTarget, Effect, FunctionIr, InstructionIr, LiftStatus, Value,
};
use serde::Serialize;

#[path = "arm_vfp_paths.rs"]
pub(crate) mod paths;

const MAX_SITES: usize = 128;
const MAX_STEPS: usize = 65536;
const MAX_DEPTH: usize = 96;

// A lane can reach several first observations on different paths.
const READ: u8 = 1;
const WRITE: u8 = 2;
const RETURN: u8 = 4;
const CALL: u8 = 8;
const UNKNOWN: u8 = 16;

type Lanes = [u8; 8];

#[derive(Debug, Serialize)]
pub(crate) struct Site {
    pub address: u64,
    pub direct_target: Option<u64>,
    /// Bit n always means S<n>. A double access touches both aliases.
    pub read_on_all_paths: u8,
    pub overwritten_before_read_on_all_paths: u8,
    pub possible_read: u8,
    pub possible_overwrite: u8,
    pub reaches_return: u8,
    pub reaches_next_call: u8,
    pub unresolved: u8,
}

impl Site {
    fn new(address: u64, direct_target: Option<u64>, lanes: Lanes) -> Self {
        let mask = |pred: &dyn Fn(u8) -> bool| {
            lanes
                .iter()
                .enumerate()
                .fold(0u8, |m, (n, &v)| if pred(v) { m | (1 << n) } else { m })
        };
        Self {
            address,
            direct_target,
            read_on_all_paths: mask(&|v| v == READ),
            overwritten_before_read_on_all_paths: mask(&|v| v == WRITE),
            possible_read: mask(&|v| v & READ != 0),
            possible_overwrite: mask(&|v| v & WRITE != 0),
            reaches_return: mask(&|v| v & RETURN != 0),
            reaches_next_call: mask(&|v| v & CALL != 0),
            unresolved: mask(&|v| v & UNKNOWN != 0),
        }
    }
}

/// Reject a partial slice rather than treating a write of a few bits as a
/// kill of an entire lane. Implicit whole-root fallback accesses use a
/// sentinel width of 128 in arm_vectors and are not lane evidence.
fn lanes(root: &str, lo: u16, bits: u16) -> Option<u8> {
    let d = match root {
        "arm_d0" => 0,
        "arm_d1" => 2,
        "arm_d2" => 4,
        "arm_d3" => 6,
        _ => return Some(0),
    };
    Some(match (lo, bits) {
        (0, 32) => 1 << d,
        (32, 32) => 2 << d,
        (0, 64) => 3 << d,
        _ => return None,
    })
}

fn call(i: &InstructionIr) -> Option<&ControlTarget> {
    match &i.effects[..] {
        [
            Effect::AbiCall {
                target,
                convention: CallConvention::Aapcs32 | CallConvention::Aapcs32Vfp,
                ..
            },
        ] => Some(target),
        _ => None,
    }
}

#[derive(Clone, Copy)]
struct Node {
    first: Lanes,
    next: [Option<u64>; 2],
}

impl Node {
    fn stop(kind: u8) -> Self {
        Self {
            first: [kind; 8],
            next: [None; 2],
        }
    }
}

/// Build successors from the lifted transfers, including both arms of a
/// conditional. Do not follow an apparent fallthrough across a missing
/// edge. Only a plain register or memory operation can fall through.
fn node(i: &InstructionIr, schema: u32) -> Option<Node> {
    if call(i).is_some() {
        return Some(Node::stop(CALL));
    }
    if i.status != LiftStatus::Exact || i.effects.is_empty() {
        return None;
    }
    let after = i.address.checked_add(u64::from(i.size))?;
    let mut next = [Some(after), None];
    let mut first = [0; 8];
    let mut terminal = false;
    for effect in &i.effects {
        if terminal {
            return None;
        }
        match effect {
            Effect::Arm32Return { .. } => {
                terminal = true;
                for v in &mut first {
                    if *v == 0 {
                        *v = RETURN;
                    }
                }
                next = [None; 2];
                continue;
            }
            Effect::Branch {
                target: ControlTarget::Direct { address },
                condition: None,
            } => {
                next = [Some(*address), None];
                terminal = true;
                continue;
            }
            Effect::Arm32Branch { target, .. } => {
                next = [Some(*target), Some(after)];
                terminal = true;
                continue;
            }
            Effect::Branch { .. }
            | Effect::Opaque { .. }
            | Effect::Call { .. }
            | Effect::AbiCall { .. }
            | Effect::Arm32System { .. }
            | Effect::Write {
                value: Value::Select { .. },
                ..
            } => return None,
            Effect::Nop => continue,
            _ => {}
        }
        let mut read = Some(0u8);
        let mut write = Some(0u8);
        if !super::arm_vectors::accesses(
            effect,
            schema,
            &mut |name, lo, bits, _| {
                read = read.and_then(|v| Some(v | lanes(name, lo, bits)?));
            },
            &mut |name, lo, bits, conditional| {
                write = write.and_then(|v| {
                    let mask = lanes(name, lo, bits)?;
                    (!conditional || mask == 0).then_some(v | mask)
                });
            },
        ) {
            return None;
        }
        let (r, w) = (read?, write?);
        for (n, v) in first.iter_mut().enumerate() {
            if *v == 0 {
                if r & (1 << n) != 0 {
                    *v = READ;
                } else if w & (1 << n) != 0 {
                    *v = WRITE;
                }
            }
        }
    }
    Some(Node { first, next })
}

struct Walk {
    nodes: BTreeMap<u64, Node>,
    done: BTreeMap<u64, Lanes>,
    path: BTreeSet<u64>,
    steps: usize,
}

impl Walk {
    fn visit(&mut self, pc: u64) -> Lanes {
        if let Some(&memo) = self.done.get(&pc) {
            return memo;
        }
        let Some(&step) = self.nodes.get(&pc) else {
            return [UNKNOWN; 8];
        };
        if self.steps == 0 || self.path.len() >= MAX_DEPTH || !self.path.insert(pc) {
            return [UNKNOWN; 8];
        }
        self.steps -= 1;
        let mut result = step.first;
        if result.contains(&0) {
            let mut behind = [0u8; 8];
            for target in step.next.into_iter().flatten() {
                let next = self.visit(target);
                for (x, y) in behind.iter_mut().zip(next) {
                    *x |= y;
                }
            }
            for (x, y) in result.iter_mut().zip(behind) {
                if *x == 0 {
                    *x = if y == 0 { UNKNOWN } else { y };
                }
            }
        }
        self.path.remove(&pc);
        // A cut in a loop may have depended on this particular path.
        if !result.iter().any(|&v| v & UNKNOWN != 0) {
            self.done.insert(pc, result);
        }
        result
    }
}

fn sites(ir: &FunctionIr) -> Option<Vec<Site>> {
    let mut walk = Walk {
        nodes: BTreeMap::new(),
        done: BTreeMap::new(),
        path: BTreeSet::new(),
        steps: MAX_STEPS,
    };
    let mut roots = Vec::new();
    for block in &ir.blocks {
        for (index, i) in block.instructions.iter().enumerate() {
            let mut step = node(i, ir.schema_version).unwrap_or_else(|| Node::stop(UNKNOWN));
            let after = i.address.checked_add(u64::from(i.size))?;
            let follows = |target| match block.instructions.get(index + 1) {
                Some(n) => n.address == target,
                None => block.successors.contains(&target),
            };
            if let Some(target) = call(i) {
                if roots.len() >= MAX_SITES {
                    return None;
                }
                let dest = match target {
                    ControlTarget::Direct { address } => Some(*address),
                    ControlTarget::Indirect { .. } => None,
                };
                roots.push((i.address, dest, follows(after).then_some(after)));
            }
            if step.next.iter().flatten().any(|&addr| !follows(addr)) {
                step = Node::stop(UNKNOWN);
            }
            if walk.nodes.insert(i.address, step).is_some() {
                return None;
            }
        }
    }
    if roots.is_empty() {
        return None;
    }
    Some(
        roots
            .into_iter()
            .map(|(at, dest, start)| {
                let state = start.map_or([UNKNOWN; 8], |pc| walk.visit(pc));
                Site::new(at, dest, state)
            })
            .collect(),
    )
}

#[derive(Debug, Serialize)]
pub(crate) struct ExitStore {
    return_address: u64,
    s0_definition: u64,
    s0_store: u64,
}

/// A constructive alternative to guessing whether a stored float is
/// returned. Identify a definition, an actual 32-bit store of S0 and a
/// return still holding those same bits. Scope is one straight-line block.
/// The store is an event, not an assertion about memory at a later time.
fn exit_store(block: &[InstructionIr], schema: u32) -> Option<ExitStore> {
    use crate::ir::Location;
    let (ret, before) = block.split_last()?;
    if node(ret, schema)?.first != [RETURN; 8] {
        return None;
    }
    let mut store = None;
    let mut next = ret.address;
    for i in before.iter().rev() {
        if i.address.checked_add(u64::from(i.size))? != next
            || node(i, schema)?.next != [Some(next), None]
        {
            return None;
        }
        next = i.address;
        let mut writes = Some(0u8);
        for effect in &i.effects {
            // node() has excluded unmodeled and conditional vector writes.
            if !super::arm_vectors::accesses(
                effect,
                schema,
                &mut |_, _, _, _| {},
                &mut |name, lo, bits, _| {
                    writes = writes.and_then(|w| Some(w | lanes(name, lo, bits)?));
                },
            ) {
                return None;
            }
        }
        if writes? & 1 != 0 {
            return Some(ExitStore {
                return_address: ret.address,
                s0_definition: i.address,
                s0_store: store?,
            });
        }
        if store.is_none()
            && let [
                Effect::Write {
                    destination: Location::Memory { bits: 32, .. },
                    value: Value::Read { location },
                    ..
                },
            ] = &i.effects[..]
            && let Location::Register { slice } = location.as_ref()
            && lanes(&slice.root, u16::from(slice.low_bit), u16::from(slice.bits)) == Some(1)
        {
            store = Some(i.address);
        }
    }
    None
}

#[derive(Debug, Serialize)]
pub(crate) struct Evidence {
    pub sites: Vec<Site>,
    pub stores_at_returns: Vec<ExitStore>,
}

pub(crate) fn for_graph(graph: &crate::analysis::FunctionGraph) -> Option<Evidence> {
    if graph.architecture != "arm" || graph.arm_mode != Some(crate::arm32::ArmMode::Thumb) {
        return None;
    }
    let profile = super::profile::for_graph(super::profile::current(), graph);
    let ir = crate::ir::lift_function_for_profile(graph, profile);
    let stores_at_returns = ir
        .blocks
        .iter()
        .filter_map(|b| exit_store(&b.instructions, ir.schema_version))
        .take(MAX_SITES)
        .collect::<Vec<_>>();
    let sites = sites(&ir).unwrap_or_default();
    if sites.is_empty() && stores_at_returns.is_empty() {
        return None;
    }
    Some(Evidence {
        sites,
        stores_at_returns,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decompile::shared_returns_tests::{Cpu, decompile};

    const PUSH: u16 = 0xb510;
    const BLX: u16 = 0x4798; // r3
    const POP: u16 = 0xbd10;

    pub(super) fn fixture(words: &[u16]) -> FunctionIr {
        let bytes = words
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect::<Vec<_>>();
        decompile(Cpu::Thumb, &bytes).ir
    }

    #[test]
    fn thumb_vfp_direct_reads_only_the_stored_single() {
        // BL to the BX LR at +12, then VSTR S0, [R0].
        let ir = fixture(&[PUSH, 0xf000, 0xf803, 0xed80, 0x0a00, POP, 0x4770]);
        let evidence = sites(&ir).expect("recorded call");
        let s = &evidence[0];
        assert_eq!(s.direct_target, Some(ir.entry + 12));
        assert_eq!(s.read_on_all_paths, 1, "{s:?}");
        assert_eq!(s.overwritten_before_read_on_all_paths, 0);
    }

    #[test]
    fn thumb_vfp_indirect_overwrite_does_not_consume_prior_lane() {
        // VLDR S0, [R0] then VSTR D0, [R0]. Only the old S1 is read.
        let ir = fixture(&[PUSH, BLX, 0xed90, 0x0a00, 0xed80, 0x0b00, POP]);
        let evidence = sites(&ir).expect("recorded BLX");
        let s = &evidence[0];
        assert_eq!(s.direct_target, None);
        assert_eq!(s.read_on_all_paths, 2, "{s:?} {ir:?}");
        assert_eq!(s.overwritten_before_read_on_all_paths, 1, "{s:?}");
        assert_eq!(s.possible_read & 1, 0);
    }

    #[test]
    fn thumb_vfp_operand_read_wins_over_same_instruction_write() {
        // VADD S0, S0, S2 reads both, then writes S0.
        let ir = fixture(&[PUSH, BLX, 0xee30, 0x0a01, POP]);
        let evidence = sites(&ir).expect("recorded BLX");
        let s = &evidence[0];
        assert_eq!(s.read_on_all_paths, 5, "{s:?}");
        assert_eq!(s.overwritten_before_read_on_all_paths, 0);
    }

    #[test]
    fn thumb_vfp_another_call_is_a_boundary_not_a_kill() {
        let ir = fixture(&[PUSH, BLX, BLX, 0xed90, 0x0a00, POP]);
        let evidence = sites(&ir).expect("recorded BLX");
        assert_eq!(evidence.len(), 2);
        assert_eq!(evidence[0].reaches_next_call, 255);
        assert_eq!(evidence[0].overwritten_before_read_on_all_paths, 0);
        assert_eq!(evidence[1].overwritten_before_read_on_all_paths, 1);
    }

    #[test]
    fn thumb_vfp_a_conditional_read_is_not_a_proven_result() {
        // BEQ skips the first store. The other path overwrites S0.
        let ir = fixture(&[
            PUSH, BLX, 0x2800, 0xd001, 0xed80, 0x0a00, 0xed90, 0x0a00, POP,
        ]);
        let evidence = sites(&ir).expect("recorded BLX");
        let s = &evidence[0];
        assert_eq!(
            s.read_on_all_paths | s.overwritten_before_read_on_all_paths,
            0,
            "{s:?}"
        );
        assert_eq!(s.possible_read & s.possible_overwrite, 1, "{s:?} {ir:?}");
    }

    #[test]
    fn thumb_vfp_cut_edges_and_opaque_instructions_stay_open() {
        let mut ir = fixture(&[PUSH, BLX, 0xed80, 0x0a00, POP]);
        let store = ir.entry + 4;
        let op = ir
            .blocks
            .iter_mut()
            .flat_map(|b| b.instructions.iter_mut())
            .find(|i| i.address == store)
            .unwrap();
        op.status = LiftStatus::Opaque;
        let evidence = sites(&ir).unwrap();
        assert_eq!(evidence[0].unresolved, 255);
        assert_eq!(evidence[0].read_on_all_paths, 0);
        let mut walk = Walk {
            nodes: BTreeMap::from([(
                4,
                Node {
                    first: [0; 8],
                    next: [Some(4), None],
                },
            )]),
            done: BTreeMap::new(),
            path: BTreeSet::new(),
            steps: MAX_STEPS,
        };
        assert_eq!(walk.visit(4), [UNKNOWN; 8]);
        assert_eq!(walk.visit(6), [UNKNOWN; 8]);
    }

    #[test]
    fn thumb_vfp_proves_store_and_exit_are_the_same_bits() {
        // VDIV S0, S0, S2 then VSTR S0, [R0, #164].
        let ir = fixture(&[PUSH, BLX, 0xee80, 0x0a01, 0xed80, 0x0a29, POP]);
        let witness = ir
            .blocks
            .iter()
            .find_map(|b| exit_store(&b.instructions, ir.schema_version))
            .unwrap();
        assert_eq!(witness.s0_definition, ir.entry + 4);
        assert_eq!(witness.s0_store, ir.entry + 8);
        assert_eq!(witness.return_address, ir.entry + 12);
        for intervening in [&[0xed90, 0x0a00][..], &[BLX][..], &[0xee30, 0x0a01][..]] {
            let mut words = vec![PUSH, BLX, 0xee80, 0x0a01, 0xed80, 0x0a29];
            words.extend_from_slice(intervening);
            words.push(POP);
            let ir = fixture(&words);
            assert!(
                ir.blocks
                    .iter()
                    .all(|b| exit_store(&b.instructions, ir.schema_version).is_none())
            );
        }
    }
}
