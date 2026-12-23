use super::*;
use crate::x86_32_abi::tests::{block, graph};

const BASE: u64 = 0x1000;

/// The dispatch of `cmp eax, N; ja default`, `setup`, `jmp [eax*4 + table]`
/// at [`BASE`], with `data` right behind the jump. Code reaches to 0x2000.
fn dispatch(compare: &[u8], setup: &[u8], table: u32, data: &[u8]) -> Option<Dispatch> {
    // ja 0x1800
    let after = BASE + compare.len() as u64 + 6;
    let mut guard = compare.to_vec();
    guard.extend([0x0f, 0x87]);
    guard.extend(((0x1800 - after) as u32).to_le_bytes());
    let mut jump = setup.to_vec();
    jump.extend([0xff, 0x24, 0x85]);
    jump.extend(table.to_le_bytes());
    let behind = after + jump.len() as u64;
    let graph = graph(vec![
        block(BASE, &guard, &[after, 0x1800]),
        block(after, &jump, &[]),
    ]);
    let [.., compare, branch] = graph.blocks[0].instructions.as_slice() else {
        panic!("a guard");
    };
    infer(
        &graph,
        compare,
        branch,
        &|address| (BASE..0x2000).contains(&address),
        &|address, len| {
            let start = usize::try_from(address.checked_sub(behind)?).ok()?;
            Some((0x400 + start as u64, data.get(start..start + len)?.to_vec()))
        },
    )
}

fn words(rows: &[u32]) -> Vec<u8> {
    rows.iter().flat_map(|row| row.to_le_bytes()).collect()
}

/// cmp eax, 2
const COMPARE: &[u8] = &[0x83, 0xf8, 0x02];
/// Where the data starts behind `cmp; ja; jmp`, and with the map load.
const PLAIN: u32 = 0x1010;
const MAPPED: u32 = 0x1016;

fn targets(found: &Dispatch) -> Vec<u64> {
    found
        .evidence
        .entries
        .iter()
        .map(|entry| entry.target_address)
        .collect()
}

#[test]
fn a_table_right_behind_its_jump_is_read() {
    let found = dispatch(COMPARE, &[], PLAIN, &words(&[0x1100, 0x1200, 0x1100])).unwrap();
    assert_eq!(targets(&found), [0x1100, 0x1200, 0x1100]);
    assert_eq!(found.evidence.default_address, Some(0x1800));
    assert_eq!(found.evidence.table_address, u64::from(PLAIN));
}

#[test]
fn a_byte_map_names_the_rows() {
    // mov al, [eax + map]
    let mut setup = vec![0x8a, 0x80];
    setup.extend(MAPPED.to_le_bytes());
    let mut data = vec![1, 0, 1];
    data.extend(words(&[0x1100, 0x1200]));
    let found = dispatch(COMPARE, &setup, MAPPED + 3, &data).unwrap();
    assert_eq!(targets(&found), [0x1200, 0x1100, 0x1200]);
    let remap = found.evidence.index_remap.unwrap();
    assert_eq!(
        (remap.address, remap.bytes.as_str()),
        (u64::from(MAPPED), "010001")
    );
}

#[test]
fn a_table_elsewhere_or_with_a_bad_row_is_refused() {
    // Not right behind the jump.
    assert!(dispatch(COMPARE, &[], PLAIN + 4, &words(&[0x1100; 4])).is_none());
    // A row outside the code, into the table, or into the dispatch.
    for bad in [0x3000, PLAIN + 4, 0x1003] {
        assert!(dispatch(COMPARE, &[], PLAIN, &words(&[0x1100, bad, 0x1100])).is_none());
    }
    // Fewer rows than the bound admits.
    assert!(dispatch(COMPARE, &[], PLAIN, &words(&[0x1100, 0x1200])).is_none());
    // cmp ecx, 2: the bound is on another register.
    assert!(dispatch(&[0x83, 0xf9, 0x02], &[], PLAIN, &words(&[0x1100; 3])).is_none());
}
