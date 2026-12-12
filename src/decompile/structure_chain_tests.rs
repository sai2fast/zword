//! A region two tests lead to, printed once under the use-types layer.

use crate::decompile::emit::tests::{check_traces, run_profile, side, text};
use crate::decompile::profile;
use crate::decompile::ssa_build::tests::{
    absolute, block, branch, compare, constant, function, read, store, write,
};
use crate::decompile::structure_check::{TextCheck, check};
use crate::ir::{Effect, FunctionIr};

/// ```c
/// if (rcx == 0) goto shared;          // 0
/// if (rdx == 0) goto shared;          // 2
/// return 2;                           // 4
/// shared: if (r8 == 0) g = 1;         // 0x20, 0x22
/// return 1;                           // 0x30
/// ```
fn two_tests_one_region() -> FunctionIr {
    let ret = || Effect::Return { stack_pop_bytes: 0 };
    function(vec![
        block(
            0,
            &[0x20, 2],
            vec![compare(read("rcx"), constant(0)), branch(0x20, Some("e"))],
        ),
        block(
            2,
            &[0x20, 4],
            vec![compare(read("rdx"), constant(0)), branch(0x20, Some("e"))],
        ),
        block(4, &[], vec![write("rax", constant(2)), ret()]),
        block(
            0x20,
            &[0x30, 0x22],
            vec![compare(read("r8"), constant(0)), branch(0x30, Some("ne"))],
        ),
        block(
            0x22,
            &[0x30],
            vec![store(absolute(0x9000), constant(1)), branch(0x30, None)],
        ),
        block(0x30, &[], vec![write("rax", constant(1)), ret()]),
    ])
}

#[test]
fn a_region_two_tests_lead_to_prints_once() {
    let ir = two_tests_one_region();
    let current = profile::current_alone();
    for selected in [current, profile::without_use_types(current)] {
        let output = run_profile(&ir, Some(side("pe", "x86_64")), selected);
        let printed = text(&output);
        assert_eq!(
            check_traces("two_tests_one_region", &ir, &output),
            6,
            "{printed}"
        );
        match check(&ir, &output, 1..9) {
            TextCheck::Passed { compared } => assert_eq!(compared, 8, "{printed}"),
            other => panic!(
                "{other:?}
{printed}"
            ),
        }
        if selected == current {
            // The guard clause the other test became shares the region's
            // tail: `if (rcx != 0 && rdx != 0) return 2;` and the region once.
            assert_eq!(printed.matches("g_9000 = 1").count(), 1, "{printed}");
            assert!(printed.contains(" && "), "{printed}");
        }
    }
}
