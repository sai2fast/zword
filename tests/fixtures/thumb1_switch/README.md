# The `switch` of ARMv6-M code

`switch.S` is hand-written code for a Cortex-M0, which has no table branch
instruction. GCC jumps there through a table of addresses (`s_pc*`), or calls
a routine of libgcc that jumps through the table behind the call, one for each
kind of row (`s_uqi` to `s_si`). The routines are those of libgcc itself.
`far_switch` and `far_if` jump to their end with `bl`, which GCC writes where
`b` does not reach. The functions `n_*` have no `switch` that can be read. `switch.elf`
is the linked image the tests read (`src/decompile/thumb1_switch_tests.rs`);
`build.sh` rebuilds it.
