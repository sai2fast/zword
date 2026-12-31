# 64-bit sums of 32-bit ARM code

`sums.c` has functions that return all of a 64-bit sum or difference (`whole_*`,
`sum_or_error`), and two that return its low word (`low_*`). GCC leaves out the
high word that nothing uses (`gcc-m3.elf`), but not in code for a Cortex-M0
(`gcc-m0.elf`), and Clang does not with `-Og` (`clang-a32.elf`). In those two
files `low_elapsed` and `whole_elapsed` are the same instructions, so the code
does not tell what such a function returns. The files are read by
`src/decompile/pair_results_tests.rs`; `build.sh` rebuilds them.
