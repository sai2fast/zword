# Callers that use no result of a Thumb function

`calls.S` is hand-written Thumb-2 code (ARMv7E-M). Its functions leave in R0 the
address they stored to, which is no result, and the caller of each shows whether
somebody could take it for one: nobody after the calls of the functions `u_*`,
while one thing stands against that for each function `n_*` (what the caller
does, another way into the function, or the function's own code). `hard.elf` and
`soft.elf` are the linked images the tests read
(`src/decompile/return_uses/thumb_calls_tests.rs`), the same code under the two
conventions for floating-point values; `build.sh` rebuilds them.
