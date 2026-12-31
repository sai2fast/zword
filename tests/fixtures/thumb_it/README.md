# Thumb code under an `IT` block

`forms.S` is hand-written Thumb-2 code (ARMv7E-M with a single-precision FPU)
for the instructions a compiler puts in an `IT` block: register forms (`r_*`),
loads and stores (`m_*`), returns (`t_*`), a call (`c_bl`) and branches
through a register (`b_*`), with a condition in front or without. Each function stores what it
computes, so its stores say all it did. `forms.elf` is the linked image the
tests read (`src/decompile/thumb_it_tests.rs`); `build.sh` rebuilds it.
