# `zword traits`: processor extensions in the code

```
zword traits a.exe --only cpu-features   # built by tests/traits_cpu_features.rs
```

Shortened:

```json
{"path":"a.exe","kind":"pe","file_size":1536,"findings":[
 {"criterion":"cpu-features","name":"AVX512F instructions","certainty":"observed","facts":{"architecture":"x86_64","count":1,"instructions":["vpaddd"]},"evidence":[{"what":"vpaddd at 0x140002019","file_offset":1049}]},
 {"criterion":"cpu-features","name":"POPCNT instructions in code that is not reached","certainty":"inferred","facts":{"architecture":"x86_64","count":1,"instructions":["popcnt"],"may_be_data":true},"evidence":[{"what":"popcnt at 0x14000203e","file_offset":1086}]},
 {"criterion":"cpu-features","name":"asks the processor what it can do","certainty":"observed","facts":{"architecture":"x86_64","instructions":{"cpuid":1,"xgetbv":1}},"evidence":[{"what":"cpuid at 0x140002000","file_offset":1024}]}
],"checked":["cpu-features"],"not_applicable":[],"not_checked":[]}
```

An observed extension is met on a path from the entry, an export, a symbol or an unwind table. Executable bytes no such path reaches are decoded in a row. They can be the targets of a jump table or tables of numbers that happen to decode, so what is met only there is inferred. `count_not_reached` says how often an observed extension is met there as well.

What every processor of the family has is left out: SSE and SSE2 on x86-64, scalar floating point on ARM64. So are encodings older processors skip, such as `endbr64`, `pause`, `bti` and `paciasp`. `tzcnt` counts as BMI1, although older processors run the same bytes as `bsf`. ARM64 instructions the decoder does not know are shown as `.inst` and their word. SVE2 is only named for instructions that SVE cannot have, so a program with "SVE" alone can still need SVE2.

What it does not prove: that the program needs the extension. It may ask first and have other code for older processors; the finding that it asks does not say which code depends on the answer. The code of packed programs, code made at run time and 32-bit ARM are not looked at.
