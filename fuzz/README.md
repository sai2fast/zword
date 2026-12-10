# Fuzz targets

Coverage-guided fuzzing for the zword parsers with
[cargo-fuzz](https://github.com/rust-fuzz/cargo-fuzz) and libFuzzer.

These targets are for Linux (or macOS). libFuzzer does not link with the
`x86_64-pc-windows-gnu` toolchain, so this crate is not a member of the root
workspace and the default `cargo build` and `cargo test` never touch it. On
Windows the primary evidence is the in-tree, dependency-free mutation harness:

```
cargo test --release --test hostile_inputs --test store_corruption
```

Both harnesses run the same code. Each fuzz target is one line that calls
`zword_fuzz::run("<family>", data)`, and `run` calls the invariant check that
`tests/hostile_inputs.rs` uses for that family (`tests/common/checks.rs`).
`tests/fuzz_targets.rs` compiles `fuzz/src/lib.rs` and runs every target's
entry point over its seed corpus under plain `cargo test`, so the entry points
stay buildable on every platform.

## Targets

One target per parser family:

| Target | Entry points |
| --- | --- |
| `elf`, `go_pclntab`, `macho` | `artifact::inspect_page`, `Image::open`, mapped and code reads, `discovery::discover`, `analysis::analyze_function` |
| `pe` | the above plus `pe_metadata::{read_imports, read_exports, delay_imports}` |
| `i64` | ID0, ID1 and local TIL section parsers |
| `managed_pe` | `clr::{inspect, instructions, control_flow}`, `artifact::read_cil_instructions` |
| `fat_macho` | `Image::open_macho_slice`, `macho_slice_view::read_bytes` |
| `macho_fileset` | `macho_fileset::{inspect, inspect_image, read_image_bytes}`, `Image::open_fileset_image` |
| `dyld_cache` | `dyld_cache::{inspect, inspect_image}`, `Image::open_dyld_image` |
| `dyld_split` | `dyld_cache::inspect_image_with_subcaches`, `Image::open_dyld_image` with companion files |
| `zip` | `artifact::inspect_page`, `ipsw::inventory`, `artifact::materialize_zip_entry` |
| `jvm_archive` | `jvm_sweep::prepare_with_snapshot` (JAR and class inventory) |
| `img4` | `img4::{probe, inspect_range}`, `img4_decode::decode_range` (LZSS and LZFSE) |
| `dmg`, `dmg_block_map` | `dmg::{probe, inspect, materialize_volume}` |
| `hfs` | `hfs::{probe, inventory, copy_data_fork}` |
| `apfs` | `apfs::{inspect, list_directory, extract_file, file_extents}` |
| `slb2` | `slb2::inspect` |
| `dex` | `dex::{inspect, class_methods, method_code}` |
| `jvm_class` | `jvm::{inspect_jvm, decode_jvm, method_jvm}` |
| `wasm` | `wasm::{inspect, function}` |
| `descriptor_views` | `dyld_view::read`, `fileset_view::read`, `macho_slice_view::read` |
| `artifact_dispatch` | `artifact::kind`, `artifact::inspect_page` |

`dyld_split` takes three 4096-byte cache files back to back: the primary
file and its two subcaches. `dmg_block_map` takes the decoded `mish` block map as its input and embeds it
in a UDIF image, because the map is base64 inside XML and raw byte mutations
rarely reach it. `apfs` runs every input twice: as given, and with each
block's Fletcher-64 checksum recomputed.

## Running

For release qualification, start with a fresh checkout of the candidate.
Seed the separate fuzz lockfile from the release lockfile so the harness
uses the candidate's resolved dependencies. Retain the final fuzz lockfile
with the run receipt and review dependency changes made during resolution.

```
rustup toolchain install nightly
cargo install cargo-fuzz
cp Cargo.lock fuzz/Cargo.lock

# Seed each target's corpus with the valid inputs the in-tree harness uses.
ZWORD_FUZZ_CORPUS_DIR=fuzz/corpus cargo test --test fuzz_targets write_seed_corpus

cargo +nightly fuzz list
cargo +nightly fuzz run elf -- -max_len=65536 -timeout=20 -rss_limit_mb=3072
```

`-timeout` is the per-input time bound and `-rss_limit_mb` the memory bound.
They match the bounds the in-tree harness enforces (20 seconds per input and
3 GiB of process peak memory). The fuzz profile enables overflow checks and
debug assertions, so an arithmetic overflow is reported as a crash.

The in-tree harness also installs a counting global allocator
(`tests/common/mod.rs`) and fails when any single allocation request exceeds
64 MiB or the live heap exceeds 512 MiB. libFuzzer has the matching
`-malloc_limit_mb=64` option. Pass it to catch a buffer sized from a declared
length even when its pages are never touched.

A crash file reproduces with:

```
cargo +nightly fuzz run elf fuzz/artifacts/elf/crash-<hash>
```

To keep a finding as a regression test, add the minimized input as a seed in
`tests/common/corpus.rs`, or as a dedicated case in `tests/parser_inputs.rs`.
