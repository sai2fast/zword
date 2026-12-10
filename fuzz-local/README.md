# fuzz-local: dynamic testing of the zword parsers

**Internal testing, not an independent audit.** These fuzzers were written
and run by the same agents that develop zword, on one machine, for a few
CPU-hours per target at most. A target that found nothing has not been
shown to be free of defects; coverage numbers below say how much of the
code each target reached, not that what it reached is correct.

Two engines run the same target code (`src/targets.rs`):

* **zfuzz** (`src/main.rs`): a std-only, structure-aware mutational fuzzer.
  One driver per target mutates seeds (`src/mutate.rs`, `src/formats.rs`
  annotate header fields, tables and regions), feeds worker subprocesses,
  and classifies each input: ok, panic, invariant violation, memory finding
  (largest request or peak live heap over a bound, from a counting
  allocator), allocation failure, stack overflow, abort or timeout. It
  deduplicates by panic location or by the top frames of a `gdb` stack,
  saves and minimises each failure under `findings/<class>/<target>-<hash>/`.
  It builds and runs on Windows and Linux with no new dependencies.
* **libFuzzer + AddressSanitizer** (`../fuzz/`, `cargo fuzz`): coverage
  guided. `fuzz/fuzz_targets/deep_*.rs` compile `src/targets.rs`; the
  other `fuzz/fuzz_targets/*.rs` run the in-tree family checks of
  `tests/common/checks.rs`. Linux only (libFuzzer does not link with
  windows-gnu); run from WSL.

Both are built with overflow checks and debug assertions on, so an
arithmetic overflow is reported as a panic. Shipping builds
(`[profile.release]`, `[profile.dist]`) wrap instead (ledger SUP-B6); a
saved overflow finding can be rerun with `--profile shipping` to see what a
release build does.

The results below describe the campaign checkout, including its local
patches. They are not a list of defects known to affect today's tree.

## Targets

| Target | What it drives |
| --- | --- |
| `native` | PE/ELF/Mach-O without a store: kind, inspect, `Image::open`, mapped reads, discovery, entry analysis, instruction windows, PE import/export/delay tables, Mach-O chained and opcode fixups, ObjC/Swift metadata queries, fat slices, ELF/COFF relocatable object layout, `ar` members |
| `session` | the one-call path of the CLI and MCP server: import, function and string indexes, list/find functions, decompile entry and discovered functions (with evidence), xrefs, call graph, symbols, metadata, classes, in-binary DWARF, sweep prepare and a slice |
| `preview` | native previews (lift, SSA, pseudocode) of the entry and discovered functions, `decompile_at` |
| `decode` | instruction decoders and lifters: first byte selects x86-64, i386, AArch64, ARM, RISC-V 32/64, MIPS (LE/BE/64), PowerPC (32/64/64LE), SPARC (32/v9), AVR, Xtensa; the rest is the code of a minimal ELF |
| `debuginfo` | separate debug files (DWARF `.debug`, PDB) loaded against a fixed binary, then decompile with the stored types; the PDB reader directly |
| `demangle` | Itanium, MSVC, Swift demanglers, ObjC type encodings, the C declaration parser |
| `interop` | Ghidra XML, IDC, MAP, nm, CSV readers and the full import (types applied) and re-export against a fixed binary |
| `firmware` | devicetree, IM4M (DER), trust cache, XNU plist, RTKit, SEP, iBoot, raw firmware, LZVN, LZBITMAP, pbzx/xz, AEA, Apple Archive, decmpfs, Android resources, ISO 9660, XDVDFS, XBE, PlayStation PKG/SFO/TIM/VAG, XA, kernel fixups, thread starts, kernelcache/fileset query (summary, kexts, syscalls, classes, names) |
| `store` | store and pack readers: a store built once from a fixed ELF (snapshot, indexes, native sweep with both pack layouts); each input replaces, overwrites, truncates or extends one store file, then the snapshot (must still hash to its ID), sweep page/ranges/integrity, function pages, graph loads, stored packs, symbols and one-call readers run |
| `leb` | ULEB128 runs, the export-trie walker, the opcode fixup decoder, PLT/stub scanners |
| `real` | every in-tree invariant check that applies to the detected kind |
| `fam-*` | one per in-tree family: `elf`, `go_pclntab`, `pe`, `managed_pe` (CIL), `macho`, `fat_macho`, `macho_fileset`, `dyld_cache`, `dyld_split`, `zip`, `jvm_archive`, `img4`, `dmg`, `dmg_block_map`, `hfs`, `apfs`, `slb2`, `dex`, `jvm_class`, `wasm`, `descriptor_views`, `artifact_dispatch` |

The libFuzzer names are `deep_<target>` and `<family>`.

Seeds (`src/seeds.rs`, `zfuzz seeds`): `tests/fixtures/**`, the synthetic
builders of `tests/common/corpus.rs`, hand-made inputs (`src/crafted.rs`),
the heads (192 KiB) of the files in `/root/zword-bench/corpus` (never
copied into the repository), and every saved finding. The libFuzzer
dictionary is `fuzz/dictionaries/formats.dict` (magic numbers, section and
segment names, edge values, demangler and XML tokens, and values from the
source-reading reviews).

`zfuzz review DIR` runs the cases defined in [`src/crafted.rs`](src/crafted.rs)
and reports the outcome of each.

## Building and running

All commands run in WSL (`wsl -u root`). Builds use `-j 2` at nice 19; the fuzzers run at nice 19 on CPUs 8-11 by default (never CPU 28, where a benchmark runs). Start a long run detached and give `setsid` a moment before the WSL session ends, or WSL kills it: `wsl -u root -- bash -c "setsid nohup fuzz-local/scripts/lf-run.sh 3600 ... &>log </dev/null & disown; sleep 2"`.

```
fuzz-local/scripts/sync.sh                 # copy the tree to /root/zfuzz/src, apply patches, build zfuzz
fuzz-local/scripts/lf-build.sh             # cargo +nightly fuzz build (ASan) into /root/zfuzz/target-lf
fuzz-local/scripts/lf-run.sh 3600 deep_session deep_native ...   # seconds per target
fuzz-local/scripts/lf-status.sh            # execs, edges (cov), features (ft), corpus, artifacts
fuzz-local/scripts/lf-triage.sh            # rerun each artifact: class, message, first zword frames
fuzz-local/scripts/campaign.sh 3 3600      # zfuzz on every target for an hour (seed 3)
fuzz-local/scripts/status.sh               # zfuzz progress and findings
fuzz-local/scripts/recheck.sh              # rerun every saved zfuzz finding with the current build
fuzz-local/scripts/collect.sh              # copy findings (<= 64 KiB, none from --corpus) here
```

`lf-run.sh` runs two targets at a time (`ZFUZZ_LANES`; the campaign below used six on CPUs 8-19 until the machine needed the CPU back) with `-fork=2`,
`-rss_limit_mb=2048 -malloc_limit_mb=2048 -timeout=10`, `-max_len` of
256 KiB (native/session/preview/store), 64 KiB (most), 16 KiB (decode) or
4 KiB (leb), and continues from the corpus under `/root/zfuzz/lf/corpus/`.
To keep fuzzing, rerun it: coverage carries over. A crash reproduces with

```
/root/zfuzz/target-lf/x86_64-unknown-linux-gnu/release/<target> -rss_limit_mb=2048 -timeout=10 <artifact>
fuzz-local/scripts/zf.sh repro --target <target> --stack-kb 2048 --mem-mb 2048 --timeout-ms 10000 <input>
```

## Results

Campaign of 2026-12-02 on the WSL copy of `bf9cf70b` plus
`findings/patches/*.patch` (and, from the second zfuzz campaign on,
`ba640716`). Machine: 32 vCPUs, 47 GiB; fuzzers pinned to CPUs 8-19 (six
lanes x `-fork=2`), then to CPUs 8-11 at nice 19 (two lanes) for the last
round. Coverage is libFuzzer's `cov` (edges, SanitizerCoverage inline 8-bit
counters) and `ft` (features) at the end of each target's last run;
executions and seconds are summed over all runs (`lf-status.sh`).

**zfuzz** (std-only, two campaigns of 40 minutes on every target, about 14
jobs on CPUs 8-19): 20.55 million cases, 38,826 target-seconds, about 18
CPU-hours. Per-target counts are in `findings/stats/*.json`.

**libFuzzer + ASan**: 60.07 million executions, 44,015 target-seconds,
about 24 CPU-hours.

| libFuzzer target | execs | seconds | cov (edges) | ft | corpus | artifacts |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| deep_session | 21,950 | 3,004 | 90,656 | 329,068 | 1,858 | 1 crash, 5 oom, 2 timeout |
| deep_preview | 31,285 | 3,014 | 62,336 | 250,561 | 2,100 | 3 timeout (none reproduce alone) |
| deep_types_debug_elf | 20,682 | 920 | 52,734 | 194,509 | 1,686 | |
| deep_store | 25,457 | 924 | 48,618 | 88,847 | 478 | |
| deep_native | 327,858 | 3,046 | 36,349 | 140,443 | 5,899 | 5 oom, 1 timeout |
| deep_debuginfo | 25,056 | 3,057 | 36,295 | 57,386 | 706 | |
| deep_interop | 312,395 | 2,445 | 17,059 | 39,156 | 3,169 | 6 crash, 4 timeout |
| deep_decode | 371,730 | 2,405 | 15,067 | 41,265 | 343 | |
| deep_firmware | 167,349 | 3,008 | 14,294 | 32,357 | 2,030 | 6 crash, 16 timeout |
| deep_source_rust | 141,964 | 899 | 9,282 | 31,067 | 2,456 | |
| deep_demangle | 8,315,007 | 2,403 | 7,979 | 29,080 | 6,728 | |
| deep_zip_member | 2,475,589 | 900 | 7,375 | 15,312 | 2,947 | |
| deep_xml_plist | 9,638,444 | 911 | 2,375 | 7,233 | 1,664 | |
| deep_lzfse | 4,733,263 | 911 | 1,449 | 3,972 | 558 | |
| deep_arm_decode | 504,265 | 212 | 1,055 | 2,932 | 43 | stopped: flat at 1,055 edges (see below) |
| deep_leb | 6,862,612 | 2,450 | 816 | 2,474 | 679 | 1 timeout (does not reproduce alone) |
| elf | 137,004 | 617 | 19,738 | 56,780 | 3,569 | |
| macho | 84,035 | 605 | 19,199 | 50,557 | 1,937 | 1 timeout |
| pe | 83,876 | 611 | 18,912 | 48,839 | 1,822 | |
| fat_macho | 113,852 | 602 | 17,667 | 47,141 | 1,258 | |
| go_pclntab | 112,355 | 615 | 16,226 | 47,274 | 2,353 | |
| artifact_dispatch | 1,965,669 | 623 | 12,856 | 22,331 | 2,843 | |
| wasm | 864,031 | 606 | 9,079 | 14,632 | 2,240 | |
| managed_pe | 1,014,597 | 626 | 8,260 | 13,485 | 1,124 | |
| descriptor_views | 2,076,919 | 616 | 8,231 | 13,444 | 2,981 | |
| macho_fileset | 185,718 | 610 | 8,109 | 19,561 | 1,384 | |
| zip | 654,229 | 620 | 7,857 | 16,343 | 1,197 | |
| dyld_cache | 230,242 | 616 | 6,796 | 10,871 | 805 | |
| dyld_split | 405,763 | 607 | 3,882 | 7,375 | 655 | |
| jvm_archive | 308,416 | 608 | 3,642 | 7,625 | 443 | |
| dmg | 1,524,614 | 624 | 2,619 | 5,667 | 823 | |
| apfs | 195,714 | 610 | 2,491 | 6,179 | 319 | |
| dmg_block_map | 268,492 | 601 | 2,407 | 3,228 | 89 | 1 timeout |
| dex | 1,642,985 | 628 | 1,993 | 4,316 | 431 | |
| img4 | 2,351,575 | 606 | 1,634 | 2,984 | 530 | |
| jvm_class | 5,775,624 | 616 | 1,577 | 4,047 | 687 | |
| hfs | 3,413,843 | 618 | 1,248 | 2,083 | 164 | |
| slb2 | 2,686,874 | 621 | 874 | 1,418 | 112 | |

The heavy targets (session, preview, debuginfo, types_debug_elf, store)
run 2-17 inputs a second under ASan and were still gaining coverage when
stopped; they need many more hours. `deep_arm_decode` stayed at 1,055 edges
from its first minute, which suggests its minimal-ELF wrapper rejects most
inputs before the decoder; ARM and AArch64 decoding is covered through
`deep_decode` instead, and the wrapper needs checking. Timeouts marked "does
not reproduce alone" were run again singly with `lf-triage.sh` and finished
in well under the 10 s bound: they came from load while 12 fork jobs shared
the CPUs.

### Findings

Locations and IDs refer to the December 2 campaign, not the current source
lines. The last column distinguishes campaign fixes from the later
[recheck on `13399e63`](https://github.com/sai2fast/zword/issues/27).
“Not reproduced” is an observation at that revision, not a proven fix.
“Unverified” means there is no later result attributable to that row.
The libFuzzer artifacts were not part of that recheck.

| Class | Campaign location | Ledger | Last documented evidence |
| --- | --- | --- | --- |
| panic (overflow) | src/sep.rs:313 | FZ-8 | Fixed with a test during the campaign (`ba640716`, campaign checkout) |
| panic (overflow) / unbounded scan | src/kernel_symbols.rs:680 (and `callers`) | FZ-9 | Fixed with a test during the campaign (`ba640716`, campaign checkout) |
| memory (268-553 MB from 704 B) | src/types/debug.rs:205-227 | FZ-10, related P1-L3 | [Campaign patch and test](findings/patches/types_debug.patch); later status unverified |
| panic (overflow) | src/macho_fixups.rs:1896 | P2-L8b | [Campaign patch](findings/patches/macho_fixups.patch); later status unverified |
| panic (overflow) | src/unwind_fragments.rs:277 | P2-L8c | [Campaign patch and test](findings/patches/unwind_fragments.patch); later status unverified |
| panic (overflow) | src/discovery.rs:2335 | FZ-4 | [Campaign patch](findings/patches/discovery.patch); later status unverified |
| panic (overflow) | src/classes/itanium.rs:103, src/classes.rs:590 | FZ-5 | [Campaign patches](findings/patches/README.md); later status unverified |
| panic (overflow) | src/classes/itanium.rs:210, :231 | FZ-6 | Not reproduced on `13399e63` |
| panic (overflow) | src/kernelcache.rs:485 | FZ-1 | Not reproduced on `13399e63` |
| panic (overflow) | src/kernelcache.rs:805 | FZ-2 | Not reproduced on `13399e63` |
| panic (overflow) | src/kernelcache.rs:975 | FZ-11 | Unverified: no matching saved input identified |
| panic (overflow) / timeout | src/kernelcache.rs:1268-1269 | P1-H4 | Unverified: no matching saved input identified |
| timeout | src/kernelcache.rs:966-981 with :819-832 | FZ-3 | Unverified: two candidate inputs did not time out in a dev build; neither was uniquely attributable |
| panic (str slice) | src/interop/xml.rs:391 | STO-M4a / P2-L9 | Not reproduced on `13399e63` |
| timeout (quadratic) | src/interop/symbols.rs:88-125, :201-211 | FZ-7 | Unverified: input exceeded the collection size limit and was not published |
| OOM (3.5-3.7 GiB) | src/coff_obj.rs:748 | P1-H2 | Not reproduced on `13399e63` with three saved inputs |
| OOM (3.9 / 39.5 GB) | src/elf_rel.rs:786 | P1-H3 | Unverified: no matching saved input identified |
| stack overflow | src/swift.rs:273-349 / src/demangle_swift.rs:548 | P1-H1 | Unverified: no matching saved input identified |
| timeout | src/types/dwarf.rs:1998, :2631 | P1-H8 | Unverified: no matching saved input identified |

Not reproduced from their review triggers: P2-H2 (Itanium DAG, 54 variants
of the derived string, all under 0.07 s), P1-L2 (Swift nesting), P2-L10
(IDC `=` chain). P1-M6 (nested unions) is not reached by any target.
The store target found no failure in the readers; it did show that a
store holds symbolic links, so a copied store must keep them as links.
