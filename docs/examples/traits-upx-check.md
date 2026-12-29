# `zword traits`: is a UPX program whole?

```
upx --lzma tool.exe
zword traits tool.exe --only upx-check
```

```json
{"path":"tool.exe","kind":"pe","file_size":9216,"findings":[{"criterion":"upx-check","name":"UPX: packed program intact","certainty":"observed","facts":{"blocks":1,"filters":["0x49"],"format":36,"header_version":13,"level":8,"method":"LZMA","original_file_size":37376,"original_program":"PE header for machine 0x8664 with 3 sections","problems":[],"recoverable":true,"unpacked_bytes":45444,"upx_version":"5.31"},"evidence":[{"what":"UPX! pack header","file_offset":509},{"what":"version text 5.31","file_offset":504},{"what":"start of the packed data","file_offset":541}]}],"checked":["upx-check"],"not_applicable":[],"not_checked":[]}
```

The data was unpacked in memory. Its length, its Adler-32 sum and that of the packed data are the ones in the pack header, and the header of the old program is in it.

With one byte of the pack header changed, the name is `UPX: packed program damaged or changed` and `problems` says what does not hold, for example `the checksum of the pack header is wrong`. `upx -d` refuses such a file.

It does not show that the program is harmless, that nobody packed it again after a change, or that its loader is the one UPX wrote: the sums cover the packed program only. For a PE file they are taken before the calls in the code are changed back, so that last step is not covered. Data packed with deflate or zstd, other filters, and the slices of a universal Mach-O file end as `not_checked`.
