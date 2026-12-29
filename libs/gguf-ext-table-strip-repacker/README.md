# gguf-ext-table-strip-repacker

Inspect GGUF v3 files and remove selected embedding or lookup tensors without
decoding their weights. The C++20 library and CLI use only the standard library
and platform file I/O. The MIT license is in [LICENSE](LICENSE).

## Build and test

Use CMake 3.20 or newer. The `oss-build-slot` prefix schedules jobs in this
workspace and can be omitted on a standalone installation.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/strip_repack_bench
```

For a Linux sanitizer run, configure `build-asan` with
`-DCMAKE_BUILD_TYPE=Debug -DGGUF_SANITIZE=ON` and repeat the build and test
commands for that directory. The eight tests passed on Linux x86-64 with GCC
13.3 in Release and Clang 18.1 with ASan and UBSan. For MSVC 19.44, use
`--config Release` when building and `-C Release` when testing a multi-config
build. The Windows path has not been run here.

## Inspect, preview, and strip

```sh
tool=./build-rel/gguf-ext-table-strip-repacker
"$tool" inspect model.gguf
"$tool" model.gguf --prefix 'ext.' --glob 'blk.*.lookup' --alignment 4096 --dry-run
"$tool" model.gguf compact.gguf --prefix 'ext.' --glob 'blk.*.lookup' \
    --alignment 4096 --sidecar tables.gguf --verify
"$tool" inspect tables.gguf
```

- Repeat `--exact NAME`, `--prefix TEXT`, and `--glob PATTERN` in any combination.
  Any match removes a tensor. Matching is case-sensitive. A glob covers the
  entire name and only `*` is special. It matches zero or more bytes. Quote globs
  to prevent shell expansion. With no rules, all tensors are kept.
- The output inherits `general.alignment` (32 bytes when absent). An override
  must be a positive multiple of eight. Use 4096 for 4 KiB sectors. The data
  section, each tensor start, and EOF are aligned with zero-filled padding.
- `--dry-run` writes nothing. It reports `kept_tensors`, `stripped_tensors`,
  `bytes_before`, `bytes_after`, and `saved_ratio`. The ratio is
  `(bytes_before - bytes_after) / bytes_before` for the main file and can be
  negative if padding grows. A requested sidecar has a separate `sidecar_bytes`.
- The sidecar is another GGUF v3 file. Its tensor table indexes the removed
  payloads. Both outputs retain the source metadata except for any requested
  alignment change. Consumers must know how to use external tensors.
- Output paths must be new. `--verify` reopens each output, validates its
  structure and compares every byte against a replay of the source, including
  padding. Errors during writing or verification discard uncommitted files.

## Library

Link the `gguf_strip` target and include `gguf/repack.hpp`.

```cpp
gguf::FileInput source("model.gguf");
gguf::StripFilter filter;
filter.add_exact("token_embd.weight");
gguf::Options options{4096};
auto preview = gguf::dry_run(source, filter, options);
gguf::Repacker worker;
gguf::FileOutput output("compact.gguf");
worker.repack(source, output, filter, options);
output.close();
worker.verify(source, gguf::FileInput("compact.gguf"), filter, options);
output.commit();
```

`inspect` validates the header, metadata, names, tensor shapes, aligned ranges
and file bounds. Use `Decoder` at byte 24 for metadata or at
`Header::tensor_table` for tensor records. A metadata key borrows the caller's
buffer. Its value is a bounded byte region for another decoder. `scalar<T>`,
`string`, and `array` handle all v3 scalar types, length-prefixed strings and
nested arrays up to 64 levels. `Encoder` writes these fields in either byte
order. Repacking preserves the original order, raw metadata values, tensor
names, dimensions, types and payload bytes. Relative offsets are recomputed.

Payload sizes come from row dimensions and block layouts. Supported numeric
tensor IDs are 0–3, 6–30, 34–35 and 39–41. Unknown layouts, partial blocks,
overflows, duplicate names, overlaps and truncated payloads are rejected.
Input gaps and unsorted offsets are allowed.

The source must stay stable and support random reads. Outputs are sequential.
A reusable 4 MiB buffer copies both metadata and weights. The validator checks
4096 entries at a time and rescans later entries for cross-batch duplicates
and overlaps. This bounds working memory independently of file size and tensor
count. The in-memory tests check for zero heap allocations during planning,
copying and verification after setup.

## Benchmark

The deterministic fixture has 16 layers, mixed quantized and floating-point
weights, 8192 token strings and scores, and two external tables. The benchmark
uses a verified warm-up, then measures 100 header and table inspections and
three repacks from 32-byte to 4096-byte alignment. Throughput uses decimal
output GB divided by elapsed time including file creation and close. Filesystem
caches are warm and no durable flush is requested.

| Linux x86-64 Release measurement | Result |
| --- | ---: |
| Input / output bytes | 174,398,368 / 132,489,216 |
| Kept / stripped tensors | 129 / 2 |
| Space saved | 24.03% |
| Mean metadata and tensor table parse | 77.847 µs |
| Streaming repack | 1.478 GB/s |
