# gguf-mixed-shard-verifier

A standalone MIT C++20 library and CLI for GGUF v3. Check a single file, a set of
shards, or two companion archives with different precision and shard layouts.
The library uses only the standard library and runs on the CPU.

## Build and test

Use CMake 3.20 or later and a C++20 compiler. These commands use the workspace
build scheduler. Outside this workspace, omit the `oss-build-slot` prefix.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/shard_verify_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DGSV_SANITIZERS=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

For a multi-configuration generator, add `--config Release` to the build and
`-C Release` to CTest. The sanitizer option targets GCC and Clang on Unix-like hosts.
Set `BUILD_TESTING=OFF` and `GSV_BENCHMARK=OFF` to skip synthetic fixtures.

## Verify archives

```sh
./build-rel/gguf-verify model.gguf > trusted.gsv
./build-rel/gguf-verify --check trusted.gsv model.gguf

./build-rel/gguf-verify --sector --companion low/ high/ > pair.gsv
./build-rel/gguf-verify --sector --companion low/ --check pair.gsv high/
```

Create manifests from **known-good inputs** and store them separately. Without
`--check`, the CLI checks structure and prints computed digests. An arbitrary
payload bit flip requires an independent reference to detect. Keep files stable
during inspection and hashing. Exit codes are 0 for success, 1 for a failed
verification or I/O error, and 2 for invalid arguments.

* A directory supplies all regular `.gguf` files directly inside it. Shard order
  comes from `split.no`. Split sets require unique indices from zero through
  `split.count - 1` and an exact shared `split.tensors.count`. Names must be unique.
* The parser checks byte order, metadata tags, key uniqueness, known field types,
  ranks 1–4, nonzero dimensions and overflow. Row bytes equal
  `(dim[0] / elements_per_block) * bytes_per_block`. Partial blocks are invalid.
  [The layout table](src/format.cpp) lists supported tags. Unknown tags fail.
* Alignment defaults to 32 bytes and must be a positive multiple of eight.
  Relative offsets must satisfy it. Extents may touch and must fit inside the file.
  `--sector` also requires every absolute tensor start to be divisible by 4096.
* Companion checks match every tensor by name and ordered dimensions. Dtypes and
  shard placement can differ. Shared architecture and topology fields must agree.
  Declared counts enable checks for indexed `blk.N` layers, numbered experts and
  packed `_exps.weight` tensors. Detecting omissions beyond declared counts and
  recognized groups requires a companion or trusted manifest.
* Tensor digests cover payload bytes. Shard digests include the complete file,
  including headers, padding, gaps and trailing data. The GSV1 text manifest lists
  tensors in physical order and shards in index order, with decimal byte counts,
  hexadecimal CRC32C and SHA-256. A pair lists the primary archive first.

Identifiers use printable ASCII without spaces. The parser limits tensor names to
64 bytes, keys to 65,535 bytes, aggregate key bytes to 64 MiB per file, array
nesting to 16, and tensor counts per archive and metadata counts per file to 2²⁰.

## Library

Link `gsv::gsv` and include `<gsv/verifier.hpp>`. Failures throw `gsv::Error` with
a `code()`. Both `inspect` and `verify` accept a path or an explicit span of paths.

```cpp
const gsv::Options options{.strict_sectors = true};
auto primary = gsv::verify("high", options);
auto companion = gsv::verify("low", options);
gsv::check_topology(primary.archive, companion.archive);
gsv::check_manifest(trusted_input_stream, primary, &companion);
```

Use `inspect` for metadata and layout checks alone. After inspection, `verify`
streams each file once through a reusable 256 KiB buffer. For caller-owned I/O,
`hash_shard` takes an input stream at byte zero, scratch space, and a digest span.
Its hashing loop performs no heap allocations.

## Measured results

On Linux x86-64 with GCC 13.3 in Release mode, the deterministic benchmark used
4 shards and 32 mixed F16, Q4_0, Q8_0 and Q4_K tensors totaling **268.016 MiB**
on disk. Generation and the initial manifest pass were outside the timings.

| Measurement | Result |
| --- | ---: |
| Directory inspection and metadata checks, mean of 100 | 48.587 µs |
| Full verification with sector and manifest checks, warm-cache median of 3 | 1.747 s |
| Throughput using input bytes and decimal GB | 0.161 GB/s |

All eight CTests passed in Release and ASan+UBSan builds. The fault injector
detected 5/5 cases covering overlap, misalignment, truncation, a flipped payload
bit and a missing expert shard.
