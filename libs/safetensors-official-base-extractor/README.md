# safetensors-official-base-extractor

A standalone C++20 library and CLI for extracting a filtered base model from
sharded Safetensors. MIT licensed. No third-party dependencies.

## Build and test

Use CMake 3.20+ with GCC, Clang, or MSVC 19.44. For a multi-configuration
generator such as Visual Studio, add `--config Release` to the build and
`-C Release` to CTest.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j1
ctest --test-dir build -j1 --output-on-failure
build/bench_base_extractor 128

# GCC or Clang
cmake -S . -B build-san -DCMAKE_BUILD_TYPE=Debug -DBASE_EXTRACTOR_SANITIZERS=ON
cmake --build build-san -j1
ctest --test-dir build-san -j1 --output-on-failure
```

## Extract and verify

```sh
tool=build/safetensors-official-base-extractor
"$tool" --exclude '*.experts.*' ./model ./base
"$tool" --resume --exclude '*.experts.*' ./model ./base
"$tool" --verify ./base
```

Start with a new or empty destination and one writer. The input must contain
`model.safetensors.index.json` and its referenced shards. Shard names are
portable basenames ending in `.safetensors` using ASCII letters, digits,
dots, underscores and hyphens. Supported dtypes are BF16, F16, F32, F8_E4M3,
F8_E8M0, U8, I8, I32 and I64.

| Include | Exclude | Match |
| --- | --- | --- |
| `--include-prefix` | `--exclude-prefix` | Literal name prefix |
| `--include` | `--exclude` | Whole-name glob, `*` matches any sequence and `?` one byte |
| `--include-regex` | `--exclude-regex` | Whole-name ECMAScript regular expression |

Patterns are case-sensitive and repeatable. Any include matches, with all
names included by default. Any exclusion wins. Quote patterns in the shell.
The example removes routed experts while retaining names such as
`model.layers.0.mlp.shared_experts.weight`.

Each shard is validated against its index, dtype, shape and contiguous byte
ranges, including excluded tensors. An all-kept shard is copied byte for
byte. A mixed shard keeps its filename, string metadata and tensor byte
order, with compact offsets and an 8-byte-aligned header. An all-dropped
shard produces no file. The new index records retained weights and their
total payload size. An empty selection produces an empty weight map.

## Integrity and recovery

`manifest.sha256.json` records a completion flag, plan fingerprint, and a
`shards` object keyed by filename. Each entry contains `size`, whole-file
`sha256` (including length and header), and `tensors` mapping each name to
the digest of its exact payload bytes. The completed manifest includes the
index file's `index_sha256`. Digests are lowercase hexadecimal SHA-256.

Files are synced and atomically renamed from same-directory temporary files.
Each shard is published before its manifest checkpoint. The final index is
published before the completion flag. Use a local filesystem supporting
atomic replacement and durable flushes.

- Keep the input immutable across runs. Resume checks the parsed index,
  selection, file sizes and modification times, then rehashes recorded output
  files and tensors. It skips verified shards, rebuilds unrecorded, missing or
  truncated shards, and checks repairs against any prior digests before rename.
- Oversized shards and digest mismatches stop the run. Investigate corruption
  before removing an affected output shard and resuming. Use a new directory
  for a different source or selection.
- `--verify` checks a completed output without the source. Protect the
  manifest separately when authenticity matters. The fingerprint does not
  hash discarded source data.

## Library and throughput

Link the CMake target `base_extractor` and include
`<base_extractor/extractor.hpp>`. The functions `base_extractor::extract`
and `base_extractor::verify` return statistics and throw on errors.

The fixed payload I/O pool uses two 1 MiB buffers. A worker hashes the file
while the producer reads, hashes tensors and writes. SHA-NI is selected at
runtime on supported x86 CPUs with a portable fallback. Metadata memory is
separate and scales with the index, manifest and current shard header.
Safetensors headers are limited to 100,000,000 bytes.

The benchmark generates one copy and one mixed shard. Its argument sets
retained MiB per shard. It reports decimal MB/s for extraction including file
syncs, a separate verification pass, and peak pool bytes. The 400 MB/s
target depends on storage and CPU. To isolate streaming on Linux with enough
tmpfs space, run `TMPDIR=/dev/shm build/bench_base_extractor 128`.
