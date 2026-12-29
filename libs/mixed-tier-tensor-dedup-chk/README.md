# mixed-tier-tensor-dedup-chk

A standalone MIT C++20 library and read-only CLI for finding identical tensor
payloads across two or more checkpoints. Inputs may mix GGUF v3 and TDMF v1.
The reference map describes potential savings. The verifier leaves the files intact.

## Build and run

Use CMake 3.21+ with a C++20 compiler. The library uses only the standard library.
The commands below use the workspace's `oss-build-slot` scheduler. Outside this
workspace, run the underlying CMake and CTest commands directly.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/mixed-tier-tensor-dedup-chk base.gguf tier1.gguf tier2.tdmf > map.tsv
./build-rel/dedup_chk_bench
```

For ASan and UBSan, configure `build-asan` with GCC or Clang, `-DCMAKE_BUILD_TYPE=Debug`
and `-DDEDUP_CHK_SANITIZE=ON`, then build and test that directory. For multi-config
generators use `--config Release` when building and `-C Release` when testing.
The eight tests cover FIPS 180-4 SHA-256 vectors, XXH64 known answers, both
formats, deterministic parity, one-bit errors, allocations and archive boundaries.

## Reading the map

Archive IDs start at zero in command-line order. Each distinct combination of
name, ordered shape, dtype, byte length and exact contents keeps its earliest
copy. For example, if only inputs 1 and 2 agree, 2 references 1 and both differ
from 0. Names compare byte for byte. Container metadata and padding are ignored.

Output is tab-separated, ordered by name then secondary ID. Offsets are absolute
file positions in bytes. Names escape percent signs and bytes outside printable
ASCII 33–126 as `%hh`. Hashes use lowercase hexadecimal.

```text
ref   name  secondary_id  secondary_offset  primary_id  primary_offset  byte_length  xxh64  sha256
diff  name  archive_id    reason
```

Each `diff` gives the first difference from input zero in this order — missing
or extra name, shape, dtype, length, bytes. A complete run ends with six totals.

| Field | Meaning |
| --- | --- |
| `shared_tensors` | Redundant copies, one per reference |
| `unique_tensors` | Retained copies, including singletons |
| `total_bytes` | All indexed payload bytes across inputs |
| `duplicate_bytes` | Sum of referenced lengths |
| `dedup_ratio` | `duplicate_bytes / total_bytes`, zero for empty payloads |
| `differences` | Count of `diff` records |

Exit 0 means all tensor sets agree. Exit 1 means differences were found and the
map is complete. Exit 2 indicates usage, input or I/O failure. Discard partial
output on failure. Keep all input files unchanged during a run.

## Library

Link the `dedup_chk` CMake target. Override `Sink::shared` and `Sink::different`
to consume events. Names are views into the archive indexes.

```cpp
#include <dedup_chk/verify.hpp>

dedup_chk::Stats check(dedup_chk::Sink& sink) {
    std::array files{dedup_chk::Archive("a.gguf"), dedup_chk::Archive("b.tdmf")};
    dedup_chk::Verifier verifier(files.size());
    return verifier.verify(files, sink);
}
```

The verifier merges sorted indexes, checks metadata and filters candidates with
streaming XXH64 (seed zero). Every reference requires a full byte comparison.
The first successful comparison in each group also computes SHA-256. After
indexing and workspace construction, verification uses two 64 KiB buffers and
preallocated per-archive state. A sink can stream results without heap allocations.
Use one workspace per concurrent run and serialize access to each open archive.

## Input formats

All numbers are little-endian. Names contain a `u64` byte count and that many
raw bytes. Each file allows up to 1,000,000 tensors, 1–65,535 bytes per name and
64 MiB of names including metadata keys. Duplicate tensor names, overlapping
nonempty payloads, invalid offsets, arithmetic overflow and truncation are errors.

* **GGUF v3** uses aligned data-relative offsets and a default alignment of 32.
  The reader accepts a power-of-two `general.alignment` (UINT32), scalar metadata
  and flat arrays, including strings. Rank is 1–4 with positive dimensions.
  Supported types are F32, F16, BF16, F64, I8/16/32/64, Q4_0/1, Q5_0/1, Q8_0/1
  and Q2_K through Q6_K plus Q8_K. The first axis must fit whole blocks.
  Unknown layouts are rejected.
* **TDMF v1** is this library's generic manifest followed by payloads. Start with
  the four ASCII bytes `TDMF`, `u32 version = 1` and `u64 tensor_count`. Repeat
  the record below once per tensor. Rank 0 is scalar, rank 8 is the maximum.
  Length is explicit and must be zero exactly when a dimension is zero.
  Use matching GGUF dtype IDs for cross-format comparisons. Other IDs are opaque.

```text
name | u32 rank | u64 dimensions[rank] | u32 dtype | u64 absolute_offset | u64 byte_length
```

## Measured performance

The Release benchmark generates three deterministic 288 MiB GGUF archives with
four Q4_K tensors each. It compares reference hashes with independent full-file
payload passes. Rates use 905,969,664 logical input bytes per run and decimal GB.
Timings include reads and verification rereads, exclude generation and indexing,
and allow the filesystem cache to stay warm.

Median of three runs on Linux x86-64, Ryzen 7 5800X, GCC 13.3 Release, one thread.

| Operation | GB/s | Latency (ms) |
| --- | ---: | ---: |
| XXH64 | 6.961 | 130.150 |
| SHA-256 | 0.375 | 2413.799 |
| Verify and emit references | 1.187 | 763.102 |

Five references and seven retained tensors yielded 377,487,360 bytes of potential
savings (360 MiB, 41.67%). Verification computes SHA-256 once per shared group.
