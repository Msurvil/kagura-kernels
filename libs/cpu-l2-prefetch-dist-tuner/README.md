# cpu-l2-prefetch-dist-tuner

A standalone C++20 library for tuning software prefetch on contiguous quantized
MoE weight streams. Each call processes whole blocks of one stride. A worker
can alternate between experts with different strides and retain a separate
winner for each. The kernel sums the packed bytes without decoding them.

## Build and test

Use CMake 3.20 or newer with a C++20 compiler. The library has no external
dependencies. The commands below use this workspace's build slot wrapper.
Outside this workspace, omit the `oss-build-slot` prefix.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
taskset -c 2 ./build-rel/stride_prefetch_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DL2PREFETCH_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

The affinity command is optional on Linux. Choose an available logical CPU.
For MSVC multi-configuration builds, add `--config Release` to the build and
`-C Release` to CTest. Combined sanitizers require GCC or Clang on Linux.
Only the AVX2 translation unit gets the architecture flag. A runtime check
selects the scalar checksum if AVX2 is unavailable. Use
`-DL2PREFETCH_ENABLE_AVX2=OFF` to force that path. Hints have no effect there.

## Use

Link the CMake target `l2prefetch::l2prefetch`. Keep one tuner per worker and
reuse it across calls with representative input sizes and cache conditions.

```cpp
#include <l2prefetch/tuner.hpp>

std::uint64_t process_expert(l2prefetch::StridePrefetchTuner& tuner,
                             std::span<const std::byte> weights) {
    return tuner.run(weights, 17);
}
```

* `stream(weights, 17, {Hint::t1, 8})` fixes the setting. The checksum is the
  unsigned byte sum modulo 2^64. Empty input returns zero and skips tuning.
  Unsupported strides, hints, distances and partial blocks throw
  `std::invalid_argument`.
* Strides are 17, 50, 66, 82 and 144 bytes. At each 64-byte step the AVX2
  kernel targets the current byte offset plus `stride * dist_blocks`, always
  inside the span. T0, T1 and NTA use distances 0, 2, 4, 8, 12, 16, 24 and
  32 blocks. Zero targets current data. NONE disables hints at every distance
  and has one tuning entry, `NONE 0`. Hardware decides cache placement.
* `lines_per_block(offset, stride)` computes
  `ceil(((offset % 64) + stride) / 64)` for nonempty blocks.
  `line_pattern(stride, base_offset)` counts touches and blocks spanning
  multiple lines over the exact repeating period `64 / gcd(64, stride)`.
  Adjacent blocks can both touch a shared line. For a line-aligned start,
  17-byte blocks cross a line in 16 of 64 cases and 50-byte blocks in 24 of 32.

### Online policy and profiles

The first 125 nonempty calls per stride time five rotating rounds of 25
settings. The lowest median ns/byte wins. After warm-up, 127 calls use that
winner without reading the clock, then one probe updates a five-sample
sliding window. Ties keep the incumbent, initially NONE. Valid streaming,
warm-up, steady-state selection and probes use fixed storage with no heap
allocations. The tuner is mutable and requires exclusive access.

For external timing, call `plan(stride)`, run its `setting`, then call
`complete(stride, ns_per_byte)` when `measure` is true or `complete(stride)`
otherwise. Timed costs must be positive and finite. Check `ready(stride)`
before using `best(stride)`.

`save_profile()` returns a string starting with `l2prefetch-v1` followed by
five LF-terminated rows in ascending stride order, such as `17 T1 8` or
`50 -` for an untuned stride. `load_profile(text)` replaces the state only on
success. Restored winners run immediately while rare probes rebuild the
timing history. Save profiles separately for different CPUs and workloads.

## Cold streaming benchmark

The Release benchmark uses a 64-byte-aligned, deterministic 96 MiB buffer
rounded down to whole blocks. It flushes each input line and fences before
each timed pass on x86-64 with 64-byte CLFLUSH support. Otherwise it reads
a separate 128 MiB buffer for best-effort eviction. Every pass is checked
against an independent byte sum. Cache preparation and validation are
outside the timer.

Measured on an x86-64 Linux VM reporting a Ryzen 7 5800X, logical CPU 2,
GCC 13.3 Release, AVX2, CLFLUSH and MFENCE. Each row uses the best median
of five passes per setting. GB/s uses decimal bytes. Gain is
`100 * (winner throughput / NONE throughput - 1)` before rounding.

| Stride (B) | Hint | Blocks ahead | GB/s | NONE GB/s | Gain | ms/pass | ns/block |
|---:|:---|---:|---:|---:|---:|---:|---:|
| 17 | T1 | 8 | 32.87 | 32.03 | 2.64% | 3.06 | 0.517 |
| 50 | NTA | 2 | 32.45 | 31.78 | 2.10% | 3.10 | 1.541 |
| 66 | T1 | 0 | 32.84 | 32.45 | 1.21% | 3.06 | 2.010 |
| 82 | T1 | 2 | 33.75 | 32.82 | 2.83% | 2.98 | 2.430 |
| 144 | T0 | 0 | 33.65 | 33.35 | 0.91% | 2.99 | 4.279 |

These are in-sweep results. Selecting the fastest of many settings can
amplify timing noise. The VM did not establish the DRAM generation or L2
residency. Recheck on the target DDR5 machine with its actual workload.

Licensed under the [MIT license](LICENSE).
