# ddr5-numa-prefetch-stride-lab

A standalone MIT C++20 library for measuring software prefetch hints and distances on 64-byte cache lines. The default model targets 2 MiB of L2 per core and 30 MiB of shared L3. Only a C++20 compiler, system threads and CMake 3.20+ are needed.

## Build and run

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
build-rel/prefetch_bench --threads 1,2,4 --csv results.csv --json results.json

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DDDR5_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

`oss-build-slot` schedules jobs in this workspace. Omit the prefix outside it. The sanitizer option enables ASan and UBSan on GCC or Clang. For MSVC 19.44 with a multi-configuration generator, add `--config Release` to the build and `-C Release` to CTest. The executable is then under `build-rel/Release`.

The CLI defaults to one pinned worker. Each worker selects a distinct logical CPU in ascending process-mask order on Linux or within the Windows affinity mask. It initializes its private data after pinning for first-touch placement. OS memory policy still controls NUMA placement. Use `--no-pin` to let the scheduler decide. Set `--sizes 16384,1048576,16777216,67108864` and `--row-bytes 1024` to change per-worker sizes and row width in bytes, all positive multiples of 64. Tier names describe intended residency. Shared-cache contention and the extra index table can change actual residency.

## Library

Link the CMake target `ddr5::ddr5`. The tuner can run the built-in sweep or score a custom timing callback returning ns/line.

```cpp
#include <ddr5/tuner.hpp>

ddr5::Prefetch tune_columns() {
    ddr5::PrefetchSweepConfig config;
    config.patterns = {ddr5::Pattern::columns};
    config.working_sets = {{ddr5::Tier::L2, 1024 * 1024}};
    config.samples = 5;
    ddr5::PrefetchAutotuner tuner(config);
    return tuner.sweep().front().best.choice;
}
```

`Kernel` borrows immutable spans of unsigned 32-bit words. Keep the data and indices alive and unchanged. Factories validate inputs once. `run(choice)` and the independent scalar `reference()` allocate nothing and compute exact unsigned sums modulo 2⁶⁴, including partial final lines.

| Factory | Access and checksum |
|---|---|
| `Kernel::stream(data)` | Read contiguous rows and sum every word. |
| `Kernel::dot(a, b)` | Multiply equal-length streams with full 64-bit products and sum. |
| `Kernel::columns(data, row_lines)` | Traverse all columns of a row-major matrix of lines, summing the first word of each line. |
| `Kernel::indirect(data, line_indices)` | Sum the first word at each supplied line number. The sweep uses a seeded permutation with one 32-bit index per line. |

Distance counts future line visits per input. Columns restart lookahead at each column. On x86-64, CPUID and XGETBV guard a separately compiled AVX2 implementation with 256-bit loads and eight-lane gathers. Gather inputs beyond signed 32-bit word offsets use the scalar path. Use `Backend::scalar` or configure `-DDDR5_ENABLE_AVX2=OFF` to force scalar execution. The prefetch wrapper emits PREFETCHT0, PREFETCHT1, PREFETCHT2 or PREFETCHNTA on x86-64 and is a no-op elsewhere.

## Measurement and prediction

- The grid crosses T0, T1, T2, NTA and NONE with 0, 2, 4, 8, 12, 16, 24, 32, 48 and 64 lines. All 50 entries retain scores. NONE, zero distance and lookaheads beyond the traversal share a single NONE/0 measurement.
- Each worker warms up, then checks every pass against the scalar checksum. Samples cover at least 4 MiB per worker by default (`--min-bytes`, 64 KiB floor). Aggregate ns/line divides elapsed time from the earliest start to the latest finish by all workers' line visits. GB/s is 64 divided by ns/line. This counts logical lines, excludes index bytes and does not measure physical DRAM traffic or individual load latency.
- The tuner starts with the model choice when available and rotates order between samples. It minimizes the median of three samples (`--samples`). Exact ties prefer shorter distances, then T0, T1, T2, NTA. The seed, order and tie rule are deterministic. Timings vary.
- `estimate(cache, row_bytes, working_set_bytes)` computes in-flight lines as latency in ns × decimal GB/s ÷ 64. The defaults give 80 × 50 ÷ 64 = 62.5 lines. The heuristic skips sets up to 32 KiB within L2, uses a quarter of that overlap with T0 for L2, half with T1 for L3 and full overlap with NTA for DRAM. It rounds up on the default grid within the row and working-set bounds. The model uses per-worker size and ignores competing workers.
- CSV and JSON contain one summary per thread count, tier and pattern. `model_over_best` divides measured ns/line for the model choice by the winner's ns/line. A value of 1 means equal time. In a custom grid, `predicted_ns_per_line` is empty if the model choice has no measured equivalent.

## Measured example

Release run on Linux x86-64, reported 5800X CPU, GCC 13.3, AVX2, pinned logical CPUs 0–3, default sizes and three samples. Memory generation and physical cache residency were unverified. The first three numeric columns show aggregate GB/s. The last three describe the one-worker result.

| Tier | Pattern | 1 worker | 2 workers | 4 workers | ns/line | Best hint/lines | Model/best |
|---|---|---:|---:|---:|---:|---|---:|
| L1 · 16 KiB | stream | 93.790 | 173.211 | 255.984 | 0.682 | T2/4 | 1.017 |
| | columns | 157.031 | 299.486 | 522.492 | 0.408 | T0/12 | 1.006 |
| | indirect | 161.755 | 264.700 | 514.165 | 0.396 | NONE/0 | 1.000 |
| L2 · 1 MiB | stream | 97.090 | 183.558 | 186.954 | 0.659 | T0/64 | 1.014 |
| | columns | 49.084 | 96.654 | 138.517 | 1.304 | NONE/0 | 1.297 |
| | indirect | 92.712 | 166.009 | 205.601 | 0.690 | NONE/0 | 1.244 |
| L3 · 16 MiB | stream | 91.669 | 106.953 | 72.863 | 0.698 | T2/64 | 1.239 |
| | columns | 35.435 | 53.555 | 41.596 | 1.806 | T2/8 | 1.071 |
| | indirect | 30.779 | 51.173 | 46.796 | 2.079 | T2/24 | 1.131 |
| DRAM · 64 MiB | stream | 33.890 | 50.879 | 48.432 | 1.888 | NTA/24 | 1.055 |
| | columns | 20.744 | 20.960 | 28.707 | 3.085 | NTA/2 | 1.168 |
| | indirect | 17.099 | 25.264 | 34.655 | 3.743 | T2/32 | 1.042 |

For the 64 MiB stream, the one-worker model selected NTA/16. Its measured time per line was 5.5% higher than NTA/24. The fastest thread count also depended on the pattern, with streaming peaking at two workers and indirect access at four.
