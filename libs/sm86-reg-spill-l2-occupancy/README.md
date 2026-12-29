# sm86-reg-spill-l2-occupancy

A standalone MIT-licensed C++20 library and `smocc` CLI for `sm_86`, `sm_89` and
`sm_120`. Calculate theoretical SM residency, flag local-memory use, model
shared-memory reads and L2 pressure, and bound Tensor Core throughput.
The solver and `ptxas -v` parser allocate no heap memory. No GPU, CUDA toolkit
or third-party library is required.

## Build and test

Use CMake 3.21+ and a C++20 compiler. The commands use this workspace's
`oss-build-slot` semaphore. Omit that prefix on systems without it.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release -DSMOCC_BUILD_BENCH=ON
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/smocc_bench

oss-build-slot cmake -S . -B build-san -DCMAKE_BUILD_TYPE=Debug -DSMOCC_SANITIZE=ON
oss-build-slot cmake --build build-san -j1
oss-build-slot ctest --test-dir build-san -j1 --output-on-failure
```

Sanitizers require GCC or Clang. With Visual Studio, add `--config Release` to
the Release build and `-C Release` to CTest. Link `smocc::smocc` using
`add_subdirectory` or, after installation, `find_package(smocc CONFIG REQUIRED)`.

## Use

```sh
# REGS THREADS SMEM LMEM READ WRITE FLOPS
./build-rel/smocc --arch all --format csv --stride-words 4 41 96 1024 0 3145728 3145728 100000000

# Reuse THREADS READ WRITE FLOPS for each entry in a captured log
./build-rel/smocc --ptxas kernel.log --dynamic-smem 4096 128 1048576 524288 50000000
```

Counts are unsigned decimal integers. Registers and local bytes are per thread.
Shared bytes are per block. Read bytes, write bytes and FLOPs cover the same
workload. The first example yields **39 active warps/SM, 81.25% occupancy**
and a four-way bank conflict. The 6 MiB footprint exactly fills the default
`sm_86` L2.

JSON arrays are the default. CSV uses the same fields and a header. Each row
includes inputs, device parameters, resource limits and status. Exit **0** means
clean, **2** means any spill violation, and **1** means an input, launch or I/O
error. Check `status` before using derived fields. Parse errors suppress the
entire table. Invalid launches retain diagnostic rows.

`--ptxas -` reads stdin. Entry headers select the architecture, including
`sm_120a` and `sm_120f` as `sm_120`. Headerless register reports default to
`sm_86`. Explicit `--arch` overrides supported targets. `all` compares identical
resource counts across architectures. Actual recompilation can change them.

```cpp
#include <smocc/solver.hpp>

int main() {
    smocc::Kernel k{41, 96, 1024, 0, 3145728, 3145728, 100000000};
    k.stride_words = 4;
    const auto a = smocc::solve(k, smocc::preset(smocc::Arch::sm_86));
    return a.status != smocc::Status::ok || a.spill_violation;
}
```

In C++, `smocc/ptxas.hpp` exposes `PtxasParser::next(Entry&)`. Consume entries
until `ParseCode::end`, checking for errors. Keep the log alive for borrowed
names. Fill in launch size and workload before solving. `smocc/table.hpp`
provides `write_table` for a span of rows.

## Model and limits

| Target | Block slots/SM | Example L2 | Device GB/s | Tensor TFLOP/s |
|---|---:|---:|---:|---:|
| sm_86 | 16 | 6 MiB | 936 | 142 |
| sm_89 | 24 | 72 MiB | 1,008 | 330 |
| sm_120 | 24 | 96 MiB | 1,792 | 419 |

The last three columns are illustrative board profiles. Set `--l2-bytes`,
`--bandwidth` (HBM or GDDR bytes/s) and `--peak-flops` (FLOP/s for the chosen
precision and sparsity) to match the device.

- **Residency.** Each block consumes `ceil(threads/32)` warps. Warps draw
  registers in multiples of 256 from four independent 16,384-register pools.
  Shared memory rounds up in 128-byte units after a 1 KiB driver reserve. Assume
  100 KiB/SM, opt-in above 48 KiB, at most 99 KiB user allocation, 1–1,024
  threads/block and 0–255 registers/thread. The smallest block limit wins.
  On `sm_120`, each reported barrier consumes one of 24 barrier slots per SM.
  Occupancy is resident warps divided by 48, assuming enough independent blocks.
- **Spills.** Positive `lmem`, stack frame, cumulative stack size, spill stores
  or spill loads trigger `spill_violation`. Stack bytes use the larger reported
  stack size. This conservative policy also catches intentional local arrays.
- **Banks.** For nonzero shared memory, model one 32-bit read per active lane
  of the first warp across 32 banks. `--stride-words` defaults to one. Zero
  broadcasts. Conflict degree counts distinct words in the busiest bank.
- **L2.** Distinct bytes default to reads plus writes. Override with
  `--working-set` for reuse or overlap. Pressure is footprint divided by L2.
  Excess bytes measure capacity pressure. Actual eviction depends on access order.
- **Roofline.** Minimum seconds are the maximum of traffic/bandwidth and
  FLOPs/peak. `sol_pct` is attainable FLOP/s divided by tensor peak times 100.
  No traffic with positive work gives 100%, no FLOPs gives 0%, and zero traffic
  makes arithmetic intensity null (empty CSV field). Occupancy, cache fit and
  bank conflicts are separate diagnostics. The bound assumes ideal overlap.

## Validation and host benchmarks

The 14 CTests include a zero-allocation audit and 150,000 randomized parity
cases. During development, 1,390,563 cases matched CUDA 12.9's host occupancy
calculator for active blocks and allocated registers and shared memory.
See the [CUDA compute capability tables](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html).

Linux x86-64, Ryzen 7 5800X VM, GCC 13.3 Release. Single-thread medians of nine
samples after warm-up, with checksum checks. Serialization includes solving
and writes to a counting stream. These timings measure host analysis.

| Operation | Rows/sample | ns/row | Rows/s |
|---|---:|---:|---:|
| Solve | 1,048,576 | 29.96 | 33,373,305 |
| Parse one verbose entry | 100,000 | 342.77 | 2,917,375 |
| Solve and write JSON | 4,096 | 1,997.60 | 500,600 |
| Solve and write CSV | 4,096 | 977.06 | 1,023,480 |
