# vnni-iq2xxs-iq1s-mixed-batch

A standalone MIT C++20 library for CPU mixture-of-experts inference. One call
projects a shared, pre-quantized Q8_K vector through independently located
IQ2_XXS and IQ1_S matrices. The caller and persistent workers take row tiles
from a single atomic counter. There is one completion barrier for the batch.
Weights stay packed, and the dispatcher writes directly to each output span.

## Build and test

Use CMake 3.20+ and a C++20 compiler with AVX-VNNI intrinsics on x86.
The library uses only the C++ standard library and system threading.
The commands below use this workspace's `oss-build-slot` host semaphore.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/iq_bench 4 7 auto

oss-build-slot cmake -S . -B build-san -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_CXX_COMPILER=clang++-18 -DVNNI_IQ_SANITIZE=ON
oss-build-slot cmake --build build-san -j1
oss-build-slot ctest --test-dir build-san -j1 --output-on-failure
```

For CMake integration use `add_subdirectory(path/to/library)` and link
`vnni_iq::vnni_iq`. On Windows use MSVC 19.44 or newer and select the
Release configuration. The AVX2 and AVX-VNNI kernels have separate translation
units. Both use `/arch:AVX2` on MSVC. Runtime dispatch checks AVX, OSXSAVE,
XCR0, FMA and AVX2, then checks CPUID leaf 7 subleaf 1 EAX bit 4 for AVX-VNNI.
Scalar is the fallback. A scalar-only build uses `-DVNNI_IQ_SIMD=OFF`.

## Use

```cpp
#include <vnni_iq/dispatcher.hpp>
#include <array>

int main() {
    using namespace vnni_iq;
    Dispatcher pool(4, 16);
    std::array<Q8K, 1> x{};
    x[0].d = 1;
    x[0].qs[0] = 1;
    x[0].bsums[0] = 1;
    std::array<std::byte, 66> w2{};
    std::array<std::byte, 50> w1{};
    w2[1] = w1[1] = std::byte{0x3c}; // binary16 scale 1
    std::array<float, 1> y2{}, y1{};
    std::array batch{Expert{Format::iq2_xxs, w2, y2}, Expert{Format::iq1_s, w1, y1}};
    if (pool.run(batch, x) != Status::ok) return 1;
    return y2[0] == 1 && y1[0] == -0.875f ? 0 : 2;
}
```

Reuse the dispatcher. The constructor takes total threads including the caller,
rows per tile (default 16) and an optional `Backend`. Zero counts or an
unavailable explicit backend throw `std::invalid_argument`. Calls on the same
instance serialize. Each `run` is synchronous and borrows all spans until return.

* The output length sets each expert's row count. Each row contains `x.size()`
  consecutive blocks of 256 weights. The optional fourth `Expert` field is the
  row stride in bytes. Zero means tightly packed. Unaligned weights and padding
  between rows are supported. Inputs can be shared. Outputs must be disjoint
  from each other and all inputs.
* Empty batches and zero rows are valid. Empty activations produce zeros.
  Invalid formats, short buffers, undersized strides and arithmetic overflow
  return an error status before any writes.
* Q8_K uses native 292-byte blocks with a float scale, 256 signed bytes and
  16 signed 16-bit sums. The kernels use the scale and bytes directly, including
  −128. They center the unsigned byte dot product with a bias correction.

Both packed weight formats start with a little-endian binary16 scale `d`.
Each block contains eight groups of 32 weights.

| Format | Bytes | Group decoding |
|---|---:|---|
| IQ2_XXS | 66 | Four 8-bit indices into a 256-entry magnitude grid, four 7-bit indices into a 128-entry parity sign table, then 4-bit scale `s`. Multiply signed magnitudes by `d × (2s + 1) / 8`. |
| IQ1_S | 50 | 32 low index bytes followed by eight 16-bit headers. Each header contains four 3-bit high index fields, 3-bit scale `s` and a delta sign. Add +⅛ or −⅛ to the 2048-entry grid values and multiply by `d × (2s + 1)`. |

The [NOTICE](NOTICE) pins the upstream MIT codebook data. The library expands
them at compile time.

## Verification and cold-weight throughput

All 13 CTests passed on Linux with GCC 13.3 Release and Clang 18.1 ASan/UBSan.
Tests cover every code/sign or code/scale/delta combination, all binary16
patterns, ragged batches and concurrent callers. The allocation audit counted
zero C++ heap allocations across the first and subsequent calls on all threads.
On 1,045 rows from ten mixed experts with 17 blocks per row, cosine against a
double-precision bit-by-bit decoder was **0.9999999999999969** for scalar,
AVX2 and AVX-VNNI. The test requires ≥ 0.9995 per format and overall.
AVX-VNNI correctness was tested under Intel SDE 10.17 in Alder Lake mode.
Windows and native AVX-VNNI performance were untested.

Native AVX2, GCC 13.3 Release, Linux KVM guest with four AMD Ryzen 7 5800X
vCPUs. Each row below is the median of seven cold passes after one warmup.

| Threads | Packed weights | Median ms | GB/s |
|---:|---:|---:|---:|
| 1 | 261 MiB | 87.995 | 3.110 |
| 2 | 261 MiB | 81.966 | 3.339 |
| 4 | 261 MiB | 48.847 | 5.603 |

`iq_bench [threads [samples [auto|avx2|vnni|scalar]]]` uses 16 experts of each
format in scattered order, 4,608 rows each, K = 8,192 and 16-row tiles.
Each pass reads 273,678,336 distinct packed weight bytes. The benchmark
flushes weight cache lines with CLFLUSH and MFENCE before timing on this host,
with a separate eviction sweep on systems without CLFLUSH. It times the whole
`run` call and checks the output checksum afterward. GB/s is packed weight
bytes divided by elapsed seconds and 10⁹. It measures effective throughput
including decoding and scheduling. Physical DRAM traffic can differ.
