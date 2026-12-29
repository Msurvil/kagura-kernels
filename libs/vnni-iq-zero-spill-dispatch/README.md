# vnni-iq-zero-spill-dispatch

A standalone MIT C++20 library for batched integer GEMV on x86-64. It selects
AVX-VNNI, AVX2 or scalar code after checking CPU and OS vector-state support.
The public API uses caller-owned spans and allocates no memory.

## Using the library

Link the CMake target `vnni_iq` and include `<vnni_iq/gemv.hpp>`. For example,
this computes two 128-column dot products using a single row of 2-bit weights.

```cpp
#include <vnni_iq/gemv.hpp>

int main() {
    using namespace vnni_iq;
    std::array<std::uint8_t, 128> indices{};
    std::array<std::uint8_t, 32> packed{};
    std::array<std::uint8_t, 256> activations{};
    std::array<std::int32_t, 2> output{};
    activations.fill(1);
    if (pack(Format::iq2, 1, 128, indices, packed) != Status::ok) return 1;
    Problem p{1, 2, 128, packed, activations, output};
    if (gemv(Format::iq2, p) != Status::ok) return 1;
    return output[0] == -384 && output[1] == -384 ? 0 : 1;
}
```

For N rows, M tokens and K columns, `output[r*M+t]` is the sum over k of
`weight[r,k] * activations[t*K+k]`. Buffers must be disjoint. Use
`layout(f, K)` for the number of input indices and packed bytes per row.
A partial block occupies a full packed block. Only its logical columns
contribute, via the scalar suffix. Activations need no padding. K=0 writes
zeros. The limit `max_columns = INT32_MAX / (255 * 11)` bounds every partial
sum. A pair of products has magnitude at most 5610, so the AVX2 signed
16-bit intermediate is exact.

| Format | Columns / bytes per block | Signed codebook in index order |
|---|---:|---|
| `iq1_5` | 512 / 96 | (-1,0), (1,0), (0,-1), (0,1), (-1,-1), (1,1), (-1,1), (1,-1) |
| `iq2` | 128 / 32 | -3, -1, 1, 3 |
| `iq3` | 256 / 96 | -11, -6, -3, -1, 1, 3, 6, 11 |

Each IQ1.5 index encodes positions i and i+32 within a group of 64 columns
for i from 0 through 31. Supply one index for each first member present.
For all formats, divide indices into groups of 32 lanes. IQ2 packs groups
0–3 into successive two-bit fields per byte. The other formats use three
32-byte strips. Groups 0–5 take two three-bit fields per strip. Groups 6
and 7 store their low bits in bits 6–7 of strips 0 and 1 respectively,
and their high bit in bits 6 and 7 of strip 2 respectively.

## Dispatch and spill checks

The VEX register file has 16 YMM registers. Both backends use the same
budget, reserving a register of headroom. For R rows and T active tokens,

```text
live = R*T accumulators + LUT/unpack + T activation vectors + 2 scratch <= 15
```

IQ2 uses a LUT and a decoded vector. IQ3 also keeps a mask, and IQ1.5 uses
a second LUT. The scratch slots cover the AVX2 ones vector and product
temporary. Split-field unpacking reuses the temporary. VNNI can use fewer
registers. A 2×8 tile needs 16 accumulators alone, or 28–29 registers total.

`next_tile(f, remaining, rows)` searches R in {1,2,4} and T in {1,2,4,5,8}.
It minimizes weight passes, avoids a one-token suffix and then maximizes
sharing of decoded weights and activation loads. This deterministic throughput
model avoids timing work during inference. Actual rankings can vary by CPU.
The four-token specialization has a three-token suffix, shown as `4[3]`.
M=8 runs 1×5 then 1×3. Row tails use smaller legal unrolls.
`MicroKernel<F,R,T>::run` requires whole tiles and rejects over-budget
specializations at compile time.

## Build and verify

Use a C++20 compiler with AVX-VNNI intrinsics, such as GCC 13, Clang 18 or
MSVC 19.44. The optional `oss-build-slot` prefix below schedules local builds.
Set both `BUILD_TESTING` and `IQ_BENCHMARK` to `OFF` for a library without
the over-budget comparison kernels.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/zero_spill_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DIQ_SANITIZE=ON -DIQ_BENCHMARK=OFF -DCMAKE_CXX_COMPILER=clang++-18
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

Runtime tests compare all 45 shape/format combinations against scalar GEMV
on each available backend. On Linux Release builds with objdump, CTest
also inspects 54 budgeted vector kernels, including suffixes, for vector
stack accesses, calls and EVEX instructions. It requires spills in all six
2×8 controls. Register allocation depends on compiler and flags. The check
covers the tested binaries, including VNNI code on hosts lacking VNNI.

## Benchmark

The default matrix covers M=1–8. An optional argument extends it through
M=128. GB/s counts the packed weight matrix once per call, regardless of
how often a kernel rereads it. Latency includes dispatch and output stores.
After warmup, the benchmark takes the median of nine batches of 12 calls,
alternating measurement order for M=8 and checking results against scalar GEMV.

Measured on the AVX2 host (Ryzen 7 5800X, Linux, GCC 13.3 Release, CPU 1,
N=256, K=4096, M=8) with `taskset -c 1 ./build-rel/zero_spill_bench`.
These are warm-buffer results for this run. The host did not expose AVX-VNNI.

| Format | 2×8 GB/s | 5+3 GB/s | 2×8 µs | 5+3 µs | Speedup |
|---|---:|---:|---:|---:|---:|
| 1.5b | 1.699 | 2.260 | 115.73 | 87.00 | 1.330× |
| 2.0b | 2.758 | 3.172 | 95.06 | 82.64 | 1.150× |
| 3.0b | 3.809 | 4.500 | 103.22 | 87.37 | 1.181× |
