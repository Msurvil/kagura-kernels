# iq2xxs-2row-m5-vnni-micro

MIT-licensed C++20 CPU kernels for an IQ2_XXS MoE expert. The static
library has no external dependencies. It runs on little-endian systems
with IEEE floats and dispatches at runtime on x86-64.

## Build and verify

Use a recent C++20 compiler with VEX AVX-VNNI intrinsics, for example GCC 13,
Clang 18 or MSVC 19.44. CMake 3.20 or later is required.

```sh
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release
cmake --build build/release -j1
ctest --test-dir build/release --output-on-failure
build/release/bench_iq2xxs_2row 4 9

cmake -S . -B build/asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DIQ2XXS_SANITIZE=ON
cmake --build build/asan -j1
ctest --test-dir build/asan --output-on-failure
```

ASan + UBSan use GCC or Clang. For Visual Studio select x64 and use
`--config Release` for the build and `-C Release` for CTest. Set
`IQ2XXS_SIMD=OFF` for a portable scalar build. Consumers can disable
`BUILD_TESTING` and `IQ2XXS_BENCHMARK` and link the `iq2xxs` target.

## Calling an expert

```cpp
#include <iq2xxs/iq2xxs.hpp>
#include <vector>

bool evaluate(iq2xxs::ExpertView expert, const float* x, std::size_t m, float* y) {
    using namespace iq2xxs;
    std::vector<BlockQ8K> qx(m * (expert.H / 256)), qi(m * (expert.I / 256));
    std::vector<float> inter(m * expert.I);
    return fused_expert_2row(expert, x, m, y, {qx, qi, inter});
}
```

Allocate these buffers once and reuse them between calls. Each concurrent
call needs its own workspace. All views borrow dense, disjoint, row-major
buffers. Dimensions H and I are positive multiples of 256, M is 1 through 8.

| Buffer | Shape | Contents |
|---|---|---|
| x, y | M × H | float input and output |
| w13 | 2I × (H/256) | I Gate rows followed by I Up rows |
| w2 | H × (I/256) | Down rows |
| inter | M × I | SiLU(Gate) × Up |

The fused path quantizes x once, computes Gate and Up together, writes
SwiGLU directly, quantizes inter once, then pairs adjacent Down rows.
The library uses no internal threads or heap allocations. Call
`quantize_activations_q8k` separately to reuse a quantized input across
matrices. `matmul_2row_q8k` accepts odd row counts and an optional output
stride for row sharding. At M=5 it selects the same dedicated 2×5 tile as
`matmul_2row_m5_q8k`. M=6..8 uses two smaller token tiles.

The functions return false for invalid shapes, null required pointers,
short workspace spans or unsupported explicit backends. Callers supply
valid buffer extents and finite values in the normal inference range.
Q8 blocks use peak absolute value divided by 127, rounded to nearest
under the default floating-point mode. Zero blocks have zero scale and
nonzero scales are floored at the smallest normal float. Prequantized
codes must be in [−127,127] for exact byte negation.

## Format and SIMD

Each 66-byte block starts with an IEEE binary16 scale d. The remaining
eight 8-byte groups each encode 32 weights. Four grid indices precede a
little-endian word with four 7-bit sign indices and a high scale nibble s.
The sign mask extends each index to even parity. Each weight equals
`d * (s + 0.5) * 0.25 * signed_grid_byte`. See [NOTICE](NOTICE) for table credits.

Runtime dispatch checks AVX, FMA, OS YMM state and AVX2, then CPUID
7.1 EAX bit 4 for AVX-VNNI. GCC and Clang use per-source ISA flags.
MSVC uses `/arch:AVX2` for both SIMD files. The VNNI file explicitly
calls the VEX dot-product intrinsic. Both paths construct 32 magnitudes
and signs in YMM registers and apply PSIGNB. AVX2 folds `2*s + 1` into
PMADDWD and halves the block factor. The 2×5 tile has ten independent
float vector sums and reduces each only after processing all K.

## Cold-weight throughput

`bench_iq2xxs_2row [threads] [passes]` defaults to hardware concurrency and
five passes. Persistent workers run independent H=5120, I=2304 experts
over a randomized pool of at least 256 MiB. Each pass visits every slab
once. Four workers rotate 32 slabs (278.4 MiB). Both variants time input
quantization, W13, SwiGLU, intermediate quantization and W2, and check
sampled output checksums across all tokens.

The median wall time per pass divided by expert count measures aggregate
ms/expert. Decimal GB/s counts 9,123,840 compressed weight bytes once per
expert, including at M=5. This is effective weight bandwidth. Actual DRAM
traffic and cache misses require hardware counters. Use a pool larger than
the last-level cache and enough cores to saturate the memory channels.
