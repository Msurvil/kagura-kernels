# iq2s-iq3xxs-vnni-micro

A single-threaded C++20 static library for quantized GEMV and SwiGLU expert
inference on little-endian x86-64. It has no external dependencies. The
same row and token loops serve Scalar, AVX2 and VEX AVX-VNNI for every
batch size from 1 through 8.

| Format | Block type | Bytes per 256 weights | Magnitude grid | Signs | Scale interval |
| --- | --- | ---: | --- | --- | ---: |
| IQ2_XS | `BlockIQ2XS` | 74 | 512 × 8 | 7 bits plus parity | 16 |
| IQ2_S | `BlockIQ2S` | 82 | 1024 × 8 | 8 explicit bits | 16 |
| IQ3_XXS | `BlockIQ3XXS` | 98 | 256 × 4 | 7 bits plus parity | 32 |

## Build and test

Use CMake 3.20 or newer and a compiler with the VEX
`_mm256_dpbusd_avx_epi32` intrinsic. The Release build uses `-O3` with
GCC or Clang. Keep the global target at baseline x86-64 so dispatch can
safely run before any AVX instructions.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_iq_vnni_micro
```

For Windows, use a current Visual Studio 2022 x64 developer shell. CMake
applies `/arch:AVX2` to the two SIMD translation units. The VEX dot
product is isolated in [src/vnni.cpp](src/vnni.cpp).

```powershell
cmake -S . -B build-msvc -G "Visual Studio 17 2022" -A x64
cmake --build build-msvc --config Release -j1
ctest --test-dir build-msvc -C Release -j1 --output-on-failure
.\build-msvc\Release\bench_iq_vnni_micro.exe
```

For ASan, UBSan and leak detection on Linux, run

```sh
cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=Debug -DIQ_SANITIZE=ON
cmake --build build-sanitize -j1
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
  ctest --test-dir build-sanitize -j1 --output-on-failure
```

CTest compares each available backend and row mode bit for bit against an
independent per-weight decoder. It covers all eight token counts, odd row
tails, `-128` inputs, mixed experts, workspace validation, quantization,
allocation counts and grid fingerprints. The `native_vnni` test reports a
skip when the CPU lacks AVX-VNNI. On Linux, a non-sanitized build with
`objdump` also checks for 256-bit AVX2 instructions and VEX `vpdpbusd`.

## Use the library

Link the CMake target `iq::micro` and include [iq/micro.hpp](include/iq/micro.hpp).
For a library-only build set `BUILD_TESTING=OFF` and `IQ_BUILD_BENCHMARK=OFF`.
All views borrow memory. Keep inputs, outputs and scratch disjoint, and
allocate the buffers before entering the hot path.

```cpp
#include <iq/micro.hpp>

iq::Status project(std::span<const iq::BlockIQ2S> weights,
                   std::span<const iq::BlockQ8K> x,
                   std::span<float> y) {
    // 1024 output rows, 2048 input columns, four tokens.
    const iq::MatrixView w{weights, 1024, 2048};
    return iq::gemv(w, x, y, 4, iq::Backend::Auto, iq::RowMode::Two);
}
```

A matrix with `R` rows and `C` columns stores `R * (C / 256)` consecutive
blocks in row-major order. Each token has `C / 256` contiguous Q8_K blocks
and produces `R` contiguous floats. Dimensions must be positive and
`C` must be divisible by 256. Each `BlockQ8K` contains a float scale,
256 signed bytes and 16 signed block sums. GEMV only reads the scale and
bytes. `quantize_q8_k` populates all fields using the absolute peak divided
by 127 and rounding halfway cases away from zero. A zero scale produces an
all-zero block.

`expert` computes one expert for the caller's selected tokens. It applies
SiLU to the gate projection, multiplies by the up projection, requantizes
to Q8_K, then runs the down projection. Each matrix can use any of the
three formats independently. Both `H` and `I` must be multiples of 256.

```cpp
iq::Status run_mixed(std::span<const iq::BlockIQ2XS> gate,
                     std::span<const iq::BlockIQ2S> up,
                     std::span<const iq::BlockIQ3XXS> down,
                     std::span<const iq::BlockQ8K> x, std::span<float> y,
                     iq::ExpertWorkspace scratch, unsigned m) {
    constexpr std::size_t h = 2048, i = 1024;
    const iq::HeterogeneousExpertView w{{gate, i, h}, {up, i, h}, {down, h, i}};
    return iq::expert(w, x, y, scratch, m);
}
```

| Buffer | Minimum capacity |
| --- | ---: |
| Expert input | `M * H / 256` Q8_K blocks |
| Expert output | `M * H` floats |
| `scratch.gate`, `scratch.up` | `M * I` floats each |
| `scratch.hidden` | `M * I / 256` Q8_K blocks |

`Backend::Auto` uses CPUID and OS YMM-state support to select AVX-VNNI,
then AVX2, then Scalar. Use `available` or `best_backend` to inspect dispatch.
An unavailable explicit request returns `Status::UnsupportedBackend`.
Invalid dimensions or insufficient spans return `Status::InvalidShape`.
Quantization returns `Status::NonFinite` for NaN or infinity, including
non-finite hidden values in an expert. Earlier scratch blocks may already
have been written.

## Numerical design

The shared traits decode a 32-weight group once per row for all tokens.
The two-row kernel shares each activation load and sends an odd final row
to the one-row kernel. The 32-byte-aligned sign table expands all 256
possible masks to eight signed bytes. An IQ2 nibble `n` contributes a
factor `(2*n + 1) / 8` in its half of the group. IQ3 uses
`(2*n + 1) / 4` across both halves. The block multiplier `d` is binary16.

The SIMD paths use unsigned activation magnitudes and fold the activation
sign into the signed weight. This preserves the full input range and bounds
AVX2 pair sums by `2 * 128 * 62`. Each 256-bit scale vector holds four
copies of each half's odd multiplier. The scaled dot products in any float
lane sum to at most `32 * 128 * 62 * 31` in magnitude, below the exact
integer limit of binary32. The horizontal reduction uses int32 before
applying the common scale and accumulating blocks in order.

## Cold-DRAM benchmark

[Measured Scalar and AVX2 results](bench/results.md) cover all 24 cases.

`bench_iq_vnni_micro [auto|scalar|avx2|vnni]` checks both row modes and
times complete expert calls at `(H,I) = (2048,1024)` and `(5120,2304)` for
`M = 1,4,5,8`. Each case uses one format for all three projections.
The benchmark flushes the three weight matrices and Q8_K input from cache
with CLFLUSH and fences before starting each timer. Allocation, warm-up
and cache flushing are outside the measured interval. It alternates mode
order and reports the median of five runs per mode.

GB/s counts compressed weight bytes once per expert call,
`3 * H * I * sizeof(Block) / 256`, divided by elapsed seconds and 10⁹.
This is effective weight throughput. Scratch and activation traffic are
excluded from the byte count. Speedup is one-row time divided by two-row
time. Measure both modes on the target CPU, particularly for larger batches
where the two-row kernel needs more live accumulators.

## License and format data

[MIT](LICENSE). The constexpr grids expand compact ordinals derived from
the standard [ggml grid data](https://github.com/ggml-org/ggml/blob/1b7fc2e968acd728a254926a97e673ce375e0942/src/ggml-common.h).
All required data is checked in. Building and running require no downloads.
