# avx-iq2xxs-moe

A standalone MIT-licensed C++20 library for single-threaded IQ2_XXS expert inference
with 1–8 tokens. Scalar, AVX2 and AVX-VNNI kernels share a token-major API. The SIMD
kernels decode each group of 32 weights once for the batch and reduce four token
dots together when possible. Inference uses caller-owned storage throughout.

## Build and verify

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j2
ctest --test-dir build-release --output-on-failure
./build-release/bench_iq2xxs

cmake -S . -B build-sanitize -DCMAKE_CXX_COMPILER=clang++-18 \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo -DIQ2XXS_SANITIZE=ON
cmake --build build-sanitize -j2
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 \
  ctest --test-dir build-sanitize --output-on-failure
```

Use `add_subdirectory` and link `iq2xxs::iq2xxs`. CMake 3.21+ probes the compiler
for each ISA and applies flags only to the corresponding source files. With a
multi-configuration generator such as Visual Studio, build with `--config Release`
and run CTest with `-C Release`. Sanitizers require GCC or Clang.

`Backend::Auto` checks CPUID and OS support for YMM state once. An unsupported
explicit request falls back from AVX-VNNI to AVX2 to Scalar. Use
`backend_available` or `resolve_backend` to check. Pass `-DIQ2XXS_VNNI=OFF` for
an AVX2 ceiling or `-DIQ2XXS_AVX2=OFF` for scalar only. Keep global compiler flags
at the deployment baseline.

## Zero-copy expert

The example binds three tightly packed, externally owned matrices and allocates
scratch once for any supported batch. Keep the weights alive and immutable.
Concurrent calls can share the views with separate scratch and output buffers.

```cpp
#include <iq2xxs/iq2xxs.hpp>
#include <vector>

struct Runner {
    using Weights = std::span<const iq2xxs::BlockIQ2XXS>;
    iq2xxs::ExpertView expert;
    std::vector<std::byte> scratch;

    Runner(Weights gate, Weights up, Weights down, std::size_t h, std::size_t i)
        : expert{{gate, i, h, h / iq2xxs::QK},
                 {up,   i, h, h / iq2xxs::QK},
                 {down, h, i, i / iq2xxs::QK}},
          scratch(expert.scratch_bytes(iq2xxs::max_batch)) {}

    bool run(std::span<const float> x, std::span<float> y, std::size_t m) {
        return iq2xxs::forward(expert, x, y, scratch, m);
    }
};
```

- `MatrixView` takes weights, rows, columns and row stride in **blocks**. Padded
  rows are supported. H and I must be positive multiples of 256. `expert.valid()`
  checks dimensions, strides and the last accessed block of every matrix.
- Both `x` and `y` contain M contiguous vectors of H floats. Use disjoint buffers,
  finite inputs and scales, and default round-to-nearest FP32 arithmetic.
  `forward` computes `down(SiLU(gate(x)) * up(x))`. Invalid sizes return false.
- `scratch_bytes(m)` includes alignment slack and returns zero on invalid input.
  Scratch holds two M×I float arrays and M×max(H,I)/32 activation groups.
  The gate and up projections share the quantized input. The down projection
  reuses that storage for the quantized intermediate.

## Format and numerical contract

Each little-endian, two-byte-aligned `BlockIQ2XXS` stores 256 weights in 66 bytes.
A binary16 scale precedes eight pairs of little-endian 32-bit words. The first
word selects four 8-lane magnitude vectors by byte index. The second holds four
7-bit even-parity sign indices, then the high nibble `ls`. Multiply each signed
magnitude by `float(d) * (0.5 + ls) * 0.25`. See [NOTICE](NOTICE) for the codebook
data license. `quantize_block` is a least-squares fixture encoder. `dequantize`
and `gemv_fp32` provide the scalar FP32 reference.

`quantize_q8` writes one `BlockQ8` per 32 floats, with scale `max(abs(x)) / 127`
and signed bytes rounded to nearest. A zero scale produces zero bytes.
`dot_iq2xxs_q8` and `gemv_iq2xxs` accumulate each group in int32, apply the
product of the two scales and add groups in order in FP32. Tests require bitwise
equality with an independent quantized-dot oracle for every M. On the test
fixtures the maximum relative infinity-norm errors against unquantized FP32
activations were 0.684% for GEMV and 1.175% for the full expert.

## Measured performance

AMD Ryzen 7 5800X, GCC 13.3, Linux x86-64, Release `-O3`, one thread. Each
measurement is the median of five timed samples after warmup, using deterministic
packed weights. One expert call includes both activation quantizations, all
three projections and SiLU. Effective GB/s counts the compressed weights once
per batch, `3 * H * I * 66 / 256` bytes per call. AVX-VNNI compiled and fell
back to AVX2 on this CPU.

| H | I | M | Scalar ms/expert | AVX2 ms/expert | AVX2 GB/s | Speedup |
|--:|--:|--:|-----------------:|---------------:|----------:|--------:|
| 2048 | 1024 | 1 | 3.952 | 0.683 | 2.375 | 5.79x |
| 2048 | 1024 | 4 | 5.682 | 1.027 | 1.579 | 5.53x |
| 2048 | 1024 | 5 | 6.667 | 1.341 | 1.210 | 4.97x |
| 2048 | 1024 | 8 | 8.832 | 1.768 | 0.918 | 5.00x |
| 5120 | 2304 | 1 | 22.138 | 3.831 | 2.381 | 5.78x |
| 5120 | 2304 | 4 | 31.769 | 5.740 | 1.589 | 5.53x |
| 5120 | 2304 | 5 | 37.337 | 7.470 | 1.221 | 5.00x |
| 5120 | 2304 | 8 | 48.991 | 10.000 | 0.912 | 4.90x |
