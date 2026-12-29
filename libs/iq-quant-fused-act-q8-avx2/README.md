# iq-quant-fused-act-q8-avx2

A standalone MIT-licensed C++20 library for the W13 → W2 boundary of an MoE expert.
It reads planar FP32 gate and up tensors once and writes Q8_K blocks directly.
The fused kernel tracks the maximum while computing `silu(gate) * up`, then
encodes the same 1 KiB stack tile before reusing it. No full FP32 activation
tensor or heap allocation is needed.

## Build and test

Use CMake 3.20+ and an x86-64 compiler. No third-party libraries are required.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j1
ctest --test-dir build -j1 --output-on-failure
./build/bench_fused_swiglu_q8
./build/bench_fused_swiglu_q8 --scalar

cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DIQ_SANITIZE=ON
cmake --build build-asan -j1
ctest --test-dir build-asan -j1 --output-on-failure
```

On Windows with Visual Studio 2022, use the x64 developer shell.

```powershell
cmake -S . -B build-msvc -G "Visual Studio 17 2022" -A x64
cmake --build build-msvc --config Release -j1
ctest --test-dir build-msvc -C Release -j1 --output-on-failure
.\build-msvc\Release\bench_fused_swiglu_q8.exe
```

Only SIMD translation units use `-mavx2 -mfma` on GCC/Clang or `/arch:AVX2`
on MSVC. Runtime dispatch checks CPU and OS support. The scalar path is also
available explicitly. The combined ASan/UBSan option targets GCC and Clang.

## Use

Link `iq_quant` and include `<iq_quant/fused_swiglu_q8.hpp>`. Each input has
`M * 2304` contiguous floats for `M = 1..8`. All counts are in 256-element blocks.

```cpp
using namespace iq_quant;
const auto blocks = M * kBlocksPerRow;  // 9 per row
fused_swiglu_q8(gate, up, out, blocks); // out points to blocks BlockQ8K objects

// Equivalent two-pass baseline with an M * 2304 float buffer
swiglu_f32(gate, up, tmp, blocks);
quantize_q8k(tmp, baseline, blocks);
```

Pass `Backend::Scalar` or `Backend::AVX2_FMA` as the last argument to select a
path. An unsupported SIMD request falls back to scalar. Keep outputs disjoint
from inputs. To reuse the gate buffer, call `fused_swiglu_q8_inplace(gate, up, blocks)`
with separate gate and up buffers. It writes 292 packed bytes per block at the
front of gate, leaving the remaining bytes untouched. Read packed bytes with
`std::memcpy` into a `BlockQ8K`.

## Numerical contract

- Use finite FP32 inputs, round-to-nearest-even and gradual underflow. Overflowing
  products saturate to finite FP32 limits. A zero block has all bytes zero.
- Each 292-byte block stores a positive FP32 scale `d = amax / 127` for nonzero
  inputs, 256 signed codes in `[-127,127]` and 16 signed 16-bit sums of consecutive
  groups of 16 codes. Decode with `d * qs[i]`. Scale endpoints are bounded to
  keep nonzero scales representable and decoded values finite.
- AVX2 evaluates `exp(-abs(gate))` by range reduction and a degree-six FMA
  polynomial. Tests check relative error below `1e-4` for normal results and
  absolute error within one FP32 subnormal step at underflow.
- Tests require byte equality between fused and two-pass outputs on each backend.
  The batch test compares both **after Q8_K quantization and dequantization**
  against an independent FP32 implementation, with maximum absolute error below
  `1e-4` and cosine at least `0.99999`. Rounding near a code boundary can differ
  across math implementations. Ordinary Q8 quantization itself is lossy.

## Benchmark

Each row reports median microseconds per expert over 11 trials, alternating
the order of the two paths. Hot runs reuse the same buffers. Cold runs use
distinct buffers per expert and flush cache lines with `CLFLUSH` before timing.
The estimated write plus reread avoided is `2 * M * 2304 * sizeof(float)`, or
18,432–147,456 bytes per expert. This estimate assumes both transfers reach
DDR5. Cache reuse can reduce actual memory traffic and speedup varies by CPU.
