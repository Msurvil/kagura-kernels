# opt-cpu-8bit-adamw-avx2

A standalone MIT C++20 library for AdamW-8bit and Lion-8bit on x86-64 CPUs with
AVX2 and FMA. The caller supplies host weights and FP32 gradients. The optimizer
owns the compressed moments. Any device transfers stay with the caller.

## Use

Link the CMake target `opt8bit::opt8bit`. This example runs a step with four
threads, including the calling thread.

```cpp
#include <opt8bit/optimizer.hpp>
#include <vector>

int main() {
    constexpr std::size_t n = 65537;
    std::vector<float> weights(n, 1.0f), gradients(n, 0.25f);
    opt8bit::Parameters params{.weight_decay = 0.01f, .max_grad_norm = 1.0f};
    opt8bit::Optimizer opt(n, opt8bit::Algorithm::adamw, params, {.threads = 4});
    opt.step(weights, gradients, 0.001f);
}
```

For Lion, select `opt8bit::Algorithm::lion` and set `params.beta2 = 0.99f` before
construction to use the benchmark settings for momentum. The shared defaults
are β₁ = 0.9 and β₂ = 0.999. Set `max_grad_norm` to zero to disable clipping.

For BF16, pass a `std::vector<opt8bit::BFloat16>` as weights. Arithmetic stays in
FP32 until the final store. Rounding defaults to nearest even. Select
`Execution{.threads = 4, .rounding = Rounding::stochastic, .seed = 42}` in the
`opt8bit` namespace for random rounding keyed by step and absolute index.

- Supply exactly the configured length and finite values in range for FP32
  intermediates. Use disjoint buffers or the same FP32 span for both inputs.
- Each step is synchronous. Serialize calls on one optimizer. Workers persist
  across steps and handle whole blocks in chunks of 32 blocks by default.
- A positive clipping limit triggers a fixed-order FP64 norm pass. The fused
  kernel scales gradients, updates the moments and applies decoupled decay.
  AdamW uses bias-corrected moments with epsilon outside the square root.
  Lion steps by the sign of the β₁ blend, including zero for cancellation,
  then saves the β₂ blend of the old momentum and gradient.
- `momentum().at(i)` and `variance().at(i)` decode individual values. Lion's
  variance view is empty. Include `<opt8bit/reference.hpp>` for the scalar
  FP32 `opt8bit::Reference` with the same learning-rate argument.

## Moment storage

Each block of up to 256 values stores one FP32 absolute maximum per moment.
The signed map doubles its resolution per decimal decade toward magnitude one.
The unsigned map uses `(code / 255)⁶` to preserve tiny squared gradients.
AVX2 gathers exact table entries and multiplies by the block scale. After the
weight update, a sign/exponent/mantissa lookup and one midpoint comparison
per lane select the nearest level. Ties go to the higher level.

For N parameters and B = ceil(N / 256), FP32 AdamW uses 8N moment bytes.

| Optimizer | Code bytes | Total moment bytes | Code reduction | Reduction with full blocks |
|---|---:|---:|---:|---:|
| AdamW-8bit | 2N | 2N + 8B | 4× | 3.938× |
| Lion-8bit | N | N + 4B | 8× | 7.877× |

Both reductions use FP32 AdamW as the baseline. Against FP32 Lion (4N bytes),
Lion-8bit has a 4× code reduction. Lion always uses exactly half the AdamW-8bit
state. `code_bytes()` counts codes and `state_bytes()` includes scales.
These counts exclude caller buffers, shared tables, worker stacks and runtime
overhead. There is no persistent FP32 weight copy or full-size scratch array.

## Build and verify

CMake 3.20+ and a C++20 toolchain are sufficient. The library targets Linux
with GCC or Clang and Windows with MSVC 19.44. The commands below use the
workspace build scheduler. Omit the `oss-build-slot` prefix outside this workspace.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/opt8bit_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DOPT8BIT_SANITIZE=ON -DOPT8BIT_BENCH=OFF -DCMAKE_CXX_COMPILER=clang++-18
oss-build-slot cmake --build build-asan -j1
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

For multi-configuration builds add `--config Release` to the build and
`-C Release` to CTest. The combined sanitizer option uses GCC or Clang.

The nine tests cover lookup boundaries, scalar and SIMD updates, BF16,
bitwise 1T/4T equality, invalid inputs, state sizing, C++ allocation counts
from the first step, and independent FP32 and 8-bit training runs.

| Final objective, Linux Release | AdamW FP32 | AdamW 8-bit | Lion FP32 | Lion 8-bit |
|---|---:|---:|---:|---:|
| Quadratic, condition 10,000, 600 steps | 5.086e-14 | 1.916e-13 | 5.855e-8 | 6.290e-8 |
| Logistic regression, 640 rows, 263 features, 160 steps | 0.398753088 | 0.398753087 | 0.398753442 | 0.398753478 |

## Throughput

The benchmark times 33,554,432 FP32 weights with fixed seeded gradients,
clipping disabled, two warmups and five measured steps per configuration.
GB/s counts logical traffic per step as 12N bytes for weights and gradients
plus twice `state_bytes()`. It excludes cache and synchronization traffic.

Measured on Linux with four visible CPUs (Ryzen 7 5800X), GCC 13.3 Release.
Times are medians and can vary with scheduling and memory contention.

| Optimizer | Threads | ms/step | Mparams/s | GB/s | State bytes |
|---|---:|---:|---:|---:|---:|
| AdamW-8bit | 1 | 90.21 | 371.94 | 5.97 | 68,157,440 |
| AdamW-8bit | 4 | 47.74 | 702.87 | 11.29 | 68,157,440 |
| Lion-8bit | 1 | 54.58 | 614.72 | 8.63 | 34,078,720 |
| Lion-8bit | 4 | 30.00 | 1,118.34 | 15.69 | 34,078,720 |
