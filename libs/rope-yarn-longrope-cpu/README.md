# rope-yarn-longrope-cpu

A standalone [MIT](LICENSE) C++20 library for in-place rotary position embeddings.
It uses only the standard library and compiler intrinsics. Valid apply calls allocate
no memory. Tables can be shared across threads rotating separate tensors.

## Use

Link the CMake target `rope::rope` after `add_subdirectory(rope-yarn-longrope-cpu)`.
The public API lives in [rope.hpp](include/rope/rope.hpp).

```cpp
#include <rope/rope.hpp>
#include <array>
#include <span>
#include <vector>

int main() {
    rope::Config config{128, rope::Variant::YaRN};
    config.scale = 8;
    const rope::Table table(config, 2048);
    const std::array<rope::Position, 2> t{0, 1}, h{4, 4}, w{5, 6};

    std::vector<float> text(2 * 32 * 128, 1.0f);
    auto video = text;
    rope::apply_rope_1d({std::span{text}, 32, 128}, table, t);
    rope::apply_mrope_3d({std::span{video}, 32, 128, rope::Layout::GPTJ},
                         table, {t, h, w}, {16, 24, 24});
}
```

- Storage is dense `[tokens, n_heads, head_dim]` in `float`, `rope::fp16` or
  `rope::bf16`. Rotation uses FP32 with round-to-nearest-even storage conversions.
  Use one nonnegative, in-table position ID per token per axis.
- The table rotates the first `d = rotary_dim` channels of each head and leaves
  the suffix intact. For `P = d/2` pairs, NeoX pairs `(i, i+P)` and GPT-J pairs
  `(2i, 2i+1)`. Temporal, height and width lengths count pairs and must sum to P.
  Each section uses its original frequency indices. Equal IDs give the 1D result.
- `Backend::Auto` checks CPUID and OS vector state for AVX2 and FMA, plus F16C
  for FP16. Otherwise it selects scalar. Pass `Backend::Scalar` or `Backend::AVX2`
  last to force a path. An unavailable forced backend, malformed shape or invalid
  active ID throws before any writes.

## Frequencies and attention scaling

| Variant | Inverse frequency for pair i |
| --- | --- |
| Standard | `f = base^(-i/P)`, with default base 10000 |
| LinearScale | `f / scale` |
| NtkAware | `f * scale^(-i/(P-1))`, requiring P > 1 |
| YaRN | Clamped linear ramp from `f` to `f / scale` across the pair indices for `beta_fast` and `beta_slow` rotations in the original context. Defaults are 32 and 1, with scale ≥ 1 |
| LongRoPE | `f / factor[i]`. Both factor spans must hold P positive floats. Uses `short_factor` through `original_context` and `long_factor` above it |

`Table(config, positions)` uses its row count as the context length. To select
LongRoPE factors independently of table capacity, use
`Table(build_frequencies(config, context_length), positions)`.

Unit-amplitude rotations preserve norms up to floating-point rounding. For YaRN,
`table.mscale()` returns `1 + 0.1 * ln(scale)`. Pass `rope::Amplitude::ApplyMscale`
as the third table argument to multiply both sine and cosine by this gain.
Applying it to both Q and K scales their rotated dot-product contribution by
`mscale²`. Use the default unit table if handling temperature separately.

## Build and test

Use CMake 3.21+ with GCC, Clang or MSVC. The sanitizer example uses Clang 18.

```sh
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release
cmake --build build/release -j1 --config Release
ctest --test-dir build/release -j1 -C Release --output-on-failure
./build/release/bench_rope_variants

cmake -S . -B build/sanitize -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_COMPILER=clang++-18 -DROPE_SANITIZE=ON
cmake --build build/sanitize -j1
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build/sanitize -j1 --output-on-failure
```

For Visual Studio generators the benchmark is under `build/release/Release/`.
Use `-DROPE_ENABLE_AVX2=OFF` to build only the scalar implementation.

## Measured performance

FP32 on an AMD Ryzen 7 5800X VM, GCC 13.3 `-O3`, one thread, AVX2/FMA,
32 heads × 128 channels. YaRN uses scale 8 with unit amplitude. 3D M-RoPE
uses Standard frequencies and sections [16, 24, 24].

| Layout | Tokens | YaRN µs | YaRN GB/s | M-RoPE µs | M-RoPE GB/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| NeoX | 1 | 0.333 | 98.41 | 0.408 | 80.22 |
| NeoX | 16 | 6.144 | 85.33 | 7.842 | 66.85 |
| NeoX | 128 | 50.033 | 83.83 | 75.825 | 55.32 |
| GPT-J | 1 | 0.339 | 96.56 | 0.405 | 80.88 |
| GPT-J | 16 | 5.860 | 89.46 | 7.251 | 72.30 |
| GPT-J | 128 | 47.886 | 87.59 | 67.387 | 62.24 |

The benchmark covers all three storage formats and accepts `--scalar`.
It reports per-call medians over seven timed batches after warm-up, excluding
table construction. Effective GB/s counts one tensor read and one write.
Repeated calls reuse buffers, so cache performance contributes to these figures.
