# sampler-warp-cpu

A standalone MIT-licensed C++20 CPU token sampler. It uses only the standard
library. Construct one workspace and Philox stream per concurrent caller.
All stages reuse caller-owned scratch and leave the input logits untouched.

## Build and test

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release -DSAMPLER_WARP_BENCHMARK=ON
cmake --build build-release --config Release -j2
ctest --test-dir build-release -C Release -j2 --output-on-failure
./build-release/bench_sampler

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_COMPILER=clang++-18 -DSAMPLER_WARP_SANITIZERS=ON
cmake --build build-sanitize -j2
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-sanitize -j2 --output-on-failure
```

CMake 3.20+ supports GCC, Clang and MSVC here. Visual Studio places the
benchmark in `build-release/Release/bench_sampler.exe`. The sanitizer option
requires GCC or Clang with ASan and UBSan.

## Use

Add this directory with CMake's `add_subdirectory` and link `sampler_warp::cpu`.

```cpp
#include <sampler_warp/sampler.hpp>
#include <array>

int main() {
    using namespace sampler_warp;
    const std::array logits{0.1f, 1.5f, 0.8f, -0.3f};
    const std::array<TokenId, 3> history{2, 1, 2};  // oldest first
    SamplerWorkspace workspace(logits.size());
    Philox rng(42, 0);  // seed, stream
    SamplingParams p;
    p.penalties.repetition_penalty = 1.1;
    p.temperature = 0.8;
    p.top_k = 3;
    p.top_p = 0.95;
    const auto [token_id, probability, logprob] = workspace.sample(logits, history, p, rng);
    return token_id == invalid_token;
}
```

`sample` applies the following stages in order. For custom pipelines call
`reset(logits)`, individual stage methods, then `draw(rng)`. Inspect the current
support with `candidates()` before the next mutation.

1. For each recent token, divide positive logits or multiply negative logits by
   the repetition factor once. Subtract frequency times count and presence once.
2. DRY finds the longest suffix of length `L` previously followed by each token
   in its own window. If `L >= allowed_length`, subtract
   `multiplier * base^(L - allowed_length)` once. A zero window disables either
   history stage. A zero multiplier disables DRY.
3. Divide by temperature. Zero selects the lowest-ID maximum without consuming RNG.
4. Top-k keeps the highest scores (zero disables). Top-p retains a descending
   probability prefix reaching the target mass. Min-p uses a fraction of the peak
   probability. Typical-p accumulates mass in order of distance from mean surprisal.
5. With probability `xtc_probability`, XTC removes all but the least likely
   choice at or above `xtc_threshold` and preserves the tail.
6. Draw from the final max-shifted softmax. Return the token ID, its normalized
   probability and natural log probability.

Use finite parameters. NaN and negative infinity mask logits. Positive infinities
share the mass equally. Filters preserve at least one valid candidate. Empty,
fully masked or oversized inputs return `{invalid_token, 0, -infinity}`.

Philox-4x32-10 takes a 64-bit seed as key. The counter holds a 64-bit block
index (optional third constructor argument) and a 64-bit stream, low words
first. Floats use the high 24 bits of one word and doubles the high 53 bits
of two consecutive words. These streams are bit-exact on IEEE binary32/64.
Sampling uses deterministic ID tie-breaks. Platform math libraries can differ
in the final bits of `exp`, `log` and `pow`.

## Measurements

Linux x86-64, AMD Ryzen 7 5800X, GCC 13.3, Release `-O3`. Median of seven
warmed batches rotating eight pre-generated inputs, in **µs/token**.

| Vocabulary | Greedy | Standard | Full |
| ---: | ---: | ---: | ---: |
| 32,768 | 16.79 | 86.71 | 94.12 |
| 131,072 | 66.70 | 332.11 | 344.41 |

Standard uses temperature 0.8, top-k 40, top-p 0.95 and min-p 0.05. Full adds
128-token penalties, 256-token DRY, typical-p 0.9 and XTC (probability 0.5,
threshold 0.1). The allocation test counted zero calls to replacement C++
allocation functions during sampling. The fixed-seed categorical test measured
χ² = 2.162 over 200,000 draws with four degrees of freedom.
