# serve-sampler-pipeline-avx2

A standalone MIT C++20 token sampler with runtime AVX2/FMA dispatch and a scalar
reference. It has no external library dependencies. Link the `serve_sampler`
CMake target and allocate one pipeline per concurrent stream.

```cpp
#include <serve_sampler/sampler.hpp>
#include <limits>

int main() {
    using namespace serve_sampler;
    SamplerPipeline sampler(152064);
    const float logits[]{1, 3, -std::numeric_limits<float>::infinity(), 2};
    const TokenId history[]{1, 3, 1};
    Parameters p;
    p.history_window = 128;
    p.repetition_penalty = 1.12f;
    p.frequency_penalty = 0.1f;
    p.presence_penalty = 0.2f;
    p.temperature = 0.85f;
    p.top_k = 64;
    p.min_p = 0.018;
    p.top_p = 0.9;
    const Sample result = sampler.sample(logits, p, 42, history);
    if (result.status != Status::ok) return 1;
    const TokenId next = result.token;
    return next == 2 || sampler.distribution().empty();
}
```

## Sampling contract

- Construct with a positive capacity up to `UINT32_MAX`. The workspace uses
  about 44 bytes per token on 64-bit systems. `sample()` allocates nothing and
  leaves the inputs untouched. `distribution()` borrows the last result until
  the next call.
- Pass history oldest first. Only the last `history_window` IDs count (default
  all). For each seen ID, divide positive scores by the repetition factor
  (at least 1) and multiply negative scores by it. Subtract frequency times
  count and presence once. Both additive penalties may be signed. Arithmetic
  uses FP64 and saturates the adjusted score to finite FP32.
- Zero temperature selects the maximum adjusted score directly. The lowest ID
  wins ties throughout. With positive temperature, Top-K runs first because
  scaling preserves rank. The AVX2 scan compares eight scores against the
  current heap cutoff. K of zero or at least the vocabulary size disables it.
- Compute FP64 weights `exp((score - max) / temperature)`. Min-P keeps weights
  at least `min_p` since the peak weight is 1. Top-P then keeps the shortest
  descending prefix reaching `top_p` of the remaining mass, with at least one
  token. Both thresholds are in [0, 1]. Defaults are 0 and 1 respectively.
- Normalize with compensated sums. The draw visits positive probabilities in
  descending score order when Top-K or Top-P is active, otherwise in ID order.
  One SplitMix64 output per seed supplies a 53-bit uniform variate. Supply a
  new seed for each new draw. There is no hidden RNG state.
- Negative infinity masks an ID. All masked, NaN or positive infinity, an
  invalid recent ID, invalid parameters or a size outside [1, capacity] return
  a specific error status, `no_token` and an empty distribution.

`Backend::automatic` selects AVX2 when both AVX2 and FMA are available.
Explicit `Backend::avx2` throws if unavailable. `Backend::scalar` always uses
`std::exp`. Default `Math::exact` uses the same exponential on each scaled lane
and matches the scalar probabilities bit for bit in the tested builds.
`Math::fast` enables a vector FMA polynomial on AVX2. Rounding near a filter or
draw boundary can change the result. Replay is bit-exact for fixed inputs,
settings, build and floating-point environment. Use normal IEEE rounding
without fast-math or flushing subnormals.

## Build and verify

Use CMake 3.20+ with GCC, Clang or MSVC 19.44. The commands use the workspace
build-slot wrapper. Omit that prefix outside this environment. With a
multi-configuration generator select Release at build and test time.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/sampler_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DSAMPLER_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

The sanitizer option uses GCC or Clang. Set `SAMPLER_ENABLE_AVX2=OFF` for
scalar-only builds and `SAMPLER_BUILD_BENCHMARK=OFF` to omit the benchmark.
The eight tests include an independent dense full-sort reference, seeded
replay, probability and boundary checks, and global allocation counters
around sampling from the first call.

## Release benchmark

The benchmark uses shuffled log-rank scores, fixed inputs and consecutive
seeds. Greedy uses zero temperature and no history. The full chain uses the
example settings with 128 history IDs. Each entry is the median of nine
rotating batches after 16 warm-up calls per backend. Each batch runs
`floor(32000000 / V)` draws. Speedups use unrounded scalar and AVX2 times.

Measured on Linux x86-64, Ryzen 7 5800X, GCC 13.3 Release. Latencies are
microseconds per token. Both speedup columns compare against scalar.

| V | Chain | Scalar | AVX2 exact | Speedup | AVX2 fast | Speedup |
|---:|:---|---:|---:|---:|---:|---:|
| 32768 | Greedy | 14.17 | 2.18 | 6.50× | 2.18 | 6.50× |
| 32768 | Full | 24.33 | 9.69 | 2.51× | 9.36 | 2.60× |
| 131072 | Greedy | 56.41 | 8.51 | 6.63× | 8.45 | 6.68× |
| 131072 | Full | 77.54 | 25.18 | 3.08× | 25.67 | 3.02× |
| 152064 | Greedy | 65.50 | 7.88 | 8.31× | 7.94 | 8.25× |
| 152064 | Full | 89.08 | 28.34 | 3.14× | 29.46 | 3.02× |

All three modes produced matching token checksums. The full chain retained
21 candidates. Only 64 scores reach exponentiation, so fast math gave no
consistent latency gain here. Both AVX2 modes share the greedy kernel, whose
second scan stops at the first maximum. Its position varies with the input.
