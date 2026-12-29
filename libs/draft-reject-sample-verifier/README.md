# draft-reject-sample-verifier

A standalone MIT-licensed C++20 library for greedy and stochastic speculative
decoding. It supports 1 to 131,072 tokens and has no external dependencies.

## Build and test

Use CMake 3.21 or newer and a C++20 compiler. To embed the library, use
`add_subdirectory` and link `draft_reject::draft_reject`.

```sh
cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/reject_sample_bench

cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DDRAFT_REJECT_SANITIZERS=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

`oss-build-slot` schedules builds in this workspace. Omit the prefix on machines
without it. The sanitizer option is for GCC or Clang on Linux. With MSVC 19.44
and a multi-configuration generator, add `--config Release` to the build and
`-C Release` to CTest. The benchmark will be in the `Release` subdirectory.

## Verify one draft

```cpp
#include <draft_reject/sampler.hpp>
#include <array>
#include <cstdio>

int main() {
    namespace dr = draft_reject;
    dr::Sampler sampler(3);
    std::mt19937_64 rng(123);
    std::array draft{dr::Distribution(3)};
    sampler.filter(std::array{1.2, 0.4, -0.6}, draft[0], {0.8, 2, 0.95});
    sampler.prepare(draft[0]);
    const std::array proposals{sampler.draw(dr::uniform01(rng))};

    // The second target row is conditioned on the proposed token.
    const std::array target{
        dr::Distribution(std::array{0.2, 0.3, 0.5}),
        dr::Distribution(std::array{0.4, 0.5, 0.1})
    };
    const auto result = sampler.verify(proposals, draft, target, rng);
    std::printf("accepted %zu, bonus %u\n", result.accepted, unsigned(result.bonus));
}
```

For K proposals supply K draft rows and K+1 target rows conditioned on the
same prefixes. Use the actual **post-filter** draft probabilities that generated
the proposals. Emit the first `result.accepted` proposals followed by
`result.bonus`. Discard the remaining proposals. K can be zero.

* `verify_greedy(proposals, target)` compares cached argmaxes until the first
  mismatch. Its bonus is the target argmax there or on the extra row. The
  lowest token ID wins an exact tie.
* `verify` consumes one 53-bit uniform per visited proposal and one for the
  bonus. The first rejection draws a replacement from that row's residual.
  Full acceptance draws from the extra target row.
* `Distribution` normalizes finite, nonnegative weights with positive mass.
  Refill with `assign_weights` or `sampler.filter(logits, row, options)`.
  Filtering uses temperature-scaled softmax, Top-K, then the shortest ranked
  prefix reaching Top-P of the retained mass. Zero K disables the cap.
  Zero temperature or zero P selects the argmax. Infinite temperature gives
  equal weight to finite logits. Negative infinity masks a token.
* `prepare(row)` and `prepare_residual(target, draft)` return the total mass.
  `cdf()` exposes the inclusive, unnormalized sums until the next preparation
  or verification. Reuse them with `draw(u)` for `0 <= u < 1`. An empty
  residual has zero mass and drawing from it throws `std::domain_error`.
  Invalid shapes or values throw `std::invalid_argument` and out-of-range
  proposal IDs throw `std::out_of_range`.

Construct rows and one sampler per worker before decoding. Each row stores
8V bytes of probabilities. The sampler reserves 12V bytes for its CDF and
ranking indices. Valid calls reuse this storage without heap allocations.

## Why rejection preserves the target

At a fixed prefix let p be the target and q the draft. Accepting x with
probability `min(1, p[x] / q[x])` contributes `min(p[x], q[x])` to its output
probability. Since both rows sum to one, the probability of rejection is

```text
R = 1 - sum(min(p, q)) = sum(max(0, p - q)).
```

For R > 0 the replacement contributes `R * max(0, p[x] - q[x]) / R`.
Adding both contributions gives exactly p[x]. For R = 0 every proposal
passes. Applying this argument at each accepted prefix gives the target
sequence law. A token with q[x] = 0 cannot be proposed by q. If supplied
explicitly it passes the guard `p[x] >= q[x]`, including when both are zero.

The identity holds in real arithmetic. The implementation uses FP64, a
four-token pairwise prefix scan, and fused comparisons against the unrounded
products `u * q[x]` and `u * R`. The first CDF value strictly above the
threshold wins, so zero-mass plateaus are skipped. If rounding erases the
entire positive residual after a rejection, verification draws from p.
Use default rounding and gradual underflow with fast math disabled.

On x86-64 the sampler selects AVX2/FMA at runtime when supported. Only the
packed kernel is compiled with those instruction flags. Force
`Backend::scalar` for the reference, or configure with
`-DDRAFT_REJECT_ENABLE_AVX2=OFF`. Explicit `Backend::avx2` requires
`avx2_available()`. Both paths use the same FP64 addition order.

The statistics test checks the identity exactly on binary fractions, then
compares one million independent draws per method with fixed seeds. The
measured two-sample TVD was **0.000678** (limit 0.005) and chi-squared was
2.68054 with 6 degrees of freedom. Speculative TVD against p was 0.000871.

## Release benchmark

Measured on Linux x86-64, Ryzen 7 5800X, GCC 13.3.0. Times are microseconds
per step for K = 1 with prebuilt rows and fixed seeds. Each step includes
verification, random draws, CDF construction and bonus selection. Rejection
uses the residual, while acceptance uses the extra target row.

| Vocabulary | Reject scalar | Reject AVX2 | Reject speedup | Accept scalar | Accept AVX2 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32,768 | 16.961 | 10.614 | 1.60× | 8.319 | 8.341 |
| 65,536 | 33.910 | 21.414 | 1.58× | 16.621 | 16.639 |
| 131,072 | 67.842 | 42.081 | 1.61× | 33.320 | 32.880 |

The benchmark warms up for 16 steps and reports the median of nine batches
of 256, 128 or 64 steps respectively. It checks that both backends produce
matching token checksums and reports throughput in steps per second.
