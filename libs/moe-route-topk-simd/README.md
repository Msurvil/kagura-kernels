# moe-route-topk-simd

MIT-licensed C++20 MoE routing with no third-party dependencies. The caller owns
all buffers. Both routers and the CSR builder allocate zero heap memory, including
for batches. Concurrent calls can share read-only inputs and need separate writable buffers.

## Build and test

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build --output-on-failure
./build/bench_moe_route

cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DMOE_ROUTE_SANITIZE=ON -DCMAKE_CXX_COMPILER=clang++-18
cmake --build build-asan -j2
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-asan --output-on-failure
```

For MSVC, use an x64 generator, build with `--config Release` and run CTest with
`-C Release`. The combined sanitizer option requires GCC or Clang. To embed the
library, use `add_subdirectory` and link `moe_route::moe_route`. Tests and the
benchmark can be disabled with `BUILD_TESTING=OFF` and `MOE_ROUTE_BENCHMARK=OFF`.

## Usage

```cpp
#include <array>
#include <moe_route/route.hpp>

int main() {
    using namespace moe_route;
    constexpr std::size_t M = 4, E = 128, K = 8;
    std::array<float, M * E> logits{};
    std::array<float, E> bias{}, scores{};
    std::array<GroupScore, 8> groups{};
    std::array<Route, M * K> routes{};
    std::array<std::size_t, E + 1> offsets{};
    std::array<std::uint32_t, M * K> tokens{};

    const TopK options{K, true, 1.0f};
    const auto status = route_sigmoid_grouped_topk_batch(
        logits, M, options, {8, 4, 2}, bias, routes, {scores, groups});
    if (status != Status::Ok) return 1;
    return build_expert_csr(routes, M, K, E, offsets, tokens) == Status::Ok ? 0 : 1;
}
```

For softmax, call `route_softmax_topk_batch(logits, M, options, routes, {scores})`.
For a single token use `route_softmax_topk` or `route_sigmoid_grouped_topk` and omit
`M`. The [header](include/moe_route/route.hpp) lists all arguments and status codes.

- Inputs are dense row-major floats of shape `[M, E]`, with 1–32 tokens and
  `1 <= K <= E <= UINT32_MAX`. Output holds `M * K` routes in descending score
  order per row. Equal scores favor the lower expert or group ID.
- Softmax ranks max-subtracted exponentials. With renormalization off, the
  denominator includes every expert. With it on, only the selected mass is needed.
- Grouping divides E evenly into contiguous groups. Each group scores the sum
  of its best `m` corrected sigmoid scores (default 2). Supply an empty bias
  or E finite floats. Choose K within the winning groups' combined capacity.
  Both selection stages include bias. Weights use the original sigmoid values.
- `TopK` defaults to renormalizing selected weights to sum to one, then applying a
  finite nonnegative scale. Zero total mass gives zero weights. NaNs rank last
  with zero mass and count as negative infinity in group scoring. Positive
  infinities share softmax mass equally. If all non-NaN logits are negative
  infinity they share softmax mass equally. Sigmoid maps infinities to 0 or 1.
- Use disjoint writable spans, separate from all inputs. Reuse E scratch floats
  across the batch, plus `n_group` group records for grouped routing and another
  `m` floats appended to scratch when `m > 2`. CSR takes exactly `M * K` routes.
  Expert `i` receives `tokens[offsets[i]..offsets[i+1])` in original token order.

`Backend::Auto` checks CPU and OS support once. To force a backend, pass
`Backend::Scalar` or `Backend::AVX2` last. Unavailable requests return
`Status::UnsupportedBackend`. Use `-DMOE_ROUTE_AVX2=OFF` for a scalar-only build.
Both backends use the same range-reduced polynomial for exp and double-precision
sums. Bitwise parity assumes default IEEE rounding with gradual underflow.
AVX2 vectorizes selection through K=8. Larger K uses an in-place heap.

## Measured performance

AMD Ryzen 7 5800X, GCC 13.3, Linux x86-64, Release `-O3`, single thread.
Each cell shows **Scalar / AVX2 ns per token** for K=8 with renormalization.
Grouped runs use bias and 4 winning groups out of 8, with m=2.

| Router | E | M=1 | M=4 | M=8 | M=32 |
|---|---:|---:|---:|---:|---:|
| Softmax | 64 | 651.7 / 224.0 | 649.7 / 217.2 | 649.3 / 216.6 | 648.2 / 216.3 |
| Softmax | 128 | 1071.1 / 306.8 | 1031.8 / 290.4 | 992.1 / 279.3 | 958.3 / 268.8 |
| Softmax | 256 | 1575.4 / 409.1 | 1574.4 / 404.3 | 1572.7 / 403.9 | 1571.1 / 402.6 |
| Grouped | 64 | 904.1 / 282.3 | 874.9 / 261.7 | 869.0 / 260.9 | 863.5 / 258.3 |
| Grouped | 128 | 1372.6 / 342.0 | 1329.3 / 312.9 | 1318.8 / 309.5 | 1314.1 / 307.2 |
| Grouped | 256 | 2324.3 / 484.0 | 2257.6 / 462.6 | 2246.2 / 457.8 | 2237.1 / 457.3 |

The benchmark reports median latency and millions of tokens/s over seven timed
samples of 8,192 tokens each, cycling through 256 seeded rows after warmup.
At E=256 and M=32, AVX2 reached 2.484 million tokens/s for softmax and 2.187
million for grouped routing. Timings include validation and exclude CSR construction.
