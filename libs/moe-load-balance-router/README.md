# moe-load-balance-router

MIT-licensed C++20 dispatch and load balancing for Mixture-of-Experts inference
and training. The library uses only the standard library. All operations are
`noexcept` and allocate no heap memory. Callers own the buffers, expert
computation and EP communication.

## Use

Add this project with CMake's `add_subdirectory` and link `moe::router`.
[router.hpp](include/moe_load_balance_router/router.hpp) lists the required
span lengths. This example uses two tokens, two choices each and three experts.

```cpp
#include <moe_load_balance_router/router.hpp>
#include <array>

int main() {
    using moe::Index;
    const moe::Batch batch{2, 2, 3, 1, 1.0, moe::Policy::DROPLESS_MEGABLOCKS};
    const std::array<Index, 4> ids{0, 2, 1, 0};
    const std::array<float, 4> weights{0.25f, 0.75f, 0.5f, 0.5f};
    std::array<Index, 4> offsets, tokens, routes, inverse;
    std::array<Index, 3> load, scratch;
    std::array<Index, 1> sends;
    std::array<float, 4> packed_weights, packed;
    moe::DispatchBuffers out{offsets, load, tokens, routes, packed_weights,
                             inverse, {}, sends, scratch};
    auto result = moe::pack_moe_dispatch(batch, {ids, weights}, out);
    if (result.status != moe::Status::ok) return 1;

    const std::array<float, 2> input{4, 8};
    std::array<float, 2> output;
    auto active = out.packed_tokens.first(result.packed);
    if (moe::scatter_tokens(input, 1, active, packed) != moe::Status::ok) return 1;
    // Identity experts leave each packed range [offsets[e], offsets[e+1]) intact.
    if (moe::gather_weighted_sum(packed, 1, batch.top_k, inverse,
                                 packed_weights, output) != moe::Status::ok) return 1;
    return output == input ? 0 : 1;
}
```

## Routing contract

For `N = T * K`, route `t * K + k` has one expert ID and finite weight.
Use `1 <= K <= E`, `1 <= EP <= E` and a finite nonnegative capacity factor.
Repeated IDs count as separate assignments. Expert lists preserve route order.

- `DROP_OVERFLOW` keeps the first `ceil(capacity_factor * N / E)` routes per
  expert. A zero factor drops everything.
- `DROPLESS_MEGABLOCKS` packs all N routes into ragged CSR ranges. The overflow
  span can be empty.
- `REROUTE_OVERFLOW` reserves direct assignments first. In route order, each
  excess assignment goes to the least-loaded expert with space that the token
  has yet to visit. Lowest ID wins ties. This greedy policy drops the route
  if no eligible expert remains, even if another assignment could be moved.

The first `overflow_count` records identify the original route, requested
expert and replacement (`moe::npos` for a drop). Weights stay unchanged.
Weighted gather skips dropped routes and writes zero for fully dropped tokens.
Direct packing costs O(N + E + EP²). Rerouting scans up to E experts per overflow.

Supply `source_ranks[T]` for EP > 1. Contiguous groups of experts belong to
successive ranks, with one extra expert on each of the first `E % EP` ranks.
`send_counts[src * EP + dst]` includes local traffic and sums to `result.packed`.
Max/mean and population CV use accepted counts, including idle experts, and
are zero for an empty dispatch. Drop percentages distinguish fully lost
tokens (`dropped_token_pct`) from lost assignments (`dropped_route_pct`).

Initialize `BiasState` with zeroed bias and cumulative count arrays of length E.
After each batch call `update_bias(state, offered_load, gamma, bound)` with the
pre-cap histogram. It records cumulative counts and steps, and applies
`clamp(bias[e] - gamma * sign(load[e] - mean_load), -bound, bound)`.
Add these biases to the next batch's selection logits before top-K.

## Build and verify

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_moe_balance

cmake -S . -B build-san -DCMAKE_CXX_COMPILER=clang++-18 -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all"
cmake --build build-san -j1
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-san -j1 --output-on-failure
```

With Visual Studio, add `--config Release` to the build and `-C Release` to CTest.
On x86-64 Linux all seven tests passed with GCC 13.3 Release and Clang 18.1
ASan/UBSan. The 5,000 seeded randomized batches took 0.01 s and 0.37 s,
respectively. In the 500-step skew test, max/mean started at 1.75 and
averaged 1.03125 over the last 50 steps.

## Measured latency

Each cell shows **pack / unpermute** in µs per batch on the same Linux VM
with GCC 13.3 `-O3`. Median of seven timed runs after warmup, reusing buffers
and fixed seeded routes. K = 8, EP = 8, factor = 1. Pack includes validation
and telemetry. Unpermute includes weighted gather of one float per route.
Timings exclude feature scatter, expert execution and network transfers.

| T | E | Dropless | Drop | Reroute |
|---:|---:|---:|---:|---:|
| 16 | 64 | 0.483 / 0.234 | 0.420 / 0.208 | 1.592 / 0.233 |
| 16 | 256 | 0.675 / 0.234 | 0.638 / 0.204 | 1.201 / 0.232 |
| 128 | 64 | 2.879 / 1.788 | 2.875 / 1.811 | 7.422 / 1.792 |
| 128 | 256 | 3.201 / 1.789 | 3.081 / 1.829 | 29.683 / 1.896 |
| 1024 | 64 | 24.051 / 14.633 | 23.588 / 15.339 | 38.932 / 15.444 |
| 1024 | 256 | 27.036 / 14.989 | 26.536 / 15.601 | 105.555 / 15.901 |
