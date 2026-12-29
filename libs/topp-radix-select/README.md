# topp-radix-select

A single MIT-licensed C++20 header for Top-K and Top-P logit thresholds. Both
selectors run in O(V) time, leave logits unchanged, and use fixed stack storage
with zero heap allocations. There are no dependencies beyond the standard library.

Copy [the header](include/topp_radix_select.hpp) into your include path, or use
`add_subdirectory(topp-radix-select)` and link `topp-radix-select::topp-radix-select`.

```cpp
#include <topp_radix_select.hpp>
#include <array>
#include <cassert>

int main() {
    using namespace topp_radix_select;
    const std::array logits{3.f, 7.f, 7.f, 7.f};
    const auto k = radix_select_topk(logits, 2);
    assert(k.count == 2 && k.last.token_id == 2);
    assert(!k.contains(3, logits[3]));

    std::array<token, 2> out;
    const auto p = radix_select_topp(logits, 0.5);
    const auto written = copy_selected(logits, p, out);
    assert(written == 2 && out[0].token_id == 1 && out[1].token_id == 2);
}
```

## Contract

- `float_to_sortable_u32` is a bijection over binary32 bit patterns, including NaN
  payloads. Selection ranks values in descending order with +0 ahead of −0,
  all NaNs tied below −∞, and smaller token IDs winning ties. IDs are input indices.
- `cutoff.count` is the prefix length in rank order. `cutoff.last` is its final
  token when nonempty. Empty input, more than `UINT32_MAX` logits, K = 0,
  nonpositive p, and NaN p give an empty result. K saturates at V.
- `copy_selected` writes pairs in **token ID order** to disjoint caller storage.
  Insufficient capacity returns zero without writing. The overload
  `radix_select_topk(logits, out)` uses `out.size()` as K and fills the output.
- Top-P masks NaN and −∞. All masked gives an empty result. Positive infinities
  share all mass equally. For p ≥ 1 the full support is kept, including finite
  tails whose exponentials underflow when there is no positive infinity.

## Algorithm

Top-K refines one radix prefix at a time. The default 11-bit digits take at most
three histogram passes and 8 KiB of counters. `radix_select_topk<8>` takes up to
four passes and 1 KiB. A final scan resolves the boundary ID.

Top-P bins the distance from the maximum logit in steps of 1/8, keeping the
entire far tail in one bucket. It refines only the winning interval in up to
four 8-bit radix passes. The 256 weighted bins occupy 40 KiB. For 0 < p < 1,
selection stops at the first prefix whose mass reaches `p * total`. Each weight
is a binary64 `exp(logit - max)`. Fixed-size integer accumulators sum those
weights exactly and round each compared sum once to binary64, so histogram
grouping cannot change the result. Use default IEEE rounding and disable fast math.

## Build and verify

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j2
ctest --test-dir build-release -j2 --output-on-failure
./build-release/bench_radix_select

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=RelWithDebInfo -DTOPP_RADIX_SANITIZE=ON
cmake --build build-sanitize -j2
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-sanitize -j2 --output-on-failure
```

CTest checks cutoffs and membership against an independent `std::stable_sort`
oracle and counts C++ allocations. GCC 13.3 and Clang 18.1 passed on Linux.
MinGW-w64 passed syntax checks. Native MSVC was untested. With Visual Studio,
use `--config Release` for builds and `-C Release` for CTest. The combined
sanitizer option requires the GCC or Clang driver.

## Measured µs per generated token

AMD Ryzen 7 5800X, Linux, GCC 13.3, `-O3`, single thread. Medians of 15 calls
after warmup on seeded normal logits (σ = 2). One call finds one threshold over
V read-only logits. Timings include refilling preallocated baseline buffers and
exclude output materialization. Each timed result is checked for agreement.

| V | Task | Radix 8 | Radix 11 | partial_sort | nth_element |
|---:|:---|---:|---:|---:|---:|
| 32,768 | K = 40 | 150.6 | 80.6 | 38.9 | 200.9 |
| 32,768 | K = 1024 | 106.5 | 62.1 | 342.2 | 232.5 |
| 32,768 | p = 0.9 | 603.2 | — | 3889.4 | 616.0 |
| 128,256 | K = 40 | 533.1 | 298.6 | 141.8 | 1116.0 |
| 128,256 | K = 1024 | 503.0 | 287.9 | 490.9 | 1170.0 |
| 128,256 | p = 0.9 | 2341.4 | — | 10493.8 | 2681.3 |
| 256,000 | K = 40 | 879.3 | 415.9 | 270.6 | 2311.5 |
| 256,000 | K = 1024 | 1198.9 | 743.8 | 632.5 | 2240.7 |
| 256,000 | p = 0.9 | 4208.8 | — | 19422.9 | 4885.8 |

For Top-P, `partial_sort` grows a sorted prefix from V/8 by doubling its length.
`nth_element` partitions at the median and discards one half by its mass.
Both compute stabilized weights. For K = 40, `partial_sort` won at all three sizes.
