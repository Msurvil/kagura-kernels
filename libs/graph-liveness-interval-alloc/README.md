# graph-liveness-interval-alloc

A standalone C++20 library for static tensor workspace planning. Given a serial
operator schedule, `gla` computes live ranges and assigns aligned byte offsets
in a single reusable arena. Both calls use caller-owned storage and perform no
heap allocations. No GPU toolchain or third-party libraries are required.

## Example

```cpp
#include <gla/planner.hpp>

int main() {
    const gla::Tensor tensors[]{{64, 0, 16}, {32, 1, 16}, {64, 2, 16, true}};
    const gla::Use uses[]{{0, 1}, {1, 2}};
    gla::Interval ranges[3];
    gla::Scratch scratch[3];
    std::size_t offsets[3];
    if (gla::analyze(2, tensors, uses, ranges) != gla::Status::ok) return 1;
    const auto result = gla::plan(ranges, offsets, scratch);
    if (result.status != gla::Status::ok) return 1;
    // Tensor 2 reuses tensor 0's bytes. Tensor 1 stays live across both steps.
    return result.peak_bytes == 96 && offsets[0] == offsets[2] ? 0 : 1;
}
```

Tensor IDs are array indices. A tensor specifies
`{bytes, producer, alignment, retained}`. Step 0 holds arena inputs. Operators run at steps 1 through
`steps`. Each `{tensor, consumer}` use must follow its producer. Uses may be
unordered or repeated. Lifetimes include both endpoints, so a final read and
a write in the same step require separate storage. An unused tensor lives at
its producer. Retaining a tensor extends its lifetime through the final step.

You can also pass `{first, last, bytes, alignment}` intervals directly to
`plan`. Provide disjoint spans with at least one output and scratch entry per
tensor. Use the returned offsets relative to a base aligned to
`result.alignment` with `result.peak_bytes` accessible bytes. Alignments must
be powers of two. Empty tensors use offset zero and impose no base alignment.
Only consume outputs on success. `Status::overflow` means the live sum
overflowed or none of the attempted layouts fit in `std::size_t`.

## Placement and guarantees

The planner colors intervals in start order, assigning the lowest aligned gap
among conflicting tensors. For mixed sizes or alignments it also tries orders
based on decreasing size and alignment, keeping the best peak. Tensor ID breaks
ties. The maximum simultaneous live byte sum is a lower bound before padding.
Matching it proves optimality. Equal sizes with equal alignment also give
optimal coloring, even when padding is required.

For harder cases, pass a fourth argument to `plan` to budget extra search
(default zero). Each unit tries one more tensor in a partial address ordering.
An exhaustive search proves the minimum because every feasible placement has
an address order and shifting each tensor down to its first aligned address
above preceding conflicts cannot increase the peak. Search can take factorial
time. Check `result.optimal` for a proof. A false value means the plan is
feasible with no minimum guaranteed.

For *n* tensors and *e* uses, analysis costs O(n + e). Greedy planning takes
O(n²) time in the worst case. A search budget *b* adds O(bn) work. Planning
uses O(n) scratch and never builds an adjacency matrix.

## Build and verify

Use CMake 3.21 or newer with a C++20 compiler. For embedding, use
`add_subdirectory` and link `gla::gla`. Tests and the benchmark default to
enabled for top-level builds. The commands below use a local build scheduler.
Omit the `oss-build-slot` prefix on machines without it.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/bench_transformer

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DGLA_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

For multi-configuration builds, select `--config Release` when building and
`-C Release` when testing. The sanitizer option requires GCC or Clang.

## 40-layer transformer benchmark

The synthetic forward schedule has 480 operators and 561 FP16 activation
tensors, including the input. It uses batch 1, 256 tokens, width 1024,
16 heads, a 4096-wide feed-forward block and 64-byte alignment. Each layer
materializes attention scores, softmax probabilities and both feed-forward
intermediates. Seed 20261229 permutes tensor IDs. Weights, operator-internal
scratch and execution time are excluded.

The baseline reserves every activation separately for the entire run.
The benchmark checks the layout for overlap, warms up for 10 runs and reports
the median of seven batches of 200 analysis and placement calls.

| Metric | Linux x86-64, GCC 13.3 Release |
| --- | ---: |
| Dedicated activation buffers | 545,783,808 B (520.5 MiB) |
| Planned peak and live lower bound | 5,242,880 B (5 MiB) |
| Baseline / planned peak | 104.10× |
| Workspace saved | 99.04% |
| Median latency | 245.07 µs/plan |
| Throughput | 4,080.44 plans/s |

Timing varies by host. Byte counts describe the modeled activation workspace.

## License

MIT. See [LICENSE](LICENSE).
