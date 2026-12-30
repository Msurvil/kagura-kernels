# graph-golden-ref-runner

Check an elementwise float graph against a fused implementation on the CPU.
This MIT-licensed C++20 library uses only the standard library. It accepts two
independent graphs or can fuse the reference graph for you.

## Run a check

Link `graph_golden::runner` after adding this directory with `add_subdirectory`.

```cpp
#include <graph_golden/runner.hpp>
#include <array>
#include <vector>

int main() {
    namespace gg = graph_golden;
    using gg::Op;
    const gg::Graph graph{3, {
        {Op::mul, {0, 1}}, {Op::add, {3, 2}}, {Op::relu, {4}}
    }, {5}};
    const gg::Program reference(graph), candidate(graph, gg::Fusion::enabled);
    constexpr std::size_t width = 2;
    const float inputs[]{2, -3, 4, 2, 1, 1};
    std::vector<float> work(gg::workspace_size(reference, candidate, width));
    std::array<gg::Report, 1> reports{};
    const gg::Tolerance limits{2, 1e-6, 0.999999};
    return gg::check(reference, candidate, width, inputs, work, reports, limits) ? 0 : 1;
}
```

The example computes `relu(x * y + bias)` and compares lanes `[9, 0]` from both
plans. Inputs occupy IDs starting at zero. Each node refers to earlier IDs and
defines `input_count + node_index`. The last list selects output IDs in order.
Both programs need the same input and output counts.

- Pack each input's `width` floats contiguously. Every tensor has the same positive width.
  Use `Node::constant(value)` to broadcast a scalar.
- The planner drops unreachable nodes and reuses slots after their last read.
  It preserves shared intermediates and requested outputs. Optional fusion folds
  single-use `mul` into `add`, then `add` or `mul_add` into `relu`. You can also
  supply explicit `mul_add`, `add_relu`, `mul_add_relu` and `sub` nodes.
- Planning can allocate. Successful evaluation and comparison use caller-owned
  storage. Size the workspace in floats, keep it disjoint from inputs and supply
  one report per output. For one plan, use `program.workspace_size(width)` and
  `program.evaluate(width, inputs, work)`. Its output views borrow the program
  and both buffers. Read them before reusing the storage.

## Numerical contract

`check` fills all reports. Use `compare(a, b, limits)` directly for two nonempty
spans of equal length. A finite output passes when **all three** limits hold.
Defaults require exact values. Separate multiplication and addition round twice.
The fused forms use `std::fma` and round once, so cancellation can produce many
ULPs of error near zero even for a tiny absolute difference.

| Limit | Rule | Disable with |
| --- | --- | --- |
| `max_ulps` | Largest binary32 step distance ≤ limit, counting both zeros as one value | `0xffffffffu` |
| `max_abs` | Largest absolute difference in double precision ≤ limit | Positive infinity |
| `min_cosine` | Cosine similarity ≥ limit, using ordered compensated double sums | `-1` |

Two zero vectors have cosine 1. One zero vector gives cosine 0. Any NaN or
infinity in an output fails the check and sets `first_nonfinite`. For finite
outputs, `worst_ulps` and `worst_abs` locate the first maxima. `first_failure`
is the first failing lane, or `npos` on success or a cosine-only failure.

Invalid graphs, buffers, widths or tolerances throw `std::invalid_argument`.
Size overflow throws `std::length_error` and invalid output indexing throws
`std::out_of_range`. Use the default floating-point environment with gradual
underflow and round-to-nearest. The build disables implicit contraction.

## Build and verify

Use CMake 3.20 or newer and a C++20 compiler. These commands use the workspace
build wrapper. Outside this workspace, omit `oss-build-slot`.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/graph_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug \
    -DCMAKE_CXX_COMPILER=clang++-18 -DGRAPH_GOLDEN_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

The sanitizer configuration uses ASan and UBSan on Linux. With a multi-config
Windows generator, add `--config Release` to the build and `-C Release` to CTest.
Run `build-rel/Release/graph_bench.exe`.

## Benchmark

Each suite runs 64 seeded cases of width 1,024 for 128 timed rounds after one
warm-up sweep. One pair includes both evaluations and comparison of every
output. Planning, allocations and input generation are outside the timed loop.
The executable exits with failure if a suite fails to fuse or any pair fails.

The generator uses xorshift32 with seed `0x6d2b79f5`. Inputs span [−1, 1).
The last two suites shift the bias away from zero by 1.25 to bound cancellation
and use limits of 2 ULPs, 2⁻²¹ absolute error and 0.999999999999 cosine.
`add_relu` requires exact equality. The fusion test checks near-zero cancellation
and intermediate overflow separately.

The measured Release run on Linux x86-64 with GCC 13.3 passed **24,576 of
24,576 pairs (100%)**. The residual graph compares two outputs per pair.
Timings depend on the host. The lowest observed cosine was 0.9999999999999996.

| Suite | Ops | Pairs/s | µs/pair | Million values/s | Max ULPs | Max abs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `add_relu` | 2 → 1 | 208,697.74 | 4.79 | 213.71 | 0 | 0 |
| `mul_add` | 2 → 1 | 95,324.36 | 10.49 | 97.61 | 1 | 2.384186e-7 |
| `residual` | 6 → 3 | 65,790.35 | 15.20 | 134.74 | 2 | 4.768372e-7 |
