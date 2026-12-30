# graph-alias-inplace-checker

A standalone C++20 library for checking whether a scheduled compute operation can
write its result over one input. It tracks aliases of contiguous byte ranges,
including nested slices, partial writes and graph outputs. The library uses only
the standard library and needs no GPU toolchain. Licensed under the MIT [LICENSE](LICENSE).

## Example

```cpp
#include <graph_alias/verifier.hpp>
#include <iostream>

int main() {
    namespace ga = graph_alias;
    ga::Graph graph;
    const auto arena = graph.add_buffer(128, 32);
    const auto input = graph.slice(arena, 32, 64);
    const auto result = graph.add_buffer(64, 16);
    const auto op = graph.add_op({{input, ga::Mode::read}, {result, ga::Mode::write}},
                                 {{0, 1}});
    graph.observe(result);
    const ga::Verifier verifier(graph);
    const auto verdict = verifier.check(op, {0, 1});
    std::cout << ga::describe(verdict.reason) << '\n';
    return 0;
}
```

This prints `safe to reuse`. Adding `graph.observe(graph.slice(arena, 95, 1))`
before constructing the verifier would preserve the last input byte. The checker
would report `lost_input` at relative byte 63.

## Safety contract

- Append operations in a fixed, serial execution order. Model every access.
  Each `write` defines its entire view. A `read_write` consumes the old value
  first. All reads in an operation precede its writes. Use `observe` for every
  range whose final value must survive.
- Each buffer starts a distinct storage allocation. Express aliases with
  `slice(parent, offset, bytes)`. Ranges are half-open and zero-length accesses
  touch nothing. Use `Storage::pinned` for non-reusable mutable storage or
  `Storage::read_only` to prohibit writes as well.
- A declared pair `{input_slot, output_slot}` uses zero-based access indices.
  It promises that the kernel supports exact in-place execution for that pair,
  including layout, element type and internal read order. Other operands must
  be disjoint from both ranges. Only temporary buffers qualify. A fresh, whole
  output must fit the input view exactly, with nonzero size and sufficient
  alignment.
- An accepted rewrite maps the output and all its slices onto the input view.
  The verifier considers one rewrite at a time. Rebuild the graph with the new
  mapping before checking another rewrite. Concurrent schedules, hidden effects
  and pointer identity are outside this model.

The verifier merges the two storage histories after the candidate. For each
range with uniform access coverage, the output initially owns the shared bytes.
A write transfers ownership. Reading the other value would see overwritten data.
The checker also rejects any later operation that gains overlapping operands
with a write. The first failing range gives a relative `byte` and a `witness`
operation. Final observations use `graph.op_count()` as the witness index.

## API and cost

Use `add_subdirectory` and link `graph_alias::graph_alias` from CMake.
Create all views before taking the snapshot. Handles are local to one graph.
Invalid handles, slices and pair indices throw
`std::out_of_range` during graph construction. Invalid access declarations and
alignments throw `std::invalid_argument`. The nonthrowing `check` returns a
`Verdict` for invalid queries too.

`Verifier` owns a snapshot. Pass `std::move(graph)` to transfer it. Construction
uses linear time and space in the graph size. `for_each_use(view, visitor)`
enumerates overlapping accesses in schedule order with their original view,
mode and clipped range relative to the query. It scans one storage history.
Both traversal and checking use constant scratch space with no heap allocation.
After checking the candidate's slots and locating the two history suffixes by
binary search, the lifetime scan costs O(R × E) for R distinct ranges and E
remaining events on those buffers. It never iterates over the buffer's byte count.

## Build and verify

Use CMake 3.20 or newer. The commands use the workspace's `oss-build-slot`
wrapper. Omit that prefix on machines without the wrapper.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/alias_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DGRAPH_ALIAS_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

On Windows with MSVC 19.44 and a multi-configuration generator, add
`--config Release` to the build and `-C Release` to CTest. The combined
sanitizer option targets Linux GCC and Clang.

The nine tests include 16,384 exhaustive comparisons against backwards
liveness, 8,192 deterministic byte-level replays, allocation counting and
64-bit boundary checks.

## Release benchmark

`alias_bench` uses seed `0xa11a51` and compares each decision with an
independent byte-by-byte replay of separate and shared storage. It fails on
any disagreement. Timing covers 256 passes over the same 4,096 candidates,
excluding generation, replay and indexing.

| Linux x86-64, GCC 13.3.0, Release | Measured result |
| --- | ---: |
| Reference safe / unsafe | 366 / 3,730 |
| False positives / false negatives | 0 / 0 |
| Timed checks | 1,048,576 |
| Throughput | 5.91 million checks/s |
| Mean latency | 169.18 ns/check |

These counts describe the seeded workload. Timing varies by machine and load.
