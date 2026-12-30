# graph-partition-cost-cut

A standalone C++20 library for assigning the operators of a compute DAG to heterogeneous devices. It needs only the standard library. All planning runs on the host.

For placement `p`, the objective in integer cost units is

```text
sum(compute[v, p[v]]) + cost_per_byte * sum(edge.bytes for edges crossing devices)
```

Use the same cost unit for compute and transfers. For example, if compute is in picoseconds, set the price in picoseconds per byte. A higher price favors keeping communicating operators together. Device loads are reported separately. There is no hard load constraint or model of concurrent execution.

## Example

```cpp
#include <gpcut/partition.hpp>

int main() {
    const gpcut::Cost compute[]{1, 10, 12, 2, 3, 13}; // three rows, two devices
    const gpcut::Edge edges[]{{0, 1, 2}, {1, 2, 3}};
    gpcut::Workspace planner(3, 2); // maximum node and edge counts
    gpcut::Index placement[3]{};
    gpcut::Cost loads[2]{};
    const auto cut = planner.partition({2, compute, edges, 1}, placement, loads);
    if (!cut) return 1;
    // Placement [0, 1, 0] costs 6 for compute plus 5 for transfers.
    return 0;
}
```

Link `gpcut::gpcut` after adding this directory with `add_subdirectory`. Test and benchmark targets default to off in that configuration.

## Contract and guarantees

- `Graph` borrows a row-major compute matrix with a positive device count. The row count determines the number of nodes. IDs start at zero. An optional fifth field accepts one pin per node, either a device ID or `gpcut::unpinned`.
- Node order is arbitrary. Every directed edge participates in cycle detection, including zero-byte edges. Crossing edges are counted separately, including parallel edges and fan-out. The price is symmetric in the two endpoints.
- With one device all operators run there. With two, a single minimum cut gives a global optimum. Ties minimize the set of free nodes on device 1.
- With more devices, each free node starts on its cheapest device, breaking ties by lowest ID. Each alpha-expansion cut finds the best subset to switch to one device. Sweeps in ascending device order stop after a full sweep without a strict improvement. This is a local optimum with no global optimality guarantee.
- The workspace allocates linear storage in the node and edge limits at construction. Oversized requests can throw `std::length_error` or `std::bad_alloc`. Iterative flow and cycle searches use this storage. Repeated calls allocate nothing. Use one workspace per concurrent call.
- Provide separate output arrays of exactly one placement per node and one compute sum per device, disjoint from the inputs. On failure `cut.status` identifies the problem and outputs stay unchanged. Costs and bytes are unsigned 64-bit integers. Each edge's priced weight, the crossing byte sum and all result costs must fit, or the call returns `Status::overflow`.

## Build and verify

Use CMake 3.21 or later and a C++20 compiler. The commands below use the shared build scheduler. Omit the `oss-build-slot` prefix on machines without it.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/bench_cut

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DGPCUT_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

The sanitizer option combines ASan and UBSan for GCC or Clang. For a multi-configuration MSVC build use `--config Release` with the build command and `-C Release` with CTest.

## Two-device benchmark

The generator resets `std::mt19937` to seed 20260418 for each graph size. A chain with short and long skip edges connects blocks of operators with different device preferences. Both prices use the same graph. After five warmups, each of 101 timed calls includes validation, partitioning and output accounting. Graph generation and workspace setup are excluded. Balance is 100 times the lower compute load divided by the higher one.

Measured on Linux x86-64, Ryzen 7 5800X, GCC 13.3 Release, one thread. Throughput uses the mean call time. Wall times depend on the host and its load.

| Nodes | Price/byte | Mean µs | p50 µs | p95 µs | Cuts/s | Balance | Cut bytes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 1 | 31.36 | 29.38 | 38.97 | 31885.27 | 93.12% | 45279 |
| 256 | 4 | 67.78 | 66.53 | 74.35 | 14754.41 | 87.10% | 26026 |
| 2048 | 1 | 657.20 | 649.29 | 697.94 | 1521.60 | 98.72% | 392794 |
| 2048 | 4 | 2262.58 | 2253.63 | 2309.03 | 441.97 | 92.03% | 225945 |
| 8192 | 1 | 3208.98 | 3207.16 | 3240.82 | 311.63 | 99.74% | 1575533 |
| 8192 | 4 | 13818.07 | 13829.12 | 14047.80 | 72.37 | 93.20% | 925559 |

At 8,192 nodes, raising the price from 1 to 4 reduced transferred bytes by 41.3% and increased compute cost by 11.9%.

## License

[MIT](LICENSE)
