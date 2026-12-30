# graph-checkpoint-remat-pass

A standalone C++20 graph pass that chooses forward activations to retain under a byte budget and emits a backward program with explicit replay instructions. It uses only the standard library. [MIT license](LICENSE).

## Using the pass

Add this directory with `add_subdirectory` and link `remat::remat`. Each forward node produces one value. Its index is its ID and all input IDs must be earlier. Supply backward operations in execution order, listing the activation operands each one reads.

```cpp
#include <remat/planner.hpp>
#include <vector>

int main() {
    using namespace remat;
    const Id x[]{0}, hidden[]{1}, output[]{2};
    const Node nodes[]{{{}, 0, 0, Kind::input}, {x, 64, 20}, {hidden, 128, 3}};
    const Backward steps[]{{output}, {hidden}};
    Planner planner({nodes, steps});
    const auto plan = planner.select(64);
    if (!plan.feasible) return 1;
    std::vector<Instruction> code(plan.instruction_count);
    std::vector<Value> args(plan.operand_count);
    const auto result = planner.emit(code, args);
    return result.written ? 0 : 1;
}
```

Here the pass saves node 1, replays node 2 for the first backward operation, then reads saved node 1 for the second. Replay costs 3 units and needs 128 temporary bytes.

The planner borrows the graph and all nested spans. Keep them alive and immutable. Construction allocates linear workspace and throws `std::invalid_argument` for malformed IR or `std::overflow_error` if the maximum replay schedule exceeds the size or cost counters. Reuse one planner per thread. Neither `select` nor `emit` allocates. The checkpoint span expires on the next selection. An infeasible selection invalidates the previous program request. Without a feasible selection or enough buffer space, `emit` returns `written == false` and leaves both buffers untouched.

## Budget and optimality

- The budget covers retained forward values. External `Kind::input` values are always available for free. Operations must be safe to replay. Mark non-replayable results `Kind::pinned`. Walking back from all requests stops at inputs, pins and zero-byte values. Every pin and zero-byte value reached in this initial walk stays saved for all selections. A budget below the required bytes is infeasible.
- Give each operation a byte size and an unsigned cost per execution. With up to 16 individually affordable candidates after required saves, the default search enumerates feasible subsets. It minimizes replay cost, then replay count, then retained bytes. Exact ties prefer the lower subset mask with lower node IDs in the low bits.
- Pass a different threshold as the second argument to `select`. Exact search is exponential. Above the threshold the planner greedily maximizes marginal work saved per byte, breaks ties by replay count saved per byte and then lower ID, reclaims redundant saves and compares against the best single save. This heuristic can miss the global optimum. `optimal` indicates a proven result. If all direct requests fit, selection immediately finds a zero-replay optimum.

## Reading the program

Each backward operation gets its own minimal dependency closure for the chosen checkpoints. The pass emits missing producers once per operation in forward order. No temporary survives into the next backward operation. Requests are propagated in groups of 64 using bitwise union, so repeated operands and shared paths preserve the original argument order without duplicating work.

An instruction's `original` indexes the forward or backward array according to its `code`. Read `operand_count` entries starting at `first_operand`. A `Source::forward` index identifies an input or checkpoint. A `Source::replay` index identifies an earlier instruction whose output can be released after its inclusive `last_use`.

`peak_replay_bytes` counts live replay outputs, allocating each before releasing its dying inputs. It excludes checkpoints, gradients, allocator overhead and operator workspaces. The peak saturates at the unsigned 64-bit maximum and sets `peak_overflow` if exceeded.

## Build and verify

Use CMake 3.21 or newer. The workspace uses `oss-build-slot` to schedule builds. Outside this workspace the command prefix is optional.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_COMPILER=clang++-18 -DREMAT_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
./build-rel/remat_bench
```

The nine tests include an independent depth-first oracle on 64 seeded DAGs, exact gradient parity, program wiring, lifetimes, overflow and allocation counting. For multi-configuration generators use `--config Release` when building and `-C Release` when testing.

## Measured Pareto frontier

`bench/frontier.cpp` generates a residual chain with 12 operations and 12 backward requests from seed 81357. It sweeps every 64 KiB budget increment, the common factor of all activation sizes, and prints only improvements in weighted replay cost. This Linux Release run produced 28 nondominated points. Selected rows follow.

| Retained KiB | Peak temporary KiB | Replay cost | Replay ops | µs/plan | Plans/s |
|---:|---:|---:|---:|---:|---:|
| 0 | 768 | 3864 | 78 | 0.89 | 1,128,350 |
| 256 | 704 | 2188 | 38 | 2.41 | 414,508 |
| 512 | 704 | 984 | 27 | 15.10 | 66,208 |
| 1024 | 384 | 384 | 10 | 188.35 | 5,309 |
| 1536 | 320 | 137 | 3 | 353.20 | 2,831 |
| 1920 | 192 | 30 | 1 | 376.64 | 2,655 |
| 2112 | 0 | 0 | 0 | 0.21 | 4,705,882 |

Latency is the median of nine batches of eight selections and emissions after warmup. Throughput uses the unrounded median. Times exclude construction and graph execution and vary with the machine. Near the full budget more subsets fit, increasing search time until the zero-replay shortcut applies.
