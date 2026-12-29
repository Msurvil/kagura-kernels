# train-grad-ckpt-24g-solver

A standalone MIT C++20 library for planning a single GPU training step through a chain of Transformer or MoE layers. It minimizes modeled step time under a byte-exact VRAM cap, defaulting to 24 GiB. The planner runs on the CPU and needs only the C++ standard library.

## Build and verify

Use CMake 3.16 or newer with GCC, Clang, or MSVC 19.44. The commands below use the repository's build slot wrapper. On a standalone machine, omit the `oss-build-slot` prefix. With a multi-configuration generator add `--config Release` to the build and `-C Release` to CTest.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/grad_ckpt_bench
./build-rel/grad_ckpt_sweep > curves.csv

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DGRAD_CKPT_SANITIZERS=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

The combined ASan and UBSan option targets Linux. To embed the library, disable `GRAD_CKPT_BUILD_TESTS` and `GRAD_CKPT_BUILD_BENCH`, add the project with `add_subdirectory`, and link the `grad_ckpt` target.

## Plan a step

```cpp
#include <grad_ckpt/planner.hpp>
#include <array>
#include <iostream>

int main() {
    using namespace grad_ckpt;
    std::array<Layer, 40> layers{};
    // Forward ns, backward ns, activation bytes, boundary bytes, one-way copy ns.
    layers.fill({12000000, 24000000, GiB / 2, GiB / 16, 0});
    Problem problem{layers, 24 * GiB, 12 * GiB, 24};
    std::array<Action, 40> plan{};
    Workspace workspace(65536);
    const auto result = solve_exact(problem, plan, workspace);
    if (!result) {
        return result.status == Status::infeasible ? 2 : 1;
    }
    std::cout << result.metrics.peak_gpu_bytes << " bytes, "
              << result.metrics.step_ns << " ns\n";
}
```

Supply one action slot per layer. `solve_full(problem, plan)` checkpoints every layer. `solve_uniform(problem, k, plan)` checkpoints indices 0, k, 2k and so on, keeping the rest in VRAM. Both use the same event simulator as `solve_exact`. Call `simulate(problem, plan)` to check a custom plan.

The bounded solver, simulation, baselines and sweep allocate no heap memory after buffer setup. Reuse a workspace per concurrent solve. `states_used()` counts retained states including traceback. Increase the bound on `workspace_exhausted` or use the allocating overload `solve_exact(problem, plan)`. Other failures distinguish `infeasible`, `invalid_input`, arithmetic `overflow` and `output_too_short` for a curve. Consume results only on success.

## Schedule and optimality

Reserve `fixed_gpu_bytes` for weights, gradients, optimizer state and any other persistent memory. Each layer needs `m_act` bytes during its forward and backward computation. All times are unsigned integer nanoseconds.

| Action | Retained on GPU | Additional work |
| --- | --- | --- |
| `KeepInVram` | Full activation until backward | None |
| `Recompute` | Input boundary of `m_ckpt` bytes through backward | One forward replay, with boundary and activation live together |
| `OffloadToHost` | Activation until copy completes, then again from prefetch through backward | One copy in each direction, assuming sufficient host memory |

A positive `t_offload_ns` specifies the measured one-way duration. Zero uses `ceil(m_act / pcie_gbps)` with a positive integer link rate in decimal GB/s (bytes/ns). Each copy can overlap one neighboring layer. The outgoing copy overlaps the next forward, and the return overlaps that layer's replay and backward. Each joins before the following layer starts. If the two buffers cannot coexist, the copy runs serially. Both copies for the last layer are serial.

Step time sums the original forward and backward work, replays and uncovered transfer time. Recomputation overhead is `100 × replay / original compute`, defined as zero for zero original compute. The simulator walks the forward allocations and reverse releases, including in-flight copies, and checks the cap at each allocation.

The DP groups prefixes by layer and last action. Within a group, resident bytes and elapsed time determine all future costs, with the last offload charged at the next transition. A prefix using fewer bytes at equal or lower cost can fit every continuation and hide at least as much transfer time. Merging sorted groups and dropping dominated prefixes therefore preserves the global optimum for this schedule. No memory quantization is used. Time and traceback storage are linear in the total number of retained states, which can grow exponentially for heterogeneous inputs.

## Pareto sweep

`grad_ckpt_sweep` writes CSV for 40 layers at 2K, 4K, 8K, 16K and 32K tokens (K = 1024) and batches 1 through 8. Each row gives the minimum budget for its latency or marks the workload infeasible at 24 GiB. The example scales per-token costs linearly. For nonlinear workloads pass a measured layer table per shape to `pareto_curve` in `<grad_ckpt/sweep.hpp>`.

The curve solver lowers the budget to one byte below each simulated peak and merges equal-latency points. The current solution stays optimal down to its own peak, so this visits every latency change. The example grid yielded 1,460 points across 30 feasible shapes. For the other 10, a single activation plus the fixed reservation exceeded 24 GiB.

## Benchmark

The deterministic workload in `bench/workload.hpp` uses an expert layer every fourth block, sequence length 4096, batch 1, 12 GiB reserved, a 24 GiB cap and a 24 GB/s link. After one warm-up, the benchmark times 101 exact solves including traceback and simulation. Throughput uses total timed duration. Step times and speedups are model predictions. Only CPU solve times are measured.

Release measurements on Linux x86-64 with an AMD Ryzen 7 5800X and GCC 13.3.0

| Layers | Median solve (ms) | Solves/s | Full step (ms) | Optimal step (ms) | Speedup | Peak (GiB) | Replay overhead |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 40 | 0.078 | 11,854.879 | 2,395.996 | 1,924.344 | 1.245× | 24.000 | 1.249% |
| 80 | 0.213 | 4,575.124 | 4,784.128 | 4,132.908 | 1.158× | 24.000 | 4.583% |

The 40-layer plan kept 18 activations, offloaded 20 and recomputed 2, using 11,728 DP states. The 80-layer plan kept 15, offloaded 53 and recomputed 12, using 32,859 states.
