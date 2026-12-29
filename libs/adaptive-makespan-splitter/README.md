# adaptive-makespan-splitter

A standalone MIT-licensed C++20 library for routing equal-sized experts between a CPU and GPU. The solver takes **O(1) time and space** per layer, with no allocation or external dependencies.

```cpp
#include <makespan/splitter.hpp>

int main() {
    makespan::Layer layer{55, 40, 5, 1U << 20}; // VRAM, RAM, NVMe, bytes per expert
    layer.bandwidth = {35, 24, 7};              // CPU, PCIe, NVMe in decimal GB/s
    layer.cpu_launch_us = 20;
    layer.gpu_launch_us = 8;
    layer.h2d_overlap_factor = 0.15;
    layer.gpu_compute_us_per_expert = 3;

    const auto split = makespan::solve_layer_split(layer);
    return split.cpu_ram + split.cpu_nvme == split.k_cpu ? 0 : 1;
}
```

Link the CMake target `makespan`. Dispatch the returned `cpu_ram`, `cpu_nvme`, `gpu_ram` and `gpu_nvme` counts directly. All VRAM hits stay on the GPU. For `N = ram_hits + nvme_misses`, `pct = 100 * k_cpu / N`, or zero if N is zero. Fixed percentages round to the nearest count, with halves rounded up.

## Timing model and optimum

The CPU takes RAM hits first. Each active worker pays its launch cost once and processes ready work before queued reads. One NVMe stream starts at dispatch and releases GPU reads first, then CPU reads. Both workers can overlap storage. Each layer finishes when both workers finish.

Let `c`, `h` and `d` be the CPU, PCIe and NVMe service times in microseconds per expert, each computed as `expert_bytes / (1000 * gbps)`. Write `p` for GPU compute time per expert (default zero) and `q = p + h * (1 - h2d_overlap_factor)`. For `k` CPU experts, `g = N - k`, `D = nvme_misses` and `m = max(0, k - ram_hits)`, the path times are

```text
GPU = max(gpu_launch_us + vram_hits*p + g*q,  min(d,q) + (D-m)*max(d,q))
CPU = max(cpu_launch_us + k*c,               D*d + min(d,c) + m*max(0,c-d))
```

Omit the second term on a path with no reads. An idle path costs zero. These bounds follow from the event recurrence `finish = max(finish, release) + service`. Uniform release spacing makes the first or last read decisive.

GPU time decreases or stays flat as k grows, while CPU time increases or stays flat. Each path is a maximum of affine functions on either side of the RAM boundary. The solver checks the endpoints, that boundary and the integers around the continuous crossing. It then inverts the GPU bounds to select the **smallest k within 1e-9 µs of the global minimum**, including flat regions. Exactness applies to this residency policy and read order.

A zero bandwidth disables that device. An infeasible layer returns infinite makespan and k = 0. Use finite, nonnegative rates and times, positive bytes for cold experts and overlap in [0, 1]. Invalid inputs throw standard exceptions.

## Online use

Keep one `BandwidthEstimator` per machine and one `SplitHysteresis` per layer from `<makespan/online.hpp>`. Set `layer.bandwidth = estimator.estimate()`, call `history.choose(layer)`, then pass actual bytes and exclusive busy microseconds to `estimator.observe()`. Exclude queue stalls and launches and measure PCIe before hiding overlap.

The EWMA starts at 35/24/7 GB/s. Each valid sample is clamped to 0.5–2 times the current rate and weighted by 0.2. Missing or invalid samples leave the estimate unchanged. The optional deadband keeps the prior percentage when its rounded assignment costs at most 2% extra under the current prediction.

## Build and verify

Use CMake 3.20+ with GCC, Clang or MSVC. For multi-configuration generators add `--config Release` to the build and `-C Release` to CTest. The sanitizer configuration uses GCC or Clang.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_makespan_split

cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DMAKESPAN_SANITIZERS=ON
cmake --build build-asan -j1
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-asan -j1 --output-on-failure
```

## Measurements

GCC 13.3, Linux, Release `-O3`, median of nine trials of 200,000 calls. The solver took **30.38 ns/layer** for 100 active experts and **30.09 ns/layer** for one billion. Latency depends on the host.

The following times are **simulated ms/round** for 40 serial layers of 100 experts at 1 MiB each, sweeping 20–95% VRAM hits. Optimal uses known rates. Online starts from the same priors in every regime and learns only from completed layers, with weight 0.75 for noise-free simulated samples. Speedup is `100 * (best listed fixed time / online time - 1)`.

| Regime | 0% | 30% | 50% | 100% | Optimal | Online | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| Balanced | 64.87 | 47.50 | 38.12 | 66.98 | 35.17 | 35.89 | 6.21% |
| PCIe limited | 134.95 | 96.46 | 70.27 | 39.79 | 32.30 | 33.62 | 18.35% |
| CPU limited | 45.76 | 48.61 | 78.77 | 154.73 | 36.98 | 41.54 | 10.15% |
| NVMe heavy | 75.78 | 70.38 | 69.56 | 68.65 | 68.65 | 68.65 | 0.00% |
| Changing links | 67.95 | 50.93 | 50.90 | 81.29 | 35.04 | 40.13 | 26.84% |

CTest found zero discrepancies against exhaustive event replay on 10,000 random states. Both cold and warm online rounds matched or beat every listed fixed split and 25% on these five traces. Prediction error can change that outcome on other workloads.
