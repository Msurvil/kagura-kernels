# ddr5-pcie-bandwidth-arbiter

`ddr5-pcie-bandwidth-arbiter` is a standalone, zero-dependency C++20 library for sharing a DDR5 memory bus between CPU MoE workers and PCIe H2D/NVMe DMA streams. It uses per-layer RAM-hit and NVMe-miss counts, an exponentially smoothed live bandwidth observation, and a deterministic discrete-event model to choose the worker/stream pair that minimizes `max(cpu_moe_ms, dma_h2d_ms)`.

## Build

```sh
cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure
```

The public header is `include/ddr5_pcie_bandwidth_arbiter/arbiter.hpp`. The library has no runtime dependencies beyond the C++20 standard library and is MIT licensed.

## Example

```cpp
#include <ddr5_pcie_bandwidth_arbiter/arbiter.hpp>

int main() {
  ddr5_pcie::BandwidthArbiter arbiter;
  ddr5_pcie::LayerObservation layer{
      .ram_hits = 12'000'000,
      .nvme_misses = 3'000,
      .observed_memory_bandwidth_gbps = 76.0};
  const auto decision = arbiter.decide(layer);
  // decision.cpu_workers, decision.dma_streams and decision.objective_ms are deterministic.
}
```

`BandwidthArbiter::decide` performs no dynamic allocation. `ContentionSimulator::run` stores one event per layer and `sweep` returns all bounded worker/stream combinations with Pareto flags.

## Model

RAM traffic defaults to 64 bytes per hit and NVMe traffic to 4096 bytes per miss. Explicit `cpu_bytes`, `dma_bytes`, `cpu_moe_ms`, or `dma_h2d_ms` values in `LayerObservation` override those derived quantities. CPU and DMA receive proportional bus shares based on active workers and streams, with a configurable arbitration penalty. The bandwidth estimate is clamped to 25%–125% of the configured DDR5 rate.

## Benchmark

On the validation host, the Release benchmark runs 200,000 decisions and reports the measured value at execution time. A representative run is:

| workload | decisions | measured ns/layer |
|---|---:|---:|
| 12M RAM hits, 3K NVMe misses, 3×3 search | 200,000 | 161 |

The exact number depends on CPU frequency and compiler flags. Tests verify deterministic output, worker/stream bounds, adaptive bandwidth, event timing, Pareto sweeps, latency measurement, reset behavior, and zero allocations in the hot path.
