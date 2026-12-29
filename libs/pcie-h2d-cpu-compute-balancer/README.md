# pcie-h2d-cpu-compute-balancer

A standalone MIT C++20 library for balancing MoE inference across a CPU and a
GPU. Each of 40 layers has its own rate estimates and feedback state. The
controller recommends the **CPU fraction** of RAM-resident expert work. The
executor schedules the remainder over PCIe and reports completion times.

## Use

Link `pcie_moe::balancer` after adding this directory to your CMake project.
The controller uses only the C++ standard library and needs no accelerator SDK.

```cpp
#include <pcie_moe/balancer.hpp>

int main() {
    pcie_moe::SplitBalancer controller;
    const pcie_moe::Workload work{8, 1, 4, 8'000'000};
    const auto split = controller.decide(0, work);
    // Execute split.alpha_pi on the CPU. These example times are in ns.
    const pcie_moe::Timings t{1'690'000, 1'630'000, 1'600'000, 1'600'000, 450'000};
    return controller.observe(0, work, split.alpha_pi, t) ? 0 : 1;
}
```

Keep the controller across rounds. Call `observe` once after each layer with
the fraction actually executed, including any rounding. The first two times
are the GPU and CPU lane durations from a common start, including waits.
The remaining three are active H2D, CPU and GPU service times. Zero skips a
service sample. Rates use decimal GB/s, equivalent to bytes/ns. Serialize
updates and reads of the same layer.

`decide` and `state` throw `std::out_of_range` outside layers 0–39.
`observe` rejects invalid indices, fractions outside [0, 1], negative times
and nonfinite inputs without changing state. Invalid configuration raises
`std::invalid_argument`. Valid decisions and updates use fixed storage.

## Control law

For RAM hits R, NVMe misses N, VRAM hits V and M bytes per expert, let c, p
and g be the CPU, PCIe and GPU rates. The ideal model overlaps both GPU
stages. NVMe misses pass through RAM to the GPU. VRAM hits skip the copy.

```text
CPU(a) = M a R / c
GPU(a) = M max(((1-a)R + N) / p, ((1-a)R + N + V) / g)
alpha_ff = min(1, max((R+N)c / (R(c+p)), (R+N+V)c / (R(c+g))))
```

The larger of the two CPU crossings minimizes the maximum lane time.
With zero R or M the decision is zero and observation clears PI history.
Otherwise the first split is analytical. The default EWMA gives each fresh
service rate weight 0.65. Signed slack is GPU lane time minus CPU lane time.

Divide slack by `M R (1/c + 1/b)`, where b is the rate of the limiting GPU
stage, and clamp to ±1 to obtain z. The proportional term is `0.08 z`.
The integral adds `0.8 (z - change_in_alpha_ff)` to account for the rate
update. Anti-windup limits integration to available output range while
allowing unwinding. The corrected split stays in [0, 1] and moves by at most
0.16 per update. A workload change drops the previous proportional term.

Below 0.6% absolute slack relative to makespan the controller holds the
actual split, tracking it as estimates change. Slack above 1.2% or a change
of workload releases the hold. All gains and thresholds are in `Tuning`.

## Build and verify

Use CMake 3.20 or newer. Omit the workspace helper `oss-build-slot` on
standalone hosts. With a multi-configuration generator, select Release with
`--config Release` on build and `-C Release` on CTest.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/balancer_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DPCIE_MOE_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

The nine tests cover analytical parity, PI and saturation, telemetry,
boundaries, event timing, convergence, noise, bitwise replay and allocation
counts. The allocation test observes zero C++ heap allocations in 40,960
visits. With ±0.15% timing noise no layer changed its split over 1,024
steady rounds after 32 warmup rounds.

## Benchmark

Each of 64 rounds sums the makespans of 40 heterogeneous layers. The simulator
overlaps CPU work, VRAM kernels, eight RAM copy tiles and four NVMe tiles,
with launch costs and separate resource clocks. An independent oracle checks
both endpoints and bisects the lane crossing on this event timeline. Splits
are continuous, so indivisible expert assignments may have different optima.

Rounds 12–39 apply a DMA burst (nominal PCIe 25 to 14 GB/s), a CPU clock
drop (5.2 to 4.6 GHz), or both. Feed-forward (FF) and PI receive the same
seeded ±0.15% relative timing errors on their own executions. Results below
are mean **simulated ms per round** including transients.

| Scenario | 0% CPU | 50% CPU | 100% CPU | FF | PI | Oracle | PI gap | Settle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Steady | 167.554 | 107.124 | 191.009 | 101.822 | 101.563 | 101.375 | 0.186% | 3/0/0 |
| DMA | 222.931 | 130.541 | 191.009 | 113.930 | 113.193 | 111.986 | 1.078% | 3/3/4 |
| Thermal | 167.554 | 111.215 | 201.835 | 103.730 | 103.507 | 103.075 | 0.420% | 3/3/1 |
| Combined | 222.931 | 130.541 | 201.835 | 117.076 | 116.484 | 115.401 | 0.939% | 3/5/4 |

Settle gives rounds from startup, disturbance and recovery until **every
layer** stays within 2% of its oracle through the end of that phase.
Across four tested noise seeds the maximum was five rounds.

On Linux x86-64 with GCC 13.3 Release, replaying the combined trace took
**43.48 ns** per decision and observation pair at the median, or **23.00
million pairs/s**. The p95 batch mean was 47.91 ns. These are wall-clock
measurements across 31 batches of 32 replays (2,539,520 pairs), including
controller initialization per replay and excluding event simulation.
