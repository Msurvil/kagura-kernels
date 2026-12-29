# mixed-tier-dual-ram-sim

A standalone C++20 library for comparing MoE expert placement across VRAM,
two host RAM precisions and cold storage. It stores IDs, links and counters.
A 50 GiB simulation needs no expert tensors, GPU or storage device.

## Quick start

Use CMake 3.20 or later. The commands here use the workspace build wrapper.
Outside this workspace, omit `oss-build-slot`. The library has no external
dependencies. For an embedded build, use `add_subdirectory` and link
`dualram::dualram`.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/dualram_bench
./build-rel/dualram_bench --csv > splits.csv
./build-rel/dualram_bench --markdown
```

For multi-configuration generators use `--config Release` when building and
`-C Release` when testing. The target exposes `NOMINMAX` and
`WIN32_LEAN_AND_MEAN` on MSVC. For ASan and UBSan with GCC or Clang, configure
`build-asan` with `-DCMAKE_BUILD_TYPE=Debug -DDUALRAM_SANITIZE=ON` and repeat
the build and test steps there.

## Compare two layouts

With 64 layers, each layer has 800 MiB of host RAM. Both 70 × 8 MiB + 60 × 4 MiB
and 80 × 8 MiB + 40 × 4 MiB fit exactly. The example also reserves 12 GiB
of VRAM for 16 static and 16 dynamic experts per layer.

```cpp
#include <dualram/sweep.hpp>
#include <dualram/workload.hpp>
#include <array>
#include <iostream>

int main() {
    using namespace dualram;
    const Model model{{64, 256, 8}, 8 * MiB, 4 * MiB, 50 * GiB, 12 * GiB};
    const LayerConfig layer{16, 16, {80, 40}};
    const auto trace = generate(model.topology, {Pattern::Drifting, 768, 20261229});

    Router router(model, layer);
    std::array<Tier, 512> output{};
    if (router.route_batch(std::span(trace).first(512), output) != RouteStatus::Ok)
        return 1;

    const Sweep sweep(model, layer, {900, 80, 32, 7});
    const std::array choices{HostSplit{70, 60}, HostSplit{80, 40}};
    const auto warmup = 256 * model.topology.requests_per_round();
    const auto rows = sweep.simulate(choices, trace, warmup);
    std::cout << format_table(rows, Format::Markdown, false);
}
```

On this trace, moving from 70/60 to 80/40 raises mid coverage from **29.20%**
to **35.26%**. The cold fraction rises from **15.26%** to **17.32%** and modeled
round latency increases from **188.44 ms** to **207.76 ms**.

## Routing contract

Layer and expert IDs start at zero. Pass a uniform `LayerConfig` or one layout
per layer. Construction validates topology, slot counts and byte products
before reserving replacement state. Each partition has its own fixed capacity.
Disabled partitions take zero slots. VRAM and host budgets apply across all layers.

| First matching tier | State change |
| --- | --- |
| FastCoreMid | Experts below `core_slots` stay pinned. |
| FastDynLow | Refresh the dynamic copy only. |
| HostMid | Refresh the mid copy and cache a low copy in dynamic VRAM. |
| HostLow | Refresh the low copy and cache it in dynamic VRAM. |
| ColdMiss | Fetch mid when the layer has mid host slots, otherwise low. Fill dynamic VRAM and admit to the first enabled host tier. |

Mid evictions enter the low partition in compact form. Low evictions leave
host RAM. Host copies are mutually exclusive. Dynamic VRAM can retain a copy
after host eviction. Each replaceable tier independently uses LRU or segmented
LRU (SLRU). SLRU protects up to half its slots, rounded down. A probation hit
promotes the ID and demotes the oldest protected ID if necessary. Admissions
evict from probation.

`route_batch` accepts arbitrary ordered spans with optional same-length output.
Use separate input and output storage. It validates the complete batch before
mutation, returns a status and allocates nothing. Direct indexing takes O(1)
per lookup and O(layers × experts) metadata. Use one router per independent
stream. `clear_counters()` retains cache state and `reset()` restores the cold
start. `usage()`, `contains()` and `audit()` inspect resident tiers. Cumulative
cold bytes use checked 64-bit arithmetic and throw on overflow.

## Reading the sweep

- `splits()` tries each feasible uniform mid count and fills remaining host
  slots with low copies, capped by the number of non-core experts. Pass explicit
  candidates for smaller reservations. The sweep replaces the layer's host counts.
- `analyze(choices, zipf_weights(256, 1.1), rounds)` normalizes per-ID request
  weights and assigns consecutive, disjoint ID ranges in tier order. This
  frozen placement estimate ignores warmup, duplication and replacement.
  For top-k sampling without replacement, first-draw weights approximate the
  marginal traffic. Supply measured marginal weights for a closer estimate.
- `simulate` replays identical requests from a fresh router for every split.
  Its optional warmup is in requests. `observed` holds exact counters and bytes
  for the measured suffix. All five fractions sum to one. Mid coverage counts
  `FastCoreMid` and `HostMid` hits divided by all measured requests.
- `generate` uses SplitMix64 and weighted sampling without replacement. Each
  round visits every layer and emits `top_k` distinct IDs per layer. Drifting
  rotates Zipf ranks periodically. Bursty alternates uniform prefill with
  topic-specific Zipf decode, reusing the previous group with probability 3/4
  after the first decode step.
- Pareto rows maximize mid coverage and minimize both round latency and total
  cold bytes. Compare equal measurement lengths. The benchmark's CSV marks all
  101 splits and Markdown selects the frontier. Both use the example trace.

For mean bytes per lookup, let `H` be host hits, `C` cold reads and `V` all
served payloads including fast hits. With decimal GB/s and
`N = num_layers × top_k`, the serial transfer model is

```text
round_ms = N / 1e6 × (V / vram + H / ram + (H + C) / pcie + C / nvme)
```

Defaults are 900, 80, 32 and 7 GB/s respectively. This model excludes compute,
compression, cache writes, fixed I/O delays and transfer overlap.

## Release benchmark

Linux x86-64, Ryzen 7 5800X, GCC 13.3, one thread. The benchmark uses the
80/40 layout above, seed 20261229, 256 warmup rounds and 4,096 measured rounds
(2,097,152 lookups). Each entry is the median of seven runs. Timing includes
validation and output for batches of 512, with trace generation, warmup and
auditing outside the timed region. The selected policy applies to all three
replaceable tiers.

| Workload | Policy | Million lookups/s | ns/lookup | Mid % | Cold % | Modeled ms/round |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Zipf | LRU | 89.094 | 11.224 | 71.796 | 14.719 | 155.803 |
| Zipf | SLRU | 82.363 | 12.141 | 71.158 | 13.361 | 144.553 |
| Drifting | LRU | 68.619 | 14.573 | 37.212 | 17.005 | 201.791 |
| Drifting | SLRU | 60.931 | 16.412 | 33.111 | 15.830 | 185.292 |
| Bursty | LRU | 103.030 | 9.706 | 17.146 | 15.498 | 144.543 |
| Bursty | SLRU | 88.565 | 11.291 | 16.653 | 15.602 | 144.721 |

Each run checks tier counters and cold bytes against a single-batch replay.
The eight CTests also cover an independent replacement reference, allocation
counts, exact budget limits, deterministic traces and analytical parity.

MIT licensed. See [LICENSE](LICENSE).
