# prefill-ttft-waterfall-sim

A standalone C++20 library for estimating Time to First Token (TTFT) during
mixture-of-experts prefill. It runs on the host with no external libraries or
GPU runtime. The simulator follows each layer and chunk through NVMe, DDR5,
PCIe host-to-device transfers, GPU attention and CPU/GPU expert computation.
Released under the [MIT license](LICENSE).

## Build and run

Use CMake 3.20 or newer. These Linux commands use the workspace's optional
`oss-build-slot` scheduler. Omit that prefix on hosts without it.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/ttft_sim_bench > waterfall.md
./build-rel/ttft_sim_bench --csv > waterfall.csv

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DTTFT_SANITIZERS=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

For a Windows multi-configuration build with MSVC 19.44, select
`--config Release` when building and `-C Release` when testing. The sanitizer
option requires both ASan and UBSan. For library-only builds set
`-DBUILD_TESTING=OFF -DTTFT_BUILD_BENCH=OFF` and link `ttft::ttft`.

## Run one request

```cpp
#include <ttft/report.hpp>
#include <ttft/simulator.hpp>
#include <array>
#include <iostream>

int main() {
    ttft::Config config;
    config.chunk_tokens = 256;
    config.hardware.pcie_gbps = 32;
    const ttft::Simulator sim(config);
    const ttft::Request request{1024, 256, 128}; // prompt, cached prefix, skipped
    const std::array rows{
        sim.simulate(request, ttft::Architecture::naive),
        sim.simulate(request, ttft::Architecture::ring),
        sim.simulate(request, ttft::Architecture::stacked)};
    ttft::write_report(std::cout, rows);
}
```

Use `sim.replay(request, arch, trace)` with a contiguous array of `ttft::ExpertId`
in `[layer][original prompt token][assignment]` order. Include cached and skipped
positions. All IDs must be zero-based and below `model.experts`. Repeated IDs
share one weight load per chunk and retain all their GEMMs.

Both methods accept a final optional span of `ttft::Step` with room for
`sim.step_count(request, arch)` entries. Each entry gives the original token
offset, context, work and stage timestamps. Valid simulation calls allocate no
heap memory. Report formatting can allocate.

Prompts and chunks span 1–65,536 tokens. Layers and experts per layer each
span 1–1,024. Use positive dimensions, byte sizes and finite positive rates,
and keep `top_k` between 1 and the expert count. Leave at least one fresh
token. Invalid inputs throw `std::invalid_argument`.

## Model and scheduling

* **Routing.** For a chunk of `C` tokens, take `n = C * top_k` independent
  draws with replacement. Rank `i` starts at 1 and has probability proportional
  to `i^(-zipf_exponent)`. Zero exponent gives uniform routing. Sum
  `1 - (1-p)^n` per tier for exact expected unique counts and
  `n*p*(1-p)^(n-1)` for singletons. The analytical schedule uses expected
  work. A mean over individual trace latencies can differ at dependency joins.
* **Residency.** The first `vram_experts` ranks stay on GPU, the next
  `ram_experts` stay in RAM and the rest start cold each chunk. Read each
  active cold weight once from NVMe into DDR5. DDR5 also serves one read per
  active non-VRAM weight, either for H2D or for CPU use.
* **Compute.** With `S` prior KV tokens, width `H` and intermediate size `I`,
  causal attention takes `4*H*(C*S + C*(C+1)/2)` FLOPs. Three expert GEMMs
  take `6*H*I*n` FLOPs. A multiply-add counts as two operations.

| Architecture | Execution order |
|---|---|
| Naive | Run attention, I/O, staging, H2D and GPU MoE serially. Process every token. |
| Ring | Process all chunks of a layer before the next layer. Prefetch known routes in order through four slots. Slot `j % 4` stays occupied until step `j` finishes. GPU MoE waits for attention and any required H2D. |
| Stacked | Use the ring, keep the cached prefix in attention context and discard the next skipped tokens. Run non-VRAM experts hit exactly once on CPU unless `cpu_singletons` is false. Join CPU and GPU before the next attention pass. |

NVMe, DDR5 and PCIe each have one queue. DDR5 handles cold writes, H2D
staging and CPU reads in that order, allowing CPU reads to overlap DMA.
Rates use decimal GB/s and TFLOP/s. TTFT ends at the final prefill join.
The model assumes known routes for prefetch and excludes tokenization, routing
overhead, activation transfers, output sampling and decode.

Effective tok/s is `1000 * original_prompt_tokens / ttft_ms`. The four
bottleneck shares partition the critical path. DDR5 time is charged to NVMe
for writes, PCIe for staging and CPU for CPU reads. A zero share can mean
fully hidden work. The speed-of-light bound `sol_ms` is the largest of the
five total resource busy times in `demand_ms`. Efficiency is
`100 * sol_ms / ttft_ms` for that architecture's work.

## Benchmark

The default model has 32 layers, 128 experts per layer, two assignments per
token, widths of 4,096 and 24 MiB per expert. Each layer keeps 16 experts in
VRAM and 88 in RAM. Chunks hold 512 tokens and the Zipf exponent is 1.1.
Baseline NVMe/DDR5/PCIe rates are 7/90/24 GB/s and GPU/CPU rates are 80/1.5
TFLOP/s. Stacked reuses one quarter and skips one eighth of each prompt,
rounding both down. Its speedup includes the reduction in executed tokens.

| Prompt | Naive ms | Ring ms | Stacked ms | Stacked tok/s | Stacked % SOL |
|---:|---:|---:|---:|---:|---:|
| 58 | 1643.39 | 1006.83 | 243.73 | 237.97 | 96.96 |
| 86 | 2251.67 | 1359.88 | 354.07 | 242.89 | 97.11 |
| 256 | 4613.13 | 2606.74 | 921.33 | 277.86 | 96.11 |
| 1024 | 12529.16 | 6585.62 | 3140.67 | 326.04 | 97.25 |
| 4096 | 50157.86 | 26059.63 | 12167.92 | 336.62 | 99.28 |
| 16384 | 201291.17 | 103955.66 | 48409.64 | 338.44 | 99.82 |
| 65536 | 815719.98 | 415539.79 | 193376.52 | 338.90 | 99.95 |

These are simulated latencies. The full report also halves and doubles each
rate independently for 231 rows total. CSV includes the hardware rates and
round-trip precision. Host timing goes to stderr in CSV mode.

**Measured simulator performance** on Linux with a GCC 13.3 Release build
was **22.955 µs per simulation** or **43,562.947 simulations/s** in the
Markdown run. This is the median of nine batches of 1,344 baseline calls,
excluding setup and formatting. The sum of modeled TTFT over all timed calls
was 1,096,666,218.134 ms. All nine tests passed in Release and with Clang 18
ASan/UBSan. The 231 numeric rows agreed across these builds.
