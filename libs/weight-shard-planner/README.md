# weight-shard-planner

A deterministic, MIT-licensed C++20 library for planning LLM weights and KV cache across heterogeneous GPUs, pinned host RAM and NVMe. It runs on the CPU with only the C++ standard library. All capacities and footprints are bytes. Bandwidths are decimal GB/s.

## Build and check

Use CMake 3.21+ with GCC, Clang or MSVC. The sanitizer option requires GCC or Clang.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_shard_planner

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=Debug -DWSP_SANITIZERS=ON
cmake --build build-sanitize -j1
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-sanitize -j1 --output-on-failure
```

With a Visual Studio generator, select `--config Release` for the build and `-C Release` for CTest. For an embedded build, use `add_subdirectory(weight-shard-planner)` and link `weight_shard_planner::weight_shard_planner`.

## Example

```cpp
#include <weight_shard_planner/planner.hpp>
#include <iostream>

int main() {
    using namespace weight_shard_planner;
    constexpr Bytes GiB = Bytes{1} << 30;
    ModelSpec model{32, 4096, 11008, 32, 32, 128, 32000, 1, 1, 16, 2, 8192, 128};
    DevicePool pool{{{24 * GiB, 1000, 32}, {16 * GiB, 700, 24}}};
    MemoryBudget budget{GiB / 2, GiB / 4, GiB / 4};
    auto pp = plan_pipeline_split(model, pool, budget);
    if (!pp.ok()) {
        std::cerr << pp.message << '\n';
        return 1;
    }
    for (const auto& s : pp.value.shards)
        std::cout << s.layer_count << " layers, "
                  << s.weight_bytes + s.kv_bytes + s.reserved_bytes << " bytes\n";
}
```

See the [public API](include/weight_shard_planner/planner.hpp) and [benchmark scenarios](bench/bench_shard_planner.cpp) for TP and MoE examples. Check `Result::ok()` before using a plan. Errors carry an enum and a diagnostic. On TP out-of-memory, the result still gives the maximum supported context.

## Accounting and placement

- **Weights.** The model uses untied embedding and output matrices, Q/K/V/O projections, and a gated FFN with gate/up/down matrices per expert. One expert means dense. MoE adds a router with one row per expert. Each layer has two FP16 RMSNorm vectors and the output has one. Biases and allocator padding are excluded. Each matrix occupies `ceil(elements × weight_bpw / 8)` bytes. Include quantization metadata in the effective rate (0.001–64 bits, up to three decimal places). Checked 64-bit arithmetic reports overflow.
- **Memory.** KV per layer and token is `2 × n_kv_heads × head_dim × kv_bytes_per_elem` for one sequence. Each active device reserves activation, graph and scratch bytes once. Set `MemoryBudget::context_tokens` to plan a shorter context. Zero selects `max_context`.
- **Pipeline.** Stages are contiguous in pool order. The first and last layers own the embedding and output respectively. Greedy feasibility checks and integer binary search minimize peak VRAM utilization to within 1 part in a billion. Ties favor earlier devices. Idle devices cost zero.
- **Tensor.** The first `tp` devices shard heads, FFN width, vocabulary and MoE router rows evenly. Hidden width must also divide evenly. Input columns on each rank (hidden, local query width and local FFN width) must be multiples of `block_k`. Each rank packs its own matrix slices and replicates norms. Two FP16 ring all-reduces send `8 × hidden_dim × (tp − 1) / tp` bytes per rank, layer and token. The smallest rank budget limits context, up to the model maximum.
- **Experts.** A per-GPU ceiling includes the shared pipeline, KV and reservations. Whole layer-specific experts fill available GPU slots, then host RAM, then NVMe. Optional selection probabilities are shared across layers and sum to `top_k`. Uniform routing is the default. For a slot in an `ExpertRange`, layer is `slot % num_layers` and popularity rank is `slot / num_layers`. Look up that rank in `expert_order` or use it directly when the vector is empty. Sum all GPU backbone weights and all expert ranges to recover `total_model_bytes`.
- **Fragmentation.** If the balanced split runs out of expert slots and a different cut could help, dynamic programming maximizes available slots. This fallback returns `Error::search_limit` above 4 million device × (layers + 1) states. Ordinary splits store only per-device placements and any supplied expert ranking.
- **Roofline.** Single-token decode reads one embedding row, shared weights, the planned KV and expected active expert bytes. The slowest resource sets the rate across GPU reads, host reads, NVMe reads and combined backbone links carrying offloaded experts. This optimistic bound assumes perfect overlap and omits compute, inter-GPU routing and latency.

## Local measurements

GCC 13.3, Linux, Release `-O3`. Median of five batches of 20,000 plans, 8,192 tokens and 1 GiB reserved per active GPU. The synthetic MoE deployments use a 23 GiB ceiling per GPU. Latencies are measured elapsed time per plan in microseconds. Throughput is modeled.

| Model | GPUs (GiB) | Weights (GiB) | PP µs | TP µs | EP µs | Host / NVMe (GiB) | Roofline tokens/s |
|---|---|---:|---:|---:|---:|---:|---:|
| Dense 7B | 24 + 16 | 12.55 | 0.225 | 0.027 | — | — | — |
| Dense 70B | 4 × 24 | 64.24 | 0.387 | 0.031 | — | — | — |
| Dense 70B | 1 × 96 | 64.24 | 0.141 | 0.026 | — | — | — |
| MoE 120B | 2 × 24 | 62.85 | — | — | 1.228 | 15.99 / 4.10 | 143.10 |
| MoE 671B | 4 × 24 | 351.70 | — | — | 2.871 | 128.00 / 137.53 | 4.69 |

All six CTest groups passed in Release and in Clang 18 Debug with ASan, leak detection and UBSan. The 5,000-case seeded randomized group took 0.02 s and 0.36 s respectively, including exhaustive comparisons on 500 small PP and 500 small MoE cases.
