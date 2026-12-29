# prefill-cpu-gpu-split-solver

A standalone C++20 library for deciding which active, RAM-resident MoE experts to run on the CPU during prefill. Experts with few tokens can finish on the CPU in less time than it takes to copy their weights to the GPU. The solver balances the two execution streams and estimates their shared DDR cost. It runs entirely on the host with the standard library.

## Usage

Link the CMake target `prefill_split::prefill_split` after adding this directory with `add_subdirectory`. Pass only active RAM experts. Each entry contains a unique ID, a token count from 1 through 256, and positive weight bytes. A layer accepts up to 256 experts, including the empty case.

```cpp
#include <prefill_split/solver.hpp>
#include <array>
#include <cstdio>

int main() {
    namespace ps = prefill_split;
    constexpr std::array<ps::Expert, 3> ram{{
        {7, 2, 4194304}, {12, 192, 4194304}, {18, 6, 4194304}
    }};
    ps::Hardware hw;
    hw.pcie_gbps = 32;
    const ps::Layer layer(ram, hw);
    ps::Workspace workspace;  // Reuse across layers.
    const auto plan = layer.optimal(workspace);
    if (plan.status != ps::Status::ok) return 1;
    std::printf("CPU %zu, GPU %zu, %.2f us\n", plan.cpu_set().size(),
                plan.gpu_set().size(), plan.timing.makespan_us());
}
```

A `Layer` owns its cost table. Each successful `Plan` owns two sorted, disjoint ID sets covering the input. The returned spans borrow their owner's storage. Use `layer.evaluate(cpu_ids)` to score a custom partition. Duplicate or unknown IDs are errors. Check `status` before consuming a plan.

## Model

All rates are decimal GB/s (bytes/ns) or TFLOP/s. For an expert with `b` weight bytes and `n` tokens, assume one multiply-add per weight per token. The isolated times in nanoseconds are

```text
F    = 2 n b / bytes_per_weight
R    = min(pcie_gbps, ddr_gbps)
H2D  = b / R
CPU  = max(b / min(cpu_gbps, ddr_gbps), F / (1000 cpu_tflops))
GPU  = H2D + max(b / gpu_gbps, F / (1000 gpu_tflops))
```

Round each expert's CPU and GPU times up separately to the next whole quantum. The default is 1 µs. `layer.costs()` exposes raw times and tick counts. Each lane cost per expert must fit 32 bits. Layer ticks and total weight bytes use 64 bits. Invalid rates, token counts and overflows produce error statuses.

The CPU and GPU start together. Assume a batched H2D phase followed by serial GPU GEMMs. Let `C` and `G` be the sums of rounded CPU and GPU times in ns. CPU reads are uniform at `A = CPU bytes / C`. During the overlap, both rates are divided by `s = max(1, (A + R) / ddr_gbps)`. Solo rates resume as soon as either the CPU or the transfer finishes. The common stall `P` is `min(C, GPU bytes / R) × (s − 1)` rounded up to a quantum, or zero for an idle lane. Makespan is `max(C + P, G + P)`. This aggregate model omits activation traffic, launch overhead, caching and copy/GEMM pipelining.

## Choosing a solver

- `threshold(theta)` assigns experts with `tokens <= theta` to the CPU. Use 0 for all-GPU and 256 for all-CPU.
- `greedy()` sorts by decreasing GPU/CPU tick ratio using integer cross products and ascending ID ties. It scores every prefix, including both endpoints, keeping the shortest prefix on ties.
- `optimal(workspace)` runs an exact sparse dynamic program on the same quantized objective. For identical CPU ticks and CPU bytes, every continuation has the same stall, so only the lowest GPU total matters. Two sorted lists of states merge at each expert. Committed work above the greedy bound is pruned. Ties favor fewer CPU ticks, fewer CPU bytes, fewer GPU ticks, then CPU placement at the lowest differing ID.

Consequently `optimal <= greedy <= all_gpu` and `optimal <= all_cpu` for successful solves. Layer construction and solving require no heap allocations after workspace setup. With a peak of S states for N experts, DP uses O(N S) time and O(S) storage. Heterogeneous weights can make S exponential. The workspace allocates two arrays of 65,536 states by default. Size it per concurrent caller using `peak_states()`. On `workspace_exhausted`, retry with a larger workspace or explicitly choose greedy. No partial optimum is returned.

## Build and verify

The commands below use the local `oss-build-slot` scheduling wrapper. Omit that prefix on systems without it. CMake 3.20 or newer and a C++20 compiler suffice.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/split_solver_bench
oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DPREFILL_SPLIT_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

For multi-configuration builds, select Release with `--config Release` and pass `-C Release` to CTest. Combined sanitizers use GCC or Clang. Eight tests cover the roofline sweep, contention, policies, exhaustive parity, permutations, validation, capacity limits and hot-path allocations.

## Benchmark

Each chunk has 40 layers with top-2 routing over 64 RAM experts of 4 MiB each. Half the initial draws favor 12 hot experts. Duplicate or saturated routes are resampled. Seed 20261229 and the default hardware profile are fixed. The model uses 100 GB/s DDR, 80 GB/s CPU, 32 GB/s PCIe, 1200 GB/s GPU, 4 and 80 TFLOP/s respectively, and two bytes per weight.

Each cell gives **measured µs/layer · CPU expert fraction · modeled speedup**. Latency is the median of seven whole-chunk runs after warmup on Linux x86-64 (Ryzen 7 5800X, GCC 13.3 Release). Timing includes cost preparation and partitioning, excluding input generation and workspace setup. The fraction counts all active experts across layers. Speedup divides summed all-GPU makespans by summed split makespans and excludes solver latency.

| Tokens | Threshold 32 | Greedy | Optimal |
|---:|---:|---:|---:|
| 64 | 1.115 · 1.0000 · 2.547× | 2.505 · 0.7253 · 3.173× | 8.800 · 0.7253 · 3.173× |
| 128 | 1.366 · 1.0000 · 2.547× | 3.154 · 0.7239 · 3.182× | 10.832 · 0.7239 · 3.182× |
| 256 | 1.357 · 0.9905 · 2.565× | 2.900 · 0.7250 · 3.180× | 12.435 · 0.7250 · 3.180× |
| 512 | 1.182 · 0.8129 · 2.946× | 2.947 · 0.7188 · 3.199× | 24.564 · 0.7188 · 3.199× |
| 1024 | 1.180 · 0.8125 · 2.954× | 2.846 · 0.7188 · 3.191× | 104.095 · 0.7074 · 3.198× |
| 2048 | 1.427 · 0.3789 · 1.560× | 2.752 · 0.7344 · 3.184× | 37.881 · 0.7055 · 3.192× |
| 4096 | 1.182 · 0.0000 · 1.000× | 2.458 · 0.5789 · 2.332× | 1652.278 · 0.5785 · 2.336× |

Greedy is a practical starting point for this workload. Its modeled speedup matched the optimum to three decimals through 512 tokens. At 4096 tokens the DP frontier reached 6,274 states, and the extra search improved modeled speedup from 2.332× to 2.336×.

## License

[MIT](LICENSE)
