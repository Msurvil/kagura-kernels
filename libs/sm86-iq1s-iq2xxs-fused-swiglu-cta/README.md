# sm86-iq1s-iq2xxs-fused-swiglu-cta

MIT-licensed C++20 and CUDA expert decode with no third-party build or runtime
libraries beyond the selected toolchain. One launch runs one 256-thread CTA
for the entire batch. Each token selects one resident expert. Router scoring,
top-k combination and weight transfers belong to the caller.

## Build and verify

Use CMake 3.24+ and a C++20 compiler. CMake detects NVCC automatically.
CUDA targets require a C++20-capable toolkit (CUDA 12+) and target SM 8.6.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_fused_swiglu 1 3

cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug \
  -DFUSED_SWIGLU_ENABLE_CUDA=OFF -DFUSED_SWIGLU_SANITIZE=ON
cmake --build build-asan -j1
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 \
  ctest --test-dir build-asan -j1 --output-on-failure
```

With CUDA enabled, CTest also runs GPU parity, graph replay, kernel resource
checks and the GPU benchmark. GPU tests skip with code 77 when no compatible
device or driver is available. Both benchmarks take optional M and iteration
counts. For example, run `./build-release/bench_fused_swiglu_cuda 5 20` for
both formats and alternating routes. The CUDA build enables verbose ptxas
output and treats spill warnings as errors. GPU tests require zero local
bytes and at most 48 KiB of static shared memory per kernel.

## Data and routing

* `Shape{H, I, M}` defaults to `{5120, 2304, 1}`. H and I must be positive
  multiples of 256. M ranges from 1 through 8.
* Each row contains contiguous little-endian blocks of 256 weights. W13 is
  `[2*I, H]` with gate rows first, then up rows. W2 is `[H, I]`.
  Input and output are disjoint FP32 `[M, H]` buffers. The unfused path
  and scalar oracle additionally require FP32 `[M, I]` scratch.
* `DualSlotTable` maps slots below `N_core` to 66-byte IQ2_XXS and the
  remaining slots to 50-byte IQ1_S. Core expert IDs equal their slot IDs.
  `acquire(id)` updates caller-owned LRU entries and reports a hit or
  replacement. Load misses before making a plan. Keep all selected slots
  resident until work completes. The planner does not pin or copy weights.
* `encode` searches codebooks using a peak-based block scale. `decode` and
  `weight` consume standard records. See [NOTICE](NOTICE) for the grids.

Link `fused_swiglu` and include `fused_swiglu/moe.hpp`. With packed spans
`gate_up2`, `down2`, `gate_up1`, `down1` and FP32 spans `x`, `y`, a mixed
two-token invocation looks like this.

```cpp
namespace fs = fused_swiglu;
fs::LruEntry lru[1]{};
fs::DualSlotTable table(1, lru);
const fs::ExpertView slots[] = {
    fs::bind<fs::BlockIQ2XXS>(gate_up2, down2),
    fs::bind<fs::BlockIQ1S>(gate_up1, down1)
};
const std::size_t routes[] = {0, 1};
auto plan = fs::make_plan({5120, 2304, 2}, table, slots, routes);
bool ok = plan && fs::fused(*plan, x, y);
```

For GPU use, link `fused_swiglu_cuda` and include `fused_swiglu_moe.cuh`.
Build the plan on the host with device addresses. Enqueue
`fs::gpu::launch_fused(*plan, device_x, device_y, stream)` and check the
returned CUDA status. `fs::gpu::FusedSwigluGraphRunner::capture` accepts the
same arguments on an explicit stream. Replay reads fresh buffer contents at
the captured addresses. Recapture when routes, dimensions or addresses change.

## Memory and timing

A warp reduces each dot product with shuffles. The CTA computes
`SiLU(gate) * up` into a bank-transposed shared tile of 4 × 2304 floats
(36 KiB). Barriers bracket W2 reads before reuse. Larger I uses additional
tiles and accumulates partial W2 results in the final output. The fused
kernel has no global intermediate pointer.

CUDA events time a parallel two-kernel baseline, a matching single-CTA
two-kernel baseline, direct fusion and graph replay. Effective GB/s counts
packed weights per token plus input and output bytes, adding two transfers
of M × I floats for the baselines. Caches and repeated reads affect physical
DRAM traffic. A single CTA uses one SM, so a parallel baseline can be faster.
