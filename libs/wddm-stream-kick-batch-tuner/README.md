# wddm-stream-kick-batch-tuner

Choose a batch size for **40 sequential kernels** by minimizing host wall time through the successful completion poll. The C++20 library simulates a single WDDM queue and tunes from simulated or observed samples. The optional CUDA benchmark compares a `cudaStreamQuery` after each K launches with one pre-instantiated CUDA Graph per K layers. Both handle the final short batch.

## Build and run

Use CMake 3.25+ and GCC, Clang or MSVC with C++20 support. The CPU path uses only the standard library. CUDA detection is on by default and targets `sm_86` with CUDA Toolkit 12+ and a compatible host compiler. Pass `-DENABLE_CUDA=OFF` for a CPU-only build.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel --config Release -j1
oss-build-slot ctest --test-dir build-rel -C Release -j1 --output-on-failure
./build-rel/wddm_cpu_bench 2500 5000
./build-rel/wddm_gpu_bench 65536
```

`oss-build-slot` is this workspace's build semaphore. Omit that prefix on standalone systems without it. The CPU arguments are nanoseconds per simulated kernel and sweeps per timing sample. The GPU argument is the number of floats. All are optional and shown at their defaults.

For WDDM results, use an x64 Visual Studio developer shell with MSVC 19.44, a supported NVIDIA toolkit and a WDDM device. With a Visual Studio generator, run `build-rel\Release\wddm_gpu_bench.exe`. Check the printed driver label. TCC and non-Windows runs have different submission behavior. CTest adds GPU parity, graph capture, local-memory and benchmark checks when CUDA builds. Missing drivers or a current device below compute capability 8.6 cause a skip (exit 77).

## Use the policy

Add the project with CMake `add_subdirectory` and link `wddm::tuner` or `wddm::cuda`. This example evaluates one complete sweep.

```cpp
#include <wddm/simulator.hpp>

int main() {
    std::array<wddm::Nanoseconds, wddm::layer_count> work{};
    work.fill(2500);
    wddm::Tuner tuner;
    for (auto p : wddm::plans) {
        const auto run = wddm::simulate(p, {}, work);
        tuner.observe(p, run.time.wall_ns);
    }
    const auto winner = tuner.best().value();
    return winner.plan.interval == 2 && winner.plan.mode == wddm::Mode::graph ? 0 : 1;
}
```

For online use, pick `tuner.next()`, process batches of `plan.batch_size(remaining)`, then call `observe(plan, wall_ns)` once per completed workload. Use one tuner per workload. It collects three trials per plan, then probes a rotating candidate every eighth trial. Other trials use the lowest median of the latest nine samples. Even counts use the upper median. Ties favor query, then smaller K. `best()` and `best(Mode::query)` return an empty optional until each candidate in scope has a sample. Valid simulation and policy calls allocate no heap storage.

## Timing model and measurements

- `Model` sets integer nanosecond costs. Query batches release on a kick, capacity limit or timeout from the first buffered launch. A timeout tied with a launch releases older work first. Graphs release as a unit. Serialized driver service overlaps host submission, transit and FIFO GPU execution. Event visibility follows the later of record and GPU finish. Each poll samples at the end of its call.
- Supply one duration per kernel and an optional caller-owned `KernelEvent` span for release, ready, start and finish times. Empty work takes zero time. Invalid arguments and arithmetic overflow throw. The model uses illustrative costs. Real drivers can coalesce submissions and CUDA makes no flush guarantee for a stream query.
- `CudaRunner` performs 40 in-place FP32 passes of `bias - value` with layer-specific biases. Call `check_cuda_kernels()` before using the standalone capture-safe `enqueue_layer`. The runner checks both kernels for zero local memory itself.
- The GPU benchmark warms each path three times, rotates plan order and reports nine-trial medians per column. `submit_ns` ends after the last query or graph launch. `poll_ns` covers the spin on `cudaEventQuery`. `wall_ns` includes submission, event recording and polling. Setup, input reset, graph upload, readback and bitwise reference checks are outside the clock.
- Separate instrumented replays read PTX `%globaltimer` around each block. Busy time sums each kernel's earliest-start to latest-end interval. Idle time sums the 39 gaps between intervals, excluding startup and drain. These gaps estimate stream bubbles and include scheduling and instrumentation effects. Only plain trials determine the winner. Logical GB/s counts one read and one write per float per layer divided by wall time.

## Benchmark results

Measured on a Linux x86-64 VM reporting a Ryzen 7 5800X, Release mode, median of nine timings. Each sweep sample averages 5,000 sweeps. The reference processes 65,536 floats for 40 layers. Logical bandwidth can reflect cache reuse.

| Compiler | CPU time per 12-plan simulation and tuning sweep | CPU reference time | Logical GB/s |
|---|---:|---:|---:|
| GCC 13.3 | 1.806 µs | 636.43 µs | 32.95 |
| Clang 18.1 | 2.278 µs | 158.87 µs | 132.00 |

**Simulated** 40-layer results with default costs and 2.5 µs per kernel, in µs. Graph K=2 wins at 108.8 µs. Query K=4 wins among direct launches at 114.4 µs.

| K | Query submit | Query idle | Query wall | Graph submit | Graph idle | Graph wall |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 208 | 105.3 | 216 | 124 | 23.4 | 132 |
| 2 | 128 | 26.6 | 138.6 | 64 | 0 | **108.8** |
| 4 | 88 | 0 | **114.4** | 34 | 0 | 109.0 |
| 8 | 68 | 0 | 119.2 | 19 | 0 | 109.4 |
| 16 | 60 | 0 | 128.8 | 13 | 0 | 110.2 |
| 32 | 56 | 0 | 148.0 | 10 | 0 | 111.8 |

CUDA 12.8 compiled both kernels for `sm_86` with zero local memory and spills. The measurement host had no NVIDIA device. Run the GPU benchmark on the target Windows machine to obtain a hardware recommendation.

[MIT license](LICENSE)
