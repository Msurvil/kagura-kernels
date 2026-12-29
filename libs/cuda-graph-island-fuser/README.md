# cuda-graph-island-fuser

A standalone MIT-licensed C++20 library and benchmark for cross-layer CUDA
Graph fusion. The CPU build needs only CMake 3.24+ and a C++20 compiler.
The optional GPU build uses a C++20-capable CUDA toolkit (nvcc 12+) and
targets `sm_86` with `compute_86` PTX.

## Build and run

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_graph_fuser
```

CMake probes for CUDA by default. With nvcc, the same build adds
`graph_fuser_cuda`, `./build-release/bench_graph_fuser_cuda` and a CUDA
verification test. CTest reports a skip (exit 77) if the driver or a
compatible device is unavailable. Use `-DGRAPH_FUSER_ENABLE_CUDA=OFF` for
a CPU-only build. On multi-configuration generators, select Release with
`--config Release` for the build and `-C Release` for CTest.

For a separate Linux ASan and UBSan run with GCC or Clang, use

```sh
cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=Debug \
  -DGRAPH_FUSER_ENABLE_CUDA=OFF -DGRAPH_FUSER_SANITIZE=ON
cmake --build build-sanitize -j1
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 \
  ctest --test-dir build-sanitize -j1 --output-on-failure
```

## Model

Each round spans 40 transitions, from `post(0)` through `pre(40)`.
Each transition processes 64 unsigned 32-bit lanes in this order.

```text
post(l) -> D2H -> [optional CPU routing] -> H2D -> pre(l+1)
```

`make_decode_dag(n)` inserts a CPU route every *n* transitions. The default
is zero. A route reads and rewrites the staging buffer based on its contents.
The validator checks initialization, cycles, host fences and every RAW, WAR
and WAW edge by buffer slot. Fusion groups consecutive capturable operations
in topological order. `validate_plan` maps each scheduled edge back to the
original DAG and checks exact equality, including dependencies between graphs.

| Per round | Graph launches | Eager copies | Host waits | Submission gaps |
| --- | ---: | ---: | ---: | ---: |
| Split | 80 | 80 | 1 | 159 |
| Fused | 1 | 0 | 1 | 0 |
| Split with 40 CPU routes | 80 | 80 | 41 | 159 |
| Fused with 40 CPU routes | 41 | 0 | 41 | 40 |

Both modes use one ordered stream. Host waits include each required CPU
route and the final result wait. Gaps count boundaries between successive
graph launches or eager copy submissions. They do not measure GPU idle time.

## Replay and measurement

Link `graph_fuser` and include `graph_fuser/replay.hpp` for CPU replay.

```cpp
using namespace graph_fuser;
auto dag = make_decode_dag();
Simulator fused(dag, fuse_graph_islands(dag));
auto output = fused.replay(make_input(7), make_parameters(11));
```

For CUDA, link `graph_fuser_cuda`, include `graph_fuser.cuh`, select a
compatible device with `select_cuda_device()`, and use `CudaReplay` in
place of `Simulator`. Capture, instantiation and graph upload happen at
setup. The first graph uploads the input and parameter table from pinned
memory, and the last graph downloads the result. Both modes include those
two transfers inside graphs. Kernels read the device table by row. Updating
its contents requires zero live instantiations. Optionally,
`select_input_slot` rebinds the captured upload between rounds via
`cudaGraphExecMemcpyNodeSetParams`. Updates and transfers still take time.

Both benchmarks verify every lane against a scalar reference before timing
and report median batch costs and Split minus Fused savings. The CPU enqueue
proxy measures descriptor stores into a preallocated queue. CPU simulation
also executes the copies and arithmetic. The CUDA benchmark times host
submission, including any CPU routing, and wall time through the result wait.
The allocation test counts C++ heap allocations during CPU replay and
parameter changes. Driver-internal allocations are outside its scope.
