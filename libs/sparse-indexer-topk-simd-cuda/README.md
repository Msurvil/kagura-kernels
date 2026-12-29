# sparse-indexer-topk-simd-cuda

MIT-licensed, zero-dependency C++20 Top-K indexing for long-context decode.
The library uses 64-token blocks and writes a fixed 2,048-entry output. Valid
indices are sorted by decreasing score, with the lower token index winning ties.
Short contexts are padded with `-1`.

The CPU library includes scalar and AVX2/FMA implementations. `Workspace` owns
setup storage by default, or can use an application-provided arena through its
buffer constructor. Exact mode sorts every token. Two-stage mode ranks block
maximum or mean summaries, then performs an exact sort over the selected blocks.
Both query functions reuse the workspace and do not allocate.

CUDA is enabled automatically when `nvcc` is available and can be disabled with
`-DSPARSE_IDX_ENABLE_CUDA=OFF`. The CUDA target is compiled for `sm_86` and
uses fixed-size device buffers. `CudaWorkspace::exact` and `two_stage` enqueue
only kernels and are suitable for CUDA Graph capture.

## Build and test

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j1
ctest --test-dir build --output-on-failure -j1
```

The CPU benchmark prints AVX2 two-stage latency for 32K, 64K, and 128K
contexts. When CUDA is present, the test suite also includes exact parity,
graph capture, and the corresponding CUDA latency benchmark.
