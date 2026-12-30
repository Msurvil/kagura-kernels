# graph-matmul-epilogue-match

`graph-matmul-epilogue-match` is a standalone C++20 library for recognizing and rewriting matrix multiply epilogues in a compute graph. It has no runtime dependencies and keeps the hot matcher path allocation-free.

## Supported pattern

The matcher walks backward from a graph output and accepts this ordered chain, with every stage optional:

```text
MatMul -> BiasAdd -> Activation -> ResidualAdd -> Cast
```

Bias and residual operands are retained in the match. Supported activations are ReLU, GELU, SiLU, and tanh. Supported cast destinations are F32, F16, BF16, and I8. A successful rewrite changes the output node into `FusedMatMul`, stores the epilogue metadata and side operands, and marks the consumed chain nodes dead while preserving the output node ID.

## Build

```sh
cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure
```

The sanitizer configuration enables AddressSanitizer and UndefinedBehaviorSanitizer on compilers that provide them.

```sh
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DGME_ENABLE_SANITIZERS=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure
```

Include `graph_matmul_epilogue/rewriter.hpp` for the complete API. `Graph` owns compact fixed-operand nodes, `PatternMatcher::try_match` writes into caller-owned `Match` storage, and `EpilogueRewriter::fuse` applies a validated rewrite.

## Reproducible benchmark

The benchmark creates exactly 10,000 nodes with seed `0xC0FFEE42`, scans the graph 200 times, and reports throughput and per-node latency.

The Release run in this environment reported:

```text
seed=3237998146
nodes=10000 iterations=200
matches=639400
elapsed_ms=48.820
throughput_nodes_per_second=40966910.023
latency_nanoseconds_per_node=24.410
```

This sample was measured from `build-rel/gme_match_bench` in a Release build. Clock frequency and system load affect elapsed time, while the seed, node count, and match count remain deterministic.

## License

This library is distributed under the MIT License included in `LICENSE`.
