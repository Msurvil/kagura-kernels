# hobbit-trace-tier-sim

`hobbit-trace-tier-sim` is a standalone C++20 simulator for mixed-precision MoE expert caching. It has no third-party runtime dependencies and is released under the MIT license.

## Model

Each layer has pinned high-precision experts in `T0_hot` and a per-layer low-precision VRAM LRU in `T0_lru`. Host RAM `T1` supports three independent policies.

- `LRU` uses an intrusive doubly linked list.
- `ARC` implements `T1`, `T2`, `B1`, and `B2` ghost lists with adaptive target `p`.
- `WTinyLFU` combines a window cache with a segmented main cache, a packed four-row 4-bit Count-Min Sketch, a Doorkeeper, and periodic aging.

All resident policies use preallocated flat arrays and a direct dense key table. Replay does not allocate. Optional `T2.5` staging is also an intrusive O(1) LRU. A miss that reaches the backing tier is counted as `T2` NVMe.

Trace generation follows chronological `batch -> layer -> token -> top_k` order. The non-uniform optimizer ranks experts per layer, jointly grows `K_hot` and `K_lru`, enforces `K_lru >= min_dyn_vram`, checks the VRAM budget, and can emit latency versus high-precision hit-ratio CSV data.

## Build and test

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j1
ctest --test-dir build --output-on-failure -j1
```

The test suite registers eight named CTest cases. It covers budget accounting, infeasible budgets, policy differences, tier conservation, allocation-free replay, heterogeneous optimizer behavior, chronological traces, and ARC ghost adaptation.

For sanitizer validation use a separate build directory.

```sh
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DHOBBIT_ENABLE_SANITIZERS=ON
cmake --build build-asan -j1
ctest --test-dir build-asan --output-on-failure -j1
```

## Programs

The main executable prints a compact replay summary. The optional argument selects `lru`, `arc`, or `wtinylfu`.

```sh
./build/hobbit-trace-tier-sim arc
```

The benchmark uses a `40L x 256E` trace with `top_k=8`, five replay measurements, and 12, 16, and 24 GiB budgets. It prints a Pareto-style CSV header followed by latency in milliseconds per round and measured nanoseconds per batch.

```sh
./build/bench_hobbit_sim
```

The public API is in `include/hobbit_sim.hpp`. `generate_trace`, `optimize_non_uniform`, `uniform_split`, `TieredSimulator`, and the three cache classes can be used directly from another C++20 target.
