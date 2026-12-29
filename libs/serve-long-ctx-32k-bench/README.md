# serve-long-ctx-32k-bench

A standalone C++20 library and CPU benchmark for sparse single-head attention and paged KV storage. It uses the standard library, requires no external packages, and is distributed under the [MIT license](LICENSE).

## Build and test

Use CMake 3.20 or newer. The commands below use the repository's build-slot wrapper. On a standalone checkout the wrapper can be omitted.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/long_ctx_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DLONGCTX_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

Use GCC or Clang on Linux for the combined sanitizer configuration. For MSVC 19.44, use a multi-configuration generator with `--config Release` for the build and `-C Release` for CTest. The executable is under `build-rel/Release` in that configuration.

## Library

Link the CMake target `longctx::longctx`. All key and value matrices are row-major floats. This example appends one chunk to a request and reads its sparse attention output.

```cpp
#include <longctx/attention.hpp>
#include <array>

void example() {
    using namespace longctx;
    constexpr std::size_t dim = 64, limit = 131072;
    ElasticKvArena arena(dim);
    SparseBlockIndex index(dim, limit);
    QueryWorkspace ranking(block_count(limit));
    AttentionWorkspace attention(limit);
    std::array<float, dim * 128> keys{}, values{};
    std::array<float, dim> query{}, output{};

    arena.create(7);
    arena.resize(7, 128);
    arena.write(7, 0, keys, values);
    index.append(keys);
    {
        auto view = arena.read(7);
        auto ids = index.select(query, 16, ranking);
        attention.sparse(view, query, ids, output);
    }
    arena.set_idle(7);
    arena.evict_idle();
}
```

- **Index.** Each 64-token block stores coordinate minima, maxima and a centroid computed with double sums. The final block includes only present tokens. Selection ranks centroid dot products by descending score, then ascending block ID. Four stable byte-wise radix passes give linear time in block count at fixed dimension, including when the budget covers the entire context. Zero budget yields an empty result.
- **Scoring.** Runtime dispatch checks AVX2 and FMA support. The scalar reference uses eight fused accumulation lanes and the same pairwise reduction as the vector kernel. Use finite inputs with representable intermediate results and standard floating-point settings. Forcing an unsupported vector backend throws.
- **Ownership.** Use one index per sequence. Append matching keys as KV grows and clear and rebuild after truncation or replacement. Synchronize index changes with KV updates. Each reader needs its own workspaces. Returned rankings and probability masses borrow workspace storage until its next use. Preallocated scoring, selection, attention and in-capacity KV updates avoid heap allocations.
- **Pages.** A read view holds a shared lock and pins page spans. Destroy it before calling the arena again on that thread. Mutations take an exclusive lock. Growth zeroes newly exposed entries. Shrinking returns pages for reuse. Writes and resizes mark the sequence active. `evict_idle()` removes marked sequences and compacts survivors.
- **Accounting.** `compact()` fills holes and releases trailing slabs, returning bytes freed. A page uses `2 × 64 × dimension × sizeof(float)` bytes. Slabs default to 16 pages. Statistics count allocated KV payload, including unused slots in retained slabs. Metadata and process RSS are outside this measure. Cumulative allocated bytes equal reserved plus reclaimed bytes. `drain()` frees all storage and preserves historical counters.

## Benchmark method

The deterministic input uses seed 12345, 64 dimensions, independent values and keys clustered around a random center per block with variable spread. Each result is the median of five runs after warm-up. K denotes 1,024 tokens.

- **Index and recall.** At full context, time selection alone across 32 queries. Recall@16 is the mean fraction of selected blocks in the top 16 by total dense softmax probability. A high-scoring individual token can give a low-centroid block substantial mass.
- **Decode.** Time the final 32 single-token steps ending at each context length. Both paths append KV and compute scaled dot products, stable softmax and the weighted value vector. Sparse timings include updating the index, selecting 16 blocks and scanning those blocks. Speedup is dense time divided by sparse time.
- **Prefill.** Measure KV ingestion in 1,024-token chunks, including sparse index construction where applicable. Run one causal query at each chunk midpoint. The full-prefill model adds 1,023 times the measured midpoint attention time per chunk to the sampled wall time. This estimates serial attention work for all tokens. It excludes projections, batching and other model layers.

## Measured Release run

Linux x86-64, 5800X CPU, g++ 13.3, AVX2/FMA, one benchmark thread. Times vary with CPU and memory load. Recall depends on the synthetic key distribution.

| Context | Index µs | Recall@16 | Dense decode µs | Sparse decode µs | Decode speedup |
|---:|---:|---:|---:|---:|---:|
| 4K | 1.247 | 0.902 | 67.419 | 18.362 | 3.672× |
| 16K | 4.197 | 0.852 | 298.307 | 22.236 | 13.416× |
| 32K | 9.373 | 0.818 | 612.628 | 30.217 | 20.275× |
| 64K | 17.684 | 0.805 | 1634.361 | 42.461 | 38.491× |
| 128K | 31.343 | 0.801 | 3537.391 | 59.441 | 59.510× |

| Context | Sampled dense ms | Sampled sparse ms | Modeled dense s | Modeled sparse s | Modeled speedup |
|---:|---:|---:|---:|---:|---:|
| 4K | 1.042 | 1.164 | 0.141 | 0.066 | 2.148× |
| 16K | 5.411 | 4.272 | 2.279 | 0.326 | 6.995× |
| 32K | 17.035 | 9.969 | 9.488 | 0.803 | 11.817× |
| 64K | 58.530 | 22.065 | 42.722 | 2.128 | 20.077× |
| 128K | 257.159 | 47.125 | 227.191 | 5.741 | 39.570× |

Two interleaved requests grew through 1K, 32K and 128K each. Growth and zeroing took 55.641 ms (2.247 GiB/s) and peaked at 128 MiB. Evicting one idle request and compacting the survivor returned 64 MiB in 7.347 ms (8.507 GiB/s). Draining took 5.383 ms and left **0 bytes** reserved.
