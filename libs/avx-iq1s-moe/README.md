# avx-iq1s-moe

A self-contained MIT-licensed C++20 library for a gated sparse Mixture-of-Experts MLP on x86-64. It consumes IQ1_S weights and FP32 or BF16 activations. A caller-owned workspace holds scratch buffers and a persistent thread pool. The forward path makes no heap allocations.

## Build and test

Use CMake 3.20 or newer, Ninja and a C++20 compiler. The library links the platform threading library. No external test framework is needed.

```sh
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j2
ctest --test-dir build-release --output-on-failure -V
```

For Linux Clang, use a fresh build directory and add `-DCMAKE_CXX_COMPILER=clang++`. For Windows, run the same three commands in a Visual Studio x64 Native Tools prompt. [HANDOFF.md](HANDOFF.md) includes the sanitizer builds, Windows checks and native AVX-VNNI acceptance procedure.

The build probes `_mm256_dpbusd_avx_epi32` from `<immintrin.h>`. This spelling requests the VEX encoding. The similarly named `_mm256_dpbusd_epi32` can require AVX-512VL and AVX-512VNNI. Only the SIMD translation units receive ISA flags. MSVC uses `/arch:AVX2`, GCC and Clang use `-mavx2 -mfma` for AVX2 and `-mavx2 -mavxvnni` for AVX-VNNI. If the probe fails, the build omits the VNNI kernel. To exercise this configuration explicitly, add `-DIQ1S_ENABLE_AVXVNNI=OFF`.

## Forward API

Include `iq1s_moe/moe.hpp` and link the CMake target `iq1s_moe`. This example runs a preloaded model with one token routed to expert zero.

```cpp
#include <iq1s_moe/moe.hpp>

bool run_one(const iq1s_moe::MoeModel &model, std::span<const float> input,
             std::span<float> output, iq1s_moe::MoeWorkspace &workspace) {
    iq1s_moe::Route route{};
    route.count = 1;
    route.expert[0] = 0;
    route.weight[0] = 1.0F;
    return iq1s_moe::gated_mlp_forward(model, input, 1, std::span{&route, 1},
                                       output, workspace);
}
```

- Construct `MoeModel(H, I, experts)` and `MoeWorkspace(max_tokens, H, I, threads)` before inference. Both dimensions must be positive multiples of 256. The SIMD path accepts up to 32 experts. Tests cover batches of 1 through 5 tokens.
- Each expert has `gate` and `up` matrices of shape `[I, H]` and a `down` matrix of shape `[H, I]`. Load blocks through `row_blocks(row)` or use `QuantizedMatrix::quantize` for deterministic FP32 fixtures.
- Supply separate row-major input and output buffers of shape `[M, H]` plus one `Route` per token. A route has up to eight expert IDs and finite weights. Duplicate IDs share a computation. Empty routes return zeros. The forward functions return `false` for invalid arguments.
- `gated_mlp_forward_bf16` accepts BF16 bits in `std::uint16_t`. Both optimized entry points return FP32 outputs. `reference_moe_forward` is the scalar oracle. `explicit_moe_forward` materializes the decoded matrices for small tests.
- The thread count includes the caller. Zero requests hardware concurrency, clamped to 1–32. Share a read-only model across callers and give each concurrent call its own workspace. A workspace is non-reentrant.

## Weight format and dispatch

An `IQ1SBlock` stores 256 weights in 50 bytes. A binary16 super-scale, 32 low index bytes and eight high words encode 32 groups of eight weights. Every four groups share an odd multiplier and a signed offset.

```text
weight = fp16_to_fp32(d) * (2 * selector + 1) * (grid_value ± 1/8)
```

`selected_simd_path()` combines compiled kernel availability with CPUID and OS support for XMM/YMM state. It selects AVX-VNNI, AVX2+FMA or scalar in that order. The AVX2 kernel widens each eight-byte grid entry and accumulates FP32 products. The VNNI kernel quantizes the input once per token and the intermediate once per active expert and token. It computes the IQ1_S numerator exactly as `8 * (grid + 1) - (7 or 9)` using unsigned-by-signed dot products.

The standalone functions `quantize_activations` and `quantize_activations_bf16` in `iq1s_moe/activations.hpp` write one 32-byte-aligned `Int8ActivationBlock` per 256 values. The scale is the absolute maximum divided by 127. The block records the sum of its signed integer values. Pass `cpu_has_avx2_fma()` for the SIMD flag or `false` for scalar conversion.

## v2 execution architecture

The optimized forward path builds a fixed-size active-token list for every expert. Duplicate expert IDs are reduced to one route weight before computation, and tokens whose summed weight is zero are skipped. Gate and up rows use a five-token micro-kernel. It decodes each IQ1_S row once and keeps up to five dot-product accumulators live while traversing the row. The down rows use the same interface. Both the AVX2+FMA and VEX AVX-VNNI kernels implement this multi-token path.

Gate/up and down are dispatched as independent expert-by-output-row tiles of 64 rows. Each task writes a disjoint expert scratch slice, so the hot path has no locks or per-call allocations. The persistent pool can therefore distribute many more tasks than there are experts, including 12, 16 and 20 thread configurations. The unit tests exercise M=1..5 with 1, 2, 4 and 8 threads, repeated expert IDs, different experts, cancelled weights and empty routes.

## Benchmark

```sh
./build-release/iq1s_moe_bench --M 1,4,5 --threads 1,2,4 --cold-sets 4 --iterations 8
```

The fixed shape is `H=7168, I=1536, top_k=8`. The program reports the selected path on stderr and CSV on stdout. One untimed call warms the pool and code before each measurement. The warm case reuses one model. The rotating case visits separately allocated copies in order, starting with a different copy from the warm-up. It approximates cold weights without flushing caches. The timed iteration count is at least the number of sets.

The following comparison was measured on the current four-vCPU machine with the exact command above. Both builds selected AVX2+FMA because this VM does not expose AVX-VNNI. Values are `total_ms` for the `cold-4` rows. The baseline is commit `2f593fb` and v2 is the current tree.

| M | Threads | Baseline ms | v2 ms | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 30.096 | 31.079 | 0.97x |
| 1 | 2 | 18.724 | 17.620 | 1.06x |
| 1 | 4 | 9.388 | 9.449 | 0.99x |
| 4 | 1 | 120.141 | 39.439 | 3.05x |
| 4 | 2 | 74.442 | 22.459 | 3.31x |
| 4 | 4 | 38.441 | 12.444 | 3.09x |
| 5 | 1 | 154.157 | 47.335 | 3.26x |
| 5 | 2 | 94.174 | 26.985 | 3.49x |
| 5 | 4 | 48.978 | 14.882 | 3.29x |

Across the three cold-4 thread settings, M=4 averages 3.13x and M=5 averages 3.33x. M=1 has no reuse opportunity and remains within measurement noise. The legacy `GB_per_s` column still counts logical routed expert reads as `bytes_per_expert * top_k * M`. With v2, the same weight bytes are loaded once per active-token batch, so that column is a logical comparison metric rather than a hardware traffic counter.

| Column | Meaning |
| --- | --- |
| `total_ms` | Mean wall time of one complete batch forward |
| `ms_per_expert` | `total_ms / (8 * M)` per routed token and expert |
| `GB_per_s` | `6,451,200 * 8 * M / (total_ms * 1e6)` in decimal GB/s of logical weight reads |
| `min_cosine` | Lowest token cosine for the final output against the scalar result. Values below 0.9995 fail the run. |

Effective bandwidth counts repeated reads for every token, including cache hits. Hardware DRAM traffic requires separate counters. See the measured comparison in [HANDOFF.md](HANDOFF.md#v2-本机会话结果). Benchmark CSV files are intentionally ignored and can be regenerated with the command above.
