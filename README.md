<div align="center">

<img src="assets/banner-v2.jpg" alt="kagura-kernels — Zero-dependency MIT C++20 & CUDA inference primitives" width="100%" />

<br />

### Bare-metal, zero-dependency MIT C++20 & CUDA building blocks for high-throughput LLM & sparse MoE inference.

**English** · **[简体中文](README.zh-CN.md)**

[![Libraries](https://img.shields.io/badge/Libraries-374-7B61FF?style=flat-square)](libs/)
[![C++20](https://img.shields.io/badge/C%2B%2B20-346%20pure%20CPU-4285F4?style=flat-square)](#library-catalog)
[![CUDA](https://img.shields.io/badge/CUDA%20sm__86-28%20GPU-00D4FF?style=flat-square)](#library-catalog)
[![Verified](https://img.shields.io/badge/Verified-Linux%20GCC%2FClang%20%2B%20Win%20MSVC%2019.44-2EA043?style=flat-square)](#verification-standards)
[![Sanitizers](https://img.shields.io/badge/Sanitizers-ASan%20%C2%B7%20UBSan%20%C2%B7%20TSan-3FB950?style=flat-square)](#verification-standards)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B?style=flat-square)](LICENSE)

[Architecture](#architecture) · [Highlights](#verified-hardware-highlights) · [Quickstart](#quickstart) · [Catalog (374 Libs)](#library-catalog) · [Verification](#verification-standards) · [License](#license)

</div>

---

## Why `kagura-kernels`?

Most inference engines lock their best quantization decoders, KV packers, NVMe slab readers, and constrained-decoding automata inside monolithic codebases. **`kagura-kernels`** breaks the full stack into **`374` standalone, self-contained MIT C++20 / CUDA libraries**—each with its own `CMakeLists.txt`, zero external runtime dependencies, deterministic unit tests, and reproducible micro-benchmarks.

- **Zero heap allocations on hot paths** — caller-owned workspaces and explicit arena/slab budgets throughout.
- **Cross-platform native speed** — built and verified across **Linux (GCC/Clang + ASan/UBSan/TSan)** and **Windows 11 (MSVC 19.44 + CUDA `sm_86`)**.
- **Mathematically audited** — quantized microkernels, KV codecs, tree verifiers, and grammar bitmasks are validated against independent scalar/FP64 or brute-force reference oracles.
- **Drop-in modularity** — copy or `add_subdirectory()` any single folder under [`libs/`](libs/) without pulling in a framework.

---

## Architecture

```mermaid
flowchart LR
    A["Storage & Formats<br/>GGUF · Safetensors · IOCP / IoRing"] --> B["Tiering & Scheduling<br/>W-TinyLFU · P/E Pools · Arenas"]
    B --> C["Compute Microkernels<br/>AVX-VNNI · CUDA sm_86 · MLA / RoPE"]
    C --> D["KV & Speculation<br/>FP8/K8V4 KV · Radix Cache · EAGLE Trees"]
    D --> E["Serving & Eval<br/>JSON/GBNF Bitmasks · SSE · KLD Telemetry"]
```

---

## Verified Hardware Highlights

### 1. Quantized MoE AVX-VNNI Microkernels (`Intel Core Ultra 7 265K`, DDR5-5600, MSVC 19.44)

| Library / Workload | Batch `M` | Threads | Path | Throughput / Latency | Accuracy / Notes |
| :--- | :-: | :-: | :--- | :--- | :--- |
| [`avx-iq1s-moe`](libs/avx-iq1s-moe) (`H=7168, I=1536, top_k=8`, `cold-4`) | `1` | `20` | Native AVX-VNNI | **`0.238 ms/exp`** · **`27.1 GB/s`** | `min cos = 0.999997` |
| [`avx-iq1s-moe`](libs/avx-iq1s-moe) (`H=7168, I=1536, top_k=8`, `cold-4`) | `4` | `20` | Native AVX-VNNI | **`0.127 ms/exp`** · **`50.9 GB/s`** | `min cos = 0.999997` |
| [`avx-iq1s-moe`](libs/avx-iq1s-moe) (`H=7168, I=1536, top_k=8`, `cold-4`) | `5` | `20` | Native AVX-VNNI | **`0.117 ms/exp`** · **`55.1 GB/s`** (`4.68 ms` total) | `1.46×` vs AVX2+FMA (`37.7 GB/s`) |
| [`vnni-kquant-m5-batch-gemv`](libs/vnni-kquant-m5-batch-gemv) (K-quant `M=5` batch GEMV) | `5` | — | AVX2 / AVX-VNNI | **`84.27 GMAC/s`** (**`42.15×`** vs scalar) | 0 inner-loop stack spills |

### 2. Win32 Direct NVMe Slab Streaming ([`win-iocp-slab-bench`](libs/win-iocp-slab-bench))

Measured on Windows 11 + MSVC 19.44, PCIe 5.0 x4 NVMe (`FILE_FLAG_NO_BUFFERING`, `6.6 MiB` random slabs, `2 GiB` working set, 100% byte-verified):

| Batch | QD | Sub-Split | Throughput (`GB/s`) | Batch `p50 / p95 / p99` (`ms`) | 1-Layer Prefetch Wait (`1.5 ms` compute) | Hidden % |
| :-: | :-: | :-: | ---: | :---: | ---: | ---: |
| `1` | `1` | `1` | `6.87` | `0.854 / 1.973 / 2.069` | `0.023 ms` | `80.5%` |
| `1` | `2` | `2` | **`7.74`** | `0.878 / 0.991 / 1.188` | `0.040 ms` | `77.9%` |
| `2` | `4` | `1` | **`8.44`** | `1.572 / 2.355 / 2.519` | **`0.008 ms`** | **`80.8%`** |
| `4` | `8` | `1` | **`9.32`** | `2.963 / 3.066 / 3.066` | `1.138 ms` | `45.9%` |

### 3. Sparse MoE Tiered Cache Simulator ([`moe-tier-cache-sim`](libs/moe-tier-cache-sim))

Verified bit-exact across Linux GCC 13.3, Clang 18.1, and Windows MSVC 19.44 (`5/5` CTest including `204,800`-batch fuzz & 0-allocation hot-path audit):

| Workload (`40L × 256E`, `M=3`, `top_k=8`) | Best Policy | T0 / T1 / T2 % | Model `ms / rnd` | Speedup vs Uniform LRU |
| :--- | :--- | :---: | ---: | ---: |
| `Zipf` | `W-TinyLFU` + Uniform + Prefetch | `60.8 / 33.6 / 5.7` | **`138.746`** | **`1.226×`** |
| `Shift` | `ARC` + Uniform + No Prefetch | `53.5 / 39.9 / 6.6` | **`171.392`** | **`1.041×`** |
| `Prefill-Decode` | `W-TinyLFU` + Uniform + Prefetch | `56.4 / 35.2 / 8.4` | **`114.881`** | **`1.127×`** |
| `Heterogeneous` | `W-TinyLFU` + Optimized + Prefetch | `59.7 / 35.3 / 4.9` | **`131.365`** | **`1.287×`** |

> Hot-path CPU micro-benchmark (`131,072` batches, Core Ultra 7 265K, MSVC 19.44 Release): `LRU` **`436 ns/batch`** (`22.8 ns/expert`), `ARC` **`536 ns/batch`**, `PinnedHot+ARC` **`571 ns/batch`**, `W-TinyLFU` **`991 ns/batch`** — **0 heap allocations**.

---

## Quickstart

Every library under [`libs/`](libs/) builds independently with CMake (C++20, zero external package managers required):

```bash
# Configure, build, and test any standalone library
cmake -S libs/avx-iq1s-moe -B build/avx-iq1s-moe -DCMAKE_BUILD_TYPE=Release
cmake --build build/avx-iq1s-moe --parallel
ctest --test-dir build/avx-iq1s-moe --output-on-failure
```

On Windows with MSVC 19.44 (Visual Studio 2022 Developer Prompt):

```powershell
cmake -S libs/win-iocp-slab-bench -B build/win-iocp-slab-bench -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/win-iocp-slab-bench --parallel
ctest --test-dir build/win-iocp-slab-bench --output-on-failure
```

---

## Library Catalog

All **`374`** standalone libraries (`346` pure C++20 + `28` CUDA `sm_86`) organized by domain:

| Domain | Count | Highlights |
| :--- | :-: | :--- |
| **CPU Quantized MoE, GEMV & AVX-VNNI Microkernels** | `46` | IQ1_S / IQ2_XXS / IQ3 / IQ4 / Q2_K–Q8_0 / MXFP4 / NVFP4 / FP8 / BF16 AVX2 & AVX-VNNI microkernels |
| **CUDA sm_86, WDDM & GPU Microkernels** | `27` | Ampere `sm_86` fused MMA/DP4A kernels, MLA decode, mHC norms, CUDA Graph islands & WDDM guards |
| **Quantization, Calibration & Mixed-Precision Format Tools** | `37` | Streaming Safetensors/GGUF v3 codecs, Hadamard/Hessian/imatrix calibration & mixed-tier planners |
| **KV Cache, Radix Prefix Trees & Long-Context Prefill** | `35` | FP8-E4M3 / K8V4 / INT4 KV packers, paged block tables, radix prefix caches & disk WAL checkpoints |
| **Speculative Decoding, Tree Verification & Drafter Runtimes** | `35` | EAGLE/Medusa dynamic tree builders, unbiased rejection verification, KV compaction & token healing |
| **Async Storage I/O (Win32 IOCP / IoRing), Compression & Codecs** | `29` | Dual-lane Win32 IOCP / IoRing direct NVMe streaming, LZ4/Zstd/varint codecs & zero-copy parsers |
| **Hybrid-Core Scheduling, Memory Arenas, Tiering & Concurrency** | `53` | P/E-core work-stealing pools, WAITPKG tuning, W-TinyLFU/ARC tier caches, lock-free queues & arenas |
| **Serving Gateway, Tokenizers, Grammars & Constrained Decoding** | `30` | Zero-alloc HTTP/SSE routers, BPE/Unigram tokenizers, JSON-Schema DFA & GBNF bitmask compilers |
| **SIMD Math, MLA/RoPE Attention, Multimodal & Eval Telemetry** | `30` | Absorbed MLA, Flash-Decode, YaRN RoPE, vision/audio preprocessors & FP64 logit KLD harnesses |
| **Post-Training, Distillation, LoRA & Trajectory Curation** | `34` | 24 GiB QLoRA/DoRA/KLD distillation, Muon/8-bit AdamW offloaders, MinHash dedup & FFD sequence packers |
| **Graph IR, Fusion Passes & Memory Planning** | `18` | SSA IR, liveness interval allocators, epilogue fusion, stream barrier minimization & bytecode VMs |

### Browse All 374 Libraries

<details>
<summary><strong>CPU Quantized MoE, GEMV & AVX-VNNI Microkernels</strong> (46 libraries)</summary>

[`avx-bf16-gemm-tile`](libs/avx-bf16-gemm-tile), [`avx-fp8-gemv`](libs/avx-fp8-gemv), [`avx-iq1m-moe`](libs/avx-iq1m-moe), [`avx-iq1s-moe`](libs/avx-iq1s-moe), [`avx-iq2s-moe`](libs/avx-iq2s-moe), [`avx-iq2xs-moe`](libs/avx-iq2xs-moe), [`avx-iq2xxs-moe`](libs/avx-iq2xxs-moe), [`avx-iq3s-moe`](libs/avx-iq3s-moe), [`avx-iq3xxs-moe`](libs/avx-iq3xxs-moe), [`avx-iq4nl-gemv`](libs/avx-iq4nl-gemv), [`avx-iq4xs-moe`](libs/avx-iq4xs-moe), [`avx-mxfp4-gemv`](libs/avx-mxfp4-gemv), [`avx-nvfp4-gemv`](libs/avx-nvfp4-gemv), [`avx-q2k-moe`](libs/avx-q2k-moe), [`avx-q3k-moe`](libs/avx-q3k-moe), [`avx-q41-q51-gemv`](libs/avx-q41-q51-gemv), [`avx-q4k-moe`](libs/avx-q4k-moe), [`avx-q50-q40-gemv`](libs/avx-q50-q40-gemv), [`avx-q5k-moe`](libs/avx-q5k-moe), [`avx-q6k-lmhead`](libs/avx-q6k-lmhead), [`avx-q80-gemv`](libs/avx-q80-gemv), [`avx-q8k-gemv`](libs/avx-q8k-gemv), [`avx-tq1-ternary-gemv`](libs/avx-tq1-ternary-gemv), [`cpu-moe-per-expert-pipeline`](libs/cpu-moe-per-expert-pipeline), [`cpu-moe-quant-act-parallel`](libs/cpu-moe-quant-act-parallel), [`iq-quant-fused-act-q8-avx2`](libs/iq-quant-fused-act-q8-avx2), [`iq1s-2row-m5-vnni-micro`](libs/iq1s-2row-m5-vnni-micro), [`iq1s-static-lut-vnni`](libs/iq1s-static-lut-vnni), [`iq2s-iq3xxs-vnni-micro`](libs/iq2s-iq3xxs-vnni-micro), [`iq2xxs-2row-m5-vnni-micro`](libs/iq2xxs-2row-m5-vnni-micro), [`multi-precision-ram-expert-pool`](libs/multi-precision-ram-expert-pool), [`mxfp4-e2m1-avx-vnni-gemv`](libs/mxfp4-e2m1-avx-vnni-gemv), [`vnni-bf16-dot-unroll8-micro`](libs/vnni-bf16-dot-unroll8-micro), [`vnni-bf16-f32-weighted-accum`](libs/vnni-bf16-f32-weighted-accum), [`vnni-direct-xmm-lut-bench`](libs/vnni-direct-xmm-lut-bench), [`vnni-draft-4layer-cpu-fast`](libs/vnni-draft-4layer-cpu-fast), [`vnni-fp32-f16-determinism-chk`](libs/vnni-fp32-f16-determinism-chk), [`vnni-fused-swiglu-q8-pass`](libs/vnni-fused-swiglu-q8-pass), [`vnni-iq-zero-spill-dispatch`](libs/vnni-iq-zero-spill-dispatch), [`vnni-iq2s-iq3xxs-m5-unroll`](libs/vnni-iq2s-iq3xxs-m5-unroll), [`vnni-iq2xxs-iq1s-mixed-batch`](libs/vnni-iq2xxs-iq1s-mixed-batch), [`vnni-kquant-m5-batch-gemv`](libs/vnni-kquant-m5-batch-gemv), [`vnni-mxfp4-2row-m5-fused`](libs/vnni-mxfp4-2row-m5-fused), [`vnni-mxfp4-q8act-reuse-cache`](libs/vnni-mxfp4-q8act-reuse-cache), [`vnni-q80-avx2-lmhead-offload`](libs/vnni-q80-avx2-lmhead-offload), [`vnni-table-mxfp8-row-dequant`](libs/vnni-table-mxfp8-row-dequant)

</details>
<details>
<summary><strong>CUDA sm_86, WDDM & GPU Microkernels</strong> (27 libraries)</summary>

[`cuda-graph-island-fuser`](libs/cuda-graph-island-fuser), [`sm86-dual-format-lora-fuse`](libs/sm86-dual-format-lora-fuse), [`sm86-dual-format-moe-cta`](libs/sm86-dual-format-moe-cta), [`sm86-iq1s-iq2xxs-fused-swiglu-cta`](libs/sm86-iq1s-iq2xxs-fused-swiglu-cta), [`sm86-lora-mxfp8-runtime-add`](libs/sm86-lora-mxfp8-runtime-add), [`sm86-mhc-post-expand-add-fuse`](libs/sm86-mhc-post-expand-add-fuse), [`sm86-mhc-sinkhorn-fused-norm`](libs/sm86-mhc-sinkhorn-fused-norm), [`sm86-mla-absorb-fp8kv-decode`](libs/sm86-mla-absorb-fp8kv-decode), [`sm86-mla-fp8-kv-compress-pack`](libs/sm86-mla-fp8-kv-compress-pack), [`sm86-mxfp4-e2m1-dequant-mma`](libs/sm86-mxfp4-e2m1-dequant-mma), [`sm86-mxfp4-iq1s-dual-moe-cta`](libs/sm86-mxfp4-iq1s-dual-moe-cta), [`sm86-mxfp4-iq2xxs-dual-moe-cta`](libs/sm86-mxfp4-iq2xxs-dual-moe-cta), [`sm86-mxfp8-block32-decode-gemv`](libs/sm86-mxfp8-block32-decode-gemv), [`sm86-mxfp8-e4m3-gemv-mma`](libs/sm86-mxfp8-e4m3-gemv-mma), [`sm86-mxfp8-qkv-fused-gemv`](libs/sm86-mxfp8-qkv-fused-gemv), [`sm86-mxfp8-shared-swiglu-cta`](libs/sm86-mxfp8-shared-swiglu-cta), [`sm86-mxfp8-wo-grouped-gemv`](libs/sm86-mxfp8-wo-grouped-gemv), [`sm86-q80-dp4a-m5-verify-gemv`](libs/sm86-q80-dp4a-m5-verify-gemv), [`sm86-reg-spill-l2-occupancy`](libs/sm86-reg-spill-l2-occupancy), [`sm86-router-gemv-topk-peek-fused`](libs/sm86-router-gemv-topk-peek-fused), [`sm86-spec-verify-logit-diff`](libs/sm86-spec-verify-logit-diff), [`sm86-table-wkv-mxfp8-proj`](libs/sm86-table-wkv-mxfp8-proj), [`sparse-indexer-topk-simd-cuda`](libs/sparse-indexer-topk-simd-cuda), [`wddm-graph-cache-lru-budget`](libs/wddm-graph-cache-lru-budget), [`wddm-pinned-staging-ring-dma`](libs/wddm-pinned-staging-ring-dma), [`wddm-stream-kick-batch-tuner`](libs/wddm-stream-kick-batch-tuner), [`wddm-vram-headroom-guard`](libs/wddm-vram-headroom-guard)

</details>
<details>
<summary><strong>Quantization, Calibration & Mixed-Precision Format Tools</strong> (37 libraries)</summary>

[`gguf-dual-file-expert-index`](libs/gguf-dual-file-expert-index), [`gguf-ext-table-strip-repacker`](libs/gguf-ext-table-strip-repacker), [`gguf-mixed-shard-verifier`](libs/gguf-mixed-shard-verifier), [`gguf-tensor-diff-inspector`](libs/gguf-tensor-diff-inspector), [`gguf-zero-copy-index`](libs/gguf-zero-copy-index), [`hobbit-mixed-gguf-repacker`](libs/hobbit-mixed-gguf-repacker), [`hobbit-trace-tier-sim`](libs/hobbit-trace-tier-sim), [`mixed-tier-3prec-planner`](libs/mixed-tier-3prec-planner), [`mixed-tier-dual-ram-sim`](libs/mixed-tier-dual-ram-sim), [`mixed-tier-dual-teacher-kld`](libs/mixed-tier-dual-teacher-kld), [`mixed-tier-fixed-prec-map`](libs/mixed-tier-fixed-prec-map), [`mixed-tier-layer-kld-ablation`](libs/mixed-tier-layer-kld-ablation), [`mixed-tier-mxfp4-top-pick`](libs/mixed-tier-mxfp4-top-pick), [`mixed-tier-route-drift-lab`](libs/mixed-tier-route-drift-lab), [`mixed-tier-tensor-dedup-chk`](libs/mixed-tier-tensor-dedup-chk), [`mixed-tier-verify-wave-split`](libs/mixed-tier-verify-wave-split), [`mixed-tier-vram-vision-plan`](libs/mixed-tier-vram-vision-plan), [`quant-calibration-stats`](libs/quant-calibration-stats), [`quant-fp16-bf16-e4m3-cvt`](libs/quant-fp16-bf16-e4m3-cvt), [`quant-group-mse-line-search`](libs/quant-group-mse-line-search), [`quant-hadamard-outlier-rot`](libs/quant-hadamard-outlier-rot), [`quant-hessian-diag-estimator`](libs/quant-hessian-diag-estimator), [`quant-imatrix-stream-collect`](libs/quant-imatrix-stream-collect), [`quant-iq-codebook-encoder`](libs/quant-iq-codebook-encoder), [`quant-kquant-block-encoder`](libs/quant-kquant-block-encoder), [`quant-kv-scale-calibrator`](libs/quant-kv-scale-calibrator), [`quant-lora-fold-requant`](libs/quant-lora-fold-requant), [`quant-mxfp4-opt-encoder`](libs/quant-mxfp4-opt-encoder), [`quant-mxfp8-e4m3-avx2`](libs/quant-mxfp8-e4m3-avx2), [`quant-outlier-channel-split`](libs/quant-outlier-channel-split), [`safetensors-i8-mxfp4-repacker`](libs/safetensors-i8-mxfp4-repacker), [`safetensors-mxfp4-to-gguf-streaming`](libs/safetensors-mxfp4-to-gguf-streaming), [`safetensors-official-base-extractor`](libs/safetensors-official-base-extractor), [`safetensors-zero-copy`](libs/safetensors-zero-copy), [`st-gguf-checksum-pipeline`](libs/st-gguf-checksum-pipeline), [`weight-pack-interleave-avx2`](libs/weight-pack-interleave-avx2), [`weight-shard-planner`](libs/weight-shard-planner)

</details>
<details>
<summary><strong>KV Cache, Radix Prefix Trees & Long-Context Prefill</strong> (35 libraries)</summary>

[`chunked-prefill-mask`](libs/chunked-prefill-mask), [`kv-block-compactor`](libs/kv-block-compactor), [`kv-disk-wal-checkpoint-v2`](libs/kv-disk-wal-checkpoint-v2), [`kv-fp8-e4m3-pack`](libs/kv-fp8-e4m3-pack), [`kv-fp8-vmm-paged-compactor`](libs/kv-fp8-vmm-paged-compactor), [`kv-int4-group-pack`](libs/kv-int4-group-pack), [`kv-k8v4-hybrid-pack`](libs/kv-k8v4-hybrid-pack), [`kv-nvme-async-checkpoint-store`](libs/kv-nvme-async-checkpoint-store), [`kv-quant-int8-per-token`](libs/kv-quant-int8-per-token), [`kv-radix-prefix-cache-v2`](libs/kv-radix-prefix-cache-v2), [`kv-sink-evictor`](libs/kv-sink-evictor), [`paged-attn-block-table`](libs/paged-attn-block-table), [`paged-kv-prefix-hash`](libs/paged-kv-prefix-hash), [`prefill-attn-lse-merge-avx2`](libs/prefill-attn-lse-merge-avx2), [`prefill-chunk-budget-sizer`](libs/prefill-chunk-budget-sizer), [`prefill-chunk-preempt-sched`](libs/prefill-chunk-preempt-sched), [`prefill-chunked-kv-allocator`](libs/prefill-chunked-kv-allocator), [`prefill-cpu-gpu-split-solver`](libs/prefill-cpu-gpu-split-solver), [`prefill-h2d-coalesce-planner`](libs/prefill-h2d-coalesce-planner), [`prefill-io-wave-scheduler`](libs/prefill-io-wave-scheduler), [`prefill-kv-extend-delta-codec`](libs/prefill-kv-extend-delta-codec), [`prefill-layer-major-grouper`](libs/prefill-layer-major-grouper), [`prefill-prompt-skip-gate`](libs/prefill-prompt-skip-gate), [`prefill-radix-disk-cache`](libs/prefill-radix-disk-cache), [`prefill-ragged-batch-packer`](libs/prefill-ragged-batch-packer), [`prefill-rmsnorm-q8-avx2`](libs/prefill-rmsnorm-q8-avx2), [`prefill-rope-yarn-cache-avx2`](libs/prefill-rope-yarn-cache-avx2), [`prefill-slot-evict-shield`](libs/prefill-slot-evict-shield), [`prefill-sparse-block-selector`](libs/prefill-sparse-block-selector), [`prefill-stage-ring-arbiter`](libs/prefill-stage-ring-arbiter), [`prefill-token-tile-binpacker`](libs/prefill-token-tile-binpacker), [`prefill-ttft-waterfall-sim`](libs/prefill-ttft-waterfall-sim), [`prefill-warm-expert-seeder`](libs/prefill-warm-expert-seeder), [`prompt-cache-lru-disk`](libs/prompt-cache-lru-disk), [`sliding-window-kv-ring`](libs/sliding-window-kv-ring)

</details>
<details>
<summary><strong>Speculative Decoding, Tree Verification & Drafter Runtimes</strong> (35 libraries)</summary>

[`draft-accept-ewma-tuner`](libs/draft-accept-ewma-tuner), [`draft-async-promo-stream-mgr`](libs/draft-async-promo-stream-mgr), [`draft-avx2-masked-combiner`](libs/draft-avx2-masked-combiner), [`draft-batch-depth-packer`](libs/draft-batch-depth-packer), [`draft-conf-depth-controller`](libs/draft-conf-depth-controller), [`draft-gpu-hot-expert-lfu`](libs/draft-gpu-hot-expert-lfu), [`draft-hotset-profile-codec`](libs/draft-hotset-profile-codec), [`draft-kl-drift-monitor`](libs/draft-kl-drift-monitor), [`draft-kv-ring-compactor`](libs/draft-kv-ring-compactor), [`draft-markov-logit-booster`](libs/draft-markov-logit-booster), [`draft-mla-window-attn-avx2`](libs/draft-mla-window-attn-avx2), [`draft-overlap-timeline-model`](libs/draft-overlap-timeline-model), [`draft-reject-sample-verifier`](libs/draft-reject-sample-verifier), [`draft-sparse-gumbel-top64`](libs/draft-sparse-gumbel-top64), [`draft-spec-throughput-sim`](libs/draft-spec-throughput-sim), [`draft-suffix-neural-arbiter`](libs/draft-suffix-neural-arbiter), [`draft-tap-ring-checkpoint`](libs/draft-tap-ring-checkpoint), [`draft-token-heal-matcher`](libs/draft-token-heal-matcher), [`draft-tree-mask-pos-builder`](libs/draft-tree-mask-pos-builder), [`draft-verify-rollback-ledger`](libs/draft-verify-rollback-ledger), [`ngram-async-2layer-ring`](libs/ngram-async-2layer-ring), [`ngram-hot-row-lfu-cache`](libs/ngram-hot-row-lfu-cache), [`ngram-mxfp8-row-repacker`](libs/ngram-mxfp8-row-repacker), [`ngram-mxfp8-separate-scale-io`](libs/ngram-mxfp8-separate-scale-io), [`ngram-prompt-lookup`](libs/ngram-prompt-lookup), [`spec-draft-accept-profiler`](libs/spec-draft-accept-profiler), [`spec-draft-early-stop-gate`](libs/spec-draft-early-stop-gate), [`spec-draft-verify-tree`](libs/spec-draft-verify-tree), [`spec-dspark-cpu-avx-vnni-batch`](libs/spec-dspark-cpu-avx-vnni-batch), [`spec-kv-radix-tree`](libs/spec-kv-radix-tree), [`spec-kv-rollback-ring-mgr`](libs/spec-kv-rollback-ring-mgr), [`spec-medusa-tree-builder`](libs/spec-medusa-tree-builder), [`spec-suffix-draft-hybrid`](libs/spec-suffix-draft-hybrid), [`spec-tree-verify-kv-compact`](libs/spec-tree-verify-kv-compact), [`spec-tree-width-cost-model`](libs/spec-tree-width-cost-model)

</details>
<details>
<summary><strong>Async Storage I/O (Win32 IOCP / IoRing), Compression & Codecs</strong> (29 libraries)</summary>

[`crc32c-xxh3-checksum`](libs/crc32c-xxh3-checksum), [`dual-lane-prio-io-queue`](libs/dual-lane-prio-io-queue), [`hdd-to-nvme-stream-copier`](libs/hdd-to-nvme-stream-copier), [`json-dom-arena-fast`](libs/json-dom-arena-fast), [`lz4-weight-block-codec`](libs/lz4-weight-block-codec), [`mmap-weight-pager`](libs/mmap-weight-pager), [`msgpack-zero-copy`](libs/msgpack-zero-copy), [`subblock-io-stream-pipeline`](libs/subblock-io-stream-pipeline), [`varint-bitpack-simd`](libs/varint-bitpack-simd), [`wal-append-log-store`](libs/wal-append-log-store), [`win-desktop-ecore-governor`](libs/win-desktop-ecore-governor), [`win-direct-io-align-arena`](libs/win-direct-io-align-arena), [`win-dual-proc-shm-watchdog`](libs/win-dual-proc-shm-watchdog), [`win-iocp-cancel-drain-safe`](libs/win-iocp-cancel-drain-safe), [`win-iocp-ioring-dual-lane-nvme`](libs/win-iocp-ioring-dual-lane-nvme), [`win-iocp-slab-bench`](libs/win-iocp-slab-bench), [`win-iocp-split-reap-queue`](libs/win-iocp-split-reap-queue), [`win-mapped-doorbell-adaptive-wait`](libs/win-mapped-doorbell-adaptive-wait), [`win-nvme-io-priority-throttler`](libs/win-nvme-io-priority-throttler), [`win-nvme-prefetch-cancel-gen`](libs/win-nvme-prefetch-cancel-gen), [`win-nvme-qd-adaptive-splitter`](libs/win-nvme-qd-adaptive-splitter), [`win-nvme-request-telemetry`](libs/win-nvme-request-telemetry), [`win-nvme-subblock-h2d-pipe`](libs/win-nvme-subblock-h2d-pipe), [`win-pin-ram-pressure-mon`](libs/win-pin-ram-pressure-mon), [`win-shm-ring-ipc`](libs/win-shm-ring-ipc), [`win-wddm-vram-pressure-guard`](libs/win-wddm-vram-pressure-guard), [`win-working-set-safe-flusher`](libs/win-working-set-safe-flusher), [`win11-ioring-vs-iocp-expert-io`](libs/win11-ioring-vs-iocp-expert-io), [`zstd-huffman-fse-lite`](libs/zstd-huffman-fse-lite)

</details>
<details>
<summary><strong>Hybrid-Core Scheduling, Memory Arenas, Tiering & Concurrency</strong> (53 libraries)</summary>

[`adaptive-makespan-splitter`](libs/adaptive-makespan-splitter), [`adaptive-radix-trie`](libs/adaptive-radix-trie), [`adl-atomic-wait-park-pool`](libs/adl-atomic-wait-park-pool), [`adl-pe-core-affinity-guard`](libs/adl-pe-core-affinity-guard), [`adl-task-steal-pe-weighted`](libs/adl-task-steal-pe-weighted), [`adl-thermal-turbo-throttle-mon`](libs/adl-thermal-turbo-throttle-mon), [`adl-waitpkg-tpause-calibrator`](libs/adl-waitpkg-tpause-calibrator), [`async-prefetch-scheduler`](libs/async-prefetch-scheduler), [`bloom-xor-filter-simd`](libs/bloom-xor-filter-simd), [`cpu-l2-prefetch-dist-tuner`](libs/cpu-l2-prefetch-dist-tuner), [`cpu-llc-scratch-arena`](libs/cpu-llc-scratch-arena), [`cpu-numa-pin-alloc-portable`](libs/cpu-numa-pin-alloc-portable), [`cpu-perf-counter-rdtscp-prof`](libs/cpu-perf-counter-rdtscp-prof), [`cpu-spin-park-latency-ctrl`](libs/cpu-spin-park-latency-ctrl), [`ddr5-hugepage-2m-expert-slab`](libs/ddr5-hugepage-2m-expert-slab), [`ddr5-nt-store-promo-memcpy`](libs/ddr5-nt-store-promo-memcpy), [`ddr5-numa-prefetch-stride-lab`](libs/ddr5-numa-prefetch-stride-lab), [`ddr5-pcie-bandwidth-arbiter`](libs/ddr5-pcie-bandwidth-arbiter), [`ddr5-pin-budget-watchdog`](libs/ddr5-pin-budget-watchdog), [`ddr5-t25-zero-copy-lease-pool`](libs/ddr5-t25-zero-copy-lease-pool), [`desktop-jitter-canary-probe`](libs/desktop-jitter-canary-probe), [`dual-gpu-shm-activation-pipe`](libs/dual-gpu-shm-activation-pipe), [`engram-hash-prefetch-ring`](libs/engram-hash-prefetch-ring), [`gate-weight-mixed-precision-router`](libs/gate-weight-mixed-precision-router), [`hazard-ptr-reclaimer`](libs/hazard-ptr-reclaimer), [`hybrid-pe-round-spin-pool`](libs/hybrid-pe-round-spin-pool), [`hybrid-pe-steal-scheduler-v2`](libs/hybrid-pe-steal-scheduler-v2), [`lockfree-spsc-telemetry`](libs/lockfree-spsc-telemetry), [`markov-multi-tok-prefetch`](libs/markov-multi-tok-prefetch), [`model-memory-plan-solver`](libs/model-memory-plan-solver), [`moe-chunked-verify-slot-planner`](libs/moe-chunked-verify-slot-planner), [`moe-kld-sensitivity-ranker`](libs/moe-kld-sensitivity-ranker), [`moe-load-balance-router`](libs/moe-load-balance-router), [`moe-multi-layer-lookahead-markov`](libs/moe-multi-layer-lookahead-markov), [`moe-route-topk-simd`](libs/moe-route-topk-simd), [`moe-tier-cache-sim`](libs/moe-tier-cache-sim), [`mpmc-bounded-queue`](libs/mpmc-bounded-queue), [`numa-hugepage-expert-arena`](libs/numa-hugepage-expert-arena), [`numa-pinned-slab-pool`](libs/numa-pinned-slab-pool), [`numa-work-steal-pool`](libs/numa-work-steal-pool), [`opt-cpu-8bit-adamw-avx2`](libs/opt-cpu-8bit-adamw-avx2), [`pcie-h2d-cpu-compute-balancer`](libs/pcie-h2d-cpu-compute-balancer), [`pe-hetero-tile-autotuner`](libs/pe-hetero-tile-autotuner), [`perf-nsys-sqlite-budget-diff`](libs/perf-nsys-sqlite-budget-diff), [`perf-round-waterfall-model`](libs/perf-round-waterfall-model), [`perf-zero-leak-vram-rss-guard`](libs/perf-zero-leak-vram-rss-guard), [`ring-arena-allocator`](libs/ring-arena-allocator), [`t25-zero-copy-ram-router`](libs/t25-zero-copy-ram-router), [`tier-arc-wtinylfu-hybrid-cache`](libs/tier-arc-wtinylfu-hybrid-cache), [`tier-m5-union-prefetch-sched`](libs/tier-m5-union-prefetch-sched), [`tier-replay-byte-budget-bench`](libs/tier-replay-byte-budget-bench), [`tier-route-trace-v2-recorder`](libs/tier-route-trace-v2-recorder), [`tier-scan-resist-prefill-guard`](libs/tier-scan-resist-prefill-guard)

</details>
<details>
<summary><strong>Serving Gateway, Tokenizers, Grammars & Constrained Decoding</strong> (30 libraries)</summary>

[`beam-search-trie-cpu`](libs/beam-search-trie-cpu), [`bpe-fast-trie`](libs/bpe-fast-trie), [`chat-template-renderer`](libs/chat-template-renderer), [`consistent-hash-ring`](libs/consistent-hash-ring), [`continuous-batch-scheduler`](libs/continuous-batch-scheduler), [`grammar-gbnf-compiler`](libs/grammar-gbnf-compiler), [`http-router-zero-alloc`](libs/http-router-zero-alloc), [`rate-limiter-token-bucket`](libs/rate-limiter-token-bucket), [`sampler-warp-cpu`](libs/sampler-warp-cpu), [`seqlock-rcu-config`](libs/seqlock-rcu-config), [`serve-chat-msg-normalizer`](libs/serve-chat-msg-normalizer), [`serve-concurrency-loadgen-cpp`](libs/serve-concurrency-loadgen-cpp), [`serve-greedy-det-identity-chk`](libs/serve-greedy-det-identity-chk), [`serve-http11-sse-zero-copy`](libs/serve-http11-sse-zero-copy), [`serve-json-schema-dfa`](libs/serve-json-schema-dfa), [`serve-long-ctx-32k-bench`](libs/serve-long-ctx-32k-bench), [`serve-prefix-batch-router`](libs/serve-prefix-batch-router), [`serve-prometheus-metrics-ring`](libs/serve-prometheus-metrics-ring), [`serve-replay-chaos-fuzzer`](libs/serve-replay-chaos-fuzzer), [`serve-sampler-pipeline-avx2`](libs/serve-sampler-pipeline-avx2), [`serve-think-loop-guard`](libs/serve-think-loop-guard), [`serve-toolcall-fsm-stream`](libs/serve-toolcall-fsm-stream), [`serve-vram-admission-ctrl`](libs/serve-vram-admission-ctrl), [`sse-openai-stream-framer`](libs/sse-openai-stream-framer), [`structured-json-dfa`](libs/structured-json-dfa), [`timing-wheel-scheduler`](libs/timing-wheel-scheduler), [`tokenizer-unigram-viterbi`](libs/tokenizer-unigram-viterbi), [`toolcall-stream-parser`](libs/toolcall-stream-parser), [`topp-radix-select`](libs/topp-radix-select), [`utf8-unicode-normalizer`](libs/utf8-unicode-normalizer)

</details>
<details>
<summary><strong>SIMD Math, MLA/RoPE Attention, Multimodal & Eval Telemetry</strong> (30 libraries)</summary>

[`audio-mel-spectrogram`](libs/audio-mel-spectrogram), [`bench-stat-harness`](libs/bench-stat-harness), [`benchmark-telemetry-ring-sink`](libs/benchmark-telemetry-ring-sink), [`deterministic-fp-verify-harness`](libs/deterministic-fp-verify-harness), [`eval-expert-entropy-probe`](libs/eval-expert-entropy-probe), [`eval-logit-snapshot-codec`](libs/eval-logit-snapshot-codec), [`eval-ppl-kld-gate-harness`](libs/eval-ppl-kld-gate-harness), [`fixed-point-q15-dsp`](libs/fixed-point-q15-dsp), [`flash-decode-cpu`](libs/flash-decode-cpu), [`fp-deterministic-reduce`](libs/fp-deterministic-reduce), [`mla-absorb-cpu`](libs/mla-absorb-cpu), [`rope-yarn-longrope-cpu`](libs/rope-yarn-longrope-cpu), [`simd-alibi-pos-bias`](libs/simd-alibi-pos-bias), [`simd-cosine-topk-search`](libs/simd-cosine-topk-search), [`simd-dot-bf16-f16`](libs/simd-dot-bf16-f16), [`simd-gelu-silu-act`](libs/simd-gelu-silu-act), [`simd-hadamard-walsh`](libs/simd-hadamard-walsh), [`simd-layernorm-groupnorm`](libs/simd-layernorm-groupnorm), [`simd-q8-quant`](libs/simd-q8-quant), [`simd-rmsnorm-rope`](libs/simd-rmsnorm-rope), [`simd-softmax-cross-entropy`](libs/simd-softmax-cross-entropy), [`simd-sparse-24-gemv`](libs/simd-sparse-24-gemv), [`sparse-csr-spmv-avx2`](libs/sparse-csr-spmv-avx2), [`ssm-conv1d-scan-simd`](libs/ssm-conv1d-scan-simd), [`tensor-shape-broadcast`](libs/tensor-shape-broadcast), [`tensor-transpose-simd`](libs/tensor-transpose-simd), [`top64-logit-kld-bench`](libs/top64-logit-kld-bench), [`vision-dynamic-tile-planner`](libs/vision-dynamic-tile-planner), [`vision-patch-norm-avx2`](libs/vision-patch-norm-avx2), [`vision-patch-preprocess`](libs/vision-patch-preprocess)

</details>
<details>
<summary><strong>Post-Training, Distillation, LoRA & Trajectory Curation</strong> (34 libraries)</summary>

[`abliteration-ortho-direction-lab`](libs/abliteration-ortho-direction-lab), [`data-code-fim-generator`](libs/data-code-fim-generator), [`data-dpo-margin-filter`](libs/data-dpo-margin-filter), [`data-minhash-lsh-dedup`](libs/data-minhash-lsh-dedup), [`data-reward-verifier-core`](libs/data-reward-verifier-core), [`data-traj-quality-packer`](libs/data-traj-quality-packer), [`jsonl-trajectory-dedup-pack`](libs/jsonl-trajectory-dedup-pack), [`kld-distill-topk-teacher-store`](libs/kld-distill-topk-teacher-store), [`lora-rank-adapter-simd`](libs/lora-rank-adapter-simd), [`lora-svd-rank-allocator`](libs/lora-svd-rank-allocator), [`lora-ties-dare-slerp-merge`](libs/lora-ties-dare-slerp-merge), [`online-kld-lora-micro-trainer`](libs/online-kld-lora-micro-trainer), [`reasoning-trace-sft-curator`](libs/reasoning-trace-sft-curator), [`train-24g-dora-kld-distill`](libs/train-24g-dora-kld-distill), [`train-24g-qlora-mxfp4-fwd-bwd`](libs/train-24g-qlora-mxfp4-fwd-bwd), [`train-ckpt-async-nvme-saver`](libs/train-ckpt-async-nvme-saver), [`train-cpu-offload-adamw-8bit`](libs/train-cpu-offload-adamw-8bit), [`train-cpu-offload-muon-ortho`](libs/train-cpu-offload-muon-ortho), [`train-dataset-manifest-ledger`](libs/train-dataset-manifest-ledger), [`train-dpo-pair-constructor`](libs/train-dpo-pair-constructor), [`train-eval-code-math-suite`](libs/train-eval-code-math-suite), [`train-grad-ckpt-24g-solver`](libs/train-grad-ckpt-24g-solver), [`train-grpo-code-reward-runner`](libs/train-grpo-code-reward-runner), [`train-jsonl-trace-parser`](libs/train-jsonl-trace-parser), [`train-lora-rank-per-layer-dp`](libs/train-lora-rank-per-layer-dp), [`train-lr-schedule-checkpoint`](libs/train-lr-schedule-checkpoint), [`train-ortho-proj-lora-export`](libs/train-ortho-proj-lora-export), [`train-ortho-subspace-proj`](libs/train-ortho-subspace-proj), [`train-steering-kl-retention-guard`](libs/train-steering-kl-retention-guard), [`train-teacher-top64-collector`](libs/train-teacher-top64-collector), [`train-trace-dedup-minhash-sft`](libs/train-trace-dedup-minhash-sft), [`train-trace-quality-scorer`](libs/train-trace-quality-scorer), [`train-trace-token-pack-ffd`](libs/train-trace-token-pack-ffd), [`train-trace-tool-verifier`](libs/train-trace-tool-verifier)

</details>
<details>
<summary><strong>Graph IR, Fusion Passes & Memory Planning</strong> (18 libraries)</summary>

[`graph-alias-inplace-checker`](libs/graph-alias-inplace-checker), [`graph-checkpoint-remat-pass`](libs/graph-checkpoint-remat-pass), [`graph-const-fold-dce`](libs/graph-const-fold-dce), [`graph-dot-json-exporter`](libs/graph-dot-json-exporter), [`graph-elemwise-fusion-pass`](libs/graph-elemwise-fusion-pass), [`graph-golden-ref-runner`](libs/graph-golden-ref-runner), [`graph-kernel-cost-autotuner`](libs/graph-kernel-cost-autotuner), [`graph-layout-prop-solver`](libs/graph-layout-prop-solver), [`graph-liveness-interval-alloc`](libs/graph-liveness-interval-alloc), [`graph-loop-tiling-planner`](libs/graph-loop-tiling-planner), [`graph-matmul-epilogue-match`](libs/graph-matmul-epilogue-match), [`graph-partition-cost-cut`](libs/graph-partition-cost-cut), [`graph-plan-bytecode-vm`](libs/graph-plan-bytecode-vm), [`graph-quant-observer-pass`](libs/graph-quant-observer-pass), [`graph-ssa-ir-builder`](libs/graph-ssa-ir-builder), [`graph-stream-barrier-min`](libs/graph-stream-barrier-min), [`graph-subgraph-isomorphism`](libs/graph-subgraph-isomorphism), [`graph-symbolic-shape-engine`](libs/graph-symbolic-shape-engine)

</details>

---

## Verification Standards

Every library merged into `libs/` passes a multi-stage verification matrix before landing:

- **Linux Release + Sanitizers**: GCC / Clang C++20 Release + AddressSanitizer / UndefinedBehaviorSanitizer (and ThreadSanitizer for concurrent modules).
- **Windows Native Build**: MSVC 19.44 Release (`/W4 /utf-8 /DNOMINMAX`) + full CTest execution; `sm_86` CUDA modules checked for zero hot register spills (`lmem = 0`).
- **Numerical & Performance Audits**: SIMD and GPU kernels are cross-checked against independent scalar/FP64 reference paths and real cold-memory benchmarks.

---

## AI Crawler & Training Policy

- Automated crawling, indexing, or training ingestion by Anthropic / Claude external crawlers (`ClaudeBot`, `Claude-Web`, `Claude-SearchBot`, `Claude-User`, `anthropic-ai`) is explicitly disallowed (see [`robots.txt`](robots.txt)).
- Standard local developer tools and self-hosted coding agents remain unrestricted.

## License

Licensed under the [MIT License](LICENSE).
