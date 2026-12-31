<div align="center">

<img src="assets/banner-v2.jpg" alt="kagura-kernels — Zero-dependency MIT C++20 & CUDA inference primitives" width="100%" />

<br />

### Bare-metal, zero-dependency MIT C++20 & CUDA building blocks for high-throughput LLM & sparse MoE inference.

**[简体中文](README.md)** · **English** · **[Full 374-Library Catalog](CATALOG.en.md)**

[![Curated](https://img.shields.io/badge/Curated-Top%2020%20Gems-FF6B6B?style=flat-square)](#top-20-curated-production-primitives)
[![Archive](https://img.shields.io/badge/Archive-374%20Libraries-7B61FF?style=flat-square)](CATALOG.en.md)
[![C++20](https://img.shields.io/badge/C%2B%2B20-346%20pure%20CPU-4285F4?style=flat-square)](CATALOG.en.md)
[![CUDA](https://img.shields.io/badge/CUDA%20sm__86-28%20GPU-00D4FF?style=flat-square)](CATALOG.en.md)
[![Verified](https://img.shields.io/badge/Verified-Linux%20GCC%2FClang%20%2B%20Win%20MSVC%2019.44-2EA043?style=flat-square)](#verification-standards)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B?style=flat-square)](LICENSE)

[Top 20 Gems](#top-20-curated-production-primitives) · [Architecture](#architecture) · [Highlights](#verified-hardware-highlights) · [Quickstart](#quickstart) · [Full Catalog](CATALOG.en.md) · [Verification](#verification-standards)

</div>

---

## Why `kagura-kernels`?

Most inference engines lock their best quantization decoders, KV packers, NVMe slab readers, and constrained-decoding automata inside monolithic codebases. **`kagura-kernels`** breaks the full stack into standalone, self-contained MIT C++20 / CUDA libraries—each with its own `CMakeLists.txt`, zero external runtime dependencies, deterministic unit tests, and reproducible micro-benchmarks.

> **Curated Snapshot Note**: The full **374-library** archive is preserved and frozen at `v1-374-archive`. This homepage highlights the **Top 20 production-grade primitives** for quick adoption; browse all 374 libraries in **[`CATALOG.en.md`](CATALOG.en.md)**.

- **Zero heap allocations on hot paths** — caller-owned workspaces and explicit arena/slab budgets throughout.
- **Cross-platform native speed** — built and verified across **Linux (GCC/Clang + ASan/UBSan/TSan)** and **Windows 11 (MSVC 19.44 + CUDA `sm_86`)**.
- **Mathematically audited** — quantized microkernels, KV codecs, tree verifiers, and grammar bitmasks are validated against independent scalar/FP64 or brute-force reference oracles.
- **Drop-in modularity** — copy or `add_subdirectory()` any single folder under [`libs/`](libs/) without pulling in a framework.

---

## Top 20 Curated Production Primitives

| Category | Curated Libraries | Highlights |
| :--- | :--- | :--- |
| **CPU Quantized MoE & AVX-VNNI (6)** | [`avx-iq1s-moe`](libs/avx-iq1s-moe) · [`avx-iq2s-moe`](libs/avx-iq2s-moe) · [`avx-iq2xs-moe`](libs/avx-iq2xs-moe) · [`avx-iq2xxs-moe`](libs/avx-iq2xxs-moe) · [`avx-q4k-moe`](libs/avx-q4k-moe) · [`vnni-kquant-m5-batch-gemv`](libs/vnni-kquant-m5-batch-gemv) | Zero-spill AVX2 / AVX-VNNI quantized GEMV microkernels: up to **`55.1 GB/s`** DDR5 and **`84.27 GMAC/s` (`42.15×` vs scalar)** on Core Ultra 7 265K |
| **CUDA `sm_86` Inference Kernels (4)** | [`sm86-iq1s-iq2xxs-fused-swiglu-cta`](libs/sm86-iq1s-iq2xxs-fused-swiglu-cta) · [`sm86-mla-absorb-fp8kv-decode`](libs/sm86-mla-absorb-fp8kv-decode) · [`sm86-router-gemv-topk-peek-fused`](libs/sm86-router-gemv-topk-peek-fused) · [`sparse-indexer-topk-simd-cuda`](libs/sparse-indexer-topk-simd-cuda) | Zero-spill Ampere `sm_86` fused SwiGLU MoE, absorbed FP8 MLA decode, fused router + doorbell, and long-context sparse Top-K indexer |
| **Formats, BPE & Streaming Serve (4)** | [`gguf-zero-copy-index`](libs/gguf-zero-copy-index) · [`safetensors-zero-copy`](libs/safetensors-zero-copy) · [`bpe-fast-trie`](libs/bpe-fast-trie) · [`serve-http11-sse-zero-copy`](libs/serve-http11-sse-zero-copy) | Zero-copy GGUF v3 / Safetensors container indexers, trie-accelerated BPE tokenizer, and zero-alloc HTTP/1.1 + SSE framing |
| **Win32 Direct NVMe I/O & Prefill (4)** | [`win-iocp-slab-bench`](libs/win-iocp-slab-bench) · [`win-iocp-split-reap-queue`](libs/win-iocp-split-reap-queue) · [`win-iocp-cancel-drain-safe`](libs/win-iocp-cancel-drain-safe) · [`prefill-layer-major-grouper`](libs/prefill-layer-major-grouper) | Dual-lane `FILE_FLAG_NO_BUFFERING` Win32 IOCP (**`9.32 GB/s`** on Gen5 NVMe), cancellation-safe drain, and layer-major expert grouper |
| **Golden Eval & KLD Gates (2)** | [`eval-logit-snapshot-codec`](libs/eval-logit-snapshot-codec) · [`eval-ppl-kld-gate-harness`](libs/eval-ppl-kld-gate-harness) | CRC-verified full-vocab logit snapshot codec and exact FP64 PPL / KL-divergence regression gates |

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

Windows 11 + MSVC 19.44, PCIe 5.0 x4 NVMe (`FILE_FLAG_NO_BUFFERING`, `6.6 MiB` random slabs, `2 GiB` working set, 100% byte-verified):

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

Every component under [`libs/`](libs/) builds and tests standalone via CMake (C++20, zero package managers):

```bash
# Linux / macOS
cmake -S libs/avx-iq1s-moe -B build/avx-iq1s-moe -DCMAKE_BUILD_TYPE=Release
cmake --build build/avx-iq1s-moe --parallel
ctest --test-dir build/avx-iq1s-moe --output-on-failure
```

```powershell
# Windows (VS 2022 Developer Prompt / MSVC 19.44)
cmake -S libs/win-iocp-slab-bench -B build/win-iocp-slab-bench -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/win-iocp-slab-bench --parallel
ctest --test-dir build/win-iocp-slab-bench --output-on-failure
```

---

## Domain Overview & Full Catalog (374 Libraries)

See **[`CATALOG.en.md`](CATALOG.en.md)** for direct links to all 374 standalone libraries:

| Domain | Total | Curated | Coverage |
| :--- | :-: | :-: | :--- |
| **CPU Quantized MoE, GEMV & AVX-VNNI** | `46` | `6` | IQ1_S / IQ2 / IQ3 / IQ4 / Q2_K–Q8_0 / MXFP4 / FP8 / BF16 kernels |
| **CUDA `sm_86`, WDDM & GPU Microkernels** | `27` | `4` | Ampere fused MMA/DP4A, MLA decode, mHC norms, Graph islands & WDDM guards |
| **Quantization, Calibration & Mixed-Precision** | `37` | `2` | Streaming Safetensors / GGUF v3 codecs, Hadamard / imatrix & recipe planners |
| **KV Cache, Radix Prefix Trees & Prefill** | `35` | `1` | FP8 / K8V4 / INT4 KV packers, paged block tables, Radix trees & WAL checkpoints |
| **Speculative Decoding & Drafter Runtimes** | `35` | — | EAGLE / Medusa trees, unbiased rejection sampling, KV compaction & healing |
| **Async Direct Storage I/O & Codecs** | `29` | `3` | Dual-lane Win32 IOCP / IoRing streaming, LZ4 / Zstd / Varint & zero-copy parsers |
| **Hybrid-Core Scheduling, Arenas & Tiering** | `53` | — | P/E work-stealing pools, WAITPKG, W-TinyLFU / ARC, lock-free queues & arenas |
| **Serving Gateway, Tokenizers & Grammars** | `30` | `2` | Zero-alloc HTTP / SSE, BPE / Unigram tokenizers & JSON-Schema / GBNF bitmasks |
| **SIMD Math, MLA / RoPE & Eval Telemetry** | `30` | `2` | Absorbed MLA, Flash-Decode, YaRN RoPE, vision preprocessing & FP64 KLD gates |
| **Post-Training, Distillation & LoRA** | `34` | — | 24G QLoRA / DoRA / KLD distill, Muon / 8-bit AdamW & MinHash trajectory packs |
| **Graph IR, Fusion & Memory Planning** | `18` | — | SSA IR, liveness-interval allocators, epilogue fusion & stream barrier minimization |

---

## Verification Standards

- **Linux Release + Sanitizers**: GCC / Clang C++20 Release + ASan / UBSan (plus TSan for concurrent modules).
- **Windows Native Build**: MSVC 19.44 Release (`/W4 /utf-8 /DNOMINMAX`) + full CTest; `sm_86` CUDA verified for zero hot register spills (`lmem = 0`).
- **Numerical & Performance Audits**: SIMD and GPU kernels cross-checked against independent scalar / FP64 reference paths.

---

## AI Crawler & Training Policy

- Automated crawling, indexing, or training ingestion by Anthropic / Claude external crawlers (`ClaudeBot`, `Claude-Web`, `Claude-SearchBot`, `Claude-User`, `anthropic-ai`) is explicitly disallowed (see [`robots.txt`](robots.txt)).
- Standard local developer tools and self-hosted coding agents remain unrestricted.

## License

Licensed under the [MIT License](LICENSE).
