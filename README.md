<div align="center">

<img src="assets/banner-v2.jpg" alt="kagura-kernels — 零依赖 MIT 协议 C++20 与 CUDA 大模型推理底层原语库" width="100%" />

<br />

### 面向高吞吐大模型（LLM）与稀疏混合专家（MoE）推理的零依赖 MIT 协议 C++20 & CUDA 底层组件库

**简体中文** · **[English](README.en.md)**

[![Libraries](https://img.shields.io/badge/独立库总数-374-7B61FF?style=flat-square)](libs/)
[![C++20](https://img.shields.io/badge/C%2B%2B20-346%20纯%20CPU-4285F4?style=flat-square)](#全量库目录)
[![CUDA](https://img.shields.io/badge/CUDA%20sm__86-28%20GPU-00D4FF?style=flat-square)](#全量库目录)
[![Verified](https://img.shields.io/badge/跨平台实测-Linux%20GCC%2FClang%20%2B%20Win%20MSVC%2019.44-2EA043?style=flat-square)](#验证标准)
[![Sanitizers](https://img.shields.io/badge/内存与并发门禁-ASan%20%C2%B7%20UBSan%20%C2%B7%20TSan-3FB950?style=flat-square)](#验证标准)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B?style=flat-square)](LICENSE)

[架构分层](#架构分层) · [实机性能亮点](#实机性能亮点) · [快速开始](#快速开始) · [全量目录（374 库）](#全量库目录) · [验证标准](#验证标准) · [开源协议](#开源协议)

</div>

---

## 为什么做 `kagura-kernels`？

大多数推理引擎把最核心的量化解码器、KV 压缩器、NVMe 直读管线与约束解码自动机都死死锁在庞大的单体工程里。**`kagura-kernels`** 将整套推理与训练底层拆解为 **`374` 个自包含、零外部运行时依赖的 MIT 协议 C++20 / CUDA 独立库**——每个子目录都自带独立 `CMakeLists.txt`、确定性单元测试与可复现微基准。

- **热路径零堆分配（Zero-Alloc）** — 全线显式 Workspace / Arena 所有权，热循环内不触发动态内存分配。
- **跨平台原生高速** — 全部在 **Linux（GCC / Clang + ASan / UBSan / TSan）** 与 **Windows 11（MSVC 19.44 + CUDA `sm_86`）** 上实编实测。
- **严格数学/规范验真** — 量化微内核、KV 编解码、投机树验证与文法位掩码均对标独立标量 / FP64 或暴力枚举参考实现。
- **即插即用** — 可直接拷贝或 `add_subdirectory()` 引入 [`libs/`](libs/) 下任意单个组件，无需绑定重型框架。

---

## 架构分层

```mermaid
flowchart LR
    A["存储与格式层<br/>GGUF · Safetensors · IOCP / IoRing"] --> B["分层缓存与调度<br/>W-TinyLFU · 大小核线程池 · Arena"]
    B --> C["计算微内核层<br/>AVX-VNNI · CUDA sm_86 · MLA / RoPE"]
    C --> D["KV 与投机解码<br/>FP8/K8V4 KV · Radix 前缀树 · EAGLE 树"]
    D --> E["服务与评测遥测<br/>JSON/GBNF 位掩码 · SSE · KLD 评测"]
```

---

## 实机性能亮点

### 1. 量化 MoE AVX-VNNI 微内核（Intel Core Ultra 7 265K · DDR5-5600 · MSVC 19.44）

| 组件 / 测试负载 | 批大小 `M` | 线程数 | 执行路径 | 实测吞吐 / 延迟 | 精度与备注 |
| :--- | :-: | :-: | :--- | :--- | :--- |
| [`avx-iq1s-moe`](libs/avx-iq1s-moe)（`H=7168, I=1536, top_k=8`, `cold-4`） | `1` | `20` | 原生 AVX-VNNI | **`0.238 ms/专家`** · **`27.1 GB/s`** | `min cos = 0.999997` |
| [`avx-iq1s-moe`](libs/avx-iq1s-moe)（`H=7168, I=1536, top_k=8`, `cold-4`） | `4` | `20` | 原生 AVX-VNNI | **`0.127 ms/专家`** · **`50.9 GB/s`** | `min cos = 0.999997` |
| [`avx-iq1s-moe`](libs/avx-iq1s-moe)（`H=7168, I=1536, top_k=8`, `cold-4`） | `5` | `20` | 原生 AVX-VNNI | **`0.117 ms/专家`** · **`55.1 GB/s`**（总计 `4.68 ms`） | 较 AVX2+FMA（`37.7 GB/s`）提速 `1.46×` |
| [`vnni-kquant-m5-batch-gemv`](libs/vnni-kquant-m5-batch-gemv)（K-Quant `M=5` 批 GEMV） | `5` | — | AVX2 / AVX-VNNI | **`84.27 GMAC/s`**（较标量 **`42.15×`**） | 内循环 0 栈溢出 |

### 2. Win32 直读 NVMe 流式分片（[`win-iocp-slab-bench`](libs/win-iocp-slab-bench)）

实测平台：Windows 11 + MSVC 19.44，PCIe 5.0 x4 NVMe（`FILE_FLAG_NO_BUFFERING`，`6.6 MiB` 随机分片，`2 GiB` 数据集，100% 字节校验）：

| Batch | QD | 子切分 | 实测吞吐 (`GB/s`) | 批次延迟 `p50 / p95 / p99` (`ms`) | 单层预取暴露等待（`1.5 ms` 计算） | 掩盖率 |
| :-: | :-: | :-: | ---: | :---: | ---: | ---: |
| `1` | `1` | `1` | `6.87` | `0.854 / 1.973 / 2.069` | `0.023 ms` | `80.5%` |
| `1` | `2` | `2` | **`7.74`** | `0.878 / 0.991 / 1.188` | `0.040 ms` | `77.9%` |
| `2` | `4` | `1` | **`8.44`** | `1.572 / 2.355 / 2.519` | **`0.008 ms`** | **`80.8%`** |
| `4` | `8` | `1` | **`9.32`** | `2.963 / 3.066 / 3.066` | `1.138 ms` | `45.9%` |

### 3. 稀疏 MoE 分层缓存仿真器（[`moe-tier-cache-sim`](libs/moe-tier-cache-sim)）

在 Linux GCC 13.3、Clang 18.1 与 Windows MSVC 19.44 三平台逐位一致（`5/5` CTest，含 `204,800` 批次模糊测试与热路径 0 分配审计）：

| 负载模式（`40L × 256E`, `M=3`, `top_k=8`） | 最优策略组合 | T0 / T1 / T2 命中率 % | 模型耗时 `ms / rnd` | 相对均匀 LRU 提速 |
| :--- | :--- | :---: | ---: | ---: |
| `Zipf` | `W-TinyLFU` + 均匀分配 + 预取 | `60.8 / 33.6 / 5.7` | **`138.746`** | **`1.226×`** |
| `Shift` | `ARC` + 均匀分配 + 无预取 | `53.5 / 39.9 / 6.6` | **`171.392`** | **`1.041×`** |
| `Prefill-Decode` | `W-TinyLFU` + 均匀分配 + 预取 | `56.4 / 35.2 / 8.4` | **`114.881`** | **`1.127×`** |
| `Heterogeneous` | `W-TinyLFU` + 预算优化 + 预取 | `59.7 / 35.3 / 4.9` | **`131.365`** | **`1.287×`** |

> 热路径微基准（`131,072` 批次，Core Ultra 7 265K，MSVC 19.44 Release）：`LRU` **`436 ns/批`**（`22.8 ns/专家`）、`ARC` **`536 ns/批`**、`PinnedHot+ARC` **`571 ns/批`**、`W-TinyLFU` **`991 ns/批`** — **全程 0 堆分配**。

---

## 快速开始

[`libs/`](libs/) 下的每一个组件均可使用 CMake 独立构建与测试（C++20，无需任何第三方包管理器）：

```bash
# Linux / macOS：配置、编译并运行任意单个独立库测试
cmake -S libs/avx-iq1s-moe -B build/avx-iq1s-moe -DCMAKE_BUILD_TYPE=Release
cmake --build build/avx-iq1s-moe --parallel
ctest --test-dir build/avx-iq1s-moe --output-on-failure
```

Windows 平台（Visual Studio 2022 开发者终端 + MSVC 19.44）：

```powershell
cmake -S libs/win-iocp-slab-bench -B build/win-iocp-slab-bench -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/win-iocp-slab-bench --parallel
ctest --test-dir build/win-iocp-slab-bench --output-on-failure
```

---

## 全量库目录

全部 **`374`** 个独立库（`346` 个纯 C++20 + `28` 个 CUDA `sm_86`）按领域归类：

| 领域分类 | 数量 | 核心覆盖能力 |
| :--- | :-: | :--- |
| **CPU 量化 MoE、GEMV 与 AVX-VNNI 微内核** | `46` | IQ1_S / IQ2_XXS / IQ3 / IQ4 / Q2_K–Q8_0 / MXFP4 / NVFP4 / FP8 / BF16 的 AVX2 与 AVX-VNNI 微内核 |
| **CUDA sm_86、WDDM 与 GPU 微内核** | `27` | Ampere `sm_86` 融合 MMA/DP4A 核、MLA 解码、mHC 归一化、CUDA Graph 分段图与 WDDM 显存护栏 |
| **量化编码、校准与混精格式工具** | `37` | 流式 Safetensors/GGUF v3 编解码、Hadamard/Hessian/imatrix 校准与多精度分层规划器 |
| **KV 缓存、Radix 前缀树与长上下文预填充** | `35` | FP8-E4M3 / K8V4 / INT4 KV 打包、分页块表、Radix 前缀复用树与磁盘 WAL 检查点 |
| **投机解码、树形验证与草稿运行时** | `35` | EAGLE/Medusa 动态树构建、无偏拒绝采样验证、KV 树紧缩与 Token Healing |
| **异步直读存储 I/O（Win32 IOCP / IoRing）、压缩与编解码** | `29` | 双通道 Win32 IOCP / IoRing 直读 NVMe 流式管线、LZ4/Zstd/Varint 与零拷贝解析器 |
| **大小核调度、内存池、分层缓存与无锁并发** | `53` | P/E 异构核窃取池、WAITPKG 调优、W-TinyLFU/ARC 分层缓存、无锁队列与 Arena 内存池 |
| **服务网关、分词器、文法与约束解码** | `30` | 零分配 HTTP/SSE 路由、BPE/Unigram 分词器、JSON-Schema DFA 与 GBNF 位掩码编译器 |
| **SIMD 数学、MLA/RoPE 注意力、多模态与评测遥测** | `30` | 吸收式 MLA、Flash-Decode、YaRN RoPE、视觉/音频预处理与 FP64 Logit KLD 评测基准 |
| **后训练、蒸馏、LoRA 与轨迹数据清洗** | `34` | 24 GiB QLoRA/DoRA/KLD 蒸馏、Muon/8-bit AdamW 卸载、MinHash 去重与 FFD 序列打包 |
| **计算图 IR、算子融合与内存规划** | `18` | SSA IR、生命周期区间内存分配、Epilogue 融合、流屏障最小化与字节码 VM |

### 展开浏览全部 374 个库

<details>
<summary><strong>CPU 量化 MoE、GEMV 与 AVX-VNNI 微内核</strong>（46 个库）</summary>

[`avx-bf16-gemm-tile`](libs/avx-bf16-gemm-tile), [`avx-fp8-gemv`](libs/avx-fp8-gemv), [`avx-iq1m-moe`](libs/avx-iq1m-moe), [`avx-iq1s-moe`](libs/avx-iq1s-moe), [`avx-iq2s-moe`](libs/avx-iq2s-moe), [`avx-iq2xs-moe`](libs/avx-iq2xs-moe), [`avx-iq2xxs-moe`](libs/avx-iq2xxs-moe), [`avx-iq3s-moe`](libs/avx-iq3s-moe), [`avx-iq3xxs-moe`](libs/avx-iq3xxs-moe), [`avx-iq4nl-gemv`](libs/avx-iq4nl-gemv), [`avx-iq4xs-moe`](libs/avx-iq4xs-moe), [`avx-mxfp4-gemv`](libs/avx-mxfp4-gemv), [`avx-nvfp4-gemv`](libs/avx-nvfp4-gemv), [`avx-q2k-moe`](libs/avx-q2k-moe), [`avx-q3k-moe`](libs/avx-q3k-moe), [`avx-q41-q51-gemv`](libs/avx-q41-q51-gemv), [`avx-q4k-moe`](libs/avx-q4k-moe), [`avx-q50-q40-gemv`](libs/avx-q50-q40-gemv), [`avx-q5k-moe`](libs/avx-q5k-moe), [`avx-q6k-lmhead`](libs/avx-q6k-lmhead), [`avx-q80-gemv`](libs/avx-q80-gemv), [`avx-q8k-gemv`](libs/avx-q8k-gemv), [`avx-tq1-ternary-gemv`](libs/avx-tq1-ternary-gemv), [`cpu-moe-per-expert-pipeline`](libs/cpu-moe-per-expert-pipeline), [`cpu-moe-quant-act-parallel`](libs/cpu-moe-quant-act-parallel), [`iq-quant-fused-act-q8-avx2`](libs/iq-quant-fused-act-q8-avx2), [`iq1s-2row-m5-vnni-micro`](libs/iq1s-2row-m5-vnni-micro), [`iq1s-static-lut-vnni`](libs/iq1s-static-lut-vnni), [`iq2s-iq3xxs-vnni-micro`](libs/iq2s-iq3xxs-vnni-micro), [`iq2xxs-2row-m5-vnni-micro`](libs/iq2xxs-2row-m5-vnni-micro), [`multi-precision-ram-expert-pool`](libs/multi-precision-ram-expert-pool), [`mxfp4-e2m1-avx-vnni-gemv`](libs/mxfp4-e2m1-avx-vnni-gemv), [`vnni-bf16-dot-unroll8-micro`](libs/vnni-bf16-dot-unroll8-micro), [`vnni-bf16-f32-weighted-accum`](libs/vnni-bf16-f32-weighted-accum), [`vnni-direct-xmm-lut-bench`](libs/vnni-direct-xmm-lut-bench), [`vnni-draft-4layer-cpu-fast`](libs/vnni-draft-4layer-cpu-fast), [`vnni-fp32-f16-determinism-chk`](libs/vnni-fp32-f16-determinism-chk), [`vnni-fused-swiglu-q8-pass`](libs/vnni-fused-swiglu-q8-pass), [`vnni-iq-zero-spill-dispatch`](libs/vnni-iq-zero-spill-dispatch), [`vnni-iq2s-iq3xxs-m5-unroll`](libs/vnni-iq2s-iq3xxs-m5-unroll), [`vnni-iq2xxs-iq1s-mixed-batch`](libs/vnni-iq2xxs-iq1s-mixed-batch), [`vnni-kquant-m5-batch-gemv`](libs/vnni-kquant-m5-batch-gemv), [`vnni-mxfp4-2row-m5-fused`](libs/vnni-mxfp4-2row-m5-fused), [`vnni-mxfp4-q8act-reuse-cache`](libs/vnni-mxfp4-q8act-reuse-cache), [`vnni-q80-avx2-lmhead-offload`](libs/vnni-q80-avx2-lmhead-offload), [`vnni-table-mxfp8-row-dequant`](libs/vnni-table-mxfp8-row-dequant)

</details>
<details>
<summary><strong>CUDA sm_86、WDDM 与 GPU 微内核</strong>（27 个库）</summary>

[`cuda-graph-island-fuser`](libs/cuda-graph-island-fuser), [`sm86-dual-format-lora-fuse`](libs/sm86-dual-format-lora-fuse), [`sm86-dual-format-moe-cta`](libs/sm86-dual-format-moe-cta), [`sm86-iq1s-iq2xxs-fused-swiglu-cta`](libs/sm86-iq1s-iq2xxs-fused-swiglu-cta), [`sm86-lora-mxfp8-runtime-add`](libs/sm86-lora-mxfp8-runtime-add), [`sm86-mhc-post-expand-add-fuse`](libs/sm86-mhc-post-expand-add-fuse), [`sm86-mhc-sinkhorn-fused-norm`](libs/sm86-mhc-sinkhorn-fused-norm), [`sm86-mla-absorb-fp8kv-decode`](libs/sm86-mla-absorb-fp8kv-decode), [`sm86-mla-fp8-kv-compress-pack`](libs/sm86-mla-fp8-kv-compress-pack), [`sm86-mxfp4-e2m1-dequant-mma`](libs/sm86-mxfp4-e2m1-dequant-mma), [`sm86-mxfp4-iq1s-dual-moe-cta`](libs/sm86-mxfp4-iq1s-dual-moe-cta), [`sm86-mxfp4-iq2xxs-dual-moe-cta`](libs/sm86-mxfp4-iq2xxs-dual-moe-cta), [`sm86-mxfp8-block32-decode-gemv`](libs/sm86-mxfp8-block32-decode-gemv), [`sm86-mxfp8-e4m3-gemv-mma`](libs/sm86-mxfp8-e4m3-gemv-mma), [`sm86-mxfp8-qkv-fused-gemv`](libs/sm86-mxfp8-qkv-fused-gemv), [`sm86-mxfp8-shared-swiglu-cta`](libs/sm86-mxfp8-shared-swiglu-cta), [`sm86-mxfp8-wo-grouped-gemv`](libs/sm86-mxfp8-wo-grouped-gemv), [`sm86-q80-dp4a-m5-verify-gemv`](libs/sm86-q80-dp4a-m5-verify-gemv), [`sm86-reg-spill-l2-occupancy`](libs/sm86-reg-spill-l2-occupancy), [`sm86-router-gemv-topk-peek-fused`](libs/sm86-router-gemv-topk-peek-fused), [`sm86-spec-verify-logit-diff`](libs/sm86-spec-verify-logit-diff), [`sm86-table-wkv-mxfp8-proj`](libs/sm86-table-wkv-mxfp8-proj), [`sparse-indexer-topk-simd-cuda`](libs/sparse-indexer-topk-simd-cuda), [`wddm-graph-cache-lru-budget`](libs/wddm-graph-cache-lru-budget), [`wddm-pinned-staging-ring-dma`](libs/wddm-pinned-staging-ring-dma), [`wddm-stream-kick-batch-tuner`](libs/wddm-stream-kick-batch-tuner), [`wddm-vram-headroom-guard`](libs/wddm-vram-headroom-guard)

</details>
<details>
<summary><strong>量化编码、校准与混精格式工具</strong>（37 个库）</summary>

[`gguf-dual-file-expert-index`](libs/gguf-dual-file-expert-index), [`gguf-ext-table-strip-repacker`](libs/gguf-ext-table-strip-repacker), [`gguf-mixed-shard-verifier`](libs/gguf-mixed-shard-verifier), [`gguf-tensor-diff-inspector`](libs/gguf-tensor-diff-inspector), [`gguf-zero-copy-index`](libs/gguf-zero-copy-index), [`hobbit-mixed-gguf-repacker`](libs/hobbit-mixed-gguf-repacker), [`hobbit-trace-tier-sim`](libs/hobbit-trace-tier-sim), [`mixed-tier-3prec-planner`](libs/mixed-tier-3prec-planner), [`mixed-tier-dual-ram-sim`](libs/mixed-tier-dual-ram-sim), [`mixed-tier-dual-teacher-kld`](libs/mixed-tier-dual-teacher-kld), [`mixed-tier-fixed-prec-map`](libs/mixed-tier-fixed-prec-map), [`mixed-tier-layer-kld-ablation`](libs/mixed-tier-layer-kld-ablation), [`mixed-tier-mxfp4-top-pick`](libs/mixed-tier-mxfp4-top-pick), [`mixed-tier-route-drift-lab`](libs/mixed-tier-route-drift-lab), [`mixed-tier-tensor-dedup-chk`](libs/mixed-tier-tensor-dedup-chk), [`mixed-tier-verify-wave-split`](libs/mixed-tier-verify-wave-split), [`mixed-tier-vram-vision-plan`](libs/mixed-tier-vram-vision-plan), [`quant-calibration-stats`](libs/quant-calibration-stats), [`quant-fp16-bf16-e4m3-cvt`](libs/quant-fp16-bf16-e4m3-cvt), [`quant-group-mse-line-search`](libs/quant-group-mse-line-search), [`quant-hadamard-outlier-rot`](libs/quant-hadamard-outlier-rot), [`quant-hessian-diag-estimator`](libs/quant-hessian-diag-estimator), [`quant-imatrix-stream-collect`](libs/quant-imatrix-stream-collect), [`quant-iq-codebook-encoder`](libs/quant-iq-codebook-encoder), [`quant-kquant-block-encoder`](libs/quant-kquant-block-encoder), [`quant-kv-scale-calibrator`](libs/quant-kv-scale-calibrator), [`quant-lora-fold-requant`](libs/quant-lora-fold-requant), [`quant-mxfp4-opt-encoder`](libs/quant-mxfp4-opt-encoder), [`quant-mxfp8-e4m3-avx2`](libs/quant-mxfp8-e4m3-avx2), [`quant-outlier-channel-split`](libs/quant-outlier-channel-split), [`safetensors-i8-mxfp4-repacker`](libs/safetensors-i8-mxfp4-repacker), [`safetensors-mxfp4-to-gguf-streaming`](libs/safetensors-mxfp4-to-gguf-streaming), [`safetensors-official-base-extractor`](libs/safetensors-official-base-extractor), [`safetensors-zero-copy`](libs/safetensors-zero-copy), [`st-gguf-checksum-pipeline`](libs/st-gguf-checksum-pipeline), [`weight-pack-interleave-avx2`](libs/weight-pack-interleave-avx2), [`weight-shard-planner`](libs/weight-shard-planner)

</details>
<details>
<summary><strong>KV 缓存、Radix 前缀树与长上下文预填充</strong>（35 个库）</summary>

[`chunked-prefill-mask`](libs/chunked-prefill-mask), [`kv-block-compactor`](libs/kv-block-compactor), [`kv-disk-wal-checkpoint-v2`](libs/kv-disk-wal-checkpoint-v2), [`kv-fp8-e4m3-pack`](libs/kv-fp8-e4m3-pack), [`kv-fp8-vmm-paged-compactor`](libs/kv-fp8-vmm-paged-compactor), [`kv-int4-group-pack`](libs/kv-int4-group-pack), [`kv-k8v4-hybrid-pack`](libs/kv-k8v4-hybrid-pack), [`kv-nvme-async-checkpoint-store`](libs/kv-nvme-async-checkpoint-store), [`kv-quant-int8-per-token`](libs/kv-quant-int8-per-token), [`kv-radix-prefix-cache-v2`](libs/kv-radix-prefix-cache-v2), [`kv-sink-evictor`](libs/kv-sink-evictor), [`paged-attn-block-table`](libs/paged-attn-block-table), [`paged-kv-prefix-hash`](libs/paged-kv-prefix-hash), [`prefill-attn-lse-merge-avx2`](libs/prefill-attn-lse-merge-avx2), [`prefill-chunk-budget-sizer`](libs/prefill-chunk-budget-sizer), [`prefill-chunk-preempt-sched`](libs/prefill-chunk-preempt-sched), [`prefill-chunked-kv-allocator`](libs/prefill-chunked-kv-allocator), [`prefill-cpu-gpu-split-solver`](libs/prefill-cpu-gpu-split-solver), [`prefill-h2d-coalesce-planner`](libs/prefill-h2d-coalesce-planner), [`prefill-io-wave-scheduler`](libs/prefill-io-wave-scheduler), [`prefill-kv-extend-delta-codec`](libs/prefill-kv-extend-delta-codec), [`prefill-layer-major-grouper`](libs/prefill-layer-major-grouper), [`prefill-prompt-skip-gate`](libs/prefill-prompt-skip-gate), [`prefill-radix-disk-cache`](libs/prefill-radix-disk-cache), [`prefill-ragged-batch-packer`](libs/prefill-ragged-batch-packer), [`prefill-rmsnorm-q8-avx2`](libs/prefill-rmsnorm-q8-avx2), [`prefill-rope-yarn-cache-avx2`](libs/prefill-rope-yarn-cache-avx2), [`prefill-slot-evict-shield`](libs/prefill-slot-evict-shield), [`prefill-sparse-block-selector`](libs/prefill-sparse-block-selector), [`prefill-stage-ring-arbiter`](libs/prefill-stage-ring-arbiter), [`prefill-token-tile-binpacker`](libs/prefill-token-tile-binpacker), [`prefill-ttft-waterfall-sim`](libs/prefill-ttft-waterfall-sim), [`prefill-warm-expert-seeder`](libs/prefill-warm-expert-seeder), [`prompt-cache-lru-disk`](libs/prompt-cache-lru-disk), [`sliding-window-kv-ring`](libs/sliding-window-kv-ring)

</details>
<details>
<summary><strong>投机解码、树形验证与草稿运行时</strong>（35 个库）</summary>

[`draft-accept-ewma-tuner`](libs/draft-accept-ewma-tuner), [`draft-async-promo-stream-mgr`](libs/draft-async-promo-stream-mgr), [`draft-avx2-masked-combiner`](libs/draft-avx2-masked-combiner), [`draft-batch-depth-packer`](libs/draft-batch-depth-packer), [`draft-conf-depth-controller`](libs/draft-conf-depth-controller), [`draft-gpu-hot-expert-lfu`](libs/draft-gpu-hot-expert-lfu), [`draft-hotset-profile-codec`](libs/draft-hotset-profile-codec), [`draft-kl-drift-monitor`](libs/draft-kl-drift-monitor), [`draft-kv-ring-compactor`](libs/draft-kv-ring-compactor), [`draft-markov-logit-booster`](libs/draft-markov-logit-booster), [`draft-mla-window-attn-avx2`](libs/draft-mla-window-attn-avx2), [`draft-overlap-timeline-model`](libs/draft-overlap-timeline-model), [`draft-reject-sample-verifier`](libs/draft-reject-sample-verifier), [`draft-sparse-gumbel-top64`](libs/draft-sparse-gumbel-top64), [`draft-spec-throughput-sim`](libs/draft-spec-throughput-sim), [`draft-suffix-neural-arbiter`](libs/draft-suffix-neural-arbiter), [`draft-tap-ring-checkpoint`](libs/draft-tap-ring-checkpoint), [`draft-token-heal-matcher`](libs/draft-token-heal-matcher), [`draft-tree-mask-pos-builder`](libs/draft-tree-mask-pos-builder), [`draft-verify-rollback-ledger`](libs/draft-verify-rollback-ledger), [`ngram-async-2layer-ring`](libs/ngram-async-2layer-ring), [`ngram-hot-row-lfu-cache`](libs/ngram-hot-row-lfu-cache), [`ngram-mxfp8-row-repacker`](libs/ngram-mxfp8-row-repacker), [`ngram-mxfp8-separate-scale-io`](libs/ngram-mxfp8-separate-scale-io), [`ngram-prompt-lookup`](libs/ngram-prompt-lookup), [`spec-draft-accept-profiler`](libs/spec-draft-accept-profiler), [`spec-draft-early-stop-gate`](libs/spec-draft-early-stop-gate), [`spec-draft-verify-tree`](libs/spec-draft-verify-tree), [`spec-dspark-cpu-avx-vnni-batch`](libs/spec-dspark-cpu-avx-vnni-batch), [`spec-kv-radix-tree`](libs/spec-kv-radix-tree), [`spec-kv-rollback-ring-mgr`](libs/spec-kv-rollback-ring-mgr), [`spec-medusa-tree-builder`](libs/spec-medusa-tree-builder), [`spec-suffix-draft-hybrid`](libs/spec-suffix-draft-hybrid), [`spec-tree-verify-kv-compact`](libs/spec-tree-verify-kv-compact), [`spec-tree-width-cost-model`](libs/spec-tree-width-cost-model)

</details>
<details>
<summary><strong>异步直读存储 I/O（Win32 IOCP / IoRing）、压缩与编解码</strong>（29 个库）</summary>

[`crc32c-xxh3-checksum`](libs/crc32c-xxh3-checksum), [`dual-lane-prio-io-queue`](libs/dual-lane-prio-io-queue), [`hdd-to-nvme-stream-copier`](libs/hdd-to-nvme-stream-copier), [`json-dom-arena-fast`](libs/json-dom-arena-fast), [`lz4-weight-block-codec`](libs/lz4-weight-block-codec), [`mmap-weight-pager`](libs/mmap-weight-pager), [`msgpack-zero-copy`](libs/msgpack-zero-copy), [`subblock-io-stream-pipeline`](libs/subblock-io-stream-pipeline), [`varint-bitpack-simd`](libs/varint-bitpack-simd), [`wal-append-log-store`](libs/wal-append-log-store), [`win-desktop-ecore-governor`](libs/win-desktop-ecore-governor), [`win-direct-io-align-arena`](libs/win-direct-io-align-arena), [`win-dual-proc-shm-watchdog`](libs/win-dual-proc-shm-watchdog), [`win-iocp-cancel-drain-safe`](libs/win-iocp-cancel-drain-safe), [`win-iocp-ioring-dual-lane-nvme`](libs/win-iocp-ioring-dual-lane-nvme), [`win-iocp-slab-bench`](libs/win-iocp-slab-bench), [`win-iocp-split-reap-queue`](libs/win-iocp-split-reap-queue), [`win-mapped-doorbell-adaptive-wait`](libs/win-mapped-doorbell-adaptive-wait), [`win-nvme-io-priority-throttler`](libs/win-nvme-io-priority-throttler), [`win-nvme-prefetch-cancel-gen`](libs/win-nvme-prefetch-cancel-gen), [`win-nvme-qd-adaptive-splitter`](libs/win-nvme-qd-adaptive-splitter), [`win-nvme-request-telemetry`](libs/win-nvme-request-telemetry), [`win-nvme-subblock-h2d-pipe`](libs/win-nvme-subblock-h2d-pipe), [`win-pin-ram-pressure-mon`](libs/win-pin-ram-pressure-mon), [`win-shm-ring-ipc`](libs/win-shm-ring-ipc), [`win-wddm-vram-pressure-guard`](libs/win-wddm-vram-pressure-guard), [`win-working-set-safe-flusher`](libs/win-working-set-safe-flusher), [`win11-ioring-vs-iocp-expert-io`](libs/win11-ioring-vs-iocp-expert-io), [`zstd-huffman-fse-lite`](libs/zstd-huffman-fse-lite)

</details>
<details>
<summary><strong>大小核调度、内存池、分层缓存与无锁并发</strong>（53 个库）</summary>

[`adaptive-makespan-splitter`](libs/adaptive-makespan-splitter), [`adaptive-radix-trie`](libs/adaptive-radix-trie), [`adl-atomic-wait-park-pool`](libs/adl-atomic-wait-park-pool), [`adl-pe-core-affinity-guard`](libs/adl-pe-core-affinity-guard), [`adl-task-steal-pe-weighted`](libs/adl-task-steal-pe-weighted), [`adl-thermal-turbo-throttle-mon`](libs/adl-thermal-turbo-throttle-mon), [`adl-waitpkg-tpause-calibrator`](libs/adl-waitpkg-tpause-calibrator), [`async-prefetch-scheduler`](libs/async-prefetch-scheduler), [`bloom-xor-filter-simd`](libs/bloom-xor-filter-simd), [`cpu-l2-prefetch-dist-tuner`](libs/cpu-l2-prefetch-dist-tuner), [`cpu-llc-scratch-arena`](libs/cpu-llc-scratch-arena), [`cpu-numa-pin-alloc-portable`](libs/cpu-numa-pin-alloc-portable), [`cpu-perf-counter-rdtscp-prof`](libs/cpu-perf-counter-rdtscp-prof), [`cpu-spin-park-latency-ctrl`](libs/cpu-spin-park-latency-ctrl), [`ddr5-hugepage-2m-expert-slab`](libs/ddr5-hugepage-2m-expert-slab), [`ddr5-nt-store-promo-memcpy`](libs/ddr5-nt-store-promo-memcpy), [`ddr5-numa-prefetch-stride-lab`](libs/ddr5-numa-prefetch-stride-lab), [`ddr5-pcie-bandwidth-arbiter`](libs/ddr5-pcie-bandwidth-arbiter), [`ddr5-pin-budget-watchdog`](libs/ddr5-pin-budget-watchdog), [`ddr5-t25-zero-copy-lease-pool`](libs/ddr5-t25-zero-copy-lease-pool), [`desktop-jitter-canary-probe`](libs/desktop-jitter-canary-probe), [`dual-gpu-shm-activation-pipe`](libs/dual-gpu-shm-activation-pipe), [`engram-hash-prefetch-ring`](libs/engram-hash-prefetch-ring), [`gate-weight-mixed-precision-router`](libs/gate-weight-mixed-precision-router), [`hazard-ptr-reclaimer`](libs/hazard-ptr-reclaimer), [`hybrid-pe-round-spin-pool`](libs/hybrid-pe-round-spin-pool), [`hybrid-pe-steal-scheduler-v2`](libs/hybrid-pe-steal-scheduler-v2), [`lockfree-spsc-telemetry`](libs/lockfree-spsc-telemetry), [`markov-multi-tok-prefetch`](libs/markov-multi-tok-prefetch), [`model-memory-plan-solver`](libs/model-memory-plan-solver), [`moe-chunked-verify-slot-planner`](libs/moe-chunked-verify-slot-planner), [`moe-kld-sensitivity-ranker`](libs/moe-kld-sensitivity-ranker), [`moe-load-balance-router`](libs/moe-load-balance-router), [`moe-multi-layer-lookahead-markov`](libs/moe-multi-layer-lookahead-markov), [`moe-route-topk-simd`](libs/moe-route-topk-simd), [`moe-tier-cache-sim`](libs/moe-tier-cache-sim), [`mpmc-bounded-queue`](libs/mpmc-bounded-queue), [`numa-hugepage-expert-arena`](libs/numa-hugepage-expert-arena), [`numa-pinned-slab-pool`](libs/numa-pinned-slab-pool), [`numa-work-steal-pool`](libs/numa-work-steal-pool), [`opt-cpu-8bit-adamw-avx2`](libs/opt-cpu-8bit-adamw-avx2), [`pcie-h2d-cpu-compute-balancer`](libs/pcie-h2d-cpu-compute-balancer), [`pe-hetero-tile-autotuner`](libs/pe-hetero-tile-autotuner), [`perf-nsys-sqlite-budget-diff`](libs/perf-nsys-sqlite-budget-diff), [`perf-round-waterfall-model`](libs/perf-round-waterfall-model), [`perf-zero-leak-vram-rss-guard`](libs/perf-zero-leak-vram-rss-guard), [`ring-arena-allocator`](libs/ring-arena-allocator), [`t25-zero-copy-ram-router`](libs/t25-zero-copy-ram-router), [`tier-arc-wtinylfu-hybrid-cache`](libs/tier-arc-wtinylfu-hybrid-cache), [`tier-m5-union-prefetch-sched`](libs/tier-m5-union-prefetch-sched), [`tier-replay-byte-budget-bench`](libs/tier-replay-byte-budget-bench), [`tier-route-trace-v2-recorder`](libs/tier-route-trace-v2-recorder), [`tier-scan-resist-prefill-guard`](libs/tier-scan-resist-prefill-guard)

</details>
<details>
<summary><strong>服务网关、分词器、文法与约束解码</strong>（30 个库）</summary>

[`beam-search-trie-cpu`](libs/beam-search-trie-cpu), [`bpe-fast-trie`](libs/bpe-fast-trie), [`chat-template-renderer`](libs/chat-template-renderer), [`consistent-hash-ring`](libs/consistent-hash-ring), [`continuous-batch-scheduler`](libs/continuous-batch-scheduler), [`grammar-gbnf-compiler`](libs/grammar-gbnf-compiler), [`http-router-zero-alloc`](libs/http-router-zero-alloc), [`rate-limiter-token-bucket`](libs/rate-limiter-token-bucket), [`sampler-warp-cpu`](libs/sampler-warp-cpu), [`seqlock-rcu-config`](libs/seqlock-rcu-config), [`serve-chat-msg-normalizer`](libs/serve-chat-msg-normalizer), [`serve-concurrency-loadgen-cpp`](libs/serve-concurrency-loadgen-cpp), [`serve-greedy-det-identity-chk`](libs/serve-greedy-det-identity-chk), [`serve-http11-sse-zero-copy`](libs/serve-http11-sse-zero-copy), [`serve-json-schema-dfa`](libs/serve-json-schema-dfa), [`serve-long-ctx-32k-bench`](libs/serve-long-ctx-32k-bench), [`serve-prefix-batch-router`](libs/serve-prefix-batch-router), [`serve-prometheus-metrics-ring`](libs/serve-prometheus-metrics-ring), [`serve-replay-chaos-fuzzer`](libs/serve-replay-chaos-fuzzer), [`serve-sampler-pipeline-avx2`](libs/serve-sampler-pipeline-avx2), [`serve-think-loop-guard`](libs/serve-think-loop-guard), [`serve-toolcall-fsm-stream`](libs/serve-toolcall-fsm-stream), [`serve-vram-admission-ctrl`](libs/serve-vram-admission-ctrl), [`sse-openai-stream-framer`](libs/sse-openai-stream-framer), [`structured-json-dfa`](libs/structured-json-dfa), [`timing-wheel-scheduler`](libs/timing-wheel-scheduler), [`tokenizer-unigram-viterbi`](libs/tokenizer-unigram-viterbi), [`toolcall-stream-parser`](libs/toolcall-stream-parser), [`topp-radix-select`](libs/topp-radix-select), [`utf8-unicode-normalizer`](libs/utf8-unicode-normalizer)

</details>
<details>
<summary><strong>SIMD 数学、MLA/RoPE 注意力、多模态与评测遥测</strong>（30 个库）</summary>

[`audio-mel-spectrogram`](libs/audio-mel-spectrogram), [`bench-stat-harness`](libs/bench-stat-harness), [`benchmark-telemetry-ring-sink`](libs/benchmark-telemetry-ring-sink), [`deterministic-fp-verify-harness`](libs/deterministic-fp-verify-harness), [`eval-expert-entropy-probe`](libs/eval-expert-entropy-probe), [`eval-logit-snapshot-codec`](libs/eval-logit-snapshot-codec), [`eval-ppl-kld-gate-harness`](libs/eval-ppl-kld-gate-harness), [`fixed-point-q15-dsp`](libs/fixed-point-q15-dsp), [`flash-decode-cpu`](libs/flash-decode-cpu), [`fp-deterministic-reduce`](libs/fp-deterministic-reduce), [`mla-absorb-cpu`](libs/mla-absorb-cpu), [`rope-yarn-longrope-cpu`](libs/rope-yarn-longrope-cpu), [`simd-alibi-pos-bias`](libs/simd-alibi-pos-bias), [`simd-cosine-topk-search`](libs/simd-cosine-topk-search), [`simd-dot-bf16-f16`](libs/simd-dot-bf16-f16), [`simd-gelu-silu-act`](libs/simd-gelu-silu-act), [`simd-hadamard-walsh`](libs/simd-hadamard-walsh), [`simd-layernorm-groupnorm`](libs/simd-layernorm-groupnorm), [`simd-q8-quant`](libs/simd-q8-quant), [`simd-rmsnorm-rope`](libs/simd-rmsnorm-rope), [`simd-softmax-cross-entropy`](libs/simd-softmax-cross-entropy), [`simd-sparse-24-gemv`](libs/simd-sparse-24-gemv), [`sparse-csr-spmv-avx2`](libs/sparse-csr-spmv-avx2), [`ssm-conv1d-scan-simd`](libs/ssm-conv1d-scan-simd), [`tensor-shape-broadcast`](libs/tensor-shape-broadcast), [`tensor-transpose-simd`](libs/tensor-transpose-simd), [`top64-logit-kld-bench`](libs/top64-logit-kld-bench), [`vision-dynamic-tile-planner`](libs/vision-dynamic-tile-planner), [`vision-patch-norm-avx2`](libs/vision-patch-norm-avx2), [`vision-patch-preprocess`](libs/vision-patch-preprocess)

</details>
<details>
<summary><strong>后训练、蒸馏、LoRA 与轨迹数据清洗</strong>（34 个库）</summary>

[`abliteration-ortho-direction-lab`](libs/abliteration-ortho-direction-lab), [`data-code-fim-generator`](libs/data-code-fim-generator), [`data-dpo-margin-filter`](libs/data-dpo-margin-filter), [`data-minhash-lsh-dedup`](libs/data-minhash-lsh-dedup), [`data-reward-verifier-core`](libs/data-reward-verifier-core), [`data-traj-quality-packer`](libs/data-traj-quality-packer), [`jsonl-trajectory-dedup-pack`](libs/jsonl-trajectory-dedup-pack), [`kld-distill-topk-teacher-store`](libs/kld-distill-topk-teacher-store), [`lora-rank-adapter-simd`](libs/lora-rank-adapter-simd), [`lora-svd-rank-allocator`](libs/lora-svd-rank-allocator), [`lora-ties-dare-slerp-merge`](libs/lora-ties-dare-slerp-merge), [`online-kld-lora-micro-trainer`](libs/online-kld-lora-micro-trainer), [`reasoning-trace-sft-curator`](libs/reasoning-trace-sft-curator), [`train-24g-dora-kld-distill`](libs/train-24g-dora-kld-distill), [`train-24g-qlora-mxfp4-fwd-bwd`](libs/train-24g-qlora-mxfp4-fwd-bwd), [`train-ckpt-async-nvme-saver`](libs/train-ckpt-async-nvme-saver), [`train-cpu-offload-adamw-8bit`](libs/train-cpu-offload-adamw-8bit), [`train-cpu-offload-muon-ortho`](libs/train-cpu-offload-muon-ortho), [`train-dataset-manifest-ledger`](libs/train-dataset-manifest-ledger), [`train-dpo-pair-constructor`](libs/train-dpo-pair-constructor), [`train-eval-code-math-suite`](libs/train-eval-code-math-suite), [`train-grad-ckpt-24g-solver`](libs/train-grad-ckpt-24g-solver), [`train-grpo-code-reward-runner`](libs/train-grpo-code-reward-runner), [`train-jsonl-trace-parser`](libs/train-jsonl-trace-parser), [`train-lora-rank-per-layer-dp`](libs/train-lora-rank-per-layer-dp), [`train-lr-schedule-checkpoint`](libs/train-lr-schedule-checkpoint), [`train-ortho-proj-lora-export`](libs/train-ortho-proj-lora-export), [`train-ortho-subspace-proj`](libs/train-ortho-subspace-proj), [`train-steering-kl-retention-guard`](libs/train-steering-kl-retention-guard), [`train-teacher-top64-collector`](libs/train-teacher-top64-collector), [`train-trace-dedup-minhash-sft`](libs/train-trace-dedup-minhash-sft), [`train-trace-quality-scorer`](libs/train-trace-quality-scorer), [`train-trace-token-pack-ffd`](libs/train-trace-token-pack-ffd), [`train-trace-tool-verifier`](libs/train-trace-tool-verifier)

</details>
<details>
<summary><strong>计算图 IR、算子融合与内存规划</strong>（18 个库）</summary>

[`graph-alias-inplace-checker`](libs/graph-alias-inplace-checker), [`graph-checkpoint-remat-pass`](libs/graph-checkpoint-remat-pass), [`graph-const-fold-dce`](libs/graph-const-fold-dce), [`graph-dot-json-exporter`](libs/graph-dot-json-exporter), [`graph-elemwise-fusion-pass`](libs/graph-elemwise-fusion-pass), [`graph-golden-ref-runner`](libs/graph-golden-ref-runner), [`graph-kernel-cost-autotuner`](libs/graph-kernel-cost-autotuner), [`graph-layout-prop-solver`](libs/graph-layout-prop-solver), [`graph-liveness-interval-alloc`](libs/graph-liveness-interval-alloc), [`graph-loop-tiling-planner`](libs/graph-loop-tiling-planner), [`graph-matmul-epilogue-match`](libs/graph-matmul-epilogue-match), [`graph-partition-cost-cut`](libs/graph-partition-cost-cut), [`graph-plan-bytecode-vm`](libs/graph-plan-bytecode-vm), [`graph-quant-observer-pass`](libs/graph-quant-observer-pass), [`graph-ssa-ir-builder`](libs/graph-ssa-ir-builder), [`graph-stream-barrier-min`](libs/graph-stream-barrier-min), [`graph-subgraph-isomorphism`](libs/graph-subgraph-isomorphism), [`graph-symbolic-shape-engine`](libs/graph-symbolic-shape-engine)

</details>

---

## 验证标准

每个合入 `libs/` 的独立库均通过多阶段工程验证门禁：

- **Linux Release + 消毒器**：GCC / Clang C++20 Release 编译 + ASan / UBSan（并发组件追加 ThreadSanitizer）。
- **Windows 原生构建**：MSVC 19.44 Release（`/W4 /utf-8 /DNOMINMAX`）全量编译与 CTest 执行；`sm_86` CUDA 组件核验热点零寄存器溢出（`lmem = 0`）。
- **数值与性能审计**：所有 SIMD 与 GPU 内核均对照独立标量 / FP64 参考路径校验精度，并通过冷内存实机基准测试。

---

## AI 爬虫与训练抓取声明

- 明确禁止 Anthropic / Claude 外部爬虫（`ClaudeBot`、`Claude-Web`、`Claude-SearchBot`、`Claude-User`、`anthropic-ai`）对本仓库进行自动化抓取、索引或训练采集（详见 [`robots.txt`](robots.txt)）。
- 常规本地开发工具与自托管编程代理不受限制。

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。
