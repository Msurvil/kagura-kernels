<div align="center">

<img src="assets/banner-v2.jpg" alt="kagura-kernels — 零依赖 MIT 协议 C++20 与 CUDA 大模型推理底层原语库" width="100%" />

<br />

### 面向高吞吐大模型（LLM）与稀疏混合专家（MoE）推理的零依赖 MIT 协议 C++20 & CUDA 底层组件库

**简体中文** · **[English](README.en.md)** · **[全量 374 库目录](CATALOG.md)**

[![Curated](https://img.shields.io/badge/核心精选-20%20旗舰原语-FF6B6B?style=flat-square)](#精选-20-个核心生产组件)
[![Archive](https://img.shields.io/badge/全量归档-374%20独立库-7B61FF?style=flat-square)](CATALOG.md)
[![C++20](https://img.shields.io/badge/C%2B%2B20-346%20纯%20CPU-4285F4?style=flat-square)](CATALOG.md)
[![CUDA](https://img.shields.io/badge/CUDA%20sm__86-28%20GPU-00D4FF?style=flat-square)](CATALOG.md)
[![Verified](https://img.shields.io/badge/跨平台实测-Linux%20GCC%2FClang%20%2B%20Win%20MSVC%2019.44-2EA043?style=flat-square)](#验证标准)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B?style=flat-square)](LICENSE)

[精选 20 原语](#精选-20-个核心生产组件) · [架构分层](#架构分层) · [实机性能亮点](#实机性能亮点) · [快速开始](#快速开始) · [全量 374 目录](CATALOG.md) · [验证标准](#验证标准)

</div>

---

## 为什么做 `kagura-kernels`？

大多数推理引擎把最核心的量化解码器、KV 压缩器、NVMe 直读管线与约束解码自动机死死锁在庞大的单体工程里。**`kagura-kernels`** 将整套推理与训练底层拆解为自包含、零外部运行时依赖的 MIT 协议 C++20 / CUDA 独立库——每个子目录都自带独立 `CMakeLists.txt`、确定性单元测试与可复现微基准。

> **仓库精炼说明**：本仓库已于 `v1-374-archive` 完成 **374 个独立组件库** 的全量快照沉淀。为了便于阅读与直接复用，首页聚焦展示最值得优先引入的 **20 个生产级核心组件**；全部 374 个库的分类索引完整保留在 **[`CATALOG.md`](CATALOG.md)**。

- **热路径零堆分配（Zero-Alloc）** — 全线显式 Workspace / Arena 所有权，热循环内不触发动态内存分配。
- **跨平台原生高速** — 均在 **Linux（GCC / Clang + ASan / UBSan / TSan）** 与 **Windows 11（MSVC 19.44 + CUDA `sm_86`）** 实编实测。
- **严格数学/规范验真** — 量化微内核、KV 编解码、投机验证与文法位掩码均对标独立标量 / FP64 或暴力枚举参考实现。
- **即插即用** — 直接拷贝或 `add_subdirectory()` 引入 [`libs/`](libs/) 下任意单个组件，无需绑定重型框架。

---

## 精选 20 个核心生产组件

以下 **20 个组件** 是从 374 个原语中筛出的最硬核、实战复用价值最高的核心模块：

| 方向 | 精选组件 | 核心能力与亮点 |
| :--- | :--- | :--- |
| **CPU 量化 MoE & AVX-VNNI（6）** | [`avx-iq1s-moe`](libs/avx-iq1s-moe) · [`avx-iq2s-moe`](libs/avx-iq2s-moe) · [`avx-iq2xs-moe`](libs/avx-iq2xs-moe) · [`avx-iq2xxs-moe`](libs/avx-iq2xxs-moe) · [`avx-q4k-moe`](libs/avx-q4k-moe) · [`vnni-kquant-m5-batch-gemv`](libs/vnni-kquant-m5-batch-gemv) | 原生 AVX2 / AVX-VNNI 零栈溢出量化 GEMV，265K DDR5 实测达 **`55.1 GB/s`** / **`84.27 GMAC/s`（`42.15×` vs 标量）** |
| **CUDA `sm_86` 推理核（4）** | [`sm86-iq1s-iq2xxs-fused-swiglu-cta`](libs/sm86-iq1s-iq2xxs-fused-swiglu-cta) · [`sm86-mla-absorb-fp8kv-decode`](libs/sm86-mla-absorb-fp8kv-decode) · [`sm86-router-gemv-topk-peek-fused`](libs/sm86-router-gemv-topk-peek-fused) · [`sparse-indexer-topk-simd-cuda`](libs/sparse-indexer-topk-simd-cuda) | Ampere `sm_86` 零溢出融合 SwiGLU MoE、吸收式 FP8 MLA 解码、融合路由 + 门铃与长上下文 Top-K 稀疏索引器 |
| **格式、分词与流式服务（4）** | [`gguf-zero-copy-index`](libs/gguf-zero-copy-index) · [`safetensors-zero-copy`](libs/safetensors-zero-copy) · [`bpe-fast-trie`](libs/bpe-fast-trie) · [`serve-http11-sse-zero-copy`](libs/serve-http11-sse-zero-copy) | 零拷贝 GGUF v3 / Safetensors 容器索引、高速前缀树 BPE 分词与零分配 HTTP/1.1 + SSE 流式帧解析 |
| **Win32 NVMe 直读与分组（4）** | [`win-iocp-slab-bench`](libs/win-iocp-slab-bench) · [`win-iocp-split-reap-queue`](libs/win-iocp-split-reap-queue) · [`win-iocp-cancel-drain-safe`](libs/win-iocp-cancel-drain-safe) · [`prefill-layer-major-grouper`](libs/prefill-layer-major-grouper) | `FILE_FLAG_NO_BUFFERING` 双通道 IOCP 直读（Gen5 NVMe **`9.32 GB/s`**）、安全取消排空与按层专家分组器 |
| **黄金精度评测门禁（2）** | [`eval-logit-snapshot-codec`](libs/eval-logit-snapshot-codec) · [`eval-ppl-kld-gate-harness`](libs/eval-ppl-kld-gate-harness) | 带 CRC 校验的全词表 Logit 快照编解码与 FP64 精确 PPL / KL 散度回归门禁 |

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

Windows 11 + MSVC 19.44，PCIe 5.0 x4 NVMe（`FILE_FLAG_NO_BUFFERING`，`6.6 MiB` 随机分片，`2 GiB` 数据集，100% 字节校验）：

| Batch | QD | 子切分 | 实测吞吐 (`GB/s`) | 批次延迟 `p50 / p95 / p99` (`ms`) | 单层预取暴露等待（`1.5 ms` 计算） | 掩盖率 |
| :-: | :-: | :-: | ---: | :---: | ---: | ---: |
| `1` | `1` | `1` | `6.87` | `0.854 / 1.973 / 2.069` | `0.023 ms` | `80.5%` |
| `1` | `2` | `2` | **`7.74`** | `0.878 / 0.991 / 1.188` | `0.040 ms` | `77.9%` |
| `2` | `4` | `1` | **`8.44`** | `1.572 / 2.355 / 2.519` | **`0.008 ms`** | **`80.8%`** |
| `4` | `8` | `1` | **`9.32`** | `2.963 / 3.066 / 3.066` | `1.138 ms` | `45.9%` |

### 3. 稀疏 MoE 分层缓存仿真器（[`moe-tier-cache-sim`](libs/moe-tier-cache-sim)）

Linux GCC 13.3、Clang 18.1 与 Windows MSVC 19.44 三平台逐位一致（`5/5` CTest，含 `204,800` 批次模糊测试与热路径 0 分配审计）：

| 负载模式（`40L × 256E`, `M=3`, `top_k=8`） | 最优策略组合 | T0 / T1 / T2 命中率 % | 模型耗时 `ms / rnd` | 相对均匀 LRU 提速 |
| :--- | :--- | :---: | ---: | ---: |
| `Zipf` | `W-TinyLFU` + 均匀分配 + 预取 | `60.8 / 33.6 / 5.7` | **`138.746`** | **`1.226×`** |
| `Shift` | `ARC` + 均匀分配 + 无预取 | `53.5 / 39.9 / 6.6` | **`171.392`** | **`1.041×`** |
| `Prefill-Decode` | `W-TinyLFU` + 均匀分配 + 预取 | `56.4 / 35.2 / 8.4` | **`114.881`** | **`1.127×`** |
| `Heterogeneous` | `W-TinyLFU` + 预算优化 + 预取 | `59.7 / 35.3 / 4.9` | **`131.365`** | **`1.287×`** |

> 热路径微基准（`131,072` 批次，Core Ultra 7 265K，MSVC 19.44 Release）：`LRU` **`436 ns/批`**（`22.8 ns/专家`）、`ARC` **`536 ns/批`**、`PinnedHot+ARC` **`571 ns/批`**、`W-TinyLFU` **`991 ns/批`** — **全程 0 堆分配**。

---

## 快速开始

[`libs/`](libs/) 下每一个组件均可使用 CMake 独立构建与测试（C++20，无需第三方包管理器）：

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

## 领域总览与全量目录（374 库）

全部 `374` 个独立库按领域分布如下；点击 **[`CATALOG.md`](CATALOG.md)** 展开浏览全部 374 个组件直达链接：

| 领域分类 | 总数 | 精选 | 核心覆盖能力 |
| :--- | :-: | :-: | :--- |
| **CPU 量化 MoE、GEMV 与 AVX-VNNI 微内核** | `46` | `6` | IQ1_S / IQ2 / IQ3 / IQ4 / Q2_K–Q8_0 / MXFP4 / FP8 / BF16 微内核 |
| **CUDA `sm_86`、WDDM 与 GPU 微内核** | `27` | `4` | Ampere 融合 MMA/DP4A、MLA 解码、mHC 归一化、Graph 分段与 WDDM 护栏 |
| **量化编码、校准与混精格式工具** | `37` | `2` | 流式 Safetensors / GGUF v3 编解码、Hadamard / imatrix 校准与混精规划 |
| **KV 缓存、Radix 前缀树与长上下文预填充** | `35` | `1` | FP8 / K8V4 / INT4 KV 打包、分页块表、Radix 前缀树与磁盘检查点 |
| **投机解码、树形验证与草稿运行时** | `35` | — | EAGLE / Medusa 树构建、无偏拒绝采样、KV 树紧缩与 Token Healing |
| **异步直读存储 I/O（IOCP / IoRing）与编解码** | `29` | `3` | 双通道 Win32 IOCP / IoRing 直读、LZ4 / Zstd / Varint 与零拷贝解析 |
| **大小核调度、内存池、分层缓存与无锁并发** | `53` | — | P/E 异构核窃取池、WAITPKG、W-TinyLFU / ARC、无锁队列与 Arena |
| **服务网关、分词器、文法与约束解码** | `30` | `2` | 零分配 HTTP / SSE 路由、BPE / Unigram 分词与 JSON-Schema / GBNF 位掩码 |
| **SIMD 数学、MLA / RoPE 注意力与评测遥测** | `30` | `2` | 吸收式 MLA、Flash-Decode、YaRN RoPE、视觉预处理与 FP64 KLD 评测 |
| **后训练、蒸馏、LoRA 与轨迹数据清洗** | `34` | — | 24G QLoRA / DoRA / KLD 蒸馏、Muon / 8-bit AdamW 与 MinHash 去重打包 |
| **计算图 IR、算子融合与内存规划** | `18` | — | SSA IR、生命周期内存分配、Epilogue 融合与流屏障最小化 |

---

## 验证标准

- **Linux Release + 消毒器**：GCC / Clang C++20 Release 编译 + ASan / UBSan（并发组件追加 TSan）。
- **Windows 原生构建**：MSVC 19.44 Release（`/W4 /utf-8 /DNOMINMAX`）编译与 CTest；`sm_86` CUDA 核验零寄存器溢出（`lmem = 0`）。
- **数值与性能审计**：SIMD 与 GPU 内核对照独立标量 / FP64 参考校验精度。

---

## AI 爬虫与训练抓取声明

- 明确禁止 Anthropic / Claude 外部爬虫（`ClaudeBot`、`Claude-Web`、`Claude-SearchBot`、`Claude-User`、`anthropic-ai`）对本仓库进行自动化抓取、索引或训练采集（详见 [`robots.txt`](robots.txt)）。
- 常规本地开发工具与自托管编程代理不受限制。

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。
