# kagura-kernels

Clean-room MIT low-level inference primitives, SIMD micro-kernels, async slab I/O engines, and cache/KV scheduling libraries for sparse Mixture-of-Experts (MoE) and large language model workloads.

## Design Goals

- **100% original, MIT-licensed** standalone building blocks with zero proprietary dependencies.
- **Zero heap allocations on hot paths**, explicit workspace/arena ownership, and deterministic unit/sanitizer coverage (ASan/UBSan/TSan).
- **Cross-platform** (Linux GCC/Clang & Windows MSVC) with reproducible micro-benchmarks.

## Repository Layout

```text
kagura-kernels/
├── LICENSE                      # MIT License
├── README.md
└── libs/
    ├── avx-iq1s-moe/            # AVX2 / AVX-VNNI IQ1_S MoE micro-kernels + zero-copy ExpertView (v3)
    ├── avx-iq2xxs-moe/          # AVX2 / AVX-VNNI 66B IQ2_XXS MoE micro-kernels + ExpertView
    ├── avx-iq4xs-moe/           # AVX2 / AVX-VNNI 136B IQ4_XS MoE micro-kernels + ExpertView
    ├── avx-q4k-moe/             # AVX2 / AVX-VNNI 144B Q4_K MoE micro-kernels + ExpertView
    ├── avx-q6k-lmhead/          # AVX2 / AVX-VNNI 210B Q6_K LM Head GEMV + streaming Top-K
    ├── avx-q80-gemv/            # AVX2 / AVX-VNNI 34B Q8_0 tiled small-batch GEMV (M=1..16)
    ├── simd-q8-quant/           # AVX2 / AVX-VNNI FP32/BF16 -> Q8_1 block quant + fused SwiGLU
    ├── simd-dot-bf16-f16/       # AVX2 / FMA / F16C BF16/FP16 dot, GEMV, Softmax & LogSumExp
    ├── simd-rmsnorm-rope/       # AVX2 / FMA fused RMSNorm + NeoX/GPT-J/YaRN RoPE
    ├── moe-route-topk-simd/     # AVX2 softmax & grouped-sigmoid top-k MoE router
    ├── kv-fp8-e4m3-pack/        # AVX2 OCP FP8 E4M3fn KV block pack/unpack & direct dot
    ├── kv-block-compactor/      # Paged KV fragmentation analyzer & cycle-breaking CoW compactor
    ├── spec-kv-radix-tree/      # Prefix KV radix tree with speculative decode rollback transactions
    ├── gguf-zero-copy-index/    # Zero-copy GGUF v3 tensor index & 4 KiB sector-aligned span planner
    ├── safetensors-zero-copy/   # Zero-copy SafeTensors parser, overlap verifier & 4 KiB read planner
    ├── bpe-fast-trie/           # Double-Array Trie byte-level BPE encoder & streaming UTF-8 decoder
    ├── sampler-warp-cpu/        # Zero-alloc deterministic CPU sampler (top-k/p, min-p, DRY, XTC, Philox)
    ├── structured-json-dfa/     # Zero-alloc JSON Schema DFA & trie-pruned token bitmask generator
    ├── ring-arena-allocator/    # Aligned FrameArena, RingScratch & generational SlabPool
    ├── win-shm-ring-ipc/        # Cross-platform POSIX/Win32 lock-free SPSC shared-memory ring IPC
    ├── lockfree-spsc-telemetry/ # Lock-free SPSC telemetry ring + fixed-memory HDR latency histogram
    ├── async-prefetch-scheduler/# MoE layer-ahead prefetch predictor & I/O-compute overlap simulator
    ├── win-iocp-slab-bench/     # Cross-platform async Direct-IO / Win32 IOCP random slab reader & bench
    └── moe-tier-cache-sim/      # Multi-tier MoE expert cache policy & prefetch simulator
```

> Modules under `libs/` are added incrementally as each standalone library passes unit, sanitizer, and hardware benchmarks.

## Verified Hardware Highlights

### `libs/avx-iq1s-moe` (`H=7168, I=1536, top_k=8`, `6.45 MB/expert`, `cold-4`)

Measured on Intel Core Ultra 7 265K (20C/20T, native AVX-VNNI, DDR5-5600, Windows MSVC 19.44):

| Batch `M` | Threads | Path | `ms / expert` | Total (`ms`) | Effective BW (`GB/s`) | Min Cosine |
| :-: | :-: | :--- | ---: | ---: | ---: | ---: |
| `1` | `20` | Native AVX-VNNI | **`0.238`** (`0.233` warm) | `1.90` | **`27.1`** (`27.7` warm) | `0.999997` |
| `4` | `20` | Native AVX-VNNI | **`0.127`** (`0.126` warm) | `4.06` | **`50.9`** (`51.2` warm) | `0.999997` |
| `5` | `20` | Native AVX-VNNI | **`0.117`** | **`4.68`** | **`55.1`** | `0.999997` |
| `5` | `20` | AVX2+FMA | `0.171` | `6.84` | `37.7` | `1.000000` |

### `libs/win-iocp-slab-bench` (Win32 IOCP `FILE_FLAG_NO_BUFFERING`, `6.6 MiB` random slabs)

Measured on Windows 11 + MSVC 19.44, PCIe 5.0 x4 NVMe SSD (`2 GiB` dataset, 100% byte-verified):

| Batch | QD | Sub-Split | Throughput (`GB/s`) | Batch `p50 / p95 / p99` (`ms`) | 1-Layer Prefetch Wait (`1.5 ms` compute) | Hidden % |
| :-: | :-: | :-: | ---: | :---: | ---: | ---: |
| `1` | `1` | `1` | `6.87` | `0.854 / 1.973 / 2.069` | `0.023 ms` | `80.5%` |
| `1` | `2` | `2` | **`7.74`** | `0.878 / 0.991 / 1.188` | `0.040 ms` | `77.9%` |
| `2` | `4` | `1` | **`8.44`** | `1.572 / 2.355 / 2.519` | **`0.008 ms`** | **`80.8%`** |
| `4` | `8` | `1` | **`9.32`** | `2.963 / 3.066 / 3.066` | `1.138 ms` | `45.9%` |

### `libs/moe-tier-cache-sim` (5 Policies × Budget Optimizer × Markov Prefetch, 80-Config Matrix)

Verified bit-exact across Linux GCC 13.3, Clang 18.1, and Windows MSVC 19.44 (`5/5` CTest incl. 204,800-batch fuzz & 0-allocation hot-path audit):

| Workload (`40L × 256E`, `M=3`, `top_k=8`) | Best Config | T0 / T1 / T2 % | Model `ms / rnd` | Speedup vs Uniform LRU |
| :--- | :--- | :---: | ---: | ---: |
| `Zipf` | `W-TinyLFU` + Uniform + Prefetch | `60.8 / 33.6 / 5.7` | **`138.746`** | **`1.226×`** |
| `Shift` | `ARC` + Uniform + No Prefetch | `53.5 / 39.9 / 6.6` | **`171.392`** | **`1.041×`** |
| `Prefill-Decode` | `W-TinyLFU` + Uniform + Prefetch | `56.4 / 35.2 / 8.4` | **`114.881`** | **`1.127×`** |
| `Heterogeneous` | `W-TinyLFU` + Optimized + Prefetch | `59.7 / 35.3 / 4.9` | **`131.365`** | **`1.287×`** |

Hot-path CPU micro-benchmark on Intel Core Ultra 7 265K (MSVC 19.44 Release, `131,072` batches): `LRU` **`436 ns/batch`** (`22.8 ns/expert`), `ARC` **`536 ns/batch`**, `PinnedHot+ARC` **`571 ns/batch`**, `W-TinyLFU` **`991 ns/batch`** (`0` heap allocations).

## AI Crawler & Training Policy

- Automated crawling, indexing, or training ingestion by Anthropic / Claude external crawlers (`ClaudeBot`, `Claude-Web`, `Claude-SearchBot`, `Claude-User`, `anthropic-ai`) is explicitly disallowed (see [robots.txt](robots.txt)).
- Standard local developer tools and self-hosted coding agents remain unrestricted.

## License

Licensed under the [MIT License](LICENSE).
