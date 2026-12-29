# kagura-kernels

Clean-room MIT low-level inference primitives, SIMD micro-kernels, async slab I/O engines, and cache/KV scheduling libraries for sparse Mixture-of-Experts (MoE) and large language model workloads.

## Design Goals

- **100% original, MIT-licensed** standalone building blocks with zero proprietary dependencies.
- **Zero heap allocations on hot paths**, explicit workspace/arena ownership, and deterministic unit/sanitizer coverage (ASan/UBSan/TSan).
- **Cross-platform** (Linux GCC/Clang & Windows MSVC) with reproducible micro-benchmarks.

## Library Catalog (194 Standalone MIT C++20 / CUDA Libraries)

Every library under `libs/` is self-contained, zero-dependency C++20 (plus optional `sm_86` CUDA where applicable), verified on Linux (GCC/Clang + ASan/UBSan) and Windows (MSVC 19.44 / CUDA 13.0 Release + CTest):

- **Quantized MoE & GEMV/GEMM Microkernels (CPU & CUDA) (48)**: `avx-iq1s-moe`, `iq1s-static-lut-vnni`, `iq1s-2row-m5-vnni-micro`, `avx-iq1m-moe`, `avx-iq2xxs-moe`, `iq2xxs-2row-m5-vnni-micro`, `avx-iq2xs-moe`, `avx-iq2s-moe`, `iq2s-iq3xxs-vnni-micro`, `avx-iq3xxs-moe`, `avx-iq3s-moe`, `avx-iq4xs-moe`, `avx-iq4nl-gemv`, `avx-q2k-moe`, `avx-q3k-moe`, `avx-q4k-moe`, `avx-q5k-moe`, `avx-q6k-lmhead`, `avx-q8k-gemv`, `avx-q80-gemv`, `avx-q50-q40-gemv`, `avx-q41-q51-gemv`, `avx-tq1-ternary-gemv`, `avx-mxfp4-gemv`, `mxfp4-e2m1-avx-vnni-gemv`, `avx-nvfp4-gemv`, `avx-fp8-gemv`, `avx-bf16-gemm-tile`, `sm86-dual-format-moe-cta`, `sm86-iq1s-iq2xxs-fused-swiglu-cta`, `sm86-dual-format-lora-fuse`, `sm86-mxfp4-e2m1-dequant-mma`, `sm86-mxfp8-e4m3-gemv-mma`, `sm86-mxfp8-block32-decode-gemv`, `multi-precision-ram-expert-pool`, `sm86-mxfp8-qkv-fused-gemv`, `sm86-mxfp8-wo-grouped-gemv`, `sm86-mxfp8-shared-swiglu-cta`, `sm86-q80-dp4a-m5-verify-gemv`, `sm86-mxfp4-iq1s-dual-moe-cta`, `sm86-mxfp4-iq2xxs-dual-moe-cta`, `sm86-table-wkv-mxfp8-proj`, `sm86-lora-mxfp8-runtime-add`, `vnni-mxfp4-2row-m5-fused`, `vnni-mxfp4-q8act-reuse-cache`, `vnni-iq2xxs-iq1s-mixed-batch`, `vnni-iq2s-iq3xxs-m5-unroll`, `vnni-q80-avx2-lmhead-offload`
- **SIMD Math, Activations, Norms, RoPE, Attention, SVD & Distillation (33)**: `simd-q8-quant`, `iq-quant-fused-act-q8-avx2`, `simd-dot-bf16-f16`, `simd-rmsnorm-rope`, `simd-gelu-silu-act`, `simd-layernorm-groupnorm`, `simd-hadamard-walsh`, `simd-alibi-pos-bias`, `simd-softmax-cross-entropy`, `top64-logit-kld-bench`, `kld-distill-topk-teacher-store`, `deterministic-fp-verify-harness`, `lora-svd-rank-allocator`, `abliteration-ortho-direction-lab`, `simd-sparse-24-gemv`, `simd-cosine-topk-search`, `sparse-csr-spmv-avx2`, `rope-yarn-longrope-cpu`, `flash-decode-cpu`, `mla-absorb-cpu`, `sm86-mla-absorb-fp8kv-decode`, `sm86-mhc-sinkhorn-fused-norm`, `sparse-indexer-topk-simd-cuda`, `ssm-conv1d-scan-simd`, `lora-rank-adapter-simd`, `tensor-transpose-simd`, `tensor-shape-broadcast`, `fp-deterministic-reduce`, `fixed-point-q15-dsp`, `online-kld-lora-micro-trainer`, `sm86-mhc-post-expand-add-fuse`, `vnni-bf16-f32-weighted-accum`, `vnni-table-mxfp8-row-dequant`
- **KV Cache, Routing, Offload, Prefetch & Speculative Decoding (36)**: `kv-fp8-e4m3-pack`, `kv-int4-group-pack`, `kv-k8v4-hybrid-pack`, `kv-quant-int8-per-token`, `kv-block-compactor`, `kv-fp8-vmm-paged-compactor`, `kv-sink-evictor`, `sliding-window-kv-ring`, `paged-attn-block-table`, `paged-kv-prefix-hash`, `spec-kv-radix-tree`, `kv-radix-prefix-cache-v2`, `spec-draft-verify-tree`, `spec-medusa-tree-builder`, `spec-tree-verify-kv-compact`, `spec-dspark-cpu-avx-vnni-batch`, `ngram-prompt-lookup`, `moe-route-topk-simd`, `sm86-router-gemv-topk-peek-fused`, `moe-load-balance-router`, `moe-tier-cache-sim`, `hobbit-trace-tier-sim`, `moe-kld-sensitivity-ranker`, `tier-arc-wtinylfu-hybrid-cache`, `async-prefetch-scheduler`, `markov-multi-tok-prefetch`, `moe-multi-layer-lookahead-markov`, `adaptive-makespan-splitter`, `t25-zero-copy-ram-router`, `engram-hash-prefetch-ring`, `gate-weight-mixed-precision-router`, `moe-chunked-verify-slot-planner`, `sm86-mla-fp8-kv-compress-pack`, `sm86-spec-verify-logit-diff`, `vnni-draft-4layer-cpu-fast`, `ddr5-t25-zero-copy-lease-pool`
- **Tokenization, Sampling & Constrained Decoding (11)**: `bpe-fast-trie`, `tokenizer-unigram-viterbi`, `utf8-unicode-normalizer`, `sampler-warp-cpu`, `topp-radix-select`, `beam-search-trie-cpu`, `structured-json-dfa`, `grammar-gbnf-compiler`, `toolcall-stream-parser`, `chat-template-renderer`, `chunked-prefill-mask`
- **Model Formats, Async I/O, Storage, Compression & Data Pipelines (25)**: `gguf-zero-copy-index`, `gguf-dual-file-expert-index`, `hobbit-mixed-gguf-repacker`, `safetensors-zero-copy`, `safetensors-mxfp4-to-gguf-streaming`, `mmap-weight-pager`, `win-iocp-slab-bench`, `win11-ioring-vs-iocp-expert-io`, `dual-lane-prio-io-queue`, `subblock-io-stream-pipeline`, `prompt-cache-lru-disk`, `wal-append-log-store`, `kv-nvme-async-checkpoint-store`, `jsonl-trajectory-dedup-pack`, `lz4-weight-block-codec`, `zstd-huffman-fse-lite`, `varint-bitpack-simd`, `crc32c-xxh3-checksum`, `json-dom-arena-fast`, `msgpack-zero-copy`, `vision-patch-preprocess`, `audio-mel-spectrogram`, `safetensors-official-base-extractor`, `win-iocp-ioring-dual-lane-nvme`, `reasoning-trace-sft-curator`
- **Serving Runtime, CUDA Graphs, Concurrency, Memory & Profiling (41)**: `cuda-graph-island-fuser`, `win-mapped-doorbell-adaptive-wait`, `dual-gpu-shm-activation-pipe`, `continuous-batch-scheduler`, `sse-openai-stream-framer`, `serve-concurrency-loadgen-cpp`, `http-router-zero-alloc`, `rate-limiter-token-bucket`, `timing-wheel-scheduler`, `consistent-hash-ring`, `win-shm-ring-ipc`, `mpmc-bounded-queue`, `lockfree-spsc-telemetry`, `benchmark-telemetry-ring-sink`, `numa-work-steal-pool`, `hybrid-pe-round-spin-pool`, `hybrid-pe-steal-scheduler-v2`, `ring-arena-allocator`, `numa-pinned-slab-pool`, `numa-hugepage-expert-arena`, `hazard-ptr-reclaimer`, `seqlock-rcu-config`, `adaptive-radix-trie`, `bloom-xor-filter-simd`, `quant-calibration-stats`, `weight-shard-planner`, `bench-stat-harness`, `wddm-graph-cache-lru-budget`, `wddm-stream-kick-batch-tuner`, `wddm-vram-headroom-guard`, `wddm-pinned-staging-ring-dma`, `sm86-reg-spill-l2-occupancy`, `adl-pe-core-affinity-guard`, `adl-waitpkg-tpause-calibrator`, `ddr5-pcie-bandwidth-arbiter`, `ddr5-hugepage-2m-expert-slab`, `ddr5-pin-budget-watchdog`, `adl-atomic-wait-park-pool`, `adl-task-steal-pe-weighted`, `ddr5-nt-store-promo-memcpy`, `adl-thermal-turbo-throttle-mon`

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
