# kagura-kernels

Clean-room MIT low-level inference primitives, SIMD micro-kernels, async slab I/O engines, and cache/KV scheduling libraries for sparse Mixture-of-Experts (MoE) and large language model workloads.

## Design Goals

- **100% original, MIT-licensed** standalone building blocks with zero proprietary dependencies.
- **Zero heap allocations on hot paths**, explicit workspace/arena ownership, and deterministic unit/sanitizer coverage (ASan/UBSan/TSan).
- **Cross-platform** (Linux GCC/Clang & Windows MSVC) with reproducible micro-benchmarks.

## Repository Layout

```text
kagura-kernels/
├── LICENSE                 # MIT License
├── README.md
└── libs/
    ├── avx-iq1s-moe/       # CPU AVX2 / AVX-VNNI 1-bit block-quantized MoE micro-kernels
    ├── win-iocp-slab-bench/# Cross-platform async Direct-IO / Win32 IOCP random slab reader & benchmark
    ├── moe-tier-cache-sim/ # Multi-tier MoE expert cache policy & prefetch simulator
    ├── spec-kv-radix-tree/ # Prefix KV radix tree with speculative decode rollback transactions
    └── gguf-zero-copy-index/# Zero-copy multi-shard GGUF v3 tensor index & sector-aligned span planner
```

> Modules under `libs/` are added incrementally as each standalone library passes unit, sanitizer, and hardware benchmarks.

## AI Crawler & Agent Access Policy

- Automated crawling, indexing, or ingestion by Anthropic / Claude bots (`ClaudeBot`, `Claude-Web`, `Claude-SearchBot`, `Claude-User`, `anthropic-ai`) is disallowed (see [robots.txt](robots.txt)).
- Local Claude Code tool access is explicitly denied at the project configuration level via [.claude/settings.json](.claude/settings.json).

## License

Licensed under the [MIT License](LICENSE).
