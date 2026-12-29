# gguf-dual-file-expert-index

An MIT-licensed C++20 static library for indexing two GGUF v3 MoE weight sets
and planning 4 KiB reads. It uses only the standard library. The caller owns
file mapping, I/O, and scatter destinations.

## Use

Add this directory with `add_subdirectory` and link `gguf_dual::gguf_dual`.
Pass a byte span covering each complete file, including its GGUF header.

```cpp
#include <gguf_dual/index.hpp>

bool example(gguf_dual::Bytes core, gguf_dual::Bytes tier) {
    using namespace gguf_dual;
    DualExpertIndex index;
    if (auto error = index.build(core, tier))
        return false; // Inspect error.code, detail, source, layer, expert, etc.

    const auto* entry = index.lookup(0, 0);
    if (!entry || !entry->core.gate.byte_len)
        return false;

    std::array requests{Request{0, 0, PrecisionChoice::Core},
                        Request{0, 0, PrecisionChoice::Tier}};
    std::array<ReadSegment, 6> scratch{}, reads{};
    std::array<Scatter, 6> parts{};
    auto plan = plan_reads(index, requests, scratch, reads, parts,
                           {.max_gap_bytes = 4096});
    return plan.ok(); // Consume reads[0..segment_count) and parts[0..scatter_count).
}
```

Single files use handle IDs 0 and 1. For shards, pass two spans of
`FileView{file_handle_id, bytes}` with globally unique IDs. Shard IDs come
from `split.no` or input order within each set. The sets can use different
shard counts, layouts, alignments, and tensor order.

Build borrows strings, skips payloads, and retains only numbers. Input spans
may expire after the call. A failed build preserves the previous index.
`TopologyError` carries a static reason, source, location, and expected/actual
values where available. Unavailable IDs use `unknown_id`. Lookup returns
`nullptr` outside the table. Valid entries are contiguous at
`layer * num_experts + expert`. Read-only operations can run concurrently with
separate planning buffers. Rebuilding invalidates entry pointers on success.

## Validation

- Both byte orders, all standard metadata types, nested arrays up to depth 64,
  and per-file `general.alignment` (default 32, power of two at least 8).
- Packed `blk.L.ffn_gate_exps.weight`, `ffn_up_exps`, `ffn_down_exps`, and
  individual `blk.L.ffn_gate.E.weight` with matching up and down names.
  GGUF stores dimensions fastest first as `[in, out, experts]` or `[in, out]`.
  Fused `ffn_gate_up` uses consecutive gate then up rows **within each expert**.
- Every layer and expert from zero must have exactly one gate, up, and down.
  Tensor-derived dimensions must agree with each other and with declared
  `block_count`, `expert_count`, `embedding_length`, and
  `expert_feed_forward_length` (fallback to scalar `feed_forward_length`).
- Each corresponding tier matrix must use a distinct GGML type and fewer
  encoded bytes than core. This measures storage density. Supported block
  layouts include IQ1_S, IQ2_XXS, Q4_K, and MXFP4. See [the type table](src/format.hpp).
  Unknown types, partial row blocks, overlapping tensors, and out-of-file
  ranges fail validation, including in unrelated tensors.

## Planning

Lookup and planning allocate no heap memory. Supply disjoint buffers with
three scratch slots per request. Reads are sorted by handle and offset.
Overlapping or adjacent sectors merge. `max_gap_bytes` allows bridging whole
unused sectors when the next run fits in the current read. `max_io_bytes`
rounds down to a multiple of 4096 and must allow at least one sector.

Without a cap, three reads and three scatter slots per request suffice.
With a cap, large projections can span multiple reads. On a capacity error,
resize the indicated output to `segment_count` or `scatter_count` and retry.
Consume outputs only on success. In request and projection order, copy
`byte_len` bytes from read `segment_idx` at `sub_offset` to the destination
identified by `request_idx`, `projection`, and `projection_offset`.

Use suitably aligned I/O buffers. The last aligned read may extend beyond
EOF on an unpadded file. Check that a short read covers every referenced
byte before scattering. No descriptor refers to padding beyond EOF.

## Build and verify

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_dual_gguf

cmake -S . -B build-sanitize -DCMAKE_CXX_COMPILER=clang++-18 -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS_DEBUG="-O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all"
cmake --build build-sanitize -j1
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-sanitize -j1 --output-on-failure
```

The benchmark reports medians over nine runs on packed Q8_0 and MXFP4
fixtures with 40 layers, 256 experts, and 64 × 64 matrices. It times index
construction, lookup, and planning batches of 32. Fixture generation and disk
I/O are excluded.
