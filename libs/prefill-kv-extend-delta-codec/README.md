# prefill-kv-extend-delta-codec

A standalone, MIT-licensed C++20 library for finding exactly which tokens of a conversation can reuse a KV cache. It owns token IDs and anchors. The caller manages the KV tensors and selects a history for the same model, tokenizer and session.

## Use

Link the CMake target `kvextend::kvextend`. Pass the complete next prompt to `match` to inspect a turn or `extend` to commit it.

```cpp
#include <kvextend/codec.hpp>
#include <array>
#include <cassert>

int main() {
    using namespace kvextend;
    const std::array<Token, 6> old{10, 11, 12, 13, 14, 15};
    const std::array<Token, 7> request{10, 11, 12, 13, 90, 15, 16};
    Checkpoint base{42, Prefix(old, {3, 2})};
    const auto diff = base.prefix.match(request);
    assert(diff.kind == ReuseKind::MidEditFork && diff.reused_tokens == 4);
    assert(diff.invalidated.begin == 1 && diff.invalidated.end == 2);

    auto next = base;
    next.prefix.extend(request);
    next.metadata = {1, 2};
    const auto frame = encode(next, &base);
    const auto loaded = decode(frame, &base);
    assert(loaded.delta_tokens().size() == 3);
}
```

Both `match` overloads run in O(N) time with O(1) scratch space and no heap allocations. The delta span borrows the request. The span from `extend` borrows the updated history. Keep each owner alive and unchanged while using its views.

The first unequal token or the end of the shorter input gives `k = reused_tokens = divergence_index()`. The exact suffix is `request[k..N)`. Apply the first matching row below.

| Condition | Kind | Invalidated old blocks |
|---|---|---|
| Identical, including two empty inputs | `ExactHit` | Empty |
| k = 0 | `ColdMiss` | All |
| k equals the old length | `PureExtend` | Empty |
| Other edit or truncation | `MidEditFork` | [floor(k / B), old_blocks) |

A truncation has an empty delta. When an edit splits a block, preserve its first `k % B` tokens if the cache supports partial blocks.

## Anchors and KVD1

Each block of B tokens has a 64-bit fast hash, including a partial last block. Every M full blocks, the library records FIPS 180-4 SHA-256 of **all** preceding tokens through that boundary. Tokens are unsigned 32-bit little-endian values. Defaults are B = 128 and M = 8. A pure extension continues the SHA stream and updates only new or partial blocks. Forks rebuild the index.

Given another `Prefix` with the same layout, matching compares checkpoints and then block hashes. Raw requests and other layouts use the cached block width. The matcher verifies every proposed prefix against retained token IDs, so even simultaneous hash collisions cannot produce false reuse.

Omit the base argument to both codec functions for a standalone snapshot. A delta requires a base with the same session ID, layout and token digest. Metadata is an opaque replacement byte sequence. For 32,768 existing tokens plus 64 new ones at the default layout, a delta occupies 3,440 bytes and a snapshot occupies 134,480 bytes with empty metadata.

KVD1 uses little-endian integers with no padding. The version is in the magic. Fields appear in this order.

| Field | Representation |
|---|---|
| Magic, flags, session ID | `KVD1`, u32 (0 snapshot, 1 delta), u64 |
| B, M, total N, reused k, metadata length | Five u32 values, k = 0 for snapshots |
| Token digests | 32 bytes for the current history, then 32 for the base if delta |
| Block table | ceil(N / B) u64 values |
| Prefix checkpoints | floor(N / B / M) SHA-256 digests of 32 bytes each |
| Suffix and metadata | N − k u32 token IDs, then metadata bytes |
| Trailer | u32 CRC32C over all prior bytes |

Decoding checks the CRC, dimensions and exact frame size before allocating token storage. It reconstructs the history and verifies the longest prefix for deltas, both anchor levels and the complete token digest. Malformed frames throw `std::invalid_argument`. CRC32C detects accidental corruption. Use authenticated storage or transport when an attacker could replace a frame.

## Build and verify

CMake 3.20+ and a C++20 compiler suffice. The commands use the workspace's build-slot wrapper. Outside this workspace omit `oss-build-slot`. For multi-configuration builds use `--config Release` and `ctest -C Release`. The sanitizer option targets GCC and Clang.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DKVEXTEND_SANITIZE=ON -DKVEXTEND_BENCHMARK=OFF
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
./build-rel/kv_extend_bench
```

Eight tests cover hash vectors, incremental anchors, matching, boundaries, 24,000 deterministic randomized turns, wire parity, corruption and allocation counts.

## Release benchmark

The benchmark builds histories in 1,024-token turns and compares a 64-token append. It uses a fixed seed, default layout and the median of five warm batches. Throughput counts history tokens. Building includes copying tokens, allocation and both anchor levels. Indexed matching times only the comparison with an already indexed request.

Measured on Linux x86-64, Ryzen 7 5800X, GCC 13.3.0, single thread. Each cell reports **Mtokens/s** and **µs/request**, in that order.

| History tokens | Build anchors | Raw match | Indexed match |
|---:|---:|---:|---:|
| 32,768 | 78.77 / 416.00 | 1,083.78 / 30.23 | 15,587.39 / 2.10 |
| 65,536 | 78.22 / 837.82 | 1,066.91 / 61.43 | 13,438.23 / 4.88 |
| 131,072 | 78.16 / 1,677.00 | 1,065.60 / 123.00 | 13,001.15 / 10.08 |
