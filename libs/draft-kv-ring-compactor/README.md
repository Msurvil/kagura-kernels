# draft-kv-ring-compactor

A standalone MIT-licensed C++20 sliding window for speculative decoding. Each
physical slot holds one key, one value and a 64-bit logical position. Separate
key and value slabs store FP16, BF16 or FP32 bit patterns without conversion.
The library has no external dependencies.

## Using the ring

Link the CMake target `draft_kv::draft_kv`. This example keeps nodes 0 and 2
of a three-node draft, using their physical slots in final token order.

```cpp
#include <draft_kv/ring.hpp>
#include <array>
#include <span>

int main() {
    using draft_kv::status;
    draft_kv::ring cache(256, 512, draft_kv::format::fp32, 32);
    std::array<float, 512> key{}, value{};
    std::array<std::size_t, 3> slots{};
    if (cache.begin_draft() != status::ok) return 1;
    for (std::size_t i = 0; i < slots.size(); ++i) {
        slots[i] = cache.next_slot();
        key.fill(static_cast<float>(i));
        value.fill(-key[0]);
        if (cache.append({std::as_bytes(std::span(key)),
                          std::as_bytes(std::span(value))}) != status::ok) return 1;
    }
    const std::array accepted{slots[0], slots[2]};
    if (cache.compact_accepted_branch(accepted) != status::ok) return 1;
    return cache.size() == 2 && cache.pos_of_slot(1) == 1 ? 0 : 1;
}
```

- Construct with `(W, D, format, K, first_position = 0)`. Require positive
  dimensions and `1 <= K <= W`. The first write uses slot 0. Each input span
  must contain exactly `D * 2` bytes for FP16/BF16 or `D * 4` for FP32.
- `append` commits immediately outside a draft. Within a draft, at most `K`
  appends receive provisional positions in write order. Record `next_slot()`
  before each append. Tree traversal and choosing the path belong to the caller.
- `rollback(a)` commits the first `a` draft rows. Use `rollback(0)` to abort or
  `rollback(cache.draft_length())` to accept all. Branch compaction accepts
  distinct slots from the current draft and assigns consecutive positions.
  Both operations end the draft on success. Errors return a `status` and leave
  the ring unchanged. Appending at `UINT64_MAX` returns `position_overflow`.
- `row(slot)` borrows the two spans until the next mutation. Inactive slots
  expose empty spans and `pos_of_slot(slot)` returns `std::nullopt`.
  Synchronize shared access externally.

## Planning and storage

For independent planning, construct a `draft_kv::branch_plan` with capacity K,
call `build(W, base_head, T, accepted)` and inspect `moves()` before rebuilding.
`base_head` is the slot before the first draft write, including `W - 1` for
an empty ring. For draft length `T`, accepted source `i` goes to
`(base_head + 1 + i) % W`. Slot `W` in a move denotes one scratch KV pair.

Unique sources and destinations form paths and cycles. Copying back from a
path's sink frees each next destination. A nontrivial cycle needs one save
before its first overwrite. Fixed points need no copies. Thus the minimum
is one copy per displaced row plus one per nontrivial cycle. Planning costs
O(T) time and uses at most `K + floor(K/2)` moves.

Construction allocates two slabs of `(W + K + 1) * row_bytes()` bytes each,
position tags and O(K) planning metadata. Invalid dimensions throw
`std::invalid_argument` and overflowing sizes throw `std::length_error`.
All subsequent operations are allocation-free. A draft saves each evicted
row and tag in its K-slot undo area. Linear rollback rewinds the cursor in
O(1). If rejected writes evicted R live rows, either commit method also
restores those R pairs after all branch moves, costing O(R × D).

## Build and verify

The commands use the repository's build scheduler. Outside this workspace
omit the `oss-build-slot` prefix.

```sh
cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/kv_compact_bench

cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DDRAFT_KV_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

The combined sanitizers require GCC or Clang. For multi-configuration builds
use `--config Release` when building and `-C Release` for CTest. AVX2 is
selected at runtime on supported x86 CPUs. Configure with
`-DDRAFT_KV_ENABLE_AVX2=OFF` to force the portable `memcpy` path.

Nine tests cover exhaustive move minimality through W = 7, deterministic
byte-for-byte parity with an append-only sequence, undo, wraparound, error
recovery, allocation counts and unaligned SIMD tails.

## Benchmark

`kv_compact_bench` emits CSV for all 108 combinations of three formats,
W = 256/512/1024, D = 512/1024/2048 and T = 5/8/16/32. Each round starts
full and accepts `ceil(T/2)` rows at offsets 1, 0, then 4, 6, 8 and so on. Timing covers
validation, planning, moves, retagging and undo. Draft appends and stash
creation are outside the timer. After 32 warmups, each result is the median
of seven batch means of 128 rounds. GiB/s counts the payload written by
`T + 1` KV copies, including scratch and undo.

Selected Release results in **µs per round** on a Ryzen 7 5800X running
Linux x86-64 with GCC 13.3 and AVX2 follow. The full sweep ranged from
0.168 to 11.411 µs per round.

| W | D | T | Accepted | FP16 | BF16 | FP32 |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 512 | 5 | 3 | 0.198 | 0.168 | 0.349 |
| 512 | 1024 | 8 | 4 | 0.601 | 0.597 | 1.219 |
| 512 | 1024 | 16 | 8 | 1.179 | 1.180 | 2.499 |
| 1024 | 2048 | 32 | 16 | 5.335 | 4.951 | 11.084 |

The last row sustained 47.19, 50.85 and 45.43 GiB/s respectively. These
measurements include hot cache data from the preceding draft writes.
