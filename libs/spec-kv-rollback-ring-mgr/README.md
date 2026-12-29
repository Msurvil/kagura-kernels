# spec-kv-rollback-ring-mgr

A standalone, MIT-licensed C++20 library for speculative KV-cache updates. Each
sequence stores its full history in paged latent rows and its last `window_size`
rows in a circular buffer. Supply the compressed latent bytes and the window
bytes for each token. Both are copied verbatim, preserving all bit patterns.

## Example

Link the CMake target `spec_kv::spec_kv` and include `spec_kv/manager.hpp`.

```cpp
#include <spec_kv/manager.hpp>
#include <array>

int main() {
    using namespace spec_kv;
    Manager cache({.sequence_count = 1, .max_sequence_length = 4096,
                   .page_size = 16, .total_pages = 256, .window_size = 128,
                   .max_draft_count = 8, .latent_bytes = 512, .window_bytes = 256});

    auto tx = cache.begin_spec_verify(0, 2);
    if (!tx) return 1;  // tx.status() gives the reason.
    std::array<std::byte, 512> latent{};
    std::array<std::byte, 256> window{};
    for (unsigned i = 0; i < 3; ++i) {
        latent.fill(static_cast<std::byte>(i));
        window.fill(static_cast<std::byte>(i + 10));
        if (tx.append_tentative({latent, window}) != Status::ok) return 1;
    }
    if (tx.commit_accepted(1) != Status::ok) return 1;
    return cache.cursor(0)->seq_len == 2 ? 0 : 1;
}
```

## Transaction contract

- For `K` drafts, append exactly `K + 1` rows. `commit_accepted(a)` keeps the
  first `a + 1` for `0 <= a <= K`. Accepting zero retains one row. Calling
  `abort()` or destroying a live handle restores the entire checkpoint, even
  after an incomplete batch. The manager must outlive the handle.
- Begin reserves capacity for the whole batch. Failed operations return a
  status and leave the cache unchanged. A live transaction can retry an invalid
  append or commit. Use `append(id, token)` for ordinary writes.
- Reads include tentative rows. `latent_at(id, i)` uses the absolute token index.
  `window_at(id, i)` starts at the oldest live window row. Both return borrowed
  byte spans, empty for invalid indices. Consume them before the next mutation.
- Transactions on different sequence IDs may interleave. Serialize access to
  the manager across threads. Commit updates both views in one nonthrowing call.
  `fork_sequence(src, dst)` shares immutable full pages with an empty destination
  and copies the partial page and ring. `clear(id)` releases the sequence.

## Storage and rollback

Construction preallocates all storage. Dimensions must be positive except
`max_draft_count`, which may be zero and must be below `max_sequence_length`.
Invalid dimensions and size overflows throw `std::invalid_argument` and
`std::length_error`, respectively. Subsequent operations allocate no heap memory.

Begin saves the length, next ring write slot, live ring count and mapped page
count. Each tentative write saves the previous slot in a per-sequence undo log
of `(max_draft_count + 1) * window_bytes` bytes. Undoing rejected writes newest
first recovers even an accepted row overwritten during a second wrap. The page
table shrinks to the retained prefix. Pages return to the free stack on their
last release. Unused bytes are inaccessible through the API and are not erased.

Full acceptance takes constant time. Rollback copies one window row per rejected
token and visits only discarded pages. `check_invariants()` independently counts
mappings, checks reservations and verifies that every page is either referenced
or appears exactly once on the free stack. Reserved pages count as free until
mapped.

## Build and verify

Requires CMake 3.20+ and a C++20 compiler. The library has no external dependencies.
The commands use the workspace's `oss-build-slot` scheduling wrapper. Omit that
prefix on machines without it.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/kv_rollback_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DSPEC_KV_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

For multi-configuration generators, pass `--config Release` to the build and
`-C Release` to CTest. The combined sanitizer option uses GCC or Clang on Linux.
Set `BUILD_TESTING=OFF` and `SPEC_KV_BUILD_BENCH=OFF` for a library-only build.

Eight CTests cover 20,480 seeded randomized commits against an independent
append-only reference, partial aborts, repeated wraps, page reuse and sharing,
invalid inputs, interleaved reservations, a 32K ordinary-append comparison and
2,048 rounds with an allocation counter.

## Measured 32K benchmark

One Linux x86-64 Release run with GCC 13.3.0 used 64 sequences sharing a
32,768-token prefix, 8-token pages, a 256-token window, 512-byte latent rows,
256-byte window rows and 16 drafts. Each case ran 32 warmups and 320 measured
batches. Results vary by host and load.

| Operation | Finish p50 (ns) | Finish p95 (ns) | Tentative M tokens/s | Retained M tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Accept 16, keep 17 | 4.53 | 5.78 | 25.35 | 25.35 |
| Accept 8, keep 9 | 88.75 | 126.88 | 17.30 | 9.16 |
| Accept 0, keep 1 | 157.97 | 239.53 | 16.51 | 0.97 |
| Abort, keep 0 | 130.31 | 220.94 | 19.94 | 0.00 |

Finish percentiles use the time to commit or abort 64 transactions divided by
64 for each sample. Throughput includes begin, all 17 tentative appends per
sequence and finish. Prefix setup, invariant checks and cleanup are excluded.
