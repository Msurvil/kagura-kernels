# draft-verify-rollback-ledger

A standalone C++20 ledger for speculative decoding. One transaction covers the
Target KV page table, Draft sliding window and per-expert LFU counts and LRU
timestamps. All storage belongs to the caller. Construction and round operations
allocate no heap memory. MIT licensed, with no external dependencies.

## Accept a prefix

```cpp
#include <dvr/ledger.hpp>
#include <array>

int main() {
    std::array<dvr::PageId, 8> table{}, free_pages{};
    std::array<dvr::KvHandle, 4> window{};
    std::array<dvr::ExpertStats, 16> experts{};
    std::array<dvr::UndoEntry, 10> log{};
    dvr::SpecTransactionLedger ledger({table, free_pages, window, experts, log}, 16);

    constexpr std::array<dvr::ExpertId, 2> route{2, 5};
    using dvr::Status;
    if (ledger.begin_round(42) != Status::ok ||
        ledger.append_step(101, route) != Status::ok ||
        ledger.append_step(102, route) != Status::ok ||
        ledger.commit(1) != Status::ok) {
        ledger.abort_all();
        return 1;
    }
    const auto state = ledger.state();
    return state.target.seq_len == 1 && state.draft.window[0] == 101 &&
           state.cache.experts[5].frequency == 1 ? 0 : 1;
}
```

Supply disjoint buffers that outlive the ledger. Construction initializes an
empty sequence. The table and free stack need equal capacity, the window needs
at least one slot and the page size must be positive. Invalid configurations
return `Status::invalid_storage` on `begin_round`.

Use one writer and synchronize access externally for the whole round.
`state()` borrows live spans and copies scalar values. Reacquire it after
mutation. Speculative steps are visible to the writer, so publish statistics
only after commit or abort. KV handles are opaque 64-bit values. The caller
manages the tensor data they reference.

## Transaction semantics

- `begin_round(id)` labels a new round. IDs can be reused. A nested begin
  returns `round_active` and preserves the open round.
- `append_step(kv, ids)` advances one shared sequence position. Target takes
  a page from the free stack at each page boundary. Draft writes the next
  physical slot modulo the window size. Each routed ID increments its
  frequency and receives the next global touch timestamp, including repeats.
- `commit(n)` keeps steps `[0, n)` and reverses `[n, K)`. Retrying the same
  commit before the next begin succeeds without further changes. An invalid
  count or failed append leaves the open round unchanged and retryable.
- `abort_all()` and destruction of an open ledger restore the pre-round page
  table, free stack, window, counters and cursors. Repeated aborts are harmless.
  Inactive undo slots are scratch space.

Each step needs one `PosAdvance` delimiter, one `RingOverwrite`, one `CacheTouch`
per routed ID and one `KvPageAlloc` if a page starts. For at most K steps and
R touches per step, `K * (3 + R)` entries always suffice. The ledger checks
capacity before mutation and returns `log_full` or `out_of_pages` on exhaustion.
Begin and full acceptance take constant time. Rollback visits only the rejected
entries in reverse order.

## Build and verify

Link `dvr::ledger` from CMake or compile `src/ledger.cpp` with `include/` on
the include path. The commands below use the workspace build wrapper. On a
standalone machine omit `oss-build-slot`. For multi-configuration builds use
`--config Release` when building and `-C Release` when testing.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/rollback_ledger_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DDVR_ENABLE_SANITIZERS=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

The eight tests include an allocation counter and 20,000 seeded differential
rounds (`0x5eed7421`, K from 0 to 16). The oracle records only accepted tokens
and compares all subsystem buffers and logical positions after every round.

## Measured performance

Release on Linux x86-64, Ryzen 7 5800X, GCC 13.3. The benchmark times begin,
eight appends with two touches each and the indicated close operation. Each
sample starts with a full 32-slot window, 16 tokens per page, 64 experts and a
33-entry log. Results are medians of seven 200,000-round batches after 10,000
warm-up rounds per batch. Setup and final checks are outside the timer.

| Operation | ns/round | Mrounds/s |
|---|---:|---:|
| `commit(8)` | 92.57 | 10.802 |
| `commit(3)` | 118.41 | 8.445 |
| `commit(0)` | 124.12 | 8.057 |
| `abort_all()` | 119.14 | 8.393 |
