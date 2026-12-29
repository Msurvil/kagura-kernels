# sliding-window-kv-ring

A header-only C++20 sliding-window attention KV cache with a pinned prefix and
speculative rollback. One `swa::Ring<KV>` owns one sequence. MIT licensed,
with only the C++ standard library required.

Add `include/` to the header search path, or use CMake's `add_subdirectory`
and link `swa::ring`. Use a default-constructible, trivially copyable record
for each token's key and value.

```cpp
#include <swa/ring.hpp>

struct KV { int key, value; };

int main() {
    swa::Ring<KV> ring({2, 4, 3, 2});  // sinks, window, page size, max draft
    for (int i = 0; i < 6; ++i) ring.append({i, -i});

    ring.begin_spec();
    ring.append_draft({6, -6});
    ring.append_draft({7, -7});
    ring.commit_accepted(1);  // Visible positions are [0, 2) and [3, 7).

    int sum = 0;
    for (auto run : ring.spans()) {
        auto page = ring.page(run.physical_page);
        for (const KV& kv : page.subspan(run.slot_offset, run.count))
            sum += kv.key;
    }
    return sum == 19 && ring.verify_invariants() ? 0 : 1;
}
```

## Layout and transactions

- For `S` sinks, window `W` and page size `P`, storage has exactly `S + W`
  records and one 64-bit position tag per record. The first `ceil(S/P)` pages
  hold sinks. The next `ceil(W/P)` hold the ring, starting with slot
  `(position - S) % W`. Each region's last page can be short. Use `page(id)`
  for its base address and length.
- `visible_range(T)` computes two half-open intervals for any length, the
  first `min(T,S)` positions and up to `W` most recent remaining positions.
  `visible_range()` uses the current length. `locate(pos)` and `at(pos)` reject
  evicted and future positions. `spans()` yields maximal page-local runs in
  logical order. Each run includes its first logical position. Consume views
  before mutation and synchronize access to a shared sequence externally.
- Drafts are immediately visible. `total_tokens()` includes them and
  `committed_tokens()` stays at the transaction start. `commit_accepted(k)`
  keeps the first `k` drafts and restores the rejected suffix byte for byte.
  `rollback()` accepts zero. Nested transactions and ordinary appends during
  speculation throw `std::logic_error` and leave the transaction intact.
- Require `P > 0` and `1 <= max_draft <= W` (default draft limit 1).
  The undo log is preallocated for that limit. Successful operations allocate
  nothing after construction. Append, lookup and translation cost O(1) per
  token or run. Rollback costs O(rejected drafts). `verify_invariants()` audits
  page layout, tags, spans and active undo entries in O(S + W).

## Build and check

Use CMake 3.21+ with a C++20 compiler. For a multi-config MSVC generator,
build with `--config Release` and pass `-C Release` to CTest.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_swa_ring

cmake -S . -B build-san -DCMAKE_BUILD_TYPE=RelWithDebInfo -DSWA_SANITIZERS=ON -DCMAKE_CXX_COMPILER=clang++-18
cmake --build build-san -j1
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-san -j1 --output-on-failure
```

All 10 tests passed on Linux x86-64 with GCC 13.3 Release and Clang 18.1
ASan + UBSan with leak detection. The 50,000-step deterministic differential
test took 0.01 s and 0.05 s respectively.

## Measured latency

GCC 13.3 `-O3`, median of nine samples, 16-byte records, four sinks, 16 slots
per page. Rollback restores eight drafts per operation, excluding staging.
A sweep translates all visible spans without reading their KV payloads.

| Window | ns/append | ns/rollback | ns/span | ns/sweep |
| -----: | --------: | ----------: | ------: | -------: |
| 1,024 | 7.83 | 50.64 | 7.57 | 498.92 |
| 4,096 | 7.70 | 50.56 | 7.86 | 2,026.72 |
| 8,192 | 7.75 | 52.01 | 7.18 | 3,691.84 |
