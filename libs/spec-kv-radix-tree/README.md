# spec-kv-radix-tree

A C++20 library for a fixed-capacity, paged token prefix cache and speculative decoding sessions. It models KV page ownership and token identity. It does not store model tensors. [MIT license](LICENSE).

## Build and test

Use CMake 3.20 or newer and a C++20 compiler. The following commands use a single-configuration generator.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j2
ctest --test-dir build-release -j2 --output-on-failure
./build-release/bench_radix_tree

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=RelWithDebInfo -DSPEC_KV_ENABLE_SANITIZERS=ON -DCMAKE_CXX_COMPILER=clang++-18
cmake --build build-sanitize -j2
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-sanitize -j2 --output-on-failure
```

The sanitizer option requires GCC or Clang. With Visual Studio, use `--config Release` for the build and `-C Release` for CTest. Consumers can disable `SPEC_KV_BUILD_TESTS` and `SPEC_KV_BUILD_BENCH` and link the `spec_kv` target.

## Using the cache

```cpp
#include "spec_kv/spec_session.hpp"
#include <array>

int main() {
    spec_kv::PagePool pool(64, 4);       // 64 pages of four tokens
    spec_kv::RadixTree tree(pool, 257);  // capacity includes the root
    spec_kv::SpecSession base(pool, tree, 64), left(pool, tree, 64), right(pool, tree, 64);
    const std::array<std::uint32_t, 3> prompt{1, 2, 3};
    const std::array<std::uint32_t, 2> a{4, 5}, b{6, 7};
    if (!tree.insert(prompt) || base.attach_prefix(prompt) != prompt.size()) return 1;
    if (!left.fork_from(base) || !right.fork_from(base)) return 1;
    if (!left.begin_spec_step(a) || !right.begin_spec_step(b)) return 1;
    if (!left.commit_spec_step(1, 9) || !right.commit_spec_step(0)) return 1;
    const std::array branches{&base, &left, &right};
    if (!spec_kv::SpecSession::collapse(branches, 1) || !left.park_to_tree()) return 1;
    const std::array<std::uint32_t, 5> result{1, 2, 3, 4, 9};
    return tree.match_prefix(result).complete && tree.verify_invariants() ? 0 : 1;
}
```

- Use one tree per pool, and destroy sessions before the tree and the tree before the pool. Serialize access, including lookups. Branches can coexist on one thread.
- Page size is 1–32 tokens. Each distinct token prefix needs a node. Full chunk endpoints and leaves own pages. A held partial page can remain at an internal node when extended. Insertion checks capacity before changing the tree. On exhaustion, call `evict_cold(limit)` and retry. It returns the number of pages freed.
- `match_prefix` counts the longest token match, even within a page. `attach_prefix` replaces a session with the matched part. Use `append_confirmed` for any remaining tokens. `fork_from` requires an inactive destination and a confirmed source. It shares physical pages and copies the logical token list.
- Begin one draft of 1–8 tokens per branch. Commit any prefix and an optional bonus token. Accepting zero without a bonus restores the original shared tail. `rollback_to(n)` trims the draft or cancels it at or below its base. `collapse` keeps the confirmed winner by index and clears the other sessions. `park_to_tree` caches a confirmed session and releases it.
- `page_for_prefix` uses a zero-based page index and requires the entire prefix to match. Page IDs can be reused after release. Pair `pin_page` with `unpin_page` to hold a frame. Only unheld leaves enter the LRU. Hits refresh recency and newly eligible leaves enter at the newest end. `reset()` fails while any page is active or pinned.
- `stats()` counts unique held frames in `pinned_pages`, immediately eligible leaves in `evictable_pages`, cached leaves in `branch_count`, and live sessions in `active_branches`. `max_depth` is the longest cached path. `prefix_hit_tokens` accumulates matches and attachments until reset. `export_dot()` returns deterministic Graphviz text.
- `verify_invariants()` checks pool conservation, free lists, the LRU, node reachability, page contents and exact tree/session references. Return any manual pool references before this check. Use `pool.verify_invariants()` for a standalone pool.

## Measurements

One Linux run with GCC 13.3, Release `-O3`, and 16-token pages. Each row reports timed operations after 100 warmups. Throughput is the reciprocal of mean latency. Timings include clock overhead and vary with machine load.

| Operation | Mean ns/op | p50 ns | p99 ns | ops/s |
|---|---:|---:|---:|---:|
| Match 1,024 tokens | 2,307.3 | 2,240 | 2,580 | 433,409 |
| Match 2,048 | 4,590.9 | 4,440 | 7,390 | 217,820 |
| Match 4,096 | 9,457.9 | 8,830 | 16,030 | 105,732 |
| Match 8,192 | 17,887.6 | 17,650 | 24,570 | 55,905 |
| Match 16,384 | 36,290.1 | 35,570 | 43,690 | 27,556 |
| Match 32,768 | 72,422.8 | 71,120 | 82,540 | 13,808 |
| Batch of 16 branches | 2,991.4 | 2,950 | 3,010 | 334,296 |
| Batch of 32 | 6,157.4 | 6,030 | 10,760 | 162,407 |
| Batch of 64 | 11,933.5 | 11,760 | 18,010 | 83,798 |
| Evict one leaf | 73.1 | 70 | 90 | 13,689,048 |

Match rows use 2,000 full hits. Each of 3,000 batches forks all branches from 254 tokens, drafts eight per branch, accepts three, rolls back and clears. Eviction uses 20,000 samples from a full 320-page pool with 64 pinned leaves. Refill runs outside the timer.

The `spec_kv_fuzz` CTest uses seed `0xC0FFEE12`, a map of token paths and reference-counted frames. It compares outcomes, live branches and statistics for 100,000 steps and audits every 32 steps. It took 0.07 s in Release and 0.27 s with Clang 18.1 ASan and UBSan.
