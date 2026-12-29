# prefill-radix-disk-cache

A standalone C++20 library for sharing immutable prefill pages across requests. A compressed radix tree indexes 32-bit token IDs. Payloads live in RAM or in a bounded, seekable slab file. The library depends only on the C++ standard library and is distributed under the [MIT license](LICENSE).

## Example

Link the CMake target `prefill::radix_disk_cache` and include the public header.

```cpp
#include <prefill/radix_prefix_cache.hpp>
#include <array>

int main() {
    using namespace prefill;
    // Use an exclusive scratch path. Construction truncates this file.
    RadixPrefixCache cache({3, 8, "prefill.slab"});
    std::array<Token, 5> history{1, 2, 3, 4, 5};
    std::array<Token, 5> request{1, 2, 3, 4, 9};
    cache.insert(history);

    auto active = cache.pin(request);
    auto plan = cache.match_and_plan_restore(request);
    // 3 RAM hits, 1 disk hit, 1 miss. Read 4 bytes at offset 0.
    std::vector<std::byte> pages(plan.hits() * sizeof(Token));
    cache.restore(request, plan, pages);
    return active.size() == 4 ? 0 : 1;
}
```

## Storage and API

- `CacheConfig{ram_budget, disk_budget, slab_path, page_bytes}` counts one fixed-size page per token. The default width is `sizeof(Token)`. Supply real payloads with `insert(tokens, bytes)`, using exactly `tokens.size() * page_bytes` bytes. The one-argument overload uses native token bytes for examples and tests. Existing prefix pages keep their original contents.
- `insert` returns the retained prefix length. Requests longer than the available capacity keep their leading tokens. Extending a disk path can promote its ancestors if the extension would otherwise be truncated. A zero budget disables that tier.
- `match` returns RAM hits, disk hits and trailing misses in expected O(L) time for L input tokens. It updates LRU order without allocating. `match_and_plan_restore` also emits contiguous `{file_offset, byte_len}` runs in **token order**. Runs can cross edges or go backwards in the file. Reuse a `RestorePlan` with the two-argument overload and reserve up to L extents to avoid heap allocations.
- `restore` writes only the matched pages to the caller's buffer and leaves residency unchanged. It validates a supplied plan against the current path before reading. Replan after mutations. Short reads and CRC32C failures throw `CorruptionError`. Discard the output on error. `promote` verifies the pages it will move, makes room and returns the resulting RAM prefix length.
- `pin` holds the matched prefix through a move-only handle. Overlapping pins share reference counts, including across edge splits. Release with `reset()` or destruction. A pin protects the pages from demotion and eviction and permits promotion. Serialize all calls, including pin releases, on a cache.
- `residency` reports the final token's tier, or `Evicted` for an absent or empty path. `stats` and `check_invariants` inspect the cache without changing recency.

### Tiering

Each compressed edge has a single residency. Matches can stop inside an edge. Branches, pins and tier boundaries split edges as needed. The least recently used unpinned RAM leaf can have disk children, so RAM always forms the leading part of each path. Pressure moves just the required suffix. The disk LRU trims unpinned leaves and removes emptied nodes. Victim selection scans the tier in recency order, skipping ineligible nodes.

Budgets cover resident payload pages. Index metadata, temporary transfer buffers and the operating system's file cache are additional memory. The slab reuses slots and never grows beyond `disk_budget * page_bytes`. Per-page checksums stay in the index, allowing verification of partial edges. Choose a local NVMe path for disk tiering. The file is disposable, has no restart index and remains on disk after the last cache or pin closes it. A zero disk budget leaves the path untouched.

## Build and verify

The build uses CMake 3.20+ and a C++20 compiler. The source uses portable standard file streams. For multi-configuration builds on Windows, select Release with `--config Release` and pass `-C Release` to CTest. The commands below use the workspace's build-slot wrapper. Outside this workspace omit `oss-build-slot`.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/radix_disk_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_COMPILER=clang++-18 -DPREFILL_SANITIZE=ON -DPREFILL_BUILD_BENCHMARK=OFF
oss-build-slot cmake --build build-asan -j1
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

Nine tests cover compressed paths, both LRUs, overlapping pins, physical restore extents, corruption, boundary conditions, parity against independent models, allocation counts and stress. Stress includes 17,500 seeded operations and a 2,048-edge reverse-order restore.

## Benchmark

`radix_disk_bench [scratch-directory]` generates two traces with seed 314159 and 10,000 requests each. Sessions share a 48-token prompt and four role branches. Each turn appends 16 tokens, sometimes replacing the previous turn. Histories restart after eight turns. Each cache starts empty with 2,048 RAM pages, 6,144 disk pages and 64 bytes per page.

Latency divides elapsed match or insert time by all input tokens. Hit rates count tokens before promotion. End-to-end throughput includes verified promotions, slab writes and eviction. Trace generation is excluded.

Measured in one Linux x86-64 Release run with GCC 13.3 and the default temporary directory on ext4. Buffered file I/O can benefit from the OS page cache. The measurements describe this workload and do not establish raw device latency.

| Sessions | Input tokens | Match ns/token | Insert ns/token | RAM hit | Disk hit | Combined hit | End-to-end Mtoken/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12 | 1,503,968 | 1.27 | 26.05 | 89.18% | 0.16% | 89.34% | 35.19 |
| 128 | 1,492,960 | 1.49 | 63.95 | 51.46% | 21.56% | 73.02% | 6.30 |
