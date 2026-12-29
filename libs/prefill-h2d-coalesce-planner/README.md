# prefill-h2d-coalesce-planner

Plan a prefill layer's host-to-device transfers in C++20. The library turns an
unordered list of expert slices into page-aligned DMA reads and exact scatter
copies. It uses caller-owned storage, never dereferences host addresses and
requires no GPU runtime. MIT licensed.

## Use

Add this directory with `add_subdirectory` and link `prefill_h2d::planner`.

```cpp
#include <prefill_h2d/planner.hpp>
#include <array>

int main() {
    namespace h = prefill_h2d;
    constexpr auto p = h::page_bytes;
    const h::HostArena arena{0x100000, 3 * p};
    const std::array<h::ExpertSlot, 2> slots{{
        {9, arena.host_addr + 2 * p, p, 0},
        {7, arena.host_addr,         p, p}
    }};
    const h::PlanOptions options{65536, 4 * 1024 * 1024, h::DmaCostModel{10, 24}};
    std::array<h::WorkspaceEntry, 2> work;
    std::array<h::DmaOp, 2> ops;
    std::array<h::ScatterRemap, 2> maps;
    const auto result = h::plan(arena, slots, options, work, ops, maps);
    if (!result) return 1;
    // One three-page DMA. The two maps reverse the payload pages and skip the gap.
    return result.dma_count == 1 && result.remap_count == 2 ? 0 : 1;
}
```

1. Reserve `result.dma_bytes` of device staging space. For the first
   `dma_count` ops, transfer `byte_len` bytes from `host_addr` to
   `staging + staging_offset`.
2. After the corresponding transfers complete, apply the first `remap_count`
   maps. Copy each map's `byte_len` bytes from
   `staging + ops[map.dma_index].staging_offset + map.src_offset` to
   `vram + map.dst_vram_offset`. Keep staging separate from the destinations.
   Slots crossing a chunk boundary have multiple maps.

Use disjoint spans and one workspace entry per slot. Pass empty output spans
to query sizes. For a nonempty valid request, `Status::insufficient_output`
returns both exact counts. Errors leave both output spans untouched.

## Page and cost rules

- Each nonempty slot needs every 4096-byte page it touches. Every such page
  must fit entirely in the readable arena, including padding. All half-open
  range ends must fit in 64 bits. An empty request succeeds.
- Source overlaps share reads. Slot IDs are opaque tags. Destination ranges
  must be disjoint and the caller supplies sufficient VRAM. Maps follow
  ascending host address, then destination, then fragment order.
- Both limits round down to whole pages. A chunk must hold at least one page.
  `gap_bytes` counts skipped-over whole pages between required runs.
  `requested_bytes` sums slot lengths, including shared source bytes.
- Without a cost model the planner minimizes submissions, then transferred
  bytes. With a model it minimizes transfer time, breaking ties in favor of
  fewer submissions. Equal solutions use the earliest first group end.

The model uses decimal GB/s for `pcie_gbps`. Let `B = 1000 × pcie_gbps` in
bytes/µs. Modeled time is `dma_count × t_submit_us + dma_bytes / B`.
The break-even gap `gap* = floor(t_submit_us × B)` is optimal for a merge
saving one submission. Splitting a DMA at any larger gap adds at most one
submission and saves more time in bytes. The planner therefore clamps
`gap*` to `max_gap_bytes` and rounds down to get `effective_gap_bytes`.

The chunk cap can make several affordable gaps compete. To find the global
minimum, first combine all touching required pages into runs. Any useful
cover partitions these runs at the gaps it skips. Each group of span `L`
needs at least `ceil(L / cap)` DMAs, achieved by packing from its first page.
The planner tries every legal first group plus the optimal remaining suffix.
This covers every partition, including splits inside a slot. It compares
differences in gap bytes and submissions to avoid rounding away small savings
on large payloads.

For `n` slots and `r` runs, planning costs `O(n log n + r²)` plus linear
output time, with `O(n)` scratch and no heap allocation.

## Build and verify

Use CMake 3.21+ with a C++20 compiler. The commands use the workspace's build
slot wrapper. Outside this workspace, omit the `oss-build-slot` prefix.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/h2d_coalesce_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_COMPILER=clang++-18 -DPREFILL_H2D_SANITIZERS=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

The nine tests include exhaustive comparison with direct interval enumeration
on eight pages, byte-level replay, all 720 permutations of a six-slot case,
allocation counting, capacity checks and 64-bit boundary cases.

## Release benchmark

Measured on Linux, Ryzen 7 5800X, GCC 13.3. Each latency is the median of nine
2,000-plan batches after warmup. The seeded workload shuffles 256 KiB slots
with gaps of 0–8 pages and a 32-page gap every 24 slots. The planner uses a
64 KiB gap limit and a 4 MiB cap. The ratio is one DMA per expert divided by
planned DMA count.

Only planning latency was timed. Both PCIe columns and savings use 10 µs per
submission and 24 GB/s, including gap traffic and excluding planning and scatter.

| Experts | DMAs | Ratio | Plan µs | Baseline PCIe µs | Planned PCIe µs | Saved |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1 | 8.00× | 0.216 | 167.38 | 103.18 | 38.35% |
| 16 | 2 | 8.00× | 0.524 | 334.76 | 203.64 | 39.17% |
| 24 | 2 | 12.00× | 0.905 | 502.14 | 296.14 | 41.03% |
| 32 | 3 | 10.67× | 1.215 | 669.53 | 398.30 | 40.51% |
| 40 | 4 | 10.00× | 1.578 | 836.91 | 500.46 | 40.20% |
| 48 | 4 | 12.00× | 2.069 | 1004.29 | 593.98 | 40.86% |
| 56 | 5 | 11.20× | 2.385 | 1171.67 | 697.51 | 40.47% |
| 64 | 6 | 10.67× | 2.752 | 1339.05 | 797.11 | 40.47% |
| 72 | 6 | 12.00× | 3.195 | 1506.43 | 891.15 | 40.84% |
| 80 | 7 | 11.43× | 3.543 | 1673.81 | 993.14 | 40.67% |
| 88 | 8 | 11.00× | 3.935 | 1841.19 | 1092.91 | 40.64% |
| 96 | 8 | 12.00× | 4.511 | 2008.58 | 1187.29 | 40.89% |
