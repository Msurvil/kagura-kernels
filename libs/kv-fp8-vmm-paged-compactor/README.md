# kv-fp8-vmm-paged-compactor

MIT-licensed C++20 library for up to 131,072 tokens per slot (8,192 pages of
16 tokens). The host build uses only the standard library. The optional CUDA
backend targets `sm_86` and uses CUDA driver virtual memory management (VMM).

## Build and verify

Use CMake 3.21 or newer. The default configuration probes for CUDA. Set
`-DKV_VMM_ENABLE_CUDA=OFF` to select a host-only build.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release --config Release -j1
ctest --test-dir build-release -C Release -j1 --output-on-failure
./build-release/kv_vmm_bench

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=Debug -DKV_VMM_ENABLE_CUDA=OFF -DKV_VMM_SANITIZE=ON
cmake --build build-sanitize -j1
ctest --test-dir build-sanitize -j1 --output-on-failure
```

The sanitizer option uses GCC or Clang. With CUDA enabled, CTest also runs
byte parity and the GPU benchmark. Run `./build-release/kv_vmm_bench --cuda`
directly on an RTX 3090 or compatible GPU. Exit 77 indicates no usable VMM
device. CUDA builds request verbose ptxas output. The backend checks both
kernels for zero local memory at startup.

## Use

Link the CMake target `kv_vmm::kv_vmm`. Each token holds `kv_width` K bytes
followed by `kv_width` V bytes. The caller supplies encoded FP8 values.
Copies preserve every bit, including signed zeros and NaN encodings.

```cpp
#include <kv_vmm/cache.hpp>
#include <array>

int main() {
    using namespace kv_vmm;
    Cache cache({64 * 1024 * 1024, 128, 512, Backend::host});
    std::array<Byte, 256> kv{};
    cache.create(1);
    cache.append(1, 42, kv);
    cache.fork(1, 2);
    std::array<Token, 2> request{42, 99};
    auto matched = cache.share_prefix(3, request); // 1 token, 3 owners
    cache.append(3, request[matched], kv);         // private tail
    cache.evict(1);
    cache.compact();
    return cache.verify_invariants() ? 0 : 1;
}
```

- Use one cache per model and KV encoding. Equal token prefixes must produce
  identical KV data. The compressed radix tree indexes live slots only.
  `share_prefix` creates a new slot with the longest match, including partial
  pages. It copies host token IDs and handles while sharing all FP8 storage.
  `unshare(slot, page_index)` makes an individual page private.
- `Cache` serializes each operation, including online compaction. Low-level
  `PagePool` users provide synchronization. Handles are pool-local and survive
  relocation. A frame index is a snapshot. Stale generations are rejected.
- Recycling a frame and releasing a reference take O(1) metadata work.
  Allocation clears one fixed-size page. Growth initializes a slab. The
  benchmark times warm allocation/free pairs and separately times moving
  512 pages and releasing one slab, excluding regrowth.
- `max_vram_bytes` caps the pool's physical slabs, including CUDA allocation
  granularity padding. Host metadata, virtual address reservations, CUDA
  context overhead and other allocations are outside this limit. Growth
  checks the remaining budget before allocating. A rejected append or
  unshare throws `BudgetExceeded` and preserves slot contents.
- `compact()` moves only live tail frames that prevent whole-slab release.
  `compact(Layout::by_id)` also orders frames by page ID and resolves cycles
  with in-place exchanges. Neither path allocates a scratch page. CUDA
  transfers complete before mapping changes. Empty slabs can regrow on demand.
