# kv-nvme-async-checkpoint-store

MIT-licensed C++20 storage for opaque KV cache checkpoints on Linux and Windows.
The library uses the standard library and native OS APIs only.

## Build and measure

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_kv_checkpoint 64 .

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=Debug -DKV_SANITIZE=ON
cmake --build build-sanitize -j1
ctest --test-dir build-sanitize -j1 --output-on-failure
```

For multi-config generators add `--config Release` to the build and `-C Release`
to CTest. The sanitizer option enables ASan and UBSan with GCC or Clang.
The benchmark accepts MiB per checkpoint and an existing directory on the
target drive. It reports logical MB/s and GB/s including durability or read
verification, data and WAL bytes, and median warm recovery over five reopens.

## API

Link the CMake target `kv_checkpoint`. Use a dedicated directory on a local
filesystem with 4 KiB direct I/O support. One store owns the directory at a time.

```cpp
#include <kv/store.hpp>
#include <utility>

auto store = kv::Store::open_and_recover("checkpoints", {.max_disk_bytes = 8ULL << 30});
kv::Bytes prefix(4 * 1024 * 1024);
auto saved = store->put("prompt-A", std::move(prefix), true);
auto loaded = store->get("prompt-A");
saved.get();
auto bytes = loaded.get();
store->pin("prompt-A", false).get();
auto stats = store->stats().get();
store->erase("prompt-A").get();
```

Submissions from multiple threads run in queue order. Destruction drains the
queue. Observe errors through each future. Missing keys throw `std::out_of_range`.
A pin prevents LRU eviction. Explicit erase and replacement remain allowed,
and replacement sets the new pin state. A successful read that changes recency
also commits the new LRU order. A commit I/O error requires reopening to resolve
whether the record reached disk.

## Storage and recovery

- `blocks.bin` stores 4 KiB pages. The last page is zero-padded and the original
  byte length is retained. The fixed-size XXH3-128 implementation supplies
  XXH3-64 in its low half. Deduplication matches both halves and CRC32C.
  Every read verifies the pages and throws `kv::Corruption` on mismatch.
  All aliases of a damaged page are affected. There is no redundant payload copy.
- Two aligned 1 MiB buffers coalesce consecutive slots. Linux uses `O_DIRECT`
  and two positional I/O workers. Windows uses overlapped unbuffered I/O and
  IOCP. Set `Options::direct_io = false` explicitly for buffered data I/O.
- A put writes only new pages into free slots and flushes them before appending
  and flushing a sector-padded commit to `index.wal`. One record contains the
  entire live index, including refcounts, pins, LRU order and any evictions.
  This costs a full index rewrite per change. Rotation syncs the last committed
  image to `index.next`, atomically replaces the WAL, then appends the new image.
- Open follows up to 256 CRC32C-protected headers, validates the newest intact
  frame and checks reference counts. It seals the recovered WAL, trims torn
  tails and unreferenced trailing data, and reuses interior holes. Payload
  verification happens on read. Recovery assumes reliable flushes, atomic local
  file replacement and an intact previously committed WAL prefix.

## Disk budget

Pass the same options on each open. The default is 4 GiB. The cap covers the
combined file lengths, including temporary rotation space. Filesystem overhead
is outside the cap. For `N = floor(max_disk_bytes / 4096)` sectors, the engine
allows `W = max(1, floor(N / 48))` sectors per index image, up to `2W` for the
active WAL and `W` for rotation. The data file can use `N - 3W` slots.
Supported budgets range from 20 KiB to just under 16 TiB.

The engine reserves as many free slots as the largest live checkpoint has
distinct pages. This lets a same-size replacement survive a crash without
overwriting any live page. Oldest unpinned keys are evicted until the new live
set, reserve and index fit. A larger write may need more free slots than are
available before commit. Infeasible puts throw `kv::BudgetExceeded` and leave
the previous state intact. Only zero-reference slots become reusable.
`stats().unique_pages` measures live data, while `data_file_bytes` includes
reusable holes.
