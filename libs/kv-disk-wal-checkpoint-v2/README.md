# kv-disk-wal-checkpoint-v2

A standalone MIT-licensed C++20 library for persistent KV-cache checkpoints. Each 64-bit session ID names an ordered list of fixed-size pages. Sessions can share identical pages anywhere in the list. The library has no external dependencies.

## Use

Link the CMake target `kvwal`. Give each store a dedicated local directory and reopen it with the same options. The storage object holds the exclusive directory lock and must outlive the store. Serialize calls to a store.

```cpp
#include <kvwal/store.hpp>

int main() {
    std::filesystem::create_directories("kv-cache");
    auto disk = kvwal::open_directory("kv-cache");
    kvwal::Options options;  // 16 KiB pages, 65,536 live links, 1 GiB budget
    kvwal::Store store(*disk, options);  // automatically recovers
    std::vector<std::byte> prompt(2 * options.page_bytes);
    if (!store.checkpoint(41, prompt) || !store.checkpoint(42, prompt)) return 1;
    std::vector<std::byte> output(options.page_bytes);
    return store.read(42, 1, output) ? 0 : 1;
}
```

- `checkpoint` atomically replaces a session. Empty input deletes it. `erase` returns false for an absent session. Page ordinals start at zero.
- `page_bytes` accepts multiples of 4 KiB from 4 through 256 KiB. A partial input page or incorrectly sized read buffer raises `std::invalid_argument`.
- `max_links` bounds all live page references, including repeats. The old checkpoint stays pinned until commit. If new pages or links cannot fit, `checkpoint` returns false and leaves the previous state intact.
- `stats()` reports capacity, resident and idle pages, links, sessions, WAL usage and last LSN. Use `options.disk_bytes = options.bytes_for(n)` to size a store for exactly `n` physical slots.
- The store preallocates metadata, transaction scratch space and I/O buffers. `MemoryStorage` supports deterministic tests and direct access to file images. Reserve its vectors before measuring allocations.

## Format and recovery

`cache.slab` begins with a 4 KiB configuration header. Slot `i` starts at `4096 + i * page_bytes`. A streaming 64-bit fingerprint uses four mixing lanes and a final avalanche. Scalar and runtime-dispatched AVX2 paths produce the same bits. Deduplication checks full page contents on every hash hit. The fingerprint is non-cryptographic.

`cache.wal` contains little-endian 32-byte frames. Each has the four bytes `WAL2`, a 32-bit opcode, a 64-bit LSN, a 64-bit fingerprint or session ID, a 32-bit slot or link count, and CRC32C over the first 28 bytes.

1. Plan all matches and new pages. Prefer free slots, then evict idle pages in order of last reference release. Flush standalone `EvictPage` records and pending `AllocPage` records before writing slots.
2. Flush new slab data. Append ordered `LinkPrefix` records and one `CommitCheckpoint` with the link count. Flush the WAL before publishing the session.
3. On open or `recover()`, check frame boundaries, checksums, consecutive LSNs and transaction semantics. Stop at the first invalid frame. Trim to the last complete commit or standalone eviction and rebuild the hash index, reference counts, idle list and free bitmap.
4. Verify every final resident slot against the slab. A missing or damaged page invalidates each session that needs it. Recovery compacts the repaired state. Truncating already durable history cannot restore overwritten page bytes.

The budget covers the slab and two WAL images, each rounded up to 4 KiB. Filesystem metadata, larger allocation units and snapshots are outside this accounting. For `P` slots and `L` links each WAL holds at most `3P + 3L + 2` frames, enough for a snapshot and the largest next transaction. Automatic compaction and `compact()` flush a new snapshot to `cache.tmp` and atomically replace the active WAL, continuing the LSN sequence.

Durability assumes a local filesystem honoring flushes and atomic same-directory replacement. The disk backend uses file and directory sync on Linux and flushed handles with write-through replacement on Windows. After an I/O exception during mutation, reopen the directory and check the recovered state. A commit may have reached disk before the failure was reported.

## Build and verify

Use CMake 3.20+ with a C++20 compiler. The commands below use the workspace build scheduler. Outside this workspace omit the `oss-build-slot` prefix.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/wal_kv_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DKVWAL_SANITIZE=ON -DCMAKE_CXX_COMPILER=clang++-18
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

For a multi-configuration Windows build, add `--config Release` to the build and `-C Release` to CTest. Use `-DKVWAL_AVX2=OFF` to force scalar hashing. The eight tests cover hash parity, frame encoding, a seeded reference model, every byte cut in sample logs, capacity and LRU, injected power failures, disk reopen and zero hot-path heap allocations.

## Measured benchmark

`wal_kv_bench [parent-directory]` creates and removes a temporary store. Each of 128 sessions commits 128 pages of 16 KiB with a shared 48-page prefix. Write throughput counts logical decimal MB during checkpoint calls, including flushes and excluding input generation. Savings measure eliminated page payload. Recovery includes reopening, trimming a 17-byte torn frame, replay and resident-page verification.

| Linux x86-64, GCC Release, AVX2 | Measured result |
| --- | ---: |
| Committed pages | 16,384 |
| Unique pages | 10,288 |
| Valid WAL bytes | 857,600 |
| Checkpoint throughput | 268.11 MB/s |
| Payload savings | 37.21% |
| Recovery time | 34.07 ms |

This run reopened the files immediately with the OS page cache warm. Recovery time varies with storage, cache state and resident bytes.
