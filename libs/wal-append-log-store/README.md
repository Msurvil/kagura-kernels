# wal-append-log-store

A zero-dependency C++20 segmented write-ahead log under the [MIT license](LICENSE).
Use CMake 3.20 or later, add this directory with `add_subdirectory`, and link
`wal::wal`. The [public header](include/wal/wal.hpp) provides both callback
replay and a C++20 input range.

```cpp
#include <wal/wal.hpp>
#include <iostream>

int main() {
    auto log = wal::Wal::open_and_recover("data", {.max_segment_bytes = 16 * 1024 * 1024});
    auto lsn = log.append("ready", 7);
    log.sync();
    log.replay(lsn, [](const wal::Record& r) {
        std::cout << r.lsn << ' ' << r.flags << ' ' << r.payload << '\n';
    });
    for (const auto& r : log.records(1)) {
        std::cout << r.lsn << '\n';
    }
}
```

## Durability and recovery

- One `Wal` owns the directory via `.wal.lock`. Serialize calls. LSNs start at 1.
  Both replay APIs start inclusively and stop at the captured end. Keep the WAL
  open and defer deletion during iteration. Copy records to keep them past an increment.
- `append` writes to the OS cache. Call `sync()` before acknowledging durability.
  Rotation syncs the old file first. POSIX uses `fsync` on files and directories.
  Windows uses `FlushFileBuffers` on files and relies on the filesystem for
  directory metadata durability. Close and recover after a write or sync failure.
- Each record has a 24-byte little-endian header followed by arbitrary bytes,
  including an empty payload. Fields in order are `WAL1`, payload length (u32),
  LSN (u64), flags (u32) and CRC32C (u32) over the first 20 bytes and payload.
  A frame must fit in one segment (default 64 MiB). Files start at `wal_000001.log`.
- Open validates CRCs and consecutive LSNs in numeric segment order. Segment gaps,
  damaged sealed segments, sequence errors and damage preceding a later valid
  frame throw `wal::Error` with `code() == wal::ErrorCode::CorruptMidLog`.
  Recovery searches past a bad length and also checks for a torn successor with
  the expected LSN. An isolated invalid suffix in the active segment is truncated
  and synced. Check `discarded_tail_bytes()` on open. A final checksum failure
  is indistinguishable from a torn write. The next append follows the last valid LSN.
- After persisting an application checkpoint, pass the **first LSN still needed**
  to `truncate_before`. It deletes whole older segments in order, retaining the
  newest nonempty segment to preserve the LSN across restarts.

## Build and verify

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_wal

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=Debug -DWAL_SANITIZERS=ON -DCMAKE_CXX_COMPILER=clang++-18
cmake --build build-sanitize -j1
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-sanitize -j1 --output-on-failure
```

For Visual Studio use `--config Release` on the build and `-C Release` on CTest.
The sanitizer option requires GCC or Clang.

## Measured throughput

One Linux VM run with GCC 13.3 and `-O3`. Rates count payload bytes in decimal units.
Buffered appends include rotation and a final sync over 64 MiB with 16 MiB segments.
Per-record sync uses 1,000 appends. Recovery and callback replay each scan the
buffered log three times with a warm filesystem cache. Storage affects sync rates.

| Payload | Buffered K records/s | MB/s | Fsync K records/s | MB/s | Recovery GB/s | Replay GB/s |
|---|---:|---:|---:|---:|---:|---:|
| 128 B | 599.03 | 76.68 | 1.72 | 0.22 | 1.56 | 1.54 |
| 4 KiB | 56.66 | 232.07 | 1.36 | 5.55 | 1.99 | 1.98 |
