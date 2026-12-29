# prompt-cache-lru-disk

A zero-dependency C++20 disk cache for binary KV checkpoints. Each snapshot belongs to a 128-bit prefix key and a 64-bit model fingerprint. The caller supplies both hashes. MIT licensed.

## Use

Add this repository with CMake's `add_subdirectory` and link `prompt_cache::disk`. Use one live instance per trusted cache directory and serialize calls.

```cpp
#include <prompt_cache/disk_cache.hpp>

prompt_cache::ErrorCode example(std::span<const std::byte> snapshot) {
    using namespace prompt_cache;
    DiskCache cache("snapshots", /* model_hash */ 42, /* bytes */ 512ULL << 20);
    const Key128 prefix{123, 456};  // lo, hi
    if (auto rc = cache.put(prefix, snapshot); rc != ErrorCode::ok) {
        return rc;
    }
    std::vector<std::byte> restored;
    return cache.get(prefix, restored);
}
```

Construction creates the directory, scans all models and enforces the budget. A startup I/O failure throws `std::system_error`. Call `recover_directory()` to rescan explicitly.

- `get` verifies both checksums, identity and exact length before replacing the output. It returns `miss` for an absent key, `model_mismatch` for a key found only under another model, and `corrupt` for damaged data. Invalid files are deleted. Valid snapshots for other models remain available.
- `used_bytes()` counts each committed file's 48-byte header and payload across all models. The limit excludes filesystem allocation overhead and temporary writes. Allow space for one extra frame during replacement. Successful puts and recovery finish within the limit.
- `pin` and `unpin` are idempotent. Pins survive replacement and explicit rescans. They expire when the instance closes. Unpinning promotes the entry. A put that cannot fit returns `too_large` or, if pins prevent eviction, `no_space` before changing any files.
- The hash index and unpinned LRU list give average O(1) lookup, promotion and victim selection. Recovery streams each file in 64 KiB chunks and sorts by modification time. Reads update this timestamp. Coarse timestamps or a crash can lose recent ordering information. Ties use model, key high word, then low word.

## Format and durability

Cache files use `pc-<model16>-<hi16><lo16>.kv` with fixed-width lowercase hex words. The corresponding `.kv.tmp` files are reserved for writes. Recovery removes abandoned cache temps and invalid frames, leaving unrelated names and symlinks alone.

The 48-byte little-endian header contains `PCKV` (4 bytes), version 1 (4), key lo (8), key hi (8), model hash (8), payload length (8), payload CRC (4) and header CRC (4). Both checksums use CRC-32/ISO-HDLC. The header checksum covers bytes 0–43. The payload follows immediately.

A put exclusively creates a same-directory temp, writes and flushes the frame, atomically replaces the destination, then evicts cold entries. POSIX uses `fsync`, `rename` and directory `fsync`. Windows uses `FlushFileBuffers` and `MoveFileExW` with replacement and write-through. Use a local filesystem that honors these operations. A crash between replacement and eviction can leave extra entries until startup. An `io_error` during eviction or directory sync can occur after publication. Correct the I/O problem and rescan before relying on the limit.

## Build and verify

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j2
ctest --test-dir build-release -j2 --output-on-failure
./build-release/bench_disk_cache

cmake -S . -B build-sanitize -DCMAKE_CXX_COMPILER=clang++-18 -DCMAKE_BUILD_TYPE=Debug -DPROMPT_CACHE_SANITIZE=ON
cmake --build build-sanitize -j2
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-sanitize -j2 --output-on-failure
```

For MSVC multi-configuration builds, pass `--config Release` to the build and `-C Release` to CTest. The combined sanitizer option targets GCC and Clang.

## Measurements

One Linux run with GCC 13.3, `-O3`, warm filesystem cache and flushes enabled. Cells give mean **µs/op / decimal MB/s** of payload. Each size uses 16 prefilled entries, 32 MiB each of replacements and hits, 500,000 misses and four full recovery scans. A recovery operation scans all 16 files. Misses read zero payload bytes.

| Blob | Put | Get hit | Get miss | Recover directory |
| ---: | ---: | ---: | ---: | ---: |
| 64 KiB | 2,683.6 / 24.4 | 43.5 / 1,506.6 | 0.021 / 0 | 681.0 / 1,539.7 |
| 256 KiB | 3,210.6 / 81.7 | 144.7 / 1,811.3 | 0.021 / 0 | 2,064.3 / 2,031.9 |
| 1 MiB | 6,824.3 / 153.7 | 601.8 / 1,742.3 | 0.021 / 0 | 7,800.4 / 2,150.8 |

All 10 CTest cases passed in Release and Clang 18 ASan + UBSan with leak detection. The seeded 2,000-operation reference-model test took 0.87 s and 1.01 s respectively. Disk and sync latency vary by filesystem and hardware.
