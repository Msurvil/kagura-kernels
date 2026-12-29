# win-direct-io-align-arena

A standalone C++20 library for reading into a reusable 4 KiB-aligned slab. The caller submits a sector-aligned read and consumes the requested bytes in place. The library owns the memory and plans offsets. File handles and I/O completion stay with the caller.

## Example

For two bytes at offset 4095 with 4096-byte sectors, read 8192 bytes at offset zero. The payload starts at byte 4095 of the block, with 4095 bytes of padding on each side.

```cpp
#include <direct_io/direct_slice_planner.hpp>
#include <cerrno>
#include <unistd.h>

bool read_pair(int fd, direct_io::AlignedIoArena& arena,
               void (*consume)(std::span<const std::byte>)) {
    auto view = direct_io::DirectSlicePlanner::try_acquire(arena, 4095, 2, 4096);
    if (!view) return false;

    ssize_t count;
    do {
        count = ::pread(fd, view.raw_base(), view.raw_len(),
                        static_cast<off_t>(view.aligned_offset()));
    } while (count < 0 && errno == EINTR);

    if (count < 0 || !view.payload_available(static_cast<std::size_t>(count))) return false;
    consume(view.payload());
    return true;
}
```

Construct an arena once, for example `direct_io::AlignedIoArena arena(65536, 32);`. On Linux, open the file with `O_DIRECT` for direct reads. On Windows, use `FILE_FLAG_NO_BUFFERING` and pass the raw buffer and aligned position to `ReadFile`. Check the volume's actual alignment requirements and the OS limits for offsets and transfer sizes. The file test shows both paths.

## Contract

- `AlignedIoArena(block_size, block_count)` uses `VirtualAlloc` or `posix_memalign` for one contiguous slab. Choose a positive multiple of 4096, such as 4 KiB, 64 KiB, 512 KiB or 2 MiB. Invalid dimensions throw `std::invalid_argument`, sizes beyond `PTRDIFF_MAX` throw `std::length_error`, and allocation failure throws `std::bad_alloc`.
- `arena.try_acquire()` returns a move-only `IoLease` for one whole block or an empty lease when exhausted. A mutex guards a preallocated stack of free indices. Acquire and release each do O(1) work. They can contend for the mutex and never wait for capacity. `available()` is a snapshot. Planning, leasing, slicing and returning blocks allocate no heap memory.
- `DirectSlicePlanner::plan(offset, length, sector)` rounds the start down and the exclusive end up to a 512- or 4096-byte boundary. The default is 4096. A `ReadPlan` exposes `aligned_offset`, `aligned_length`, `head_pad`, `payload_len` and `tail_pad`. An unsupported sector yields `invalid_sector`. If either exclusive end exceeds `UINT64_MAX`, the error is `overflow`.
- `DirectSlicePlanner::try_acquire(arena, offset, length, sector)` checks that the expanded read fits one block before taking it. Inspect `view.error()` for `block_too_small` or `exhausted`. Zero length succeeds with a rounded-down offset, no padding, null pointers and no lease.
- `raw()` spans exactly the expanded read. `payload_ptr() == raw_base() + head_pad()` for a nonempty view. Reused memory is uncleared. Check completion with `payload_available(bytes_read)` before consuming `payload()`. A short read may omit tail padding.
- Keep the move-only view alive until the I/O and all users of its spans finish. Leases keep the slab alive even after the arena handle is destroyed. Destruction, move assignment and `reset()` return the previous block. Moved-from and reset views report `inactive`.

## Build and verify

Use CMake 3.20 or newer. Link `direct_io::arena` from a parent project with `add_subdirectory`. The commands use this workspace's `oss-build-slot` wrapper, which can be omitted on a standalone checkout.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/arena_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DARENA_SANITIZERS=ON -DCMAKE_CXX_COMPILER=clang++-18
oss-build-slot cmake --build build-asan -j1
ASAN_OPTIONS=detect_leaks=1 oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

For a multi-configuration Windows generator, pass `--config Release` to the build and `-C Release` to CTest. The sanitizer commands target Linux. Set `BUILD_TESTING=OFF` and `ARENA_BUILD_BENCHMARK=OFF` to build only the library.

The eight tests cover slab boundaries, overflow, independent sector arithmetic, lease lifetimes, mock short reads, temporary files, allocation counts and concurrent ownership. The file test always checks buffered reads and reports when the filesystem rejects opening a direct handle. Use verbose CTest output to see which path ran.

## Release benchmark

Measured on Linux x86-64 with four available CPUs. Each entry is the median of three trials of 131,072 acquire, slice and release operations. Four workers share a four-block arena for the throughput run. Timing excludes request generation, thread creation and disk I/O.

| Block KiB | Sector B | 1 thread ns/op | 4 threads ops/s | Payload / read | Payload / block | Rejected |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 512 | 22.3 | 11,488,623 | 79.39% | 46.96% | 6.18% |
| 4 | 4096 | 28.5 | 11,455,800 | 33.33% | 33.33% | 49.92% |
| 64 | 512 | 28.0 | 11,078,560 | 98.46% | 49.75% | 0.33% |
| 64 | 4096 | 22.6 | 11,268,128 | 88.67% | 48.37% | 3.19% |
| 512 | 512 | 22.4 | 11,407,494 | 99.81% | 50.07% | 0.06% |
| 512 | 4096 | 22.9 | 16,604,485 | 98.46% | 49.89% | 0.40% |
| 2048 | 512 | 27.5 | 10,882,346 | 99.95% | 49.82% | 0.01% |
| 2048 | 4096 | 22.7 | 11,019,203 | 99.61% | 49.79% | 0.10% |

Seed `0x41ee` generates offsets below 64 GiB and lengths from one byte through the block size, both uniform. Each case times 16,384 accepted requests repeatedly. Rejected requests would exceed one block after alignment. The two utilization columns divide total payload bytes by total aligned read bytes and by total leased capacity, respectively.

## License

[MIT](LICENSE)
