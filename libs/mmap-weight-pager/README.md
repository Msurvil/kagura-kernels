# mmap-weight-pager

A zero-dependency, MIT-licensed C++20 library for read-only weight files on Linux and Windows.
Map the whole file or slide an independent window through a file using 64-bit byte offsets.

## Build and test

Use CMake 3.20 or newer with GCC, Clang, or MSVC. These commands use a single-configuration generator.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_mmap_pager
```

With Visual Studio, add `--config Release` to the build and `-C Release` to CTest.
Run `build-release/Release/bench_mmap_pager.exe`.

For a separate Linux ASan and UBSan build, select an installed Clang or GCC compiler.

```sh
cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=Debug -DMMAP_PAGER_SANITIZERS=ON -DCMAKE_CXX_COMPILER=clang++-18
cmake --build build-sanitize -j1
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-sanitize -j1 --output-on-failure
```

## Read a tensor block

Link the CMake target `mmap_pager`. Check each `Result<T>` before calling `value()`.
On failure, `error()` identifies the cause, including invalid handles, overflow, bounds, and alignment.

```cpp
#include <mmap_pager/mapped_file.hpp>
#include <numeric>

mmap_pager::Result<double> sum_block(const std::filesystem::path& path, std::uint64_t offset) {
    using namespace mmap_pager;
    auto file = MappedFile::open(path, MapMode::windowed);
    if (!file) return file.error();

    constexpr std::size_t count = 1024;
    auto window = file.value().map_window(offset, count * sizeof(float));
    if (!window) return window.error();
    auto values = window.value().slice_as<float>(0, count);
    if (!values) return values.error();
    return std::accumulate(values.value().begin(), values.value().end(), 0.0);
}
```

- `MappedFile::open(path)` maps the entire file by default. In windowed mode, slice and advise the window directly.
- `map_window(offset, length)` rounds the native start down to the Linux page size or Windows allocation granularity (typically 64 KiB). Window slices start at the requested offset. `mapped_offset()` and `mapped_size()` include the alignment adjustment.
- `slice(offset, bytes)` and `slice_as<T>(offset, count)` return borrowed, read-only spans. Empty files and zero-length ranges through EOF are valid. Typed access checks both the relative offset and the resulting address for alignment. Supply valid native representations of trivially copyable, standard-layout elements in host byte order.
- Windows own their mappings independently of the file handle. Moving transfers ownership. Closing, destroying, or replacing a mapping invalidates its spans. `file.remap(window, offset, length)` preserves the old view on failure. Keep the backing file unchanged while mapped. Truncation can cause a fault even after a successful bounds check.

## Residency hints

On Linux, `advise_sequential()`, `advise_random()`, `advise_willneed()`, and `advise_dontneed()` call `madvise` on the aligned mapping. `resident_pages()` uses `mincore` to count resident pages at the time of the call. Hints provide no guarantee of residency or eviction.

On Windows, `advise_willneed()` uses `PrefetchVirtualMemory` when available. Other hints are successful no-ops because scan flags apply at file open and `DiscardVirtualMemory` requires writable memory. Residency queries on nonempty views return `ErrorCode::unsupported`.

## Sample benchmark

Linux x86-64, 4 KiB pages, GCC 13.3, Release `-O3`. Results are medians of nine batches on a temporary 64 MiB file.

| Slice size | Sequential GB/s | Random GB/s | Remap µs |
| --- | ---: | ---: | ---: |
| 4 KiB | 29.433 | 16.824 | 4.203 |
| 2 MiB | 29.536 | 29.505 | 3.616 |

Each read batch checksums every byte over four warm passes in sequential or seeded shuffled block order. Bandwidth uses decimal GB/s and includes checksum work. Each remap batch averages 1,024 unaligned view replacements, including unmapping the previous view and excluding first access.
