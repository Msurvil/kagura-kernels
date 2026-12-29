# weight-pack-interleave-avx2

A standalone C++20 library for packing opaque quantized weight blocks. An AVX-VNNI GEMV or GEMM kernel can load consecutive rows for one activation block, then advance to the next K block without gathering weights. Packing preserves every input bit. The library needs no external dependencies and uses caller-owned storage.

## Use

Link `wpk::wpk` with CMake and include `<wpk/pack.hpp>`. This example packs five rows of three 17-byte blocks, two K blocks per tile.

```cpp
#include <wpk/pack.hpp>
#include <array>
#include <memory>
#include <vector>

int main() {
    constexpr wpk::Shape shape{5, 3, 17, 4, 2};
    std::array<std::byte, 5 * 3 * 17> raw{}, restored{};
    wpk::Layout layout{};
    if (wpk::describe(shape, layout) != wpk::Status::ok) return 1;

    std::vector<std::byte> storage(layout.packed_bytes + 63);
    void* base = storage.data();
    auto capacity = storage.size();
    if (!std::align(64, layout.packed_bytes, base, capacity)) return 1;
    std::span packed{static_cast<std::byte*>(base), layout.packed_bytes};
    if (wpk::pack(shape, raw, packed) != wpk::Status::ok) return 1;
    if (wpk::unpack(packed, restored) != wpk::Status::ok) return 1;
    return raw == restored ? 0 : 1;
}
```

For an existing buffer, `wpk::inspect(packed, layout)` validates both checksums and returns the dimensions and sizes. The block at `(row, k)` starts at `packed.data() + wpk::header_bytes + layout.offset(row, k)`. Indices must be in range. Validate once before reusing a packed matrix in a compute loop.

All operations are `noexcept` and allocate nothing. Only the required prefixes of the spans are used. Those prefixes must be disjoint. Size, overlap or validation errors leave the destination unchanged. A zero row count or zero K count needs just a header. Layout dimensions and byte counts must fit in `ptrdiff_t`.

## Layout and WPK1

`Shape` takes `{rows, k_blocks, block_bytes, row_interleave, k_tile_blocks}`. Any positive 32-bit block width is supported, including 17, 34, 50, 66, 82 and 144. The row factor R is 2, 4 or 8.

* Omit the last argument or set it to zero for dense `[ceil(rows/R), k_blocks, R, block_bytes]` order.
* A positive tile width T gives `[group, tile, k_in_tile, lane, byte]` order. Each group has `ceil(k_blocks/T)` tiles. Each tile occupies `round_up(T * R * block_bytes, 64)` bytes. Missing rows, missing K blocks and alignment slack are zero-filled.
* The 64-byte header preserves alignment. Provide a 64-byte-aligned base for absolute tile alignment. Unaligned storage is also safe.

All integer fields are little-endian. CRC32C uses the reflected polynomial `0x82f63b78` with initial and final XOR `0xffffffff`.

| Offset | Field |
| --- | --- |
| 0, 4 | ASCII `WPK1`, header size 64 (u32) |
| 8, 16 | Rows and K blocks (u64 each) |
| 24, 28, 32, 36 | Block bytes, R, T, reserved zero (u32 each) |
| 40, 48 | Tile stride and payload size in bytes (u64 each) |
| 56, 60 | CRC32C of the entire padded payload, then CRC32C of header bytes 0–59 (u32 each) |

## Build and test

Use CMake 3.21+ and a C++20 compiler. The commands below use this workspace's `oss-build-slot` scheduling wrapper. Omit the wrapper on systems without it.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DWPK_SANITIZE=ON -DCMAKE_CXX_COMPILER=clang++-18
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

For MSVC 19.44 use an x64 generator, `--config Release` on the build and `-C Release` on CTest. The combined sanitizer option is for GCC and Clang. The library selects AVX2 with SSE4.2 CRC32C at runtime on supported x86 CPUs. Pass `wpk::Backend::portable` for the reference path or configure `-DWPK_ENABLE_AVX2=OFF` for a portable library.

Eight CTests cover byte order and padding, misaligned round trips, a fixed format fixture, corruption, size and alias checks, backend parity, heap allocation counts and integer GEMV parity.

## Cold-weight GEMV

The x86 benchmark needs AVX2 and CLFLUSH. Run `./build-rel/weight_pack_bench [trials]` (default 31). Each of the 2304 rows contains 5120 signed 8-bit weights in 160 blocks of 32 weights plus a 16-bit integer scale. Scales are 1–16 and activations are 0–127. The AVX2 multiply-adds cannot saturate in this range. Every timed output is checked against a scalar reference with 64-bit accumulation.

The same kernel template handles each layout. For a fixed R only the K step and row pitch change. T is 16, so all layouts read 12,533,760 weight bytes. Before **each** timed GEMV, the benchmark flushes every weight cache line with CLFLUSH and fences. It reuses the activation vector and shuffles case order each trial. Timings exclude packing, flushing and verification.

### Measured results

Linux x86-64 VM reporting a Ryzen 7 5800X, GCC 13.3 Release, single thread pinned with `taskset -c 2 ./build-rel/weight_pack_bench 301`. This host exposed AVX2 and lacked AVX-VNNI. Cold weight loads were induced by cache flushes. DRAM traffic was not measured with hardware counters.

| Layout | Median GEMV | 25th–75th percentile | Speedup vs one row | Speedup vs same R |
| --- | ---: | ---: | ---: | ---: |
| Row-major R=1 | 467.05 µs | 458.84–477.20 µs | 1.000× | — |
| Row-major R=2 | 528.69 µs | 520.48–538.31 µs | 0.883× | — |
| Row-major R=4 | 467.56 µs | 459.63–476.77 µs | 0.999× | — |
| Packed R=2 | 456.13 µs | 447.62–467.00 µs | 1.024× | 1.159× |
| Packed R=4 | 448.45 µs | 439.93–458.18 µs | 1.041× | 1.043× |

Packed R=2 beat the matched two-row kernel in 301 of 301 trials. Packed R=4 beat the four-row kernel in 263 of 301. Speedups divide the baseline median by the packed median. Results depend on the CPU, memory system and competing work.

| Layout | Pack | Unpack |
| --- | ---: | ---: |
| R=2 | 7.121 GB/s | 7.074 GB/s |
| R=4 | 7.813 GB/s | 7.534 GB/s |

Throughput uses raw matrix bytes divided by median time over 15 repetitions, including CRC32C, with no forced eviction between conversions.

Licensed under the [MIT License](LICENSE).
