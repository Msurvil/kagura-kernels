# ngram-mxfp8-separate-scale-io

An MIT-licensed C++20 library for batched N-gram lookups from two external
binary tensors. It has no runtime dependencies beyond the standard library
and operating system. Link the CMake target `ngram_mxfp8`.

## File format

Supply positive `V` and `D`, with `D` divisible by 32. Each file starts at
byte zero, contains tightly packed rows without a header, and ends with zero
padding to the next 4096-byte boundary. An aligned payload needs no padding.

| Tensor | Shape | Byte range for row r, end exclusive |
| --- | --- | --- |
| E4M3 codes | [V, D] | [rD, (r+1)D) |
| E8M0 scales | [V, D/32] | [rD/32, (r+1)D/32) |

`layout.slice(tensor, r)` returns the exact bytes and the enclosing aligned
window. For D = 96, code row 42 begins at byte 4032 and spans two sectors.
Its window covers bytes [0, 8192) and `slice_offset()` is 4032.

Each scale byte `s` multiplies 32 consecutive E4M3 values by `2^(s-127)`.
Scale 255 or code magnitude 127 produces the FP32 quiet NaN `0x7fc00000`.
E4M3 includes ±448 and signed zero. Decoding preserves subnormals and
produces signed infinity on overflow.

## Using the reader

```cpp
#include <ngram/reader.hpp>
#include <array>

int main() {
    using namespace ngram;
    SeparateScaleLayout layout(4096, 96);
    DiskBlockFile codes("codes.bin"), scales("scales.bin");
    CoalescedReadPlanner planner(layout, 4);
    TableIoReader reader(layout, {codes}, {scales}, 4, 8192);

    const RowId ids[]{4095, 42, 0, 42};
    const auto& plan = planner.plan(ids, 0);
    std::array<float, 4 * 96> output{};
    reader.read_decoded(plan, output);
}
```

Rows appear in request order, including duplicates. For byte-exact extraction
use `reader.read_raw(plan, code_output, scale_output)` with disjoint buffers
of at least `N * D` and `N * (D/32)` bytes for a batch of N requests.

The planner sorts indices when needed, groups duplicate IDs and merges each
tensor's aligned windows independently. Overlapping and adjacent windows
always merge. A positive `max_gap_bytes` also bridges holes up to that many
bytes between windows. Each larger hole requires a new extent. Planning is
linear for sorted batches and O(N log N) otherwise. Each extent indexes
`plan.rows()`, whose scatter instructions hold offsets relative to the two
extents and a slice of `plan.destinations()` for the original output slots.
The planner owns the plan until its next successful call.

The reader's last two arguments bound the batch size and the largest extent
in bytes. Reserve a positive sector multiple at least as large as
`plan.max_extent_bytes()`. The reader reuses one aligned buffer and
`max_batch * (D/32)` scale bytes. Successful planning, loading and decoding
allocate no heap memory after setup. Use separate planners and readers for
concurrent batches. Oversized plans or outputs with insufficient space fail
before I/O. Discard partial output after an I/O or integrity exception.

## Backends and integrity

`DiskBlockFile` defaults to buffered reads. Pass `IoMode::direct` to request
Linux `O_DIRECT` with `pread` or Windows `FILE_FLAG_NO_BUFFERING` with
`ReadFile`. Direct mode requires storage that accepts 4 KiB alignment and
reports errors if unsupported. `MemoryBlockFile` borrows a byte span and
enforces the same read alignment. Keep files, backing storage and optional
checksums alive and unchanged for the reader's lifetime.

Construction checks both file lengths and reads each padded final sector
to verify zero padding. Short reads fail. Every byte pattern is a possible
payload, so detecting arbitrary payload damage requires independent integrity
data. Pass `{codes, code_crc}` and `{scales, scale_crc}` as sources for CRC-32
checks on every sector read, including gaps. Each optional span contains one
trusted `uint32_t` per sector in order, computed with `ngram::crc32` over
4096 bytes including padding.

## Build and test

Use CMake 3.20 or later. These Linux commands use the workspace build-slot
wrapper. Omit the `oss-build-slot` prefix on standalone systems.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/separate_scale_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_CXX_COMPILER=clang++-18 -DCMAKE_BUILD_TYPE=Debug -DNGRAM_SANITIZERS=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

For a multi-configuration Windows build use `--config Release` when building
and `-C Release` with CTest. The sanitizer option targets Linux GCC and Clang.

## Benchmark

Measured on Linux x86-64 with GCC 13.3 in Release mode. Times and throughput
are medians of three runs. The memory backend uses V = 65,536 and D = 384.
Each of 32 seeded batches shuffles 128 groups of six consecutive IDs plus
two repeats per group, averaging 764.19 unique rows per 1,024 requests.

| Gap (bytes) | Extents/batch | Reduction | MiB read/batch | Plan (µs/batch) | Decoded MB/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 171.03 | 8.94× (88.81%) | 1.13 | 43.82 | 7,392.11 |
| 8,192 | 130.97 | 11.67× (91.43%) | 1.34 | 43.93 | 7,258.37 |

Reduction divides two reads per unique ID by the combined planned extent
count. Throughput counts every requested FP32 output byte, including repeats,
in decimal MB per second. It covers in-memory reads, decoding and scatter
after warmup, excluding planning, checksums and physical disk latency. The
larger gap saved about 40 reads per batch while fetching 0.21 MiB more.
