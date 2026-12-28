# gguf-zero-copy-index

A standalone MIT-licensed C++20 library for indexing GGUF v3 and planning sector-aligned reads. The CMake target `gguf::index` uses only the standard library. Include `<gguf/index.hpp>` for the parser or `<gguf/planner.hpp>` for both APIs.

## Index and views

`gguf::parse(file)` takes a `std::span<const std::byte>` over a complete buffer or mapping. For direct I/O, `parse_directory(prefix, file_size)` accepts just the header, metadata and tensor table. It validates absolute tensor ends against the supplied file size. Keep the input alive and immutable while using the index or any borrowed views.

The index owns descriptors and sorted lookup tables. Metadata keys, tensor names, strings and encoded arrays borrow the original bytes. Tensor payloads are never touched. Directory order is preserved and name lookup takes O(log N) comparisons. Scalar reads use the file's byte order and tolerate unaligned input. Both little- and big-endian v3 directories are supported.

- `find_metadata(key)` returns a pointer or null. Use `value->as<std::uint32_t>()`, `value->as<std::string_view>()` or another exact scalar type. A type mismatch returns an empty optional. `value->array()` supplies a cursor with `element_type()`, `remaining()` and `next()`, including for nested arrays.
- `find_tensor(name)` returns a pointer or null. Each tensor has dimensions, a GGML type, a data-relative `offset`, an absolute `file_offset` and a `byte_size`. The [public enum](include/gguf/index.hpp) lists supported layouts. Unknown IDs and incomplete quantization blocks in a row are rejected.
- The parser checks lengths, numeric overflow, alignment, duplicate keys and names, overlapping tensors and file bounds. `general.alignment` must be a power-of-two uint32 and defaults to 32. `Limits` defaults to 2²⁰ entries per table, 2²⁶ aggregate array elements and eight array levels, with a hard cap of 32 levels.
- Check each `Result` before accessing `.value`. Failure returns an `ErrorCode`, a static message and a byte offset for parsing or request index for planning.

## Plan reads

~~~cpp
#include <gguf/planner.hpp>
#include <array>

gguf::Result<gguf::Plan> make_reads(std::span<const std::byte> prefix,
                                     std::uint64_t file_size) {
    auto index = gguf::parse_directory(prefix, file_size);
    if (!index) return {{}, index.error};

    std::array requested{
        index.value.find_tensor("blk.0.ffn_gate.3.weight"),
        index.value.find_tensor("blk.0.ffn_up.3.weight"),
        index.value.find_tensor("blk.0.ffn_down.3.weight")
    };
    // A missing tensor produces an error at its position in requested.
    return gguf::plan_tensors(requested, {.max_gap_bytes = 4096,
                                          .max_io_bytes = 16u << 20,
                                          .max_queue_depth = 16});
}
~~~

Alternatively, call `gguf::plan(slices, options)` with a span of `gguf::Slice{offset, length}` in absolute file bytes. The returned plan owns its data.

1. The planner rounds nonempty slices outward to sectors (default 4 KiB), sorts them and reuses shared sectors. The gap threshold applies to **unread bytes between aligned ranges**. A positive gap is bridged only when the gap and merged length fit their respective limits. Defaults are zero gap and 8 MiB per read. The I/O cap rounds down to a whole sector.
2. `plan.segments()` contains disjoint reads in file order. Submit `plan.batch(i)` for each `i < plan.batch_count()` to bound outstanding reads by queue depth (default 32). The caller supplies suitably aligned buffers and performs I/O. The last read may extend past EOF. Handle short reads and check the valid byte count before exposing each piece.
3. `plan.mappings(i)` gives the ordered pieces of original request `i`. For a piece `m`, use `slabs[m.io_segment_index].subspan(m.offset_within_segment, m.byte_length)` on the completed byte spans. Segment indices are global across batches. Oversized requests can span multiple slabs. Empty requests have no pieces.
4. `plan.metrics()` counts raw requested bytes including repeats, aligned I/O bytes, operations and positive gaps bridged. Read amplification is aligned bytes divided by raw bytes, zero for empty input and potentially below one for overlaps. `max_segments` and `max_mappings` bound output growth.

## Build and verify

~~~sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j2
ctest --test-dir build-release --output-on-failure
./build-release/bench_gguf_index

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_COMPILER=clang++-18 -DGGUF_SANITIZE=ON
cmake --build build-sanitize -j2
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 \
  ctest --test-dir build-sanitize --output-on-failure
~~~

Use CMake 3.20 or newer. For a library-only build set `-DBUILD_TESTING=OFF -DGGUF_BUILD_BENCH=OFF`. All three CTest suites passed with GCC 13.3 Release and Clang 18.1.3 ASan + UBSan. The combined seeded test (20,000 GGUF mutations and 5,000 planner workloads) took 0.02 s in Release and 0.10 s under sanitizers.

## Measurements

GCC 13.3, Release `-O3`, median of seven warm trials on this build machine. Throughput uses synthetic directory bytes. No payload allocation or disk I/O is timed.

| Tensors | Directory bytes | µs per parse | MiB/s | Million tensors/s |
| ---: | ---: | ---: | ---: | ---: |
| 500 | 31,648 | 30.80 | 980.07 | 16.24 |
| 2,000 | 127,228 | 191.44 | 633.81 | 10.45 |
| 10,000 | 639,790 | 1,226.82 | 497.35 | 8.15 |

The MoE benchmark plans gate, up and down Q4_K weights for four experts across eight layers. With 4 KiB sectors, a 4 KiB gap limit, 16 MiB reads and queue depth 16, it planned 96 requests (432 MiB) in **1.64 µs**, producing 32 reads in two batches.
