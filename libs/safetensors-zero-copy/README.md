# safetensors-zero-copy

An [MIT-licensed](LICENSE) C++20 static library with no external dependencies. Parse a SafeTensors file in memory, validate its tensor ranges, and plan 4 KiB aligned reads. Parsing never reads or copies tensor payloads.

## Use

Link `safetensors::zero_copy` after `add_subdirectory(safetensors-zero-copy)` or, for an installed build, `find_package(safetensors-zero-copy CONFIG REQUIRED)`.

```cpp
#include <safetensors/safetensors.hpp>
#include <array>

namespace st = safetensors;

st::Result<st::ReadPlan> plan_layer(std::span<const std::byte> bytes) {
    auto parsed = st::parse(bytes);
    if (auto* error = std::get_if<st::Error>(&parsed)) return *error;
    const auto& file = std::get<st::FileView>(parsed);
    const std::array<std::string_view, 2> names{"weight", "bias"};
    return st::plan_tensors(file, names, {.max_gap_bytes = 4096, .max_io_bytes = 65536});
}
```

**Keep the full file buffer or mapping alive and unchanged while using the view.** The move-only `FileView` owns descriptors, shape vectors and decoded escapes. Unescaped strings and `Tensor::bytes` borrow the input. Keep the view alive for all returned pointers and strings. Read plans own their mappings.

- `file.find(name)` and `file.find_metadata(key)` return pointers or null. Entries are sorted by decoded UTF-8 key. `Error::position` gives the file cursor at detection or the request index during planning.
- The 8-byte little-endian length covers the JSON header including padding. The header starts with `{` and allows trailing JSON whitespace. The fixed-depth reader rejects duplicate decoded keys, invalid UTF-8 or escapes, unknown fields, and non-string metadata.
- Supported dtypes are `BOOL`, `U8`, `I8`, `F8_E4M3`, `F8_E5M2`, `I16`, `U16`, `F16`, `BF16`, `I32`, `U32`, `F32`, `I64`, `U64`, and `F64`. An empty shape denotes a scalar. Any zero dimension yields zero bytes.
- `ParseOptions` defaults to 100,000,000 header bytes, 1,000,000 total tensors and metadata pairs, and rank 1,024. Byte counts and bounds are always checked. Gaps and unused payload bytes are allowed. Set `check_overlap = false` to permit aliased payloads.

## Read plans

`Tensor::file_range` and `plan_reads(ranges, file_size, options)` use absolute half-open file offsets. `plan_tensors` resolves names first. Empty requests need no reads. Overlapping and repeated requests share segments.

The planner rounds outward to 4,096-byte sectors, merges gaps between aligned ranges up to `max_gap_bytes` (default 0), and splits at `max_io_bytes` (default 8 MiB, a positive sector multiple). Output limits default to one million segments and one million slices.

The caller supplies aligned buffers and performs I/O. Issue each read at `Segment::offset` for `size` bytes. The final sector may extend past EOF. Check that at least `valid_bytes` arrived before using its slices. Each slice maps `size` bytes from `segment_index` at `offset_in_segment` to `request_index` at `offset_in_request`. Slices follow request order.

`stats.requested_bytes` counts repeats. `stats.amplification()` divides aligned `io_bytes` by `unique_bytes` and returns 0 for an empty plan.

## Build and verify

Use CMake 3.21+ and a C++20 compiler. The commands below use a single-configuration generator. For Visual Studio, pass `--config Release` at build time and `-C Release` to CTest.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j2
ctest --test-dir build-release -j2 --output-on-failure
./build-release/bench_safetensors

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=RelWithDebInfo -DSAFETENSORS_SANITIZE=ON
cmake --build build-sanitize -j2
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-sanitize -j2 --output-on-failure
```

CTest covers all dtypes, malformed files, 1,000 randomized planner batches and 20,000 deterministic mutations with a two-second timeout. The mutation run took 0.0031 s in release. GCC 13.3 release and Clang 18.1 ASan + UBSan passed on Linux x86-64. MSVC was unavailable for testing.

## Microbenchmark

GCC 13.3, `-O3`, Linux x86-64. Medians of seven samples after warm-up using [synthetic fixtures](tests/fixture.hpp). Parse timing includes validation and destruction. Throughput counts padded header bytes in decimal MB. Each planner batch uses 128 preselected ranges, a 4 KiB gap limit and a 64 KiB read limit, excluding name lookup and disk I/O.

| Tensors | Header bytes | µs/parse | MB/s | µs/batch |
| ---: | ---: | ---: | ---: | ---: |
| 500 | 40,152 | 84.27 | 476.48 | 1.83 |
| 2,000 | 163,456 | 385.08 | 424.47 | 2.21 |
| 10,000 | 838,928 | 2,952.50 | 284.14 | 2.41 |
