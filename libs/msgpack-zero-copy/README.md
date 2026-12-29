# msgpack-zero-copy

A header-only C++20 MessagePack codec for inference RPCs. It uses only the standard
library and is [MIT licensed](LICENSE). Copy [the header](include/msgpack/msgpack.hpp)
into your include tree, or use `add_subdirectory(msgpack-zero-copy)` and link
`msgpack::msgpack`. The library targets C++20 on GCC, Clang and MSVC.

## Encode and read one frame

```cpp
#include <msgpack/msgpack.hpp>
#include <array>

int main() {
    using namespace msgpack;
    std::array<std::byte, 128> storage{};
    MsgPackWriter w(storage);
    if (w.write_map_header(1) != ErrorCode::Ok ||
        w.write_string("method") != ErrorCode::Ok ||
        w.write_string("infer") != ErrorCode::Ok) return 1;

    MsgPackReader r(w.written());
    std::uint32_t pairs = 0;
    std::string_view key, method;
    if (r.read_map_header(pairs) != ErrorCode::Ok || pairs != 1 ||
        r.read_string(key) != ErrorCode::Ok || key != "method" ||
        r.read_string(method) != ErrorCode::Ok || !r.at_end()) return 2;
    return method == "infer" ? 0 : 3;
}
```

- **Lifetime.** The reader borrows a `std::span<const std::byte>`. Strings, binary
  data and extension payloads point into that storage. Keep it alive and unchanged
  while using the reader or views. Strings preserve bytes without UTF-8 validation.
  Extension types are signed 8-bit codes with opaque payloads.
- **Parsing.** Use `peek_type()` to inspect a tag and `skip_value()` to consume a
  whole subtree. Array headers count elements and map headers count pairs.
  Header reads check that the minimum number of child bytes fits. Read or skip
  every child to validate it. For a single frame, check `at_end()` afterward.
  Failed operations preserve the cursor and outputs.
- **Limits.** Reading and skipping use a fixed stack with a maximum of 64 nested
  containers. Pass a lower limit as the second reader argument. Oversized limits
  clamp to 64. Length checks use the remaining input, including space owed to
  siblings. The reader and fixed writer allocate no heap memory.
- **Writing.** A span writer returns `ErrorCode::BufferTooSmall` without writing
  any part of the failed operation. A `std::vector<std::byte>` writer appends and
  may throw on allocation failure. Leave the vector under its control. Growth
  can invalidate earlier views. `written()` covers only the bytes this writer added.
  Supply exactly the declared children after writing each container header.
- **Wire format.** The writer uses the shortest integer and length encodings,
  fixed extensions where possible, and big-endian fields. Float and double
  preserve their respective IEEE 754 widths. The reader accepts wider legal
  encodings and checks ranges when reading between signed and unsigned types.

## Build and verify

Use CMake 3.21 or later. The following commands target a single-configuration build.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_msgpack

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=RelWithDebInfo -DMSGPACK_SANITIZERS=ON
cmake --build build-sanitize -j1
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-sanitize -j1 --output-on-failure
```

CTest covers wire boundaries, nested RPCs, truncation, invalid tags, impossible
sizes and depth limits. It also checks all 256 tags and 20,000 deterministic
mutations. The mutation test took 0.02 s in GCC 13.3 Release and 0.08 s with
Clang 18.1 ASan and UBSan on Linux x86-64.

## Microbenchmark

Measured on Linux x86-64 with GCC 13.3, `-O3`, using the median of seven runs
of 200,000 messages after warmup. Each 1,358-byte request carries metadata
and eight sequences of 32 packed 32-bit token IDs.

| Operation | M msgs/s | GB/s | ns/msg |
| --- | ---: | ---: | ---: |
| Encode into a fixed buffer | 14.56 | 19.77 | 68.68 |
| Zero-copy decode | 4.11 | 5.58 | 243.15 |

The benchmark cycles through 64 in-memory frames. Decode checks the fields,
borrows each token buffer and samples its first byte. GB/s counts complete wire
bytes. Results exclude transport and inference time.
