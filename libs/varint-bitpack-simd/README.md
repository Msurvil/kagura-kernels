# varint-bitpack-simd

A zero-dependency C++20 library for token IDs and integer indexes. The library
uses caller-owned spans and allocates no heap memory. Licensed under [MIT](LICENSE).

## Build and test

Use CMake 3.20+ with a C++20 compiler. Only the AVX2 translation unit gets
`-mavx2` or MSVC's `/arch:AVX2`. Runtime detection checks CPU and OS support.
Use `-DVBS_ENABLE_AVX2=OFF` to build just the portable scalar implementation.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j1
ctest --test-dir build -j1 --output-on-failure
./build/bench_bitpack

# GCC or Clang with AddressSanitizer and UBSan
cmake -S . -B build-san -DCMAKE_BUILD_TYPE=RelWithDebInfo -DVBS_SANITIZE=ON
cmake --build build-san -j1
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-san -j1 --output-on-failure
```

With Visual Studio, pass `--config Release` to the build and `-C Release` to
CTest. To embed the library, use `add_subdirectory(varint-bitpack-simd)` and
`target_link_libraries(app PRIVATE vbs::vbs)`.

## Token arrays

```cpp
#include <varint_bitpack_simd.hpp>
#include <array>
#include <vector>

int main() {
    std::array<std::int32_t, 6> ids{42, 45, 45, 51, 52, 54};
    std::vector<std::uint8_t> bytes(vbs::token_bound(ids.size()));
    const auto n = vbs::encode_tokens(ids, bytes);
    if (!n) return 1;
    bytes.resize(n);
    decltype(ids) restored{};
    return vbs::decode_tokens(bytes, restored) && ids == restored ? 0 : 1;
}
```

The stream starts with a canonical unsigned LEB128 count. Each block of up to
128 IDs has a one-byte tag, a ZigZag varint base and a payload. The low six tag
bits hold the width. The high two select minimum-relative offsets (0), sorted
gaps (1) or ZigZag deltas (2). Delta blocks use the first ID as the base and
start with a zero delta. The encoder compares frame and delta byte costs.
Full blocks use `BitPack128`. A short tail stores consecutive LSB-first fields
with zero high padding in the final byte.

Decoding requires the exact output count and rejects truncated or trailing
data. Use disjoint input and output buffers. Discard partial results if a
token or delta operation fails.

## Primitives in namespace `vbs`

- `BitWriter::write(value, bits)` and `BitReader::read(bits, value)` accept
  1–57 bits, LSB first. Out-of-range values or insufficient bytes return
  `false` without changing the cursor or output.
- `encode_varint_u64` and `encode_varint_i64` take a value and byte span.
  Matching `decode_varint_*` functions take a byte span and output reference.
  They return the byte count or zero on failure. Signed values use ZigZag
  followed by unsigned LEB128. Decoders reject overflow and overlong forms.
- `delta_encode` and `delta_decode` convert between signed 32-bit values and
  unsigned differences. Pass `DeltaMode::Monotonic` for nondecreasing values
  starting at or above the supplied previous value (default 0). The default
  ZigZag mode uses modular subtraction for lossless full-range transitions.
- `BitPack128::pack(values, bytes, width)` selects the minimum width 0–32 for
  128 unsigned values. `unpack(bytes, width, values)` reverses it. For frame
  offsets, use `pack_frame` and `unpack_frame` with a `BitPack128::Frame` in
  place of the width. Keep this metadata separately. Each payload occupies
  exactly `16 * width` bytes. The optional last argument selects `Backend::Auto`,
  `Scalar` or `AVX2`. Forcing unavailable AVX2 returns `false`.

Both backends produce identical bytes. Lane `j` contains elements `j + 8*i`
for `i = 0..15`, packed LSB first. Store each group of eight little-endian
32-bit words in lane order, then eight 16-bit words for odd widths.

## Measured performance

GCC 13.3, Release `-O3`, Ryzen 7 5800X, one thread, 1,048,576 integers per
pass. Median of five warmed batches. Rates are **pack / unpack** in billions
of integers per second. Scalar and AVX2 include width selection and a width
byte per block. Codec rates include transforms and headers. The ratio is
original bytes divided by complete encoded stream bytes.

| Synthetic input | Scalar | AVX2 | Codec | Codec GB/s¹ | Ratio |
|---|---:|---:|---:|---:|---:|
| Token IDs 0–50,256 | 1.78 / 1.40 | 9.04 / 12.75 | 0.74 / 2.31 | 2.94 / 9.22 | 1.98× |
| Sorted pages, gaps 1–31 | 2.28 / 1.54 | 10.30 / 15.24 | 0.90 / 1.87 | 3.59 / 7.49 | 6.03× |
| Random walk, steps −3…3 | 2.76 / 1.60 | 10.55 / 15.69 | 0.82 / 1.61 | 3.29 / 6.46 | 9.85× |

¹ GB/s uses four uncompressed bytes per integer. Raw packing uses token IDs,
unsigned page gaps or ZigZag steps respectively. The 10,000-block randomized
test took 0.01 s in this Release run.
