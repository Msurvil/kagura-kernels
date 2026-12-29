# lz4-weight-block-codec

MIT-licensed, dependency-free C++20 library for independent raw LZ4 blocks and
checksummed weight or KV-cache slabs. Byte shuffling groups the same byte from
each element into a contiguous plane, preserving every bit, including NaN payloads.

## Build and test

Use CMake 3.20+ and a C++20 compiler. The library target is `lz4_weight::codec`.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release --config Release -j1
ctest --test-dir build-release -C Release -j1 --output-on-failure
./build-release/bench_lz4_codec

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=RelWithDebInfo -DLZ4_WEIGHT_SANITIZE=ON
cmake --build build-sanitize -j1
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-sanitize -j1 --output-on-failure
```

The combined ASan/UBSan option requires GCC or Clang. For Visual Studio, run
`build-release/Release/bench_lz4_codec.exe` after the Release build. Disable
`BUILD_TESTING` and `LZ4_WEIGHT_BUILD_BENCH` for a library-only build.

## Using the codec

```cpp
#include <lz4_weight/codec.hpp>
#include <vector>

bool round_trip_bf16(const std::vector<std::uint8_t>& raw) {
    using namespace lz4_weight;
    const auto bound = slab_bound(raw.size());
    if (!bound || raw.size() % 2) return false;

    std::vector<std::uint32_t> hash(hash_entries);
    std::vector<std::uint8_t> frame(bound), work(raw.size()), decoded(raw.size());
    const auto enc = compress_slab(raw, frame, hash, {2, true}, work);
    if (!enc) return false;
    const auto dec = decompress_slab(Input(frame).first(enc.bytes_written), decoded, work);
    return dec && dec.bytes_written == raw.size() && decoded == raw;
}
```

- Reuse disjoint caller-owned buffers. Codec calls allocate no heap memory.
  Compression needs `hash_entries` 32-bit slots (64 KiB). Shuffled slabs also
  need raw-size workspace in each direction. Discard partial output on error.
- `compress_block(src, dst, hash)` and `decompress_block(src, dst)` return
  `Result{error, bytes_written}`. Pass exactly one encoded block and supply
  the output capacity separately. The decoder checks lengths, offsets and
  LZ4 end conditions. Empty input encodes as one zero byte. Raw blocks have no checksum.
- `compress_bound(n)` and `slab_bound(n)` give safe capacities, or zero above
  `0x7e000000` input bytes. Split larger tensors on element boundaries.
- `byte_shuffle` and `byte_unshuffle` take source, destination, element width
  (2 for BF16/FP16 or 4 for FP32) and an optional backend. The `_2` and `_4`
  variants omit width. `Backend::Auto` checks AVX2 support at runtime and
  handles tails with Scalar. Forced AVX2 returns `unsupported_backend` if
  unavailable. Configure `-DLZ4_WEIGHT_ENABLE_AVX2=OFF` for a scalar build.

## Slab format

Each slab is a custom 14-byte header followed by one raw LZ4 block. Supply its
exact encoded length. Integers in the header are little-endian.

| Offset | Bytes | Field |
|---|---|---|
| 0 | 4 | ASCII `L4W1` |
| 4 | 4 | Uncompressed byte count |
| 8 | 1 | Element width of 1, 2 or 4 bytes |
| 9 | 1 | Shuffle flag of 0 or 1, always 0 for INT8 |
| 10 | 4 | CRC-32C of bytes 0–9 followed by the encoded block |

The decoder checks the header and CRC before writing output, then enforces the
declared size. CRC-32C detects accidental corruption and provides no authentication.

## Measurements

AMD Ryzen 7 5800X, GCC 13.3, `-O3`, AVX2, one thread. Each row uses 4 MiB of
seeded, approximately normal weights. Speeds are median uncompressed MB/s over
nine warm runs. Ratio is original size divided by encoded size. Slab timings
include the checksum and, for floating-point formats, both paths include the
corresponding shuffle or unshuffle.

| Type | Raw LZ4 ratio | Shuffled ratio | Shuffle encode / decode | Slab encode / decode |
|---|---:|---:|---:|---:|
| BF16 | 0.9961× | 1.2333× | 610 / 1,914 | 511 / 1,181 |
| FP16 | 0.9961× | 0.9961× | 8,306 / 21,869 | 1,932 / 2,243 |
| FP32 | 0.9961× | 1.1018× | 1,139 / 3,508 | 808 / 1,541 |
| INT8 | 0.9961× | — | — | 2,038 / 2,372 |

Shuffling reduced the encoded BF16 and FP32 sizes by 19.2% and 9.6% relative
to raw LZ4. FP16 and INT8 expanded by about 0.4% on this distribution. Measure
your own checkpoints before choosing a layout.
