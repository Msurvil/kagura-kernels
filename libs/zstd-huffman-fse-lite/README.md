# zstd-huffman-fse-lite

A zero-dependency C++20 static library for lossless coding of byte blocks, including
quantized weights and codebook indices. [MIT licensed](LICENSE). The library uses
its own versioned frames. Zstandard frames and external FSE streams are outside
the format.

- `HuffmanCodec` uses binary package-merge to limit canonical code lengths,
  packs each length into four bits, and decodes with one lookup per symbol
  in a table of `1 << max_bits` entries.
- `TansCodec` assigns each observed symbol at least one slot, then allocates
  the remaining slots by largest marginal gain in log likelihood. Frequencies
  sum to `1 << table_log`. An odd stride spreads symbols across the table.
  Encoding visits the input backward and decoding emits bytes in input order.

## Use

With CMake 3.21+ and a C++20 compiler (GCC, Clang or MSVC), add this directory
with `add_subdirectory` and link `zhl::zhl`.

```cpp
#include <zhl/entropy.hpp>

int main() {
    zhl::Bytes indices(4096, 0);
    indices[30] = 7;
    auto frame = zhl::TansCodec{11}.encode(indices);
    auto result = zhl::TansCodec::decode(frame, indices.size());
    return result == indices ? 0 : 1;
}
```

Both classes accept a width from 1 to 12. Defaults are 12 for Huffman and 11
for tANS. Invalid settings throw `std::invalid_argument`. The input type is
`std::span<const std::uint8_t>`. Split inputs larger than 64 MiB into blocks
to avoid `std::length_error`. Decode one complete frame at a time. The optional
second argument lowers the 64 MiB output limit. Invalid or oversized frames
return `std::nullopt`. An empty input round-trips to an engaged empty vector.

### Frame v1

A six-byte header holds the codec byte (`H` or `T`), version and mode nibbles,
and little-endian 32-bit original size. Mode 0 stores raw bytes, 15 stores one
repeated byte, and 1–12 specify the coding width. The encoder falls back to raw
if the alphabet exceeds table capacity or coding saves no space. A little-endian
32-bit FNV-1a checksum covers the header and body for accidental error detection.

Coded bodies start with the symbol count minus one, then a sorted byte list
for fewer than 32 symbols or a 256-bit bitmap. The remaining fields form a
bit stack with a final one-bit marker. The decoder reads the model first,
then the payload. tANS infers the final frequency from the table size and
checks the terminal state. Both decoders require exact bit consumption.
[Byte fixtures](tests/test.hpp) pin the v1 format.

## Build and verify

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j1
ctest --test-dir build -j1 --output-on-failure
./build/bench_entropy

cmake -S . -B build-san -DCMAKE_BUILD_TYPE=RelWithDebInfo -DZHL_SANITIZE=ON -DCMAKE_CXX_COMPILER=clang++-18
cmake --build build-san -j1
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-san -j1 --output-on-failure
```

## Measurements

GCC 13.3, Linux x86-64, Release (`-O3`). Median of seven calls after warm-up
on 1 MiB of rounded Gaussian weights and a repeated synthetic English paragraph.
Throughput uses decimal MB of original data per second and includes table
construction and checksums. Rates include the entire frame. H is empirical
zero-order Shannon entropy in bits per symbol.

| Input | Codec | H | Bits/symbol | Encode MB/s | Decode MB/s |
|---|---|---:|---:|---:|---:|
| Weights | Huffman | 5.2175 | 5.2649 | 170.1 | 250.1 |
| Weights | tANS | 5.2175 | 5.2334 | 174.4 | 244.1 |
| Text | Huffman | 4.2467 | 4.2925 | 470.4 | 341.1 |
| Text | tANS | 4.2467 | 4.2469 | 177.0 | 314.0 |

Across 1 MiB Zipfian, Gaussian and 99% dominant-symbol tests at table logs
10 and 11, the largest tANS excess over H was 0.74%. On the dominant-symbol
sample, default tANS used 0.1101 bits/symbol and Huffman used 1.0290.
Clang 18 ASan and UBSan passed all five suites, including 10,000 mutations in
0.067 s. The fuzz test repairs checksums on 80% of cases to reach deeper
validation paths. Some repaired streams are valid alternate messages.
