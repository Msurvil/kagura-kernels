# crc32c-xxh3-checksum

A zero-dependency C++20 static library for detecting accidental corruption in
weight shards and KV snapshots. MIT licensed. Both hashers stream without heap
allocation and accept unaligned input.

- **CRC32C** uses the iSCSI Castagnoli polynomial `0x1EDC6F41` (reflected
  `0x82F63B78`). Its scalar path uses slice-by-8 tables. The x86-64 SSE4.2
  path interleaves three independent CRC chains and merges them in byte order.
- **FastHash64** is an original XXH3-style hash with its own digest format.
  It mixes 64-byte stripes into eight lanes using little-endian loads, widened
  products and rotations, then folds the length and tail into a 64-bit avalanche.
  Scalar and AVX2 produce identical values. It is incompatible with XXH3 digests.

Neither checksum authenticates data against deliberate modification.

## Use

Add this directory with `add_subdirectory(crc32c-xxh3-checksum)` and link
`target_link_libraries(your_target PRIVATE checksum::checksum)`.

```cpp
#include <checksum/checksum.hpp>

int main() {
    const auto a = checksum::crc32c("1234", 4);
    const auto b = checksum::crc32c("56789", 5);
    const auto joined = checksum::crc32c_combine(a, b, 5);

    checksum::FastHash64 hash;
    hash.update("1234", 4);
    hash.update("56789", 5);
    return joined == 0xe3069283u && hash.finalize() == 0x145ad1eccac4423bULL ? 0 : 1;
}
```

`Crc32cHasher` and `FastHash64` both provide `update(data, bytes)`, non-consuming
`finalize()`, `reset()` and `backend()`. A null pointer is valid for zero bytes.
One-shot functions are `crc32c` and `fast_hash64`. To join parallel results, pass
two **finalized** CRCs in file order and the **byte length of the second shard**
to `crc32c_combine` or `Crc32cHasher::combine`. GF(2) matrix squaring supports
64-bit lengths without rereading either shard.

The default `Auto` selects a backend once per hasher using cached CPU features.
Pass `Crc32cBackend::Scalar` or `Crc32cBackend::SSE42`, or
`FastHashBackend::Scalar` or `FastHashBackend::AVX2`, to the constructor or as
the last one-shot argument. Unsupported requests fall back to scalar. Configure
with `-DCHECKSUM_ENABLE_X86=OFF` to exclude both accelerated kernels.

## Build and verify

Use CMake 3.21+ and a C++20 compiler. GCC and Clang Release builds use `-O3`.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j1
ctest --test-dir build -C Release -j1 --output-on-failure
./build/bench_checksum
```

With a Visual Studio generator the benchmark is `build/Release/bench_checksum.exe`.
The Linux and Windows CI jobs use the same fixed digest vectors. CTest also
checks every length 0–4099 at offsets 0–15, chunk splits, CRC combination,
dispatch, stripe order and avalanche behavior.

For ASan, leak detection and UBSan on Linux with Clang or GCC, run

```sh
cmake -S . -B build-san -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCHECKSUM_SANITIZE=ON
cmake --build build-san -j1
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-san -j1 --output-on-failure
```

## Measured throughput

Linux x86-64, AMD Ryzen 7 5800X, GCC 13.3 `-O3`, one thread. Values are decimal
GB/s for one-shot calls, median of five timed batches reusing a warm buffer.
They include initialization and finalization and exclude storage I/O.

| Buffer | CRC scalar | CRC SSE4.2 | FastHash64 scalar | FastHash64 AVX2 |
|---:|---:|---:|---:|---:|
| 64 B | 2.59 | 6.72 | 4.75 | 3.59 |
| 4 KiB | 2.57 | 32.01 | 16.42 | 43.70 |
| 64 KiB | 2.55 | 34.59 | 17.24 | 52.63 |
| 4 MiB | 2.59 | 32.08 | 16.86 | 50.07 |

Scalar FastHash64 won the single-stripe case on this CPU. AVX2 was faster at
all three larger sizes. The benchmark marks unsupported paths as unavailable.
