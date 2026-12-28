# avx-q6k-lmhead

MIT-licensed, dependency-free C++20 vocabulary projection for 1–8 activation
rows. Compute all logits or stream the best K per row. Both entry points
quantize activations to Q8_K once and allocate no heap storage.

## Build and test

Use CMake 3.20+ with GCC, Clang or modern MSVC. CMake probes the compiler
for each x86 kernel and keeps ISA flags off the baseline code. Runtime
dispatch checks CPUID and OS support for YMM state, preferring AVX-VNNI,
then AVX2, then scalar. Use `-DQ6K_SIMD=OFF` for a scalar-only build.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j2
ctest --test-dir build -C Release -j2 --output-on-failure
./build/bench_q6k_lmhead
```

Visual Studio places the executable in `build/Release`. To run the separate
ASan and UBSan suite with GCC or Clang on Linux, use

```sh
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DQ6K_SANITIZE=ON -DQ6K_BUILD_BENCHMARK=OFF
cmake --build build-asan -j2
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-asan -j2 --output-on-failure
```

CTest skips unavailable ISA tests. It checks packed bytes, the FP32 oracle,
invalid inputs, bitwise scalar parity and streaming results against a full
sort for every M, including ties and K equal to the vocabulary size.

## Use

Link the CMake target `avx-q6k-lmhead`. This example selects eight tokens
from one activation row and a contiguous packed weight matrix.

```cpp
#include "avx_q6k_lmhead.hpp"
#include <array>

bool select_eight(std::span<const q6k::BlockQ6K> weights,
                  std::span<const float, 2048> x,
                  std::span<q6k::TopKEntry, 8> out) {
    constexpr auto blocks = 2048 / q6k::QK_K;
    q6k::LmHeadView view{std::as_bytes(weights), 32768, 2048,
                         blocks * sizeof(q6k::BlockQ6K)};
    std::array<q6k::BlockQ8K, blocks> scratch;
    return q6k::lmhead_topk_q6k(view, 1, x, scratch, out, 8);
}
```

- `LmHeadView` borrows native-endian bytes. Each row holds H / 256 blocks
  of 210 bytes. Unaligned starts and padding between rows are supported.
  The view validates dimensions, stride and extent. Supply finite model scales.
- `pack_q6k` packs signed codes in [−32, 31]. `quantize_q6k` fits signed
  16-weight scales and rounds the block scale to binary16.
  `dequantize_q6k` reconstructs FP32 weights. `quantize_q8k` produces
  292-byte activation blocks including signed group sums.
- Supply disjoint row-major buffers for finite FP32 input [M, H], scratch
  [M, H / 256] and either FP32 logits [M, vocab] for `lmhead_gemv_q6k` or
  entries [M, K] for `lmhead_topk_q6k`. Both use the same integer block dots
  and FP32 accumulation order. Calls return false for invalid shapes,
  insufficient capacity or an unavailable explicit backend.
- Streaming uses the output as a heap, with a 2 KiB logit tile. The optional
  chunk size bounds rows per tile from above, capped at 64. Results sort by
  descending logit, then ascending token ID. Any K from 1 through vocab works.

## Measurements

AMD Ryzen 7 5800X virtual machine, one thread, GCC 13.3 `-O3`, AVX2.
Medians of 11 timed runs after warmup on synthetic packed weights with K = 8.
Full includes GEMV and selection over materialized logits. Streaming applies
the same selector per tile. Speedup is full time divided by streaming time.
Effective GB/s counts the packed matrix once per call, independent of M.

| Vocab | H | M | GEMV ms | Full ms | Full GB/s | Stream ms | Stream GB/s | Speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32768 | 2048 | 1 | 2.912 | 2.945 | 18.69 | 2.946 | 18.69 | 1.000× |
| 32768 | 2048 | 4 | 5.529 | 5.629 | 9.78 | 5.634 | 9.77 | 0.999× |
| 32768 | 2048 | 8 | 10.233 | 10.407 | 5.29 | 9.873 | 5.58 | 1.054× |
| 131072 | 4096 | 1 | 23.390 | 23.488 | 18.75 | 23.582 | 18.68 | 0.996× |
| 131072 | 4096 | 4 | 45.174 | 45.511 | 9.68 | 46.095 | 9.55 | 0.987× |
| 131072 | 4096 | 8 | 95.079 | 95.740 | 4.60 | 76.621 | 5.75 | 1.250× |

Timing varies with system load. At M = 8 and vocab = 131072, streaming
eliminates the 4 MiB full-logit buffer. The 64 returned entries occupy 512
bytes, in addition to the fixed tile and shared activation scratch.
