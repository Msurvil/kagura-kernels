# vnni-table-mxfp8-row-dequant

`vnni-table-mxfp8-row-dequant` is a standalone MIT-licensed C++20 library for
OCP MXFP8 row dequantization. It supports `E4M3fn` values with one `E8M0`
power-of-two scale per 32 values, binary32 and BF16 output, and an
allocation-free weighted gather-add operation.

The supported shape is a row dimension from 1280 through 5120, inclusive, in
32-value increments, with one through eight rows per batch. The public
functions ignore invalid shapes and null pointers, which makes shape validation
safe at API boundaries.

## Build and test

```sh
cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure
```

The scalar reference is always available. On x86, `kernel_avx2.cpp` is built
with AVX2 and FMA and selected only after CPUID and operating-system state
checks. `kernel_vnni.cpp` is a separate AVX-VNNI translation unit. AVX-VNNI
support is reported by `avxvnni_supported()` using CPUID leaf 7, subleaf 1,
EAX bit 4. No heap storage is used by any hot-path function.

## API sketch

```cpp
#include "vnni_table_mxfp8_row_dequant.hpp"

using namespace vnni_table_mxfp8;
dequantize_rows(packed, scales, row_dim, batch, fp32_output);
dequantize_rows_bf16(packed, scales, row_dim, batch, bf16_output);
weighted_gather_add(packed, scales, weights, row_dim, batch,
                    indices, index_count, destination);
```

`packed` is row-major with `batch * row_dim` bytes. `scales` is row-major with
`batch * row_dim / 32` bytes. The gather operation adds each weighted row value
to its corresponding destination entry and leaves entries for out-of-range
indices unchanged.

The E8M0 decoder follows the OCP finite-no-infinity encoding. Codes `0x00`
through `0xfe` represent powers from `2^-127` through `2^127`, and `0xff`
represents NaN.

## Benchmark

The benchmark uses an 8 x 5120 workload and 1200 iterations. Results below are
from the repository's Release build on an AMD Ryzen 7 5800X host.

| Path | GB/s |
| --- | ---: |
| Scalar | 0.734 |
| AVX2+FMA | 2.544 |

Run `build-rel/vnni_table_mxfp8_bench` to refresh the two measured values for a
different machine.
