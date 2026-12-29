# flash-decode-cpu

MIT-licensed, standalone C++20 attention for one decode token. The library
requires only the standard library. It supports GQA, MHA and MQA with head
dimensions 64, 128, 192 and 256. All hot paths use caller-owned buffers and
fixed-size stack storage.

## Build and test

Use CMake 3.21+ with GCC, Clang or MSVC. For a single-configuration generator, run

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j2
ctest --test-dir build-release -j2 --output-on-failure
./build-release/bench_flash_decode

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=RelWithDebInfo -DFDC_SANITIZERS=ON
cmake --build build-sanitize -j2
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-sanitize -j2 --output-on-failure
```

The sanitizer option uses GCC or Clang. For Visual Studio, add `--config Release`
to the release build and `-C Release` to CTest. Only the AVX2 translation unit
gets the ISA flags. Automatic dispatch checks CPUID for AVX2, FMA and F16C
and verifies OS support for YMM state. Use `-DFDC_ENABLE_AVX2=OFF` for a
scalar-only build.

## Decode

Link the CMake target `flash_decode_cpu`. The public API is in
[`flash_decode.hpp`](include/flash_decode.hpp).

```cpp
#include "flash_decode.hpp"

fdc::Status decode_one(std::size_t length, std::span<const float> q,
                       const float* k, const float* v, std::span<float> out) {
    const fdc::Params p{.seq_len = length, .n_q_heads = 32, .n_kv_heads = 8,
                        .head_dim = 128, .query = q, .key = k, .value = v,
                        .window_size = 4096, .softcap = 30.0f};
    return fdc::flash_decode(p, out);
}
```

- Query and output are row-major FP32 `[n_q_heads, D]`. Each KV head serves
  `n_q_heads / n_kv_heads` consecutive query heads, a positive integer.
- K and V each have shape `[seq_len, n_kv_heads, D]`. Supply `float` arrays
  for FP32 or `std::uint16_t` bit patterns for `KVType::FP16` or `KVType::BF16`.
  Inputs must be finite. Provide full backing arrays and disjoint output buffers.
- For paging, set `block_table`, `block_size` and physical capacity `num_blocks`.
  Each cache has shape `[num_blocks, block_size, n_kv_heads, D]`. Token `t` uses
  block `block_table[t / block_size]` at offset `t % block_size`.
- A window of W selects the last W tokens. The score is `dot(q,k) / sqrt(D)`,
  optionally transformed by `softcap * tanh(score / softcap)`. Zero disables
  each option independently. An empty sequence returns zeros.

The kernel shares KV loads across up to four query heads. It computes FP64
dot products and updates the running maximum, shifted sum and weighted value
accumulator in tiles of at most 32 tokens. Score storage stays below or equal
to 1 KiB regardless of context length.

## Split-KV

Allocate one `fdc::Split` per worker with an FP32 `partial_out[n_q_heads * D]`
and FP64 `max_logit[n_q_heads]` and `sum_exp[n_q_heads]`. Call
`flash_decode_split_kv(p, i, count, splits[i])` for each zero-based index,
concurrently if desired. The split ranges partition the visible window.
After all calls succeed, invoke
`flash_decode_reduce_splits(p.n_q_heads, p.head_dim, splits, out)`.

For each head the reducer takes the global maximum M, weights each normalized
partial by `sum_exp * exp(max_logit - M)`, and divides by the total weight.
Empty splits contribute zero. FP32 rounding of partials can change the last bits.

## Measurements

One thread on an AMD Ryzen 7 5800X VM, GCC 13.3, `-O3`, AVX2, contiguous
32:8 GQA, D=128, full context, softcap off. Each cell gives **median µs / GB/s**
over 11 warmed batches. Effective bandwidth counts each logical K and V byte
once per decode. Run the benchmark with `--scalar` to force the fallback.

| Tokens | FP32 | FP16 | BF16 |
| ---: | ---: | ---: | ---: |
| 512 | 466.88 / 8.98 | 462.64 / 4.53 | 459.67 / 4.56 |
| 4096 | 4088.56 / 8.21 | 3677.57 / 4.56 | 3691.97 / 4.54 |
| 16384 | 20812.48 / 6.45 | 17182.07 / 3.91 | 17293.47 / 3.88 |

The scalar and AVX2 test matrices each covered 156 cases, including paged
caches and one- and eight-split reductions. Peak absolute error across the
FP64 reference and equivalence checks was `5.96e-8` for each cache type.
