# draft-mla-window-attn-avx2

Single-threaded C++20 window attention for a draft model on x86-64 with AVX2 and FMA.
The library has no external dependencies. The caller supplies projected Q, K and V.
The kernel evaluates every visible token in `softmax(Q Kᵀ / sqrt(D) + mask) V`.

## Calling the kernel

Link the CMake target `draft_mla::draft_mla`. This example places two draft tokens
after 126 history tokens in a wrapped BF16 cache.

```cpp
#include <draft_mla/attention.hpp>
#include <array>
#include <vector>

int main() {
    namespace dm = draft_mla;
    constexpr dm::Config c{128, 160, 144, 2, 6, 2, 64, dm::Mask::bidirectional_block};
    std::vector<float> q(c.query_tokens * c.num_q_heads * c.head_dim);
    std::vector<float> out(q.size());
    std::vector<dm::BFloat16> k(c.num_kv_heads * c.capacity * c.head_dim);
    std::vector<dm::BFloat16> v(k.size(), dm::BFloat16::from_float(1.0f));
    alignas(dm::scratch_alignment) std::array<float, 2 * dm::max_window> scratch;
    const dm::KVCache<dm::BFloat16> cache{k, v};
    return dm::attention_forward(c, q, cache, out, scratch) == dm::Status::ok ? 0 : 1;
}
```

- Q and output are packed FP32 tensors shaped `[query_tokens][num_q_heads][head_dim]`.
  K and V are packed `[num_kv_heads][capacity][head_dim]`, both `float`, `BFloat16` or
  `Float16`. The 16-bit aggregates accept raw bits or round to nearest even via `from_float`.
- Use `1 <= query_tokens <= window <= 384`, `window <= capacity` and `first < capacity`.
  Logical token `j` occupies slot `(first + j) % capacity`. Each KV head serves
  `num_q_heads / num_kv_heads` consecutive query heads. Head counts must be positive
  and divide evenly. Any positive head dimension is supported.
- Queries correspond to the newest `query_tokens` slots in logical order. Every query
  sees the preceding history. Causal mode includes queries through the current token.
  Bidirectional mode includes the current and earlier blocks. Blocks start at query
  zero, the final block may be shorter, and `block_size = 0` puts all queries together.
- Supply at least `scratch_floats(c)` floats aligned to 32 bytes. One padded score row
  suffices for equal head counts, two for GQA, up to 3,072 bytes total. Forward makes
  no heap allocations and reads both sides of the ring directly. Each concurrent call
  needs separate scratch and output spans. Writable spans must be disjoint from all
  other spans. Validation errors return a `Status` before writing.

## Numerics

AVX2/FMA computes dot products and weighted sums in FP32, sharing decoded KV vectors
across pairs of query heads. Softmax subtracts the row maximum, uses a range-reduced
degree-seven exponential by default and sums weights in FP64. Pass `ExpMode::standard`
for `std::exp`. The value reduction uses 32-token partial sums independent of ring position.
The scalar `attention_reference` uses FP64 throughout and writes doubles.

Use finite data with FP32 intermediates in range. The absolute error threshold of
`1e-5` applies to the tested inputs. The seeded parity test measured maximum errors
of `1.60e-7` (FP32), `2.10e-7` (BF16) and `2.05e-7` (FP16), rounded up. The reference
reads the same stored KV bits, so these errors exclude input quantization.

## Build and test

Use CMake 3.21+ and a C++20 compiler. Only the kernel translation unit requires AVX2/FMA
flags. Check CPU support before calling it. The commands below use the workspace's
`oss-build-slot` scheduler. Omit that prefix on machines without the scheduler.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/window_attn_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DDRAFT_MLA_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

With a multi-configuration MSVC generator, select x64, build with `--config Release`
and run CTest with `-C Release`. The combined sanitizer option targets Linux.
The nine tests cover decoding, masks, ring rotations, FP64 parity, softmax extremes,
bounds, allocation counting, GQA layout and vector tails.

## Release benchmark

Measured on one logical CPU of a Ryzen 7 5800X under Linux with GCC 13.3, pinned
using `taskset -c 0`. Each call processes one FP32 query token with 16 query heads,
4 KV heads, D = 128, capacity W and first slot floor(W/3).

| W | Scalar µs/token | Scalar GFLOP/s | AVX2 µs/token | AVX2 GFLOP/s | Speedup |
|---:|---:|---:|---:|---:|---:|
| 64 | 143.581 | 3.65 | 19.806 | 26.47 | 7.25× |
| 128 | 287.124 | 3.65 | 40.563 | 25.85 | 7.08× |
| 256 | 495.680 | 4.23 | 70.117 | 29.91 | 7.07× |
| 384 | 743.985 | 4.23 | 106.183 | 29.63 | 7.01× |

The scalar FP32 baseline uses `std::exp` with auto-vectorization disabled. The AVX2
path uses polynomial exp. Both are checked against FP64 before timing. Results are
medians of nine batches in alternating order after ten warmups, with floor(131072/W)
calls per batch. GFLOP/s counts `4 × W × H_q × D` operations for the two products.

MIT licensed. See [LICENSE](LICENSE).
