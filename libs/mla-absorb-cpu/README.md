# mla-absorb-cpu

Zero-dependency C++20 library for single-token Multi-Head Latent Attention (MLA) decode.
Both paths take a shared compressed cache, use FP32 arithmetic and write one output per head.
Decode allocates no heap memory. MIT licensed.

## Why absorption works

For each head, let `c[t]` be the latent row and `p[t]` the rotated RoPE key.
The explicit path reconstructs `k[t] = W_uk c[t]` and `v[t] = W_uv c[t]` for every token.
Two identities move both projections outside the token loop.

```text
q_nopeᵀ (W_uk c[t]) = (W_ukᵀ q_nope)ᵀ c[t]
a = softmax_t(scale * ((W_ukᵀ q_nope)ᵀ c[t] + q_peᵀ p[t]))
Σ_t a[t] (W_uv c[t]) = W_uv (Σ_t a[t] c[t])
```

The absorbed path forms the query once, visits each cache row once across all heads,
and tracks a running maximum, denominator and weighted latent sum per head.
It normalizes before applying `W_uv` once per head. Rounding can differ between paths.

## Build and verify

Use CMake 3.21+ with GCC, Clang or MSVC. Only the SIMD translation unit targets AVX2.
On x86, automatic dispatch checks CPUID for AVX2, FMA and F16C and XCR0 for OS vector
state support. Other targets use scalar code. Set `-DMLA_ENABLE_AVX2=OFF` for scalar only.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j1
ctest --test-dir build -C Release -j1 --output-on-failure
./build/bench_mla_absorb                 # also accepts fp16 or bf16

# Separate GCC or Clang sanitizer build
cmake -S . -B build-san -DCMAKE_BUILD_TYPE=RelWithDebInfo -DMLA_SANITIZE=ON
cmake --build build-san -j1
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-san -j1 --output-on-failure
```

## Calling decode

Link the CMake target `mla::absorb_cpu` via `add_subdirectory` and include `<mla/mla.hpp>`.
For existing contiguous buffers, prepare output and scratch once and reuse them across steps.

```cpp
const mla::Shape s{32, 512, 64, 128, 128, seq_len};  // H, C, R, K, V, T
const mla::Inputs in{q_nope, q_pe, w_uk, w_uv,
                     std::as_bytes(std::span{c_kv}), std::as_bytes(std::span{k_pe}),
                     mla::CacheType::FP32};
std::vector<float> out(s.n_heads * s.d_v);
std::vector<std::byte> scratch(mla::mla_scratch_bytes(s));
const auto status = mla::mla_decode(s, in, out, scratch, mla::Backend::Auto);
```

- Use positive dimensions and dense row-major layout. FP32 tensors are `q_nope[H,K]`,
  `q_pe[H,R]`, `w_uk[H,K,C]`, `w_uv[H,V,C]` and `out[H,V]`.
- Supply already rotated `q_pe` and `k_pe`. Both `c_kv[T,C]` and `k_pe[T,R]` use the same
  native format. For FP16 or BF16 use `uint16_t` storage and helpers in `<mla/float16.hpp>`.
  Attention covers all T rows. The default scale is `1/sqrt(K+R)`. Set `in.scale` at
  construction to override it with a nonzero finite value.
- Keep inputs, output and scratch disjoint. Each concurrent call needs its own output
  and scratch. Scratch accepts any byte alignment and is independent of T. Invalid
  shapes return zero from `mla_scratch_bytes`. Check for `mla::Status::Success` on decode.
- `mla_decode_explicit` takes the same arguments. Forcing `Backend::AVX2` on an unsupported
  system returns `Status::UnsupportedBackend`.

## Measurements

AMD Ryzen 7 5800X VM, single thread, GCC 13.3 `-O3`, AVX2, H=32, C=512, R=64, K=V=128.
Median microseconds per generated token after one warmup, with three explicit and
seven absorbed calls. Timings include both projections and exclude setup and packing.

| Cache | T | Explicit µs/token | Absorbed µs/token | Speedup | Explicit GB/s | Absorbed GB/s |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 512 | 112,440.5 | 1,610.7 | 69.8× | 0.0105 | 0.732 |
| FP32 | 4,096 | 920,996.8 | 10,010.6 | 92.0× | 0.0102 | 0.943 |
| FP32 | 16,384 | 3,639,967.8 | 38,857.6 | 93.7× | 0.0104 | 0.971 |
| FP16 | 16,384 | 3,641,156.6 | 37,613.9 | 96.8× | 0.0052 | 0.502 |
| BF16 | 16,384 | 3,649,105.9 | 37,507.0 | 97.3× | 0.0052 | 0.503 |

GB/s measures unique compressed KV bytes per decode divided by elapsed time.
It excludes repeated reads, weights and scratch traffic. Physical DRAM bandwidth
was not measured. The explicit baseline reconstructs K and V on every decode.

With shared RoPE, a fully expanded cache stores `H*(K+V)+R` elements per row versus
`C+R` compressed. At this shape the cache footprint and bytes for one full scan
shrink **14.33×**, from 33,024 to 2,304 FP32 bytes per token. Both benchmark paths
start with the compressed format and use 133,635 bytes of caller scratch.

The 48-case FP32 sweep measured a maximum absolute difference of `3.58e-6` across
paths and backends (limit `1e-4`). FP16 and BF16 cases differed from their widened
FP32 references by at most `2.15e-6`. Including input quantization, the measured
maxima against original FP32 inputs were `3.60e-4` and `3.09e-3`, respectively.
