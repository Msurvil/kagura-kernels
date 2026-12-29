# prefill-rope-yarn-cache-avx2

A standalone MIT C++20 library for rotating dense query and key tensors. One immutable cache serves both interleaved and half-split heads, FP32 and BF16, and contiguous or packed batches. Valid rotations allocate no heap memory.

## Using the library

Add this directory with `add_subdirectory` and link `rope::rope`. The library requires only the C++ standard library. The default backend checks CPU and OS support before using AVX2/FMA. Other hosts use scalar code. Configure with `-DROPE_ENABLE_AVX2=OFF` to omit the optimized kernel.

```cpp
#include <rope/rope.hpp>
#include <array>
#include <vector>

int main() {
    rope::Config cfg{128, 10000.0, 4096, 131072, rope::Scaling::yarn};
    const rope::Cache cache(cfg);

    // Three tokens, 32 heads per token, 128 components per head.
    std::vector<float> q(3 * 32 * 128, 0.5f), rotated(q.size());
    rope::rotate(cache, {3, 32, rope::Layout::interleaved, 4096}, q, rotated);

    // Each ID applies to every head of that token. Repeated IDs are valid.
    const std::array<std::size_t, 3> ids{131071, 13, 13};
    std::vector<rope::BFloat16> k(q.size(), rope::BFloat16(0.5f));
    rope::rotate_inplace(cache, {3, 32, rope::Layout::half_split, 0, ids}, k);
}
```

- Supply exactly `tokens * num_heads * head_dim` elements in that order. The buffers may be identical or disjoint. Partial overlap is rejected. Use a positive head count and positive even dimension. No caller alignment or padding is required.
- Empty `position_ids` select consecutive rows beginning at `first_position`. Otherwise supply one ID per token and set the offset to zero. Every position must be less than `target_ctx`. Shape and position checks finish before output is written.
- Interleaved pairs use `(2i, 2i+1)`. Half-split pairs use `(i, i+d/2)`. Each pair rotates to `(x cos - y sin, y cos + x sin)`. The SIMD kernel processes eight pairs per iteration and uses the scalar formula for any remainder.
- Pass `rope::Backend::scalar` or `rope::Backend::avx2` as the last argument to force a path. Forced AVX2 throws if `rope::avx2_available()` is false. `rope::rotate_reference` takes double spans and evaluates phases in FP64 without reading the FP32 rows.

## Frequencies and precision

Let `d = head_dim`, `L = orig_ctx`, `s = max(1, target_ctx / L)` using real division, and `w = base_theta^(-2i/d)`. Both context lengths must be positive and the finite base must exceed one.

| Scaling | Angular frequency at pair i |
| --- | --- |
| `base` | `w` |
| `linear` | `w / s` |
| `ntk_aware` | `w * s^(-2i/(d-2))`, with pair zero always at 1 |
| `ntk_by_parts` | Interpolate from `w/s` to `w` using `clamp((L*w/(2π) - beta_slow)/(beta_fast - beta_slow), 0, 1)` |
| `yarn` | Interpolate from `w` to `w/s` using the pair-index ramp below |

YaRN locates the pair completing `b` turns with `corr_dim(b) = d * ln(L/(2πb)) / (2 ln(base_theta))`. The ramp rises linearly from zero at `max(0, floor(corr_dim(beta_fast)))` to one at `min(d-1, ceil(corr_dim(beta_slow)))`. It saturates outside that interval. The defaults are 32 fast turns and 1 slow turn.

**Norms and temperature.** The default amplitude is one. For YaRN, `cache.mscale()` returns `1 + 0.1 ln(s)`. Set `cfg.apply_mscale = true` before construction to fold this factor into both tables. This multiplies each norm by `mscale` and each rotated query-key dot product by `mscale²`. Both settings retain relative-position dependence.

The cache computes frequencies and angles in FP64 and rounds sine and cosine to FP32. Each array starts on a 64-byte boundary. The table uses `2 * target_ctx * ceil(d/32) * 64` bytes, or 64 MiB at 131072 positions and dimension 128. Row and frequency views borrow the cache. Concurrent readers can share it with independent output buffers.

BF16 inputs widen to FP32 for rotation and round back to nearest with ties to even. BF16 output quantization can change norms by more than the FP32 tolerance. The tests check BF16 results bit for bit against rounded scalar output.

## Build and verify

The commands below use the repository's build scheduler. On a standalone machine omit the `oss-build-slot` prefix. Use CMake 3.20 or newer. Multi-configuration builds also need `--config Release` for the build and `-C Release` for CTest.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/rope_yarn_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DROPE_SANITIZERS=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

Nine tests cover frequency formulas, table alignment, layouts, numerical parity, BF16 rounding, norm and dot-product invariants, invalid inputs, allocations and contexts beyond 128K. On the tested Linux host, the FP32 sweep over even dimensions 2 through 258 measured maximum absolute error **0** against scalar and **1.67e-7 or less** against FP64. The FP32 norm and common-shift dot-product checks use absolute tolerance `1e-5` on deterministic inputs in `[-1, 1]`.

## Benchmark

Measured on Linux, Ryzen 7 5800X, GCC 13.3 Release, pinned to CPU 2. The benchmark rotates the last T consecutive rows of a 131072-position YaRN cache out of place with 32 heads of dimension 128. It warms both paths, alternates their order, and takes the median of seven samples. Each sample processes at least 2²² elements. Cache construction and buffer initialization are excluded. Both paths use FMA.

Each arrow shows scalar → AVX2. Latencies are microseconds per batch. Effective GB/s counts input reads and output writes, excluding table traffic. Values depend on cache residency and host load.

| Type | T | Interleaved µs | GB/s | Speedup | Half-split µs | GB/s | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 64 | 77.06 → 29.55 | 27.21 → 70.98 | 2.61× | 98.11 → 27.31 | 21.37 → 76.79 | 3.59× |
| FP32 | 128 | 153.33 → 59.52 | 27.35 → 70.47 | 2.58× | 182.94 → 51.18 | 22.93 → 81.95 | 3.57× |
| FP32 | 256 | 294.97 → 108.69 | 28.44 → 77.18 | 2.71× | 365.30 → 103.56 | 22.96 → 81.00 | 3.53× |
| FP32 | 512 | 591.57 → 222.69 | 28.36 → 75.34 | 2.66× | 770.40 → 220.44 | 21.78 → 76.11 | 3.49× |
| FP32 | 1024 | 1261.63 → 761.22 | 26.60 → 44.08 | 1.66× | 1583.02 → 776.35 | 21.20 → 43.22 | 2.04× |
| FP32 | 2048 | 3156.98 → 2419.92 | 21.26 → 27.73 | 1.30× | 3562.43 → 2335.28 | 18.84 → 28.74 | 1.53× |
| FP32 | 4096 | 6936.47 → 5633.29 | 19.35 → 23.83 | 1.23× | 7617.93 → 5592.82 | 17.62 → 24.00 | 1.36× |
| BF16 | 64 | 294.92 → 60.65 | 3.56 → 17.29 | 4.86× | 289.95 → 45.29 | 3.62 → 23.15 | 6.40× |
| BF16 | 128 | 590.87 → 121.10 | 3.55 → 17.32 | 4.88× | 573.80 → 90.02 | 3.65 → 23.30 | 6.37× |
| BF16 | 256 | 1184.54 → 242.02 | 3.54 → 17.33 | 4.89× | 1151.36 → 180.18 | 3.64 → 23.28 | 6.39× |
| BF16 | 512 | 2360.87 → 484.05 | 3.55 → 17.33 | 4.88× | 2299.64 → 360.67 | 3.65 → 23.26 | 6.38× |
| BF16 | 1024 | 4739.09 → 989.63 | 3.54 → 16.95 | 4.79× | 4594.45 → 722.63 | 3.65 → 23.22 | 6.36× |
| BF16 | 2048 | 9473.37 → 1988.56 | 3.54 → 16.87 | 4.76× | 9242.43 → 1560.70 | 3.63 → 21.50 | 5.92× |
| BF16 | 4096 | 18757.82 → 4196.62 | 3.58 → 15.99 | 4.47× | 18944.95 → 3593.22 | 3.54 → 18.68 | 5.27× |
