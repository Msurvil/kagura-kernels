# prefill-attn-lse-merge-avx2

A standalone C++20 library for merging normalized attention outputs from disjoint
pages or splits of one head. It has no external dependencies. Supported head
dimensions are **64, 128, 192, 256 and 512**. The default backend selects AVX2/FMA
at runtime when available and otherwise uses scalar code.

## Merge one head

Link the CMake target `prefill::lse`. Each split borrows an FP32 output vector and
takes either a maximum and shifted exponential sum or a natural-log LSE. This
example combines pages with relative masses 2 and 1.

```cpp
#include <prefill/lse_merge.hpp>
#include <array>

int main() {
    std::array<float, 128> a{}, b{}, out{};
    a.fill(2.0f);
    b.fill(-1.0f);
    const std::array parts{
        prefill::Split{a, {1000.0, 2.0}},
        prefill::Split::from_lse(b, 1000.0)
    };
    const auto result = prefill::merge(parts, out, prefill::Reduction::pairwise);
    return result && out[0] == 1.0f ? 0 : 1;
}
```

For streaming, construct `prefill::Accumulator acc(128)`, call `acc.add(split)`
for each page and check for `prefill::Status::ok`. Use `acc.finish(out)` at any
point, `acc.combine(other)` for another accumulator and `acc.reset()` to reuse
the storage. Each input only needs to live until its call returns.

- `merge` and `finish` accept FP32 or `prefill::BFloat16` output spans. BF16 uses
  the final FP32 result and rounds to nearest with ties to even.
- `attention_chunk(scores, values, out)` consumes FP32 scores and row-major values
  shaped `[scores.size(), D]`. Use `{out, result.stats}` as a split. The separate
  `attention_reference` computes full, unsplit softmax with FP64 arithmetic and
  an FP64 output span.
- `Reduction::sequential` uses one accumulator. `Reduction::pairwise` combines
  neighbors and carries an odd tail to the next round. Both avoid heap allocation.
  Each accumulator uses about 4 KiB. Tree scratch grows logarithmically with K.

## Numerical contract

For two live splits let `m = max(m_a, m_b)`, `a = l_a * exp(m_a - m)` and
`b = l_b * exp(m_b - m)`. The new statistics are `(m, a + b)` and the output is
`O_a * (a / (a + b)) + O_b * (b / (a + b))`. The kernels keep weights and
accumulated lanes in FP64. `Split::from_lse` uses `(lse, 1)` for a live split.
In this form the maximum refers to the supplied LSEs. Use `result.stats.lse()`
for the combined log normalizer in either form.

A zero mass or a maximum of negative infinity masks a split. Its vector may be
empty. A single live FP32 split passes through, and zero live splits produce
zeros and LSE of negative infinity. Negative-infinity scores mask individual rows.
Supply finite unmasked values and keep metadata in double precision. Shape errors,
invalid metadata such as NaN or positive infinity, and unavailable forced backends
return an error status without writing the destination.

## Build and verify

Use CMake 3.20 or later and a C++20 compiler. The commands below use the workspace
build wrapper. Omit the `oss-build-slot` prefix outside this workspace.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/lse_merge_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_CXX_COMPILER=clang++-18 -DCMAKE_BUILD_TYPE=RelWithDebInfo -DPREFILL_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

With MSVC 19.44 use an x64 generator, `--config Release` for the build and
`-C Release` for CTest. Sanitizers here require GCC or Clang. Set
`-DPREFILL_ENABLE_AVX2=OFF` for a scalar-only build. Avoid fast-math flags
because the masking and validation logic relies on IEEE special values.

All eight tests passed on Linux in GCC Release, Clang ASan+UBSan and scalar-only
Release builds. With 263 rows, values in [-3, 3], all five dimensions and every
K from 2 through 64, the worst FP32 absolute error against the unsplit reference
was **8.04e-8** (limit **1e-6**). The seeded tests cover irregular partitions,
masks, equal scores, offsets of ±1000, both metadata forms and both orders.
Absolute error depends on value scale and input rounding. The FP32 bound does
not apply to BF16.

## Release benchmark

Measured on a Ryzen 7 5800X, Linux x86-64, GCC 13.3, one thread pinned to CPU 2.
`lse_merge_bench` sweeps K from 2 through 32 with 32 heads, D=128, FP32 data and
seed 12345. It compares scalar and AVX2 outputs before timing, warms up and
reports the median of seven samples. The scalar kernels have auto-vectorization
disabled. GB/s counts logical payload bytes per head, `K * (128 * 4 + 16) + 128 * 4`,
excluding descriptors and scratch. The same buffers are reused across batches.

| Order | K | Scalar ns/head | Scalar GB/s | AVX2 ns/head | AVX2 GB/s | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| sequential | 2 | 196.9 | 7.96 | 56.1 | 27.98 | 3.51x |
| pairwise | 2 | 199.0 | 7.88 | 57.3 | 27.36 | 3.47x |
| sequential | 4 | 365.9 | 7.17 | 114.1 | 23.01 | 3.21x |
| pairwise | 4 | 443.1 | 5.92 | 130.5 | 20.11 | 3.40x |
| sequential | 8 | 698.1 | 6.78 | 234.2 | 20.23 | 2.98x |
| pairwise | 8 | 928.7 | 5.10 | 284.9 | 16.63 | 3.26x |
| sequential | 16 | 1391.2 | 6.44 | 510.0 | 17.57 | 2.73x |
| pairwise | 16 | 2069.9 | 4.33 | 634.7 | 14.12 | 3.26x |
| sequential | 32 | 2357.8 | 7.38 | 826.1 | 21.07 | 2.85x |
| pairwise | 32 | 3412.3 | 5.10 | 1064.5 | 16.35 | 3.21x |

## License

[MIT](LICENSE)
