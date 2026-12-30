# lora-ties-dare-slerp-merge

A dependency-free C++20 library for merging two or more LoRA updates. It supports FP32 and FP64 inputs, mixed adapter ranks, runtime AVX2/FMA dispatch, and exact or randomized rank truncation. MIT licensed.

## Use

Link the CMake target `lora::merge`. Each adapter supplies contiguous row-major `A[rank, cols]`, `B[rows, rank]`, and a finite `alpha`. Its update is `(alpha / rank) B A`.

```cpp
#include <lora/merge.hpp>
#include <array>

int main() {
    std::array<float, 3> a0{1, 2, 3}, a1{2, 0, 1};
    std::array<float, 2> b0{1, 0}, b1{0, 1};
    std::array inputs{
        lora::Adapter<float>{a0, b0, 1, 1},
        lora::Adapter<float>{a1, b1, 1, 1}
    };
    lora::Workspace<float> work({2, 3, 2}, inputs);
    std::array<float, 6> a_out;
    std::array<float, 4> b_out;
    auto report = work.merge(inputs, a_out, b_out);
    return report.explained_energy > 0.99999 ? 0 : 1;
}
```

`Shape{rows, cols, rank_out}` requires a positive output rank up to the smaller dimension. The result uses unit scale, so set `alpha_out = rank_out`. Outputs must have exactly the indicated sizes and be disjoint from all inputs and each other. Invalid shapes, options and nonfinite inputs raise exceptions.

Construction reserves scratch and retains no adapter views. Reuse one workspace per concurrent caller with the same shape, options and total input rank. Successful `merge` and `delta` calls allocate no heap storage. Use `work.delta(inputs, dense)` for the full pre-compression matrix. `work.scratch_bytes()` counts workspace array payloads.

## Merge rules

Pass `lora::Options` as the third constructor argument. Linear and DARE accept an optional final span of double coefficients on both calls. The default is an equal-weight mean. Supplied coefficients are used directly, including negative values.

| Method | Operation |
| --- | --- |
| Linear (default) | Thin Householder QR on concatenated B columns and transposed A rows. Fold the weights and scales into the triangular product, truncate its SVD and lift the vectors through both Q factors. |
| TIES | Keep the largest `ceil(keep_fraction × rows × cols)` magnitudes per adapter, breaking ties by row-major position. Elect by nonzero sign count, then average only winners. A tied vote yields zero. Default keep fraction is 0.2. |
| DARE | Drop each adapter entry independently with probability `p = drop_probability` in [0, 1). Multiply survivors by `1/(1-p)` before weighted addition. SplitMix64 uses the adapter-major flat index and seed 42 by default. Default p is 0.5. |
| SLERP | Fold inputs left to right with the same `t` in [0, 1] at each step, default 0.5. For flattened updates u and v at angle w, compute `(sin((1-t)w) u + sin(tw) v) / sin(w)`. Zero norms and directions within 1e-12 of parallel or antiparallel in cosine use linear interpolation. |

With total input rank R, Linear needs a core of at most R × R and scratch proportional to `(rows + cols) R + R²`. Only an explicit `delta` call writes the dense Linear update. The other methods operate on full updates, reusing the same per-adapter buffer. Identical inputs reproduce the original update when the output rank suffices and pruning or dropout is disabled. DARE preserves the mean **before** truncation.

## Compression and accuracy

- `Solver::Exact` (default) uses FP64 Householder bidiagonalization and implicit shifted QR. It returns the best rank-limited approximation in Frobenius norm up to roundoff. Singular values are split evenly between the factors via square roots.
- `Solver::Randomized` builds a seeded block Lanczos basis with two-pass reorthogonalization, then solves the projected SVD exactly. The approximation uses `1 + power_iterations` blocks of width `rank_out + oversampling` (defaults 3 blocks, 8 extra columns). It switches to the full solver if the basis covers the shorter dimension.
- `Report` gives the input and retained Frobenius norms before output rounding. `explained_energy` is their ratio `||B_out A_out||_F / ||Delta||_F`, defined as 1 for zero input. Squaring it gives the fraction of squared energy retained.
- `Backend::Automatic` selects AVX2 with FMA when supported. Force `Backend::Scalar` for reference calculations or build with `-DLORA_AVX2=OFF`. Dot products accumulate in FP64. Floating-point reduction order may change singular vectors, especially at repeated singular values.

## Build and verify

Use CMake 3.20 or newer with a C++20 compiler. The commands below use the repository's build-slot wrapper. Omit the wrapper outside this environment. For a multi-configuration Windows build, select x64 and pass `--config Release` to the build and `-C Release` to CTest.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/lora_merge_bench --runs 3
./build-rel/lora_merge_bench --randomized --runs 3

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DLORA_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

## Benchmark

Linux x86-64, Ryzen 7 5800X, GCC 13.3 Release, one thread, AVX2/FMA. Three independently generated FP32 adapters of shape 2048 × 2048, each with rank and alpha 16, were merged to rank 16 using default method parameters. Each time is the median of three calls with a preallocated workspace. The benchmark separately computes the relative Frobenius error by multiplying the returned factors against the dense merge target.

| Method | Solver | ms | Merges/s | Norm ratio | Relative error | Scratch MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Linear | Exact | 3.056 | 327.197 | 0.6475021 | 0.7620636 | 1.59 |
| TIES | Exact | 9062.347 | 0.110 | 0.5134411 | 0.8581248 | 192.56 |
| DARE | Exact | 8469.687 | 0.118 | 0.4666798 | 0.8844263 | 128.56 |
| SLERP | Exact | 8362.614 | 0.120 | 0.7172537 | 0.6968121 | 128.56 |
| Linear | Randomized | 2.362 | 423.386 | 0.6475021 | 0.7620636 | 1.59 |
| TIES | Randomized | 330.916 | 3.022 | 0.5113512 | 0.8593718 | 131.99 |
| DARE | Randomized | 227.616 | 4.393 | 0.4638517 | 0.8859129 | 67.99 |
| SLERP | Randomized | 172.992 | 5.781 | 0.7172537 | 0.6968121 | 67.99 |

Both Linear runs solve the same 48 × 48 core exactly. Their timing difference reflects run-to-run variation. The residuals include loss from reducing three unrelated updates to rank 16. For example, the untruncated Linear sum can have rank 48.
