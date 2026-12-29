# draft-avx2-masked-combiner

This repository contains a standalone C++20 masked mixture-of-experts reduction kernel. It has no runtime dependencies and uses the MIT license in the repository root.

## Interface

`include/masked_combiner/combiner.hpp` exposes four accelerated entry points for FP32 or BF16 expert rows and FP32 or BF16 output. Every entry point accepts `slot_ids[k]`, `weights[k]`, and an array of row pointers. A negative slot marker skips that expert before its row pointer is touched, so a GPU-owned row may be represented by `nullptr`. The active expert count is selected at runtime. Zero through four active experts use dedicated unrolled paths and larger counts use a masked loop.

BF16 output uses IEEE round-to-nearest-even. `float_to_bf16_rne` is a constexpr scalar reference and preserves NaN payload sign while setting the BF16 quiet bit. Scalar FP64-accumulating reference functions are provided for correctness tests and host fallback builds.

## Build and test

```sh
cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure

cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_FLAGS='-fsanitize=address,undefined -fno-omit-frame-pointer'
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure
```

On x86 builds the CMake targets enable AVX2 and FMA. Other C++20 targets can compile the same source without those flags and use the scalar implementation selected by the preprocessor.

## Benchmark

The benchmark runs dimensions 2048, 4096, and 5120 with one through eight tokens, six routed experts, and 0%, 50%, and 85% masked slots. The six-slot 85% case rounds to five masked slots, or 83.3% physically masked. It prints AVX2 GB/s, microseconds per token, scalar GB/s, and scalar-to-AVX2 speedup. Run it with `build-rel/masked_combine_bench` after building Release.

Release benchmark measurements are recorded below from the local verification run.

| D | M | mask | AVX2 GB/s | AVX2 us/token | scalar GB/s | speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 1 | 0% | 9.27 | 0.88 | 1.39 | 6.65x |
| 2048 | 1 | 50% | 14.48 | 0.57 | 1.20 | 12.02x |
| 2048 | 1 | 85% | 63.23 | 0.13 | 1.10 | 57.52x |
| 2048 | 2 | 0% | 8.75 | 0.94 | 1.48 | 5.91x |
| 2048 | 2 | 50% | 20.92 | 0.39 | 1.47 | 14.28x |
| 2048 | 2 | 85% | 40.21 | 0.20 | 1.23 | 32.81x |
| 2048 | 3 | 0% | 9.48 | 0.86 | 1.38 | 6.89x |
| 2048 | 3 | 50% | 20.89 | 0.39 | 1.22 | 17.12x |
| 2048 | 3 | 85% | 40.62 | 0.20 | 1.23 | 33.14x |
| 2048 | 4 | 0% | 9.45 | 0.87 | 1.42 | 6.64x |
| 2048 | 4 | 50% | 15.92 | 0.51 | 1.27 | 12.56x |
| 2048 | 4 | 85% | 39.23 | 0.21 | 1.20 | 32.78x |
| 2048 | 5 | 0% | 9.52 | 0.86 | 1.48 | 6.42x |
| 2048 | 5 | 50% | 20.17 | 0.41 | 1.29 | 15.62x |
| 2048 | 5 | 85% | 32.80 | 0.25 | 1.23 | 26.58x |
| 2048 | 6 | 0% | 8.83 | 0.93 | 1.49 | 5.93x |
| 2048 | 6 | 50% | 18.37 | 0.45 | 1.26 | 14.63x |
| 2048 | 6 | 85% | 39.97 | 0.20 | 1.21 | 33.08x |
| 2048 | 7 | 0% | 9.25 | 0.89 | 1.50 | 6.17x |
| 2048 | 7 | 50% | 18.04 | 0.45 | 1.27 | 14.16x |
| 2048 | 7 | 85% | 39.46 | 0.21 | 1.26 | 31.25x |
| 2048 | 8 | 0% | 9.07 | 0.90 | 1.44 | 6.31x |
| 2048 | 8 | 50% | 20.30 | 0.40 | 1.18 | 17.26x |
| 2048 | 8 | 85% | 39.66 | 0.21 | 1.23 | 32.29x |
| 4096 | 1 | 0% | 8.20 | 2.00 | 1.48 | 5.55x |
| 4096 | 1 | 50% | 18.71 | 0.88 | 1.22 | 15.32x |
| 4096 | 1 | 85% | 42.69 | 0.38 | 1.28 | 33.24x |
| 4096 | 2 | 0% | 9.51 | 1.72 | 1.45 | 6.54x |
| 4096 | 2 | 50% | 17.22 | 0.95 | 1.23 | 14.00x |
| 4096 | 2 | 85% | 40.34 | 0.41 | 1.23 | 32.67x |
| 4096 | 3 | 0% | 9.60 | 1.71 | 1.46 | 6.60x |
| 4096 | 3 | 50% | 20.91 | 0.78 | 1.23 | 16.95x |
| 4096 | 3 | 85% | 40.99 | 0.40 | 1.24 | 32.93x |
| 4096 | 4 | 0% | 9.25 | 1.77 | 1.43 | 6.46x |
| 4096 | 4 | 50% | 20.57 | 0.80 | 1.26 | 16.29x |
| 4096 | 4 | 85% | 38.57 | 0.42 | 1.20 | 32.27x |
| 4096 | 5 | 0% | 6.64 | 2.47 | 1.46 | 4.55x |
| 4096 | 5 | 50% | 20.61 | 0.79 | 1.28 | 16.14x |
| 4096 | 5 | 85% | 39.85 | 0.41 | 1.28 | 31.23x |
| 4096 | 6 | 0% | 8.91 | 1.84 | 1.51 | 5.91x |
| 4096 | 6 | 50% | 20.55 | 0.80 | 1.33 | 15.46x |
| 4096 | 6 | 85% | 36.28 | 0.45 | 1.27 | 28.54x |
| 4096 | 7 | 0% | 8.85 | 1.85 | 1.50 | 5.89x |
| 4096 | 7 | 50% | 20.55 | 0.80 | 1.31 | 15.64x |
| 4096 | 7 | 85% | 41.21 | 0.40 | 1.17 | 35.16x |
| 4096 | 8 | 0% | 8.59 | 1.91 | 1.52 | 5.66x |
| 4096 | 8 | 50% | 18.68 | 0.88 | 1.27 | 14.68x |
| 4096 | 8 | 85% | 39.57 | 0.41 | 1.29 | 30.58x |
| 5120 | 1 | 0% | 9.46 | 2.16 | 1.51 | 6.25x |
| 5120 | 1 | 50% | 21.65 | 0.95 | 1.28 | 16.92x |
| 5120 | 1 | 85% | 39.76 | 0.52 | 1.28 | 31.04x |
| 5120 | 2 | 0% | 9.21 | 2.22 | 1.52 | 6.05x |
| 5120 | 2 | 50% | 21.09 | 0.97 | 1.28 | 16.53x |
| 5120 | 2 | 85% | 41.77 | 0.49 | 1.28 | 32.73x |
| 5120 | 3 | 0% | 8.97 | 2.28 | 1.52 | 5.90x |
| 5120 | 3 | 50% | 19.51 | 1.05 | 1.26 | 15.43x |
| 5120 | 3 | 85% | 40.47 | 0.51 | 1.28 | 31.51x |
| 5120 | 4 | 0% | 9.44 | 2.17 | 1.52 | 6.21x |
| 5120 | 4 | 50% | 20.81 | 0.98 | 1.27 | 16.39x |
| 5120 | 4 | 85% | 41.43 | 0.49 | 1.28 | 32.41x |
| 5120 | 5 | 0% | 9.24 | 2.22 | 1.50 | 6.15x |
| 5120 | 5 | 50% | 20.36 | 1.01 | 1.29 | 15.76x |
| 5120 | 5 | 85% | 39.93 | 0.51 | 1.27 | 31.37x |
| 5120 | 6 | 0% | 9.38 | 2.18 | 1.49 | 6.30x |
| 5120 | 6 | 50% | 21.04 | 0.97 | 1.28 | 16.46x |
| 5120 | 6 | 85% | 40.09 | 0.51 | 1.28 | 31.39x |
| 5120 | 7 | 0% | 8.37 | 2.45 | 1.51 | 5.54x |
| 5120 | 7 | 50% | 18.44 | 1.11 | 1.28 | 14.42x |
| 5120 | 7 | 85% | 38.98 | 0.53 | 1.28 | 30.45x |
| 5120 | 8 | 0% | 8.34 | 2.45 | 1.50 | 5.57x |
| 5120 | 8 | 50% | 19.77 | 1.04 | 1.28 | 15.44x |
| 5120 | 8 | 85% | 39.27 | 0.52 | 1.28 | 30.66x |
