# lora-svd-rank-allocator

`lora-svd-rank-allocator` is a standalone C++20 implementation of randomized SVD and a budgeted LoRA rank allocator. It has no runtime dependencies and is released under the MIT license.

## Features

- Cache-blocked scalar and AVX2/FMA matrix multiplication for `A B` and `A^T B`.
- Runtime CPUID dispatch with a scalar fallback when AVX2 and FMA are unavailable.
- Modified Gram-Schmidt QR with re-orthogonalization.
- Symmetric Jacobi eigensolver for the small randomized SVD core.
- Halko-Martinsson-Tropp randomized SVD with configurable oversampling and power iterations. The default is two power iterations.
- Exact dynamic programming across ranks `{0, 8, 16, 32, 64}`. A rank costs `rank * (rows + cols)` LoRA parameters and minimizes the sum of squared discarded singular values.
- Uniform and marginal-gain greedy baselines, plus JSON and CSV allocation reports.

## Build and test

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build -j1
ctest --test-dir build --output-on-failure -j1
```

The AVX2 translation unit is compiled with `-mavx2 -mfma` on GCC and Clang. MSVC builds use `/arch:AVX2`. Warnings use `-Wall -Wextra -Wpedantic` on GCC and Clang and `/W4` on MSVC.

Sanitizer verification uses a separate build directory.

```sh
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DENABLE_SANITIZERS=ON -DBUILD_TESTING=ON
cmake --build build-asan -j1
ctest --test-dir build-asan --output-on-failure -j1
```

## Allocation CLI

With no input file, the CLI creates a deterministic demonstration workload.

```sh
./build/lora_allocator --budget 1000000 --json allocation.json --csv allocation.csv
```

A spectra CSV has one layer per row with `name,rows,cols,sigma_1,sigma_2,...`.

```sh
./build/lora_allocator --spectra spectra.csv --budget 200000
```

The JSON report includes each selected rank, parameter count, reconstruction error, and optional uniform and greedy baseline totals. CSV contains one allocation row per layer.

## Benchmark

The benchmark creates a `5120 x 2304` matrix, runs rank-64 randomized SVD with two power iterations, and times a 40-layer dynamic-programming allocation.

```sh
./build/bench_lora_svd
```
