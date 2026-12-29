# abliteration-ortho-direction-lab

A standalone C++20 library and CLI for analyzing residual activations, projecting weights and exporting reversible low-rank updates. Uses row-major doubles and the standard library. [MIT licensed](LICENSE).

## Build and test

Use CMake 3.20+ and a C++20 compiler. On Linux with GCC or Clang, run

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release --output-on-failure
./build-release/bench_ortho_lab

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=Debug -DORTHO_SANITIZE=ON
cmake --build build-sanitize -j1
ctest --test-dir build-sanitize --output-on-failure
```

On Windows with Visual Studio 2022, use

```powershell
cmake -S . -B build -A x64
cmake --build build --config Release -j1
ctest --test-dir build -C Release --output-on-failure
.\build\Release\bench_ortho_lab.exe
```

Only the AVX2 kernel uses `-mavx2 -mfma` or `/arch:AVX2`. Auto dispatch checks CPU and OS support for AVX2 and FMA. Force a backend with `--backend scalar` or `--backend avx2`. Unsupported explicit AVX2 requests fail. Configure with `-DORTHO_ENABLE_AVX2=OFF` for a scalar-only build.

The benchmark measures right projection of a 2304 × 5120 matrix at ranks 1–8, including the output copy, adapter, energy and residual checks. It reports median milliseconds over three timed runs after a warm-up. Effective GB/s counts one logical read and write of the weights, `2 * rows * cols * sizeof(double) / (ms * 1e6)`.

## Export an adapter

Each input is a text matrix with a `rows cols` header followed by whitespace-separated finite entries in row order. Each positive/negative pair contains samples from the same residual space. Sample counts may differ. Supply additional pairs for further directions in the same projection, or run separately for different layers.

```sh
printf '2 3\n1 2 3\n4 5 6\n' > weights.txt
printf '2 3\n2 1 0\n2 -1 0\n' > pos.txt
printf '1 3\n0 0 0\n' > neg.txt
./build-release/ortho_lab --projected projected.txt weights.txt delta pos.txt neg.txt
```

This removes the first column, preserves `74/91` of the energy and writes `delta.A.txt` and `delta.B.txt` in the same format with round-trip precision. The optional `--projected` saves a separate weight matrix. Use new output paths. The CLI refuses existing files.

## Mathematics and API

The public header is [ortho/ortho.hpp](include/ortho/ortho.hpp). Link the `ortho` CMake target.

- `analyze_layer` computes the raw difference `d = mean(pos) - mean(neg)`. Screening uses the cosine between class means and the ratio of `||d||` to pooled within-class sample standard deviation along the unit difference. Set `--max-cosine C` and `--min-snr S` for inclusive thresholds (defaults 1 and 0). A single zero mean gives cosine 0, two give 1. Nonzero signal with no observed noise gives infinite SNR. Zero directions are excluded.
- Optionally choose `--whiten RIDGE` for ZCA whitening `(C_within + RIDGE I)^(-1/2) d` with positive ridge, or `--pca K` to project `d` onto the leading K principal components of all globally centered samples. Both use a symmetric Jacobi eigensolver on the smaller Gram matrix. For N total samples and width H the eigensolve costs O(min(N,H)³), so these filters suit small sample sets.
- `orthonormalize` accepts directions as columns and runs two passes of modified Gram–Schmidt. It drops zero and dependent columns at a default relative tolerance of `1e-12`. An empty basis gives an identity projection and zero-rank factors.

| Side | Basis for W of shape m × n | Projected weights | A | B | Residual norm |
| --- | --- | --- | --- | --- | --- |
| Right (default) | n × k | W − (WU)Uᵀ | −WU | Uᵀ | ‖W′U‖_F |
| Left (`--left`) | m × k | W − U(UᵀW) | −U | UᵀW | ‖UᵀW′‖_F |

`project(W, U)` returns projected weights, the adapter and measured metrics. The preserved energy ratio is `||W'||²_F / ||W||²_F`, defined as 1 for zero weights. Only `project_in_place` changes the caller's matrix.

`export_lora` computes just the factors. `apply_lora(W, adapter)` adds `A B` with unit scale. Detach the adapter to retain the original bits, or use `apply_lora(adapted, adapter, Backend::Auto, -1)` to subtract the update within floating-point roundoff. Scalar and SIMD reductions can differ in the last bits.
