# sm86-mhc-sinkhorn-fused-norm

MIT-licensed C++20 library for four-stream manifold-constrained hyper-connections.
The host implementation supports BF16, FP32 and FP64. The optional sm_86 CUDA
implementation uses BF16 tensors and FP32 arithmetic. No third-party libraries
are required.

## Build and verify

Use CMake 3.25+ and a C++20 compiler. CUDA detection is on by default and
requires a CUDA 12+ toolkit with C++20 support for the GPU targets.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j1
ctest --test-dir build -C Release -j1 --output-on-failure
./build/mhc_bench
# With CUDA
./build/mhc_cuda_bench
```

For a CPU-only GCC or Clang sanitizer build, run

```sh
cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=Debug \
  -DMHC_FUSED_ENABLE_CUDA=OFF -DMHC_FUSED_SANITIZE=ON
cmake --build build-sanitize -j1
ctest --test-dir build-sanitize -j1 --output-on-failure
```

Use `add_subdirectory` and link `mhc::fused` or `mhc::cuda`. Set
`BUILD_TESTING=OFF` and `MHC_FUSED_BENCHMARKS=OFF` for library-only builds.

## Layer contract

All tensors are contiguous and row-major. Use finite inputs, `1 <= M <= 8`,
`1 <= H <= 5120`, 4–20 sweeps and positive finite epsilon. The layer shares
one 4×4 logit matrix and two four-element coefficient vectors across tokens.
For each token, the two calls compute

```text
u[h]    = sum_s alpha_pre[s] * X[s,h]
norm[h] = u[h] / sqrt(mean_h(u[h]^2) + eps) * weight[h]
Y[i,h]  = sum_s H_res[i,s] * X[s,h] + alpha_post[i] * branch_out[h]
```

The caller owns all buffers. Only exact `Y == X` aliasing is supported within a
call. The example uses an identity branch. A model can supply its own branch
between calls. The valid host path allocates no heap storage.

```cpp
#include <mhc/fused.hpp>

void layer_step(mhc::BFloat16* x, const mhc::BFloat16* weight,
                mhc::BFloat16* norm, const mhc::Layer<float>& layer) {
    mhc::Config c{1, 5120, 8, 1e-6f};
    mhc::Matrix<float> matrix;
    mhc::Pre<mhc::BFloat16> pre{x, weight, norm, &matrix};
    mhc::Post<mhc::BFloat16> post{x, norm, x, &matrix};
    mhc::mhc_sinkhorn_pre_rmsnorm(c, layer, pre);
    mhc::mhc_post_expand_residual(c, layer, post);
}
```

**Projection accuracy.** Row-max subtraction precedes exponentiation. Each
sweep normalizes rows then columns. Fixed iteration counts cannot guarantee
unit marginals for arbitrary logits. For example, a nearly triangular 2×2
block can retain a row error of 0.02439 after 20 sweeps. The default projection
and both pipelines redistribute excess row mass within each column when total
row deficit exceeds `1e-6`. This preserves nonnegativity and column sums while
meeting the `1e-5` tolerance. This correction can change the fixed-sweep matrix.
Use `mhc::sinkhorn(logits, n, mhc::Projection::fixed_sweeps)` to inspect it
before correction. Fully underflowed columns restart uniformly.

## CUDA execution

Include `<mhc/cuda.hpp>`, use the same function names in `mhc::cuda`, pass a
final `cudaStream_t` and check each returned `cudaError_t`. Keep every buffer
on device, including a caller-owned 64-byte FP32 matrix that survives the
launch boundary. Config and layer coefficients are host values captured by
value. Order both launches on one stream or use events.

1. A half warp in one block computes the matrix via register shuffles.
   Concurrent token blocks cache each collapsed vector in shared memory,
   reduce its squared norm and write BF16 `[M,H]`.
2. Each thread reads four residuals and one branch value, mixes and adds in
   registers, then writes four BF16 results. No full-size scratch is needed.

The five-kernel baseline uses `split_pre` and `split_post` with caller-provided
FP32 scratch of `M*H` and `M*4*H` elements respectively. Both can reuse the
larger buffer. Launch wrappers allocate nothing and do not synchronize.
The build enables verbose ptxas diagnostics and treats spills and local memory
warnings as errors. The resource test checks zero local bytes per thread.

Both benchmarks report median microseconds for a 40-layer in-place round
with an identity branch, M=1, H=5120 and eight sweeps. They reset inputs
outside timing and check final BF16 parity. The CUDA benchmark times graph
replay with events and checks 200 split versus 80 fused nodes. CUDA CTests
return skip code 77 when the required device or driver is unavailable.
