# train-cpu-offload-muon-ortho

A standalone MIT-licensed C++20 Muon optimizer for row-major FP32 matrices in
host memory. It has no external dependencies. The caller manages any device
transfers and owns each parameter's weights, gradient and velocity.

## Use

Link the CMake target `muon::muon`. Construct one workspace per shape and
concurrent caller. Reuse the workspace across steps and across parameters of
that shape, keeping a separate velocity for each parameter.

```cpp
#include <muon/muon.hpp>
#include <vector>

int main() {
    muon::Workspace work(2, 3);
    std::vector<float> weights{1, 0, 0, 0, 1, 0};
    std::vector<float> gradient{0.1f, 0.3f, 0, 0, -0.2f, 0.1f};
    std::vector<float> velocity(weights.size(), 0.0f);
    muon::Options opt{0.02f, 0.95f, 0.01f, 1.0e-7f};
    work.step(weights, gradient, velocity, opt);
}
```

Options in order are learning rate, momentum, weight decay and epsilon. Defaults
are `0.02`, `0.95`, `0` and `1e-7`. With gradient H, velocity V, momentum β,
learning rate η, decay λ and w = max(rows, cols), each call computes

```text
V ← βV + H
U ← H + βV
W ← (1 − ηλ) W − η sqrt(w) orthogonalize(U)
```

Pass three disjoint spans of exactly `rows * cols` floats. Dimensions must be
positive. Options must be finite with η, λ ≥ 0, 0 ≤ β < 1 and epsilon > 0.
Invalid arguments throw `std::invalid_argument`, size overflow throws
`std::length_error`, and nonfinite or out-of-range step values throw
`std::domain_error`. A rejected step preserves both weights and velocity.

## Matrix operations

Let d = min(rows, cols). For tall input, the workspace transposes to d × w and
restores the orientation on output. `orthogonalize(input, output, epsilon)`
supports in-place use. It starts at X = U / (‖U‖F + epsilon), accumulating
the squared norm in FP64, then performs five FP32 iterations

```text
G ← X Xᵀ
X ← 3.4445 X + (−4.7750 G + 2.0315 G²) X
```

Zero stays zero. Positive rescaling of the full gradient history has little
effect when the direction norm dominates epsilon. Five iterations approximate
an orthogonal factor. Singular values can finish on either side of one and
zero singular values cannot be recovered.

* `gram(input, output)` writes the d × d product XXᵀ for wide or square input
  and XᵀX for tall input.
* `gemm(left, right, output, inner)` multiplies (rows × inner) by (inner × cols).
  For both product APIs, output must be disjoint from the inputs.

Automatic dispatch checks AVX2 and FMA support at runtime. The vector kernel
packs 192 × 96 panels, accumulates 6 × 16 tiles, and mirrors the lower triangle
for both symmetric products. Pass `muon::Backend::scalar` or
`muon::Backend::avx2` to select a backend explicitly. Requesting unavailable
instructions throws. Successful operations allocate no heap memory after
construction. The arena holds 3 × rows × cols + 2d² floats plus 18,439 floats
for the aligned AVX2 panel. `scratch_bytes()` reports its size.

## Build and verify

Use CMake 3.20+ and a C++20 compiler. These commands use this workspace's
`oss-build-slot` wrapper. Omit the wrapper on standalone installations.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/muon_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DMUON_ENABLE_SANITIZERS=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

For a multi-configuration MSVC generator, add `--config Release` to the build
and `-C Release` to CTest. The combined sanitizer option targets Linux GCC
and Clang. Configure with `-DMUON_ENABLE_AVX2=OFF` for a scalar-only build.

The eight tests cover products and tails, prescribed singular spectra,
independent FP32/FP64 references, rescaling and transpose invariance, optimizer
trajectories, two-factor training, allocation counting and invalid inputs.
On the 64 × 32 test at condition number 1.1, ‖XᵀX − I‖F fell from 5.4801
after normalization to 0.3633, with spectral norm below 1.045. At condition
number 100 the error fell from 5.4907 to 1.9314 with spectral norm below 1.148.
On the 8 × 16 target at condition number 1,000, training both factors for
500 steps reduced the Frobenius reconstruction error from 1.099 to 3.30e−6.

## Release benchmark

Measured on a shared Linux x86-64 host reporting a Ryzen 7 5800X, GCC 13.3.0
Release, one thread, AVX2/FMA. Each operation uses fixed-seed data, two warmups
and the median of nine timed calls. The step retains optimizer state between
calls. Setup and checksum calculation are outside the timed region.

| Shape | Five iterations (ms) | GFLOP/s | Full step (ms) | GFLOP/s |
| --- | ---: | ---: | ---: | ---: |
| 256 × 256 | 7.832 | 42.926 | 7.979 | 42.133 |
| 512 × 512 | 79.195 | 33.929 | 63.082 | 42.595 |
| 1024 × 512 | 115.407 | 40.739 | 113.701 | 41.350 |

Both rates use the same useful matrix work, `5 × [d(d+1)(w+d) + 2d²w]`
FLOPs. Each multiply-add counts twice and each symmetric triangle counts once.
Times include normalization, packing, transposes and elementwise operations.
The full step includes orthogonalization. Independent timing windows and host
load can put its measured median below the standalone median.
