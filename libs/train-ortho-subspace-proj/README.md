# train-ortho-subspace-proj

`train-ortho-subspace-proj` is a standalone C++20 library for extracting a
contrastive activation subspace and removing that subspace from linear weights.
It has no runtime dependencies. The repository keeps its supplied MIT license
in `LICENSE`.

## Operations

`extract_contrastive_subspace` accepts two row-major activation matrices. It
returns the raw positive-minus-negative mean difference, a deterministic
orthonormal basis, singular values, and the total centered variance. Each class
is centered around its own mean before the two centered sample sets are pooled.
The covariance is applied implicitly as

```
C x = (1 / (N_pos + N_neg)) sum_i centered_i * (centered_i dot x)
```

so extraction does not allocate a dense `D x D` covariance matrix. Top
components use deflated power iteration with two modified Gram–Schmidt passes
per iteration. The sign of every component is canonicalized by its largest
absolute coordinate, which makes repeated runs byte-for-byte deterministic.
`ExtractionOptions::variance_threshold` enables incremental rank selection.

For an orthonormal basis `U`, column-space projection computes

```
W_out = W - (W U) U^T
```

and row-space projection computes `W_out = W - U (U^T W)`. Scalar reference,
AVX2/FMA, and dispatching entry points are available. The in-place routines do
not allocate heap memory and are suitable for repeated hot-path calls.

## Build and test

```sh
cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure
```

AVX2/FMA kernels are enabled automatically when the compiler accepts the
corresponding flags. Set `-DTRAIN_ORTHO_ENABLE_AVX2=OFF` for a scalar-only
build. The same public headers build with GCC, Clang, and MSVC C++20.

## Numerical checks

The test suite covers extraction, projection in both orientations, edge cases,
deterministic parity, serialization round trips, allocation-free in-place
projection, and one-dimensional boundaries. `orthonormality_error`,
`projection_idempotence_error`, `nullspace_error`, and
`orthogonal_preservation_error` expose the core invariant checks used by the
tests. The expected tolerance for these checks is `1e-6` or tighter in normal
double-precision inputs.

## Deterministic basis serialization

`serialize_basis` emits a locale-independent text format with a version marker,
dimensions, and 17 significant digits per value. `deserialize_basis` validates
the marker, dimensions, finite values, and trailing input.

## Release benchmark

The benchmark was run from the Release build on this host with `D=4096`, 8
positive and 8 negative samples, 256 weight rows, and 16 power iterations.
Times are milliseconds. GFLOP/s uses the operation counts for the configured
sample and weight sizes.

| k | extraction ms | extraction GFLOP/s | projection ms | projection GFLOP/s |
|---:|---:|---:|---:|---:|
| 1 | 2.931 | 0.715 | 4.871 | 0.861 |
| 2 | 5.389 | 0.778 | 5.334 | 1.573 |
| 3 | 7.991 | 0.787 | 2.489 | 5.056 |
| 4 | 11.111 | 0.755 | 3.452 | 4.861 |
| 5 | 14.493 | 0.724 | 4.614 | 4.545 |
| 6 | 18.164 | 0.693 | 5.964 | 4.219 |
| 7 | 21.016 | 0.699 | 8.079 | 3.634 |
| 8 | 23.134 | 0.725 | 10.831 | 3.098 |
| 9 | 26.273 | 0.718 | 11.905 | 3.171 |
| 10 | 28.171 | 0.744 | 13.164 | 3.186 |
| 11 | 29.988 | 0.769 | 14.586 | 3.163 |
| 12 | 31.618 | 0.796 | 15.628 | 3.221 |
| 13 | 37.063 | 0.736 | 16.953 | 3.216 |
| 14 | 38.101 | 0.771 | 18.479 | 3.178 |
| 15 | 38.313 | 0.821 | 18.318 | 3.206 |
| 16 | 38.012 | 0.883 | 18.261 | 3.216 |

The benchmark prints a checksum to keep the measured projection work live.
