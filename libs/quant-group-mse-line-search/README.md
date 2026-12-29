# quant-group-mse-line-search

An MIT-licensed C++20 library for choosing a clipping threshold per weight group.
It accepts 32, 64, 128 or 256 floats and supports 2, 3, 4 and 8 bits. The
optimizer and evaluator use fixed-size stack storage and have no dependencies
beyond the standard library.

## Use

Add the directory with `add_subdirectory(quant-group-mse-line-search)` and link
your target to `qmse::qmse`.

```cpp
#include <qmse/search.hpp>
#include <array>

int main() {
    std::array<float, 32> x{4.0f, -2.2f, 0.7f, 1.6f, -0.5f};
    qmse::Options options;
    options.bits = 3;
    options.mode = qmse::Mode::symmetric;
    options.method = qmse::Method::brent;
    options.cosine_weight = 0.2;

    const auto result = qmse::optimize(x, options);
    if (result.status != qmse::Status::ok) return 1;
    const auto& q = result.best.quantizer;
    const int code = q.encode(x[0]);
    const double reconstructed = q.decode(code);
    return reconstructed > q.clip_hi;
}
```

Pass a same-size span of nonnegative finite floats as the third argument to
`optimize` for importance weighting. For a single ratio in [0, 1], use
`qmse::evaluate(x, ratio, options, importance)` and read `point` after checking
`status`. Invalid inputs, sizes, options and unavailable backends return a status
without throwing. All input values must be finite.

## Quantization and search

* **Symmetric** uses endpoints `±p * max(abs(x))` and signed codes from
  `-K` to `K`, where `K = 2^(bits-1) - 1`. Zero is exact. At 2 bits this
  gives three reconstruction levels.
* **Asymmetric** uses all `2^bits` affine levels. Each endpoint `e` of the
  original min–max interval becomes `a + p * (e - a)`, where `a` is zero
  clamped to that interval. A one-sided group keeps its endpoint nearest zero.
* Encoding saturates and rounds to nearest with ties to even under the default
  floating-point environment. Decoding maps the outer codes exactly to the
  endpoints. Constant groups reconstruct exactly at `p = 1`.

For importance weights `a[i]` (default 1) and reconstruction `q`, the score is

```text
MSE = sum(a * (x - q)^2) / sum(a)
cos = sum(a * x * q) / (sqrt(sum(a * x^2)) * sqrt(sum(a * q^2)))
J   = (1 - cosine_weight) * MSE + cosine_weight * (1 - cos)
```

Cosine is 1 when both weighted norms vanish and 0 when only one does. All-zero
importance gives zero loss and keeps the baseline. MSE uses the input scale.
The default `cosine_weight` is 0 and its range is [0, 1].

The search scores the unclipped baseline first, samples a uniform grid, then
refines the winning interval with Brent's method (default) or
`Method::golden_section`. It retains the lowest observed J, breaking ties by
lower MSE then larger ratio. With `protect_mse = true` (default), the selected
weighted MSE cannot exceed the baseline. Set it to false to allow a better
angle to outweigh an MSE increase. Exact groups can tie the baseline.

| Option | Default | Valid range |
| --- | ---: | --- |
| `p_min` | 0.25 | [0, 1] |
| `grid_intervals` | 16 | 1–4096 |
| `max_iterations` | 40 | 1–256 |
| `tolerance` | 1e-6 | Positive finite ratio width, floored at 16 double epsilons |

`Result` includes `baseline`, `best`, `backend`, `evaluations`, `iterations` and
`converged`. Hitting the iteration limit leaves the best sample available with
`converged == false`. The objective can have multiple local minima, so bracket
convergence gives no global optimality guarantee.

`Backend::automatic` uses AVX2 when compiled in and supported by the CPU and OS.
Only the vector kernel needs AVX2 compiler flags. Both paths use FP64 arithmetic
and the same reduction order. Select `Backend::scalar` for the reference or
`Backend::avx2` to require SIMD. Build with `-DQMSE_ENABLE_AVX2=OFF` for scalar only.

## Build and verify

Use CMake 3.21 or newer and a C++20 compiler. The commands below use the
workspace's `oss-build-slot` scheduler. Omit that prefix on standalone systems.

```sh
cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/mse_search_bench
./build-rel/mse_search_bench --scalar

cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DQMSE_SANITIZERS=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

The sanitizer option enables ASan and UBSan with GCC or Clang. For a
multi-configuration MSVC build, pass `--config Release` to the build command
and `-C Release` to CTest. The eight tests cover encoding, scoring, known
optima, edge cases, validation, bitwise parity, MSE reduction and allocations.

## Measured performance

One Linux Release run on a Ryzen 7 5800X with GCC 13.3, single-threaded. Each row
used the same 65,536 seeded Laplace groups of 128 values with default search
settings and pure MSE. Timing excludes input generation and includes validation,
baseline scoring and refinement. SQNR gain is
`10 log10(sum(baseline MSE) / sum(best MSE))`. Both backends agreed at the
precision shown. Every search converged.

| Method | Mode | Bits | AVX2 groups/s | AVX2 ns/group | Scalar groups/s | MSE drop | SQNR gain (dB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Brent | Sym | 2 | 349,549 | 2860.8 | 46,582 | 58.27% | 3.795 |
| Brent | Sym | 3 | 342,684 | 2918.1 | 59,329 | 40.57% | 2.260 |
| Brent | Sym | 4 | 338,838 | 2951.3 | 65,923 | 18.08% | 0.866 |
| Brent | Asym | 2 | 349,165 | 2864.0 | 57,080 | 59.94% | 3.972 |
| Brent | Asym | 3 | 343,433 | 2911.8 | 62,039 | 27.78% | 1.413 |
| Brent | Asym | 4 | 338,500 | 2954.2 | 64,050 | 10.21% | 0.468 |
| Golden | Sym | 2 | 219,953 | 4546.4 | 36,876 | 58.27% | 3.795 |
| Golden | Sym | 3 | 218,478 | 4577.1 | 39,726 | 40.57% | 2.260 |
| Golden | Sym | 4 | 218,181 | 4583.4 | 40,988 | 18.08% | 0.866 |
| Golden | Asym | 2 | 216,158 | 4626.2 | 37,781 | 59.94% | 3.972 |
| Golden | Asym | 3 | 216,341 | 4622.3 | 38,958 | 27.78% | 1.413 |
| Golden | Asym | 4 | 201,644 | 4959.2 | 40,364 | 10.21% | 0.468 |
