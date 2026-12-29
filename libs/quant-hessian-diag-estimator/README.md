# quant-hessian-diag-estimator

A standalone C++20 library for estimating diagonal curvature, ranking layers and experts by quantization sensitivity, and generating mixed-precision planner inputs. It uses only the standard library and is distributed under the [MIT license](LICENSE).

## Build and test

Use CMake 3.20 or later with a C++20 compiler. The workspace uses `oss-build-slot` to schedule builds. Omit that prefix elsewhere.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/hessian_diag_bench
```

For ASan and UBSan on Linux, configure `build-asan` with `-DCMAKE_BUILD_TYPE=Debug -DQHESS_SANITIZE=ON` and repeat the build and test steps. For a multi-configuration generator, select `--config Release` when building and `-C Release` when testing. To embed the library, use `add_subdirectory(quant-hessian-diag-estimator)` and link `qhess::qhess`.

## Estimate and export

This example scores a two-output, three-input expert. The callback multiplies a probe by the downstream curvature matrix. For a layer without routing, use one expert with ID zero.

```cpp
#include <qhess/allocation.hpp>
#include <qhess/diagonal.hpp>
#include <array>
#include <fstream>
#include <iostream>

int main() {
    qhess::InputDiagonal inputs(3);
    inputs.observe(std::array{1.0, -2.0, 0.0}, 0.5);
    inputs.observe(std::array{0.0, 1.0, 3.0});

    qhess::Hutchinson probe(2);
    std::array<double, 2> downstream{};
    probe.estimate(downstream, 16, 42, [](auto z, auto hz) {
        hz[0] = 2.0 * z[0];
        hz[1] = 0.5 * z[1];
    });

    std::array<double, 6> h{};
    inputs.expand(downstream, h);
    qhess::regularize(h, 0.01);
    const std::array w{1.0, -0.2, 0.4, -0.7, 0.3, 0.1};
    std::array<qhess::ErrorCurve, 6> terms{};
    const auto score = qhess::estimate_sensitivity(w, h, terms, 3);
    const std::array rows{qhess::Expert{3, 7, score}};
    const qhess::AllocationTable table(rows);
    std::cout << table.json();
    std::ofstream csv("allocation.csv", std::ios::binary);
    csv << table.csv();
    return csv && std::cout ? 0 : 1;
}
```

## Model and limits

- `observe(x, c)` updates the uncentered diagonal `a[i] = 2 mean_t(c[t] x[t,i]^2)`. Each sample counts once, including zero-curvature samples. The nonnegative scalar `c` defaults to one. `expand` writes `H[r,i] = downstream[r] a[i]` in row-major order. This factorization assumes the row multipliers are shared across samples.
- `estimate` draws seeded random signs `z` and averages `z[i] (H z)[i]`. It returns the trace as the sum of the estimates. Supply a weight-space product to estimate a whole weight diagonal directly. A diagonal quadratic needs just one probe for exact recovery. Off-diagonal terms introduce sampling noise.
- `regularize` clips negative estimates to zero and adds `damp * mean(H)` to each clipped entry. Any remaining zero becomes the minimum positive normal `double` so that the diagonal is strictly positive, even for inactive experts.
- `estimate_sensitivity` uses the maximum absolute weight in each contiguous group as its scale. A group size of zero selects the entire array. The 1, 2, 4 and 8-bit uniform grids include both signed endpoints and nest exactly. Zero-scale groups have zero error. The 1.5 bpw model averages one-bit and two-bit squared errors with equal probability.
- Each `terms[j][b]` is `H[j] E[(w[j] - q_b(w[j]))²]`. Summing over weights gives `error[b]`. Omit `terms` to skip the per-weight output. The curve is nonincreasing for these grids. Actual codec errors can differ.

Construct workspaces once and reuse them with separate output buffers. Successful observation, probing with an allocation-free callback, expansion, regularization and scoring allocate no heap memory. Call `reset()` on the input accumulator between experts. Its diagonal view borrows the workspace. The table owns its ranked data and exports allocate strings. Invalid sizes, nonfinite inputs, missing observations and arithmetic overflow raise standard exceptions.

## Planner contract

`experts()` and `layers()` rank by decreasing `sensitivity_score`, the error at 1.5 bpw. Layer curves sum the experts' errors. Ties use ascending layer and expert IDs. Each pair of IDs must be unique.

JSON and CSV contain the ranked expert rows with `layer`, `expert_id`, `sensitivity_score`, `weight_count`, `error` and `delta_error_per_byte`. JSON keys each curve by `1.5`, `2.0`, `4.0`, `8.0` in that order. CSV flattens them into columns such as `error_2.0`. Both use locale-independent numbers and LF line endings.

For `N` weights the modeled cost is `N * bpw / 8` bytes. Each upgrade from `a` to `b` saves `(error[a] - error[b]) / (N * (b - a) / 8)` error per additional byte. The baseline entry is zero. Use the full error curves for discrete optimization. Apply any packing, padding, mask and scale overhead separately.

## Benchmark

`bench/hessian_diag_bench.cpp` processes 40 layers × 128 experts × 2,048 weights on one thread. Each expert uses four input samples, four probes of the input diagonal with a synthetic pairwise coupling, damping and all four precision scores in groups of 128. The timer excludes data generation, ranking and checksum verification. Seed 1234567 fixes the inputs and probe sequences.

The Release build measured **527.428 ms** per pass, or **19.881 Mweights/s** for 10,485,760 weights. This was the median of three timed runs after one warmup on x86-64 Linux (Ryzen 7 5800X, GCC 13.3). All passes produced the same checksum of `2121116.144693322`.
