# train-24g-dora-kld-distill

A standalone C++20 static library for training a DoRA projection against a sparse teacher. It uses double precision, has no external dependencies, and allocates no heap memory on successful calls. See [LICENSE](LICENSE) for the MIT terms.

## One training step

Link the CMake target `dora::dora`. Each call processes one example. Every matrix is column-major. For `n` inputs, `o` outputs and rank `r`, the frozen base has shape `n × o`, B has shape `n × r`, A has shape `r × o`, and the magnitude vector has length `o`.

```cpp
#include <dora/dora.hpp>
#include <dora/distill.hpp>

int main() {
    const double base[] = {1, 0, 0, 1, 1, 1};
    double b[] = {0.1, -0.2}, a[] = {0, 0, 0}, m[] = {1, 1, 1};
    const dora::Weights w{2, 3, 1, 0.5, base, b, a, m};
    const double x[] = {0.8, -0.3};
    double scratch[2], logits[3], dy[3], dm[3], da[3], db[2], dx[2];
    dora::forward(w, x, logits, scratch);

    const std::size_t ids[] = {2, 0};
    const double probabilities[] = {0.6, 0.3};
    const auto loss = dora::distill({ids, probabilities, 0.1}, logits, dy,
                                    {1.5, 1.0, 0.5});
    dora::backward(w, x, dy, {dm, da, db, dx}, scratch);
    for (int i = 0; i < 3; ++i) {
        m[i] -= 0.01 * dm[i];
        a[i] -= 0.01 * da[i];
    }
    for (int i = 0; i < 2; ++i) b[i] -= 0.01 * db[i];
    return loss.total < 0.0;
}
```

Supply disjoint writable spans of the exact sizes. Scratch holds `n` doubles and can be reused across calls. Backward recomputes each direction and overwrites gradients, so keep weights and input unchanged until backward finishes. `effective_weights` can materialize the full matrix separately.

## Gradients and numerical conventions

For each column let `d = W₀[:,j] + s B A[:,j]`, `u = d / ‖d‖₂`, and `h = uᵀx`. The effective column is `mⱼ u` and the output is `mⱼ h`. Given upstream derivative `gⱼ`, the column contributes

- `dmⱼ = gⱼ h` and `dx += gⱼ mⱼ u`
- `v = s gⱼ mⱼ (x − u h) / ‖d‖₂`
- `dA[:,j] = Bᵀ v` and `dB += v A[:,j]ᵀ`

The default `NormGradient::exact` differentiates the norm. `NormGradient::stop` replaces `x − u h` with `x`. Rank zero is supported. A zero or nonfinite direction or unrepresentable norm raises `std::domain_error`.

Supply 1 to 64 distinct token IDs and their teacher probabilities **at temperature T**, plus the mass of all omitted tokens. The order is arbitrary. Probabilities must be nonnegative and sum to one within `1e-12`. The library normalizes rounding error. A complete listing requires zero tail mass.

The student uses `softmax(logits / T)`. Both distributions group omitted tokens into one bucket. For bucket masses `p` and `q`, set `z = (p + q) / 2` and `c = Σ q log(q/z)`. The returned KL and JSD use natural logs and zero-mass terms contribute zero.

- `total = T² [α KL(p || q) + β JSD(p, q)]`
- `d_logits = T [α (q − p) + β q (log(q/z) − c) / 2]` for each listed token.
- Each omitted logit receives the tail bucket derivative times its conditional softmax within the tail. Separate normalization preserves that conditional distribution even when the student tail underflows.

Use finite inputs, positive T, nonnegative weights and representable intermediate results. Invalid dimensions, teacher data, logits or options raise `std::invalid_argument`. Output contents are unspecified on failure.

## Build and verify

```sh
cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
cmake --build build-rel -j1
ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/dora_distill_bench

cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DDORA_SANITIZE=ON
cmake --build build-asan -j1
ctest --test-dir build-asan -j1 --output-on-failure
```

Use CMake 3.20 or newer. For multi-configuration Windows builds add `--config Release` to the build and `-C Release` to CTest. Sanitizers target Linux. Automatic dispatch checks CPU and OS support for AVX2 and FMA. Pass `Backend::scalar` to force scalar execution or configure `-DDORA_ENABLE_AVX2=OFF` to omit the vector code. Explicit `Backend::avx2` raises `std::runtime_error` when unavailable.

The eight tests cover projections, both norm derivatives, a dense loss reference, logit derivatives, bitwise backend parity, convergence, bounds and heap allocations. Central differences for the detached variant hold the original norms fixed. In the synthetic Top-64 run, KL fell at every update from 0.12337234 to 0.00139997 over 200 steps.

## Release benchmark

One thread on a Ryzen 7 5800X under Linux with GCC 13.3. Each result is the median of nine samples after three warm-ups with fixed inputs and alternating backend order. Samples use six DoRA steps or 64 distillation steps. Both paths use FMA and the same reduction order.

| Workload | Scalar ms/step | AVX2 ms/step | AVX2 steps/s | Speedup |
| --- | ---: | ---: | ---: | ---: |
| DoRA forward + exact backward, 512 × 1024, rank 8 | 6.596107 | 3.329781 | 300.3 | 1.98× |
| Top-64 KL + JSD and gradient, 32,768 logits | 0.236409 | 0.064176 | 15,582.1 | 3.68× |
