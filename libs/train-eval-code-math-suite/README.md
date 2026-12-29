# train-eval-code-math-suite

`train-eval-code-math-suite` is a standalone, deterministic C++20 evaluation engine for offline math, algorithmic coding, and structured instruction-following suites. It has no runtime dependencies beyond the C++ standard library and is released under the repository's MIT license.

## Features

- Stable exact unbiased `pass@k`, Wilson 95% intervals, and paired McNemar checkpoint testing.
- Math answer extraction for signed values, fractions, scientific notation, and LaTeX-style `\\boxed{...}` answers.
- Format constraints for word and line counts, required sections, and required top-level JSON keys.
- Multi-case output comparison with exact, trimmed, or whitespace-token modes.
- Deterministic task ordering, candidate-provider callbacks, category score breakdowns, JSON and Markdown reports, and baseline/candidate diffs.

## Build and test

```sh
cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
cmake --build build-rel -j1
ctest --test-dir build-rel --output-on-failure
```

For sanitizer verification, configure with `-DTECM_ENABLE_SANITIZERS=ON` in a separate build directory. The public headers are under `include/tecm` and the target to embed is `tecm`.

## Benchmark

The benchmark grades 24,000 synthetic responses, with 8,000 math, 8,000 format, and 8,000 code cases. Run `build-rel/eval_suite_bench` to print the measured sample count, elapsed seconds, and samples per second. The Release measurement for this repository will be recorded here after the verification run.

Release benchmark measurement: 24,000 samples in 0.00853067 seconds at 2,813,380 samples/sec on the verification host.
