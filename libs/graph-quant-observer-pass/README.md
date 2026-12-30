# graph-quant-observer-pass

`graph-quant-observer-pass` is a standalone C++20 library for calibration-aware
compute graph rewrites. It inserts activation observers into a small graph IR,
computes quantization parameters, and folds calibrated parameters into adjacent
quantize nodes.

The implementation has no runtime dependencies and uses only the C++ standard
library. It builds on Linux with GCC or Clang and on Windows with MSVC 19.44.

## Capabilities

- Min-max calibration with finite-value filtering
- Percentile clipping backed by deterministic reservoir sampling
- MSE clipping with a fixed candidate search over the reservoir
- Symmetric and asymmetric quantization parameter calculation
- Graph edge rewriting with observer identity nodes
- Scale folding into quantize consumers
- Idempotent insertion when an output already has an observer
- Allocation-free repeated observation after observer construction
- Deterministic benchmark data and seeded sampling

## Layout

- `include/graph_quant_observer` contains the public graph, observer, pass, and
  aggregate headers
- `src` contains the implementation
- `tests` contains eight focused CTest executables
- `bench/calibration_bench.cpp` contains the reproducible calibration benchmark

## Build and test

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure
```

The sanitizer configuration enables AddressSanitizer and UndefinedBehaviorSanitizer.

```sh
oss-build-slot cmake -S . -B build-asan \
  -DCMAKE_BUILD_TYPE=Debug -DGQO_ENABLE_SANITIZERS=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure
```

## Minimal use

```cpp
#include "graph_quant_observer/graph_quant_observer.hpp"

#include <array>
#include <span>

int main() {
    using namespace graph_quant_observer;

    Graph graph;
    graph.add_node(OpKind::Input, "input", {}, {"x"});
    graph.add_node(OpKind::Relu, "relu", {"x"}, {"activation"});
    graph.add_node(OpKind::Quantize, "quantize", {"activation"}, {"q"});

    PassConfig pass_config;
    pass_config.observe_ops = {OpKind::Relu};
    pass_config.observer.kind = ObserverKind::Percentile;
    pass_config.observer.percentile = 0.999F;

    const std::array<float, 4> calibration_values{0.0F, 0.25F, 1.0F, 2.0F};
    const CalibrationSample sample{"activation", calibration_values};
    CalibrationObserverPass pass(pass_config);
    const PassResult result =
        pass.run(graph, std::span<const CalibrationSample>(&sample, 1));
    return result.observers_inserted == 1 ? 0 : 1;
}
```

The pass creates an observer node with an output such as
`activation.observer1`. Consumers of the original activation consume that
output. A quantize consumer receives the observer's calibrated parameters and
sets `scale_folded` to `true`.

## Observer behavior

`Observer::observe` accepts a `std::span<const float>`. NaN and infinity values
are ignored. Min-max keeps running bounds. Percentile and MSE observers use a
fixed-size reservoir allocated by `make_observer`, so the observation hot path
does not allocate. The reservoir uses an xorshift generator seeded through
`ObserverConfig::seed`.

MSE calibration evaluates evenly spaced clipping thresholds from one quarter to
the full observed absolute peak. The best mean squared reconstruction error is
stored in `QuantizationParams::mse`.

## Benchmark result

The Release benchmark uses 65,536 deterministic samples, 48 calibrations per
observer, an input range close to `[-3, 3]`, and fixed seeds. Measurements were
collected from `graph_quant_observer_bench` in this repository.

| observer | elapsed ms | throughput Msamples/s | latency us per calibration | scale | relative scale error | reconstruction RMSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| minmax | 7.69983 | 408.54496 | 160.41319 | 0.02362 | 0.00004 | 0.00683 |
| percentile | 31.47865 | 99.93212 | 655.80515 | 0.02360 | 0.00083 | 0.00683 |
| mse | 56.99051 | 55.19740 | 1187.30235 | 0.02362 | 0.00004 | 0.00683 |

Timing varies with the host processor. The benchmark keeps its seed and input
generation fixed so relative comparisons remain reproducible.

## License

The project is released under the MIT license in `LICENSE`.
