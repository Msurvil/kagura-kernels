# moe-multi-layer-lookahead-markov

`moe-multi-layer-lookahead-markov` is a standalone C++20 MIT-licensed predictor for cold-tail Mixture-of-Experts prefetching. It combines a normalized low-rank hidden-state projection with fixed-capacity cross-layer Markov tables for one-, two-, and three-layer lookahead. Rank-aware fusion gives ranks 4 and 5 their own calibrated weights, which makes the prefetch budget useful for experts likely to leave the hot memory tier.

## Build

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j1
ctest --test-dir build --output-on-failure -j1
./build/bench_lookahead_markov
```

The public implementation is `include/moe/lookahead_markov.hpp` and has no runtime dependencies. Enable optional AVX2 projection dot products with `-DMOE_ENABLE_AVX2=ON`. GCC and Clang use `-mavx2`, while MSVC uses `/arch:AVX2`.

## API outline

`TraceWriter` and `TraceReader` handle a versioned little-endian binary format. `SyntheticTraceGenerator` creates deterministic Zipf-like, correlated multi-layer traces. Construct `LookaheadMarkovPredictor` with `PredictorConfig`, call `train` for an offline trace or `update` for online observations, and pass caller-owned spans to `predict`. Predictor scratch buffers are allocated during construction, so prediction itself performs no dynamic allocation.

The benchmark prints `us/layer` and a Pareto CSV with overall Recall@k, cold-tail Recall@k, and the measured cold-tail stall-reduction proxy.

## License

MIT. See `LICENSE`.
