# tier-m5-union-prefetch-sched

`tier_m5_union_prefetch_sched` is a standalone C++20 library for speculative
expert prefetch planning. It has no runtime dependencies and keeps the existing
MIT license in `LICENSE`.

## Behavior

For each speculative token, a routing set contains expert IDs and gate weights.
The transition model stores sparse top-R rows for one-step and two-step
transitions. A token distribution is the gate-weighted sum of its selected
rows. The scheduler combines the token distributions with

```
P_union(e) = 1 - product_m(1 - P_m(e))
```

Experts marked resident are removed. Remaining candidates are ranked by

```
expected_utility(e) = P_union(e) * weight_factor(e) / size_bytes(e)
```

The selected result is the maximal ranked prefix that fits the layer byte
budget. The scheduler allocates all work buffers during construction. Repeated
calls to `schedule` use dense generation stamps, caller-owned spans, and no
hot-path heap allocations.

`TransitionModel::update_row_ema` applies an online exponential moving average
to sparse rows. `cancel_stale_prefetch(k)` removes selected candidates whose
token mask has no support before rejected speculative position `k`, and exposes
the removed IDs through `canceled_experts()`.

## Build and test

```sh
cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure
```

The test suite has eight deterministic CTests. They cover union arithmetic,
EMA updates, resident filtering, utility ranking, byte-prefix boundaries,
stale cancellation, maximum token counts, deterministic repeatability, metric
calculation, and allocation-free scheduling.

## Benchmark

The benchmark uses deterministic in-memory routing and transition rows. It
compares naive per-token top-1 transition prefetch with exact union
probabilities for `M = 1, 2, 4, 5, 8`. It prints latency in microseconds per
layer and writes `union_prefetch_pareto.csv` with hit rate, hit-rate gain,
precision, recall, wasted-byte ratio, and latency for each budget.

```sh
./build-rel/union_prefetch_bench
```

The following values were measured from the Release benchmark in this
repository. The columns are naive hit rate, union hit rate, hit-rate gain, union
wasted-byte ratio, and union scheduling latency in microseconds per layer.

| M | Budget | Naive hit | Union hit | Gain | Union wasted | Latency us/layer |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 0.4417 | 0.7500 | 0.3083 | 0.5476 | 0.4023 |
| 1 | 256 | 0.4417 | 0.8750 | 0.4333 | 0.7506 | 0.4351 |
| 1 | 512 | 0.4417 | 0.8750 | 0.4333 | 0.8832 | 0.3778 |
| 1 | 1024 | 0.4417 | 0.8750 | 0.4333 | 0.9175 | 0.3834 |
| 2 | 128 | 0.3583 | 0.3792 | 0.0208 | 0.5597 | 0.7300 |
| 2 | 256 | 0.4375 | 0.7458 | 0.3083 | 0.6009 | 0.7031 |
| 2 | 512 | 0.4375 | 0.8417 | 0.4042 | 0.7794 | 0.7124 |
| 2 | 1024 | 0.4375 | 0.8750 | 0.4375 | 0.8857 | 0.7305 |
| 4 | 128 | 0.2333 | 0.2281 | -0.0052 | 0.5937 | 1.2263 |
| 4 | 256 | 0.3771 | 0.4396 | 0.0625 | 0.5538 | 1.1774 |
| 4 | 512 | 0.4385 | 0.6958 | 0.2573 | 0.6479 | 1.2605 |
| 4 | 1024 | 0.4385 | 0.8667 | 0.4281 | 0.7790 | 1.2062 |
| 5 | 128 | 0.1983 | 0.2008 | 0.0025 | 0.5637 | 1.4247 |
| 5 | 256 | 0.3375 | 0.3517 | 0.0142 | 0.5928 | 1.4059 |
| 5 | 512 | 0.4383 | 0.6300 | 0.1917 | 0.6135 | 1.3718 |
| 5 | 1024 | 0.4383 | 0.8500 | 0.4117 | 0.7307 | 1.4063 |
| 8 | 128 | 0.1359 | 0.1490 | 0.0130 | 0.5876 | 1.7888 |
| 8 | 256 | 0.2458 | 0.2812 | 0.0354 | 0.5773 | 1.7757 |
| 8 | 512 | 0.4068 | 0.4885 | 0.0818 | 0.5532 | 1.7907 |
| 8 | 1024 | 0.4380 | 0.7693 | 0.3312 | 0.6182 | 1.8336 |

The metric helper defines hit rate and recall as actual expert requests found
in the prefetch set. Precision is found requests divided by prefetched IDs.
Wasted-byte ratio is bytes prefetched for IDs absent from the actual request
set divided by all prefetched bytes.
