# Speculative tree width cost model

This repository contains a standalone C++20 model for comparing linear
speculative verification chains with branching verification trees. It has no
runtime dependencies and exposes the implementation through
`report_engine/tree_cost_model.hpp`.

## Model

`Topology` stores a rooted token tree with at most sixteen nodes. Every child
has a conditional branch-selection probability and every token has a
conditional acceptance probability. The exact expectation is evaluated by

```
E(node) = p(node) * (1 + sum(child) q(child | node) * E(child))
```

Rejected tokens terminate a sampled path. `path_probability_sum()` checks that
the branch-selection probabilities of all root-to-leaf paths sum to one, and
`monte_carlo_expected()` provides a reproducible parity check.

`RoundCostModel` combines four terms. GPU work and memory traffic scale with
the number of verified nodes. Expert loading uses the exact expected unique
union for Zipf-distributed draws,

```
U(M) = sum_i (1 - (1 - q_i)^M)
```

and charges the non-resident fraction to NVMe bandwidth. The working set is
compared with VRAM capacity, and each additional micro-wave adds the configured
split delay.

`TopologyOptimizer` evaluates chain widths one through sixteen and enumerates
branching-factor vectors whose complete tree has at most sixteen nodes. Tree
levels receive a small diversity acceptance boost derived from their branching
factor, while `draft_alpha` sets the chain acceptance baseline.

## Build and test

```sh
cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure

cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug \
  -DREPORT_ENGINE_ENABLE_SANITIZERS=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure
```

The benchmark prints a matrix over `vram_hit_rate` and `draft_alpha`. `C`
means the fixed five-token chain has higher throughput, and `T` means the best
branching tree wins. It also reports the mean optimizer latency for 200 runs.

## Benchmark snapshot

The Release benchmark was run on the development host. The measured regime
table and optimizer latency are recorded below after the verification build.

```
tree-cost regime map (C=chain M=5, T=best branching tree)
alpha hit_rate chain_tokens_per_s tree_tokens_per_s winner
0.50 0.00 81.818 101.748 T
0.50 0.25 109.048 135.615 T
0.50 0.50 163.443 203.275 T
0.50 0.75 326.119 405.665 T
0.50 1.00 69452.189 93200.357 T
0.60 0.00 116.835 130.864 T
0.60 0.25 155.718 174.422 T
0.60 0.50 233.394 261.443 T
0.60 0.75 465.693 521.747 T
0.60 1.00 99176.651 119869.997 T
0.70 0.00 163.946 162.902 C
0.70 0.25 218.509 217.123 C
0.70 0.50 327.506 325.448 C
0.70 0.75 653.473 649.480 C
0.70 1.00 139167.490 149216.161 T
0.80 0.00 227.129 197.861 C
0.80 0.25 302.720 263.719 C
0.80 0.50 453.723 395.291 C
0.80 0.75 905.316 788.862 C
0.80 1.00 192801.427 181238.848 C
0.90 0.00 311.275 234.804 C
0.90 0.25 414.870 312.958 C
0.90 0.50 621.817 469.096 C
0.90 0.75 1240.713 936.150 C
0.90 1.00 264229.464 215077.747 C
0.95 0.00 363.011 247.849 C
0.95 0.25 483.824 330.345 C
0.95 0.50 725.167 495.157 C
0.95 0.75 1446.929 988.158 C
0.95 1.00 308146.346 227026.510 C
optimizer_mean_us 2756.541 checksum 284682.200
```
