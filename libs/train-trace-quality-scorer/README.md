# train-trace-quality-scorer

`train-trace-quality-scorer` is a standalone C++20 library for deterministic quality scoring of multi-turn coding-session trajectories. It has no runtime dependencies and keeps the existing MIT license as the project license.

## What it measures

Each `Trajectory` contains ordered `Turn` records. Turns may carry tool calls with explicit success flags. `extract_features` computes

- turn count and tool-call success ratio
- delimiter balance for fenced code and plain text code snippets
- unit-test pass and failure signals
- build-error recovery convergence
- repeated word 3-gram ratio
- empty, placeholder, and stub-body evidence
- truncated-chain markers

The extractor uses bounded fixed-capacity working storage and does not allocate. `score_trajectory` combines normalized structural, verification, diversity, and completeness components with configurable `RubricWeights`.

## Hard rejects and buckets

`QualityScore::hard_reject` is set for excessive repetition, zero passing-test signals, excessive stub evidence, truncation, severe syntax imbalance, unrecovered build errors, or too few turns. Every decision carries stable `ReasonTag` values. Non-rejected scores are placed in `high_quality` or `borderline` using rubric thresholds. Scores and tags are deterministic for the same input.

`filter_batch` preserves input order and returns score records, bucket index lists, and a ten-bin score histogram. `StreamingBatchFilter` provides the same classification incrementally. `calibrate_thresholds` computes deterministic quantile thresholds from a completed score span when a dataset-specific calibration is desired. The `thread_count` argument is accepted by `filter_batch` so callers can keep one configuration across deployments. Classification remains deterministic for every value.

## Minimal example

```cpp
#include "train_trace/quality_scorer.hpp"

train_trace::Trajectory trajectory;
trajectory.id = "session-17";
trajectory.turns.push_back({"assistant", "Implemented the change. tests passed.", {}, false});
const train_trace::QualityScore score = train_trace::score_trajectory(trajectory);
```

Build with CMake and C++20. The project registers eight focused CTest cases covering feature extraction, hard rejects, batch and streaming behavior, thread-count parity, calibration, boundaries, hot-path allocations, and stable names.

## Benchmark

The included benchmark scores 12,000 synthetic trajectories and reports throughput over the full batch operation. A Release run in this repository produced the following measured result.

```
trajectories=12000 high_quality=12000 borderline=0 rejected=0
trajectories_per_sec=47823.16 MB_per_sec=7.39
```

The numbers are machine-dependent. Re-run `build-rel/train_trace_quality_bench` to measure the current host.
