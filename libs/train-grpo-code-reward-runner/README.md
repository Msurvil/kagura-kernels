# train-grpo-code-reward-runner

A standalone C++20 library for scoring code evaluations, normalizing GRPO
advantages and running local test executables. The library uses the standard
library and operating system APIs. It is licensed under the [MIT license](LICENSE).

## Use

Add this directory with `add_subdirectory` and link your target to
`grpo::reward`. The caller supplies compilation, test and style observations.

```cpp
#include <grpo/advantage.hpp>
#include <grpo/reward.hpp>
#include <array>
#include <chrono>

int main() {
    using namespace std::chrono_literals;
    const grpo::CodeRewardEvaluator evaluator;
    std::array<double, 4> rewards{}, advantages{};
    for (unsigned i = 0; i < rewards.size(); ++i) {
        const grpo::Evaluation input{
            .compiled = true, .warning_free = true,
            .passed = i, .total = 3, .sanitizer_clean = true,
            .runtime = 25ms, .runtime_budget = 50ms
        };
        rewards[i] = evaluator.evaluate(input).value();
    }
    grpo::normalize_advantages(rewards, advantages);
    return advantages.front() < 0 && advantages.back() > 0 ? 0 : 1;
}
```

## Reward policy

Compilation failure scores −1. On success, start at −1, apply the following
components and clamp the result to [−1, 1]. The returned `RewardBreakdown`
exposes each credit and the combined positive penalty before subtraction.

| Observation | Change |
|---|---:|
| Compiled | +0.25 |
| Warning free | +0.125 |
| Unit tests | +1.25 × passed / total, or 0 for no tests |
| Sanitizer clean | +0.25 |
| Finished within a positive runtime budget, inclusive | +0.125 |
| Formatting failed | −0.125 |
| Source exceeds a positive byte budget | −0.125 × min(excess / budget, 1) |

A timeout forfeits the runtime bonus. Count unfinished tests in `total` to
retain partial credit. Negative durations and `passed > total` throw
`std::invalid_argument`.

## Group advantages

`normalize_advantages(rewards, output, options)` takes equal-length spans of
4–32 doubles and supports in-place use. Scoring and normalization allocate no
heap memory for valid inputs. For population standard deviation σ and default
ε = 1e−8, each advantage is `(rᵢ − mean) / (σ + ε)`. Ties across the whole
group produce exact zeros, even with ε = 0.

* `AdvantageMode::standard` gives zero mean and variance (σ / (σ + ε))² for
  nonconstant groups. Set `.epsilon = 0.0` for unit variance.
* `rank` standardizes ranks with ties assigned their average rank.
* `clipped` clamps standard advantages to ±`clip_limit` (default 2).
  Clipping can change both the mean and variance.

Invalid sizes, nonfinite scores, invalid modes, negative or nonfinite ε and
nonpositive or nonfinite clipping limits in clipped mode throw
`std::invalid_argument` before writing output.

## Executing tests

`grpo/process.hpp` provides `LocalProcessRunner` and `MockProcessRunner`.
Call `run({path, arguments, timeout})` or `run_batch(specs, max_workers)`.
A batch uses at most the requested number of workers and returns results in
input order. Only exit code zero passes. Results include status, exit code
or signal, elapsed time and any launch or system error.

* The local runner launches a path directly with UTF-8 arguments, without a
  shell or output capture. A timeout stops the process group on Linux or the
  job on Windows. Launch, scheduling and cleanup can add latency. Use trusted
  executables or provide isolation separately. The runner provides no sandbox.
* The mock takes a map from paths to `MockOutcome{exit_code, runtime}` and
  never sleeps. Missing paths fail to launch. A simulated runtime exceeding
  the timeout returns `timed_out` with elapsed time capped at the timeout.
  See [the parallel test](tests/test_parallel.cpp) for a scoring example.

Use a nonempty path, no embedded NULs, a timeout of 1–4,294,967,294 ms and
a positive worker count. Fixed observations and mock timings give reproducible
scores. Real wall times depend on host load.

## Build and verify

The commands below use the repository's build-slot wrapper. CMake 3.20+
and a C++20 compiler are required. For multi-configuration builds select
`--config Release` when building and `-C Release` when testing.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/grpo_reward_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DGRPO_SANITIZERS=ON -DGRPO_BENCHMARK=OFF
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

## Benchmark

The single-threaded benchmark generates 16,384 groups from a fixed seed
before timing. After one warm-up pass, each sample scores and normalizes
131,072 groups over eight passes. The median of five samples gives throughput
and mean time per group, excluding process execution.

Measured on Linux x86-64, Ryzen 7 5800X, GCC 13.3 Release, using standard
advantages with ε = 1e−8. Timing varies with hardware and system load.

| G | Groups/sec | ns/group | Checksum |
|--:|-----------:|---------:|---------:|
| 8 | 6,774,998 | 147.60 | 4095.423175140 |
| 16 | 3,670,319 | 272.46 | −3317.195872247 |
