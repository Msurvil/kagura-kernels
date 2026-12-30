# train-lr-schedule-checkpoint

A standalone C++20 library for learning rates, global gradient clipping and resumable training metadata. MIT licensed, with no external dependencies. Link the CMake target `trs::trs` and include `<trs/checkpoint.hpp>`, or use `<trs/schedule.hpp>` and `<trs/grad_clip.hpp>` independently.

## Build and verify

The commands below use the workspace's optional build-slot wrapper. Outside this workspace, omit `oss-build-slot`. CMake 3.20 or newer is sufficient.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/lr_ckpt_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DTRS_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

For multi-configuration Windows builds, add `--config Release` to the build and `-C Release` to CTest. The combined sanitizers use GCC or Clang on Linux. Set `TRS_AVX2=OFF` for scalar-only builds or `TRS_BENCHMARK=OFF` to omit the benchmark.

## Training loop

```cpp
#include <trs/checkpoint.hpp>

template<class Trainer>
void train(Trainer& trainer) {
    trs::CheckpointManager files("train.trs");
    trs::TrainingState state;
    state.lr_state.config = {trs::Schedule::WSD, 100, 10000, 3e-4, 1e-5, 0.8};
    state.grad_stats.config.skip_spikes = true;
    if (auto saved = files.load()) state = saved->state;
    auto lr = trs::LearningRate::restore(state.lr_state);
    auto clips = trs::GradClipTracker::restore(state.grad_stats);

    trainer.restore(state);
    while (trainer.has_batch()) {
        std::span<float> gradient = trainer.gradient();
        auto result = clips.clip(gradient);
        if (!result.skip) trainer.update(gradient, lr.next());
        ++state.step;
        state.lr_state = lr.state();
        state.grad_stats = clips.state();
        trainer.snapshot(state); // Fill counters, RNG and losses.
        files.save(state);
    }
}
```

The example counts every micro-step and advances the scheduler only for accepted updates. Save at the desired recovery interval. Keep the caller's 64-bit RNG state, data position, model and optimizer in sync with that boundary. Model weights and optimizer buffers are outside this metadata file.

### Learning rates

`lr_at(config, step)` is stateless. `current()` reads the same rate and `next()` returns it before advancing. Use finite `0 <= lr_min <= lr_max` and `warmup_steps < total_steps`. Invalid configurations throw `std::invalid_argument`. Linear warmup starts at zero and reaches exactly `lr_max` at the warmup boundary. Zero warmup starts at the peak. At and beyond `total_steps`, all schedules return exactly `lr_min`.

For decay progress `t` from 0 to 1, the weight below interpolates from peak (1) to floor (0).

| Schedule | Weight or rule |
| --- | --- |
| Cosine | `(1 + cos(pi*t)) / 2` |
| Linear | `1 - t` |
| ConstantWithWarmup | Hold the peak until the terminal step. Set both rates equal for a constant endpoint. |
| InverseSqrt | Rescale `1/sqrt(max(1, warmup_steps) + elapsed)` to span both endpoints, with elapsed measured since warmup. |
| WSD | Hold for `floor(stable_fraction * post_warmup_steps)`, reserving at least one decay step. Measure `t` over the remaining tail. |

WSD accepts a stable fraction in [0, 1]. Tails are cosine, square root (`1 - sqrt(t)`) or exponential (`(exp(-r*t) - exp(-r)) / (1 - exp(-r))` with positive `exponential_rate`).

### Gradients

`global_norm` uses double accumulation in a fixed order. Runtime dispatch selects AVX2/FMA when supported. `Kernel::Scalar` forces the reference path. `clip` scales in place by `min(1, max_norm / (norm + epsilon))`, with coefficient 1 for a zero denominator. `observe` tracks a precomputed norm without scaling.

The first positive norm seeds the EMA. A spike exceeds `spike_factor * prior_ema` while the EMA is positive. Skipped spikes and invalid norms leave the gradient, EMA and rolling window untouched. Check `result.skip` before applying an update. `clip_rate()` covers the last 1–256 accepted observations, as configured by `window`. The hot path uses fixed storage.

### Recovery

Each 227-byte little-endian record holds the `TRS1` tag, size, all training fields including both configurations and clip history, and CRC32C over the preceding bytes. Use one writer per path and an existing directory. The manager first publishes a validated old primary as `.prev`, then publishes the new primary. Both use same-directory temporary files, flush and atomic replacement. Linux syncs the file and parent directory. Windows uses `FlushFileBuffers` and write-through replacement. Durability depends on storage honoring those operations.

`load()` ignores staging files and returns `std::nullopt` on first use. A missing, unreadable or corrupt primary triggers recovery from `.prev` with `from_previous` set. It throws if committed files exist and neither is usable. Replay from the recovered boundary with identical inputs and floating-point settings. The tests compare LR, RNG, clipping decisions and gradient bits at every simulated interruption across all seven schedule variants.

## Benchmark

The Release benchmark uses 4,194,304 floats, eight warmups and 101 timed samples. Input throughput counts each gradient once. In-place norm plus clipping reads twice and writes once, with buffer reset outside the timer. Save includes backup publication and durability barriers. Load verifies the current record from a warm filesystem cache.

Measured on Linux x86-64, Ryzen 7 5800X, GCC 13.3, with AVX2/FMA enabled. Median input rates were **20.79 GB/s** for scalar norm, **46.86 GB/s** for AVX2 norm and **12.45 GB/s** for AVX2 norm plus clipping (37.36 GB/s of logical traffic).

| Checkpoint operation | Median (µs) | p95 (µs) |
| --- | ---: | ---: |
| Atomic save with backup | 2118.41 | 2433.53 |
| Verified load | 10.54 | 14.68 |

Run on the intended checkpoint volume to measure its flush latency.
