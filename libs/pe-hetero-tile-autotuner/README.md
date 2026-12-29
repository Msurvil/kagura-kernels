# pe-hetero-tile-autotuner

A standalone MIT C++20 library for splitting matrix rows across workers with different throughputs. It measures GEMV speed on each calling thread and provides static proportional ranges or guided work stealing. The caller owns the threads and storage. Calibration, classification and scheduling allocate no heap memory on valid inputs.

## Build and verify

Use CMake 3.21+ and a C++20 toolchain. The `oss-build-slot` prefix limits concurrent builds in this workspace and can be omitted elsewhere.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/hetero_tile_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DPE_TILE_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

The sanitizer option uses GCC or Clang. For multi-configuration generators such as Visual Studio, select `--config Release` for the build and `-C Release` for CTest. Set `PE_TILE_ENABLE_AVX2=OFF` to exercise the portable scalar kernel. To embed the library, use `add_subdirectory` and link `pe_tile::pe_tile`. Tests and the benchmark default to off when embedded.

## Scheduling a job

Keep one `pe_tile::WorkerCalibrator` per worker. Call `probe()` on its worker thread before the first job. It warms a 32 × 256 float GEMV, then takes the median of five batches lasting at least 40 µs each. `pe_tile::select_gemv()` selects AVX2/FMA at runtime on supported x86 CPUs with OS vector support, falling back to scalar elsewhere.

Between jobs, pass the sampled workers in thread order to `classify`. For example, given four initialized calibrators in `rates` and row-major buffers `a`, `x` and `y`, the coordinator can prepare this callable for the pool.

```cpp
#include <array>
#include <pe_tile/calibrator.hpp>
#include <pe_tile/gemv.hpp>

std::array<std::size_t, 4> slots{};
auto team = pe_tile::classify(rates, slots);
pe_tile::HeteroTileSplitter plan(2304, 16, team);
auto run = [&](std::size_t id) {
    auto gemv = pe_tile::select_gemv();
    for (;;) {
        auto tile = plan.claim(slots[id]);
        if (tile.empty()) break;
        gemv(a + tile.begin * cols, x, y + tile.begin, tile.rows, cols);
    }
};
```

- For a static job, use `plan.static_tile(slots[id])` once per worker in place of the claim loop. For a known team, pass `pe_tile::Team{2, 2, 2.0}` directly. P slots precede E slots.
- For guided jobs, any worker can take unclaimed blocks. Call `reset()` only after all workers finish and before reusing the same plan. The relaxed atomic cursor assigns work. Use your pool's barrier or join to publish results.
- Call `rates[id].observe(rows, elapsed_us)` on the owning worker to update its rows/µs estimate, excluding idle time. The first sample seeds the estimate. Later samples have weight 0.25 by default. Invalid observations return false. Reclassify and construct a fresh plan between jobs to apply new rates.
- Classification groups measured throughput by two-means clustering, treats ratios below 1.12 as uniform by default, and caps the P/E mean ratio at 4. These labels describe effective speed. Thread affinity and migration are controlled by the caller and OS.

Each strategy covers `[0, N)` exactly once. Nonempty ranges start on an alignment boundary and only the last can end short. Empty jobs and excess workers are supported. Zero alignment, empty or overflowing team sizes and ratios outside [1, 4] throw `std::invalid_argument`.

## Expected and measured performance

With E speed `s`, P speed `r × s` and total weight `D = Wp × r + We`, ideal time is `N / (s × D)`. Uniform time with at least one E worker is `N / (s × (Wp + We))`. For equal tier counts the ideal reduction is `1 − 2 / (r + 1)`. Static splitting rounds to aligned blocks, considering the next completion time in each tier. Guided claims take `ceil(remaining_blocks × worker_weight / (2 × D))` blocks down to one, or all remaining work for a lone worker.

The eight tests include a brute-force static makespan comparison, a deterministic four-worker event simulation, concurrent row coverage, extreme sizes, numerical parity and allocation counting. Wall-clock timings vary with contention, cache behavior and thread placement.

**Release measurements** on Linux x86-64, GCC 13, AVX2/FMA. This host exposed one CPU model. Two threads emulated the target speed ratios with repeated real GEMV products on 16-row, 256-column tiles. Nine equal-work trials set a baseline for the second thread's product count. The scheduler used the probe and nine warmup rounds with EWMA weight 0.5, then kept the measured plan fixed. Scheduling order rotated across 51 timed rounds per strategy.

Each cell gives **median makespan in µs / median tail ratio**. Time starts at common release. Tail is `(last finish − first finish) / makespan`, so zero means simultaneous completion. Ideal savings use the target ratio. Measured savings compare against uniform at the same workload.

| Rows | Target r | Measured r | Uniform | Proportional | Guided | Ideal saving | Proportional / guided saving |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2304 | 1.0 | 1.000 | 176.21 / .028 | 176.64 / .030 | 175.14 / .006 | 0.0% | −0.2% / 0.6% |
| 2304 | 1.5 | 1.519 | 263.62 / .341 | 210.82 / .006 | 207.81 / .010 | 20.0% | 20.0% / 21.2% |
| 2304 | 2.0 | 2.077 | 358.34 / .515 | 235.23 / .005 | 234.45 / .006 | 33.3% | 34.4% / 34.6% |
| 2304 | 2.5 | 2.429 | 421.40 / .590 | 248.09 / .008 | 247.44 / .007 | 42.9% | 41.1% / 41.3% |
| 5120 | 1.0 | 1.000 | 398.25 / .021 | 396.91 / .020 | 394.08 / .003 | 0.0% | 0.3% / 1.0% |
| 5120 | 1.5 | 1.473 | 519.05 / .329 | 420.39 / .010 | 418.96 / .002 | 20.0% | 19.0% / 19.3% |
| 5120 | 2.0 | 1.926 | 674.61 / .487 | 458.97 / .004 | 460.96 / .005 | 33.3% | 32.0% / 31.7% |
| 5120 | 2.5 | 2.441 | 853.26 / .592 | 495.45 / .005 | 495.96 / .006 | 42.9% | 41.9% / 41.9% |
