# draft-gpu-hot-expert-lfu

A dependency-free C++20 cache policy for speculative MoE draft models. Each layer maps
`E` expert IDs to `S` fixed VRAM slots and keeps scores for up to `G` nonresident
experts. The cache manages host metadata. The caller owns weights, device transfers
and synchronization. No GPU runtime is required.

## Use one cache per layer

Add this directory with `add_subdirectory` and link the `hot_lfu` target. The example
uses two slots so a single batch demonstrates both a locked hit and a replacement.

```cpp
#include <hot_lfu/cache.hpp>
#include <array>

int main() {
    hot_lfu::Cache layer({128, 2, 64, 2048});  // E, S, G, probes per aging period
    if (layer.seed(7, true) != 0 || layer.seed(4) != 1) return 1;

    std::array ids{7, 42, 13, 42};
    std::array<int, 4> slots{};
    std::array<hot_lfu::Candidate, 4> picks{};
    const auto n = layer.probe_batch(ids, slots, picks);
    if (slots != std::array{0, -1, -1, -1} || n != 1) return 1;

    // Finish using the original slots before replacing their contents.
    const auto change = layer.promote(picks[0].expert);
    // Load expert 42 into change.slot before the next probe.
    return change.slot == 1 && change.evicted == 4 ? 0 : 1;
}
```

- `seed` fills the next free slot at score one. A pin lasts for the layer's lifetime.
  Duplicate and full seeds return `-1`. Use `slot_of(e)` for a read-only lookup.
- `probe_batch` updates scores in request order and leaves residency unchanged.
  Every occurrence counts. A hit returns the exact slot and a miss returns `-1`.
  The returned count covers only the candidates written. They are distinct surviving
  misses from this batch, ranked by final score then latest request, both descending.
  A short candidate buffer keeps the best entries. An empty buffer skips ranking.
- `promote(e)` rechecks the live ghost score. It must strictly exceed the unlocked
  victim's score. A free slot costs zero, so a cold miss can fill it. A single cold
  miss cannot evict a resident. Failed promotions return `slot == -1`. Successful
  promotions reuse the ghost score and retain the evicted expert's score in history.
  Serialize access to each layer and complete uploads before using the new mappings.

Both `S` and `G` must be in `[1, E]`. Invalid configuration or insufficient slot output
throws `std::invalid_argument`. Invalid IDs or slot indices throw `std::out_of_range`.
The whole input is validated before any batch updates.

## Policy and cost

Direct indexing, intrusive LFU buckets and a four-word occupancy mask give O(1)
lookup, score updates, victim selection and promotion. Each bucket is ordered by
logical timestamp, oldest first. Installations and probes advance the clock. The
ghost table drops its least recently used entry when full. Scores saturate at 255.

Before the next probe after each period, aging halves scores, floors residents at
one and discards zero-score ghosts. Rebuilding buckets in global recency order
preserves ties. Set the period to zero to disable aging. A batch of B requests costs
O(B) including ranking, plus O(S + G) per aging pass. Storage is O(E + S + G).
All valid operations after construction are allocation-free.

`telemetry()` counts `gpu_hits` and `cpu_misses` per request. `ghost_rejections` counts
misses failing the threshold at the time of the miss, including a fully locked cache.
Later requests can change the final ranking. `promotions` counts successful admissions
and `evictions` counts replacements. Seeding affects neither. `hit_rate()` returns the
hit fraction, or zero before the first probe.

## Build and verify

Use CMake 3.20+ and a C++20 compiler. These commands use the workspace build wrapper.
For a standalone checkout, omit the `oss-build-slot` prefix.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/hot_lfu_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DHOT_LFU_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

The sanitizer option enables ASan and UBSan on Linux with GCC or Clang. For MSVC
use the regular build with `--config Release` and pass `-C Release` to CTest.
Eight tests include a scan-and-sort reference model, allocation counting and
per-step checks of capacity, mapping and accounting over 120,000 four-expert
batches on each of two traces.

## Benchmark

The benchmark replays 262,144 pre-generated top-four batches per workload, with
128 experts, 32 slots and the same initial experts 0–31 for every policy.
LFU uses 96 ghosts, no pins and a 2,048-request aging period. Sampling uses
integer weights proportional to inverse rank and seed 8128. The shifting trace
rotates ranks by 37 every 4,096 batches.

Times are median host nanoseconds per expert over seven runs after one warmup.
They include lookup, policy updates and admissions. GPU hit rate is the fraction
of requests mapped to resident slots. Device transfers and inference are excluded.

Measured in Release on Linux x86-64 with GCC 13.3 and a Ryzen 7 5800X.

| Policy | Zipf ns/expert | Zipf hits | Shifting ns/expert | Shifting hits |
|---|---:|---:|---:|---:|
| Static Top-K | 0.43 | 72.42% | 0.43 | 25.76% |
| LRU | 4.51 | 61.03% | 4.54 | 60.99% |
| LFU + Shadow Ghost | 13.16 | 72.13% | 13.47 | 68.77% |

LFU gained 11.10 percentage points over LRU on Zipf and 7.78 on shifting traffic.
Against static Top-K it lost 0.29 points on Zipf and gained 43.00 on shifting
traffic. Gains use unrounded hit counts.

## License

[MIT](LICENSE)
