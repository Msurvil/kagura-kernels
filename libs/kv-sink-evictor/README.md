# kv-sink-evictor

A standalone MIT-licensed C++20 library for StreamingLLM attention sinks and Heavy-Hitter Oracle (H2O) eviction. It uses only the standard library. Each `Evictor` tracks one sequence. The caller owns the KV rows.

The token budget **B** is `sink_tokens + heavy_hitter_budget + recent_window`. The initial prefix and contiguous recent suffix always survive. Each update applies `score = decay * score + attention_mass` in double precision, with new scores starting at zero. Remaining slots go to the highest scores, with newer tokens winning ties. Survivors keep their original order and 64-bit positions.

## Use

Link the CMake target `kv_sink_evictor::kv_sink_evictor` after `add_subdirectory(kv-sink-evictor)`.

```cpp
#include <kv_sink_evictor/evictor.hpp>
#include <array>

int main() {
    using namespace kv_sink_evictor;
    Evictor e({1, 2, 1, 0.95}); // sink, heavy hitters, recent, decay
    std::array<std::size_t, 8> evicted{};
    std::array<Position, 4> kept{};

    const std::array prefill{0.0f, 0.5f, 0.1f, 0.4f};
    if (e.ingest_attention_scores(prefill) != Status::ok ||
        e.plan_eviction(4, evicted, kept).status != Status::ok) return 1;

    const std::array step{0.1f, 0.4f, 0.0f, 0.4f, 0.1f};
    if (e.ingest_attention_scores(step) != Status::ok) return 1;
    const auto plan = e.plan_eviction(4, evicted, kept);
    return plan.status == Status::ok && plan.evicted_count == 1 &&
           evicted[0] == 2 && kept == std::array<Position, 4>{0, 1, 3, 4} &&
           e.verify_invariants() ? 0 : 1;
}
```

- Supply one finite, nonnegative float per resident slot in `positions()` order, followed by zero to B newly appended tokens. Decay must be in [0, 1]. Ingestion stages one update.
- `plan_eviction` commits at most `min(target_keep_count, B)` tokens. Provide disjoint buffers of 2B old slot indices and B kept positions for the largest batch. Smaller buffers work if the result fits. Read only the first `evicted_count` and `kept_count` entries. On failure, retry the plan or call `cancel_update()`. Use `reset()` for a new sequence.
- Construction reserves O(B) metadata and scratch space. Update, selection and invariant checks allocate nothing. A single eviction takes a linear scan. Batch selection uses a preallocated heap of eviction candidates.

### Whole pages and physical compaction

For example, `Evictor e({4, 764, 256, 0.99, Mode::page_max, 16});` ranks full pages by maximum decayed token score. Use `Mode::page_mean` for the arithmetic mean. Page sizes are 16 or 32. Counts and indices always refer to tokens.

Every page touching the prefix or recent window stays intact, as does an incomplete final page. Rounding consumes heavy-hitter capacity and can leave up to one page minus one token unused. An impossible target returns `Status::target_too_small`. For arbitrary single-token appends at full target, allow at least `round_up(sink_tokens, page_size) + recent_window + page_size - 1` tokens.

Pass optional `CompactionHooks` as the fourth planning argument. Stage the new KV rows after the old rows first. On eviction, `move(context, src, dst, length)` visits changed runs in increasing order. Use overlap-safe moves for both K and V. In page mode the offsets are page-aligned. The last run may include a partial page. Finally, `truncate(context, old_size, new_size)` releases the unused tail. Hooks must be nonthrowing and must not re-enter the evictor.

## Build and test

Use CMake 3.21+ and a C++20 compiler. For multi-configuration generators such as Visual Studio, pass `--config Release` to the build and `-C Release` to CTest.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j2
ctest --test-dir build-release -j2 --output-on-failure
./build-release/bench_kv_evictor

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=RelWithDebInfo -DKV_SINK_SANITIZERS=ON
cmake --build build-sanitize -j2
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 ctest --test-dir build-sanitize -j2 --output-on-failure
```

## Measurements

GCC 13.3, Linux, `-O3`. Median of three runs. The 20,000-step simulation at B = 512 took 0.099 s with 19,488 evictions. All 10 tests also passed under Clang 18 ASan and UBSan with leak detection.

| Budget | Update + plan (µs/step) | Sink + H2O mass | Sliding-window mass |
| ---: | ---: | ---: | ---: |
| 1,024 | 2.958 | 89.26% | 55.04% |
| 4,096 | 11.180 | 91.03% | 54.25% |
| 16,384 | 39.303 | 92.31% | 53.66% |

The benchmark prefills B tokens, warms up for B steps and times the next B single-token updates including output writes. It excludes attention generation and physical KV copies. Token mode uses four sinks, a B/4 recent window and 0.99 decay. Before each update, both caches are scored against the same synthetic full-history distribution with a uniform background, prefix mass, Zipf spikes every 64 tokens and a harmonic recent tail. The baseline keeps the last B tokens. Results depend on hardware and workload.
