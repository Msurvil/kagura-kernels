# prefill-chunk-preempt-sched

A standalone C++20 scheduler and deterministic server simulator for mixed prompt
prefill and token generation. The library uses only the standard library and is
licensed under the [MIT license](LICENSE).

## Scheduling

Each step has a token budget shared by prompt and output tokens. Preemption
happens between steps. With the default `SchedulerConfig`, a step takes
`400 + 80 × decode_tokens + 20 × prefill_tokens` microseconds and fits at most
512 tokens.

* **AdaptiveDualSlo** gives each ready decoder one token first. If the token
  budget or 8 ms step limit cannot fit them all, the longest waiting decoders
  go first. Prefill uses the remaining tokens and time, further limited by
  the least ITL slack among decoders with a previous output. For example,
  eight decoders leave room for 348 prompt tokens in an 8 ms step.
* **DecodeFirstFixedChunk** serves decoders first, then takes up to 128 prompt
  tokens per request in arrival order. Only the token budget limits the batch.
* **PrefillFirst** fills the token budget with prompts in arrival order, then
  uses any remaining slots for decode.

Adaptive prefill normally favors the shortest remaining prompt. Within 25 ms
of a first-token deadline, earlier deadlines take priority. After 50 ms without
service, queued and partially served prompts take precedence in longest-waiting
order. Input index breaks final ties.

Every nonempty ready set makes progress, so all finite workloads drain within
the representable clock range. Aging cannot create capacity if an endless
stream of decoders consumes every slot. Individual deadlines can be missed
when decode alone exceeds the remaining slack.

## API

```cpp
#include <preempt_sched/simulator.hpp>
#include <array>

int main() {
    using namespace std::chrono_literals;
    namespace ps = preempt_sched;
    // Arrival, prompt tokens, output tokens, TTFT limit, ITL limit.
    const std::array work{ps::Request{0ms, 0, 128, 8ms, 8ms},
                          ps::Request{0ms, 16384, 32, 900ms, 8ms},
                          ps::Request{5ms, 64, 16, 50ms, 8ms}};
    const auto run = ps::simulate(work, ps::Policy::AdaptiveDualSlo);
    return run.metrics.requests_meeting_slos == work.size() ? 0 : 1;
}
```

For live scheduling, construct `DualSloScheduler(max_requests, config, policy)`
and keep a `RequestState` per request. Call `plan_next_step(now, states)` with
an input span within that capacity. Valid calls allocate no heap memory and
leave requests unchanged. For each returned allocation `op`, commit the result
with `states[op.request_index].advance(op.work, op.tokens, end)` at step
completion. The allocation span is valid until the next plan or scheduler
destruction. An empty plan means nothing is ready.

Times are integer microseconds. Arrivals must be nonnegative, and decode
targets and SLOs must be positive. A zero-length prompt starts in active
decode. Otherwise a request progresses from queued through one or more
prefill chunks, then emits its first token in a separate decode step.
Invalid inputs raise `std::invalid_argument`. Simulation clock overflow raises
`std::overflow_error`.

## Build and verify

Use CMake 3.20+ with GCC or Clang on Linux or MSVC 19.44 on Windows. Link
against the `preempt_sched` target. The commands below use the local
`oss-build-slot` wrapper, which can be omitted outside this workspace.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/preempt_sched_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_COMPILER=clang++-18 -DPREEMPT_SCHED_SANITIZERS=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

The combined sanitizer build targets Linux. With a multi-configuration
generator, add `--config Release` to the Release build and `-C Release` to CTest.

## Mixed workload results

The Release benchmark replayed 76 requests totaling 73,984 tokens with the
default costs. All ITL limits were 8 ms.

| Requests | First arrival | Spacing | Prompt | Output | TTFT limit |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 ready decoders | 0 ms | 0 ms | 0 | 256 | 8 ms |
| 4 long prompts | 0 ms | 240 ms | 16,384 | 64 | 900 ms |
| 64 short queries | 12 ms | 24 ms | 64 | 32 | 50 ms |

| Policy | TTFT p50 / p99 (ms) | ITL p50 / p99 (ms) | Both SLOs met | tok/s | Steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| PrefillFirst | 787.36 / 1447.36 | 6.24 / 7.68 | 7/76 (9.21%) | 38,996.42 | 391 |
| DecodeFirstFixedChunk | 22.48 / 1256.24 | 8.08 / 11.84 | 9/76 (11.84%) | 39,665.45 | 311 |
| AdaptiveDualSlo | 20.00 / 1086.32 | 8.00 / 8.00 | 70/76 (92.11%) | 39,844.89 | 290 |

TTFT measures arrival to first output. ITL measures gaps between successive
outputs of the same request. Percentiles use nearest ranks over all requests
for TTFT and all gaps for ITL. Empty sample sets report zero. A request passes
only if TTFT and **every** gap meet their respective limits. Throughput counts
prompt and output tokens per simulated second from first arrival to last
completion, including idle time. These figures describe the configured cost
model and workload.
