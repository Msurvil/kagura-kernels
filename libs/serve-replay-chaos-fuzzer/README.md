# serve-replay-chaos-fuzzer

A dependency-free C++20 library and CLI for replaying inference streaming workloads against an in-process mock. One virtual clock interleaves clients deterministically. Prompt lengths, descriptors, slots and KV pages are modeled in memory. No sockets, model weights, GPU or worker threads are needed. The benchmark measures this simulator's throughput.

## Build and verify

Use CMake 3.20 or newer with a C++20 compiler. The commands below use the workspace's `oss-build-slot` scheduler. Outside this workspace the prefix can be omitted.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/chaos_fuzzer_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_CXX_COMPILER=clang++-18 \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCHAOS_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 \
  oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

For multi-configuration generators such as Visual Studio, add `--config Release` to the build and `-C Release` to CTest. The combined sanitizer option targets Linux GCC and Clang.

## Generate, shrink and replay

```sh
tool=./build-rel/serve-replay-chaos-fuzzer
"$tool" run 42 32768 > workload.json
"$tool" replay workload.json > replay.json
"$tool" run 42 32768 cross_client > minimal.json
"$tool" replay minimal.json > reproduced.json
```

Diagnostics go to stderr. Exit **0** writes a passing script to stdout. Exit **1** writes an automatically minimized failing script, as expected for the last two commands. Exit **2** indicates bad input, an ineligible injection or a tool error.

`run SEED COUNT [FAULT [ID]]` accepts unsigned decimal seeds through `18446744073709551615` and up to 1,048,576 requests. A nonzero ID targets one client. Zero selects the first eligible client. The fault choices are `none`, `slot_leak`, `page_leak`, `fd_leak`, `wrong_error` and `cross_client`. Slot and page faults require admission. Wrong errors require a malformed message. Misrouting requires another live stream when a data frame is read.

The ordered version 1 JSON schema uses a decimal string for the seed. Each event holds `[id, absolute_tick, prompt_tokens, kind, read_interval, trigger, mutation]`. Replay uses the stored events directly.

```json
{"version":1,"seed":"42","fault":"page_leak","target":7,"events":[[7,5,32768,"disconnect",3,4,0]]}
```

IDs increase strictly from a positive value. Ticks are nondecreasing through `UINT32_MAX - 1088`. Read intervals range from 1 to 64 ticks, with at least 2 for `drip`. Triggers range from 1 to 15. Mutations 0, 1 and 2 select distinct syntax or framing errors for each malformed kind. The reader accepts whitespace around values and requires the displayed field order and unescaped names.

## Library and model

Link the CMake target `chaos`. For allocation-free generation and replay, preallocate the event span and server once.

```cpp
#include <chaos/replay.hpp>
#include <array>

std::array<chaos::Event, 512> events{};
chaos::ChaosScenarioGenerator generator(42);
chaos::MockStreamingServer server(events.size());
generator.fill(events);
const auto report = server.replay(events);
const auto outcomes = server.results();  // Valid until the next replay.
```

- The default generator mixes fixed-point Poisson arrivals averaging four per ordinary tick with bursts of 16–63 clients. One in eight prompts is 32,768 tokens on average. The rest have 32. `Arrivals::poisson` and `Arrivals::simultaneous` change timing while preserving client choices for the same seed.
- At equal ticks the lower ID runs first. Each admitted request holds one slot and one KV page per 128 tokens, rounded up. The producer queues 16 tokens followed by an SSE end marker, at most one frame per tick. A full two-frame queue blocks production until a reader makes room. Deadlines take priority over production and reads.
- The mock parses a fixed HTTP/JSON and SSE grammar. The oracle checks status, finish time, frame count, client ID, sequence and token value, then scans ownership records for live slots, pages and descriptors. `report.ok()` requires a clean drain. `trace_hash` summarizes observed traffic and completion order.
- `generate(count)` returns an owning `Script`. On failure, `shrink_seed_event_subset(script)` pins the injected client and tries binary chunk deletions followed by finer partitions. It preserves the violation categories, IDs and timestamps. No single surviving client can be removed while preserving the failure. `encode_script` and `decode_script` handle JSON. Owning scripts, shrinking and serialization can allocate.

| Client kind | Expected status | End condition |
|---|---:|---|
| `stream`, `drip` | 200 | End marker read |
| `disconnect` | 499 | Immediately after the trigger frame |
| `timeout` | 408 | Trigger ticks after arrival |
| `bad_http` | 400 | Invalid request framing at admission |
| `bad_json` | 422 | Invalid request body at admission |
| `bad_sse` | 502 | Invalid trigger frame |

## Measured results

Linux GCC 13.3 Release, seed 42, 32,768 requests. Rates use the median wall time of five replays after warmup, excluding generation and setup. Latency uses virtual ticks from arrival to termination, including immediate rejections.

| Arrival pattern | Requests/s | Peak live slots | Peak KV pages | p50 / p95 / p99 ticks |
|---|---:|---:|---:|---:|
| Mixed | 347,514 | 456 | 18,848 | 17 / 187 / 238 |
| Simultaneous | 361,702 | 27,540 | 900,254 | 17 / 187 / 238 |

Both runs drained cleanly. The benchmark also isolates each generated client with a healthy peer and prints a per-kind coverage matrix. It detected **27,540/27,540 slot leaks** and **27,540/27,540 page leaks**, plus all 32,768 descriptor leaks, 7,906 wrong statuses and 23,429 misrouted responses.

Median of three mixed-workload shrinks, including the initial replay, was 181.68 ms for a page leak (one client, 97 bytes) and 182.31 ms for misrouting (two clients, 124 bytes). Each took 15 candidate replays.

All nine CTests passed in Release and under Clang 18.1 ASan/UBSan with leak detection. Checks include fixed trace hashes, individual seed bits and their complements, 40,230 per-client parameter combinations at the last legal arrival, and zero C++ heap allocations during valid `fill` and `replay` calls. Timing varies by host.

MIT licensed. See [LICENSE](LICENSE).
