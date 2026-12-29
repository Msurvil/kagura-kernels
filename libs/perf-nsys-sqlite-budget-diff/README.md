# perf-nsys-sqlite-budget-diff

`perf-nsys-sqlite-budget-diff` is a standalone MIT-licensed C++20 library for comparing GPU and host timeline traces. It has no runtime dependencies. The library accepts CSV or TSV exports and reads simple SQLite3 trace tables with a small read-only B-tree and record decoder implemented in the library.

## Capabilities

- `TraceCategorizer` maps event names to `ComputeKernel`, `HostToDevice`, `DeviceToHost`, `StorageIo`, `CpuCompute`, `SyncBarrier`, `GraphLaunch`, and `IdleGap` without regular expressions or allocations in the classifier.
- Forbidden event checks identify graph re-instantiation, device-wide synchronization, and fallback kernels.
- `TraceLoader` streams CSV or TSV rows through an `EventSink`. Headers can use `round`, `start` or `time`, `duration` or `dur`, and `name`, `event`, or `label`.
- `SqliteTraceReader` validates the 100-byte SQLite header, page size and page count, walks table leaf and interior B-tree pages, and decodes integer, floating point, text, and blob record fields. It intentionally remains read-only and supports ordinary trace tables with named event columns.
- `BudgetDiffGate` compares every round and bucket with a default 3 percent maximum regression. Missing or unexpected rounds, malformed accounting, forbidden events in strict mode, and over-budget increases fail the gate. Markdown and JSON reports include `BEFORE -> AFTER`, delta percentage, and `PASS/FAIL`.

## Build and test

```sh
cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure
```

The sanitizer configuration uses the same source and test suite.

```sh
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer" \
  -DCMAKE_EXE_LINKER_FLAGS="-fsanitize=address,undefined"
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure
```

## Small usage example

```cpp
#include "perf_nsys/perf_nsys.hpp"
#include <fstream>
#include <vector>

using namespace perf_nsys;

std::vector<EventRecord> records;
std::string error;
std::ifstream trace("candidate.csv");
if (!TraceLoader::read_records(trace, records, 0, &error)) {
  // report error
}

std::vector<TraceEvent> events;
for (const auto& record : records)
  events.push_back({record.round, record.start_ms, record.duration_ms, record.name});

TraceCategorizer categorizer;
std::vector<RoundSummary> candidate;
categorizer.summarize(events, candidate, &error);
```

`BudgetDiffGate::compare` returns `true` only when every round passes. The output vector is still populated with detailed failing rows when the gate returns `false`.

## Benchmark

`bench/budget_diff_bench.cpp` categorizes and diffs 240,000 events. A Release run in this environment reported **9.45 Mevents/sec** (240 rounds, single thread). Throughput varies with the compiler, CPU, and system load.

