# train-jsonl-trace-parser

A standalone C++20 library for indexing multi-turn coding and tool-use logs. It
validates UTF-8 JSONL, normalizes messages into a `SessionTrace`, and retains
byte ranges for the original payloads. MIT licensed. No external dependencies.

## Use

Link the CMake target `train_jsonl::train_jsonl` after adding this directory
with `add_subdirectory`. The public headers are under `include/train_jsonl`.

```cpp
#include <train_jsonl/trace.hpp>
#include <iostream>

int main() {
    constexpr std::string_view log =
        R"({"session_id":"s","role":"user","content":"Run the tests"})" "\n"
        R"({"type":"tool_result","call_id":"c1","output":"passed"})" "\n";

    train_jsonl::TraceParser parser;
    const auto& trace = parser.parse(log);
    for (auto index : trace.tool_results) {
        const auto& event = trace.events[index];
        std::cout << event.content.view(log) << '\n'; // "passed" including quotes
    }
    return trace.parse_warnings.empty() ? 0 : 1;
}
```

- Use `read(std::istream&)` for files opened in binary mode, or `feed(chunk)`
  for arbitrary fragments followed by `finish()`. Call `reset()` before feeding
  a new session. Both `parse` and `read` reset automatically.
- The parser owns the trace. Copy it to keep it across resets. Ranges are
  absolute, zero-based, half-open byte intervals including JSON delimiters.
  Keep the original bytes for `range.view(original)`, or seek using the offsets.
  Streamed input is discarded after indexing.
- `JsonParser::parse` validates one JSON value. The resulting `JsonValue`
  borrows the input and the current parser arena. Use `get`, range iteration,
  `raw`, `decode`, or `as_uint64` before reusing either. Duplicate keys are
  preserved and lookup selects the first match.

## Trace conventions

Use one logical session per parse. The first session identifier wins. Recognized
keys include `session_id`, `sessionId`, `conversation_id` and session metadata
`id`. Each valid line contributes one record, including unknown schemas and
scalar values. The normalizer handles flat objects, `payload`, `data` and
`message` wrappers, top-level arrays, and `messages` or `events` lists.

| Trace field | Meaning |
| --- | --- |
| `turns` | Indexes into `events` for user, assistant and system messages. Each message counts once. `turn_text(i)` returns its individual text ranges. |
| `reasoning_events` | Event indexes for reasoning, thinking, summaries and inline reasoning content. |
| `tool_calls`, `tool_results` | Event indexes for function calls, tool-use blocks, results and tool responses. Events carry ID, name and argument or output ranges when present. |
| `usage_events`, `usage` | Individual token reports and aggregate input, output and total tokens. Prompt and completion aliases are supported. A cumulative report replaces prior totals when no per-step report is present. Counts saturate at the unsigned 64-bit limit. |
| `total_chars` | Decoded Unicode scalar count across message text, reasoning, tool arguments and outputs. Structured arguments count string values and exclude keys. |
| `parse_warnings` | One-based physical line, absolute byte offset and error code for each rejected line. An incomplete value can point just past the final byte. |

The RFC 8259 parser checks number syntax without floating-point conversion,
validates UTF-8 and requires paired UTF-16 surrogate escapes. It skips blank
lines, accepts LF and CRLF, and accepts a complete final value without LF.
Malformed records produce no partial events. Parsing resumes at the next line.

Pass an output stream to `TraceParser(&output)` for streaming canonical JSONL,
or call `trace.write_jsonl(output, original)` later. Canonical output strips
structural whitespace and ends each valid record with LF. It preserves the
input schema, key order, duplicates, unknown fields, number spelling and string
escapes. Blank and rejected lines are omitted. Re-emission is idempotent.
`trace.summary()` returns deterministic counts and token totals.

## Build and verify

Use CMake 3.20+ and a C++20 compiler. The commands below use the workspace
build coordinator. Omit the `oss-build-slot` prefix outside this workspace.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/trace_parser_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DTRACE_SANITIZERS=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

Sanitizers require GCC or Clang. With a multi-configuration generator use
`--config Release` for the build and `-C Release` for tests. Set
`TRACE_PORTABLE_SCAN=ON` to exercise the word scanner on SSE2 systems.

## Performance

The scanner skips ordinary ASCII in 16-byte SSE2 blocks where available.
An iterative parser reuses a flat node arena, a nesting stack and a buffer for
split lines. Scratch space scales with the largest line and its structure.
Trace storage grows with records and events. After capacities stabilize,
repeated parsing of the same workload makes zero heap allocations in the
allocation test. There is no fixed line length or nesting limit.

The single-threaded Release benchmark generates 67,198,795 bytes (64,000 lines)
of prompts, reasoning, calls, escaped test output and usage metadata. It measures
validation and normalization of 64 KiB chunks in memory, excluding generation,
disk I/O and re-emission. One warm-up precedes seven timed passes.

| Linux x86-64, GCC 13.3, Release | Measured |
| --- | ---: |
| Median pass | 63.73 ms |
| Throughput (decimal MB/s) | 1,054.39 |
| Lines per second | 1,004,194 |
| Chunk latency p50 / p95 | 72.12 / 93.12 µs |
