# train-trace-tool-verifier

A standalone MIT-licensed C++20 library for checking tool-calling conversations. Pass a span of events to `verify` and add each report to `DatasetHealth`. Verification borrows the input and uses no heap allocations. Dataset decoding and storage stay with the caller.

## Example

Link the CMake target `train_trace::tool_verifier` after adding this directory with `add_subdirectory`. Keep the strings, steps, and schemas alive for the duration of the call.

```cpp
#include <train_trace/verifier.hpp>

int main() {
    using namespace train_trace;
    const Field fields[]{{"city", Type::string}, {"days", Type::integer, false}};
    const ToolSchema tools[]{{"forecast", fields, false}};
    const Options options{tools, true, Mode::trim_incomplete_turn};
    const Step steps[]{
        {Role::user, 0, 100, "Weather in Cork?"},
        Step::call(1, 101, "c1", "forecast", R"({"city":"Cork"})"),
        Step::result(2, 102, "c1", "rain"),
        {Role::assistant, 3, 103, "Rain is expected."},
        {Role::user, 4, 104, "And tomorrow?"}
    };

    Diagnostic log[8];
    DatasetHealth health;
    const auto report = verify(steps, options, log);
    health.add(report);
    const auto usable = std::span{steps}.first(report.kept_steps);
    return health.repaired == 1 && usable.size() == 4 ? 0 : 1;
}
```

## Validation rules

- Optional leading system messages precede one or more user turns. Each turn starts with a user, allows zero or more calls and results, and ends with an assistant answer containing a non-whitespace character. Whitespace checks use ASCII.
- Flatten calls and results into separate steps. Each `turn_index` must increase strictly across steps. Gaps are fine. Timestamps may tie, including within parallel batches, and must never decrease.
- Each call has a nonblank tool name and a globally unique, nonblank `id` within the trajectory. A result references that exact ID once in the same turn. Results may arrive in any order after their calls. Result bodies are opaque.
- Arguments must be a UTF-8 JSON object with distinct top-level keys. The parser checks escapes, surrogate pairs, number syntax, and a maximum of 64 nested containers including the root. Schema keys match decoded names. Fields are required by default and support string, signed 64-bit integer, boolean, array, and object. Fractional and exponent spellings fail integer checks. Nested values are syntax-checked.
- Use unique schema names and field keys. Set `ToolSchema::allow_extra` to false to forbid undeclared keys. Set `Options::reject_unknown_tools` to true to require a schema for every tool. Unregistered tools still undergo JSON and root-object checks.

Strict mode defaults to rejection on any error. `Mode::trim_incomplete_turn` can discard a final user turn missing its answer or ending in a blank answer, including calls still awaiting results. A complete earlier turn must survive. Bad arguments, stray results, duplicate IDs, ordering violations, and broken earlier turns always reject. Input is never edited. `kept_steps` is the full length on acceptance, the valid prefix length on repair, and zero on rejection.

## Diagnostics

| Code | Condition |
| --- | --- |
| `ORPHAN_CALL` | Call still pending at a boundary |
| `STRAY_RESULT` | No matching pending call |
| `DUPLICATE_CALL` | Call ID already used |
| `INVALID_JSON_ARGS` | Malformed JSON or invalid string encoding |
| `SCHEMA_MISMATCH` | Invalid argument shape, field, type, or disallowed tool |
| `JSON_DEPTH_LIMIT` | Container nesting exceeds 64 |
| `NON_MONOTONIC_TS` | Timestamp decreased |
| `NON_MONOTONIC_TURN` | Step index repeated or decreased |
| `EMPTY_TERMINAL` | Missing or blank assistant answer |
| `INVALID_STEP` | Unknown role, blank tool name, or blank ID |
| `INVALID_SEQUENCE` | Unexpected role for the current turn |

Read the first `report.written` entries of the optional diagnostic span in detection order. Each contains a code, a zero-based step (input length for a missing answer), and an argument byte offset when available. `code_name` provides stable strings. Counts remain complete if the span fills. Both `report.issues[code]` and `health.issues[code]` include findings on trimmed input. `health.affected[code]` counts distinct trajectories with that code.

Verification uses fixed scratch space. Beyond 64 distinct call IDs or 16 top-level keys per argument object, it can rescan earlier input and take quadratic time. These thresholds do not limit accepted sizes.

## Build and test

Use CMake 3.21 or newer and a C++20 compiler. The local build wrapper schedules jobs and can be omitted outside this workspace.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel -j1 --output-on-failure
./build-rel/tool_verifier_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DTRAIN_TRACE_SANITIZERS=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan -j1 --output-on-failure
```

The eight tests cover state transitions, JSON, schemas, repair, summaries, deterministic fault injection, boundaries, and allocations. All 873 permutations of one through six parallel results with sequential calls passed. Each of the 11 codes was detected in all 873 corresponding injections (9,603 total). The state test also checks all 55,986 nonempty sequences of up to six events over two call IDs, their results, user, and assistant.

## Benchmark

The single-threaded benchmark prepares 65,536 two-turn traces of 12 steps each with four schema-checked calls. After one warm-up it measures verification and health aggregation over seven passes. Throughput uses the median pass. MB/s counts decimal megabytes of text, IDs, tool names, and JSON arguments. Latency is elapsed time per trace over that pass.

Measured on Linux x86-64, GCC 13.3 Release, with 21,681,306 payload bytes per pass.

| Median pass | Traces/sec | MB/s | ns/trace |
| ---: | ---: | ---: | ---: |
| 30.728 ms | 2,132,783 | 705.59 | 468.9 |
