# serve-toolcall-fsm-stream

A standalone C++20 parser for assistant turns containing prose, reasoning and tool calls. The parser scans bytes once, uses fixed storage, and has no external dependencies. MIT licensed.

## Using the parser

Add this directory with `add_subdirectory` and link `toolcall::toolcall`. Alternatively, compile both files in `src/` with `include/` on the header path.

```cpp
#include <toolcall/parser.hpp>
#include <iostream>

int main() {
    auto listener = [](const toolcall::Event& event) {
        if (auto* start = std::get_if<toolcall::ToolCallStart>(&event))
            std::cout << start->id << ' ' << start->name << ' ';
        if (auto* part = std::get_if<toolcall::ToolArgDelta>(&event))
            std::cout << part->json_fragment;
        if (auto* end = std::get_if<toolcall::ToolCallEnd>(&event))
            std::cout << (end->complete ? "\n" : " (incomplete)\n");
        if (auto* warning = std::get_if<toolcall::ParseRecoveryWarning>(&event))
            std::cerr << "Parse warning at byte " << warning->offset << '\n';
    };
    toolcall::Parser parser(listener);
    parser.feed("Checking.<to");
    parser.feed(R"(ol_call>{"name":"lookup","arguments":{"q":"sea)");
    parser.feed(R"(ttle"}}</tool_call>)");
    parser.finish();
    return 0;
}
```

The listener must outlive the parser. Callbacks run synchronously and must avoid throwing or reentering the parser. **Copy any views you need to keep before the callback returns.** The caller may reuse the input buffer immediately after `feed`.

| Event | Meaning |
| --- | --- |
| `TextDelta{text}` | Ordinary bytes outside recognized blocks |
| `ReasoningDelta{text}` | Body of a reasoning block |
| `ToolCallStart{id, name}` | A decoded name and a local ID starting at 1 each turn |
| `ToolArgDelta{id, json_fragment}` | Next bytes of the argument value |
| `ToolCallEnd{id, complete}` | Final status for the matching start |
| `ParseRecoveryWarning{code, offset}` | Reason and zero-based byte position where the problem was detected |

Chunk boundaries may split any UTF-8 character, escape or tag. Raw UTF-8 bytes pass through without validation. Concatenate adjacent deltas of the same type and ID to compare streams. Delivery boundaries can vary. Only ambiguous markup prefixes such as `<to` wait for more input. `pending_prefix_bytes()` and `bytes_consumed()` expose progress between feeds.

## Accepted forms

Markers are case-sensitive. Reasoning uses `<think>`, `<reasoning>` or `<analysis>` with a matching closing tag. Its contents, including tool markup, are literal.

````text
<tool_call>{"name":"read","arguments":{"text":"literal </tool_call>"}}</tool_call>
```json
[{"name":"first","arguments":[1,2]},{"name":"second"}]
```
<tool_call><function=search><parameter=q>red fox</parameter></function></tool_call>
<tool_call name="search"><parameter name="q">red fox</parameter></tool_call>
````

- A JSON block holds one call object or an array of calls. Use an XML wrapper, a fence labeled `json` or `tool_call`, or a labeled fence inside the wrapper. A fence label must be followed by whitespace, `{` or `[`. These labels are reserved for calls.
- Put **`name` before `arguments`** so a start can precede the first argument byte without retaining the payload. `parameters` is an alias for `arguments`. Omission yields `{}`. Other fields, including input IDs, are skipped. Duplicate name or argument fields cause a warning.
- JSON arguments preserve the exact spelling of the value, including internal whitespace, escapes and number precision. Quoted strings shield delimiters. Tagged parameters instead become JSON string fields, preserving whitespace and escaping quotes, backslashes and controls. The tags use literal names and text with no XML entity decoding.
- Decoded names and tagged keys are limited to 256 bytes. The JSON stack accepts 128 levels including the call object. Prefix matching, string escapes, numbers and container transitions have bounded state. No recursion, heap allocation or replay of input is needed.

## Recovery and turns

Use a call only after its end reports `complete == true`. Array elements complete individually at the end of each object. Single calls complete at the closing marker. Malformed input emits a warning and closes any started call with `complete == false`. Recovery skips damaged bytes to a closing marker or a recognized new opener. Delimiters inside a JSON string stay literal even during recovery, so an unterminated string can absorb the rest of the turn.

Call `finish()` at EOF. It releases pending prose or reasoning bytes and warns about unfinished blocks at the input length. Repeated finishes and subsequent feeds have no effect. `reset()` silently abandons any pending state and starts a new turn with the same listener.

## Build and verify

The following commands use the workspace's build-slot wrapper. Outside this workspace, omit `oss-build-slot`.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release -DTOOLCALL_BUILD_BENCH=ON
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
./build-rel/toolcall_fsm_bench

oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DTOOLCALL_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=halt_on_error=1 oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
```

Nine tests cover live events, JSON, formats, recovery, parity, limits, reset, allocations and malformed input mutations. The parity test checks a 100 KiB turn against an independent event trace with whole, 1-, 3-, 8-, 64-byte and randomized feeds. The allocation test streams a 32 MiB argument through a counting listener and checks progress after each chunk.

## Measured throughput

Linux x86-64, GCC 13.3, Release. The parser occupied 560 bytes. Each pass streamed 1,048,446 bytes of mixed prose, reasoning, XML, fences and parameters through a counting callback. It checked 8,478 completed calls and 310,860 argument bytes per pass.

| Chunk bytes | MB/s | Mean ns per feed |
| ---: | ---: | ---: |
| 1 | 137.71 | 7.26 |
| 8 | 209.32 | 38.22 |
| 64 | 235.57 | 271.68 |

The benchmark warms up each width and reports the median of five timed runs of eight passes each. MB means 1,000,000 input bytes. Time per feed divides elapsed time, including callbacks and turn boundaries, by the feed count.
