# toolcall-stream-parser

An MIT-licensed C++20 library for streaming assistant output. It uses only the
standard library. Add the directory with `add_subdirectory(toolcall-stream-parser)`
and link your target to `toolcall::parser`.

## Streaming

```cpp
#include <toolcall_stream_parser/parser.hpp>
#include <iostream>

int main() {
    using namespace toolcall;
    std::string name, args;
    Parser parser([&](const Event& e) {
        if (auto text = std::get_if<ContentDelta>(&e)) std::cout << text->text;
        if (auto thought = std::get_if<ReasoningDelta>(&e)) std::clog << thought->text;
        if (auto call = std::get_if<ToolCallBegin>(&e)) {
            name = call->name;
            args.clear();
        }
        if (auto part = std::get_if<ToolCallArgsDelta>(&e)) args += part->json_fragment;
        if (auto done = std::get_if<ToolCallEnd>(&e))
            std::cout << done->id << ' ' << name << ' ' << args << '\n';
        if (auto warning = std::get_if<ParseWarning>(&e))
            std::cerr << warning->message << '\n';
    });
    parser.feed("Checking. <thi");
    parser.feed(R"(nk>Look up the city.</think><tool_call>{"name":"find","arguments":)");
    parser.feed(R"({"city":"Oslo"}}</tool_call>)");
    parser.finish();
}
```

- Use one parser per turn. Feed any byte slices, including empty chunks and split
  UTF-8. Copy views you keep beyond the synchronous callback. Avoid throwing or
  calling the parser from its callback.
- **Only act on `ToolCallEnd`.** IDs start at 1. A warning with a nonzero ID
  cancels that provisional call. To suppress provisional events, construct
  `Parser(callback, {}, Delivery::validated)`.
- Malformed or unclosed tools produce a warning and the original bytes as content.
  At EOF, unmatched opening prefixes become content. An unclosed reasoning block
  keeps its reasoning, including any partial closing marker, and emits a warning.
  `finish()` is idempotent. Further feeds throw `std::logic_error`.
- Customize delimiters with `Markers{think_open, think_close, tool_open, tool_close}`
  as the second constructor argument. Markers must be nonempty and neither opener
  may prefix the other. Only the closing marker is active inside reasoning.

## Tool formats

JSON requires one nonempty string `name` and one `arguments` value in either
order. Extra fields are allowed. Argument fragments concatenate to the exact
JSON value, preserving escapes and internal whitespace. If arguments come first,
delivery waits for the name. Quoted closing markers are ordinary string data.

The XML subset accepts these forms inside the configured tool markers.

```xml
<tool_call><function=lookup><parameter=city>Oslo</parameter></function></tool_call>
<tool_call><function name="lookup"><parameter name="city">Oslo</parameter></function></tool_call>
<tool_call><name>lookup</name><arguments><city>Oslo</city></arguments></tool_call>
```

Each example yields `{"city":"Oslo"}`. Flat parameter values are always strings.
Whitespace in values is preserved. The reader supports `parameters` as an alias
for `arguments`, the five predefined XML entities, and numeric character references.

The input cursor advances once. Prefix tables handle overlapping markers without
rewinding input. JSON uses an iterative container stack. Text storage is bounded
by marker lengths. Exact fallback requires buffering a tool until it closes, so
peak memory scales with the largest tool, including an unterminated one.

## Build and check

Use CMake 3.21+ and a C++20 compiler. For multi-config MSVC builds, select
`--config Release` when building and `-C Release` when running CTest.

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_toolcall_parser

cmake -S . -B build-san -DCMAKE_CXX_COMPILER=clang++-18 -DCMAKE_BUILD_TYPE=Debug -DTOOLCALL_SANITIZERS=ON
cmake --build build-san -j1
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-san -j1 --output-on-failure
```

Tests compare expected events with whole-input, bytewise and every two-part
split across 74 scenarios. Only adjacent deltas of the same kind and ID are
joined. The 10,000-case randomized chunk and mutation test took 0.02 s in
Release and 0.90 s with Clang 18 ASan and UBSan.

## Benchmark

GCC 13.3 on Linux, `-O3`, median of five runs after warmup. Each run parses
8,962,048 bytes of mixed content and reasoning with 32,768 JSON and XML calls.
One token means one feed. MB is decimal. Results depend on hardware and load.

| Bytes per token | MB/s | ns/token |
| --- | ---: | ---: |
| 1 | 103.97 | 9.62 |
| 1–8, mean 4 | 146.05 | 27.39 |
| 32 | 191.95 | 166.71 |
