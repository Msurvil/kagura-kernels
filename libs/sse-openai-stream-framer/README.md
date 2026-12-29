# sse-openai-stream-framer

An MIT-licensed C++20 static library for OpenAI-compatible chat completion streams.
It writes SSE records into caller-owned memory and incrementally parses SSE with
optional HTTP/1.1 chunked transfer framing. Both paths use zero heap allocations.
The C++ standard library is the only dependency.

## Use

With CMake 3.20+, use `add_subdirectory(sse-openai-stream-framer)` and
`target_link_libraries(my_target PRIVATE sse::framer)`. Tests and the benchmark
default to off when embedded.

```cpp
#include <sse_framer/sse_framer.hpp>
#include <array>

int main() {
    std::array<char, 1024> output{};
    std::array<char, 8192> scratch{};
    constexpr auto mode = sse::Framing::http_chunked;
    const sse::SseChunkWriter writer(mode);
    sse::SseStreamParser parser(scratch, mode, 4096);
    const sse::ChunkInfo info{"chatcmpl-example", 1700000000, "example-model"};

    bool done = false;
    auto receive = [&](sse::SseEvent e) { done = e.is_done; };
    auto relay = [&](sse::WriteResult r) {
        return r && parser.feed({output.data(), r.written}, receive);
    };
    if (!relay(writer.content(output, info, "Hello 🌊")) ||
        !relay(writer.finish(output, info, "stop")) ||
        !relay(writer.usage(output, info, {10, 2})) ||
        !relay(writer.done(output)) ||
        !parser.feed(writer.http_end, receive)) return 1;
    return done && parser.finish() == sse::ParseError::none ? 0 : 1;
}
```

- Both classes default to plain SSE. In chunked mode each write emits one HTTP
  chunk. Send `http_end` once after `done()`. The parser accepts arbitrary read
  sizes and independent HTTP chunk boundaries. Feed the body after HTTP headers.
- `reasoning()` emits `reasoning_content`. For `tool_call()`, pass
  `ToolCall{index, arguments, id, name}` initially and `{index, arguments}` for
  subsequent argument fragments. `usage()` checks the token sum for overflow.
- Supply valid UTF-8 strings separate from the output. Strings are JSON-escaped
  with UTF-8 bytes preserved. Writes have no trailing NUL. On failure, discard
  the buffer. A short write returns zero `written` and the exact `required` size.
  An empty span works as a sizing query.
- Keep scratch exclusive to the parser. Its size caps each decoded SSE frame
  including comments, ignored fields and the terminating blank line. The line
  limit (default 8192 bytes) excludes line endings and applies to HTTP metadata
  too. SSE accepts LF and CRLF. HTTP requires CRLF and supports extensions and trailers.
- Callback views expire on return. Contiguous, single-data events borrow input
  directly. Split fields and multiline data use scratch. The event type defaults
  to `message`. Data is raw text joined with LF, with no JSON decoding.
  Only exact `[DONE]` sets `is_done`. Avoid reentering the parser from a callback.
- Check each feed result. `consumed` stops at the HTTP body boundary so the caller
  can preserve any following bytes. Call `finish()` at EOF to detect a partial
  frame or missing HTTP terminator. Errors persist until `reset()`.

## Build and verify

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j1
ctest --test-dir build-release -j1 --output-on-failure
./build-release/bench_sse_framer

cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo -DSSE_FRAMER_SANITIZE=ON
cmake --build build-asan -j1
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-asan -j1 --output-on-failure
```

For Visual Studio 2022 use `--config Release` when building and `-C Release`
with CTest. The combined sanitizer option uses GCC or Clang. Linux tests passed
with GCC 13.3 and Clang 18.1. A MinGW-w64 Windows cross-build passed.
Native MSVC execution was unavailable.

## Benchmark

GCC 13.3, Linux x86-64, `-O3`, one thread. Medians of five runs of 2,000 streams
each. Each stream contains 128 events mixing reasoning, text, tool arguments,
finish, usage and `[DONE]`. GB/s counts decimal wire bytes, including HTTP
framing where enabled. Parsing includes callbacks and excludes JSON decoding.

| Wire format | Operation | M chunks/s | GB/s | ns/chunk |
|---|---|---:|---:|---:|
| SSE | Encode | 14.21 | 2.81 | 70.37 |
| SSE | Parse whole stream | 50.29 | 9.93 | 19.88 |
| SSE | Parse 64-byte reads | 18.77 | 3.71 | 53.28 |
| HTTP chunked + SSE | Encode | 11.17 | 2.27 | 89.49 |
| HTTP chunked + SSE | Parse whole stream | 25.90 | 5.27 | 38.62 |
| HTTP chunked + SSE | Parse 64-byte reads | 12.83 | 2.61 | 77.92 |

The deterministic 20,000-input mutation test took 0.01 s in release and 0.06 s
with Clang ASan and UBSan. Timings vary by machine.
