# serve-http11-sse-zero-copy

A standalone MIT C++20 library for HTTP/1.1 request parsing and chunked
`text/event-stream` responses. The library uses caller-owned memory, performs
no I/O, and makes no heap allocations. Link the CMake target
`serve::http11_sse` and include `<serve/http.hpp>` or `<serve/sse.hpp>`.

## Receiving requests

Keep the bytes of the current request at a stable address. Append new TCP
bytes there and pass the **entire growing prefix** to `parse`. The parser
resumes at the previous offset. On completion, `consumed` ends at the first
request boundary, even if the buffer already contains the next request.

```cpp
serve::request_parser parser;
// received is a string_view into the caller's receive buffer.
while (!received.empty()) {
    const auto r = parser.parse(received);
    if (r.state == serve::status::need_more) break; // append, then resume
    if (r.state == serve::status::error) return close_connection();

    const auto& req = parser.request();
    handle(req.method, req.path, req.query, req.header("Host"));
    for (std::string_view bytes : req.body()) consume(bytes);
    if (!req.keep_alive) return close_after_response();
    received.remove_prefix(r.consumed);
    parser.reset();
}
```

* Use `request()` after `complete`. Its header and trailer spans borrow parser
  storage until reset. All text slices borrow the original input. Leave those
  bytes unchanged while using them. Call `finish()` at EOF on an unfinished
  message to detect truncation. Errors are sticky until reset. Close the
  connection on a parse error.
* `target` is verbatim. The parser splits `path` and `query` without unescaping.
  It accepts origin form, HTTP(S) absolute form, CONNECT authority form and
  OPTIONS `*`. Use `authority` for absolute and CONNECT targets. `header(name)`
  returns the first case-insensitive match with surrounding spaces and tabs
  trimmed. Iterate `headers` for all occurrences.
* `wire_body` includes any chunk framing and trailers. `body()` yields one view
  per nonempty payload chunk or a single view for a nonempty fixed body.
  `body_size` counts payload bytes. Absent framing means an empty body.
  Persistence defaults to true and a `close` token wins over `keep-alive`.
* This strict HTTP/1.1 profile requires one nonempty Host, CRLF control lines
  and token field names. It rejects folded lines, duplicate or list-valued
  Content-Length, conflicting framing and transfer codings other than a
  single `chunked`. Chunk extensions are validated and skipped. Trailers are
  separate from headers and cannot redefine framing or routing.

Pass `serve::limits` to the parser to adjust budgets. Defaults are 64 fields
(including trailers, hard cap 64), 16 KiB for start line, fields, trailers
and blank lines combined, 8 KiB per control line including CRLF, 16 MiB of
decoded body, and 64 KiB for chunk-size lines and payload delimiters.

## Streaming SSE

The four functions in `serve::sse` write into a `std::span<char>` and return
the byte count. Zero means invalid text or insufficient space and leaves
the destination untouched. Keep source and destination disjoint.

| Call | Wire output |
| --- | --- |
| `write_headers(out)` | HTTP/1.1 200 OK, event-stream, no-cache, keep-alive, chunked |
| `write_event(out, text)` | One hex-sized chunk with a `data: ` field per LF-separated line and a blank line |
| `write_comment(out)` | A keep-alive comment chunk, with optional second argument for custom text |
| `write_end(out)` | `0\r\n\r\n` |

Supply UTF-8 text. Writers preserve bytes including empty lines and leading
spaces. They reject CR in text and LF in comments. The library does not
validate or transcode UTF-8.

```cpp
std::array<char, 8192> control;
std::array<char, 16384> event;
serve::sse::decoder decoder(control, event);
// Repeat this loop for each fresh fragment of the response.
while (!fragment.empty()) {
    const auto r = decoder.feed(fragment);
    fragment.remove_prefix(r.consumed);
    if (r.state == serve::status::error) return close_connection();
    if (r.state == serve::status::complete) break; // retain any suffix
    if (r.state == serve::status::event) consume(decoder.value());
    if (r.state == serve::status::comment) heartbeat(decoder.value());
}
```

Here `consumed` is **per call**. Input fragments may be discarded once
consumed. The decoder expects a full chunked HTTP/1.1 200 response with
`text/event-stream` and optional UTF-8 charset. It handles a leading UTF-8
BOM and LF, CRLF or CR inside SSE payloads. It returns comments at line end,
joins data lines with LF, and ignores other SSE fields. A pending data event
must end with a blank line before the zero chunk. Call `finish()` to check EOF.

Use separate scratch spans for control lines (including CRLF) and the largest
joined event plus any interleaved comment. `value()` lasts until the next call.
The optional third argument sets HTTP line and header limits. Request body
and cumulative chunk metadata limits do not apply to long-lived responses.

## Build and verification

Use CMake 3.20+ and a C++20 compiler. The commands below use the workspace
build scheduler. Outside this workspace omit the `oss-build-slot` prefix.

```sh
oss-build-slot cmake -S . -B build-rel -DCMAKE_BUILD_TYPE=Release
oss-build-slot cmake --build build-rel -j1
oss-build-slot ctest --test-dir build-rel --output-on-failure -j1
oss-build-slot cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=Debug -DCMAKE_CXX_COMPILER=clang++-18 -DSERVE_SANITIZE=ON
oss-build-slot cmake --build build-asan -j1
oss-build-slot ctest --test-dir build-asan --output-on-failure -j1
./build-rel/http_sse_bench
```

For multi-configuration builds use `--config Release` when building and
`-C Release` with CTest. Set `BUILD_TESTING=OFF` and `SERVE_BENCHMARK=OFF`
for a library-only build. The nine tests include one-byte and seeded random
fragmentation, exact re-encoding, pipelining, framing rejection, truncation,
budget boundaries and a global allocation counter.

## Release benchmark

Measured on Linux x86-64, Ryzen 7 5800X, GCC 13.3.0, single thread. Each
row reports the median elapsed time over five runs of 262,144 operations
after a warm-up batch. GB/s uses decimal wire bytes, including framing.

| Operation | GB/s | Operations/s | Mean ns/op |
| --- | ---: | ---: | ---: |
| HTTP fixed length | 0.314 | 2,194,324 | 455.7 |
| HTTP chunked | 0.299 | 1,801,179 | 555.2 |
| SSE encode | 2.299 | 10,168,858 | 98.3 |
| SSE decode | 0.374 | 1,655,375 | 604.1 |

HTTP operations parse a complete 143-byte or 166-byte request, look up Host
and iterate the body. SSE operations count events in batches of 128, with
211 payload bytes per event and 28,934 wire bytes per response. The benchmark
includes response headers and termination. It excludes socket I/O.
