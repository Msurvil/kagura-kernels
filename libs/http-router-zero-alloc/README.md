# http-router-zero-alloc

Header-only C++20 HTTP/1.0 and HTTP/1.1 request parser and static radix router for embedded inference servers. MIT licensed, standard library only. Parsing, reset and dispatch use fixed storage and borrow strings. No heap allocation is needed on these paths.

Add `include/` to your include path, or use CMake `add_subdirectory(http-router-zero-alloc)` and link `http_router::http_router`.

```cpp
#include <http_router.hpp>

constexpr http_router::Route routes[] {
    {"POST", "/v1/chat/completions", 1},
    {"GET", "/v1/models", 2},
    {"DELETE", "/v1/files/:id", 3},
    {"GET", "/health", 4}
};
constexpr http_router::RadixRouter<> router{routes};
static_assert(router.valid());

int main() {
    constexpr std::string_view input =
        "DELETE /v1/files/f42?purge=true HTTP/1.1\r\nHost: example.test\r\n\r\n";
    http_router::HttpRequestParser<> parser;
    for (std::size_t n = 1; n <= input.size(); ++n) {
        const auto result = parser.parse(input.substr(0, n));
        if (result.state == http_router::ParseState::need_more) continue;
        if (result.state == http_router::ParseState::error) return 1;
        const auto& r = parser.request();
        const auto hit = router.match(r.method, r.path);
        return hit.status == 200 && hit.id == 3 && hit.param("id") == "f42" ? 0 : 1;
    }
    return 1;
}
```

## Receive loop

- Pass the entire growing prefix at a **stable address**, preserving earlier bytes. The parser resumes at its saved offset. Use one parser per connection. Keep the buffer alive while using any request or parameter view.
- On `need_more`, append data. Once `headers_complete()` is true, header fields and framing are available for decisions such as `100 Continue`. Treat EOF during a partial request as a truncated message.
- On `complete`, `result.consumed` is the exact wire length of one request. Finish using its views. If `request().keep_alive` is true, call `reset()` and parse the suffix starting at that offset, including any already buffered pipeline data.
- On `error`, use `result.status` and close the connection. Both terminal states persist until reset.

## Protocol and limits

The parser follows a strict RFC 9110/9112 profile. It accepts GET, HEAD, POST, PUT, DELETE, CONNECT, OPTIONS, TRACE and PATCH. Targets may use origin form, absolute HTTP(S) form, CONNECT authority form or OPTIONS `*`. The path and query are raw slices. An absolute URI with no path has an empty path. Use `authority` for the effective authority and `header(name)` for the first case-insensitive field match.

`HttpRequestParser<64>` defaults to 64 fields across headers and trailers. Pass `http_router::Limits` to adjust the 8 KiB request line, 16 KiB initial headers, 16 MiB payload and 64 KiB chunk metadata budgets. Wire limits include CRLF. The caller supplies space for the complete wire message.

| Status | Rejection |
| --- | --- |
| 400 | Malformed syntax or framing, folded fields, invalid Host, missing HTTP/1.1 Host, duplicate Authorization, conflicting lengths or Content-Length with Transfer-Encoding |
| 413 | Excessive payload, length overflow or excessive chunk metadata |
| 414 | Request line too long |
| 431 | Too many fields or oversized initial header block |
| 501 | Unknown method token or unsupported coding before final chunked |

Repeated or comma-separated lengths must have the same decimal value. Transfer-Encoding must be a single field ending in chunked on HTTP/1.1. For chunked messages, `body` contains **wire bytes** including chunk sizes and trailers. `body_size` counts payload bytes. Decode the chunks before passing the payload to a JSON parser. Trailers are validated and exposed separately via `trailers()`.

## Routing

`RadixRouter<128, 8>` defaults to 128 nodes including the root and eight captures per path. Keep pattern strings alive for the router's lifetime. Check `valid()` for capacity errors, invalid patterns, duplicate method/path entries or inconsistent names for a shared parameter. Each `:name` captures one nonempty segment. Matching is case-sensitive and preserves escapes and trailing slashes.

A complete literal segment takes precedence over a parameter. That choice is final even if a later segment misses. Compressed literal edges and bounded byte fan-out give O(path length) lookup without backtracking. A path miss returns 404. A known path with a different method returns 405. A hit returns 200 and the configured route ID.

## Build and measure

```sh
cmake -S . -B build-release -DCMAKE_BUILD_TYPE=Release
cmake --build build-release -j2
ctest --test-dir build-release -j2 --output-on-failure
./build-release/bench_http_router

cmake -S . -B build-sanitize -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_CXX_COMPILER=clang++-18 -DHTTP_ROUTER_SANITIZE=ON
cmake --build build-sanitize -j2
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir build-sanitize -j2 --output-on-failure
```

For MSVC multi-configuration builds add `--config Release` to the build and `-C Release` to CTest. The combined sanitizer option requires GCC or Clang.

On the x86-64 Linux build VM, GCC 13.3 with `-O3` measured **2.146 M reqs/s (466.1 ns/req)**. The single-thread benchmark resets the parser, parses a 301-byte chat POST with JSON body and dispatches it. It reports the median of five 250,000-request batches after warmup. The deterministic 20,000-input mutation test took **9.6 ms**. All six CTest groups passed in Release and with Clang 18.1 ASan/UBSan and leak detection. MSVC was not available for testing.
