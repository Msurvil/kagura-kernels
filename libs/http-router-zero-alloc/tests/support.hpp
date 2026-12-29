// SPDX-License-Identifier: MIT
#pragma once

#include <http_router.hpp>

#include <cstdio>
#include <cstdlib>
#include <string_view>

#define CHECK(condition) do { if (!(condition)) { \
    std::fprintf(stderr, "line %d failed: %s\n", __LINE__, #condition); \
    std::abort(); \
} } while (false)

namespace test {

using namespace http_router;
using View = std::string_view;

inline constexpr View chat =
    "POST /v1/chat/completions?stream=true&mode=a?b HTTP/1.1\r\n"
    "Host: api.example.test\r\n"
    "Authorization: Bearer <API_TOKEN>\r\n"
    "Content-Type: application/json\r\n"
    "Content-Length: 16\r\n"
    "Connection: keep-alive\r\n\r\n"
    "{\"model\":\"demo\"}";

inline constexpr View chunked =
    "POST /v1/chat/completions HTTP/1.1\r\nHost: example.test\r\n"
    "Transfer-Encoding: ChUnKeD\r\nTrailer: X-Count\r\n\r\n"
    "3; name=\"a\\\"b\";flag\r\nabc\r\n2\r\nde\r\n0\r\nX-Count: 5\r\n\r\n";

inline constexpr View health = "GET /health HTTP/1.1\r\nHost: example.test\r\n\r\n";
inline constexpr View files = "DELETE /v1/files/file%2F42?hard=1 HTTP/1.1\r\nHost: example.test\r\n\r\n";
inline constexpr Route routes[]{
    {"POST", "/v1/chat/completions", 1}, {"GET", "/v1/models", 2},
    {"GET", "/health", 3}, {"DELETE", "/v1/files/:id", 4},
    {"GET", "/v1/files/:id", 5}, {"GET", "/v1/files/latest", 6},
    {"GET", "/v1/models/:model/files/:file", 7}, {"OPTIONS", "*", 8},
    {"GET", "/v1/files/last", 9}, {"GET", "/v1/file", 10},
    {"GET", "/", 11}, {"GET", "/v1/files/:id/content", 12},
    {"GET", "/v1", 13}, {"GET", "/v1/", 14}, {"HEAD", "/health", 0},
    {"GET", "/v1/files/latest/info", 15}, {"GET", "/v1/files/list", 16}};
inline constexpr RadixRouter<> router{routes};
static_assert(router.valid());
static_assert(router.match("GET", "/v1/file").id == 10);

inline void compare_fields(std::span<const Header> a, std::span<const Header> b) {
    CHECK(a.size() == b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        CHECK(a[i].name == b[i].name && a[i].value == b[i].value);
        CHECK(a[i].name.data() == b[i].name.data() && a[i].value.data() == b[i].value.data());
    }
}

template<std::size_t N>
void compare(const Request<N>& a, const Request<N>& b) {
    CHECK(a.method == b.method && a.version == b.version && a.target == b.target);
    CHECK(a.path == b.path && a.query == b.query && a.authority == b.authority);
    CHECK(a.header_bytes == b.header_bytes && a.keep_alive == b.keep_alive);
    CHECK(a.framing == b.framing && a.content_length == b.content_length);
    CHECK(a.body == b.body && a.body_size == b.body_size);
    compare_fields(a.headers(), b.headers());
    compare_fields(a.trailers(), b.trailers());
}

template<std::size_t N = 16>
Request<N> parity(View input, int status = 0, Limits limits = {}) {
    HttpRequestParser<N> whole(limits), incremental(limits);
    const auto a = whole.parse(input);
    CHECK(a.state == (status ? ParseState::error : ParseState::complete));
    CHECK(a.consumed == (status ? 0 : input.size()));
    CHECK(a.status == status);
    CHECK(incremental.parse({}).state == ParseState::need_more);
    ParseResult b;
    for (std::size_t n = 1; n <= input.size(); ++n) {
        b = incremental.parse(input.substr(0, n));
        if (b.state != ParseState::need_more) break;
        CHECK(b.consumed == 0 && b.status == 0);
    }
    CHECK(b.state == a.state && b.status == a.status && b.consumed == a.consumed);
    CHECK(incremental.parse({}).state == b.state); // terminal until reset
    if (!status) {
        CHECK(whole.headers_complete() && incremental.headers_complete());
        compare(whole.request(), incremental.request());
        CHECK(a.consumed == whole.request().header_bytes + whole.request().body.size());
    }
    return whole.request();
}

} // namespace test
