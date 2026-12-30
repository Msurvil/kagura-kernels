#pragma once

#include "serve/http.hpp"
#include "serve/sse.hpp"

#include <array>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace test {

[[noreturn]] inline void failed(const char* file, int line, const char* expression) {
    std::fprintf(stderr, "%s:%d check failed: %s\n", file, line, expression);
    std::abort();
}

#define CHECK(expr) do { if (!(expr)) ::test::failed(__FILE__, __LINE__, #expr); } while (false)

inline void prefixes(serve::request_parser& parser, std::string_view wire) {
    for (std::size_t i = 0; i <= wire.size(); ++i) {
        const auto result = parser.parse(wire.substr(0, i));
        CHECK(result.state == (i == wire.size() ? serve::status::complete : serve::status::need_more));
        CHECK(result.consumed == i);
        CHECK(result.error == serve::errc::none);
    }
}

inline void reject(std::string_view wire, serve::errc expected, serve::limits limits = {}) {
    serve::request_parser parser(limits);
    const auto whole = parser.parse(wire);
    CHECK(whole.state == serve::status::error);
    CHECK(whole.error == expected);
    CHECK(whole.consumed <= wire.size());
    parser.reset();
    for (std::size_t i = 1; i <= wire.size(); ++i) {
        const auto r = parser.parse(wire.substr(0, i));
        if (r.state == serve::status::error) {
            CHECK(r.error == expected);
            CHECK(r.consumed == whole.consumed);
            CHECK(parser.parse(wire).error == expected);
            CHECK(parser.finish().error == expected);
            return;
        }
        CHECK(r.state == serve::status::need_more);
    }
    CHECK(false);
}

inline std::string chunk(std::string_view text) {
    char hex[2 * sizeof(std::size_t)];
    auto end = std::to_chars(hex, hex + sizeof(hex), text.size(), 16).ptr;
    return std::string(hex, end) + "\r\n" + std::string(text) + "\r\n";
}

inline std::string response() {
    std::array<char, 256> out{};
    const auto n = serve::sse::write_headers(out);
    CHECK(n > 0);
    return {out.data(), n};
}

} // namespace test
