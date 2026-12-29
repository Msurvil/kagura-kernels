// SPDX-License-Identifier: MIT
#include "support.hpp"

#include <new>
#include <string>

namespace {
std::size_t allocations = 0;
}

void* operator new(std::size_t size) {
    ++allocations;
    if (auto* p = std::malloc(size ? size : 1)) return p;
    throw std::bad_alloc{};
}
void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }

namespace test {

void incremental() {
    using namespace std::string_view_literals;
    const auto r = parity(chat);
    CHECK(r.method == "POST" && r.version == "1.1" && r.keep_alive);
    CHECK(r.method.data() == chat.data() && r.target.data() == chat.data() + 5);
    CHECK(r.target == "/v1/chat/completions?stream=true&mode=a?b");
    CHECK(r.path == "/v1/chat/completions" && r.query == "stream=true&mode=a?b");
    CHECK(r.authority == "api.example.test" && r.header_count == 5);
    CHECK(r.header("aUTHORIZATION") == "Bearer <API_TOKEN>");
    CHECK(r.header("Content-Type").data() == chat.data() + chat.find("application/json"));
    CHECK(r.header("not-set").empty() && r.trailers().empty());
    CHECK(r.framing == Framing::content_length && r.content_length == 16);
    CHECK(r.body == "{\"model\":\"demo\"}" && r.body_size == 16);
    CHECK(r.body.data() == chat.data() + r.header_bytes);
    const auto c = parity(chunked);
    CHECK(c.framing == Framing::chunked && c.body_size == 5 && c.content_length == 0);
    CHECK(c.body == chunked.substr(c.header_bytes));
    CHECK(c.trailers().size() == 1 && c.trailers()[0].value == "5");
    CHECK(c.header("X-Count").empty());
    CHECK(parity(files).query == "hard=1");
    CHECK(parity(health).framing == Framing::none);
    CHECK(!parity("GET /v1/models HTTP/1.0\r\n\r\n").keep_alive);
    CHECK(parity("GET / HTTP/1.0\r\nConnection: keep-alive\r\n\r\n").keep_alive);
    CHECK(!parity("OPTIONS * HTTP/1.1\r\nHost: [::1]:8080\r\n"
                  "Connection: Keep-Alive, ClOSe\r\n\r\n").keep_alive);
    CHECK(parity("HEAD / HTTP/1.1\r\nhost:\t example.test \t\r\n\r\n").authority == "example.test");
    CHECK(parity("CONNECT example.test:443 HTTP/1.1\r\nHost: example.test:443\r\n\r\n")
              .authority == "example.test:443");
    const auto absolute = parity("GET https://example.test/v1/models?q=%20 HTTP/1.1\r\n"
                                 "Host: other.example.test\r\n\r\n");
    CHECK(absolute.path == "/v1/models" && absolute.authority == "example.test");
    CHECK(parity("PUT / HTTP/1.0\r\nContent-Length: 003, 3\r\ncontent-length: 3\r\n\r\nx\0y"sv)
              .body == "x\0y"sv);
    CHECK(parity("PATCH / HTTP/1.0\r\nContent-Length: 0\r\n\r\n").framing == Framing::content_length);
    CHECK(parity("TRACE / HTTP/1.1\r\nHost: [2001:db8::1]\r\n\r\n").query.empty());
    CHECK(parity<0>("GET / HTTP/1.0\r\n\r\n").headers().empty());
    CHECK(parity("POST / HTTP/1.1\r\nHost: example.test\r\nTransfer-Encoding: chunked\r\n\r\n"
                 "a\r\n0123456789\r\n00\r\n\r\n").body_size == 10);

    // Retry every possible two-read split, including an unchanged prefix.
    for (const auto input : {chat, health, files, chunked}) {
        for (std::size_t split = 0; split < input.size(); ++split) {
            HttpRequestParser<> parser;
            CHECK(parser.parse(input.substr(0, split)).state == ParseState::need_more);
            CHECK(parser.parse(input.substr(0, split)).state == ParseState::need_more);
            CHECK(parser.headers_complete() == (split >= input.find("\r\n\r\n") + 4));
            CHECK(parser.parse(input).consumed == input.size());
        }
    }
}

void rejection() {
    using namespace std::string_view_literals;
    constexpr View bad[]{
        "GET / HTTP/1.1\r\n\r\n", "GET / HTTP/1.1\r\nHost:\r\n\r\n",
        "GET / HTTP/1.0\r\nHost: a\r\nhost: a\r\n\r\n",
        "GET / HTTP/1.1\r\nHost: a b\r\n\r\n", "GET / HTTP/1.1\r\nHost: [1::2::3]\r\n\r\n",
        "GET / HTTP/1.1\r\nHost: example.test:65536\r\n\r\n",
        "GET / HTTP/1.1\r\nHost: a,b\r\n\r\n", "GET / HTTP/1.1\r\nHost: user@example.test\r\n\r\n",
        "GE(T / HTTP/1.0\r\n\r\n", "GET  / HTTP/1.0\r\n\r\n", "GET / HTTP/2.0\r\n\r\n",
        "GET / HTTP/1.0 \r\n\r\n", "GET * HTTP/1.0\r\n\r\n", "GET /#foo HTTP/1.0\r\n\r\n",
        "POST /x%2 HTTP/1.0\r\n\r\n", "GET relative HTTP/1.0\r\n\r\n",
        "CONNECT example.test HTTP/1.1\r\nHost: example.test\r\n\r\n",
        "GET / HTTP/1.0\n\n", "GET / HTTP/1.0\rX", "GET / HTTP/1.0\r\nX: ok\nY: a\r\n\r\n",
        "GET / HTTP/1.0\r\nX: a\rY: b\r\n\r\n", "GET / HTTP/1.0\r\nX: a\0b\r\n\r\n"sv,
        "GET / HTTP/1.0\r\nX: a\x7f\r\n\r\n", "GET / HTTP/1.0\r\nX: a\r\n more\r\n\r\n",
        "GET / HTTP/1.0\r\nX: a\r\n\tY: b\r\n\r\n", "GET / HTTP/1.0\r\nBad Name: x\r\n\r\n",
        "GET / HTTP/1.0\r\n: bad\r\n\r\n", "GET / HTTP/1.0\r\nX\r\n\r\n",
        "GET / HTTP/1.0\r\nAuthorization: a\r\nauthorization: b\r\n\r\n",
        "POST / HTTP/1.0\r\nTransfer-Encoding: chunked\r\n\r\n"};
    for (auto input : bad) parity(input, 400);
    parity("BREW / HTTP/1.1\r\nHost: example.test\r\n\r\n", 501);
    const std::string head = "POST / HTTP/1.1\r\nHost: example.test\r\n";
    for (auto line : {
            "Content-Length: 1\r\ncOnTent-length: 2", "Content-Length: 1,2", "Content-Length: +2",
            "Content-Length: -1", "Content-Length: 2x", "Content-Length: 2,", "Content-Length:",
            "Content-Length : 5", "Content-Length: 0\r\nTRANSFER-ENCODING: chunked",
            "Transfer-Encoding: chunked\r\nContent-Length: 0", "Transfer-Encoding: chunked, chunked",
            "Transfer-Encoding: chunked\r\nTransfer-Encoding: chunked", "Transfer-Encoding: gzip",
            "Transfer-Encoding: chunked, gzip", "Transfer-Encoding: chunked,",
            "Transfer-Encoding: chunked; q=1", "Connection: Content-Length"}) {
        parity(head + line + "\r\n\r\n0\r\n\r\n", 400);
    }
    parity(head + "Transfer-Encoding: gzip, chunked\r\n\r\n", 501);
    parity(head + "Content-Length: 999999999999999999999999\r\n\r\n", 413);
    parity(head + "Content-Length: " + std::to_string(View::npos) + "\r\n\r\n", 413,
           {.body_bytes = View::npos});
    const auto chunks = head + "Transfer-Encoding: chunked\r\n\r\n";
    for (auto body : {"-1\r\n", "x\r\n", "1;\r\n", "1;ext=\"unclosed\r\n", "1\r\na!\r\n",
                      "1\r\na\r!\n", "0\r\nContent-Length: 0\r\n\r\n",
                      "0\r\nHost: b\r\n\r\n", "0\r\nTransfer-Encoding: chunked\r\n\r\n"}) {
        parity(chunks + body, 400);
    }
    parity(chunks + "ffffffffffffffffffffffff\r\n", 413);
    parity(chunks + std::string(2 * sizeof(std::size_t), 'f') + "\r\n", 413,
           {.body_bytes = View::npos});
    parity(chunks + "2\r\nab\r\n2\r\n", 413, {.body_bytes = 3});
    parity(chunks + "0\r\n\r\n", 413, {.chunk_metadata_bytes = 2});
    parity(chunks + "0\r\n\r\n", 413, {.chunk_metadata_bytes = 4});
    parity(chunks + "0\r\n\r\n", 0, {.chunk_metadata_bytes = 5});
    parity<1>(chunks + "0\r\n\r\n", 431);
    parity<2>(chunks + "0\r\nX: v\r\n\r\n", 431);
    parity(chat, 413, {.body_bytes = 15});
    const auto line = health.find("\r\n") + 2;
    parity(health, 0, {line, health.size() - line});
    parity(health, 414, {.request_line_bytes = line - 1});
    parity(health, 431, {.header_bytes = health.size() - line - 1});
    parity(health.substr(0, line - 1), 414, {.request_line_bytes = line - 1});
    parity(health.substr(0, line + 4), 431, {.header_bytes = 4});
    parity("GET /" + std::string(8192, 'a'), 414);
    parity(head + "X: " + std::string(16384, 'a'), 431);
    parity<0>(health, 431);

    HttpRequestParser<> parser;
    CHECK(parser.parse(chat.substr(0, 10)).state == ParseState::need_more);
    CHECK(parser.parse(chat.substr(0, 9)).status == 400);
    parser.reset();
    CHECK(parser.parse(chat.substr(0, 10)).state == ParseState::need_more);
    const std::string moved(chat);
    CHECK(parser.parse(moved).status == 400);
}

void pipeline() {
    const std::string buffer = std::string(chat) + std::string(chunked) +
                               std::string(health) + std::string(files);
    View remaining(buffer);
    HttpRequestParser<> parser;
    for (auto input : {chat, chunked, health, files}) {
        const auto result = parser.parse(remaining);
        CHECK(result.state == ParseState::complete && result.consumed == input.size());
        const auto& r = parser.request();
        CHECK(r.keep_alive && router.match(r.method, r.path).status == 200);
        CHECK(r.body == input.substr(r.header_bytes));
        CHECK(parser.parse(remaining).consumed == input.size());
        remaining.remove_prefix(result.consumed);
        parser.reset();
        CHECK(!parser.headers_complete());
    }
    CHECK(remaining.empty());
}

void routing() {
    CHECK(router.match("POST", "/v1/chat/completions").id == 1);
    CHECK(router.match("GET", "/v1/models").id == 2);
    CHECK(router.match("GET", "/v1/models").status == 200);
    CHECK(router.match("HEAD", "/health").status == 200);
    CHECK(router.match("GET", "/v1").id == 13);
    CHECK(router.match("GET", "/v1/").id == 14);
    CHECK(router.match("GET", "/").id == 11);
    CHECK(router.match("OPTIONS", "*").id == 8);
    CHECK(router.match("GET", "/v1/files/last").id == 9);
    CHECK(router.match("GET", "/v1/files/lat").id == 5);
    CHECK(router.match("GET", "/v1/files/latest").id == 6);
    CHECK(router.match("GET", "/v1/files/latest/info").id == 15);
    CHECK(router.match("GET", "/v1/files/lastest").id == 5);
    CHECK(router.match("GET", "/v1/files/abcd/content").id == 12);
    CHECK(router.match("DELETE", "/v1/files/latest").status == 405);
    CHECK(router.match("POST", "/v1/files/abcd").status == 405);
    CHECK(router.match("HEAD", "/v1/models").status == 405);
    CHECK(router.match("GET", "/v1/files/latest/content").status == 404);
    for (auto path : {"", "abc", "/v1/files/", "/v1/files/a/b", "/v1//models", "/v1/f",
                      "/V1", "/v1/chat", "/health/", "/v1/models/", "/v1/models/x/files/"}) {
        CHECK(router.match("GET", path).status == 404);
    }
    const auto r = parity(files);
    const auto single = router.match(r.method, r.path);
    CHECK(single.id == 4 && single.param("id") == "file%2F42");
    CHECK(single.param("id").data() == r.path.data() + 10);
    const auto multi = router.match("GET", "/v1/models/alpha/files/f42");
    CHECK(multi.id == 7 && multi.param_count == 2 && multi.param("file") == "f42");
    CHECK(multi.param("model") == "alpha" && multi.param("missing").empty());

    constexpr Route duplicate[]{{"GET", "/a", 1}, {"GET", "/a", 2}};
    constexpr Route collision[]{{"GET", "/:a", 1}, {"GET", "/:b", 2}};
    constexpr Route repeated[]{{"GET", "/:a/:a", 1}};
    CHECK(!RadixRouter<>(duplicate).valid());
    CHECK(!RadixRouter<>(collision).valid());
    CHECK(!RadixRouter<>(repeated).valid());
    CHECK(!RadixRouter<2>(routes).valid());
    CHECK(RadixRouter<2>(routes).match("POST", "/v1/chat/completions").status == 404);
    CHECK((!RadixRouter<128, 1>(routes).valid()));
    // Insert overlapping prefixes in every rotation, including shorter labels last.
    constexpr std::array<View, 8> paths{
        "/model", "/models", "/", "/models/", "/mode", "/mode/x", "/more", "/m"};
    std::array<Route, paths.size()> entries{};
    for (std::size_t start = 0; start < paths.size(); ++start) {
        for (std::size_t i = 0; i < paths.size(); ++i) {
            entries[(start + i) % paths.size()] = {"GET", paths[i], static_cast<std::uint32_t>(i)};
        }
        const RadixRouter<32, 0> table(entries);
        CHECK(table.valid());
        for (std::size_t i = 0; i < paths.size(); ++i) {
            const auto hit = table.match("GET", paths[i]);
            CHECK(hit.status == 200 && hit.id == i);
        }
    }
}

void allocation_test() {
    const auto before = allocations;
    HttpRequestParser<> parser;
    std::uint32_t sum = 0;
    for (auto input : {chat, chunked, health, files, View("GET / HTTP/1.0\n")}) {
        for (std::size_t n = 0; n <= input.size(); ++n) {
            const auto result = parser.parse(input.substr(0, n));
            if (result.state == ParseState::complete) {
                const auto& req = parser.request();
                sum += router.match(req.method, req.path).id;
            }
        }
        parser.reset();
    }
    CHECK(sum == 9);
    CHECK(allocations == before);
}
} // namespace test

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const std::string_view group(argv[1]);
    if (group == "incremental") test::incremental();
    else if (group == "rejection") test::rejection();
    else if (group == "pipeline") test::pipeline();
    else if (group == "routing") test::routing();
    else if (group == "allocations") test::allocation_test();
    else return 1;
}
