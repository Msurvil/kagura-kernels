// SPDX-License-Identifier: MIT
#include "support.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <string>

namespace {

using namespace test;

std::uint32_t random_word() {
    static std::uint32_t state = 0x416b731du;
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

void mutate(std::string& buffer) {
    constexpr View interesting = " \t\r\n:/?%,+01239abcdefC";
    const auto edits = 1 + random_word() % 5;
    for (unsigned i = 0; i < edits && !buffer.empty(); ++i) {
        const auto pos = random_word() % buffer.size();
        const auto byte = random_word() % 2 ? static_cast<char>(random_word() & 255u)
                                            : interesting[random_word() % interesting.size()];
        switch (random_word() % 6) {
        case 0: buffer.erase(pos, 1 + random_word() % 4); break;
        case 1: buffer.insert(pos, 1, byte); break;
        case 2: buffer[pos] ^= static_cast<char>(1u << (random_word() % 8)); break;
        case 3: buffer.replace(pos, 1, "\r\n"); break;
        case 4: buffer.resize(pos); break;
        default: buffer[pos] = byte; break;
        }
    }
}

ParseState check_input(View data, std::size_t stride) {
    HttpRequestParser<16> whole, pieces;
    const auto a = whole.parse(data);
    ParseResult b;
    std::size_t end = 0;
    do {
        end = std::min(data.size(), end + stride);
        b = pieces.parse(data.substr(0, end));
    } while (end != data.size() && b.state == ParseState::need_more);

    CHECK(a.state == b.state && a.status == b.status && a.consumed == b.consumed);
    if (a.state == ParseState::complete) {
        const auto& r = whole.request();
        CHECK(a.status == 0 && a.consumed <= end && a.consumed > 0);
        CHECK(r.header_bytes + r.body.size() == a.consumed);
        CHECK(r.body.data() == data.data() + r.header_bytes);
        CHECK(r.body_size <= r.body.size() && r.header_count + r.trailer_count <= 16);
        if (r.framing == Framing::content_length) CHECK(r.body_size == r.content_length);
        if (r.framing == Framing::none) CHECK(r.body.empty());
        compare(r, pieces.request());
        const auto result = router.match(r.method, r.path);
        CHECK(result.status == 200 || result.status == 404 || result.status == 405);
    } else {
        CHECK(a.consumed == 0);
        CHECK(a.state == ParseState::need_more ? a.status == 0 :
              (a.status == 400 || a.status == 413 || a.status == 414 ||
               a.status == 431 || a.status == 501));
    }
    return a.state;
}

} // namespace

int main() {
    constexpr std::array<View, 6> seeds{
        chat, files, health, chunked, "GET /v1/models HTTP/1.0\r\n\r\n",
        "POST / HTTP/1.1\r\nHost: example.test\r\nContent-Length: 2\r\n\r\n{}"
        "GET / HTTP/1.0\r\n\r\n"};
    const auto start = std::chrono::steady_clock::now();
    unsigned complete = 0, errors = 0, pending = 0;
    for (unsigned i = 0; i < 20000; ++i) {
        std::string buffer(seeds[i % seeds.size()]);
        mutate(buffer);
        switch (check_input(buffer, i % 2 == 0 ? 1u : 1u + random_word() % 31u)) {
        case ParseState::complete: ++complete; break;
        case ParseState::error: ++errors; break;
        case ParseState::need_more: ++pending; break;
        }
    }
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
    CHECK(complete && errors && pending);
    std::printf("20000 mutations in %.4f s (%u complete, %u rejected, %u partial)\n",
                elapsed.count(), complete, errors, pending);
}
