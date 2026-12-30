#include "check.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

namespace test {

struct random_stream {
    std::uint32_t state = 0x1e35a7c9u;
    std::uint32_t next() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    }
};

struct message {
    bool comment;
    std::string data;
};

std::string encode(const std::vector<message>& messages) {
    std::string wire = test::response();
    std::array<char, 8192> scratch{};
    for (const auto& m : messages) {
        const auto n = m.comment ? serve::sse::write_comment(scratch, m.data)
                                 : serve::sse::write_event(scratch, m.data);
        CHECK(n);
        wire.append(scratch.data(), n);
    }
    const auto n = serve::sse::write_end(scratch);
    CHECK(n == 5);
    wire.append(scratch.data(), n);
    return wire;
}

void sse_round_trip(const std::vector<message>& messages, const std::string& wire,
                    std::size_t max_split, random_stream& random) {
    std::array<char, 128> control{};
    std::array<char, 1024> data{};
    std::array<char, 2048> fragment{};
    std::vector<message> decoded;
    serve::sse::decoder parser(control, data);
    std::string_view rest = wire;
    while (!rest.empty()) {
        const auto n = (std::min)(rest.size(), 1 + random.next() % max_split);
        std::memcpy(fragment.data(), rest.data(), n);
        rest.remove_prefix(n);
        std::string_view input(fragment.data(), n);
        while (!input.empty()) {
            const auto r = parser.feed(input);
            CHECK(r.consumed > 0 && r.consumed <= input.size());
            input.remove_prefix(r.consumed);
            CHECK(r.error == serve::errc::none);
            if (r.state == serve::status::event || r.state == serve::status::comment) {
                CHECK(decoded.size() < messages.size());
                const auto& expected = messages[decoded.size()];
                CHECK((r.state == serve::status::comment) == expected.comment);
                CHECK(parser.value() == expected.data);
                decoded.push_back({expected.comment, std::string(parser.value())});
            } else if (r.state == serve::status::complete) {
                CHECK(input.empty() && rest.empty());
            } else {
                CHECK(input.empty() && r.state == serve::status::need_more);
            }
        }
        fragment.fill('!');
    }
    CHECK(parser.finish().state == serve::status::complete);
    CHECK(decoded.size() == messages.size());
    CHECK(test::encode(decoded) == wire);
}

void http_round_trip(std::size_t max_split, random_stream& random) {
    std::string wire;
    std::vector<std::string> bodies;
    for (std::size_t i = 0; i < 256; ++i) {
        wire += "POST /item?" + std::to_string(i) + " HTTP/1.1\r\nHost:origin\r\n";
        auto& body = bodies.emplace_back(random.next() % 400, '\0');
        for (char& c : body) c = static_cast<char>(random.next() & 255u);
        if (i % 2) {
            wire += "Content-Length:" + std::to_string(body.size()) + "\r\n\r\n" + body;
        } else {
            wire += "Transfer-Encoding: chunked\r\n\r\n";
            std::string_view rest = body;
            while (!rest.empty()) {
                const auto segment = rest.substr(0, random.next() % 31 + 1);
                wire += test::chunk(segment);
                rest.remove_prefix(segment.size());
            }
            wire += "0\r\n\r\n";
        }
    }
    serve::request_parser parser;
    std::size_t offset = 0;
    std::size_t arrived = 0;
    std::size_t i = 0;
    while (arrived < wire.size()) {
        arrived += (std::min)(wire.size() - arrived, 1 + random.next() % max_split);
        while (offset < arrived) {
            const auto r = parser.parse(std::string_view(wire).substr(offset, arrived - offset));
            if (r.state == serve::status::need_more) break;
            CHECK(r.state == serve::status::complete && r.consumed && i < bodies.size());
            CHECK(parser.request().query == std::to_string(i));
            std::string received;
            for (auto segment : parser.request().body()) received.append(segment);
            CHECK(received == bodies[i]);
            CHECK(parser.request().body_size == received.size());
            ++i;
            offset += r.consumed;
            parser.reset();
        }
    }
    CHECK(offset == wire.size() && i == bodies.size());
}

} // namespace test

int main() {
    test::random_stream random;
    std::vector<test::message> messages = {
        {true, ""}, {false, ""}, {false, "\n\n"}, {false, " \n x \n"},
        {false, std::string("a\0b", 3)}, {false, "\xe2\x82\xac\xf0\x9f\x91\x8b"}
    };
    for (std::size_t i = 0; i < 256; ++i) {
        const bool comment = i % 11 == 0;
        std::string value(random.next() % 768, ' ');
        for (char& c : value) {
            const auto n = random.next() % 100;
            c = n < 95 ? static_cast<char>(32 + n) : (comment ? '\t' : '\n');
        }
        messages.push_back({comment, value});
    }
    const auto wire = test::encode(messages);
    for (auto split : {1u, 2u, 7u, 31u, 223u, 2048u}) {
        test::sse_round_trip(messages, wire, split, random);
        test::http_round_trip(split, random);
    }
    return 0;
}
