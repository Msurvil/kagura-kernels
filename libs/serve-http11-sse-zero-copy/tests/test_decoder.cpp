#include "check.hpp"

namespace test {

void decoder_reject(std::string_view wire, serve::errc expected, std::size_t capacity = 16) {
    for (auto size : {std::size_t{1}, wire.size()}) {
        std::array<char, 96> line{};
        std::array<char, 16> event{};
        serve::sse::decoder decoder(line, std::span<char>(event).first(capacity));
        auto rest = wire;
        while (!rest.empty()) {
            const auto r = decoder.feed(rest.substr(0, size));
            if (r.state == serve::status::error) break;
            CHECK(r.state != serve::status::complete && r.consumed > 0);
            rest.remove_prefix(r.consumed);
        }
        CHECK(decoder.finish().error == expected);
        CHECK(decoder.feed("extra").error == expected);
    }
}

} // namespace test

int main() {
    using enum serve::errc;
    const auto head = test::response();
    const std::string start = "HTTP/1.1 200 OK\r\n";
    const std::string type = "Content-Type: text/event-stream\r\n";
    const std::string te = "Transfer-Encoding: chunked\r\n";
    const std::string end = "0\r\n\r\n";
    std::array<char, 96> line{};
    std::array<char, 16> event{};
    serve::sse::decoder stream(line, event);
    std::string wire = start + "Content-Type: Text/Event-Stream; Charset=\"UTF-8\"\r\n" + te + "\r\n";
    const std::string payload = "\xef\xbb\xbf" "event: message\r\nid: 42\r\ndata: a\r\n"
                                ": ping\r\ndata:b\rdata\n\ndata:  c\n\n:\n\n";
    for (char c : payload) wire += test::chunk({&c, 1});
    wire += "0;ext\r\nX-End: 1\r\n\r\nextra";
    auto input = std::string_view(wire);
    const auto take = [&input, &stream](serve::status expected, std::string_view value) {
        const auto r = stream.feed(input);
        CHECK(r.state == expected && r.consumed && r.consumed <= input.size());
        CHECK(stream.value() == value);
        input.remove_prefix(r.consumed);
    };
    take(serve::status::comment, "ping");
    take(serve::status::event, "a\nb\n");
    take(serve::status::event, " c");
    take(serve::status::comment, "");
    take(serve::status::complete, "");
    CHECK(input == "extra");
    CHECK(stream.feed(input).consumed == 0);
    CHECK(stream.finish().state == serve::status::complete);

    // Cut the one-byte HTTP chunks at every TCP byte, including split CRLFs.
    const auto length = wire.size() - input.size();
    for (std::size_t cut = 0; cut <= length; ++cut) {
        serve::sse::decoder partial(line, event);
        std::size_t records = 0;
        for (std::size_t i = 0; i < cut; ++i) {
            const auto r = partial.feed({wire.data() + i, 1});
            CHECK(r.consumed == 1 && r.error == none);
            if (r.state == serve::status::event || r.state == serve::status::comment) {
                constexpr std::string_view values[] = {"ping", "a\nb\n", " c", ""};
                CHECK(records < 4 && partial.value() == values[records]);
                ++records;
            }
        }
        if (cut == length) {
            CHECK(records == 4 && partial.finish().state == serve::status::complete);
        } else {
            CHECK(partial.finish().error == unexpected_eof);
        }
    }

    serve::sse::decoder exact(line, std::span<char>(event).first(3));
    const auto full = head + test::chunk("data: abc\n\n") + end;
    const auto result = exact.feed(full);
    CHECK(result.state == serve::status::event && exact.value() == "abc");
    CHECK(exact.feed(std::string_view(full).substr(result.consumed)).state == serve::status::complete);
    serve::sse::decoder blank(line, {});
    const auto zero = head + test::chunk("data:\n\n") + end;
    CHECK(blank.feed(zero).state == serve::status::event && blank.value().empty());
    serve::sse::decoder limited(std::span<char>(line).first(12), event);
    CHECK(limited.feed(head).error == line_too_long);

    test::decoder_reject("HTTP/1.1 204 No Content\r\n\r\n", invalid_start_line);
    test::decoder_reject(start + type + "\r\n", invalid_transfer_encoding);
    test::decoder_reject(start + te + "\r\n", invalid_content_type);
    test::decoder_reject(start + "Content-Type: text/plain\r\n", invalid_content_type);
    test::decoder_reject(start + type + type, invalid_content_type);
    test::decoder_reject(start + te + te, invalid_transfer_encoding);
    test::decoder_reject(start + te + "Content-Length: 0\r\n", ambiguous_framing);
    test::decoder_reject(head + "1\na", invalid_line_ending);
    test::decoder_reject(head + "G\r\n", invalid_chunk);
    test::decoder_reject(head + "1\r\nx!\n", invalid_chunk);
    test::decoder_reject(head + "0\r\nContent-Length:1\r\n\r\n", forbidden_trailer);
    test::decoder_reject(head + test::chunk("data: abc\n") + end, incomplete_event);
    test::decoder_reject(head + test::chunk("data: x\n\n") + "0\r\n", unexpected_eof);
    test::decoder_reject(head + test::chunk("data:a\ndata:b\n\n") + end, event_too_large, 2);
    test::decoder_reject(head + test::chunk(": abc\n\n") + end, event_too_large, 2);
    return 0;
}
