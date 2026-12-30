#include "check.hpp"

int main() {
    constexpr std::string_view first = "GET /first HTTP/1.1\r\nHost:a\r\n\r\n";
    constexpr std::string_view second = "POST /second HTTP/1.1\r\nHost:b\r\nContent-Length:4\r\n\r\nx\r\ny";
    constexpr std::string_view third = "POST /third HTTP/1.1\r\nHost:c\r\nTransfer-Encoding:chunked\r\n"
                                      "Connection:close\r\n\r\n2\r\nok\r\n0\r\n\r\n";
    const std::string pipeline = std::string(first) + std::string(second) + std::string(third);
    for (std::size_t split = 0; split <= pipeline.size(); ++split) {
        serve::request_parser parser;
        std::size_t offset = 0;
        for (const auto wire : {first, second, third}) {
            const auto all = std::string_view(pipeline).substr(offset);
            if (offset < split) {
                const auto part = parser.parse(all.substr(0, split - offset));
                CHECK(part.state == (split - offset < wire.size() ?
                      serve::status::need_more : serve::status::complete));
            }
            const auto r = parser.parse(all);
            CHECK(r.state == serve::status::complete && r.consumed == wire.size());
            CHECK(parser.request().keep_alive == (wire != third));
            CHECK(parser.request().method.data() == pipeline.data() + offset);
            if (wire == second) CHECK(parser.request().wire_body == "x\r\ny");
            if (wire == third) CHECK(*parser.request().body().begin() == "ok");
            offset += r.consumed;
            parser.reset();
        }
        CHECK(offset == pipeline.size());
    }
    for (const auto wire : {first, second, third}) {
        for (std::size_t i = 0; i < wire.size(); ++i) {
            serve::request_parser parser;
            CHECK(parser.parse(wire.substr(0, i)).state == serve::status::need_more);
            CHECK(parser.finish().error == serve::errc::unexpected_eof);
            CHECK(parser.parse(wire).error == serve::errc::unexpected_eof);
        }
    }
    serve::request_parser parser;
    CHECK(parser.parse(first.substr(0, 12)).state == serve::status::need_more);
    CHECK(parser.parse(first.substr(0, 10)).error == serve::errc::buffer_changed);
    parser.reset();
    CHECK(parser.parse(first.substr(0, 5)).state == serve::status::need_more);
    CHECK(parser.parse(second).error == serve::errc::buffer_changed);
    return 0;
}
