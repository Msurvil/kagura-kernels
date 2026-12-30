#include "check.hpp"

int main() {
    const std::string head = "PUT /stream HTTP/1.1\r\nHost: localhost\r\n"
                             "Transfer-Encoding: ChUnKeD\r\nTrailer: X-Final\r\n\r\n";
    const std::string binary("A\0\r\nB", 5);
    const std::string chunks = "05 ; tag = \"a;=\\\"b\";flag\r\n" + binary +
        "\r\nA;key=value\r\n0123456789\r\n000;done\r\nX-Final: 42\r\n\r\n";
    const std::string wire = head + chunks;
    serve::request_parser parser;
    test::prefixes(parser, wire);
    const auto& r = parser.request();
    CHECK(r.chunked && !r.content_length && r.body_size == 15);
    CHECK(r.wire_body == chunks && r.wire_body.data() == wire.data() + head.size());
    CHECK(r.headers.size() == 3 && r.trailers.size() == 1);
    CHECK(!r.header("X-Final") && r.trailers[0].name == "X-Final" && r.trailers[0].value == "42");
    std::size_t count = 0;
    for (auto data : r.body()) {
        if (!count) {
            CHECK(data == binary && data.data() == wire.data() + wire.find(binary));
        } else {
            CHECK(data == "0123456789" && data.data() == wire.data() + wire.find("0123456789"));
        }
        ++count;
    }
    CHECK(count == 2);
    parser.reset();
    const auto empty = head + "0\r\n\r\n";
    test::prefixes(parser, empty);
    CHECK(r.body_size == 0 && r.body().begin() == r.body().end());

    using enum serve::errc;
    for (auto bad : {"-1", "+1", "0x1", " 1", "1 ", "x", "", "0;", "1;;a", "1;a=",
                     "1;a=\"open", "2;a=b ", "1;a=bare\\slash", "10000000000000000"}) {
        test::reject(head + bad + "\r\n", invalid_chunk);
    }
    test::reject(head + "1\r\na\n", invalid_chunk);
    test::reject(head + "1\r\na\r!", invalid_chunk);
    test::reject(head + "0\r\nBad Trailer: x\r\n\r\n", invalid_field);
    for (auto bad : {"Connection", "hoSt", "content-Length", "Transfer-Encoding", "Trailer", "TE"}) {
        test::reject(head + "0\r\n" + bad + ": x\r\n\r\n", forbidden_trailer);
    }
    return 0;
}
