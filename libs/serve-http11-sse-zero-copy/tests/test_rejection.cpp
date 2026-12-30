#include "check.hpp"

int main() {
    using enum serve::errc;
    const std::string start = "POST / HTTP/1.1\r\n";
    const std::string head = start + "Host: a\r\n";
    const std::string cl = "Content-Length: 0\r\n";
    const std::string te = "Transfer-Encoding: chunked\r\n";
    const std::string next = "\r\nGET /next HTTP/1.1\r\nHost:b\r\n\r\n";
    for (const auto& fields : {cl + cl, cl + "content-length: 9\r\n", cl + te, te + cl, te + te,
                               cl + "Connection: keep-alive, Content-Length\r\n",
                               te + "Connection: transfer-encoding\r\n"}) {
        test::reject(head + fields + next, ambiguous_framing);
    }
    for (auto n : {"-1", "+1", "", "0, 0", "2x", "1 1", "0x12", "18446744073709551616"})
        test::reject(head + "Content-Length: " + n + "\r\n" + next, invalid_content_length);
    for (auto codings : {"", "identity", "gzip, chunked", "chunked,gzip", "chunked, chunked", "chunked;"})
        test::reject(head + "Transfer-Encoding:" + codings + "\r\n" + next, invalid_transfer_encoding);
    for (auto bad : {"Content-Length : 5", " Transfer-Encoding: chunked", "\tcontinued",
                     ": empty", "X@Y: a", "NoColon", "X: a\x7f", "X: v\x01"})
        test::reject(head + bad + "\r\n" + next, invalid_field);
    test::reject(head + std::string("X: a\0b\r\n", 8) + next, invalid_field);
    test::reject(head + "X:a\nHost:b\r\n\r\n", invalid_line_ending);
    test::reject(head + "X:a\rHost:b\r\n\r\n", invalid_line_ending);
    test::reject("GET / HTTP/1.1\nHost:a\n\n", invalid_line_ending);
    test::reject(head + "Connection: keep alive\r\n\r\n", invalid_connection);
    test::reject(start + "\r\n", invalid_host);
    test::reject(head + "HOST:a\r\n\r\n", invalid_host);
    for (auto host : {"", "a b", "a,b", "[::1", "[]", "[:::]", "[1::2::3]", "[1:2:3]",
                      "[::ffff:1.2.3.256]", "::1", ":80", "host:bad", "host:65536", "a@b", "%zz"})
        test::reject(start + "Host:" + host + "\r\n\r\n", invalid_host);
    for (auto bad : {"GET  / HTTP/1.1", "GET / HTTP/1.0", "G(ET / HTTP/1.1", " GET / HTTP/1.1",
                     "GET / HTTP/1.1 ", "GET\t/ HTTP/1.1", "PRI * HTTP/2.0"})
        test::reject(std::string(bad) + "\r\nHost:x\r\n\r\n", invalid_start_line);
    for (auto bad : {"GET *", "GET a", "GET /#frag", "GET /bad%", "GET /x?%2w", "GET /x\\a",
                     "GET http://u@host/", "CONNECT a", "CONNECT /", "GET http:///x", "GET /x\t"})
        test::reject(std::string(bad) + " HTTP/1.1\r\nHost:x\r\n\r\n", invalid_target);

    // Classify every octet in the middle of a field name and a field value.
    constexpr std::string_view tokens =
        "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz!#$%&'*+-.^_`|~";
    for (unsigned byte = 0; byte <= 255; ++byte) {
        const auto c = static_cast<char>(byte);
        serve::request_parser parser;
        const auto name_wire = head + "A" + c + "B: value\r\n\r\n";
        const auto value_wire = head + "Key: a" + c + "b\r\n\r\n";
        // A colon ends the name, so the remainder becomes part of the value.
        const bool name_ok = c == ':' || tokens.find(c) != tokens.npos;
        const bool value_ok = byte == 9 || (byte >= 32 && byte != 127);
        CHECK(parser.parse(name_wire).state ==
              (name_ok ? serve::status::complete : serve::status::error));
        parser.reset();
        CHECK(parser.parse(value_wire).state ==
              (value_ok ? serve::status::complete : serve::status::error));
        if (value_ok) {
            const auto value = parser.request().header("Key");
            CHECK(value && value->size() == 3 && (*value)[1] == c);
        }
    }
    return 0;
}
