#include "check.hpp"

int main() {
    using enum serve::errc;
    const std::string start = "GET / HTTP/1.1\r\n";
    const std::string head = start + "Host:h\r\n";
    const std::string wire = head + "\r\n";
    serve::limits bounds;
    bounds.max_headers = 1;
    bounds.max_line_bytes = start.size();
    bounds.max_header_bytes = wire.size();
    serve::request_parser exact(bounds);
    test::prefixes(exact, wire);

    --bounds.max_header_bytes;
    test::reject(wire, headers_too_large, bounds);
    bounds.max_header_bytes = 512;
    --bounds.max_line_bytes;
    test::reject(wire, line_too_long, bounds);
    bounds.max_line_bytes = 16;
    test::reject(head + "X: " + std::string(14, 'x'), line_too_long, bounds);
    test::reject(head + "X:x\r\n\r\n", too_many_headers, bounds);
    bounds = {};
    bounds.max_headers = 1000;
    std::string many = head;
    for (std::size_t i = 1; i < serve::request_parser::header_capacity; ++i) many += "X:\r\n";
    serve::request_parser full(bounds);
    const auto all = many + "\r\n";
    test::prefixes(full, all);
    CHECK(full.request().headers.size() == serve::request_parser::header_capacity);
    test::reject(many + "Y:\r\n\r\n", too_many_headers, bounds);
    bounds = {};
    bounds.max_body_bytes = 3;
    const auto body = head + "Content-Length: 3\r\n\r\nabc";
    serve::request_parser fixed(bounds);
    test::prefixes(fixed, body);
    test::reject(head + "Content-Length: 4\r\n", body_too_large, bounds);

    const auto chunked = head + "Transfer-Encoding: chunked\r\n\r\n";
    const std::string metadata = "1\r\na\r\n2\r\nbc\r\n0\r\n";
    const std::string trailers = "X:y\r\n\r\n";
    const auto whole = chunked + metadata + trailers;
    bounds.max_headers = 3;
    bounds.max_header_bytes = chunked.size() + trailers.size();
    bounds.max_chunk_metadata_bytes = metadata.size() - 3;
    serve::request_parser stream(bounds);
    test::prefixes(stream, whole);
    test::reject(chunked + "1\r\na\r\n3\r\n", body_too_large, bounds);
    --bounds.max_chunk_metadata_bytes;
    test::reject(whole, metadata_too_large, bounds);
    ++bounds.max_chunk_metadata_bytes;
    --bounds.max_headers;
    test::reject(whole, too_many_headers, bounds);
    ++bounds.max_headers;
    --bounds.max_header_bytes;
    test::reject(whole, headers_too_large, bounds);
    bounds = {};
    bounds.max_line_bytes = 32;
    test::reject(chunked + "1;" + std::string(31, 'a'), line_too_long, bounds);
    return 0;
}
