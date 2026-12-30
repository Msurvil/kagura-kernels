#include "check.hpp"

int main() {
    constexpr std::string_view wire =
        "POST /v1/events%2Fone?q=a+b&x=? HTTP/1.1\r\n"
        "hOsT: example.org:8080\r\nContent-Length: 0005\r\n"
        "Connection: keep-ALIVE\r\nX-Auth:\t token \t\r\nX-Empty:\r\n\r\nabcde";
    serve::request_parser p;
    test::prefixes(p, wire);
    const auto& r = p.request();
    CHECK(r.method == "POST" && r.version == "HTTP/1.1");
    CHECK(r.target == "/v1/events%2Fone?q=a+b&x=?" && r.path == "/v1/events%2Fone");
    CHECK(r.query == "q=a+b&x=?" && r.authority.empty());
    CHECK(r.headers.size() == 5 && r.trailers.empty());
    CHECK(r.header("HOST") == "example.org:8080" && r.header("x-auth") == "token");
    CHECK(r.header("X-Empty") == "" && !r.header("x-missing"));
    CHECK(r.content_length == 5 && !r.chunked && r.body_size == 5 && r.keep_alive);
    CHECK(r.wire_body == "abcde");
    CHECK(r.method.data() == wire.data() && r.path.data() == wire.data() + 5);
    CHECK(r.query.data() == wire.data() + wire.find("q="));
    CHECK(r.version.data() == wire.data() + wire.find("HTTP/1.1"));
    CHECK(r.headers[0].name.data() == wire.data() + wire.find("hOsT"));
    CHECK(r.header("host")->data() == wire.data() + wire.find("example"));
    auto it = r.body().begin();
    CHECK((*it).data() == wire.data() + wire.size() - 5);
    ++it;
    CHECK(it == r.body().end());
    CHECK(p.finish().state == serve::status::complete);

    p.reset();
    test::prefixes(p, "OPTIONS * HTTP/1.1\r\nHost: [::1]\r\n\r\n");
    CHECK(r.path == "*" && r.keep_alive && !r.content_length);
    CHECK(r.body().begin() == r.body().end());
    p.reset();
    test::prefixes(p, "CONNECT [2001:db8::1]:443 HTTP/1.1\r\nHost: [2001:db8::1]:443\r\n\r\n");
    CHECK(r.authority == "[2001:db8::1]:443" && r.path.empty());
    p.reset();
    test::prefixes(p, "GET HTTPS://[::ffff:192.0.2.1]:80/a:b@c?k HTTP/1.1\r\n"
                      "Host: [::ffff:192.0.2.1]:80\r\nConnection: upgrade, CLOSE\r\n"
                      "Connection: Keep-Alive\r\n\r\n");
    CHECK(r.authority == "[::ffff:192.0.2.1]:80" && r.path == "/a:b@c" && r.query == "k");
    CHECK(!r.keep_alive);
    p.reset();
    test::prefixes(p, "X-TEST http://a.test?x HTTP/1.1\r\nHost:a.test\r\nContent-Length:0\r\n\r\n");
    CHECK(r.method == "X-TEST" && r.path.empty() && r.query == "x");
    CHECK(r.content_length == 0 && r.wire_body.empty());
    return 0;
}
