#include "check.hpp"

namespace test {

template<class Writer>
void exact_write(std::string_view expected, Writer writer) {
    std::array<char, 256> storage;
    storage.fill('!');
    const auto unchanged = storage;
    for (std::size_t n = 0; n < expected.size(); ++n) {
        CHECK(writer(std::span<char>(storage).first(n)) == 0);
        CHECK(storage == unchanged);
    }
    CHECK(writer(std::span<char>(storage).first(expected.size())) == expected.size());
    CHECK(std::string_view(storage.data(), expected.size()) == expected);
    CHECK(storage[expected.size()] == '!');
}

} // namespace test

int main() {
    test::exact_write("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                      "Cache-Control: no-cache\r\nConnection: keep-alive\r\n"
                      "Transfer-Encoding: chunked\r\n\r\n", serve::sse::write_headers);
    test::exact_write("f\r\ndata: {\"a\":1}\n\n\r\n", [](std::span<char> out) {
        return serve::sse::write_event(out, "{\"a\":1}");
    });
    test::exact_write("8\r\ndata: \n\n\r\n", [](std::span<char> out) {
        return serve::sse::write_event(out, "");
    });
    test::exact_write("18\r\ndata: \ndata:  x\ndata: \n\n\r\n", [](std::span<char> out) {
        return serve::sse::write_event(out, "\n x\n");
    });
    test::exact_write("e\r\n: keep-alive\n\n\r\n", [](std::span<char> out) {
        return serve::sse::write_comment(out);
    });
    test::exact_write("0\r\n\r\n", serve::sse::write_end);
    std::array<char, 64> out{};
    const auto before = out;
    CHECK(!serve::sse::write_event(out, "a\rb"));
    CHECK(!serve::sse::write_comment(out, "x\ny"));
    CHECK(!serve::sse::write_comment(out, "x\ry"));
    CHECK(out == before);
    for (std::size_t n : {7, 8, 247, 248, 4087, 4088, 65527, 65528}) {
        const std::string data(n, 'd');
        const auto expected = test::chunk("data: " + data + "\n\n");
        std::string dest(expected.size(), ' ');
        CHECK(serve::sse::write_event(dest, data) == dest.size());
        CHECK(dest == expected);
    }
    return 0;
}
