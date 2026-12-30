#include "check.hpp"

#include <atomic>
#include <limits>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace test {

std::atomic<std::size_t> allocations{0};

void* allocate(std::size_t n) {
    allocations.fetch_add(1, std::memory_order_relaxed);
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc{};
}

void* aligned(std::size_t n, std::align_val_t a) {
    allocations.fetch_add(1, std::memory_order_relaxed);
    const auto alignment = static_cast<std::size_t>(a);
    if (!n) n = 1;
#ifdef _WIN32
    void* p = _aligned_malloc(n, alignment);
#else
    if (n > (std::numeric_limits<std::size_t>::max)() - (alignment - 1)) throw std::bad_alloc{};
    const auto rounded = (n + alignment - 1) & ~(alignment - 1);
    void* p = std::aligned_alloc(alignment, rounded);
#endif
    if (p) return p;
    throw std::bad_alloc{};
}

void free_aligned(void* p) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}

} // namespace test

void* operator new(std::size_t n) { return test::allocate(n); }
void* operator new[](std::size_t n) { return test::allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return test::aligned(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return test::aligned(n, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { test::free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { test::free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { test::free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { test::free_aligned(p); }

int main() {
    const auto before = test::allocations.load();
    ::operator delete(::operator new(17));
    CHECK(test::allocations.load() == before + 1);
    constexpr std::string_view fixed = "POST /a HTTP/1.1\r\nHost:x\r\nContent-Length:3\r\n\r\nabc";
    constexpr std::string_view chunked = "POST /b HTTP/1.1\r\nHost:x\r\nTransfer-Encoding:chunked\r\n\r\n"
                                         "2\r\nab\r\n1\r\nc\r\n0\r\nX:ok\r\n\r\n";
    constexpr std::string_view event = "{\"message\":\"a deliberately long event value\"}\nsecond line";
    const auto baseline = test::allocations.load();
    serve::request_parser parser;
    std::array<char, 512> wire{};
    std::array<char, 128> control{};
    std::array<char, 128> data{};
    for (int i = 0; i < 1000; ++i) {
        for (auto message : {fixed, chunked}) {
            parser.reset();
            test::prefixes(parser, message);
            CHECK(parser.request().header("HOST") == "x");
            std::size_t n = 0;
            for (auto piece : parser.request().body()) n += piece.size();
            CHECK(n == 3);
        }
        parser.reset();
        CHECK(parser.parse("GET / HTTP/1.1\n").state == serve::status::error);
        std::span<char> dest(wire);
        dest = dest.subspan(serve::sse::write_headers(dest));
        dest = dest.subspan(serve::sse::write_comment(dest));
        dest = dest.subspan(serve::sse::write_event(dest, event));
        dest = dest.subspan(serve::sse::write_end(dest));
        serve::sse::decoder decoder(control, data);
        int records = 0;
        for (std::size_t j = 0; j < wire.size() - dest.size(); ++j) {
            const auto r = decoder.feed({wire.data() + j, 1});
            CHECK(r.consumed == 1 && r.error == serve::errc::none);
            if (r.state == serve::status::comment) {
                CHECK(decoder.value() == "keep-alive");
                ++records;
            } else if (r.state == serve::status::event) {
                CHECK(decoder.value() == event);
                ++records;
            }
        }
        CHECK(records == 2 && decoder.finish().state == serve::status::complete);
    }
    CHECK(test::allocations.load() == baseline);
    return 0;
}
