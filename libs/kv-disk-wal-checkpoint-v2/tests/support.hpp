#pragma once

#include "kvwal/store.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <stdexcept>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "%s:%d check failed: %s\n", __FILE__, __LINE__, #expr); \
    std::abort(); \
} } while (false)

namespace test {

using namespace kvwal;
using Bytes = std::vector<std::byte>;

template<class Exception, class Func>
void throws(Func&& f) {
    try {
        f();
    } catch (const Exception&) {
        return;
    }
    CHECK(false);
}

inline Options options(std::uint32_t slots, std::uint32_t links = 32,
                       std::uint32_t bytes = alignment) {
    Options opt{bytes, links, 0};
    opt.disk_bytes = opt.bytes_for(slots);
    return opt;
}

inline Bytes pages(std::initializer_list<unsigned> values, std::size_t bytes = alignment) {
    Bytes data;
    for (auto value : values) data.insert(data.end(), bytes, static_cast<std::byte>(value));
    return data;
}

inline void expect(Store& store, std::uint64_t key, std::initializer_list<unsigned> values,
                   std::uint32_t bytes = alignment) {
    CHECK(store.page_count(key) == values.size());
    Bytes page(bytes);
    std::uint32_t i = 0;
    for (auto value : values) {
        CHECK(store.read(key, i++, page));
        CHECK(page == pages({value}, bytes));
    }
    CHECK(!store.read(key, i, page));
}

inline Frame frame(const Bytes& wal, std::size_t n) {
    Frame f{};
    CHECK(n < wal.size() / frame_size);
    CHECK(decode(std::span{wal}.subspan(n * frame_size).first<frame_size>(), f));
    return f;
}

inline void append(Bytes& wal, Frame f) {
    const auto raw = encode(f);
    wal.insert(wal.end(), raw.begin(), raw.end());
}

} // namespace test
