#pragma once

#include "spec_kv/manager.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define CHECK(...) do { \
    if (!(__VA_ARGS__)) { \
        std::fprintf(stderr, "%s:%d check failed: %s\n", __FILE__, __LINE__, #__VA_ARGS__); \
        std::abort(); \
    } \
} while (false)

namespace test {

using spec_kv::Bytes;
using spec_kv::Config;
using spec_kv::Cursor;
using spec_kv::Manager;
using spec_kv::Status;
using spec_kv::TokenView;

struct Row {
    std::array<std::uint32_t, 2> latent;
    std::array<std::uint32_t, 3> window;

    TokenView view() const noexcept {
        return {std::as_bytes(std::span(latent)), std::as_bytes(std::span(window))};
    }
};

inline Row row(std::size_t number) {
    const auto x = static_cast<std::uint32_t>(number);
    return {{x, ~x}, {x * 31u, x ^ 0xabcdef01u, x + 999u}};
}

inline Config config(std::size_t page_size = 4, std::size_t window_size = 5,
                     std::size_t pages = 64) {
    return {3, 128, page_size, pages, window_size, 31, sizeof(Row::latent), sizeof(Row::window)};
}

inline bool same(Bytes a, Bytes b) {
    return a.size() == b.size() && !a.empty() && std::memcmp(a.data(), b.data(), a.size()) == 0;
}

inline void append_range(Manager& mgr, std::size_t id, std::size_t start, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) {
        CHECK(mgr.append(id, row(start + i).view()) == Status::ok);
    }
}

inline void tentative_range(spec_kv::Transaction& tx, std::size_t start, std::size_t count) {
    for (std::size_t i = 0; i < count; ++i) {
        CHECK(tx.append_tentative(row(start + i).view()) == Status::ok);
    }
}

inline void check_pool(Manager& mgr, std::size_t allocated, std::size_t reserved = 0) {
    const auto stats = mgr.pool_stats();
    CHECK(stats.allocated_pages == allocated);
    CHECK(stats.free_pages + stats.allocated_pages == mgr.config().total_pages);
    CHECK(stats.reserved_pages == reserved);
    CHECK(mgr.check_invariants());
}

inline void check_range(Manager& mgr, std::size_t id, std::size_t start, std::size_t len) {
    const auto w = mgr.config().window_size;
    const auto p = mgr.config().page_size;
    const auto count = (std::min)(w, len);
    CHECK(mgr.cursor(id) == Cursor{len, len % w, count, (len + p - 1) / p});
    for (std::size_t i = 0; i < len; ++i) {
        CHECK(same(mgr.latent_at(id, i), row(start + i).view().latent));
    }
    for (std::size_t i = 0; i < count; ++i) {
        CHECK(same(mgr.window_at(id, i), row(start + len - count + i).view().window));
    }
    CHECK(mgr.latent_at(id, len).empty());
    CHECK(mgr.window_at(id, count).empty());
    CHECK(mgr.check_invariants());
}

} // namespace test
