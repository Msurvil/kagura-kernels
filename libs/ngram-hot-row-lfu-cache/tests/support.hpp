#pragma once

#include <ngram/hot_row_cache.hpp>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace test {

[[noreturn]] inline void fail(const char* expr, const char* file, int line) {
    std::fprintf(stderr, "%s:%d check failed: %s\n", file, line, expr);
    std::abort();
}

#define CHECK(expr) do { if (!(expr)) ::test::fail(#expr, __FILE__, __LINE__); } while (false)

template<class Error, class Function>
void throws(Function f) {
    try {
        f();
    } catch (const Error&) {
        return;
    }
    fail("expected exception", __FILE__, __LINE__);
}

inline ngram::Config exact(std::size_t per_shard, std::size_t width,
                           ngram::Policy policy, std::size_t shards = 1,
                           std::uint64_t interval = 0) {
    ngram::Config config{0, width, shards, policy, interval};
    config.budget_bytes = ngram::HotRowCache::required_bytes(config, per_shard);
    return config;
}

// Deterministic in-memory backing rows. Every eight bytes encode the entire id.
template<std::size_t N>
std::array<std::byte, N> row(ngram::RowId id) {
    std::array<std::byte, N> bytes{};
    for (std::size_t i = 0; i < N; ++i)
        bytes[i] = static_cast<std::byte>(((id >> (8 * (i % 8))) + 53 * i + i / 8) & 255);
    return bytes;
}

template<std::size_t N>
bool matches(const ngram::RowView& view, const std::array<std::byte, N>& expected) {
    return view && std::memcmp(view.data(), expected.data(), N) == 0;
}

inline void put(ngram::HotRowCache& cache, ngram::RowId id) {
    CHECK(cache.insert(id, row<16>(id)) == ngram::InsertResult::inserted);
}

} // namespace test
