#pragma once

#include "draft_kv/ring.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace test {

[[noreturn]] inline void fail(const char* expression, const char* file, int line) {
    std::fprintf(stderr, "%s(%d) check failed: %s\n", file, line, expression);
    std::abort();
}

} // namespace test

#define CHECK(...) do { if (!(__VA_ARGS__)) ::test::fail(#__VA_ARGS__, __FILE__, __LINE__); } while (false)

namespace test {

struct token {
    std::vector<std::byte> key;
    std::vector<std::byte> value;

    token(std::size_t bytes, std::uint64_t id) : key(bytes), value(bytes) {
        auto state = id + 1;
        for (auto* buffer : {&key, &value}) {
            for (auto& b : *buffer) {
                state = state * 6364136223846793005ULL + 1442695040888963407ULL;
                b = static_cast<std::byte>(state >> 56);
            }
        }
    }

    draft_kv::kv_row view() const { return {key, value}; }
};

using history = std::vector<token>;
using draft_kv::format;
using draft_kv::ring;
using draft_kv::status;

inline void append_committed(ring& r, history& reference, std::size_t count) {
    CHECK(!r.drafting());
    for (std::size_t i = 0; i < count; ++i) {
        reference.emplace_back(r.row_bytes(), reference.size());
        CHECK(r.append(reference.back().view()) == status::ok);
    }
}

inline void check_row(draft_kv::kv_row got, draft_kv::kv_row expected) {
    CHECK(std::ranges::equal(got.key, expected.key));
    CHECK(std::ranges::equal(got.value, expected.value));
}

// The reference is a plain append-only sequence. Derive the last write to
// each physical slot independently of the implementation's cursor arithmetic.
inline void check_sequence(const ring& r, const history& reference,
                           ring::position first = 0) {
    const auto n = reference.size();
    const auto w = r.window_size();
    CHECK(r.size() == std::min(n, w));
    CHECK(r.next_slot() == n % w);
    CHECK(r.next_position() == first + n);
    for (std::size_t s = 0; s < w; ++s) {
        if (s >= n) {
            CHECK(!r.pos_of_slot(s));
            CHECK(r.row(s).key.empty() && r.row(s).value.empty());
            continue;
        }
        const auto i = s + (n - 1 - s) / w * w;
        CHECK(r.pos_of_slot(s) == first + i);
        test::check_row(r.row(s), reference[i].view());
    }
}

} // namespace test
