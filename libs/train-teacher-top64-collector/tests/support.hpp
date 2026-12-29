#pragma once

#include "tk64/archive.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace test {

inline void check(bool ok, const char* expr, const char* file, int line) {
    if (ok) return;
    std::cerr << file << '(' << line << ") failed " << expr << '\n';
    std::exit(1);
}

#define CHECK(expr) ::test::check(static_cast<bool>(expr), #expr, __FILE__, __LINE__)

template<class Exception, class Fn>
void throws(Fn&& fn) {
    try {
        fn();
    } catch (const Exception&) {
        return;
    }
    CHECK(false);
}

struct Random {
    std::uint32_t state = 51;
    std::uint32_t next() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    }
    float score() { return static_cast<float>(next() >> 8) / 1048576.0f - 8; }
};

inline tk64::Top64 sample(std::uint32_t seed = 1) {
    Random random{seed};
    std::array<float, 521> scores;
    for (auto& x : scores) x = random.score();
    return tk64::extract_top64(scores);
}

inline std::string encode(std::span<const tk64::Top64> samples) {
    std::ostringstream stream(std::ios::binary);
    tk64::Top64Writer writer(stream);
    for (const auto& s : samples) writer.append(s);
    writer.finish();
    return stream.str();
}

inline std::span<const std::byte> bytes(const std::string& s) {
    return std::as_bytes(std::span(s.data(), s.size()));
}

inline void compare(const tk64::Top64& a, const tk64::Top64& b) {
    CHECK(a.vocab_size == b.vocab_size);
    CHECK(a.ids == b.ids);
    CHECK(std::bit_cast<std::uint64_t>(a.logsumexp) == std::bit_cast<std::uint64_t>(b.logsumexp));
    CHECK(std::bit_cast<std::uint64_t>(a.p_tail) == std::bit_cast<std::uint64_t>(b.p_tail));
    CHECK(a.logits[0] == b.logits[0]);
    for (std::size_t i = 0; i < tk64::k; ++i) {
        CHECK(a.logits[i] == b.logits[i] ||
              std::abs(double(a.logits[i]) - b.logits[i]) <= tk64::max_logit_error);
        if (i) CHECK(b.logits[i] <= b.logits[i - 1]);
    }
}

} // namespace test
