#pragma once

#include <cancel_gen/mock.hpp>

#include <array>
#include <cstdio>
#include <cstdlib>

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "%s(%d) check failed: %s\n", __FILE__, __LINE__, #expr); \
    std::abort(); \
} } while (false)

namespace test {
using namespace cancel_gen;

template<std::size_t N>
constexpr auto pattern() {
    std::array<std::byte, N> bytes{};
    for (std::size_t i = 0; i < N; ++i)
        bytes[i] = static_cast<std::byte>((i * 137 + i / 11 + 29) & 255);
    return bytes;
}

inline void balanced(const Statistics& s, std::uint32_t capacity) {
    const auto outstanding = s.queued + s.in_flight + s.quarantined + s.ready;
    CHECK(outstanding + s.available == capacity);
    CHECK(s.submitted == s.canceled_before_start + s.canceled_in_flight +
          s.late_completions_discarded + s.completed_useful + s.failed + outstanding);
    CHECK(s.cancel_not_found + s.cancel_errors <= s.cancel_attempts);
}

} // namespace test
