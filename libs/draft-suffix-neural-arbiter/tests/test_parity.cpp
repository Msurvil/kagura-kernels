#include "support.hpp"

#include <vector>

namespace test {

// Scan by distance, counting every valid shorter suffix independently.
void compare(const dsna::SuffixIndex& index, std::span<const dsna::Token> trace,
             std::size_t limit) {
    const auto size = std::min(trace.size(), dsna::window);
    const auto input = trace.last(size);
    CHECK(index.size() == size);
    std::array<std::size_t, dsna::max_match + 1> frequency{};
    std::array<std::size_t, dsna::max_candidates> lengths{};
    std::array<std::size_t, dsna::max_candidates> distances{};
    std::size_t count = 0;
    for (std::size_t d = 1; d < size && limit != 0; ++d) {
        std::size_t length = 0;
        while (length < dsna::max_match && length + d < size &&
               input[size - 1 - length] == input[size - 1 - length - d]) {
            ++frequency[++length];
        }
        if (length < dsna::min_match) {
            continue;
        }
        for (std::size_t i = 0; i < dsna::max_candidates; ++i) {
            if (length > lengths[i]) {
                for (auto j = dsna::max_candidates - 1; j > i; --j) {
                    lengths[j] = lengths[j - 1];
                    distances[j] = distances[j - 1];
                }
                lengths[i] = length;
                distances[i] = d;
                count = std::min(count + 1, dsna::max_candidates);
                break;
            }
        }
    }

    const auto result = index.lookup(limit);
    CHECK(result.size == count);
    for (std::size_t i = 0; i < count; ++i) {
        const auto& actual = result.entries[i];
        CHECK(actual.recency_dist == distances[i]);
        CHECK(actual.match_len == lengths[i]);
        CHECK(actual.freq_count == frequency[lengths[i]]);
        CHECK(actual.tokens.size == std::min({distances[i], limit, dsna::max_draft}));
        for (std::size_t j = 0; j < actual.tokens.size; ++j) {
            CHECK(actual.tokens.data[j] == input[size - distances[i] + j]);
        }
    }
}

} // namespace test

int main() {
    dsna::SuffixIndex index;
    std::vector<dsna::Token> trace;
    std::uint32_t state = 12345;
    for (std::size_t i = 0; i < dsna::window * 3 + 127; ++i) {
        state = state * 1664525u + 1013904223u;
        const auto alphabet = (i / 4096) % 2 == 0 ? 7u : 65536u;
        const auto token = i > 300 && i % 137 < 41 ? trace[i - 253] : (state >> 8) % alphabet;
        index.push(token);
        trace.push_back(token);
        if (i < 500 || i % 137 == 31 || i % 503 == 0 || i % dsna::window < 23) {
            test::compare(index, trace, i % 43);
        }
    }
}
