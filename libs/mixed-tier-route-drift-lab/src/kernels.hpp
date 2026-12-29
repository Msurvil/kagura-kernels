#pragma once

#include "route_drift/metrics.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace route_drift::detail {

// Scores arrive in increasing expert ID order. Strict insertion keeps ties stable.
struct Candidates {
    float scores[max_k + 1];
    Expert ids[max_k + 1];
    std::size_t count{};

    void consider(float score, Expert id, std::size_t limit) noexcept {
        if (count == limit && score <= scores[limit - 1]) {
            return;
        }
        std::size_t at = count < limit ? count++ : limit - 1;
        while (at > 0 && score > scores[at - 1]) {
            scores[at] = scores[at - 1];
            ids[at] = ids[at - 1];
            --at;
        }
        scores[at] = score;
        ids[at] = id;
    }
};

using Select = bool (*)(std::span<const float>, std::size_t, Candidates&) noexcept;
// Each mask locates a baseline expert's rank in the other route, or is zero.
using Matches = std::array<std::uint32_t, max_k>;
using Match = void (*)(std::span<const Expert>, std::span<const Expert>, Matches&) noexcept;

#ifdef ROUTE_DRIFT_HAS_AVX2
bool select_avx2(std::span<const float> row, std::size_t limit, Candidates& result) noexcept;
void match_avx2(std::span<const Expert> a, std::span<const Expert> b, Matches& result) noexcept;
#endif

Match matcher(Backend backend);
void validate_pair(const Route& a, const Route& b);
void validate_persistence(double persistence);
Metrics evaluate(const Route& a, const Route& b, double persistence, Match match) noexcept;

} // namespace route_drift::detail
