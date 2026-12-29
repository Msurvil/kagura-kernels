// SPDX-License-Identifier: MIT
#pragma once

#include <moe_kld/ranker.hpp>

#include <compare>

namespace moe_kld::detail {

using Bytes = std::uint64_t;
using Real = long double;

struct Slots {
    std::size_t hi;
    std::size_t lo;
};

// At a single-objective endpoint, optimize the other metric among primary ties.
struct Score {
    Real utility = 0;
    Real secondary = 0;

    auto operator<=>(const Score&) const = default;
    Score operator+(Score rhs) const {
        return {utility + rhs.utility, secondary + rhs.secondary};
    }
};

struct Model {
    const Problem& p;
    Weights weights;
    std::size_t experts;
    Bytes free_bytes;
    std::vector<std::vector<Real>> prefix;

    Model(const Problem&, Weights);

    Score weighted(Real quality, Real hit) const {
        return {weights.w_qual * quality + weights.w_speed * hit,
                weights.w_qual == 0 ? quality : (weights.w_speed == 0 ? hit : 0)};
    }

    Score score(std::size_t layer, Slots slots) const {
        return weighted(p.delta_kld[layer] * prefix[layer][slots.hi],
                        prefix[layer][slots.hi + slots.lo]);
    }

    Allocation report(const std::vector<Slots>& slots) const;
};

} // namespace moe_kld::detail
