#pragma once

#include "route_drift/routing.hpp"

namespace route_drift {

struct Metrics {
    double jaccard{};
    double recall{};
    double top1{};
    double weighted_jaccard{};
    double rbo{};
    double gate_l1{};
    double cosine_distance{};

    bool operator==(const Metrics&) const = default;
};

// Equal-length rankings. RBO uses the extrapolated finite-list convention.
[[nodiscard]] Metrics compare(const Route& baseline, const Route& quantized,
                              double persistence = 0.9, Backend backend = Backend::automatic);

} // namespace route_drift
