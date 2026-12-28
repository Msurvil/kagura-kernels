// SPDX-License-Identifier: MIT
#include "aps/simulator.hpp"
#include "detail.hpp"

#include <algorithm>
#include <cmath>
#include <random>

namespace aps {

std::size_t Trace::tokens() const {
    shape.validate();
    const auto stride = detail::product<std::size_t>(shape.num_layers, shape.top_k);
    if (routes.empty() || routes.size() % stride) {
        throw std::invalid_argument("trace must contain whole, nonempty tokens");
    }
    return routes.size() / stride;
}

Route Trace::at(std::size_t token, Layer layer) const {
    if (token >= tokens() || layer >= shape.num_layers) {
        throw std::out_of_range("trace position outside shape");
    }
    return Route(routes).subspan((token * shape.num_layers + layer) * shape.top_k, shape.top_k);
}

Trace make_trace(Shape shape, std::size_t tokens, TraceConfig config) {
    shape.validate();
    if (!tokens || !std::isfinite(config.zipf_exponent) || config.zipf_exponent < 0 ||
        config.transition_percent > 100 || config.repeat_percent > 100 - config.transition_percent) {
        throw std::invalid_argument("invalid trace parameters");
    }
    const auto layers = detail::product<std::size_t>(tokens, shape.num_layers);
    Trace trace{shape, std::vector<Expert>(detail::product<std::size_t>(layers, shape.top_k))};
    std::mt19937_64 rng(config.seed);

    // Independent permutations give every layer a different mapping of hot ranks to IDs.
    std::vector<Expert> permutations(detail::product<std::size_t>(shape.num_layers, shape.num_experts));
    for (Layer l = 0; l < shape.num_layers; ++l) {
        auto row = std::span(permutations).subspan(static_cast<std::size_t>(l) * shape.num_experts,
                                                   shape.num_experts);
        for (Expert e = 0; e < shape.num_experts; ++e) {
            row[e] = e;
            std::swap(row[e], row[rng() % (std::uint64_t{e} + 1)]);
        }
    }
    std::vector<double> cdf(shape.num_experts);
    double mass = 0;
    for (Expert e = 0; e < shape.num_experts; ++e) {
        mass += std::pow(static_cast<double>(e) + 1.0, -config.zipf_exponent);
        cdf[e] = mass;
    }
    const auto draw = [&]() {
        const double sample = static_cast<double>(rng() >> 11) * 0x1p-53 * mass;
        const auto it = std::upper_bound(cdf.begin(), cdf.end(), sample);
        return it == cdf.end() ? shape.num_experts - 1 : static_cast<Expert>(it - cdf.begin());
    };

    std::vector<Expert> ranks(detail::product<std::size_t>(shape.num_layers, shape.top_k));
    std::vector<std::uint8_t> used(shape.num_experts);
    std::size_t pos = 0;
    for (std::size_t t = 0; t < tokens; ++t) {
        for (Layer l = 0; l < shape.num_layers; ++l) {
            std::fill(used.begin(), used.end(), 0);
            const auto base = static_cast<std::size_t>(l) * shape.top_k;
            for (Expert i = 0; i < shape.top_k; ++i) {
                const auto choice = rng() % 100;
                Expert rank;
                if (l && choice < config.transition_percent) {
                    rank = ranks[base - shape.top_k + i];
                } else if (t && choice >= 100 - config.repeat_percent) {
                    rank = ranks[base + i];
                } else {
                    rank = draw();
                }
                // Bound rejection even for extreme skew or top_k == num_experts.
                for (int retry = 0; used[rank] && retry < 32; ++retry) rank = draw();
                while (used[rank]) rank = (rank + 1) % shape.num_experts;
                used[rank] = 1;
                ranks[base + i] = rank;
                trace.routes[pos++] = permutations[static_cast<std::size_t>(l) * shape.num_experts + rank];
            }
        }
    }
    return trace;
}

} // namespace aps
