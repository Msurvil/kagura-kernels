#include "wave_split/latency.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>

namespace wave_split {

std::optional<Latency> estimate_round(std::span<const Plan> layers, Costs costs) noexcept {
    if (!std::isfinite(costs.bandwidth_gb_s) || costs.bandwidth_gb_s <= 0 ||
        !std::isfinite(costs.launch_ns) || costs.launch_ns < 0 ||
        !std::isfinite(costs.compute_ns_per_pair) || costs.compute_ns_per_pair < 0 ||
        !std::isfinite(costs.overlap) || costs.overlap < 0 || costs.overlap > 1) {
        return std::nullopt;
    }
    const double transfer = static_cast<double>(costs.bytes_per_expert) / costs.bandwidth_gb_s;
    Latency result;
    for (const auto& layer : layers) {
        const auto room = (std::numeric_limits<std::uint64_t>::max)() - result.fetch_bytes;
        if (layer.status != Status::ok ||
            (layer.fetches != 0 && costs.bytes_per_expert > room / layer.fetches)) {
            return std::nullopt;
        }
        result.fetch_bytes += costs.bytes_per_expert * layer.fetches;
        result.compute_ns += costs.compute_ns_per_pair * static_cast<double>(layer.pairs);
        result.launch_ns += costs.launch_ns * static_cast<double>(layer.waves.size());

        double ready = 0;
        for (const auto& group : layer.resident) {
            ready += std::popcount(group.tokens) * costs.compute_ns_per_pair;
        }
        for (const auto& wave : layer.waves) {
            // Resident and retained work is ready at the start of the transfer stream.
            for (const auto& a : wave.assignments) {
                if (!a.fetch) {
                    ready += std::popcount(a.tokens) * costs.compute_ns_per_pair;
                }
            }
            for (const auto& a : wave.assignments) {
                if (a.fetch) {
                    const double concurrent = (std::min)(ready, transfer);
                    result.hidden_ns += concurrent;
                    ready -= concurrent;
                    ready += std::popcount(a.tokens) * costs.compute_ns_per_pair;
                }
            }
            ready = 0;  // Finish this wave before reusing any of its slots.
        }
    }
    result.transfer_ns = static_cast<double>(result.fetch_bytes) / costs.bandwidth_gb_s;
    result.hidden_ns *= costs.overlap;
    result.total_ns = result.launch_ns + result.compute_ns + (result.transfer_ns - result.hidden_ns);
    if (!std::isfinite(result.total_ns)) {
        return std::nullopt;
    }
    return result;
}

}  // namespace wave_split
