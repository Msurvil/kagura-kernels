// SPDX-License-Identifier: MIT
#pragma once

#include <tier_cache/cache.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>

namespace workload {

using tier_cache::Key;
inline constexpr std::uint64_t mib = 1u << 20;
inline constexpr std::uint64_t high = (96 * mib + 5) / 10;
inline constexpr std::uint64_t low = (71 * mib + 5) / 10;
inline constexpr unsigned hot_count = 128;
inline constexpr unsigned scan_length = 1024;
inline constexpr unsigned decode_length = 256;
inline constexpr std::uint64_t capacity = hot_count / 2 * (high + low);
inline constexpr unsigned slots = 160; // the byte constraint binds first

struct Request {
    Key key;
    std::uint64_t bytes;
    bool decode;
};

constexpr Request hot(unsigned rank) {
    return {{rank % 16, rank / 16}, rank % 2 ? high : low, true};
}

template<class Cache>
void warm(Cache& cache) {
    for (unsigned pass = 0; pass < 2; ++pass) {
        for (unsigned i = 0; i < hot_count; ++i) {
            const auto item = hot(i);
            if (!cache.access(item.key, item.bytes).resident()) {
                throw std::runtime_error("cannot warm the decode set");
            }
        }
    }
}

inline std::vector<Request> trace(unsigned phases, bool prefill) {
    std::array<double, hot_count> weights{};
    for (unsigned i = 0; i < weights.size(); ++i) {
        weights[i] = 1.0 / std::pow(i + 1.0, 1.05);
    }
    std::mt19937 random(4711);
    std::discrete_distribution<unsigned> zipf(weights.begin(), weights.end());
    std::vector<Request> result;
    result.reserve(phases * (decode_length + (prefill ? scan_length : 0u)));
    for (unsigned phase = 0; phase < phases; ++phase) {
        if (prefill) {
            for (unsigned i = 0; i < scan_length; ++i) {
                const unsigned seq = phase * scan_length + i;
                result.push_back({{16 + seq / 256, seq % 256}, i % 2 ? high : low, false});
            }
        }
        for (unsigned i = 0; i < decode_length; ++i) result.push_back(hot(zipf(random)));
    }
    return result;
}

struct Metrics {
    std::uint64_t hits = 0;
    std::uint64_t decode_hits = 0;
    std::uint64_t decode_requests = 0;
    std::uint64_t missed_bytes = 0;
};

template<class Cache>
Metrics replay(Cache& cache, const std::vector<Request>& requests) {
    Metrics metrics;
    for (const auto& request : requests) {
        const auto result = cache.access(request.key, request.bytes);
        const bool hit = result.status == tier_cache::Status::hit;
        metrics.hits += hit;
        metrics.decode_hits += hit && request.decode;
        metrics.decode_requests += request.decode;
        metrics.missed_bytes += hit ? 0 : request.bytes;
    }
    return metrics;
}

} // namespace workload
