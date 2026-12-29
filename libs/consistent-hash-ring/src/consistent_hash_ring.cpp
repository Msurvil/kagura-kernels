// SPDX-License-Identifier: MIT
#include "consistent_hash_ring.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace consistent_hash {
namespace {

void sort_unique_ids(std::vector<NodeId>& ids) {
    std::sort(ids.begin(), ids.end());
    if (std::adjacent_find(ids.begin(), ids.end()) != ids.end()) {
        throw std::invalid_argument("duplicate node ID");
    }
}

bool is_prime(std::uint32_t n) noexcept {
    if (n <= 2) {
        return n == 2;
    }
    if (n % 2 == 0) {
        return false;
    }
    for (std::uint32_t d = 3; d <= n / d; d += 2) {
        if (n % d == 0) {
            return false;
        }
    }
    return true;
}

} // namespace

ConsistentHashRing::ConsistentHashRing(std::span<const Node> nodes,
                                       std::uint32_t replicas_per_weight)
    : nodes_(nodes.begin(), nodes.end()) {
    if (replicas_per_weight == 0) {
        throw std::invalid_argument("replicas per weight must be positive");
    }
    std::vector<NodeId> ids;
    ids.reserve(nodes.size());
    std::size_t count = 0;
    for (const auto& node : nodes) {
        if (node.weight == 0) {
            throw std::invalid_argument("node weight must be positive");
        }
        ids.push_back(node.id);
        const auto replicas = std::uint64_t{replicas_per_weight} * node.weight;
        if (replicas > std::numeric_limits<std::uint32_t>::max() ||
            replicas > points_.max_size() - count) {
            throw std::length_error("too many virtual nodes");
        }
        count += static_cast<std::size_t>(replicas);
    }
    sort_unique_ids(ids);

    points_.reserve(count);
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        const auto base = std::uint64_t{nodes[i].id} << 32;
        const auto replicas = nodes[i].weight * replicas_per_weight;
        for (std::uint32_t r = 0; r < replicas; ++r) {
            points_.push_back({detail::mix(base | r), i});
        }
    }
    std::sort(points_.begin(), points_.end(), [](const Point& a, const Point& b) {
        return a.position < b.position;
    });
}

std::size_t ConsistentHashRing::successor(std::uint64_t prefix_hash) const noexcept {
    const auto it = std::lower_bound(points_.begin(), points_.end(), prefix_hash,
        [](const Point& point, std::uint64_t key) { return point.position < key; });
    return it == points_.end() ? 0 : static_cast<std::size_t>(it - points_.begin());
}

std::optional<NodeId> ConsistentHashRing::route(std::uint64_t prefix_hash) const noexcept {
    if (points_.empty()) {
        return std::nullopt;
    }
    return nodes_[points_[successor(prefix_hash)].node].id;
}

std::vector<NodeId> ConsistentHashRing::route_top_k(std::uint64_t prefix_hash,
                                                    std::size_t k) const {
    k = std::min(k, nodes_.size());
    std::vector<NodeId> result;
    if (k == 0) {
        return result;
    }
    result.reserve(k);
    std::vector<bool> seen(nodes_.size());
    auto pos = successor(prefix_hash);
    while (result.size() < k) {
        const auto node = points_[pos].node;
        if (!seen[node]) {
            seen[node] = true;
            result.push_back(nodes_[node].id);
        }
        if (++pos == points_.size()) {
            pos = 0;
        }
    }
    return result;
}

std::optional<NodeId> ConsistentHashRing::route_bounded(
    std::uint64_t prefix_hash, std::span<const std::uint32_t> active_loads,
    double cap_factor, std::span<const std::uint32_t> limits) const {
    if (active_loads.size() != nodes_.size() ||
        (!limits.empty() && limits.size() != nodes_.size())) {
        throw std::invalid_argument("expected one load and optional limit per node");
    }
    if (!std::isfinite(cap_factor) || cap_factor < 1.0) {
        throw std::invalid_argument("cap factor must be finite and at least one");
    }
    const auto limit = [limits](std::size_t i) {
        return limits.empty() ? std::numeric_limits<std::uint32_t>::max() : limits[i];
    };

    // Unique 32-bit IDs bound both sums, including the incoming unit, to 64 bits.
    std::uint64_t projected = 1;
    std::uint64_t weight = 0;
    bool room = false;
    for (std::size_t i = 0; i < nodes_.size(); ++i) {
        if (limit(i) != 0) {
            projected += active_loads[i];
            weight += nodes_[i].weight;
            room |= active_loads[i] < limit(i);
        }
    }
    if (!room) {
        return std::nullopt;
    }

    auto pos = successor(prefix_hash);
    for (std::size_t left = points_.size(); left > 0; --left) {
        const auto i = points_[pos].node;
        if (active_loads[i] < limit(i)) {
            // load < ceil(factor * share) iff load / share < factor. Compare
            // ratios so a rounded-up product (e.g. 1.1 * 200) cannot add a slot.
            const double used = active_loads[i] * static_cast<double>(weight);
            const double share = nodes_[i].weight * static_cast<double>(projected);
            if (used / share < cap_factor) {
                return nodes_[i].id;
            }
        }
        if (++pos == points_.size()) {
            pos = 0;
        }
    }
    return std::nullopt;
}

MaglevRouter::MaglevRouter(std::span<const NodeId> ids, std::uint32_t table_size) {
    if (!is_prime(table_size) || ids.size() > table_size) {
        throw std::invalid_argument("table size must be prime and fit all nodes");
    }
    if (ids.empty()) {
        return;
    }
    std::vector<NodeId> sorted(ids.begin(), ids.end());
    sort_unique_ids(sorted);

    struct Permutation {
        NodeId id;
        std::uint32_t next;
        std::uint32_t stride;
    };
    std::vector<Permutation> order;
    order.reserve(ids.size());
    for (const auto id : sorted) {
        const auto seed = std::uint64_t{id} << 1;
        const auto offset = static_cast<std::uint32_t>(detail::mix(seed) % table_size);
        const auto stride = static_cast<std::uint32_t>(detail::mix(seed + 1) % (table_size - 1)) + 1;
        order.push_back({id, offset, stride});
    }

    table_.resize(table_size);
    std::vector<bool> occupied(table_size);
    std::size_t filled = 0;
    while (filled < table_size) {
        for (auto& p : order) {
            // Every nonzero stride is coprime to M. Advance lazily to the first
            // free slot instead of materializing a permutation per worker.
            while (occupied[p.next]) {
                const auto next = std::uint64_t{p.next} + p.stride;
                p.next = static_cast<std::uint32_t>(next < table_size ? next : next - table_size);
            }
            table_[p.next] = p.id;
            occupied[p.next] = true;
            if (++filled == table_size) {
                break;
            }
        }
    }
}

} // namespace consistent_hash
