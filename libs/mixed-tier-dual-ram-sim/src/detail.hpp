#pragma once

#include <dualram/router.hpp>

#include <stdexcept>

namespace dualram::detail {

inline std::uint64_t product(std::uint64_t a, std::uint64_t b) {
    if (b && a > std::numeric_limits<std::uint64_t>::max() / b)
        throw std::overflow_error("byte or request count overflow");
    return a * b;
}

inline std::uint64_t sum(std::uint64_t a, std::uint64_t b) {
    if (a > std::numeric_limits<std::uint64_t>::max() - b)
        throw std::overflow_error("byte count overflow");
    return a + b;
}

inline std::size_t length(std::uint64_t count) {
    if (count > std::numeric_limits<std::size_t>::max())
        throw std::length_error("count exceeds addressable memory");
    return static_cast<std::size_t>(count);
}

inline void validate_model(const Model& model) {
    model.topology.validate();
    if (!model.low_bytes || model.low_bytes > model.mid_bytes)
        throw std::invalid_argument("require mid_bytes >= low_bytes > 0");
}

struct Reservation {
    std::uint64_t host;
    std::uint64_t vram;
};

inline Reservation reserve(const Model& model, const LayerConfig& layer) {
    const auto valid = [](Policy p) { return p == Policy::LRU || p == Policy::SLRU; };
    const auto experts = model.topology.num_experts;
    if (!valid(layer.dynamic_policy) || !valid(layer.mid_policy) || !valid(layer.low_policy))
        throw std::invalid_argument("unknown policy");
    if (layer.core_slots > experts || layer.dynamic_slots > experts - layer.core_slots ||
        sum(layer.host.mid, layer.host.low) > experts - layer.core_slots)
        throw std::invalid_argument("slots exceed eligible expert count");
    return {
        sum(product(layer.host.mid, model.mid_bytes), product(layer.host.low, model.low_bytes)),
        sum(product(layer.core_slots, model.mid_bytes), product(layer.dynamic_slots, model.low_bytes))
    };
}

inline Reservation uniform_reservation(const Model& model, const LayerConfig& layer) {
    const auto per_layer = reserve(model, layer);
    const auto n = model.topology.num_layers;
    const Reservation total{product(per_layer.host, n), product(per_layer.vram, n)};
    if (total.host > model.host_budget_bytes || total.vram > model.vram_budget_bytes)
        throw std::invalid_argument("total host or VRAM budget exceeded");
    return total;
}

} // namespace dualram::detail
