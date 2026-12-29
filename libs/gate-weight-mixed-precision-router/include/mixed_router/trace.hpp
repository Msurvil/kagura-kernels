#pragma once

#include "mixed_router/router.hpp"

#include <filesystem>
#include <vector>

namespace mixed_router {

struct TraceShape {
    std::uint32_t rounds = 64;
    std::uint32_t layers = 40;
    std::uint32_t tokens = 4;
    std::uint32_t top_k = 8;
    std::uint32_t experts = 64; // Per layer.

    bool operator==(const TraceShape&) const = default;
};

struct Trace {
    TraceShape shape;
    std::vector<float> layer_sensitivity;
    std::vector<std::uint32_t> expert_ids; // [round][layer][token][slot]
    std::vector<float> gate_weights;

    void validate() const;
    [[nodiscard]] LayerView layer(std::size_t round, std::size_t layer_index) const;
    bool operator==(const Trace&) const = default;
};

struct SyntheticConfig {
    TraceShape shape;
    std::uint64_t seed = 42;
    double zipf_exponent = 1.1;
    double correlation = 0.6; // Probability of keeping last round's ordered top-k IDs.
};

[[nodiscard]] Trace make_synthetic_trace(const SyntheticConfig& config = {});
[[nodiscard]] Trace load_binary_trace(const std::filesystem::path& path);
void save_binary_trace(const Trace& trace, const std::filesystem::path& path);

} // namespace mixed_router
