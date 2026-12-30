#pragma once

#include <cstddef>
#include <cstdint>

namespace graph_quant_observer {

enum class ObserverKind : std::uint8_t {
    MinMax,
    Percentile,
    Mse
};

enum class QuantizationMode : std::uint8_t {
    Symmetric,
    Asymmetric
};

struct ObserverConfig {
    ObserverKind kind{ObserverKind::MinMax};
    QuantizationMode mode{QuantizationMode::Symmetric};
    int quant_min{-127};
    int quant_max{127};
    float percentile{0.999F};
    std::size_t reservoir_capacity{4096};
    std::size_t mse_candidates{32};
    std::uint32_t seed{0x9e3779b9U};
};

struct QuantizationParams {
    float scale{1.0F};
    int zero_point{0};
    float min_value{0.0F};
    float max_value{0.0F};
    float mse{0.0F};
    std::uint64_t sample_count{0};
    bool valid{false};
};

}  // namespace graph_quant_observer
