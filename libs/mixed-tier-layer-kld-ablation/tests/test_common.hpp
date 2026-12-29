#pragma once

#include "mixed_tier/ablation.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

inline void require(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "test failure: %s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

inline bool close_enough(double lhs, double rhs, double tolerance = 1e-10) {
    return std::abs(lhs - rhs) <= tolerance;
}

inline mixed_tier_layer_kld::AblationTable make_small_table() {
    using namespace mixed_tier_layer_kld;
    std::vector<LayerRecord> layers;
    for (std::size_t layer = 0; layer < 3; ++layer) {
        layers.push_back(LayerRecord{layer,
            {PrecisionOption{"High", Measurement{0.01 + layer * 0.01, 0.001, 0.01, 100 + layer * 10}},
             PrecisionOption{"Mid", Measurement{0.03 + layer * 0.01, 0.003, 0.03, 60 + layer * 10}},
             PrecisionOption{"Low", Measurement{0.08 + layer * 0.01, 0.008, 0.08, 30 + layer * 10}}}});
    }
    return AblationTable{std::move(layers)};
}
