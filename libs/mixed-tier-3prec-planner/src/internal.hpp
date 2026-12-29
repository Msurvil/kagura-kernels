#pragma once

#include "moe/planner.hpp"

namespace moe::detail {

struct Layout {
    std::size_t count;
    Bytes reserve;
    Bytes fast;
    Bytes host;
};

struct Item {
    double probability;
    double sensitivity;
    double loss(const PrecisionSpec& spec) const {
        return probability * (sensitivity * spec.distortion);
    }
};

constexpr std::size_t index(Precision precision) {
    return static_cast<std::size_t>(precision);
}

void check_lambda(double lambda);
Layout inspect(const Problem&);
void check_capacity(Bytes fast, Bytes host, Bytes smallest, std::size_t count);
double layer_mass(const Layer&);
std::vector<Item> flatten(const Problem&, const Layout&);

} // namespace moe::detail
