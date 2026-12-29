#pragma once

#include "qhess/sensitivity.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace qhess {

struct Expert {
    std::uint32_t layer;
    std::uint32_t expert_id;
    Sensitivity sensitivity;
};

struct Layer {
    std::uint32_t layer;
    Sensitivity sensitivity;
};

// Own a snapshot ranked by decreasing baseline error and then increasing IDs.
class AllocationTable {
public:
    explicit AllocationTable(std::span<const Expert> experts);
    [[nodiscard]] std::span<const Expert> experts() const noexcept { return experts_; }
    [[nodiscard]] std::span<const Layer> layers() const noexcept { return layers_; }

    // Both formats contain the same ranked expert rows.
    [[nodiscard]] std::string json() const;
    [[nodiscard]] std::string csv() const;

private:
    std::vector<Expert> experts_;
    std::vector<Layer> layers_;
};

} // namespace qhess
