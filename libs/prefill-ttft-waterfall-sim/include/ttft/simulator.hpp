#pragma once

#include "ttft/model.hpp"

#include <span>

namespace ttft {

// Immutable after construction. Valid calls require no heap storage.
class Simulator {
public:
    explicit Simulator(Config config = {});

    [[nodiscard]] const Config& config() const noexcept { return config_; }
    [[nodiscard]] Activity expected_activity(std::uint32_t tokens) const;
    [[nodiscard]] Activity replay_activity(std::span<const ExpertId> routes) const;

    [[nodiscard]] std::uint32_t step_count(Request request, Architecture arch) const;
    [[nodiscard]] Result simulate(Request request, Architecture arch,
                                  std::span<Step> steps = {}) const;
    // Dense trace indexed by [layer][original prompt token][assignment].
    [[nodiscard]] Result replay(Request request, Architecture arch,
                                std::span<const ExpertId> trace,
                                std::span<Step> steps = {}) const;

private:
    [[nodiscard]] Result run(Request request, Architecture arch,
                             std::span<const ExpertId> trace, std::span<Step> steps) const;

    Config config_;
    std::array<double, max_experts> probabilities_{};
};

} // namespace ttft
