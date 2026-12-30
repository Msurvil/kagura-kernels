#pragma once

#include "traj_packer/quality.hpp"

#include <array>
#include <cstdint>
#include <string>

namespace traj_packer {

struct Audit {
    std::uint32_t context = 0;
    std::uint64_t input_count = 0;
    std::uint64_t accepted_count = 0;
    std::uint64_t accepted_tokens = 0;
    std::uint64_t bin_count = 0;
    std::array<std::uint64_t, reason_names.size()> reject_histogram{};

    [[nodiscard]] std::uint64_t rejected_count() const noexcept;
    [[nodiscard]] double accept_rate_pct() const noexcept;
    [[nodiscard]] double utilization_pct() const noexcept;
    [[nodiscard]] double padding_savings_pct() const noexcept;
    [[nodiscard]] std::string json() const;
    [[nodiscard]] std::string markdown() const;

    bool operator==(const Audit&) const = default;
};

} // namespace traj_packer
