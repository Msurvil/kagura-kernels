// SPDX-License-Identifier: MIT
#pragma once

#include "hybrid/thread_pool.hpp"

namespace hybrid::detail {

struct Candidate {
    std::uint16_t group;
    std::uint32_t cpu;
    std::uint64_t capacity;
    std::uint64_t frequency;
};

// Zero indicates missing data. Only compare measurements in the same units.
std::vector<Core> classify(std::span<const Candidate> candidates);
int pin_current(const Core& core) noexcept;
bool has_waitpkg() noexcept;
void idle_hint(bool waitpkg) noexcept;

} // namespace hybrid::detail
