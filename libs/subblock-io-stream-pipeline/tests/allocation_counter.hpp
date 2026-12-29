// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>

namespace allocation_counter {
void start() noexcept;
std::size_t stop() noexcept;
} // namespace allocation_counter
