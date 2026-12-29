#pragma once

#include "waterfall/projector.hpp"

#include <string>

namespace waterfall {

std::string to_csv(std::span<const Row> rows);
std::string to_markdown(std::span<const Row> rows);

} // namespace waterfall
