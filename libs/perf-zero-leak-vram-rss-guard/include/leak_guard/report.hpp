#pragma once

#include "leak_guard/guard.hpp"

#include <string>

namespace leak_guard {

std::string to_json(const Report& report);
std::string to_markdown(const Report& report);

} // namespace leak_guard
