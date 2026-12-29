#pragma once

#include "mem_plan/solver.hpp"
#include <string>

namespace mem_plan {

std::string to_json(const Plan& plan);
std::string to_markdown(const Plan& plan);

} // namespace mem_plan
