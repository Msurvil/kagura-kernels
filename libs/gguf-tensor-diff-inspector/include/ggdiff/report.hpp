#pragma once

#include "compare.hpp"

#include <iosfwd>

namespace ggdiff {

void write_json(std::ostream& out, const Report& report);
void write_markdown(std::ostream& out, const Report& report);

} // namespace ggdiff
