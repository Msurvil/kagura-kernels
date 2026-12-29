#pragma once

#include "ttft/model.hpp"

#include <iosfwd>
#include <span>
#include <string_view>

namespace ttft {

enum class Format { markdown, csv };

[[nodiscard]] std::string_view name(Architecture arch);
void write_report(std::ostream& out, std::span<const Result> rows,
                  Format format = Format::markdown);

} // namespace ttft
