#pragma once

#include "ppl_gate/gate.hpp"

#include <filesystem>
#include <string_view>

namespace ppl_gate {

[[nodiscard]] std::string to_json(const Report& report);
[[nodiscard]] Report from_json(std::string_view json);
void save_json(const Report& report, const std::filesystem::path& path);
[[nodiscard]] Report load_json(const std::filesystem::path& path);

// The first report serves as the baseline. All reports must share the same suite and tokens.
[[nodiscard]] std::string comparison_markdown(std::span<const Report> reports);

}  // namespace ppl_gate
