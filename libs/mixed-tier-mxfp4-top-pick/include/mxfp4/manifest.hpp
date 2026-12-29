#pragma once

#include "mxfp4/selector.hpp"

#include <string>
#include <string_view>
#include <vector>

namespace mxfp4 {

// A sparse manifest lists the MXFP4 upgrades. All absent keys stay compact.
enum class Format { json, csv };

[[nodiscard]] std::string export_manifest(std::span<const ExpertKey> promoted, Format format);
[[nodiscard]] std::vector<ExpertKey> import_manifest(std::string_view text, Format format);

} // namespace mxfp4
