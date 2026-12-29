// SPDX-License-Identifier: MIT
#pragma once

#include <filesystem>
#include <string_view>

namespace telemetry::detail {

void require_distinct(const std::filesystem::path& output, const std::filesystem::path& other);

// Publish by a same-filesystem rename so that readers see complete files.
void publish(const std::filesystem::path& path, std::string_view text);

} // namespace telemetry::detail
