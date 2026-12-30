#pragma once

#include <cstddef>
#include <filesystem>
#include <span>

namespace trs::detail {

enum class ReadStatus { Missing, WrongSize, Complete };

ReadStatus read_file(const std::filesystem::path& path, std::span<std::byte> buffer);
void publish(const std::filesystem::path& temporary, const std::filesystem::path& destination,
             const std::filesystem::path& directory, std::span<const std::byte> bytes);

} // namespace trs::detail
