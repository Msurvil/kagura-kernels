#pragma once

#include "safe_io/slot_table.hpp"

#include <filesystem>

namespace safe_io {

// Opens the file when the backend is attached. IOCP uses one drain thread.
// POSIX uses the requested number of pread workers.
std::unique_ptr<Backend> make_file_backend(const std::filesystem::path& path,
                                           std::size_t workers = 2);

} // namespace safe_io
