#pragma once

namespace nvme {

enum class Priority { foreground, background };

#ifdef _WIN32
using FileHandle = void*;
#else
using FileHandle = int;
#endif

enum class HintResult { applied, unsupported, invalid_handle, failed };

// The caller retains ownership. A hint is independent of software admission.
[[nodiscard]] HintResult set_file_priority(FileHandle handle, Priority priority) noexcept;

} // namespace nvme
