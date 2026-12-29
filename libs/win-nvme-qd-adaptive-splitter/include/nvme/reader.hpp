#pragma once

#include "nvme/plan.hpp"

#include <filesystem>

namespace nvme {

class MemoryReader {
public:
    explicit MemoryReader(std::span<const std::byte> bytes) noexcept : bytes_(bytes) {}
    [[nodiscard]] std::uint64_t size() const noexcept { return bytes_.size(); }
    [[nodiscard]] bool read(ReadCommand command, Buffer destination) const noexcept;

private:
    std::span<const std::byte> bytes_;
};

class FileReader {
public:
    explicit FileReader(const std::filesystem::path& path) noexcept;
    ~FileReader();
    FileReader(const FileReader&) = delete;
    FileReader& operator=(const FileReader&) = delete;
    [[nodiscard]] bool is_open() const noexcept;
    [[nodiscard]] std::uint64_t size() const noexcept { return size_; }
    [[nodiscard]] bool read(ReadCommand command, Buffer destination) const noexcept;

private:
#ifdef _WIN32
    void* handle_ = nullptr;
#else
    int fd_ = -1;
#endif
    std::uint64_t size_ = 0;
};

// Synchronous reference execution. The caller supplies a sector-aligned,
// disjoint scratch buffer. A failed device read can leave earlier data copied.
template<class Reader>
[[nodiscard]] bool execute(const ReadPlan& plan, const Reader& reader, Buffer scratch,
                           std::span<const Buffer> outputs) {
    if (!plan.accepts(outputs)) return false;
    if (!plan.command_count()) return true;
    const auto last = *plan.command(plan.command_count() - 1);
    if (last.offset + last.length > reader.size() ||
        reinterpret_cast<std::uintptr_t>(scratch.data()) % sector_bytes != 0 ||
        scratch.size() < plan.max_command_bytes()) return false;

    for (std::uint64_t i = 0; i < plan.command_count(); ++i) {
        const auto cmd = *plan.command(i);
        const auto data = scratch.first(cmd.length);
        if (!reader.read(cmd, data) || !plan.scatter(i, data, outputs)) return false;
    }
    return true;
}

} // namespace nvme
