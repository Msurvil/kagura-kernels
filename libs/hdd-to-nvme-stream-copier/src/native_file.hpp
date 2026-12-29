#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>

namespace streamcopy::detail {

namespace fs = std::filesystem;

struct Identity {
    std::uint64_t size, volume, index, modified, changed;
    bool operator==(const Identity&) const = default;
};

enum class Mode { read, create, resume };

class File {
public:
    File(const fs::path& path, Mode mode);
    ~File();
    File(const File&) = delete;
    File& operator=(const File&) = delete;

    Identity identity() const;
    std::size_t read(std::span<std::byte> data);
    std::size_t write(std::span<const std::byte> data);
    void seek(std::uint64_t position);
    void truncate(std::uint64_t size);
    void sync();
    void close();

private:
#ifdef _WIN32
    void* handle_ = nullptr;
#else
    int handle_ = -1;
#endif
};

void replace(const fs::path& from, const fs::path& to, const fs::path& directory);
void sync_directory(const fs::path& path);

} // namespace streamcopy::detail
