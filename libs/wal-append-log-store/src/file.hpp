#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string_view>

namespace wal::detail {

class File {
public:
    enum class Mode { Lock, Read, Create, Update };
    File(const std::filesystem::path& path, Mode mode);
    ~File();
    File(const File&) = delete;
    File& operator=(const File&) = delete;

    std::size_t read(char* dst, std::size_t size);
    void write_all(std::string_view bytes);
    void seek(std::uint64_t offset);
    void truncate(std::uint64_t size);
    void sync();

private:
#ifdef _WIN32
    void* handle_;
#else
    int fd_;
#endif
};

void sync_directory(const std::filesystem::path& dir);

}  // namespace wal::detail
