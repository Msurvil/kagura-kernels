#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "ngram/block_file.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <system_error>

namespace ngram {

void BlockFile::read(std::uint64_t offset, std::span<Byte> destination) const {
    if (offset % sector_bytes || destination.empty() || destination.size() % sector_bytes ||
        reinterpret_cast<std::uintptr_t>(destination.data()) % sector_bytes) {
        throw std::invalid_argument("expected sector-aligned offset, length and buffer");
    }
    const auto size = size_bytes();
    if (offset > size || destination.size() > size - offset) {
        throw std::out_of_range("read outside file");
    }
    read_blocks(offset, destination);
}

void MemoryBlockFile::read_blocks(std::uint64_t offset, std::span<Byte> destination) const {
    std::memcpy(destination.data(), data_.data() + offset, destination.size());
}

DiskBlockFile::DiskBlockFile(const std::filesystem::path& path, IoMode mode) {
#ifdef _WIN32
    const DWORD flags = mode == IoMode::direct ? FILE_FLAG_NO_BUFFERING : FILE_ATTRIBUTE_NORMAL;
    handle_ = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                          OPEN_EXISTING, flags, nullptr);
    if (handle_ == INVALID_HANDLE_VALUE) {
        throw std::system_error(static_cast<int>(GetLastError()), std::system_category(),
                                "open tensor");
    }
    LARGE_INTEGER size{};
    if (!GetFileSizeEx(handle_, &size)) {
        const auto error = GetLastError();
        CloseHandle(handle_);
        throw std::system_error(static_cast<int>(error), std::system_category(), "size tensor");
    }
    size_ = static_cast<std::uint64_t>(size.QuadPart);
#else
    int flags = O_RDONLY | O_CLOEXEC;
    if (mode == IoMode::direct) {
#ifdef O_DIRECT
        flags |= O_DIRECT;
#else
        throw std::system_error(std::make_error_code(std::errc::operation_not_supported),
                                "direct I/O");
#endif
    }
    handle_ = ::open(path.c_str(), flags);
    if (handle_ < 0) {
        throw std::system_error(errno, std::generic_category(), "open tensor");
    }
    struct stat info{};
    if (::fstat(handle_, &info) != 0) {
        const int error = errno;
        ::close(handle_);
        throw std::system_error(error, std::generic_category(), "size tensor");
    }
    size_ = static_cast<std::uint64_t>(info.st_size);
#endif
}

DiskBlockFile::~DiskBlockFile() {
#ifdef _WIN32
    CloseHandle(handle_);
#else
    ::close(handle_);
#endif
}

void DiskBlockFile::read_blocks(std::uint64_t offset, std::span<Byte> destination) const {
    // Bound each system call below both platforms' transfer length limits.
    constexpr std::size_t chunk_limit = 1u << 30;
    while (!destination.empty()) {
        const auto count = std::min(chunk_limit, destination.size());
#ifdef _WIN32
        OVERLAPPED position{};
        position.Offset = static_cast<DWORD>(offset);
        position.OffsetHigh = static_cast<DWORD>(offset >> 32);
        DWORD received = 0;
        if (!ReadFile(handle_, destination.data(), static_cast<DWORD>(count), &received,
                      &position)) {
            throw std::system_error(static_cast<int>(GetLastError()), std::system_category(),
                                    "read tensor");
        }
#else
        ssize_t received;
        do {
            received = ::pread(handle_, destination.data(), count, static_cast<off_t>(offset));
        } while (received < 0 && errno == EINTR);
        if (received < 0) {
            throw std::system_error(errno, std::generic_category(), "read tensor");
        }
#endif
        if (static_cast<std::size_t>(received) != count) {
            throw std::runtime_error("short tensor read");
        }
        destination = destination.subspan(count);
        offset += count;
    }
}

} // namespace ngram
