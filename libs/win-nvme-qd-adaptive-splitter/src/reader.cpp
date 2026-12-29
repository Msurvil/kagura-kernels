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

#include "nvme/reader.hpp"

#include <cstring>

namespace nvme {
namespace {
bool valid(ReadCommand cmd, Buffer dest, std::uint64_t size) noexcept {
    return cmd.length && cmd.length <= split_sizes.back() &&
           cmd.offset % sector_bytes == 0 && cmd.length % sector_bytes == 0 &&
           dest.size() == cmd.length && reinterpret_cast<std::uintptr_t>(dest.data()) % sector_bytes == 0 &&
           cmd.offset <= size && cmd.length <= size - cmd.offset;
}
} // namespace

bool MemoryReader::read(ReadCommand cmd, Buffer dest) const noexcept {
    if (!valid(cmd, dest, size())) return false;
    std::memcpy(dest.data(), bytes_.data() + static_cast<std::size_t>(cmd.offset), cmd.length);
    return true;
}

#ifdef _WIN32
FileReader::FileReader(const std::filesystem::path& path) noexcept {
    HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                              FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (file == INVALID_HANDLE_VALUE) return;
    LARGE_INTEGER length{};
    if (!GetFileSizeEx(file, &length) || length.QuadPart < 0) {
        CloseHandle(file);
        return;
    }
    handle_ = file;
    size_ = static_cast<std::uint64_t>(length.QuadPart);
}

FileReader::~FileReader() {
    if (handle_) CloseHandle(handle_);
}

bool FileReader::is_open() const noexcept { return handle_ != nullptr; }

bool FileReader::read(ReadCommand cmd, Buffer dest) const noexcept {
    if (!is_open() || !valid(cmd, dest, size_)) return false;
    // A synchronous handle with an explicit byte position, independent of seek order.
    OVERLAPPED position{};
    position.Offset = static_cast<DWORD>(cmd.offset);
    position.OffsetHigh = static_cast<DWORD>(cmd.offset >> 32);
    DWORD done = 0;
    return ReadFile(handle_, dest.data(), cmd.length, &done, &position) && done == cmd.length;
}
#else
FileReader::FileReader(const std::filesystem::path& path) noexcept {
    const int file = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (file < 0) return;
    struct stat info{};
    if (::fstat(file, &info) != 0 || info.st_size < 0) {
        ::close(file);
        return;
    }
    fd_ = file;
    size_ = static_cast<std::uint64_t>(info.st_size);
}

FileReader::~FileReader() {
    if (is_open()) ::close(fd_);
}

bool FileReader::is_open() const noexcept { return fd_ >= 0; }

bool FileReader::read(ReadCommand cmd, Buffer dest) const noexcept {
    if (!is_open() || !valid(cmd, dest, size_)) return false;
    ssize_t done;
    do {
        done = ::pread(fd_, dest.data(), cmd.length, static_cast<off_t>(cmd.offset));
    } while (done < 0 && errno == EINTR);
    return done == static_cast<ssize_t>(cmd.length);
}
#endif

} // namespace nvme
