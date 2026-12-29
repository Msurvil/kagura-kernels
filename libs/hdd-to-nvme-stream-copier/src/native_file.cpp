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
#include <cstdio>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "native_file.hpp"

#include <algorithm>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace streamcopy::detail {
namespace {
[[noreturn]] void fail(const char* operation) {
#ifdef _WIN32
    throw std::system_error(static_cast<int>(GetLastError()), std::system_category(), operation);
#else
    throw std::system_error(errno, std::generic_category(), operation);
#endif
}

#ifdef _WIN32
std::uint64_t combine(DWORD high, DWORD low) {
    return (std::uint64_t{high} << 32) | low;
}

BY_HANDLE_FILE_INFORMATION info(HANDLE handle) {
    BY_HANDLE_FILE_INFORMATION result{};
    if (!GetFileInformationByHandle(handle, &result)) fail("GetFileInformationByHandle");
    return result;
}
#else
struct stat info(int fd) {
    struct stat result{};
    if (::fstat(fd, &result) != 0) fail("fstat");
    return result;
}

std::uint64_t stamp(timespec time) {
    return static_cast<std::uint64_t>(time.tv_sec) * 1000000000u +
           static_cast<std::uint64_t>(time.tv_nsec);
}

void flush(int fd) {
    while (::fsync(fd) != 0) {
        if (errno != EINTR) fail("fsync");
    }
}
#endif
} // namespace

#ifdef _WIN32

File::File(const fs::path& path, Mode mode) {
    const bool input = mode == Mode::read;
    const DWORD flags = FILE_FLAG_SEQUENTIAL_SCAN | (input ? 0 : FILE_FLAG_OPEN_REPARSE_POINT);
    handle_ = CreateFileW(path.c_str(), input ? GENERIC_READ : GENERIC_READ | GENERIC_WRITE,
                          input ? FILE_SHARE_READ : 0, nullptr,
                          mode == Mode::create ? CREATE_NEW : OPEN_EXISTING, flags, nullptr);
    if (handle_ == INVALID_HANDLE_VALUE) fail("CreateFileW");
    try {
        const auto status = info(handle_);
        if (GetFileType(handle_) != FILE_TYPE_DISK ||
            (status.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) ||
            (!input && ((status.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) ||
                        status.nNumberOfLinks != 1))) {
            throw std::runtime_error("expected regular file with private staging path");
        }
    } catch (...) {
        CloseHandle(handle_);
        throw;
    }
}

File::~File() {
    if (handle_) CloseHandle(handle_);
}

Identity File::identity() const {
    const auto s = info(handle_);
    return {combine(s.nFileSizeHigh, s.nFileSizeLow), s.dwVolumeSerialNumber,
            combine(s.nFileIndexHigh, s.nFileIndexLow),
            combine(s.ftLastWriteTime.dwHighDateTime, s.ftLastWriteTime.dwLowDateTime),
            combine(s.ftCreationTime.dwHighDateTime, s.ftCreationTime.dwLowDateTime)};
}

std::size_t File::read(std::span<std::byte> data) {
    DWORD n = 0;
    if (!ReadFile(handle_, data.data(), static_cast<DWORD>(data.size()), &n, nullptr))
        fail("ReadFile");
    return n;
}

std::size_t File::write(std::span<const std::byte> data) {
    DWORD n = 0;
    if (!WriteFile(handle_, data.data(), static_cast<DWORD>(data.size()), &n, nullptr))
        fail("WriteFile");
    return n;
}

void File::seek(std::uint64_t position) {
    LARGE_INTEGER distance{};
    distance.QuadPart = static_cast<LONGLONG>(position);
    if (!SetFilePointerEx(handle_, distance, nullptr, FILE_BEGIN)) fail("SetFilePointerEx");
}

void File::truncate(std::uint64_t size) {
    seek(size);
    if (!SetEndOfFile(handle_)) fail("SetEndOfFile");
}

void File::sync() {
    if (!FlushFileBuffers(handle_)) fail("FlushFileBuffers");
}

void File::close() {
    if (handle_ && !CloseHandle(std::exchange(handle_, nullptr))) fail("CloseHandle");
}

void replace(const fs::path& from, const fs::path& to, const fs::path&) {
    if (!MoveFileExW(from.c_str(), to.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
        fail("MoveFileExW");
}

void sync_directory(const fs::path&) {
    // Same-volume moves request write-through at the point of replacement.
}

#else

File::File(const fs::path& path, Mode mode) {
    const bool input = mode == Mode::read;
    int flags = O_CLOEXEC | O_NONBLOCK | (input ? O_RDONLY : O_RDWR | O_NOFOLLOW);
    if (mode == Mode::create) flags |= O_EXCL | O_CREAT;
    do {
        handle_ = ::open(path.c_str(), flags, 0666);
    } while (handle_ < 0 && errno == EINTR);
    if (handle_ < 0) fail("open");
    try {
        const auto status = info(handle_);
        if (!S_ISREG(status.st_mode) || (!input && status.st_nlink != 1))
            throw std::runtime_error("expected regular file with private staging path");
        if (!input && ::flock(handle_, LOCK_EX | LOCK_NB) != 0) fail("lock staging file");
        (void)::posix_fadvise(handle_, 0, 0, POSIX_FADV_SEQUENTIAL);
    } catch (...) {
        ::close(handle_);
        throw;
    }
}

File::~File() {
    if (handle_ >= 0) ::close(handle_);
}

Identity File::identity() const {
    const auto s = info(handle_);
    return {static_cast<std::uint64_t>(s.st_size), s.st_dev, s.st_ino,
            stamp(s.st_mtim), stamp(s.st_ctim)};
}

std::size_t File::read(std::span<std::byte> data) {
    ssize_t n;
    do {
        n = ::read(handle_, data.data(), data.size());
    } while (n < 0 && errno == EINTR);
    if (n < 0) fail("read");
    return static_cast<std::size_t>(n);
}

std::size_t File::write(std::span<const std::byte> data) {
    ssize_t n;
    do {
        n = ::write(handle_, data.data(), data.size());
    } while (n < 0 && errno == EINTR);
    if (n < 0) fail("write");
    return static_cast<std::size_t>(n);
}

void File::seek(std::uint64_t position) {
    if (::lseek(handle_, static_cast<off_t>(position), SEEK_SET) < 0) fail("lseek");
}

void File::truncate(std::uint64_t size) {
    if (::ftruncate(handle_, static_cast<off_t>(size)) != 0) fail("ftruncate");
    seek(size);
}

void File::sync() { flush(handle_); }

void File::close() {
    if (handle_ >= 0 && ::close(std::exchange(handle_, -1)) != 0) fail("close");
}

void sync_directory(const fs::path& path) {
    const int fd = ::open(path.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd < 0) fail("open directory");
    try {
        flush(fd);
    } catch (...) {
        ::close(fd);
        throw;
    }
    if (::close(fd) != 0) fail("close directory");
}

void replace(const fs::path& from, const fs::path& to, const fs::path& directory) {
    if (::rename(from.c_str(), to.c_str()) != 0) fail("rename");
    sync_directory(directory);
}

#endif
} // namespace streamcopy::detail
