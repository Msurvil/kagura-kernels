#include "file.hpp"
#include "wal/wal.hpp"

#include <algorithm>
#include <limits>
#include <system_error>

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
#include <sys/file.h>
#include <unistd.h>
#endif

namespace wal::detail {
namespace {

[[noreturn]] void fail(const char* operation, int error, ErrorCode code = ErrorCode::Io) {
    throw Error(code, std::string(operation) + ": " + std::system_category().message(error));
}

#ifdef _WIN32
[[noreturn]] void windows_error(const char* operation) {
    fail(operation, static_cast<int>(GetLastError()));
}
#else
void flush_fd(int fd) {
    while (::fsync(fd) != 0) {
        if (errno != EINTR) {
            fail("fsync", errno);
        }
    }
}
#endif

}  // namespace

#ifdef _WIN32

File::File(const std::filesystem::path& path, Mode mode) {
    const DWORD access = mode == Mode::Read ? GENERIC_READ : GENERIC_READ | GENERIC_WRITE;
    const DWORD share = mode == Mode::Lock ? 0 :
                        mode == Mode::Read ? FILE_SHARE_READ | FILE_SHARE_WRITE : FILE_SHARE_READ;
    const DWORD disposition = mode == Mode::Lock ? OPEN_ALWAYS :
                              mode == Mode::Create ? CREATE_NEW : OPEN_EXISTING;
    handle_ = CreateFileW(path.c_str(), access, share, nullptr, disposition,
                          FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle_ == INVALID_HANDLE_VALUE) {
        const auto error = GetLastError();
        const bool busy = mode == Mode::Lock && error == ERROR_SHARING_VIOLATION;
        fail("CreateFileW", static_cast<int>(error), busy ? ErrorCode::Locked : ErrorCode::Io);
    }
}

File::~File() { CloseHandle(handle_); }

std::size_t File::read(char* dst, std::size_t size) {
    DWORD count;
    const auto request = static_cast<DWORD>(std::min<std::size_t>(size, MAXDWORD));
    if (!ReadFile(handle_, dst, request, &count, nullptr)) {
        windows_error("ReadFile");
    }
    return count;
}

void File::write_all(std::string_view bytes) {
    while (!bytes.empty()) {
        DWORD count;
        const auto request = static_cast<DWORD>(std::min<std::size_t>(bytes.size(), 1u << 30));
        if (!WriteFile(handle_, bytes.data(), request, &count, nullptr)) {
            windows_error("WriteFile");
        }
        if (count == 0) {
            throw Error(ErrorCode::Io, "WriteFile made no progress");
        }
        bytes.remove_prefix(count);
    }
}

void File::seek(std::uint64_t offset) {
    LARGE_INTEGER position;
    position.QuadPart = static_cast<LONGLONG>(offset);
    if (!SetFilePointerEx(handle_, position, nullptr, FILE_BEGIN)) {
        windows_error("SetFilePointerEx");
    }
}

void File::truncate(std::uint64_t size) {
    seek(size);
    if (!SetEndOfFile(handle_)) {
        windows_error("SetEndOfFile");
    }
}

void File::sync() {
    if (!FlushFileBuffers(handle_)) {
        windows_error("FlushFileBuffers");
    }
}

// Win32 has no portable directory fsync. FlushFileBuffers covers file data.
void sync_directory(const std::filesystem::path&) {}

#else

File::File(const std::filesystem::path& path, Mode mode) {
    int flags = O_CLOEXEC | O_NOFOLLOW;
    switch (mode) {
    case Mode::Lock:   flags |= O_CREAT | O_RDWR; break;
    case Mode::Read:   flags |= O_RDONLY; break;
    case Mode::Create: flags |= O_CREAT | O_EXCL | O_RDWR; break;
    case Mode::Update: flags |= O_RDWR; break;
    }
    do {
        fd_ = ::open(path.c_str(), flags, 0600);
    } while (fd_ == -1 && errno == EINTR);
    if (fd_ == -1) {
        fail("open", errno);
    }
    if (mode == Mode::Lock) {
        while (::flock(fd_, LOCK_EX | LOCK_NB) != 0) {
            const int error = errno;
            if (error == EINTR) {
                continue;
            }
            ::close(fd_);
            fail("flock", error, error == EWOULDBLOCK ? ErrorCode::Locked : ErrorCode::Io);
        }
    }
}

File::~File() { ::close(fd_); }

std::size_t File::read(char* dst, std::size_t size) {
    ssize_t count;
    do {
        count = ::read(fd_, dst, size);
    } while (count == -1 && errno == EINTR);
    if (count == -1) {
        fail("read", errno);
    }
    return static_cast<std::size_t>(count);
}

void File::write_all(std::string_view bytes) {
    while (!bytes.empty()) {
        const auto count = ::write(fd_, bytes.data(), std::min<std::size_t>(bytes.size(), 1u << 30));
        if (count == -1 && errno == EINTR) {
            continue;
        }
        if (count <= 0) {
            fail("write", count == 0 ? EIO : errno);
        }
        bytes.remove_prefix(static_cast<std::size_t>(count));
    }
}

void File::seek(std::uint64_t offset) {
    if (offset > static_cast<std::uint64_t>(std::numeric_limits<off_t>::max())) {
        fail("lseek", EOVERFLOW);
    }
    if (::lseek(fd_, static_cast<off_t>(offset), SEEK_SET) == -1) {
        fail("lseek", errno);
    }
}

void File::truncate(std::uint64_t size) {
    seek(size);
    while (::ftruncate(fd_, static_cast<off_t>(size)) != 0) {
        if (errno != EINTR) {
            fail("ftruncate", errno);
        }
    }
}

void File::sync() { flush_fd(fd_); }

void sync_directory(const std::filesystem::path& dir) {
    const int fd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd == -1) {
        fail("open directory", errno);
    }
    try {
        flush_fd(fd);
    } catch (...) {
        ::close(fd);
        throw;
    }
    ::close(fd);
}

#endif
}  // namespace wal::detail
