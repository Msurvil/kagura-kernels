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
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "storage.hpp"

#include <system_error>
#include <utility>

namespace trs::detail {
namespace fs = std::filesystem;

#ifdef _WIN32
namespace {

[[noreturn]] void fail(const char* operation, DWORD error = GetLastError()) {
    throw std::system_error(static_cast<int>(error), std::system_category(), operation);
}

struct File {
    HANDLE handle;
    explicit File(HANDLE h) : handle(h) {}
    File(const File&) = delete;
    File& operator=(const File&) = delete;
    ~File() {
        if (handle != INVALID_HANDLE_VALUE) {
            CloseHandle(handle);
        }
    }
    void finish() {
        if (!CloseHandle(std::exchange(handle, INVALID_HANDLE_VALUE))) {
            fail("close checkpoint");
        }
    }
};

} // namespace

ReadStatus read_file(const fs::path& path, std::span<std::byte> buffer) {
    File file(CreateFileW(path.c_str(), GENERIC_READ,
                          FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                          nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr));
    if (file.handle == INVALID_HANDLE_VALUE) {
        const DWORD error = GetLastError();
        if (error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND) {
            return ReadStatus::Missing;
        }
        fail("open checkpoint", error);
    }
    LARGE_INTEGER size{};
    if (!GetFileSizeEx(file.handle, &size)) {
        fail("get checkpoint size");
    }
    if (size.QuadPart != static_cast<LONGLONG>(buffer.size())) {
        return ReadStatus::WrongSize;
    }
    DWORD received = 0;
    if (!ReadFile(file.handle, buffer.data(), static_cast<DWORD>(buffer.size()), &received, nullptr)) {
        fail("read checkpoint");
    }
    return received == buffer.size() ? ReadStatus::Complete : ReadStatus::WrongSize;
}

void publish(const fs::path& temporary, const fs::path& destination,
             const fs::path&, std::span<const std::byte> bytes) {
    File file(CreateFileW(temporary.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                          FILE_ATTRIBUTE_NORMAL, nullptr));
    if (file.handle == INVALID_HANDLE_VALUE) {
        fail("create temporary checkpoint");
    }
    DWORD written = 0;
    if (!WriteFile(file.handle, bytes.data(), static_cast<DWORD>(bytes.size()), &written, nullptr)) {
        fail("write checkpoint");
    }
    if (written != bytes.size()) {
        fail("short checkpoint write", ERROR_WRITE_FAULT);
    }
    if (!FlushFileBuffers(file.handle)) {
        fail("flush checkpoint");
    }
    file.finish();
    if (!MoveFileExW(temporary.c_str(), destination.c_str(),
                     MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        fail("publish checkpoint");
    }
}

#else

namespace {

[[noreturn]] void fail(const char* operation) {
    throw std::system_error(errno, std::generic_category(), operation);
}

struct File {
    int fd;
    explicit File(int descriptor) : fd(descriptor) {}
    File(const File&) = delete;
    File& operator=(const File&) = delete;
    ~File() {
        if (fd >= 0) {
            ::close(fd);
        }
    }
    void flush_and_close() {
        while (::fsync(fd) != 0) {
            if (errno != EINTR) {
                fail("sync checkpoint");
            }
        }
        if (::close(std::exchange(fd, -1)) != 0) {
            fail("close checkpoint");
        }
    }
};

} // namespace

ReadStatus read_file(const fs::path& path, std::span<std::byte> buffer) {
    File file(::open(path.c_str(), O_RDONLY | O_CLOEXEC));
    if (file.fd < 0) {
        if (errno == ENOENT) {
            return ReadStatus::Missing;
        }
        fail("open checkpoint");
    }
    struct stat info{};
    if (::fstat(file.fd, &info) != 0) {
        fail("get checkpoint size");
    }
    if (!S_ISREG(info.st_mode)) {
        throw std::system_error(std::make_error_code(std::errc::invalid_argument),
                                "checkpoint is not a regular file");
    }
    if (info.st_size != static_cast<off_t>(buffer.size())) {
        return ReadStatus::WrongSize;
    }
    while (!buffer.empty()) {
        const auto count = ::read(file.fd, buffer.data(), buffer.size());
        if (count < 0) {
            if (errno == EINTR) {
                continue;
            }
            fail("read checkpoint");
        }
        if (count == 0) {
            return ReadStatus::WrongSize;
        }
        buffer = buffer.subspan(static_cast<std::size_t>(count));
    }
    return ReadStatus::Complete;
}

void publish(const fs::path& temporary, const fs::path& destination,
             const fs::path& directory, std::span<const std::byte> bytes) {
    File file(::open(temporary.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | O_NOFOLLOW, 0600));
    if (file.fd < 0) {
        fail("create temporary checkpoint");
    }
    while (!bytes.empty()) {
        const auto count = ::write(file.fd, bytes.data(), bytes.size());
        if (count < 0) {
            if (errno == EINTR) {
                continue;
            }
            fail("write checkpoint");
        }
        if (count == 0) {
            throw std::system_error(std::make_error_code(std::errc::io_error), "short checkpoint write");
        }
        bytes = bytes.subspan(static_cast<std::size_t>(count));
    }
    file.flush_and_close();
    if (::rename(temporary.c_str(), destination.c_str()) != 0) {
        fail("publish checkpoint");
    }
    // The name change has its own durability barrier.
    File parent(::open(directory.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
    if (parent.fd < 0) {
        fail("open checkpoint directory");
    }
    parent.flush_and_close();
}

#endif

} // namespace trs::detail
