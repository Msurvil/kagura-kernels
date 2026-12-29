// SPDX-License-Identifier: MIT
#pragma once

#include <nvme/reader.hpp>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <system_error>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace support {

inline constexpr std::size_t KiB = 1024;
inline constexpr std::size_t MiB = KiB * KiB;

// Derive every word from its absolute address. Reordered or duplicated
// chunks cannot pass by copying a repeating block of test data.
inline void pattern(std::span<std::byte> bytes, std::uint64_t offset) {
    for (std::size_t i = 0; i < bytes.size(); i += 8) {
        auto word = (offset + i + 1) * UINT64_C(0x9e3779b97f4a7c15);
        word ^= word >> 29;
        std::memcpy(bytes.data() + i, &word, sizeof(word));
    }
}

[[noreturn]] inline void fail(const char* operation) {
#ifdef _WIN32
    throw std::system_error(static_cast<int>(GetLastError()), std::system_category(), operation);
#else
    throw std::system_error(errno, std::generic_category(), operation);
#endif
}

class DirectFile {
public:
    DirectFile(const char* path, bool writable) {
#ifdef _WIN32
        file_ = CreateFileA(path, writable ? GENERIC_WRITE : GENERIC_READ,
                            FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                            FILE_FLAG_NO_BUFFERING, nullptr);
        if (file_ == INVALID_HANDLE_VALUE) fail("CreateFileA unbuffered");
#else
        const int flags = writable ? O_WRONLY : O_RDONLY;
        file_ = ::open(path, flags | O_CLOEXEC | O_DIRECT);
        if (file_ < 0) fail("open O_DIRECT");
#endif
    }

    ~DirectFile() {
#ifdef _WIN32
        CloseHandle(file_);
#else
        ::close(file_);
#endif
    }
    DirectFile(const DirectFile&) = delete;
    DirectFile& operator=(const DirectFile&) = delete;

    void write(std::span<std::byte> data) {
#ifdef _WIN32
        DWORD bytes{};
        if (!WriteFile(file_, data.data(), static_cast<DWORD>(data.size()), &bytes, nullptr))
            fail("WriteFile");
#else
        const auto bytes = ::write(file_, data.data(), data.size());
        if (bytes < 0) fail("write");
#endif
        if (static_cast<std::size_t>(bytes) != data.size()) throw std::runtime_error("short write");
    }

    void flush() {
#ifdef _WIN32
        if (!FlushFileBuffers(file_)) fail("FlushFileBuffers");
#else
        if (::fsync(file_) < 0) fail("fsync");
#endif
    }

    void read(std::uint64_t offset, std::span<std::byte> data) {
#ifdef _WIN32
        LARGE_INTEGER position{};
        position.QuadPart = static_cast<LONGLONG>(offset);
        DWORD bytes{};
        if (!SetFilePointerEx(file_, position, nullptr, FILE_BEGIN) ||
            !ReadFile(file_, data.data(), static_cast<DWORD>(data.size()), &bytes, nullptr))
            fail("synchronous read");
#else
        const auto bytes = ::pread(file_, data.data(), data.size(), static_cast<off_t>(offset));
        if (bytes < 0) fail("pread");
#endif
        if (static_cast<std::size_t>(bytes) != data.size()) throw std::runtime_error("short read");
    }

private:
#ifdef _WIN32
    HANDLE file_;
#else
    int file_;
#endif
};

class TemporaryFile {
public:
    TemporaryFile(const std::filesystem::path& directory, std::uint64_t bytes) {
#ifdef _WIN32
        const auto pid = GetCurrentProcessId();
#else
        const auto pid = ::getpid();
#endif
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path_ = (directory / ("nvme-" + std::to_string(pid) + "-" + std::to_string(stamp) + ".tmp")).string();
        if (!bytes || bytes % nvme::alignment) throw std::invalid_argument("unaligned file size");
        nvme::AlignedBuffer block(MiB);
        // Own the file independently of the handles used for direct I/O.
        // The kernel also cleans up if the benchmark is interrupted.
#ifdef _WIN32
        owner_ = CreateFileA(path(), DELETE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                             nullptr, CREATE_NEW, FILE_FLAG_DELETE_ON_CLOSE, nullptr);
        if (owner_ == INVALID_HANDLE_VALUE) fail("create temporary file");
#else
        owner_ = ::open(path(), O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, 0600);
        if (owner_ < 0) fail("create temporary file");
#endif
        try {
#ifndef _WIN32
            // Reopening this link gives each lane a separate open file description.
            auto link = "/proc/self/fd/" + std::to_string(owner_);
            if (::access(link.c_str(), R_OK | W_OK) == 0) {
                if (::unlink(path()) != 0) fail("unlink temporary file");
                anonymous_ = true;
                path_.swap(link);
            }
#endif
            DirectFile file(path(), true);
            for (std::uint64_t offset = 0; offset < bytes; offset += MiB) {
                auto part = block.span().first(static_cast<std::size_t>(
                    std::min<std::uint64_t>(MiB, bytes - offset)));
                pattern(part, offset);
                file.write(part);
            }
            file.flush();
        } catch (...) {
            cleanup();
            throw;
        }
    }

    ~TemporaryFile() { cleanup(); }
    TemporaryFile(const TemporaryFile&) = delete;
    TemporaryFile& operator=(const TemporaryFile&) = delete;
    const char* path() const noexcept { return path_.c_str(); }

private:
    void cleanup() noexcept {
#ifdef _WIN32
        CloseHandle(owner_);
#else
        if (!anonymous_) ::unlink(path());
        ::close(owner_);
#endif
    }
    std::string path_;
#ifdef _WIN32
    HANDLE owner_;
#else
    int owner_;
    bool anonymous_ = false;
#endif
};

} // namespace support
