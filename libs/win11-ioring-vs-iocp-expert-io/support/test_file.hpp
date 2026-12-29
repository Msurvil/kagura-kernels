#pragma once

#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <system_error>

#ifdef _WIN32
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace fixture {

inline constexpr std::uint32_t mib = 1024 * 1024;

// Create exclusively, write real data to every block and flush before timing reads.
class TestFile {
    std::filesystem::path name;
    bool owned{};

    class Writer {
#ifdef _WIN32
        HANDLE handle = INVALID_HANDLE_VALUE;
#else
        int fd = -1;
#endif
    public:
        ~Writer() {
#ifdef _WIN32
            if (handle != INVALID_HANDLE_VALUE) CloseHandle(handle);
#else
            if (fd >= 0) ::close(fd);
#endif
        }

        bool create(const std::filesystem::path& path) {
#ifdef _WIN32
            handle = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                                 FILE_ATTRIBUTE_NORMAL, nullptr);
            if (handle != INVALID_HANDLE_VALUE) return true;
            const auto code = GetLastError();
            if (code == ERROR_FILE_EXISTS || code == ERROR_ALREADY_EXISTS) return false;
            throw std::system_error(static_cast<int>(code), std::system_category(), "create test file");
#else
            fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
            if (fd >= 0) return true;
            if (errno == EEXIST) return false;
            throw std::system_error(errno, std::generic_category(), "create test file");
#endif
        }

        void fill(std::uint32_t size_mb) {
            std::array<std::uint64_t, 8192> block;
            std::uint64_t value = 7;
            const auto total = static_cast<std::uint64_t>(size_mb) * mib;
            for (std::uint64_t offset = 0; offset < total; offset += sizeof(block)) {
                for (auto& word : block) {
                    value ^= value << 13;
                    value ^= value >> 7;
                    value ^= value << 17;
                    word = value;
                }
#ifdef _WIN32
                DWORD written{};
                if (!WriteFile(handle, block.data(), static_cast<DWORD>(sizeof(block)), &written, nullptr)
                    || written != sizeof(block)) throw std::runtime_error("test file write failed");
#else
                const auto* data = reinterpret_cast<const char*>(block.data());
                std::size_t written = 0;
                while (written < sizeof(block)) {
                    const auto n = ::write(fd, data + written, sizeof(block) - written);
                    if (n < 0 && errno == EINTR) continue;
                    if (n <= 0) throw std::runtime_error("test file write failed");
                    written += static_cast<std::size_t>(n);
                }
#endif
            }
#ifdef _WIN32
            if (!FlushFileBuffers(handle)) throw std::runtime_error("FlushFileBuffers failed");
#else
            if (::fsync(fd) != 0) throw std::system_error(errno, std::generic_category(), "fsync");
#endif
        }
    };

    void cleanup() noexcept {
        std::error_code ignored;
        if (owned) std::filesystem::remove(name, ignored);
    }

public:
    TestFile(const std::filesystem::path& dir, std::uint32_t size_mb) {
        const auto seed = std::chrono::steady_clock::now().time_since_epoch().count();
        try {
            Writer writer;
            for (int attempt = 0; attempt < 100; ++attempt) {
                name = dir / ("expert-io-" + std::to_string(seed) + "-" + std::to_string(attempt) + ".tmp");
                if (!writer.create(name)) continue;
                owned = true;
                writer.fill(size_mb);
                return;
            }
            throw std::runtime_error("cannot reserve a unique temporary file");
        } catch (...) {
            cleanup();
            throw;
        }
    }
    ~TestFile() { cleanup(); }
    TestFile(const TestFile&) = delete;
    TestFile& operator=(const TestFile&) = delete;

    const std::filesystem::path& path() const noexcept { return name; }

    void remove() {
        if (owned) {
            std::filesystem::remove(name);
            owned = false;
        }
    }
};

} // namespace fixture
