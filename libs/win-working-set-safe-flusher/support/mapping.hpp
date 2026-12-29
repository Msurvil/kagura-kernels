#pragma once

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cstdio>
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace support {

// Owned, page-aligned storage for the benchmark and native integration test.
class Mapping {
public:
    enum class Kind { File, Scratch };

    Mapping(Kind kind, std::size_t bytes) : kind_(kind), bytes_(bytes) {
#ifdef _WIN32
        if (kind == Kind::Scratch) {
            base_ = VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        } else {
            wchar_t directory[MAX_PATH + 1]{};
            wchar_t path[MAX_PATH + 1]{};
            const auto length = GetTempPathW(MAX_PATH + 1, directory);
            if (length == 0 || length > MAX_PATH || !GetTempFileNameW(directory, L"wsf", 0, path)) {
                throw std::runtime_error("cannot create temporary file");
            }
            HANDLE file = CreateFileW(path, GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_EXISTING,
                                      FILE_FLAG_DELETE_ON_CLOSE | FILE_ATTRIBUTE_TEMPORARY, nullptr);
            if (file == INVALID_HANDLE_VALUE) {
                DeleteFileW(path);
                throw std::runtime_error("cannot open temporary file");
            }
            const auto high = static_cast<DWORD>(static_cast<std::uint64_t>(bytes) >> 32);
            HANDLE mapping = CreateFileMappingW(file, nullptr, PAGE_READWRITE, high,
                                                static_cast<DWORD>(bytes), nullptr);
            if (mapping) {
                base_ = MapViewOfFile(mapping, FILE_MAP_WRITE, 0, 0, bytes);
                CloseHandle(mapping);
            }
            CloseHandle(file);
        }
        if (!base_) {
            throw std::runtime_error("cannot allocate mapping");
        }
#else
        constexpr auto access = PROT_READ | PROT_WRITE;
        if (kind == Kind::Scratch) {
            base_ = ::mmap(nullptr, bytes, access, MAP_ANONYMOUS | MAP_PRIVATE, -1, 0);
        } else {
            auto* file = std::tmpfile();
            if (!file) {
                throw std::runtime_error("cannot open temporary file");
            }
            const auto fd = ::fileno(file);
            if (::ftruncate(fd, static_cast<off_t>(bytes)) == 0) {
                base_ = ::mmap(nullptr, bytes, access, MAP_SHARED, fd, 0);
            }
            std::fclose(file);
        }
        if (!base_ || base_ == MAP_FAILED) {
            throw std::runtime_error("cannot allocate mapping");
        }
#endif
    }

    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;

    ~Mapping() {
#ifdef _WIN32
        if (kind_ == Kind::Scratch) {
            VirtualFree(base_, 0, MEM_RELEASE);
        } else {
            UnmapViewOfFile(base_);
        }
#else
        ::munmap(base_, bytes_);
#endif
    }

    std::byte* data() const noexcept { return static_cast<std::byte*>(base_); }

private:
    void* base_ = nullptr;
    [[maybe_unused]] Kind kind_;
    [[maybe_unused]] std::size_t bytes_;
};

} // namespace support
