#include "tk64/archive.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace tk64 {

struct Top64Reader::Mapping {
    std::span<const std::byte> bytes;

#ifdef _WIN32
    explicit Mapping(const std::filesystem::path& path) {
        const auto file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                      OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE) throw ArchiveError("cannot open archive");
        LARGE_INTEGER length{};
        if (!GetFileSizeEx(file, &length) || length.QuadPart <= 0 ||
            static_cast<std::uint64_t>(length.QuadPart) > SIZE_MAX) {
            CloseHandle(file);
            throw ArchiveError("invalid archive size");
        }
        const auto map = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        CloseHandle(file);
        if (!map) throw ArchiveError("cannot create mapping");
        const auto* data = MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0);
        CloseHandle(map);
        if (!data) throw ArchiveError("cannot map archive");
        bytes = {static_cast<const std::byte*>(data), static_cast<std::size_t>(length.QuadPart)};
    }
    ~Mapping() { UnmapViewOfFile(bytes.data()); }
#else
    explicit Mapping(const std::filesystem::path& path) {
        const int file = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (file == -1) throw ArchiveError("cannot open archive");
        struct stat st{};
        if (::fstat(file, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
            static_cast<std::uint64_t>(st.st_size) > SIZE_MAX) {
            ::close(file);
            throw ArchiveError("invalid archive size");
        }
        const auto length = static_cast<std::size_t>(st.st_size);
        auto* data = ::mmap(nullptr, length, PROT_READ, MAP_PRIVATE, file, 0);
        ::close(file);
        if (data == MAP_FAILED) throw ArchiveError("cannot map archive");
        bytes = {static_cast<const std::byte*>(data), length};
    }
    ~Mapping() { ::munmap(const_cast<std::byte*>(bytes.data()), bytes.size()); }
#endif
};

Top64Reader::Top64Reader(const std::filesystem::path& file)
    : mapping_(std::make_unique<Mapping>(file)), bytes_(mapping_->bytes) {
    validate();
}

Top64Reader::Top64Reader(std::span<const std::byte> archive) : bytes_(archive) {
    validate();
}

Top64Reader::~Top64Reader() = default;

} // namespace tk64
