// SPDX-License-Identifier: MIT
#include <mmap_pager/mapped_file.hpp>

#ifdef _WIN32
#include <bit>
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace mmap_pager {
namespace {

ErrorCode check_range(std::uint64_t offset, std::size_t length, std::uint64_t limit) noexcept {
    if (length > (std::numeric_limits<std::uint64_t>::max)() - offset) return ErrorCode::overflow;
    return offset + length <= limit ? ErrorCode::ok : ErrorCode::out_of_bounds;
}

} // namespace

std::size_t allocation_granularity() noexcept {
    static const std::size_t granularity = []() -> std::size_t {
#ifdef _WIN32
        SYSTEM_INFO info{};
        GetSystemInfo(&info);
        return info.dwAllocationGranularity;
#else
        const long bytes = ::sysconf(_SC_PAGESIZE);
        return bytes > 0 ? static_cast<std::size_t>(bytes) : 0;
#endif
    }();
    return granularity;
}

MappedWindow& MappedWindow::operator=(MappedWindow&& other) noexcept {
    if (this != &other) {
        close();
        base_ = std::exchange(other.base_, nullptr);
        offset_ = std::exchange(other.offset_, 0);
        length_ = std::exchange(other.length_, 0);
        prefix_ = std::exchange(other.prefix_, 0);
        valid_ = std::exchange(other.valid_, false);
    }
    return *this;
}

void MappedWindow::close() noexcept {
    if (base_) {
#ifdef _WIN32
        UnmapViewOfFile(base_);
#else
        ::munmap(base_, mapped_size());
#endif
    }
    base_ = nullptr;
    offset_ = 0;
    length_ = prefix_ = 0;
    valid_ = false;
}

Result<std::span<const std::byte>> MappedWindow::slice(std::uint64_t offset,
                                                      std::size_t bytes) const noexcept {
    if (!valid_) return ErrorCode::invalid_handle;
    const auto error = check_range(offset, bytes, length_);
    if (error != ErrorCode::ok) return error;
    if (!base_) return std::span<const std::byte>{};
    return std::span<const std::byte>{base_ + prefix_ + static_cast<std::size_t>(offset), bytes};
}

ErrorCode MappedWindow::advise(Advice advice) const noexcept {
    if (!valid_) return ErrorCode::invalid_handle;
    if (!base_) return ErrorCode::ok;
#ifdef _WIN32
    // Read-only file views cannot be discarded with DiscardVirtualMemory.
    // Win32 scan flags apply at file open, not to existing views.
    if (advice != Advice::willneed) return ErrorCode::ok;
    static const auto prefetch = std::bit_cast<decltype(&PrefetchVirtualMemory)>(
        GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "PrefetchVirtualMemory"));
    if (!prefetch) return ErrorCode::ok;
    WIN32_MEMORY_RANGE_ENTRY range{base_, mapped_size()};
    return prefetch(GetCurrentProcess(), 1, &range, 0) ? ErrorCode::ok : ErrorCode::advice_failed;
#else
    int hint = MADV_NORMAL;
    switch (advice) {
    case Advice::sequential: hint = MADV_SEQUENTIAL; break;
    case Advice::random:     hint = MADV_RANDOM; break;
    case Advice::willneed:   hint = MADV_WILLNEED; break;
    case Advice::dontneed:   hint = MADV_DONTNEED; break;
    }
    return ::madvise(base_, mapped_size(), hint) == 0 ? ErrorCode::ok : ErrorCode::advice_failed;
#endif
}

ErrorCode MappedWindow::advise_sequential() const noexcept { return advise(Advice::sequential); }
ErrorCode MappedWindow::advise_random() const noexcept { return advise(Advice::random); }
ErrorCode MappedWindow::advise_willneed() const noexcept { return advise(Advice::willneed); }
ErrorCode MappedWindow::advise_dontneed() const noexcept { return advise(Advice::dontneed); }

Result<std::size_t> MappedWindow::resident_pages() const noexcept {
    if (!valid_) return ErrorCode::invalid_handle;
    if (!base_) return std::size_t{0};
#ifdef __linux__
    const auto page_size = allocation_granularity();
    // Bound scratch space even for very large weights. mincore reports bit 0 per page.
    unsigned char states[1024];
    if (page_size == 0 || page_size > (std::numeric_limits<std::size_t>::max)() / sizeof(states)) {
        return ErrorCode::residency_failed;
    }
    const auto capacity = sizeof(states) * page_size;
    std::size_t resident = 0;
    std::size_t done = 0;
    while (done < mapped_size()) {
        const auto remaining = mapped_size() - done;
        const auto bytes = remaining < capacity ? remaining : capacity;
        if (::mincore(base_ + done, bytes, states) != 0) return ErrorCode::residency_failed;
        const auto pages = 1 + (bytes - 1) / page_size;
        for (std::size_t i = 0; i < pages; ++i) resident += states[i] & 1U;
        done += bytes;
    }
    return resident;
#else
    return ErrorCode::unsupported;
#endif
}

bool MappedFile::is_open() const noexcept {
#ifdef _WIN32
    return file_ != nullptr;
#else
    return fd_ != -1;
#endif
}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
    if (this != &other) {
        close();
#ifdef _WIN32
        file_ = std::exchange(other.file_, nullptr);
        mapping_ = std::exchange(other.mapping_, nullptr);
#else
        fd_ = std::exchange(other.fd_, -1);
#endif
        size_ = std::exchange(other.size_, 0);
        whole_ = std::move(other.whole_);
    }
    return *this;
}

void MappedFile::close() noexcept {
    whole_.close();
#ifdef _WIN32
    if (mapping_) CloseHandle(std::exchange(mapping_, nullptr));
    if (file_) CloseHandle(std::exchange(file_, nullptr));
#else
    if (fd_ != -1) ::close(std::exchange(fd_, -1));
#endif
    size_ = 0;
}

Result<MappedFile> MappedFile::open(const std::filesystem::path& path, MapMode mode) noexcept {
    using Path = std::filesystem::path;
    if (path.empty() || path.native().find(Path::value_type{}) != Path::string_type::npos ||
        (mode != MapMode::whole_file && mode != MapMode::windowed)) {
        return ErrorCode::invalid_argument;
    }
    MappedFile file;
#ifdef _WIN32
    const auto handle = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                                    nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle == INVALID_HANDLE_VALUE) {
        const auto error = GetLastError();
        return error == ERROR_FILE_NOT_FOUND || error == ERROR_PATH_NOT_FOUND
            ? ErrorCode::file_not_found : ErrorCode::open_failed;
    }
    file.file_ = handle;
    LARGE_INTEGER size{};
    if (!GetFileSizeEx(handle, &size) || size.QuadPart < 0) return ErrorCode::size_failed;
    file.size_ = static_cast<std::uint64_t>(size.QuadPart);
    if (file.size_ != 0) {
        file.mapping_ = CreateFileMappingW(handle, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!file.mapping_) return ErrorCode::map_failed;
    }
#else
    file.fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (file.fd_ == -1) {
        return errno == ENOENT || errno == ENOTDIR ? ErrorCode::file_not_found : ErrorCode::open_failed;
    }
    struct stat info{};
    if (::fstat(file.fd_, &info) != 0 || info.st_size < 0) return ErrorCode::size_failed;
    if (!S_ISREG(info.st_mode)) return ErrorCode::open_failed;
    file.size_ = static_cast<std::uint64_t>(info.st_size);
#endif
    if (mode == MapMode::whole_file) {
        if (file.size_ > (std::numeric_limits<std::size_t>::max)()) return ErrorCode::overflow;
        const auto error = file.remap(file.whole_, 0, static_cast<std::size_t>(file.size_));
        if (error != ErrorCode::ok) return error;
    }
    return file;
}

Result<MappedWindow> MappedFile::map_window(std::uint64_t offset, std::size_t length) const noexcept {
    if (!is_open()) return ErrorCode::invalid_handle;
    const auto error = check_range(offset, length, size_);
    if (error != ErrorCode::ok) return error;

    MappedWindow window;
    window.valid_ = true;
    window.offset_ = offset;
    window.length_ = length;
    if (length == 0) return window;

    const auto granularity = allocation_granularity();
    if (granularity == 0) return ErrorCode::map_failed;
    window.prefix_ = static_cast<std::size_t>(offset % granularity);
    // Keep both size arithmetic and pointer differences representable.
    constexpr auto max_view = static_cast<std::size_t>((std::numeric_limits<std::ptrdiff_t>::max)());
    if (window.prefix_ > max_view || length > max_view - window.prefix_) return ErrorCode::overflow;
    const auto aligned = window.mapped_offset();
#ifdef _WIN32
    void* base = MapViewOfFile(mapping_, FILE_MAP_READ, static_cast<DWORD>(aligned >> 32),
                               static_cast<DWORD>(aligned), window.mapped_size());
    if (!base) return ErrorCode::map_failed;
#else
    // aligned <= file size, which came from fstat's off_t.
    void* base = ::mmap(nullptr, window.mapped_size(), PROT_READ, MAP_PRIVATE, fd_,
                        static_cast<off_t>(aligned));
    if (base == MAP_FAILED) return ErrorCode::map_failed;
    if (!base) {
        ::munmap(base, window.mapped_size());
        return ErrorCode::map_failed;
    }
#endif
    window.base_ = static_cast<std::byte*>(base);
    return window;
}

ErrorCode MappedFile::remap(MappedWindow& window, std::uint64_t offset,
                            std::size_t length) const noexcept {
    auto next = map_window(offset, length);
    if (!next) return next.error();
    window = std::move(next).value();
    return ErrorCode::ok;
}

} // namespace mmap_pager
