// SPDX-License-Identifier: MIT
#include "win_shm_ring/shm_ring.hpp"

#include <bit>
#include <limits>
#include <new>
#include <stdexcept>
#include <system_error>
#include <utility>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace win_shm_ring {
namespace {

std::string native_name(std::string_view name) {
    if (name.starts_with('/')) {
        name.remove_prefix(1);
    }
    constexpr auto allowed = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-";
    if (name.empty() || name.size() > 240 || name.find_first_not_of(allowed) != name.npos) {
        throw std::invalid_argument("invalid shared memory name");
    }
#ifdef _WIN32
    return "Local\\" + std::string(name);
#else
    return "/" + std::string(name);
#endif
}

std::size_t checked_size(Config config) {
    if (!std::has_single_bit(config.capacity) || config.slot_size == 0 ||
        (config.mode != Mode::fixed && config.mode != Mode::framed) ||
        (config.mode == Mode::framed && config.slot_size < sizeof(std::uint32_t))) {
        throw std::invalid_argument("invalid ring configuration");
    }
    const auto bytes = sizeof(ControlHeader) +
                       static_cast<std::uint64_t>(config.capacity) * config.slot_size;
    if (bytes > static_cast<std::uint64_t>(std::numeric_limits<std::ptrdiff_t>::max())) {
        throw std::length_error("ring too large for address space");
    }
    return static_cast<std::size_t>(bytes);
}

Config validate(const ControlHeader& header) {
    if (header.magic.load(std::memory_order_acquire) != abi_magic ||
        header.version != abi_version) {
        throw std::runtime_error("uninitialized or incompatible ring");
    }
    const Config config{header.capacity, header.slot_size, header.mode};
    if (checked_size(config) != header.region_bytes ||
        header.closed.load(std::memory_order_acquire) > 1) {
        throw std::runtime_error("invalid ring metadata");
    }
    // Two moving counters can give an inconsistent snapshot. Only reject a
    // bad distance here if the consumer stayed put during the observation.
    const auto tail = header.tail.load(std::memory_order_acquire);
    const auto head = header.head.load(std::memory_order_acquire);
    if (head - tail > config.capacity && tail == header.tail.load(std::memory_order_acquire)) {
        throw std::runtime_error("invalid ring cursors");
    }
    return config;
}

#ifdef _WIN32
[[noreturn]] void windows_error(const char* operation, DWORD code = GetLastError()) {
    throw std::system_error(static_cast<int>(code), std::system_category(), operation);
}

ControlHeader* map_view(HANDLE handle, std::size_t size) {
    void* view = MapViewOfFile(handle, FILE_MAP_ALL_ACCESS, 0, 0, size);
    if (!view) {
        windows_error("MapViewOfFile");
    }
    return static_cast<ControlHeader*>(view);
}
#else
[[noreturn]] void posix_error(const char* operation) {
    throw std::system_error(errno, std::generic_category(), operation);
}

struct Descriptor {
    int fd;
    ~Descriptor() {
        if (fd >= 0) {
            ::close(fd);
        }
    }
};

ControlHeader* map_view(int fd, std::size_t size) {
    const int flags = MAP_SHARED | (fd < 0 ? MAP_ANONYMOUS : 0);
    void* view = mmap(nullptr, size, PROT_READ | PROT_WRITE, flags, fd, 0);
    if (view == MAP_FAILED) {
        posix_error("mmap");
    }
    return static_cast<ControlHeader*>(view);
}
#endif
} // namespace

ShmRegion ShmRegion::create(std::string_view name, Config config) {
    return make(native_name(name), config);
}

ShmRegion ShmRegion::anonymous(Config config) {
    return make({}, config);
}

ShmRegion ShmRegion::make(std::string name, Config config) {
    ShmRegion region;
    region.size_ = checked_size(config);
    region.config_ = config;
#ifdef _WIN32
    const auto bytes = static_cast<std::uint64_t>(region.size_);
    SetLastError(ERROR_SUCCESS);
    region.handle_ = CreateFileMappingA(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE,
                                        static_cast<DWORD>(bytes >> 32), static_cast<DWORD>(bytes),
                                        name.empty() ? nullptr : name.c_str());
    const auto last_error = GetLastError();
    if (!region.handle_ || last_error == ERROR_ALREADY_EXISTS) {
        windows_error("CreateFileMappingA", last_error);
    }
    region.header_ = map_view(region.handle_, region.size_);
#else
    Descriptor file{-1};
    if (!name.empty()) {
        if (!std::in_range<off_t>(region.size_)) {
            throw std::length_error("ring too large for shared memory object");
        }
        file.fd = shm_open(name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
        if (file.fd < 0) {
            posix_error("shm_open (create)");
        }
        region.owned_name_ = std::move(name);
        region.creator_pid_ = getpid();
        if (ftruncate(file.fd, static_cast<off_t>(region.size_)) != 0) {
            posix_error("ftruncate");
        }
    }
    region.header_ = map_view(file.fd, region.size_);
#endif
    auto* header = ::new (region.header_) ControlHeader{};
    header->capacity = config.capacity;
    header->slot_size = config.slot_size;
    header->mode = config.mode;
    header->region_bytes = region.size_;
    header->magic.store(abi_magic, std::memory_order_release);
    return region;
}

ShmRegion ShmRegion::open(std::string_view name) {
    const auto native = native_name(name);
    ShmRegion region;
#ifdef _WIN32
    region.handle_ = OpenFileMappingA(FILE_MAP_ALL_ACCESS, FALSE, native.c_str());
    if (!region.handle_) {
        windows_error("OpenFileMappingA");
    }
    // Probe just the header, then let MapViewOfFile check the requested extent
    // against the backing section before exposing any slots.
    ShmRegion probe;
    probe.header_ = map_view(region.handle_, sizeof(ControlHeader));
    region.config_ = validate(*probe.header_);
    region.size_ = checked_size(region.config_);
    region.header_ = map_view(region.handle_, region.size_);
#else
    Descriptor file{shm_open(native.c_str(), O_RDWR, 0)};
    if (file.fd < 0) {
        posix_error("shm_open (open)");
    }
    struct stat info{};
    if (fstat(file.fd, &info) != 0) {
        posix_error("fstat");
    }
    if (info.st_size < static_cast<off_t>(sizeof(ControlHeader)) ||
        !std::in_range<std::ptrdiff_t>(info.st_size)) {
        throw std::runtime_error("invalid shared memory extent");
    }
    region.size_ = static_cast<std::size_t>(info.st_size);
    region.header_ = map_view(file.fd, region.size_);
    region.config_ = validate(*region.header_);
    if (region.size_ != region.header_->region_bytes) {
        throw std::runtime_error("ring extent does not match shared memory");
    }
#endif
    return region;
}

ShmRegion::~ShmRegion() {
#ifdef _WIN32
    if (header_) {
        UnmapViewOfFile(header_);
    }
    if (handle_) {
        CloseHandle(handle_);
    }
#else
    if (header_) {
        munmap(header_, size_);
    }
    if (!owned_name_.empty() && creator_pid_ == getpid()) {
        shm_unlink(owned_name_.c_str());
    }
#endif
}

void ShmRegion::swap(ShmRegion& other) noexcept {
    using std::swap;
    swap(header_, other.header_);
    swap(size_, other.size_);
    swap(config_, other.config_);
#ifdef _WIN32
    swap(handle_, other.handle_);
#else
    swap(owned_name_, other.owned_name_);
    swap(creator_pid_, other.creator_pid_);
#endif
}

ShmRegion::ShmRegion(ShmRegion&& other) noexcept {
    swap(other);
}

ShmRegion& ShmRegion::operator=(ShmRegion&& other) noexcept {
    ShmRegion temporary(std::move(other));
    swap(temporary);
    return *this;
}

} // namespace win_shm_ring
