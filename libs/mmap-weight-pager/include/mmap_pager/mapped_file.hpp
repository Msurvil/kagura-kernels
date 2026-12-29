// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>
#include <variant>

namespace mmap_pager {

enum class ErrorCode {
    ok,
    invalid_handle,
    invalid_argument,
    file_not_found,
    open_failed,
    size_failed,
    map_failed,
    out_of_bounds,
    overflow,
    misaligned,
    advice_failed,
    residency_failed,
    unsupported
};

template<class T>
class [[nodiscard]] Result {
public:
    Result(T value) noexcept : data_(std::move(value)) {}
    Result(ErrorCode error) noexcept : data_(error) {}

    explicit operator bool() const noexcept { return data_.index() == 0; }
    ErrorCode error() const noexcept {
        return *this ? ErrorCode::ok : std::get<ErrorCode>(data_);
    }
    T& value() & { return std::get<T>(data_); }
    const T& value() const & { return std::get<T>(data_); }
    T&& value() && { return std::get<T>(std::move(data_)); }

private:
    std::variant<T, ErrorCode> data_;
};

enum class MapMode { whole_file, windowed };

// File offsets for native mappings must be multiples of this value.
[[nodiscard]] std::size_t allocation_granularity() noexcept;

template<class T>
concept TensorElement = std::is_trivially_copyable_v<T> && std::is_standard_layout_v<T>
                     && !std::is_array_v<T> && !std::is_volatile_v<T>;

class MappedWindow {
public:
    MappedWindow() noexcept = default;
    ~MappedWindow() { close(); }
    MappedWindow(const MappedWindow&) = delete;
    MappedWindow& operator=(const MappedWindow&) = delete;
    MappedWindow(MappedWindow&& other) noexcept { *this = std::move(other); }
    MappedWindow& operator=(MappedWindow&& other) noexcept;
    void close() noexcept;

    [[nodiscard]] bool valid() const noexcept { return valid_; }
    [[nodiscard]] std::uint64_t offset() const noexcept { return offset_; }
    [[nodiscard]] std::size_t size() const noexcept { return length_; }
    [[nodiscard]] std::uint64_t mapped_offset() const noexcept { return offset_ - prefix_; }
    [[nodiscard]] std::size_t mapped_size() const noexcept { return prefix_ + length_; }

    // Offsets within a window are relative to its logical start, excluding the prefix.
    Result<std::span<const std::byte>> slice(std::uint64_t offset, std::size_t bytes) const noexcept;

    template<TensorElement T>
    Result<std::span<const T>> slice_as(std::uint64_t offset, std::size_t count) const noexcept {
        if (!valid_) return ErrorCode::invalid_handle;
        if (count > (std::numeric_limits<std::size_t>::max)() / sizeof(T)) {
            return ErrorCode::overflow;
        }
        auto bytes = slice(offset, count * sizeof(T));
        if (!bytes) return bytes.error();
        const auto* data = bytes.value().data();
        // An unaligned window can shift the address even when the offset is aligned.
        if (offset % alignof(T) != 0 || reinterpret_cast<std::uintptr_t>(data) % alignof(T) != 0) {
            return ErrorCode::misaligned;
        }
        return std::span<const T>{reinterpret_cast<const T*>(data), count};
    }

    [[nodiscard]] ErrorCode advise_sequential() const noexcept;
    [[nodiscard]] ErrorCode advise_random() const noexcept;
    [[nodiscard]] ErrorCode advise_willneed() const noexcept;
    [[nodiscard]] ErrorCode advise_dontneed() const noexcept;
    [[nodiscard]] Result<std::size_t> resident_pages() const noexcept;

private:
    friend class MappedFile;
    enum class Advice { sequential, random, willneed, dontneed };
    ErrorCode advise(Advice advice) const noexcept;

    std::byte* base_ = nullptr;
    std::uint64_t offset_ = 0;
    std::size_t length_ = 0;
    std::size_t prefix_ = 0;
    bool valid_ = false; // Empty views are valid without an OS mapping.
};

class MappedFile {
public:
    MappedFile() noexcept = default;
    ~MappedFile() { close(); }
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;
    MappedFile(MappedFile&& other) noexcept { *this = std::move(other); }
    MappedFile& operator=(MappedFile&& other) noexcept;
    void close() noexcept;

    static Result<MappedFile> open(const std::filesystem::path& path,
                                  MapMode mode = MapMode::whole_file) noexcept;
    [[nodiscard]] bool is_open() const noexcept;
    [[nodiscard]] std::uint64_t size() const noexcept { return size_; }

    // Independent views survive closing the file. Failed remaps preserve the old view.
    Result<MappedWindow> map_window(std::uint64_t offset, std::size_t length) const noexcept;
    [[nodiscard]] ErrorCode remap(MappedWindow& window, std::uint64_t offset,
                                  std::size_t length) const noexcept;

    // Direct slicing and hints require whole_file mode.
    Result<std::span<const std::byte>> slice(std::uint64_t offset, std::size_t bytes) const noexcept {
        return whole_.slice(offset, bytes);
    }

    template<TensorElement T>
    Result<std::span<const T>> slice_as(std::uint64_t offset, std::size_t count) const noexcept {
        return whole_.slice_as<T>(offset, count);
    }

    [[nodiscard]] ErrorCode advise_sequential() const noexcept { return whole_.advise_sequential(); }
    [[nodiscard]] ErrorCode advise_random() const noexcept { return whole_.advise_random(); }
    [[nodiscard]] ErrorCode advise_willneed() const noexcept { return whole_.advise_willneed(); }
    [[nodiscard]] ErrorCode advise_dontneed() const noexcept { return whole_.advise_dontneed(); }
    Result<std::size_t> resident_pages() const noexcept { return whole_.resident_pages(); }

private:
#ifdef _WIN32
    void* file_ = nullptr;
    void* mapping_ = nullptr;
#else
    int fd_ = -1;
#endif
    std::uint64_t size_ = 0;
    MappedWindow whole_;
};

} // namespace mmap_pager
