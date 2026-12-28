// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>

namespace gguf {

enum class ErrorCode {
    ok, truncated, bad_magic, unsupported_version, limit_exceeded, overflow,
    invalid_type, invalid_value, invalid_alignment, duplicate_key, duplicate_tensor,
    invalid_dimensions, misaligned_tensor, out_of_range, overlapping_tensors,
    invalid_options, allocation_failed
};

struct Error {
    ErrorCode code{};
    std::uint64_t offset{}; // File byte position, or request index for planning.
    std::string_view message{};
};

template<class T>
struct [[nodiscard]] Result {
    T value{};
    Error error{};
    explicit operator bool() const noexcept { return error.code == ErrorCode::ok; }
};

struct Limits {
    std::uint64_t max_tensors = 1u << 20;
    std::uint64_t max_metadata = 1u << 20;
    std::uint64_t max_array_elements = 1u << 26; // Aggregate, including nested arrays.
    std::uint32_t max_array_depth = 8;
    static constexpr std::uint32_t hard_depth = 32;
};

enum class ValueType : std::uint32_t {
    u8, i8, u16, i16, u32, i32, f32, boolean, string, array, u64, i64, f64
};

enum class GgmlType : std::uint32_t {
    F32 = 0, F16 = 1, Q4_0 = 2, Q4_1 = 3, Q5_0 = 6, Q5_1 = 7,
    Q8_0 = 8, Q8_1 = 9, Q2_K = 10, Q3_K = 11, Q4_K = 12, Q5_K = 13,
    Q6_K = 14, Q8_K = 15, IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18,
    IQ1_S = 19, IQ4_NL = 20, IQ3_S = 21, IQ2_S = 22, IQ4_XS = 23,
    I8 = 24, I16 = 25, I32 = 26, I64 = 27, F64 = 28, IQ1_M = 29,
    BF16 = 30, TQ1_0 = 34, TQ2_0 = 35, MXFP4 = 39, NVFP4 = 40
};

struct BlockLayout {
    std::uint32_t elements;
    std::uint32_t bytes;
};

// Unknown and retired wire IDs have zero elements and bytes.
[[nodiscard]] BlockLayout block_layout(GgmlType type) noexcept;

namespace detail {
class Reader;

template<class T>
T load(const std::byte* data, std::endian order) noexcept {
    static_assert(std::endian::native == std::endian::little ||
                  std::endian::native == std::endian::big);
    std::array<std::byte, sizeof(T)> bytes;
    std::memcpy(bytes.data(), data, sizeof(T));
    if (order != std::endian::native) std::reverse(bytes.begin(), bytes.end());
    return std::bit_cast<T>(bytes);
}

template<class T> constexpr ValueType value_type() noexcept {
    if constexpr (std::is_same_v<T, std::uint8_t>) return ValueType::u8;
    else if constexpr (std::is_same_v<T, std::int8_t>) return ValueType::i8;
    else if constexpr (std::is_same_v<T, std::uint16_t>) return ValueType::u16;
    else if constexpr (std::is_same_v<T, std::int16_t>) return ValueType::i16;
    else if constexpr (std::is_same_v<T, std::uint32_t>) return ValueType::u32;
    else if constexpr (std::is_same_v<T, std::int32_t>) return ValueType::i32;
    else if constexpr (std::is_same_v<T, float>) return ValueType::f32;
    else if constexpr (std::is_same_v<T, bool>) return ValueType::boolean;
    else if constexpr (std::is_same_v<T, std::string_view>) return ValueType::string;
    else if constexpr (std::is_same_v<T, std::uint64_t>) return ValueType::u64;
    else if constexpr (std::is_same_v<T, std::int64_t>) return ValueType::i64;
    else {
        static_assert(std::is_same_v<T, double>, "unsupported GGUF scalar");
        return ValueType::f64;
    }
}
} // namespace detail

class Value;

// A copyable, non-owning cursor. Each next() advances by one encoded element.
class ArrayView {
public:
    ValueType element_type() const noexcept { return type_; }
    std::uint64_t remaining() const noexcept { return count_; }
    std::optional<Value> next() noexcept;

private:
    friend class Value;
    ValueType type_{};
    std::uint64_t count_{};
    std::span<const std::byte> tail_{};
    std::endian order_ = std::endian::little;
};

class Value {
public:
    ValueType type() const noexcept { return type_; }
    // Encoded payload excluding its tag, including any length or array header.
    std::span<const std::byte> bytes() const noexcept { return bytes_; }
    std::optional<ArrayView> array() const noexcept;

    template<class T> std::optional<T> as() const noexcept {
        if (type_ != detail::value_type<T>() || bytes_.empty()) return std::nullopt;
        if constexpr (std::is_same_v<T, std::string_view>) {
            return std::string_view(reinterpret_cast<const char*>(bytes_.data() + 8),
                                    bytes_.size() - 8);
        } else if constexpr (std::is_same_v<T, bool>) {
            return bytes_[0] != std::byte{0};
        } else {
            static_assert(sizeof(float) == 4 && sizeof(double) == 8);
            return detail::load<T>(bytes_.data(), order_);
        }
    }

private:
    friend class detail::Reader;
    ValueType type_{};
    std::span<const std::byte> bytes_{};
    std::endian order_ = std::endian::little;
};

struct Metadata {
    std::string_view key;
    Value value;
    std::uint64_t info_offset{};
};

struct Tensor {
    std::string_view name;
    std::uint32_t n_dims{};
    std::array<std::uint64_t, 4> dims{1, 1, 1, 1};
    GgmlType type{};
    std::uint64_t offset{};      // Relative to the aligned data section.
    std::uint64_t file_offset{};
    std::uint64_t byte_size{};
    std::uint64_t info_offset{};
};

class Index {
public:
    std::uint32_t version() const noexcept { return 3; }
    std::endian byte_order() const noexcept { return order_; }
    std::uint32_t alignment() const noexcept { return alignment_; }
    std::uint64_t data_offset() const noexcept { return data_offset_; }
    std::span<const Tensor> tensors() const noexcept { return tensors_; }
    std::span<const Metadata> metadata() const noexcept { return metadata_; }
    const Tensor* find_tensor(std::string_view name) const noexcept;
    const Value* find_metadata(std::string_view key) const noexcept;

private:
    friend class detail::Reader;
    std::endian order_ = std::endian::little;
    std::uint32_t alignment_ = 32;
    std::uint64_t data_offset_{};
    std::vector<Tensor> tensors_;
    std::vector<Metadata> metadata_;
    std::vector<std::size_t> by_name_, by_key_;
};

// Keep the input bytes alive and immutable for the lifetime of the returned views.
Result<Index> parse(std::span<const std::byte> file, Limits limits = {}) noexcept;
// The prefix must include the complete directory. Payload bounds use file_size.
Result<Index> parse_directory(std::span<const std::byte> prefix, std::uint64_t file_size,
                              Limits limits = {}) noexcept;

} // namespace gguf
