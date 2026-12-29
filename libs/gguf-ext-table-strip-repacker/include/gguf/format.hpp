#pragma once

#include "gguf/io.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <string_view>
#include <type_traits>

namespace gguf {

inline constexpr std::uint32_t default_alignment = 32;
inline constexpr std::size_t max_key_bytes = 65535;
inline constexpr std::size_t max_name_bytes = 64;
inline constexpr unsigned max_array_depth = 64;

enum class Type : std::uint32_t {
    u8, i8, u16, i16, u32, i32, f32, boolean, string, array, u64, i64, f64
};

struct Region {
    std::uint64_t offset;
    std::uint64_t size;
};

struct Array {
    Type element;
    std::uint64_t count;
};

struct Metadata {
    std::string_view key; // borrows the key buffer passed to Decoder::metadata
    Type type;
    Region value; // encoded bytes, including any length prefixes
};

struct Tensor {
    std::array<char, max_name_bytes> name_bytes{};
    std::uint32_t name_size = 0;
    std::uint32_t rank = 0;
    std::array<std::uint64_t, 4> dimensions{};
    std::uint32_t type = 0;
    std::uint64_t offset = 0; // relative to the aligned tensor data section

    Tensor() = default;
    Tensor(std::string_view name, std::span<const std::uint64_t> shape,
           std::uint32_t type_id, std::uint64_t relative_offset);
    std::string_view name() const;
    std::uint64_t payload_bytes() const;
    std::uint64_t info_bytes() const { return 24 + name_size + 8 * rank; }
};

struct Header {
    std::endian order = std::endian::little;
    std::uint64_t tensor_count = 0;
    std::uint64_t metadata_count = 0;
    std::uint32_t alignment = default_alignment;
    std::uint64_t alignment_value = 0; // absolute offset, zero if key absent
    std::uint64_t tensor_table = 0;
    std::uint64_t table_end = 0;
    std::uint64_t data_offset = 0;
    std::uint64_t file_size = 0;
};

template<class T>
concept Scalar = std::is_same_v<T, std::remove_cv_t<T>> &&
    ((std::is_integral_v<T> && sizeof(T) <= 8) ||
     std::is_same_v<T, float> || std::is_same_v<T, double>);

class Decoder {
public:
    Decoder(const Input& input, std::endian order, std::uint64_t offset = 0);
    Decoder(const Input& input, std::endian order, Region region);
    std::uint64_t position() const { return pos_; }
    std::uint64_t remaining() const { return end_ - pos_; }
    void skip(std::uint64_t length);
    void bytes(std::span<std::byte> dst);

    template<Scalar T>
    T scalar() {
        if constexpr (std::is_same_v<T, bool>) {
            const auto value = scalar<std::uint8_t>();
            if (value > 1) throw Error("invalid boolean");
            return value != 0;
        } else {
            std::array<std::byte, sizeof(T)> data;
            bytes(data);
            if (order_ != std::endian::native) std::reverse(data.begin(), data.end());
            return std::bit_cast<T>(data);
        }
    }

    Region string();
    Array array();
    Metadata metadata(std::span<char> key_buffer);
    Tensor tensor();

private:
    Type value_type();
    void skip_values(Type type, std::uint64_t count, unsigned depth);
    const Input& input_;
    std::endian order_;
    std::uint64_t pos_, end_;
    std::array<std::byte, 16384> cache_;
    std::uint64_t cached_at_ = 0;
    std::size_t cached_size_ = 0;
};

class Encoder {
public:
    explicit Encoder(Output& output, std::endian order = std::endian::little)
        : output_(output), order_(order) {}
    std::uint64_t position() const { return pos_; }
    void bytes(std::span<const std::byte> src);

    template<Scalar T>
    void scalar(T value) {
        if constexpr (std::is_same_v<T, bool>) {
            scalar<std::uint8_t>(value ? 1 : 0);
        } else {
            auto data = std::bit_cast<std::array<std::byte, sizeof(T)>>(value);
            if (order_ != std::endian::native) std::reverse(data.begin(), data.end());
            bytes(data);
        }
    }

    void header(std::uint64_t tensors, std::uint64_t metadata);
    void string(std::string_view value);
    void key(std::string_view name, Type type);
    void array(Type element, std::uint64_t count);
    void tensor(const Tensor& info);
    void pad_to(std::uint32_t alignment);

private:
    Output& output_;
    std::endian order_;
    std::uint64_t pos_ = 0;
};

std::uint64_t aligned(std::uint64_t offset, std::uint32_t alignment);
Header inspect(const Input& input);

} // namespace gguf
