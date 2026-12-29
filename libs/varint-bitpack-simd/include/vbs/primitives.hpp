// SPDX-License-Identifier: MIT
#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

namespace vbs {

namespace detail {
// The bit cursor is always less than eight bits into the next byte.
// A field of up to 57 bits therefore fits in one uint64_t, even unaligned.
inline void store_low(std::uint8_t* dst, std::uint64_t word, unsigned bytes) noexcept {
    if constexpr (std::endian::native == std::endian::little) {
        std::memcpy(dst, &word, bytes);
    } else {
        for (unsigned i = 0; i < bytes; ++i) {
            dst[i] = static_cast<std::uint8_t>(word >> (8 * i));
        }
    }
}

inline std::uint64_t load_low(const std::uint8_t* src, unsigned bytes) noexcept {
    std::uint64_t word = 0;
    if constexpr (std::endian::native == std::endian::little) {
        std::memcpy(&word, src, bytes);
    } else {
        for (unsigned i = 0; i < bytes; ++i) {
            word |= std::uint64_t{src[i]} << (8 * i);
        }
    }
    return word;
}
} // namespace detail

// Fields are LSB first. A failed operation leaves the cursor and output intact.
class BitWriter {
public:
    explicit BitWriter(std::span<std::uint8_t> dst) noexcept : dst_(dst) {}

    [[nodiscard]] bool write(std::uint64_t value, unsigned bits) noexcept {
        if (bits == 0 || bits > 57 || (value >> bits) != 0) {
            return false;
        }
        const unsigned end = offset_ + bits;
        const unsigned bytes = (end + 7) / 8;
        if (bytes > dst_.size() - pos_) {
            return false;
        }
        // Earlier writes have zeroed the high padding in a partial byte.
        const auto word = (value << offset_) | (offset_ ? dst_[pos_] : 0u);
        detail::store_low(dst_.data() + pos_, word, bytes);
        pos_ += end / 8;
        offset_ = end % 8;
        return true;
    }

    [[nodiscard]] std::size_t bits_written() const noexcept { return pos_ * 8 + offset_; }
    [[nodiscard]] std::size_t bytes_written() const noexcept { return pos_ + (offset_ != 0); }

private:
    std::span<std::uint8_t> dst_;
    std::size_t pos_ = 0;
    unsigned offset_ = 0;
};

class BitReader {
public:
    explicit BitReader(std::span<const std::uint8_t> src) noexcept : src_(src) {}

    [[nodiscard]] bool read(unsigned bits, std::uint64_t& value) noexcept {
        if (bits == 0 || bits > 57) {
            return false;
        }
        const unsigned end = offset_ + bits;
        const unsigned bytes = (end + 7) / 8;
        if (bytes > src_.size() - pos_) {
            return false;
        }
        const auto word = detail::load_low(src_.data() + pos_, bytes);
        value = (word >> offset_) & ((std::uint64_t{1} << bits) - 1);
        pos_ += end / 8;
        offset_ = end % 8;
        return true;
    }

    [[nodiscard]] std::size_t bits_read() const noexcept { return pos_ * 8 + offset_; }

private:
    std::span<const std::uint8_t> src_;
    std::size_t pos_ = 0;
    unsigned offset_ = 0;
};

[[nodiscard]] constexpr std::uint64_t zigzag_encode(std::int64_t x) noexcept {
    return (static_cast<std::uint64_t>(x) << 1) ^ (0 - static_cast<std::uint64_t>(x < 0));
}

[[nodiscard]] constexpr std::int64_t zigzag_decode(std::uint64_t x) noexcept {
    return static_cast<std::int64_t>((x >> 1) ^ (0 - (x & 1)));
}

[[nodiscard]] constexpr unsigned varint_size(std::uint64_t x) noexcept {
    return (static_cast<unsigned>(std::bit_width(x | 1)) + 6) / 7;
}

// Return the number of bytes written/consumed, or zero on failure.
// Decoders read one canonical value, leaving any following bytes for the caller.
[[nodiscard]] inline std::size_t encode_varint_u64(std::uint64_t x,
                                                    std::span<std::uint8_t> dst) noexcept {
    if (dst.size() < varint_size(x)) {
        return 0;
    }
    std::size_t i = 0;
    while (x >= 128) {
        dst[i++] = static_cast<std::uint8_t>(x | 0x80);
        x >>= 7;
    }
    dst[i] = static_cast<std::uint8_t>(x);
    return i + 1;
}

[[nodiscard]] inline std::size_t decode_varint_u64(std::span<const std::uint8_t> src,
                                                    std::uint64_t& x) noexcept {
    std::uint64_t result = 0;
    for (unsigned i = 0; i < 10 && i < src.size(); ++i) {
        const auto byte = src[i];
        if (i == 9 && byte > 1) {
            return 0; // Only bit 63 remains, with no continuation.
        }
        result |= std::uint64_t{byte & 0x7fu} << (7 * i);
        if (byte < 128) {
            if (i != 0 && byte == 0) {
                return 0;
            }
            x = result;
            return i + 1;
        }
    }
    return 0;
}

[[nodiscard]] inline std::size_t encode_varint_i64(std::int64_t x,
                                                    std::span<std::uint8_t> dst) noexcept {
    return encode_varint_u64(zigzag_encode(x), dst);
}

[[nodiscard]] inline std::size_t decode_varint_i64(std::span<const std::uint8_t> src,
                                                    std::int64_t& x) noexcept {
    std::uint64_t value;
    const auto n = decode_varint_u64(src, value);
    if (n != 0) {
        x = zigzag_decode(value);
    }
    return n;
}

} // namespace vbs
