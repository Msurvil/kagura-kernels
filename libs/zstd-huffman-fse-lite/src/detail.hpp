// SPDX-License-Identifier: MIT
#pragma once

#include <zhl/entropy.hpp>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

namespace zhl::detail {

inline constexpr unsigned max_log = 12;
using Histogram = std::array<std::uint32_t, 256>;

struct Alphabet {
    std::array<std::uint8_t, 256> symbols{};
    unsigned count = 0;

    [[nodiscard]] ByteView view() const { return {symbols.data(), count}; }
};

// The bitstream is a stack of unsigned fields. Write low bits first, then
// append a 1 so the reader can locate the last field without a bit count.
class BitWriter {
public:
    explicit BitWriter(Bytes& out) : out_(out) {}

    void put(unsigned value, unsigned width) {
        bits_ |= (value & ((1u << width) - 1u)) << count_;
        count_ += width;
        while (count_ >= 8) {
            out_.push_back(static_cast<std::uint8_t>(bits_));
            bits_ >>= 8;
            count_ -= 8;
        }
    }

    void finish() {
        out_.push_back(static_cast<std::uint8_t>(bits_ | (1u << count_)));
    }

private:
    Bytes& out_;
    unsigned bits_ = 0;
    unsigned count_ = 0;
};

class BitReader {
public:
    // The caller checks for a nonempty stream and a nonzero last byte.
    explicit BitReader(ByteView src)
        : src_(src), pos_(src.size() - 1), bits_(src.back()),
          count_(static_cast<unsigned>(std::bit_width(bits_)) - 1u) {}

    // Missing low bits are zero only for the last Huffman lookup. The
    // selected code must still consume no more bits than actually exist.
    [[nodiscard]] unsigned peek(unsigned width) {
        while (count_ < width && pos_ != 0) {
            bits_ = (bits_ << 8) | src_[--pos_];
            count_ += 8;
        }
        const unsigned value = count_ < width ? bits_ << (width - count_)
                                              : bits_ >> (count_ - width);
        return value & ((1u << width) - 1u);
    }

    [[nodiscard]] bool drop(unsigned width) {
        if (width > count_) return false;
        count_ -= width;
        return true;
    }

    [[nodiscard]] bool read(unsigned width, unsigned& value) {
        value = peek(width);
        return drop(width);
    }

    [[nodiscard]] std::size_t remaining() const { return pos_ * 8 + count_; }

private:
    ByteView src_;
    std::size_t pos_;
    unsigned bits_;
    unsigned count_;
};

void encode_huffman(ByteView input, const Histogram& counts, ByteView symbols,
                    unsigned width, BitWriter& writer);
bool decode_huffman(BitReader& reader, ByteView symbols, unsigned width,
                    std::size_t size, Bytes& output);

void encode_tans(ByteView input, const Histogram& counts, ByteView symbols,
                 unsigned log, BitWriter& writer);
bool decode_tans(BitReader& reader, ByteView symbols, unsigned log,
                 std::size_t size, Bytes& output);

} // namespace zhl::detail
