// SPDX-License-Identifier: MIT
#include "detail.hpp"

#include <algorithm>
#include <stdexcept>

namespace zhl {
namespace {
using namespace detail;

enum class Kind : std::uint8_t { huffman = 0x48, tans = 0x54 };
constexpr unsigned version = 0x10;
constexpr unsigned raw = 0;
constexpr unsigned rle = 15;
constexpr std::size_t header_size = 6;
constexpr std::size_t checksum_size = 4;

void append_u32(Bytes& dst, std::uint32_t value) {
    for (unsigned shift = 0; shift < 32; shift += 8)
        dst.push_back(static_cast<std::uint8_t>(value >> shift));
}

std::uint32_t read_u32(ByteView src) {
    std::uint32_t result = 0;
    for (unsigned i = 0; i < 4; ++i)
        result |= std::uint32_t{src[i]} << (8 * i);
    return result;
}

// FNV-1a catches accidental corruption, including damage to the size field.
std::uint32_t checksum(ByteView data) {
    std::uint32_t hash = 2166136261u;
    for (auto byte : data) hash = (hash ^ byte) * 16777619u;
    return hash;
}

void write_alphabet(Bytes& frame, ByteView symbols) {
    frame.push_back(static_cast<std::uint8_t>(symbols.size() - 1));
    if (symbols.size() < 32) {
        frame.insert(frame.end(), symbols.begin(), symbols.end());
    } else {
        std::array<std::uint8_t, 32> bitmap{};
        for (auto s : symbols)
            bitmap[s / 8] |= static_cast<std::uint8_t>(1u << (s % 8));
        frame.insert(frame.end(), bitmap.begin(), bitmap.end());
    }
}

bool read_alphabet(ByteView& body, Alphabet& alphabet, unsigned width, std::size_t size) {
    if (body.empty()) return false;
    const unsigned count = body[0] + 1u;
    if (count < 2 || count > (1u << width) || count > size) return false;
    const unsigned bytes = std::min(count, 32u);
    if (body.size() <= 1 + bytes) return false;
    if (count < 32) {
        for (unsigned i = 0; i < count; ++i) {
            if (i && body[i] >= body[i + 1]) return false;
            alphabet.symbols[i] = body[i + 1];
        }
        alphabet.count = count;
    } else {
        for (unsigned i = 0; i < 256; ++i) {
            if (body[1 + i / 8] & (1u << (i % 8)))
                alphabet.symbols[alphabet.count++] = static_cast<std::uint8_t>(i);
        }
        if (alphabet.count != count) return false;
    }
    body = body.subspan(1 + bytes);
    return true;
}

Bytes encode_frame(Kind kind, ByteView input, unsigned width) {
    if (input.size() > max_block_size) throw std::length_error("block exceeds 64 MiB");

    Histogram counts{};
    for (auto s : input) ++counts[s];
    Alphabet alphabet;
    for (unsigned i = 0; i < counts.size(); ++i)
        if (counts[i]) alphabet.symbols[alphabet.count++] = static_cast<std::uint8_t>(i);

    Bytes frame;
    frame.push_back(static_cast<std::uint8_t>(kind));
    frame.push_back(static_cast<std::uint8_t>(version | width));
    append_u32(frame, static_cast<std::uint32_t>(input.size()));

    if (alphabet.count == 1) {
        frame[1] = version | rle;
        frame.push_back(input.front());
    } else {
        if (alphabet.count >= 2 && alphabet.count <= (1u << width)) {
            write_alphabet(frame, alphabet.view());
            BitWriter writer(frame);
            if (kind == Kind::huffman)
                encode_huffman(input, counts, alphabet.view(), width, writer);
            else
                encode_tans(input, counts, alphabet.view(), width, writer);
            writer.finish();
        }
        if (frame.size() == header_size || frame.size() >= header_size + input.size()) {
            frame.resize(header_size);
            frame[1] = version | raw;
            if (!input.empty()) frame.insert(frame.end(), input.begin(), input.end());
        }
    }
    append_u32(frame, checksum(frame));
    return frame;
}

std::optional<Bytes> decode_frame(Kind kind, ByteView frame, std::size_t limit) {
    if (frame.size() < header_size + checksum_size ||
        frame[0] != static_cast<std::uint8_t>(kind) || (frame[1] & 0xf0u) != version)
        return std::nullopt;
    const std::size_t size = read_u32(frame.subspan(2));
    const unsigned mode = frame[1] & 15u;
    if (size > max_block_size || size > limit || frame.size() > header_size + size + checksum_size)
        return std::nullopt;
    const auto data = frame.first(frame.size() - checksum_size);
    if (checksum(data) != read_u32(frame.last(checksum_size))) return std::nullopt;

    auto body = data.subspan(header_size);
    if (mode == raw) {
        if (body.size() != size) return std::nullopt;
        return Bytes(body.begin(), body.end());
    }
    if (mode == rle) {
        if (size == 0 || body.size() != 1) return std::nullopt;
        return Bytes(size, body.front());
    }

    Alphabet alphabet;
    if (mode > max_log || !read_alphabet(body, alphabet, mode, size) || body.back() == 0)
        return std::nullopt;
    BitReader reader(body);
    Bytes output;
    const bool valid = kind == Kind::huffman
        ? decode_huffman(reader, alphabet.view(), mode, size, output)
        : decode_tans(reader, alphabet.view(), mode, size, output);
    if (!valid || reader.remaining() != 0) return std::nullopt;
    return output;
}
} // namespace

HuffmanCodec::HuffmanCodec(unsigned max_bits) : max_bits_(max_bits) {
    if (max_bits == 0 || max_bits > detail::max_log)
        throw std::invalid_argument("max_bits must be in [1, 12]");
}

Bytes HuffmanCodec::encode(ByteView input) const {
    return encode_frame(Kind::huffman, input, max_bits_);
}

std::optional<Bytes> HuffmanCodec::decode(ByteView frame, std::size_t limit) {
    return decode_frame(Kind::huffman, frame, limit);
}

TansCodec::TansCodec(unsigned table_log) : table_log_(table_log) {
    if (table_log == 0 || table_log > detail::max_log)
        throw std::invalid_argument("table_log must be in [1, 12]");
}

Bytes TansCodec::encode(ByteView input) const {
    return encode_frame(Kind::tans, input, table_log_);
}

std::optional<Bytes> TansCodec::decode(ByteView frame, std::size_t limit) {
    return decode_frame(Kind::tans, frame, limit);
}

} // namespace zhl
