// SPDX-License-Identifier: MIT
#include <lz4_weight/codec.hpp>

#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>

namespace lz4_weight {
namespace {

constexpr std::size_t min_match = 4;
constexpr std::size_t last_literals = 5;
constexpr std::size_t last_match_distance = 12;
constexpr std::size_t max_offset = 65535;

template<class T>
T load(const std::uint8_t* p) noexcept {
    T value;
    std::memcpy(&value, p, sizeof(value));
    return value;
}

// Five-byte keys favor longer matches on low-entropy exponent planes.
// All probes are at least 12 bytes from the end, so an eight-byte load fits.
std::size_t hash_slot(const std::uint8_t* p) noexcept {
    static_assert(std::has_single_bit(hash_entries));
    const auto word = load<std::uint64_t>(p);
    const auto key = std::endian::native == std::endian::little ? word << 24 : word >> 24;
    return static_cast<std::size_t>((key * 11400714819323198485ull) >>
                                    (64 - std::countr_zero(hash_entries)));
}

// Locate the first differing byte in each word, then handle the short tail.
std::size_t match_end(Input src, std::size_t pos, std::size_t offset) noexcept {
    const auto limit = src.size() - last_literals;
    while (limit - pos >= 8) {
        const auto diff = load<std::uint64_t>(src.data() + pos) ^
                          load<std::uint64_t>(src.data() + pos - offset);
        if (diff != 0) {
            if constexpr (std::endian::native != std::endian::little &&
                          std::endian::native != std::endian::big) break;
            const auto bits = std::endian::native == std::endian::little
                ? std::countr_zero(diff) : std::countl_zero(diff);
            return pos + static_cast<std::size_t>(bits / 8);
        }
        pos += 8;
    }
    while (pos < limit && src[pos] == src[pos - offset]) ++pos;
    return pos;
}

// A nibble of 15 always has an extension, even for an exact multiple of 255.
std::size_t extension_size(std::size_t length) noexcept {
    return length < 15 ? 0 : 1 + (length - 15) / 255;
}

void write_extension(Bytes dst, std::size_t& out, std::size_t length) noexcept {
    if (length < 15) return;
    length -= 15;
    const auto full = length / 255;
    std::memset(dst.data() + out, 255, full);
    out += full;
    dst[out++] = static_cast<std::uint8_t>(length % 255);
}

// Reserve the entire sequence before emitting its first byte.
bool emit(Bytes dst, std::size_t& out, Input literals, std::size_t offset = 0,
          std::size_t match = 0) noexcept {
    const auto n = literals.size();
    const auto extra = match == 0 ? 0 : match - min_match;
    const auto required = 1 + extension_size(n) + n +
                          (match == 0 ? 0 : 2 + extension_size(extra));
    if (required > dst.size() - out) return false;

    dst[out++] = static_cast<std::uint8_t>((std::min<std::size_t>(n, 15) << 4) |
                                          std::min<std::size_t>(extra, 15));
    write_extension(dst, out, n);
    if (n != 0) {
        std::memcpy(dst.data() + out, literals.data(), n);
        out += n;
    }
    if (match != 0) {
        dst[out++] = static_cast<std::uint8_t>(offset);
        dst[out++] = static_cast<std::uint8_t>(offset >> 8);
        write_extension(dst, out, extra);
    }
    return true;
}

ErrorCode read_extension(Input src, std::size_t& in, std::size_t& length) noexcept {
    if (length != 15) return ErrorCode::ok;
    for (;;) {
        if (in == src.size()) return ErrorCode::truncated_length;
        const auto part = src[in++];
        if (length > std::numeric_limits<std::size_t>::max() - part)
            return ErrorCode::length_overflow;
        length += part;
        if (part != 255) return ErrorCode::ok;
    }
}

// Copies must propagate bytes written by the same match when length > offset.
void copy_match(std::uint8_t* dst, std::size_t offset, std::size_t length) noexcept {
    const auto* from = dst - offset;
    if (length <= offset && length <= 8) {
        // A match has at least four bytes. Two fixed-size copies cover 4..8
        // bytes without writing past the match, even at the end of the buffer.
        std::memcpy(dst, from, 4);
        std::memcpy(dst + length - 4, from + length - 4, 4);
    } else if (length <= offset) {
        std::memcpy(dst, from, length);
    } else if (offset == 1) {
        std::memset(dst, *from, length);
    } else {
        // Each iteration doubles the available, non-overlapping prefix.
        while (length > offset) {
            std::memcpy(dst, from, offset);
            dst += offset;
            length -= offset;
            offset *= 2;
        }
        std::memcpy(dst, from, length);
    }
}

} // namespace

Result compress_block(Input src, Bytes dst, HashTable hash) noexcept {
    if (src.size() > max_input_size) return {ErrorCode::input_too_large, 0};
    if (hash.size() < hash_entries) return {ErrorCode::scratch_too_small, 0};

    std::size_t anchor = 0;
    std::size_t out = 0;
    if (src.size() > last_match_distance) {
        // Position zero is a valid initial candidate for every slot.
        std::fill_n(hash.data(), hash_entries, 0u);
        std::size_t pos = 1;
        std::size_t misses = 0;
        while (pos <= src.size() - last_match_distance) {
            const auto word = load<std::uint32_t>(src.data() + pos);
            auto& slot = hash[hash_slot(src.data() + pos)];
            std::size_t ref = slot;
            slot = static_cast<std::uint32_t>(pos);
            const auto offset = pos - ref;
            if (offset > max_offset || load<std::uint32_t>(src.data() + ref) != word) {
                // Sample less frequently in incompressible regions.
                pos += 1 + std::min<std::size_t>(misses++ / 64, 31);
                continue;
            }

            while (pos > anchor && ref != 0 && src[pos - 1] == src[ref - 1]) {
                --pos;
                --ref;
            }
            const auto start = pos;
            pos = match_end(src, start + min_match, offset);
            if (!emit(dst, out, src.subspan(anchor, start - anchor), offset, pos - start))
                return {ErrorCode::output_too_small, 0};
            anchor = pos;
            misses = 0;
            if (pos > src.size() - last_match_distance) break;
            hash[hash_slot(src.data() + pos - 2)] = static_cast<std::uint32_t>(pos - 2);
        }
    }
    if (!emit(dst, out, src.subspan(anchor))) return {ErrorCode::output_too_small, 0};
    return {ErrorCode::ok, out};
}

Result decompress_block(Input src, Bytes dst) noexcept {
    std::size_t in = 0;
    std::size_t out = 0;
    std::size_t last_match = 0;
    while (in < src.size()) {
        const auto token = src[in++];
        std::size_t literals = token >> 4;
        const auto literal_status = read_extension(src, in, literals);
        if (literal_status != ErrorCode::ok) return {literal_status, 0};
        if (literals > src.size() - in) return {ErrorCode::truncated_literals, 0};
        if (literals > dst.size() - out) return {ErrorCode::output_too_small, 0};
        if (literals != 0) {
            std::memcpy(dst.data() + out, src.data() + in, literals);
            in += literals;
            out += literals;
        }
        if (in == src.size()) {
            // An independent block cannot have a match at output position zero.
            if (last_match != 0 && (literals < last_literals ||
                                    out - last_match < last_match_distance))
                return {ErrorCode::invalid_block, 0};
            return {ErrorCode::ok, out};
        }

        if (src.size() - in < 2) return {ErrorCode::truncated_offset, 0};
        const std::size_t offset = src[in] | (std::size_t{src[in + 1]} << 8);
        in += 2;
        if (offset == 0 || offset > out) return {ErrorCode::invalid_offset, 0};

        std::size_t match = token & 15;
        const auto match_status = read_extension(src, in, match);
        if (match_status != ErrorCode::ok) return {match_status, 0};
        if (match > std::numeric_limits<std::size_t>::max() - min_match)
            return {ErrorCode::length_overflow, 0};
        match += min_match;
        if (match > dst.size() - out) return {ErrorCode::output_too_small, 0};
        last_match = out;
        copy_match(dst.data() + out, offset, match);
        out += match;
    }
    // Empty input, or a match with no final literal sequence.
    return {ErrorCode::invalid_block, 0};
}

} // namespace lz4_weight
