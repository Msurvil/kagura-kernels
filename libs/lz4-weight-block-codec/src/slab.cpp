// SPDX-License-Identifier: MIT
#include <lz4_weight/codec.hpp>

#include <algorithm>
#include <array>

namespace lz4_weight {
namespace {

constexpr std::array<std::uint8_t, 4> magic{'L', '4', 'W', '1'};
constexpr std::size_t checksum_offset = 10;
static_assert(checksum_offset + 4 == slab_header_size);

void store32(std::uint8_t* p, std::uint32_t v) noexcept {
    for (unsigned i = 0; i < 4; ++i) p[i] = static_cast<std::uint8_t>(v >> (8 * i));
}

std::uint32_t load32(const std::uint8_t* p) noexcept {
    std::uint32_t v = 0;
    for (unsigned i = 0; i < 4; ++i) v |= std::uint32_t{p[i]} << (8 * i);
    return v;
}

// Slicing by eight lets the eight table lookups run independently. Row k
// accounts for one byte followed by k zero bytes in the CRC-32C recurrence.
constexpr auto crc_table = [] {
    std::array<std::array<std::uint32_t, 256>, 8> table{};
    for (std::uint32_t i = 0; i < 256; ++i) {
        auto crc = i;
        for (int bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ ((crc & 1u) ? 0x82f63b78u : 0u);
        table[0][i] = crc;
    }
    for (std::size_t k = 1; k < table.size(); ++k) {
        for (std::size_t i = 0; i < 256; ++i) {
            const auto crc = table[k - 1][i];
            table[k][i] = table[0][crc & 255u] ^ (crc >> 8);
        }
    }
    return table;
}();

// CRC-32C over the metadata and encoded block, excluding the checksum itself.
std::uint32_t checksum(Input slab) noexcept {
    std::uint32_t crc = 0xffffffffu;
    for (auto part : {slab.first(checksum_offset), slab.subspan(slab_header_size)}) {
        while (part.size() >= 8) {
            const auto a = load32(part.data()) ^ crc;
            const auto b = load32(part.data() + 4);
            crc = crc_table[7][a & 255u] ^ crc_table[6][(a >> 8) & 255u] ^
                  crc_table[5][(a >> 16) & 255u] ^ crc_table[4][a >> 24] ^
                  crc_table[3][b & 255u] ^ crc_table[2][(b >> 8) & 255u] ^
                  crc_table[1][(b >> 16) & 255u] ^ crc_table[0][b >> 24];
            part = part.subspan(8);
        }
        for (const auto byte : part)
            crc = crc_table[0][(crc ^ byte) & 255u] ^ (crc >> 8);
    }
    return ~crc;
}

ErrorCode validate(std::size_t size, SlabOptions options) noexcept {
    if (size > max_input_size) return ErrorCode::input_too_large;
    if (options.width == 1) return options.shuffle ? ErrorCode::invalid_width : ErrorCode::ok;
    if (options.width != 2 && options.width != 4) return ErrorCode::invalid_width;
    if (size % options.width != 0) return ErrorCode::incomplete_element;
    return ErrorCode::ok;
}

} // namespace

Result compress_slab(Input src, Bytes dst, HashTable hash, SlabOptions options,
                     Bytes temporary, Backend backend) noexcept {
    const auto status = validate(src.size(), options);
    if (status != ErrorCode::ok) return {status, 0};
    if (dst.size() < slab_header_size) return {ErrorCode::output_too_small, 0};
    if (options.shuffle) {
        if (temporary.size() < src.size()) return {ErrorCode::scratch_too_small, 0};
        const auto error = byte_shuffle(src, temporary, options.width, backend);
        if (error != ErrorCode::ok) return {error, 0};
        src = temporary.first(src.size());
    }
    const auto block = compress_block(src, dst.subspan(slab_header_size), hash);
    if (!block) return block;

    const auto size = slab_header_size + block.bytes_written;
    std::copy(magic.begin(), magic.end(), dst.begin());
    store32(dst.data() + 4, static_cast<std::uint32_t>(src.size()));
    dst[8] = options.width;
    dst[9] = static_cast<std::uint8_t>(options.shuffle);
    store32(dst.data() + checksum_offset, checksum(dst.first(size)));
    return {ErrorCode::ok, size};
}

Result decompress_slab(Input src, Bytes dst, Bytes temporary, Backend backend) noexcept {
    if (src.size() <= slab_header_size || !std::equal(magic.begin(), magic.end(), src.begin()) ||
        src[9] > 1) return {ErrorCode::invalid_header, 0};
    const auto size = load32(src.data() + 4);
    const SlabOptions options{src[8], src[9] == 1};
    const auto status = validate(size, options);
    if (status != ErrorCode::ok) return {status, 0};
    if (checksum(src) != load32(src.data() + checksum_offset))
        return {ErrorCode::checksum_mismatch, 0};
    if (dst.size() < size) return {ErrorCode::output_too_small, 0};
    if (options.shuffle && temporary.size() < size) return {ErrorCode::scratch_too_small, 0};

    auto target = (options.shuffle ? temporary : dst).first(size);
    const auto block = decompress_block(src.subspan(slab_header_size), target);
    if (!block) return block;
    if (block.bytes_written != size) return {ErrorCode::size_mismatch, 0};
    if (options.shuffle) {
        const auto error = byte_unshuffle(target, dst, options.width, backend);
        if (error != ErrorCode::ok) return {error, 0};
    }
    return block;
}

} // namespace lz4_weight
