#include "mxr/format.hpp"

#include <bit>
#include <cstring>
#include <limits>
#include <stdexcept>

#if !defined(MXR_PORTABLE) && (defined(__x86_64__) || defined(_M_X64))
#include <nmmintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#endif
#endif

namespace mxr {
namespace {

constexpr auto make_table() {
    std::array<std::array<std::uint32_t, 256>, 8> table{};
    for (std::uint32_t i = 0; i < 256; ++i) {
        auto v = i;
        for (int bit = 0; bit < 8; ++bit)
            v = (v >> 1) ^ ((v & 1) ? 0x82f63b78u : 0u);
        table[0][i] = v;
    }
    for (std::size_t slice = 1; slice < table.size(); ++slice) {
        for (std::size_t i = 0; i < 256; ++i) {
            const auto v = table[slice - 1][i];
            table[slice][i] = table[0][v & 255] ^ (v >> 8);
        }
    }
    return table;
}
constexpr auto table = make_table();

std::uint32_t portable_crc(Bytes data, std::uint32_t crc) noexcept {
    while (data.size() >= 8) {
        const auto* p = reinterpret_cast<const unsigned char*>(data.data());
        crc = table[7][(crc ^ p[0]) & 255] ^ table[6][((crc >> 8) ^ p[1]) & 255] ^
              table[5][((crc >> 16) ^ p[2]) & 255] ^ table[4][(crc >> 24) ^ p[3]] ^
              table[3][p[4]] ^ table[2][p[5]] ^ table[1][p[6]] ^ table[0][p[7]];
        data = data.subspan(8);
    }
    for (auto b : data)
        crc = (crc >> 8) ^ table[0][(crc ^ std::to_integer<unsigned>(b)) & 255];
    return crc;
}

#if !defined(MXR_PORTABLE) && (defined(__x86_64__) || defined(_M_X64))
bool has_crc() noexcept {
#ifdef _MSC_VER
    int regs[4]{};
    __cpuid(regs, 1);
    return (regs[2] & (1 << 20)) != 0;
#else
    return __builtin_cpu_supports("sse4.2");
#endif
}

#if !defined(_MSC_VER) || defined(__clang__)
__attribute__((target("sse4.2")))
#endif
std::uint32_t native_crc(Bytes data, std::uint32_t crc) noexcept {
    std::uint64_t acc = crc;
    while (data.size() >= 8) {
        std::uint64_t word;
        std::memcpy(&word, data.data(), 8);
        acc = _mm_crc32_u64(acc, word);
        data = data.subspan(8);
    }
    return portable_crc(data, static_cast<std::uint32_t>(acc));
}
#endif

constexpr auto magic = std::bit_cast<std::array<std::byte, 4>>(
    std::array<char, 4>{'M', 'X', 'R', '1'});

template<class T>
void put(HeaderBytes& b, std::size_t pos, T value) {
    for (std::size_t i = 0; i < sizeof(T); ++i)
        b[pos + i] = static_cast<std::byte>((value >> (8 * i)) & 255u);
}

template<class T>
T get(const HeaderBytes& b, std::size_t pos) {
    std::uint64_t value = 0;
    for (std::size_t i = 0; i < sizeof(T); ++i)
        value |= std::to_integer<std::uint64_t>(b[pos + i]) << (8 * i);
    return static_cast<T>(value);
}

} // namespace

std::uint32_t crc32c(Bytes bytes, std::uint32_t seed) noexcept {
#if !defined(MXR_PORTABLE) && (defined(__x86_64__) || defined(_M_X64))
    static const auto update = has_crc() ? native_crc : portable_crc;
    return ~update(bytes, ~seed);
#else
    return ~portable_crc(bytes, ~seed);
#endif
}

Header Header::make(Shape shape, std::uint32_t alignment, std::uint64_t metadata_size) {
    if (shape.row_dim == 0 || shape.row_dim % group_size != 0)
        throw std::invalid_argument("row dimension must be a positive multiple of 32");
    if (alignment != 64 && alignment != 4096)
        throw std::invalid_argument("alignment must be 64 or 4096");
    if (metadata_size > std::numeric_limits<std::uint32_t>::max())
        throw std::length_error("metadata exceeds the MXR1 length field");

    const auto width = std::uint64_t{shape.row_dim} + shape.row_dim / group_size;
    const auto stride = (width + alignment - 1) / alignment * alignment;
    constexpr std::uint64_t limit = std::numeric_limits<std::int64_t>::max();
    if (shape.num_rows > (limit - alignment - metadata_size) / stride)
        throw std::length_error("MXR1 exceeds signed 64-bit file offsets");
    const auto end = alignment + shape.num_rows * stride;
    return {shape, alignment, stride, alignment, metadata_size ? end : 0,
            static_cast<std::uint32_t>(metadata_size), 0};
}

HeaderBytes Header::encode() const {
    HeaderBytes b{};
    std::memcpy(b.data(), magic.data(), magic.size());
    put(b, 4, std::uint16_t{1});
    put(b, 6, std::uint16_t{header_bytes});
    put(b, 8, shape.num_rows);
    put(b, 16, shape.row_dim);
    put(b, 20, group_size);
    put(b, 24, row_stride_bytes);
    put(b, 32, alignment);
    put(b, 36, payload_crc32c);
    put(b, 40, payload_offset);
    put(b, 48, metadata_offset);
    put(b, 56, metadata_size);
    put(b, 60, crc32c(Bytes{b}.first(60)));
    return b;
}

Header Header::decode(const HeaderBytes& b) {
    if (std::memcmp(b.data(), magic.data(), magic.size()) != 0 ||
        get<std::uint16_t>(b, 4) != 1 || get<std::uint16_t>(b, 6) != header_bytes ||
        get<std::uint32_t>(b, 20) != group_size)
        throw std::invalid_argument("unsupported MXR1 header");
    if (get<std::uint32_t>(b, 60) != crc32c(Bytes{b}.first(60)))
        throw std::invalid_argument("MXR1 header CRC32C mismatch");

    auto h = make({get<std::uint64_t>(b, 8), get<std::uint32_t>(b, 16)},
                  get<std::uint32_t>(b, 32), get<std::uint32_t>(b, 56));
    if (get<std::uint64_t>(b, 24) != h.row_stride_bytes ||
        get<std::uint64_t>(b, 40) != h.payload_offset ||
        get<std::uint64_t>(b, 48) != h.metadata_offset)
        throw std::invalid_argument("inconsistent MXR1 layout");
    h.payload_crc32c = get<std::uint32_t>(b, 36);
    return h;
}

} // namespace mxr
