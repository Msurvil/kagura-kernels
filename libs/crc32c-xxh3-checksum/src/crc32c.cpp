// SPDX-License-Identifier: MIT
#include "internal.hpp"
#include "gf2.hpp"

namespace checksum {
namespace {

constexpr auto make_slices() noexcept {
    std::array<std::array<std::uint32_t, 256>, 8> tables{};
    for (unsigned b = 0; b < 256; ++b) {
        std::uint32_t r = b;
        for (auto& table : tables) {
            r = detail::zero_byte(r);
            table[b] = r;
        }
    }
    return tables;
}

constexpr auto slices = make_slices();

std::uint32_t crc_scalar(std::uint32_t state, const std::byte* p, std::size_t n) noexcept {
    while (n >= 8) {
        const auto v = detail::read_le<std::uint64_t>(p) ^ state;
        state = slices[7][v & 255] ^ slices[6][(v >> 8) & 255] ^
                slices[5][(v >> 16) & 255] ^ slices[4][(v >> 24) & 255] ^
                slices[3][(v >> 32) & 255] ^ slices[2][(v >> 40) & 255] ^
                slices[1][(v >> 48) & 255] ^ slices[0][v >> 56];
        p += 8;
        n -= 8;
    }
    while (n > 0) {
        state = (state >> 8) ^ slices[0][(state ^ std::to_integer<unsigned>(*p++)) & 255];
        --n;
    }
    return state;
}

} // namespace

void Crc32cHasher::update(const void* data, std::size_t size) noexcept {
    const auto* p = static_cast<const std::byte*>(data);
#ifdef CHECKSUM_X86_64
    if (backend_ == Crc32cBackend::SSE42) {
        state_ = detail::crc_sse42(state_, p, size);
        return;
    }
#endif
    state_ = crc_scalar(state_, p, size);
}

std::uint32_t crc32c(const void* data, std::size_t size, Crc32cBackend backend) noexcept {
    Crc32cHasher h(backend);
    h.update(data, size);
    return h.finalize();
}

std::uint32_t crc32c_combine(std::uint32_t crc1, std::uint32_t crc2,
                             std::uint64_t len2) noexcept {
    if (len2 == 0) {
        return crc1;
    }
    // powers[i] appends 2^i zero bytes. Build once, independently of the
    // regular hashing path. The initial and final complements cancel.
    static const auto powers = [] {
        std::array<detail::Matrix, 64> maps{};
        maps[0] = detail::byte_matrix();
        for (std::size_t i = 1; i < maps.size(); ++i) {
            maps[i] = detail::square(maps[i - 1]);
        }
        return maps;
    }();
    for (unsigned i = 0; len2; ++i, len2 >>= 1) {
        if (len2 & 1) {
            crc1 = detail::apply_matrix(powers[i], crc1);
        }
    }
    return crc1 ^ crc2;
}

} // namespace checksum
