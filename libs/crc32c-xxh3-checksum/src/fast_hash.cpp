// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <algorithm>

namespace checksum {
namespace {

constexpr detail::Lanes initial{
    0xcbbb9d5dc1059ed9ULL, 0x629a292a367cd507ULL,
    0x9159015a3070dd17ULL, 0x152fecd8f70e5939ULL,
    0x67332667ffc00b31ULL, 0x8eb44a8768581511ULL,
    0xdb0c2e0d64f98fa7ULL, 0x47b5481dbefa4fa5ULL,
};

void stripes_scalar(detail::Lanes& lanes, const std::byte* p, std::size_t count) noexcept {
    for (std::size_t stripe = 0; stripe < count; ++stripe, p += 64) {
        detail::Lanes words;
        for (std::size_t i = 0; i < 8; ++i) {
            words[i] = detail::read_le<std::uint64_t>(p + i * 8) ^ detail::keys[i];
        }
        for (std::size_t i = 0; i < 8; ++i) {
            // Each word enters two lanes, once intact and once as a widened
            // product. Rotate the running sum to preserve stripe order.
            const auto product = (words[i] & 0xffffffffu) * (words[i] >> 32);
            lanes[i] = std::rotl(lanes[i] + words[i ^ 1], 23) ^ product;
        }
    }
}

void stripes(FastHashBackend backend, detail::Lanes& lanes,
             const std::byte* p, std::size_t count) noexcept {
#ifdef CHECKSUM_X86_64
    if (backend == FastHashBackend::AVX2) {
        detail::stripes_avx2(lanes, p, count);
        return;
    }
#else
    (void)backend;
#endif
    stripes_scalar(lanes, p, count);
}

std::uint64_t fold(std::uint64_t a, std::uint64_t b) noexcept {
    return (a ^ std::rotl(b * detail::keys[1], 29)) * detail::keys[3];
}

std::uint64_t avalanche(std::uint64_t x) noexcept {
    x ^= x >> 31;
    x *= detail::keys[2];
    x ^= x >> 27;
    x *= detail::keys[5];
    return x ^ (x >> 32);
}

} // namespace

void FastHash64::reset() noexcept {
    length_ = 0;
    lanes_ = initial;
}

void FastHash64::update(const void* data, std::size_t size) noexcept {
    if (size == 0) {
        return;
    }
    const auto* p = static_cast<const std::byte*>(data);
    const auto used = static_cast<std::size_t>(length_ % 64);
    length_ += size;
    if (used) {
        const auto take = std::min(size, 64 - used);
        std::memcpy(tail_.data() + used, p, take);
        if (used + take < 64) {
            return;
        }
        stripes(backend_, lanes_, tail_.data(), 1);
        p += take;
        size -= take;
    }
    if (size >= 64) {
        stripes(backend_, lanes_, p, size / 64);
        p += size - size % 64;
        size %= 64;
    }
    if (size) {
        std::memcpy(tail_.data(), p, size);
    }
}

std::uint64_t FastHash64::finalize() const noexcept {
    const auto& s = lanes_;
    const auto left = fold(fold(s[0], s[4]), fold(s[1], s[5]));
    const auto right = fold(fold(s[2], s[6]), fold(s[3], s[7]));
    auto h = fold(left, right) ^ (length_ * detail::keys[6]);

    const auto* p = tail_.data();
    auto n = static_cast<std::size_t>(length_ % 64);
    while (n >= 8) {
        h = fold(h, detail::read_le<std::uint64_t>(p));
        p += 8;
        n -= 8;
    }
    if (n) {
        std::uint64_t last = 0;
        for (std::size_t i = 0; i < n; ++i) {
            last |= std::to_integer<std::uint64_t>(p[i]) << (i * 8);
        }
        h = fold(h, last);
    }
    return avalanche(h);
}

std::uint64_t fast_hash64(const void* data, std::size_t size, FastHashBackend backend) noexcept {
    FastHash64 h(backend);
    h.update(data, size);
    return h.finalize();
}

} // namespace checksum
