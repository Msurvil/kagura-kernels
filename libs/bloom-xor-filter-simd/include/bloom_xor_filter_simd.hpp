// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace bxf {

class BlockedBloomFilter {
public:
    enum class Backend { Auto, Scalar, AVX2 };

    // Capacity controls space and false positives. Inserts never resize the filter.
    explicit BlockedBloomFilter(std::size_t expected_keys, Backend backend = Backend::Auto,
                                std::size_t bits_per_key = 12);
    void insert(std::uint64_t key) noexcept;
    [[nodiscard]] bool contains(std::uint64_t key) const noexcept;

    [[nodiscard]] static bool avx2_available() noexcept;
    [[nodiscard]] Backend backend() const noexcept { return backend_; }
    [[nodiscard]] std::span<const std::byte> bytes() const noexcept {
        return std::as_bytes(std::span{blocks_});
    }
    [[nodiscard]] std::size_t payload_bytes() const noexcept { return bytes().size(); }

private:
    struct alignas(64) Block {
        std::uint32_t words[16]{};
    };
    static_assert(sizeof(Block) == 64);
    std::vector<Block> blocks_;
    Backend backend_;
};

namespace detail {

// An unsigned permutation keeps distinct keys distinct during XOR peeling.
inline std::uint64_t mix(std::uint64_t x) noexcept {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline std::uint32_t reduce(std::uint64_t hash, std::uint32_t range) noexcept {
    return static_cast<std::uint32_t>(((hash >> 32) * range) >> 32);
}

inline std::array<std::uint32_t, 3> positions(std::uint64_t hash, std::uint32_t length) noexcept {
    return {reduce(hash, length), length + reduce(std::rotl(hash, 21), length),
            2 * length + reduce(std::rotl(hash, 42), length)};
}

template<class T>
inline T fingerprint(std::uint64_t hash) noexcept {
    return static_cast<T>(hash ^ (hash >> 32));
}

} // namespace detail

template<class T>
class XorFilter {
    static_assert(std::is_same_v<T, std::uint8_t> || std::is_same_v<T, std::uint16_t>);

public:
    XorFilter() = default;
    explicit XorFilter(std::span<const std::uint64_t> keys);

    XorFilter(const XorFilter&) = default;
    // Leave the source with its own valid empty sentinel.
    XorFilter(XorFilter&& other) : XorFilter() { swap(other); }
    XorFilter& operator=(XorFilter other) noexcept {
        swap(other);
        return *this;
    }

    [[nodiscard]] bool contains(std::uint64_t key) const noexcept {
        const auto hash = detail::mix(key + seed_);
        const auto [a, b, c] = detail::positions(hash, length_);
        const auto actual = static_cast<T>(cells_[a] ^ cells_[b] ^ cells_[c]);
        // Zero length maps all three reads to the empty sentinel.
        return (static_cast<unsigned>(actual == detail::fingerprint<T>(hash)) &
                static_cast<unsigned>(length_ != 0)) != 0;
    }

    [[nodiscard]] bool empty() const noexcept { return count_ == 0; }
    [[nodiscard]] std::size_t size() const noexcept { return count_; }
    [[nodiscard]] std::size_t payload_bytes() const noexcept {
        return static_cast<std::size_t>(length_) * 3 * sizeof(T);
    }
    [[nodiscard]] std::vector<std::byte> serialize() const;
    [[nodiscard]] static XorFilter deserialize(std::span<const std::byte> bytes);

private:
    void swap(XorFilter& other) noexcept {
        cells_.swap(other.cells_);
        std::swap(seed_, other.seed_);
        std::swap(length_, other.length_);
        std::swap(count_, other.count_);
    }

    std::vector<T> cells_{T{0}};
    std::uint64_t seed_ = 0;
    std::uint32_t length_ = 0;
    std::uint32_t count_ = 0;
};

using XorFilter8 = XorFilter<std::uint8_t>;
using XorFilter16 = XorFilter<std::uint16_t>;

} // namespace bxf
