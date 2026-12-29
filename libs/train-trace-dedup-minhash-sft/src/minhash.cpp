#include "trace_dedup/minhash.hpp"
#include "tokens.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace trace_dedup {
namespace {

struct ByteCursor {
    std::string_view bytes;
    bool next(Shingle& value) noexcept {
        if (bytes.empty()) return false;
        value = detail::byte(bytes.front()) + 1U;
        bytes.remove_prefix(1);
        return true;
    }
};

struct TokenCursor {
    detail::Tokens tokens;
    bool next(Shingle& value) noexcept {
        const auto token = tokens.next();
        if (token.empty()) return false;
        value = hash64(token);
        return true;
    }
};

// Two cursors revisit each unit at most twice, without allocating a k-element ring.
template<class Cursor>
std::span<const Shingle> windows(Cursor right, std::span<Shingle> storage, std::size_t k) {
    constexpr Shingle base = 0xa651cadf4576e9d5ULL;
    auto left = right;
    Shingle rolling = 0;
    Shingle power = 1;
    Shingle value{};
    std::size_t length = 0;
    while (length < k && right.next(value)) {
        rolling = rolling * base + value;
        power *= base;
        ++length;
    }
    if (length == 0) return {};

    const auto salt = detail::mix(length);
    std::size_t count = 0;
    for (;;) {
        if (count == storage.size()) throw std::length_error("shingle buffer full");
        storage[count++] = detail::mix(rolling ^ salt);
        if (!right.next(value)) break;
        Shingle outgoing{};
        left.next(outgoing);
        rolling = rolling * base + value - power * outgoing;
    }
    const auto keys = storage.first(count);
    std::sort(keys.begin(), keys.end());
    const auto unique_end = std::unique(keys.begin(), keys.end());
    return keys.first(static_cast<std::size_t>(unique_end - keys.begin()));
}

} // namespace

std::span<const Shingle> shingles_into(std::string_view normalized, std::span<Shingle> storage,
                                      Shingling options) {
    if (options.k == 0) throw std::invalid_argument("k must be positive");
    if (options.unit == Unit::byte) return windows(ByteCursor{normalized}, storage, options.k);
    if (options.unit == Unit::token) {
        return windows(TokenCursor{detail::Tokens(normalized)}, storage, options.k);
    }
    throw std::invalid_argument("unknown shingle unit");
}

double jaccard(std::span<const Shingle> left, std::span<const Shingle> right) noexcept {
    std::size_t i = 0;
    std::size_t j = 0;
    std::size_t common = 0;
    while (i < left.size() && j < right.size()) {
        if (left[i] < right[j]) {
            ++i;
        } else if (left[i] > right[j]) {
            ++j;
        } else {
            ++i;
            ++j;
            ++common;
        }
    }
    const auto total = left.size() - common + right.size();
    return total == 0 ? 1.0 : static_cast<double>(common) / static_cast<double>(total);
}

MinHasher::MinHasher(std::uint64_t seed) noexcept {
    auto draw = [&] { return detail::mix(seed += 0x9e3779b97f4a7c15ULL); };
    for (std::size_t i = 0; i < num_hashes; ++i) {
        a_[i] = static_cast<std::uint32_t>(1 + draw() % (prime - 1));
        b_[i] = static_cast<std::uint32_t>(draw() % prime);
    }
}

Signature MinHasher::signature(std::span<const Shingle> set) const noexcept {
    Signature minima;
    minima.fill(std::numeric_limits<std::uint32_t>::max());
    for (auto key : set) {
        const std::uint64_t x = key % prime;
        for (std::size_t i = 0; i < num_hashes; ++i) {
            // (p - 1)^2 + (p - 1) fits in 64 bits for this prime.
            const auto h = static_cast<std::uint32_t>((a_[i] * x + b_[i]) % prime);
            minima[i] = std::min(minima[i], h);
        }
    }
    return minima;
}

double MinHasher::estimate(const Signature& left, const Signature& right) noexcept {
    std::size_t equal = 0;
    for (std::size_t i = 0; i < num_hashes; ++i) equal += left[i] == right[i];
    return static_cast<double>(equal) / num_hashes;
}

} // namespace trace_dedup
