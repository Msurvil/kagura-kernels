// SPDX-License-Identifier: MIT
#include "bloom_xor_filter_simd.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace bxf {
namespace {

constexpr std::uint64_t max_slots = (std::numeric_limits<std::uint32_t>::max)();
constexpr std::uint64_t seed_step = 0x9e3779b97f4a7c15ULL;

// Round 1.23*n + 32 up to a multiple of three, with slack for small graphs.
constexpr std::uint64_t segment_length(std::uint32_t n) noexcept {
    return n == 0 ? 0 : (123ULL * n + 3200 + 299) / 300;
}

template<class T>
bool peel(std::span<const std::uint64_t> keys, std::uint64_t seed, std::uint32_t length,
          std::vector<T>& cells) {
    const auto slots = 3 * length;
    std::vector<std::uint32_t> degree(slots);
    std::vector<std::uint64_t> hashes(slots);
    for (const auto key : keys) {
        const auto hash = detail::mix(key + seed);
        for (const auto i : detail::positions(hash, length)) {
            ++degree[i];
            hashes[i] ^= hash;
        }
    }

    // Every vertex enters the queue at most once as its degree falls to one.
    std::vector<std::uint32_t> queue;
    queue.reserve(slots);
    for (std::uint32_t i = 0; i < slots; ++i) {
        if (degree[i] == 1) {
            queue.push_back(i);
        }
    }
    std::size_t peeled = 0;
    for (std::size_t next = 0; next < queue.size(); ++next) {
        const auto pivot = queue[next];
        if (degree[pivot] == 0) {
            continue; // Another singleton already removed this edge.
        }
        // Compact pivots into the consumed prefix. Each pivot keeps the hash
        // of its last edge so the reverse pass needs no extra edge storage.
        queue[peeled++] = pivot;
        const auto hash = hashes[pivot];
        for (const auto i : detail::positions(hash, length)) {
            if (i != pivot) {
                hashes[i] ^= hash;
                if (--degree[i] == 1) {
                    queue.push_back(i);
                }
            }
        }
    }
    if (peeled != keys.size()) {
        return false;
    }

    cells.assign(slots, T{0});
    while (peeled != 0) {
        const auto pivot = queue[--peeled];
        const auto hash = hashes[pivot];
        const auto [a, b, c] = detail::positions(hash, length);
        // The pivot is still zero. Solve this edge's XOR equation for it.
        cells[pivot] = static_cast<T>(detail::fingerprint<T>(hash) ^ cells[a] ^ cells[b] ^ cells[c]);
    }
    return true;
}

// Wire format v1 has a 28-byte little-endian header and a 4-byte checksum.
constexpr std::uint32_t magic = 0x524f5842U; // BXOR
constexpr std::size_t header_bytes = 28;
constexpr std::size_t overhead = header_bytes + 4;

template<class UInt>
void append(std::vector<std::byte>& out, UInt value) {
    for (std::size_t i = 0; i < sizeof(UInt); ++i) {
        out.push_back(static_cast<std::byte>((value >> (8 * i)) & 0xffU));
    }
}

template<class UInt>
UInt read(std::span<const std::byte> data, std::size_t offset) noexcept {
    std::uint64_t value = 0;
    for (std::size_t i = 0; i < sizeof(UInt); ++i) {
        value |= std::to_integer<std::uint64_t>(data[offset + i]) << (8 * i);
    }
    return static_cast<UInt>(value);
}

std::uint32_t checksum(std::span<const std::byte> bytes) noexcept {
    std::uint32_t value = 2166136261U;
    for (auto byte : bytes) {
        value = (value ^ std::to_integer<std::uint32_t>(byte)) * 16777619U;
    }
    return value;
}

} // namespace

template<class T>
XorFilter<T>::XorFilter(std::span<const std::uint64_t> keys) {
    if (keys.empty()) {
        return;
    }
    std::vector<std::uint64_t> unique(keys.begin(), keys.end());
    std::sort(unique.begin(), unique.end());
    unique.erase(std::unique(unique.begin(), unique.end()), unique.end());
    if (unique.size() > max_slots) {
        throw std::length_error("too many distinct XOR keys");
    }
    count_ = static_cast<std::uint32_t>(unique.size());
    const auto length = segment_length(count_);
    if (3 * length > max_slots) {
        throw std::length_error("too many XOR slots");
    }
    length_ = static_cast<std::uint32_t>(length);
    for (unsigned attempt = 0; attempt < 128; ++attempt) {
        seed_ += seed_step;
        if (peel(unique, seed_, length_, cells_)) {
            return;
        }
    }
    throw std::runtime_error("could not peel XOR graph after 128 seeds");
}

template<class T>
std::vector<std::byte> XorFilter<T>::serialize() const {
    std::vector<std::byte> out;
    if (payload_bytes() > out.max_size() - overhead) {
        throw std::length_error("XOR snapshot too large");
    }
    out.reserve(overhead + payload_bytes());
    append(out, magic);
    append(out, std::uint8_t{1});
    append(out, std::uint8_t{sizeof(T)});
    append(out, std::uint16_t{0});
    append(out, static_cast<std::uint64_t>(count_));
    append(out, seed_);
    append(out, length_);
    for (std::uint32_t i = 0; i < 3 * length_; ++i) {
        append(out, cells_[i]);
    }
    append(out, checksum(out));
    return out;
}

template<class T>
XorFilter<T> XorFilter<T>::deserialize(std::span<const std::byte> bytes) {
    if (bytes.size() < overhead || read<std::uint32_t>(bytes, 0) != magic ||
        bytes[4] != std::byte{1} || bytes[5] != std::byte{sizeof(T)} ||
        read<std::uint16_t>(bytes, 6) != 0) {
        throw std::invalid_argument("invalid XOR header or fingerprint width");
    }
    const auto count = read<std::uint64_t>(bytes, 8);
    const auto seed = read<std::uint64_t>(bytes, 16);
    const auto length = read<std::uint32_t>(bytes, 24);
    if (count > max_slots || length > max_slots / 3 ||
        length != segment_length(static_cast<std::uint32_t>(count)) ||
        (count == 0) != (seed == 0) || bytes.size() - overhead != 3ULL * length * sizeof(T)) {
        throw std::invalid_argument("inconsistent XOR dimensions or seed");
    }
    const auto end = bytes.size() - 4;
    if (checksum(bytes.first(end)) != read<std::uint32_t>(bytes, end)) {
        throw std::invalid_argument("XOR checksum mismatch");
    }

    XorFilter filter;
    filter.count_ = static_cast<std::uint32_t>(count);
    filter.seed_ = seed;
    filter.length_ = length;
    if (length != 0) {
        filter.cells_.resize(3 * length);
        for (std::size_t i = 0; i < filter.cells_.size(); ++i) {
            filter.cells_[i] = read<T>(bytes, header_bytes + i * sizeof(T));
        }
    }
    return filter;
}

template class XorFilter<std::uint8_t>;
template class XorFilter<std::uint16_t>;

} // namespace bxf
