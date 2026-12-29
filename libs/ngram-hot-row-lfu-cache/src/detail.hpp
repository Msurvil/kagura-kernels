#pragma once

#include <ngram/hot_row_cache.hpp>

#include <limits>
#include <mutex>

namespace ngram::detail {

using Index = std::uint32_t;
inline constexpr Index none = std::numeric_limits<Index>::max();
inline constexpr Index frequencies = 64;

inline std::uint64_t mix(std::uint64_t x) noexcept {
    x ^= x >> 30;
    x *= 0xd6e8feb86659fd93ULL;
    x ^= x >> 27;
    x *= 0xa3b195354a39b70dULL;
    return x ^ (x >> 32);
}

inline Index sketch_column(RowId id, Index row, Index width) noexcept {
    constexpr std::uint64_t salts[] = {
        0xace72f9331428d4bULL, 0x5b1d993072db5ee1ULL,
        0x8296ae4bae18325fULL, 0x4d506af817ab30d3ULL
    };
    return static_cast<Index>(mix(id ^ salts[row])) & (width - 1);
}

struct Slot {
    RowId id = 0;
    std::uint64_t epoch = 0;
    std::atomic_size_t pins{0};
    Index prev = none;
    Index next = none;
    Index bucket = 0;
};

struct List {
    Index front = none;
    Index back = none;
};

// Sixteen packed counters share a timestamp for lazy halving.
struct Word {
    std::uint64_t counts = 0;
    std::uint64_t epoch = 0;
};

struct alignas(HotRowCache::alignment) Shard {
    std::mutex mutex;
    Slot* slots = nullptr;
    Index* index = nullptr;
    List* lists = nullptr;
    Word* sketch = nullptr;
    std::byte* payload = nullptr;
    std::size_t stride = 0;
    Index capacity = 0;
    Index used = 0;
    Index index_mask = 0;
    Index sketch_width = 0;
    Index window_limit = 0;
    Index protected_limit = 0;
    Index protected_size = 0;
    std::uint64_t occupied = 0;
    std::uint64_t epoch = 0;
    std::uint64_t samples = 0;
    std::uint64_t interval = 0;

    [[nodiscard]] Index home(std::uint64_t hash) const noexcept {
        return static_cast<Index>(hash >> 32) & index_mask;
    }
    [[nodiscard]] Index find(RowId id, std::uint64_t hash) const noexcept;
    void add(Index slot, std::uint64_t hash) noexcept;
    void erase(Index slot) noexcept;

    void record(RowId id, Index slot, std::size_t count) noexcept;
    // Select and unlink a recyclable slot, or return none if it is pinned.
    [[nodiscard]] Index acquire() noexcept;
    void admit(Index slot) noexcept;

private:
    void unlink(Index slot, Index bucket) noexcept;
    void push(Index slot, Index bucket) noexcept;
    void halve_lists() noexcept;
    [[nodiscard]] Index frequency(const Slot& slot) const noexcept;
    void touch(Index slot, Index count) noexcept;
    Index estimate(RowId id, Index increment) noexcept;
};

} // namespace ngram::detail
