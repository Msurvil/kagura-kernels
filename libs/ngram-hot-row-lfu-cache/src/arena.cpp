#include "detail.hpp"

#include <algorithm>
#include <bit>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <type_traits>

namespace ngram {
namespace {
using namespace detail;

constexpr Index max_rows = Index{1} << 30;
constexpr auto max_bytes = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());

void validate(Config c) {
    if (!std::has_single_bit(c.shards) || c.shards > HotRowCache::max_shards)
        throw std::invalid_argument("shards must be a power of two from 1 to 256");
    if (!c.row_bytes) throw std::invalid_argument("row size must be positive");
    if (c.policy != Policy::lfu && c.policy != Policy::w_tinylfu)
        throw std::invalid_argument("unknown cache policy");
    if (c.row_bytes > max_bytes - (HotRowCache::alignment - 1))
        throw std::length_error("row stride overflow");
}

struct Layout {
    Index index_size;
    Index sketch_width;
    Index list_count;
    std::size_t stride;
    std::size_t slots;
    std::size_t indices;
    std::size_t lists;
    std::size_t words;
    std::size_t payload;
    std::size_t bytes = 0;

    // All sections start on separate cache lines. Counts can exceed size_t
    // on 32-bit hosts, so check against the remaining space before narrowing.
    bool reserve(std::size_t& offset, std::uint64_t count, std::size_t width) {
        constexpr auto mask = HotRowCache::alignment - 1;
        offset = (bytes + mask) & ~mask;
        if (offset > max_bytes || count > (max_bytes - offset) / width) return false;
        bytes = offset + static_cast<std::size_t>(count) * width;
        return true;
    }
};

std::optional<Layout> plan(Config c, Index n) {
    constexpr auto mask = HotRowCache::alignment - 1;
    const auto shards = static_cast<std::uint64_t>(c.shards);
    const bool tiny = c.policy == Policy::w_tinylfu;
    Layout p{};
    p.stride = (c.row_bytes + mask) & ~mask;
    p.index_size = std::bit_ceil(2u * n);
    p.list_count = tiny ? 3 : frequencies;
    p.sketch_width = tiny ? std::max(Index{64}, std::bit_ceil(n)) : 0;
    p.bytes = sizeof(Shard) * c.shards;
    if (!p.reserve(p.slots, shards * n, sizeof(Slot)) ||
        !p.reserve(p.indices, shards * p.index_size, sizeof(Index)) ||
        !p.reserve(p.lists, shards * p.list_count, sizeof(List)) ||
        !p.reserve(p.words, shards * (p.sketch_width / 4), sizeof(Word)) ||
        !p.reserve(p.payload, shards * n, p.stride))
        return std::nullopt;
    p.bytes += sizeof(HotRowCache);
    return p;
}

template<class T>
T* construct(std::byte* address, std::size_t count) {
    static_assert(std::is_nothrow_default_constructible_v<T>);
    static_assert(HotRowCache::alignment % alignof(T) == 0);
    return ::new (address) T[count];
}
} // namespace

std::size_t HotRowCache::required_bytes(Config config, std::size_t rows_per_shard) {
    validate(config);
    if (!rows_per_shard) throw std::invalid_argument("empty shard");
    if (rows_per_shard > max_rows) throw std::length_error("too many rows per shard");
    const auto layout = plan(config, static_cast<Index>(rows_per_shard));
    if (!layout) throw std::length_error("cache size overflow");
    return layout->bytes;
}

HotRowCache::HotRowCache(Config config) : config_(config) {
    validate(config);
    Index lo = 0;
    Index hi = max_rows;
    while (lo < hi) {
        const Index n = lo + (hi - lo + 1) / 2;
        const auto layout = plan(config, n);
        if (layout && layout->bytes <= config.budget_bytes) lo = n;
        else hi = n - 1;
    }
    if (lo == 0) throw std::invalid_argument("budget cannot fit one row per shard");

    const Layout p = *plan(config, lo);
    memory_bytes_ = p.bytes;
    capacity_ = lo * config.shards;
    const auto allocation = memory_bytes_ - sizeof(HotRowCache);
    auto* storage = ::operator new(allocation, std::align_val_t{alignment});
    auto* base = ::new (storage) std::byte[allocation];
    shards_ = construct<Shard>(base, config.shards);
    auto* slots = construct<Slot>(base + p.slots, capacity_);
    auto* indices = construct<Index>(base + p.indices, p.index_size * config.shards);
    std::fill_n(indices, p.index_size * config.shards, none);
    auto* lists = construct<List>(base + p.lists, p.list_count * config.shards);
    const auto words_per_shard = p.sketch_width / 4;
    Word* words = words_per_shard
        ? construct<Word>(base + p.words, words_per_shard * config.shards) : nullptr;
    for (std::size_t i = 0; i < config.shards; ++i) {
        Shard& s = shards_[i];
        s.slots = slots + i * lo;
        s.index = indices + i * p.index_size;
        s.lists = lists + i * p.list_count;
        if (words) s.sketch = words + i * words_per_shard;
        s.payload = base + p.payload + i * lo * p.stride;
        s.stride = p.stride;
        s.capacity = lo;
        s.index_mask = p.index_size - 1;
        s.sketch_width = p.sketch_width;
        s.window_limit = std::max(Index{1}, lo / 100);
        s.protected_limit = (lo - s.window_limit) * 4 / 5;
        s.interval = config.aging_interval ? config.aging_interval : 10ULL * lo;
    }
}

HotRowCache::~HotRowCache() {
    // All arena arrays other than the shards are trivially destructible.
    std::destroy_n(shards_, config_.shards);
    ::operator delete(shards_, std::align_val_t{alignment});
}

} // namespace ngram
