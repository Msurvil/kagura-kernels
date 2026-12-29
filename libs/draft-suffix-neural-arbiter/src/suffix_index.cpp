#include <dsna/suffix_index.hpp>

#include <bit>
#include <cassert>
#include <cstring>
#include <limits>

namespace dsna {
namespace {

using Slot = std::uint16_t;
constexpr Slot empty = std::numeric_limits<Slot>::max();
constexpr std::size_t mask = window - 1;
static_assert(std::has_single_bit(window) && window < empty);

// Arithmetic on unsigned prefix hashes is modulo 2^64.
constexpr std::uint64_t base = 0x9e3779b185ebca87ULL;
constexpr auto powers = [] {
    std::array<std::uint64_t, max_match + 1> result{1};
    for (std::size_t n = 1; n <= max_match; ++n) {
        result[n] = result[n - 1] * base;
    }
    return result;
}();

std::size_t bucket(std::uint64_t before, std::uint64_t after, std::size_t n) noexcept {
    auto hash = after - before * powers[n];
    hash ^= hash >> 32;
    hash *= 0xd6e8feb86659fd93ULL;
    return (hash ^ (hash >> 32)) & mask;
}

// Only the newest occurrence of each distinct key is in the bucket chain.
// Each key also has a newest-first list of occurrences, bounded by count.
struct Node {
    Slot sibling;
    Slot older;
    Slot count;
};

struct Level {
    std::array<Slot, window> heads;
    std::array<Node, window> nodes;
};

} // namespace

struct SuffixIndex::Storage {
    std::array<Level, max_match - min_match + 1> levels;
    std::array<std::uint64_t, window> before;
    // Mirror the first few slots for contiguous key checks and span copies.
    std::array<Token, window + max_match + max_draft> tokens;
    std::uint64_t digest;
    std::size_t next;
    std::size_t used;

    auto& find_group(auto& level, std::size_t start, std::size_t n,
                     std::uint64_t after) const noexcept {
        auto* link = &level.heads[bucket(before[start], after, n)];
        while (*link != empty && *link != start &&
               std::memcmp(tokens.data() + start, tokens.data() + *link,
                           n * sizeof(Token)) != 0) {
            link = &level.nodes[*link].sibling;
        }
        return *link;
    }
};

SuffixIndex::SuffixIndex() : storage_(std::make_unique_for_overwrite<Storage>()) {
    clear();
}

SuffixIndex::~SuffixIndex() = default;

void SuffixIndex::clear() noexcept {
    auto& s = *storage_;
    for (auto& level : s.levels) {
        level.heads.fill(empty);
    }
    s.next = 0;
    s.used = 0;
    s.digest = 0;
}

std::size_t SuffixIndex::size() const noexcept {
    return storage_->used;
}

void SuffixIndex::append(std::span<const Token> tokens) noexcept {
    for (const Token token : tokens) {
        push(token);
    }
}

void SuffixIndex::push(Token token) noexcept {
    auto& s = *storage_;
    for (std::size_t n = min_match; n <= std::min(s.used, max_match); ++n) {
        auto& level = s.levels[n - min_match];
        if (s.used == window) {
            // The evicted occurrence is always the last in its list. No live
            // traversal follows the stale older link beyond the new count.
            auto& link = s.find_group(level, s.next, n, s.before[(s.next + n) & mask]);
            assert(link != empty);
            auto& head = level.nodes[link];
            if (--head.count == 0) {
                link = head.sibling;
            }
        }

        // The incoming token is the first known continuation for this key.
        const auto start = (s.next + window - n) & mask;
        auto& link = s.find_group(level, start, n, s.digest);
        auto& node = level.nodes[start];
        if (link == empty) {
            node = {empty, empty, 1};
        } else {
            const auto& old = level.nodes[link];
            node = {old.sibling, link, static_cast<Slot>(old.count + 1)};
        }
        link = static_cast<Slot>(start);
    }

    s.before[s.next] = s.digest;
    s.digest = s.digest * base + token + 1;
    s.tokens[s.next] = token;
    if (s.next < max_match + max_draft) {
        s.tokens[window + s.next] = token;
    }
    s.next = (s.next + 1) & mask;
    s.used = std::min(s.used + 1, window);
}

Matches SuffixIndex::lookup(std::size_t limit) const noexcept {
    Matches result{};
    if (limit == 0) {
        return result;
    }
    const auto& s = *storage_;
    for (auto n = std::min(s.used, max_match); n >= min_match; --n) {
        const auto& level = s.levels[n - min_match];
        const auto start = (s.next + window - n) & mask;
        auto slot = s.find_group(level, start, n, s.digest);
        if (slot == empty) {
            continue;
        }
        const auto count = level.nodes[slot].count;
        for (Slot i = 0; i < count; ++i, slot = level.nodes[slot].older) {
            const auto distance = (start + window - slot) & mask;
            bool seen = false;
            for (const auto& prior : result.view()) {
                seen |= prior.recency_dist == distance;
            }
            if (seen) {
                continue;
            }
            auto& candidate = result.entries[result.size++];
            candidate.match_len = n;
            candidate.recency_dist = distance;
            candidate.freq_count = count;
            candidate.tokens.size = std::min({distance, limit, max_draft});
            std::copy_n(s.tokens.data() + slot + n, candidate.tokens.size,
                        candidate.tokens.data.begin());
            if (result.size == max_candidates) {
                return result;
            }
        }
    }
    return result;
}

} // namespace dsna
