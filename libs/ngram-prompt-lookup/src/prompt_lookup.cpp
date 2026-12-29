// SPDX-License-Identifier: MIT
#include <ngram/prompt_lookup.hpp>

#include <algorithm>
#include <bit>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ngram {
namespace {

using Index = std::uint32_t;
using Hash = std::uint64_t;
constexpr Index empty = (std::numeric_limits<Index>::max)();
constexpr auto size_limit = (std::numeric_limits<std::size_t>::max)();
constexpr Hash base = 1'000'000'021ULL;

std::size_t product(std::size_t a, std::size_t b) {
    if (b != 0 && a > size_limit / b) {
        throw std::length_error("lookup storage size overflow");
    }
    return a * b;
}

std::size_t bucket(Hash hash, std::size_t mask) noexcept {
    hash ^= hash >> 32;
    return static_cast<std::size_t>((hash * 0x9e3779b97f4a7c15ULL) >> 32) & mask;
}

bool same(std::span<const Token> a, std::span<const Token> b) noexcept {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin());
}

} // namespace

struct PromptLookup::Storage {
    std::size_t used = 0;
    std::size_t width;
    std::size_t buckets;
    std::vector<Token> tokens;
    std::vector<Hash> prefix, powers;
    std::vector<Index> heads, previous;

    // Only provisioned when ranking is enabled. Group chains are emptied after
    // each query by touching just the buckets that had matches.
    std::vector<Index> group_heads, group_previous;
    std::vector<Candidate> groups;
    std::vector<std::size_t> order;
    std::vector<Node> nodes;

    Storage(const Config& cfg, std::size_t capacity)
        : width(cfg.max_ngram - cfg.min_ngram + 1),
          buckets(std::bit_ceil(capacity)),
          tokens(capacity), prefix(capacity + 1),
          powers(std::max(cfg.max_ngram, cfg.top_m ? std::min(capacity, cfg.draft_len) : 0) + 1),
          heads(product(buckets, width), empty), previous(product(capacity, width)) {
        powers[0] = 1;
        for (std::size_t i = 1; i < powers.size(); ++i) {
            powers[i] = powers[i - 1] * base;
        }
        if (cfg.top_m != 0) {
            const auto limit = cfg.max_chain_probes ? std::min(cfg.max_chain_probes, capacity)
                                                    : capacity;
            group_heads.resize(std::bit_ceil(limit), empty);
            group_previous.resize(limit);
            groups.resize(limit);
            order.resize(std::min(cfg.top_m, limit));
            nodes.resize(product(order.size(), std::min(capacity, cfg.draft_len)));
        }
    }

    // Unsigned arithmetic computes the polynomial modulo 2^64. A hash is
    // only a bucket selector. Every proposed match is checked token for token.
    Hash hash(std::size_t end, std::size_t length) const noexcept {
        return prefix[end] - prefix[end - length] * powers[length];
    }

    std::size_t slot(std::size_t end, std::size_t n, std::size_t min_n) const noexcept {
        return (n - min_n) * buckets + bucket(hash(end, n), buckets - 1);
    }

    // Each chain entry is the *following* token's position. This excludes the
    // current suffix, which has no following token, without a query-time skip.
    void push(const Config& cfg, Token token) noexcept {
        tokens[used] = token;
        prefix[used + 1] = prefix[used] * base + static_cast<Index>(token) + 1;
        const auto last = std::min(cfg.max_ngram, used);
        for (auto n = cfg.min_ngram; n <= last; ++n) {
            auto& head = heads[slot(used, n, cfg.min_ngram)];
            previous[used * width + (n - cfg.min_ngram)] = head;
            head = static_cast<Index>(used);
        }
        ++used;
    }

    void pop(const Config& cfg) noexcept {
        --used;
        const auto last = std::min(cfg.max_ngram, used);
        for (auto n = cfg.min_ngram; n <= last; ++n) {
            // Positions are removed newest first, so this entry is the head
            // even when different n-grams collided in the same bucket.
            heads[slot(used, n, cfg.min_ngram)] = previous[used * width + (n - cfg.min_ngram)];
        }
    }

    template<class Visitor>
    std::size_t visit(const Config& cfg, Visitor accept) const noexcept {
        if (used <= cfg.min_ngram) return 0;
        const auto limit = cfg.max_chain_probes ? cfg.max_chain_probes : used;
        for (auto n = std::min(cfg.max_ngram, used - 1); n >= cfg.min_ngram; --n) {
            const auto head = heads[slot(used, n, cfg.min_ngram)];
            bool found = false;
            std::size_t probes = 0;
            for (std::size_t pos = head; pos != empty && probes < limit;
                 pos = previous[pos * width + (n - cfg.min_ngram)]) {
                ++probes;
                if (std::equal(tokens.data() + used - n, tokens.data() + used,
                               tokens.data() + pos - n)) {
                    found = true;
                    if (accept(pos)) break;
                }
            }
            if (found) return n;
        }
        return 0;
    }

    std::span<const Token> continuation(std::size_t pos, const Config& cfg) const noexcept {
        return {tokens.data() + pos, std::min(cfg.draft_len, used - pos)};
    }

    std::size_t group_slot(const Candidate& c, GroupBy by) const noexcept {
        const auto len = by == GroupBy::next_token ? 1 : c.tokens.size();
        return bucket(hash(c.source + len, len), group_heads.size() - 1);
    }

    void count(const Config& cfg, GroupBy by, std::size_t pos, std::size_t& distinct) noexcept {
        Candidate c{continuation(pos, cfg), pos, 1};
        auto& head = group_heads[group_slot(c, by)];
        for (auto i = head; i != empty; i = group_previous[i]) {
            auto& other = groups[i];
            if (by == GroupBy::next_token ? c.tokens.front() == other.tokens.front()
                                          : same(c.tokens, other.tokens)) {
                ++other.frequency;
                if (!cfg.prefer_recent) {
                    other.source = pos;
                    other.tokens = c.tokens;
                }
                return;
            }
        }
        group_previous[distinct] = head;
        head = static_cast<Index>(distinct);
        groups[distinct++] = c;
    }

    // Lexicographic neighbors contain all shared prefixes. Reuse the previous
    // path up to the divergence and emit only its new descendants.
    std::size_t build_tree(std::size_t count) noexcept {
        for (std::size_t i = 0; i < count; ++i) order[i] = i;
        std::sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(count),
                  [this](std::size_t a, std::size_t b) {
                      const auto x = groups[a].tokens, y = groups[b].tokens;
                      return std::lexicographical_compare(x.begin(), x.end(), y.begin(), y.end());
                  });
        std::span<const Token> prev;
        std::size_t parent = no_parent;
        std::size_t written = 0;
        for (std::size_t i = 0; i < count; ++i) {
            auto& c = groups[order[i]];
            std::size_t common = 0;
            while (common < std::min(prev.size(), c.tokens.size()) &&
                   prev[common] == c.tokens[common]) ++common;
            for (auto j = prev.size(); j > common; --j) parent = nodes[parent].parent;
            for (auto j = common; j < c.tokens.size(); ++j) {
                nodes[written] = {c.tokens[j], parent};
                parent = written++;
            }
            c.leaf = parent;
            prev = c.tokens;
        }
        return written;
    }
};

PromptLookup::PromptLookup(Config cfg) : config_(cfg) {
    if (cfg.min_ngram == 0 || cfg.max_ngram < cfg.min_ngram ||
        cfg.max_ngram > max_order || cfg.draft_len == 0) {
        throw std::invalid_argument("invalid n-gram range or draft length");
    }
}

PromptLookup::~PromptLookup() = default;
PromptLookup::PromptLookup(PromptLookup&&) noexcept = default;
PromptLookup& PromptLookup::operator=(PromptLookup&&) noexcept = default;

void PromptLookup::reserve(std::size_t capacity) {
    if (capacity <= this->capacity()) return;
    // Chain links need a sentinel and the bucket count must round up safely.
    if (capacity > empty || capacity > std::bit_floor(size_limit)) {
        throw std::length_error("lookup capacity exceeds index range");
    }
    auto next = std::make_unique<Storage>(config_, capacity);
    for (Token token : history()) next->push(config_, token);
    data_ = std::move(next);
}

std::size_t PromptLookup::capacity() const noexcept {
    return data_ ? data_->tokens.size() : 0;
}

std::size_t PromptLookup::size() const noexcept {
    return data_ ? data_->used : 0;
}

std::span<const Token> PromptLookup::history() const noexcept {
    return data_ ? std::span<const Token>(data_->tokens.data(), data_->used)
                 : std::span<const Token>{};
}

bool PromptLookup::append(Token token) noexcept {
    if (size() == capacity()) return false;
    data_->push(config_, token);
    return true;
}

bool PromptLookup::append(std::span<const Token> tokens) noexcept {
    if (tokens.size() > capacity() - size()) return false;
    for (Token token : tokens) data_->push(config_, token);
    return true;
}

bool PromptLookup::rollback(std::size_t new_len) noexcept {
    if (new_len > size()) return false;
    while (size() > new_len) data_->pop(config_);
    return true;
}

Draft PromptLookup::propose() const noexcept {
    Draft draft;
    if (!data_) return draft;
    draft.ngram = data_->visit(config_, [&](std::size_t pos) {
        draft.source = pos;
        draft.tokens = data_->continuation(pos, config_);
        return config_.prefer_recent;
    });
    return draft;
}

DraftTree PromptLookup::propose_top(GroupBy by) noexcept {
    if (!data_ || config_.top_m == 0) return {};
    auto& s = *data_;
    std::size_t distinct = 0;
    const auto n = s.visit(config_, [&](std::size_t pos) {
        s.count(config_, by, pos, distinct);
        return false;
    });
    if (!distinct) return {};
    for (std::size_t i = 0; i < distinct; ++i) {
        s.group_heads[s.group_slot(s.groups[i], by)] = empty;
    }
    const auto count = std::min(config_.top_m, distinct);
    auto begin = s.groups.begin();
    std::partial_sort(begin, begin + static_cast<std::ptrdiff_t>(count),
                      begin + static_cast<std::ptrdiff_t>(distinct),
                      [recent = config_.prefer_recent](const Candidate& a, const Candidate& b) {
                          if (a.frequency != b.frequency) return a.frequency > b.frequency;
                          return recent ? a.source > b.source : a.source < b.source;
                      });
    const auto written = s.build_tree(count);
    return {n, {s.groups.data(), count}, {s.nodes.data(), written}};
}

} // namespace ngram
