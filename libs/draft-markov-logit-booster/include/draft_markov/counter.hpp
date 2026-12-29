#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>

namespace draft_markov {

using Token = std::uint32_t;
inline constexpr Token no_token = std::numeric_limits<Token>::max();
inline constexpr std::size_t max_rank = 16;

struct Context {
    Token older = no_token;
    Token last = no_token;
};

struct CounterConfig {
    Token vocabulary_size = 0;
    std::size_t bigram_capacity = 4096;
    std::size_t trigram_capacity = 8192;
    std::size_t rank = 8;
    double half_life = 4096.0; // Accepted tokens. Zero disables decay.
    float prior_mass = 8.0f;   // Uniform pseudocount mass.
    float backoff_mass = 4.0f; // Bigram pseudocount mass for trigrams.
};

struct BiasEntry {
    Token token;
    double log_delta; // log P(token | context) - log_floor
};

// A self-contained snapshot. The two rows can have disjoint support.
class SparseBias {
public:
    Token vocabulary_size() const noexcept { return vocabulary_size_; }
    bool bigram_hit() const noexcept { return bigram_hit_; }
    bool trigram_hit() const noexcept { return trigram_hit_; }
    double log_floor() const noexcept { return log_floor_; }
    std::span<const BiasEntry> entries() const noexcept { return {entries_.data(), size_}; }
    double delta(Token token) const noexcept;
    double log_probability(Token token) const noexcept;

private:
    friend class TransitionCounter;
    explicit SparseBias(Token vocabulary_size) noexcept : vocabulary_size_(vocabulary_size) {}

    std::array<BiasEntry, 2 * max_rank> entries_{};
    std::size_t size_ = 0;
    double log_floor_ = 0.0;
    Token vocabulary_size_;
    bool bigram_hit_ = false;
    bool trigram_hit_ = false;
};

struct CounterStats {
    std::size_t bigram_rows;
    std::size_t trigram_rows;
    std::size_t storage_bytes; // Object and reserved payload, excluding allocator overhead.
};

class TransitionCounter {
public:
    explicit TransitionCounter(CounterConfig config);
    ~TransitionCounter();
    TransitionCounter(const TransitionCounter&) = delete;
    TransitionCounter& operator=(const TransitionCounter&) = delete;

    // Only accepted tokens advance the clock and the two-token history.
    bool accept(Token token) noexcept;
    void reset_context() noexcept { context_ = {}; }
    Context context() const noexcept { return context_; }

    // Hits refresh LRU order. Snapshots remain valid after updates and eviction.
    SparseBias lookup() noexcept { return lookup(context_); }
    SparseBias lookup(Context context) noexcept;
    CounterStats stats() const noexcept;

private:
    class Table;
    CounterConfig config_;
    Context context_{};
    std::uint64_t tick_ = 0;
    std::unique_ptr<Table> bigrams_;
    std::unique_ptr<Table> trigrams_;
};

} // namespace draft_markov
