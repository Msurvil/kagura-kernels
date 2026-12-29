#include "draft_markov/counter.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace draft_markov {
namespace {

using Index = std::uint32_t;
constexpr Index none = std::numeric_limits<Index>::max();

std::uint64_t pair_key(Context context) noexcept {
    return (std::uint64_t{context.older} << 32) | context.last;
}

struct Bin {
    double count;
    Token token;
};

struct Row {
    std::uint64_t key;
    std::uint64_t modified;
    Index previous;
    Index next;
    std::size_t used;
};

struct View {
    std::span<const Bin> bins{};
    double scale = 0.0;

    double mass() const noexcept {
        double total = 0.0;
        for (const Bin& bin : bins) {
            total += bin.count;
        }
        return total * scale;
    }
};

void validate(const CounterConfig& config) {
    if (config.vocabulary_size == 0 || config.rank == 0 || config.rank > max_rank ||
        !std::isfinite(config.half_life) || config.half_life < 0.0 ||
        !std::isfinite(config.prior_mass) || config.prior_mass <= 0.0f ||
        !std::isfinite(config.backoff_mass) || config.backoff_mass <= 0.0f) {
        throw std::invalid_argument("invalid transition counter parameters");
    }
    for (std::size_t capacity : {config.bigram_capacity, config.trigram_capacity}) {
        if (capacity >= none || capacity > std::numeric_limits<std::size_t>::max() /
                                              (config.rank * sizeof(Bin))) {
            throw std::length_error("transition table capacity out of range");
        }
    }
}

} // namespace

// Slots hold indices. Moving a slot during deletion never moves its row or LRU links.
class TransitionCounter::Table {
public:
    Table(std::size_t capacity, std::size_t rank, double half_life)
        : slots_(capacity ? std::bit_ceil(2 * capacity) : 0, none),
          rows_(capacity), counts_(capacity * rank), rank_(rank), half_life_(half_life) {}

    std::size_t size() const noexcept { return size_; }

    std::size_t storage_bytes() const noexcept {
        return sizeof(*this) + slots_.capacity() * sizeof(Index) +
               rows_.capacity() * sizeof(Row) + counts_.capacity() * sizeof(Bin);
    }

    View read(std::uint64_t key, std::uint64_t tick) noexcept {
        if (size_ == 0) {
            return {};
        }
        const Index index = slots_[locate(key)];
        if (index == none) {
            return {};
        }
        touch(index);
        const Row& row = rows_[index];
        return {{bins(index), row.used}, decay(row, tick)};
    }

    void increment(std::uint64_t key, Token token, std::uint64_t tick) noexcept {
        if (rows_.empty()) {
            return;
        }
        std::size_t slot = locate(key);
        Index index = slots_[slot];
        if (index == none) {
            if (size_ == rows_.size()) {
                index = oldest_;
                unlink(index);
                erase(locate(rows_[index].key));
                slot = locate(key);
            } else {
                index = size_++;
            }
            slots_[slot] = index;
            rows_[index] = {key, tick, none, none, 0};
            append(index);
        } else {
            touch(index);
        }

        Row& row = rows_[index];
        Bin* data = bins(index);
        const double factor = decay(row, tick);
        row.modified = tick;
        std::size_t match = row.used;
        for (std::size_t i = 0; i < row.used; ++i) {
            data[i].count *= factor;
            if (data[i].token == token) {
                match = i;
            }
        }
        if (match < row.used) {
            data[match].count += 1.0;
        } else if (row.used < rank_) {
            data[row.used++] = {1.0, token};
        } else {
            // Weighted frequent-items cancellation. A single novel token cannot
            // displace a heavy successor and inherit all its observations.
            double cancel = 1.0;
            for (std::size_t i = 0; i < row.used; ++i) {
                cancel = std::min(cancel, data[i].count);
            }
            std::size_t kept = 0;
            for (std::size_t i = 0; i < row.used; ++i) {
                data[i].count -= cancel;
                if (data[i].count > 0.0) {
                    data[kept++] = data[i];
                }
            }
            if (cancel < 1.0) {
                data[kept++] = {1.0 - cancel, token};
            }
            row.used = kept;
        }
    }

private:
    Bin* bins(Index index) noexcept { return counts_.data() + index * rank_; }

    double decay(const Row& row, std::uint64_t tick) const noexcept {
        if (half_life_ == 0.0 || row.modified == tick) {
            return 1.0;
        }
        return std::exp2(-static_cast<double>(tick - row.modified) / half_life_);
    }

    std::size_t home(std::uint64_t key) const noexcept {
        key ^= key >> 32;
        key *= 0xb5873af62cb749d5ULL;
        key ^= key >> 29;
        return static_cast<std::size_t>(key) & (slots_.size() - 1);
    }

    std::size_t next(std::size_t slot) const noexcept {
        return (slot + 1) & (slots_.size() - 1);
    }

    std::size_t locate(std::uint64_t key) const noexcept {
        std::size_t slot = home(key);
        while (slots_[slot] != none && rows_[slots_[slot]].key != key) {
            slot = next(slot);
        }
        return slot;
    }

    void erase(std::size_t hole) noexcept {
        const std::size_t mask = slots_.size() - 1;
        for (std::size_t i = next(hole); slots_[i] != none; i = next(i)) {
            const std::size_t start = home(rows_[slots_[i]].key);
            // Fill the hole only when it lies along this row's probe sequence.
            if (((hole - start) & mask) < ((i - start) & mask)) {
                slots_[hole] = slots_[i];
                hole = i;
            }
        }
        slots_[hole] = none;
    }

    void unlink(Index index) noexcept {
        const Row& row = rows_[index];
        if (row.previous == none) {
            oldest_ = row.next;
        } else {
            rows_[row.previous].next = row.next;
        }
        if (row.next == none) {
            newest_ = row.previous;
        } else {
            rows_[row.next].previous = row.previous;
        }
    }

    void append(Index index) noexcept {
        rows_[index].previous = newest_;
        rows_[index].next = none;
        if (newest_ == none) {
            oldest_ = index;
        } else {
            rows_[newest_].next = index;
        }
        newest_ = index;
    }

    void touch(Index index) noexcept {
        if (index != newest_) {
            unlink(index);
            append(index);
        }
    }

    std::vector<Index> slots_;
    std::vector<Row> rows_;
    std::vector<Bin> counts_;
    std::size_t rank_;
    double half_life_;
    Index size_ = 0;
    Index oldest_ = none;
    Index newest_ = none;
};

TransitionCounter::TransitionCounter(CounterConfig config) : config_(config) {
    validate(config);
    bigrams_ = std::make_unique<Table>(config.bigram_capacity, config.rank, config.half_life);
    trigrams_ = std::make_unique<Table>(config.trigram_capacity, config.rank, config.half_life);
}

TransitionCounter::~TransitionCounter() = default;

bool TransitionCounter::accept(Token token) noexcept {
    if (token >= config_.vocabulary_size) {
        return false;
    }
    ++tick_;
    if (context_.last != no_token) {
        bigrams_->increment(context_.last, token, tick_);
        if (context_.older != no_token) {
            trigrams_->increment(pair_key(context_), token, tick_);
        }
    }
    context_ = {context_.last, token};
    return true;
}

CounterStats TransitionCounter::stats() const noexcept {
    return {bigrams_->size(), trigrams_->size(),
            sizeof(*this) + bigrams_->storage_bytes() + trigrams_->storage_bytes()};
}

SparseBias TransitionCounter::lookup(Context context) noexcept {
    const Token vocabulary = config_.vocabulary_size;
    SparseBias result(vocabulary);
    View bigram;
    View trigram;
    if (context.last < vocabulary) {
        bigram = bigrams_->read(context.last, tick_);
        if (context.older < vocabulary) {
            trigram = trigrams_->read(pair_key(context), tick_);
        }
    }
    const double mass2 = bigram.mass();
    const double mass3 = trigram.mass();
    const double prior = config_.prior_mass;
    const double backoff = config_.backoff_mass;
    result.bigram_hit_ = mass2 > 0.0;
    result.trigram_hit_ = mass3 > 0.0;
    // P2 = (c2 + prior / V) / (mass2 + prior)
    // P3 = (c3 + backoff * P2) / (mass3 + backoff)
    const double floor = (prior / vocabulary) / (mass2 + prior) * (backoff / (mass3 + backoff));
    result.log_floor_ = std::log(floor);
    const auto accumulate = [&](View view, double multiplier) {
        for (const Bin& bin : view.bins) {
            const double ratio = bin.count * view.scale * multiplier;
            if (ratio == 0.0) {
                continue;
            }
            std::size_t i = 0;
            while (i < result.size_ && result.entries_[i].token != bin.token) {
                ++i;
            }
            if (i == result.size_) {
                result.entries_[result.size_++].token = bin.token;
            }
            result.entries_[i].log_delta += ratio;
        }
    };
    accumulate(bigram, vocabulary / prior);
    accumulate(trigram, (mass2 + prior) / backoff * (vocabulary / prior));
    for (std::size_t i = 0; i < result.size_; ++i) {
        result.entries_[i].log_delta = std::log1p(result.entries_[i].log_delta);
    }
    std::sort(result.entries_.begin(), result.entries_.begin() + result.size_,
              [](BiasEntry a, BiasEntry b) {
                  return a.log_delta == b.log_delta ? a.token < b.token : a.log_delta > b.log_delta;
              });
    return result;
}

double SparseBias::delta(Token token) const noexcept {
    for (const BiasEntry& entry : entries()) {
        if (entry.token == token) {
            return entry.log_delta;
        }
    }
    return 0.0f;
}

double SparseBias::log_probability(Token token) const noexcept {
    return token < vocabulary_size_ ? log_floor_ + delta(token)
                                    : -std::numeric_limits<double>::infinity();
}

} // namespace draft_markov
