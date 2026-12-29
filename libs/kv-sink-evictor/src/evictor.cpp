// SPDX-License-Identifier: MIT
#include <kv_sink_evictor/evictor.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace kv_sink_evictor {
namespace {

std::size_t checked_budget(const Config& c) {
    const bool token = c.mode == Mode::token && c.page_size == 1;
    const bool page = (c.mode == Mode::page_max || c.mode == Mode::page_mean) &&
                      (c.page_size == 16 || c.page_size == 32);
    if (!token && !page) {
        throw std::invalid_argument("invalid eviction mode or page size");
    }
    if (!(c.decay >= 0.0 && c.decay <= 1.0)) {
        throw std::invalid_argument("decay must be in [0, 1]");
    }
    constexpr auto limit = std::numeric_limits<std::size_t>::max() / 2;
    if (c.sink_tokens > limit || c.heavy_hitter_budget > limit - c.sink_tokens ||
        c.recent_window > limit - c.sink_tokens - c.heavy_hitter_budget) {
        throw std::invalid_argument("budget too large for staging");
    }
    const auto total = c.sink_tokens + c.heavy_hitter_budget + c.recent_window;
    if (total < c.page_size) {
        throw std::invalid_argument("budget must fit at least one eviction unit");
    }
    return total;
}

std::size_t ceil_div(std::size_t n, std::size_t unit) noexcept {
    return n / unit + (n % unit != 0);
}

} // namespace

Evictor::Evictor(Config config)
    : config_(config), positions_(checked_budget(config)), scores_(budget()),
      staged_(2 * budget()), heap_(staged_.size() / config.page_size) {}

void Evictor::reset() noexcept {
    next_ = 0;
    kept_ = 0;
    pending_ = false;
}

Status Evictor::ingest_attention_scores(std::span<const float> weights) noexcept {
    if (pending_) {
        return Status::plan_pending;
    }
    if (weights.size() < kept_ || weights.size() - kept_ > budget()) {
        return Status::invalid_size;
    }
    if (weights.size() - kept_ > std::numeric_limits<Position>::max() - next_) {
        return Status::position_overflow;
    }
    for (std::size_t i = 0; i < weights.size(); ++i) {
        const float mass = weights[i];
        if (!std::isfinite(mass) || mass < 0) {
            return Status::invalid_weight;
        }
        staged_[i] = i < kept_ ? config_.decay * scores_[i] + mass : mass;
    }
    staged_count_ = weights.size();
    pending_ = true;
    return Status::ok;
}

double Evictor::unit_score(std::size_t offset) const noexcept {
    if (config_.mode == Mode::token) {
        return staged_[offset];
    }
    const auto end = offset + config_.page_size;
    double value = staged_[offset];
    for (auto i = offset + 1; i < end; ++i) {
        if (config_.mode == Mode::page_max) {
            value = std::max(value, staged_[i]);
        } else {
            value += staged_[i];
        }
    }
    return config_.mode == Mode::page_mean ? value / static_cast<double>(config_.page_size)
                                           : value;
}

void Evictor::select_evictions(std::size_t first, std::size_t last,
                               std::span<std::size_t> evicted) noexcept {
    const auto p = config_.page_size;
    const auto drops = evicted.size() / p;
    if (evicted.size() == last - first) {
        std::iota(evicted.begin(), evicted.end(), first);
        return;
    }
    // A single overflow is the common streaming case. Strict comparison
    // leaves the oldest equal minimum selected for eviction.
    if (drops == 1) {
        Rank worst{unit_score(first), first};
        for (auto i = first + p; i < last; i += p) {
            const auto score = unit_score(i);
            if (score < worst.score) {
                worst = {score, i};
            }
        }
        std::iota(evicted.begin(), evicted.end(), worst.offset);
        return;
    }

    // Keep the lowest 'drops' ranks in a max-heap. A lower rank displaces
    // the highest-ranked unit at the root, saving that unit from eviction.
    auto offset = first;
    for (std::size_t j = 0; j < drops; ++j, offset += p) {
        heap_[j] = {unit_score(offset), offset};
    }
    const auto begin = heap_.data();
    const auto end = begin + drops;
    std::make_heap(begin, end);
    for (; offset < last; offset += p) {
        const Rank candidate{unit_score(offset), offset};
        if (candidate < heap_.front()) {
            std::pop_heap(begin, end);
            heap_[drops - 1] = candidate;
            std::push_heap(begin, end);
        }
    }
    // Emit old slots in ascending order for stable leftward compaction.
    const auto by_offset = [](const Rank& a, const Rank& b) { return a.offset < b.offset; };
    std::make_heap(begin, end, by_offset);
    std::sort_heap(begin, end, by_offset);
    for (std::size_t j = 0; j < drops; ++j) {
        auto page = evicted.subspan(j * p, p);
        std::iota(page.begin(), page.end(), heap_[j].offset);
    }
}

Plan Evictor::plan_eviction(std::size_t target, std::span<std::size_t> evicted,
                            std::span<Position> kept, CompactionHooks hooks) noexcept {
    if (!pending_) {
        return {Status::no_pending_update};
    }
    const auto p = config_.page_size;
    const auto n = staged_count_;
    const auto limit = std::min(target, budget());
    const auto drops = n > limit ? ceil_div(n - limit, p) : 0;
    // Only full pages strictly between the protected regions are eligible.
    // The open append page stays pinned even with a zero recent window.
    const auto first = std::min(n, ceil_div(config_.sink_tokens, p) * p);
    const auto recent_start = n - std::min(n, config_.recent_window);
    const auto last = std::max(first, recent_start / p * p);
    if (drops > (last - first) / p) {
        return {Status::target_too_small};
    }
    const auto removed = drops * p;
    const auto survivors = n - removed;
    if (evicted.size() < removed || kept.size() < survivors) {
        return {Status::output_too_small};
    }
    if (drops != 0) {
        select_evictions(first, last, evicted.first(removed));
    }

    std::size_t src = 0;
    std::size_t dst = 0;
    const auto keep_until = [&](std::size_t end) {
        if (hooks.move && src != dst && src < end) {
            hooks.move(hooks.context, src, dst, end - src);
        }
        while (src < end) {
            const auto pos = src < kept_ ? positions_[src] : next_ + (src - kept_);
            kept[dst] = positions_[dst] = pos;
            scores_[dst++] = staged_[src++];
        }
    };
    for (std::size_t i = 0; i < removed; i += p) {
        keep_until(evicted[i]);
        src += p;
    }
    keep_until(n);
    if (hooks.truncate && removed != 0) {
        hooks.truncate(hooks.context, n, survivors);
    }
    next_ += n - kept_;
    kept_ = survivors;
    pending_ = false;
    return {Status::ok, removed, survivors};
}

bool Evictor::verify_invariants() const noexcept {
    const auto p = config_.page_size;
    if (kept_ > budget() || kept_ > next_ || kept_ % p != next_ % p) {
        return false;
    }
    const auto sinks = std::min<Position>(next_, config_.sink_tokens);
    const auto recent = std::min<Position>(next_, std::max(config_.recent_window, kept_ % p));
    if (kept_ < sinks || kept_ < recent) {
        return false;
    }
    for (std::size_t i = 0; i < kept_; ++i) {
        const auto pos = positions_[i];
        if (pos >= next_ || (i > 0 && pos <= positions_[i - 1]) ||
            (i < sinks && pos != i) || (kept_ - i <= recent && pos != next_ - (kept_ - i)) ||
            pos % p != i % p || (i % p != 0 && pos != positions_[i - 1] + 1) ||
            !std::isfinite(scores_[i]) || scores_[i] < 0) {
            return false;
        }
    }
    return true;
}

} // namespace kv_sink_evictor
