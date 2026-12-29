#include "wddm/tuner.hpp"

#include <algorithm>

namespace wddm {

Nanoseconds Tuner::History::median() const {
    auto sorted = samples;
    // Small fixed window. Insertion sort touches only initialized samples.
    for (std::size_t i = 1; i < count; ++i) {
        const auto value = sorted[i];
        auto j = i;
        while (j && sorted[j - 1] > value) {
            sorted[j] = sorted[j - 1];
            --j;
        }
        sorted[j] = value;
    }
    // Upper median for even counts, so the estimate is always an observed time.
    return sorted[count / 2];
}

void Tuner::observe(Plan plan, Nanoseconds wall_ns) {
    const auto position = std::find(plans.begin(), plans.end(), plan);
    if (position == plans.end()) throw std::invalid_argument("invalid kick plan");
    auto& history = history_[static_cast<std::size_t>(position - plans.begin())];
    history.samples[history.cursor] = wall_ns;
    history.cursor = (history.cursor + 1) % window;
    if (history.count < window) {
        ++history.count;
        if (history.count == warmup) {
            --cold_;
            return;
        }
    }
    if (cold_) return;

    if (until_probe_ == 0) {
        probe_ = (probe_ + 1) % plans.size();
        until_probe_ = probe_period;
    }
    --until_probe_;
}

std::optional<Recommendation> Tuner::best(std::optional<Mode> scope) const {
    if (scope && *scope != Mode::query && *scope != Mode::graph)
        throw std::invalid_argument("invalid tuning scope");
    std::optional<Recommendation> winner;
    for (std::size_t i = 0; i < plans.size(); ++i) {
        if (scope && plans[i].mode != *scope) continue;
        if (!history_[i].count) return {};
        const auto wall = history_[i].median();
        if (!winner || wall < winner->median_wall_ns)
            winner = Recommendation{plans[i], wall};
    }
    return winner;
}

Plan Tuner::next() const {
    const auto least = std::min_element(history_.begin(), history_.end(),
        [](const History& a, const History& b) { return a.count < b.count; });
    if (least->count < warmup)
        return plans[static_cast<std::size_t>(least - history_.begin())];
    if (until_probe_ == 0) return plans[probe_];
    return best()->plan;
}

} // namespace wddm
