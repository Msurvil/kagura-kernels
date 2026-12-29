#include "calibration_detail.hpp"

namespace kvcal {

void OnlineCalibrator::Sketch::add(double x, double p, std::uint64_t count) {
    if (count <= 5) {
        heights[count - 1] = x;
        positions[count - 1] = count;
        if (count == 5) std::sort(heights.begin(), heights.end());
        return;
    }

    // Markers track min, p/2, p, (1+p)/2 and max using one-based ranks.
    std::size_t cell = 0;
    if (x < heights.front()) heights.front() = x;
    else {
        while (cell < 3 && x >= heights[cell + 1]) ++cell;
        heights.back() = std::max(x, heights.back());
    }
    for (std::size_t i = cell + 1; i < 5; ++i) ++positions[i];

    const double rank = static_cast<double>(count - 1);
    const double probabilities[] = {0, p / 2, p, (1 + p) / 2, 1};
    for (std::size_t i = 1; i <= 3; ++i) {
        const double delta = 1 + probabilities[i] * rank - static_cast<double>(positions[i]);
        const double left = static_cast<double>(positions[i] - positions[i - 1]);
        const double right = static_cast<double>(positions[i + 1] - positions[i]);
        const bool up = delta >= 1 && right > 1;
        if (!up && !(delta <= -1 && left > 1)) continue;
        const double move = up ? 1.0 : -1.0;
        const double slope_l = (heights[i] - heights[i - 1]) / left;
        const double slope_r = (heights[i + 1] - heights[i]) / right;
        const double predicted = heights[i] + move *
            ((left + move) * slope_r + (right - move) * slope_l) / (left + right);
        if (heights[i - 1] < predicted && predicted < heights[i + 1])
            heights[i] = predicted;
        else
            heights[i] += move * (up ? slope_r : slope_l);
        if (up) ++positions[i];
        else --positions[i];
    }
}

OnlineCalibrator::OnlineCalibrator(Spec spec) : spec_(spec), groups_(spec.scales_per_token()) {}

void OnlineCalibrator::update(std::span<const float> chunk) {
    detail::require(losses_.empty(), "ranges already frozen");
    const auto tokens = detail::token_count(spec_, chunk);
    if (tokens > std::numeric_limits<std::size_t>::max() / spec_.group_size - tokens_)
        throw std::overflow_error("stream too long");
    for (std::size_t g = 0; g < groups_.size(); ++g) {
        auto& group = groups_[g];
        detail::visit(spec_, g, chunk, [&](std::size_t, float x) {
            detail::observe(group.stats, x);
            group.p999.add(std::abs(x), 0.999, group.stats.count);
            group.p9999.add(std::abs(x), 0.9999, group.stats.count);
        });
    }
    tokens_ += tokens;
}

void OnlineCalibrator::begin_mse() {
    detail::require(tokens_ && losses_.empty(), "expected a nonempty unfrozen stream");
    losses_.assign(groups_.size(), detail::Losses{});
}

void OnlineCalibrator::score(std::span<const float> chunk, std::span<const double> weights) {
    detail::require(!losses_.empty(), "call begin_mse before scoring");
    const auto tokens = detail::token_count(spec_, chunk);
    detail::require(tokens <= tokens_ - scored_, "too many replay tokens");
    detail::check_weights(spec_, chunk.size(), weights);
    for (std::size_t g = 0; g < groups_.size(); ++g)
        detail::score_group(spec_, g, groups_[g].stats, chunk, weights, losses_[g]);
    scored_ += tokens;
}

ScaleTable OnlineCalibrator::snapshot(Method method, std::span<Statistics> stats) const {
    detail::check_method(method);
    detail::require(tokens_ > 0, "empty stream");
    detail::require(method != Method::mse || scored_ == tokens_, "incomplete MSE replay");
    detail::require(stats.empty() || stats.size() == groups_.size(), "wrong statistics count");
    ScaleTable result{spec_, std::vector<Scale>(groups_.size())};
    const detail::Losses empty{};
    for (std::size_t g = 0; g < groups_.size(); ++g) {
        const auto& group = groups_[g];
        auto st = group.stats;
        // Until the nearest rank drops below the maximum, the answer is exact.
        st.p999 = st.count < 1000 ? st.absmax : static_cast<float>(group.p999.heights[2]);
        st.p9999 = st.count < 10000 ? st.absmax :
            std::max(st.p999, static_cast<float>(group.p9999.heights[2]));
        result.scales[g] = detail::select_scale(spec_.format, method, st, losses_.empty() ? empty : losses_[g]);
        if (!stats.empty()) stats[g] = st;
    }
    return result;
}

void OnlineCalibrator::reset() {
    std::fill(groups_.begin(), groups_.end(), Group{});
    losses_.clear();
    tokens_ = scored_ = 0;
}

} // namespace kvcal
