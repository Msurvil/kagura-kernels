#include "calibration_detail.hpp"

namespace kvcal {
namespace {

bool need_quantiles(Method method, std::span<Statistics> stats) {
    return method == Method::p999 || method == Method::p9999 || !stats.empty();
}

void collect(Spec s, std::span<const float> input, std::span<Scale> scales, Method method,
             std::span<const double> weights, std::span<Statistics> stats,
             std::span<float> scratch) {
    const bool quantiles = need_quantiles(method, stats);
    for (std::size_t g = 0; g < scales.size(); ++g) {
        Statistics st;
        detail::visit(s, g, input, [&](std::size_t, float x) {
            if (quantiles) scratch[st.count] = std::abs(x);
            detail::observe(st, x);
        });
        if (quantiles) {
            const auto n = static_cast<std::size_t>(st.count);
            auto sample = scratch.first(n);
            std::sort(sample.begin(), sample.end());
            st.p999 = sample[n - 1 - n / 1000];
            st.p9999 = sample[n - 1 - n / 10000];
        }
        detail::Losses losses{};
        if (method == Method::mse) detail::score_group(s, g, st, input, weights, losses);
        scales[g] = detail::select_scale(s.format, method, st, losses);
        if (!stats.empty()) stats[g] = st;
    }
}

void validate(Spec s, std::size_t count, Method method, std::span<const double> weights,
              std::span<Statistics> stats, std::size_t groups) {
    detail::check_method(method);
    detail::require(stats.empty() || stats.size() == groups, "wrong statistics count");
    detail::require(weights.empty() || method == Method::mse, "weights require MSE");
    detail::check_weights(s, count, weights);
}

} // namespace

ScaleTable calibrate(Spec s, std::span<const float> input, Method method,
                     std::span<const double> weights, std::span<Statistics> stats) {
    const auto tokens = detail::token_count(s, input);
    const auto groups = s.scales_per_token();
    validate(s, input.size(), method, weights, stats, groups);
    ScaleTable table{s, std::vector<Scale>(groups)};
    if (method == Method::absmax && stats.empty() && s.group_size == 1 && !detail::asymmetric(s.format)) {
        // Keep one running peak per channel and read long key tensors in storage order.
        for (auto& scale : table.scales) scale.step = 0;
        for (std::size_t offset = 0; offset < input.size(); offset += groups) {
            for (std::size_t g = 0; g < groups; ++g)
                table.scales[g].step = std::max(table.scales[g].step, std::abs(input[offset + g]));
        }
        for (auto& scale : table.scales) scale = detail::make_scale(s.format, 0, scale.step);
        return table;
    }
    std::vector<float> scratch(need_quantiles(method, stats) ? tokens * s.group_size : 0);
    collect(s, input, table.scales, method, weights, stats, scratch);
    return table;
}

void calibrate_tokens(Spec s, std::span<const float> input, std::span<Scale> scales,
                      Method method, std::span<const double> weights,
                      std::span<Statistics> stats, std::span<float> scratch) {
    const auto tokens = detail::token_count(s, input);
    const auto groups = s.scales_per_token();
    detail::require(scales.size() == tokens * groups, "wrong token scale count");
    validate(s, input.size(), method, weights, stats, scales.size());
    detail::require(!need_quantiles(method, stats) || scratch.size() >= s.group_size,
                    "short quantile scratch buffer");
    const auto stride = s.elements_per_token();
    const auto nw = weights.size() / tokens;
    for (std::size_t t = 0; t < tokens; ++t) {
        collect(s, input.subspan(t * stride, stride), scales.subspan(t * groups, groups), method,
                nw ? weights.subspan(t * nw, nw) : weights,
                stats.empty() ? stats : stats.subspan(t * groups, groups), scratch);
    }
}

} // namespace kvcal
