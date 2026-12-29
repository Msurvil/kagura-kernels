#pragma once

#include "detail.hpp"
#include "kvcal/calibration.hpp"

namespace kvcal::detail {

inline void check_method(Method method) {
    require(method >= Method::absmax && method <= Method::mse, "unknown calibration method");
}

inline std::size_t token_count(Spec s, std::span<const float> input) {
    const auto n = s.elements_per_token();
    require(!input.empty() && input.size() % n == 0, "expected complete KV tokens");
    check_input(input);
    return input.size() / n;
}

inline void check_weights(Spec s, std::size_t n, std::span<const double> weights) {
    require(weights.empty() || weights.size() == n || weights.size() == n / s.channels,
            "expected per-head or per-element weights");
    for (double w : weights)
        require(std::isfinite(w) && w >= 0, "weights must be finite and nonnegative");
}

inline void observe(Statistics& st, float x) {
    if (st.count++ == 0) st.minimum = st.maximum = x;
    else {
        st.minimum = std::min(st.minimum, x);
        st.maximum = std::max(st.maximum, x);
    }
    st.absmax = std::max(st.absmax, std::abs(x));
}

// Visit one group across contiguous tokens, preserving stream order.
template<class Visitor>
void visit(Spec s, std::size_t group, std::span<const float> input, Visitor visit_element) {
    const auto groups = s.groups_per_head();
    const auto d = group % groups * s.group_size;
    const auto width = std::min<std::size_t>(s.channels - d, s.group_size);
    const auto stride = s.elements_per_token();
    const auto start = (group / groups) * s.channels + d;
    for (std::size_t t = 0; t < input.size(); t += stride) {
        for (std::size_t j = 0; j < width; ++j) {
            const auto i = t + start + j;
            visit_element(i, input[i]);
        }
    }
}

using Losses = std::array<double, 31>;

inline float grid_alpha(std::size_t i) {
    return static_cast<float>(100 - i) / 100.0f;
}

inline void score_group(Spec s, std::size_t g, const Statistics& st,
                        std::span<const float> input, std::span<const double> weights,
                        Losses& losses) {
    std::array<Scale, 31> options;
    for (std::size_t i = 0; i < options.size(); ++i)
        options[i] = make_scale(s.format, st.minimum, st.maximum, grid_alpha(i));

    visit(s, g, input, [&](std::size_t idx, float x) {
        const double weight = weights.empty() ? 1.0 :
            weights[weights.size() == input.size() ? idx : idx / s.channels];
        for (std::size_t i = 0; i < options.size(); ++i) {
            const auto code = encode(x, s.format, options[i]);
            const double error = static_cast<double>(x) - decode(code, s.format, options[i]);
            losses[i] += weight * (error * error);
        }
    });
}

inline Scale select_scale(Format f, Method method, Statistics& st, const Losses& losses) {
    if (method == Method::mse) {
        const auto best = std::min_element(losses.begin(), losses.end());
        if (!std::isfinite(*best)) throw std::overflow_error("MSE loss overflow");
        st.alpha = grid_alpha(static_cast<std::size_t>(best - losses.begin()));
    }
    if (method == Method::p999 || method == Method::p9999) {
        const float bound = method == Method::p999 ? st.p999 : st.p9999;
        if (bound > 0)
            return make_scale(f, std::max(st.minimum, -bound), std::min(st.maximum, bound));
    }
    return make_scale(f, st.minimum, st.maximum, st.alpha);
}

} // namespace kvcal::detail
