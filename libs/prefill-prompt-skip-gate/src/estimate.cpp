#include "prompt_skip/estimate.hpp"

#include <limits>
#include <stdexcept>

namespace prompt_skip {
namespace {

using Count = std::uint64_t;
constexpr Count limit = std::numeric_limits<Count>::max();

Count add(Count a, Count b) {
    if (b > limit - a) {
        throw std::overflow_error("work total overflow");
    }
    return a + b;
}

Count multiply(Count a, Count b) {
    if (a && b > limit / a) {
        throw std::overflow_error("work product overflow");
    }
    return a * b;
}

Work sum(Work a, Work b) {
    return {add(a.flops, b.flops), add(a.weight_bytes, b.weight_bytes)};
}

Work cost(CostModel model, Count tokens, Count pairs) {
    const Work rows{add(multiply(tokens, model.per_row.flops),
                        multiply(pairs, model.flops_per_causal_pair)),
                    multiply(tokens, model.per_row.weight_bytes)};
    return sum(model.fixed, rows);
}

double reduction(Count dense, Count gated) noexcept {
    if (dense == 0) {
        return 0.0;
    }
    return 100.0 * static_cast<double>(dense - gated) / static_cast<double>(dense);
}

} // namespace

double Estimate::flop_reduction_pct() const noexcept {
    return reduction(dense.flops, gated.flops);
}

double Estimate::weight_reduction_pct() const noexcept {
    return reduction(dense.weight_bytes, gated.weight_bytes);
}

Estimate& Estimate::operator+=(const Estimate& layer) {
    *this = Estimate{sum(dense, layer.dense), sum(gated, layer.gated)};
    return *this;
}

Estimate estimate(std::span<const std::uint8_t> keep_mask, CostModel model) {
    Count retained = 0;
    Count all_pairs = 0;
    Count kept_pairs = 0;
    for (std::size_t i = 0; i < keep_mask.size(); ++i) {
        if (keep_mask[i] > 1) {
            throw std::invalid_argument("keep mask must contain only zeros and ones");
        }
        retained += keep_mask[i];
        if (model.flops_per_causal_pair) {
            all_pairs = add(all_pairs, i + 1);
            if (keep_mask[i]) {
                kept_pairs = add(kept_pairs, i + 1);
            }
        }
    }
    return {cost(model, keep_mask.size(), all_pairs), cost(model, retained, kept_pairs)};
}

} // namespace prompt_skip
