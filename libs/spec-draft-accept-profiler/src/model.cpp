#include "spec_draft/model.hpp"
#include "spec_draft/profiler.hpp"

#include <cmath>

namespace spec_draft {
namespace {

bool valid(const Model& model) noexcept {
    return model.alpha >= 0.0 && model.alpha <= 1.0 &&
           std::isfinite(model.draft_cost_ms) && model.draft_cost_ms >= 0.0 &&
           std::isfinite(model.baseline_ms) && model.baseline_ms > 0.0;
}

std::optional<Estimate> estimate(const Model& model, std::size_t k, double verify_ms,
                                 double mean) noexcept {
    if (!(verify_ms > 0.0) || !std::isfinite(verify_ms)) return std::nullopt;
    const double cost = static_cast<double>(k) * model.draft_cost_ms + verify_ms;
    const double per_token = cost / mean;
    if (!std::isfinite(cost) || per_token == 0.0) return std::nullopt;
    const double speedup = model.baseline_ms / per_token;
    if (!std::isfinite(speedup) || speedup == 0.0) return std::nullopt;
    return Estimate{k, mean, cost, per_token, speedup, per_token < model.baseline_ms};
}

} // namespace

std::optional<Estimate> Model::evaluate(std::size_t k, double verify_ms) const noexcept {
    if (!valid(*this) || !k || k > max_depth) return std::nullopt;
    // Horner evaluation of 1 + alpha + ... + alpha^K also handles alpha = 1.
    double mean = 1.0;
    for (std::size_t i = 0; i < k; ++i) mean = 1.0 + alpha * mean;
    return estimate(*this, k, verify_ms, mean);
}

std::optional<Estimate> Model::optimal(std::span<const double> verify_ms) const noexcept {
    if (!valid(*this) || verify_ms.empty() || verify_ms.size() > max_depth) return std::nullopt;
    Estimate best{0, 1.0, baseline_ms, baseline_ms, 1.0, false};
    double mean = 1.0;
    for (std::size_t i = 0; i < verify_ms.size(); ++i) {
        mean = 1.0 + alpha * mean;
        const auto candidate = estimate(*this, i + 1, verify_ms[i], mean);
        if (!candidate) return std::nullopt;
        if (candidate->ms_per_token < best.ms_per_token) best = *candidate;
    }
    return best;
}

} // namespace spec_draft
