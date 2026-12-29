#include "detail.hpp"

#include <numeric>
#include <utility>

namespace retention_guard {
namespace {

bool retained(double kl, double preserve, Bounds bounds) {
    return kl <= bounds.kl_cap && preserve >= bounds.top1_floor;
}

}  // namespace

Decision check(const Summary& summary, Bounds bounds) {
    detail::validate_bounds(bounds);
    return {retained(summary.worst.kl, summary.worst.top1_preserve, bounds),
            summary.target_shift >= bounds.min_target_shift};
}

SafeScaleFinder::SafeScaleFinder(Bounds bounds) : bounds_(bounds) {
    detail::validate_bounds(bounds);
}

SearchResult SafeScaleFinder::find(const ProbeSuite& suite, SearchOptions options) const {
    detail::validate_alpha(options.alpha_max);
    if (!std::isfinite(options.tolerance) || options.tolerance <= 0 || !options.max_iterations)
        throw std::invalid_argument("invalid search tolerance or iteration budget");

    double lower = 0, upper = options.alpha_max;
    double best_alpha = 0, best_shift = 0;
    bool found = bounds_.min_target_shift <= 0;
    std::size_t iterations = 0;

    // For linear logits, KL' = alpha * Var_Q(direction) and a lost baseline
    // winner cannot return. The pooled log-target gain is concave. Its slope
    // distinguishes a missed target to the left of its peak from one to the right.
    auto probe = [&](double alpha) {
        const auto t = suite.data_->trial(alpha);
        if (!retained(t.kl, t.preserve, bounds_)) {
            upper = alpha;
            return;
        }
        if (t.shift >= bounds_.min_target_shift) {
            found = true;
            best_alpha = lower = alpha;
            return;
        }
        if (!found && t.shift > best_shift) {
            best_shift = t.shift;
            best_alpha = alpha;
        }
        if (!found && t.slope == 0) {
            // Even the stationary maximum missed the target.
            lower = upper = alpha;
        } else if (!found && t.slope > 0) {
            lower = alpha;
        } else {
            upper = alpha;
        }
    };

    if (upper > 0) probe(upper);
    while (iterations < options.max_iterations && (!found || upper - lower > options.tolerance)) {
        const double mid = std::midpoint(lower, upper);
        if (mid == lower || mid == upper) break;
        probe(mid);
        ++iterations;
    }
    const bool exhausted = std::nextafter(lower, upper) == upper;
    const bool converged = exhausted || (found && upper - lower <= options.tolerance);
    auto candidate = suite.evaluate(best_alpha, Backend::scalar);
    auto status = SearchStatus::iteration_limit;
    if (converged) {
        status = found && check(candidate.summary, bounds_).accepted()
                     ? SearchStatus::accepted : SearchStatus::infeasible;
    }
    return {status, status == SearchStatus::accepted ? best_alpha : 0.0,
            upper, iterations, std::move(candidate), bounds_};
}

}  // namespace retention_guard
