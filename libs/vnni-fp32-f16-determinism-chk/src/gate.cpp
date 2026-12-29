#include "parity/gate.hpp"

#include <cmath>

namespace parity {
std::string_view name(Check c) noexcept {
    switch (c) {
    case Check::finite_pairs: return "minimum finite pairs";
    case Check::nonfinite_values: return "maximum nonfinite values";
    case Check::cosine: return "minimum cosine";
    case Check::max_abs: return "maximum absolute error";
    case Check::overlap: return "minimum top-k overlap";
    case Check::repeatability: return "bit-exact repeats";
    }
    return "unknown";
}

void DeterminismGate::set(Kernel k, Thresholds t) {
    if (!(t.cosine_floor >= -1 && t.cosine_floor <= 1 && t.max_abs_ceiling >= 0 &&
          t.overlap_floor >= 0 && t.overlap_floor <= 1))
        throw std::invalid_argument("invalid gate thresholds");
    policies_.at(static_cast<std::size_t>(k)) = t;
}

Thresholds DeterminismGate::get(Kernel k) const {
    return policies_.at(static_cast<std::size_t>(k));
}

GateReport DeterminismGate::assess(Kernel k, const ParityMetrics& m, const Repeatability& r) const {
    const auto t = get(k);
    GateReport report{k, t, m, r};
    auto fail = [&](Check c, double value, double limit) {
        report.violations[report.count++] = {c, value, limit};
    };
    if (!m.finite_pairs) fail(Check::finite_pairs, 0, 1);
    if (t.strict_finite && (m.nan_count || m.inf_count))
        fail(Check::nonfinite_values, static_cast<double>(m.nan_count + m.inf_count), 0);
    if (!std::isfinite(m.cosine) || m.cosine < t.cosine_floor)
        fail(Check::cosine, m.cosine, t.cosine_floor);
    if (!std::isfinite(m.max_abs_err) || m.max_abs_err > t.max_abs_ceiling)
        fail(Check::max_abs, m.max_abs_err, t.max_abs_ceiling);
    if (!std::isfinite(m.top_k_overlap) || m.top_k_overlap < t.overlap_floor)
        fail(Check::overlap, m.top_k_overlap, t.overlap_floor);
    if (t.require_bit_exact && (!r.bit_exact || r.runs < 2))
        fail(Check::repeatability, 0, 1);
    return report;
}
} // namespace parity
