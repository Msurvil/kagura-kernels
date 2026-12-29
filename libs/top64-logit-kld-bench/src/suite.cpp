// SPDX-License-Identifier: MIT
#include "top64/top64.hpp"

#include <cmath>
#include <iomanip>
#include <locale>
#include <sstream>
#include <stdexcept>

namespace top64 {

void SuiteAggregator::add(const Comparison& result) noexcept {
    ++count_;
    disagreements_ += !result.top1_match;
    sums_.kl += result.kl;
    sums_.kl_lower += result.kl_lower;
    sums_.kl_upper += result.kl_upper;
    sums_.js += result.js;
    sums_.js_lower += result.js_lower;
    sums_.js_upper += result.js_upper;
    sums_.top5_overlap += result.top5_overlap;
    sums_.top1_prob_delta += result.top1_prob_delta;
    sums_.cosine_similarity += result.cosine_similarity;
    sums_.target_nll_delta += result.target_nll_delta;
    sums_.reference_nll += result.reference_nll;
    sums_.candidate_nll += result.candidate_nll;
}

SuiteSummary SuiteAggregator::summary(Gate gate) const {
    if (!(gate.max_mean_kld >= 0) || !(gate.max_top1_disagreement >= 0 &&
                                      gate.max_top1_disagreement <= 1))
        throw std::invalid_argument("invalid gate threshold");
    SuiteSummary out;
    if (count_ == 0) return out;
    out.tokens = count_;
    const auto n = static_cast<double>(count_);
    out.mean_kld = sums_.kl / n;
    out.mean_kl_lower = sums_.kl_lower / n;
    out.mean_kl_upper = sums_.kl_upper / n;
    out.mean_js = sums_.js / n;
    out.mean_js_lower = sums_.js_lower / n;
    out.mean_js_upper = sums_.js_upper / n;
    out.top1_disagreement = static_cast<double>(disagreements_) / n;
    out.mean_top5_overlap = sums_.top5_overlap / n;
    out.mean_top1_prob_delta = sums_.top1_prob_delta / n;
    out.mean_cosine_similarity = sums_.cosine_similarity / n;
    out.mean_target_nll_delta = sums_.target_nll_delta / n;
    out.reference_ppl = std::exp(sums_.reference_nll / n);
    out.candidate_ppl = std::exp(sums_.candidate_nll / n);
    const auto delta = out.mean_target_nll_delta;
    if (delta > 0) out.delta_ppl = -out.candidate_ppl * std::expm1(-delta);
    if (delta < 0) out.delta_ppl = out.reference_ppl * std::expm1(delta);
    out.passed = out.mean_kld <= gate.max_mean_kld &&
                 out.top1_disagreement <= gate.max_top1_disagreement;
    return out;
}

namespace {
struct Metric { const char* name; double SuiteSummary::*field; };
constexpr Metric metrics[] = {
    {"mean_kld", &SuiteSummary::mean_kld},
    {"mean_kl_lower", &SuiteSummary::mean_kl_lower},
    {"mean_kl_upper", &SuiteSummary::mean_kl_upper},
    {"mean_js", &SuiteSummary::mean_js},
    {"mean_js_lower", &SuiteSummary::mean_js_lower},
    {"mean_js_upper", &SuiteSummary::mean_js_upper},
    {"top1_disagreement", &SuiteSummary::top1_disagreement},
    {"mean_top5_overlap", &SuiteSummary::mean_top5_overlap},
    {"mean_top1_prob_delta", &SuiteSummary::mean_top1_prob_delta},
    {"mean_cosine_similarity", &SuiteSummary::mean_cosine_similarity},
    {"mean_target_nll_delta", &SuiteSummary::mean_target_nll_delta},
    {"reference_ppl", &SuiteSummary::reference_ppl},
    {"candidate_ppl", &SuiteSummary::candidate_ppl},
    {"delta_ppl", &SuiteSummary::delta_ppl},
};
} // namespace

std::string SuiteSummary::markdown() const {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << "**" << (passed ? "PASS" : "FAIL") << "**\n\n"
        << "| Metric | Value |\n|:---|---:|\n| tokens | " << tokens << " |\n"
        << std::setprecision(10);
    for (auto [name, field] : metrics) out << "| " << name << " | " << this->*field << " |\n";
    return out.str();
}

std::string SuiteSummary::json() const {
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << "{\"decision\":\"" << (passed ? "PASS" : "FAIL") << "\",\"tokens\":" << tokens
        << std::setprecision(std::numeric_limits<double>::max_digits10);
    for (auto [name, field] : metrics) {
        out << ",\"" << name << "\":";
        const double value = this->*field;
        if (std::isfinite(value)) out << value;
        else out << "null";
    }
    out << '}';
    return out.str();
}

} // namespace top64
