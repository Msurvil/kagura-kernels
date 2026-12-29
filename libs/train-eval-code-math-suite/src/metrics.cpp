#include "tecm/metrics.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace tecm {
namespace {

double log_combination(std::size_t n, std::size_t k) {
  if (k > n) return -std::numeric_limits<double>::infinity();
  k = std::min(k, n - k);
  double result = 0.0;
  for (std::size_t i = 1; i <= k; ++i) {
    result += std::log(static_cast<double>(n - k + i));
    result -= std::log(static_cast<double>(i));
  }
  return result;
}

double normal_cdf(double x) {
  return 0.5 * std::erfc(-x / std::sqrt(2.0));
}

}  // namespace

double pass_at_k(std::size_t n, std::size_t c, std::size_t k) {
  if (n == 0 || k == 0 || k > n) return 0.0;
  c = std::min(c, n);
  if (c == 0) return 0.0;
  if (k == 1) return static_cast<double>(c) / static_cast<double>(n);
  if (n - c < k) return 1.0;
  const double log_ratio = log_combination(n - c, k) - log_combination(n, k);
  if (!std::isfinite(log_ratio)) return 1.0;
  const double result = -std::expm1(log_ratio);
  return std::clamp(result, 0.0, 1.0);
}

WilsonInterval wilson_interval(std::size_t successes, std::size_t trials,
                               double z) {
  if (trials == 0 || !std::isfinite(z) || z < 0.0) return {0.0, 0.0};
  successes = std::min(successes, trials);
  const double n = static_cast<double>(trials);
  const double p = static_cast<double>(successes) / n;
  const double z2 = z * z;
  const double denominator = 1.0 + z2 / n;
  const double centre = (p + z2 / (2.0 * n)) / denominator;
  const double margin = z * std::sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n) /
                        denominator;
  return {std::clamp(centre - margin, 0.0, 1.0),
          std::clamp(centre + margin, 0.0, 1.0)};
}

McNemarResult mcnemar_test(const bool* baseline_correct,
                           const bool* candidate_correct, std::size_t count,
                           double alpha) {
  McNemarResult result{};
  if (baseline_correct == nullptr || candidate_correct == nullptr || count == 0 ||
      !(alpha > 0.0 && alpha < 1.0)) {
    return result;
  }
  for (std::size_t i = 0; i < count; ++i) {
    if (baseline_correct[i] == candidate_correct[i]) {
      ++result.ties;
    } else if (candidate_correct[i]) {
      ++result.candidate_wins;
    } else {
      ++result.baseline_wins;
    }
  }
  const std::size_t discordant = result.candidate_wins + result.baseline_wins;
  if (discordant == 0) {
    result.p_value = 1.0;
    return result;
  }
  const double difference =
      std::abs(static_cast<double>(result.candidate_wins) -
               static_cast<double>(result.baseline_wins));
  result.statistic = (difference - 1.0) * (difference - 1.0) /
                     static_cast<double>(discordant);
  if (discordant <= 100000) {
    const std::size_t lower_tail = std::min(result.candidate_wins, result.baseline_wins);
    double term = std::exp(log_combination(discordant, lower_tail) -
                           static_cast<double>(discordant) * std::log(2.0));
    double tail = term;
    for (std::size_t i = lower_tail; i > 0; --i) {
      term *= static_cast<double>(i) /
              static_cast<double>(discordant - i + 1);
      tail += term;
    }
    result.p_value = std::clamp(2.0 * tail, 0.0, 1.0);
  } else {
    const double z = difference / std::sqrt(static_cast<double>(discordant));
    result.p_value = std::clamp(2.0 * (1.0 - normal_cdf(z)), 0.0, 1.0);
  }
  result.significant = result.p_value < alpha;
  return result;
}

McNemarResult mcnemar_test(const std::vector<bool>& baseline_correct,
                           const std::vector<bool>& candidate_correct,
                           double alpha) {
  const std::size_t count = std::min(baseline_correct.size(), candidate_correct.size());
  McNemarResult result{};
  if (count == 0 || baseline_correct.size() != candidate_correct.size() ||
      !(alpha > 0.0 && alpha < 1.0)) {
    return result;
  }
  for (std::size_t i = 0; i < count; ++i) {
    if (baseline_correct[i] == candidate_correct[i]) ++result.ties;
    else if (candidate_correct[i]) ++result.candidate_wins;
    else ++result.baseline_wins;
  }
  const std::size_t discordant = result.candidate_wins + result.baseline_wins;
  if (discordant == 0) { result.p_value = 1.0; return result; }
  const double difference = std::abs(static_cast<double>(result.candidate_wins) -
                                     static_cast<double>(result.baseline_wins));
  result.statistic = (difference - 1.0) * (difference - 1.0) /
                     static_cast<double>(discordant);
  if (discordant <= 100000) {
    const std::size_t lower_tail = std::min(result.candidate_wins, result.baseline_wins);
    double term = std::exp(log_combination(discordant, lower_tail) -
                           static_cast<double>(discordant) * std::log(2.0));
    double tail = term;
    for (std::size_t i = lower_tail; i > 0; --i) {
      term *= static_cast<double>(i) /
              static_cast<double>(discordant - i + 1);
      tail += term;
    }
    result.p_value = std::clamp(2.0 * tail, 0.0, 1.0);
  } else {
    const double z = difference / std::sqrt(static_cast<double>(discordant));
    result.p_value = std::clamp(2.0 * (1.0 - normal_cdf(z)), 0.0, 1.0);
  }
  result.significant = result.p_value < alpha;
  return result;
}

}  // namespace tecm
