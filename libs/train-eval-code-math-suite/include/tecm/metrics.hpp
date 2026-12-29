#pragma once

#include <cstddef>
#include <vector>

namespace tecm {

struct WilsonInterval {
  double lower{};
  double upper{};
};

struct McNemarResult {
  std::size_t candidate_wins{};
  std::size_t baseline_wins{};
  std::size_t ties{};
  double statistic{};
  double p_value{};
  bool significant{};
};

// Exact unbiased estimator. Returns zero for invalid k or no successful samples.
double pass_at_k(std::size_t n, std::size_t c, std::size_t k);

WilsonInterval wilson_interval(std::size_t successes, std::size_t trials,
                               double z = 1.959963984540054);

McNemarResult mcnemar_test(const bool* baseline_correct,
                           const bool* candidate_correct, std::size_t count,
                           double alpha = 0.05);

McNemarResult mcnemar_test(const std::vector<bool>& baseline_correct,
                           const std::vector<bool>& candidate_correct,
                           double alpha = 0.05);

}  // namespace tecm
