#include "test_common.hpp"

using namespace mixed_tier_layer_kld;

int main() {
    const std::vector<double> samples{1.0, 2.0, 3.0, 4.0, 5.0};
    const auto first = bootstrap_mean_ci(samples, 400, 0.9, 42);
    const auto second = bootstrap_mean_ci(samples, 400, 0.9, 42);
    require(close_enough(first.mean, 3.0), "bootstrap mean should equal sample mean");
    require(close_enough(first.lower, second.lower) && close_enough(first.upper, second.upper),
            "bootstrap should be deterministic for a fixed seed");
    require(first.lower <= first.mean && first.mean <= first.upper, "mean should lie in interval");
    return 0;
}
