#include "detail.hpp"

namespace mixed_kld::detail {

double scalar_normalize(Logits x, double peak, double* weights) {
    double sum = 0, error = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double weight = std::exp(static_cast<double>(x[i]) - peak);
        if (weights) {
            weights[i] = weight;
        }
        const double corrected = weight - error;
        const double next = sum + corrected;
        error = (next - sum) - corrected;
        sum = next;
    }
    return sum;
}

Sums scalar_compare(const Row& fp, const Row& mid, const Row& c) {
    Sums sums;
    for (std::size_t i = 0; i < c.logits.size(); ++i) {
        add_token(sums, fp, mid, c, i);
    }
    return sums;
}

void scalar_write_logs(const Row& row, double* output) {
    for (std::size_t i = 0; i < row.logits.size(); ++i) {
        output[i] = row.log_prob(i);
    }
}

} // namespace mixed_kld::detail
