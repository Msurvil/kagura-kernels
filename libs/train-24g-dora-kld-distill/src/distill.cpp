#include "detail.hpp"

#include <array>
#include <cmath>
#include <stdexcept>

namespace dora {

Loss distill(const Teacher& teacher, std::span<const double> logits,
             std::span<double> d_logits, LossOptions options, Backend backend) {
    const auto n = logits.size();
    const auto k = teacher.indices.size();
    if (!k || k > top_k || k > n || k != teacher.probabilities.size() ||
        n != d_logits.size() || (k == n && teacher.tail != 0.0))
        throw std::invalid_argument("invalid teacher or logit dimensions");
    const auto [temperature, kl, jsd] = options;
    if (!std::isfinite(temperature) || temperature <= 0.0 ||
        !std::isfinite(kl) || kl < 0.0 || !std::isfinite(jsd) || jsd < 0.0)
        throw std::invalid_argument("invalid temperature or loss weight");

    std::array<std::size_t, 2 * top_k> seen;
    seen.fill(n);
    double mass = teacher.tail;
    for (std::size_t i = 0; i < k; ++i) {
        const auto id = teacher.indices[i];
        const double p = teacher.probabilities[i];
        if (id >= n || !std::isfinite(p) || p < 0.0)
            throw std::invalid_argument("invalid teacher index or probability");
        auto slot = id % seen.size();
        while (seen[slot] != n) {
            if (seen[slot] == id) throw std::invalid_argument("duplicate teacher index");
            slot = (slot + 1) % seen.size();
        }
        seen[slot] = id;
        mass += p;
    }
    if (teacher.tail < 0.0 || !std::isfinite(mass) || std::abs(mass - 1.0) > 1e-12)
        throw std::invalid_argument("invalid teacher mass");

    return detail::select(backend).distill(teacher, logits, d_logits.data(), options, mass);
}

} // namespace dora
