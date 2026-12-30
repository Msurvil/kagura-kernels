#include "kernels.hpp"

#include <cmath>

namespace serve_sampler::detail {
namespace {

Status argmax(std::span<const float> scores, Ranked& best) noexcept {
    best = {-infinity, no_token};
    for (std::size_t i = 0; i < scores.size(); ++i) {
        const float x = scores[i];
        if (!(x < infinity)) {
            return Status::invalid_logit;
        }
        if (x > best.score) {
            best = {x, static_cast<TokenId>(i)};
        }
    }
    return best.id == no_token ? Status::all_masked : Status::ok;
}

Status select(std::span<const float> scores, TopK& top) noexcept {
    for (std::size_t i = 0; i < scores.size(); ++i) {
        const float x = scores[i];
        if (!(x < infinity)) {
            return Status::invalid_logit;
        }
        top.offer(x, static_cast<TokenId>(i));
    }
    return top.size() == 0 ? Status::all_masked : Status::ok;
}

std::size_t weights(Ranked* items, double* mass, std::size_t n, float peak,
                    const Parameters& params, Math) noexcept {
    std::size_t kept = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const double delta = static_cast<double>(items[i].score) - peak;
        const double w = std::exp(delta / params.temperature);
        if (w > 0.0 && w >= params.min_p) {
            mass[kept] = w;
            items[kept++] = items[i];
        }
    }
    return kept;
}

void normalize(double* mass, std::size_t n, double inverse) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        mass[i] *= inverse;
    }
}

} // namespace

const Kernels scalar{argmax, select, weights, normalize};

} // namespace serve_sampler::detail
