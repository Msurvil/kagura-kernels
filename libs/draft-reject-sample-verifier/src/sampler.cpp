#include "draft_reject/sampler.hpp"
#include "detail.hpp"

#if defined(DRAFT_REJECT_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace draft_reject {
namespace {

Backend select_backend(Backend requested) {
    if (requested == Backend::automatic) {
        return avx2_available() ? Backend::avx2 : Backend::scalar;
    }
    if (requested == Backend::scalar || (requested == Backend::avx2 && avx2_available())) {
        return requested;
    }
    throw std::invalid_argument("unknown or unavailable sampler backend");
}

void check_target(std::span<const Token> proposals, std::span<const Distribution> target,
                  std::size_t vocabulary) {
    if (vocabulary == 0 || target.empty() || target.size() - 1 != proposals.size()) {
        throw std::invalid_argument("expected K + 1 nonempty target rows");
    }
    for (const auto& row : target) {
        if (row.size() != vocabulary) {
            throw std::invalid_argument("target vocabulary mismatch");
        }
    }
    for (Token token : proposals) {
        if (token >= vocabulary) {
            throw std::out_of_range("proposal outside vocabulary");
        }
    }
}

bool accepts(double p, double q, double unit) noexcept {
    if (p >= q) {
        return true;
    }
    // unit < p / q, without rounding the ratio onto the random draw.
    const double scale = detail::comparison_scale(q);
    return std::fma(-unit, q * scale, p * scale) > 0.0;
}

} // namespace

bool avx2_available() noexcept {
#if !defined(DRAFT_REJECT_HAS_AVX2)
    return false;
#elif defined(_MSC_VER)
    int registers[4];
    __cpuid(registers, 0);
    if (registers[0] < 7) {
        return false;
    }
    __cpuidex(registers, 1, 0);
    constexpr int required = (1 << 12) | (1 << 27) | (1 << 28); // FMA, OSXSAVE, AVX
    if ((registers[2] & required) != required || (_xgetbv(0) & 6) != 6) {
        return false;
    }
    __cpuidex(registers, 7, 0);
    return (registers[1] & (1 << 5)) != 0;
#else
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}

Verification verify_greedy(std::span<const Token> proposals,
                           std::span<const Distribution> target) {
    check_target(proposals, target, target.empty() ? 0 : target.front().size());
    std::size_t i = 0;
    while (i < proposals.size() && proposals[i] == target[i].mode()) {
        ++i;
    }
    return {i, target[i].mode()};
}

Sampler::Sampler(std::size_t vocabulary, Backend backend)
    : backend_(select_backend(backend)), cdf_(detail::checked_size(vocabulary)), order_(vocabulary) {}

double Sampler::build(const Distribution& target, const double* draft) {
    if (cdf_.empty() || target.size() != cdf_.size()) {
        throw std::invalid_argument("target vocabulary mismatch");
    }
    const double* p = target.probabilities().data();
#if defined(DRAFT_REJECT_HAS_AVX2)
    if (backend_ == Backend::avx2) {
        return detail::prefix_avx2(p, draft, cdf_.data(), cdf_.size());
    }
#endif
    return detail::prefix_scalar(p, draft, cdf_.data(), cdf_.size());
}

double Sampler::prepare(const Distribution& target) {
    return build(target, nullptr);
}

double Sampler::prepare_residual(const Distribution& target, const Distribution& draft) {
    if (draft.size() != cdf_.size()) {
        throw std::invalid_argument("draft vocabulary mismatch");
    }
    return build(target, draft.probabilities().data());
}

Token Sampler::draw(double unit) const {
    if (!(unit >= 0.0 && unit < 1.0)) {
        throw std::invalid_argument("draw requires a uniform in [0, 1)");
    }
    if (cdf_.empty() || cdf_.back() == 0.0) {
        throw std::domain_error("cannot draw from a zero-mass CDF");
    }
    const double mass = cdf_.back();
    const double scale = detail::comparison_scale(mass);
#if defined(DRAFT_REJECT_HAS_AVX2)
    if (backend_ == Backend::avx2 && scale == 1.0) {
        return detail::inverse_avx2(cdf_.data(), cdf_.size(), unit, mass);
    }
#endif
    return static_cast<Token>(detail::locate<1>(cdf_.data(), cdf_.size(), unit, mass, scale));
}

Verification Sampler::verify(std::span<const Token> proposals,
                             std::span<const Distribution> draft,
                             std::span<const Distribution> target,
                             std::mt19937_64& engine) {
    check_target(proposals, target, cdf_.size());
    if (draft.size() != proposals.size()) {
        throw std::invalid_argument("expected K draft rows");
    }
    for (const auto& row : draft) {
        if (row.size() != cdf_.size()) {
            throw std::invalid_argument("draft vocabulary mismatch");
        }
    }
    for (std::size_t i = 0; i < proposals.size(); ++i) {
        const Token token = proposals[i];
        const double p = target[i].probabilities()[token];
        const double q = draft[i].probabilities()[token];
        if (!accepts(p, q, uniform01(engine))) {
            if (prepare_residual(target[i], draft[i]) == 0.0) {
                // Rounding can hide a deficit smaller than one ulp of the
                // dominant probability, e.g. target [1,0] vs draft [1,1e-30].
                prepare(target[i]);
            }
            return {i, draw(uniform01(engine))};
        }
    }
    prepare(target.back());
    return {proposals.size(), draw(uniform01(engine))};
}

} // namespace draft_reject
