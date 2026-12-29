#include "internal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <stdexcept>

#if defined(PPL_GATE_X86) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace ppl_gate {
namespace {

bool detect_avx2() noexcept {
#if defined(PPL_GATE_X86) && defined(_MSC_VER)
    int regs[4];
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuidex(regs, 1, 0);
    constexpr int required = (1 << 12) | (1 << 27) | (1 << 28);  // FMA, OSXSAVE, AVX
    if ((regs[2] & required) != required || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#elif defined(PPL_GATE_X86)
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    return false;
#endif
}

bool better(detail::Ranked a, detail::Ranked b) {
    return a.value > b.value || (a.value == b.value && a.id < b.id);
}

template<std::size_t K>
void visit_token(std::array<detail::Ranked, K>& entries, float value, std::size_t id) {
    // Visit ids in increasing order so a tie can never evict an earlier token.
    if (id < K) {
        entries[id] = {value, id};
        if (id + 1 == K) std::make_heap(entries.begin(), entries.end(), better);
    } else if (value > entries.front().value) {
        std::pop_heap(entries.begin(), entries.end(), better);
        entries.back() = {value, id};
        std::push_heap(entries.begin(), entries.end(), better);
    }
}

using detail::Sum;

// Identical reductions keep PPL bitwise reproducible even in mixed-NLL suites.
// Exponentiating the suite mean can amplify a one-ulp difference in a single slot.
detail::Pair scalar_sums(const detail::Logits& inputs) {
    Sum ref, cand;
    for (std::size_t i = 0; i < inputs.reference.size(); ++i) {
        ref.add(std::exp(inputs.reference[i] - inputs.ref_max));
        cand.add(std::exp(inputs.candidate[i] - inputs.cand_max));
    }
    return {ref.value, cand.value};
}

double restricted_kl(const std::array<detail::Ranked, 64>& top, std::span<const float> candidate) {
    const double ref_max = top[0].value;
    double cand_max = candidate[top[0].id];
    for (const auto token : top)
        cand_max = std::max(cand_max, static_cast<double>(candidate[token.id]));

    Sum ref, cand, weighted;
    for (const auto token : top) {
        const double r = token.value - ref_max;
        const double c = candidate[token.id] - cand_max;
        const double weight = std::exp(r);
        ref.add(weight);
        cand.add(std::exp(c));
        weighted.add(weight * (r - c));
    }
    return std::max(0.0, weighted.value / ref.value + (std::log(cand.value) - std::log(ref.value)));
}

}  // namespace

bool avx2_available() noexcept {
    static const bool available = detect_avx2();
    return available;
}

void detail::Ranking::visit(float ref, float cand, std::size_t id) {
    if (!std::isfinite(ref) || !std::isfinite(cand))
        throw std::invalid_argument("Non-finite logit");
    visit_token(reference, ref, id);
    visit_token(candidate, cand, id);
}

detail::Divergence detail::scalar_divergence(const Logits& inputs, Pair log_sums, std::size_t begin) {
    Sum kl, jsd;
    for (std::size_t i = begin; i < inputs.reference.size(); ++i) {
        const double lp = (inputs.reference[i] - inputs.ref_max) - log_sums.ref;
        const double lq = (inputs.candidate[i] - inputs.cand_max) - log_sums.cand;
        if (lp == lq) continue;
        const double p = std::exp(lp);
        const double q = std::exp(lq);
        kl.add(p * (lp - lq));
        if (p + q > 0) {
            const double lm = std::log(p + q) - std::numbers::ln2;
            jsd.add(0.5 * (p * (lp - lm) + q * (lq - lm)));
        }
    }
    return {kl.value, jsd.value};
}

SampleMetrics evaluate(std::span<const float> reference, std::span<const float> candidate,
                       std::size_t target, Backend backend) {
    if (reference.size() != candidate.size() || target >= reference.size())
        throw std::invalid_argument("Expected equally sized nonempty logits and a valid target");
    if (backend == Backend::avx2 && !avx2_available())
        throw std::runtime_error("AVX2/FMA unavailable in this build or on this CPU");
    if (backend != Backend::automatic && backend != Backend::scalar && backend != Backend::avx2)
        throw std::invalid_argument("Unknown backend");

    detail::Ranking ranking;
    auto& ref = ranking.reference;
    auto& cand = ranking.candidate;
    std::size_t position = 0;
    const auto initial = std::min(ref.size(), reference.size());
    for (; position < initial; ++position)
        ranking.visit(reference[position], candidate[position], position);
#ifdef PPL_GATE_X86
    const bool vectorized = backend != Backend::scalar && avx2_available();
    if (vectorized) detail::rank_blocks(reference, candidate, ranking, position);
#endif
    for (; position < reference.size(); ++position)
        ranking.visit(reference[position], candidate[position], position);
    std::sort(ref.begin(), ref.begin() + initial, better);
    std::sort(cand.begin(), cand.begin() + std::min(cand.size(), candidate.size()), better);
    const std::size_t k = std::min<std::size_t>(5, reference.size());
    std::size_t overlap = 0;
    for (std::size_t i = 0; i < k; ++i)
        for (std::size_t j = 0; j < k; ++j)
            overlap += ref[i].id == cand[j].id;

    const detail::Logits inputs{reference, candidate, ref[0].value, cand[0].value};
    const double r = inputs.ref_max - reference[target];
    const double c = inputs.cand_max - candidate[target];
    const auto sums = scalar_sums(inputs);
    const detail::Pair logs{std::log(sums.ref), std::log(sums.cand)};
    const double rn = r + logs.ref;
    const double cn = c + logs.cand;
    const double rp = std::exp(rn);
    const double cp = std::exp(cn);
    if (!std::isfinite(rp) || !std::isfinite(cp))
        throw std::overflow_error("Perplexity exceeds FP64 range");

    detail::Divergence divergence;
#ifdef PPL_GATE_X86
    if (vectorized)
        divergence = detail::vector_divergence(inputs, logs);
    else
#endif
        divergence = detail::scalar_divergence(inputs, logs);

    const double kl = std::max(0.0, divergence.kl);
    return {rn, cn, rp, cp, cp - rp, kl,
            reference.size() <= 64 ? kl : restricted_kl(ref, candidate),
            std::clamp(divergence.jsd, 0.0, std::numbers::ln2),
            ref[0].id != cand[0].id, static_cast<double>(overlap) / k,
            overlap != k};
}

}  // namespace ppl_gate
