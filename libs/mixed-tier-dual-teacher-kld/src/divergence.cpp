#include "detail.hpp"

#include <array>
#include <limits>
#include <stdexcept>

#if defined(MIXED_KLD_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace mixed_kld {

bool avx2_available() noexcept {
#if !defined(MIXED_KLD_HAS_AVX2)
    return false;
#elif defined(_MSC_VER)
    int registers[4]{};
    __cpuid(registers, 0);
    if (registers[0] < 7) return false;
    __cpuidex(registers, 1, 0);
    constexpr int required = (1 << 12) | (1 << 27) | (1 << 28); // FMA, OSXSAVE, AVX
    if ((registers[2] & required) != required || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(registers, 7, 0);
    return (registers[1] & (1 << 5)) != 0;
#else
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}

namespace {

Backend resolve(Backend backend) {
    switch (backend) {
    case Backend::scalar: return backend;
    case Backend::automatic: return avx2_available() ? Backend::avx2 : Backend::scalar;
    case Backend::avx2:
        if (!avx2_available()) throw std::runtime_error("AVX2/FMA backend unavailable");
        return backend;
    }
    throw std::invalid_argument("invalid backend");
}

struct Kernel {
    detail::Normalize normalize;
    detail::Compare compare;
    detail::WriteLogs write_logs;
};

Kernel kernel([[maybe_unused]] Backend backend) {
#ifdef MIXED_KLD_HAS_AVX2
    if (backend == Backend::avx2) {
        return {detail::avx2_normalize, detail::avx2_compare, detail::avx2_write_logs};
    }
#endif
    return {detail::scalar_normalize, detail::scalar_compare, detail::scalar_write_logs};
}

struct TopFive {
    std::array<float, 5> values;
    std::array<std::size_t, 5> ids{};
    std::size_t count;

    explicit TopFive(Logits x) : count(std::min(x.size(), ids.size())) {
        values.fill(-std::numeric_limits<float>::infinity());
        for (std::size_t i = 0; i < x.size(); ++i) {
            const float value = x[i];
            if (!std::isfinite(value)) throw std::invalid_argument("non-finite logit");
            if (value <= values.back()) continue;
            // Strict ordering preserves the earlier token on a tie.
            std::size_t slot = values.size() - 1;
            while (slot > 0 && value > values[slot - 1]) {
                values[slot] = values[slot - 1];
                ids[slot] = ids[slot - 1];
                --slot;
            }
            values[slot] = value;
            ids[slot] = i;
        }
    }

    double overlap(const TopFive& other) const {
        std::size_t shared = 0;
        for (std::size_t i = 0; i < count; ++i) {
            for (std::size_t j = 0; j < count; ++j) {
                shared += ids[i] == other.ids[j];
            }
        }
        return static_cast<double>(shared) / static_cast<double>(count);
    }
};

detail::Row prepare(Logits logits, double peak, double* weights, detail::Normalize normalize) {
    const double sum = normalize(logits, peak, weights);
    return {logits, weights, peak, std::log(sum), 1.0 / sum};
}

Comparison comparison(const detail::PairSums& sums, const TopFive& teacher,
                      const TopFive& candidate, double teacher_nll, double candidate_nll) {
    return {std::max(0.0, sums.forward), std::max(0.0, sums.reverse),
            std::clamp(sums.jsd, 0.0, std::numbers::ln2),
            teacher.ids[0] == candidate.ids[0], teacher.overlap(candidate),
            detail::perplexity_delta(teacher_nll, candidate_nll)};
}

std::size_t workspace_size(std::size_t capacity) {
    if (!capacity) throw std::invalid_argument("empty vocabulary");
    if (capacity > std::vector<double>().max_size() / 3) {
        throw std::length_error("vocabulary exceeds workspace limit");
    }
    return 3 * capacity;
}

} // namespace

void log_softmax(Logits logits, std::span<double> output, Backend backend) {
    if (logits.empty() || logits.size() != output.size()) {
        throw std::invalid_argument("expected equal, nonzero input and output sizes");
    }
    const auto k = kernel(resolve(backend));
    const auto row = prepare(logits, TopFive(logits).values[0], nullptr, k.normalize);
    k.write_logs(row, output.data());
}

Evaluator::Evaluator(std::size_t max_vocab, Backend backend)
    : backend_(resolve(backend)), weights_(workspace_size(max_vocab)) {}

Sample Evaluator::evaluate(Logits fp, Logits mid, Logits candidate, std::size_t target_token) {
    const auto n = fp.size();
    if (!n || n != mid.size() || n != candidate.size() || n > capacity()) {
        throw std::invalid_argument("expected equal, nonzero vocabularies within capacity");
    }
    if (target_token >= n) throw std::out_of_range("target token outside vocabulary");

    const TopFive fp_top(fp), mid_top(mid), candidate_top(candidate);
    const auto k = kernel(backend_);
    // log(sum(exp(x - peak))) >= 0, so peak - x[target] bounds the loss
    // from below. Choose the reference normalizer up front for obvious outliers.
    constexpr double loss_limit = 15.0;
    const double lower_bound = std::max({
        static_cast<double>(fp_top.values[0]) - fp[target_token],
        static_cast<double>(mid_top.values[0]) - mid[target_token],
        static_cast<double>(candidate_top.values[0]) - candidate[target_token]});
    const auto normalize = lower_bound > loss_limit ? detail::scalar_normalize : k.normalize;
    const auto f = prepare(fp, fp_top.values[0], weights_.data(), normalize);
    const auto m = prepare(mid, mid_top.values[0], weights_.data() + n, normalize);
    const auto c = prepare(candidate, candidate_top.values[0], weights_.data() + 2 * n, normalize);

    double fn = -f.log_prob(target_token);
    double mn = -m.log_prob(target_token);
    double cn = -c.log_prob(target_token);
    // Large token perplexities amplify even one ulp in log Z. Use identical
    // reference losses for both subtractions whenever one token is very rare.
    if (normalize != detail::scalar_normalize && std::max({fn, mn, cn}) > loss_limit) {
        const auto reference_loss = [target_token](const detail::Row& row) {
            const auto sum = detail::scalar_normalize(row.logits, row.peak, nullptr);
            return (row.peak - row.logits[target_token]) + std::log(sum);
        };
        fn = reference_loss(f);
        mn = reference_loss(m);
        cn = reference_loss(c);
    }
    if (std::max({fn, mn, cn}) > std::log(std::numeric_limits<double>::max())) {
        throw std::overflow_error("target perplexity exceeds FP64 range");
    }

    const auto sums = k.compare(f, m, c);
    const auto absolute = comparison(sums.fp, fp_top, candidate_top, fn, cn);
    const auto relative = comparison(sums.mid, mid_top, candidate_top, mn, cn);
    const double baseline = std::max(0.0, sums.baseline);
    return {absolute, relative, baseline, absolute.forward_kl - baseline, fn, mn, cn};
}

} // namespace mixed_kld
