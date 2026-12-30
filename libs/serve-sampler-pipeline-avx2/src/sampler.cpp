#include "kernels.hpp"

#include <cmath>
#include <stdexcept>
#include <vector>

#if defined(SAMPLER_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace serve_sampler {

bool avx2_available() noexcept {
#if !defined(SAMPLER_HAS_AVX2)
    return false;
#elif defined(_MSC_VER)
    int regs[4];
    __cpuid(regs, 0);
    if (regs[0] < 7) {
        return false;
    }
    __cpuidex(regs, 1, 0);
    constexpr int required = (1 << 12) | (1 << 27) | (1 << 28); // FMA, OSXSAVE, AVX
    if ((regs[2] & required) != required || (_xgetbv(0) & 6) != 6) {
        return false;
    }
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}

namespace {

const detail::Kernels& resolve(Backend backend) {
    if (backend == Backend::scalar) {
        return detail::scalar;
    }
#ifdef SAMPLER_HAS_AVX2
    if (avx2_available()) {
        return detail::avx2;
    }
#endif
    if (backend == Backend::avx2) {
        throw std::invalid_argument("AVX2 and FMA are unavailable");
    }
    return detail::scalar;
}

bool valid(const Parameters& p) noexcept {
    return std::isfinite(p.temperature) && p.temperature >= 0 &&
           std::isfinite(p.repetition_penalty) && p.repetition_penalty >= 1 &&
           std::isfinite(p.frequency_penalty) && std::isfinite(p.presence_penalty) &&
           p.min_p >= 0 && p.min_p <= 1 && p.top_p >= 0 && p.top_p <= 1;
}

// A fixed reduction order keeps both the truncation and the draw reproducible.
struct Sum {
    double value = 0;
    double error = 0;

    void add(double x) noexcept {
        const double adjusted = x - error;
        const double next = value + adjusted;
        error = (next - value) - adjusted;
        value = next;
    }
};

double truncate(std::span<const double> weights, double top_p, std::size_t& kept) noexcept {
    Sum total;
    for (double weight : weights) {
        total.add(weight);
    }
    if (top_p < 1) {
        const double target = top_p * total.value;
        Sum prefix;
        for (std::size_t i = 0; i < weights.size(); ++i) {
            prefix.add(weights[i]);
            if (prefix.value >= target) {
                kept = i + 1;
                return prefix.value;
            }
        }
    }
    return total.value;
}

double uniform(std::uint64_t seed) noexcept {
    // One SplitMix64 output. Its high 53 bits map exactly into [0, 1).
    auto z = seed + 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= z >> 31;
    return static_cast<double>(z >> 11) * 0x1p-53;
}

} // namespace

struct SamplerPipeline::Workspace {
    const detail::Kernels& kernels;
    Math math;
    std::vector<float> scores;
    std::vector<std::size_t> counts;
    std::vector<detail::Ranked> ranked;
    std::vector<double> mass;
    std::vector<Candidate> output;
    std::size_t used = 0;

    Workspace(std::size_t n, Backend backend, Math mode)
        : kernels(resolve(backend)), math(mode), scores(n), counts(n), ranked(n),
          mass(n), output(n) {}

    std::span<const float> penalize(std::span<const float> logits, const Parameters& p,
                                    std::span<const TokenId> recent) noexcept {
        if (recent.empty() || (p.repetition_penalty == 1 && p.frequency_penalty == 0 &&
                               p.presence_penalty == 0)) {
            return logits;
        }
        std::copy(logits.begin(), logits.end(), scores.begin());
        for (TokenId id : recent) {
            ++counts[id];
        }
        // Clear only touched counts. Each distinct ID is adjusted once.
        for (TokenId id : recent) {
            const auto count = counts[id];
            counts[id] = 0;
            if (count == 0 || !std::isfinite(scores[id])) {
                continue;
            }
            double x = scores[id];
            x = x > 0 ? x / p.repetition_penalty : x * p.repetition_penalty;
            x -= static_cast<double>(count) * p.frequency_penalty;
            x -= p.presence_penalty;
            constexpr double limit = std::numeric_limits<float>::max();
            scores[id] = static_cast<float>(std::clamp(x, -limit, limit));
        }
        return {scores.data(), logits.size()};
    }

    Sample draw(std::size_t n, double top_p, std::uint64_t seed) noexcept {
        const double total = truncate({mass.data(), n}, top_p, n);
        kernels.normalize(mass.data(), n, 1.0 / total);
        const double target = uniform(seed);
        TokenId chosen = no_token;
        Sum prefix;
        for (std::size_t i = 0; i < n; ++i) {
            // Normalization can round the tiniest subnormal to zero.
            if (mass[i] == 0) {
                continue;
            }
            output[used++] = {ranked[i].id, mass[i]};
            prefix.add(mass[i]);
            if (chosen == no_token && target < prefix.value) {
                chosen = ranked[i].id;
            }
        }
        // Cover a possible one-ulp shortfall in the final prefix.
        return {Status::ok, chosen == no_token ? output[used - 1].id : chosen};
    }
};

SamplerPipeline::SamplerPipeline(std::size_t capacity, Backend backend, Math math) {
    if (capacity == 0 || capacity > no_token) {
        throw std::invalid_argument("capacity must fit the token ID space and be positive");
    }
    work_ = std::make_unique<Workspace>(capacity, backend, math);
}

SamplerPipeline::~SamplerPipeline() = default;

Backend SamplerPipeline::backend() const noexcept {
    return &work_->kernels == &detail::scalar ? Backend::scalar : Backend::avx2;
}

std::size_t SamplerPipeline::capacity() const noexcept {
    return work_->scores.size();
}

std::span<const Candidate> SamplerPipeline::distribution() const noexcept {
    return {work_->output.data(), work_->used};
}

Sample SamplerPipeline::sample(std::span<const float> logits, const Parameters& params,
                               std::uint64_t seed, std::span<const TokenId> history) noexcept {
    auto& w = *work_;
    w.used = 0;
    if (logits.empty() || logits.size() > capacity()) {
        return {Status::invalid_size, no_token};
    }
    if (!valid(params)) {
        return {Status::invalid_parameters, no_token};
    }
    const auto recent = history.last(std::min(history.size(), params.history_window));
    for (TokenId id : recent) {
        if (id >= logits.size()) {
            return {Status::invalid_history, no_token};
        }
    }
    const auto scores = w.penalize(logits, params, recent);
    if (params.temperature == 0 || params.top_k == 1 || params.top_p == 0) {
        detail::Ranked best{};
        const auto status = w.kernels.argmax(scores, best);
        if (status != Status::ok) {
            return {status, no_token};
        }
        w.output[w.used++] = {best.id, 1.0};
        return {Status::ok, best.id};
    }

    // Positive temperature preserves rank. Delay the division until after
    // selection so discarded logits never enter the softmax.
    detail::TopK top(w.ranked.data(), params.top_k, logits.size());
    const auto status = w.kernels.select(scores, top);
    if (status != Status::ok) {
        return {status, no_token};
    }
    auto* first = w.ranked.data();
    auto* last = first + top.size();
    float peak;
    if ((params.top_k != 0 && params.top_k < logits.size()) || params.top_p < 1) {
        std::sort(first, last, detail::better);
        peak = first->score;
    } else {
        peak = std::min_element(first, last, detail::better)->score;
    }
    const auto n = w.kernels.weights(first, w.mass.data(), top.size(), peak, params, w.math);
    return w.draw(n, params.top_p, seed);
}

} // namespace serve_sampler
