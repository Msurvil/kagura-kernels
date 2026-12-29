#include "draft_markov/booster.hpp"
#include "kernels.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#if defined(DRAFT_MARKOV_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace draft_markov {
namespace {

using detail::Ids;
using detail::Input;
using detail::Output;

bool supports_avx2() noexcept {
#if defined(DRAFT_MARKOV_AVX2) && defined(_MSC_VER)
    int registers[4]{};
    __cpuid(registers, 0);
    if (registers[0] < 7) {
        return false;
    }
    __cpuidex(registers, 1, 0);
    constexpr int avx_osxsave = (1 << 28) | (1 << 27);
    if ((registers[2] & avx_osxsave) != avx_osxsave || (_xgetbv(0) & 6) != 6) {
        return false;
    }
    __cpuidex(registers, 7, 0);
    return (registers[1] & (1 << 5)) != 0;
#elif defined(DRAFT_MARKOV_AVX2)
    return __builtin_cpu_supports("avx2");
#else
    return false;
#endif
}

float maximum_scalar(Input values) noexcept {
    float best = -std::numeric_limits<float>::infinity();
    for (float value : values) {
        if (std::isnan(value)) {
            return value;
        }
        best = std::max(best, value);
    }
    return best;
}

void shift_scalar(Input input, Output output, float shift) noexcept {
    for (std::size_t i = 0; i < input.size(); ++i) {
        output[i] = input[i] + shift;
    }
}

void candidates_scalar(Input input, Output output, Ids ids, const SparseBias& bias,
                       detail::Fusion fusion) noexcept {
    for (std::size_t i = 0; i < input.size(); ++i) {
        output[i] = (input[i] + fusion.offset) + fusion.correction(bias.delta(ids[i]));
    }
}

void normalize_scalar(Output scores, float maximum) noexcept {
    double sum = 0.0;
    for (float& score : scores) {
        score = std::exp(score - maximum);
        sum += score;
    }
    const float inverse = static_cast<float>(1.0 / sum);
    for (float& score : scores) {
        score *= inverse;
    }
}

const detail::Kernels& kernels(bool avx2) noexcept {
#ifdef DRAFT_MARKOV_AVX2
    if (avx2) {
        return detail::avx2_kernels;
    }
#else
    (void)avx2;
#endif
    static constexpr detail::Kernels scalar{
        maximum_scalar, shift_scalar, candidates_scalar, normalize_scalar};
    return scalar;
}

bool valid_shape(std::size_t size, Token vocabulary, Ids ids) noexcept {
    if (ids.empty()) {
        return size == vocabulary;
    }
    if (size != ids.size() || size > vocabulary) {
        return false;
    }
    for (Token id : ids) {
        if (id >= vocabulary) {
            return false;
        }
    }
    return true;
}

struct Summary {
    double entropy;
    double margin;
};

// Work relative to the maximum so large common offsets do not affect the features.
Summary summarize(Input logits, float maximum) noexcept {
    double sum = 0.0;
    double moment = 0.0;
    double second = 0.0;
    bool first_seen = false;
    for (float score : logits) {
        if (!std::isfinite(score)) {
            continue;
        }
        const double offset = static_cast<double>(score) - maximum;
        const double weight = std::exp(offset);
        sum += weight;
        moment += weight * offset;
        if (!first_seen && score == maximum) {
            first_seen = true;
        } else {
            second = std::max(second, weight);
        }
    }
    return {std::log(sum) - moment / sum, (1.0 - second) / sum};
}

} // namespace

LogitBooster::LogitBooster(BoosterConfig config)
    : config_(config), avx2_(config.backend == Backend::automatic && supports_avx2()) {
    // Leave ample headroom for the largest possible log ratio in float arithmetic.
    if (!std::isfinite(config.beta) || !std::isfinite(config.learning_rate) ||
        !std::isfinite(config.max_beta) || config.beta < 0.0f || config.learning_rate < 0.0f ||
        config.beta > config.max_beta || config.max_beta > std::numeric_limits<float>::max() / 1024) {
        throw std::invalid_argument("invalid logit booster parameters");
    }
}

bool LogitBooster::add_bias(Output logits, const SparseBias& bias, Ids ids) const noexcept {
    const auto& ops = kernels(avx2_);
    if (!valid_shape(logits.size(), bias.vocabulary_size(), ids) ||
        !std::isfinite(ops.maximum(logits))) {
        return false;
    }
    const detail::Fusion fusion{0, beta(), bias.log_floor()};
    if (ids.empty()) {
        // Save the sparse results before shifting the remaining vocabulary.
        // Rounding a large log floor first would discard low-order input bits.
        const auto entries = bias.entries();
        std::array<float, 2 * max_rank> corrected;
        for (std::size_t i = 0; i < entries.size(); ++i) {
            corrected[i] = logits[entries[i].token] + fusion.correction(entries[i].log_delta);
        }
        ops.shift(logits, logits, fusion.correction(0));
        for (std::size_t i = 0; i < entries.size(); ++i) {
            logits[entries[i].token] = corrected[i];
        }
    } else {
        ops.candidates(logits, logits, ids, bias, fusion);
    }
    return true;
}

bool LogitBooster::boost(Input logits, Output probabilities, const SparseBias& bias,
                         Features* features, Ids ids) const noexcept {
    if (logits.size() != probabilities.size() ||
        !valid_shape(logits.size(), bias.vocabulary_size(), ids)) {
        return false;
    }
    const auto& ops = kernels(avx2_);
    const float initial_max = ops.maximum(logits);
    if (!std::isfinite(initial_max)) {
        return false;
    }
    const Summary before = features ? summarize(logits, initial_max) : Summary{};

    // Subtract the maximum before adding deltas, preserving ties even at huge offsets.
    // The shared log floor cancels exactly in softmax.
    float maximum = 0.0f;
    const detail::Fusion fusion{-initial_max, beta(), 0};
    if (ids.empty()) {
        ops.shift(logits, probabilities, fusion.offset);
        for (const auto& entry : bias.entries()) {
            float& score = probabilities[entry.token];
            score += fusion.correction(entry.log_delta);
            maximum = std::max(maximum, score);
        }
    } else {
        ops.candidates(logits, probabilities, ids, bias, fusion);
        maximum = ops.maximum(probabilities);
    }
    if (features) {
        const Summary after = summarize(probabilities, maximum);
        *features = {bias.bigram_hit(), bias.trigram_hit(), before.entropy - after.entropy,
                     after.margin - before.margin};
    }
    ops.normalize(probabilities, maximum);
    return true;
}

bool LogitBooster::learn(const SparseBias& bias, Input probabilities,
                         Token target, Ids ids) noexcept {
    if (target >= bias.vocabulary_size() ||
        !valid_shape(probabilities.size(), bias.vocabulary_size(), ids)) {
        return false;
    }
    double expected = 0.0;
    if (ids.empty()) {
        // All omitted tokens have delta zero. No vocabulary scan is needed.
        for (const auto& entry : bias.entries()) {
            expected += probabilities[entry.token] * entry.log_delta;
        }
    } else {
        bool found = false;
        for (std::size_t i = 0; i < ids.size(); ++i) {
            found |= ids[i] == target;
            expected += probabilities[i] * bias.delta(ids[i]);
        }
        if (!found) {
            return false;
        }
    }
    const double gradient = expected - bias.delta(target);
    if (!std::isfinite(gradient)) {
        return false;
    }
    const double next = beta() - config_.learning_rate * gradient;
    config_.beta = static_cast<float>(std::clamp(next, 0.0, static_cast<double>(config_.max_beta)));
    return true;
}

} // namespace draft_markov
