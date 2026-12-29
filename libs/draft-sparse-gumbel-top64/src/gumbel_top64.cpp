#include "draft_sparse_gumbel_top64/gumbel_top64.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>

#if defined(_M_AVX2) || ((defined(__GNUC__) || defined(__clang__)) && \
    (defined(__x86_64__) || defined(__i386) || defined(_M_X64) || defined(_M_IX86)))
#define DRAFT_GT64_HAS_AVX_INTRINSICS 1
#include <immintrin.h>
#endif

namespace draft_sparse_gumbel_top64 {
namespace {

constexpr std::uint64_t kSplitMixIncrement = 0x9E3779B97F4A7C15ULL;

struct Candidate {
    float score;
    std::uint32_t id;
};

bool better(const Candidate& a, const Candidate& b) noexcept {
    if (a.score != b.score) {
        return a.score > b.score;
    }
    return a.id < b.id;
}

bool worse(const Candidate& a, const Candidate& b) noexcept {
    if (a.score != b.score) {
        return a.score < b.score;
    }
    return a.id > b.id;
}

void heap_sift_up(std::array<Candidate, kMaxTopK>& heap, std::size_t index) noexcept {
    while (index != 0) {
        const std::size_t parent = (index - 1U) / 2U;
        if (!worse(heap[index], heap[parent])) {
            break;
        }
        std::swap(heap[index], heap[parent]);
        index = parent;
    }
}

void heap_sift_down(std::array<Candidate, kMaxTopK>& heap, std::size_t size,
                    std::size_t index) noexcept {
    while (true) {
        const std::size_t left = index * 2U + 1U;
        if (left >= size) {
            return;
        }
        const std::size_t right = left + 1U;
        std::size_t child = left;
        if (right < size && worse(heap[right], heap[left])) {
            child = right;
        }
        if (!worse(heap[child], heap[index])) {
            return;
        }
        std::swap(heap[index], heap[child]);
        index = child;
    }
}

void push_candidate(std::array<Candidate, kMaxTopK>& heap, std::size_t& size,
                    Candidate candidate, std::size_t k) noexcept {
    if (size < k) {
        heap[size] = candidate;
        heap_sift_up(heap, size);
        ++size;
    } else if (k != 0U && better(candidate, heap[0])) {
        heap[0] = candidate;
        heap_sift_down(heap, size, 0U);
    }
}

TopKResult finish_heap(std::array<Candidate, kMaxTopK>& heap, std::size_t size) noexcept {
    TopKResult result;
    result.count = size;
    for (std::size_t i = 0; i < size; ++i) {
        result.vocab_ids[i] = heap[i].id;
        result.gumbel_scores[i] = heap[i].score;
    }
    for (std::size_t i = 1; i < size; ++i) {
        const std::uint32_t id = result.vocab_ids[i];
        const float score = result.gumbel_scores[i];
        std::size_t j = i;
        while (j != 0U) {
            const std::size_t previous = j - 1U;
            Candidate current{score, id};
            Candidate prior{result.gumbel_scores[previous], result.vocab_ids[previous]};
            if (!better(current, prior)) {
                break;
            }
            result.vocab_ids[j] = result.vocab_ids[previous];
            result.gumbel_scores[j] = result.gumbel_scores[previous];
            j = previous;
        }
        result.vocab_ids[j] = id;
        result.gumbel_scores[j] = score;
    }
    return result;
}

void validate_probabilities(std::span<const float> probabilities) {
    if (probabilities.empty()) {
        throw std::invalid_argument("probability span is empty");
    }
    if (probabilities.size() > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
        throw std::invalid_argument("vocabulary is too large for 32-bit IDs");
    }
    for (float probability : probabilities) {
        if (!std::isfinite(probability) || probability < 0.0F) {
            throw std::invalid_argument("probabilities must be finite and non-negative");
        }
    }
}

TopKResult sample_top_k_scalar_impl(std::span<const float> probabilities,
                                    std::uint64_t rng_seed, std::size_t k) {
    validate_probabilities(probabilities);
    if (k == 0U) {
        return {};
    }
    bool has_positive_mass = false;
    for (float probability : probabilities) {
        has_positive_mass = has_positive_mass || probability > 0.0F;
    }
    if (!has_positive_mass) {
        throw std::invalid_argument("probabilities have no positive mass");
    }
    k = std::min(k, kMaxTopK);
    k = std::min(k, probabilities.size());
    std::array<Candidate, kMaxTopK> heap{};
    std::size_t heap_size = 0;
    for (std::size_t index = 0; index < probabilities.size(); ++index) {
        const double noise = gumbel_noise(rng_seed, index);
        const float probability = probabilities[index];
        if (probability == 0.0F) {
            continue;
        }
        const float score = std::log(probability) + static_cast<float>(noise);
        push_candidate(heap, heap_size,
                       Candidate{score, static_cast<std::uint32_t>(index)}, k);
    }
    return finish_heap(heap, heap_size);
}

#if (defined(__GNUC__) || defined(__clang__)) && \
    (defined(__x86_64__) || defined(__i386) || defined(_M_X64) || defined(_M_IX86))
__attribute__((target("avx2")))
#endif
TopKResult sample_top_k_avx2_impl(std::span<const float> probabilities,
                                  std::uint64_t rng_seed, std::size_t k) {
    validate_probabilities(probabilities);
    if (k == 0U) {
        return {};
    }
    bool has_positive_mass = false;
    for (float probability : probabilities) {
        has_positive_mass = has_positive_mass || probability > 0.0F;
    }
    if (!has_positive_mass) {
        throw std::invalid_argument("probabilities have no positive mass");
    }
    k = std::min(k, kMaxTopK);
    k = std::min(k, probabilities.size());
    std::array<Candidate, kMaxTopK> heap{};
    std::size_t heap_size = 0;
    std::size_t index = 0;
#if defined(DRAFT_GT64_HAS_AVX_INTRINSICS)
    for (; index + 8U <= probabilities.size(); index += 8U) {
        alignas(32) float logs[8];
        alignas(32) float noises[8];
        for (std::size_t lane = 0; lane < 8U; ++lane) {
            const float probability = probabilities[index + lane];
            logs[lane] = probability == 0.0F ? -std::numeric_limits<float>::infinity()
                                            : std::log(probability);
            noises[lane] = static_cast<float>(gumbel_noise(rng_seed, index + lane));
        }
#if defined(DRAFT_GT64_HAS_AVX_INTRINSICS)
        const __m256 scores = _mm256_add_ps(_mm256_load_ps(logs), _mm256_load_ps(noises));
        alignas(32) float combined[8];
        _mm256_store_ps(combined, scores);
#else
        float combined[8];
        for (std::size_t lane = 0; lane < 8U; ++lane) {
            combined[lane] = logs[lane] + noises[lane];
        }
#endif
        for (std::size_t lane = 0; lane < 8U; ++lane) {
            if (probabilities[index + lane] != 0.0F) {
                push_candidate(heap, heap_size,
                               Candidate{combined[lane], static_cast<std::uint32_t>(index + lane)}, k);
            }
        }
    }
#endif
    for (; index < probabilities.size(); ++index) {
        const float probability = probabilities[index];
        if (probability == 0.0F) {
            continue;
        }
        const float score = std::log(probability) +
                            static_cast<float>(gumbel_noise(rng_seed, index));
        push_candidate(heap, heap_size,
                       Candidate{score, static_cast<std::uint32_t>(index)}, k);
    }
    return finish_heap(heap, heap_size);
}

}  // namespace

std::uint64_t splitmix64(std::uint64_t state) noexcept {
    state += kSplitMixIncrement;
    state = (state ^ (state >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    state = (state ^ (state >> 27U)) * 0x94D049BB133111EBULL;
    return state ^ (state >> 31U);
}

std::uint64_t splitmix64_at(std::uint64_t seed, std::uint64_t counter) noexcept {
    return splitmix64(seed + counter * kSplitMixIncrement);
}

double uniform01(std::uint64_t seed, std::uint64_t counter) noexcept {
    const std::uint64_t bits = splitmix64_at(seed, counter) >> 11U;
    return (static_cast<double>(bits) + 0.5) * 0x1.0p-53;
}

double gumbel_noise(std::uint64_t seed, std::uint64_t counter) noexcept {
    const double u = uniform01(seed, counter);
    return -std::log(-std::log(u));
}

bool avx2_available() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386) || defined(_M_IX86)
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_cpu_supports("avx2") != 0;
#elif defined(_M_AVX2)
    return true;
#else
    return false;
#endif
#else
    return false;
#endif
}

std::uint32_t sample_gumbel_max_scalar(std::span<const float> probabilities,
                                       std::uint64_t rng_seed) {
    const TopKResult result = sample_top_k_scalar_impl(probabilities, rng_seed, 1U);
    return result.vocab_ids[0];
}

std::uint32_t sample_gumbel_max(std::span<const float> probabilities,
                                std::uint64_t rng_seed) {
    const TopKResult result = avx2_available()
                                  ? sample_top_k_avx2_impl(probabilities, rng_seed, 1U)
                                  : sample_top_k_scalar_impl(probabilities, rng_seed, 1U);
    return result.vocab_ids[0];
}

TopKResult sample_gumbel_top_k_scalar(std::span<const float> probabilities,
                                      std::uint64_t rng_seed, std::size_t k) {
    return sample_top_k_scalar_impl(probabilities, rng_seed, k);
}

TopKResult sample_gumbel_top_k(std::span<const float> probabilities,
                               std::uint64_t rng_seed, std::size_t k) {
    return avx2_available() ? sample_top_k_avx2_impl(probabilities, rng_seed, k)
                            : sample_top_k_scalar_impl(probabilities, rng_seed, k);
}

ProbabilityPacket make_probability_packet(std::span<const float> probabilities,
                                          float temperature,
                                          std::uint64_t rng_seed,
                                          std::size_t top_k) {
    validate_probabilities(probabilities);
    if (!std::isfinite(temperature) || temperature <= 0.0F) {
        throw std::invalid_argument("temperature must be finite and positive");
    }
    if (probabilities.size() > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
        throw std::invalid_argument("vocabulary is too large for GT64 IDs");
    }
    top_k = std::min({top_k, kMaxTopK, probabilities.size()});
    ProbabilityPacket packet;
    packet.temperature = temperature;
    packet.rng_seed = rng_seed;
    if (top_k == 0U) {
        packet.count = 0;
        packet.tail_mass = 1.0F;
        return packet;
    }
    double total = 0.0;
    for (float probability : probabilities) {
        total += static_cast<double>(probability);
    }
    if (!(total > 0.0) || !std::isfinite(total)) {
        throw std::invalid_argument("probabilities must have positive mass");
    }
    std::array<Candidate, kMaxTopK> selected{};
    std::size_t selected_size = 0;
    for (std::size_t index = 0; index < probabilities.size(); ++index) {
        const float normalized = static_cast<float>(static_cast<double>(probabilities[index]) / total);
        Candidate candidate{normalized, static_cast<std::uint32_t>(index)};
        std::size_t position = selected_size;
        if (position > top_k) {
            position = top_k;
        }
        while (position != 0U) {
            const Candidate& prior = selected[position - 1U];
            if (better(candidate, prior)) {
                if (position < top_k) {
                    selected[position] = prior;
                }
                --position;
            } else {
                break;
            }
        }
        if (selected_size < top_k) {
            selected[position] = candidate;
            ++selected_size;
        } else if (position < top_k) {
            selected[position] = candidate;
        }
    }
    std::sort(selected.begin(), selected.begin() + selected_size,
              [](const Candidate& a, const Candidate& b) { return a.id < b.id; });
    packet.count = static_cast<std::uint8_t>(selected_size);
    float top_sum = 0.0F;
    for (std::size_t i = 0; i < selected_size; ++i) {
        packet.entries[i].vocab_id = selected[i].id;
        packet.entries[i].probability_fp16 = float_to_fp16(selected[i].score);
        top_sum += fp16_to_float(packet.entries[i].probability_fp16);
    }
    packet.tail_mass = std::max(0.0F, 1.0F - top_sum);
    return packet;
}

}  // namespace draft_sparse_gumbel_top64
