#pragma once

#include "draft_markov/booster.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <string_view>

namespace trace {

struct Sample {
    std::string_view name;
    std::string_view training;
    std::string_view text;
};

inline constexpr Sample code{
    "code",
    "for (int k = 0; k < rows; ++k) {\n  data[k] = data[k] + offset;\n}\n"
    "if (size > 0) {\n  return size;\n}\n",
    "for (int i = 0; i < count; ++i) {\n  out[i] = left[i] + right[i];\n}\n"
    "for (int j = 0; j < count; ++j) {\n  sum += out[j];\n}\n"};

inline constexpr Sample records{
    "records",
    "{\"id\":1,\"key\":\"red\",\"active\":true}\n"
    "{\"id\":2,\"key\":\"blue\",\"active\":false}\n",
    "{\"id\":7,\"type\":\"read\",\"ok\":true}\n"
    "{\"id\":8,\"type\":\"write\",\"ok\":false}\n"
    "{\"id\":9,\"type\":\"read\",\"ok\":true}\n"};

// A fixed byte-level draft fitted once on a separate example. The next input
// depends only on the previous accepted byte. Other vocabulary slots stay at -16.
class Draft {
public:
    explicit Draft(std::string_view training) {
        for (auto& row : logits_) {
            row.fill(0.02f);
        }
        unsigned char last = 0;
        for (unsigned char token : training) {
            logits_[last][token] += 1.0f;
            last = token;
        }
        for (auto& row : logits_) {
            for (float& score : row) {
                score = std::log(score);
            }
        }
    }

    void predict(unsigned char last, std::span<float> scores) const noexcept {
        std::copy(logits_[last].begin(), logits_[last].end(), scores.begin());
    }

private:
    std::array<std::array<float, 128>, 128> logits_{};
};

inline constexpr draft_markov::CounterConfig config(draft_markov::Token vocabulary) noexcept {
    return {.vocabulary_size = vocabulary, .bigram_capacity = 128, .trigram_capacity = 512,
            .rank = 8, .half_life = 2048, .prior_mass = 16, .backoff_mass = 2};
}

struct Quality {
    std::size_t steps = 0;
    std::size_t correct = 0;
    double accepted = 0;

    void record(std::span<const float> probabilities, draft_markov::Token target) noexcept {
        const auto best = std::max_element(probabilities.begin(), probabilities.end());
        correct += static_cast<std::size_t>(best - probabilities.begin()) == target;
        accepted += probabilities[target];
        ++steps;
    }

    double accuracy() const noexcept { return static_cast<double>(correct) / steps; }
    double acceptance() const noexcept { return accepted / steps; }
};

} // namespace trace
