#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace mixed_kld {

using Logits = std::span<const float>;

enum class Backend { automatic, scalar, avx2 };

[[nodiscard]] bool avx2_available() noexcept;

// Natural logs. Input and output must have the same nonzero length.
void log_softmax(Logits logits, std::span<double> output, Backend backend = Backend::automatic);

struct Comparison {
    double forward_kl;        // KL(teacher || candidate)
    double reverse_kl;        // KL(candidate || teacher)
    double jsd;
    bool top1_agreement;
    double top5_overlap;      // intersection size / min(5, V)
    double perplexity_delta;  // candidate minus teacher at the observed token
};

struct Sample {
    Comparison fp;
    Comparison mid;
    double fp_mid_kl;
    double retention_gap;     // fp.forward_kl - fp_mid_kl, signed
    double fp_nll;
    double mid_nll;
    double candidate_nll;
};

// One reusable workspace per concurrent stream. Inputs are borrowed for the duration of evaluate.
class Evaluator {
public:
    explicit Evaluator(std::size_t max_vocab, Backend backend = Backend::automatic);
    [[nodiscard]] Backend backend() const noexcept { return backend_; }
    [[nodiscard]] std::size_t capacity() const noexcept { return weights_.size() / 3; }

    [[nodiscard]] Sample evaluate(Logits fp, Logits mid, Logits candidate,
                                  std::size_t target_token);

private:
    Backend backend_;
    std::vector<double> weights_;
};

} // namespace mixed_kld
