#pragma once

#include "draft_reject/distribution.hpp"

#include <random>

namespace draft_reject {

enum class Backend { automatic, scalar, avx2 };
[[nodiscard]] bool avx2_available() noexcept;

struct Verification {
    std::size_t accepted;
    Token bonus;
    bool operator==(const Verification&) const = default;
};

// The target has one extra row for the bonus after a fully accepted draft.
[[nodiscard]] Verification verify_greedy(std::span<const Token> proposals,
                                         std::span<const Distribution> target);

// Convert the high 53 bits to a binary64 value in [0, 1).
inline double uniform01(std::mt19937_64& engine) {
    return static_cast<double>(engine() >> 11) * 0x1p-53;
}

// Reusable scratch for one vocabulary and one caller at a time.
class Sampler {
public:
    explicit Sampler(std::size_t vocabulary, Backend backend = Backend::automatic);
    [[nodiscard]] Backend backend() const noexcept { return backend_; }

    void filter(std::span<const double> logits, Distribution& output, Filter options = {});

    // Store an inclusive, unnormalized CDF and return its total mass.
    double prepare(const Distribution& target);
    double prepare_residual(const Distribution& target, const Distribution& draft);
    [[nodiscard]] std::span<const double> cdf() const noexcept { return cdf_; }
    [[nodiscard]] Token draw(double unit) const;

    // Consume one uniform per visited proposal, then one for the bonus.
    [[nodiscard]] Verification verify(std::span<const Token> proposals,
                                      std::span<const Distribution> draft,
                                      std::span<const Distribution> target,
                                      std::mt19937_64& engine);

private:
    double build(const Distribution& target, const double* draft);
    Backend backend_;
    std::vector<double> cdf_;
    std::vector<Token> order_;
};

} // namespace draft_reject
