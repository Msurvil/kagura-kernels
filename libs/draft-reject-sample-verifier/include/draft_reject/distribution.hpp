#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace draft_reject {

using Token = std::uint32_t;
inline constexpr std::size_t max_vocabulary = 131072;

struct Filter {
    double temperature = 1.0;
    std::size_t top_k = 0; // Zero leaves the full vocabulary eligible.
    double top_p = 1.0;
};

// Owns a normalized row. Refill it in place to reuse its storage.
class Distribution {
public:
    explicit Distribution(std::size_t vocabulary); // Initially uniform.
    explicit Distribution(std::span<const double> weights);

    void assign_weights(std::span<const double> weights);
    [[nodiscard]] std::span<const double> probabilities() const noexcept { return probabilities_; }
    [[nodiscard]] std::size_t size() const noexcept { return probabilities_.size(); }
    [[nodiscard]] Token mode() const noexcept { return mode_; }

private:
    friend class Sampler;
    std::vector<double> probabilities_;
    Token mode_ = 0;
};

} // namespace draft_reject
