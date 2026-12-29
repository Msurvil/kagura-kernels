#pragma once

#include <cstddef>
#include <cstdint>
#include <random>
#include <span>
#include <vector>

namespace qhess {

// Streaming mean of 2 * curvature * x[i]^2, with one observation per input.
class InputDiagonal {
public:
    explicit InputDiagonal(std::size_t width);
    void observe(std::span<const double> input, double curvature = 1.0);
    void reset() noexcept;
    [[nodiscard]] std::uint64_t samples() const noexcept { return samples_; }
    [[nodiscard]] std::span<const double> diagonal() const;

    // Write downstream[row] * diagonal()[column] to a separate row-major buffer.
    void expand(std::span<const double> downstream, std::span<double> out) const;

private:
    std::vector<double> mean_;
    std::vector<double> sample_;
    std::uint64_t samples_ = 0;
};

// Reusable scratch storage for Rademacher probing. The caller supplies H * z.
class Hutchinson {
public:
    explicit Hutchinson(std::size_t dimension);

    // Return the estimated trace and write the signed, unregularized diagonal.
    template<class HessianVectorProduct>
    double estimate(std::span<double> out, std::size_t probes, std::uint64_t seed,
                    HessianVectorProduct&& multiply) {
        check_request(out.size(), probes);
        Generator generator(seed);
        for (std::size_t p = 0; p < probes; ++p) {
            draw(generator);
            multiply(std::span<const double>(signs_), std::span<double>(product_));
            accumulate(p + 1);
        }
        return finish(out);
    }

private:
    using Generator = std::mt19937_64;
    void check_request(std::size_t dimension, std::size_t probes) const;
    void draw(Generator& generator);
    void accumulate(std::size_t count);
    double finish(std::span<double> out) const;
    std::vector<double> signs_;
    std::vector<double> product_;
    std::vector<double> mean_;
};

// Project noisy negative estimates to zero, then add damp * mean to every entry.
void regularize(std::span<double> diagonal, double damp = 0.01);

} // namespace qhess
