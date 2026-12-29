#pragma once

#include "kvcal/quant.hpp"
#include <array>

namespace kvcal {

enum class Method { absmax, p999, p9999, mse };

struct Statistics {
    std::uint64_t count = 0;
    float minimum = 0, maximum = 0, absmax = 0;
    float p999 = 0, p9999 = 0;
    float alpha = 1; // Selected MSE grid point, or 1 for other methods.
};

// Collect across tokens. Optional statistics have shape [H,G].
// MSE weights are nonnegative, either [T,H] or [T,H,D]. Empty means uniform.
ScaleTable calibrate(Spec spec, std::span<const float> input, Method method = Method::absmax,
                     std::span<const double> weights = {}, std::span<Statistics> stats = {});

// Collect independently within each token, with output arrays [T,H,G].
// Percentiles and optional statistics need group_size floats of scratch.
void calibrate_tokens(Spec spec, std::span<const float> input, std::span<Scale> scales,
                      Method method = Method::absmax, std::span<const double> weights = {},
                      std::span<Statistics> stats = {}, std::span<float> scratch = {});

class OnlineCalibrator {
public:
    explicit OnlineCalibrator(Spec spec);
    void update(std::span<const float> chunk);
    // Freeze the ranges and replay the same stream in order for exact grid MSE.
    void begin_mse();
    void score(std::span<const float> chunk, std::span<const double> weights = {});
    ScaleTable snapshot(Method method = Method::absmax, std::span<Statistics> stats = {}) const;
    void reset();
    std::size_t tokens() const noexcept { return tokens_; }

private:
    struct Sketch {
        std::array<double, 5> heights{};
        std::array<std::uint64_t, 5> positions{};
        void add(double x, double probability, std::uint64_t count);
    };
    struct Group {
        Statistics stats;
        Sketch p999, p9999;
    };
    Spec spec_;
    std::vector<Group> groups_;
    std::vector<std::array<double, 31>> losses_;
    std::size_t tokens_ = 0, scored_ = 0;
};

} // namespace kvcal
