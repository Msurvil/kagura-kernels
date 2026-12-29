#pragma once

#include <span>

namespace qmse {

enum class Mode { symmetric, asymmetric };
enum class Method { golden_section, brent };
enum class Backend { automatic, scalar, avx2 };
enum class Status {
    ok,
    invalid_size,
    invalid_options,
    invalid_ratio,
    invalid_input,
    invalid_importance,
    backend_unavailable
};

struct Options {
    int bits = 4;
    Mode mode = Mode::symmetric;
    Method method = Method::brent;
    Backend backend = Backend::automatic;
    double p_min = 0.25;
    double cosine_weight = 0.0;
    int grid_intervals = 16;
    int max_iterations = 40;
    double tolerance = 1e-6;
    bool protect_mse = true;
};

struct Quantizer {
    double clip_lo = 0.0;
    double clip_hi = 0.0;
    double scale = 0.0;
    double offset = 0.0;
    int code_min = 0;
    int code_max = 0;

    [[nodiscard]] int encode(float value) const noexcept;
    [[nodiscard]] double decode(int code) const noexcept;
};

struct Trial {
    double ratio = 1.0;
    Quantizer quantizer;
    double mse = 0.0;
    double cosine = 1.0;
    double objective = 0.0;
};

struct Evaluation {
    Status status = Status::ok;
    Backend backend = Backend::automatic;
    Trial point;
};

struct Result {
    Status status = Status::ok;
    Backend backend = Backend::automatic;
    Trial baseline;
    Trial best;
    int evaluations = 0;
    int iterations = 0;
    bool converged = false;
};

[[nodiscard]] bool avx2_available() noexcept;

// Score one ratio in [0, 1], independent of the search interval and MSE guard.
[[nodiscard]] Evaluation evaluate(std::span<const float> values, double ratio,
                                  const Options& options = {},
                                  std::span<const float> importance = {}) noexcept;

// A nonempty importance span must contain one nonnegative finite weight per value.
[[nodiscard]] Result optimize(std::span<const float> values, const Options& options = {},
                              std::span<const float> importance = {}) noexcept;

} // namespace qmse
