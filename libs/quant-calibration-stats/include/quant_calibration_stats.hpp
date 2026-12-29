// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace qcs {

struct RangeStats {
    std::uint64_t count{};
    float min{};
    float max{};
    float absmax{};

    bool operator==(const RangeStats&) const = default;
};

// Input is a sequence of complete rows, with contiguous channels in each row.
class AbsMaxObserver {
public:
    AbsMaxObserver() = default; // Per tensor, arbitrary chunk boundaries.
    static AbsMaxObserver per_channel(std::size_t channels);
    static AbsMaxObserver per_group(std::size_t channels, std::size_t group_size);

    void update(std::span<const float> values);
    void merge(const AbsMaxObserver& other);
    void reset() noexcept;
    [[nodiscard]] std::span<const RangeStats> stats() const noexcept { return stats_; }

private:
    AbsMaxObserver(std::size_t channels, std::size_t group_size);
    std::size_t channels_ = 1;
    std::size_t group_size_ = 1;
    std::vector<RangeStats> stats_{1};
};

enum class HistogramMode { Exact, BinsOnly };

// Distribution of absolute values. Power-of-two bin widths allow lossless
// aggregation onto a common coarser grid when a new maximum arrives.
class HistogramObserver {
public:
    static constexpr std::size_t bin_count = 2048;
    using Bins = std::array<std::uint64_t, bin_count>;

    explicit HistogramObserver(HistogramMode mode = HistogramMode::Exact) : mode_(mode) {}
    void update(std::span<const float> values);
    void merge(const HistogramObserver& other);
    void reset() noexcept;
    [[nodiscard]] std::uint64_t count() const noexcept { return count_; }
    [[nodiscard]] double bin_width() const noexcept { return width_; }
    [[nodiscard]] const Bins& bins() const noexcept { return bins_; }
    [[nodiscard]] float absmax() const noexcept { return max_; }

    // Nearest rank on [0,1]. Exact mode retains one float per sample.
    [[nodiscard]] float quantile(double probability) const;
    [[nodiscard]] double bin_upper_quantile(double probability) const;
    [[nodiscard]] double kl_threshold(std::size_t quantized_bins = 128) const;

private:
    void grow(double width);
    HistogramMode mode_;
    Bins bins_{};
    std::uint64_t count_{};
    double width_{};
    float max_{};
    std::vector<float> magnitudes_;
};

enum class QuantTarget { INT8, INT4, FP8_E4M3 };

struct QuantizationParams {
    QuantTarget target;
    double scale;
    double zero_point;
    bool asymmetric;

    // Saturate and round in code space, then return the reconstructed value.
    [[nodiscard]] double reconstruct(double value) const;
};

[[nodiscard]] QuantizationParams make_symmetric_scale(double absmax, QuantTarget target);
[[nodiscard]] QuantizationParams make_asymmetric_scale(double min, double max, QuantTarget target);
[[nodiscard]] QuantizationParams solve_mse_scale_symmetric(std::span<const float> values,
                                                          QuantTarget target);
[[nodiscard]] QuantizationParams solve_mse_scale_asymmetric(std::span<const float> values,
                                                           QuantTarget target);
// Bounded-memory estimate using the absolute histogram's bin centers.
[[nodiscard]] QuantizationParams solve_mse_scale_symmetric(const HistogramObserver& histogram,
                                                          QuantTarget target);

void compute_smoothquant_scales(std::span<const float> act_absmax,
                                std::span<const float> weight_absmax,
                                double alpha, double clamp_min,
                                std::span<float> out_scales);

struct QuantError {
    double mse;
    double rmse;
    double max_abs_err;
    double sqnr_db;
    double cosine_similarity;
};

[[nodiscard]] QuantError compute_quant_error(std::span<const float> orig,
                                              std::span<const float> recon);

} // namespace qcs
