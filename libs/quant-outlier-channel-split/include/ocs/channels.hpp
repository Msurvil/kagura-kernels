#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ocs {

struct MatrixView {
    std::span<const float> data;
    std::size_t rows{};
    std::size_t cols{};
};

class Channels {
public:
    explicit Channels(std::size_t columns, std::span<const std::uint32_t> outliers = {});

    std::size_t columns() const noexcept { return outlier_.size() + bulk_.size(); }
    std::span<const std::uint32_t> outlier_indices() const noexcept { return outlier_; }
    std::span<const std::uint32_t> bulk_indices() const noexcept { return bulk_; }

private:
    std::vector<std::uint32_t> outlier_, bulk_;
};

struct ChannelScore {
    double z_score;
    double max_to_median;
    double weighted_variance;
    double score;
};

enum class Selection { top_pct, threshold };

struct Detection {
    Selection selection = Selection::top_pct;
    double top_pct = 1.0;  // percentage points, in [0, 100]
    double tau = 3.0;
};

// Rows are observations or weight rows. Optional calibration has the same column count.
std::vector<ChannelScore> score_channels(MatrixView samples, MatrixView activations = {});
Channels select_channels(std::span<const ChannelScore> scores, Detection rule = {});
Channels detect_channels(MatrixView samples, Detection rule = {}, MatrixView activations = {});

// Operate on one or more contiguous rows. All three spans must be disjoint.
void split_channels(const Channels& channels, std::span<const float> dense,
                    std::span<float> outliers, std::span<float> bulk);
void restore_channels(const Channels& channels, std::span<const float> outliers,
                      std::span<const float> bulk, std::span<float> dense);

} // namespace ocs
