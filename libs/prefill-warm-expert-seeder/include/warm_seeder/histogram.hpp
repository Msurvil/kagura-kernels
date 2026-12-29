#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace warm_seeder {

using ExpertId = std::uint32_t;

struct Route {
    std::size_t token_pos;
    std::span<const ExpertId> expert_ids;
    std::span<const float> gate_weights;
};

class Weighting {
public:
    static Weighting uniform() noexcept;
    static Weighting exponential(double half_life);
    static Weighting linear_tail(std::size_t tail_tokens, float peak);
    static Weighting dual_window(std::size_t prefix_tokens, float prefix_weight,
                                 std::size_t tail_tokens, float tail_weight);

private:
    friend class Histogram;
    enum class Mode { uniform, exponential, linear_tail, dual_window };
    explicit Weighting(Mode mode) noexcept : mode_(mode) {}
    double weight(std::size_t pos, std::size_t tokens) const noexcept;

    Mode mode_;
    double half_life_ = 1;
    std::size_t prefix_ = 0;
    std::size_t tail_ = 0;
    double prefix_weight_ = 0;
    double tail_weight_ = 0;
};

class Histogram {
public:
    Histogram(std::size_t layers, std::size_t experts, std::size_t tokens,
              Weighting weighting);

    // A rejected route leaves both histograms unchanged.
    [[nodiscard]] bool add(std::size_t layer, Route route) noexcept;
    void clear() noexcept;

    std::size_t layers() const noexcept { return layers_; }
    std::size_t experts() const noexcept { return experts_; }
    std::size_t tokens() const noexcept { return weights_.size(); }
    double token_weight(std::size_t pos) const { return weights_.at(pos); }
    std::span<const double> utility(std::size_t layer) const;
    std::span<const std::uint64_t> frequency(std::size_t layer) const;

private:
    std::size_t layers_;
    std::size_t experts_;
    std::vector<double> weights_;
    std::vector<double> utility_;
    std::vector<std::uint64_t> frequency_;
    std::vector<unsigned char> seen_;
};

} // namespace warm_seeder
