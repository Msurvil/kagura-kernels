#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace train_trace {

enum class Bucket : std::uint8_t {
    high_quality,
    borderline,
    rejected
};

enum class ReasonTag : std::uint8_t {
    excessive_looping,
    zero_passing_tests,
    stub_or_placeholder_code,
    truncated_turn_chain,
    syntax_imbalance,
    tool_call_failures,
    build_recovery_failure,
    insufficient_turns,
    low_composite_score
};

struct ToolCall {
    std::string name;
    bool success = false;
};

struct Turn {
    std::string role;
    std::string content;
    std::vector<ToolCall> tool_calls;
    bool truncated = false;
};

struct Trajectory {
    std::string id;
    std::vector<Turn> turns;
};

struct ScoreFeatures {
    std::size_t turn_count = 0;
    std::size_t tool_call_count = 0;
    std::size_t successful_tool_calls = 0;
    double tool_call_success_ratio = 0.0;
    double syntax_balance = 1.0;
    bool unit_test_passed = false;
    std::size_t passing_test_count = 0;
    std::size_t build_error_count = 0;
    std::size_t build_recovery_count = 0;
    double build_error_recovery_convergence = 1.0;
    std::size_t ngram_count = 0;
    std::size_t repeated_ngram_count = 0;
    double repetition_ratio = 0.0;
    std::size_t content_turn_count = 0;
    std::size_t stub_turn_count = 0;
    double stub_ratio = 0.0;
    bool truncated_turn_chain = false;
};

struct RubricWeights {
    double structural = 0.25;
    double verification = 0.30;
    double diversity = 0.20;
    double completeness = 0.25;
};

struct QualityRubric {
    RubricWeights weights{};
    double high_quality_threshold = 0.78;
    double borderline_threshold = 0.52;
    double max_repetition_ratio = 0.62;
    double max_stub_ratio = 0.30;
    double min_recovery_convergence = 0.35;
    std::size_t min_turn_count = 2;
};

struct QualityScore {
    ScoreFeatures features{};
    double composite_score = 0.0;
    Bucket bucket = Bucket::rejected;
    bool hard_reject = true;
    std::array<ReasonTag, 9> reasons{};
    std::size_t reason_count = 0;

    bool has_reason(ReasonTag tag) const noexcept;
};

struct ThresholdCalibration {
    double borderline_threshold = 0.52;
    double high_quality_threshold = 0.78;
};

struct BatchReport {
    std::vector<QualityScore> scores;
    std::vector<std::size_t> high_quality;
    std::vector<std::size_t> borderline;
    std::vector<std::size_t> rejected;
    std::array<std::size_t, 10> histogram{};
    ThresholdCalibration calibration{};
};

ScoreFeatures extract_features(const Trajectory& trajectory) noexcept;
QualityScore score_trajectory(const Trajectory& trajectory,
                              const QualityRubric& rubric = {}) noexcept;
ThresholdCalibration calibrate_thresholds(std::span<const QualityScore> scores,
                                          double borderline_quantile = 0.25,
                                          double high_quality_quantile = 0.75);

class StreamingBatchFilter {
public:
    explicit StreamingBatchFilter(QualityRubric rubric = {});

    void consume(const Trajectory& trajectory);
    [[nodiscard]] BatchReport finish();
    [[nodiscard]] const QualityRubric& rubric() const noexcept { return rubric_; }

private:
    QualityRubric rubric_{};
    BatchReport report_{};
};

BatchReport filter_batch(std::span<const Trajectory> trajectories,
                         const QualityRubric& rubric = {},
                         std::size_t thread_count = 1);

std::string_view bucket_name(Bucket bucket) noexcept;
std::string_view reason_name(ReasonTag reason) noexcept;

} // namespace train_trace
