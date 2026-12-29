#include "train_trace/quality_scorer.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>

namespace train_trace {
namespace {

constexpr double clamp01(double value) noexcept {
    return value < 0.0 ? 0.0 : (value > 1.0 ? 1.0 : value);
}

bool is_word_char(char ch) noexcept {
    const unsigned char value = static_cast<unsigned char>(ch);
    return std::isalnum(value) != 0 || ch == '_';
}

char fold_ascii(char ch) noexcept {
    const unsigned char value = static_cast<unsigned char>(ch);
    return static_cast<char>(std::tolower(value));
}

bool contains_ci(std::string_view text, std::string_view needle) noexcept {
    if (needle.empty() || needle.size() > text.size()) {
        return false;
    }
    for (std::size_t start = 0; start + needle.size() <= text.size(); ++start) {
        std::size_t offset = 0;
        while (offset < needle.size() &&
               fold_ascii(text[start + offset]) == fold_ascii(needle[offset])) {
            ++offset;
        }
        if (offset == needle.size()) {
            return true;
        }
    }
    return false;
}

std::size_t count_ci(std::string_view text, std::string_view needle) noexcept {
    if (needle.empty() || needle.size() > text.size()) {
        return 0;
    }
    std::size_t count = 0;
    std::size_t start = 0;
    while (start + needle.size() <= text.size()) {
        bool matched = true;
        for (std::size_t offset = 0; offset < needle.size(); ++offset) {
            if (fold_ascii(text[start + offset]) != fold_ascii(needle[offset])) {
                matched = false;
                break;
            }
        }
        if (matched) {
            ++count;
            start += needle.size();
        } else {
            ++start;
        }
    }
    return count;
}

bool has_non_space(std::string_view text) noexcept {
    for (const char ch : text) {
        if (std::isspace(static_cast<unsigned char>(ch)) == 0) {
            return true;
        }
    }
    return false;
}

bool is_stub_content(std::string_view text) noexcept {
    if (contains_ci(text, "todo") || contains_ci(text, "fixme") ||
        contains_ci(text, "not implemented") || contains_ci(text, "not yet implemented") ||
        contains_ci(text, "placeholder") || contains_ci(text, "your code here")) {
        return true;
    }
    if (contains_ci(text, "throw new unsupportedoperation") ||
        contains_ci(text, "throw std::logic_error(\"not implemented") ||
        contains_ci(text, "return 0;")) {
        return true;
    }
    std::size_t start = 0;
    while (start < text.size()) {
        std::size_t end = text.find('\n', start);
        if (end == std::string_view::npos) {
            end = text.size();
        }
        std::size_t first = start;
        while (first < end && std::isspace(static_cast<unsigned char>(text[first])) != 0) {
            ++first;
        }
        std::size_t last = end;
        while (last > first && std::isspace(static_cast<unsigned char>(text[last - 1])) != 0) {
            --last;
        }
        const std::string_view line = text.substr(first, last - first);
        if (line == "pass" || line == "{ }" || line == "{}" || line == "..." ||
            line == "return;" || line == "return nullptr;") {
            return true;
        }
        start = end == text.size() ? text.size() : end + 1;
    }
    return false;
}

bool has_truncated_marker(std::string_view text) noexcept {
    return contains_ci(text, "[truncated]") || contains_ci(text, "conversation cut off") ||
           contains_ci(text, "response truncated") || contains_ci(text, "<truncated>");
}

bool has_build_error(std::string_view text) noexcept {
    return contains_ci(text, "build failed") || contains_ci(text, "compilation error") ||
           contains_ci(text, "compile error") || contains_ci(text, "undefined reference") ||
           contains_ci(text, "error:") || contains_ci(text, "error ") ||
           contains_ci(text, "linker error");
}

bool has_build_success(std::string_view text) noexcept {
    return contains_ci(text, "build succeeded") || contains_ci(text, "build passed") ||
           contains_ci(text, "build complete") || contains_ci(text, "compiled successfully") ||
           contains_ci(text, "compilation succeeded") || contains_ci(text, "link succeeded");
}

void scan_syntax(std::string_view text, std::size_t& delimiters, std::size_t& mismatches) noexcept {
    std::array<char, 4096> stack{};
    std::size_t depth = 0;
    bool fenced = false;
    bool saw_fence = false;
    bool in_code = false;
    std::size_t index = 0;
    while (index < text.size()) {
        if (index + 2 < text.size() && text[index] == '`' && text[index + 1] == '`' &&
            text[index + 2] == '`') {
            fenced = true;
            saw_fence = true;
            in_code = !in_code;
            index += 3;
            continue;
        }
        if (!fenced || in_code || !saw_fence) {
            const char ch = text[index];
            char expected = 0;
            if (ch == '{' || ch == '[' || ch == '(') {
                expected = ch == '{' ? '}' : (ch == '[' ? ']' : ')');
                ++delimiters;
                if (depth < stack.size()) {
                    stack[depth++] = expected;
                } else {
                    ++mismatches;
                }
            } else if (ch == '}' || ch == ']' || ch == ')') {
                ++delimiters;
                if (depth == 0 || stack[depth - 1] != ch) {
                    ++mismatches;
                } else {
                    --depth;
                }
            }
        }
        ++index;
    }
    if (depth > 0) {
        mismatches += depth;
    }
    if (saw_fence && in_code) {
        ++mismatches;
    }
}

std::uint64_t word_hash(std::string_view word) noexcept {
    std::uint64_t hash = 1469598103934665603ULL;
    for (const char ch : word) {
        hash ^= static_cast<unsigned char>(fold_ascii(ch));
        hash *= 1099511628211ULL;
    }
    return hash + 1ULL;
}

struct NgramState {
    std::array<std::uint64_t, 2048> seen{};
    std::array<std::uint16_t, 2048> counts{};
    std::size_t used = 0;
    std::uint64_t previous_one = 0;
    std::uint64_t previous_two = 0;
    std::size_t words = 0;
};

void scan_ngrams(std::string_view text, std::size_t& total, std::size_t& repeated,
                 NgramState& state) noexcept {
    std::size_t start = 0;
    while (start < text.size()) {
        while (start < text.size() && !is_word_char(text[start])) {
            ++start;
        }
        if (start == text.size()) {
            break;
        }
        std::size_t end = start + 1;
        while (end < text.size() && is_word_char(text[end])) {
            ++end;
        }
        const std::uint64_t current = word_hash(text.substr(start, end - start));
        ++state.words;
        if (state.words >= 3) {
            const std::uint64_t gram = state.previous_two ^ (state.previous_one * 0x9e3779b97f4a7c15ULL) ^
                                       (current * 0xc2b2ae3d27d4eb4fULL);
            ++total;
            std::size_t slot = 0;
            while (slot < state.used && state.seen[slot] != gram) {
                ++slot;
            }
            if (slot < state.used) {
                ++repeated;
                if (state.counts[slot] != std::numeric_limits<std::uint16_t>::max()) {
                    ++state.counts[slot];
                }
            } else if (state.used < state.seen.size()) {
                state.seen[state.used] = gram;
                state.counts[state.used] = 1;
                ++state.used;
            } else {
                const std::size_t fallback = static_cast<std::size_t>(gram % state.seen.size());
                if (state.seen[fallback] == gram) {
                    ++repeated;
                } else {
                    state.seen[fallback] = gram;
                    state.counts[fallback] = 1;
                }
            }
            state.previous_two = state.previous_one;
        }
        state.previous_one = current;
        start = end;
    }
}

void add_reason(QualityScore& score, ReasonTag tag) noexcept {
    for (std::size_t index = 0; index < score.reason_count; ++index) {
        if (score.reasons[index] == tag) {
            return;
        }
    }
    if (score.reason_count < score.reasons.size()) {
        score.reasons[score.reason_count++] = tag;
    }
}

} // namespace

ScoreFeatures extract_features(const Trajectory& trajectory) noexcept {
    ScoreFeatures features{};
    features.turn_count = trajectory.turns.size();
    std::size_t syntax_delimiters = 0;
    std::size_t syntax_mismatches = 0;
    std::size_t pending_build_errors = 0;
    std::size_t pass_signals = 0;
    std::size_t fail_signals = 0;
    NgramState ngram_state{};

    for (const Turn& turn : trajectory.turns) {
        if (turn.truncated || has_truncated_marker(turn.content)) {
            features.truncated_turn_chain = true;
        }
        for (const ToolCall& call : turn.tool_calls) {
            ++features.tool_call_count;
            if (call.success) {
                ++features.successful_tool_calls;
            }
        }
        if (has_non_space(turn.content)) {
            ++features.content_turn_count;
            if (is_stub_content(turn.content)) {
                ++features.stub_turn_count;
            }
        }
        scan_syntax(turn.content, syntax_delimiters, syntax_mismatches);
        scan_ngrams(turn.content, features.ngram_count, features.repeated_ngram_count, ngram_state);

        pass_signals += count_ci(turn.content, "tests passed");
        pass_signals += count_ci(turn.content, "test passed");
        pass_signals += count_ci(turn.content, "all tests pass");
        pass_signals += count_ci(turn.content, "ctest passed");
        pass_signals += count_ci(turn.content, "unit tests pass");
        pass_signals += count_ci(turn.content, "tests: passed");
        pass_signals += count_ci(turn.content, "test result: pass");
        pass_signals += count_ci(turn.content, "[  passed  ]");
        fail_signals += count_ci(turn.content, "tests failed");
        fail_signals += count_ci(turn.content, "test failed");
        fail_signals += count_ci(turn.content, "assertion failed");
        fail_signals += count_ci(turn.content, "[  failed  ]");

        if (has_build_error(turn.content)) {
            ++features.build_error_count;
            ++pending_build_errors;
        }
        if (has_build_success(turn.content) && pending_build_errors > 0) {
            features.build_recovery_count += pending_build_errors;
            pending_build_errors = 0;
        }
    }

    features.tool_call_success_ratio = features.tool_call_count == 0
        ? 1.0
        : static_cast<double>(features.successful_tool_calls) /
              static_cast<double>(features.tool_call_count);
    features.syntax_balance = syntax_delimiters == 0
        ? 1.0
        : clamp01(1.0 - static_cast<double>(syntax_mismatches) /
                         static_cast<double>(syntax_delimiters));
    features.passing_test_count = pass_signals;
    features.unit_test_passed = pass_signals > 0 && pass_signals >= fail_signals;
    features.build_error_recovery_convergence = features.build_error_count == 0
        ? 1.0
        : clamp01(static_cast<double>(features.build_recovery_count) /
                         static_cast<double>(features.build_error_count));
    features.repetition_ratio = features.ngram_count == 0
        ? 0.0
        : clamp01(static_cast<double>(features.repeated_ngram_count) /
                         static_cast<double>(features.ngram_count));
    features.stub_ratio = features.content_turn_count == 0
        ? 0.0
        : clamp01(static_cast<double>(features.stub_turn_count) /
                         static_cast<double>(features.content_turn_count));
    return features;
}

QualityScore score_trajectory(const Trajectory& trajectory, const QualityRubric& rubric) noexcept {
    QualityScore score{};
    score.features = extract_features(trajectory);
    const ScoreFeatures& f = score.features;

    const double turn_component = rubric.min_turn_count == 0
        ? 1.0
        : clamp01(static_cast<double>(f.turn_count) /
                         static_cast<double>(std::max<std::size_t>(rubric.min_turn_count, 4)));
    const double structural = (f.syntax_balance + turn_component) * 0.5;
    const double verification = (f.tool_call_success_ratio +
                                 (f.unit_test_passed ? 1.0 : 0.0) +
                                 f.build_error_recovery_convergence) / 3.0;
    const double diversity = 1.0 - f.repetition_ratio;
    const double completeness = (1.0 - f.stub_ratio) * (f.truncated_turn_chain ? 0.0 : 1.0);
    const double weight_sum = rubric.weights.structural + rubric.weights.verification +
                              rubric.weights.diversity + rubric.weights.completeness;
    if (weight_sum > 0.0 && std::isfinite(weight_sum)) {
        score.composite_score = clamp01((rubric.weights.structural * structural +
                                         rubric.weights.verification * verification +
                                         rubric.weights.diversity * diversity +
                                         rubric.weights.completeness * completeness) / weight_sum);
    }

    if (f.repetition_ratio > rubric.max_repetition_ratio) {
        add_reason(score, ReasonTag::excessive_looping);
    }
    if (!f.unit_test_passed) {
        add_reason(score, ReasonTag::zero_passing_tests);
    }
    if (f.stub_ratio > rubric.max_stub_ratio) {
        add_reason(score, ReasonTag::stub_or_placeholder_code);
    }
    if (f.truncated_turn_chain) {
        add_reason(score, ReasonTag::truncated_turn_chain);
    }
    if (f.syntax_balance < 0.70) {
        add_reason(score, ReasonTag::syntax_imbalance);
    }
    if (f.tool_call_count > 0 && f.tool_call_success_ratio < 0.50) {
        add_reason(score, ReasonTag::tool_call_failures);
    }
    if (f.build_error_recovery_convergence < rubric.min_recovery_convergence) {
        add_reason(score, ReasonTag::build_recovery_failure);
    }
    if (f.turn_count < rubric.min_turn_count) {
        add_reason(score, ReasonTag::insufficient_turns);
    }

    score.hard_reject = score.has_reason(ReasonTag::excessive_looping) ||
                        score.has_reason(ReasonTag::zero_passing_tests) ||
                        score.has_reason(ReasonTag::stub_or_placeholder_code) ||
                        score.has_reason(ReasonTag::truncated_turn_chain) ||
                        score.has_reason(ReasonTag::syntax_imbalance) ||
                        score.has_reason(ReasonTag::build_recovery_failure) ||
                        score.has_reason(ReasonTag::insufficient_turns);
    if (score.hard_reject) {
        score.bucket = Bucket::rejected;
    } else if (score.composite_score >= rubric.high_quality_threshold) {
        score.bucket = Bucket::high_quality;
    } else {
        score.bucket = Bucket::borderline;
    }
    if (score.composite_score < rubric.borderline_threshold &&
        !score.has_reason(ReasonTag::low_composite_score)) {
        add_reason(score, ReasonTag::low_composite_score);
        if (!score.hard_reject) {
            score.bucket = Bucket::rejected;
            score.hard_reject = true;
        }
    }
    return score;
}

ThresholdCalibration calibrate_thresholds(std::span<const QualityScore> scores,
                                          double borderline_quantile,
                                          double high_quality_quantile) {
    ThresholdCalibration result{};
    if (scores.empty()) {
        return result;
    }
    std::vector<double> values;
    values.reserve(scores.size());
    for (const QualityScore& score : scores) {
        values.push_back(clamp01(score.composite_score));
    }
    std::sort(values.begin(), values.end());
    const auto quantile_value = [&values](double quantile) {
        const double q = clamp01(quantile);
        const double position = q * static_cast<double>(values.size() - 1);
        const std::size_t lower = static_cast<std::size_t>(position);
        const std::size_t upper = std::min(lower + 1, values.size() - 1);
        const double fraction = position - static_cast<double>(lower);
        return values[lower] + (values[upper] - values[lower]) * fraction;
    };
    result.borderline_threshold = quantile_value(borderline_quantile);
    result.high_quality_threshold = quantile_value(std::max(high_quality_quantile, borderline_quantile));
    return result;
}

StreamingBatchFilter::StreamingBatchFilter(QualityRubric rubric) : rubric_(rubric) {
    report_.calibration.borderline_threshold = rubric_.borderline_threshold;
    report_.calibration.high_quality_threshold = rubric_.high_quality_threshold;
}

void StreamingBatchFilter::consume(const Trajectory& trajectory) {
    const std::size_t index = report_.scores.size();
    report_.scores.push_back(score_trajectory(trajectory, rubric_));
    const QualityScore& score = report_.scores.back();
    const std::size_t histogram_index = std::min<std::size_t>(9,
        static_cast<std::size_t>(score.composite_score * 10.0));
    ++report_.histogram[histogram_index];
    if (score.bucket == Bucket::high_quality) {
        report_.high_quality.push_back(index);
    } else if (score.bucket == Bucket::borderline) {
        report_.borderline.push_back(index);
    } else {
        report_.rejected.push_back(index);
    }
}

BatchReport StreamingBatchFilter::finish() {
    return std::move(report_);
}

BatchReport filter_batch(std::span<const Trajectory> trajectories,
                         const QualityRubric& rubric,
                         std::size_t thread_count) {
    (void)thread_count;
    StreamingBatchFilter filter(rubric);
    for (const Trajectory& trajectory : trajectories) {
        filter.consume(trajectory);
    }
    return filter.finish();
}

bool QualityScore::has_reason(ReasonTag tag) const noexcept {
    for (std::size_t index = 0; index < reason_count; ++index) {
        if (reasons[index] == tag) {
            return true;
        }
    }
    return false;
}

std::string_view bucket_name(Bucket bucket) noexcept {
    switch (bucket) {
    case Bucket::high_quality: return "high_quality";
    case Bucket::borderline: return "borderline";
    case Bucket::rejected: return "rejected";
    }
    return "rejected";
}

std::string_view reason_name(ReasonTag reason) noexcept {
    switch (reason) {
    case ReasonTag::excessive_looping: return "excessive_looping";
    case ReasonTag::zero_passing_tests: return "zero_passing_tests";
    case ReasonTag::stub_or_placeholder_code: return "stub_or_placeholder_code";
    case ReasonTag::truncated_turn_chain: return "truncated_turn_chain";
    case ReasonTag::syntax_imbalance: return "syntax_imbalance";
    case ReasonTag::tool_call_failures: return "tool_call_failures";
    case ReasonTag::build_recovery_failure: return "build_recovery_failure";
    case ReasonTag::insufficient_turns: return "insufficient_turns";
    case ReasonTag::low_composite_score: return "low_composite_score";
    }
    return "unknown";
}

} // namespace train_trace
