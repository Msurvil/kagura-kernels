#include "train_trace/quality_scorer.hpp"

#include <atomic>
#include <cassert>
#include <cstdlib>
#include <iostream>
#include <new>
#include <string>
#include <utility>
#include <vector>

namespace {

std::atomic<bool> count_allocations{false};
std::atomic<std::size_t> allocation_count{0};

void* allocate_or_throw(std::size_t size) {
    if (void* pointer = std::malloc(size == 0 ? 1 : size)) {
        if (count_allocations.load(std::memory_order_relaxed)) {
            allocation_count.fetch_add(1, std::memory_order_relaxed);
        }
        return pointer;
    }
    throw std::bad_alloc();
}

} // namespace

void* operator new(std::size_t size) { return allocate_or_throw(size); }
void* operator new[](std::size_t size) { return allocate_or_throw(size); }
void operator delete(void* pointer) noexcept { std::free(pointer); }
void operator delete[](void* pointer) noexcept { std::free(pointer); }
void operator delete(void* pointer, std::size_t) noexcept { std::free(pointer); }
void operator delete[](void* pointer, std::size_t) noexcept { std::free(pointer); }

namespace {
using train_trace::Bucket;
using train_trace::ReasonTag;
using train_trace::ToolCall;
using train_trace::Trajectory;
using train_trace::Turn;

Trajectory good_trajectory(std::string id = "good") {
    Trajectory trajectory;
    trajectory.id = std::move(id);
    trajectory.turns = {
        {"user", "Implement the requested parser.", {}, false},
        {"assistant", "I implemented the parser in a focused change.",
            {{"write_file", true}, {"build", true}}, false},
        {"tool", "build failed with error: missing include", {{"build", false}}, false},
        {"assistant", "I fixed the include and build succeeded. ```cpp\nint f() { return 1; }\n``` tests passed.",
            {{"build", true}, {"ctest", true}}, false}
    };
    return trajectory;
}

Trajectory looping_trajectory() {
    Trajectory trajectory;
    trajectory.id = "loop";
    for (int index = 0; index < 12; ++index) {
        trajectory.turns.push_back({"assistant", "I will inspect the same file again and report the result.", {}, false});
    }
    trajectory.turns.back().content += " tests passed.";
    return trajectory;
}

Trajectory stub_trajectory() {
    Trajectory trajectory;
    trajectory.id = "stub";
    trajectory.turns = {
        {"assistant", "TODO: implement the body.\npass", {}, false},
        {"assistant", "tests passed", {}, false}
    };
    return trajectory;
}

Trajectory broken_trajectory() {
    Trajectory trajectory;
    trajectory.id = "broken";
    trajectory.turns = {
        {"assistant", "The build failed with error: unresolved symbol.", {{"build", false}}, false},
        {"assistant", "Still investigating. tests failed.", {}, false}
    };
    return trajectory;
}

void require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

void test_features() {
    const auto features = train_trace::extract_features(good_trajectory());
    require(features.turn_count == 4, "turn count");
    require(features.tool_call_count == 5, "tool count");
    require(features.successful_tool_calls == 4, "successful tool count");
    require(features.tool_call_success_ratio == 0.8, "tool success ratio");
    require(features.syntax_balance > 0.99, "balanced code");
    require(features.unit_test_passed, "test signal");
    require(features.build_error_count == 1 && features.build_recovery_count == 1, "build recovery");
    require(features.build_error_recovery_convergence > 0.99, "recovery convergence");
    require(features.stub_ratio == 0.0, "no stub");
}

void test_good_and_rejects() {
    const auto good = train_trace::score_trajectory(good_trajectory());
    require(!good.hard_reject, "good accepted");
    require(good.bucket == Bucket::high_quality, "good high quality");
    require(good.composite_score > 0.78, "good score");

    const auto loop = train_trace::score_trajectory(looping_trajectory());
    require(loop.hard_reject && loop.has_reason(ReasonTag::excessive_looping), "loop rejected");
    const auto stub = train_trace::score_trajectory(stub_trajectory());
    require(stub.hard_reject && stub.has_reason(ReasonTag::stub_or_placeholder_code), "stub rejected");
    const auto broken = train_trace::score_trajectory(broken_trajectory());
    require(broken.hard_reject && broken.has_reason(ReasonTag::zero_passing_tests), "broken rejected");
}

void test_batch() {
    std::vector<Trajectory> trajectories{good_trajectory(), looping_trajectory(), stub_trajectory(), broken_trajectory()};
    const auto report = train_trace::filter_batch(trajectories);
    require(report.scores.size() == trajectories.size(), "batch score count");
    require(report.high_quality.size() == 1, "batch high count");
    require(report.rejected.size() == 3, "batch rejected count");
    std::size_t histogram_total = 0;
    for (const auto value : report.histogram) histogram_total += value;
    require(histogram_total == trajectories.size(), "histogram total");

    train_trace::StreamingBatchFilter streaming;
    for (const auto& trajectory : trajectories) streaming.consume(trajectory);
    auto stream_report = streaming.finish();
    require(stream_report.scores.size() == report.scores.size(), "stream count");
    require(stream_report.rejected == report.rejected, "stream ordering");
}

void test_parity() {
    std::vector<Trajectory> trajectories{good_trajectory(), looping_trajectory(), stub_trajectory(), broken_trajectory(), good_trajectory("good2")};
    const auto one = train_trace::filter_batch(trajectories, {}, 1);
    const auto many = train_trace::filter_batch(trajectories, {}, 8);
    require(one.scores.size() == many.scores.size(), "parity size");
    for (std::size_t index = 0; index < one.scores.size(); ++index) {
        require(one.scores[index].composite_score == many.scores[index].composite_score, "parity score");
        require(one.scores[index].bucket == many.scores[index].bucket, "parity bucket");
    }
}

void test_calibration() {
    std::vector<Trajectory> trajectories{good_trajectory(), looping_trajectory(), stub_trajectory(), broken_trajectory()};
    const auto report = train_trace::filter_batch(trajectories);
    const auto calibration = train_trace::calibrate_thresholds(report.scores);
    require(calibration.borderline_threshold <= calibration.high_quality_threshold, "calibration order");
    const auto repeated = train_trace::calibrate_thresholds(report.scores);
    require(calibration.borderline_threshold == repeated.borderline_threshold, "calibration deterministic");
    require(calibration.high_quality_threshold == repeated.high_quality_threshold, "calibration deterministic high");
}

void test_boundaries() {
    Trajectory empty{"empty", {}};
    const auto empty_score = train_trace::score_trajectory(empty);
    require(empty_score.composite_score >= 0.0 && empty_score.composite_score <= 1.0, "empty bounds");
    Trajectory unbalanced{"unbalanced", {{"assistant", "tests passed ```cpp\nif (true) {\n", {}, false}, {"assistant", "done", {}, false}}};
    const auto unbalanced_score = train_trace::score_trajectory(unbalanced);
    require(unbalanced_score.features.syntax_balance < 0.70, "unbalanced syntax");
    require(unbalanced_score.has_reason(ReasonTag::syntax_imbalance), "syntax reason");
    Trajectory truncated = good_trajectory("truncated");
    truncated.turns.back().truncated = true;
    const auto truncated_score = train_trace::score_trajectory(truncated);
    require(truncated_score.hard_reject && truncated_score.has_reason(ReasonTag::truncated_turn_chain), "truncated reject");
}

void test_allocations() {
    Trajectory trajectory = good_trajectory();
    count_allocations.store(false, std::memory_order_relaxed);
    allocation_count.store(0, std::memory_order_relaxed);
    (void)train_trace::score_trajectory(trajectory);
    allocation_count.store(0, std::memory_order_relaxed);
    count_allocations.store(true, std::memory_order_relaxed);
    for (int index = 0; index < 100; ++index) {
        (void)train_trace::score_trajectory(trajectory);
    }
    count_allocations.store(false, std::memory_order_relaxed);
    require(allocation_count.load(std::memory_order_relaxed) == 0, "score hot path allocations");
}

void test_names() {
    require(train_trace::bucket_name(Bucket::high_quality) == "high_quality", "bucket name");
    require(train_trace::reason_name(ReasonTag::excessive_looping) == "excessive_looping", "reason name");
}

} // namespace

int main(int argc, char** argv) {
    require(argc == 2, "test mode argument");
    const std::string mode = argv[1];
    if (mode == "features") test_features();
    else if (mode == "good_rejects") test_good_and_rejects();
    else if (mode == "batch") test_batch();
    else if (mode == "parity") test_parity();
    else if (mode == "calibration") test_calibration();
    else if (mode == "boundaries") test_boundaries();
    else if (mode == "allocations") test_allocations();
    else if (mode == "names") test_names();
    else return 2;
    std::cout << "PASS " << mode << '\n';
    return 0;
}
