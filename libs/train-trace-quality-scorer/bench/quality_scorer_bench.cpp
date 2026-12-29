#include "train_trace/quality_scorer.hpp"

#include <chrono>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {
train_trace::Trajectory make_trajectory(std::size_t index) {
    train_trace::Trajectory trajectory;
    trajectory.id = "synthetic-" + std::to_string(index);
    trajectory.turns = {
        {"user", "Implement a deterministic component.", {}, false},
        {"assistant", "I implemented the component and added coverage.", {{"write", true}}, false},
        {"tool", "build succeeded", {{"build", true}}, false},
        {"assistant", "```cpp\nint value() { return 7; }\n``` tests passed.", {{"ctest", true}}, false}
    };
    return trajectory;
}
}

int main() {
    constexpr std::size_t trajectory_count = 12000;
    std::vector<train_trace::Trajectory> trajectories;
    trajectories.reserve(trajectory_count);
    for (std::size_t index = 0; index < trajectory_count; ++index) {
        trajectories.push_back(make_trajectory(index));
    }
    const auto start = std::chrono::steady_clock::now();
    const auto report = train_trace::filter_batch(trajectories);
    const auto stop = std::chrono::steady_clock::now();
    const double seconds = std::chrono::duration<double>(stop - start).count();
    std::size_t input_bytes = 0;
    for (const auto& trajectory : trajectories) {
        input_bytes += trajectory.id.size();
        for (const auto& turn : trajectory.turns) input_bytes += turn.content.size();
    }
    const double per_second = seconds > 0.0 ? static_cast<double>(trajectory_count) / seconds : 0.0;
    const double megabytes_per_second = seconds > 0.0
        ? static_cast<double>(input_bytes) / (1024.0 * 1024.0) / seconds : 0.0;
    std::cout << "trajectories=" << report.scores.size()
              << " high_quality=" << report.high_quality.size()
              << " borderline=" << report.borderline.size()
              << " rejected=" << report.rejected.size() << '\n';
    std::cout << std::fixed << std::setprecision(2)
              << "trajectories_per_sec=" << per_second
              << " MB_per_sec=" << megabytes_per_second << '\n';
}
