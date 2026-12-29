#include "l2prefetch/tuner.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace l2prefetch {

std::size_t StridePrefetchTuner::State::candidate() const noexcept {
    // Rotate the order between rounds to distribute startup and drift effects.
    const auto round = cursor / candidates.size();
    return (cursor + 7 * round) % candidates.size();
}

void StridePrefetchTuner::State::advance(double cost) {
    if (skip != 0) {
        --skip;
        return;
    }
    if (!std::isfinite(cost) || cost <= 0) {
        throw std::invalid_argument("expected a positive finite cost in ns/byte");
    }

    samples[candidate()][cursor / candidates.size()] = cost;
    if (++cursor == warmup_calls) {
        cursor = 0;
        filled = true;
        ready = true;
    }
    // Restored winners run immediately. Keep them until we have comparable
    // timings for every candidate, collected only at the normal probe rate.
    if (filled) {
        const auto median = [](Window window) {
            std::sort(window.begin(), window.end());
            return window[window_size / 2];
        };
        auto fastest = median(samples[winner]);
        for (std::size_t i = 0; i < samples.size(); ++i) {
            const auto value = median(samples[i]);
            if (value < fastest) {
                winner = i;
                fastest = value;
            }
        }
    }
    if (ready) {
        skip = probe_period - 1;
    }
}

Trial StridePrefetchTuner::plan(std::size_t stride) const {
    const auto& state = states_[stride_index(stride)];
    if (state.skip != 0) {
        return {candidates[state.winner], false};
    }
    return {candidates[state.candidate()], true};
}

void StridePrefetchTuner::complete(std::size_t stride, double ns_per_byte) {
    states_[stride_index(stride)].advance(ns_per_byte);
}

bool StridePrefetchTuner::ready(std::size_t stride) const {
    return states_[stride_index(stride)].ready;
}

Setting StridePrefetchTuner::best(std::size_t stride) const {
    return candidates[states_[stride_index(stride)].winner];
}

std::uint64_t StridePrefetchTuner::run(std::span<const std::byte> data, std::size_t stride) {
    using Clock = std::chrono::steady_clock;
    auto& state = states_[stride_index(stride)];
    if (data.empty()) {
        return 0;
    }
    if (state.skip != 0) {
        const auto sum = stream(data, stride, candidates[state.winner]);
        --state.skip;
        return sum;
    }

    const auto setting = candidates[state.candidate()];
    const auto start = Clock::now();
    const auto sum = stream(data, stride, setting);
    const std::chrono::duration<double, std::nano> elapsed = Clock::now() - start;
    state.advance(std::max(1.0, elapsed.count()) / static_cast<double>(data.size()));
    return sum;
}

} // namespace l2prefetch
