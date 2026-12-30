#include "gkca/search.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

namespace gkca {
namespace {

// A coprime step visits each residue once, even for composite axis lengths.
std::uint32_t step_for(std::mt19937& random, std::uint32_t length) noexcept {
    auto step = 1u + static_cast<std::uint32_t>(random() % length);
    while (std::gcd(step, length) != 1) {
        --step;
    }
    return step;
}

// Lower confidence bound in ticks with 16 fractional bits. Split the mean
// before shifting, since the full sum may occupy all 64 bits.
std::int64_t bound(std::uint64_t sum, std::uint32_t pulls,
                   std::uint64_t log_scaled, Cost exploration) noexcept {
    const auto mean = ((sum / pulls) << 16) + (((sum % pulls) << 16) / pulls);
    // The radicand is an exact integer <= 2^37. Floor the root before scaling.
    const auto radius = static_cast<std::int64_t>(
        std::sqrt(static_cast<double>(log_scaled / pulls)));
    return static_cast<std::int64_t>(mean) - radius * exploration;
}

} // namespace

Search::Search(Grid grid, std::uint32_t budget, CoordinateDescent policy)
    : grid_(grid), budget_(budget), pending_(policy.start), incumbent_(policy.start),
      line_start_(policy.start) {
    if (policy.start >= grid.size() || policy.visited.size() < grid.size()) {
        throw std::invalid_argument("invalid start or insufficient coordinate workspace");
    }
    visited_ = policy.visited.first(grid.size());
    std::fill(visited_.begin(), visited_.end(), std::uint8_t{0});
    if (budget == 0) {
        result_.stop = Stop::budget;
    }
}

Search::Search(Grid grid, std::uint32_t budget, Bandit policy)
    : grid_(grid), budget_(budget), exploration_(policy.exploration) {
    if (policy.arms.size() < grid.rows()) {
        throw std::invalid_argument("insufficient bandit workspace");
    }
    if (budget == 0) {
        result_.stop = Stop::budget;
        return;
    }
    arms_ = policy.arms.first(grid.rows());
    std::mt19937 random(policy.seed);
    first_row_ = static_cast<std::uint32_t>(random() % grid.rows());
    row_step_ = step_for(random, grid.rows());
    const auto width = grid.strides_[0];
    for (auto& arm : arms_) {
        arm = Arm{};
        arm.cursor_ = static_cast<std::uint32_t>(random() % width);
        arm.step_ = step_for(random, width);
    }
    advance_bandit();
}

std::optional<std::uint32_t> Search::next_index() const noexcept {
    if (result_.stop != Stop::running) {
        return std::nullopt;
    }
    return pending_;
}

std::optional<Schedule> Search::next() const noexcept {
    if (const auto index = next_index()) {
        return grid_.decode(*index);
    }
    return std::nullopt;
}

bool Search::observe(std::optional<Cost> cost) noexcept {
    if (result_.stop != Stop::running) {
        return false;
    }
    ++result_.evaluations;
    auto& best = result_.best;
    if (cost && (!best || *cost < best->cost ||
                 (*cost == best->cost && pending_ < incumbent_))) {
        incumbent_ = pending_;
        best = Winner{grid_.decode(pending_), *cost, result_.evaluations};
    }

    if (arms_.empty()) {
        visited_[pending_] = 1;
    }
    if (result_.evaluations == grid_.size()) {
        result_.stop = Stop::exhausted;
    } else if (result_.evaluations == budget_) {
        result_.stop = Stop::budget;
    } else if (arms_.empty()) {
        advance_coordinate();
    } else {
        const auto width = grid_.strides_[0];
        auto& arm = arms_[pending_ / width];
        ++arm.pulls_;
        arm.sum_ += cost.value_or(std::numeric_limits<Cost>::max());
        arm.cursor_ = static_cast<std::uint32_t>(
            (std::uint64_t{arm.cursor_} + arm.step_) % width);
        advance_bandit();
    }
    return true;
}

void Search::advance_coordinate() noexcept {
    // Previously visited points cannot beat the incumbent, even on ties.
    while (unchanged_ < 3) {
        const auto stride = grid_.strides_[axis_];
        const auto length = grid_.lengths_[axis_];
        const auto base = line_start_ - (line_start_ / stride % length) * stride;
        while (cursor_ < length) {
            pending_ = base + cursor_++ * stride;
            if (!visited_[pending_]) {
                return;
            }
        }
        unchanged_ = line_start_ == incumbent_ ? unchanged_ + 1 : 0;
        line_start_ = incumbent_;
        axis_ = (axis_ + 1) % 3;
        cursor_ = 0;
    }
    result_.stop = Stop::local_minimum;
}

void Search::advance_bandit() noexcept {
    const auto t = result_.evaluations;
    const auto rows = grid_.rows();
    const auto width = grid_.strides_[0];
    std::uint32_t row = 0;
    if (t < rows) {
        row = static_cast<std::uint32_t>((first_row_ + std::uint64_t{t} * row_step_) % rows);
    } else {
        // Every arm has been pulled. Break equal scores by ascending row.
        const auto log_scaled = static_cast<std::uint64_t>(std::bit_width(t)) << 32;
        auto lowest = std::numeric_limits<std::int64_t>::max();
        for (std::uint32_t i = 0; i < rows; ++i) {
            const auto& arm = arms_[i];
            if (arm.pulls_ < width) {
                const auto score = bound(arm.sum_, arm.pulls_, log_scaled, exploration_);
                if (score < lowest) {
                    lowest = score;
                    row = i;
                }
            }
        }
    }
    pending_ = row * width + arms_[row].cursor_;
}

} // namespace gkca
