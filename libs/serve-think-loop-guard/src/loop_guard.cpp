#include "think_loop/loop_guard.hpp"

#include <algorithm>
#include <bit>
#include <stdexcept>

namespace think_loop {
namespace {

constexpr std::uint64_t base = 0x9e3779b185ebca87ULL;

std::uint64_t power(std::uint64_t x, unsigned exponent) noexcept {
    std::uint64_t result = 1;
    while (exponent != 0) {
        if ((exponent & 1U) != 0) {
            result *= x;
        }
        x *= x;
        exponent >>= 1;
    }
    return result;
}

} // namespace

LoopGuard::LoopGuard(LoopGuardConfig config) : config_(config) {
    if (config.max_period == 0 || config.max_period > period_limit || config.repetitions < 2 ||
        config.sentence_repetitions == 1 || config.action == LoopAction::None) {
        throw std::invalid_argument("Invalid loop guard limits or action");
    }
    const auto window = static_cast<std::size_t>(config.max_period) * config.repetitions;
    history_.resize(std::bit_ceil(window + 1));
    mask_ = history_.size() - 1;

    const auto stride = power(base, config.repetitions - 1U);
    powers_[0] = 1;
    for (std::size_t p = 1; p <= config.max_period; ++p) {
        powers_[p] = powers_[p - 1] * stride;
    }
}

void LoopGuard::break_history() noexcept {
    available_ = 0;
    run_ = 0;
    current_.size = 0;
    reference_.size = 0;
    word_ = 0;
    in_word_ = false;
    sentences_ = 0;
}

void LoopGuard::reset() noexcept {
    break_history();
    layout_ = {};
    position_ = 0;
    heads_.fill(0);
    verified_.fill({});
    history_[0] = {};
}

bool LoopGuard::matches(std::size_t period, std::size_t length) noexcept {
    const auto n = position_;
    if (at(n).token != at(n - period).token) {
        return false;
    }
    // Compare the hashes of two length-(R-1)*p ranges offset by p.
    const auto end_diff = at(n).prefix - at(n - period).prefix;
    const auto start_diff = at(n - length).prefix - at(n - length - period).prefix;
    if (end_diff != start_diff * powers_[period]) {
        return false;
    }
    // Verify oldest first. Suffix starts only move forward, so each pair
    // needs verification once per period, even on repeated hash collisions.
    auto& check = verified_[period];
    if (check.mismatch && check.through > n - length) {
        return false;
    }
    for (auto i = (std::max)(n - length, check.through) + 1; i < n; ++i) {
        if (at(i).token != at(i - period).token) {
            check = {i, true};
            return false;
        }
    }
    check = {n, false};
    return true;
}

std::uint16_t LoopGuard::push(TokenId token) noexcept {
    const auto& prior = at(position_);
    const auto n = ++position_;
    ++available_;
    run_ = available_ > 1 && prior.token == token ? run_ + 1 : 1;
    auto& entry = history_[static_cast<std::size_t>(n) & mask_];
    entry = {prior.prefix * base + token, token};
    if (available_ < 2) {
        return 0;
    }

    // A period >= 2 must repeat the final bigram. Index its rolling hash,
    // chaining positions newest first so the first verified period is minimal.
    const auto pair = entry.prefix - at(n - 2).prefix * (base * base);
    const auto bucket = (pair * base) >> (64 - std::countr_zero(bucket_count));
    auto candidate = heads_[bucket];
    heads_[bucket] = n;
    previous_[n % period_limit] = candidate;

    if (run_ >= config_.repetitions) {
        return 1;
    }
    while (candidate != 0) {
        const auto p = n - candidate;
        if (p > config_.max_period || p * config_.repetitions > available_) {
            break;
        }
        const auto period = static_cast<std::uint16_t>(p);
        if (period >= 2 && matches(period, period * (config_.repetitions - 1U))) {
            return period;
        }
        // At distance 256 the current insertion has reused this link.
        if (p == period_limit) {
            break;
        }
        candidate = previous_[candidate % period_limit];
    }
    return 0;
}

LoopEvent LoopGuard::observe_token(TokenId token, std::string_view piece, ContentKind kind) noexcept {
    if (kind != ContentKind::Auto) {
        layout_ = {};
    }
    if (kind == ContentKind::Structured ||
        (kind == ContentKind::Auto && !piece.empty() && layout_.structured(piece))) {
        break_history();
        return {};
    }
    const auto period = push(token);
    const bool duplicate = config_.sentence_repetitions != 0 && !piece.empty() && read_piece(piece);
    if (period != 0) {
        return {LoopReason::PeriodicSuffix, config_.action, period};
    }
    if (duplicate) {
        return {LoopReason::NearDuplicate, config_.action};
    }
    return {};
}

} // namespace think_loop
