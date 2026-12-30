#pragma once

#include <admission/controller.hpp>

#include <cstdint>
#include <limits>

namespace admission::detail {

class TokenBucket {
public:
    explicit TokenBucket(const Config& config)
        : capacity_(units(config.burst_tokens)), rate_(config.tokens_per_second),
          balance_(capacity_) {}

    void refill(Millis elapsed) noexcept {
        const auto missing = capacity_ - balance_;
        // Compare before multiplying so even an arbitrarily large clock jump is safe.
        if (elapsed > missing / rate_) {
            balance_ = capacity_;
        } else {
            balance_ += elapsed * rate_;
        }
    }

    bool can_pay(std::uint32_t cost) const noexcept { return balance_ >= units(cost); }
    void pay(std::uint32_t cost) noexcept { balance_ -= units(cost); }
    std::uint64_t balance() const noexcept { return balance_; }

    Millis delay(std::uint64_t tokens) const noexcept {
        if (tokens <= balance_ / 1000) {
            return 0;
        }
        // Split very large backlogs into whole seconds and a final partial
        // second. Leave at least one whole token for fractional credit.
        const auto remaining = tokens - balance_ / 1000;
        const auto seconds = (remaining - 1) / rate_;
        const auto tail = units(remaining - seconds * rate_) - balance_ % 1000;
        const auto ms = (tail + rate_ - 1) / rate_;
        constexpr auto limit = (std::numeric_limits<Millis>::max)();
        return seconds > (limit - ms) / 1000 ? limit : seconds * 1000 + ms;
    }

private:
    static constexpr std::uint64_t units(std::uint64_t tokens) noexcept {
        return tokens * 1000;
    }

    std::uint64_t capacity_;
    std::uint64_t rate_;
    std::uint64_t balance_;
};

} // namespace admission::detail
