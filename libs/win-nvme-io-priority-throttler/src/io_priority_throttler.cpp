#include <nvme/io_priority_throttler.hpp>

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace nvme {

IoPriorityThrottler::IoPriorityThrottler(ThrottlerConfig config)
    : config_(config), foreground_(config.foreground), background_(config.background),
      target_(config.max_bg_inflight_bytes) {
    if ((config.foreground.bytes_per_second == 0) != (config.foreground.burst_bytes == 0)) {
        throw std::invalid_argument("foreground rate and burst must both be zero or positive");
    }
    if (config.background.bytes_per_second == 0 || config.min_bg_floor_bytes == 0 ||
        config.min_bg_floor_bytes > config.background.burst_bytes ||
        config.min_bg_floor_bytes > config.max_bg_inflight_bytes || config.max_bg_qd == 0) {
        throw std::invalid_argument("background limits must allow a positive trickle floor");
    }
    if (config.additive_increase_bytes == 0 || config.p99_watermark_us == 0 ||
        config.samples_per_window == 0 || config.samples_per_window > max_window_samples) {
        throw std::invalid_argument("invalid AIMD parameters");
    }
}

void IoPriorityThrottler::Bucket::refill(std::uint64_t now_us) noexcept {
    if (now_us <= last_us) {
        return;
    }
    constexpr std::uint64_t scale = 1'000'000;
    const auto elapsed = now_us - last_us;
    last_us = now_us;
    const auto room = config.burst_bytes - tokens;
    const auto rate = config.bytes_per_second;
    const auto seconds = elapsed / scale;
    // Only multiply whole seconds if the product fits. Split the rate as
    // well, so even the largest 64-bit rate needs no extended integer type.
    if (room != 0 && seconds <= room / rate) {
        const auto whole = seconds * rate;
        const auto us = elapsed % scale;
        const auto fraction = us * (rate % scale) + remainder;
        const auto extra = us * (rate / scale) + fraction / scale;
        if (extra < room - whole) {
            tokens += whole + extra;
            remainder = fraction % scale;
            return;
        }
    }
    tokens = config.burst_bytes;
    remainder = 0;
}

IoPriorityThrottler::Permit IoPriorityThrottler::try_acquire(
    Priority priority, std::uint64_t bytes, std::uint64_t now_us) noexcept {
    if (priority == Priority::background) {
        return acquire_background(bytes, now_us, false);
    }
    if (bytes == 0) {
        return {};
    }
    if (config_.foreground.bytes_per_second != 0) {
        std::lock_guard lock(mutex_);
        foreground_.refill(now_us);
        if (bytes > foreground_.tokens) {
            return {};
        }
        foreground_.tokens -= bytes;
    }
    return Permit(this, priority, bytes, now_us);
}

IoPriorityThrottler::Permit IoPriorityThrottler::try_acquire_background_up_to(
    std::uint64_t bytes, std::uint64_t now_us) noexcept {
    return acquire_background(bytes, now_us, true);
}

IoPriorityThrottler::Permit IoPriorityThrottler::acquire_background(
    std::uint64_t bytes, std::uint64_t now_us, bool allow_partial) noexcept {
    std::lock_guard lock(mutex_);
    if (paused_ || qd_ == config_.max_bg_qd || inflight_ >= target_ || bytes == 0) {
        return {};
    }
    background_.refill(now_us);
    const auto available = std::min(target_ - inflight_, background_.tokens);
    if (available == 0 || (!allow_partial && bytes > available)) {
        return {};
    }
    bytes = std::min(bytes, available);
    background_.tokens -= bytes;
    inflight_ += bytes;
    ++qd_;
    return Permit(this, Priority::background, bytes, now_us);
}

void IoPriorityThrottler::release_background(std::uint64_t bytes) noexcept {
    std::lock_guard lock(mutex_);
    inflight_ -= bytes;
    --qd_;
}

void IoPriorityThrottler::pause_background() noexcept {
    std::lock_guard lock(mutex_);
    paused_ = true;
}

void IoPriorityThrottler::resume_background() noexcept {
    std::lock_guard lock(mutex_);
    paused_ = false;
}

void IoPriorityThrottler::report_foreground_latency(std::uint64_t latency_us) noexcept {
    std::lock_guard lock(mutex_);
    const auto rank = config_.samples_per_window / 100;
    for (std::uint32_t i = 0; i <= rank; ++i) {
        if (latency_us > largest_[i]) {
            std::swap(latency_us, largest_[i]);
        }
    }
    if (++samples_ != config_.samples_per_window) {
        return;
    }

    last_p99_ = largest_[rank];
    ++windows_;
    if (last_p99_ > config_.p99_watermark_us) {
        target_ = std::max(config_.min_bg_floor_bytes, target_ / 2);
    } else {
        target_ += std::min(config_.additive_increase_bytes,
                            config_.max_bg_inflight_bytes - target_);
    }
    largest_.fill(0);
    samples_ = 0;
}

ThrottlerStats IoPriorityThrottler::stats() const noexcept {
    std::lock_guard lock(mutex_);
    return {inflight_, qd_, target_, std::max(target_, inflight_), last_p99_, windows_, paused_};
}

IoPriorityThrottler::Permit::Permit(IoPriorityThrottler* owner, Priority priority,
                                    std::uint64_t bytes, std::uint64_t start_us) noexcept
    : owner_(owner), priority_(priority), bytes_(bytes), start_us_(start_us) {}

IoPriorityThrottler::Permit::Permit(Permit&& other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)), priority_(other.priority_),
      bytes_(std::exchange(other.bytes_, 0)), start_us_(other.start_us_) {}

IoPriorityThrottler::Permit& IoPriorityThrottler::Permit::operator=(Permit&& other) noexcept {
    if (this != &other) {
        cancel();
        owner_ = std::exchange(other.owner_, nullptr);
        priority_ = other.priority_;
        bytes_ = std::exchange(other.bytes_, 0);
        start_us_ = other.start_us_;
    }
    return *this;
}

void IoPriorityThrottler::Permit::cancel() noexcept {
    if (owner_ && priority_ == Priority::background) {
        owner_->release_background(bytes_);
    }
    owner_ = nullptr;
    bytes_ = 0;
}

void IoPriorityThrottler::Permit::complete(std::uint64_t now_us) noexcept {
    if (owner_ && priority_ == Priority::foreground) {
        owner_->report_foreground_latency(now_us >= start_us_ ? now_us - start_us_ : 0);
    }
    cancel();
}

} // namespace nvme
