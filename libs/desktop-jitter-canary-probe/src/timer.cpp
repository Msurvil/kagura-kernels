#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include "jitter_canary/probe.hpp"
#include "schedule.hpp"

namespace jitter_canary {
namespace {

detail::Tick now_us() noexcept {
    return std::chrono::time_point_cast<std::chrono::microseconds>(std::chrono::steady_clock::now());
}

class TickTimer {
public:
    TickTimer() = default;
    TickTimer(const TickTimer&) = delete;
    TickTimer& operator=(const TickTimer&) = delete;

#ifdef _WIN32
    ~TickTimer() {
        if (timer_) {
            CloseHandle(timer_);
        }
    }
#endif

    void wait_until(detail::Tick target) const noexcept {
#ifdef _WIN32
        if (timer_) {
            const auto remaining = target - std::chrono::steady_clock::now();
            if (remaining <= remaining.zero()) {
                return;
            }
            using TimerUnit = std::chrono::duration<LONGLONG, std::ratio<1, 10'000'000>>;
            LARGE_INTEGER due{};
            due.QuadPart = -std::chrono::ceil<TimerUnit>(remaining).count();
            if (SetWaitableTimer(timer_, &due, 0, nullptr, nullptr, FALSE) &&
                WaitForSingleObject(timer_, INFINITE) == WAIT_OBJECT_0) {
                return;
            }
        }
#endif
        std::this_thread::sleep_until(target);
    }

private:
#ifdef _WIN32
    // The high resolution flag may be absent from older SDK headers.
    static constexpr DWORD high_resolution = 0x00000002;
    HANDLE timer_ = CreateWaitableTimerExW(nullptr, nullptr, high_resolution,
                                          TIMER_MODIFY_STATE | SYNCHRONIZE);
#endif
};

} // namespace

JitterCanaryProbe::~JitterCanaryProbe() {
    stop();
}

bool JitterCanaryProbe::start() {
    std::lock_guard lock(lifecycle_);
    if (writer_.test_and_set(std::memory_order_acquire)) {
        return false;
    }
    stopping_.store(false, std::memory_order_release);
    try {
        timer_ = std::thread(&JitterCanaryProbe::run, this);
    } catch (...) {
        writer_.clear(std::memory_order_release);
        throw;
    }
    return true;
}

void JitterCanaryProbe::stop() noexcept {
    std::lock_guard lock(lifecycle_);
    if (timer_.joinable()) {
        stopping_.store(true, std::memory_order_release);
        timer_.join();
        writer_.clear(std::memory_order_release);
    }
}

void JitterCanaryProbe::run() noexcept {
    const TickTimer timer{};
    const std::chrono::microseconds period = config_.period;
    auto target = now_us() + period;
    while (!stopping_.load(std::memory_order_acquire)) {
        timer.wait_until(target);
        const auto actual = now_us();
        if (stopping_.load(std::memory_order_acquire)) {
            break;
        }
        record(oversleep_us(actual.time_since_epoch().count(), target.time_since_epoch().count()));
        target = detail::next_deadline(target, actual, period);
    }
}

} // namespace jitter_canary
