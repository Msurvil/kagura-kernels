#include <adl/waitpkg.hpp>

#include "detail.hpp"

#include <atomic>
#include <numeric>
#include <thread>

#if defined(__x86_64__) || defined(_M_X64) || (defined(__i386__) && defined(__SSE2__)) || \
    (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#define ADL_X86 1
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#else
#define ADL_X86 0
#endif

namespace adl::waitpkg {
namespace {

using namespace std::chrono;
using clock_type = steady_clock;

#if ADL_X86
detail::registers cpuid(std::uint32_t leaf) noexcept {
#ifdef _MSC_VER
    int result[4];
    __cpuidex(result, std::bit_cast<int>(leaf), 0);
    return detail::registers::from_msvc(result);
#else
    detail::registers r;
    __cpuid_count(leaf, 0, r.eax, r.ebx, r.ecx, r.edx);
    return r;
#endif
}

inline std::uint64_t read_tsc() noexcept {
    _mm_lfence();
    const auto ticks = __rdtsc();
    _mm_lfence();
    return ticks;
}

inline void tpause(std::uint32_t control, std::uint64_t deadline) noexcept {
#if defined(_MSC_VER) && !defined(__clang__)
    (void)_tpause(control, deadline);
#else
    // TPAUSE ECX, with the absolute TSC deadline in EDX:EAX. Encoding
    // the instruction directly avoids a global -mwaitpkg requirement.
    __asm__ __volatile__(".byte 0x66, 0x0f, 0xae, 0xf1"
                         :
                         : "c"(control), "a"(static_cast<std::uint32_t>(deadline)),
                           "d"(static_cast<std::uint32_t>(deadline >> 32))
                         : "cc", "memory");
#endif
}

struct timestamp {
    std::uint64_t ticks;
    clock_type::time_point time;
};

// Pair a wall reading with the midpoint of its two surrounding TSC reads.
// Choose the tightest bracket to reduce the effect of descheduling.
timestamp capture() noexcept {
    timestamp best{};
    auto width = UINT64_MAX;
    for (int i = 0; i < 3; ++i) {
        const auto before = read_tsc();
        const auto now = clock_type::now();
        const auto after = read_tsc();
        if (after >= before && after - before < width) {
            best = {std::midpoint(before, after), now};
            width = after - before;
        }
    }
    return best;
}

double measure_rate() {
    detail::samples windows{};
    for (auto& window : windows) {
        const auto start = capture();
        std::this_thread::sleep_for(2ms);
        const auto end = capture();
        if (start.ticks != 0 && end.ticks > start.ticks) {
            window = {end.ticks - start.ticks, duration_cast<nanoseconds>(end.time - start.time)};
        }
    }
    return detail::estimate_rate(windows);
}
#endif

inline void relax() noexcept {
#if ADL_X86
    _mm_pause();
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

template<class Step>
void software_wait(const wait_plan& plan, Step step) noexcept {
#if ADL_X86
    if (plan.ticks() != 0) {
        detail::wait_ticks(plan.ticks(), read_tsc, [step](std::uint64_t) { step(); });
        return;
    }
#endif
    const auto start = clock_type::now();
    do {
        step();
    } while (clock_type::now() - start < plan.target());
}

nanoseconds median_duration(const wait_plan& plan) noexcept {
    std::array<nanoseconds, 31> elapsed;
    for (auto& duration : elapsed) {
        const auto start = clock_type::now();
        plan.wait();
        duration = duration_cast<nanoseconds>(clock_type::now() - start);
    }
    std::sort(elapsed.begin(), elapsed.end());
    return elapsed[elapsed.size() / 2];
}

} // namespace

cpu_features probe() noexcept {
#if ADL_X86
    return detail::detect(cpuid);
#else
    return {};
#endif
}

calibrator::calibrator(time_source source) : features_(probe()), rate_(0.0) {
#if ADL_X86
    if (source == time_source::automatic && features_.tsc) {
        rate_ = measure_rate();
    }
#else
    (void)source;
#endif
}

std::optional<double> calibrator::to_nanoseconds(std::uint64_t ticks) const noexcept {
    if (rate_ == 0.0) {
        return std::nullopt;
    }
    return static_cast<double>(ticks) / rate_;
}

std::optional<wait_plan> calibrator::prepare(nanoseconds target, strategy requested) const noexcept {
    if (target < min_target || target > max_target) {
        return std::nullopt;
    }
    const auto method = detail::resolve(requested, features_.waitpkg && rate_ > 0.0);
    if (!method) {
        return std::nullopt;
    }
    return wait_plan{*method, target, detail::ticks_for(target, rate_)};
}

std::optional<wait_plan> calibrator::tune(nanoseconds target, strategy requested) const noexcept {
    const auto plan = prepare(target, requested);
    if (!plan || !plan->ticks()) {
        return plan;
    }
    const auto baseline = median_duration(*plan);
    const auto adjusted = detail::compensate(target, baseline);
    const wait_plan candidate{plan->method(), target, detail::ticks_for(adjusted, rate_)};
    // Yield and PAUSE can have coarse steps. Only accept an adjustment
    // that actually moved the measured median closer to the target.
    if (candidate.ticks() != plan->ticks() &&
        abs(median_duration(candidate) - target) < abs(baseline - target)) {
        return candidate;
    }
    return plan;
}

void wait_plan::wait() const noexcept {
    switch (method_) {
    case strategy::c0_2:
    case strategy::c0_1:
#if ADL_X86
        detail::wait_tpause(ticks_, method_, read_tsc, tpause);
        return;
#else
        [[fallthrough]];
#endif
    case strategy::pause:
        software_wait(*this, relax);
        return;
    case strategy::spin:
        software_wait(*this, [] {});
        return;
    case strategy::yield:
        software_wait(*this, [] { std::this_thread::yield(); });
        return;
    }
}

} // namespace adl::waitpkg
