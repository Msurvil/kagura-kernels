#include <adl/waitpkg.hpp>

#include "detail.hpp"
#include "jitter.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace {

using namespace adl::waitpkg;
using namespace std::chrono;
using namespace std::chrono_literals;

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "%s(%d) check failed: %s\n", __FILE__, __LINE__, #expr); \
    std::exit(EXIT_FAILURE); \
} } while (false)

constexpr std::array methods{strategy::c0_2, strategy::c0_1, strategy::pause,
                             strategy::spin, strategy::yield};

void cpuid() {
    constexpr int words[] = {1, -1, 32, 16};
    constexpr auto regs = detail::registers::from_msvc(words);
    static_assert(regs.eax == 1 && regs.ebx == UINT32_MAX && regs.ecx == 32 && regs.edx == 16);

    // Missing leaves must never be queried. Some CPUs alias out-of-range
    // CPUID inputs to their highest supported leaf.
    for (auto basic : {0u, 1u, 6u, 7u}) {
        for (auto ext : {0u, 0x80000006u, 0x80000007u}) {
            const auto features = detail::detect([=](std::uint32_t leaf) -> detail::registers {
                switch (leaf) {
                case 0: return {basic};
                case 1: CHECK(basic >= 1); return {.edx = 1u << 4};
                case 7: CHECK(basic >= 7); return {.ecx = 1u << 5};
                case 0x80000000u: return {ext};
                case 0x80000007u: CHECK(ext >= leaf); return {.edx = 1u << 8};
                default: CHECK(false); return {};
                }
            });
            CHECK(features.tsc == (basic >= 1));
            CHECK(features.waitpkg == (basic >= 7));
            CHECK(features.invariant_tsc == (ext >= 0x80000007u));
        }
    }
    const auto unrelated = detail::detect([](std::uint32_t leaf) -> detail::registers {
        if (leaf == 7) {
            return {~0u, ~0u, ~(1u << 5), ~0u};
        }
        return {~0u, ~0u, ~0u, ~((1u << 4) | (1u << 8))};
    });
    CHECK(!unrelated.tsc && !unrelated.waitpkg && !unrelated.invariant_tsc);
}

void rate() {
    detail::samples windows{};
    CHECK(detail::estimate_rate(windows) == 0);
    windows.fill({9'600'000, 4ms});
    CHECK(detail::estimate_rate(windows) == 2.4);
    windows[0] = {UINT64_MAX, 2ms};
    windows[1] = {200, 1ns};
    windows[2] = {500, -2ms};
    windows[3] = {48'000'000, 20ms};
    CHECK(detail::estimate_rate(windows) == 2.4);
    windows[4] = {1'000'000, 1ms};
    CHECK(detail::estimate_rate(windows) == 0);
    windows.fill({0, 3ms});
    CHECK(detail::estimate_rate(windows) == 0);
    for (std::size_t i = 0; i < windows.size(); ++i) {
        windows[i] = {1'000'000 * (i + 1), 1ms};
    }
    CHECK(detail::estimate_rate(windows) == 0);
}

void conversion() {
    // Use exact integer arithmetic as an independent reference at every ns.
    for (std::uint64_t eighths : {1u, 8u, 19u, 25u, 40u}) {
        for (auto duration = min_target; duration <= max_target; duration += 1ns) {
            const auto expected = (static_cast<std::uint64_t>(duration.count()) * eighths + 7) / 8;
            CHECK(detail::ticks_for(duration, static_cast<double>(eighths) / 8) == expected);
        }
    }
    CHECK(detail::ticks_for(max_target, 0.0) == 0);
    detail::samples extreme{};
    extreme.fill({UINT64_MAX, 1ms});
    const auto ticks = detail::ticks_for(max_target, detail::estimate_rate(extreme));
    CHECK(ticks >= UINT64_MAX / 21 && ticks <= UINT64_MAX / 19);
}

void targets() {
    const calibrator cal;
    for (auto duration : {nanoseconds::min(), -1ns, 0ns, 499ns, 50'001ns, nanoseconds::max()}) {
        CHECK(!cal.prepare(duration));
        CHECK(!cal.tune(duration));
    }
    CHECK(!cal.prepare(1us, static_cast<strategy>(255)));
    CHECK(!cal.tune(1us, static_cast<strategy>(5)));
    for (auto duration : {500ns, 501ns, 2'345ns, 49'999ns, 50'000ns}) {
        const auto plan = cal.prepare(duration);
        CHECK(plan && plan->target() == duration);
        CHECK((plan->ticks() == 0) == (cal.ticks_per_ns() == 0));
    }
    static_assert(std::is_trivially_copyable_v<wait_plan>);
    static_assert(noexcept(std::declval<wait_plan>().wait()));
}

void dispatch() {
    const calibrator cal{time_source::steady};
    CHECK(cal.ticks_per_ns() == 0);
    CHECK(!cal.to_nanoseconds(0));
    CHECK(!cal.to_nanoseconds(UINT64_MAX));
    for (auto method : methods) {
        CHECK(detail::resolve(method, true) == method);
        const bool hardware = method == strategy::c0_2 || method == strategy::c0_1;
        const auto expected = hardware ? strategy::pause : method;
        CHECK(detail::resolve(method, false) == expected);
        const auto plan = cal.tune(10us, method);
        CHECK(plan && plan->method() == expected && plan->ticks() == 0);
        const auto start = steady_clock::now();
        plan->wait();
        CHECK(steady_clock::now() - start >= 10us);
    }
}

void deadlines() {
    for (const auto method : {strategy::c0_2, strategy::c0_1}) {
        for (std::uint64_t start : std::array<std::uint64_t, 3>{0, 0xfffffff0, UINT64_MAX - 99}) {
            auto now = start;
            int calls = 0;
            detail::wait_tpause(300, method, [&] { return now; },
                [&](std::uint32_t control, std::uint64_t deadline) {
                    CHECK(control == (method == strategy::c0_2 ? 0u : 1u));
                    CHECK(deadline == start + 300);
                    CHECK(++calls <= 4);
                    // An interrupt followed by three OS-limited waits.
                    if (calls > 1) {
                        now += 100;
                    }
                });
            CHECK(now - start == 300 && calls == 4);
        }
    }
    std::uint64_t now = 10;
    int calls = 0;
    detail::wait_ticks(50, [&] { return now; }, [&](std::uint64_t deadline) {
        CHECK(deadline == 60);
        now = 200;
        ++calls;
    });
    CHECK(calls == 1);
}

void compensation() {
    CHECK(detail::compensate(1us, 1100ns) == 900ns);
    CHECK(detail::compensate(1us, 950ns) == 1050ns);
    CHECK(detail::compensate(1us, 1us) == 1us);
    CHECK(detail::compensate(500ns, nanoseconds::max()) == 375ns);
    CHECK(detail::compensate(50us, 0ns) == 62'500ns);
}

void live_rate() {
    const calibrator cal;
    const auto cpu = probe();
    CHECK(cal.features().tsc == cpu.tsc);
    CHECK(cal.features().invariant_tsc == cpu.invariant_tsc);
    CHECK(cal.features().waitpkg == cpu.waitpkg);
    if (!cpu.tsc) {
        CHECK(cal.ticks_per_ns() == 0.0);
        return;
    }
    CHECK(cal.ticks_per_ns() > 0.0);
    CHECK(cal.to_nanoseconds(0) == 0.0);
    CHECK(std::isfinite(*cal.to_nanoseconds(UINT64_MAX)));
    std::uint64_t previous = 0;
    for (auto duration = min_target; duration <= max_target; duration += 1ns) {
        const auto plan = cal.prepare(duration);
        CHECK(plan && plan->ticks() >= previous);
        const auto actual = *cal.to_nanoseconds(plan->ticks());
        const auto expected = static_cast<double>(duration.count());
        CHECK(actual >= expected - 1e-8);
        CHECK(actual - expected <= 1.0 / cal.ticks_per_ns() + 1e-8);
        previous = plan->ticks();
    }
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    // Cross-check against longer windows. A thread can be preempted
    // between reading the wall clock and reading the counter.
    std::array<double, 3> relative_errors{};
    for (auto& error : relative_errors) {
        const auto start = steady_clock::now();
        const auto before = __rdtsc();
        std::this_thread::sleep_for(10ms);
        const auto after = __rdtsc();
        const auto elapsed = duration<double, std::nano>(steady_clock::now() - start).count();
        CHECK(after > before && elapsed > 0.0);
        error = std::abs(*cal.to_nanoseconds(after - before) - elapsed) / elapsed;
    }
    std::sort(relative_errors.begin(), relative_errors.end());
    CHECK(relative_errors[1] < 0.05);
#endif
}

void live_wait() {
    const calibrator cal;
    const bool can_tpause = cal.features().waitpkg && cal.ticks_per_ns() > 0;
    for (auto method : methods) {
        for (auto target : {500ns, 5'000ns, 50'000ns}) {
            const auto plan = cal.prepare(target, method);
            CHECK(plan && plan->method() == detail::resolve(method, can_tpause));
            const auto start = steady_clock::now();
            for (int i = 0; i < 20; ++i) {
                plan->wait();
            }
            // Permit clock quantization and rate estimation error. A
            // descheduled thread can finish arbitrarily late.
            CHECK(steady_clock::now() - start >= target * 18);
        }
    }
}

void tuning() {
    const calibrator cal;
    for (auto method : methods) {
        for (auto target : {500ns, 5'123ns, 50'000ns}) {
            const auto plan = cal.tune(target, method);
            CHECK(plan && plan->target() == target);
            CHECK(plan->method() == cal.prepare(target, method)->method());
            CHECK(plan->ticks() >= detail::ticks_for(target - target / 4, cal.ticks_per_ns()));
            CHECK(plan->ticks() <= detail::ticks_for(target + target / 4, cal.ticks_per_ns()));
            plan->wait();
        }
    }
}

void percentiles() {
    std::array<std::uint64_t, 100> errors{};
    for (std::size_t i = 0; i < errors.size(); ++i) {
        errors[i] = errors.size() - i;
    }
    const auto full = bench::summarize(errors);
    CHECK(full.p50 == 50 && full.p95 == 95 && full.p99 == 99);
    const auto odd = bench::summarize(std::span{errors}.first(21));
    CHECK(odd.p50 == 11 && odd.p95 == 20 && odd.p99 == 21);
    CHECK(bench::summarize(std::span{errors}.first(1)).p99 == 1);
    CHECK(bench::summarize({}).p50 == 0);
}

} // namespace

int main(int argc, char** argv) {
    struct test {
        std::string_view name;
        void (*run)();
    };
    constexpr test cases[] = {
        {"cpuid", cpuid}, {"rate", rate}, {"conversion", conversion},
        {"targets", targets}, {"dispatch", dispatch}, {"deadlines", deadlines},
        {"compensation", compensation}, {"live_rate", live_rate}, {"live_wait", live_wait},
        {"tuning", tuning}, {"percentiles", percentiles},
    };
    if (argc == 2) {
        for (const auto& entry : cases) {
            if (entry.name == argv[1]) {
                entry.run();
                return EXIT_SUCCESS;
            }
        }
    }
    std::fprintf(stderr, "Expected one known test name\n");
    return EXIT_FAILURE;
}
