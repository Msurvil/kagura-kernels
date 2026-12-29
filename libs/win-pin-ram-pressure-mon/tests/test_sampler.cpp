#include "test_support.hpp"
#include "ram_detail.hpp"

#include <array>
#include <string_view>

namespace test {

struct StatusSampler {
    auto sample(std::uint64_t tracked) const noexcept {
        using pin_mon::GiB;
        return pin_mon::detail::from_memory_status(96 * GiB, 80 * GiB, 128 * GiB,
                                                   96 * GiB, tracked);
    }
};

} // namespace test

int main() {
    using pin_mon::GiB;
    constexpr auto expected = test::ram(80 * GiB, 96 * GiB, 2 * GiB);
    constexpr std::string_view meminfo =
        "MemTotal: 100663296 kB\nMemFree: 1 kB\nMlocked:\t2097152 kB\n"
        "CommitLimit: 134217728 kB\nCommitted_AS: 33554432 kB\n"
        "HugePages_Free: 0\nMemAvailable:   83886080 kB  ";
    test::check(pin_mon::detail::parse_meminfo(meminfo, 7) == expected);
    const test::StatusSampler status;
    pin_mon::PinBudgetController controller;
    test::check(controller.poll(status).telemetry == test::ram(80 * GiB, 96 * GiB));
    test::check(controller.try_reserve_pin(2 * GiB));
    test::check(controller.poll(status).telemetry == expected);
    test::check(controller.release_pin(2 * GiB));
    test::check(!pin_mon::detail::from_memory_status(0, 0, 1, 1, 0));
    test::check(!pin_mon::detail::from_memory_status(1, 2, 1, 0, 0));
    test::check(!pin_mon::detail::from_memory_status(2, 1, 0, 1, 0));

    const auto fallback = pin_mon::detail::parse_meminfo(
        "MemAvailable: 0 kB\nMemTotal: 1 kB\nCommitted_AS: 2 kB\nCommitLimit: 1 kB\n", 17);
    test::check(fallback == pin_mon::HostRamSample{1024, 0, 1024, 2048, 17});
    constexpr std::array invalid = {
        "MemTotal: 1 kB\nMemFree: 1 kB\nCommitLimit: 1 kB\nCommitted_AS: 0 kB\n",
        "MemTotal: 0 kB\nMemAvailable: 0 kB\nCommitLimit: 1 kB\nCommitted_AS: 0 kB\n",
        "MemTotal: 1 kB\nMemAvailable: 2 kB\nCommitLimit: 1 kB\nCommitted_AS: 0 kB\n",
        "MemTotal: 1 kB\nMemAvailable: 1 kB\nCommitLimit: 1 kB\nCommitted_AS: -2 kB\n",
        "MemTotal: 1 kB\nMemAvailable: 1 kB\nCommitLimit: 1 kB\nCommitted_AS: 1 MB\n",
        "MemTotal: 1 kB\nMemAvailable: 1 kB\nCommitLimit: 1 kB\nCommitted_AS: 1 kB\nMlocked: \n",
        "MemTotal: 1 kB\nMemAvailable: 1 kB\nCommitLimit: 1 kB\nCommitted_AS: 18014398509481984 kB\n",
        "MemTotal: 1 kB\nMemAvailable: 1 kB\nCommitLimit: 1 kB\nCommitted_AS: 18446744073709551616 kB\n",
        "MemTotal: 1 kB\nMemAvailable: 1 kB\nCommitLimit: 1 kB\nCommitted_AS: 1 kB\nMemTotal: 1 kB\n",
    };
    for (const auto* text : invalid) {
        test::check(!pin_mon::detail::parse_meminfo(text, 0));
    }

    constexpr std::array samples{expected, test::ram(8 * GiB)};
    pin_mon::MockRamSampler replay(samples);
    test::check(replay.sample() == samples[0]);
    test::check(replay.sample(12) == samples[1]);
    test::check(!replay.sample() && !replay.sample());

    const pin_mon::HostRamSampler sampler;
    const auto live = sampler.sample(123);
    test::check(live && live->total_phys > 0 && live->avail_phys <= live->total_phys);
#ifdef _WIN32
    test::check(live->pinned_bytes == 123 && live->commit_used <= live->commit_limit);
#endif
}
