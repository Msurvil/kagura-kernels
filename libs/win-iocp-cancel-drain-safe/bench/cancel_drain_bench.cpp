#include "../tests/file_fixture.hpp"
#include "../tests/race_workload.hpp"
#include "safe_io/file_backend.hpp"

#include <chrono>
#include <cstdio>
#include <thread>

namespace {

using namespace safe_io;
using Clock = std::chrono::steady_clock;
constexpr std::uint32_t width = 32;
constexpr std::uint32_t warmup = 512;
constexpr std::uint32_t batches = 32'768;
constexpr auto ops = width * batches;

bool measure(const char* name, std::unique_ptr<Backend> backend, MockBackend* mock) {
    SafeIoSlotTable table(width, 64, std::move(backend));
    Clock::duration cancel_time{};
    Clock::time_point start;
    std::uint64_t claimed = 0;
    std::uint64_t warmup_aborts = 0;
    for (std::uint32_t round = 0; round < warmup + batches; ++round) {
        if (round == warmup) {
            warmup_aborts = table.statistics().aborted;
            start = Clock::now();
        }
        for (std::uint32_t i = 0; i < width; ++i) {
            if (table.try_submit(round, i * 64, 64) != SubmitResult::accepted) {
                return false;
            }
        }
        const auto begin = Clock::now();
        const auto canceled = table.cancel_generation(round);
        if (mock) {
            for (std::uint32_t i = 0; i < width; ++i) {
                const auto result = i % 4 == 0 ? MockResult::force_success : MockResult::honor_cancel;
                if (!mock->complete_one(i, result)) {
                    return false;
                }
            }
        }
        while (table.inflight() != 0) {
            std::this_thread::yield();
        }
        if (round >= warmup) {
            cancel_time += Clock::now() - begin;
            claimed += canceled;
        }
    }
    const auto elapsed = Clock::now() - start;
    table.drain_all_before_destroy();
    const auto stats = table.statistics();
    if (stats.invalid_packets || stats.failed || stats.accepted != width * (warmup + batches) ||
        stats.aborted + stats.succeeded != stats.accepted ||
        (mock && (claimed != ops || stats.aborted != stats.accepted * 3 / 4))) {
        return false;
    }
    const auto nanoseconds = std::chrono::duration<double, std::nano>(cancel_time).count();
    const auto seconds = std::chrono::duration<double>(elapsed).count();
    std::printf("%s: %u operations, %llu cancels claimed, %llu aborted\n", name, ops,
                static_cast<unsigned long long>(claimed),
                static_cast<unsigned long long>(stats.aborted - warmup_aborts));
    std::printf("cancel+drain: %.2f ns/op\n", nanoseconds / ops);
    std::printf("submit+cancel+drain: %.3f Mops/s\n", ops / seconds / 1e6);
    return true;
}

} // namespace

int main() {
    auto owned = std::make_unique<safe_io::MockBackend>();
    auto* mock = owned.get();
    test_support::TempFile file;
    if (!::measure("mock", std::move(owned), mock) ||
        !::measure("file", safe_io::make_file_backend(file.path, 2), nullptr)) {
        std::fprintf(stderr, "benchmark accounting mismatch\n");
        return 1;
    }
    const auto violations = race_workload::run();
    std::printf("concurrent races: %u operations, %llu violations\n",
                race_workload::operations, static_cast<unsigned long long>(violations));
    return violations == 0 ? 0 : 1;
}
