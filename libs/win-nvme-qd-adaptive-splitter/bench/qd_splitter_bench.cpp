#include "nvme/model.hpp"
#include "nvme/reader.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
using namespace nvme;
constexpr std::size_t max_slab = 2048 * kib;
constexpr std::size_t stride = max_slab + 2 * sector_bytes;
constexpr std::size_t source_size = max_requests * stride;
constexpr ReadPlanBuilder builder(sector_bytes);

double planning_ns(std::span<const ReadSpan> batch, Settings settings) {
    using Clock = std::chrono::steady_clock;
    constexpr unsigned iterations = 5000;
    std::array<double, 5> trials{};
    std::uint64_t checksum = 0;
    ReadPlan plan;
    for (auto& trial : trials) {
        const auto start = Clock::now();
        for (unsigned i = 0; i < iterations; ++i) {
            if (builder.build(batch, source_size, settings, plan) != PlanError::none) std::abort();
            checksum += plan.command_count() + plan.physical_bytes();
        }
        const auto elapsed = Clock::now() - start;
        trial = std::chrono::duration<double, std::nano>(elapsed).count() / iterations;
    }
    if (!checksum) std::abort();
    std::sort(trials.begin(), trials.end());
    return trials[trials.size() / 2];
}

// Time the synchronous memory path separately from simulated device service.
// All storage allocation and the first pass are outside the timed interval.
Measurement memory_copies(const ReadPlan& plan, std::span<const ReadSpan> batch) {
    using Clock = std::chrono::steady_clock;
    static const std::vector<std::byte> source(source_size, std::byte{17});
    static std::vector<std::byte> arena(max_requests * max_slab);
    alignas(sector_bytes) static std::array<std::byte, 1024 * kib> scratch{};
    const MemoryReader reader(source);
    std::array<Buffer, max_requests> slots{};
    auto outputs = std::span(slots).first(batch.size());
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        outputs[i] = Buffer(arena).subspan(i * max_slab, batch[i].length);
    }
    if (!execute(plan, reader, scratch, outputs)) std::abort();

    const auto count = static_cast<std::size_t>(plan.command_count());
    const auto repeats = (128 + count - 1) / count;
    std::vector<double> times(count * repeats);
    const auto start = Clock::now();
    for (std::size_t r = 0; r < repeats; ++r) {
        for (std::size_t i = 0; i < count; ++i) {
            const auto cmd = *plan.command(i);
            const auto buffer = Buffer(scratch).first(cmd.length);
            const auto submitted = Clock::now();
            if (!reader.read(cmd, buffer) || !plan.scatter(i, buffer, outputs)) std::abort();
            times[r * count + i] = std::chrono::duration<double, std::micro>(Clock::now() - submitted).count();
        }
    }
    const auto ns = std::chrono::duration<double, std::nano>(Clock::now() - start).count();
    std::sort(times.begin(), times.end());
    const auto rank = (99 * times.size() + 99) / 100;
    return {static_cast<double>(repeats * plan.physical_bytes()) / ns, times[rank - 1]};
}

void report(std::span<const ReadSpan> batch) {
    ReadPlan plan;
    auto measure = [&](Settings settings) {
        if (builder.build(batch, source_size, settings, plan) != PlanError::none) std::abort();
        return NvmeModel::measure(plan);
    };

    AdaptiveQdController controller;
    unsigned steps = 0;
    while (!controller.settled() && steps < 15) {
        if (!controller.observe(measure(controller.next()))) std::abort();
        ++steps;
    }
    if (!controller.settled()) std::abort();

    double oracle = 0;
    for (unsigned qd = min_qd; qd <= max_qd; ++qd) {
        for (auto split : split_sizes) {
            oracle = std::max(oracle, measure({qd, split}).gb_per_s);
        }
    }
    const auto choice = controller.best();
    const auto result = measure(choice);
    const auto copies = memory_copies(plan, batch);
    std::printf("%llu,%zu,%.1f,%.4f,%.2f,%u,%u,%u,%.2f,%.4f,%.2f\n",
                static_cast<unsigned long long>(batch[0].length / kib), batch.size(),
                planning_ns(batch, choice), result.gb_per_s, result.p99_us,
                choice.target_qd, choice.split_bytes, steps, result.gb_per_s * 100 / oracle,
                copies.gb_per_s, copies.p99_us);
}
} // namespace

int main() {
    std::puts("slab_KiB,batch,plan_ns,model_GB_s,model_p99_us,target_qd,split_bytes,steps,oracle_pct,memory_GB_s,memory_p99_us");
    std::array<nvme::ReadSpan, nvme::max_requests> spans{};
    for (const unsigned size_kib : {4u, 256u, 512u, 2048u}) {
        for (std::size_t i = 0; i < spans.size(); ++i) {
            spans[i] = {(i * 13 % 32) * stride, size_kib * nvme::kib};
            report(std::span(spans).first(i + 1));
        }
    }
}
