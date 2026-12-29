#include "nvme/model.hpp"

#include <array>
#include <cmath>

namespace nvme {
namespace {
constexpr std::array<unsigned, 7> depths{1, 4, 8, 12, 16, 20, 24};
struct Curve {
    std::uint32_t bytes;
    std::array<double, depths.size()> gb_per_s;
};

// Random sectors benefit from depth. For bulk transfers, a long pending
// queue eventually adds contention without increasing interface bandwidth.
constexpr std::array<Curve, 4> curves{{
    {4 * kib,    {0.08, 0.31, 0.60, 0.87, 1.11, 1.31, 1.46}},
    {256 * kib,  {1.85, 4.25, 5.48, 5.96, 6.20, 6.12, 5.86}},
    {512 * kib,  {2.80, 5.22, 6.40, 6.73, 6.55, 6.18, 5.91}},
    {2048 * kib, {3.35, 6.01, 7.12, 6.93, 6.51, 6.14, 5.82}}
}};

double at_depth(const Curve& curve, unsigned qd) noexcept {
    std::size_t hi = 1;
    while (depths[hi] < qd) ++hi;
    const auto lo = hi - 1;
    const double fraction = double(qd - depths[lo]) / (depths[hi] - depths[lo]);
    return std::lerp(curve.gb_per_s[lo], curve.gb_per_s[hi], fraction);
}
} // namespace

double NvmeModel::bandwidth(std::uint64_t bytes, unsigned depth) noexcept {
    if (!depth || depth > max_qd || !bytes) return 0;
    if (bytes <= curves.front().bytes) return at_depth(curves.front(), depth);
    for (std::size_t hi = 1; hi < curves.size(); ++hi) {
        const auto& a = curves[hi - 1];
        const auto& b = curves[hi];
        if (bytes <= b.bytes) {
            const double t = static_cast<double>(bytes - a.bytes) / (b.bytes - a.bytes);
            return std::lerp(at_depth(a, depth), at_depth(b, depth), t);
        }
    }
    return at_depth(curves.back(), depth);
}

Measurement NvmeModel::measure(const ReadPlan& plan) noexcept {
    if (!plan.command_count_) return {};
    const auto depth = static_cast<unsigned>(
        std::min<std::uint64_t>(plan.settings_.target_qd, plan.command_count_));
    // Normalize service cost to one command per extent (up to 1 MiB).
    // Each extra command costs the equivalent of 32 KiB of data movement.
    constexpr double setup = 32 * kib;
    double total_ns = 0;

    // Each run has at most two command sizes. Give each size a two-point
    // distribution with mean equal to queue depth times service time.
    struct Bin {
        double us;
        std::uint64_t weight;
    };
    std::array<Bin, 4 * max_requests> bins;
    auto past = bins.begin();
    auto record = [&](double mean_us, std::uint64_t commands) {
        *past++ = {mean_us * (95.0 / 96), commands * 96};
        *past++ = {mean_us * 1.25, commands * 4};
    };
    for (std::size_t i = 0; i < plan.run_count_; ++i) {
        const auto& run = plan.runs_[i];
        const auto bytes = run.end - run.begin;
        const auto count = run.commands();
        const auto reference = std::min<std::uint64_t>(bytes, split_sizes.back());
        const double rate = bandwidth(bytes, depth) * (1 + setup / static_cast<double>(reference));
        total_ns += (static_cast<double>(bytes) + setup * static_cast<double>(count)) / rate;
        const auto full = bytes / run.width;
        const auto tail = bytes % run.width;
        record(depth * (run.width + setup) / (1000 * rate), full);
        if (tail) record(depth * (static_cast<double>(tail) + setup) / (1000 * rate), 1);
    }

    std::sort(bins.begin(), past, [](const Bin& a, const Bin& b) { return a.us < b.us; });
    // There are at most 2^52 commands, so percentage weights fit in 64 bits.
    const auto rank = 99 * plan.command_count_;
    std::uint64_t cumulative = 0;
    auto bin = bins.begin();
    while (cumulative + bin->weight < rank) cumulative += (bin++)->weight;
    return {static_cast<double>(plan.physical_bytes_) / total_ns, bin->us};
}

} // namespace nvme
