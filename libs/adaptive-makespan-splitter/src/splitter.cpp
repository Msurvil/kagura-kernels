// SPDX-License-Identifier: MIT
#include "makespan/splitter.hpp"
#include "model.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace makespan {
namespace {

struct Paths {
    double gpu;
    double cpu;
    [[nodiscard]] double finish() const { return std::max(gpu, cpu); }
};

struct Model {
    const Layer& layer;
    detail::Service time;
    Count ram;
    Count disk;
    Count n;

    explicit Model(const Layer& input)
        : layer(input), time(input), ram(input.ram_hits), disk(input.nvme_misses),
          n(ram + disk) {}

    // The last m releases of the shared NVMe queue go to the CPU.
    // For each worker the latest completion over the releases is attained
    // at its first or last release, since their spacing is uniform.
    [[nodiscard]] Paths paths(Count k) const {
        const double c = time.cpu;
        const double d = time.disk;
        const double q = time.gpu_cold;
        const double base = time.gpu_base;
        const Count g = n - k;
        double gpu = g ? base + static_cast<double>(g) * q : (layer.vram_hits ? base : 0.0);
        double cpu = k ? layer.cpu_launch_us + static_cast<double>(k) * c : 0.0;
        if (disk && g) {
            const auto reads = static_cast<double>(std::min(disk, g));
            gpu = std::max(gpu, std::min(d, q) + reads * std::max(d, q));
        }
        if (k > ram) {
            const double stall = static_cast<double>(disk) * d + std::min(d, c);
            const double extra = c > d ? static_cast<double>(k - ram) * (c - d) : 0.0;
            cpu = std::max(cpu, stall + extra);
        }
        return {gpu, cpu};
    }

    [[nodiscard]] Split result(Count k) const {
        const auto p = paths(k);
        const Count cpu_ram = std::min(k, ram);
        const Count cpu_disk = k - cpu_ram;
        const double pct = n ? 100.0 * static_cast<double>(k) / static_cast<double>(n) : 0.0;
        return {k, cpu_ram, cpu_disk, ram - cpu_ram, disk - cpu_disk,
                pct, p.gpu, p.cpu, p.finish()};
    }
};

struct Line {
    double base;
    double work; // At the beginning of the segment.
    double rate; // Magnitude of change per expert.
};

// Solve falling(x) <= rising(x) on x >= 0. Subtract fixed costs first so
// similar, large launch times cannot round away the variable work.
double crossing(Line falling, Line rising) {
    const double gap = (falling.base - rising.base) + (falling.work - rising.work);
    if (gap <= 0.0) {
        return 0.0;
    }
    const double rate = falling.rate + rising.rate;
    return rate == 0.0 ? detail::infinity : gap / rate;
}

// Largest count whose rounded base + count * step fits. Include the upper
// half-ulp of the limit for large bases. The caller checks adjacent integers.
Count capacity(Count count, double base, double step, double limit) {
    if (base + static_cast<double>(count) * step <= limit) {
        return count;
    }
    if (base > limit) {
        return 0;
    }
    const double slack = (std::nextafter(limit, detail::infinity) - limit) * 0.5;
    const double x = ((limit - base) + slack) / step;
    // The full count failed the forward check. Rounding the inverse up to
    // count would incorrectly admit every RAM assignment on a disk plateau.
    return static_cast<Count>(std::min(x, static_cast<double>(count - 1)));
}

Count earliest_tie(const Model& model, Count best, double limit) {
    if (!best || model.paths(best - 1).gpu > limit) {
        return best;
    }
    // The CPU time can only decrease to the left. Invert both GPU bounds
    // to find the largest feasible GPU load, even on long storage plateaus.
    const auto& t = model.time;
    Count g = capacity(model.n, t.gpu_base, t.gpu_cold, limit);
    if (model.disk) {
        const Count reads = capacity(model.disk, std::min(t.disk, t.gpu_cold),
                                     std::max(t.disk, t.gpu_cold), limit);
        if (reads < model.disk) {
            g = std::min(g, reads);
        }
    }
    Count k = model.n - g;
    if (k && model.paths(k - 1).gpu <= limit) {
        --k;
    } else if (k < best && model.paths(k).gpu > limit) {
        ++k;
    }
    return std::min(k, best);
}

} // namespace

Split evaluate_layer_split(const Layer& layer, Count k_cpu) {
    if (k_cpu > layer.cold()) {
        throw std::out_of_range("CPU assignment exceeds cold expert count");
    }
    return Model(layer).result(k_cpu);
}

Count count_for_pct(Count cold, double pct) {
    if (!(pct >= 0.0 && pct <= 100.0)) {
        throw std::invalid_argument("Offload percentage must be in [0,100]");
    }
    const double rounded = std::round(static_cast<double>(cold) * pct / 100.0);
    return rounded >= static_cast<double>(cold) ? cold : static_cast<Count>(rounded);
}

Split solve_layer_split(const Layer& layer) {
    const Model model(layer);
    const auto& t = model.time;
    const Count n = model.n;
    const Count r = model.ram;
    const Count m = model.disk;
    if (!n || !std::isfinite(t.cpu) || (m && !std::isfinite(t.disk))) {
        return model.result(0);
    }
    if (!std::isfinite(t.gpu_cold)) {
        return model.result(n);
    }

    // Check launch discontinuities and the RAM/NVMe boundary explicitly.
    Count best = 0;
    double minimum = model.paths(0).finish();
    const auto consider = [&](Count k) {
        const double finish = model.paths(k).finish();
        if (finish < minimum) {
            best = k;
            minimum = finish;
        }
    };
    consider(n);
    const Paths boundary = model.paths(r);
    if (r && m) {
        consider(r);
    }

    // GPU is nonincreasing, CPU nondecreasing. Only the segment containing
    // their crossing can improve on the boundary. Constant terms in the
    // maximum can raise the minimum but cannot move a minimizer.
    Count start = 0;
    Count length = r;
    const double q = t.gpu_cold;
    const double c = t.cpu;
    double x;
    if (!m || (r && boundary.cpu >= boundary.gpu)) {
        x = crossing({t.gpu_base, static_cast<double>(n) * q, q},
                     {layer.cpu_launch_us, 0.0, c});
    } else {
        start = r;
        length = m;
        const double d = t.disk;
        const double reads = static_cast<double>(m);
        // Each path is the maximum of two lines. A rising line must beat
        // BOTH GPU lines (max), but EITHER CPU line can do so (min).
        const Line gpu_work{t.gpu_base, reads * q, q};
        const Line gpu_reads{std::min(d, q), reads * std::max(d, q), std::max(d, q)};
        const auto beats_gpu = [&](Line cpu) {
            return std::max(crossing(gpu_work, cpu), crossing(gpu_reads, cpu));
        };
        x = beats_gpu({layer.cpu_launch_us, static_cast<double>(r) * c, c});
        if (c > d) {
            x = std::min(x, beats_gpu({reads * d + d, 0.0, c - d}));
        }
    }
    const Count left = start + static_cast<Count>(std::min(x, static_cast<double>(length)));
    consider(left);
    if (left < start + length) {
        consider(left + 1);
    }

    return model.result(earliest_tie(model, best, minimum + tie_epsilon_us));
}

} // namespace makespan
