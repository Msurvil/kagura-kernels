#include "pe_tile/calibrator.hpp"
#include "pe_tile/gemv.hpp"
#include "pe_tile/splitter.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <thread>
#include <vector>

namespace bench {

using Clock = std::chrono::steady_clock;
using Size = std::size_t;
constexpr Size workers = 2;
constexpr Size align = 16;
constexpr Size cols = 256;
constexpr Size warmups = 9;
constexpr Size samples = 51;
constexpr Size multiplier = 8;
enum Mode : Size { uniform, proportional, guided, modes };
constexpr std::array<const char*, modes> labels{"uniform", "proportional", "guided"};

struct alignas(64) Times {
    std::array<std::array<double, samples>, modes> finish{};
};

struct Summary {
    double makespan;
    double imbalance;
};

Summary summarize(const std::array<Times, workers>& times, Size mode) {
    std::array<double, samples> span{};
    std::array<double, samples> tail{};
    for (Size i = 0; i < samples; ++i) {
        double first = times[0].finish[mode][i];
        double last = first;
        for (const auto& worker : times) {
            const double us = worker.finish[mode][i];
            first = std::min(first, us);
            last = std::max(last, us);
        }
        span[i] = last;
        tail[i] = (last - first) / last;
    }
    std::sort(span.begin(), span.end());
    std::sort(tail.begin(), tail.end());
    return {span[samples / 2], tail[samples / 2]};
}

void run(Size rows, Size slow_cost) {
    std::vector<float> a(rows * cols);
    std::array<float, cols> x{};
    std::vector<float> y(rows);
    std::vector<float> expected(rows);
    for (Size i = 0; i < a.size(); ++i) {
        a[i] = static_cast<float>(i % 43) * 0.03125f - 0.5f;
    }
    for (Size i = 0; i < cols; ++i) {
        x[i] = static_cast<float>(i % 23) * 0.0625f - 0.5f;
    }
    const auto kernel = pe_tile::select_gemv();
    kernel(a.data(), x.data(), expected.data(), rows, cols);

    std::array<pe_tile::WorkerCalibrator, workers> rates{};
    std::array<Size, workers> slots{};
    pe_tile::Team measured{};
    pe_tile::HeteroTileSplitter even(rows, align, {workers, 0, 1.0});
    std::optional<pe_tile::HeteroTileSplitter> weighted;
    std::array<Times, workers> times{};
    std::array<double, workers> base_us{};
    std::array<Size, workers> costs{};
    std::barrier baseline_done(workers);
    Clock::time_point start{};
    std::barrier ready(workers, [&]() noexcept {
        measured = pe_tile::classify(rates, slots);
        weighted.emplace(rows, align, measured);
    });
    // Keep the workers runnable at release. Parking a thread here can
    // add an entire OS scheduling interval to a sub-millisecond job.
    std::atomic<Size> arrived{0};
    std::atomic<Size> generation{0};
    const auto launch = [&](Size step) {
        if (arrived.fetch_add(1, std::memory_order_acq_rel) == workers - 1) {
            arrived.store(0, std::memory_order_relaxed);
            if (weighted) {
                weighted->reset();
            }
            start = Clock::now();
            generation.store(step, std::memory_order_release);
        } else {
            while (generation.load(std::memory_order_acquire) != step) {
                // No job starts until every worker has finished the last one.
            }
        }
    };

    const auto worker = [&](Size id) {
        Size phase = 0;
        Size products = multiplier * 2;
        const auto compute = [&](pe_tile::Tile tile) {
            for (Size i = tile.begin; i < tile.end(); i += align) {
                for (Size pass = 0; pass < products; ++pass) {
                    kernel(a.data() + i * cols, x.data(), y.data() + i, align, cols);
                }
            }
        };

        // Estimate the relative cost of identical work before imposing the
        // requested ratio. Limit the correction in case of preemption.
        std::array<double, warmups> training{};
        for (auto& us : training) {
            launch(++phase);
            compute(even.static_tile(id));
            us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
        }
        std::sort(training.begin(), training.end());
        base_us[id] = training[training.size() / 2];
        baseline_done.arrive_and_wait();
        if (id == 1) {
            const double correction = std::clamp(base_us[0] / base_us[1], 0.5, 2.0);
            products = static_cast<Size>(std::round(static_cast<double>(multiplier * slow_cost)
                                                    * correction));
        }
        costs[id] = products;
        rates[id] = pe_tile::WorkerCalibrator(0.5);
        rates[id].probe(products);
        ready.arrive_and_wait();
        std::array<double, 3> recent{};
        for (Size round = 0; round < warmups + samples; ++round) {
            for (Size step = 0; step < modes; ++step) {
                const Size mode = (step + round) % modes;
                launch(++phase);
                if (mode == guided) {
                    for (;;) {
                        const auto tile = weighted->claim(slots[id]);
                        if (tile.empty()) {
                            break;
                        }
                        compute(tile);
                    }
                } else {
                    compute(mode == uniform ? even.static_tile(id) :
                                             weighted->static_tile(slots[id]));
                }
                const double elapsed =
                    std::chrono::duration<double, std::micro>(Clock::now() - start).count();
                if (round >= warmups) {
                    times[id].finish[mode][round - warmups] = elapsed;
                } else if (mode == uniform) {
                    recent[round % recent.size()] = elapsed;
                }
            }
            // Refine the probe with real, equally sized work. Freeze the
            // plan for comparison once the warmup rounds have finished.
            if (round < warmups && (round + 1) % recent.size() == 0) {
                std::sort(recent.begin(), recent.end());
                rates[id].observe(even.static_tile(id).rows, recent[1]);
                ready.arrive_and_wait();
            }
        }
    };
    {
        std::array<std::jthread, workers> pool;
        for (Size i = 0; i < workers; ++i) {
            pool[i] = std::jthread(worker, i);
        }
    }
    if (y != expected) {
        std::fprintf(stderr, "Incorrect GEMV result\n");
        std::exit(EXIT_FAILURE);
    }

    const double target = static_cast<double>(slow_cost) / 2.0;
    const double baseline = bench::summarize(times, uniform).makespan;
    std::printf("\nN=%zu  target=%.1f  products=%zu/%zu  measured=%.3f  P/E=%zu/%zu  ideal saving=%.1f%%\n",
                rows, target, costs[0], costs[1], measured.ratio, measured.p_workers, measured.e_workers,
                100.0 * (1.0 - 2.0 / (target + 1.0)));
    for (Size mode = 0; mode < modes; ++mode) {
        const auto [us, tail] = bench::summarize(times, mode);
        std::printf("  %-13s %8.2f us   %7.2f rows/us   tail=%.3f   saving=%+5.1f%%\n",
                    labels[mode], us, static_cast<double>(rows) / us, tail,
                    100.0 * (1.0 - us / baseline));
    }
}

} // namespace bench

int main() {
    std::printf("GEMV %s, %zu workers, %zu columns, %zu-row blocks, %zu samples\n",
                pe_tile::select_gemv() == &pe_tile::gemv_scalar ? "scalar" : "AVX2/FMA",
                bench::workers, bench::cols, bench::align, bench::samples);
    std::printf("Median makespan and median (last - first) / last from common release\n");
    for (bench::Size rows : {2304, 5120}) {
        for (bench::Size cost : {2, 3, 4, 5}) {
            bench::run(rows, cost);
        }
    }
}
