#include <ngram/pipeline.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>

namespace {

using namespace ngram;
constexpr Layer layers = 128;
constexpr std::size_t bytes = 4096;
constexpr Tick compute_ns = 300'000;
constexpr Tick stage_ns = 150'000;
constexpr std::array<Tick, 5> reads_ns{75'000, 225'000, 300'000, 450'000, 600'000};
constexpr std::array<const char*, 3> modes{"sync", "one", "two"};

void require(bool ok) {
    if (!ok) {
        std::cerr << "Invalid benchmark completion or payload\n";
        std::abort();
    }
}

class VirtualJobs final : public Pipeline {
public:
    explicit VirtualJobs(Tick cost) : read_ns_(cost) {}
    void read(ReadWork w) noexcept override { require(w.done.signal(read_ns_)); }
    void stage(StageWork w) noexcept override { require(w.done.signal(stage_ns)); }
    void compute(ComputeWork w) noexcept override { require(w.done.signal(compute_ns)); }
private:
    Tick read_ns_;
};

// Give each engine a fixed service budget without depending on filesystem
// caches, device drivers or OS sleep granularity.
class CpuJobs final : public CpuOperations {
public:
    explicit CpuJobs(Tick cost) : read_ns_(cost) {}

    void read(Layer layer, std::span<std::byte> host) noexcept override {
        const auto start = Clock::now();
        std::fill(host.begin(), host.end(), static_cast<std::byte>(layer));
        finish(start, read_ns_);
    }

    void stage(Layer, std::span<const std::byte> host,
               std::span<std::byte> device) noexcept override {
        const auto start = Clock::now();
        std::copy(host.begin(), host.end(), device.begin());
        finish(start, stage_ns);
    }

    void compute(Layer layer, std::span<const std::byte> device) noexcept override {
        const auto start = Clock::now();
        require(std::all_of(device.begin(), device.end(),
                            [layer](auto value) { return value == static_cast<std::byte>(layer); }));
        finish(start, compute_ns);
    }

private:
    using Clock = std::chrono::steady_clock;
    static void finish(Clock::time_point start, Tick budget) noexcept {
        const auto end = start + std::chrono::nanoseconds(budget);
        while (Clock::now() < end) {
            std::atomic_signal_fence(std::memory_order_seq_cst);
        }
    }

    Tick read_ns_;
};

RingMetrics measure(Tick cost, unsigned ahead) {
    CpuBackend backend;
    TwoLayerPrefetchRing ring(backend, 3, bytes);
    CpuJobs jobs(cost);
    std::array<RingMetrics, 5> samples;
    for (auto& sample : samples) {
        sample = run_threaded(ring, jobs, 0, layers, ahead);
        require(sample.consumptions == layers && sample.occupied == 0);
    }
    std::sort(samples.begin(), samples.end(), [](const auto& a, const auto& b) {
        return a.elapsed_cycles < b.elapsed_cycles;
    });
    return samples[samples.size() / 2];
}

void print(const char* engine, Tick cost, unsigned ahead, const RingMetrics& stats) {
    const double ms = static_cast<double>(stats.elapsed_cycles) / 1e6;
    std::cout << std::fixed << std::setprecision(2)
              << std::setw(6) << engine << std::setw(7) << static_cast<double>(cost) / compute_ns
              << std::setw(6) << modes[ahead] << std::setw(11) << ms
              << std::setw(12) << layers * 1000.0 / ms
              << std::setw(10) << stats.stall_fraction() * 100
              << std::setw(9) << stats.hit_rate() * 100
              << std::setw(10) << stats.buffer_utilization * 100 << '\n';
}

} // namespace

int main() {
    std::cout << "128 layers, 3 slots, 4096 bytes/slot per side, stage 150 us, compute 300 us\n"
              << "CPU reports the median round of five. Times include fill and drain.\n"
              << "engine  ratio  mode   round_ms    layers/s   stall_%    hit_%    util_%\n";
    for (const auto cost : reads_ns) {
        for (unsigned ahead = 0; ahead <= 2; ++ahead) {
            SimBackend backend;
            TwoLayerPrefetchRing ring(backend, 3, bytes);
            VirtualJobs model(cost);
            print("sim", cost, ahead, run_pipeline(ring, model, 0, layers, ahead));
            print("cpu", cost, ahead, measure(cost, ahead));
        }
    }
}
