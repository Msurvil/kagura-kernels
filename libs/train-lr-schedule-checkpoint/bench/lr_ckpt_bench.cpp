#include "trs/checkpoint.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
constexpr std::size_t elements = 1u << 22;
constexpr std::size_t warmups = 8;
constexpr std::size_t runs = 101;

struct Samples {
    std::array<double, runs> us{};
    void record(std::size_t iteration, Clock::time_point start, Clock::time_point finish) {
        if (iteration >= warmups) {
            us[iteration - warmups] = std::chrono::duration<double, std::micro>(finish - start).count();
        }
    }
    void throughput(const char* label, double passes) {
        std::sort(us.begin(), us.end());
        const double input_gbps = elements * sizeof(float) / (us[runs / 2] * 1000);
        std::cout << label << " input " << input_gbps << " GB/s"
                  << "  logical traffic " << passes * input_gbps << " GB/s\n";
    }
    void latency(const char* label) {
        std::sort(us.begin(), us.end());
        std::cout << label << " median " << us[runs / 2] << " us"
                  << "  p95 " << us[95] << " us\n";
    }
};

struct Scratch {
    std::filesystem::path root;
    Scratch() {
        for (unsigned i = 0; i < 100; ++i) {
            root = "trs-benchmark-" + std::to_string(i);
            if (std::filesystem::create_directory(root)) {
                return;
            }
        }
        throw std::runtime_error("cannot reserve a benchmark directory");
    }
    ~Scratch() {
        std::error_code error;
        std::filesystem::remove_all(root, error);
    }
};

void gradients(trs::TrainingState& state) {
    std::vector<float> source(elements), buffer(elements);
    for (float& x : source) {
        state.rng_state = state.rng_state * 6364136223846793005ULL + 1442695040888963407ULL;
        x = static_cast<float>(state.rng_state >> 40) / 8388608.0f - 1;
    }
    trs::GradClipTracker tracker;
    Samples scalar, dispatched, clip;
    double guard = 0;
    for (std::size_t i = 0; i < runs + warmups; ++i) {
        const auto begin = Clock::now();
        const auto ref = trs::global_norm(source, trs::Kernel::Scalar);
        const auto mid = Clock::now();
        const auto norm = trs::global_norm(source);
        const auto end = Clock::now();
        scalar.record(i, begin, mid);
        dispatched.record(i, mid, end);
        std::copy(source.begin(), source.end(), buffer.begin());
        const auto start = Clock::now();
        const auto result = tracker.clip(buffer);
        clip.record(i, start, Clock::now());
        if (result.skip || result.coefficient >= 1 || ref != norm || norm != result.norm) {
            throw std::runtime_error("gradient parity or clipping failure");
        }
        guard += buffer[(i * 137) % elements];
    }
    scalar.throughput("Scalar norm", 1);
    dispatched.throughput("Auto norm", 1);
    clip.throughput("Auto norm + clip", 3);
    state.grad_stats = tracker.state();
    state.ema_loss = guard;
}

void checkpoints(trs::TrainingState state) {
    const Scratch scratch;
    const trs::CheckpointManager manager(scratch.root / "train.trs");
    state.lr_state.config = {trs::Schedule::Cosine, 100, 5000};
    manager.save(state);
    Samples save, load;
    for (std::size_t i = 0; i < runs + warmups; ++i) {
        state.lr_state.step = ++state.step;
        state.tokens_seen += 4096;
        const auto start = Clock::now();
        manager.save(state);
        const auto mid = Clock::now();
        const auto result = manager.load();
        const auto end = Clock::now();
        if (!result || result->from_previous || result->state != state) {
            throw std::runtime_error("checkpoint round trip failed");
        }
        save.record(i, start, mid);
        load.record(i, mid, end);
    }
    save.latency("Atomic save with backup");
    load.latency("Verified load");
}

} // namespace

int main() {
    std::cout << std::fixed << std::setprecision(2)
              << "Kernel " << (trs::avx2_available() ? "AVX2/FMA" : "scalar")
              << "  floats " << elements << "  samples " << runs << '\n';
    trs::TrainingState state;
    ::gradients(state);
    ::checkpoints(state);
}
