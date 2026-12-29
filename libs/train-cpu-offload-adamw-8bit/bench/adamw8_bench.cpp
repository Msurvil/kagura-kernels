#include <adamw8/adamw.hpp>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

namespace {

constexpr std::size_t count = 1u << 26;
constexpr int warmup = 2;

std::size_t argument(std::string_view text) {
    std::size_t value = 0;
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end || !value)
        throw std::invalid_argument("Expected a positive integer");
    return value;
}

double measure(std::size_t width, std::size_t threads, std::size_t repeats,
               std::span<const float> gradient) {
    using Clock = std::chrono::steady_clock;
    std::vector<float> w(count, 0.125f);
    std::vector<double> seconds(repeats);
    adamw8::AdamW8 opt(count, {.block_size = width, .threads = threads});
    const auto state = opt.moments().state_bytes();
    if (state != 2 * count) throw std::runtime_error("Unexpected moment storage size");
    for (int i = 0; i < warmup; ++i) opt.step(w, gradient);
    for (auto& elapsed : seconds) {
        const auto start = Clock::now();
        opt.step(w, gradient);
        elapsed = std::chrono::duration<double>(Clock::now() - start).count();
    }
    std::sort(seconds.begin(), seconds.end());
    const double median = (seconds[(repeats - 1) / 2] + seconds[repeats / 2]) / 2;
    // One gradient read, a weight read and write, and a state read and write.
    const double bytes = 3.0 * sizeof(float) * count + 2.0 * state;
    double checksum = 0;
    for (float x : w) checksum += x;
    if (!std::isfinite(checksum)) throw std::runtime_error("Non-finite output");
    std::printf("%5zu %7zu %9.3f %10.2f %8.3f %10zu %16.6f\n", width, opt.threads(),
                median * 1000, count / median / 1e6, bytes / median / 1e9, state, checksum);
    std::fflush(stdout);
    return checksum;
}

} // namespace

int main(int argc, char** argv) try {
    if (argc > 3) throw std::invalid_argument("Usage: adamw8_bench [threads] [repeats]");
    const auto threads = argc > 1 ? argument(argv[1]) : std::clamp(std::thread::hardware_concurrency(), 2u, 4u);
    const auto repeats = argc > 2 ? argument(argv[2]) : 7;
    if (threads < 2) throw std::invalid_argument("Use at least two threads for the parallel run");

    std::vector<float> gradient(count);
    std::uint32_t rng = 119;
    for (auto& g : gradient) {
        rng = 1664525u * rng + 1013904223u;
        g = static_cast<float>(rng >> 8) / 8388608 - 1;
    }
    std::printf("%zu parameters, %s, power map, %d warmups, %zu timed steps\n", count,
                adamw8::avx2_available() ? "AVX2/FMA" : "scalar", warmup, repeats);
    std::puts("block threads median-ms  Mparams/s     GB/s state-bytes        checksum");
    for (const auto width : {256, 2048}) {
        const double single = measure(width, 1, repeats, gradient);
        const double multi = measure(width, threads, repeats, gradient);
        if (single != multi) throw std::runtime_error("Thread counts produced different checksums");
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
