#include "l2prefetch/tuner.hpp"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace {

namespace lp = l2prefetch;
using Tuner = lp::StridePrefetchTuner;
using Clock = std::chrono::steady_clock;
using Samples = std::array<double, Tuner::window_size>;
constexpr std::size_t mib = 1024 * 1024;
constexpr std::size_t input_bytes = 96 * mib;

bool can_flush_lines() {
#if defined(__x86_64__) || defined(_M_X64)
#ifdef _MSC_VER
    int regs[4]{};
    __cpuid(regs, 1);
    const auto ebx = static_cast<unsigned>(regs[1]);
    const auto edx = static_cast<unsigned>(regs[3]);
#else
    unsigned eax, ebx, ecx, edx;
    __cpuid(1, eax, ebx, ecx, edx);
#endif
    return (edx & (1u << 19)) != 0 && ((ebx >> 8) & 255u) * 8 == lp::line_bytes;
#else
    return false;
#endif
}

void cool(std::span<const std::byte> data, std::span<const std::byte> eviction) {
#if defined(__x86_64__) || defined(_M_X64)
    if (eviction.empty()) {
        for (std::size_t i = 0; i < data.size(); i += lp::line_bytes) {
            _mm_clflush(data.data() + i);
        }
        _mm_mfence();
        return;
    }
#else
    (void)data;
#endif
    // Capacity eviction is best effort on machines without 64-byte CLFLUSH.
    const volatile std::byte* p = eviction.data();
    for (std::size_t i = 0; i < eviction.size(); i += lp::line_bytes) {
        (void)p[i];
    }
}

std::size_t index_of(lp::Setting setting) {
    const auto it = std::find(lp::candidates.begin(), lp::candidates.end(), setting);
    return static_cast<std::size_t>(it - lp::candidates.begin());
}

double median(Samples values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

bool measure(Tuner& tuner, std::size_t stride, std::span<const std::byte> input,
             std::span<const std::byte> eviction) {
    const auto data = input.first(input.size() - input.size() % stride);
    const double bytes = static_cast<double>(data.size());
    std::uint64_t expected = 0;
    for (auto byte : data) {
        expected += std::to_integer<unsigned>(byte);
    }

    std::array<Samples, lp::candidates.size()> times{};
    for (std::size_t tick = 0; tick < Tuner::warmup_calls; ++tick) {
        const auto trial = tuner.plan(stride);
        cool(data, eviction);
        const auto start = Clock::now();
        const auto checksum = lp::stream(data, stride, trial.setting);
        const std::chrono::duration<double, std::nano> elapsed = Clock::now() - start;
        if (checksum != expected) {
            std::cerr << "Checksum mismatch for " << stride << " B, "
                      << lp::hint_name(trial.setting.hint) << ' ' << trial.setting.dist_blocks << '\n';
            return false;
        }
        times[index_of(trial.setting)][tick / lp::candidates.size()] = elapsed.count();
        tuner.complete(stride, elapsed.count() / bytes);
    }
    const auto winner = tuner.best(stride);
    const auto baseline = median(times[index_of({})]);
    const auto best = median(times[index_of(winner)]);
    std::cout << std::fixed << std::setprecision(2)
              << std::setw(6) << stride << std::setw(7) << lp::hint_name(winner.hint)
              << std::setw(6) << winner.dist_blocks << std::setw(11) << bytes / best
              << std::setw(13) << bytes / baseline << std::setw(10) << 100 * (baseline / best - 1)
              << std::setw(11) << best / 1e6 << std::setw(13) << std::setprecision(3)
              << best * static_cast<double>(stride) / bytes << std::endl;
    return true;
}

} // namespace

int main() {
    std::vector<std::byte> storage(input_bytes + lp::line_bytes - 1);
    const auto address = reinterpret_cast<std::uintptr_t>(storage.data());
    const auto padding = (lp::line_bytes - address % lp::line_bytes) % lp::line_bytes;
    const auto input = std::span(storage).subspan(padding, input_bytes);
    std::uint32_t seed = 0x89abcdefu;
    for (auto& byte : input) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        byte = static_cast<std::byte>(seed >> 24);
    }
    const std::vector<std::byte> eviction(can_flush_lines() ? 0 : 128 * mib, std::byte{1});
    std::cout << (lp::avx2_available() ? "AVX2" : "scalar fallback") << ", "
              << input_bytes / mib << " MiB rounded down to whole blocks, "
              << (eviction.empty() ? "CLFLUSH + MFENCE" : "128 MiB capacity eviction") << ", "
              << lp::candidates.size() << " candidates, median of " << Tuner::window_size << '\n'
              << "stride   hint  dist       GB/s    NONE GB/s    gain %    ms/pass     ns/block" << std::endl;
    Tuner tuner;
    for (auto stride : lp::block_strides) {
        if (!measure(tuner, stride, input, eviction)) {
            return 1;
        }
    }
}
