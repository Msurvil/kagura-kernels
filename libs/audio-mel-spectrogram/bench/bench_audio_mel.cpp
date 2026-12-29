// SPDX-License-Identifier: MIT
#include <audio_mel/audio_mel.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

using namespace audio_mel;
constexpr std::size_t sample_rate = 16000;
constexpr std::size_t seconds = 30;

void measure(std::span<const float> pcm, std::size_t window, std::size_t mels, Backend backend) {
    Config config;
    config.n_fft = window;
    config.n_mels = mels;
    LogMelExtractor extractor(config, backend);
    std::vector<float> output(extractor.output_size(pcm.size()));
    extractor.extract(pcm, output);  // Warm the plan, code and output pages.

    using Clock = std::chrono::steady_clock;
    std::array<double, 9> times{};
    double checksum = 0;
    for (auto& ms : times) {
        const auto start = Clock::now();
        extractor.extract(pcm, output);
        const auto end = Clock::now();
        ms = std::chrono::duration<double, std::milli>(end - start).count();
        checksum += std::accumulate(output.begin(), output.end(), 0.0);
    }
    if (!std::isfinite(checksum)) {
        throw std::runtime_error("non-finite benchmark output");
    }
    std::sort(times.begin(), times.end());
    const double median = times[times.size() / 2];
    std::cout << (extractor.backend() == Backend::AVX2 ? "AVX2/FMA" : "Scalar  ")
              << "  n_fft=" << window << "  mels=" << std::setw(3) << mels
              << "  frames=" << extractor.frame_count(pcm.size())
              << std::fixed << std::setprecision(3) << "  ms=" << median
              << std::setprecision(6) << "  RTF=" << median / (seconds * 1000)
              << std::setprecision(2) << "  checksum=" << checksum / times.size() << '\n';
}

}  // namespace

int main() {
    std::mt19937 rng(47);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    std::vector<float> pcm(sample_rate * seconds);
    for (auto& sample : pcm) {
        sample = uniform(rng);
    }
    std::cout << "30 s of 16 kHz mono PCM, hop 160, median of 9 extractions\n";
    for (auto window : {400u, 512u}) {
        for (auto mels : {80u, 128u}) {
            measure(pcm, window, mels, Backend::Scalar);
            if (avx2_available()) {
                measure(pcm, window, mels, Backend::AVX2);
            }
        }
    }
}
