#include "vision_tiles/planner.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>

namespace {

struct Image {
    std::uint32_t width, height;
};

constexpr std::size_t count = 131'072;
std::array<Image, count> images{};

void generate_images() {
    // A full-period recurrence modulo 2^26 gives distinct pairs of 13-bit axes.
    std::uint32_t state = 20261229;
    for (auto& image : images) {
        state = (1664525u * state + 1013904223u) & 0x3ffffffu;
        image = {16 + (state & 8191u), 16 + (state >> 13)};
    }
}

struct Summary {
    double error_sum = 0;
    std::uint64_t checksum = 0;
    std::size_t planned = 0;

    bool operator==(const Summary&) const = default;
};

Summary run(const vision_tiles::Config& config) {
    Summary out;
    for (const auto image : images) {
        const auto p = vision_tiles::plan(image.width, image.height, config);
        out.planned += static_cast<bool>(p);
        out.error_sum += p.aspect_error().value();
        out.checksum += p.grid().effective_pixels + p.vision_tokens() +
                        p.grid().grid_rows * 31 + p.grid().grid_cols;
    }
    return out;
}

} // namespace

int main() {
    using Clock = std::chrono::steady_clock;
    vision_tiles::Config config;
    config.thumbnail = vision_tiles::Thumbnail::automatic;
    config.max_vision_tokens = 1728;
    generate_images();
    const auto warmup = run(config);
    if (warmup.planned != count) {
        return 1;
    }
    std::array<double, 9> times{};
    for (auto& time : times) {
        const auto start = Clock::now();
        const auto result = run(config);
        const auto end = Clock::now();
        if (result != warmup) {
            return 1;
        }
        time = std::chrono::duration<double, std::nano>(end - start).count() / count;
    }
    std::sort(times.begin(), times.end());
    const auto median = times[times.size() / 2];
    std::cout << "resolutions=" << count << " timed_passes=" << times.size()
              << std::fixed << std::setprecision(2)
              << "\nmedian_ns/plan=" << median << "\nplans/s=" << 1e9 / median
              << std::setprecision(9)
              << "\naverage_aspect_distortion=" << warmup.error_sum / count
              << "\nchecksum=" << warmup.checksum << '\n';
    return 0;
}
