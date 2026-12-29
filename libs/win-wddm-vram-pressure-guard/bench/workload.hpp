#pragma once

#include "wddm/guard.hpp"

#include <array>
#include <random>

namespace workload {

inline constexpr std::uint32_t traces = 6144;
inline constexpr std::size_t epochs = 256;
inline constexpr wddm::Residency initial{64, 768, true};
inline constexpr wddm::GuardConfig config{.min_dyn_slots = 8, .min_kv_pages = 256};

struct Trace {
    std::array<wddm::ReplayFrame, epochs> frames;
    std::array<std::uint32_t, epochs> incoming_pages;
};

// Stable seeds and integer draws keep the frame sequence portable.
inline Trace generate(std::uint32_t seed, bool abrupt = false) {
    std::minstd_rand rng(seed);
    Trace trace{};
    const auto fixed = (4096 + rng() % 513) * wddm::MiB;
    std::uint64_t dwm = 200;
    for (std::size_t i = 0; i < epochs; ++i) {
        // Quiet stretches allow recovery. Each burst includes a 1200 MiB peak.
        const auto phase = i % 32;
        std::uint64_t draw = 200 + rng() % 1001;
        if (phase < 8) {
            draw = 200 + rng() % 101;
        } else if (phase == 8) {
            draw = 200;
        } else if (phase == 9 || phase == 10) {
            draw = 1200;
        }
        dwm = !abrupt && draw > dwm + 768 ? dwm + 768 : draw;
        trace.frames[i] = {12800 * wddm::MiB, fixed, dwm * wddm::MiB};
        trace.incoming_pages[i] = 6 + static_cast<std::uint32_t>(rng() % 9);
    }
    return trace;
}

} // namespace workload
