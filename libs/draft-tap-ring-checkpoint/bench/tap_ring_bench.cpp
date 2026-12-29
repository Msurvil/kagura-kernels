#include "draft_tap_ring/tap_ring.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>

int main() {
    constexpr std::size_t hidden_dim = 5120;
    constexpr std::size_t num_taps = 4;
    constexpr std::size_t capacity = 64;
    constexpr std::size_t iterations = 2000;
    draft_tap::TapRingCheckpoint ring(capacity, num_taps, hidden_dim, 256U * 1024U * 1024U);
    std::vector<draft_tap::quantized_word> frame(ring.frame_width());
    for (std::size_t i = 0; i < frame.size(); ++i) frame[i] = static_cast<std::uint16_t>(i * 13U + 7U);

    for (std::size_t i = 0; i < capacity; ++i) ring.push(frame);
    const auto push_begin = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < iterations; ++i) ring.push(frame);
    const auto push_end = std::chrono::steady_clock::now();
    const auto rewind_begin = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < iterations; ++i) {
        ring.rewind(1);
        ring.push(frame);
    }
    const auto rewind_end = std::chrono::steady_clock::now();

    const auto save_begin = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < 32; ++i) {
        frame[0] = static_cast<std::uint16_t>(i);
        ring.push(frame);
        ring.create_checkpoint(1000 + i);
    }
    const auto save_end = std::chrono::steady_clock::now();
    const auto restore_begin = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < 32; ++i) ring.restore_checkpoint(1000 + i);
    const auto restore_end = std::chrono::steady_clock::now();

    const double push_ns = std::chrono::duration<double, std::nano>(push_end - push_begin).count() / iterations;
    const double rewind_ns = std::chrono::duration<double, std::nano>(rewind_end - rewind_begin).count() / iterations;
    const double bytes = static_cast<double>(frame.size() * sizeof(draft_tap::quantized_word));
    const double save_seconds = std::chrono::duration<double>(save_end - save_begin).count();
    const double restore_seconds = std::chrono::duration<double>(restore_end - restore_begin).count();
    const double save_mb_s = (bytes * 32.0) / save_seconds / (1024.0 * 1024.0);
    const double restore_mb_s = (bytes * 32.0) / restore_seconds / (1024.0 * 1024.0);

    std::cout << std::fixed << std::setprecision(2)
              << "D=" << hidden_dim << " num_taps=" << num_taps << '\n'
              << "push_ns=" << push_ns << '\n'
              << "rewind_push_ns=" << rewind_ns << '\n'
              << "checkpoint_save_MBps=" << save_mb_s << '\n'
              << "checkpoint_restore_MBps=" << restore_mb_s << '\n';
    return 0;
}
