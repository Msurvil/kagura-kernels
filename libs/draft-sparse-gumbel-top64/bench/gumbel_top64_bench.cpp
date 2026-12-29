#include "draft_sparse_gumbel_top64/gumbel_top64.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace draft_sparse_gumbel_top64;
using clock_type = std::chrono::steady_clock;

int main() {
    constexpr std::size_t vocab_size = 131072;
    constexpr std::size_t iterations = 2000;
    std::vector<float> probabilities(vocab_size);
    double total = 0.0;
    for (std::size_t i = 0; i < vocab_size; ++i) {
        probabilities[i] = static_cast<float>(1.0 / (1.0 + static_cast<double>(i % 1000U)));
        total += probabilities[i];
    }
    for (float& probability : probabilities) {
        probability = static_cast<float>(probability / total);
    }
    const auto packet_model = make_probability_packet(probabilities, 1.0F, 0x1234ULL);
    const auto packet_bytes = encode_packet(packet_model);
    volatile std::uint32_t sink = 0;
    const auto sample_start = clock_type::now();
    for (std::size_t i = 0; i < iterations; ++i) {
        sink ^= sample_gumbel_max(probabilities, 0xabc00000ULL + i);
    }
    const auto sample_end = clock_type::now();
    const auto encode_start = clock_type::now();
    std::size_t encoded_bytes = 0;
    for (std::size_t i = 0; i < iterations; ++i) {
        encoded_bytes += encode_packet(packet_model).size();
    }
    const auto encode_end = clock_type::now();
    const auto decode_start = clock_type::now();
    for (std::size_t i = 0; i < iterations; ++i) {
        const auto decoded = decode_packet(packet_bytes);
        sink ^= decoded.entries[0].vocab_id;
    }
    const auto decode_end = clock_type::now();
    const double sample_seconds = std::chrono::duration<double>(sample_end - sample_start).count();
    const double encode_seconds = std::chrono::duration<double>(encode_end - encode_start).count();
    const double decode_seconds = std::chrono::duration<double>(decode_end - decode_start).count();
    const double packet_bytes_per_token = static_cast<double>(packet_bytes.size());
    const double dense_bytes = static_cast<double>(vocab_size * sizeof(float));
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "avx2_available=" << (avx2_available() ? "true" : "false") << '\n';
    std::cout << "sampling_samples_per_sec=" << iterations / sample_seconds
              << " sampling_us_per_token=" << sample_seconds * 1.0e6 / iterations << '\n';
    std::cout << "encode_packets_per_sec=" << iterations / encode_seconds
              << " encode_us_per_token=" << encode_seconds * 1.0e6 / iterations << '\n';
    std::cout << "decode_packets_per_sec=" << iterations / decode_seconds
              << " decode_us_per_token=" << decode_seconds * 1.0e6 / iterations << '\n';
    std::cout << "packet_bytes=" << packet_bytes.size()
              << " bandwidth_reduction_ratio=" << dense_bytes / packet_bytes_per_token << '\n';
    std::cerr << "benchmark_sink=" << sink << " encoded_bytes=" << encoded_bytes << '\n';
    return sink == 0xFFFFFFFFU ? 1 : 0;
}
