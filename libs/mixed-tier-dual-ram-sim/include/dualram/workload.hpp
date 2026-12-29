#pragma once

#include <dualram/router.hpp>

#include <vector>

namespace dualram {

class SplitMix64 {
public:
    explicit constexpr SplitMix64(std::uint64_t seed) noexcept : state_(seed) {}
    constexpr std::uint64_t next() noexcept {
        auto z = (state_ += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
private:
    std::uint64_t state_;
};

enum class Pattern { Zipf, Drifting, Bursty };

struct Workload {
    Pattern pattern = Pattern::Zipf;
    std::size_t rounds = 1000;
    std::uint64_t seed = 42;
    double exponent = 1.1;
    std::size_t shift_every = 64;
    std::uint32_t shift_by = 17;
    std::size_t prefill_rounds = 8;
    std::size_t decode_rounds = 32;
};

[[nodiscard]] std::vector<double> zipf_weights(std::uint32_t num_experts, double exponent);
[[nodiscard]] std::vector<Request> generate(Topology topology, Workload workload = {});

} // namespace dualram
