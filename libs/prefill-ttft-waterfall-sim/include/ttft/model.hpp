#pragma once

#include <array>
#include <cstdint>

namespace ttft {

inline constexpr std::uint32_t max_prompt = 65'536;
inline constexpr std::uint32_t max_layers = 1'024;
inline constexpr std::uint32_t max_experts = 1'024;
inline constexpr std::uint32_t ring_slots = 4;
inline constexpr std::array<std::uint32_t, 7> prompt_sweep{
    58, 86, 256, 1'024, 4'096, 16'384, 65'536};
using ExpertId = std::uint16_t;

enum class Architecture { naive, ring, stacked };

struct Model {
    std::uint32_t layers = 32;
    std::uint32_t experts = 128;
    std::uint32_t top_k = 2;
    std::uint32_t hidden = 4'096;
    std::uint32_t intermediate = 4'096;
    std::uint64_t expert_bytes = 24ULL * 1'024 * 1'024;
    // Expert IDs in each layer are ranked from hottest to coldest.
    std::uint32_t vram_experts = 16;
    std::uint32_t ram_experts = 88;
};

// Decimal GB/s and TFLOP/s.
struct Hardware {
    double nvme_gbps = 7.0;
    double ddr5_gbps = 90.0;
    double pcie_gbps = 24.0;
    double gpu_tflops = 80.0;
    double cpu_tflops = 1.5;
};

struct Config {
    Model model{};
    Hardware hardware{};
    std::uint32_t chunk_tokens = 512;
    double zipf_exponent = 1.1; // Zero selects uniform routing.
    bool cpu_singletons = true;
};

struct Request {
    std::uint32_t prompt_tokens;
    // Stacked only. Keep the prefix in KV, then discard the next skip_tokens.
    std::uint32_t prefix_tokens = 0;
    std::uint32_t skip_tokens = 0;
};

// Expected counts can be fractional. Singletons are a subset of RAM + NVMe.
struct Activity {
    double vram = 0;
    double ram = 0;
    double nvme = 0;
    double nonresident_singletons = 0;

    [[nodiscard]] double unique() const noexcept { return vram + ram + nvme; }
};

struct Work {
    Activity active{};
    double assignments = 0;
    double cpu_experts = 0;
    double nvme_bytes = 0;
    double ddr5_bytes = 0;
    double h2d_bytes = 0;
    double cpu_bytes = 0;
    double attention_flops = 0;
    double moe_flops = 0;
    double gpu_flops = 0;
    double cpu_flops = 0;
};

// Total busy time on each resource, including work hidden by overlap.
struct Demand {
    double nvme = 0;
    double ddr5 = 0;
    double pcie = 0;
    double gpu = 0;
    double cpu = 0;
};

struct Breakdown {
    double nvme = 0;
    double pcie = 0;
    double gpu = 0;
    double cpu = 0;
};

// Optional per-chunk observations. All timestamps share the request time origin.
// An absent H2D transfer or CPU branch has an end timestamp of zero.
struct Step {
    std::uint32_t layer = 0;
    std::uint32_t first_token = 0; // Original prompt index, before pruning.
    std::uint32_t context_tokens = 0;
    std::uint32_t tokens = 0;
    Work work{};
    double nvme_start_ms = 0;
    double nvme_end_ms = 0;
    double ddr5_end_ms = 0;
    double h2d_end_ms = 0;
    double attention_end_ms = 0;
    double gpu_end_ms = 0;
    double cpu_end_ms = 0;
    double done_ms = 0;
};

struct Result {
    Architecture architecture{};
    Hardware hardware{};
    std::uint32_t prompt_tokens = 0;
    std::uint32_t executed_tokens = 0;
    std::uint32_t steps = 0;
    Work work{};
    Demand demand_ms{};
    Breakdown critical_ms{};
    Breakdown bottleneck_pct{};
    double ttft_ms = 0;
    double tokens_per_second = 0;
    double sol_ms = 0;
    double sol_pct = 0;
};

} // namespace ttft
