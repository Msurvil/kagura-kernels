#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string_view>

namespace waterfall {

enum class Lane : std::uint8_t {
    GpuCompute, PcieH2D, CpuMoE, StorageRead, GraphLaunchOverhead, SyncTail
};
inline constexpr std::size_t lane_count = 6;
std::string_view lane_name(Lane lane);

enum class Resource : std::uint8_t { None, HBM, DDR5, PCIe, NVMe, Compute };

// Decimal GB/s and TFLOP/s. All five ceilings must be positive.
struct Hardware {
    double hbm_gb_s{};
    double ddr5_gb_s{};
    double pcie_gb_s{};
    double nvme_gb_s{};
    double tflops{};
};

struct Work {
    double hbm_bytes{};
    double ddr5_bytes{};
    double pcie_bytes{};
    double nvme_bytes{};
    double flops{};
};

struct Stage {
    Lane lane{};
    double ms{};
    Work work{};
};

using StageId = std::size_t;
inline constexpr std::size_t max_stages = 64;

// Only explicit edges impose ordering, including between stages on the same lane.
class Round {
public:
    explicit Round(Hardware peaks, double tokens = 1.0) noexcept
        : hardware(peaks), tokens_per_round(tokens) {}

    Hardware hardware;
    double tokens_per_round;

    StageId add(Stage stage, std::initializer_list<StageId> after = {});
    void add_edge(StageId from, StageId to);
    void remove_edge(StageId from, StageId to);
    std::size_t size() const noexcept { return count_; }
    Stage& stage(StageId id);
    const Stage& stage(StageId id) const;
    std::uint64_t predecessors(StageId id) const;

private:
    std::size_t count_{};
    std::array<Stage, max_stages> stages_{};
    std::array<std::uint64_t, max_stages> parents_{};
    void check_id(StageId id) const;
};

struct Roof {
    double ms{};
    Resource resource{Resource::None};
};

struct StageTiming {
    double start_ms{};
    double finish_ms{};
    double slack_ms{};
    Roof floor{};
    double sol_percent{};
    bool on_path{}; // One deterministic longest path. All critical stages have zero slack.
};

struct Metrics {
    double round_ms{};
    double tok_s{};
    double roof_ms{};
    double sol_percent{};
    Lane bottleneck{}; // Largest sum of stage durations on the selected path.
};

struct Timeline {
    Metrics metrics{};
    std::size_t count{};
    std::array<StageTiming, max_stages> stages{};
};

Roof roofline(const Hardware& hardware, const Work& work);
Timeline evaluate(const Round& round);

} // namespace waterfall
