#pragma once

#include <dualram/router.hpp>

#include <optional>
#include <string>
#include <vector>

namespace dualram {

// Decimal GB/s. Transfer times are added in series.
struct Bandwidth {
    double vram = 900;
    double ram = 80;
    double pcie = 32;
    double nvme = 7;
};

struct Observed {
    Counters counters;
    std::uint64_t cold_bytes;
};

struct Row {
    HostSplit split{};
    std::uint64_t host_bytes{};
    std::array<double, tier_count> rates{};
    double mid_coverage{};
    double cold_bytes{}; // Expected total for analysis, measured total for replay.
    double round_ms{};
    std::optional<Observed> observed;
};

// Uniform layouts. The sweep replaces the prototype's host slot counts.
class Sweep {
public:
    Sweep(Model model, LayerConfig prototype, Bandwidth bandwidth = {});
    [[nodiscard]] std::vector<HostSplit> splits() const;

    // Frozen rank placement. Weights are per-expert marginal request masses.
    [[nodiscard]] std::vector<Row> analyze(std::span<const HostSplit> candidates,
                                           std::span<const double> weights,
                                           std::size_t rounds = 1) const;

    // Each candidate receives the same trace and starts from empty caches.
    [[nodiscard]] std::vector<Row> simulate(std::span<const HostSplit> candidates,
                                            std::span<const Request> trace,
                                            std::size_t warmup_requests = 0) const;

private:
    void finish(Row& row) const;
    Model model_;
    LayerConfig prototype_;
    Bandwidth bandwidth_;
};

enum class Format { CSV, Markdown };

[[nodiscard]] bool dominates(const Row& a, const Row& b) noexcept;
[[nodiscard]] std::string format_table(std::span<const Row> rows, Format format,
                                       bool pareto_only = true);

} // namespace dualram
