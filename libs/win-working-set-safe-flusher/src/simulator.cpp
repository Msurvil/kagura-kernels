#include "wsf/simulator.hpp"

#include <array>
#include <bit>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

namespace wsf {

double ResidencyStats::tier2_hit_rate() const noexcept {
    return tier2_accesses ? static_cast<double>(tier2_hits) / static_cast<double>(tier2_accesses)
                          : 0.0;
}

std::uint64_t SimulationResult::faults_prevented() const noexcept {
    return global.soft_faults - targeted.soft_faults;
}

double SimulationResult::fault_reduction_percent() const noexcept {
    return global.soft_faults ? 100.0 * static_cast<double>(faults_prevented()) /
                                    static_cast<double>(global.soft_faults)
                              : 0.0;
}

namespace {
constexpr std::array classes{RegionClass::HotComputePool, RegionClass::Tier2ExpertPool,
                             RegionClass::ColdMappedFile, RegionClass::ScratchArena};

struct Model {
    ResidencyStats stats{};
    std::array<std::uint64_t, classes.size()> resident{};

    Model() { resident.fill(std::numeric_limits<std::uint64_t>::max()); }

    void evict(RegionClass kind) noexcept {
        auto& pages = resident[static_cast<std::size_t>(kind)];
        stats.pages_evicted += std::popcount(pages);
        pages = 0;
    }

    void reference(RegionClass kind, std::uint64_t mask) noexcept {
        auto& pages = resident[static_cast<std::size_t>(kind)];
        stats.soft_faults += std::popcount(mask & ~pages);
        if (kind == RegionClass::Tier2ExpertPool) {
            stats.tier2_accesses += std::popcount(mask);
            stats.tier2_hits += std::popcount(mask & pages);
        }
        pages |= mask;
    }

    static Result apply(void* context, Operation operation, RegionInfo region) noexcept {
        // Cooling is an aging hint. Model only explicit releases as evictions.
        if (operation == Operation::ReleaseFile || operation == Operation::DiscardScratch) {
            static_cast<Model*>(context)->evict(region.kind);
        }
        return {};
    }
};
} // namespace

SimulationResult simulate(std::span<const SimulationStep> trace, PolicyConfig config) {
    if (trace.size() > std::numeric_limits<std::uint64_t>::max() / 256) {
        throw std::length_error("simulation counters would overflow");
    }
    Model global;
    Model targeted;
    RegionRegistry registry(classes.size());
    TargetedFlusher flusher(registry, config, {&targeted, Model::apply});

    // One aligned token per region is sufficient for the in-memory backend.
    const auto page = page_size();
    std::vector<std::byte> storage((classes.size() + 1) * page);
    void* start = storage.data();
    auto space = storage.size();
    auto* base = static_cast<std::byte*>(std::align(page, classes.size() * page, start, space));
    std::array<RegionId, classes.size()> ids{};
    for (std::size_t i = 0; i < classes.size(); ++i) {
        ids[i] = registry.add(base + i * page, page, classes[i], 0).value();
    }

    std::uint64_t scans = 0;
    for (const auto& step : trace) {
        const auto report = flusher.poll(step.free_bytes, step.epoch);
        if (report.policy.decision == Decision::StaleEpoch) {
            throw std::invalid_argument("simulation epochs must be nondecreasing");
        }
        if (report.policy.decision == Decision::Scan) {
            ++scans;
            for (auto kind : classes) {
                global.evict(kind);
            }
        }
        const std::array masks{step.hot_pages, step.tier2_pages, step.file_pages, step.scratch_pages};
        for (std::size_t i = 0; i < classes.size(); ++i) {
            if (masks[i] != 0) {
                global.reference(classes[i], masks[i]);
                targeted.reference(classes[i], masks[i]);
                if (!registry.touch(ids[i], step.epoch)) {
                    throw std::logic_error("invalid simulated region access");
                }
            }
        }
    }
    return {global.stats, targeted.stats, scans};
}

} // namespace wsf
