#include "mixed_router/simulator.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <numeric>
#include <ostream>
#include <stdexcept>

namespace mixed_router {
namespace {

constexpr double gib = 1073741824.0;

void require_nonnegative(double x) {
    if (x < 0 || !std::isfinite(x)) {
        throw std::invalid_argument("Expected a nonnegative finite value");
    }
}

void validate_model(const ReplayModel& model) {
    require_nonnegative(model.policy.sensitivity_boost);
    require_nonnegative(model.fixed_ms_per_layer);
    require_nonnegative(model.ram_lo_budget_gib);
    require_nonnegative(model.ddr5_gib_per_s);
    require_nonnegative(model.nvme_gib_per_s);
    if (!model.mxfp4_bytes || !model.iq2_xxs_bytes || !model.iq1_s_bytes ||
        model.ddr5_gib_per_s == 0 || model.nvme_gib_per_s == 0) {
        throw std::invalid_argument("Transfer rates and expert sizes must be positive");
    }
}

std::size_t capacity(double budget, std::uint64_t bytes, std::size_t limit) {
    require_nonnegative(budget);
    const double copies = budget * gib / static_cast<double>(bytes);
    return copies >= static_cast<double>(limit) ? limit : static_cast<std::size_t>(copies);
}

// Rankings are global across layers, computed just once for a grid. Growing
// VRAM promotes a prefix of the RAM ranking and opens up new RAM slots.
class Placement {
    std::size_t experts_;
    std::size_t words_;
    std::vector<std::size_t> order_;
    std::vector<std::uint64_t> vram_hi_, ram_hi_, ram_lo_, nvme_lo_;

    void add(std::vector<std::uint64_t>& map, std::size_t index) const {
        const auto id = index % experts_;
        map[index / experts_ * words_ + id / 64] |= std::uint64_t{1} << (id % 64);
    }

public:
    Placement(const Trace& trace, const ReplayModel& model)
        : experts_(trace.shape.experts), words_(1 + (experts_ - 1) / 64) {
        const auto layers = trace.shape.layers;
        if (experts_ > std::numeric_limits<std::size_t>::max() / layers) {
            throw std::length_error("Too many layer/expert pairs");
        }
        const auto pairs = experts_ * layers;
        order_.resize(pairs);
        std::iota(order_.begin(), order_.end(), std::size_t{0});
        vram_hi_.resize(words_ * layers);
        ram_hi_.resize(words_ * layers);
        ram_lo_.resize(words_ * layers);
        nvme_lo_.resize(words_ * layers);

        std::vector<std::size_t> frequency(pairs);
        std::vector<double> weighted_mass(pairs);
        const auto n = std::size_t{trace.shape.tokens} * trace.shape.top_k;
        for (std::size_t i = 0; i < trace.expert_ids.size(); ++i) {
            const auto layer = i / n % layers;
            const auto index = layer * experts_ + trace.expert_ids[i];
            ++frequency[index];
            weighted_mass[index] += double(trace.gate_weights[i]) * trace.layer_sensitivity[layer];
        }
        std::sort(order_.begin(), order_.end(), [&](auto a, auto b) {
            return frequency[a] != frequency[b] ? frequency[a] > frequency[b] : a < b;
        });
        const auto low = capacity(model.ram_lo_budget_gib, model.iq1_s_bytes, pairs);
        for (std::size_t i = 0; i < pairs; ++i) {
            add(i < low ? ram_lo_ : nvme_lo_, order_[i]);
        }
        std::sort(order_.begin(), order_.end(), [&](auto a, auto b) {
            return weighted_mass[a] != weighted_mass[b] ? weighted_mass[a] > weighted_mass[b]
                                                        : a < b;
        });
    }

    void set_high(double vram, double ram, const ReplayModel& model) {
        const auto nv = capacity(vram, model.mxfp4_bytes, order_.size());
        const auto nr = capacity(ram, model.iq2_xxs_bytes, order_.size() - nv);
        std::fill(vram_hi_.begin(), vram_hi_.end(), 0);
        std::fill(ram_hi_.begin(), ram_hi_.end(), 0);
        for (std::size_t i = 0; i < nv + nr; ++i) {
            add(i < nv ? vram_hi_ : ram_hi_, order_[i]);
        }
    }

    Residency layer(std::size_t index) const {
        const auto slice = [this, index](const auto& map) {
            return std::span{map}.subspan(index * words_, words_);
        };
        return {static_cast<std::uint32_t>(experts_), slice(vram_hi_), slice(ram_hi_),
                slice(ram_lo_), slice(nvme_lo_)};
    }
};

SimulationResult evaluate(const Trace& trace, const Placement& placement,
                          Configuration config, const ReplayModel& model) {
    require_nonnegative(config.tau_gate);
    auto policy = model.policy;
    policy.tau_gate = config.tau_gate;
    const auto s = trace.shape;
    const auto n = std::size_t{s.tokens} * s.top_k;
    std::vector<Decision> output(n);
    std::vector<std::uint32_t> scratch(n);
    double mass = 0, hi_mass = 0, baseline = 0, avoided = 0;
    double ddr = 0, nvme = 0;
    for (std::size_t round = 0; round < s.rounds; ++round) {
        for (std::size_t layer = 0; layer < s.layers; ++layer) {
            const auto view = trace.layer(round, layer);
            const auto routed = route_layer_precision(layer, view, trace.layer_sensitivity,
                                                      placement.layer(layer), policy, output, scratch);
            if (routed.status != RouteStatus::ok) {
                throw std::logic_error("Invalid replay placement or policy");
            }
            for (std::size_t i = 0; i < n; ++i) {
                const double weight = view.gate_weights[i];
                const double cost = weight * trace.layer_sensitivity[layer];
                mass += weight;
                baseline += cost;
                if (output[i].precision != PrecisionKind::IQ1_S) {
                    hi_mass += weight;
                    avoided += cost;
                }
                switch (output[i].location) {
                case TierLocation::VRAM_HI: break;
                case TierLocation::RAM_HI: ddr += static_cast<double>(model.iq2_xxs_bytes); break;
                case TierLocation::RAM_LO: ddr += static_cast<double>(model.iq1_s_bytes); break;
                case TierLocation::NVME_LO: nvme += static_cast<double>(model.iq1_s_bytes); break;
                }
            }
        }
    }
    ddr /= s.rounds;
    nvme /= s.rounds;
    const double ms = s.layers * model.fixed_ms_per_layer +
                      1000 * (ddr / gib / model.ddr5_gib_per_s + nvme / gib / model.nvme_gib_per_s);
    if (!std::isfinite(ms)) {
        throw std::overflow_error("Modeled latency exceeds numeric range");
    }
    return {config, mass == 0 ? 0 : hi_mass / mass, baseline == 0 ? 0 : avoided / baseline,
            ddr, nvme, ms};
}

template<class T>
void write_number(std::ostream& out, T value, char delimiter) {
    // Shortest round-trip spelling, independent of stream locale and flags.
    char buffer[64];
    const auto result = std::to_chars(buffer, buffer + sizeof(buffer) - 1, value);
    if (result.ec != std::errc{}) {
        throw std::runtime_error("Cannot format CSV value");
    }
    *result.ptr = delimiter;
    out.write(buffer, static_cast<std::streamsize>(result.ptr - buffer + 1));
}

} // namespace

SimulationResult replay(const Trace& trace, Configuration config, const ReplayModel& model) {
    trace.validate();
    validate_model(model);
    Placement placement(trace, model);
    placement.set_high(config.vram_hi_budget_gib, config.ram_hi_budget_gib, model);
    return evaluate(trace, placement, config, model);
}

std::vector<SimulationResult> sweep(
    const Trace& trace, std::span<const double> vram_hi_budgets_gib,
    std::span<const double> ram_hi_budgets_gib, std::span<const float> tau_gates,
    const ReplayModel& model) {
    trace.validate();
    validate_model(model);
    Placement placement(trace, model);
    std::vector<SimulationResult> rows;
    for (double vram : vram_hi_budgets_gib) {
        for (double ram : ram_hi_budgets_gib) {
            placement.set_high(vram, ram, model);
            for (float tau : tau_gates) {
                rows.push_back(evaluate(trace, placement, {vram, ram, tau}, model));
            }
        }
    }
    return rows;
}

bool dominates(const SimulationResult& a, const SimulationResult& b) noexcept {
    return a.hi_mass_coverage >= b.hi_mass_coverage && a.kld_reduction >= b.kld_reduction &&
           a.ddr5_bytes_per_round <= b.ddr5_bytes_per_round &&
           a.nvme_bytes_per_round <= b.nvme_bytes_per_round && a.ms_per_round <= b.ms_per_round &&
           (a.hi_mass_coverage > b.hi_mass_coverage || a.kld_reduction > b.kld_reduction ||
            a.ddr5_bytes_per_round < b.ddr5_bytes_per_round ||
            a.nvme_bytes_per_round < b.nvme_bytes_per_round || a.ms_per_round < b.ms_per_round);
}

std::vector<SimulationResult> pareto_frontier(std::span<const SimulationResult> results) {
    std::vector<SimulationResult> frontier;
    for (const auto& row : results) {
        if (std::none_of(results.begin(), results.end(),
                         [&row](const auto& other) { return dominates(other, row); })) {
            frontier.push_back(row);
        }
    }
    return frontier;
}

void write_csv(std::ostream& output, std::span<const SimulationResult> results) {
    output << "vram_hi_budget_gib,ram_hi_budget_gib,tau_gate,hi_mass_coverage,kld_reduction,"
              "ddr5_bytes_per_round,nvme_bytes_per_round,ms_per_round\n";
    for (const auto& row : results) {
        write_number(output, row.config.vram_hi_budget_gib, ',');
        write_number(output, row.config.ram_hi_budget_gib, ',');
        write_number(output, row.config.tau_gate, ',');
        write_number(output, row.hi_mass_coverage, ',');
        write_number(output, row.kld_reduction, ',');
        write_number(output, row.ddr5_bytes_per_round, ',');
        write_number(output, row.nvme_bytes_per_round, ',');
        write_number(output, row.ms_per_round, '\n');
    }
    if (!output) {
        throw std::runtime_error("Cannot write CSV");
    }
}

} // namespace mixed_router
