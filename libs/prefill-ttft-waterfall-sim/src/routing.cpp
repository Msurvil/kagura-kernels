#include "ttft/simulator.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ttft {
namespace {

void accumulate_expert(Activity& activity, const Model& model, std::uint32_t id,
                       double active, double singleton) {
    if (id < model.vram_experts) {
        activity.vram += active;
    } else {
        if (id < model.vram_experts + model.ram_experts) {
            activity.ram += active;
        } else {
            activity.nvme += active;
        }
        activity.nonresident_singletons += singleton;
    }
}

void validate_config(const Config& config) {
    const auto& m = config.model;
    if (m.layers == 0 || m.layers > max_layers || m.experts == 0 ||
        m.experts > max_experts || m.top_k == 0 || m.top_k > m.experts ||
        m.hidden == 0 || m.intermediate == 0 || m.expert_bytes == 0) {
        throw std::invalid_argument("invalid model dimensions");
    }
    if (m.vram_experts > m.experts || m.ram_experts > m.experts - m.vram_experts) {
        throw std::invalid_argument("expert residency exceeds layer capacity");
    }
    if (config.chunk_tokens == 0 || config.chunk_tokens > max_prompt ||
        !std::isfinite(config.zipf_exponent) || config.zipf_exponent < 0) {
        throw std::invalid_argument("invalid chunk size or Zipf exponent");
    }
    const auto& h = config.hardware;
    for (double rate : {h.nvme_gbps, h.ddr5_gbps, h.pcie_gbps, h.gpu_tflops, h.cpu_tflops}) {
        if (!std::isfinite(rate) || rate <= 0) {
            throw std::invalid_argument("hardware rates must be finite and positive");
        }
    }
}

} // namespace

Simulator::Simulator(Config config) : config_(config) {
    validate_config(config_);
    double total = 0;
    for (std::uint32_t id = 0; id < config_.model.experts; ++id) {
        const double weight = std::pow(1.0 + id, -config_.zipf_exponent);
        probabilities_[id] = weight;
        total += weight;
    }
    for (std::uint32_t id = 0; id < config_.model.experts; ++id) {
        probabilities_[id] /= total;
    }
}

Activity Simulator::expected_activity(std::uint32_t tokens) const {
    if (tokens == 0 || tokens > max_prompt) {
        throw std::invalid_argument("invalid token count for routing");
    }
    const auto& m = config_.model;
    const double draws = static_cast<double>(tokens) * m.top_k;
    Activity result;
    for (std::uint32_t id = 0; id < m.experts; ++id) {
        const double p = probabilities_[id];
        // P(X >= 1) and P(X = 1) for X binomial(draws, p). Preserve rare ranks
        // when 1 - p rounds to one, and avoid log(0) for a certain expert.
        double active = p;
        double singleton = p;
        if (draws > 1) {
            if (p == 1) {
                singleton = 0;
            } else {
                const double log_miss = std::log1p(-p);
                active = -std::expm1(draws * log_miss);
                singleton = draws * p * std::exp((draws - 1) * log_miss);
            }
        }
        accumulate_expert(result, m, id, active, std::min(singleton, active));
    }
    if (draws == 1) {
        // Summing tiers and summing individual ranks can differ by a few ulps.
        // A single assignment must never trigger a phantom H2D dependency.
        result.nonresident_singletons = result.ram + result.nvme;
    }
    return result;
}

Activity Simulator::replay_activity(std::span<const ExpertId> routes) const {
    const auto& m = config_.model;
    if (routes.empty() || routes.size() % m.top_k != 0 ||
        routes.size() / m.top_k > max_prompt) {
        throw std::invalid_argument("trace must contain complete token routes");
    }
    std::array<std::uint32_t, max_experts> counts{};
    for (ExpertId id : routes) {
        if (id >= m.experts) {
            throw std::invalid_argument("expert ID out of range");
        }
        ++counts[id];
    }
    Activity result;
    for (std::uint32_t id = 0; id < m.experts; ++id) {
        if (counts[id] != 0) {
            accumulate_expert(result, m, id, 1.0, counts[id] == 1 ? 1.0 : 0.0);
        }
    }
    return result;
}

} // namespace ttft
