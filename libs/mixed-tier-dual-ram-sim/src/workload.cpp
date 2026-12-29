#include <dualram/workload.hpp>
#include "detail.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>

namespace dualram {
namespace {

void validate_exponent(double exponent) {
    if (!std::isfinite(exponent) || exponent < 0)
        throw std::invalid_argument("require a finite nonnegative exponent");
}

} // namespace

std::vector<double> zipf_weights(std::uint32_t num_experts, double exponent) {
    if (!num_experts) throw std::invalid_argument("require at least one expert");
    validate_exponent(exponent);
    std::vector<double> weights(num_experts);
    for (std::size_t i = 0; i < weights.size(); ++i)
        weights[i] = std::pow(static_cast<double>(i + 1), -exponent);
    return weights;
}

namespace {

// Each leaf has at most 32 bits of mass, so the sum of all leaves fits in 64.
class Sampler {
public:
    explicit Sampler(std::span<const double> weights) {
        std::uint64_t width = 1;
        while (width < weights.size()) width *= 2;
        tree_.resize(detail::length(width * 2));
        base_ = tree_.size() / 2;
        for (std::size_t i = 0; i < weights.size(); ++i) {
            constexpr double scale = std::numeric_limits<std::uint32_t>::max();
            const auto mass = static_cast<std::uint64_t>(weights[i] * scale + 0.5);
            tree_[base_ + i] = std::max<std::uint64_t>(1, mass);
        }
        for (auto i = base_ - 1; i != 0; --i)
            tree_[i] = tree_[2 * i] + tree_[2 * i + 1];
    }

    // Temporarily remove selected ranks so even top_k == num_experts terminates.
    void draw(SplitMix64& rng, std::span<std::uint32_t> ranks) {
        saved_.clear();
        for (auto& rank : ranks) {
            const auto bound = tree_[1];
            const auto limit = std::numeric_limits<std::uint64_t>::max()
                             - std::numeric_limits<std::uint64_t>::max() % bound;
            auto sample = rng.next();
            while (sample >= limit) sample = rng.next();
            sample %= bound;
            std::size_t i = 1;
            while (i < base_) {
                i *= 2;
                if (sample >= tree_[i]) {
                    sample -= tree_[i];
                    ++i;
                }
            }
            rank = static_cast<std::uint32_t>(i - base_);
            saved_.push_back(tree_[i]);
            set(i, 0);
        }
        for (std::size_t i = 0; i < ranks.size(); ++i) set(base_ + ranks[i], saved_[i]);
    }

private:
    void set(std::size_t leaf, std::uint64_t value) {
        tree_[leaf] = value;
        for (auto i = leaf / 2; i; i /= 2)
            tree_[i] = tree_[2 * i] + tree_[2 * i + 1];
    }

    std::size_t base_;
    std::vector<std::uint64_t> tree_;
    std::vector<std::uint64_t> saved_;
};

} // namespace

std::vector<Request> generate(Topology topology, Workload workload) {
    const auto stride = topology.requests_per_round();
    validate_exponent(workload.exponent);
    const auto size = detail::length(detail::product(workload.rounds, stride));
    const bool bursty = workload.pattern == Pattern::Bursty;
    const bool drift = workload.pattern == Pattern::Drifting;
    if (!drift && !bursty && workload.pattern != Pattern::Zipf)
        throw std::invalid_argument("unknown pattern");
    if (drift && !workload.shift_every)
        throw std::invalid_argument("shift interval cannot be zero");
    std::size_t period = 1;
    if (bursty) {
        if (!workload.prefill_rounds || !workload.decode_rounds)
            throw std::invalid_argument("both burst phases must be nonempty");
        period = detail::length(detail::sum(workload.prefill_rounds, workload.decode_rounds));
    }

    if (!size) return {};
    std::vector<Request> trace;
    trace.reserve(size);
    const auto n = topology.num_experts;
    SplitMix64 rng(workload.seed);
    Sampler zipf(zipf_weights(n, workload.exponent));
    std::optional<Sampler> uniform;
    if (bursty) uniform.emplace(zipf_weights(n, 0));
    std::vector<std::uint32_t> ranks(topology.top_k);
    for (std::size_t round = 0; round < workload.rounds; ++round) {
        const auto topic = drift ? round / workload.shift_every : (bursty ? round / period : 0);
        const auto offset = static_cast<std::uint64_t>(topic % n) * workload.shift_by % n;
        const auto phase = round % period;
        const bool prefill = bursty && phase < workload.prefill_rounds;
        for (std::uint32_t layer = 0; layer < topology.num_layers; ++layer) {
            if (bursty && phase > workload.prefill_rounds && (rng.next() & 3) != 0) {
                // Reuse this layer's whole previous top-k group on most decode steps.
                for (std::uint32_t k = 0; k < topology.top_k; ++k) {
                    const Request previous = trace[trace.size() - stride];
                    trace.push_back(previous);
                }
                continue;
            }
            (prefill ? *uniform : zipf).draw(rng, ranks);
            for (auto rank : ranks)
                trace.push_back({layer, static_cast<std::uint32_t>((rank + offset) % n)});
        }
    }
    return trace;
}

} // namespace dualram
