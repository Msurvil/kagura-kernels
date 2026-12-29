#include "draft_accept/tuner.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <span>
#include <vector>

namespace {

constexpr std::size_t phase_rounds = 256;
constexpr std::size_t cycles = 128;
constexpr std::array regimes{0.85, 0.55, 0.15};
constexpr unsigned seed = 13579;

struct Frame {
    draft_accept::AcceptanceProfile rates;
    double draft_scale;
    double verify_scale;
    std::size_t accepted;
};

struct Observation {
    draft_accept::RoundTiming timing;
    draft_accept::AcceptanceProfile rates;
};

struct Totals {
    std::size_t tokens = 0;
    std::size_t switches = 0;
    double ms = 0.0;
};

std::vector<Frame> make_trace() {
    std::mt19937 engine(seed);
    const auto uniform = [&] { return static_cast<double>(engine()) / 4294967296.0; };
    std::vector<Frame> trace(phase_rounds * regimes.size() * cycles);
    for (std::size_t i = 0; i < trace.size(); ++i) {
        const double alpha = regimes[(i / phase_rounds) % regimes.size()];
        auto& frame = trace[i];
        // One shared prefix realization for every policy. Independent estimates
        // model batched telemetry available even when this stream bypasses.
        frame.accepted = 0;
        while (frame.accepted < draft_accept::max_positions && uniform() < alpha) {
            ++frame.accepted;
        }
        for (double& rate : frame.rates) {
            rate = alpha + 0.06 * (uniform() - 0.5);
        }
        frame.draft_scale = 0.98 + 0.04 * uniform();
        frame.verify_scale = 0.98 + 0.04 * uniform();
    }
    return trace;
}

draft_accept::RoundTiming simulate(const Frame& frame, std::size_t width,
                                   const draft_accept::TrackerConfig& model, Totals& totals) {
    const double draft = static_cast<double>(width - 1) * model.draft_ms_per_token *
                         frame.draft_scale;
    const double verify = model.verify_ms[width - 1] * frame.verify_scale;
    totals.tokens += 1 + std::min(frame.accepted, width - 1);
    totals.ms += draft + verify;
    return {width, draft, verify};
}

void update(draft_accept::AdaptiveWidthTuner& tuner, const Observation& observation) {
    if (!tuner.observe(observation.timing, observation.rates)) {
        std::abort();
    }
}

double latency_ns(std::span<const Observation> observations,
                  const draft_accept::TunerConfig& config, std::size_t checksum) {
    std::array<double, 9> samples{};
    for (auto& ns : samples) {
        draft_accept::AdaptiveWidthTuner tuner(config);
        std::size_t sum = 0;
        const auto start = std::chrono::steady_clock::now();
        for (const auto& observation : observations) {
            ::update(tuner, observation);
            sum += tuner.width();
        }
        const auto end = std::chrono::steady_clock::now();
        if (sum != checksum) {
            std::abort();
        }
        ns = std::chrono::duration<double, std::nano>(end - start).count() /
             static_cast<double>(observations.size());
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

double tokens_per_second(const Totals& totals) {
    return 1000.0 * static_cast<double>(totals.tokens) / totals.ms;
}

}  // namespace

int main() {
    draft_accept::TunerConfig config;
    config.tracker.draft_ms_per_token = 0.08;
    config.tracker.verify_ms = {1.00, 1.18, 1.18, 1.30, 1.30, 1.42, 1.42, 1.42,
                                1.66, 1.66, 1.66, 1.66, 1.90, 1.90, 1.90, 1.90};
    const auto trace = ::make_trace();
    std::vector<Observation> observations;
    observations.reserve(trace.size());
    draft_accept::AdaptiveWidthTuner tuner(config);
    Totals adaptive;
    std::size_t checksum = 0;
    for (const auto& frame : trace) {
        const auto width = tuner.width();
        const auto timing = ::simulate(frame, width, config.tracker, adaptive);
        observations.push_back({timing, frame.rates});
        ::update(tuner, observations.back());
        adaptive.switches += tuner.width() != width;
        checksum += tuner.width();
    }
    const double ns = ::latency_ns(observations, config, checksum);
    adaptive.ms += ns * static_cast<double>(trace.size()) / 1e6;
    const double rate = ::tokens_per_second(adaptive);
    std::printf("seed=%u, rounds=%zu, rounds/phase=%zu, adaptive switches=%zu\n",
                seed, trace.size(), phase_rounds, adaptive.switches);
    std::printf("Tuning latency (9-pass median): %.2f ns/round\n", ns);
    std::printf("Simulated end-to-end throughput including adaptive tuning time\n");
    std::printf("policy        tokens      tok/s   adaptive gain\n");
    std::printf("adaptive   %9zu   %8.2f\n", adaptive.tokens, rate);
    for (const std::size_t width : {1u, 3u, 5u, 8u}) {
        Totals fixed;
        for (const auto& frame : trace) {
            ::simulate(frame, width, config.tracker, fixed);
        }
        const double baseline = ::tokens_per_second(fixed);
        std::printf("fixed M=%zu  %9zu   %8.2f   %+.2f%%\n",
                    width, fixed.tokens, baseline, 100.0 * (rate / baseline - 1.0));
    }
}
