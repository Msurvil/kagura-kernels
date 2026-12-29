#pragma once

#include "conf_depth/controller.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace workload {

inline constexpr std::array fixed_depths{2, 4, 6, 8};
inline constexpr std::uint32_t seed = 20260417;

struct Proposal {
    std::array<double, 4> top;
    bool accepted;
};

using Trace = std::array<Proposal, conf_depth::depth_limit>;

enum class Domain { code, math, prose };
inline constexpr std::array domains{Domain::code, Domain::math, Domain::prose};

class Generator {
public:
    explicit Generator(std::uint32_t initial) : state_(initial) {}

    Trace next(Domain domain) noexcept {
        // Confidence tends to persist within a block, with occasional changes
        // in difficulty. All policies see the same potential verification labels.
        int band = choose_band(domain);
        Trace trace{};
        for (auto& proposal : trace) {
            if (draw() < 0.04) {
                band = choose_band(domain);
            }
            const double u = draw();
            const double p = band == 0 ? 0.94 + 0.05 * u
                            : band == 1 ? 0.58 + 0.24 * u
                                        : 0.34 + 0.15 * u;
            const double rest = 1.0 - p;
            proposal.top = {p, 0.45 * rest, 0.20 * rest, 0.10 * rest};
            const double acceptance = domain == Domain::code ? 0.20 + 0.80 * p
                                    : domain == Domain::math ? p * p
                                                             : p * (0.55 + 0.45 * p);
            proposal.accepted = draw() < acceptance;
        }
        return trace;
    }

private:
    // Use the same sequence and conversion on every standard library.
    double draw() noexcept {
        state_ = state_ * 1664525u + 1013904223u;
        return static_cast<double>(state_) / 4294967296.0;
    }

    int choose_band(Domain domain) noexcept {
        const double u = draw();
        if (domain == Domain::code) {
            return u < 0.52 ? 0 : u < 0.80 ? 1 : 2;
        }
        if (domain == Domain::math) {
            return u < 0.32 ? 0 : u < 0.65 ? 1 : 2;
        }
        return u < 0.23 ? 0 : u < 0.60 ? 1 : 2;
    }

    std::uint32_t state_;
};

struct Throughput {
    std::uint64_t tokens = 0;
    std::uint64_t drafted = 0;
    double milliseconds = 0.0;

    void add(const Trace& trace, int depth, const conf_depth::Config& config) noexcept {
        ++tokens;  // Correction or bonus from the verifier.
        for (int i = 0; i < depth && trace[static_cast<std::size_t>(i)].accepted; ++i) {
            ++tokens;
        }
        drafted += static_cast<std::uint64_t>(depth);
        milliseconds += depth * config.draft_ms + config.verify_ms[static_cast<std::size_t>(depth - 1)];
    }

    [[nodiscard]] double tokens_per_second() const noexcept {
        return 1000.0 * static_cast<double>(tokens) / milliseconds;
    }
};

struct CalibrationError {
    // Sum prediction residuals within each equal-width bin.
    std::array<double, 10> residuals{};
    std::uint64_t count = 0;

    void record(double prediction, bool accepted) noexcept {
        const auto bin = std::min(static_cast<std::size_t>(prediction * 10), residuals.size() - 1);
        residuals[bin] += prediction - (accepted ? 1.0 : 0.0);
        ++count;
    }

    [[nodiscard]] double absolute_error() const noexcept {
        double error = 0;
        for (double residual : residuals) {
            error += std::abs(residual);
        }
        return error;
    }
};

struct Result {
    Throughput adaptive;
    std::array<Throughput, fixed_depths.size()> fixed{};
    double raw_ece = 0.0;
    double online_ece = 0.0;
    std::uint64_t observations = 0;
};

inline Result replay(int blocks_per_domain, std::uint32_t initial = seed) {
    Generator generator(initial);
    conf_depth::Controller controller;
    Result result;
    for (const auto domain : domains) {
        CalibrationError raw;
        CalibrationError online;
        for (int block = 0; block < blocks_per_domain; ++block) {
            const auto trace = generator.next(domain);
            controller.reset();
            std::array<double, conf_depth::depth_limit> predictions{};
            int depth = 0;
            for (const auto& proposal : trace) {
                const auto step = controller.step(proposal.top);
                if (!step) {
                    throw std::logic_error("invalid generated proposal");
                }
                depth = step->depth;
                predictions[static_cast<std::size_t>(depth - 1)] = step->alpha;
                if (step->stop()) {
                    break;
                }
            }
            result.adaptive.add(trace, depth, controller.config());
            for (std::size_t i = 0; i < fixed_depths.size(); ++i) {
                result.fixed[i].add(trace, fixed_depths[i], controller.config());
            }

            // Score the predictions made before feedback. Labels beyond the
            // first rejection are unavailable to the online learner.
            for (int t = 0; t < depth; ++t) {
                const auto i = static_cast<std::size_t>(t);
                const double p = trace[i].top[0];
                const bool accepted = trace[i].accepted;
                raw.record(p, accepted);
                online.record(predictions[i], accepted);
                controller.observe(p, accepted);
                if (!accepted) {
                    break;
                }
            }
        }
        // Accumulate absolute errors separately across distribution shifts.
        result.raw_ece += raw.absolute_error();
        result.online_ece += online.absolute_error();
        result.observations += raw.count;
    }
    result.raw_ece /= static_cast<double>(result.observations);
    result.online_ece /= static_cast<double>(result.observations);
    return result;
}

}  // namespace workload
