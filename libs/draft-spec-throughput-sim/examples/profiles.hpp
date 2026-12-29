#pragma once

#include "spec_sim/report.hpp"

#include <array>

namespace examples {

inline constexpr std::uint64_t mib = 1024 * 1024;
inline constexpr spec_sim::Memory memory{
    24 * 1024 * mib, 18 * 1024 * mib, 512 * mib, 128 * mib, 256 * mib, 12
};

inline constexpr std::array regimes{
    spec_sim::Regime{"low",    {0.44, 0.28, 0.39, 0.19, 0.17, 0.10, 0.09, 0.05}},
    spec_sim::Regime{"mixed",  {0.81, 0.66, 0.75, 0.54, 0.42, 0.50, 0.33, 0.28}},
    spec_sim::Regime{"high",   {0.96, 0.92, 0.88, 0.91, 0.82, 0.75, 0.77, 0.71}}
};

// Synthetic microsecond profiles. The spans returned by view() borrow these arrays.
struct Profile {
    std::array<spec_sim::VerifyLatency, 32> verify{};
    std::array<spec_sim::DraftLatency, 21> draft{};

    Profile(unsigned knee = 10, double slope = 100.0, double eviction = 9.0,
            double draft_scale = 1.0) {
        for (unsigned i = 0; i < verify.size(); ++i) {
            const double excess = i + 1 > knee ? i + 1 - knee : 0;
            verify[i] = {1100.0 + slope * excess, eviction * (1.0 + 0.04 * excess)};
        }
        for (unsigned s = 0; s < draft.size(); ++s) {
            const double step = draft_scale * (24.0 + 230.0 / (1.0 + 0.55 * s));
            draft[s] = {step, step * 0.14};
        }
    }

    [[nodiscard]] spec_sim::Hardware view() const & {
        return {memory, verify, draft};
    }
    spec_sim::Hardware view() const && = delete;
};

} // namespace examples
