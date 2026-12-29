#pragma once

#include <cstddef>
#include <span>

namespace ppl_gate {

enum class Backend { automatic, scalar, avx2 };

bool avx2_available() noexcept;

struct SampleMetrics {
    double reference_nll;
    double candidate_nll;
    double reference_ppl;
    double candidate_ppl;
    double delta_ppl;
    double full_kl;
    double top64_kl;
    double jsd;
    bool top1_flip;
    double top5_overlap;
    bool top5_flip;  // Any change in set membership
};

// Both inputs describe one position with the same token ordering.
// The target is the ground-truth token id. All divergences use natural logs.
[[nodiscard]] SampleMetrics evaluate(std::span<const float> reference,
                                     std::span<const float> candidate,
                                     std::size_t target,
                                     Backend backend = Backend::automatic);

}  // namespace ppl_gate
