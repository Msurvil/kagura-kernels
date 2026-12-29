// SPDX-License-Identifier: MIT
#pragma once

#include "kld/store.hpp"

namespace kld::detail {

void check_temperature(double temperature);

struct Stats {
    double mass;
    double sum_shifted;
};

// All reductions use the same four lanes and final order on both backends.
struct Kernels {
    double (*maximum)(const float*, std::size_t);
    Stats (*weights)(const float*, double*, std::size_t, double, double);
    void (*gradient)(double*, const double*, std::size_t, double, double, double);
};

extern const Kernels scalar;
#ifdef KLD_HAS_AVX2
extern const Kernels avx2;
#endif

const Kernels& automatic() noexcept;
Distribution target(const Record& teacher, std::uint32_t vocab, double temperature,
                    bool buckets, const Kernels& kernel);

} // namespace kld::detail
