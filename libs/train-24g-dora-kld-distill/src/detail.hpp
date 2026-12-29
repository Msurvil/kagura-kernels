#pragma once

#include "dora/distill.hpp"
#include "dora/dora.hpp"

namespace dora::detail {

struct Kernels {
    void (*effective)(const Weights&, double*);
    void (*forward)(const Weights&, const double*, double*, double*);
    void (*backward)(const Weights&, const double*, const double*, Gradients, double*, NormGradient);
    Loss (*distill)(const Teacher&, std::span<const double>, double*, LossOptions, double);
};

const Kernels& portable();
#if defined(DORA_HAS_AVX2)
const Kernels& native_scalar();
const Kernels& vectorized();
#endif
const Kernels& select(Backend backend);

} // namespace dora::detail
