#pragma once

#include <qmse/search.hpp>

namespace qmse::detail {

struct Sums {
    double error;
    double dot;
    double norm_q;
};

struct Group;
using Kernel = Sums (*)(const Group&, const Quantizer&) noexcept;

struct Group {
    std::span<const float> values;
    std::span<const float> importance;
    double minimum;
    double maximum;
    double weight;
    double norm_x;
    Kernel kernel;
    Backend backend;
};

Status prepare(Group& group, std::span<const float> values,
               std::span<const float> importance, const Options& options) noexcept;
Trial score(const Group& group, const Options& options, double ratio) noexcept;

#ifdef QMSE_HAS_AVX2
Sums avx2_sums(const Group& group, const Quantizer& quantizer) noexcept;
#endif

} // namespace qmse::detail
