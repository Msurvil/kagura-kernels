#pragma once

#include <array>
#include <cstddef>
#include <span>

namespace fpverify {

using Values = std::span<const float>;
enum class Backend { Auto, Scalar, AVX2 };

bool avx2_available() noexcept;
Backend resolve_backend(Backend backend);

struct VectorMetrics {
    double cosine;
    double rmse;
    double max_abs;
};

struct Ranking {
    std::array<std::size_t, 5> indices{};
    double margin{};  // Winner minus runner-up, or zero for a singleton.
};

struct LogitMetrics {
    double kl;
    double js;
    Ranking p;
    Ranking q;
    std::size_t k;
    std::size_t common;
    bool top1_match() const { return p.indices[0] == q.indices[0]; }
    double top5_overlap() const { return static_cast<double>(common) / static_cast<double>(k); }
};

// Inputs must be finite, non-empty and of equal size. Ties favor the lowest index.
VectorMetrics vector_metrics(Values p, Values q, Backend backend = Backend::Auto);
LogitMetrics logit_metrics(Values p, Values q, Backend backend = Backend::Auto);

} // namespace fpverify
