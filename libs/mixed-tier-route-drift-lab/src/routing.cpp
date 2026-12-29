#include "route_drift/routing.hpp"
#include "kernels.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#if defined(ROUTE_DRIFT_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace route_drift {
namespace {

bool detect_avx2() noexcept {
#if !defined(ROUTE_DRIFT_HAS_AVX2)
    return false;
#elif defined(_MSC_VER)
    int cpu[4]{};
    __cpuid(cpu, 0);
    if (cpu[0] < 7) {
        return false;
    }
    __cpuidex(cpu, 1, 0);
    constexpr int avx_osxsave = (1 << 28) | (1 << 27);
    if ((cpu[2] & avx_osxsave) != avx_osxsave || (_xgetbv(0) & 6) != 6) {
        return false;
    }
    __cpuidex(cpu, 7, 0);
    return (cpu[1] & (1 << 5)) != 0;
#else
    return __builtin_cpu_supports("avx2");
#endif
}

bool select_scalar(std::span<const float> row, std::size_t limit,
                   detail::Candidates& result) noexcept {
    for (std::size_t i = 0; i < row.size(); ++i) {
        if (!std::isfinite(row[i])) {
            return false;
        }
        result.consider(row[i], static_cast<Expert>(i), limit);
    }
    return true;
}

void match_scalar(std::span<const Expert> a, std::span<const Expert> b,
                  detail::Matches& result) noexcept {
    for (std::size_t i = 0; i < a.size(); ++i) {
        result[i] = 0;
        for (std::size_t j = 0; j < b.size(); ++j) {
            if (a[i] == b[j]) {
                result[i] = std::uint32_t{1} << j;
                break;
            }
        }
    }
}

template<class Emit>
void visit_rows(std::span<const float> logits, std::size_t experts, std::size_t k,
                std::size_t rows, Backend backend, Emit emit) {
    if (k == 0 || k > max_k || experts <= k || experts > std::numeric_limits<Expert>::max()
        || logits.size() % experts != 0 || logits.size() / experts != rows) {
        throw std::invalid_argument("expected one row of more than K logits per output (K=1..32)");
    }

    detail::Select select = select_scalar;
    backend = resolve_backend(backend);
#ifdef ROUTE_DRIFT_HAS_AVX2
    if (backend == Backend::avx2) {
        select = detail::select_avx2;
    }
#endif
    for (std::size_t row = 0; row < rows; ++row) {
        detail::Candidates winners;
        if (!select(logits.subspan(row * experts, experts), k + 1, winners)) {
            throw std::invalid_argument("logits must be finite");
        }
        const double margin = static_cast<double>(winners.scores[k - 1]) - winners.scores[k];
        emit(row, winners, margin);
    }
}

} // namespace

bool avx2_available() noexcept {
    static const bool available = detect_avx2();
    return available;
}

Backend resolve_backend(Backend requested) {
    switch (requested) {
    case Backend::automatic:
        return avx2_available() ? Backend::avx2 : Backend::scalar;
    case Backend::scalar:
        return Backend::scalar;
    case Backend::avx2:
        if (avx2_available()) {
            return Backend::avx2;
        }
        throw std::invalid_argument("AVX2 is unavailable on this build or CPU");
    }
    throw std::invalid_argument("unknown backend");
}

Route::Route(std::span<const Expert> ids, std::span<const double> masses, double margin)
    : count_(ids.size()), margin_(margin) {
    if (count_ == 0 || count_ > max_k || masses.size() != count_
        || !std::isfinite(margin) || margin < 0.0) {
        throw std::invalid_argument("invalid route size or margin");
    }

    double scale = 0.0;
    for (std::size_t i = 0; i < count_; ++i) {
        if (!std::isfinite(masses[i]) || masses[i] < 0.0) {
            throw std::invalid_argument("gate masses must be finite and nonnegative");
        }
        for (std::size_t j = 0; j < i; ++j) {
            if (ids[i] == ids[j]) {
                throw std::invalid_argument("duplicate expert ID");
            }
        }
        ids_[i] = ids[i];
        scale = std::max(scale, masses[i]);
    }
    if (scale == 0.0) {
        throw std::invalid_argument("zero total gate mass");
    }
    double sum = 0.0;
    for (std::size_t i = 0; i < count_; ++i) {
        weights_[i] = masses[i] / scale;
        sum += weights_[i];
    }
    for (std::size_t i = 0; i < count_; ++i) {
        weights_[i] /= sum;
    }
}

void select_routes(std::span<const float> logits, std::size_t experts, std::size_t k,
                   std::span<Route> output, Backend backend) {
    visit_rows(logits, experts, k, output.size(), backend,
               [&](std::size_t row, const detail::Candidates& winners, double margin) {
        Route& route = output[row];
        route.count_ = k;
        route.margin_ = margin;
        double sum = 0.0;
        for (std::size_t i = 0; i < k; ++i) {
            route.ids_[i] = winners.ids[i];
            route.weights_[i] = std::exp(static_cast<double>(winners.scores[i]) - winners.scores[0]);
            sum += route.weights_[i];
        }
        for (std::size_t i = 0; i < k; ++i) {
            route.weights_[i] /= sum;
        }
    });
}

void batch_margins(std::span<const float> logits, std::size_t experts, std::size_t k,
                   std::span<double> output, Backend backend) {
    visit_rows(logits, experts, k, output.size(), backend,
               [&](std::size_t row, const detail::Candidates&, double margin) {
        output[row] = margin;
    });
}

detail::Match detail::matcher(Backend backend) {
    backend = resolve_backend(backend);
#ifdef ROUTE_DRIFT_HAS_AVX2
    if (backend == Backend::avx2) {
        return match_avx2;
    }
#endif
    return match_scalar;
}

void detail::validate_pair(const Route& a, const Route& b) {
    if (a.size() == 0 || a.size() != b.size()) {
        throw std::invalid_argument("expected two populated routes of equal K");
    }
}

void batch_jaccard(std::span<const Route> baseline, std::span<const Route> quantized,
                   std::span<double> output, Backend backend) {
    if (baseline.size() != output.size() || quantized.size() != output.size()) {
        throw std::invalid_argument("batch sizes must agree");
    }
    const auto match = detail::matcher(backend);
    for (std::size_t row = 0; row < output.size(); ++row) {
        const auto& a = baseline[row];
        const auto& b = quantized[row];
        detail::validate_pair(a, b);
        detail::Matches masks;
        match(a.ids(), b.ids(), masks);
        std::size_t common = 0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            common += masks[i] != 0;
        }
        output[row] = static_cast<double>(common) / static_cast<double>(2 * a.size() - common);
    }
}

} // namespace route_drift
