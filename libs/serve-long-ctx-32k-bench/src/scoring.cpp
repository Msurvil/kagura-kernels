#include "longctx/scoring.hpp"
#include "kernels.hpp"

#include <cmath>
#include <stdexcept>

#if LONGCTX_X86 && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace longctx {
namespace {

bool detect_avx2() noexcept {
#if LONGCTX_X86 && defined(_MSC_VER)
    int regs[4]{};
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuidex(regs, 1, 0);
    constexpr int needed = (1 << 27) | (1 << 28) | (1 << 12); // OSXSAVE, AVX, FMA
    if ((regs[2] & needed) != needed || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#elif LONGCTX_X86 && (defined(__GNUC__) || defined(__clang__))
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    return false;
#endif
}

float scalar_dot(const float* query, const float* row, std::size_t width) noexcept {
    float lanes[8]{};
    for (std::size_t d = 0; d < width; ++d) {
        lanes[d % 8] = std::fma(query[d], row[d], lanes[d % 8]);
    }
    return detail::reduce(lanes);
}

} // namespace

bool avx2_available() noexcept {
    static const bool supported = detect_avx2();
    return supported;
}

void score_rows(std::span<const float> query, std::span<const float> rows,
                std::span<float> scores, Backend backend) {
    if (query.empty() || rows.size() % query.size() || rows.size() / query.size() != scores.size()) {
        throw std::invalid_argument("inconsistent row dimensions");
    }
    if (backend != Backend::scalar) {
#if LONGCTX_X86
        if (avx2_available()) {
            detail::avx2_rows(query.data(), rows.data(), scores.data(), scores.size(), query.size());
            return;
        }
#endif
        if (backend == Backend::avx2) throw std::runtime_error("AVX2/FMA unavailable");
    }
    for (std::size_t i = 0; i < scores.size(); ++i) {
        scores[i] = scalar_dot(query.data(), rows.data() + i * query.size(), query.size());
    }
}

} // namespace longctx
