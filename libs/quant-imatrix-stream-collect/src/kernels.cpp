#include "batch.hpp"

#if defined(IMATRIX_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace imatrix {

bool avx2_available() noexcept {
#if !defined(IMATRIX_HAS_AVX2)
    return false;
#elif defined(_MSC_VER)
    static const bool available = [] {
        int info[4]{};
        __cpuid(info, 0);
        if (info[0] < 7) return false;
        __cpuidex(info, 1, 0);
        constexpr int required = (1 << 12) | (1 << 27) | (1 << 28);
        if ((info[2] & required) != required || (_xgetbv(0) & 6) != 6) return false;
        __cpuidex(info, 7, 0);
        return (info[1] & (1 << 5)) != 0;
    }();
    return available;
#else
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}

namespace detail {
namespace {
template<class T>
void run_batch(BatchState s, std::span<const T> input, Backend backend) {
    if (backend == Backend::automatic)
        backend = avx2_available() ? Backend::avx2 : Backend::scalar;
    if (backend == Backend::avx2) {
#ifdef IMATRIX_HAS_AVX2
        if (avx2_available()) return run_avx2(s, input);
#endif
        throw std::runtime_error("AVX2/FMA unavailable");
    }
    if (backend != Backend::scalar) throw std::invalid_argument("invalid backend");

    dispatch<T>(s, finite_tail(input), [&]<bool Exact, bool Variance, bool Peaks>() {
        double count = s.tokens;
        for (std::size_t i = 0; i < input.size(); i += s.width) {
            const double reciprocal = Variance ? 1.0 / ++count : 0;
            for (std::size_t j = 0; j < s.width; ++j)
                scalar_step<Exact, Variance, Peaks>(s, j, input[i + j], reciprocal);
        }
    });
}
} // namespace

void run(BatchState s, std::span<const float> input, Backend backend) {
    run_batch(s, input, backend);
}

void run(BatchState s, std::span<const std::uint16_t> input, Backend backend) {
    run_batch(s, input, backend);
}

} // namespace detail
} // namespace imatrix
