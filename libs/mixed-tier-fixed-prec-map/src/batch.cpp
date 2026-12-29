#include "internal.hpp"

#if defined(FPM_WITH_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace fpm {

bool avx2_available() noexcept {
#if !defined(FPM_WITH_AVX2)
    return false;
#elif defined(_MSC_VER)
    int regs[4]{};
    __cpuid(regs, 0);
    if (regs[0] < 7) {
        return false;
    }
    __cpuidex(regs, 1, 0);
    constexpr int avx_osxsave = (1 << 28) | (1 << 27);
    if ((regs[2] & avx_osxsave) != avx_osxsave || (_xgetbv(0) & 6) != 6) {
        return false;
    }
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    return __builtin_cpu_supports("avx2") != 0;
#endif
}

bool FixedPrecisionMap::lookup_batch(std::span<const Expert> input, std::span<Tier> output,
                                     BatchBackend backend) const noexcept {
    const auto n = input.size();
    if (n < 8 || n > 64 || output.size() < n || backend > BatchBackend::avx2 ||
        (backend == BatchBackend::avx2 && !use_avx2_)) {
        return false;
    }
    // A separate validation pass lets failures preserve the entire output.
    unsigned invalid = 0;
    for (const auto& key : input) {
        invalid |= static_cast<unsigned>(key.layer >= layers_);
        invalid |= static_cast<unsigned>(key.expert_id >= experts_);
    }
    if (invalid != 0) {
        return false;
    }

    std::size_t i = 0;
#ifdef FPM_WITH_AVX2
    if (use_avx2_ && backend != BatchBackend::scalar) {
        i = n - n % 8;
        detail::gather_avx2(words_.get(), experts_, bits_, input.data(), output.data(), i);
    }
#endif
    for (; i < n; ++i) {
        output[i] = lookup(input[i].layer, input[i].expert_id);
    }
    return true;
}

} // namespace fpm
