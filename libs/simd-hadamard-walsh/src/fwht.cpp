// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <limits>

#if defined(SHW_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace shw {
namespace {

#ifdef SHW_HAS_AVX2
bool supports_avx2_fma() noexcept {
#ifdef _MSC_VER
    int regs[4]{};
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuidex(regs, 1, 0);
    constexpr int required = (1 << 12) | (1 << 27) | (1 << 28); // FMA, OSXSAVE, AVX
    if ((regs[2] & required) != required || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    // The compiler's CPUID feature mask also accounts for OS support for YMM state.
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}
#endif

bool overlaps(const void* a, std::size_t a_bytes, const void* b, std::size_t b_bytes) noexcept {
    const auto x = reinterpret_cast<std::uintptr_t>(a);
    const auto y = reinterpret_cast<std::uintptr_t>(b);
    return x <= y ? y - x < a_bytes : x - y < b_bytes;
}

Status run(const float* input, float* output, const Signs* signs, std::size_t rows,
           std::size_t n, bool normalize, Backend backend) noexcept {
    const auto status = detail::validate(input, output, sizeof(float), rows, n, signs);
    if (status != Status::Ok || rows == 0) return status;
    const auto kernel = detail::resolve(backend);
    if (!kernel) return Status::UnsupportedBackend;
    kernel(input, output, signs ? signs->data() : nullptr, rows, n, normalize);
    return Status::Ok;
}

} // namespace

Backend native_backend() noexcept {
#ifdef SHW_HAS_AVX2
    static const Backend selected = supports_avx2_fma() ? Backend::AVX2 : Backend::Scalar;
    return selected;
#else
    return Backend::Scalar;
#endif
}

detail::Kernel* detail::resolve(Backend backend) noexcept {
    if (backend == Backend::Scalar) return scalar_rows;
#ifdef SHW_HAS_AVX2
    if (backend == Backend::Auto || backend == Backend::AVX2) {
        if (native_backend() == Backend::AVX2) return avx2_rows;
    }
#endif
    if (backend == Backend::Auto) return scalar_rows;
    return nullptr;
}

bool backend_available(Backend backend) noexcept {
    return detail::resolve(backend) != nullptr;
}

Status detail::validate(const void* input, void* output, std::size_t element_size,
                        std::size_t rows, std::size_t n, const Signs* signs) noexcept {
    if (n == 0 || n > max_size || (n & (n - 1)) != 0 ||
        rows > std::numeric_limits<std::size_t>::max() / (n * element_size)) {
        return Status::InvalidSize;
    }
    if (rows == 0) return Status::Ok;
    if (!input || !output) return Status::NullPointer;
    const auto bytes = rows * n * element_size;
    if (input != output && overlaps(input, bytes, output, bytes)) return Status::Overlap;
    if (signs) {
        const auto needed = (n + 7) / 8;
        if (signs->size() < needed) return Status::InsufficientSigns;
        if (overlaps(signs->data(), needed, output, bytes)) return Status::Overlap;
    }
    return Status::Ok;
}

Status fwht_f32_rows(const float* input, float* output, std::size_t rows,
                     std::size_t n, bool normalize, Backend backend) noexcept {
    return run(input, output, nullptr, rows, n, normalize, backend);
}

Status randomized_hadamard_rotate_rows(const float* input, float* output, Signs signs,
                                       std::size_t rows, std::size_t n, Backend backend) noexcept {
    return run(input, output, &signs, rows, n, true, backend);
}

} // namespace shw
