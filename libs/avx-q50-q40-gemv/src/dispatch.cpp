// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <algorithm>

#if defined(AVXQ_HAS_AVX2)
#  if defined(_MSC_VER)
#    include <intrin.h>
#  else
#    include <cpuid.h>
#  endif
#endif

namespace avxq {
namespace {

#if defined(AVXQ_HAS_AVX2)
struct Registers {
    unsigned eax, ebx, ecx, edx;
};

Registers cpuid(unsigned leaf, unsigned subleaf = 0) noexcept {
#if defined(_MSC_VER)
    int r[4];
    __cpuidex(r, static_cast<int>(leaf), static_cast<int>(subleaf));
    return {static_cast<unsigned>(r[0]), static_cast<unsigned>(r[1]),
            static_cast<unsigned>(r[2]), static_cast<unsigned>(r[3])};
#else
    Registers r{};
    __cpuid_count(leaf, subleaf, r.eax, r.ebx, r.ecx, r.edx);
    return r;
#endif
}

unsigned xcr0_low() noexcept {
#if defined(_MSC_VER)
    return static_cast<unsigned>(_xgetbv(0));
#else
    unsigned low, high;
    __asm__ volatile("xgetbv" : "=a"(low), "=d"(high) : "c"(0));
    return low;
#endif
}

Backend detect() noexcept {
    if (cpuid(0).eax < 7) return Backend::Scalar;
    constexpr unsigned required = (1u << 27) | (1u << 28) | (1u << 29); // OSXSAVE, AVX, F16C
    if ((cpuid(1).ecx & required) != required || (xcr0_low() & 6u) != 6u) {
        return Backend::Scalar;
    }
    const auto features = cpuid(7);
    if (!(features.ebx & (1u << 5))) return Backend::Scalar;
#if defined(AVXQ_HAS_AVXVNNI)
    if (features.eax >= 1 && (cpuid(7, 1).eax & (1u << 4))) return Backend::AVXVNNI;
#endif
    return Backend::AVX2;
}
#endif

void quantize_activations(const float* x, BlockQ8_0* dst, std::size_t count) noexcept {
#if defined(AVXQ_HAS_AVX2)
    if (best_backend() != Backend::Scalar) return detail::pack8_avx2(x, dst, count);
#endif
    detail::pack8(x, dst, count);
}

template<class W>
Status run(MatrixView<W> w, std::span<const BlockQ8_0> x, std::span<float> y,
           std::size_t m, Backend backend) noexcept {
    if (m == 0 || m > max_batch || w.cols % QK != 0) return Status::InvalidShape;
    const auto k = w.cols / QK;
    // Check by division before doing any dimension products or pointer arithmetic.
    if ((k && w.rows > w.blocks.size() / k) || k > x.size() / m || w.rows > y.size() / m) {
        return Status::BufferTooSmall;
    }
    if (backend == Backend::Auto) backend = best_backend();
    if (!backend_available(backend)) return Status::UnsupportedBackend;
    if (w.rows == 0) return Status::Ok;
    if (k == 0) {
        std::fill_n(y.data(), m * w.rows, 0.0f);
        return Status::Ok;
    }
    const detail::Problem<W> p{w.blocks.data(), x.data(), y.data(), w.rows, k, m};
    switch (backend) {
#if defined(AVXQ_HAS_AVXVNNI)
    case Backend::AVXVNNI: detail::avx_vnni(p); break;
#endif
#if defined(AVXQ_HAS_AVX2)
    case Backend::AVX2: detail::avx2(p); break;
#endif
    default: detail::scalar(p); break;
    }
    return Status::Ok;
}

} // namespace

Backend best_backend() noexcept {
#if defined(AVXQ_HAS_AVX2)
    static const Backend backend = detect();
    return backend;
#else
    return Backend::Scalar;
#endif
}

bool backend_available(Backend backend) noexcept {
    switch (backend) {
    case Backend::Auto:
    case Backend::Scalar: return true;
    case Backend::AVX2: return best_backend() != Backend::Scalar;
    case Backend::AVXVNNI: return best_backend() == Backend::AVXVNNI;
    }
    return false;
}

BlockQ4_0 quantize_q4_0(std::span<const float, QK> x) noexcept {
#if defined(AVXQ_HAS_AVX2)
    if (best_backend() != Backend::Scalar) return detail::pack4_avx2(x.data());
#endif
    return detail::pack4(x.data());
}

BlockQ5_0 quantize_q5_0(std::span<const float, QK> x) noexcept {
#if defined(AVXQ_HAS_AVX2)
    if (best_backend() != Backend::Scalar) return detail::pack5_avx2(x.data());
#endif
    return detail::pack5(x.data());
}

BlockQ8_0 quantize_q8_0(std::span<const float, QK> x) noexcept {
    BlockQ8_0 out;
    quantize_activations(x.data(), &out, 1);
    return out;
}

Status quantize_q8_0(std::span<const float> x, std::span<BlockQ8_0> scratch) noexcept {
    if (x.size() % QK != 0) return Status::InvalidShape;
    if (scratch.size() < x.size() / QK) return Status::BufferTooSmall;
    quantize_activations(x.data(), scratch.data(), x.size() / QK);
    return Status::Ok;
}

Status gemm(MatrixViewQ4_0 w, std::span<const BlockQ8_0> x, std::span<float> y,
            std::size_t m, Backend backend) noexcept {
    return run(w, x, y, m, backend);
}

Status gemm(MatrixViewQ5_0 w, std::span<const BlockQ8_0> x, std::span<float> y,
            std::size_t m, Backend backend) noexcept {
    return run(w, x, y, m, backend);
}

} // namespace avxq
