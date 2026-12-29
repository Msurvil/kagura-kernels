// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <new>

#if defined(IQ1M_AVX2)
#  if defined(_MSC_VER)
#    include <intrin.h>
#  else
#    include <cpuid.h>
#  endif
#endif

namespace avx_iq1m {
namespace {

#if defined(IQ1M_AVX2)
struct Registers {
    unsigned a, b, c, d;
};

Registers cpuid(unsigned leaf, unsigned subleaf = 0) noexcept {
#if defined(_MSC_VER)
    int regs[4];
    __cpuidex(regs, static_cast<int>(leaf), static_cast<int>(subleaf));
    return {static_cast<unsigned>(regs[0]), static_cast<unsigned>(regs[1]),
            static_cast<unsigned>(regs[2]), static_cast<unsigned>(regs[3])};
#else
    Registers r{};
    __cpuid_count(leaf, subleaf, r.a, r.b, r.c, r.d);
    return r;
#endif
}

bool os_avx() noexcept {
    constexpr unsigned features = (1u << 27) | (1u << 28); // OSXSAVE and AVX
    if ((cpuid(1).c & features) != features) return false;
#if defined(_MSC_VER)
    return (_xgetbv(0) & 6) == 6;
#else
    unsigned lo, hi;
    __asm__ ("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return (lo & 6) == 6;
#endif
}
#endif

Backend detect() noexcept {
#if defined(IQ1M_AVX2)
    if (cpuid(0).a < 7 || !os_avx()) return Backend::Scalar;
    const Registers features = cpuid(7);
    if (!(features.b & (1u << 5))) return Backend::Scalar;
#  if defined(IQ1M_AVXVNNI)
    if (features.a >= 1 && (cpuid(7, 1).a & (1u << 4))) return Backend::AVXVNNI;
#  endif
    return Backend::AVX2;
#else
    return Backend::Scalar;
#endif
}

detail::Kernel resolve(Backend backend) noexcept {
    if (backend == Backend::Auto) backend = best_backend();
    switch (backend) {
        case Backend::Scalar: return detail::scalar;
#if defined(IQ1M_AVX2)
        case Backend::AVX2: return best_backend() != Backend::Scalar ? detail::avx2 : nullptr;
#endif
#if defined(IQ1M_AVXVNNI)
        case Backend::AVXVNNI:
            return best_backend() == Backend::AVXVNNI ? detail::avx_vnni : nullptr;
#endif
        default: return nullptr;
    }
}

constexpr auto size_limit = std::numeric_limits<std::size_t>::max();
constexpr auto padding = alignof(BlockQ8K) - 1;
static_assert(alignof(BlockQ8K) == alignof(float));

} // namespace

Backend best_backend() noexcept {
    static const Backend selected = detect();
    return selected;
}

bool available(Backend backend) noexcept { return resolve(backend) != nullptr; }

bool MatrixView::valid() const noexcept {
    if (rows == 0 || cols == 0 || cols % QK_K || !bytes.data()) return false;
    const auto width = cols / QK_K * sizeof(BlockIQ1M);
    return stride_bytes >= width && bytes.size() >= width &&
           rows - 1 <= (bytes.size() - width) / stride_bytes;
}

bool ExpertView::valid() const noexcept {
    return gate.valid() && up.valid() && down.valid() &&
           gate.rows == up.rows && gate.cols == up.cols &&
           down.rows == gate.cols && down.cols == gate.rows;
}

bool matmul(MatrixView w, std::span<const BlockQ8K> x, std::span<float> y,
            std::size_t m, Backend backend) noexcept {
    const auto kernel = resolve(backend);
    if (!kernel || m == 0 || m > max_batch || !w.valid() ||
        x.size() != m * (w.cols / QK_K) || w.rows > size_limit / m ||
        y.size() != m * w.rows) return false;
    kernel(w, x.data(), y.data(), m);
    return true;
}

std::size_t scratch_bytes(const ExpertView& expert, std::size_t m) noexcept {
    if (m == 0 || m > max_batch || !expert.valid()) return 0;
    const auto h = expert.gate.cols;
    const auto i = expert.gate.rows;
    if (h > size_limit / (m * sizeof(float)) || i > (size_limit - padding) / (2 * m * sizeof(float)))
        return 0;
    const auto intermediate = 2 * m * sizeof(float) * i;
    const auto blocks = m * (std::max(h, i) / QK_K);
    if (blocks > (size_limit - intermediate - padding) / sizeof(BlockQ8K)) return 0;
    return padding + blocks * sizeof(BlockQ8K) + intermediate;
}

bool forward(const ExpertView& expert, std::span<const float> x, std::span<float> y,
             std::size_t m, std::span<std::byte> scratch, Backend backend) noexcept {
    const auto kernel = resolve(backend);
    const auto need = scratch_bytes(expert, m);
    const auto h = expert.gate.cols;
    const auto i = expert.gate.rows;
    if (!kernel || !need || scratch.size() < need || x.size() != m * h || y.size() != m * h)
        return false;

    void* ptr = scratch.data();
    auto room = scratch.size();
    if (!std::align(alignof(BlockQ8K), need - padding, ptr, room)) return false;
    const auto count = m * (std::max(h, i) / QK_K);
    // Non-allocating placement new starts the array lifetimes in caller storage.
    auto* q = ::new (ptr) BlockQ8K[count];
    auto* values = static_cast<std::byte*>(ptr) + count * sizeof(BlockQ8K);
    auto* gate = ::new (values) float[2 * m * i];
    auto* up = gate + m * i;
    if (!quantize_q8k(x, {q, m * h / QK_K})) return false;
    kernel(expert.gate, q, gate, m);
    kernel(expert.up, q, up, m);
    for (std::size_t j = 0; j < m * i; ++j) {
        const float g = gate[j];
        gate[j] = (g / (1.0f + std::exp(-g))) * up[j];
    }
    if (!quantize_q8k({gate, m * i}, {q, m * i / QK_K})) return false;
    kernel(expert.down, q, y.data(), m);
    return true;
}

} // namespace avx_iq1m
