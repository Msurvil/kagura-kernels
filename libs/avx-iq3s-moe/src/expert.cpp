// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <new>

#if defined(IQ3S_X86) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace iq3s {
namespace {
#ifdef IQ3S_X86
struct Registers {
    unsigned a, b, c, d;
};

Registers cpuid(unsigned leaf, unsigned subleaf) noexcept {
#ifdef _MSC_VER
    int regs[4];
    __cpuidex(regs, static_cast<int>(leaf), static_cast<int>(subleaf));
    return std::bit_cast<Registers>(regs);
#else
    Registers regs;
    __asm__ volatile("cpuid" : "=a"(regs.a), "=b"(regs.b), "=c"(regs.c), "=d"(regs.d)
                            : "a"(leaf), "c"(subleaf));
    return regs;
#endif
}

bool os_saves_ymm() noexcept {
#ifdef _MSC_VER
    return (_xgetbv(0) & 6) == 6;
#else
    unsigned low, high;
    __asm__ volatile("xgetbv" : "=a"(low), "=d"(high) : "c"(0));
    return (low & 6) == 6;
#endif
}
#endif

Backend detect() noexcept {
#ifdef IQ3S_X86
    if (cpuid(0, 0).a < 7) return Backend::Scalar;
    constexpr unsigned required = (1u << 27) | (1u << 28); // OSXSAVE and AVX
    if ((cpuid(1, 0).c & required) != required || !os_saves_ymm()) return Backend::Scalar;
    const auto extended = cpuid(7, 0);
    if (!(extended.b & (1u << 5))) return Backend::Scalar;
#ifdef IQ3S_VNNI
    if (extended.a >= 1 && (cpuid(7, 1).a & (1u << 4))) return Backend::AVXVNNI;
#endif
    return Backend::AVX2;
#else
    return Backend::Scalar;
#endif
}

detail::Kernel resolve(Backend backend) noexcept {
    const auto best = best_backend();
    if (backend == Backend::Auto) backend = best;
    if (backend == Backend::Scalar) return detail::scalar;
#ifdef IQ3S_X86
    if (backend == Backend::AVX2 && best != Backend::Scalar) return detail::avx2;
#ifdef IQ3S_VNNI
    if (backend == Backend::AVXVNNI && best == Backend::AVXVNNI) return detail::vnni;
#endif
#endif
    return nullptr;
}

constexpr auto size_limit = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
constexpr auto alignment = std::max(alignof(float), alignof(BlockQ8K));
} // namespace

Backend best_backend() noexcept {
    static const Backend backend = detect();
    return backend;
}

bool available(Backend backend) noexcept {
    return resolve(backend) != nullptr;
}

const char* backend_name(Backend backend) noexcept {
    switch (backend) {
    case Backend::Auto: return "Auto";
    case Backend::Scalar: return "Scalar";
    case Backend::AVX2: return "AVX2";
    case Backend::AVXVNNI: return "AVX-VNNI";
    }
    return "Unknown";
}

bool MatrixView::valid() const noexcept {
    if (!bytes.data() || rows == 0 || cols == 0 || cols % QK_K != 0) return false;
    const std::size_t width = (cols / QK_K) * sizeof(BlockIQ3S);
    if (stride_bytes < width || width > bytes.size() || bytes.size() > size_limit) return false;
    // Check the last byte without forming an overflowing product.
    return rows - 1 <= (bytes.size() - width) / stride_bytes;
}

bool ExpertView::valid() const noexcept {
    return gate.valid() && up.valid() && down.valid() &&
           gate.rows == up.rows && gate.cols == up.cols &&
           gate.rows == down.cols && gate.cols == down.rows;
}

Status gemm(MatrixView w, std::span<const BlockQ8K> x, std::size_t m, std::span<float> y,
            Backend backend) noexcept {
    if (!w.valid() || !m || m > max_tokens || x.size() / m < w.cols / QK_K || y.size() / m < w.rows)
        return Status::InvalidArgument;
    const auto kernel = resolve(backend);
    if (!kernel) return Status::UnsupportedBackend;
    kernel(w, x.data(), m, y.data());
    return Status::Ok;
}

std::size_t scratch_bytes(const ExpertView& e, std::size_t m) noexcept {
    if (!m || m > max_tokens || !e.valid()) return 0;
    const std::size_t blocks = std::max(e.gate.rows, e.gate.cols) / QK_K;
    const auto limit = (size_limit - (alignment - 1)) / m;
    if (blocks > limit / sizeof(BlockQ8K)) return 0;
    const auto qbytes = blocks * sizeof(BlockQ8K);
    if (e.gate.rows > (limit - qbytes) / (2 * sizeof(float))) return 0;
    return alignment - 1 + m * (qbytes + e.gate.rows * 2 * sizeof(float));
}

Status forward(const ExpertView& e, std::span<const float> x, std::size_t m, std::span<float> y,
               std::span<std::byte> scratch, Backend backend) noexcept {
    const std::size_t needed = scratch_bytes(e, m);
    const std::size_t h = e.gate.cols, i = e.gate.rows;
    if (!needed || x.size() / m < h || y.size() / m < h) return Status::InvalidArgument;
    if (scratch.size() < needed) return Status::InsufficientScratch;
    const auto kernel = resolve(backend);
    if (!kernel) return Status::UnsupportedBackend;

    void* ptr = scratch.data();
    std::size_t space = scratch.size();
    std::align(alignment, needed - (alignment - 1), ptr, space);
    const std::size_t count = m * (std::max(h, i) / QK_K);
    auto* q = ::new (ptr) BlockQ8K[count];
    auto* gate = ::new (static_cast<void*>(q + count)) float[2 * m * i];
    auto* up = gate + m * i;

    auto status = quantize_q8k(x.first(m * h), {q, count});
    if (status != Status::Ok) return status;
    kernel(e.gate, q, m, gate);
    kernel(e.up, q, m, up);
    for (std::size_t j = 0; j < m * i; ++j) {
        gate[j] = (gate[j] / (1.0f + std::exp(-gate[j]))) * up[j];
    }
    status = quantize_q8k({gate, m * i}, {q, count});
    if (status != Status::Ok) return status;
    kernel(e.down, q, m, y.data());
    return Status::Ok;
}
} // namespace iq3s
