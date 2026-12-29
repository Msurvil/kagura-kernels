#include "internal.hpp"

#if IQ2XXS_X86
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace iq2xxs {
namespace {
using std::size_t;
using detail::Kernels;

#if IQ2XXS_X86
struct Registers { unsigned eax, ebx, ecx, edx; };

Registers cpuid(unsigned leaf, unsigned subleaf = 0) noexcept {
#if defined(_MSC_VER)
    int r[4];
    __cpuidex(r, static_cast<int>(leaf), static_cast<int>(subleaf));
    return {unsigned(r[0]), unsigned(r[1]), unsigned(r[2]), unsigned(r[3])};
#else
    Registers r;
    __cpuid_count(leaf, subleaf, r.eax, r.ebx, r.ecx, r.edx);
    return r;
#endif
}

bool ymm_enabled() noexcept {
#if defined(_MSC_VER)
    return (_xgetbv(0) & 6) == 6;
#else
    unsigned lo, hi;
    __asm__ volatile ("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return (lo & 6) == 6;
#endif
}
#endif

Backend detect() noexcept {
#if IQ2XXS_X86
    if (cpuid(0).eax < 7) return Backend::scalar;
    constexpr unsigned required = (1u << 12) | (1u << 27) | (1u << 28); // FMA, OSXSAVE, AVX
    if ((cpuid(1).ecx & required) != required || !ymm_enabled()) return Backend::scalar;
    const auto features = cpuid(7);
    if (!(features.ebx & (1u << 5))) return Backend::scalar;
    if (features.eax >= 1 && (cpuid(7, 1).eax & (1u << 4))) return Backend::avx_vnni;
    return Backend::avx2;
#else
    return Backend::scalar;
#endif
}

const Kernels* select(Backend backend) noexcept {
    if (backend == Backend::automatic) backend = best_backend();
    switch (backend) {
        case Backend::scalar: return &detail::scalar;
#if IQ2XXS_X86
        case Backend::avx2: return best_backend() != Backend::scalar ? &detail::avx2 : nullptr;
        case Backend::avx_vnni: return best_backend() == backend ? &detail::vnni : nullptr;
#endif
        default: return nullptr;
    }
}

constexpr size_t limit = std::numeric_limits<size_t>::max();

bool valid_shape(size_t m, size_t k) noexcept {
    return m > 0 && m <= max_tokens && k > 0 && k % block_size == 0
        && k <= limit / sizeof(float) / m;
}

bool multiply(const BlockIQ2XXS* w, const BlockIQ2XXS* up, const BlockQ8K* qx,
              size_t m, size_t n, size_t k, float* out, Backend backend,
              size_t stride, Tile tile) noexcept {
    if (stride == 0) stride = n;
    if (!w || !qx || !out || !valid_shape(m, k) || !n || stride < n ||
        stride > limit / sizeof(float) / m ||
        n > limit / sizeof(BlockIQ2XXS) / (k / block_size)) return false;
    const auto* ops = select(backend);
    if (!ops) return false;
    ops->multiply({w, up, qx, m, n, k / block_size, out, stride, tile});
    return true;
}
} // namespace

Backend best_backend() noexcept {
    static const Backend detected = detect();
    return detected;
}

bool available(Backend backend) noexcept { return select(backend) != nullptr; }

bool quantize_activations_q8k(const float* x, BlockQ8K* out, size_t m,
                              size_t k, Backend backend) noexcept {
    const auto* ops = select(backend);
    if (!ops || !x || !out || !valid_shape(m, k)) return false;
    ops->quantize(x, out, m * (k / block_size));
    return true;
}

bool matmul_2row_q8k(const BlockIQ2XXS* w, const BlockQ8K* qx, size_t m,
                     size_t n, size_t k, float* out, Backend backend, size_t stride) noexcept {
    return multiply(w, nullptr, qx, m, n, k, out, backend, stride, Tile::two_rows);
}

bool matmul_2row_m5_q8k(const BlockIQ2XXS* w, const BlockQ8K* qx, size_t n,
                        size_t k, float* out, Backend backend, size_t stride) noexcept {
    return matmul_2row_q8k(w, qx, 5, n, k, out, backend, stride);
}

bool matmul_1row_q8k(const BlockIQ2XXS* w, const BlockQ8K* qx, size_t m,
                     size_t n, size_t k, float* out, Backend backend, size_t stride) noexcept {
    return multiply(w, nullptr, qx, m, n, k, out, backend, stride, Tile::one_row);
}

bool swiglu_q8k(const BlockIQ2XXS* gate, const BlockIQ2XXS* up, const BlockQ8K* qx,
                size_t m, size_t n, size_t k, float* inter, Backend backend,
                size_t stride, Tile tile) noexcept {
    if (!up || (tile != Tile::one_row && tile != Tile::two_rows)) return false;
    return multiply(gate, up, qx, m, n, k, inter, backend, stride, tile);
}

bool fused_expert_2row(ExpertView expert, const float* x, size_t m, float* out,
                       Workspace ws, Backend backend) noexcept {
    const auto [h, i, w13, w2] = expert;
    if (!w13 || !w2 || !x || !out || !valid_shape(m, h) || !valid_shape(m, i) ||
        i > limit / sizeof(BlockIQ2XXS) / 2 / (h / block_size) ||
        ws.qx.size() < m * (h / block_size) || ws.qinter.size() < m * (i / block_size) ||
        ws.inter.size() < m * i) return false;
    const auto* ops = select(backend);
    if (!ops) return false;
    const size_t hb = h / block_size, ib = i / block_size;
    ops->quantize(x, ws.qx.data(), m * hb);
    ops->multiply({w13, w13 + i * hb, ws.qx.data(), m, i, hb,
                   ws.inter.data(), i, Tile::two_rows});
    ops->quantize(ws.inter.data(), ws.qinter.data(), m * ib);
    ops->multiply({w2, nullptr, ws.qinter.data(), m, h, ib, out, h, Tile::two_rows});
    return true;
}
} // namespace iq2xxs
