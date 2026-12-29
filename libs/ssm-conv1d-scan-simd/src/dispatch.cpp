// SPDX-License-Identifier: MIT
#include "kernels.hpp"

#include <cstring>
#include <limits>

#if defined(SSM_SCAN_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace ssm_scan {
namespace {

bool cpu_has_avx2_fma() noexcept {
#if !defined(SSM_SCAN_HAS_AVX2)
    return false;
#elif defined(_MSC_VER)
    int regs[4]{};
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuidex(regs, 1, 0);
    constexpr int features = (1 << 12) | (1 << 27) | (1 << 28); // FMA, OSXSAVE, AVX
    if ((regs[2] & features) != features || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    // The compiler's x86 CPUID probe also checks OSXSAVE and XCR0.
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}

const detail::Kernels* resolve(Backend backend) noexcept {
    if (backend == Backend::Auto) backend = default_backend();
    if (backend == Backend::Scalar) return &detail::scalar;
#ifdef SSM_SCAN_HAS_AVX2
    if (backend == Backend::AVX2 && default_backend() == Backend::AVX2) return &detail::avx2;
#endif
    return nullptr;
}

bool matches(std::size_t size, std::size_t rows, std::size_t cols) noexcept {
    return rows && cols && rows <= std::numeric_limits<std::size_t>::max() / cols
           && rows * cols == size;
}

bool convolution(const Conv1d& p, std::span<float> state, std::span<const float> x,
                 std::span<float> y, std::size_t tokens, Backend backend) noexcept {
    const auto d = p.channels;
    const auto k = p.kernel_size;
    if ((k != 3 && k != 4 && k != 8) || tokens > 256 ||
        !matches(p.weights.size(), k, d) || !matches(state.size(), k - 1, d) ||
        (!p.bias.empty() && p.bias.size() != d) ||
        !matches(x.size(), tokens, d) || y.size() != x.size()) return false;
    const auto* kernels = resolve(backend);
    if (!kernels) return false;
    kernels->conv(p, state.data(), x.data(), y.data(), tokens);
    return true;
}

} // namespace

Backend default_backend() noexcept {
    static const Backend backend = cpu_has_avx2_fma() ? Backend::AVX2 : Backend::Scalar;
    return backend;
}

bool backend_available(Backend backend) noexcept {
    return resolve(backend) != nullptr;
}

bool conv1d_decode_step(const Conv1d& p, std::span<float> state, std::span<const float> x,
                        std::span<float> y, Backend backend) noexcept {
    return convolution(p, state, x, y, 1, backend);
}

bool conv1d_prefill_chunk(const Conv1d& p, std::span<float> state, std::span<const float> x,
                          std::span<float> y, Backend backend) noexcept {
    if (!p.channels) return false;
    return convolution(p, state, x, y, x.size() / p.channels, backend);
}

bool ssm_recurrence_step(const Recurrence& p, std::span<float> h, std::span<const float> x,
                         std::span<float> y, Backend backend) noexcept {
    const auto s = p.B.size();
    if ((s != 16 && s != 64 && s != 128) || !matches(h.size(), x.size(), s) ||
        p.decay.size() != h.size() || p.C.size() != s || p.D.size() != x.size() ||
        y.size() != x.size()) return false;
    const auto* kernels = resolve(backend);
    if (!kernels) return false;
    kernels->recurrence(p, h.data(), x.data(), y.data());
    return true;
}

bool gated_delta_step(const GatedDelta& p, std::span<float> state, std::span<float> output,
                      Backend backend) noexcept {
    if (!matches(p.q.size(), p.heads, p.dk) || p.k.size() != p.q.size() ||
        !matches(p.v.size(), p.heads, p.dv) || output.size() != p.v.size() ||
        !matches(state.size(), p.dk, p.v.size()) ||
        p.alpha.size() != p.heads || p.beta.size() != p.heads) return false;
    const auto* kernels = resolve(backend);
    if (!kernels) return false;
    kernels->delta(p, state.data(), output.data());
    return true;
}

bool copy_state(std::span<const float> from, std::span<float> to) noexcept {
    if (from.size() != to.size()) return false;
    if (!from.empty()) std::memmove(to.data(), from.data(), from.size_bytes());
    return true;
}

} // namespace ssm_scan
