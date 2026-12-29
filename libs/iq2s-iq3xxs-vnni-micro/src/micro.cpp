#include "dispatch.hpp"

#include <algorithm>
#include <cmath>

#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif

namespace iq {
namespace {

struct CpuId {
    unsigned a, b, c, d;
};

CpuId query(unsigned leaf, unsigned subleaf = 0) noexcept {
#if defined(_MSC_VER)
    int r[4];
    __cpuidex(r, static_cast<int>(leaf), static_cast<int>(subleaf));
    return {unsigned(r[0]), unsigned(r[1]), unsigned(r[2]), unsigned(r[3])};
#else
    CpuId r{};
    __cpuid_count(leaf, subleaf, r.a, r.b, r.c, r.d);
    return r;
#endif
}

bool os_saves_ymm() noexcept {
#if defined(_MSC_VER)
    return (_xgetbv(0) & 6) == 6;
#else
    unsigned lo, hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return (lo & 6) == 6;
#endif
}

Backend detect() noexcept {
    constexpr unsigned osxsave_avx = (1u << 27) | (1u << 28);
    if (query(0).a < 7 || (query(1).c & osxsave_avx) != osxsave_avx || !os_saves_ymm()) {
        return Backend::Scalar;
    }
    const auto features = query(7);
    if (!(features.b & (1u << 5))) {
        return Backend::Scalar;
    }
    if (features.a >= 1 && (query(7, 1).a & (1u << 4))) {
        return Backend::AVX_VNNI;
    }
    return Backend::AVX2;
}

detail::Kernel* resolve(Backend backend) noexcept {
    if (backend == Backend::Auto) {
        backend = best_backend();
    }
    switch (backend) {
        case Backend::Scalar: return detail::scalar;
        case Backend::AVX2: return best_backend() != Backend::Scalar ? detail::avx2 : nullptr;
        case Backend::AVX_VNNI: return best_backend() == backend ? detail::vnni : nullptr;
        default: return nullptr;
    }
}

bool valid(const MatrixView& w) noexcept {
    if (!w.rows || !w.cols || w.cols % QK_K) {
        return false;
    }
    const auto count = std::visit([](auto blocks) { return blocks.size(); }, w.blocks);
    return w.rows <= count / (w.cols / QK_K);
}

bool valid(unsigned tokens, RowMode mode) noexcept {
    return tokens >= 1 && tokens <= 8 && (mode == RowMode::One || mode == RowMode::Two);
}

bool quantize(const float* src, BlockQ8K& dst) noexcept {
    float peak = 0;
    for (std::size_t i = 0; i < QK_K; ++i) {
        if (!std::isfinite(src[i])) {
            return false;
        }
        peak = std::max(peak, std::abs(src[i]));
    }
    dst.d = peak / 127.0f;
    if (dst.d == 0) {
        dst = {};
        return true;
    }
    for (std::size_t g = 0; g < QK_K / 16; ++g) {
        int sum = 0;
        for (std::size_t i = g * 16; i < g * 16 + 16; ++i) {
            const float value = std::round(src[i] / dst.d);
            dst.qs[i] = static_cast<std::int8_t>(std::clamp(value, -127.0f, 127.0f));
            sum += dst.qs[i];
        }
        dst.bsums[g] = static_cast<std::int16_t>(sum);
    }
    return true;
}

} // namespace

Backend best_backend() noexcept {
    static const Backend detected = detect();
    return detected;
}

bool available(Backend backend) noexcept {
    return resolve(backend) != nullptr;
}

Status gemv(const MatrixView& weights, std::span<const BlockQ8K> input, std::span<float> output,
            unsigned tokens, Backend backend, RowMode mode) noexcept {
    if (!valid(tokens, mode) || !valid(weights) || input.size() / tokens < weights.cols / QK_K ||
        output.size() / tokens < weights.rows) {
        return Status::InvalidShape;
    }
    const auto kernel = resolve(backend);
    if (!kernel) {
        return Status::UnsupportedBackend;
    }
    kernel(weights, input.data(), output.data(), tokens, mode);
    return Status::Ok;
}

Status quantize_q8_k(std::span<const float> input, std::span<BlockQ8K> output) noexcept {
    if (input.size() % QK_K || output.size() < input.size() / QK_K) {
        return Status::InvalidShape;
    }
    for (std::size_t i = 0; i < input.size() / QK_K; ++i) {
        if (!quantize(input.data() + i * QK_K, output[i])) {
            return Status::NonFinite;
        }
    }
    return Status::Ok;
}

Status expert(const HeterogeneousExpertView& w, std::span<const BlockQ8K> input,
              std::span<float> output, ExpertWorkspace scratch, unsigned tokens,
              Backend backend, RowMode mode) noexcept {
    const auto h = w.gate.cols;
    const auto i = w.gate.rows;
    if (!valid(tokens, mode) || !valid(w.gate) || !valid(w.up) || !valid(w.down) ||
        w.up.rows != i || w.up.cols != h || w.down.rows != h || w.down.cols != i ||
        input.size() / tokens < h / QK_K || output.size() / tokens < h ||
        scratch.gate.size() / tokens < i || scratch.up.size() / tokens < i ||
        scratch.hidden.size() / tokens < i / QK_K) {
        return Status::InvalidShape;
    }
    const auto kernel = resolve(backend);
    if (!kernel) {
        return Status::UnsupportedBackend;
    }
    kernel(w.gate, input.data(), scratch.gate.data(), tokens, mode);
    kernel(w.up, input.data(), scratch.up.data(), tokens, mode);
    for (std::size_t j = 0; j < tokens * i; ++j) {
        const float g = scratch.gate[j];
        scratch.gate[j] = (g / (1.0f + std::exp(-g))) * scratch.up[j];
    }
    const auto status = quantize_q8_k(scratch.gate.first(tokens * i), scratch.hidden);
    if (status != Status::Ok) {
        return status;
    }
    kernel(w.down, scratch.hidden.data(), output.data(), tokens, mode);
    return Status::Ok;
}

} // namespace iq
