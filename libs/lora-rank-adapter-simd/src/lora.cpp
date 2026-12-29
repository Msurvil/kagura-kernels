// SPDX-License-Identifier: MIT
#include "kernels.hpp"

#include <algorithm>
#include <cmath>

#ifdef LORA_COMPILED_AVX2
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace lora {
namespace {

#ifdef LORA_COMPILED_AVX2
bool detect_avx2() noexcept {
    // Check the processor AND the OS save mask before executing any AVX.
    constexpr unsigned features = (1u << 12) | (1u << 27) | (1u << 28) | (1u << 29);
    constexpr unsigned avx2_bit = 1u << 5;
#if defined(_MSC_VER)
    int regs[4];
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuidex(regs, 1, 0);
    if ((static_cast<unsigned>(regs[2]) & features) != features) return false;
    if ((_xgetbv(0) & 6u) != 6u) return false;
    __cpuidex(regs, 7, 0);
    return (static_cast<unsigned>(regs[1]) & avx2_bit) != 0;
#else
    unsigned eax, ebx, ecx, edx;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx) || (ecx & features) != features)
        return false;
    unsigned xcr0, high;
    __asm__ volatile("xgetbv" : "=a"(xcr0), "=d"(high) : "c"(0));
    if ((xcr0 & 6u) != 6u) return false;
    return __get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx) && (ebx & avx2_bit);
#endif
}
#endif

detail::Kernel resolve(Backend backend) noexcept {
    if (backend == Backend::Auto) backend = best_backend();
    if (backend == Backend::Scalar) return detail::scalar;
#ifdef LORA_COMPILED_AVX2
    if (backend == Backend::AVX2 && best_backend() == Backend::AVX2) return detail::avx2;
#endif
    return nullptr;
}

bool buffers_fit(std::size_t tokens, std::size_t in, std::size_t out, std::size_t rank,
                 std::size_t x, std::size_t y, std::size_t scratch) noexcept {
    return tokens <= x / in && tokens <= y / out && tokens <= scratch / rank;
}

}  // namespace

bool LoraAdapterView::valid() const noexcept {
    const bool supported = rank == 4 || rank == 8 || rank == 16 || rank == 32 || rank == 64;
    return supported && in_dim && out_dim && std::isfinite(alpha) &&
           a.type() == b.type() && a.data() && b.data() &&
           in_dim <= a.size() / rank && out_dim <= b.size() / rank;
}

Backend best_backend() noexcept {
#ifdef LORA_COMPILED_AVX2
    static const auto best = detect_avx2() ? Backend::AVX2 : Backend::Scalar;
    return best;
#else
    return Backend::Scalar;
#endif
}

bool backend_available(Backend backend) noexcept {
    return resolve(backend) != nullptr;
}

Status lora_apply_single(const LoraAdapterView& adapter, std::size_t tokens,
                         std::span<const float> x, std::span<float> y,
                         std::span<float> scratch, Backend backend) noexcept {
    const auto kernel = resolve(backend);
    if (!kernel) return Status::UnsupportedBackend;
    if (!adapter.valid()) return Status::InvalidAdapter;
    if (!buffers_fit(tokens, adapter.in_dim, adapter.out_dim, adapter.rank,
                     x.size(), y.size(), scratch.size())) return Status::BufferTooSmall;
    if (tokens) kernel(adapter, {0, tokens, nullptr}, x.data(), y.data(), scratch.data());
    return Status::Ok;
}

Status lora_apply_batched_heterogeneous(
    std::span<const LoraAdapterView> adapters, std::span<const std::int32_t> ids,
    std::span<const float> x, std::span<float> y, std::span<float> scratch,
    std::span<std::size_t> grouping, Backend backend) noexcept {
    const auto kernel = resolve(backend);
    if (!kernel) return Status::UnsupportedBackend;
    const auto m = ids.size();
    const auto count = adapters.size();
    if (std::all_of(ids.begin(), ids.end(), [](auto id) { return id == -1; }))
        return Status::Ok;
    if (count > grouping.size() || m > grouping.size() - count)
        return Status::BufferTooSmall;

    // Prepending in reverse token order preserves row order within each group.
    auto* heads = grouping.data();
    auto* next = heads + count;
    std::fill_n(heads, count, m);
    for (auto i = m; i-- > 0;) {
        const auto id = ids[i];
        if (id == -1) continue;
        if (id < 0 || static_cast<std::size_t>(id) >= count) return Status::InvalidAdapterId;
        next[i] = heads[id];
        heads[id] = i;
    }

    std::size_t in = 0, out = 0, max_rank = 0;
    for (std::size_t id = 0; id < count; ++id) {
        if (heads[id] == m) continue;
        const auto& view = adapters[id];
        if (!view.valid()) return Status::InvalidAdapter;
        if (max_rank && (view.in_dim != in || view.out_dim != out))
            return Status::DimensionMismatch;
        in = view.in_dim;
        out = view.out_dim;
        max_rank = std::max(max_rank, view.rank);
    }
    if (!buffers_fit(m, in, out, max_rank, x.size(), y.size(), scratch.size()))
        return Status::BufferTooSmall;
    for (std::size_t id = 0; id < count; ++id) {
        if (heads[id] != m)
            kernel(adapters[id], {heads[id], m, next}, x.data(), y.data(), scratch.data());
    }
    return Status::Ok;
}

}  // namespace lora
