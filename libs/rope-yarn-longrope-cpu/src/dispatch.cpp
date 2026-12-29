// SPDX-License-Identifier: MIT
#include "kernels.hpp"

#include <stdexcept>
#ifdef ROPE_HAS_AVX2
#ifdef _MSC_VER
#include <intrin.h>
#include <immintrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace rope {
namespace {

#ifdef ROPE_HAS_AVX2
struct Features {
    bool avx2_fma = false;
    bool f16c = false;
};

Features detect_features() noexcept {
    unsigned ecx, ebx;
#ifdef _MSC_VER
    int regs[4];
    __cpuidex(regs, 0, 0);
    if (regs[0] < 7) {
        return {};
    }
    __cpuidex(regs, 1, 0);
    ecx = static_cast<unsigned>(regs[2]);
    __cpuidex(regs, 7, 0);
    ebx = static_cast<unsigned>(regs[1]);
#else
    if (__get_cpuid_max(0, nullptr) < 7) {
        return {};
    }
    unsigned eax, edx, unused;
    __cpuid_count(1, 0, eax, unused, ecx, edx);
    __cpuid_count(7, 0, eax, ebx, unused, edx);
#endif
    // Check FMA, OSXSAVE, AVX and AVX2 before reading the OS state mask.
    constexpr unsigned required = (1u << 12) | (1u << 27) | (1u << 28);
    if ((ecx & required) != required || (ebx & (1u << 5)) == 0) {
        return {};
    }
#ifdef _MSC_VER
    const auto xcr0 = _xgetbv(0);
#else
    unsigned xcr0, high;
    __asm__ volatile("xgetbv" : "=a"(xcr0), "=d"(high) : "c"(0));
#endif
    return {(xcr0 & 6u) == 6u, (ecx & (1u << 29)) != 0};
}
#endif

void apply(TensorView tensor, const Table& table, std::array<detail::Segment, 3> segments,
           Backend backend) {
    const std::size_t tokens = segments[0].ids.size();
    if (tensor.n_heads == 0 || tensor.head_dim < table.rotary_dim() ||
        (tensor.layout != Layout::NeoX && tensor.layout != Layout::GPTJ)) {
        throw std::invalid_argument("invalid head count, dimension or layout");
    }
    // Check dimensions by division so even hostile sizes cannot wrap.
    const auto size = std::visit([](auto data) { return data.size(); }, tensor.data);
    const auto heads = size / tensor.head_dim;
    if (size % tensor.head_dim != 0 || heads % tensor.n_heads != 0 ||
        heads / tensor.n_heads != tokens) {
        throw std::invalid_argument("expected a dense [tokens, n_heads, head_dim] tensor");
    }

    std::size_t remaining = table.rotary_dim() / 2;
    const auto positions = table.positions();
    for (const auto& section : segments) {
        if (section.ids.size() != tokens || section.count > remaining) {
            throw std::invalid_argument("inconsistent M-RoPE IDs or section lengths");
        }
        remaining -= section.count;
        if (section.count != 0) {
            for (Position id : section.ids) {
                if (id < 0 || static_cast<std::size_t>(id) >= positions) {
                    throw std::out_of_range("RoPE position outside table");
                }
            }
        }
    }
    if (remaining != 0) {
        throw std::invalid_argument("sections must cover all rotary pairs");
    }

    if (backend == Backend::Auto) {
        backend = best_backend(tensor);
    } else if (backend == Backend::AVX2) {
        if (best_backend(tensor) != Backend::AVX2) {
            throw std::runtime_error("AVX2 backend unavailable for this tensor");
        }
    } else if (backend != Backend::Scalar) {
        throw std::invalid_argument("unknown RoPE backend");
    }

    const detail::Job job{table, tensor.n_heads, tensor.head_dim, tensor.layout, segments};
    std::visit([&]<class T>(std::span<T> data) {
#ifdef ROPE_HAS_AVX2
        if (backend == Backend::AVX2) {
            detail::run_avx2(data.data(), job);
            return;
        }
#endif
        if (job.layout == Layout::NeoX) {
            detail::traverse<T, Layout::NeoX>(data.data(), job, detail::scalar_pairs<T, Layout::NeoX>);
        } else {
            detail::traverse<T, Layout::GPTJ>(data.data(), job, detail::scalar_pairs<T, Layout::GPTJ>);
        }
    }, tensor.data);
}

} // namespace

Backend best_backend(const TensorView& tensor) noexcept {
#ifdef ROPE_HAS_AVX2
    static const Features features = detect_features();
    if (features.avx2_fma && (features.f16c || !std::holds_alternative<std::span<fp16>>(tensor.data))) {
        return Backend::AVX2;
    }
#else
    (void)tensor;
#endif
    return Backend::Scalar;
}

void apply_rope_1d(TensorView tensor, const Table& table, std::span<const Position> positions,
                   Backend backend) {
    apply(tensor, table, {{{positions, table.rotary_dim() / 2}, {positions, 0}, {positions, 0}}},
          backend);
}

void apply_mrope_3d(TensorView tensor, const Table& table, Positions3D positions,
                    Sections sections, Backend backend) {
    apply(tensor, table, {{{positions.temporal, sections.temporal},
                           {positions.height, sections.height},
                           {positions.width, sections.width}}}, backend);
}

} // namespace rope
