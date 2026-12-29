#include "prefill/rows.hpp"
#include "validate.hpp"

#include <cmath>
#include <cstring>
#include <limits>
#include <type_traits>

#if defined(PREFILL_AVX2)
#include "simd.hpp"
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#endif

namespace prefill {
namespace {

bool detect_simd() noexcept {
#if !defined(PREFILL_AVX2)
    return false;
#elif defined(_MSC_VER)
    int regs[4]{};
    __cpuid(regs, 0);
    if (regs[0] < 7) {
        return false;
    }
    __cpuidex(regs, 1, 0);
    constexpr int fma_osxsave_avx = (1 << 12) | (1 << 27) | (1 << 28);
    if ((regs[2] & fma_osxsave_avx) != fma_osxsave_avx || (_xgetbv(0) & 6) != 6) {
        return false;
    }
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}

enum class Operation { gather, restore, add };

template<Operation op, class In, class Out>
Status apply_rows(const Buckets& b, std::size_t width, std::span<const In> src,
                  std::span<Out> dst, [[maybe_unused]] Kernel kernel) noexcept {
    if (width == 0 || width > (std::numeric_limits<std::size_t>::max)() / sizeof(float)) {
        return Status::invalid_width;
    }
    const auto n = b.shape.routes();
    if (!detail::valid_directory(b) || b.token_indices.size() != n ||
        b.slot_ranks.size() != n || b.gate_weights.size() != n) {
        return Status::invalid_buckets;
    }
    // Divide the extents instead of multiplying unchecked dimensions.
    const auto input_rows = op == Operation::gather ? b.shape.tokens : n;
    const auto output_rows = op == Operation::add ? b.shape.tokens : n;
    if (src.size() / width < input_rows || dst.size() / width < output_rows) {
        return Status::insufficient_storage;
    }
    for (std::size_t p = 0; p < n; ++p) {
        if (b.token_indices[p] >= b.shape.tokens || b.slot_ranks[p] >= b.shape.top_k) {
            return Status::invalid_buckets;
        }
    }

#if defined(PREFILL_AVX2)
    const bool simd = kernel == Kernel::automatic && avx2_fma_available();
#endif
    for (std::size_t p = 0; p < n; ++p) {
        const std::size_t token = b.token_indices[p];
        if constexpr (op == Operation::add) {
            const auto* from = src.data() + p * width;
            auto* to = dst.data() + token * width;
            const float gate = b.gate_weights[p];
#if defined(PREFILL_AVX2)
            if (simd) {
                detail::add_avx2(from, to, width, gate);
                continue;
            }
#endif
            for (std::size_t i = 0; i < width; ++i) {
                if constexpr (std::is_same_v<In, float>) {
                    to[i] = std::fma(gate, from[i], to[i]);
                } else {
                    to[i] = std::fma(gate, from[i].to_float(), to[i]);
                }
            }
        } else {
            const auto from_row = op == Operation::gather ? token : p;
            const auto to_row = op == Operation::gather ? p : token * b.shape.top_k + b.slot_ranks[p];
            const auto* from = src.data() + from_row * width;
            auto* to = dst.data() + to_row * width;
            const auto bytes = width * sizeof(In);
#if defined(PREFILL_AVX2)
            if (simd) {
                detail::copy_avx2(from, to, bytes);
                continue;
            }
#endif
            std::memcpy(to, from, bytes);
        }
    }
    return Status::ok;
}

} // namespace

bool avx2_fma_available() noexcept {
    static const bool supported = detect_simd();
    return supported;
}

Status gather(const Buckets& b, std::size_t width, std::span<const float> tokens,
              std::span<float> grouped, Kernel kernel) noexcept {
    return apply_rows<Operation::gather>(b, width, tokens, grouped, kernel);
}

Status gather(const Buckets& b, std::size_t width, std::span<const BFloat16> tokens,
              std::span<BFloat16> grouped, Kernel kernel) noexcept {
    return apply_rows<Operation::gather>(b, width, tokens, grouped, kernel);
}

Status restore_slots(const Buckets& b, std::size_t width, std::span<const float> grouped,
                     std::span<float> slots, Kernel kernel) noexcept {
    return apply_rows<Operation::restore>(b, width, grouped, slots, kernel);
}

Status restore_slots(const Buckets& b, std::size_t width, std::span<const BFloat16> grouped,
                     std::span<BFloat16> slots, Kernel kernel) noexcept {
    return apply_rows<Operation::restore>(b, width, grouped, slots, kernel);
}

Status scatter_add(const Buckets& b, std::size_t width, std::span<const float> grouped,
                   std::span<float> tokens, Kernel kernel) noexcept {
    return apply_rows<Operation::add>(b, width, grouped, tokens, kernel);
}

Status scatter_add(const Buckets& b, std::size_t width, std::span<const BFloat16> grouped,
                   std::span<float> tokens, Kernel kernel) noexcept {
    return apply_rows<Operation::add>(b, width, grouped, tokens, kernel);
}

} // namespace prefill
