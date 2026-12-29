// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#ifdef FDC_HAVE_AVX2
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace fdc {
namespace {

#ifdef FDC_HAVE_AVX2
#ifndef _MSC_VER
__attribute__((target("xsave")))
#endif
bool os_saves_ymm() noexcept {
    return (_xgetbv(0) & 0x6U) == 0x6U;  // XMM and YMM state
}

bool supports_avx2() noexcept {
    constexpr unsigned required = (1U << 12) | (1U << 27) | (1U << 28) | (1U << 29);
    // Check FMA, OSXSAVE, AVX and F16C before executing XGETBV.
#ifdef _MSC_VER
    int regs[4];
    __cpuidex(regs, 0, 0);
    if (regs[0] < 7) return false;
    __cpuidex(regs, 1, 0);
    if ((static_cast<unsigned>(regs[2]) & required) != required || !os_saves_ymm()) return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    unsigned a, b, c, d;
    if (__get_cpuid_max(0, nullptr) < 7) return false;
    __cpuid_count(1, 0, a, b, c, d);
    if ((c & required) != required || !os_saves_ymm()) return false;
    __cpuid_count(7, 0, a, b, c, d);
    return (b & (1U << 5)) != 0;
#endif
}
#endif

constexpr auto max_bytes = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
constexpr double neg_inf = -std::numeric_limits<double>::infinity();

bool valid_shape(std::size_t heads, std::size_t dim) noexcept {
    return (dim == 64 || dim == 128 || dim == 192 || dim == 256) &&
           heads != 0 && heads <= max_bytes / sizeof(float) / dim;
}

bool fits(Split s, std::size_t heads, std::size_t dim) noexcept {
    return s.partial_out.size() >= heads * dim && s.max_logit.size() >= heads &&
           s.sum_exp.size() >= heads;
}

bool valid_cache(const Params& p, std::size_t begin, std::size_t end) noexcept {
    if (p.kv_type != KVType::FP32 && p.kv_type != KVType::FP16 && p.kv_type != KVType::BF16)
        return false;
    if (p.seq_len != 0 && (!p.key || !p.value)) return false;
    const auto bytes = p.kv_type == KVType::FP32 ? sizeof(float) : sizeof(std::uint16_t);
    const auto max_tokens = max_bytes / bytes / p.head_dim / p.n_kv_heads;
    if (p.block_table.empty())
        return p.block_size == 0 && p.num_blocks == 0 && p.seq_len <= max_tokens;

    if (!p.block_size || !p.num_blocks || p.num_blocks > max_tokens / p.block_size ||
        (p.seq_len && (p.seq_len - 1) / p.block_size >= p.block_table.size()))
        return false;
    // Only inspect pages addressed by this worker, before writing any outputs.
    if (begin < end) {
        for (auto i = begin / p.block_size; i <= (end - 1) / p.block_size; ++i)
            if (p.block_table[i] >= p.num_blocks) return false;
    }
    return true;
}

Status decode(const Params& p, std::size_t index, std::size_t count, Split out,
              bool write_stats) noexcept {
    if (!valid_shape(p.n_q_heads, p.head_dim) || !p.n_kv_heads || p.n_q_heads % p.n_kv_heads ||
        p.query.size() < p.n_q_heads * p.head_dim || index >= count ||
        out.partial_out.size() < p.n_q_heads * p.head_dim ||
        (write_stats && !fits(out, p.n_q_heads, p.head_dim)) ||
        !(p.softcap >= 0.0f && std::isfinite(p.softcap)))
        return Status::InvalidArgument;

    const auto visible = p.window_size ? std::min(p.seq_len, p.window_size) : p.seq_len;
    const auto width = visible / count;
    const auto extra = visible % count;
    const auto begin = (p.seq_len - visible) + index * width + std::min(index, extra);
    const auto end = begin + width + (index < extra);
    if (!valid_cache(p, begin, end)) return Status::InvalidArgument;

    const auto backend = p.backend == Backend::Auto ? best_backend() : p.backend;
    if (backend != Backend::Scalar && backend != Backend::AVX2) return Status::InvalidArgument;
    if (backend == Backend::AVX2 && best_backend() != Backend::AVX2)
        return Status::UnsupportedBackend;

    if (begin == end) {
        std::fill_n(out.partial_out.data(), p.n_q_heads * p.head_dim, 0.0f);
        if (write_stats) {
            std::fill_n(out.max_logit.data(), p.n_q_heads, neg_inf);
            std::fill_n(out.sum_exp.data(), p.n_q_heads, 0.0);
        }
        return Status::Ok;
    }
#ifdef FDC_HAVE_AVX2
    if (backend == Backend::AVX2) {
        detail::avx2(p, begin, end, out);
        return Status::Ok;
    }
#endif
    detail::scalar(p, begin, end, out);
    return Status::Ok;
}

}  // namespace

Backend best_backend() noexcept {
#ifdef FDC_HAVE_AVX2
    static const Backend backend = supports_avx2() ? Backend::AVX2 : Backend::Scalar;
    return backend;
#else
    return Backend::Scalar;
#endif
}

Status flash_decode(const Params& p, std::span<float> output) noexcept {
    return decode(p, 0, 1, {output, {}, {}}, false);
}

Status flash_decode_split_kv(const Params& p, std::size_t index, std::size_t count,
                             Split output) noexcept {
    return decode(p, index, count, output, true);
}

Status flash_decode_reduce_splits(std::size_t heads, std::size_t dim,
                                  std::span<const Split> splits, std::span<float> out) noexcept {
    if (!valid_shape(heads, dim) || out.size() < heads * dim || splits.empty())
        return Status::InvalidArgument;
    for (const auto& s : splits)
        if (!fits(s, heads, dim)) return Status::InvalidArgument;

    for (std::size_t h = 0; h < heads; ++h) {
        double maximum = neg_inf;
        for (const auto& s : splits)
            if (s.sum_exp[h] > 0.0) maximum = std::max(maximum, s.max_logit[h]);

        alignas(64) double acc[detail::max_dim]{};
        double total = 0.0;
        for (const auto& s : splits) {
            if (s.sum_exp[h] == 0.0) continue;  // avoid -inf - -inf
            const double mass = s.sum_exp[h] * std::exp(s.max_logit[h] - maximum);
            total += mass;
            const auto* row = s.partial_out.data() + h * dim;
            for (std::size_t i = 0; i < dim; ++i) acc[i] += mass * row[i];
        }
        const double inv = total == 0.0 ? 0.0 : 1.0 / total;
        for (std::size_t i = 0; i < dim; ++i)
            out[h * dim + i] = static_cast<float>(acc[i] * inv);
    }
    return Status::Ok;
}

}  // namespace fdc
