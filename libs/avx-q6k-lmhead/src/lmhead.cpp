// SPDX-License-Identifier: MIT
#include "detail.hpp"
#include "topk.hpp"

#include <array>

namespace q6k {

bool LmHeadView::valid() const noexcept {
    if (!weights.data() || vocab_size == 0 ||
        vocab_size > std::numeric_limits<std::uint32_t>::max() ||
        hidden_dim == 0 || hidden_dim % QK_K != 0) {
        return false;
    }
    const auto row_bytes = (hidden_dim / QK_K) * sizeof(BlockQ6K);
    // Final row padding is optional. Divide to avoid overflowing size_t.
    return row_stride_bytes >= row_bytes && weights.size() >= row_bytes &&
           vocab_size - 1 <= (weights.size() - row_bytes) / row_stride_bytes;
}

namespace detail {

void scalar(const std::byte* weights, std::size_t stride, const BlockQ8K* x,
            std::size_t blocks, std::size_t m, std::size_t n, float* output,
            std::size_t pitch) noexcept {
    for (std::size_t r = 0; r < n; ++r) {
        float sums[max_m]{};
        for (std::size_t b = 0; b < blocks; ++b) {
            BlockQ6K w;
            std::memcpy(&w, weights + r * stride + b * sizeof(w), sizeof(w));
            const float d = from_half(w.d);
            int dots[max_m]{};
            for (std::size_t i = 0; i < QK_K; ++i) {
                const int q = unpack(w, i) * w.scales[i / 16];
                for (std::size_t t = 0; t < m; ++t) {
                    dots[t] += q * x[t * blocks + b].qs[i];
                }
            }
            for (std::size_t t = 0; t < m; ++t) {
                sums[t] += static_cast<float>(dots[t]) * (d * x[t * blocks + b].d);
            }
        }
        for (std::size_t t = 0; t < m; ++t) output[t * pitch + r] = sums[t];
    }
}

static Kernel* prepare(LmHeadView view, std::size_t m, std::span<const float> x,
                       std::span<BlockQ8K> scratch, Backend backend) noexcept {
    if (!view.valid() || m == 0 || m > max_m || x.size() / m < view.hidden_dim) {
        return nullptr;
    }
    auto* kernel = resolve(backend);
    if (!kernel || !quantize_q8k(x.first(m * view.hidden_dim), scratch)) return nullptr;
    return kernel;
}

}  // namespace detail

bool lmhead_gemv_q6k(LmHeadView view, std::size_t m, std::span<const float> x,
                     std::span<BlockQ8K> scratch, std::span<float> logits,
                     Backend backend) noexcept {
    if (m == 0 || logits.size() / m < view.vocab_size) return false;
    auto* kernel = detail::prepare(view, m, x, scratch, backend);
    if (!kernel) return false;
    kernel(view.weights.data(), view.row_stride_bytes, scratch.data(),
           view.hidden_dim / QK_K, m, view.vocab_size, logits.data(), view.vocab_size);
    return true;
}

bool lmhead_topk_q6k(LmHeadView view, std::size_t m, std::span<const float> x,
                     std::span<BlockQ8K> scratch, std::span<TopKEntry> out,
                     std::size_t k, std::size_t chunk_size, Backend backend) noexcept {
    if (m == 0 || k == 0 || k > view.vocab_size || chunk_size == 0 || out.size() / m < k) {
        return false;
    }
    auto* kernel = detail::prepare(view, m, x, scratch, backend);
    if (!kernel) return false;
    constexpr std::size_t pitch = 64;
    std::array<float, max_m * pitch> tile;
    const auto step = std::min(pitch, chunk_size);
    for (std::size_t r = 0; r < view.vocab_size;) {
        const auto n = std::min(step, view.vocab_size - r);
        kernel(view.weights.data() + r * view.row_stride_bytes, view.row_stride_bytes,
               scratch.data(), view.hidden_dim / QK_K, m, n, tile.data(), pitch);
        for (std::size_t t = 0; t < m; ++t) {
            detail::select_chunk(out.subspan(t * k, k), {tile.data() + t * pitch, n}, r);
        }
        r += n;
    }
    for (std::size_t t = 0; t < m; ++t) detail::finish_topk(out.subspan(t * k, k));
    return true;
}

}  // namespace q6k
