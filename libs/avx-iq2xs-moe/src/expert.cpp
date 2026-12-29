#include "internal.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <new>

namespace avx_iq2xs {

bool MatrixView::valid() const noexcept {
    if (!rows || !cols || cols % QK_K)
        return false;
    const auto row_bytes = cols / QK_K * sizeof(BlockIQ2XS);
    return stride_bytes >= row_bytes && data.size() >= row_bytes &&
           rows - 1 <= (data.size() - row_bytes) / stride_bytes;
}

bool ExpertView::valid() const noexcept {
    return gate.valid() && up.valid() && down.valid() &&
           gate.rows == up.rows && gate.cols == up.cols &&
           down.rows == gate.cols && down.cols == gate.rows;
}

namespace {

detail::Kernel* select(Backend backend) noexcept {
    if (backend == Backend::Auto)
        backend = best_backend();
    if (!available(backend))
        return nullptr;
    switch (backend) {
#ifdef IQ2XS_AVX2
    case Backend::AVX2: return detail::avx2;
#endif
#ifdef IQ2XS_AVXVNNI
    case Backend::AVXVNNI: return detail::avxvnni;
#endif
    case Backend::Scalar: return detail::scalar;
    default: return nullptr;
    }
}

} // namespace

Status gemv(const MatrixView& weights, std::span<const BlockQ8K> input,
            std::span<float> output, std::size_t m, Backend backend) noexcept {
    if (!weights.valid() || !detail::valid_batch(m))
        return Status::InvalidShape;
    if (input.size() / m < weights.cols / QK_K || output.size() / m < weights.rows)
        return Status::InsufficientBuffer;
    const auto kernel = select(backend);
    if (!kernel)
        return Status::UnsupportedBackend;
    kernel(weights, input.data(), output.data(), m);
    return Status::Ok;
}

static_assert(alignof(BlockQ8K) == alignof(float));
constexpr std::size_t padding = alignof(BlockQ8K) - 1;

std::size_t scratch_bytes(const ExpertView& expert, std::size_t m) noexcept {
    if (!expert.valid() || !detail::valid_batch(m))
        return 0;
    const auto limit = std::numeric_limits<std::size_t>::max() - padding;
    const auto i = expert.gate.rows;
    const auto blocks = std::max(i, expert.gate.cols) / QK_K;
    if (blocks > limit / (m * sizeof(BlockQ8K)))
        return 0;
    const auto qbytes = blocks * m * sizeof(BlockQ8K);
    if (i > (limit - qbytes) / (2 * m * sizeof(float)))
        return 0;
    return padding + qbytes + 2 * m * i * sizeof(float);
}

Status forward(const ExpertView& expert, std::span<const float> input,
               std::span<float> output, std::size_t m, std::span<std::byte> scratch,
               Backend backend) noexcept {
    const std::size_t bytes = scratch_bytes(expert, m);
    if (!bytes)
        return Status::InvalidShape;
    const auto h = expert.gate.cols;
    const auto i = expert.gate.rows;
    if (scratch.size() < bytes || input.size() / m < h || output.size() / m < h)
        return Status::InsufficientBuffer;
    const auto kernel = select(backend);
    if (!kernel)
        return Status::UnsupportedBackend;

    void* ptr = scratch.data();
    auto space = scratch.size();
    std::align(alignof(BlockQ8K), bytes - padding, ptr, space);
    const auto nblocks = m * (std::max(h, i) / QK_K);
    auto* q = ::new (ptr) BlockQ8K[nblocks];
    auto* gate = ::new (static_cast<std::byte*>(ptr) + nblocks * sizeof(BlockQ8K)) float[2 * m * i];
    auto* up = gate + m * i;

    quantize_q8_k(input.first(m * h), {q, nblocks});
    kernel(expert.gate, q, gate, m);
    kernel(expert.up, q, up, m);
    for (std::size_t j = 0; j < m * i; ++j)
        gate[j] = (gate[j] / (1.0f + std::exp(-gate[j]))) * up[j];
    quantize_q8_k({gate, m * i}, {q, nblocks});
    kernel(expert.down, q, output.data(), m);
    return Status::Ok;
}

namespace detail {

void scalar(const MatrixView& w, const BlockQ8K* x, float* y, std::size_t m) noexcept {
    const auto blocks = w.cols / QK_K;
    for (std::size_t r = 0; r < w.rows; ++r) {
        const auto* row = w.data.data() + r * w.stride_bytes;
        float sums[max_batch]{};
        for (std::size_t b = 0; b < blocks; ++b) {
            const auto block = load_block(row + b * sizeof(BlockIQ2XS));
            int dots[max_batch]{};
            for (int g = 0; g < 16; ++g) {
                int decoded[16];
                const int factor = 2 * scale(block, g) + 1;
                for (int j = 0; j < 16; ++j)
                    decoded[j] = factor * weight(block.qs[2 * g + j / 8], j % 8);
                for (std::size_t t = 0; t < m; ++t) {
                    const auto* q = x[t * blocks + b].qs + 16 * g;
                    int dot = 0;
                    for (int j = 0; j < 16; ++j)
                        dot += decoded[j] * q[j];
                    dots[t] += dot;
                }
            }
            const float d = half_value(block.d) * 0.125f;
            for (std::size_t t = 0; t < m; ++t)
                sums[t] += static_cast<float>(dots[t]) * (d * x[t * blocks + b].d);
        }
        for (std::size_t t = 0; t < m; ++t)
            y[t * w.rows + r] = sums[t];
    }
}

} // namespace detail
} // namespace avx_iq2xs
