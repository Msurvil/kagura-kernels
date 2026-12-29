#include "vnni_table_mxfp8_row_dequant.hpp"

namespace vnni_table_mxfp8 {
namespace {

float scalar_value(const std::uint8_t packed, const std::uint8_t scale) noexcept {
    return decode_e4m3fn(packed) * decode_e8m0(scale);
}

}  // namespace

void dequantize_rows_scalar(const std::uint8_t* packed,
                           const std::uint8_t* scales, std::size_t row_dim,
                           std::size_t batch, float* output) noexcept {
    if (!valid_shape(row_dim, batch) || packed == nullptr || scales == nullptr ||
        output == nullptr) {
        return;
    }
    const std::size_t blocks = row_dim / kElementsPerScale;
    for (std::size_t row = 0; row < batch; ++row) {
        const std::uint8_t* row_packed = packed + row * row_dim;
        const std::uint8_t* row_scales = scales + row * blocks;
        float* row_output = output + row * row_dim;
        for (std::size_t block = 0; block < blocks; ++block) {
            const float scale = decode_e8m0(row_scales[block]);
            const std::size_t offset = block * kElementsPerScale;
            for (std::size_t lane = 0; lane < kElementsPerScale; ++lane) {
                row_output[offset + lane] = decode_e4m3fn(row_packed[offset + lane]) * scale;
            }
        }
    }
}

void dequantize_rows_bf16(const std::uint8_t* packed,
                         const std::uint8_t* scales, std::size_t row_dim,
                         std::size_t batch, std::uint16_t* output) noexcept {
    if (!valid_shape(row_dim, batch) || packed == nullptr || scales == nullptr ||
        output == nullptr) {
        return;
    }
    const std::size_t blocks = row_dim / kElementsPerScale;
    for (std::size_t row = 0; row < batch; ++row) {
        const std::uint8_t* row_packed = packed + row * row_dim;
        const std::uint8_t* row_scales = scales + row * blocks;
        std::uint16_t* row_output = output + row * row_dim;
        for (std::size_t block = 0; block < blocks; ++block) {
            const float scale = decode_e8m0(row_scales[block]);
            const std::size_t offset = block * kElementsPerScale;
            for (std::size_t lane = 0; lane < kElementsPerScale; ++lane) {
                row_output[offset + lane] =
                    float_to_bf16(decode_e4m3fn(row_packed[offset + lane]) * scale);
            }
        }
    }
}

void weighted_gather_add(const std::uint8_t* packed,
                         const std::uint8_t* scales, const float* weights,
                         std::size_t row_dim, std::size_t batch,
                         const std::uint32_t* indices, std::size_t count,
                         float* output) noexcept {
    if (!valid_shape(row_dim, batch) || packed == nullptr || scales == nullptr ||
        weights == nullptr || indices == nullptr || output == nullptr) {
        return;
    }
    if (avx2_supported()) {
        detail::weighted_gather_add_avx2(packed, scales, weights, row_dim,
                                         batch, indices, count, output);
        return;
    }
    const std::size_t blocks = row_dim / kElementsPerScale;
    for (std::size_t i = 0; i < count; ++i) {
        const std::uint32_t index = indices[i];
        if (index >= row_dim) {
            continue;
        }
        const std::size_t block = index / kElementsPerScale;
        float sum = 0.0f;
        for (std::size_t row = 0; row < batch; ++row) {
            const std::size_t row_offset = row * row_dim;
            const std::size_t scale_offset = row * blocks;
            sum += weights[row] * scalar_value(packed[row_offset + index],
                                                scales[scale_offset + block]);
        }
        output[i] += sum;
    }
}

}  // namespace vnni_table_mxfp8
