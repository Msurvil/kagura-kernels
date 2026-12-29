#include "detail.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace ocs {
namespace {

constexpr std::size_t block = PackedWeights::block_size;

std::size_t ceil_div(std::size_t n, std::size_t divisor) noexcept {
    return n / divisor + (n % divisor != 0);
}

template<int Bits>
void pack_block(const float* row, std::span<const std::uint32_t> indices,
                std::uint8_t* codes, float& scale) {
    constexpr int bias = 1 << (Bits - 1);
    constexpr int per_byte = 8 / Bits;
    std::array<float, block> values;
    float positive = 0, negative = 0;
    for (std::size_t j = 0; j < indices.size(); ++j) {
        const float w = row[indices[j]];
        if (!std::isfinite(w)) throw std::invalid_argument("nonfinite bulk weight");
        values[j] = w;
        positive = std::max(positive, w);
        negative = std::max(negative, -w);
    }

    scale = std::max(positive / (bias - 1), negative / bias);
    if (scale == 0) {
        if (positive == 0 && negative == 0) return;
        scale = std::numeric_limits<float>::denorm_min();
    }
    // Rounding an extreme value to the next grid point must not produce infinity.
    int lo = -bias, hi = bias - 1;
    constexpr auto max_float = std::numeric_limits<float>::max();
    if (scale >= max_float / bias) {
        const int limit = static_cast<int>(static_cast<double>(max_float) / scale);
        lo = std::max(lo, -limit);
        hi = std::min(hi, limit);
    }
    for (std::size_t j = 0; j < indices.size(); ++j) {
        const int q = std::clamp(static_cast<int>(std::round(values[j] / scale)), lo, hi);
        codes[j / per_byte] |= static_cast<std::uint8_t>((q + bias) << (Bits * (j % per_byte)));
    }
}

template<int Bits>
void unpack_bulk(const PackedWeights& weights, std::size_t row, float* dense) noexcept {
    const auto indices = weights.channels().bulk_indices();
    if (indices.empty()) return;
    const auto* codes = weights.codes().data() + row * weights.bytes_per_row();
    const auto* scales = weights.scales().data() + row * weights.blocks_per_row();
    for (std::size_t j = 0; j < indices.size(); ++j)
        dense[indices[j]] = detail::decode_bulk<Bits>(codes, j, scales[j / block]);
}

} // namespace

PackedWeights::PackedWeights(std::size_t rows, const Channels& channels, Packing format)
    : channels_(channels), rows_(rows),
      blocks_per_row_(ceil_div(channels.bulk_indices().size(), block)),
      bytes_per_row_(ceil_div(channels.bulk_indices().size(), format.bulk == BulkFormat::q4 ? 2 : 4)),
      format_(format), outliers_(rows * channels.outlier_indices().size()),
      codes_(rows * bytes_per_row_), scales_(rows * blocks_per_row_) {}

std::size_t PackedWeights::payload_bytes() const noexcept {
    return outliers().size_bytes() + codes().size_bytes() + scales().size_bytes();
}

std::size_t PackedWeights::storage_bytes() const noexcept {
    return payload_bytes() + channels_.outlier_indices().size_bytes() + channels_.bulk_indices().size_bytes();
}

PackedWeights repack(MatrixView weights, const Channels& channels, Packing format) {
    detail::check_shape(weights);
    if (weights.cols != channels.columns()) throw std::invalid_argument("weight width mismatch");
    if ((format.outlier != OutlierFormat::fp16 && format.outlier != OutlierFormat::bf16) ||
        (format.bulk != BulkFormat::q4 && format.bulk != BulkFormat::q2))
        throw std::invalid_argument("unsupported packing format");

    PackedWeights result(weights.rows, channels, format);
    const auto out = channels.outlier_indices();
    const auto bulk = channels.bulk_indices();
    const bool fp16 = format.outlier == OutlierFormat::fp16;
    const bool q4 = format.bulk == BulkFormat::q4;
    for (std::size_t i = 0; i < weights.rows; ++i) {
        const auto* row = weights.data.data() + i * weights.cols;
        for (std::size_t j = 0; j < out.size(); ++j) {
            const float w = row[out[j]];
            if (!std::isfinite(w)) throw std::invalid_argument("nonfinite outlier weight");
            const auto code = fp16 ? to_fp16(w) : to_bf16(w);
            if ((code & 0x7fffu) >= (fp16 ? 0x7c00u : 0x7f80u))
                throw std::overflow_error("outlier exceeds the selected format");
            result.outliers_[i * out.size() + j] = code;
        }
        for (std::size_t b = 0; b < result.blocks_per_row_; ++b) {
            const auto start = b * block;
            const auto part = bulk.subspan(start, std::min(block, bulk.size() - start));
            auto* codes = result.codes_.data() + i * result.bytes_per_row_ + start / (q4 ? 2 : 4);
            float& scale = result.scales_[i * result.blocks_per_row_ + b];
            if (q4) pack_block<4>(row, part, codes, scale);
            else pack_block<2>(row, part, codes, scale);
        }
    }
    return result;
}

void unpack(const PackedWeights& weights, std::span<float> dense) {
    const auto& channels = weights.channels();
    detail::check_shape({dense, weights.rows(), channels.columns()});
    const auto out = channels.outlier_indices();
    for (std::size_t i = 0; i < weights.rows(); ++i) {
        auto* row = dense.data() + i * channels.columns();
        for (std::size_t j = 0; j < out.size(); ++j)
            row[out[j]] = detail::decode_outlier(weights.outliers()[i * out.size() + j],
                                                  weights.format().outlier);
        if (weights.format().bulk == BulkFormat::q4) unpack_bulk<4>(weights, i, row);
        else unpack_bulk<2>(weights, i, row);
    }
}

} // namespace ocs
