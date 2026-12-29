#include "internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace vnni_draft {
namespace {

void check_sizes(std::size_t n, std::size_t blocks) {
    if (blocks_for(n) != blocks) throw std::invalid_argument("incorrect block count");
}

void check_finite(std::span<const float> values) {
    for (float x : values)
        if (!std::isfinite(x)) throw std::invalid_argument("nonfinite value");
}

std::uint8_t encode(float v, float scale) {
    const float target = (std::abs(v) / scale) * 2;
    // Nearest E2M1 magnitude. Resolve exact midpoints to an even code.
    std::uint8_t code = 0;
    while (code < 7) {
        const float midpoint = (detail::twice[code] + detail::twice[code + 1]) * 0.5f;
        if (target < midpoint || (target == midpoint && !(code & 1))) break;
        ++code;
    }
    return static_cast<std::uint8_t>(code | (std::signbit(v) ? 8 : 0));
}

Shape checked(Shape s) {
    if (!s.hidden || s.hidden > 5120 || !s.intermediate || s.intermediate > 65536 ||
        !s.heads || !s.head_dim || s.head_dim % 2 || s.heads > 65536 / s.head_dim ||
        !s.vocabulary || s.vocabulary > std::numeric_limits<std::uint32_t>::max() ||
        !s.context || s.context > std::numeric_limits<std::size_t>::max() / s.head_dim)
        throw std::invalid_argument("invalid decoder dimensions");
    return s;
}

void check_matrix(const Matrix& m, std::size_t rows, std::size_t columns) {
    if (m.rows() != rows || m.columns() != columns ||
        m.blocks().size() != rows * blocks_for(columns))
        throw std::invalid_argument("matrix shape mismatch");
    for (const auto& block : m.blocks())
        if (block.exponent == 255) throw std::invalid_argument("NaN E8M0 scale");
}

} // namespace

void pack(std::span<const float> values, std::span<Mxfp4> output) {
    check_sizes(values.size(), output.size());
    check_finite(values);
    for (auto& b : output) {
        const auto group = values.first(std::min(values.size(), block_size));
        float peak = 0;
        for (float v : group) peak = std::max(peak, std::abs(v));
        b = {};
        if (peak > 0)
            b.exponent = static_cast<std::uint8_t>(std::max(0, std::ilogb(peak) - 2 + 127));
        const float scale = scale_for(b.exponent);
        for (std::size_t i = 0; i < group.size(); ++i)
            b.packed[i / 2] |= static_cast<std::uint8_t>(encode(group[i], scale) << (4 * (i % 2)));
        values = values.subspan(group.size());
    }
}

void detail::decode(const Mxfp4* weights, float* out, std::size_t length) noexcept {
    while (length) {
        const std::size_t n = std::min(length, block_size);
        const float scale = scale_for(weights->exponent);
        for (std::size_t j = 0; j < n; ++j) {
            const int code = (weights->packed[j / 2] >> (4 * (j % 2))) & 15;
            out[j] = (0.5f * twice[code]) * scale;
        }
        out += n;
        ++weights;
        length -= n;
    }
}

void unpack(std::span<const Mxfp4> blocks, std::span<float> output) {
    check_sizes(output.size(), blocks.size());
    detail::decode(blocks.data(), output.data(), output.size());
}

void detail::quantize_block(const float* x, std::size_t n, Q8& out) noexcept {
    float peak = 0;
    for (std::size_t i = 0; i < n; ++i) peak = std::max(peak, std::abs(x[i]));
    if (peak == 0 || !std::isfinite(peak)) {
        out = {};
        return;
    }
    out.scale = std::max(peak / 127.0f, std::numeric_limits<float>::denorm_min());
    const float inverse = 1.0f / out.scale;
    double projection = 0;
    int norm = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const float scaled = std::isfinite(inverse) ? x[i] * inverse : x[i] / out.scale;
        // Clamp before integer conversion, including for subnormal scales.
        const float clipped = std::min(127.0f, std::max(-127.0f, scaled));
        const int code = static_cast<int>(std::round(clipped));
        out.values[i] = static_cast<std::int8_t>(code);
        projection += static_cast<double>(x[i]) * code;
        norm += code * code;
    }
    // Fit the shared scale to the chosen codes by least squares. This can
    // only reduce the block's squared reconstruction error.
    if (norm) out.scale = static_cast<float>(projection / norm);
    std::fill(out.values.begin() + n, out.values.end(), std::int8_t{0});
}

void quantize(std::span<const float> values, std::span<Q8> output) {
    check_sizes(values.size(), output.size());
    check_finite(values);
    for (auto& block : output) {
        const std::size_t n = std::min(block_size, values.size());
        detail::quantize_block(values.data(), n, block);
        values = values.subspan(n);
    }
}

Matrix::Matrix(std::size_t rows, std::size_t columns) : rows_(rows), columns_(columns) {
    if (!rows || !columns || rows > data_.max_size() / blocks_for(columns))
        throw std::invalid_argument("invalid matrix dimensions");
    data_.resize(rows * blocks_for(columns));
}

std::span<Mxfp4> Matrix::row(std::size_t index) {
    if (index >= rows_) throw std::out_of_range("matrix row");
    const auto count = blocks_for(columns_);
    return std::span(data_).subspan(index * count, count);
}

std::span<const Mxfp4> Matrix::row(std::size_t index) const {
    if (index >= rows_) throw std::out_of_range("matrix row");
    const auto count = blocks_for(columns_);
    return std::span(data_).subspan(index * count, count);
}

Layer::Layer(Shape s)
    : attention_norm(checked(s).hidden, 1), ffn_norm(s.hidden, 1),
      qkv((s.heads + 2) * s.head_dim, s.hidden), output(s.hidden, s.heads * s.head_dim),
      gate(s.intermediate, s.hidden), up(s.intermediate, s.hidden),
      down(s.hidden, s.intermediate) {}

Model::Model(Shape s)
    : shape(checked(s)), embedding(s.vocabulary, s.hidden),
      layers{Layer(s), Layer(s), Layer(s), Layer(s)}, final_norm(s.hidden, 1),
      head(s.vocabulary, s.hidden) {}

void detail::validate(const Model& model) {
    const auto s = checked(model.shape);
    const auto check_norm = [s](std::span<const float> norm) {
        if (norm.size() != s.hidden) throw std::invalid_argument("invalid RMSNorm size");
        check_finite(norm);
    };
    check_matrix(model.embedding, s.vocabulary, s.hidden);
    check_matrix(model.head, s.vocabulary, s.hidden);
    check_norm(model.final_norm);
    for (const auto& layer : model.layers) {
        check_norm(layer.attention_norm);
        check_norm(layer.ffn_norm);
        check_matrix(layer.qkv, (s.heads + 2) * s.head_dim, s.hidden);
        check_matrix(layer.output, s.hidden, s.heads * s.head_dim);
        check_matrix(layer.gate, s.intermediate, s.hidden);
        check_matrix(layer.up, s.intermediate, s.hidden);
        check_matrix(layer.down, s.hidden, s.intermediate);
    }
}

} // namespace vnni_draft
