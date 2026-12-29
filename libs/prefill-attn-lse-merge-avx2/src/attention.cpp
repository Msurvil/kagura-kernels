#include "prefill/lse_merge.hpp"

#include <algorithm>
#include <cmath>

namespace prefill {
namespace {

Status check_shape(std::size_t rows, std::size_t elements, std::size_t dim) noexcept {
    if (!valid_head_dim(dim)) {
        return Status::invalid_dimension;
    }
    if (elements % dim != 0 || elements / dim != rows) {
        return Status::invalid_shape;
    }
    return Status::ok;
}

} // namespace

Result attention_chunk(std::span<const float> scores, std::span<const float> values,
                       std::span<float> output, Backend backend) noexcept {
    const auto dim = output.size();
    if (const auto s = check_shape(scores.size(), values.size(), dim); s != Status::ok) {
        return {s, {}};
    }
    Accumulator acc(dim, backend);
    for (std::size_t i = 0; i < scores.size(); ++i) {
        const Split row{values.subspan(i * dim, dim), {scores[i], 1.0}};
        if (const auto s = acc.add(row); s != Status::ok) {
            return {s, {}};
        }
    }
    return acc.finish(output);
}

// Independent full softmax. Find the global maximum before computing any
// weights, then normalize the FP64 weighted sum just once.
Result attention_reference(std::span<const float> scores, std::span<const float> values,
                           std::span<double> output) noexcept {
    const auto dim = output.size();
    if (const auto s = check_shape(scores.size(), values.size(), dim); s != Status::ok) {
        return {s, {}};
    }
    Stats stats;
    for (const double score : scores) {
        if (!std::isfinite(score) && score != masked) {
            return {Status::invalid_metadata, {}};
        }
        stats.max = std::max(stats.max, score);
    }
    std::fill(output.begin(), output.end(), 0.0);
    if (stats.max == masked) {
        return {Status::ok, stats};
    }
    for (std::size_t row = 0; row < scores.size(); ++row) {
        if (scores[row] == masked) {
            continue;
        }
        const double weight = std::exp(static_cast<double>(scores[row]) - stats.max);
        stats.sum_exp += weight;
#if defined(_MSC_VER)
#pragma loop(no_vector)
#endif
        for (std::size_t col = 0; col < dim; ++col) {
            output[col] += weight * values[row * dim + col];
        }
    }
#if defined(_MSC_VER)
#pragma loop(no_vector)
#endif
    for (std::size_t col = 0; col < dim; ++col) {
        output[col] /= stats.sum_exp;
    }
    return {Status::ok, stats};
}

} // namespace prefill
