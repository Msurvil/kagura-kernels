// Copyright (c) 2026 Cleanroom Contributors
// SPDX-License-Identifier: MIT
#include "iq1s_moe/moe.hpp"
#include "expert_internal.hpp"
#include "thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace iq1s_moe {
namespace {

using detail::dot_iq1s_scalar;
using detail::silu;
using detail::TokenBatch;

[[nodiscard]] ExpertView view_of(const ExpertWeights &expert) noexcept {
    return {expert.gate.blocks().data(), expert.up.blocks().data(), expert.down.blocks().data(),
            expert.gate.columns(), expert.gate.rows()};
}

[[nodiscard]] std::size_t checked_size(std::size_t count, std::size_t stride) {
    if (stride != 0U && count > std::numeric_limits<std::size_t>::max() / stride) {
        throw std::length_error("matrix or workspace size overflow");
    }
    return count * stride;
}

[[nodiscard]] bool valid_input(const MoeModel &model, std::size_t input_size,
                               std::size_t tokens, std::span<const Route> routes) noexcept {
    const auto hidden = model.hidden_size();
    const auto intermediate = model.intermediate_size();
    if (tokens == 0U || routes.size() < tokens || hidden == 0U || intermediate == 0U ||
        hidden % kBlockWeights != 0U || intermediate % kBlockWeights != 0U ||
        input_size / hidden < tokens) {
        return false;
    }
    for (std::size_t token = 0; token < tokens; ++token) {
        if (routes[token].count > kMaxTopK) {
            return false;
        }
        for (std::size_t choice = 0; choice < routes[token].count; ++choice) {
            if (routes[token].expert[choice] >= model.expert_count() ||
                !std::isfinite(routes[token].weight[choice])) {
                return false;
            }
            const auto &expert = model.expert(routes[token].expert[choice]);
            if (expert.gate.rows() != intermediate || expert.gate.columns() != hidden ||
                expert.up.rows() != intermediate || expert.up.columns() != hidden ||
                expert.down.rows() != hidden || expert.down.columns() != intermediate) {
                return false;
            }
        }
    }
    return true;
}

[[nodiscard]] bool valid_arguments(const MoeModel &model, std::size_t input_size,
                                   std::size_t tokens, std::span<const Route> routes,
                                   std::span<float> output, const MoeWorkspace &workspace) noexcept {
    return tokens <= workspace.max_tokens() && workspace.hidden_size() == model.hidden_size() &&
           workspace.intermediate_size() == model.intermediate_size() &&
           valid_input(model, input_size, tokens, routes) && output.size() / model.hidden_size() >= tokens;
}

void forward_reference_impl(const MoeModel &model, std::span<const float> input, std::size_t tokens,
                            std::span<const Route> routes, std::span<float> output,
                            MoeWorkspace &workspace) noexcept {
    for (std::size_t token = 0; token < tokens; ++token) {
        const float *token_input = input.data() + token * model.hidden_size();
        float *token_output = output.data() + token * model.hidden_size();
        std::fill_n(token_output, model.hidden_size(), 0.0F);
        float *hidden = workspace.hidden_data() + token * model.intermediate_size();
        for (std::size_t choice = 0; choice < routes[token].count; ++choice) {
            const ExpertWeights &expert = model.expert(routes[token].expert[choice]);
            for (std::size_t row = 0; row < model.intermediate_size(); ++row) {
                const float gate = dot_iq1s_scalar(expert.gate.row_blocks(row), expert.gate.blocks_per_row(),
                                                  token_input);
                const float up = dot_iq1s_scalar(expert.up.row_blocks(row), expert.up.blocks_per_row(),
                                                token_input);
                hidden[row] = silu(gate) * up;
            }
            for (std::size_t row = 0; row < model.hidden_size(); ++row) {
                const float value = dot_iq1s_scalar(expert.down.row_blocks(row), expert.down.blocks_per_row(),
                                                   hidden);
                token_output[row] += routes[token].weight[choice] * value;
            }
        }
    }
}

struct BatchContext {
    const MoeModel *model;
    std::span<const float> input;
    std::span<const Route> routes;
    MoeWorkspace *workspace;
    SimdPath path;
    std::size_t tokens;
};

constexpr std::size_t kOutputTile = 64U;

void process_gate_up_tile(void *opaque, std::size_t task_index) noexcept {
    auto &context = *static_cast<BatchContext *>(opaque);
    const MoeModel &model = *context.model;
    MoeWorkspace &workspace = *context.workspace;
    const std::size_t hidden = model.hidden_size();
    const std::size_t intermediate = model.intermediate_size();
    const std::size_t tiles = (intermediate + kOutputTile - 1U) / kOutputTile;
    const std::size_t expert_index = task_index / tiles;
    const std::size_t tile = task_index % tiles;
    const std::size_t row_begin = tile * kOutputTile;
    const std::size_t row_end = std::min(row_begin + kOutputTile, intermediate);
    const std::size_t active_count = workspace.active_token_count(expert_index);
    if (active_count == 0U) return;
    const std::uint32_t *active_tokens = workspace.active_token_data(expert_index);
    const auto expert = view_of(model.expert(expert_index));
    for (std::size_t first = 0; first < active_count; first += TokenBatch::limit) {
        TokenBatch batch{context.path, std::min(TokenBatch::limit, active_count - first)};
        for (std::size_t slot = 0; slot < batch.count; ++slot) {
            const std::size_t token = active_tokens[first + slot];
            batch.inputs[slot] = context.input.data() + token * hidden;
            batch.outputs[slot] = workspace.expert_hidden_data(expert_index, token);
            if (context.path == SimdPath::AvxVnni) {
                batch.activations[slot] = workspace.input_activation_data(token);
            }
        }
        batch.gate_up(expert, row_begin, row_end);
    }
}

void process_hidden_quantize(void *opaque, std::size_t task_index) noexcept {
    auto &context = *static_cast<BatchContext *>(opaque);
    const std::size_t tokens = context.tokens;
    const std::size_t expert = task_index / tokens;
    const std::size_t token = task_index % tokens;
    MoeWorkspace &workspace = *context.workspace;
    const float *route_sum = workspace.route_sum_data() + expert * workspace.route_sum_stride();
    if (route_sum[token] == 0.0F) return;
    float *hidden = workspace.expert_hidden_data(expert, token);
    quantize_activations(std::span<const float>(hidden, context.model->intermediate_size()), 1U,
                         context.model->intermediate_size(),
                         std::span<Int8ActivationBlock>(
                             workspace.expert_hidden_activation_data(expert, token),
                             context.model->intermediate_size() / kActivationBlockWeights), true);
}

void process_down_tile(void *opaque, std::size_t task_index) noexcept {
    auto &context = *static_cast<BatchContext *>(opaque);
    const MoeModel &model = *context.model;
    MoeWorkspace &workspace = *context.workspace;
    const std::size_t hidden = model.hidden_size();
    const std::size_t tiles = (hidden + kOutputTile - 1U) / kOutputTile;
    const std::size_t expert_index = task_index / tiles;
    const std::size_t tile = task_index % tiles;
    const std::size_t row_begin = tile * kOutputTile;
    const std::size_t row_end = std::min(row_begin + kOutputTile, hidden);
    const std::size_t active_count = workspace.active_token_count(expert_index);
    if (active_count == 0U) return;
    const std::uint32_t *active_tokens = workspace.active_token_data(expert_index);
    const auto expert = view_of(model.expert(expert_index));
    float *expert_output = workspace.expert_buffer_data() +
                           expert_index * workspace.max_tokens() * hidden;
    for (std::size_t first = 0; first < active_count; first += TokenBatch::limit) {
        TokenBatch batch{context.path, std::min(TokenBatch::limit, active_count - first)};
        for (std::size_t slot = 0; slot < batch.count; ++slot) {
            const std::size_t token = active_tokens[first + slot];
            batch.inputs[slot] = workspace.expert_hidden_data(expert_index, token);
            batch.outputs[slot] = expert_output + token * hidden;
            if (context.path == SimdPath::AvxVnni) {
                batch.activations[slot] = workspace.expert_hidden_activation_data(expert_index, token);
            }
        }
        batch.down(expert, row_begin, row_end);
    }
}

bool forward_optimized_impl(const MoeModel &model, std::span<const float> input,
                            std::size_t tokens, std::span<const Route> routes,
                            std::span<float> output, MoeWorkspace &workspace,
                            SimdPath path) noexcept {
    if (model.expert_count() > 32U) {
        return false;
    }
    const bool use_avx2 = path != SimdPath::Scalar;
    if (path == SimdPath::AvxVnni) {
        const std::size_t hidden_blocks = model.hidden_size() / kActivationBlockWeights;
        for (std::size_t token = 0; token < tokens; ++token) {
            quantize_activations(input.subspan(token * model.hidden_size(), model.hidden_size()), 1U,
                                 model.hidden_size(),
                                 std::span<Int8ActivationBlock>(workspace.input_activation_data(token),
                                                                hidden_blocks), use_avx2);
        }
    }
    const std::size_t expert_count = model.expert_count();
    const std::size_t route_stride = workspace.route_sum_stride();
    std::fill_n(workspace.route_sum_data(), expert_count * route_stride, 0.0F);
    for (std::size_t token = 0; token < tokens; ++token) {
        for (std::size_t choice = 0; choice < routes[token].count; ++choice) {
            const std::size_t expert = routes[token].expert[choice];
            workspace.route_sum_data()[expert * route_stride + token] += routes[token].weight[choice];
        }
    }
    for (std::size_t expert = 0; expert < expert_count; ++expert) {
        const float *route_sum = workspace.route_sum_data() + expert * route_stride;
        std::uint32_t *active = workspace.active_token_data(expert);
        std::size_t active_count = 0U;
        for (std::size_t token = 0; token < tokens; ++token) {
            if (route_sum[token] != 0.0F) {
                active[active_count++] = static_cast<std::uint32_t>(token);
            }
        }
        workspace.set_active_token_count(expert, active_count);
    }
    std::fill_n(output.data(), tokens * model.hidden_size(), 0.0F);
    BatchContext context{&model, input, routes, &workspace, path, tokens};
    const std::size_t intermediate_tiles =
        (model.intermediate_size() + kOutputTile - 1U) / kOutputTile;
    const std::size_t hidden_tiles = (model.hidden_size() + kOutputTile - 1U) / kOutputTile;
    if ((intermediate_tiles != 0U && expert_count > std::numeric_limits<std::size_t>::max() /
                                             intermediate_tiles) ||
        (hidden_tiles != 0U && expert_count > std::numeric_limits<std::size_t>::max() /
                                     hidden_tiles)) {
        return false;
    }
    workspace.parallel_for(expert_count * intermediate_tiles, process_gate_up_tile, &context);
    if (path == SimdPath::AvxVnni) {
        if (tokens != 0U && expert_count > std::numeric_limits<std::size_t>::max() / tokens) {
            return false;
        }
        workspace.parallel_for(expert_count * tokens, process_hidden_quantize, &context);
    }
    workspace.parallel_for(expert_count * hidden_tiles, process_down_tile, &context);
    for (std::size_t expert = 0; expert < expert_count; ++expert) {
        const float *expert_output = workspace.expert_buffer_data() +
                                     expert * workspace.max_tokens() * model.hidden_size();
        const float *route_sum = workspace.route_sum_data() + expert * workspace.route_sum_stride();
        for (std::size_t token = 0; token < tokens; ++token) {
            float *token_output = output.data() + token * model.hidden_size();
            const float weight = route_sum[token];
            if (weight == 0.0F) {
                continue;
            }
            const float *source = expert_output + token * model.hidden_size();
            for (std::size_t row = 0; row < model.hidden_size(); ++row) {
                token_output[row] += weight * source[row];
            }
        }
    }
    return true;
}

} // namespace

QuantizedMatrix::QuantizedMatrix(std::size_t rows, std::size_t columns)
    : rows_(rows), columns_(columns),
      blocks_per_row_(columns % kBlockWeights == 0U ? columns / kBlockWeights : 0U),
      blocks_(checked_size(rows_, blocks_per_row_)) {}

const IQ1SBlock * QuantizedMatrix::row_blocks(std::size_t row) const noexcept {
    if (row >= rows_ || blocks_per_row_ == 0U) return nullptr;
    return blocks_.data() + row * blocks_per_row_;
}
IQ1SBlock * QuantizedMatrix::row_blocks(std::size_t row) noexcept {
    if (row >= rows_ || blocks_per_row_ == 0U) return nullptr;
    return blocks_.data() + row * blocks_per_row_;
}
void QuantizedMatrix::quantize(std::span<const float> row_major) noexcept {
    if (blocks_per_row_ == 0U || row_major.size() / columns_ < rows_) return;
    for (std::size_t row = 0; row < rows_; ++row) {
        quantize_iq1s(row_major.subspan(row * columns_, columns_),
                      std::span<IQ1SBlock>(row_blocks(row), blocks_per_row_));
    }
}

MoeModel::MoeModel(std::size_t hidden, std::size_t intermediate, std::size_t experts)
    : hidden_(hidden), intermediate_(intermediate), experts_() {
    experts_.reserve(experts);
    for (std::size_t index = 0; index < experts; ++index) experts_.emplace_back(hidden, intermediate);
}

MoeWorkspace::MoeWorkspace(std::size_t max_tokens, std::size_t hidden, std::size_t intermediate,
                           std::size_t threads)
    : max_tokens_(max_tokens), hidden_(hidden), intermediate_(intermediate),
      hidden_buffer_(checked_size(max_tokens, intermediate), 0.0F),
      input_buffer_(checked_size(max_tokens, hidden), 0.0F),
      activation_blocks_per_row_(std::max(hidden, intermediate) / kActivationBlockWeights),
      activation_buffer_(checked_size(max_tokens, activation_blocks_per_row_ * 2U)),
      expert_buffer_(checked_size(input_buffer_.size(), 32U), 0.0F),
      route_sum_(checked_size(max_tokens / 16U + (max_tokens % 16U != 0U), 16U * 32U), 0.0F),
      route_sum_stride_(route_sum_.size() / 32U),
      active_tokens_(checked_size(max_tokens, 32U), 0U),
      active_counts_(32U, 0U),
      expert_hidden_buffer_(checked_size(hidden_buffer_.size(), 32U), 0.0F),
      hidden_activation_buffer_(checked_size(max_tokens, activation_blocks_per_row_ * 32U)),
      pool_(std::make_unique<ThreadPool>(threads)) {}

MoeWorkspace::~MoeWorkspace() = default;
std::size_t MoeWorkspace::thread_count() const noexcept { return pool_->thread_count(); }
void MoeWorkspace::parallel_for(std::size_t task_count, ParallelTask task, void *context) noexcept {
    pool_->run(task_count, task, context);
}

bool gated_mlp_forward(const MoeModel &model, std::span<const float> input, std::size_t tokens,
                      std::span<const Route> routes, std::span<float> output,
                      MoeWorkspace &workspace) noexcept {
    if (!valid_arguments(model, input.size(), tokens, routes, output, workspace)) return false;
    const SimdPath path = selected_simd_path();
    if (path == SimdPath::Scalar) {
        forward_reference_impl(model, input, tokens, routes, output, workspace);
        return true;
    }
    return forward_optimized_impl(model, input, tokens, routes, output, workspace, path);
}

bool gated_mlp_forward_bf16(const MoeModel &model, std::span<const std::uint16_t> input,
                            std::size_t tokens, std::span<const Route> routes,
                            std::span<float> output, MoeWorkspace &workspace) noexcept {
    if (!valid_arguments(model, input.size(), tokens, routes, output, workspace)) return false;
    for (std::size_t index = 0; index < tokens * model.hidden_size(); ++index) {
        workspace.input_data()[index] = bf16_to_fp32(input[index]);
    }
    return gated_mlp_forward(model,
                             std::span<const float>(workspace.input_data(), tokens * model.hidden_size()),
                             tokens, routes, output, workspace);
}

bool reference_moe_forward(const MoeModel &model, std::span<const float> input,
                           std::size_t tokens, std::span<const Route> routes,
                           std::span<float> output, MoeWorkspace &workspace) noexcept {
    if (!valid_arguments(model, input.size(), tokens, routes, output, workspace)) return false;
    forward_reference_impl(model, input, tokens, routes, output, workspace);
    return true;
}

std::vector<float> dequantize_matrix(const QuantizedMatrix &matrix) {
    std::vector<float> result(checked_size(matrix.rows(), matrix.columns()));
    if (matrix.columns() % kBlockWeights != 0U) return {};
    for (std::size_t row = 0; row < matrix.rows(); ++row) {
        dequantize_iq1s(std::span<const IQ1SBlock>(matrix.row_blocks(row), matrix.blocks_per_row()),
                        std::span<float>(result.data() + row * matrix.columns(), matrix.columns()));
    }
    return result;
}

std::vector<float> explicit_moe_forward(const MoeModel &model, std::span<const float> input,
                                        std::size_t tokens, std::span<const Route> routes) {
    if (!valid_input(model, input.size(), tokens, routes)) return {};
    std::vector<std::vector<float>> gate(model.expert_count());
    std::vector<std::vector<float>> up(model.expert_count());
    std::vector<std::vector<float>> down(model.expert_count());
    for (std::size_t expert = 0; expert < model.expert_count(); ++expert) {
        gate[expert] = dequantize_matrix(model.expert(expert).gate);
        up[expert] = dequantize_matrix(model.expert(expert).up);
        down[expert] = dequantize_matrix(model.expert(expert).down);
    }
    std::vector<float> result(tokens * model.hidden_size(), 0.0F);
    std::vector<float> hidden(model.intermediate_size());
    for (std::size_t token = 0; token < tokens; ++token) {
        const float *token_input = input.data() + token * model.hidden_size();
        for (std::size_t choice = 0; choice < routes[token].count; ++choice) {
            const std::size_t expert = routes[token].expert[choice];
            if (expert >= model.expert_count()) return {};
            for (std::size_t row = 0; row < model.intermediate_size(); ++row) {
                float gate_value = 0.0F;
                float up_value = 0.0F;
                const float *gate_row = gate[expert].data() + row * model.hidden_size();
                const float *up_row = up[expert].data() + row * model.hidden_size();
                for (std::size_t column = 0; column < model.hidden_size(); ++column) {
                    gate_value += gate_row[column] * token_input[column];
                    up_value += up_row[column] * token_input[column];
                }
                hidden[row] = silu(gate_value) * up_value;
            }
            for (std::size_t row = 0; row < model.hidden_size(); ++row) {
                const float *down_row = down[expert].data() + row * model.intermediate_size();
                float value = 0.0F;
                for (std::size_t column = 0; column < model.intermediate_size(); ++column) {
                    value += down_row[column] * hidden[column];
                }
                result[token * model.hidden_size() + row] += routes[token].weight[choice] * value;
            }
        }
    }
    return result;
}

} // namespace iq1s_moe
