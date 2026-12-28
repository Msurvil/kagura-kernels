// Copyright (c) 2026 Cleanroom Contributors
// SPDX-License-Identifier: MIT
#include "iq1s_moe/moe.hpp"
#include "simd_internal.hpp"
#include "thread_pool.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace iq1s_moe {
namespace {

[[nodiscard]] float dot_iq1s_scalar(const IQ1SBlock *blocks, std::size_t block_count,
                                    const float *input) noexcept {
    float sum = 0.0F;
    for (std::size_t block_index = 0; block_index < block_count; ++block_index) {
        const IQ1SBlock &block = blocks[block_index];
        const float super_scale = fp16_to_fp32(block.d);
        for (std::size_t group = 0; group < kGroupsPerBlock; ++group) {
            const std::size_t sub_block = group / 4U;
            const float scale = super_scale * block_group_scale(block, sub_block);
            const float delta = block_group_delta(block, sub_block);
            const auto &grid = kStandardGrid[grid_index(block, group)];
            const std::size_t offset = block_index * kBlockWeights + group * kGroupWeights;
            for (std::size_t element = 0; element < kGroupWeights; ++element) {
                sum += scale * (static_cast<float>(grid[element]) + delta) * input[offset + element];
            }
        }
    }
    return sum;
}

[[nodiscard]] float dot_iq1s(const IQ1SBlock *blocks, std::size_t block_count,
                             const float *input, const Int8ActivationBlock *activation,
                             SimdPath path) noexcept {
#if defined(IQ1S_HAVE_AVXVNNI)
    if (path == SimdPath::AvxVnni && activation != nullptr) {
        return dot_iq1s_vnni(blocks, block_count, activation);
    }
#else
    (void)activation;
#endif
    if (path == SimdPath::Avx2Fma) {
        return dot_iq1s_avx2(blocks, block_count, input);
    }
    return dot_iq1s_scalar(blocks, block_count, input);
}

[[nodiscard]] float silu(float value) noexcept {
    return value / (1.0F + std::exp(-value));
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

void process_expert(void *opaque, std::size_t expert_index) noexcept {
    auto &context = *static_cast<BatchContext *>(opaque);
    const MoeModel &model = *context.model;
    MoeWorkspace &workspace = *context.workspace;
    const std::size_t hidden = model.hidden_size();
    const std::size_t intermediate = model.intermediate_size();
    const std::size_t max_tokens = workspace.max_tokens();
    float *expert_output = workspace.expert_buffer_data() + expert_index * max_tokens * hidden;
    float *route_sum = workspace.route_sum_data() + expert_index * workspace.route_sum_stride();
    const ExpertWeights &expert = model.expert(expert_index);
    for (std::size_t token = 0; token < context.tokens; ++token) {
        float weight_sum = 0.0F;
        for (std::size_t choice = 0; choice < context.routes[token].count; ++choice) {
            if (context.routes[token].expert[choice] == expert_index) {
                weight_sum += context.routes[token].weight[choice];
            }
        }
        route_sum[token] = weight_sum;
        float *token_output = expert_output + token * hidden;
        std::fill_n(token_output, hidden, 0.0F);
        if (weight_sum == 0.0F) {
            continue;
        }
        const float *token_input = context.input.data() + token * hidden;
        const Int8ActivationBlock *input_activation =
            context.path == SimdPath::AvxVnni ? workspace.input_activation_data(token) : nullptr;
        float *hidden_values = workspace.expert_hidden_data(expert_index, token);
        for (std::size_t row = 0; row < intermediate; ++row) {
            const float gate = dot_iq1s(expert.gate.row_blocks(row), expert.gate.blocks_per_row(),
                                       token_input, input_activation, context.path);
            const float up = dot_iq1s(expert.up.row_blocks(row), expert.up.blocks_per_row(),
                                     token_input, input_activation, context.path);
            hidden_values[row] = silu(gate) * up;
        }
        Int8ActivationBlock *hidden_activation = nullptr;
        if (context.path == SimdPath::AvxVnni) {
            hidden_activation = workspace.expert_hidden_activation_data(expert_index, token);
            quantize_activations(std::span<const float>(hidden_values, intermediate), 1U, intermediate,
                                 std::span<Int8ActivationBlock>(
                                     hidden_activation,
                                     intermediate / kActivationBlockWeights), true);
        }
        for (std::size_t row = 0; row < hidden; ++row) {
            token_output[row] = dot_iq1s(expert.down.row_blocks(row), expert.down.blocks_per_row(),
                                         hidden_values, hidden_activation, context.path);
        }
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
    std::fill_n(output.data(), tokens * model.hidden_size(), 0.0F);
    BatchContext context{&model, input, routes, &workspace, path, tokens};
    workspace.parallel_for(model.expert_count(), process_expert, &context);
    for (std::size_t expert = 0; expert < model.expert_count(); ++expert) {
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
