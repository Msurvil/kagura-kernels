// SPDX-License-Identifier: MIT
#include "kernels.hpp"

#include <algorithm>

#if defined(MOE_ROUTE_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace moe_route {
namespace {

using std::size_t;
using std::uint32_t;

bool detect_avx2() noexcept {
#if !defined(MOE_ROUTE_HAS_AVX2)
    return false;
#elif defined(_MSC_VER)
    int regs[4]{};
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuidex(regs, 1, 0);
    constexpr int avx_osxsave = (1 << 28) | (1 << 27);
    if ((regs[2] & avx_osxsave) != avx_osxsave || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    // GCC and Clang include OS support for XMM/YMM state in this test.
    return __builtin_cpu_supports("avx2");
#endif
}

const detail::Kernels* resolve(Backend backend) noexcept {
    if (backend == Backend::Auto) backend = best_backend();
    if (backend == Backend::Scalar) return &detail::scalar;
#ifdef MOE_ROUTE_HAS_AVX2
    if (backend == Backend::AVX2 && best_backend() == Backend::AVX2) return &detail::avx2;
#endif
    return nullptr;
}

bool valid_shape(size_t tokens, size_t k, size_t experts) noexcept {
    return tokens >= 1 && tokens <= 32 && k >= 1 && k <= experts &&
           experts <= std::numeric_limits<uint32_t>::max();
}

Status validate(size_t input, size_t tokens, TopK options, size_t output,
                Workspace workspace) noexcept {
    if (!tokens || input % tokens || !valid_shape(tokens, options.k, input / tokens) ||
        !std::isfinite(options.routed_scaling_factor) || options.routed_scaling_factor < 0) {
        return Status::InvalidArgument;
    }
    if (output / tokens < options.k || workspace.scores.size() < input / tokens) {
        return Status::InsufficientBuffer;
    }
    return Status::Ok;
}

// Delay division until after selection. The common softmax denominator
// cancels entirely when renormalizing the selected experts.
void finish(const float* raw, Route* out, TopK options, double denominator) noexcept {
    if (options.renormalize) {
        denominator = 0;
        for (size_t i = 0; i < options.k; ++i) {
            denominator += std::max(0.0f, raw[out[i].expert_id]);
        }
    }
    const double scale = denominator > 0 ? options.routed_scaling_factor / denominator : 0;
    for (size_t i = 0; i < options.k; ++i) {
        out[i].weight = static_cast<float>(std::max(0.0f, raw[out[i].expert_id]) * scale);
    }
}

double sum_mass(const float* raw, size_t n) noexcept {
    double sums[4]{};
    for (size_t i = 0; i < n; ++i) sums[i % 4] += std::max(0.0f, raw[i]);
    return (sums[0] + sums[1]) + (sums[2] + sums[3]);
}

detail::Candidates select_groups(const detail::Kernels& kernels, Workspace workspace,
                                 size_t experts, Grouping config, const float* bias) noexcept {
    const auto [count, winners, m] = config;
    float* raw = workspace.scores.data();
    if (count == winners) return {raw, bias, nullptr, 1, experts};

    const size_t width = experts / count;
    GroupScore* groups = workspace.groups.data();
    for (size_t g = 0; g < count; ++g) {
        const size_t start = g * width;
        const double score = kernels.group_score(raw + start, bias ? bias + start : nullptr,
                                                 width, m, raw + experts);
        groups[g] = {static_cast<uint32_t>(g), score};
    }
    std::partial_sort(groups, groups + winners, groups + count, [](GroupScore a, GroupScore b) {
        return a.score > b.score || (a.score == b.score && a.group_id < b.group_id);
    });
    std::sort(groups, groups + winners, [](GroupScore a, GroupScore b) {
        return a.group_id > b.group_id;
    });
    return {raw, bias, groups, winners, width};
}

} // namespace

Backend best_backend() noexcept {
    static const Backend selected = detect_avx2() ? Backend::AVX2 : Backend::Scalar;
    return selected;
}

bool backend_available(Backend backend) noexcept {
    return resolve(backend) != nullptr;
}

Status route_softmax_topk(std::span<const float> logits, TopK options,
                          std::span<Route> output, Workspace workspace, Backend backend) noexcept {
    return route_softmax_topk_batch(logits, 1, options, output, workspace, backend);
}

Status route_softmax_topk_batch(std::span<const float> logits, size_t tokens, TopK options,
                                std::span<Route> output, Workspace workspace, Backend backend) noexcept {
    const Status status = validate(logits.size(), tokens, options, output.size(), workspace);
    if (status != Status::Ok) return status;
    const auto* kernels = resolve(backend);
    if (!kernels) return Status::UnsupportedBackend;
    const size_t experts = logits.size() / tokens;
    float* raw = workspace.scores.data();
    for (size_t row = 0; row < tokens; ++row) {
        Route* out = output.data() + row * options.k;
        kernels->softmax(logits.data() + row * experts, raw, experts);
        kernels->select({raw, nullptr, nullptr, 1, experts}, out, options.k);
        finish(raw, out, options, options.renormalize ? 0 : sum_mass(raw, experts));
    }
    return Status::Ok;
}

Status route_sigmoid_grouped_topk(std::span<const float> logits, TopK options, Grouping grouping,
                                  std::span<const float> correction_bias, std::span<Route> output,
                                  Workspace workspace, Backend backend) noexcept {
    return route_sigmoid_grouped_topk_batch(logits, 1, options, grouping, correction_bias,
                                            output, workspace, backend);
}

Status route_sigmoid_grouped_topk_batch(
    std::span<const float> logits, size_t tokens, TopK options, Grouping grouping,
    std::span<const float> correction_bias, std::span<Route> output,
    Workspace workspace, Backend backend) noexcept {
    const Status status = validate(logits.size(), tokens, options, output.size(), workspace);
    if (status != Status::Ok) return status;
    const size_t experts = logits.size() / tokens;
    const auto [count, winners, m] = grouping;
    if (!count || experts % count || !winners || winners > count ||
        !m || m > experts / count || options.k > winners * (experts / count) ||
        (!correction_bias.empty() && correction_bias.size() != experts)) {
        return Status::InvalidArgument;
    }
    if (workspace.groups.size() < count ||
        (m > 2 && workspace.scores.size() - experts < m)) {
        return Status::InsufficientBuffer;
    }
    const auto* kernels = resolve(backend);
    if (!kernels) return Status::UnsupportedBackend;
    const float* bias = correction_bias.empty() ? nullptr : correction_bias.data();
    if (bias && !kernels->finite_bias(bias, experts)) return Status::InvalidArgument;

    float* raw = workspace.scores.data();
    for (size_t row = 0; row < tokens; ++row) {
        Route* out = output.data() + row * options.k;
        kernels->sigmoid(logits.data() + row * experts, raw, experts);
        kernels->select(select_groups(*kernels, workspace, experts, grouping, bias), out, options.k);
        finish(raw, out, options, 1.0);
    }
    return Status::Ok;
}

Status build_expert_csr(std::span<const Route> routes, size_t tokens, size_t k, size_t experts,
                        std::span<size_t> offsets, std::span<uint32_t> token_indices) noexcept {
    if (!valid_shape(tokens, k, experts) || routes.size() % tokens || routes.size() / tokens != k) {
        return Status::InvalidArgument;
    }
    if (offsets.size() <= experts || token_indices.size() < routes.size()) {
        return Status::InsufficientBuffer;
    }
    for (const Route& route : routes) {
        if (route.expert_id >= experts) return Status::InvalidArgument;
    }

    // Inclusive ends become starts as we fill each bucket backwards.
    std::fill_n(offsets.data(), experts, size_t{0});
    for (const Route& route : routes) ++offsets[route.expert_id];
    for (size_t i = 1; i < experts; ++i) offsets[i] += offsets[i - 1];
    offsets[experts] = routes.size();
    for (size_t t = tokens; t-- > 0;) {
        for (size_t j = k; j-- > 0;) {
            const uint32_t id = routes[t * k + j].expert_id;
            token_indices[--offsets[id]] = static_cast<uint32_t>(t);
        }
    }
    return Status::Ok;
}

} // namespace moe_route
