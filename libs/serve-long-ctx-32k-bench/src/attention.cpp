#include "longctx/attention.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace longctx {

AttentionWorkspace::AttentionWorkspace(std::size_t max_tokens)
    : logits_(max_tokens), masses_(block_count(max_tokens)), seen_(masses_.size()) {}

std::span<const float> AttentionWorkspace::dense(const ElasticKvArena::ReadView& view,
                                                 std::span<const float> query, std::span<float> output,
                                                 Backend backend) {
    return run(view, query, {}, true, output, backend);
}

std::span<const float> AttentionWorkspace::sparse(const ElasticKvArena::ReadView& view,
                                                  std::span<const float> query,
                                                  std::span<const BlockId> ids,
                                                  std::span<float> output, Backend backend) {
    return run(view, query, ids, false, output, backend);
}

std::span<const float> AttentionWorkspace::run(const ElasticKvArena::ReadView& view,
                                               std::span<const float> query,
                                               std::span<const BlockId> ids, bool dense,
                                               std::span<float> output, Backend backend) {
    const auto width = view.dimension();
    if (query.size() != width || output.size() != width) {
        throw std::invalid_argument("attention dimension mismatch");
    }
    if (view.size() > logits_.size()) throw std::length_error("attention workspace too short");
    if (!dense) {
        // Reset only the requested entries so validation is linear in the budget.
        for (auto id : ids) {
            if (id >= view.pages()) throw std::out_of_range("attention block outside context");
            seen_[id] = 0;
        }
        for (auto id : ids) {
            if (seen_[id]) throw std::invalid_argument("duplicate attention block");
            seen_[id] = 1;
        }
    }
    const auto count = dense ? view.pages() : ids.size();
    const auto page_at = [&](std::size_t i) { return view.page(dense ? i : ids[i]); };
    const float scale = 1.0f / std::sqrt(static_cast<float>(width));
    float maximum = -std::numeric_limits<float>::infinity();
    std::size_t offset = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const auto page = page_at(i);
        std::span<float> scores(logits_.data() + offset, page.tokens);
        score_rows(query, page.keys, scores, backend);
        for (float& score : scores) {
            if (!std::isfinite(score)) throw std::domain_error("nonfinite attention score");
            score *= scale;
            maximum = std::max(maximum, score);
        }
        offset += page.tokens;
    }

    std::fill(output.begin(), output.end(), 0.0f);
    if (!count) return {};
    double total = 0;
    offset = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const auto page = page_at(i);
        double mass = 0;
        for (std::size_t t = 0; t < page.tokens; ++t) {
            const float weight = std::exp(logits_[offset++] - maximum);
            mass += weight;
            const auto* value = page.values.data() + t * width;
            for (std::size_t d = 0; d < width; ++d) output[d] += weight * value[d];
        }
        total += mass;
        masses_[i] = static_cast<float>(mass);
    }
    const float inverse = static_cast<float>(1.0 / total);
    for (auto& x : output) x *= inverse;
    for (std::size_t i = 0; i < count; ++i) masses_[i] *= inverse;
    return {masses_.data(), count};
}

} // namespace longctx
