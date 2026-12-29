#pragma once

#include "longctx/arena.hpp"
#include "longctx/index.hpp"

namespace longctx {

// Single-head scaled dot-product attention. Both methods write the weighted
// value vector and return block probability masses in traversal order.
class AttentionWorkspace {
public:
    explicit AttentionWorkspace(std::size_t max_tokens);

    std::span<const float> dense(const ElasticKvArena::ReadView& view,
                                 std::span<const float> query, std::span<float> output,
                                 Backend backend = Backend::automatic);
    std::span<const float> sparse(const ElasticKvArena::ReadView& view,
                                  std::span<const float> query, std::span<const BlockId> ids,
                                  std::span<float> output, Backend backend = Backend::automatic);

private:
    std::span<const float> run(const ElasticKvArena::ReadView& view, std::span<const float> query,
                               std::span<const BlockId> ids, bool dense, std::span<float> output,
                               Backend backend);
    std::vector<float> logits_, masses_;
    std::vector<unsigned char> seen_;
};

} // namespace longctx
