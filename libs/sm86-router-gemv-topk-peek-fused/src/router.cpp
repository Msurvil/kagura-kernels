// SPDX-License-Identifier: MIT
#include "router_fused/router.hpp"
#include "scoring.hpp"

#include <cmath>

namespace router_fused {
namespace {

bool valid_router(const Router& router) noexcept {
    return router.matrix && std::isfinite(router.routed_scaling_factor) &&
           router.routed_scaling_factor >= 0.0f &&
           ((router.mode == ScoringMode::Softmax && !router.correction_bias) ||
            router.mode == ScoringMode::SigmoidBias);
}

// Match the device warp's four accumulators per lane and binary shuffle tree.
// The contiguous inner loop also allows CPU vectorization without reassociation.
float dot(const float* x, const float* row) noexcept {
    alignas(64) float partial[128]{};
    for (int i = 0; i < hidden; i += 128) {
        for (int j = 0; j < 128; ++j) {
            partial[j] += x[i + j] * row[i + j];
        }
    }
    for (int stride = 64; stride != 0; stride /= 2) {
        for (int j = 0; j < stride; ++j) {
            partial[j] += partial[j + stride];
        }
    }
    return partial[0];
}

void route_row(const float* x, const Router& router, int experts, int k, Route* out) noexcept {
    struct Candidate {
        float rank;
        float logit;
        std::uint32_t id;
    };
    Candidate best[max_peek_k]{};
    int count = 0;
    for (int id = 0; id < experts; ++id) {
        const float logit = dot(x, router.matrix + id * hidden);
        const float rank = detail::rank_score(router, logit, id);
        // Visit IDs in increasing order. Strict insertion retains earlier ties.
        if (count == k && rank <= best[k - 1].rank) {
            continue;
        }
        if (count < k) {
            ++count;
        }
        int pos = count - 1;
        while (pos > 0 && rank > best[pos - 1].rank) {
            best[pos] = best[pos - 1];
            --pos;
        }
        best[pos] = {rank, logit, static_cast<std::uint32_t>(id)};
    }

    float shift = detail::exponent(router.mode, best[0].logit);
    for (int i = 1; i < k; ++i) {
        shift = std::fmax(shift, detail::exponent(router.mode, best[i].logit));
    }
    float sums[max_peek_k]{};
    for (int i = 0; i < k; ++i) {
        sums[i] = detail::mass(router.mode, best[i].logit, shift);
        out[i] = {best[i].id, sums[i]};
    }
    for (int stride = 4; stride != 0; stride /= 2) {
        for (int i = 0; i < stride; ++i) {
            sums[i] += sums[i + stride];
        }
    }
    for (int i = 0; i < k; ++i) {
        out[i].weight = (out[i].weight / sums[0]) * router.routed_scaling_factor;
    }
}

}  // namespace

bool valid(const Request& r) noexcept {
    return r.inputs && valid_router(r.current) && valid_router(r.peek) &&
           r.tokens >= 1 && r.tokens <= max_tokens &&
           (r.experts == 64 || r.experts == 256 || r.experts == max_experts) &&
           r.k_peek >= current_k && r.k_peek <= max_peek_k;
}

bool route_cpu(const Request& r, Mailbox& mailbox) noexcept {
    if (!valid(r)) {
        return false;
    }
    for (int m = 0; m < r.tokens; ++m) {
        Route* row = mailbox.routes + m * (current_k + r.k_peek);
        const float* x = r.inputs + m * hidden;
        route_row(x, r.current, r.experts, current_k, row);
        route_row(x, r.peek, r.experts, r.k_peek, row + current_k);
    }
    std::atomic_ref<std::uint32_t> doorbell(mailbox.sequence);
    const auto next = detail::next_sequence(doorbell.load(std::memory_order_relaxed));
    doorbell.store(next, std::memory_order_release);
    return true;
}

}  // namespace router_fused
