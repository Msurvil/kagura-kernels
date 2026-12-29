// SPDX-License-Identifier: MIT
#include <moe_load_balance_router/router.hpp>

#include <algorithm>
#include <cmath>

namespace moe {
namespace {

Status validate(const Batch& b, Routes in, DispatchBuffers out) noexcept {
    if (b.top_k == 0 || b.top_k > b.experts || b.ep_ranks == 0 ||
        b.ep_ranks > b.experts || !std::isfinite(b.capacity_factor) ||
        b.capacity_factor < 0.0 ||
        (b.policy != Policy::DROP_OVERFLOW && b.policy != Policy::DROPLESS_MEGABLOCKS &&
         b.policy != Policy::REROUTE_OVERFLOW)) {
        return Status::invalid_argument;
    }
    if (b.tokens > npos / b.top_k || b.experts == npos || b.ep_ranks > npos / b.ep_ranks) {
        return Status::size_overflow;
    }
    const Index n = b.tokens * b.top_k;
    if (in.expert_ids.size() != n || in.weights.size() != n ||
        (in.source_ranks.size() != b.tokens && !(in.source_ranks.empty() && b.ep_ranks == 1))) {
        return Status::invalid_argument;
    }
    if (out.offsets.size() < b.experts + 1 || out.offered_load.size() < b.experts ||
        out.packed_tokens.size() < n || out.packed_routes.size() < n ||
        out.packed_weights.size() < n || out.unpermute.size() < n ||
        (b.policy != Policy::DROPLESS_MEGABLOCKS && out.overflow.size() < n) ||
        out.send_counts.size() < b.ep_ranks * b.ep_ranks || out.scratch.size() < b.experts) {
        return Status::buffer_too_small;
    }
    for (Index r = 0; r < n; ++r) {
        if (in.expert_ids[r] >= b.experts || !std::isfinite(in.weights[r])) {
            return Status::invalid_route;
        }
    }
    for (Index rank : in.source_ranks) {
        if (rank >= b.ep_ranks) {
            return Status::invalid_route;
        }
    }
    return Status::ok;
}

Index capacity(const Batch& b, Index n) noexcept {
    const double experts = static_cast<double>(b.experts);
    if (b.policy == Policy::DROPLESS_MEGABLOCKS || b.capacity_factor >= experts) {
        return n;
    }
    const double routes = static_cast<double>(n);
    const double cap = std::ceil(b.capacity_factor * routes / experts);
    return cap >= routes ? n : static_cast<Index>(cap);
}

// At this point offsets[1..E] holds counts and unpermute holds tentative destinations.
// Reserve all direct hits before resolving any overflow, including later tokens.
void reroute(const Batch& b, DispatchBuffers out, DispatchResult& result) noexcept {
    auto counts = out.offsets.subspan(1, b.experts);
    auto used_by = out.scratch.first(b.experts);
    std::fill(used_by.begin(), used_by.end(), npos);
    Index full = 0;
    for (Index count : counts) {
        full += static_cast<Index>(count == result.capacity);
    }
    Index previous = npos;
    for (Overflow& record : out.overflow.first(result.overflow_count)) {
        if (full == b.experts) {
            break;
        }
        const Index token = record.route / b.top_k;
        if (token != previous) {
            for (Index e : out.unpermute.subspan(token * b.top_k, b.top_k)) {
                if (e != npos) {
                    used_by[e] = token;
                }
            }
            previous = token;
        }
        Index best = npos;
        Index lowest = result.capacity;
        for (Index e = 0; e < b.experts; ++e) {
            if (counts[e] < lowest && used_by[e] != token) {
                best = e;
                lowest = counts[e];
                if (lowest == 0) {
                    break;
                }
            }
        }
        if (best != npos) {
            used_by[best] = token;
            record.replacement = best;
            out.unpermute[record.route] = best;
            ++counts[best];
            full += static_cast<Index>(counts[best] == result.capacity);
            --result.dropped;
        }
    }
}

double percentage(Index count, Index total) noexcept {
    return total == 0 ? 0.0 : 100.0 * static_cast<double>(count) / static_cast<double>(total);
}

// Initialize offsets[e+1] to expert e's start. Advancing that cursor as we
// scatter leaves it at the exclusive end, yielding the final CSR in place.
void prepare_scatter(const Batch& b, DispatchBuffers out, DispatchResult& result) noexcept {
    const Index base = b.experts / b.ep_ranks;
    const Index extra = b.experts % b.ep_ranks;
    Index* owner = out.scratch.data();
    for (Index rank = 0; rank < b.ep_ranks; ++rank) {
        owner = std::fill_n(owner, base + static_cast<Index>(rank < extra), rank);
    }

    const double mean = static_cast<double>(result.packed) / static_cast<double>(b.experts);
    double squared_deviations = 0.0;
    Index maximum = 0;
    Index start = 0;
    out.offsets[0] = 0;
    for (Index e = 0; e < b.experts; ++e) {
        const Index count = out.offsets[e + 1];
        maximum = std::max(maximum, count);
        const double delta = static_cast<double>(count) - mean;
        squared_deviations += delta * delta;
        out.offsets[e + 1] = start;
        start += count;
    }
    if (result.packed != 0) {
        result.telemetry.max_to_mean_ratio = static_cast<double>(maximum) / mean;
        result.telemetry.cv = std::sqrt(squared_deviations / static_cast<double>(b.experts)) / mean;
    }
}

} // namespace

DispatchResult pack_moe_dispatch(const Batch& b, Routes in, DispatchBuffers out) noexcept {
    DispatchResult result;
    result.status = validate(b, in, out);
    if (result.status != Status::ok) {
        return result;
    }
    const Index n = b.tokens * b.top_k;
    result.capacity = capacity(b, n);
    std::fill_n(out.offered_load.begin(), b.experts, Index{0});
    for (Index r = 0; r < n; ++r) {
        const Index e = in.expert_ids[r];
        if (out.offered_load[e]++ < result.capacity) {
            out.unpermute[r] = e;
        } else {
            out.unpermute[r] = npos;
            out.overflow[result.overflow_count++] = {r, e, npos};
        }
    }
    for (Index e = 0; e < b.experts; ++e) {
        out.offsets[e + 1] = std::min(out.offered_load[e], result.capacity);
    }
    result.dropped = result.overflow_count;
    if (b.policy == Policy::REROUTE_OVERFLOW && result.overflow_count != 0) {
        reroute(b, out, result);
    }
    result.packed = n - result.dropped;
    prepare_scatter(b, out, result);

    const auto owner = out.scratch.first(b.experts);
    std::fill_n(out.send_counts.begin(), b.ep_ranks * b.ep_ranks, Index{0});
    Index r = 0;
    for (Index t = 0; t < b.tokens; ++t) {
        const Index row = in.source_ranks.empty() ? 0 : in.source_ranks[t] * b.ep_ranks;
        bool kept = false;
        for (Index slot = 0; slot < b.top_k; ++slot, ++r) {
            const Index e = out.unpermute[r];
            if (e == npos) {
                continue;
            }
            kept = true;
            const Index p = out.offsets[e + 1]++;
            out.packed_tokens[p] = t;
            out.packed_routes[p] = r;
            out.packed_weights[p] = in.weights[r];
            out.unpermute[r] = p;
            ++out.send_counts[row + owner[e]];
        }
        result.dropped_tokens += static_cast<Index>(!kept);
    }
    result.telemetry.dropped_route_pct = percentage(result.dropped, n);
    result.telemetry.dropped_token_pct = percentage(result.dropped_tokens, b.tokens);
    return result;
}

Status scatter_tokens(std::span<const float> tokens, Index width,
                      std::span<const Index> packed_tokens, std::span<float> packed) noexcept {
    if (width == 0 || tokens.size() % width != 0) {
        return Status::invalid_argument;
    }
    if (packed.size() / width < packed_tokens.size()) {
        return Status::buffer_too_small;
    }
    const Index rows = tokens.size() / width;
    for (Index t : packed_tokens) {
        if (t >= rows) {
            return Status::invalid_route;
        }
    }
    for (Index p = 0; p < packed_tokens.size(); ++p) {
        std::copy_n(tokens.data() + packed_tokens[p] * width, width, packed.data() + p * width);
    }
    return Status::ok;
}

Status gather_weighted_sum(std::span<const float> expert_outputs, Index width, Index top_k,
                           std::span<const Index> unpermute,
                           std::span<const float> packed_weights, std::span<float> tokens) noexcept {
    if (width == 0 || top_k == 0 || unpermute.size() % top_k != 0) {
        return Status::invalid_argument;
    }
    const Index rows = unpermute.size() / top_k;
    if (tokens.size() / width < rows) {
        return Status::buffer_too_small;
    }
    const Index available = std::min(expert_outputs.size() / width, packed_weights.size());
    for (Index p : unpermute) {
        if (p != npos && p >= available) {
            return Status::invalid_route;
        }
    }
    for (Index t = 0; t < rows; ++t) {
        float* dst = tokens.data() + t * width;
        std::fill_n(dst, width, 0.0F);
        for (Index p : unpermute.subspan(t * top_k, top_k)) {
            if (p == npos) {
                continue;
            }
            const float* src = expert_outputs.data() + p * width;
            const float weight = packed_weights[p];
            for (Index c = 0; c < width; ++c) {
                dst[c] += weight * src[c];
            }
        }
    }
    return Status::ok;
}

Status update_bias(BiasState& state, std::span<const Index> load, float gamma, float bound) noexcept {
    if (load.empty() || load.size() != state.bias.size() ||
        load.size() != state.cumulative_load.size() || !std::isfinite(gamma) || gamma < 0.0F ||
        !std::isfinite(bound) || bound < 0.0F) {
        return Status::invalid_argument;
    }
    constexpr auto limit = std::numeric_limits<std::uint64_t>::max();
    if (state.steps == limit) {
        return Status::size_overflow;
    }
    std::uint64_t total = 0;
    for (Index e = 0; e < load.size(); ++e) {
        if (!std::isfinite(state.bias[e])) {
            return Status::invalid_argument;
        }
        if (load[e] > limit - total || load[e] > limit - state.cumulative_load[e]) {
            return Status::size_overflow;
        }
        total += load[e];
    }
    // Compare to the exact rational mean, even for counts above 2^53.
    const auto floor_mean = total / load.size();
    const bool fractional = total % load.size() != 0;
    for (Index e = 0; e < load.size(); ++e) {
        const bool below = load[e] < floor_mean || (fractional && load[e] == floor_mean);
        const float change = load[e] > floor_mean ? -gamma : (below ? gamma : 0.0F);
        const double updated = static_cast<double>(state.bias[e]) + change;
        state.bias[e] = static_cast<float>(std::clamp<double>(updated, -bound, bound));
        state.cumulative_load[e] += load[e];
    }
    ++state.steps;
    return Status::ok;
}

} // namespace moe
