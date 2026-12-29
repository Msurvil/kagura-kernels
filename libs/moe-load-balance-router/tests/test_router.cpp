// SPDX-License-Identifier: MIT
#include <moe_load_balance_router/router.hpp>

#include "../support/storage.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <numeric>
#include <random>
#include <string_view>
#include <vector>

namespace {

using moe::Batch;
using moe::Index;
using moe::npos;
using moe::Policy;
using moe::Status;
using support::Storage;

[[noreturn]] void fail(int line, const char* expression) {
    std::cerr << "test_router.cpp line " << line << " failed " << expression << '\n';
    std::exit(EXIT_FAILURE);
}

// Keep checks enabled in optimized builds.
#define CHECK(expr) do { if (!(expr)) fail(__LINE__, #expr); } while (false)

bool close(double x, double y) {
    return std::abs(x - y) <= 1e-10;
}

void round_trip() {
    constexpr Batch b{5, 3, 5, 2, 0.01, Policy::DROPLESS_MEGABLOCKS};
    constexpr Index n = b.tokens * b.top_k;
    constexpr Index width = 5;
    const std::array<Index, n> ids{3,1,0, 2,0,1, 1,3,2, 3,0,1, 0,1,3};
    const std::array<Index, b.tokens> ranks{0,1,1,0,1};
    std::array<float, n> weights{};
    for (Index r = 0; r < n; ++r) {
        weights[r] = r % 3 == 1 ? 0.5F : 0.25F;
    }
    Storage s(n, b.experts, b.ep_ranks);
    auto buffers = s.buffers();
    buffers.overflow = {};
    const auto result = pack_moe_dispatch(b, {ids, weights, ranks}, buffers);
    CHECK(result.status == Status::ok && result.packed == n && result.overflow_count == 0);
    CHECK(s.offsets == std::vector<Index>({0,4,9,11,15,15}));
    for (Index p = 0; p < n; ++p) {
        CHECK(s.unpermute[s.packed_routes[p]] == p);
        CHECK(s.packed_tokens[p] == s.packed_routes[p] / b.top_k);
    }
    std::array<float, b.tokens * width> tokens{}, output{};
    std::iota(tokens.begin(), tokens.end(), -12.0F);
    std::array<float, n * width> packed{}, expert{};
    CHECK(moe::scatter_tokens(tokens, width, s.packed_tokens, packed) == Status::ok);
    // First run identity experts, then add an expert-specific offset so that
    // mixing up two slots of a token cannot silently pass the round-trip check.
    for (int pass = 0; pass < 2; ++pass) {
        for (Index e = 0; e < b.experts; ++e) {
            for (Index j = s.offsets[e] * width; j < s.offsets[e + 1] * width; ++j) {
                expert[j] = packed[j] + static_cast<float>(pass) * static_cast<float>(e);
            }
        }
        CHECK(moe::gather_weighted_sum(expert, width, b.top_k, s.unpermute,
                                       s.packed_weights, output) == Status::ok);
        if (pass == 0) {
            CHECK(output == tokens);
        } else {
            for (Index j = 0; j < tokens.size(); ++j) {
                float expected = tokens[j];
                for (Index k = 0; k < b.top_k; ++k) {
                    const Index r = j / width * b.top_k + k;
                    expected += weights[r] * static_cast<float>(ids[r]);
                }
                CHECK(output[j] == expected);
            }
        }
    }
}

constexpr std::array<Index, 8> hot_ids{0,1, 0,2, 0,1, 0,1};
constexpr std::array<float, 8> hot_weights{.25F,.75F, .25F,.75F, .25F,.75F, .25F,.75F};
constexpr std::array<Index, 4> hot_ranks{0,1,0,1};
constexpr moe::Routes hot{hot_ids, hot_weights, hot_ranks};

void capacity() {
    Batch b{4, 2, 4, 2, 0.75, Policy::DROP_OVERFLOW};
    Storage s(8, 4, 2);
    const auto result = pack_moe_dispatch(b, hot, s.buffers());
    CHECK(result.status == Status::ok && result.capacity == 2);
    CHECK(result.packed == 5 && result.dropped == 3 && result.overflow_count == 3);
    CHECK(result.dropped_tokens == 1);
    CHECK(s.offered_load == std::vector<Index>({4,3,1,0}));
    CHECK(s.offsets == std::vector<Index>({0,2,4,5,5}));
    CHECK(s.unpermute == std::vector<Index>({0,2,1,4,npos,3,npos,npos}));
    CHECK(s.send_counts == std::vector<Index>({3,0,1,1}));
    CHECK(s.overflow[0].route == 4 && s.overflow[1].route == 6 && s.overflow[2].route == 7);
    CHECK(close(result.telemetry.dropped_token_pct, 25.0));
    CHECK(close(result.telemetry.dropped_route_pct, 37.5));
    CHECK(close(result.telemetry.max_to_mean_ratio, 1.6));
    CHECK(close(result.telemetry.cv, std::sqrt(0.6875) / 1.25));

    const std::array<float, 5> ones{1,1,1,1,1};
    std::array<float, 4> output{};
    CHECK(moe::gather_weighted_sum(ones, 1, 2, s.unpermute, s.packed_weights, output) == Status::ok);
    CHECK((output == std::array<float, 4>{1,1,.75F,0}));

    b.capacity_factor = 0;
    const auto empty = pack_moe_dispatch(b, hot, s.buffers());
    CHECK(empty.packed == 0 && empty.dropped == 8 && empty.dropped_tokens == 4);
    CHECK(empty.telemetry.dropped_token_pct == 100.0 && empty.telemetry.cv == 0.0);
    CHECK(moe::gather_weighted_sum({}, 1, 2, s.unpermute, {}, output) == Status::ok);
    CHECK((output == std::array<float, 4>{}));
    b.capacity_factor = std::numeric_limits<double>::max();
    CHECK(pack_moe_dispatch(b, hot, s.buffers()).packed == 8);
}

void reroute() {
    Batch b{4, 2, 4, 2, 1.0, Policy::REROUTE_OVERFLOW};
    Storage s(8, 4, 2);
    const auto result = pack_moe_dispatch(b, hot, s.buffers());
    CHECK(result.status == Status::ok && result.packed == 8);
    CHECK(result.overflow_count == 3 && result.dropped == 0);
    CHECK(s.overflow[0].replacement == 3 && s.overflow[1].replacement == 2 &&
          s.overflow[2].replacement == 3);
    CHECK(s.offsets == std::vector<Index>({0,2,4,6,8}));
    CHECK(s.packed_routes == std::vector<Index>({0,2,1,5,3,6,4,7}));
    CHECK(s.send_counts == std::vector<Index>({3,1,1,3}));
    CHECK(result.telemetry.max_to_mean_ratio == 1.0 && result.telemetry.cv == 0.0);
    b.capacity_factor = 0.5;
    const auto tight = pack_moe_dispatch(b, hot, s.buffers());
    CHECK(tight.overflow_count == 5 && tight.packed == 4 && tight.dropped == 4);
    CHECK(s.overflow[0].replacement == 3 && s.overflow[1].replacement == npos);

    // A later direct request gets priority over an earlier overflow.
    const std::array<Index, 3> ids{0,0,1};
    const std::array<float, 3> weights{1,1,1};
    b = {3, 1, 3, 1, 1.0, Policy::REROUTE_OVERFLOW};
    CHECK(pack_moe_dispatch(b, {ids, weights}, s.buffers()).packed == 3);
    CHECK(s.overflow[0].replacement == 2);
}

void telemetry() {
    constexpr Batch b{5, 2, 7, 3, 1.0, Policy::DROPLESS_MEGABLOCKS};
    const std::array<Index, 10> ids{0,2, 1,5, 4,6, 3,1, 5,6};
    const std::array<float, 10> weights{};
    const std::array<Index, 5> ranks{0,2,0,1,2};
    Storage s(10, 7, 3);
    const auto result = pack_moe_dispatch(b, {ids, weights, ranks}, s.buffers());
    CHECK(result.status == Status::ok);
    CHECK(s.send_counts == std::vector<Index>({2,1,1, 1,1,0, 1,0,3}));
    CHECK(std::accumulate(s.send_counts.begin(), s.send_counts.end(), Index{0}) ==
          b.tokens * b.top_k);
    CHECK(close(result.telemetry.max_to_mean_ratio, 1.4));
    CHECK(close(result.telemetry.cv, std::sqrt(0.12)));
    const auto empty = moe::pack_moe_dispatch({0, 1, 7, 3}, {}, s.buffers());
    CHECK(empty.status == Status::ok && empty.packed == 0);
    CHECK(empty.telemetry.cv == 0.0 && empty.telemetry.max_to_mean_ratio == 0.0);
    CHECK(empty.telemetry.dropped_token_pct == 0.0 && empty.telemetry.dropped_route_pct == 0.0);
    CHECK(s.send_counts == std::vector<Index>(9, 0) && s.offsets == std::vector<Index>(8, 0));
}

void bias() {
    constexpr Batch b{256, 1, 4, 1, 1.0, Policy::DROPLESS_MEGABLOCKS};
    std::array<float, b.experts> biases{};
    std::array<std::uint64_t, b.experts> totals{};
    moe::BiasState state{biases, totals};
    std::array<Index, b.tokens> ids{};
    std::array<float, b.tokens> weights{};
    weights.fill(1.0F);
    Storage s(b.tokens, b.experts, 1);
    double initial = 0.0;
    double tail = 0.0;
    for (int step = 0; step < 500; ++step) {
        // Equally spaced centers, with a fixed logit advantage for lower IDs.
        for (Index t = 0; t < b.tokens; ++t) {
            const float x = (static_cast<float>(t) + 0.5F) / 64.0F;
            float best = -std::numeric_limits<float>::infinity();
            for (Index e = 0; e < b.experts; ++e) {
                const float distance = x - (static_cast<float>(e) + 0.5F);
                const float score = -distance * distance - 1.5F * static_cast<float>(e) + biases[e];
                if (score > best) {
                    best = score;
                    ids[t] = e;
                }
            }
        }
        const auto result = pack_moe_dispatch(b, {ids, weights}, s.buffers());
        CHECK(result.status == Status::ok);
        if (step == 0) {
            initial = result.telemetry.max_to_mean_ratio;
        }
        if (step >= 450) {
            tail += result.telemetry.max_to_mean_ratio / 50.0;
        }
        CHECK(update_bias(state, s.offered_load, 0.03125F, 3.0F) == Status::ok);
    }
    std::cout << "max/mean at step 1 = " << initial << ", last 50 mean = " << tail << '\n';
    CHECK(initial >= 1.7 && tail <= 1.05 && tail < initial);
    CHECK(state.steps == 500);
    CHECK(std::accumulate(totals.begin(), totals.end(), std::uint64_t{0}) == 500 * b.tokens);

    biases = {};
    totals = {};
    state.steps = 0;
    CHECK(update_bias(state, std::array<Index, 4>{2,1,1,0}, 0.25F, 0.375F) == Status::ok);
    CHECK((biases == std::array<float, 4>{-.25F,0,0,.25F}));
    CHECK(update_bias(state, std::array<Index, 4>{2,1,2,0}, 0.25F, 0.375F) == Status::ok);
    CHECK((biases == std::array<float, 4>{-.375F,.25F,-.25F,.375F}));
    CHECK((totals == std::array<std::uint64_t, 4>{4,2,3,0}));
    CHECK(state.steps == 2);
}

void validation() {
    const Batch b{4, 2, 4, 2};
    Storage s(8, 4, 2);
    auto out = s.buffers();
    s.offsets[0] = 42;
    out.scratch = out.scratch.first(3);
    CHECK(pack_moe_dispatch(b, hot, out).status == Status::buffer_too_small);
    out = s.buffers();
    out.overflow = {};
    CHECK(pack_moe_dispatch(b, hot, out).status == Status::buffer_too_small);
    out = s.buffers();
    CHECK(pack_moe_dispatch(b, {hot_ids, hot_weights}, out).status == Status::invalid_argument);
    auto ids = hot_ids;
    ids.back() = 4;
    CHECK(pack_moe_dispatch(b, {ids, hot_weights, hot_ranks}, out).status == Status::invalid_route);
    auto ranks = hot_ranks;
    ranks.back() = 2;
    CHECK(pack_moe_dispatch(b, {hot_ids, hot_weights, ranks}, out).status == Status::invalid_route);
    auto weights = hot_weights;
    weights.back() = std::numeric_limits<float>::quiet_NaN();
    CHECK(pack_moe_dispatch(b, {hot_ids, weights, hot_ranks}, out).status == Status::invalid_route);
    CHECK(pack_moe_dispatch({npos, 2, 4}, {}, out).status == Status::size_overflow);
    CHECK(pack_moe_dispatch({0, 1, npos - 1, npos - 1}, {}, out).status == Status::size_overflow);
    CHECK(pack_moe_dispatch({4, 0, 4}, hot, out).status == Status::invalid_argument);
    CHECK(pack_moe_dispatch({4, 2, 4, 0}, hot, out).status == Status::invalid_argument);
    CHECK(pack_moe_dispatch({4, 2, 4, 2, -1.0}, hot, out).status == Status::invalid_argument);
    CHECK(s.offsets[0] == 42);

    std::array<float, 2> dst{42,42};
    const std::array<Index, 2> map{0,8};
    CHECK(moe::scatter_tokens(hot_weights, 0, map, dst) == Status::invalid_argument);
    CHECK(moe::scatter_tokens(hot_weights, 2, map, dst) == Status::buffer_too_small);
    CHECK(moe::scatter_tokens(hot_weights, 1, map, dst) == Status::invalid_route);
    CHECK(moe::gather_weighted_sum(hot_weights, 1, 1, map, hot_weights, dst) == Status::invalid_route);
    CHECK(moe::gather_weighted_sum({}, 1, 0, {}, {}, {}) == Status::invalid_argument);
    CHECK(dst[0] == 42);

    std::array<float, 2> biases{};
    constexpr auto limit = std::numeric_limits<std::uint64_t>::max();
    std::array<std::uint64_t, 2> counts{0,limit};
    moe::BiasState state{biases, counts};
    CHECK(update_bias(state, map, -1.0F, 1.0F) == Status::invalid_argument);
    CHECK(update_bias(state, map, 0.5F, 1.0F) == Status::size_overflow);
    CHECK(biases[0] == 0 && state.steps == 0 && counts[1] == limit);
}

// Reference model uses per-expert buckets and searches each token's destinations
// directly. Compare both permutations, every overflow record and every EP cell.
void fuzz() {
    std::mt19937 rng(0x435352u);
    const auto draw = [&](Index size) -> Index { return rng() % size; };
    constexpr std::array policies{Policy::DROP_OVERFLOW, Policy::DROPLESS_MEGABLOCKS,
                                  Policy::REROUTE_OVERFLOW};
    for (Index trial = 0; trial < 5000; ++trial) {
        const Index e_count = 1 + draw(16);
        const Index quarters = draw(10);
        const Batch b{draw(33), 1 + draw(std::min(Index{8}, e_count)), e_count,
                      1 + draw(e_count), static_cast<double>(quarters) / 4.0,
                      policies[trial % policies.size()]};
        const Index n = b.tokens * b.top_k;
        const Index cap = b.policy == Policy::DROPLESS_MEGABLOCKS ? n :
            std::min(n, (n * quarters + 4 * e_count - 1) / (4 * e_count));
        std::vector<Index> ids(n), ranks(b.tokens);
        std::vector<float> weights(n);
        for (Index& rank : ranks) {
            rank = draw(b.ep_ranks);
        }
        for (Index r = 0; r < n; ++r) {
            // Include repeated requests and highly skewed batches.
            ids[r] = trial % 4 == 0 && draw(3) != 0 ? 0 : draw(e_count);
            weights[r] = static_cast<float>(draw(17)) / 16.0F;
        }
        Storage s(n, e_count, b.ep_ranks);
        const auto result = pack_moe_dispatch(b, {ids, weights, ranks}, s.buffers());
        CHECK(result.status == Status::ok && result.capacity == cap);

        std::vector<Index> offered(e_count), accepted(e_count), destinations(n, npos);
        std::vector<Index> overflow;
        for (Index r = 0; r < n; ++r) {
            ++offered[ids[r]];
            if (accepted[ids[r]] < cap) {
                destinations[r] = ids[r];
                ++accepted[ids[r]];
            } else {
                overflow.push_back(r);
            }
        }
        CHECK(offered == s.offered_load && overflow.size() == result.overflow_count);
        Index dropped = 0;
        for (Index i = 0; i < overflow.size(); ++i) {
            const Index r = overflow[i];
            if (b.policy == Policy::REROUTE_OVERFLOW) {
                const auto token = std::span(destinations).subspan(r - r % b.top_k, b.top_k);
                Index best = npos;
                for (Index e = 0; e < e_count; ++e) {
                    if (accepted[e] < cap && (best == npos || accepted[e] < accepted[best]) &&
                        std::find(token.begin(), token.end(), e) == token.end()) {
                        best = e;
                    }
                }
                if (best != npos) {
                    destinations[r] = best;
                    ++accepted[best];
                }
            }
            dropped += static_cast<Index>(destinations[r] == npos);
            CHECK(s.overflow[i].route == r && s.overflow[i].requested_expert == ids[r]);
            CHECK(s.overflow[i].replacement == destinations[r]);
        }
        CHECK(result.dropped == dropped && result.packed == n - dropped);
        std::vector<Index> owner;
        for (Index rank = 0; rank < b.ep_ranks; ++rank) {
            const Index count = e_count / b.ep_ranks + (rank < e_count % b.ep_ranks ? 1u : 0u);
            owner.insert(owner.end(), count, rank);
        }
        std::vector<Index> sends(b.ep_ranks * b.ep_ranks);
        std::vector<std::vector<Index>> buckets(e_count);
        std::vector<float> expected(b.tokens);
        Index lost = 0;
        for (Index t = 0; t < b.tokens; ++t) {
            bool kept = false;
            for (Index r = t * b.top_k; r < (t + 1) * b.top_k; ++r) {
                const Index e = destinations[r];
                if (e == npos) {
                    CHECK(s.unpermute[r] == npos);
                } else {
                    kept = true;
                    buckets[e].push_back(r);
                    ++sends[ranks[t] * b.ep_ranks + owner[e]];
                    expected[t] += weights[r] * static_cast<float>(r + 1);
                }
            }
            if (!kept) {
                ++lost;
            }
        }
        CHECK(sends == s.send_counts && result.dropped_tokens == lost);
        CHECK(std::accumulate(sends.begin(), sends.end(), Index{0}) == result.packed);
        std::vector<float> expert(result.packed), gathered(b.tokens);
        Index p = 0;
        for (Index e = 0; e < e_count; ++e) {
            CHECK(s.offsets[e] == p && buckets[e].size() <= cap);
            for (Index r : buckets[e]) {
                CHECK(s.packed_tokens[p] == r / b.top_k && s.packed_routes[p] == r);
                CHECK(s.packed_weights[p] == weights[r] && s.unpermute[r] == p);
                expert[p++] = static_cast<float>(r + 1);
            }
        }
        CHECK(s.offsets.back() == p && p == result.packed);
        CHECK(moe::gather_weighted_sum(expert, 1, b.top_k, s.unpermute,
                                       s.packed_weights, gathered) == Status::ok);
        CHECK(gathered == expected);
    }
    std::cout << "5000 randomized batches passed\n";
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        return EXIT_FAILURE;
    }
    const std::string_view suite = argv[1];
    if (suite == "round_trip") round_trip();
    else if (suite == "capacity") capacity();
    else if (suite == "reroute") reroute();
    else if (suite == "telemetry") telemetry();
    else if (suite == "bias") bias();
    else if (suite == "validation") validation();
    else if (suite == "fuzz") fuzz();
    else return EXIT_FAILURE;
    return EXIT_SUCCESS;
}
