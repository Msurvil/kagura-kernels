#include "support.hpp"
#include "prefill/planner.hpp"
#include "prefill/rows.hpp"

#include <array>
#include <limits>

int main() {
    using prefill::Status;
    using Planner = prefill::LoadBalancedBucketPlanner;
    test::Fixture f({2, 8, 2});
    f.ids = {1, 2, 3, 4};
    const auto untouched = f;
    for (const auto bad : std::array<prefill::Shape, 5>{
             {{4097, 8, 1}, {1, 7, 1}, {1, 257, 1}, {1, 8, 0}, {0, 8, 9}}}) {
        CHECK(prefill::group(bad, f.ids, f.weights, f.storage()).status == Status::invalid_shape);
    }
    CHECK(prefill::group(f.shape, {}, f.weights, f.storage()).status == Status::insufficient_storage);
    CHECK(prefill::group(f.shape, f.ids, {}, f.storage()).status == Status::insufficient_storage);
    for (int i = 0; i < 5; ++i) {
        auto out = f.storage();
        switch (i) {
        case 0: out.expert_offsets = out.expert_offsets.first(8); break;
        case 1: out.active_experts = out.active_experts.first(3); break;
        case 2: out.token_indices = out.token_indices.first(3); break;
        case 3: out.gate_weights = out.gate_weights.first(3); break;
        case 4: out.slot_ranks = out.slot_ranks.first(3); break;
        }
        const auto result = prefill::group(f.shape, f.ids, f.weights, out);
        CHECK(result.status == Status::insufficient_storage && result.buckets.expert_offsets.empty());
    }
    f.ids.back() = 8;
    CHECK(prefill::group(f.shape, f.ids, f.weights, f.storage()).status == Status::invalid_expert);
    CHECK(f.offsets == untouched.offsets && f.active == untouched.active && f.tokens == untouched.tokens);
    CHECK(f.gates == untouched.gates && f.ranks == untouched.ranks);

    f.ids.back() = 4;
    const auto b = f.run();
    std::array<prefill::Worker, Planner::max_workers + 1> workers{};
    std::array<prefill::Tile, 4> tiles{};
    auto two = std::span(workers).first(2);
    CHECK(Planner::plan(b, {}, tiles).status == Status::invalid_workers);
    CHECK(Planner::plan(b, workers, tiles).status == Status::invalid_workers);
    two[0].load = 17;
    CHECK(Planner::plan(b, two, std::span(tiles).first(3)).status == Status::insufficient_storage);
    CHECK(two[0].load == 17 && tiles[0].end == 0);
    CHECK(Planner::plan(b, two, tiles).status == Status::ok);

    std::array<float, 4> tokens{};
    std::array<float, 8> grouped{};
    CHECK(prefill::gather(b, 0, tokens, grouped) == Status::invalid_width);
    constexpr auto huge = (std::numeric_limits<std::size_t>::max)();
    CHECK(prefill::gather(b, huge, tokens, grouped) == Status::invalid_width);
    CHECK(prefill::gather(b, huge / 8 + 1, tokens, grouped) == Status::insufficient_storage);
    CHECK(prefill::gather(b, 2, std::span(tokens).first(3), grouped) == Status::insufficient_storage);
    auto short_rows = std::span(grouped).first(7);
    CHECK(prefill::gather(b, 2, tokens, short_rows) == Status::insufficient_storage);
    CHECK(prefill::restore_slots(b, 2, grouped, tokens) == Status::insufficient_storage);
    CHECK(prefill::scatter_add(b, 2, short_rows, tokens) == Status::insufficient_storage);
    CHECK(prefill::scatter_add(b, 2, grouped, std::span(tokens).first(3)) == Status::insufficient_storage);

    grouped.fill(123.0f);
    f.tokens.back() = 2;
    CHECK(prefill::gather(b, 2, tokens, grouped) == Status::invalid_buckets);
    CHECK(grouped.front() == 123.0f);
    f.tokens.back() = 1;
    f.ranks.back() = 2;
    CHECK(prefill::scatter_add(b, 2, grouped, tokens) == Status::invalid_buckets);
    CHECK(tokens.front() == 0.0f);
    f.ranks.back() = 1;
    f.offsets[3] = 9;
    CHECK(Planner::plan(b, two, tiles).status == Status::invalid_buckets);
    f.offsets[3] = 2;
    f.active[0] = 255;
    CHECK(Planner::plan(b, two, tiles).status == Status::invalid_buckets);
    CHECK(prefill::gather(b, 2, tokens, grouped) == Status::invalid_buckets);
}
