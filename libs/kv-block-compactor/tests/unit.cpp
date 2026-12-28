// SPDX-License-Identifier: MIT
#include "check.hpp"

#include <cmath>
#include <initializer_list>
#include <iostream>
#include <string_view>
#include <utility>

namespace {

using namespace test;

template<class Error, class Function>
void rejects(Function action) {
    try {
        action();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("missing expected exception");
}

Pool make_pool(std::size_t capacity, std::vector<std::vector<BlockId>> sequences) {
    return {std::vector<BlockFlags>(capacity), std::move(sequences)};
}

void analyzer() {
    auto p = make_pool(12, {{1, 2, 5}, {1, 8}, {}});
    p.blocks[6].pinned = true;
    p.blocks[9].immutable = true;
    const auto stats = analyze(p);
    CHECK(stats.live_blocks == 4 && stats.free_blocks == 6);
    CHECK(stats.refcounts == std::vector<std::size_t>{0, 2, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0});
    CHECK(stats.free_spans == std::vector<FreeSpan>{{0, 1}, {3, 2}, {7, 1}, {10, 2}});
    CHECK(stats.high_watermark == 9 && stats.reclaimable_tail_blocks == 2);
    CHECK(std::abs(stats.fragmentation_ratio - 2.0 / 3) < 1e-12);

    const auto empty = analyze(make_pool(4, {{}}));
    CHECK(!empty.high_watermark && empty.reclaimable_tail_blocks == 4);
    CHECK(empty.fragmentation_ratio == 0 && empty.free_spans == std::vector<FreeSpan>{{0, 4}});
    const auto full = analyze(make_pool(2, {{1, 0}}));
    CHECK(full.fragmentation_ratio == 0 && full.free_spans.empty());
    CHECK(analyze({}).free_blocks == 0 && !analyze({}).high_watermark);
    CHECK(plan_compaction({}, 0).steps.empty());
    CHECK(plan_remap({}, {}).steps.empty());
    CHECK(plan_compaction(make_pool(4, {}), 0).steps.empty());
}

void single() {
    const auto p = make_pool(10, {{2, 7, 0, 9}});
    const auto plan = plan_compaction(p, 5);
    CHECK(plan.copy_count() == 2 && !plan.scratch && plan.steps.size() == 1);
    CHECK(plan.steps.front().operations == std::vector<Operation>{
        Copy{9, 1}, UpdateMapping{0, 3, 1}, Copy{7, 3}, UpdateMapping{0, 1, 3}});
    const auto result = execute(p, plan, make_pool(10, {{2, 3, 0, 1}}));
    CHECK(analyze(result.pool).reclaimable_tail_blocks == 6);
    CHECK(plan_compaction(result.pool, 4).steps.empty());
    CHECK(plan_compaction(p, 10).steps.empty());
}

void shared() {
    const auto p = make_pool(9, {{8, 4, 2}, {8, 4, 6}, {8, 4, 8}});
    const auto plan = plan_compaction(p, 4, 1);
    CHECK(plan.copy_count() == 3 && plan.steps.size() == 3);
    const auto result = execute(p, plan, make_pool(9, {{0, 3, 2}, {0, 3, 1}, {0, 3, 0}}), 1);
    CHECK(analyze(result.pool).refcounts[0] == 4);
    CHECK(analyze(result.pool).refcounts[3] == 3);
}

void pinned() {
    auto p = make_pool(7, {{1, 6, 5}});
    p.blocks[0].pinned = true;
    p.blocks[1].pinned = true;
    p.blocks[3].immutable = true;
    const auto plan = plan_compaction(p, 5);
    execute(p, plan, make_pool(7, {{1, 2, 4}}));
    CHECK(plan_remap(p, std::array{Relocation{1, 1}}).steps.empty());
    CHECK(plan_write(p, 0, 0).steps.empty());
    rejects<std::runtime_error>([&] { (void)plan_compaction(p, 4); });
    p.blocks[6].pinned = true;
    rejects<std::runtime_error>([&] { (void)plan_compaction(p, 6); });
    p.blocks[6].pinned = false;
    p.blocks[5].immutable = true;
    rejects<std::runtime_error>([&] { (void)plan_compaction(p, 5); });
    rejects<std::invalid_argument>([&] { (void)plan_remap(p, std::array{Relocation{1, 2}}); });
    rejects<std::invalid_argument>([&] { (void)plan_remap(p, std::array{Relocation{6, 3}}); });
    auto only_reserved = make_pool(5, {});
    only_reserved.blocks[4].pinned = true;
    rejects<std::runtime_error>([&] { (void)plan_compaction(only_reserved, 4); });
}

void cycles() {
    const auto p = make_pool(6, {{0, 1, 2, 3, 4, 5}, {3, 2}});
    std::array<Relocation, 6> moves{{{0, 1}, {1, 0}, {2, 4}, {4, 3}, {3, 2}, {5, 5}}};
    const auto plan = plan_remap(p, moves);
    CHECK(plan.scratch == 6 && plan.copy_count() == 7);
    CHECK(plan.steps.size() == 1 && plan.steps.front().operations.size() == 12);
    CHECK(std::get<SwapViaScratch>(plan.steps[0].operations[0]) == SwapViaScratch{0, 1});
    const auto expected = make_pool(6, {{1, 0, 4, 2, 3, 5}, {2, 4}});
    execute(p, plan, expected);
    std::reverse(moves.begin(), moves.end());
    CHECK(plan_remap(p, moves) == plan);
    for (std::size_t budget = 1; budget <= 7; ++budget) {
        const auto batched = plan_remap(p, moves, budget);
        CHECK(batched.copy_count() == 7);
        execute(p, batched, expected, budget);
    }
}

void tight() {
    const auto p = make_pool(7, {{0, 1, 2, 3, 5, 6}});
    execute(p, plan_compaction(p, 6), make_pool(7, {{0, 1, 2, 3, 5, 4}}));
    const std::array<Relocation, 6> moves{{{0, 1}, {1, 2}, {2, 0}, {3, 4}, {5, 3}, {6, 5}}};
    const auto batched = plan_remap(p, moves, 1);
    CHECK(batched.scratch == 6 && batched.copy_count() == 7);
    CHECK(std::get<Copy>(batched.steps[0].operations[0]) == Copy{3, 4});
    execute(p, batched, make_pool(7, {{1, 2, 0, 4, 3, 5}}), 1);
    const auto path = plan_remap(p, std::span{moves}.last(3));
    CHECK(!path.scratch && path.copy_count() == 3);
    execute(p, path, make_pool(7, {{0, 1, 2, 4, 3, 5}}));
}

void incremental() {
    const auto p = make_pool(12, {{7, 8, 9, 10, 11}, {7, 8}});
    const auto plan = plan_compaction(p, 5, 2);
    CHECK(plan.steps.size() == 3 && plan.copy_count() == 5);
    CHECK(plan.steps[0].copies == 2 && plan.steps[1].copies == 2 && plan.steps[2].copies == 1);
    execute(p, plan, make_pool(12, {{4, 3, 2, 1, 0}, {4, 3}}), 2);

    const auto shared_pool = make_pool(3, {{0, 1, 2}, {0, 1}});
    const std::array<Relocation, 3> moves{{{0, 1}, {1, 2}, {2, 0}}};
    const auto cycle = plan_remap(shared_pool, moves, 1);
    CHECK(cycle.steps.size() == 4 && cycle.steps[0].operations.size() == 2);
    CHECK(std::get<Copy>(cycle.steps[0].operations[0]) == Copy{2, 3});
    execute(shared_pool, cycle, make_pool(3, {{1, 2, 0}, {1, 2}}), 1);
}

void cow() {
    auto p = make_pool(5, {{4, 2}, {4, 3}});
    p.blocks[0].immutable = true;
    CHECK(plan_write(p, 0, 1).steps.empty());
    const auto plan = plan_write(p, 1, 0);
    CHECK(plan.copy_count() == 1);
    auto result = execute(p, plan, make_pool(5, {{4, 2}, {1, 3}}));
    result.bytes[1].fill(0);
    CHECK(result.read(0, 0) == page(4) && result.read(1, 0) != page(4));
    p.blocks[2].immutable = true;
    execute(p, plan_write(p, 0, 1), make_pool(5, {{4, 1}, {4, 3}}));
    p.blocks[4].pinned = true;
    rejects<std::runtime_error>([&] { (void)plan_write(p, 0, 0); });
    rejects<std::runtime_error>([] { (void)plan_write(make_pool(1, {{0}, {0}}), 0, 0); });
}

void invalid() {
    const auto p = make_pool(4, {{0, 1, 2}});
    rejects<std::invalid_argument>([] { (void)analyze(make_pool(1, {{1}})); });
    rejects<std::invalid_argument>([] { (void)plan_compaction(make_pool(2, {{2}}), 2); });
    rejects<std::invalid_argument>([&] { (void)plan_compaction(p, 5); });
    rejects<std::invalid_argument>([&] { (void)plan_compaction(p, 4, 0); });
    rejects<std::invalid_argument>([&] { (void)plan_remap(p, {}, 0); });
    rejects<std::invalid_argument>([&] { (void)plan_write(p, 1, 0); });
    rejects<std::invalid_argument>([&] { (void)plan_write(p, 0, 3); });
    rejects<std::runtime_error>([&] { (void)plan_compaction(p, 2); });
    for (const auto& bad : std::vector<std::vector<Relocation>>{
             {{0, 1}}, {{0, 3}, {0, 1}}, {{0, 3}, {1, 3}}, {{3, 0}}, {{0, 4}}, {{4, 0}},
             {{0, 0}, {1, 0}}, {{1, 2}, {0, 1}}}) {
        rejects<std::invalid_argument>([&] { (void)plan_remap(p, bad); });
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        CHECK(argc == 2);
        const std::string_view name = argv[1];
        for (const auto& [key, test_case] : std::initializer_list<std::pair<std::string_view, void(*)()>>{
                 {"analyzer", analyzer}, {"single", single}, {"shared", shared}, {"pinned", pinned},
                 {"cycles", cycles}, {"tight", tight}, {"incremental", incremental},
                 {"cow", cow}, {"invalid", invalid}}) {
            if (key == name) {
                test_case();
                return 0;
            }
        }
        throw std::runtime_error("unknown test");
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
