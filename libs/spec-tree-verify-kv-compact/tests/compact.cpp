#include "spec_tree_kv/spec_tree_kv.hpp"
#include "check.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <iterator>
#include <vector>

using namespace spec_tree_kv;

namespace {

void simulate(std::span<const Slot> draft, std::span<const NodeId> path,
              std::size_t bytes = 37) {
    constexpr std::size_t base = 3, slots_per_page = 4, pages = 8;
    constexpr auto capacity = slots_per_page * pages;
    std::array<std::uint8_t, capacity> occupied{};
    std::fill_n(occupied.begin(), base, 1);
    for (Slot s : draft) {
        occupied[s] = 1;
    }
    occupied.back() = 1; // Unrelated live slot.
    std::vector<std::byte> pool(capacity * bytes);
    for (std::size_t i = 0; i < pool.size(); ++i) {
        pool[i] = static_cast<std::byte>((i * 7 + i / bytes * 13 + i / 17) & 255);
    }
    // Snapshot oracle, independent of the in-place schedule.
    auto expected_pool = pool;
    auto expected_occupied = occupied;
    for (Slot s : draft) {
        expected_occupied[s] = 0;
    }
    for (std::size_t i = 0; i < path.size(); ++i) {
        const auto dst = base + i;
        const auto src = draft[path[i]];
        std::copy_n(pool.data() + src * bytes, bytes, expected_pool.data() + dst * bytes);
        expected_occupied[dst] = 1;
    }
    CompactionPlan plan;
    CHECK(plan_compaction(base, draft, path, occupied, plan) == Status::ok);
    CHECK(plan.old_prefix() == base && plan.new_prefix() == base + path.size());
    CHECK(plan.move_count() <= path.size());
    auto releases = occupied;
    for (std::size_t i = 0; i < plan.release_count(); ++i) {
        const auto s = plan.released(i);
        CHECK(s < capacity && releases[s] && !expected_occupied[s]);
        releases[s] = 0;
    }
    CHECK(compact_kv_slots(pool, bytes, plan) == Status::ok);
    CHECK(pool == expected_pool);
    CHECK(commit_slots(occupied, plan) == Status::ok);
    CHECK(occupied == expected_occupied);
    for (std::size_t i = plan.new_prefix(); i < capacity; ++i) {
        CHECK(releases[i] == occupied[i]);
    }
}

} // namespace

void kv_rollback() {
    const Slot draft[]{3, 4, 5, 6, 7, 8, 23, 26, 16, 17, 11, 10, 15, 18, 22, 24};
    simulate(draft, {}); // Full rollback.
    simulate({}, {});
    const NodeId identity[]{0, 1, 2, 3, 4, 5};
    const NodeId cycle[]{1, 2, 3, 4, 5, 0};
    const NodeId chain[]{1, 2, 3, 4, 5, 15};
    const NodeId mixed[]{1, 0, 15, 4, 5, 3};
    for (std::size_t width : {1, 15, 16, 127, 4096, 65537}) {
        simulate(draft, identity, width);
        simulate(draft, cycle, width);
        simulate(draft, chain, width);
        simulate(draft, mixed, width);
    }
    const Slot sparse[]{22, 14, 15, 5, 7, 11};
    simulate(sparse, cycle);
}

void kv_permutations() {
    const Slot draft[]{3, 4, 5, 6, 7, 8, 14, 22};
    std::array<NodeId, max_depth> path{};
    std::size_t cases = 0;
    const auto visit = [&](auto& self, std::size_t depth, unsigned used) -> void {
        simulate(draft, std::span{path}.first(depth));
        ++cases;
        if (depth >= path.size()) {
            return;
        }
        for (NodeId i = 0; i < std::size(draft); ++i) {
            if ((used & (1u << i)) == 0) {
                path[depth] = i;
                self(self, depth + 1, used | (1u << i));
            }
        }
    };
    visit(visit, 0, 0);
    CHECK(cases == 28961);
    std::printf("Verified %zu ordered subsets against snapshot\n", cases);
}

void kv_invalid() {
    CompactionPlan plan;
    std::array<std::uint8_t, 7> occupied{1, 1, 0, 1, 1, 0, 1};
    const Slot draft[]{3, 4};
    const NodeId path[]{0, 1};
    CHECK(plan_compaction(2, draft, path, occupied, plan) == Status::ok);
    CHECK(plan.required_slots() == 5);
    CHECK(plan_compaction(2, draft, std::array<NodeId, 2>{1, 1}, occupied, plan)
          == Status::invalid_path);
    CHECK(plan_compaction(2, draft, std::array<NodeId, 1>{2}, occupied, plan)
          == Status::invalid_path);
    for (Slot invalid : {1u, 3u, 5u, 7u, 0xffffffffu}) {
        CHECK(plan_compaction(2, std::array<Slot, 2>{3, invalid}, path, occupied, plan)
              == Status::invalid_slot);
    }
    CHECK(plan_compaction(2, std::array<Slot, 17>{}, {}, occupied, plan)
          == Status::invalid_shape);
    CHECK(plan_compaction(0, draft, std::array<NodeId, 7>{}, occupied, plan)
          == Status::invalid_shape);
    CHECK(plan_compaction(6, draft, path, occupied, plan) == Status::invalid_shape);
    CHECK(plan_compaction(std::numeric_limits<std::size_t>::max(), draft, path, occupied, plan)
          == Status::invalid_shape);
    occupied[2] = 1;
    CHECK(plan_compaction(2, draft, path, occupied, plan) == Status::occupied_destination);
    CHECK(plan.required_slots() == 5 && plan.new_prefix() == 4);
    std::array<std::byte, 19> small{};
    small[13] = std::byte{99};
    const auto backup = small;
    CHECK(compact_kv_slots(small, 4, plan) == Status::invalid_pool);
    CHECK(compact_kv_slots(small, 0, plan) == Status::invalid_pool);
    CHECK(compact_kv_slots(small, std::numeric_limits<std::size_t>::max(), plan)
          == Status::invalid_pool);
    CHECK(small == backup);
    const auto state = occupied;
    CHECK(commit_slots(std::span{occupied}.first(4), plan) == Status::invalid_pool);
    CHECK(occupied == state);
}

void end_to_end() {
    Tree tree;
    const Node nodes[]{{prefix, 1}, {prefix, 0}, {1, 1}, {1, 0}, {2, 0}, {0, 1}};
    const Slot slots[]{5, 4, 11, 15, 3, 21};
    const Token argmax[]{0, 0, 1, 0, 1, 1, 0};
    CHECK(tree.assign(nodes) == Status::ok);
    Verification greedy, random;
    CHECK(verify_greedy(tree, argmax, greedy) == Status::ok);
    const NodeId path[]{1, 2, 4};
    CHECK(std::ranges::equal(greedy.path(), path));
    simulate(slots, greedy.path());
    double targets[14]{}, proposals[12]{}, scratch[2]{};
    for (std::size_t i = 0; i < std::size(argmax); ++i) {
        targets[2 * i + argmax[i]] = 1;
    }
    for (std::size_t i = 0; i < std::size(nodes); ++i) {
        proposals[2 * i + nodes[i].token] = 1;
    }
    Philox rng(500);
    CHECK(verify_stochastic(tree, 2, targets, proposals, scratch, rng, random) == Status::ok);
    CHECK(std::ranges::equal(random.path(), greedy.path()));
    CHECK(random.next_token == 1 && random.next_token == greedy.next_token);
    simulate(slots, random.path());
}
