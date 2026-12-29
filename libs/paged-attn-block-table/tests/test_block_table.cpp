// SPDX-License-Identifier: MIT
#include "support.hpp"

#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace tests {

void lifecycle() {
    BlockTable table({3, 4, 2});
    CHECK(table.verify_invariants());
    CHECK(table.create_seq(0) == Status::ok);
    CHECK(table.fork_seq(0, 1) == Status::ok);
    CHECK(table.free_block_count() == 3);
    for (TokenCount n : {3U, 0U, 1U, 5U}) {
        const auto result = table.append_tokens(0, n);
        CHECK(result.status == Status::ok && !result.copy);
        CHECK(table.verify_invariants());
    }
    CHECK(table.sequence(0)->length == 9);
    CHECK(table.sequence(0)->blocks == std::vector<BlockId>{0, 1, 2});
    CHECK(table.sequence(1)->length == 0);
    CHECK(table.free_block_count() == 0);
    CHECK(table.truncate_seq(0, 5) == Status::ok);
    CHECK(table.free_block_count() == 1);
    CHECK(table.truncate_seq(0, 4) == Status::ok);
    CHECK(table.truncate_seq(0, 4) == Status::ok);
    CHECK(table.free_block_count() == 2);
    CHECK(table.append_tokens(1, 8).status == Status::ok);
    CHECK(table.sequence(1)->blocks == std::vector<BlockId>{1, 2});
    CHECK(table.truncate_seq(1, 0) == Status::ok);
    CHECK(table.free_seq(0) == Status::ok);
    CHECK(table.free_seq(1) == Status::ok);
    CHECK(table.free_block_count() == 3);
    CHECK(table.create_seq(0) == Status::ok);
    CHECK(table.sequence(0)->length == 0 && table.verify_invariants());

    BlockTable unit({2, 1, 2});
    CHECK(unit.create_seq(1) == Status::ok);
    CHECK(unit.append_tokens(1, 1).status == Status::ok);
    CHECK(unit.fork_seq(1, 0) == Status::ok);
    const auto result = unit.append_tokens(0, 1);
    CHECK(result.status == Status::ok && !result.copy);
    CHECK(unit.refcounts()[0] == 2 && unit.verify_invariants());
}

void cow() {
    BlockTable table({6, 4, 4});
    SimulatedPool pool(table.config());
    auto append = [&](SeqId id, std::size_t count, Token first, std::optional<CowCopyOp> op) {
        const auto start = table.sequence(id)->length;
        const auto result = table.append_tokens(id, count);
        CHECK(result.status == Status::ok && result.copy == op);
        CHECK(table.verify_invariants());
        pool.write(table, id, start, count, result.copy, first);
    };
    auto expect = [&](SeqId id, std::initializer_list<Token> tokens) {
        CHECK(table.sequence(id)->length == tokens.size());
        std::size_t pos = 0;
        for (Token token : tokens) {
            CHECK(pool.read(table, id, pos++) == token);
        }
    };

    CHECK(table.create_seq(0) == Status::ok);
    append(0, 6, 1, std::nullopt);
    CHECK(table.fork_seq(0, 1) == Status::ok);
    CHECK(table.fork_seq(1, 2) == Status::ok);
    CHECK(table.refcounts()[0] == 3 && table.refcounts()[1] == 3);
    CHECK(table.free_block_count() == 4);
    append(1, 0, 0, std::nullopt);
    append(1, 2, 10, CowCopyOp{1, 2});
    append(2, 3, 20, CowCopyOp{1, 3});
    CHECK(table.refcounts()[1] == 1);
    append(0, 1, 30, std::nullopt);
    CHECK(table.fork_seq(1, 3) == Status::ok);
    append(3, 1, 40, std::nullopt); // Starting at a block boundary.
    expect(3, {1, 2, 3, 4, 5, 6, 10, 11, 40});
    CHECK(table.truncate_seq(3, 2) == Status::ok);
    append(3, 1, 50, CowCopyOp{0, 5}); // Truncation exposed a shared prefix.
    expect(0, {1, 2, 3, 4, 5, 6, 30});
    expect(1, {1, 2, 3, 4, 5, 6, 10, 11});
    expect(2, {1, 2, 3, 4, 5, 6, 20, 21, 22});
    expect(3, {1, 2, 50});
    CHECK(table.free_seq(0) == Status::ok);
    CHECK(table.refcounts()[0] == 2 && table.free_block_count() == 1);
    CHECK(table.free_seq(1) == Status::ok);
    CHECK(table.refcounts()[0] == 1 && table.free_block_count() == 2);
    CHECK(table.free_seq(2) == Status::ok);
    CHECK(table.refcounts()[0] == 0 && table.free_block_count() == 5);
    CHECK(table.free_seq(3) == Status::ok);
    CHECK(table.free_block_count() == 6 && table.verify_invariants());
}

void oom() {
    BlockTable table({3, 4, 3});
    auto fail = [&](TokenCount count) {
        const auto before = table.checkpoint();
        const auto result = table.append_tokens(0, count);
        CHECK(result.status == Status::out_of_blocks && !result.copy);
        CHECK(table.checkpoint() == before && table.verify_invariants());
    };
    CHECK(table.create_seq(0) == Status::ok);
    CHECK(table.append_tokens(0, 6).status == Status::ok);
    CHECK(table.fork_seq(0, 1) == Status::ok);
    fail(3); // One spare block, but both a copy and a new block are needed.
    fail(std::numeric_limits<TokenCount>::max());
    CHECK(table.create_seq(2) == Status::ok);
    CHECK(table.append_tokens(2, 4).status == Status::ok);
    fail(1);
    CHECK(table.fork_seq(0, 0) == Status::seq_in_use);
    CHECK(table.free_seq(1) == Status::ok);
    fail(3);
    const auto result = table.append_tokens(0, 2);
    CHECK(result.status == Status::ok && !result.copy);
    CHECK(table.free_block_count() == 0 && table.verify_invariants());
    CHECK(table.fork_seq(0, 1) == Status::ok); // No spare block needed for a fork.
    const auto full = table.checkpoint();
    CHECK(table.free_seq(2) == Status::ok);
    CHECK(table.restore(full) == Status::ok);
    fail(1);
    CHECK(table.free_seq(2) == Status::ok);
    const auto aligned = table.append_tokens(0, 1);
    CHECK(aligned.status == Status::ok && !aligned.copy && table.verify_invariants());
}

void invalid() {
    for (Config cfg : {Config{0, 4, 1}, Config{4, 0, 1}, Config{4, 4, 0},
                       Config{std::numeric_limits<std::uint32_t>::max(), 1, 1}}) {
        try {
            BlockTable table(cfg);
            CHECK(false);
        } catch (const std::invalid_argument&) {
        }
    }
    BlockTable table({4, 2, 2});
    CHECK(table.create_seq(0) == Status::ok);
    CHECK(table.create_seq(1) == Status::ok);
    CHECK(table.free_seq(1) == Status::ok);
    const auto before = table.checkpoint();
    CHECK(table.create_seq(0) == Status::seq_in_use);
    CHECK(table.create_seq(2) == Status::invalid_seq);
    CHECK(table.fork_seq(0, 0) == Status::seq_in_use);
    CHECK(table.fork_seq(0, 2) == Status::invalid_seq);
    CHECK(table.truncate_seq(0, 1) == Status::invalid_range);
    for (SeqId id : {1U, 2U, std::numeric_limits<SeqId>::max()}) {
        CHECK(!table.sequence(id));
        CHECK(table.append_tokens(id, 0).status == Status::invalid_seq);
        CHECK(table.fork_seq(id, 1) == Status::invalid_seq);
        CHECK(table.truncate_seq(id, 0) == Status::invalid_seq);
        CHECK(table.free_seq(id) == Status::invalid_seq);
    }
    CHECK(table.checkpoint() == before && table.verify_invariants());
}

void exports() {
    BlockTable table({8, 4, 4});
    CHECK(table.create_seq(0) == Status::ok);
    CHECK(table.create_seq(1) == Status::ok);
    CHECK(table.create_seq(2) == Status::ok);
    CHECK(table.append_tokens(0, 3).status == Status::ok);
    CHECK(table.append_tokens(1, 2).status == Status::ok);
    CHECK(table.append_tokens(0, 3).status == Status::ok);
    std::array<BlockId, 10> matrix{};
    matrix.back() = 99;
    CHECK(table.export_block_table_matrix(std::array{1U, 2U, 0U}, 3, matrix) == Status::ok);
    CHECK(matrix == std::array<BlockId, 10>{1, -1, -1, -1, -1, -1, 0, 2, -1, 99});
    const auto saved = matrix;
    CHECK(table.export_block_table_matrix(std::array{2U}, 0, {}) == Status::ok);
    CHECK(table.export_block_table_matrix({}, 5, {}) == Status::ok);
    CHECK(table.export_block_table_matrix(std::array{2U, 0U}, 1, matrix) == Status::buffer_too_small);
    CHECK(table.export_block_table_matrix(std::array{2U, 3U}, 2, matrix) == Status::invalid_seq);
    CHECK(table.export_block_table_matrix(std::array{2U, 1U}, std::size_t(-1) / 2 + 1, matrix)
          == Status::buffer_too_small);
    CHECK(matrix == saved);

    std::array<std::int64_t, 8> slots{};
    slots.back() = -8;
    const std::array batch{TokenRange{0, 2, 4}, TokenRange{2, 0, 0},
                           TokenRange{1, 0, 2}, TokenRange{0, 5, 1}};
    CHECK(table.export_slot_mapping(batch, slots) == Status::ok);
    CHECK(slots == std::array<std::int64_t, 8>{2, 3, 8, 9, 4, 5, 9, -8});
    const auto unchanged = slots;
    CHECK(table.export_slot_mapping({}, {}) == Status::ok);
    CHECK(table.export_slot_mapping(batch, std::span(slots).first(6)) == Status::buffer_too_small);
    const TokenRange first{1, 0, 1};
    CHECK(table.export_slot_mapping(std::array{first, TokenRange{3, 0, 0}}, slots)
          == Status::invalid_seq);
    CHECK(table.export_slot_mapping(std::array{first, TokenRange{1, 3, 0}}, slots)
          == Status::invalid_range);
    CHECK(table.export_slot_mapping(std::array{first, TokenRange{0, 1, UINT64_MAX}}, slots)
          == Status::invalid_range);
    CHECK(slots == unchanged);

    BlockTable wide({3, UINT32_MAX, 1});
    CHECK(wide.create_seq(0) == Status::ok);
    constexpr TokenCount size = UINT32_MAX;
    CHECK(wide.append_tokens(0, 2 * size + 1).status == Status::ok);
    CHECK(wide.export_slot_mapping(std::array{TokenRange{0, 2 * size - 1, 2}}, slots) == Status::ok);
    CHECK(slots[0] == 8589934589LL && slots[1] == 8589934590LL);
    CHECK(wide.verify_invariants());
}

void snapshots() {
    BlockTable table({6, 4, 4});
    CHECK(table.create_seq(0) == Status::ok);
    CHECK(table.append_tokens(0, 6).status == Status::ok);
    CHECK(table.fork_seq(0, 1) == Status::ok);
    CHECK(table.create_seq(2) == Status::ok);
    CHECK(table.create_seq(3) == Status::ok);
    CHECK(table.append_tokens(2, 4).status == Status::ok);
    CHECK(table.append_tokens(3, 4).status == Status::ok);
    CHECK(table.free_seq(2) == Status::ok);
    const auto saved = table.checkpoint();
    CHECK(saved.free_blocks == std::vector<BlockId>{5, 4, 2});
    CHECK(table.append_tokens(1, 3).copy == CowCopyOp{1, 2});
    const auto after = table.checkpoint();
    CHECK(table.free_seq(0) == Status::ok);
    CHECK(table.restore(saved) == Status::ok);
    CHECK(table.checkpoint() == saved && table.verify_invariants());
    CHECK(table.append_tokens(1, 3).copy == CowCopyOp{1, 2});
    CHECK(table.checkpoint() == after);

    auto reject = [&](auto corrupt) {
        auto bad = saved;
        corrupt(bad);
        CHECK(table.restore(bad) == Status::invalid_snapshot);
        CHECK(table.checkpoint() == after && table.verify_invariants());
    };
    reject([](Snapshot& s) { ++s.config.block_size; });
    reject([](Snapshot& s) { s.sequences.pop_back(); });
    reject([](Snapshot& s) { s.refcounts.clear(); });
    reject([](Snapshot& s) { ++s.refcounts[0]; });
    reject([](Snapshot& s) { s.sequences[1].active = false; });
    reject([](Snapshot& s) { s.sequences[1].length = UINT64_MAX; });
    reject([](Snapshot& s) { s.sequences[1].blocks.pop_back(); });
    reject([](Snapshot& s) { s.sequences[0].blocks[1] = -1; });
    reject([](Snapshot& s) { s.free_blocks.back() = 6; });
    reject([](Snapshot& s) { s.free_blocks.push_back(2); });
    reject([](Snapshot& s) { s.free_blocks.push_back(1); });
    reject([](Snapshot& s) { s.free_blocks.pop_back(); });
    reject([](Snapshot& s) {
        s.sequences[1].blocks[0] = 3; // Shared suffix with inconsistent prefixes.
        --s.refcounts[0];
        ++s.refcounts[3];
    });
    reject([](Snapshot& s) {
        s.sequences[0].blocks[1] = 0;
        ++s.refcounts[0];
        --s.refcounts[1];
    });

    BlockTable other(table.config());
    CHECK(other.restore(after) == Status::ok);
    CHECK(other.checkpoint() == after && other.verify_invariants());
    for (SeqId id : {0U, 1U, 3U}) {
        CHECK(other.free_seq(id) == Status::ok);
    }
    CHECK(other.free_block_count() == 6 && other.verify_invariants());
}

} // namespace tests

int main(int argc, char** argv) {
    if (argc != 2) {
        return 2;
    }
    const std::string_view name(argv[1]);
    if (name == "lifecycle") tests::lifecycle();
    else if (name == "cow") tests::cow();
    else if (name == "oom") tests::oom();
    else if (name == "invalid") tests::invalid();
    else if (name == "exports") tests::exports();
    else if (name == "snapshots") tests::snapshots();
    else if (name == "fuzz") tests::fuzz();
    else return 2;
    return 0;
}
