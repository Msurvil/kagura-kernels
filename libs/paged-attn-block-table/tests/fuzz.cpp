// SPDX-License-Identifier: MIT
#include "support.hpp"

#include <memory>
#include <random>

namespace tests {
namespace {

constexpr Config cfg{16, 4, 8};
using Page = std::array<Token, cfg.block_size>;

// The model owns token data in shared pages. It has no physical block IDs,
// free list, or explicit reference counts.
struct Reference {
    std::size_t length = 0;
    std::vector<std::shared_ptr<Page>> pages;

    bool shared_tail() const {
        return length % cfg.block_size != 0 && pages.back().use_count() > 1;
    }

    std::size_t required(std::size_t count) const {
        if (count == 0) return 0;
        const auto unused = pages.size() * cfg.block_size - length;
        std::size_t needed = shared_tail() ? 1 : 0;
        for (auto i = unused; i < count; i += cfg.block_size) {
            ++needed;
        }
        return needed;
    }

    void append(std::size_t count, Token token) {
        for (std::size_t i = 0; i < count; ++i) {
            if (length % cfg.block_size == 0) {
                pages.push_back(std::make_shared<Page>());
            } else if (shared_tail()) {
                pages.back() = std::make_shared<Page>(*pages.back());
            }
            (*pages.back())[length % cfg.block_size] = token++;
            ++length;
        }
    }
};

using Model = std::array<std::optional<Reference>, cfg.max_sequences>;

std::size_t audit(const Model& model, const BlockTable& table, const SimulatedPool& pool) {
    CHECK(table.verify_invariants());
    std::array<const Page*, cfg.num_blocks> owners{};
    std::array<SeqId, cfg.max_sequences> batch{};
    std::array<BlockId, cfg.max_sequences * cfg.num_blocks> matrix{};
    std::size_t rows = 0;
    for (SeqId id = 0; id < model.size(); ++id) {
        if (model[id]) batch[rows++] = id;
    }
    CHECK(table.export_block_table_matrix(std::span(batch).first(rows), cfg.num_blocks, matrix)
          == Status::ok);

    std::size_t available = cfg.num_blocks;
    std::size_t cell = 0;
    for (SeqId id = 0; id < model.size(); ++id) {
        const auto* seq = table.sequence(id);
        CHECK((seq != nullptr) == model[id].has_value());
        if (!seq) continue;
        const auto& ref = *model[id];
        CHECK(seq->length == ref.length && seq->blocks.size() == ref.pages.size());
        for (std::size_t i = 0; i < cfg.num_blocks; ++i) {
            CHECK(matrix[cell++] == (i < ref.pages.size() ? seq->blocks[i] : -1));
        }
        for (std::size_t i = 0; i < ref.pages.size(); ++i) {
            const auto block = static_cast<std::size_t>(seq->blocks[i]);
            const auto& page = ref.pages[i];
            if (!owners[block]) {
                CHECK(std::find(owners.begin(), owners.end(), page.get()) == owners.end());
                owners[block] = page.get();
                --available;
            }
            CHECK(owners[block] == page.get());
            CHECK(table.refcounts()[block] == static_cast<std::uint32_t>(page.use_count()));
        }
        for (std::size_t i = 0; i < ref.length; ++i) {
            const Token expected = (*ref.pages[i / cfg.block_size])[i % cfg.block_size];
            CHECK(pool.read(table, id, i) == expected);
        }
    }
    CHECK(table.free_block_count() == available);
    return available;
}

} // namespace

void fuzz() {
    constexpr unsigned steps = 50'000;
    std::mt19937 rng(0xB10C2020U);
    BlockTable table(cfg);
    SimulatedPool pool(cfg);
    Model model{};
    std::size_t available = cfg.num_blocks;
    Token next = 1;
    unsigned copies = 0;
    unsigned failures = 0;
    unsigned forks = 0;
    for (unsigned step = 0; step < steps; ++step) {
        const SeqId id = static_cast<SeqId>(rng() % cfg.max_sequences);
        const auto roll = rng() % 100;
        auto& ref = model[id];
        if (!ref) {
            const SeqId src = static_cast<SeqId>(rng() % cfg.max_sequences);
            if (roll < 75 && model[src]) {
                CHECK(table.fork_seq(src, id) == Status::ok);
                ref = model[src];
                ++forks;
            } else {
                CHECK(table.create_seq(id) == Status::ok);
                ref.emplace();
            }
        } else if (roll < 58) {
            const auto count = static_cast<std::size_t>(rng() % 12);
            if (ref->required(count) > available) {
                const auto before = table.checkpoint();
                const auto result = table.append_tokens(id, count);
                CHECK(result.status == Status::out_of_blocks && !result.copy);
                CHECK(table.checkpoint() == before);
                ++failures;
            } else {
                const bool copy = count != 0 && ref->shared_tail();
                const auto old_size = ref->pages.size();
                const auto src = copy ? table.sequence(id)->blocks.back() : BlockId{-1};
                const auto result = table.append_tokens(id, count);
                CHECK(result.status == Status::ok && result.copy.has_value() == copy);
                if (copy) {
                    const auto dst = table.sequence(id)->blocks.at(old_size - 1);
                    CHECK(result.copy == CowCopyOp{src, dst});
                    ++copies;
                }
                pool.write(table, id, ref->length, count, result.copy, next);
                ref->append(count, next);
                next += static_cast<Token>(count);
            }
        } else if (roll < 79) {
            const auto length = static_cast<std::size_t>(rng() % (ref->length + 1));
            CHECK(table.truncate_seq(id, length) == Status::ok);
            ref->length = length;
            while (!ref->pages.empty() && (ref->pages.size() - 1) * cfg.block_size >= length) {
                ref->pages.pop_back();
            }
        } else if (roll < 96) {
            CHECK(table.free_seq(id) == Status::ok);
            ref.reset();
        } else {
            const auto before = table.checkpoint();
            CHECK(table.free_seq(id) == Status::ok);
            CHECK(table.restore(before) == Status::ok);
            CHECK(table.checkpoint() == before);
        }
        available = audit(model, table, pool);
    }
    CHECK(copies > 100 && failures > 100 && forks > 100);
    std::cout << steps << " operations, " << forks << " forks, " << copies
              << " copies, " << failures << " failed appends\n";
}

} // namespace tests
