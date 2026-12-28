// SPDX-License-Identifier: MIT
#pragma once

#include <kv_block_compactor/compactor.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#define CHECK(...) do { if (!(__VA_ARGS__)) { \
    throw std::runtime_error(std::string("line ") + std::to_string(__LINE__) + \
                             " failed: " #__VA_ARGS__); \
} } while (false)

namespace test {

using namespace kvbc;

using Page = std::array<std::uint8_t, 64>;

// The first bytes identify the original block unambiguously. Compare complete
// pages, including the pseudo-random payload, against an immutable snapshot.
inline Page page(BlockId id) {
    Page bytes{};
    std::uint64_t bits = id;
    for (auto& byte : bytes) {
        byte = static_cast<std::uint8_t>(bits);
        bits = (bits >> 8) ^ ((bits & 255) * 0x9e3779b97f4a7c15ULL);
    }
    return bytes;
}

struct Machine {
    Pool pool;
    std::vector<Page> bytes;

    explicit Machine(const Pool& initial) : pool(initial), bytes(initial.blocks.size() + 1) {
        for (BlockId i = 0; i < bytes.size(); ++i) {
            bytes[i] = page(i);
        }
    }

    const Page& read(std::size_t s, std::size_t i) const {
        return bytes.at(pool.sequences.at(s).at(i));
    }
};

// Independent execution model. In addition to checking the final placement,
// ensure every live payload survives *each physical transfer*, including the
// three transfers hidden by a swap. Scratch may be a path's vacated root.
inline Machine execute(const Pool& initial, const Plan& plan, const Pool& expected,
                       std::size_t budget = unlimited) {
    Machine machine(initial);
    const auto original = machine.bytes;
    const auto n = initial.blocks.size();
    std::vector<bool> live(n + 1);
    for (const auto& seq : initial.sequences) {
        for (auto id : seq) {
            live.at(id) = true;
        }
    }
    std::vector<BlockId> content(n + 1);
    std::vector<std::size_t> replicas(n + 1, 1);
    for (BlockId id = 0; id <= n; ++id) {
        content[id] = id;
    }
    if (plan.scratch) {
        CHECK(*plan.scratch <= n);
        CHECK(*plan.scratch == n || !initial.blocks[*plan.scratch].reserved());
    }
    std::size_t total = 0;
    const auto transfer = [&](BlockId src, BlockId dst) {
        CHECK(src != dst && src <= n && dst <= n);
        CHECK((src < n && dst < n) || plan.scratch == n);
        CHECK(dst == n || !initial.blocks[dst].reserved());
        CHECK(src == n || !initial.blocks[src].pinned);
        const auto overwritten = content[dst];
        CHECK(!live[overwritten] || replicas[overwritten] > 1);
        CHECK(live[content[src]]);
        --replicas[overwritten];
        content[dst] = content[src];
        ++replicas[content[dst]];
        machine.bytes[dst] = machine.bytes[src];
        ++total;
    };
    for (const auto& step : plan.steps) {
        const auto before = total;
        for (const auto& op : step.operations) {
            if (const auto* copy = std::get_if<Copy>(&op)) {
                transfer(copy->src, copy->dst);
            } else if (const auto* swap = std::get_if<SwapViaScratch>(&op)) {
                const auto scratch = plan.scratch.value();
                transfer(swap->a, scratch);
                transfer(swap->b, swap->a);
                transfer(scratch, swap->b);
            } else {
                const auto update = std::get<UpdateMapping>(op);
                auto& id = machine.pool.sequences.at(update.seq).at(update.logical_idx);
                const auto old = initial.sequences[update.seq][update.logical_idx];
                CHECK(!initial.blocks[old].pinned);
                CHECK(id != update.new_phys);
                CHECK(update.new_phys < n || plan.scratch == update.new_phys);
                CHECK(machine.bytes.at(update.new_phys) == original.at(old));
                id = update.new_phys;
            }
        }
        CHECK(step.copies == total - before && step.copies > 0 && step.copies <= budget);
        for (std::size_t s = 0; s < initial.sequences.size(); ++s) {
            for (std::size_t i = 0; i < initial.sequences[s].size(); ++i) {
                CHECK(machine.read(s, i) == original[initial.sequences[s][i]]);
            }
        }
    }
    CHECK(total == plan.copy_count());
    CHECK(machine.pool.sequences == expected.sequences);
    for (BlockId id = 0; id < n; ++id) {
        if (initial.blocks[id].reserved()) {
            CHECK(machine.bytes[id] == original[id]);
        }
    }
    return machine;
}

} // namespace test
