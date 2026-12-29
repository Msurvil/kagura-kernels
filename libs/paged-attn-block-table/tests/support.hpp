// SPDX-License-Identifier: MIT
#pragma once

#include "paged_attn/block_table.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <iostream>

namespace tests {

using namespace paged_attn;

// Always check in Release, including expressions that perform an operation.
#define CHECK(...) do { if (!(__VA_ARGS__)) { \
    std::cerr << __func__ << " line " << __LINE__ << ": " << #__VA_ARGS__ << '\n'; \
    std::abort(); \
} } while (false)

using Token = std::uint32_t;

struct SimulatedPool {
    std::vector<Token> data;
    std::vector<std::int64_t> slots;

    explicit SimulatedPool(Config cfg)
        : data(static_cast<std::size_t>(cfg.num_blocks) * cfg.block_size) {}

    void write(const BlockTable& table, SeqId id, TokenCount start, std::size_t count,
               std::optional<CowCopyOp> copy, Token first) {
        const auto size = table.config().block_size;
        if (copy) {
            const auto src = static_cast<std::size_t>(copy->src_phys);
            const auto dst = static_cast<std::size_t>(copy->dst_phys);
            CHECK(src != dst && src < table.config().num_blocks && dst < table.config().num_blocks);
            std::copy_n(data.data() + src * size, size, data.data() + dst * size);
        }

        slots.resize(count);
        CHECK(table.export_slot_mapping(std::array{TokenRange{id, start, count}}, slots) == Status::ok);
        for (auto slot : slots) {
            CHECK(slot >= 0 && static_cast<std::size_t>(slot) < data.size());
            data[static_cast<std::size_t>(slot)] = first++;
        }
    }

    Token read(const BlockTable& table, SeqId id, std::size_t position) const {
        const auto size = table.config().block_size;
        const auto block = table.sequence(id)->blocks.at(position / size);
        return data.at(static_cast<std::size_t>(block) * size + position % size);
    }
};

void fuzz();

} // namespace tests
