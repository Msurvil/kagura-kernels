#include "prefill/tile_bin_packer.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <limits>

namespace prefill {
namespace {

using u32 = std::uint32_t;
using u64 = std::uint64_t;
using GemvHistogram = std::array<u64, 16>;

constexpr u32 alignment(Policy policy) noexcept {
    switch (policy) {
        case Policy::Adaptive:
        case Policy::Fixed16: return 16;
        case Policy::Fixed32: return 32;
        case Policy::Fixed64: return 64;
    }
    return 0;
}

constexpr u64 aligned_rows(u32 count, u64 width) noexcept {
    return (count + width - 1) & ~(width - 1);
}

// A wave of M rows costs M/16 ticks. The ideal tick count leaves fewer
// than W idle lane-ticks. Keep a partial wave only if it fits that budget.
void balance_waves(PackResult& result) noexcept {
    auto& batches = result.batches;
    const u64 lanes = result.lanes;
    const u64 units = 4 * batches[0].block_count + 2 * batches[1].block_count
                      + batches[2].block_count;
    const u64 remainder = units % lanes;
    u64 slack = remainder == 0 ? 0 : lanes - remainder;
    for (std::size_t i = 0; i < 2; ++i) {
        auto& batch = batches[i];
        const u64 tail = batch.block_count % lanes;
        if (tail == 0) {
            continue;
        }
        const u64 idle = (lanes - tail) * (batch.tile_m / 16);
        if (idle <= slack) {
            slack -= idle;
        } else {
            batch.block_count -= tail;
            batches[i + 1].block_count += 2 * tail;
        }
    }
}

PackResult plan(std::span<const u32> counts, Options options, u32 multiple,
                GemvHistogram& histogram) noexcept {
    PackResult result;
    result.lanes = options.lanes;
    result.batches = {Batch{64}, Batch{32}, Batch{16}, Batch{0}};
    auto& batches = result.batches;
    for (const u32 count : counts) {
        if (count == 0) {
            continue;
        }
        result.useful_tokens += count;
        if (count <= options.gemv_cutoff) {
            ++batches[3].block_count;
            result.padded_tokens += count;
            if (count <= histogram.size()) {
                ++histogram[count - 1];
            }
            continue;
        }
        const u64 rows = aligned_rows(count, multiple);
        result.padded_tokens += rows;
        switch (options.policy) {
            case Policy::Adaptive:
                batches[0].block_count += rows / 64;
                batches[1].block_count += rows % 64 / 32;
                batches[2].block_count += rows % 32 / 16;
                break;
            case Policy::Fixed64: batches[0].block_count += rows / 64; break;
            case Policy::Fixed32: batches[1].block_count += rows / 32; break;
            case Policy::Fixed16: batches[2].block_count += rows / 16; break;
        }
    }
    if (options.policy == Policy::Adaptive) {
        balance_waves(result);
    }
    for (auto& batch : batches) {
        batch.first_block = result.block_count;
        batch.first_wave = result.wave_count;
        batch.wave_count = (batch.block_count + options.lanes - 1) / options.lanes;
        result.block_count += batch.block_count;
        result.wave_count += batch.wave_count;
        result.makespan += batch.wave_count * batch.tile_m;
    }
    return result;
}

// Put long GEMVs in the same waves to minimize the sum of wave maxima.
// An in-place heap keeps the scratch space bounded for any cutoff.
void order_gemv(std::span<Block> work) noexcept {
    const auto earlier = [](const Block& a, const Block& b) {
        return a.valid_tokens > b.valid_tokens ||
               (a.valid_tokens == b.valid_tokens && a.expert_id < b.expert_id);
    };
    std::make_heap(work.begin(), work.end(), earlier);
    std::sort_heap(work.begin(), work.end(), earlier);
}

}  // namespace

PackResult TileBinPacker::pack(std::span<const u32> counts, std::span<Block> blocks,
                               std::span<ExpertKind> kinds) const noexcept {
    if (options_.lanes == 0) {
        return {Status::InvalidLaneCount};
    }
    const u32 multiple = alignment(options_.policy);
    if (multiple == 0) {
        return {Status::InvalidPolicy};
    }
    // At most 2^32 - 1 experts, each padded to at most 2^32 rows.
    if (counts.size() > (std::numeric_limits<u32>::max)()) {
        return {Status::TooManyExperts};
    }
    GemvHistogram gemv_offsets{};
    auto result = plan(counts, options_, multiple, gemv_offsets);
    if (blocks.size() < result.block_count || kinds.size() < counts.size()) {
        result.status = Status::InsufficientStorage;
        return result;
    }

    std::array<u64, 4> used{};
    const auto& batches = result.batches;
    const auto& gemv = batches[3];
    const bool bucket_gemv = options_.gemv_cutoff <= gemv_offsets.size();
    if (bucket_gemv && gemv.block_count != 0) {
        // Convert frequencies into start offsets in decreasing length order.
        u64 end = gemv.block_count;
        for (auto& value : gemv_offsets) {
            end -= value;
            value = end;
        }
    }
    for (std::size_t id = 0; id < counts.size(); ++id) {
        const u32 count = counts[id];
        const auto expert = static_cast<u32>(id);
        if (count == 0) {
            kinds[id] = ExpertKind::Inactive;
        } else if (count <= options_.gemv_cutoff) {
            const auto local = bucket_gemv ? gemv_offsets[count - 1]++ : used[3]++;
            const auto index = static_cast<std::size_t>(gemv.first_block + local);
            blocks[index] = {expert, 0, count, count};
            kinds[id] = ExpertKind::SmallGemv;
        } else {
            // Consume the largest available tiles first. Each unused large
            // tile can always be represented by two of the next width.
            u64 rows = aligned_rows(count, multiple);
            u64 start = 0;
            u64 pieces = 0;
            for (std::size_t i = 0; i < 3 && rows != 0; ++i) {
                const auto& batch = batches[i];
                const u32 width = batch.tile_m;
                const u64 capacity = rows >> std::countr_zero(width);
                const u64 take = (std::min)(capacity, batch.block_count - used[i]);
                pieces += take;
                rows -= take * width;
                for (u64 t = 0; t < take; ++t) {
                    const u32 offset = static_cast<u32>(start);
                    const u32 valid = (std::min)(count - offset, width);
                    const auto index = static_cast<std::size_t>(batch.first_block + used[i]++);
                    blocks[index] = {expert, offset, valid, width};
                    start += width;
                }
            }
            kinds[id] = pieces == 1 ? ExpertKind::TiledGemm : ExpertKind::SplitTile;
        }
    }

    if (gemv.block_count != 0) {
        auto work = blocks.subspan(static_cast<std::size_t>(gemv.first_block),
                                   static_cast<std::size_t>(gemv.block_count));
        if (!bucket_gemv) {
            order_gemv(work);
        }
        for (u64 i = 0; i < gemv.block_count; i += result.lanes) {
            result.makespan += work[static_cast<std::size_t>(i)].valid_tokens;
        }
    }
    return result;
}

std::uint32_t PackResult::launch_count() const noexcept {
    u32 launches = 0;
    for (const auto& batch : batches) {
        launches += batch.block_count != 0;
    }
    return launches;
}

double PackResult::padding_waste() const noexcept {
    return padded_tokens == 0 ? 0.0 : static_cast<double>(padded_tokens - useful_tokens)
                                      / static_cast<double>(padded_tokens);
}

double PackResult::thread_group_utilization() const noexcept {
    return wave_count == 0 ? 0.0 : static_cast<double>(block_count)
                                   / static_cast<double>(wave_count * lanes);
}

std::optional<Placement> PackResult::placement(u64 block_index) const noexcept {
    if (status == Status::Ok && block_index < block_count) {
        for (const auto& batch : batches) {
            if (block_index < batch.first_block + batch.block_count) {
                const u64 local = block_index - batch.first_block;
                return Placement{batch.first_wave + local / lanes, static_cast<u32>(local % lanes)};
            }
        }
    }
    return std::nullopt;
}

}  // namespace prefill
