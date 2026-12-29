#include "support.hpp"

#include <algorithm>
#include <cstring>
#include <random>
#include <vector>

namespace h2d = prefill_h2d;
using test::p;
using test::U64;

int main() {
    constexpr U64 base = 0x100000000;
    constexpr U64 pages = 48;
    constexpr U64 host_size = pages * p;
    constexpr U64 stride = 6 * p;
    constexpr std::size_t max_slots = 24;
    std::mt19937 random{19527};
    std::vector<unsigned char> host(host_size);
    std::vector<unsigned char> staging(host_size);
    std::vector<unsigned char> expected(stride * max_slots);
    std::vector<unsigned char> actual(expected.size());
    for (auto& byte : host) {
        byte = static_cast<unsigned char>(random());
    }

    test::Buffers<max_slots, 6 * max_slots> buffers;
    for (unsigned trial = 0; trial < 300; ++trial) {
        std::fill(expected.begin(), expected.end(), 0xab);
        std::fill(actual.begin(), actual.end(), 0xab);
        std::array<h2d::ExpertSlot, max_slots> slots{};
        std::array<bool, pages> required{};
        const auto count = 1 + random() % max_slots;
        U64 payload = 0;
        for (std::size_t i = 0; i < count; ++i) {
            const U64 start = random() % host_size;
            const U64 length = (std::min)(1 + random() % (5 * p), host_size - start);
            const U64 dest = (max_slots - 1 - i) * stride + random() % p;
            slots[i] = {i, base + start, length, dest};
            payload += length;
            std::memcpy(expected.data() + dest, host.data() + start, length);
            for (auto page = start / p; page <= (start + length - 1) / p; ++page) {
                required[page] = true;
            }
        }

        h2d::PlanOptions options{random() % (7 * p), p + random() % (9 * p)};
        if (trial % 2 == 0) {
            options.cost_model = h2d::DmaCostModel{static_cast<double>(random() % 12), 2.5};
        }
        const auto result = buffers.run(std::span{slots}.first(count), options, {base, host_size});
        CHECK(result && result.requested_bytes == payload);
        CHECK(result.dma_bytes <= host_size);
        U64 previous_end = base;
        U64 transferred = 0;
        U64 gaps = 0;
        for (const auto& op : std::span{buffers.ops}.first(result.dma_count)) {
            CHECK(op.host_addr >= previous_end && op.host_addr < base + host_size);
            CHECK(op.host_addr % p == 0 && op.byte_len % p == 0);
            CHECK(op.byte_len > 0 && op.byte_len <= options.max_dma_chunk_bytes);
            CHECK(op.byte_len <= base + host_size - op.host_addr);
            CHECK(op.staging_offset == transferred);
            const U64 first = (op.host_addr - base) / p;
            const U64 end = first + op.byte_len / p;
            CHECK(required[first] && required[end - 1]);
            U64 gap = 0;
            for (auto page = first; page < end; ++page) {
                if (required[page]) {
                    gap = 0;
                } else {
                    gaps += p;
                    gap += p;
                    CHECK(gap <= result.effective_gap_bytes);
                }
            }
            std::memcpy(staging.data() + op.staging_offset, host.data() + (op.host_addr - base),
                        op.byte_len);
            previous_end = op.host_addr + op.byte_len;
            transferred += op.byte_len;
        }
        CHECK(transferred == result.dma_bytes && gaps == result.gap_bytes);

        std::array<U64, max_slots> progress{};
        for (const auto& map : std::span{buffers.maps}.first(result.remap_count)) {
            CHECK(map.dma_index < result.dma_count && map.slot_id < count);
            const auto& op = buffers.ops[map.dma_index];
            const auto& slot = slots[map.slot_id];
            auto& copied = progress[map.slot_id];
            CHECK(map.byte_len > 0 && map.byte_len <= slot.byte_len - copied);
            CHECK(map.src_offset < op.byte_len && map.byte_len <= op.byte_len - map.src_offset);
            CHECK(op.host_addr + map.src_offset == slot.host_addr + copied);
            CHECK(map.dst_vram_offset == slot.dst_vram_offset + copied);
            std::memcpy(actual.data() + map.dst_vram_offset,
                        staging.data() + op.staging_offset + map.src_offset, map.byte_len);
            copied += map.byte_len;
        }
        for (std::size_t i = 0; i < count; ++i) {
            CHECK(progress[i] == slots[i].byte_len);
        }
        CHECK(actual == expected);
    }
}
