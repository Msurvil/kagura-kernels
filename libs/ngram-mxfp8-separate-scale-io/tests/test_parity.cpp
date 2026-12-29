#include "ngram/decoder.hpp"
#include "ngram/reader.hpp"
#include "test_support.hpp"

#include <algorithm>
#include <random>

using namespace ngram;

// Build a sector bitmap from the raw row arithmetic independently of slice()
// and recover the minimal runs separated by more than the allowed gap.
void check_extents(const ReadPlan& plan, std::span<const RowId> ids, Tensor tensor,
                   std::size_t gap) {
    const auto width = plan.layout().row_bytes(tensor);
    std::vector<bool> needed(plan.layout().file_bytes(tensor) / 4096);
    for (auto id : ids) {
        const auto last = ((id + 1) * width - 1) / 4096;
        for (auto sector = id * width / 4096; sector <= last; ++sector) {
            needed[sector] = true;
        }
    }
    std::vector<ByteRange> expected;
    for (std::size_t i = 0; i < needed.size(); ++i) {
        if (!needed[i]) {
            continue;
        }
        if (expected.empty() || i * 4096 - expected.back().end() > gap) {
            expected.push_back({i * 4096, 4096});
        } else {
            expected.back().size = (i + 1) * 4096 - expected.back().offset;
        }
    }
    const auto extents = plan.extents(tensor);
    check(expected.size() == extents.size());
    std::size_t next = 0;
    for (std::size_t i = 0; i < extents.size(); ++i) {
        const auto& extent = extents[i];
        check(expected[i] == extent.bytes && extent.first_row == next && extent.row_count);
        for (std::size_t j = 0; j < extent.row_count; ++j) {
            check(next < plan.rows().size());
            const auto& row = plan.rows()[next++];
            const auto offset = tensor == Tensor::codes ? row.codes_offset : row.scales_offset;
            check(offset + width <= extent.bytes.size);
            check(offset + extent.bytes.offset == row.id * width);
        }
    }
    check(next == plan.rows().size());
}

int main() {
    std::minstd_rand rng(70421);
    constexpr std::size_t gaps[]{0, 1, 4095, 4096, 8192, 24575};
    for (std::size_t d : {32, 96, 160, 384, 4096, 4128, 8224}) {
        const std::size_t v = 5 * 4096 * 32 / d + 3;
        const TableData table(v, d);
        MemoryBlockFile codes(table.codes), scales(table.scales);
        CoalescedReadPlanner planner(table.layout, 65);
        TableIoReader reader(table.layout, {codes}, {scales}, 65, table.codes.size());
        std::vector<Byte> raw_codes(65 * d), raw_scales(65 * (d / 32));
        std::vector<float> decoded(65 * d);
        for (int batch = 0; batch < 24; ++batch) {
            const auto gap = gaps[batch % std::size(gaps)];
            std::vector<RowId> ids(3 + rng() % 63);
            ids[0] = v - 1;
            ids[1] = 0;
            for (std::size_t i = 2; i < ids.size(); ++i) {
                ids[i] = i % 3 == 2 ? ids[rng() % i] : rng() % v;
            }
            if (batch % 4 == 0) {
                std::sort(ids.begin(), ids.end());
            }
            const auto& plan = planner.plan(ids, gap);
            check_extents(plan, ids, Tensor::codes, gap);
            check_extents(plan, ids, Tensor::scales, gap);
            auto distinct = ids;
            std::sort(distinct.begin(), distinct.end());
            distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
            check(plan.rows().size() == distinct.size());
            reader.read_raw(plan, raw_codes, raw_scales);
            reader.read_decoded(plan, decoded);
            for (std::size_t i = 0; i < ids.size(); ++i) {
                const auto code = table.codes.data() + ids[i] * d;
                const auto scale = table.scales.data() + ids[i] * (d / 32);
                check(std::equal(code, code + d, raw_codes.data() + i * d));
                check(std::equal(scale, scale + d / 32, raw_scales.data() + i * (d / 32)));
                for (std::size_t j = 0; j < d; ++j) {
                    check(std::bit_cast<std::uint32_t>(decoded[i * d + j]) ==
                          std::bit_cast<std::uint32_t>(decode_value(code[j], scale[j / 32])));
                }
            }
        }
    }
}
