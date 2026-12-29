#include "test_support.hpp"

#include <algorithm>
#include <string_view>

namespace {

using Counts = std::array<std::uint32_t, 128>;

Counts distribution(std::string_view name, std::uint32_t tokens) {
    Counts counts{};
    const auto assignments = 6 * tokens;
    if (name == "uniform") {
        for (std::uint32_t i = 0; i < assignments; ++i) {
            ++counts[i % counts.size()];
        }
    } else if (name == "zipf") {
        std::uint32_t total = 0;
        for (std::uint32_t rank = 1; rank <= counts.size(); ++rank) {
            total += 1000000u / rank;
        }
        std::uint64_t cumulative = 0;
        std::uint32_t assigned = 0;
        for (std::uint32_t rank = 1; rank <= counts.size(); ++rank) {
            cumulative += 1000000u / rank;
            const auto next = static_cast<std::uint32_t>(cumulative * assignments / total);
            counts[rank - 1] = next - assigned;
            assigned = next;
        }
    } else {
        CHECK(name == "skew");
        counts[127] = assignments - 7;
        counts[3] = 1;
        counts[13] = 6;
    }
    return counts;
}

void verify(const Counts& counts, prefill::Options options) {
    using enum prefill::ExpertKind;
    const auto out = test::pack(counts, options);
    std::array<std::size_t, 129> base{};
    for (std::size_t id = 0; id < counts.size(); ++id) {
        base[id + 1] = base[id] + counts[id];
    }
    std::vector<unsigned char> visits(base.back());
    Counts pieces{};
    for (const auto& block : out.blocks) {
        const auto id = block.expert_id;
        CHECK(id < counts.size());
        CHECK(block.token_start < counts[id]);
        CHECK(block.valid_tokens > 0 && block.valid_tokens <= counts[id] - block.token_start);
        CHECK(block.valid_tokens <= block.padded_tokens);
        if (counts[id] <= options.gemv_cutoff) {
            CHECK(block.valid_tokens == counts[id] && block.padded_tokens == counts[id]);
        } else {
            const auto width = block.padded_tokens;
            CHECK(width == 16 || width == 32 || width == 64);
            CHECK(block.token_start % width == 0);
            CHECK(block.valid_tokens == (std::min)(width, counts[id] - block.token_start));
        }
        ++pieces[id];
        for (std::uint32_t t = 0; t < block.valid_tokens; ++t) {
            auto& cell = visits.at(base[id] + block.token_start + t);
            CHECK(cell == 0);
            cell = 1;
        }
    }
    CHECK(std::find(visits.begin(), visits.end(), 0) == visits.end());
    CHECK(out.result.useful_tokens == visits.size());
    for (std::size_t id = 0; id < counts.size(); ++id) {
        const auto expected = counts[id] == 0 ? Inactive :
            counts[id] <= options.gemv_cutoff ? SmallGemv :
            pieces[id] == 1 ? TiledGemm : SplitTile;
        CHECK(out.kinds[id] == expected);
    }
}

}  // namespace

int main(int argc, char** argv) {
    CHECK(argc == 2);
    for (const auto tokens : {64u, 127u, 512u, 1025u, 4096u, 16385u}) {
        const auto counts = ::distribution(argv[1], tokens);
        for (const auto policy : test::policies) {
            for (const auto lanes : {1u, 7u, 32u, 131u}) {
                ::verify(counts, {lanes, 4, policy});
            }
        }
    }
}
