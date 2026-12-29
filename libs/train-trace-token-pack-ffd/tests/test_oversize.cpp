#include "check.hpp"

#include <array>
#include <limits>

using namespace token_pack;

static void verify(Options options) {
    constexpr std::uint32_t length = 8;
    const test::Dataset data({1, 17, 8, 9, 16, 2});
    Packer p;
    Tensors out;
    p.pack(data.examples, options);
    const auto& stats = p.stats();
    CHECK(stats.input_tokens == 53);
    CHECK(stats.input_tokens == stats.useful_tokens + stats.dropped_tokens + stats.truncated_tokens);
    const bool split = options.oversize == Oversize::split_stride;
    const bool drop = options.oversize == Oversize::drop;
    CHECK(stats.split_examples == (split ? 3 : 0));
    CHECK(stats.dropped_examples == (drop ? 3 : 0));
    CHECK(stats.truncated_examples == (drop || split ? 0 : 3));
    CHECK(stats.truncated_tokens == (drop || split ? 0 : 18));
    CHECK(stats.dropped_tokens == (drop ? 42 : 0));

    std::vector<unsigned> visits(data.ids.size());
    std::size_t used = 0;
    for (std::size_t b = 0; b < p.bin_count(); ++b) {
        p.emit_bin(b, data.examples, out);
        std::size_t cursor = 0;
        std::int32_t doc = 0;
        for (const auto& s : p.bin(b)) {
            const auto& src = data.examples[s.source_index];
            CHECK(src.input_ids.size() == s.source_length);
            CHECK(s.source_offset + s.length <= s.source_length);
            if (s.source_length <= length) {
                CHECK(s.source_offset == 0 && s.length == s.source_length);
            } else if (split) {
                const auto step = options.stride == 0 ? length : options.stride;
                CHECK(s.source_offset % step == 0);
                CHECK(s.length == step || s.source_offset + s.length == s.source_length);
            } else {
                CHECK(!drop && s.source_offset == 0 && s.length == length);
            }
            for (std::uint32_t j = 0; j < s.length; ++j) {
                const auto token = src.input_ids[s.source_offset + j];
                CHECK(out.input_ids[cursor] == token);
                CHECK(out.loss_mask[cursor] == src.loss_mask[s.source_offset + j]);
                CHECK(out.position_ids[cursor] == static_cast<std::int32_t>(j));
                CHECK(out.doc_ids[cursor] == doc);
                ++visits[static_cast<std::size_t>(token)];
                ++cursor;
            }
            ++doc;
            CHECK(out.cu_seqlens[static_cast<std::size_t>(doc)] == static_cast<std::int32_t>(cursor));
        }
        used += cursor;
    }
    CHECK(used == stats.useful_tokens);
    for (auto src : data.examples) {
        for (std::size_t i = 0; i < src.input_ids.size(); ++i) {
            const bool kept = src.input_ids.size() <= length || split || (!drop && i < length);
            const auto index = static_cast<std::size_t>(src.input_ids[i]);
            CHECK(visits[index] == static_cast<unsigned>(kept));
        }
    }
}

int main() {
    for (auto algorithm : test::algorithms) {
        verify({8, algorithm, Oversize::split_stride});
        verify({8, algorithm, Oversize::split_stride, 1});
        verify({8, algorithm, Oversize::split_stride, 3});
        verify({8, algorithm, Oversize::truncate});
        verify({8, algorithm, Oversize::drop});

        Packer p;
        constexpr auto huge = std::numeric_limits<std::uint32_t>::max();
        constexpr std::array lengths{huge, huge};
        p.pack_lengths(lengths, {4096, algorithm, Oversize::drop});
        CHECK(p.bin_count() == 0 && p.stats().dropped_tokens == 2ULL * huge);
        p.pack_lengths(lengths, {4096, algorithm, Oversize::truncate});
        CHECK(p.stats().input_tokens == 2ULL * huge && p.stats().useful_tokens == 8192);
        CHECK(p.stats().truncated_tokens == 2ULL * huge - 8192);
    }
}
