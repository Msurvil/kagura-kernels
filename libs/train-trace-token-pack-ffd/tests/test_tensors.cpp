#include "check.hpp"

#include <algorithm>
#include <random>

using namespace token_pack;

static void verify(const test::Dataset& data, Options options) {
    Packer p;
    Tensors t;
    p.pack(data.examples, options);
    std::vector<unsigned> visits(data.examples.size());
    std::uint64_t tokens = 0;
    for (std::size_t b = 0; b < p.bin_count(); ++b) {
        p.emit_bin(b, data.examples, t, -101);
        const auto parts = p.bin(b);
        CHECK(!parts.empty());
        CHECK(t.input_ids.size() == options.max_seq_len);
        CHECK(t.loss_mask.size() == t.input_ids.size());
        CHECK(t.position_ids.size() == t.input_ids.size());
        CHECK(t.doc_ids.size() == t.input_ids.size());
        CHECK(t.cu_seqlens.size() == parts.size() + 1);
        CHECK(t.cu_seqlens.front() == 0);
        std::size_t cursor = 0;
        for (std::size_t d = 0; d < parts.size(); ++d) {
            const auto& part = parts[d];
            CHECK(part.source_index < data.examples.size());
            CHECK(++visits[part.source_index] == 1);
            const auto& source = data.examples[part.source_index];
            CHECK(part.length == source.input_ids.size());
            CHECK(part.source_offset == 0);
            CHECK(cursor + part.length <= options.max_seq_len);
            for (std::uint32_t j = 0; j < part.length; ++j) {
                CHECK(t.input_ids[cursor] == source.input_ids[j]);
                CHECK(t.loss_mask[cursor] == source.loss_mask[j]);
                CHECK(t.position_ids[cursor] == static_cast<std::int32_t>(j));
                CHECK(t.doc_ids[cursor] == static_cast<std::int32_t>(d));
                ++cursor;
            }
            CHECK(t.cu_seqlens[d + 1] == static_cast<std::int32_t>(cursor));
        }
        tokens += cursor;
        for (; cursor < options.max_seq_len; ++cursor) {
            CHECK(t.input_ids[cursor] == -101 && t.loss_mask[cursor] == 0);
            CHECK(t.position_ids[cursor] == 0 && t.doc_ids[cursor] == -1);
        }
    }
    CHECK(std::all_of(visits.begin(), visits.end(), [](auto n) { return n == 1; }));
    CHECK(tokens == data.ids.size() && tokens == p.stats().useful_tokens);
}

int main() {
    std::mt19937 rng(1234);
    for (auto length : test::contexts) {
        std::vector<std::uint32_t> sizes{length, length - 1, 1, 1};
        for (int i = 0; i < 256; ++i) {
            sizes.push_back(1 + static_cast<std::uint32_t>(rng() % (length / 8)));
        }
        const test::Dataset data(sizes);
        for (auto algorithm : test::algorithms) verify(data, {length, algorithm});
    }
    // Maximum possible boundary count in a single bin.
    const test::Dataset singletons(std::vector<std::uint32_t>(max_context, 1));
    verify(singletons, {max_context, Algorithm::FirstFitDecreasing});
}
