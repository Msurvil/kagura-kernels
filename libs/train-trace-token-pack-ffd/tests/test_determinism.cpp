#include "check.hpp"

#include <algorithm>

using namespace token_pack;

int main() {
    std::vector<std::uint32_t> lengths;
    for (int i = 0; i < 350; ++i) {
        lengths.insert(lengths.end(), {15, 1, 15, 33, 1, 17, 6, 9});
    }
    const test::Dataset data(lengths);
    Packer reused;
    reused.reserve(lengths.size() * 2);
    for (auto algorithm : test::algorithms) {
        const Options options{32, algorithm, Oversize::split_stride, 15};
        Packer fresh;
        fresh.pack(data.examples, options);
        for (int repeat = 0; repeat < 5; ++repeat) {
            reused.pack_lengths(lengths, {17, Algorithm::BestFitDecreasing, Oversize::drop});
            reused.pack_lengths(lengths, options);
            CHECK(fresh.stats() == reused.stats());
            CHECK(fresh.bin_count() == reused.bin_count());
            Tensors x;
            Tensors y;
            for (std::size_t b = 0; b < fresh.bin_count(); ++b) {
                const auto a = fresh.bin(b);
                const auto c = reused.bin(b);
                CHECK(std::equal(a.begin(), a.end(), c.begin(), c.end()));
                fresh.emit_bin(b, data.examples, x);
                reused.emit_bin(b, data.examples, y);
                CHECK(x.input_ids == y.input_ids);
                CHECK(x.position_ids == y.position_ids);
                CHECK(x.loss_mask == y.loss_mask);
                CHECK(x.doc_ids == y.doc_ids);
                CHECK(x.cu_seqlens == y.cu_seqlens);
            }
        }
    }
}
