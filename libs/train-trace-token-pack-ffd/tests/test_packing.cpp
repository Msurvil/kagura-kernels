#include "check.hpp"

#include <array>
#include <cmath>
#include <initializer_list>

using namespace token_pack;

static void check_sources(const Packer& packer, std::size_t b,
                          std::initializer_list<std::uint32_t> ids) {
    const auto bin = packer.bin(b);
    CHECK(bin.size() == ids.size());
    std::size_t i = 0;
    for (auto id : ids) CHECK(bin[i++].source_index == id);
}

int main() {
    Packer p;
    constexpr std::array lengths{1u, 4u, 7u, 5u};
    p.pack_lengths(lengths, {10, Algorithm::FirstFitDecreasing});
    CHECK(p.bin_count() == 2);
    check_sources(p, 0, {2, 0});
    check_sources(p, 1, {3, 1});
    CHECK(p.stats().useful_tokens == 17);
    CHECK(p.stats().total_bin_tokens == 20);
    CHECK(std::abs(p.stats().efficiency() - 0.85) < 1e-15);

    p.pack_lengths(lengths, {10, Algorithm::BestFitDecreasing});
    check_sources(p, 0, {2});
    check_sources(p, 1, {3, 1, 0});

    p.pack_lengths(lengths, {10, Algorithm::NextFit});
    CHECK(p.bin_count() == 3);
    check_sources(p, 0, {0, 1});
    check_sources(p, 1, {2});
    check_sources(p, 2, {3});

    for (auto algorithm : test::algorithms) {
        for (auto length : test::contexts) {
            const std::vector<std::uint32_t> exact{length, length - 1, 1, length / 2, length / 2};
            p.pack_lengths(exact, {length, algorithm});
            CHECK(p.context() == length);
            CHECK(p.segment_count() == exact.size());
            CHECK(p.bin_count() == 3);
            CHECK(p.stats().efficiency() == 1.0);

            const std::vector<std::uint32_t> sparse(257, length / 2 + 1);
            p.pack_lengths(sparse, {length, algorithm});
            CHECK(p.bin_count() == sparse.size());
            CHECK(p.stats().total_bin_tokens == sparse.size() * length);
            for (std::size_t i = 0; i < sparse.size(); ++i) check_sources(p, i, {static_cast<unsigned>(i)});
        }
        p.pack_lengths({}, {1, algorithm});
        CHECK(p.bin_count() == 0 && p.segment_count() == 0);
        CHECK(p.stats() == Statistics{});
        CHECK(p.stats().efficiency() == 0.0);
    }

    // Total useful tokens and bin capacity both exceed a 32-bit counter.
    const std::vector<std::uint32_t> full(131073, max_context);
    p.pack_lengths(full, {max_context, Algorithm::FirstFitDecreasing});
    CHECK(p.stats().useful_tokens == (1ULL << 32) + max_context);
    CHECK(p.stats().total_bin_tokens == p.stats().useful_tokens);
}
