#include "check.hpp"

#include <array>
#include <limits>
#include <stdexcept>

using namespace token_pack;

int main() {
    Packer p;
    Tensors t;
    constexpr std::array lengths{1u, 2u, 3u};
    p.pack_lengths(lengths, {8});
    for (auto option : {Options{0}, Options{max_context + 1},
                        Options{8, Algorithm::FirstFitDecreasing, Oversize::split_stride, 9},
                        Options{8, Algorithm::BestFitDecreasing, Oversize::drop, 1},
                        Options{8, static_cast<Algorithm>(99)},
                        Options{8, Algorithm::FirstFitDecreasing, static_cast<Oversize>(99)}}) {
        check_throws<std::invalid_argument>([&] { p.pack_lengths(lengths, option); });
    }
    check_throws<std::invalid_argument>([&] { p.pack_lengths(std::array{1u, 0u}); });
    check_throws<std::invalid_argument>([&] { t.reserve(0); });
    check_throws<std::length_error>([&] { p.reserve(std::numeric_limits<std::size_t>::max()); });
    check_throws<std::length_error>([&] {
        constexpr auto max = std::numeric_limits<std::uint32_t>::max();
        p.pack_lengths(std::array{max, max}, {1});
    });
    CHECK(p.bin_count() == 1 && p.context() == 8);
    check_throws<std::out_of_range>([&] { (void)p.bin(1); });
    check_throws<std::out_of_range>([&] { p.emit_bin(1, {}, t); });
    check_throws<std::invalid_argument>([&] { p.emit_bin(0, {}, t); });
    test::Dataset data({1, 2, 3});
    p.emit_bin(0, data.examples, t);
    CHECK(t.cu_seqlens.back() == 6);
    data.masks[3] = 2;
    check_throws<std::invalid_argument>([&] { p.emit_bin(0, data.examples, t); });
    data.masks[3] = 0;
    data.examples[2] = data.examples[1];
    check_throws<std::invalid_argument>([&] { p.emit_bin(0, data.examples, t); });
    data.examples[2].loss_mask = {};
    check_throws<std::invalid_argument>([&] { p.pack(data.examples); });
    check_throws<std::invalid_argument>([&] { p.emit_bin(0, data.examples, t); });
}
