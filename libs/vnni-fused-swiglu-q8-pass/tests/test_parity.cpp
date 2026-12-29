#include "check.hpp"

#include <array>
#include <bit>
#include <random>
#include <vector>

int main() {
    namespace sq = swiglu_q8;
    std::mt19937 random(0x87a1e62u);
    const auto sample = [&] {
        return static_cast<float>(random() >> 8) * 0x1p-23f - 1.0f;
    };
    test::Errors error;
    std::size_t total = 0;
    for (auto mode : test::modes) {
        for (std::size_t width : {2304, 4096, 8192}) {
            for (std::size_t rows = 1; rows <= 8; ++rows) {
                const auto count = rows * width;
                std::vector<float> gate(count), up(count), scratch(count);
                std::vector<sq::Block> gold(count / 32), actual(count / 32), other(count / 32);
                const sq::Batch batch{rows, width, gate, up};
                for (int distribution = 0; distribution < 4; ++distribution) {
                    for (std::size_t i = 0; i < count; ++i) {
                        switch (distribution) {
                        case 0:
                            gate[i] = sample() * 8;
                            up[i] = sample() * 5;
                            break;
                        case 1:
                            gate[i] = sample() * 0.001f;
                            up[i] = std::ldexp(sample(), static_cast<int>(i / 32 % 241) - 120);
                            break;
                        case 2:
                            gate[i] = sample() * 80 - 90;
                            up[i] = sample() * 1e36f;
                            break;
                        default:
                            gate[i] = std::bit_cast<float>(static_cast<std::uint32_t>(random()));
                            up[i] = std::bit_cast<float>(static_cast<std::uint32_t>(random()));
                        }
                    }
                    test::require(sq::reference(batch, gold, mode));
                    test::require(sq::fused(batch, actual, mode));
                    test::require(sq::unfused(batch, other, scratch, mode));
                    for (std::size_t i = 0; i < gold.size(); ++i) {
                        test::verify(actual[i], gold[i], error);
                        test::require(test::identical(actual[i], other[i]));
                    }
                    test::require(sq::fused(batch, other, mode));
                    for (std::size_t i = 0; i < gold.size(); ++i) {
                        test::require(test::identical(actual[i], other[i]));
                    }
                    total += count;
                }
            }
        }
    }
    std::printf("%zu values, min block cosine %.12f, max code error %d, all half sums exact\n",
                total, error.min_cosine, error.max_q);
}
