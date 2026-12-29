#include "test.hpp"

#include <random>

int main() {
    std::mt19937 rng(419);
    for (std::size_t width : {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 63, 5120}) {
        const std::size_t tokens = width == 5120 ? 37 : 257;
        // Offset the start to exercise unaligned loads.
        std::vector<float> storage(width * tokens + 1);
        std::vector<std::uint16_t> packed(storage.size());
        auto input = std::span(storage).subspan(1);
        auto bf = std::span(packed).subspan(1);
        std::vector<double> reference(width), bf_reference(width);
        for (std::size_t i = 0; i < input.size(); ++i) {
            const auto exponent = static_cast<std::uint32_t>(rng() % 90 + 78);
            const auto bits = static_cast<std::uint32_t>(rng() & 0x807fffffu) | (exponent << 23);
            input[i] = std::bit_cast<float>(bits);
            bf[i] = static_cast<std::uint16_t>(bits >> 16);
            const double x = input[i];
            const double y = std::bit_cast<float>(bits & 0xffff0000u);
            reference[i % width] += x * x;
            bf_reference[i % width] += y * y;
        }
        for (auto mode : {imatrix::Summation::fp64, imatrix::Summation::exact}) {
            const imatrix::Options opts{mode, true, true};
            imatrix::Tensor single(width, opts), bf_single(width, opts);
            single.add(input, imatrix::Backend::scalar);
            bf_single.add_bf16(bf, imatrix::Backend::scalar);
            if (mode == imatrix::Summation::fp64) {
                CHECK(test::same(single.sum_sq(), reference));
                CHECK(test::same(bf_single.sum_sq(), bf_reference));
            }
            for (auto backend : test::backends()) {
                imatrix::Tensor chunked(width, opts), bf_chunked(width, opts);
                for (std::size_t i = 0; i < tokens; i += 11) {
                    auto length = std::min(tokens - i, std::size_t{11}) * width;
                    chunked.add(input.subspan(i * width, length), backend);
                    bf_chunked.add_bf16(bf.subspan(i * width, length), backend);
                }
                CHECK(chunked.n_tokens() == tokens && bf_chunked.n_tokens() == tokens);
                CHECK(test::same(single.sum_sq(), chunked.sum_sq()));
                CHECK(test::same(single.mean(), chunked.mean()));
                CHECK(test::same(single.m2(), chunked.m2()));
                CHECK(test::same(single.max_abs(), chunked.max_abs()));
                CHECK(test::same(bf_single.sum_sq(), bf_chunked.sum_sq()));
                CHECK(test::same(bf_single.mean(), bf_chunked.mean()));
                CHECK(test::same(bf_single.m2(), bf_chunked.m2()));
                CHECK(test::same(bf_single.max_abs(), bf_chunked.max_abs()));
            }
        }
    }
}
