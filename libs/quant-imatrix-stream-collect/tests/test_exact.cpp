#include "test.hpp"

#include <random>

namespace {
// Independent reference: square the FP32 mantissa as an integer and add
// individual bits, with one byte per binary position.
class Reference {
    std::array<unsigned char, 640> bits_{};

public:
    void add(float x) {
        const auto raw = std::bit_cast<std::uint32_t>(x);
        const auto exponent = (raw >> 23) & 255;
        const std::uint64_t mantissa = (raw & 0x7fffff) | (exponent ? 0x800000 : 0);
        std::size_t pos = exponent ? 2 * (exponent - 1) : 0;
        auto carry = mantissa * mantissa;
        while (carry) {
            carry += bits_[pos];
            bits_[pos++] = static_cast<unsigned char>(carry % 2);
            carry /= 2;
        }
    }

    double value() const {
        std::size_t top = bits_.size();
        while (top && !bits_[top - 1]) --top;
        const auto bottom = top > 62 ? top - 62 : 0;
        std::uint64_t prefix = 0;
        while (top > bottom) prefix = prefix * 2 + bits_[--top];
        // Fold the remaining tail into the least significant bit before
        // the normal integer-to-double conversion rounds this prefix.
        for (std::size_t i = 0; i < bottom; ++i) prefix |= bits_[i];
        return std::ldexp(static_cast<double>(prefix), static_cast<int>(bottom) - 298);
    }
};
} // namespace

int main() {
    constexpr float tiny = std::numeric_limits<float>::denorm_min();
    constexpr float huge = std::numeric_limits<float>::max();
    constexpr float data[] = {0x1p27f, 1, 1, 1, 1};
    for (auto backend : test::backends()) {
        imatrix::Tensor exact(1), sequential(1, {imatrix::Summation::fp64});
        exact.add(data, backend);
        sequential.add(data, backend);
        CHECK(exact.sum_sq()[0] == 0x1p54 + 4);
        CHECK(sequential.sum_sq()[0] == 0x1p54);

        imatrix::Tensor ties(4);
        constexpr float half[] = {0x1p27f, 0x1p27f, tiny, huge,
                                  1, 1, -tiny, -huge, 1, 1, 0, 0};
        ties.add(half, backend);
        CHECK(ties.sum_sq()[0] == 0x1p54);
        CHECK(ties.sum_sq()[2] == 0x1p-297);
        CHECK(ties.sum_sq()[3] == 2.0 * huge * huge);
        constexpr float extra[] = {tiny, 2, 0, 0};
        ties.add(extra, backend);
        CHECK(ties.sum_sq()[0] == 0x1p54 + 4);
        CHECK(ties.sum_sq()[1] == 0x1p54 + 8);

        std::mt19937 rng(917);
        std::array<Reference, 19> reference, bf_reference;
        imatrix::Tensor bf(bf_reference.size());
        std::array<std::uint16_t, 19 * 13> packed{};
        imatrix::Tensor t(reference.size());
        std::array<float, 19 * 13> block{};
        for (int k = 0; k < 127; ++k) {
            for (std::size_t i = 0; i < block.size(); ++i) {
                auto bits = static_cast<std::uint32_t>(rng());
                if ((bits & 0x7f800000) == 0x7f800000) bits &= ~0x00800000u;
                if (i % reference.size() == 0) bits &= 0x807fffffu;
                block[i] = std::bit_cast<float>(bits);
                reference[i % reference.size()].add(block[i]);
                packed[i] = static_cast<std::uint16_t>(bits >> 16);
                bf_reference[i % reference.size()].add(std::bit_cast<float>(bits & 0xffff0000u));
            }
            t.add(block, backend);
            bf.add_bf16(packed, backend);
            for (std::size_t j = 0; j < reference.size(); ++j) {
                CHECK(t.sum_sq()[j] == reference[j].value());
                CHECK(bf.sum_sq()[j] == bf_reference[j].value());
            }
        }
    }
}
