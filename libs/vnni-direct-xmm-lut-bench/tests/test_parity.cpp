#include "check.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace test {

std::uint32_t random_word() {
    static std::uint32_t state = 0x83ce2597u;
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

template<std::size_t N>
float parity(xmm_lut::Shape s) {
    using namespace xmm_lut;
    std::vector<PackedBlock<N>> w(s.rows * s.blocks_per_row);
    std::vector<Q8> x(s.tokens * s.blocks_per_row);
    std::vector<Result> ref(s.rows * s.tokens), actual(ref.size());
    unsigned position = 0;
    for (auto& block : w) {
        Keys keys{};
        for (auto& key : keys) {
            // One full permutation, followed by unconstrained random keys.
            const auto value = position < N ? position * 541u + 47u : test::random_word();
            key = static_cast<std::uint16_t>(value % N);
            ++position;
        }
        CHECK(xmm_lut::pack(keys, block));
    }
    for (auto& block : x)
        for (auto& byte : block.values)
            byte = static_cast<std::uint8_t>(test::random_word());

    constexpr float scale = 0.00371f;
    CHECK(xmm_lut::gemv<N>(s, w, x, ref, {Backend::scalar, Dot::automatic, scale}) == Status::ok);
    float max_error = 0;
    const auto cpu = xmm_lut::cpu_features();
    for (const auto backend : {Backend::gpr, Backend::direct_xmm}) {
        for (const auto dot : {Dot::automatic, Dot::avx2, Dot::avx_vnni}) {
            if ((dot == Dot::avx2 && !cpu.avx2) || (dot == Dot::avx_vnni && !cpu.avx_vnni))
                continue;
            std::fill(actual.begin(), actual.end(), Result{123456789, -1.0f});
            CHECK(xmm_lut::gemv<N>(s, w, x, actual, {backend, dot, scale}) == Status::ok);
            for (std::size_t i = 0; i < ref.size(); ++i) {
                CHECK(actual[i].sum == ref[i].sum);
                CHECK(std::bit_cast<std::uint32_t>(actual[i].scaled)
                      == std::bit_cast<std::uint32_t>(ref[i].scaled));
                max_error = std::max(max_error, std::abs(actual[i].scaled - ref[i].scaled));
            }
        }
    }
    return max_error;
}

} // namespace test

int main() {
    float error = 0;
    for (unsigned m = 1; m <= 8; ++m) {
        for (const auto blocks : {1u, 3u, 9u, 20u}) {
            const xmm_lut::Shape s{17, blocks, m};
            error = std::max(error, test::parity<256>(s));
            error = std::max(error, test::parity<2048>(s));
        }
    }
    std::printf("M=1..8  max_abs_err=%g\n", static_cast<double>(error));
    CHECK(error <= 1e-6f);
}
