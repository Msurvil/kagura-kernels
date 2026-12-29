#include "check.hpp"

#include <rmsnorm_q8/rmsnorm_q8.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <string_view>
#include <type_traits>
#include <vector>

namespace rq = rmsnorm_q8;
using rq::BFloat16;
using rq::Block;
using rq::Shape;
using rq::Status;

namespace test {

template<class Input>
Input encode(float x) {
    if constexpr (std::is_same_v<Input, float>) {
        return x;
    } else {
        return BFloat16::from_float(x);
    }
}

void check_block(const Block& b) {
    CHECK(std::isfinite(b.scale) && b.scale >= 0);
    int sum = 0;
    for (const auto q : b.q) {
        CHECK(q >= -127);
        CHECK(b.scale != 0 || q == 0);
        sum += q;
    }
    CHECK(b.sum == sum);
}

void compare(Shape s, std::span<const Block> gold, std::span<const Block> got) {
    const auto stride = s.width / rq::block_size;
    double min_cosine = 1;
    int max_diff = 0;
    for (std::size_t t = 0; t < s.rows; ++t) {
        double dot = 0, norm_a = 0, norm_b = 0;
        for (std::size_t i = t * stride; i < (t + 1) * stride; ++i) {
            const auto& a = gold[i];
            const auto& b = got[i];
            test::check_block(a);
            test::check_block(b);
            CHECK(std::abs(a.scale - b.scale) <=
                  2e-6 * a.scale + std::numeric_limits<float>::denorm_min());
            for (std::size_t j = 0; j < rq::block_size; ++j) {
                max_diff = std::max(max_diff, std::abs(a.q[j] - b.q[j]));
                const double x = static_cast<double>(a.scale) * a.q[j];
                const double y = static_cast<double>(b.scale) * b.q[j];
                dot += x * y;
                norm_a += x * x;
                norm_b += y * y;
            }
        }
        if (norm_a == 0 || norm_b == 0) {
            CHECK(norm_a == norm_b);
        } else {
            min_cosine = std::min(min_cosine, dot / std::sqrt(norm_a * norm_b));
        }
    }
    std::printf("T=%zu D=%zu min cosine %.12f max code difference %d\n",
                s.rows, s.width, min_cosine, max_diff);
    CHECK(min_cosine >= 0.9999);
    CHECK(max_diff <= 1);
}

template<class Input>
std::vector<Block> verify(Shape s, std::span<const Input> x, std::span<const float> gamma) {
    const auto n = s.rows * s.width;
    std::vector<Block> gold(n / rq::block_size), fused(gold.size()), baseline(gold.size());
    std::vector<float> scratch(n, std::numeric_limits<float>::quiet_NaN());
    CHECK(rq::reference(s, x, gamma, gold) == Status::ok);
    CHECK(rq::fused_avx2(s, x, gamma, fused) == Status::ok);
    CHECK(rq::unfused_avx2(s, x, gamma, baseline, scratch) == Status::ok);
    for (const auto y : scratch) {
        CHECK(std::isfinite(y));
    }
    test::compare(s, gold, fused);
    CHECK(std::memcmp(fused.data(), baseline.data(), fused.size() * sizeof(Block)) == 0);
    return fused;
}

void blocks() {
    std::array<float, 128> x, gamma;
    x.fill(3);
    // epsilon = 7 gives inv_rms = 1/4. These weights set the block scales
    // to 3, 3, 6, and 1.5 and distinguish all lanes of both signed packs.
    gamma.fill(508);
    std::fill_n(gamma.data() + 32, 32, -508);
    for (int j = 0; j < 32; ++j) {
        gamma[64 + j] = 8.0f * static_cast<float>(j - 16);
        gamma[96 + j] = static_cast<float>(2 * j - 31);
    }
    gamma[64] = 1016;
    gamma[96] = -254;
    const auto result = test::verify<float>({1, 128, 7}, x, gamma);
    CHECK(result[0].scale == 3 && result[0].sum == 4064);
    CHECK(result[1].scale == 3 && result[1].sum == -4064);
    CHECK(result[2].scale == 6 && result[2].q[0] == 127);
    CHECK(result[3].scale == 1.5f && result[3].q[0] == -127);
    for (int j = 1; j < 32; ++j) {
        CHECK(result[2].q[j] == j - 16);
        CHECK(result[3].q[j] == (j - 15) - (j % 2 == 0 ? 1 : 0));
    }
}

void bf16() {
    static_assert(BFloat16::from_float(1.0f).bits == 0x3f80);
    static_assert(BFloat16{0xc020}.to_float() == -2.5f);
    static_assert(BFloat16::from_float(1.00390625f).bits == 0x3f80);
    static_assert(BFloat16::from_float(1.01171875f).bits == 0x3f82);
    static_assert(BFloat16::from_float(-0.0f).bits == 0x8000);
    static_assert(BFloat16::from_float(std::numeric_limits<float>::max()).bits == 0x7f7f);
    for (unsigned i = 0; i <= 0xffff; ++i) {
        const auto bits = static_cast<std::uint16_t>(i);
        const float value = BFloat16{bits}.to_float();
        if (std::isfinite(value)) {
            CHECK(BFloat16::from_float(value).bits == bits);
        }
    }

    std::array<BFloat16, 32> x{};
    std::array<float, 32> gamma;
    gamma.fill(2.0f);
    x[0] = BFloat16{0x3f80};
    x[1] = BFloat16{0xbf00};
    std::array<Block, 1> result{};
    CHECK(rq::reference({1, 32, 0}, x, gamma, result) == Status::ok);
    CHECK(result[0].q[0] == 127 && result[0].q[1] == -64);
    CHECK(std::abs(result[0].scale - 2.0 / (127.0 * std::sqrt(1.25 / 32))) < 1e-7);
    if (rq::avx2_available()) {
        test::verify<BFloat16>({1, 32, 0}, x, gamma);
    }
}

template<class Input>
void parity() {
    std::mt19937 rng(27435);
    const auto sample = [&] {
        return static_cast<float>(static_cast<int>(rng() % 65537u) - 32768) / 8192.0f;
    };
    for (const auto s : {Shape{1, 32}, Shape{13, 96, 0}, Shape{16, 2048}, Shape{64, 4096},
                         Shape{256, 5120}, Shape{7, 8192, 1e-7f}}) {
        std::vector<Input> x(s.rows * s.width);
        std::vector<float> gamma(s.width);
        for (auto& weight : gamma) {
            weight = sample();
        }
        for (auto& value : x) {
            value = test::encode<Input>(sample());
        }
        test::verify<Input>(s, x, gamma);
    }
}

template<class Input>
void zeros() {
    std::array<Input, 192> x{};
    std::array<float, 64> gamma;
    gamma.fill(-1);
    x[65] = test::encode<Input>(-2);
    x[159] = test::encode<Input>(2);
    x[160] = test::encode<Input>(-0.0f);
    for (const float epsilon : {0.f, 1e-5f}) {
        const auto result = test::verify<Input>({3, 64, epsilon}, x, gamma);
        for (std::size_t i = 0; i < result.size(); ++i) {
            if (i == 2 || i == 4) {
                CHECK(result[i].scale > 0 && result[i].sum == (i == 2 ? 127 : -127));
            } else {
                CHECK(result[i].scale == 0 && result[i].sum == 0);
            }
        }
    }
    gamma.fill(0);
    for (const auto& b : test::verify<Input>({3, 64}, x, gamma)) {
        CHECK(b.scale == 0 && b.sum == 0);
    }
}

template<class Input>
void extremes() {
    constexpr float high = std::numeric_limits<float>::max();
    constexpr float low = std::numeric_limits<float>::denorm_min();
    const float least = std::is_same_v<Input, float> ? low : BFloat16{1}.to_float();
    std::array<Input, 128> x{};
    std::array<float, 64> gamma;
    gamma.fill(1);
    std::fill_n(x.data(), 64, test::encode<Input>(-high));
    std::fill_n(x.data() + 64, 64, test::encode<Input>(least));
    const auto result = test::verify<Input>({2, 64, 0}, x, gamma);
    CHECK(result[0].scale == 1.0f / 127 && result[0].sum == -4064);
    CHECK(result[2].scale == 1.0f / 127 && result[2].sum == 4064);

    gamma.fill(low);
    gamma[32] = 190 * low; // rounded scale of one subnormal, requires clamping
    const auto subnormal = test::verify<Input>({2, 64, 0}, x, gamma);
    CHECK(subnormal[0].scale == low && subnormal[0].sum == -32);
    CHECK(subnormal[1].q[0] == -127 && subnormal[3].q[0] == 127);

    gamma.fill(high);
    x.fill(test::encode<Input>(least));
    x[7] = test::encode<Input>(-high);
    x[70] = test::encode<Input>(high);
    const auto saturated = test::verify<Input>({2, 64, high}, x, gamma);
    CHECK(saturated[0].scale == high / 127 && saturated[0].q[7] == -127);
    CHECK(saturated[2].q[6] == 127);
    test::verify<Input>({2, 64, low}, x, gamma);
}

template<class Input>
void mixed_range() {
    // Alternate ordinary blocks with blocks crossing the FP32 fast path limits.
    // Sweep each exceptional weight through every lane, including negative signs.
    constexpr Shape s{3, 256, 0};
    constexpr float high = std::numeric_limits<float>::max();
    constexpr float low = std::numeric_limits<float>::denorm_min();
    std::array<Input, s.rows * s.width> x;
    std::array<float, s.width> gamma;
    for (std::size_t lane = 0; lane < rq::block_size; ++lane) {
        for (std::size_t i = 0; i < x.size(); ++i) {
            x[i] = test::encode<Input>(static_cast<float>(i % 31 + 1) / 16);
        }
        gamma.fill(0.75f);
        gamma[32 + lane] = -high;
        gamma[96 + lane] = 0x1p32f;
        gamma[160 + lane] = 0x1p-33f;
        gamma[224 + lane] = -low;
        x[s.width + 32 + lane] = test::encode<Input>(0x1p-120f);
        x[2 * s.width + 32 + lane] = test::encode<Input>(0x1p32f);
        const auto result = test::verify<Input>(s, x, gamma);
        CHECK(result[1].q[lane] == -127);
        CHECK(result[9].q[lane] == -127);
        CHECK(result[17].scale == high / 127.0f);
    }
}

void boundaries() {
    std::array<float, 64> data{};
    std::array<float, 64> workspace{};
    std::array<Block, 2> out{};
    out[0].sum = 42;
    workspace[0] = 42;
    const auto invalid = [&](Shape s, Status expected) {
        CHECK(rq::reference(s, data, data, out) == expected);
        CHECK(rq::fused_avx2(s, data, data, out) == expected);
        CHECK(rq::unfused_avx2(s, data, data, out, workspace) == expected);
    };
    invalid({0, 32}, Status::invalid_shape);
    invalid({513, 32}, Status::invalid_shape);
    invalid({1, 0}, Status::invalid_shape);
    invalid({1, 31}, Status::invalid_shape);
    invalid({1, 33}, Status::invalid_shape);
    invalid({2, std::numeric_limits<std::size_t>::max() - 31}, Status::invalid_shape);
    invalid({2, 32, -1}, Status::invalid_epsilon);
    invalid({2, 32, std::numeric_limits<float>::quiet_NaN()}, Status::invalid_epsilon);
    invalid({2, 32, std::numeric_limits<float>::infinity()}, Status::invalid_epsilon);
    invalid({3, 32}, Status::buffer_too_small);
    const Shape s{2, 32};
    CHECK(rq::fused_avx2(s, data, std::span(data).first(31), out) == Status::buffer_too_small);
    CHECK(rq::reference(s, data, data, std::span(out).first(1)) == Status::buffer_too_small);
    CHECK(rq::unfused_avx2(s, data, data, out, std::span(workspace).first(63))
          == Status::buffer_too_small);
    if (!rq::avx2_available()) {
        CHECK(rq::fused_avx2(s, data, data, out) == Status::unsupported_cpu);
        CHECK(rq::unfused_avx2(s, data, data, out, workspace) == Status::unsupported_cpu);
    }
    CHECK(out[0].sum == 42 && workspace[0] == 42);
}

template<class Input>
void batch() {
    constexpr Shape s{512, 2048};
    constexpr auto n = s.rows * s.width;
    constexpr auto blocks = n / rq::block_size;
    // Deliberately offset every span, with guards around writable buffers.
    std::vector<Input> input(n + 1);
    std::vector<float> weights(s.width + 1, 1);
    std::vector<Block> result(blocks + 2);
    std::vector<float> scratch(n + 2, -42);
    auto x = std::span(input).subspan(1);
    auto gamma = std::span(weights).subspan(1);
    auto output = std::span(result).subspan(1, blocks);
    auto workspace = std::span(scratch).subspan(1, n);
    result.front().sum = result.back().sum = 12345;
    for (std::size_t t = 0; t < s.rows; ++t) {
        x[t * s.width + t] = test::encode<Input>(t % 2 == 0 ? -1.f : 1.f);
    }
    const auto expected = test::verify<Input>(s, x, gamma);
    CHECK(rq::fused_avx2(s, x, gamma, output) == Status::ok);
    CHECK(std::memcmp(output.data(), expected.data(), output.size_bytes()) == 0);
    CHECK(result.front().sum == 12345 && result.back().sum == 12345);
    CHECK(rq::unfused_avx2(s, x, gamma, output, workspace) == Status::ok);
    CHECK(std::memcmp(output.data(), expected.data(), output.size_bytes()) == 0);
    CHECK(result.front().sum == 12345 && result.back().sum == 12345);
    CHECK(scratch.front() == -42 && scratch.back() == -42);
    for (std::size_t t = 0; t < s.rows; ++t) {
        const auto i = t * s.width + t;
        CHECK(output[i / 32].q[i % 32] == (t % 2 == 0 ? -127 : 127));
        CHECK(std::abs(workspace[i]) == static_cast<float>(1.0 / std::sqrt(1.0 / s.width + s.epsilon)));
        CHECK(workspace[i + 1] == 0);
    }
}
} // namespace test

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const std::string_view name = argv[1];
    if (name == "bf16") {
        test::bf16();
    } else if (name == "boundaries") {
        test::boundaries();
    } else if (!rq::avx2_available()) {
        std::puts("AVX2 and FMA required");
        return 77;
    } else if (name == "blocks") {
        test::blocks();
    } else if (name == "parity_fp32") {
        test::parity<float>();
    } else if (name == "parity_bf16") {
        test::parity<BFloat16>();
    } else if (name == "zeros") {
        test::zeros<float>();
        test::zeros<BFloat16>();
    } else if (name == "extremes") {
        test::extremes<float>();
        test::extremes<BFloat16>();
    } else if (name == "mixed_range") {
        test::mixed_range<float>();
        test::mixed_range<BFloat16>();
    } else if (name == "batch") {
        test::batch<float>();
        test::batch<BFloat16>();
    } else if (name == "allocations") {
        test::allocations();
    } else {
        return EXIT_FAILURE;
    }
}
