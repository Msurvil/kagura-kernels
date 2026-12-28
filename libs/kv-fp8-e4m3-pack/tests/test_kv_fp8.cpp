// SPDX-License-Identifier: MIT
#include "kv_fp8/kv_fp8.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <string_view>

namespace {
using namespace kv_fp8;
using Limits = std::numeric_limits<float>;

#define CHECK(expr) do { if (!(expr)) { \
    std::cerr << "Check failed on line " << __LINE__ << ": " #expr "\n"; \
    std::exit(EXIT_FAILURE); \
} } while (false)

constexpr std::uint32_t bits(float value) {
    return std::bit_cast<std::uint32_t>(value);
}

constexpr float from_bits(std::uint32_t value) {
    return std::bit_cast<float>(value);
}

// Independent arithmetic definition of the OCP format.
float decode_reference(unsigned code) {
    const int exponent = static_cast<int>((code >> 3) & 15u);
    const int fraction = static_cast<int>(code & 7u);
    if (exponent == 15 && fraction == 7) {
        return from_bits((code & 128u) ? 0xffc00000u : 0x7fc00000u);
    }
    const float magnitude = std::ldexp(static_cast<float>(fraction + (exponent ? 8 : 0)),
                                       std::max(1, exponent) - 10);
    return (code & 128u) ? -magnitude : magnitude;
}

// Locate the closest value by searching the exact midpoints, with ties to even.
unsigned encode_reference(float value) {
    const unsigned sign = std::signbit(value) ? 128u : 0u;
    if (std::isnan(value)) return sign | 127u;
    const auto magnitude = std::abs(value);
    unsigned lo = 0, hi = 126;
    while (lo < hi) {
        const unsigned mid = (lo + hi) / 2;
        const float tie = (decode_reference(mid) + decode_reference(mid + 1)) * 0.5f;
        if (magnitude < tie || (magnitude == tie && (mid & 1u) == 0)) hi = mid;
        else lo = mid + 1;
    }
    return sign | lo;
}

template<class F>
void for_each_boundary(F check) {
    for (unsigned lo = 0; lo < 126; ++lo) {
        const float mid = (decode_reference(lo) + decode_reference(lo + 1)) * 0.5f;
        for (float x : {std::nextafter(mid, 0.0f), mid, std::nextafter(mid, Limits::infinity())}) {
            check(x);
            check(-x);
        }
    }
}

void test_format() {
    static_assert(bits(e4m3fn_to_fp32(0x80)) == 0x80000000u);
    static_assert(e4m3fn_to_fp32(1) == 0x1p-9f);
    static_assert(e4m3fn_to_fp32(8) == 0x1p-6f);
    static_assert(e4m3fn_to_fp32(0x7e) == 448.0f);
    static_assert(fp32_to_e4m3fn(-0x1p-10f) == 0x80);
    for (unsigned code = 0; code < 256; ++code) {
        const auto value = e4m3fn_to_fp32(static_cast<std::uint8_t>(code));
        CHECK(bits(value) == bits(decode_reference(code)));
        CHECK(bits(e4m3fn_lut[code]) == bits(value));
        CHECK(fp32_to_e4m3fn(value) == code);
    }
    for_each_boundary([](float x) { CHECK(fp32_to_e4m3fn(x) == encode_reference(x)); });
    for (float x : {448.0f, std::nextafter(448.0f, 449.0f), 449.0f, 464.0f, 480.0f,
                    Limits::max(), Limits::infinity()}) {
        CHECK(fp32_to_e4m3fn(x) == 0x7e);
        CHECK(fp32_to_e4m3fn(-x) == 0xfe);
    }
    CHECK(fp32_to_e4m3fn(from_bits(0x7f800001u)) == 0x7f);
    CHECK(fp32_to_e4m3fn(from_bits(0xffc00001u)) == 0xff);
    std::mt19937 rng(183);
    for (int trial = 0; trial < 200000; ++trial) {
        const float x = from_bits(static_cast<std::uint32_t>(rng()));
        CHECK(fp32_to_e4m3fn(x) == encode_reference(x));
    }
}

template<std::size_t D>
void test_helpers() {
    std::array<std::uint16_t, D> raw{};
    std::array<float, D> bf{}, half{};
    for (unsigned base = 0; base < 65536; base += static_cast<unsigned>(D)) {
        for (std::size_t i = 0; i < D; ++i) raw[i] = static_cast<std::uint16_t>(base + i);
        bf16_head_to_fp32<D>(raw.data(), bf.data());
        fp16_head_to_fp32<D>(raw.data(), half.data());
        for (std::size_t i = 0; i < D; ++i) {
            const unsigned h = raw[i];
            CHECK(bits(bf[i]) == h * 65536u);
            const int exponent = static_cast<int>((h >> 10) & 31u);
            const unsigned fraction = h & 1023u;
            const bool negative = h >= 32768;
            if (exponent == 31) {
                CHECK(std::isinf(half[i]) == (fraction == 0));
                CHECK(std::isnan(half[i]) == (fraction != 0));
                CHECK(std::signbit(half[i]) == negative);
                CHECK((bits(half[i]) & 0x7fffffu) == fraction * 8192u);
            } else {
                const float x = std::ldexp(static_cast<float>(fraction + (exponent ? 1024u : 0u)),
                                           std::max(exponent, 1) - 25);
                CHECK(bits(half[i]) == bits(negative ? -x : x));
            }
        }
    }
}

template<std::size_t B>
float dot_reference(const float* q, const float* decoded) {
    std::array<float, 8> lane{};
    for (std::size_t j = 0; j < 8; ++j) {
        for (std::size_t i = j; i < B; i += 8) lane[j] += q[i] * decoded[i];
    }
    for (std::size_t width = 4; width != 0; width /= 2) {
        for (std::size_t i = 0; i < width; ++i) lane[i] += lane[i + width];
    }
    return std::isnan(lane[0]) ? from_bits(0x7fc00000u) : lane[0];
}

template<std::size_t B>
void check_decode_dot(const Block<B>& key, const float* q, Backend backend) {
    std::array<float, B> scalar{};
    std::array<float, B + 2> result{};
    result.front() = result.back() = -12345.0f;
    unpack_fp8_block_to_fp32(key, scalar.data(), Backend::Scalar);
    unpack_fp8_block_to_fp32(key, result.data() + 1, backend);
    CHECK(result.front() == -12345.0f && result.back() == -12345.0f);
    for (std::size_t i = 0; i < B; ++i) {
        CHECK(bits(scalar[i]) == bits(decode_reference(key.data[i]) * key.scale));
        CHECK(bits(scalar[i]) == bits(result[i + 1]));
    }
    const auto expected = dot_reference<B>(q, scalar.data());
    CHECK(bits(dot_fp32_fp8_block(q, key, Backend::Scalar)) == bits(expected));
    CHECK(bits(dot_fp32_fp8_block(q, key, backend)) == bits(expected));
}

template<std::size_t B>
void check_block(const float* x, const float* q, Backend backend) {
    Block<B> scalar, candidate;
    pack_fp32_to_fp8_block(x, scalar, Backend::Scalar);
    pack_fp32_to_fp8_block(x, candidate, backend);
    float peak = 0;
    for (std::size_t i = 0; i < B; ++i) {
        if (std::isfinite(x[i])) peak = std::max(peak, std::abs(x[i]));
    }
    const float scale = peak == 0 ? 1.0f : std::max(Limits::denorm_min(), peak / 448.0f);
    CHECK(bits(scalar.scale) == bits(scale));
    CHECK(bits(scalar.scale) == bits(candidate.scale));
    for (std::size_t i = 0; i < B; ++i) {
        CHECK(scalar.data[i] == encode_reference(x[i] / scale));
        CHECK(scalar.data[i] == candidate.data[i]);
        if (std::isfinite(x[i])) CHECK(std::isfinite(decode_reference(candidate.data[i]) * scale));
    }
    check_decode_dot(candidate, q, backend);
}

template<std::size_t B>
void test_blocks(Backend backend) {
    std::array<float, B + 1> values{}, queries{};
    float* x = values.data() + 1;
    float* q = queries.data() + 1;
    std::fill_n(q, B, 1.0f);
    for (unsigned base = 0; base < 256; base += static_cast<unsigned>(B)) {
        Block<B> key;
        key.scale = 1.75f;
        for (std::size_t i = 0; i < B; ++i) key.data[i] = static_cast<std::uint8_t>(base + i);
        check_decode_dot(key, q, backend);
    }

    check_block<B>(x, q, backend);
    x[0] = -0.0f;
    x[1] = Limits::infinity();
    x[2] = -Limits::infinity();
    x[3] = from_bits(0x7f800001u);
    x[4] = from_bits(0xffc0beefu);
    check_block<B>(x, q, backend);
    x[5] = -1.25f;
    check_block<B>(x, q, backend);
    for (float peak : {Limits::denorm_min(), 224.0f * Limits::denorm_min(),
                       225.0f * Limits::denorm_min(), Limits::min(), Limits::max()}) {
        std::fill_n(x, B, -peak);
        x[B - 1] = peak;
        check_block<B>(x, q, backend);
    }

    // Anchor the scale to one and exercise every FP8 tie through the block encoder.
    x[0] = 448;
    std::size_t index = 1;
    for_each_boundary([&](float v) {
        x[index++] = v;
        if (index == B) {
            check_block<B>(x, q, backend);
            index = 1;
        }
    });
    check_block<B>(x, q, backend);

    std::mt19937 rng(90210);
    std::normal_distribution<float> gaussian;
    for (int trial = 0; trial < 3000; ++trial) {
        for (std::size_t i = 0; i < B; ++i) {
            const auto word = static_cast<std::uint32_t>(rng());
            switch (trial % 4) {
                case 0: x[i] = from_bits(word); break;
                case 1: x[i] = from_bits(word & 0x807fffffu); break;
                case 2: x[i] = std::ldexp(gaussian(rng), trial % 239 - 119); break;
                default: x[i] = gaussian(rng); break;
            }
            q[i] = gaussian(rng);
        }
        check_block<B>(x, q, backend);
    }
    q[3] = Limits::infinity();
    q[5] = -Limits::infinity();
    q[9] = from_bits(0xffc01234);
    check_block<B>(x, q, backend);
}

struct Energy {
    double signal = 0, noise = 0;
    void add(double exact, double approximate) {
        signal += exact * exact;
        noise += (exact - approximate) * (exact - approximate);
    }
    double snr() const { return 10.0 * std::log10(signal / noise); }
};

template<std::size_t B>
void test_quality(bool outliers) {
    std::mt19937 rng(301);
    std::normal_distribution<float> gaussian;
    std::array<float, B> x{}, q{}, decoded{};
    Energy values, ordinary_values, scores;
    for (unsigned trial = 0; trial < 4096; ++trial) {
        const float sigma = std::ldexp(1.0f, static_cast<int>(trial % 7) - 3);
        for (std::size_t i = 0; i < B; ++i) {
            x[i] = sigma * gaussian(rng);
            q[i] = gaussian(rng);
        }
        if (outliers) x[trial % B] *= 48;
        Block<B> key;
        pack_fp32_to_fp8_block(x.data(), key);
        unpack_fp8_block_to_fp32(key, decoded.data());
        double exact_score = 0;
        for (std::size_t i = 0; i < B; ++i) {
            values.add(x[i], decoded[i]);
            // A well-represented peak can dominate the total signal energy.
            if (i != trial % B) ordinary_values.add(x[i], decoded[i]);
            exact_score += static_cast<double>(x[i]) * q[i];
            // Half a subnormal step, or the worst relative error at a normal midpoint.
            const float bound = std::max(key.scale * 0x1p-10f, std::abs(x[i]) / 17.0f);
            CHECK(std::abs(x[i] - decoded[i]) <= bound + std::abs(x[i]) * 2.0e-7f);
        }
        scores.add(exact_score, dot_fp32_fp8_block(q.data(), key));
    }
    std::cout << "B=" << B << (outliers ? " outliers" : " Gaussian")
              << " value SNR " << values.snr() << " dB, score SNR " << scores.snr() << " dB";
    if (outliers) {
        std::cout << ", excluding injected peaks " << ordinary_values.snr() << " dB";
        CHECK(ordinary_values.snr() > 30.0);
    }
    std::cout << '\n';
    CHECK(values.snr() > 30.0);
    CHECK(scores.snr() > 30.0);
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return EXIT_FAILURE;
    const std::string_view suite = argv[1];
    if (suite == "format") {
        test_format();
    } else if (suite == "helpers") {
        test_helpers<64>();
        test_helpers<128>();
        test_helpers<192>();
        test_helpers<256>();
    } else if (suite == "kernels" || suite == "avx2") {
        CHECK(selected_backend(Backend::Scalar) == Backend::Scalar);
        CHECK(selected_backend() == selected_backend(Backend::AVX2));
        if (suite == "avx2" && selected_backend() != Backend::AVX2) return 77;
        const auto backend = suite == "avx2" ? Backend::AVX2 : Backend::Auto;
        test_blocks<32>(backend);
        test_blocks<64>(backend);
    } else if (suite == "quality") {
        for (bool outliers : {false, true}) {
            test_quality<32>(outliers);
            test_quality<64>(outliers);
        }
    } else {
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
