#include "vnni_table_mxfp8_row_dequant.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <string_view>
#include <vector>

namespace {

std::size_t g_allocations = 0;
bool g_track_allocations = false;

void* allocate_or_throw(std::size_t size) {
    if (g_track_allocations) {
        ++g_allocations;
    }
    if (void* result = std::malloc(size == 0 ? 1 : size)) {
        return result;
    }
    throw std::bad_alloc();
}

}  // namespace

void* operator new(std::size_t size) { return allocate_or_throw(size); }
void* operator new[](std::size_t size) { return allocate_or_throw(size); }
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete[](void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::size_t) noexcept { std::free(ptr); }

namespace {

using vnni_table_mxfp8::decode_e4m3fn;
using vnni_table_mxfp8::decode_e8m0;
using vnni_table_mxfp8::dequantize_rows;
using vnni_table_mxfp8::dequantize_rows_bf16;
using vnni_table_mxfp8::dequantize_rows_scalar;
using vnni_table_mxfp8::float_to_bf16;
using vnni_table_mxfp8::weighted_gather_add;

constexpr std::uint32_t bits(float value) {
    return std::bit_cast<std::uint32_t>(value);
}

static_assert(bits(decode_e4m3fn(0x38u)) == 0x3f800000u);
static_assert(bits(decode_e8m0(127u)) == 0x3f800000u);

bool check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
    }
    return condition;
}

std::uint32_t next_random(std::uint32_t& state) {
    state = state * 1664525u + 1013904223u;
    return state;
}

bool test_decode_all_256() {
    bool ok = true;
    for (unsigned value = 0; value < 256; ++value) {
        const float decoded = decode_e4m3fn(static_cast<std::uint8_t>(value));
        const unsigned exponent = (value >> 3u) & 0xfu;
        const unsigned mantissa = value & 7u;
        const bool nan = exponent == 15u && mantissa == 7u;
        ok &= check(std::isnan(decoded) == nan, "E4M3fn NaN classification");
        if (nan) {
            ok &= check((bits(decoded) & 0x7f800000u) == 0x7f800000u,
                        "E4M3fn NaN exponent bits");
        } else {
            const float magnitude = std::fabs(decoded);
            ok &= check(std::isfinite(decoded), "E4M3fn finite pattern");
            ok &= check(magnitude <= 448.0f, "E4M3fn maximum finite value");
            const float sign = (value & 0x80u) == 0u ? 1.0f : -1.0f;
            float expected = 0.0f;
            if (exponent == 0u) {
                expected = sign * std::ldexp(static_cast<float>(mantissa), -9);
            } else {
                expected = sign *
                           ((8.0f + static_cast<float>(mantissa)) / 8.0f) *
                           std::ldexp(1.0f, static_cast<int>(exponent) - 7);
            }
            ok &= check(bits(decoded) == bits(expected),
                        "E4M3fn exact value for every bit pattern");
        }
    }
    ok &= check(bits(decode_e4m3fn(0x80u)) == 0x80000000u,
                "E4M3fn negative zero");
    ok &= check(bits(decode_e4m3fn(0x7eu)) == 0x43e00000u,
                "E4M3fn maximum finite bits");
    ok &= check((bits(decode_e4m3fn(0xffu)) & 0x80000000u) != 0,
                "E4M3fn negative NaN sign");
    return ok;
}

bool test_subnormal_exact() {
    bool ok = true;
    const std::uint32_t expected[] = {
        0x00000000u, 0x3b000000u, 0x3b800000u, 0x3bc00000u,
        0x3c000000u, 0x3c200000u, 0x3c400000u, 0x3c600000u};
    for (std::uint8_t mantissa = 0; mantissa < 8; ++mantissa) {
        ok &= check(bits(decode_e4m3fn(mantissa)) == expected[mantissa],
                    "E4M3fn subnormal exact bits");
    }
    ok &= check(bits(decode_e4m3fn(0x08u)) == 0x3c800000u,
                "E4M3fn smallest normal exact bits");
    ok &= check(float_to_bf16(decode_e4m3fn(0x01u)) == 0x3b00u,
                "BF16 subnormal conversion");
    return ok;
}

bool test_scale_exponents() {
    bool ok = true;
    ok &= check(bits(decode_e8m0(0u)) == 0x00400000u, "E8M0 zero exponent");
    ok &= check(bits(decode_e8m0(1u)) == 0x00800000u, "E8M0 exponent one");
    ok &= check(bits(decode_e8m0(127u)) == 0x3f800000u, "E8M0 unity");
    ok &= check(bits(decode_e8m0(254u)) == 0x7f000000u, "E8M0 maximum finite");
    ok &= check(std::isnan(decode_e8m0(255u)), "E8M0 NaN endpoint");
    return ok;
}

void fill_inputs(std::size_t row_dim, std::size_t batch,
                 std::vector<std::uint8_t>& packed,
                 std::vector<std::uint8_t>& scales) {
    std::uint32_t state = 0x12345678u;
    for (std::uint8_t& value : packed) {
        value = static_cast<std::uint8_t>(next_random(state));
    }
    for (std::uint8_t& value : scales) {
        value = static_cast<std::uint8_t>(1u + (next_random(state) % 254u));
    }
    (void)row_dim;
    (void)batch;
}

bool test_scalar_avx2_parity() {
    constexpr std::size_t row_dim = 1280;
    constexpr std::size_t batch = 8;
    std::vector<std::uint8_t> packed(row_dim * batch);
    std::vector<std::uint8_t> scales((row_dim / 32) * batch);
    std::vector<float> reference(row_dim * batch);
    std::vector<float> actual(row_dim * batch);
    fill_inputs(row_dim, batch, packed, scales);
    dequantize_rows_scalar(packed.data(), scales.data(), row_dim, batch,
                          reference.data());
    dequantize_rows(packed.data(), scales.data(), row_dim, batch, actual.data());
    bool ok = true;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        ok &= check(bits(actual[i]) == bits(reference[i]),
                    "AVX2/scalar binary32 parity");
    }
    return ok;
}

bool test_bf16_parity() {
    constexpr std::size_t row_dim = 2560;
    constexpr std::size_t batch = 3;
    std::vector<std::uint8_t> packed(row_dim * batch);
    std::vector<std::uint8_t> scales((row_dim / 32) * batch);
    std::vector<float> reference(row_dim * batch);
    std::vector<std::uint16_t> actual(row_dim * batch);
    fill_inputs(row_dim, batch, packed, scales);
    dequantize_rows_scalar(packed.data(), scales.data(), row_dim, batch,
                          reference.data());
    dequantize_rows_bf16(packed.data(), scales.data(), row_dim, batch,
                        actual.data());
    bool ok = true;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        ok &= check(actual[i] == float_to_bf16(reference[i]),
                    "BF16 conversion parity");
    }
    return ok;
}

bool test_weighted_gather() {
    constexpr std::size_t row_dim = 1280;
    constexpr std::size_t batch = 2;
    std::vector<std::uint8_t> packed(row_dim * batch, 0);
    std::vector<std::uint8_t> scales((row_dim / 32) * batch, 127);
    std::vector<float> weights{0.5f, -2.0f};
    const std::uint32_t indices[] = {0u, 1u, 32u, 1279u, row_dim + 1u};
    std::vector<float> output{1.0f, 1.0f, 1.0f, 1.0f, 7.0f};
    packed[0] = 0x38u;
    packed[row_dim] = 0x40u;
    packed[1] = 0x01u;
    packed[row_dim + 1] = 0x02u;
    packed[32] = 0x7eu;
    packed[row_dim + 32] = 0x00u;
    packed[1279] = 0x80u;
    packed[row_dim + 1279] = 0x00u;
    weighted_gather_add(packed.data(), scales.data(), weights.data(), row_dim,
                        batch, indices, 5, output.data());
    bool ok = true;
    ok &= check(output[0] == 1.0f + 0.5f - 4.0f,
                "weighted gather first value");
    ok &= check(output[1] == 1.0f + 0.5f * decode_e4m3fn(1u) -
                               2.0f * decode_e4m3fn(2u),
                "weighted gather subnormal value");
    ok &= check(output[2] == 1.0f + 0.5f * 448.0f, "weighted gather maximum value");
    ok &= check(output[3] == 1.0f, "weighted gather signed zero");
    ok &= check(output[4] == 7.0f, "weighted gather invalid index");
    return ok;
}

bool test_shape_edges() {
    bool ok = true;
    ok &= check(vnni_table_mxfp8::valid_shape(1280, 1), "minimum shape");
    ok &= check(vnni_table_mxfp8::valid_shape(5120, 8), "maximum shape");
    ok &= check(!vnni_table_mxfp8::valid_shape(1279, 1), "below minimum shape");
    ok &= check(!vnni_table_mxfp8::valid_shape(5121, 1), "above maximum shape");
    ok &= check(!vnni_table_mxfp8::valid_shape(1281, 1), "non-block shape");
    ok &= check(!vnni_table_mxfp8::valid_shape(1280, 0), "empty batch shape");
    ok &= check(!vnni_table_mxfp8::valid_shape(1280, 9), "large batch shape");
    std::vector<float> untouched(1280, 4.0f);
    dequantize_rows(nullptr, nullptr, 1280, 1, untouched.data());
    ok &= check(untouched[0] == 4.0f, "null input no-op");
    return ok;
}

bool test_zero_alloc() {
    constexpr std::size_t row_dim = 1280;
    constexpr std::size_t batch = 1;
    std::vector<std::uint8_t> packed(row_dim, 0x38u);
    std::vector<std::uint8_t> scales(row_dim / 32, 127u);
    std::vector<float> output(row_dim);
    std::vector<std::uint32_t> indices(16, 7u);
    std::vector<float> weights(1, 1.0f);
    g_allocations = 0;
    g_track_allocations = true;
    dequantize_rows(packed.data(), scales.data(), row_dim, batch, output.data());
    weighted_gather_add(packed.data(), scales.data(), weights.data(), row_dim,
                        batch, indices.data(), indices.size(), output.data());
    g_track_allocations = false;
    return check(g_allocations == 0, "hot path has zero heap allocations");
}

bool test_repeated_indices() {
    constexpr std::size_t row_dim = 1280;
    std::vector<std::uint8_t> packed(row_dim, 0x38u);
    std::vector<std::uint8_t> scales(row_dim / 32, 127u);
    const std::uint32_t indices[] = {5u, 5u, 5u};
    const float weights[] = {2.0f};
    float output[] = {0.0f, 1.0f, -3.0f};
    weighted_gather_add(packed.data(), scales.data(), weights, row_dim, 1,
                        indices, 3, output);
    return check(output[0] == 2.0f && output[1] == 3.0f && output[2] == -1.0f,
                 "repeated gather indices");
}

bool test_weighted_vector_parity() {
    constexpr std::size_t row_dim = 1280;
    constexpr std::size_t batch = 8;
    const std::uint32_t indices[] = {0u, 1u, 31u, 32u, 63u, 64u, 127u, 1276u};
    std::vector<std::uint8_t> packed(row_dim * batch);
    std::vector<std::uint8_t> scales((row_dim / 32) * batch);
    std::vector<float> weights(batch);
    std::vector<float> output(8, 0.25f);
    std::uint32_t state = 0xabcdef01u;
    for (std::uint8_t& value : packed) {
        value = static_cast<std::uint8_t>(next_random(state));
    }
    for (std::uint8_t& value : scales) {
        value = static_cast<std::uint8_t>(1u + next_random(state) % 254u);
    }
    for (float& value : weights) {
        value = (static_cast<float>(next_random(state) & 0xffu) - 128.0f) / 64.0f;
    }
    float expected[8];
    std::memcpy(expected, output.data(), sizeof(expected));
    for (std::size_t i = 0; i < 8; ++i) {
        for (std::size_t row = 0; row < batch; ++row) {
            const std::size_t block = indices[i] / 32;
            expected[i] += weights[row] *
                           (decode_e4m3fn(packed[row * row_dim + indices[i]]) *
                            decode_e8m0(scales[row * (row_dim / 32) + block]));
        }
    }
    weighted_gather_add(packed.data(), scales.data(), weights.data(), row_dim,
                        batch, indices, 8, output.data());
    bool ok = true;
    for (std::size_t i = 0; i < 8; ++i) {
        ok &= check(std::fabs(output[i] - expected[i]) < 1.0e-4f,
                    "AVX2 weighted gather parity");
    }
    return ok;
}

bool run_case(std::string_view name) {
    if (name == "decode_all_256") return test_decode_all_256();
    if (name == "subnormal_exact") return test_subnormal_exact();
    if (name == "scale_exponents") return test_scale_exponents();
    if (name == "scalar_avx2_parity") return test_scalar_avx2_parity();
    if (name == "bf16_parity") return test_bf16_parity();
    if (name == "weighted_gather") return test_weighted_gather();
    if (name == "shape_edges") return test_shape_edges();
    if (name == "zero_alloc") return test_zero_alloc();
    if (name == "repeated_indices") return test_repeated_indices();
    if (name == "weighted_vector_parity") return test_weighted_vector_parity();
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3 || std::strcmp(argv[1], "--case") != 0) {
        std::fprintf(stderr, "usage: %s --case NAME\n", argv[0]);
        return 2;
    }
    return run_case(argv[2]) ? 0 : 1;
}
