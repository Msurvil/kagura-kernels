// SPDX-License-Identifier: MIT
#include "sparse24.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {
using namespace sparse24;
using std::size_t;
using std::span;
using std::uint8_t;
using std::uint16_t;
using std::uint32_t;
using std::vector;

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #expr); \
    std::exit(EXIT_FAILURE); \
} } while (false)

auto backends() {
    vector<Backend> result{Backend::Scalar, Backend::Auto};
    if (avx2_available()) result.push_back(Backend::AVX2);
    return result;
}

template<class T>
Status compress(Shape s, const vector<T>& a, vector<T>& w, vector<uint8_t>& meta, Backend b) {
    if constexpr (std::is_same_v<T, float>) return compress_24_f32(s, a, w, meta, b);
    else return compress_24_f16(s, a, w, meta, b);
}

template<class T>
Status decompress(Shape s, const vector<T>& w, const vector<uint8_t>& meta, vector<T>& a, Backend b) {
    if constexpr (std::is_same_v<T, float>) return decompress_24_f32(s, w, meta, a, b);
    else return decompress_24_f16(s, w, meta, a, b);
}

template<class T>
void patterns() {
    constexpr uint8_t codes[]{4, 8, 9, 12, 13, 14};
    constexpr T first = static_cast<T>(0xb800), second = static_cast<T>(0x3c00);
    for (const Shape s : {Shape{1, 24}, Shape{8, 24}, Shape{13, 24}}) {
        vector<T> dense(s.rows * s.cols), decoded(dense.size());
        vector<T> w(dense.size() / 2), want_w(w.size());
        vector<uint8_t> meta(dense.size() / 8), want_meta(meta.size());
        for (size_t r = 0; r < s.rows; ++r) {
            const size_t start = r / 8 * 8;
            const size_t width = std::min(size_t{8}, s.rows - start);
            for (size_t g = 0; g < 6; ++g) {
                const auto code = codes[(g + r) % 6];
                const size_t col = r * s.cols + 4 * g;
                dense[col + (code & 3)] = first;
                dense[col + (code >> 2)] = second;
                const size_t base = start * 6 + g * width;
                const size_t index = base + r % 8;
                want_meta[index / 2] |= static_cast<uint8_t>(code << (4 * (index % 2)));
                want_w[2 * base + r % 8] = first;
                want_w[2 * base + width + r % 8] = second;
            }
        }
        for (const auto b : backends()) {
            std::fill(meta.begin(), meta.end(), 0xff);
            CHECK(compress(s, dense, w, meta, b) == Status::Ok);
            CHECK(w == want_w && meta == want_meta);
            std::fill(decoded.begin(), decoded.end(), first);
            CHECK(decompress(s, w, meta, decoded, b) == Status::Ok);
            CHECK(decoded == dense);
        }
    }
}

// An independent pruning oracle orders all four positions, including ties.
template<class T>
void prune(vector<T>& dense) {
    const auto mag = [](T value) {
        if constexpr (std::is_same_v<T, float>) return std::bit_cast<uint32_t>(value) & 0x7fffffffu;
        else return value & 0x7fffu;
    };
    for (size_t k = 0; k < dense.size(); k += 4) {
        std::array<unsigned, 4> idx{0, 1, 2, 3};
        std::sort(idx.begin(), idx.end(), [&](unsigned i, unsigned j) {
            const auto a = mag(dense[k + i]), b = mag(dense[k + j]);
            return a == b ? i < j : a > b;
        });
        dense[k + idx[2]] = dense[k + idx[3]] = T{};
    }
}

template<class T>
void pruning() {
    std::mt19937 random(246);
    for (const Shape s : {Shape{1, 4}, Shape{3, 12}, Shape{9, 20}, Shape{65, 1028}}) {
        const auto size = compressed_size(s);
        CHECK(size.weights == s.rows * s.cols / 2);
        CHECK(size.metadata == (s.rows * s.cols + 7) / 8);
        vector<T> dense(s.rows * s.cols), decoded(dense.size());
        for (size_t i = 0; i < dense.size(); ++i) {
            // Exercise ties, signed zeros, subnormals, infinities and NaN payloads.
            const uint32_t bits = static_cast<uint32_t>(random());
            if constexpr (std::is_same_v<T, float>) {
                constexpr uint32_t special[]{0x80000000u, 0, 0, 0x80000000u,
                    0x7f800000u, 0xff800000u, 0x7fc12345u, 1};
                dense[i] = std::bit_cast<float>(i < 8 ? special[i] : bits);
            } else {
                constexpr uint16_t special[]{0x8000, 0, 0, 0x8000, 0x7c00, 0xfc00, 0x7e15, 1};
                dense[i] = i < 8 ? special[i] : static_cast<uint16_t>(bits);
            }
            if (i >= 8 && (i / 4) % 3 == 0) dense[i] = static_cast<T>(bits % 3);
        }
        auto expected = dense;
        prune(expected);
        vector<T> ref_w(size.weights), w(size.weights);
        vector<uint8_t> ref_meta(size.metadata), meta(size.metadata);
        CHECK(compress(s, dense, ref_w, ref_meta, Backend::Scalar) == Status::Ok);
        CHECK((ref_meta[0] & 15) == 4);
        if (dense.size() % 8) CHECK((ref_meta.back() >> 4) == 0);
        for (const auto b : backends()) {
            std::fill(meta.begin(), meta.end(), 255);
            CHECK(compress(s, dense, w, meta, b) == Status::Ok);
            CHECK(meta == ref_meta);
            CHECK(std::memcmp(w.data(), ref_w.data(), w.size() * sizeof(T)) == 0);
            CHECK(decompress(s, w, meta, decoded, b) == Status::Ok);
            CHECK(std::memcmp(decoded.data(), expected.data(), expected.size() * sizeof(T)) == 0);
        }
    }
}

void validation() {
    for (const Shape s : {Shape{0, 4}, Shape{1, 0}, Shape{2, 6},
                          Shape{std::numeric_limits<size_t>::max(), 8}}) {
        CHECK(!compressed_size(s).weights && !compressed_size(s).metadata);
        CHECK(compress_24_f32(s, {}, {}, {}) == Status::InvalidShape);
        CHECK(decompress_24_f16(s, {}, {}, {}) == Status::InvalidShape);
        CHECK(gemv_sparse_24_f32(s, 1, {}, {}, {}, {}) == Status::InvalidShape);
    }
    const Shape s{1, 4};
    float w[]{1, 2}, x[4]{}, y[1]{};
    uint8_t code[]{4};
    CHECK(compress_24_f32(s, {}, w, code) == Status::BufferTooSmall);
    CHECK(compress_24_f32(s, x, {}, code) == Status::BufferTooSmall);
    CHECK(compress_24_f32(s, x, w, {}) == Status::BufferTooSmall);
    CHECK(decompress_24_f32(s, w, code, {}) == Status::BufferTooSmall);
    CHECK(gemv_sparse_24_f32(s, 0, w, code, x, y) == Status::InvalidShape);
    CHECK(gemv_sparse_24_f32(s, 9, w, code, x, y) == Status::InvalidShape);
    CHECK(gemv_sparse_24_f32(s, 1, {}, code, x, y) == Status::BufferTooSmall);
    CHECK(gemv_sparse_24_f32(s, 1, w, {}, x, y) == Status::BufferTooSmall);
    CHECK(gemv_sparse_24_f32(s, 2, w, code, x, y) == Status::BufferTooSmall);
    CHECK(gemv_sparse_24_f32(s, 1, w, code, x, {}) == Status::BufferTooSmall);
    if (!avx2_available()) {
        CHECK(compress_24_f32(s, x, w, code, Backend::AVX2) == Status::UnsupportedBackend);
        CHECK(decompress_24_f32(s, w, code, x, Backend::AVX2) == Status::UnsupportedBackend);
        CHECK(gemv_sparse_24_f32(s, 1, w, code, x, y, Backend::AVX2) == Status::UnsupportedBackend);
    }

    // Exercise both halves of a byte, SIMD validation, the scalar remainder,
    // and the unused high nibble. Invalid data must leave every output intact.
    const Shape odd{9, 36};
    vector<float> weights(162, 1), input(36, 1), output(9, -1), dense(324, -1);
    vector<uint16_t> half(162, 1), decoded(324, 1);
    vector<uint8_t> meta(41, 0x44);
    meta.back() = 4;
    for (const auto b : backends()) {
        for (unsigned index : {0u, 1u, 62u, 63u, 74u, 79u, 80u, 81u}) {
            for (unsigned value = 0; value < 16; ++value) {
                if (index == 81 ? value == 0 : (value & 3) < (value >> 2)) continue;
                auto& byte = meta[index / 2];
                const auto saved = byte;
                const auto shift = 4 * (index % 2);
                byte = static_cast<uint8_t>((byte & ~(15u << shift)) | (value << shift));
                CHECK(decompress_24_f32(odd, weights, meta, dense, b) == Status::InvalidMetadata);
                CHECK(decompress_24_f16(odd, half, meta, decoded, b) == Status::InvalidMetadata);
                CHECK(gemv_sparse_24_f32(odd, 1, weights, meta, input, output, b) == Status::InvalidMetadata);
                byte = saved;
            }
        }
    }
    CHECK(output == vector<float>(output.size(), -1));
    CHECK(dense == vector<float>(dense.size(), -1));
    CHECK(decoded == vector<uint16_t>(decoded.size(), 1));
}

void unaligned_buffers() {
    // Offset every span from a SIMD boundary, including the packed word.
    constexpr Shape s{9, 4};
    alignas(32) float dense[37]{}, w[19]{}, decoded[37]{}, y[10]{};
    alignas(32) float x[]{0, 1, 2, 3, 4};
    alignas(32) uint8_t meta[6]{};
    for (size_t r = 0; r < s.rows; ++r) {
        dense[1 + 4 * r] = -3.0f;
        dense[2 + 4 * r] = 3.0f;
        dense[3 + 4 * r] = 3.0f;
        dense[4 + 4 * r] = -4.0f;
    }
    for (const auto b : backends()) {
        CHECK(compress_24_f32(s, span{dense}.subspan(1), span{w}.subspan(1),
                              span{meta}.subspan(1), b) == Status::Ok);
        CHECK(meta[0] == 0 && meta[1] == 0xcc && meta[5] == 0x0c);
        CHECK(decompress_24_f32(s, span{w}.subspan(1), span{meta}.subspan(1),
                                span{decoded}.subspan(1), b) == Status::Ok);
        CHECK(gemv_sparse_24_f32(s, 1, span{w}.subspan(1), span{meta}.subspan(1),
                                 span{x}.subspan(1), span{y}.subspan(1), b) == Status::Ok);
        CHECK(w[0] == 0 && decoded[0] == 0 && y[0] == 0);
        for (size_t r = 0; r < s.rows; ++r) {
            CHECK(decoded[1 + 4 * r] == -3 && decoded[2 + 4 * r] == 0);
            CHECK(decoded[3 + 4 * r] == 0 && decoded[4 + 4 * r] == -4);
            CHECK(y[1 + r] == -19);
        }
    }
}

void gemv(Shape s, bool large) {
    std::mt19937 random(42);
    auto sample = [&] { return static_cast<float>(random() >> 8) * 0x1p-23f - 1.0f; };
    const auto size = compressed_size(s);
    vector<float> dense(s.rows * s.cols), w(size.weights), x(8 * s.cols), ref(8 * s.rows);
    vector<uint8_t> meta(size.metadata);
    std::generate(dense.begin(), dense.end(), sample);
    std::generate(x.begin(), x.end(), sample);
    CHECK(compress_24_f32(s, dense, w, meta) == Status::Ok);
    prune(dense);
    for (size_t j = 0; j < 8; ++j) {
        for (size_t r = 0; r < s.rows; ++r) {
            float acc = 0;
            for (size_t k = 0; k < s.cols; ++k)
                acc = std::fma(dense[r * s.cols + k], x[j * s.cols + k], acc);
            ref[j * s.rows + r] = acc == 0 ? 0.0f : acc;
        }
    }
    for (size_t m = 1; m <= 8; ++m) {
        if (large && (m & (m - 1))) continue;
        for (const auto b : backends()) {
            vector<float> y(m * s.rows + 2, 1234.0f);
            CHECK(gemv_sparse_24_f32(s, m, w, meta, span{x}.first(m * s.cols),
                                     span{y}.subspan(1, m * s.rows), b) == Status::Ok);
            CHECK(y.front() == 1234.0f && y.back() == 1234.0f);
            CHECK(std::memcmp(y.data() + 1, ref.data(), m * s.rows * sizeof(float)) == 0);
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    CHECK(argc == 2);
    std::printf("AVX2/FMA available: %s\n", sparse24::avx2_available() ? "yes" : "no");
    const std::string_view suite(argv[1]);
    if (suite == "format") {
        patterns<float>();
        patterns<uint16_t>();
        pruning<float>();
        pruning<uint16_t>();
    } else if (suite == "validation") {
        validation();
    } else if (suite == "gemv") {
        unaligned_buffers();
        for (const auto s : {Shape{1, 4}, Shape{7, 12}, Shape{8, 4}, Shape{17, 132},
                             Shape{47, 84}, Shape{65, 4096}, Shape{4096, 28}})
            gemv(s, false);
    } else if (suite == "large") {
        gemv({4096, 4096}, true);
    } else {
        return EXIT_FAILURE;
    }
}
