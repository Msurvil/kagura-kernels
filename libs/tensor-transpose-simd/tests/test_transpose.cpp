// SPDX-License-Identifier: MIT
#include "tensor_transpose_simd.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <vector>

namespace {
namespace tts = tensor_transpose_simd;
using tts::Backend;
using std::ptrdiff_t;
using std::size_t;
using std::uint16_t;
using std::uint8_t;

constexpr Backend backends[]{Backend::Scalar, Backend::AVX2, Backend::Auto};

[[noreturn]] void fail(int line, const char* expression) {
    std::fprintf(stderr, "Failed at line %d: %s\n", line, expression);
    std::exit(EXIT_FAILURE);
}
#define CHECK(condition) do { if (!(condition)) fail(__LINE__, #condition); } while (false)

template <class T>
std::vector<T> input(size_t n) {
    std::vector<T> data(n);
    std::uint32_t state = 1701;
    for (T& element : data) {
        state = state * 1664525U + 1013904223U;
        if constexpr (std::same_as<T, float>)
            std::memcpy(&element, &state, sizeof(T));
        else
            element = static_cast<T>(state >> 16);
    }
    if constexpr (std::same_as<T, float>) {
        constexpr std::uint32_t special[]{0, 0x80000000, 0x7fc00101, 0x7f800001,
                                          0x7f800000, 0xff800000, 1, 0xffffffff};
        std::memcpy(data.data(), special, std::min(n * sizeof(T), sizeof(special)));
    }
    return data;
}

template <class T>
bool equal_bits(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

template <class T>
void copy_bits(T& dst, const T& src) {
    std::memcpy(&dst, &src, sizeof(T));
}

struct Shape { size_t rows, cols; };

template <class T, auto Transpose>
void matrices() {
    for (auto backend : backends) {
        Transpose(nullptr, nullptr, 0, 17, 17, 0, backend);
        Transpose(nullptr, nullptr, 17, 0, 0, 17, backend);
    }
    constexpr Shape shapes[]{{1, 1}, {1, 129}, {47, 1}, {7, 13}, {8, 8}, {16, 16},
                             {17, 31}, {32, 33}, {63, 64}, {64, 128}, {65, 67},
                             {1023, 517}, {2048, 2048}};
    for (auto [rows, cols] : shapes) {
        for (size_t pad : {0U, 1U}) {
            const size_t s = cols + 3 * pad, d = rows + 5 * pad;
            std::printf("%zu x %zu, ld %zu / %zu\n", rows, cols, s, d);
            const auto src = input<T>(rows * s + pad);
            std::vector<T> expected(cols * d + pad, T{93});
            std::vector<T> original(rows * s + pad, T{93});
            for (size_t r = 0; r < rows; ++r) {
                for (size_t c = 0; c < cols; ++c) {
                    const auto& x = src[pad + r * s + c];
                    copy_bits(expected[pad + c * d + r], x);
                    copy_bits(original[pad + r * s + c], x);
                }
            }
            for (auto backend : backends) {
                std::vector<T> out(expected.size(), T{93}), back(original.size(), T{93});
                Transpose(src.data() + pad, out.data() + pad, rows, cols, s, d, backend);
                CHECK(equal_bits(out, expected));
                Transpose(out.data() + pad, back.data() + pad, cols, rows, d, s, backend);
                CHECK(equal_bits(back, original));
            }
        }
    }
}

template <size_t N>
using Axes = std::array<size_t, N>;
template <size_t N>
using Steps = std::array<ptrdiff_t, N>;

template <tts::Element T, size_t N>
void all_orders(const Axes<N>& shape) {
    Axes<N> order{};
    Steps<N> s{};
    size_t count = 1, length = 1;
    for (size_t i = N; i-- > 0;) {
        order[i] = i;
        s[i] = static_cast<ptrdiff_t>(length);
        count *= shape[i];
        length = length * shape[i] + 3;
    }
    const auto src = input<T>(length);
    do {
        Steps<N> d{};
        Axes<N> out_shape{}, inverse{};
        size_t out_length = 1;
        for (size_t i = N; i-- > 0;) {
            out_shape[i] = shape[order[i]];
            inverse[order[i]] = i;
            d[i] = static_cast<ptrdiff_t>(out_length);
            out_length = out_length * out_shape[i] + 5;
        }
        std::vector<T> expected(out_length, T{71}), original(length, T{71});
        for (size_t index = 0; index < count; ++index) {
            size_t digits = index, from = 0, to = 0;
            for (size_t i = N; i-- > 0;) {
                const size_t x = digits % shape[i];
                digits /= shape[i];
                from += x * static_cast<size_t>(s[i]);
                to += x * static_cast<size_t>(d[inverse[i]]);
            }
            copy_bits(expected[to], src[from]);
            copy_bits(original[from], src[from]);
        }
        for (auto backend : backends) {
            std::vector<T> out(out_length, T{71}), back(length, T{71});
            CHECK(tts::permute_nd(src.data(), out.data(), shape, s, d, order, backend));
            CHECK(equal_bits(out, expected));
            CHECK(tts::permute_nd(out.data(), back.data(), out_shape, d, s, inverse, backend));
            CHECK(equal_bits(back, original));
        }
    } while (std::next_permutation(order.begin(), order.end()));
}

void permutations() {
    all_orders<float>(Axes<2>{17, 31});
    all_orders<uint16_t>(Axes<3>{3, 17, 19});
    all_orders<uint8_t>(Axes<4>{2, 3, 18, 21});
    constexpr size_t B = 3, T = 17, H = 5, D = 13;
    constexpr Axes<4> swap_heads{0, 2, 1, 3};
    const auto src = input<float>(B * T * H * D);
    std::vector<float> out(src.size()), back(src.size());
    CHECK(tts::permute(src.data(), out.data(), Axes<4>{B, T, H, D}, swap_heads));
    for (size_t b = 0; b < B; ++b)
        for (size_t t = 0; t < T; ++t)
            for (size_t h = 0; h < H; ++h)
                CHECK(std::memcmp(&out[((b * H + h) * T + t) * D],
                                  &src[((b * T + t) * H + h) * D], D * sizeof(float)) == 0);
    CHECK(tts::permute(out.data(), back.data(), Axes<4>{B, H, T, D}, swap_heads));
    CHECK(equal_bits(back, src));

    // Reversed input and output, broadcast source, and holes in the output.
    const uint8_t in[]{1, 0, 3, 0, 5};
    std::array<uint8_t, 12> result{};
    CHECK(tts::permute_nd(in + 4, result.data() + 2, Axes<2>{2, 3}, Steps<2>{0, -2},
                          Steps<2>{4, -2}, Axes<2>{1, 0}));
    constexpr std::array<uint8_t, 12> expected{5, 0, 5, 0, 3, 0, 3, 0, 1, 0, 1, 0};
    CHECK(result == expected);
    CHECK(!tts::permute_nd(in, result.data(), Axes<2>{1, 2}, Steps<2>{2, 1},
                           Steps<2>{2, 1}, Axes<2>{0, 0}));
    CHECK(!tts::permute_nd(in, result.data(), Axes<2>{1, 2}, Steps<1>{1},
                           Steps<2>{2, 1}, Axes<2>{1, 0}));
    CHECK(!tts::permute(in, result.data(), Axes<2>{1, 2}, Axes<2>{2, 0}));
    CHECK(result == expected);
    CHECK(tts::permute<float>(nullptr, nullptr, Axes<3>{7, 0, 4}, Axes<3>{1, 2, 0}));
    CHECK(tts::permute(in, result.data(), Axes<0>{}, Axes<0>{}));
    CHECK(result[0] == 1);
}

template <class T>
void panels() {
    constexpr Shape shapes[]{{1, 1}, {4, 8}, {4, 9}, {7, 13}, {8, 16}, {9, 23}};
    for (auto [rows, k] : shapes) {
        const size_t ld = k + 3;
        const auto src = input<T>(1 + rows * ld);
        const size_t tiles = (k + 7) / 8;
        const size_t n = ((rows + 3) / 4) * tiles * 32;
        CHECK(tts::packed_elements(rows, k) == n);
        std::vector<T> expected(n + 1, T{}), original(src.size(), T{74});
        expected[0] = T{74};
        for (size_t r = 0; r < rows; ++r) {
            for (size_t c = 0; c < k; ++c) {
                const size_t position = (r / 4 * tiles + c / 8) * 32 + (c % 8) * 4 + r % 4;
                copy_bits(expected[1 + position], src[1 + r * ld + c]);
                copy_bits(original[1 + r * ld + c], src[1 + r * ld + c]);
            }
        }
        for (auto backend : backends) {
            std::vector<T> packed(n + 1, T{74}), back(src.size(), T{74});
            if (rows == 4 && k == 8) {
                tts::pack_tile_4x8(src.data() + 1, packed.data() + 1, ld, backend);
                tts::unpack_tile_4x8(packed.data() + 1, back.data() + 1, ld, backend);
            } else {
                tts::pack_k_tile(src.data() + 1, packed.data() + 1, rows, k, ld, backend);
                tts::unpack_k_tile(packed.data() + 1, back.data() + 1, rows, k, ld, backend);
            }
            CHECK(equal_bits(packed, expected));
            CHECK(equal_bits(back, original));
        }
    }
    tts::pack_k_tile<T>(nullptr, nullptr, 0, 8, 8);
    tts::unpack_k_tile<T>(nullptr, nullptr, 4, 0, 0);
}

void dispatch() {
    CHECK(tts::resolve_backend(Backend::Scalar) == Backend::Scalar);
    const auto selected = tts::resolve_backend();
    CHECK(selected == tts::resolve_backend(Backend::AVX2));
    CHECK(selected == Backend::AVX2 || selected == Backend::Scalar);
#ifdef TTS_EXPECT_SCALAR
    CHECK(selected == Backend::Scalar);
#elif (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
    CHECK((selected == Backend::AVX2) == static_cast<bool>(__builtin_cpu_supports("avx2")));
#endif
    std::puts(selected == Backend::AVX2 ? "AVX2 active" : "Scalar fallback active");
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return EXIT_FAILURE;
    const std::string_view test(argv[1]);
    if (test == "dispatch") dispatch();
    else if (test == "f32") matrices<float, tts::transpose_f32>();
    else if (test == "u16") matrices<uint16_t, tts::transpose_u16>();
    else if (test == "u8") matrices<uint8_t, tts::transpose_u8>();
    else if (test == "permute") permutations();
    else if (test == "pack") {
        panels<float>();
        panels<uint16_t>();
        panels<uint8_t>();
    } else return EXIT_FAILURE;
    return EXIT_SUCCESS;
}
