// SPDX-License-Identifier: MIT
#include "vision_patch/preprocess.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string_view>
#include <vector>

namespace {
using namespace vision_patch;
using Byte = std::uint8_t;
using Half = std::uint16_t;
using Bytes = std::vector<Byte>;
constexpr auto ok = Status::Ok;
constexpr auto scalar = Backend::Scalar;
constexpr auto avx = Backend::AVX2;
constexpr auto linear = Filter::Bilinear;
constexpr auto cubic = Filter::Bicubic;
constexpr Normalization norm{{0.485f, 0.456f, 0.406f}, {0.229f, 0.224f, 0.225f}};

[[noreturn]] void fail(const char* expr, int line) {
    std::fprintf(stderr, "Failed at line %d - %s\n", line, expr);
    std::exit(1);
}
#define CHECK(...) do { if (!(__VA_ARGS__)) fail(#__VA_ARGS__, __LINE__); } while (false)

constexpr std::size_t elements(Size s) {
    return static_cast<std::size_t>(s.width) * static_cast<std::size_t>(s.height) * 3;
}

Bytes noise(std::size_t count) {
    Bytes result(count);
    std::uint32_t state = 42;
    for (auto& v : result) {
        state = 1664525u * state + 1013904223u;
        v = static_cast<Byte>(state >> 24);
    }
    return result;
}

Bytes resize(Image src, Size dst, Filter f, Backend mode) {
    Bytes data(elements(dst));
    std::vector<ResizeBlock> scratch(resize_scratch_blocks(dst.width));
    CHECK(resize_rgb_u8(src, {data, dst}, f, scratch, mode) == ok);
    return data;
}

// Independent exhaustive search on small inputs. Rank by fractional padding,
// retained pixels before upscaling, tile count and finally row count.
void check_grid(Size s, int tile, int budget) {
    int best_r = 0, best_c = 0;
    int waste = 1, total = 1, retained = 0;
    for (int r = 1; r <= budget; ++r) {
        for (int c = 1; c * r <= budget; ++c) {
            const int a = s.width * r, b = s.height * c;
            const int pad = std::abs(a - b), area = std::max(a, b);
            const int pixels = std::min(s.width * s.height * area, tile * tile * r * c * std::min(a, b));
            if (pad * total > waste * area) continue;
            if (pad * total == waste * area) {
                if (pixels * total < retained * area) continue;
                if (pixels * total == retained * area && r * c >= best_r * best_c) continue;
            }
            best_r = r;
            best_c = c;
            waste = pad;
            total = area;
            retained = pixels;
        }
    }
    const auto grid = plan_grid(s, tile, budget);
    CHECK(grid.rows == best_r && grid.cols == best_c);
    CHECK(grid.canvas == Size{best_c * tile, best_r * tile});
    CHECK(grid.left == (grid.canvas.width - grid.content.width) / 2);
    CHECK(grid.top == (grid.canvas.height - grid.content.height) / 2);
    const auto scale = std::min(double(grid.canvas.width) / s.width, double(grid.canvas.height) / s.height);
    CHECK(grid.content.width == std::max(1, static_cast<int>(std::lround(s.width * scale))));
    CHECK(grid.content.height == std::max(1, static_cast<int>(std::lround(s.height * scale))));
}

void grid_tests() {
    for (int w = 1; w <= 21; ++w)
        for (int h = 1; h <= 19; ++h)
            for (int budget = 1; budget <= 32; ++budget)
                for (int tile : {1, 4, 16}) check_grid({w, h}, tile, budget);

    auto grid = plan_grid({1920, 1080}, 448, 12);
    CHECK(grid.rows == 2 && grid.cols == 4);
    CHECK(grid.content == Size{1593, 896} && grid.left == 99 && grid.top == 0);
    grid = plan_grid({1080, 1920}, 336, 6);
    CHECK(grid.rows == 2 && grid.cols == 1);
    CHECK(plan_grid({100, 100}, 336, 9).rows == 1);
    CHECK(plan_grid({337, 337}, 336, 9).rows == 2);
    CHECK(plan_grid({2048, 2048}, 336, 9).rows == 3);
    constexpr int big = std::numeric_limits<int>::max();
    grid = plan_grid({big, 1}, 1, big);
    CHECK(grid.rows == 1 && grid.cols == big && grid.content == Size{big, 1});
    grid = plan_grid({big, big - 1}, 1, big);
    CHECK(grid.rows == 46340 && grid.cols == 46340);
    CHECK(plan_grid({1, big}, big, big).content == Size{1, big});
}

void tile_tests() {
    constexpr int edge = 8;
    for (const Size s : {Size{32, 19}, Size{19, 32}, Size{9, 9}}) {
        const auto data = noise(elements(s));
        const Image input{data, s};
        const auto grid = plan_grid(s, edge, 8);
        const auto stride = static_cast<std::size_t>(grid.canvas.width * 3 + 7);
        Bytes storage(stride * static_cast<std::size_t>(grid.canvas.height), 83);
        const MutableImage destination{storage, grid.canvas, stride};
        const Image canvas{storage, grid.canvas, stride};
        const auto content = resize(input, grid.content, cubic, scalar);
        std::vector<ResizeBlock> scratch(resize_scratch_blocks(grid.content.width));
        CHECK(resize_grid_rgb_u8(input, destination, grid, cubic, scratch) == ok);
        for (int r = 0; r < grid.rows; ++r) {
            for (int c = 0; c < grid.cols; ++c) {
                const Image tile = grid_tile(canvas, grid, r, c);
                CHECK(tile.size == Size{edge, edge} && tile.stride == stride);
                std::array<float, 3 * edge * edge> tokens{};
                CHECK(rgb_u8_to_patches_f32_norm(tile, tokens, {4, 4}) == ok);
                for (int y = 0; y < edge; ++y) {
                    for (int x = 0; x < edge; ++x) {
                        const int sx = c * edge + x - grid.left;
                        const int sy = r * edge + y - grid.top;
                        const bool inside = sx >= 0 && sy >= 0 &&
                            sx < grid.content.width && sy < grid.content.height;
                        const int patch = y / 4 * 2 + x / 4;
                        for (int k = 0; k < 3; ++k) {
                            const int pos = 3 * (sy * grid.content.width + sx) + k;
                            const int idx = 3 * (16 * patch + 4 * (y % 4) + x % 4) + k;
                            const float v = inside ? content[static_cast<std::size_t>(pos)] / 255.0f : 0.0f;
                            CHECK(tokens[static_cast<std::size_t>(idx)] == v);
                        }
                    }
                }
            }
        }
        for (std::size_t i = 0; i < storage.size(); ++i)
            if (i % stride >= stride - 7) CHECK(storage[i] == 83);
        CHECK(grid_tile(canvas, grid, -1, 0).data.empty());
        CHECK(grid_tile(canvas, grid, 0, grid.cols).data.empty());
        CHECK(grid_tile(canvas, {}, 0, 0).data.empty());
        auto invalid = grid;
        invalid.top = std::numeric_limits<int>::max();
        CHECK(resize_grid_rgb_u8(input, destination, invalid, cubic, scratch) == Status::InvalidArgument);
        CHECK(resize_grid_rgb_u8(input, destination, grid, cubic, {}) == Status::BufferTooSmall);
    }
}

// A direct 2-D convolution with independent Catmull-Rom basis functions.
// Dyadic coordinates in these cases keep the reference exact at rounding ties.
double weight(double distance, Filter f) {
    const double d = std::abs(distance);
    if (f == linear) return std::max(0.0, 1.0 - d);
    if (d < 1.0) return 1.5*d*d*d - 2.5*d*d + 1.0;
    if (d < 2.0) return -0.5*d*d*d + 2.5*d*d - 4.0*d + 2.0;
    return 0.0;
}

Byte reference(const Bytes& input, Size s, double x, double y, int c, Filter f) {
    const int x0 = static_cast<int>(std::floor(x)), y0 = static_cast<int>(std::floor(y));
    double sum = 0.0;
    for (int j = y0 - 1; j <= y0 + 2; ++j) {
        for (int i = x0 - 1; i <= x0 + 2; ++i) {
            const int px = std::clamp(i, 0, s.width - 1);
            const int py = std::clamp(j, 0, s.height - 1);
            const auto index = static_cast<std::size_t>((py * s.width + px) * 3 + c);
            sum += weight(x - i, f) * weight(y - j, f) * input[index];
        }
    }
    return static_cast<Byte>(std::clamp(std::round(sum), 0.0, 255.0));
}

void analytic_tests() {
    for (auto mode : {scalar, Backend::Auto}) {
        for (auto f : {linear, cubic}) {
            for (Size s : {Size{1, 1}, Size{1, 13}, Size{17, 1}, Size{17, 13}}) {
                Bytes constant(elements(s));
                constexpr Byte color[] = {0, 127, 255};
                for (std::size_t i = 0; i < constant.size(); ++i) constant[i] = color[i % 3];
                const auto flat = resize({constant, s}, {67, 31}, f, mode);
                for (std::size_t i = 0; i < flat.size(); ++i) CHECK(flat[i] == color[i % 3]);
                const auto data = noise(elements(s));
                CHECK(resize({data, s}, s, f, mode) == data);
                for (Size dst : {Size{32, 16}, Size{8, 4}, Size{1, 1}}) {
                    const auto out = resize({data, s}, dst, f, mode);
                    std::size_t pos = 0;
                    for (int y = 0; y < dst.height; ++y) {
                        for (int x = 0; x < dst.width; ++x) {
                            const double sx = (x + 0.5) * s.width / dst.width - 0.5;
                            const double sy = (y + 0.5) * s.height / dst.height - 0.5;
                            for (int c = 0; c < 3; ++c)
                                CHECK(out[pos++] == reference(data, s, sx, sy, c, f));
                        }
                    }
                }
            }
            const Size src{17, 13}, dst{34, 26};
            Bytes ramp(elements(src));
            std::size_t i = 0;
            for (int y = 0; y < src.height; ++y)
                for (int x = 0; x < src.width; ++x)
                    for (int c = 0; c < 3; ++c) ramp[i++] = static_cast<Byte>(4*x + 8*y + c);
            const auto out = resize({ramp, src}, dst, f, mode);
            for (int y = 3; y < dst.height - 3; ++y)
                for (int x = 3; x < dst.width - 3; ++x)
                    for (int c = 0; c < 3; ++c) {
                        const auto k = static_cast<std::size_t>((y * dst.width + x) * 3 + c);
                        CHECK(out[k] == 2*x + 4*y - 3 + c);
                    }
        }
    }
}

void packing_tests() {
    const Size s{18, 10}, p{9, 2};
    constexpr std::size_t stride = 61;
    const auto bytes = noise(stride * 9 + 54);
    const Image source{bytes, s, stride};
    for (auto mode : {scalar, Backend::Auto}) {
        std::vector<float> planar(elements(s)), patches(elements(s));
        CHECK(rgb_u8_to_nchw_f32_norm(source, planar, norm, mode) == ok);
        CHECK(rgb_u8_to_patches_f32_norm(source, patches, p, norm, mode) == ok);
        std::size_t index = 0;
        for (int py = 0; py < s.height; py += p.height)
            for (int px = 0; px < s.width; px += p.width)
                for (int y = py; y < py + p.height; ++y)
                    for (int x = px; x < px + p.width; ++x)
                        for (std::size_t c = 0; c < 3; ++c) {
                            const auto v = bytes[stride * static_cast<std::size_t>(y) + static_cast<std::size_t>(3*x) + c];
                            const float expected = (v / 255.0f - norm.mean[c]) / norm.stddev[c];
                            const auto pixel = static_cast<std::size_t>(y * s.width + x);
                            CHECK(planar[c * 180 + pixel] == expected);
                            CHECK(patches[index++] == expected);
                        }

        // Exact binary16 patterns, including halfway cases, signed zero,
        // gradual underflow, smallest normal and overflow on rounding.
        struct Example { float value; Half bits; };
        constexpr Example cases[] = {
            {0.0f, 0}, {1.0f, 0x3c00}, {-2.0f, 0xc000}, {65504.0f, 0x7bff},
            {65520.0f, 0x7c00}, {-70000.0f, 0xfc00}, {0x1p-14f, 0x0400},
            {0x1p-24f, 1}, {-0x1p-25f, 0x8000}, {0x1.8p-24f, 2}, {0x1p-40f, 0},
            {0x1.002p0f, 0x3c00}, {0x1.006p0f, 0x3c02}, {0x1.ffcp-15f, 0x0400}
        };
        const Bytes zeros(elements(s));
        std::vector<Half> halves(elements(s));
        for (const auto& [v, bits] : cases) {
            const Normalization n{{-v, -v, -v}};
            CHECK(rgb_u8_to_nchw_f16_norm({zeros, s}, halves, n, mode) == ok);
            for (auto result : halves) CHECK(result == bits);
            CHECK(rgb_u8_to_patches_f16_norm({zeros, s}, halves, p, n, mode) == ok);
            for (auto result : halves) CHECK(result == bits);
        }
        const Bytes rgb{0, 255, 0, 255, 0, 255};
        std::array<Half, 6> bits{};
        const Normalization offset{{0.0f, 0.5f, 1.0f}};
        CHECK(rgb_u8_to_nchw_f16_norm({rgb, {2, 1}}, bits, offset, mode) == ok);
        CHECK(bits == std::array<Half, 6>{0, 0x3c00, 0x3800, 0xb800, 0xbc00, 0});
        CHECK(rgb_u8_to_patches_f16_norm({rgb, {2, 1}}, bits, {1, 1}, offset, mode) == ok);
        CHECK(bits == std::array<Half, 6>{0, 0x3800, 0xbc00, 0x3c00, 0xb800, 0});
    }
}

void invalid_tests() {
    constexpr auto bad = Status::InvalidArgument;
    constexpr auto small = Status::BufferTooSmall;
    constexpr auto limit = std::numeric_limits<int>::max();
    Bytes src(12), dst(12, 99);
    const Image image{src, {2, 2}};
    const MutableImage target{dst, {2, 2}};
    std::array<ResizeBlock, 1> scratch{};
    std::array<float, 12> out{};
    std::array<Half, 11> halves{};
    for (Size size : {Size{0, 1}, Size{1, 0}, Size{-1, 1}, Size{1, -1}}) {
        CHECK(plan_grid(size, 336, 6).rows == 0);
        CHECK(resize_rgb_u8({src, size}, target, cubic, scratch) == bad);
        CHECK(resize_rgb_u8(image, {dst, size}, linear, scratch) == bad);
        CHECK(rgb_u8_to_nchw_f32_norm({src, size}, out) == bad);
        CHECK(rgb_u8_to_patches_f32_norm(image, out, size) == bad);
    }
    CHECK(plan_grid({1, 1}, 0, 1).cols == 0);
    CHECK(plan_grid({1, 1}, 2, -1).cols == 0);
    CHECK(resize_scratch_blocks(0) == 0 && resize_scratch_blocks(-1) == 0);
    CHECK(resize_rgb_u8(image, target, cubic, {}) == small);
    CHECK(resize_rgb_u8(image, target, static_cast<Filter>(10), scratch) == bad);
    CHECK(resize_rgb_u8({src, {2, 2}, 5}, target, linear, scratch) == bad);
    CHECK(resize_rgb_u8(image, {dst, {2, 2}, 7}, cubic, scratch) == small);
    CHECK(resize_rgb_u8({src, {limit, 1}}, target, cubic, scratch) == bad);
    CHECK(resize_rgb_u8({src, {1, limit}}, target, cubic, scratch) == small);
    CHECK(rgb_u8_to_nchw_f32_norm({src, {2, 2}, std::numeric_limits<std::size_t>::max()}, out) == small);
    CHECK(rgb_u8_to_nchw_f16_norm(image, halves) == small);
    CHECK(rgb_u8_to_patches_f32_norm(image, out, {1, 3}) == bad);
    CHECK(rgb_u8_to_patches_f32_norm(image, out, {3, 1}) == bad);
    CHECK(rgb_u8_to_patches_f32_norm(image, std::span(out).first(11), {1, 1}) == small);
    for (float v : {0.0f, -1.0f, std::numeric_limits<float>::infinity(),
                    std::numeric_limits<float>::quiet_NaN()}) {
        auto n = norm;
        n.stddev[1] = v;
        CHECK(rgb_u8_to_nchw_f32_norm(image, out, n) == bad);
        if (!std::isfinite(v)) {
            n = norm;
            n.mean[2] = v;
            CHECK(rgb_u8_to_nchw_f32_norm(image, out, n) == bad);
        }
    }
    CHECK(rgb_u8_to_nchw_f32_norm(image, out, {}, static_cast<Backend>(9)) == Status::UnsupportedBackend);
    if (native_backend() == scalar) {
        CHECK(rgb_u8_to_nchw_f32_norm(image, out, {}, avx) == Status::UnsupportedBackend);
        CHECK(resize_rgb_u8(image, target, cubic, scratch, avx) == Status::UnsupportedBackend);
    }
    for (auto v : dst) CHECK(v == 99);
    for (auto v : out) CHECK(v == 0.0f);
}

template<class T, class Pack>
void check_bits(std::size_t n, Pack pack) {
    std::vector<T> a(n), b(n);
    CHECK(pack(a, scalar) == ok && pack(b, avx) == ok);
    CHECK(std::memcmp(a.data(), b.data(), n * sizeof(T)) == 0);
}

void compare_packing(Image src, Size patch) {
    const auto n = elements(src.size);
    check_bits<float>(n, [&](auto& out, Backend b) { return rgb_u8_to_nchw_f32_norm(src, out, norm, b); });
    check_bits<Half>(n, [&](auto& out, Backend b) { return rgb_u8_to_nchw_f16_norm(src, out, norm, b); });
    check_bits<float>(n, [&](auto& out, Backend b) {
        return rgb_u8_to_patches_f32_norm(src, out, patch, norm, b);
    });
    check_bits<Half>(n, [&](auto& out, Backend b) {
        return rgb_u8_to_patches_f16_norm(src, out, patch, norm, b);
    });
}

void parity_tests() {
    struct Case { Size src, dst, patch; };
    constexpr Case cases[] = {
        {{17, 13}, {31, 19}, {17, 1}}, {{336, 336}, {17, 13}, {14, 14}},
        {{1920, 1080}, {448, 448}, {16, 8}}, {{2048, 1365}, {337, 339}, {16, 15}},
        {{7, 5}, {336, 336}, {7, 5}}, {{113, 79}, {1920, 1080}, {113, 1}},
        {{41, 37}, {2048, 1365}, {41, 37}}
    };
    for (const auto& [s, d, p] : cases) {
        std::printf("%dx%d to %dx%d\n", s.width, s.height, d.width, d.height);
        const auto data = noise(elements(s));
        const Image src{data, s};
        for (auto f : {linear, cubic}) CHECK(resize(src, d, f, scalar) == resize(src, d, f, avx));
        compare_packing(src, p);
    }

    // Every tail length, row padding, unaligned bases and minimal last row.
    for (int w = 1; w <= 32; ++w) {
        const Size s{w, 11}, d{33 - w, 17};
        const auto input_stride = static_cast<std::size_t>(w * 3 + 7);
        const auto output_stride = static_cast<std::size_t>(d.width * 3 + 5);
        const auto data = noise(elements(s) + 7 * 10 + 1);
        const Image src{std::span(data).subspan(1), s, input_stride};
        compare_packing(src, {w, 1});
        for (auto f : {linear, cubic}) {
            const auto expected = resize(src, d, f, scalar);
            Bytes out(elements(d) + 5 * 16 + 1, 42);
            std::vector<ResizeBlock> scratch(resize_scratch_blocks(d.width));
            CHECK(resize_rgb_u8(src, {std::span(out).subspan(1), d, output_stride}, f, scratch, avx) == ok);
            CHECK(out[0] == 42);
            std::size_t j = 0;
            for (std::size_t i = 1; i < out.size(); ++i) {
                const bool padding = (i - 1) % output_stride >= output_stride - 5;
                CHECK(out[i] == (padding ? 42 : expected[j++]));
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 1;
    const std::string_view suite = argv[1];
    if (suite == "grid") grid_tests();
    else if (suite == "tiles") tile_tests();
    else if (suite == "analytic") analytic_tests();
    else if (suite == "packing") packing_tests();
    else if (suite == "invalid") invalid_tests();
    else if (suite == "parity") {
        if (native_backend() != avx) return 77;
        parity_tests();
    } else return 1;
    return 0;
}
