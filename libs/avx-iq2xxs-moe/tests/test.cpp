// SPDX-License-Identifier: MIT
#include "fixtures.hpp"
#include "internal.hpp"
#include "tables.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <string_view>
#if defined(_MSC_VER)
#include <malloc.h>
#endif

namespace {
std::atomic<std::size_t> allocations{0};
}

// Count global C++ allocations, including over-aligned arrays. Placement new
// remains untouched and constructs objects in the supplied scratch space.
void* operator new(std::size_t n) {
    ++allocations;
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc{};
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { ::operator delete(p); }
void operator delete(void* p, std::size_t) noexcept { ::operator delete(p); }
void operator delete[](void* p, std::size_t) noexcept { ::operator delete(p); }

void* operator new(std::size_t n, std::align_val_t alignment) {
    ++allocations;
    const auto a = static_cast<std::size_t>(alignment);
#if defined(_MSC_VER)
    if (void* p = _aligned_malloc(n ? n : 1, a)) return p;
#else
    if (n > std::numeric_limits<std::size_t>::max() - a) throw std::bad_alloc{};
    if (void* p = std::aligned_alloc(a, n ? (n + a - 1) / a * a : a)) return p;
#endif
    throw std::bad_alloc{};
}
void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete(void* p, std::align_val_t) noexcept {
#if defined(_MSC_VER)
    _aligned_free(p);
#else
    std::free(p);
#endif
}
void operator delete[](void* p, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete(void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }

namespace {
using namespace iq2xxs;
using fixtures::Matrix;
using fixtures::activations;
constexpr Backend backends[]{Backend::Scalar, Backend::AVX2, Backend::AVX_VNNI, Backend::Auto};

#define CHECK(condition) do { if (!(condition)) { \
    std::fprintf(stderr, "Line %d, failed %s\n", __LINE__, #condition); \
    std::abort(); \
} } while (false)

struct Error {
    double max_relative, relative_rms;
};

Error error(std::span<const float> actual, std::span<const float> expected) {
    CHECK(actual.size() == expected.size());
    double peak_error = 0, peak = 0, squared_error = 0, energy = 0;
    for (std::size_t j = 0; j < actual.size(); ++j) {
        CHECK(std::isfinite(actual[j]) && std::isfinite(expected[j]));
        const double v = expected[j];
        const double delta = actual[j] - v;
        peak = std::max(peak, std::abs(v));
        peak_error = std::max(peak_error, std::abs(delta));
        squared_error += delta * delta;
        energy += v * v;
    }
    CHECK(peak > 0);
    return {peak_error / peak, std::sqrt(squared_error / energy)};
}

void format() {
    static_assert(sizeof(BlockIQ2XXS[2]) == 132 && alignof(BlockIQ2XXS) == 2);
    static_assert(offsetof(BlockIQ2XXS, d) == 0 && offsetof(BlockIQ2XXS, qs) == 2);
    static_assert(detail::grid.size() == 256 && detail::ksigns.size() == 128);
    std::uint64_t hash = 14695981039346656037ull;
    for (auto code : detail::grid) {
        for (unsigned j = 0; j < 8; ++j, code >>= 8) {
            const auto v = code & 255;
            CHECK(v == 8 || v == 25 || v == 43);
            hash = (hash ^ v) * 1099511628211ull;
        }
    }
    CHECK(hash == 0xbb4ee025b5ac6e8eull);
    for (unsigned j = 0; j < 128; ++j) {
        const auto signs = detail::ksigns[j];
        CHECK((std::popcount(signs) % 2) == 0 && (signs & 127u) == j);
    }

    // Literal wire bytes exercise the four 7-bit fields, including crossings
    // of byte and halfword boundaries, scale 15, and both ends of the grid.
    std::array<unsigned char, 66> bytes{0x00, 0x3c, 1, 2, 3, 255, 0x81, 1, 0xf0, 0xff};
    bytes[65] = 0x10;
    const auto block = std::bit_cast<BlockIQ2XXS>(bytes);
    CHECK(block.d == 0x3c00 && block.qs[0] == 0x0201 && block.qs[31] == 0x1000);
    const float expected[]{-43, 8, 8, 8, 8, 8, 8, -8, -25, -25, 8, 8, 8, 8, 8, 8,
                         8, 43, 8, 8, 8, 8, -8, -8, -8, -25, -8, -8, -25, -43, -43, -43};
    std::array<float, QK> decoded;
    dequantize(block, decoded);
    for (unsigned j = 0; j < 32; ++j) CHECK(decoded[j] == 3.875f * expected[j]);
    for (unsigned j = 32; j < 224; ++j) CHECK(decoded[j] == 1);
    for (unsigned j = 224; j < QK; ++j) CHECK(decoded[j] == 3);

    for (unsigned h = 0; h < 65536; ++h) {
        const float value = detail::half_to_float(static_cast<std::uint16_t>(h));
        const int exp = (h >> 10) & 31;
        const int frac = h & 1023;
        if (exp == 31 && frac) {
            CHECK(std::isnan(value));
        } else {
            CHECK(std::signbit(value) == (h >= 32768));
            if (exp == 31) CHECK(std::isinf(value));
            else CHECK(std::abs(value) == std::ldexp(exp ? 1024 + frac : frac, exp ? exp - 25 : -24));
        }
    }

    std::mt19937 rng(712);
    std::array<float, QK> x{};
    BlockIQ2XXS packed;
    CHECK(quantize_block(x, packed));
    CHECK(packed.d == 0);
    dequantize(packed, decoded);
    CHECK(decoded == x);
    // Exactly representable groups span the local scale range and force
    // the high sign bit through parity, also with a subnormal super-scale.
    for (const auto scale : {1.0f, 0x1p-24f}) {
        for (unsigned j = 0; j < QK; ++j) {
            const auto ls = 1 + 2 * (j / 32);
            const float mag = scale * static_cast<float>(1 + 2 * ls);
            x[j] = j % 8 == 0 || j % 8 == 7 ? -mag : mag;
        }
        CHECK(quantize_block(x, packed));
        CHECK(detail::half_to_float(packed.d) == scale);
        CHECK(packed.qs[0] == 0 && packed.qs[1] == 0);
        CHECK(packed.qs[2] == 0x4081 && packed.qs[3] == 0x1020);
        dequantize(packed, decoded);
        CHECK(decoded == x);
    }
    double worst = 0;
    for (int trial = 0; trial < 16; ++trial) {
        for (auto& v : x) v = std::ldexp(static_cast<float>(rng() >> 8) * 0x1p-23f - 1, trial - 10);
        CHECK(quantize_block(x, packed));
        dequantize(packed, decoded);
        worst = std::max(worst, error(decoded, x).relative_rms);
    }
    std::printf("Worst weight round-trip relative RMS %.6f\n", worst);
    CHECK(worst < 0.42);
    x[0] = std::numeric_limits<float>::infinity();
    CHECK(!quantize_block(x, packed));
    x[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK(!quantize_block(x, packed));
    x[0] = std::numeric_limits<float>::max();
    CHECK(!quantize_block(x, packed));
}

void views() {
    std::mt19937 rng(1);
    const Matrix g(256, 512, rng, 2), u(256, 512, rng), d(512, 256, rng, 1);
    ExpertView expert{g.view(), u.view(), d.view()};
    CHECK(expert.valid());
    auto w = g.view();
    w.weights = w.weights.first(w.weights.size() - 2);
    CHECK(w.valid()); // trailing padding need not be mapped
    w.weights = w.weights.first(w.weights.size() - 1);
    CHECK(!w.valid());
    constexpr auto huge = std::numeric_limits<std::size_t>::max();
    for (auto invalid : {MatrixView{g.blocks, 1, 255, 1}, MatrixView{g.blocks, 2, 512, 1},
                         MatrixView{g.blocks, 2, 512, huge}, MatrixView{g.blocks, huge, 256, 1},
                         MatrixView{{}, 1, 256, 1}, MatrixView{g.blocks, 0, 256, 1},
                         MatrixView{g.blocks, 1, 0, 1}, MatrixView{g.blocks, 1, 256, 0}}) {
        CHECK(!invalid.valid());
    }
    auto bad = expert;
    --bad.gate.rows;
    CHECK(!bad.valid());
    bad = expert;
    bad.up.cols = 256;
    CHECK(!bad.valid());
    bad = expert;
    --bad.down.rows;
    CHECK(!bad.valid());
    bad = expert;
    bad.down = u.view();
    CHECK(!bad.valid() && !bad.scratch_bytes(1));
    CHECK(!expert.scratch_bytes(0) && !expert.scratch_bytes(9));
    std::vector<float> x(512), y(512, 42);
    std::vector<BlockQ8> q(16);
    std::vector<std::byte> scratch(expert.scratch_bytes());
    CHECK(!forward(bad, x, y, scratch));
    CHECK(!forward(expert, x, y, scratch, 0));
    CHECK(!forward(expert, x, y, scratch, 9));
    CHECK(!forward(expert, x, y, std::span(scratch).subspan(1)));
    CHECK(!forward(expert, std::span(x).subspan(1), y, scratch));
    CHECK(!forward(expert, x, std::span(y).subspan(1), scratch));
    CHECK(!gemv_iq2xxs(w, q, y));
    CHECK(!gemv_iq2xxs(g.view(), q, y, 0));
    CHECK(!gemv_iq2xxs(g.view(), q, y, 9));
    CHECK(!gemv_iq2xxs(g.view(), q, std::span(y).first(255)));
    CHECK(!gemv_iq2xxs(g.view(), std::span(q).subspan(1), y));
    CHECK(!gemv_fp32(g.view(), x, y, 2));
    CHECK(!quantize_q8(std::span(x).subspan(1), q));
    CHECK(!quantize_q8(x, std::span(q).subspan(1)));
    CHECK(std::isnan(dot_iq2xxs_q8(g.blocks, q)));
    CHECK(std::isnan(dot_iq2xxs_q8({}, {})));
    for (auto v : y) CHECK(v == 42);
}

// A separate wire reader with no SIMD or shared word decoding. Accumulate
// each 32-element dot in int32 before applying a single pair of scales.
float oracle(std::span<const BlockIQ2XXS> row, const BlockQ8* x) {
    float result = 0;
    for (const auto& block : row) {
        for (unsigned s = 0; s < 8; ++s, ++x) {
            const auto payload = std::bit_cast<std::array<unsigned char, 64>>(block.qs);
            const auto* bytes = payload.data() + 8 * s;
            const unsigned signs = bytes[4] + 256u * bytes[5] + 65536u * bytes[6] +
                                   16777216u * (bytes[7] % 16);
            int dot = 0;
            for (unsigned j = 0; j < 32; ++j) {
                const auto mask = detail::ksigns[(signs >> (7 * (j / 8))) % 128];
                const auto grid = detail::grid[bytes[j / 8]];
                const int mag = static_cast<int>((grid >> (8 * (j % 8))) % 256);
                dot += x->qs[j] * (mask & (1u << (j % 8)) ? -mag : mag);
            }
            const float scale = detail::half_to_float(block.d) * (1 + 2 * (bytes[7] / 16)) / 8;
            result += static_cast<float>(dot) * (scale * x->d);
        }
    }
    return result;
}

void kernels() {
    const auto best = resolve_backend();
    CHECK(backend_available(best) && backend_available(Backend::Scalar));
    CHECK(best != Backend::Auto && resolve_backend(Backend::Scalar) == Backend::Scalar);
    CHECK(resolve_backend(Backend::AVX_VNNI) == best);
    if (!backend_available(Backend::AVX_VNNI)) CHECK(best == resolve_backend(Backend::AVX2));
    if (!backend_available(Backend::AVX2)) CHECK(best == Backend::Scalar);
    std::printf("AVX2 %d, AVX-VNNI %d\n", backend_available(Backend::AVX2),
                backend_available(Backend::AVX_VNNI));

    std::array<float, 96> edge{};
    edge[32] = 127;
    edge[33] = -127;
    edge[34] = 0.5f;
    edge[35] = -1.5f;
    edge[64] = 0x1p-125f;
    edge[65] = -0x1p-126f;
    for (auto backend : backends) {
        BlockQ8 q[3];
        CHECK(quantize_q8(edge, q, backend));
        CHECK(q[0].d == 0 && q[1].d == 1 && q[2].d > 0);
        for (auto a : q[0].qs) CHECK(a == 0);
        CHECK(q[1].qs[0] == 127 && q[1].qs[1] == -127);
        CHECK(q[1].qs[2] == 0 && q[1].qs[3] == -2 && q[2].qs[0] == 127);
    }
    std::mt19937 rng(98765);
    double max_fp = 0, max_q = 0;
    for (const std::size_t cols : {256u, 512u, 2048u, 5120u}) {
        const Matrix matrix(17, cols, rng, 3);
        const auto w = matrix.view();
        const auto row = w.weights.first(cols / QK);
        for (std::size_t m = 1; m <= max_batch; ++m) {
            const auto x = activations(m * cols, rng);
            std::vector<BlockQ8> q(m * cols / Q8_K), other(q.size());
            std::vector<float> y(m * w.rows), ref(y.size()), fp(y.size()), restored(x.size());
            CHECK(quantize_q8(x, q, Backend::Scalar));
            for (std::size_t j = 0; j < x.size(); ++j) {
                const auto& a = q[j / Q8_K];
                restored[j] = a.d * a.qs[j % Q8_K];
                CHECK(std::abs(restored[j] - x[j]) <= 0.501f * a.d);
            }
            for (std::size_t t = 0; t < m; ++t) {
                for (std::size_t r = 0; r < w.rows; ++r) {
                    ref[t * w.rows + r] = oracle(w.weights.subspan(r * w.stride_blocks, cols / QK),
                                                q.data() + t * (cols / Q8_K));
                }
            }
            for (auto backend : backends) {
                const auto before = allocations.load();
                CHECK(quantize_q8(x, other, backend));
                CHECK(std::memcmp(q.data(), other.data(), q.size() * sizeof(BlockQ8)) == 0);
                CHECK(gemv_iq2xxs(w, q, y, m, backend));
                CHECK(dot_iq2xxs_q8(row, std::span(q).first(cols / Q8_K), backend) == ref.front());
                CHECK(allocations.load() == before);
                CHECK(std::memcmp(y.data(), ref.data(), y.size() * sizeof(float)) == 0);
            }
            CHECK(gemv_fp32(w, restored, fp, m));
            max_q = std::max(max_q, error(y, fp).max_relative);
            CHECK(gemv_fp32(w, x, fp, m));
            max_fp = std::max(max_fp, error(y, fp).max_relative);
            // Caller-provided Q8 groups can use the full signed byte range.
            q[0].qs[0] = -128;
            q[1].qs[7] = -128;
            for (auto backend : backends) {
                CHECK(dot_iq2xxs_q8(row, std::span(q).first(cols / Q8_K), backend) ==
                      oracle(row, q.data()));
            }
        }
    }
    std::printf("GEMV max relative infinity-norm error, restored Q8 %.7g, FP32 %.7g\n", max_q, max_fp);
    CHECK(max_q < 1e-5 && max_fp < 0.02);
}

void expert() {
    std::mt19937 rng(765);
    double worst = 0;
    for (const std::size_t h : {256u, 768u}) {
        constexpr std::size_t i = 512;
        const Matrix gate(i, h, rng, 1), up(i, h, rng, 2), down(h, i, rng, 1);
        const ExpertView view{gate.view(), up.view(), down.view()};
        for (const std::size_t m : {1u, 2u, 4u, 5u, 8u}) {
            const auto x = activations(h * m, rng);
            std::vector<float> ref(h * m), y(h * m), g(i * m), u(i * m), fp(h * m);
            std::vector<std::byte> bytes(view.scratch_bytes(m) + 2, std::byte{42});
            auto scratch = std::span(bytes).subspan(1, bytes.size() - 2);
            CHECK(gemv_fp32(view.gate, x, g, m));
            CHECK(gemv_fp32(view.up, x, u, m));
            for (std::size_t j = 0; j < g.size(); ++j) g[j] *= u[j] / (1.0f + std::exp(-g[j]));
            CHECK(gemv_fp32(view.down, g, fp, m));
            CHECK(forward(view, x, ref, scratch, m, Backend::Scalar));
            worst = std::max(worst, error(ref, fp).max_relative);
            for (auto backend : backends) {
                const auto before = allocations.load();
                CHECK(forward(view, x, y, scratch, m, backend));
                CHECK(allocations.load() == before);
                CHECK(std::memcmp(y.data(), ref.data(), y.size() * sizeof(float)) == 0);
                CHECK(bytes.front() == std::byte{42} && bytes.back() == std::byte{42});
            }
        }
    }
    std::printf("Expert max relative infinity-norm error vs FP32 %.7g\n", worst);
    CHECK(worst < 0.035);
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::string_view suite = argv[1];
    if (suite == "format") format();
    else if (suite == "views") views();
    else if (suite == "kernels") kernels();
    else if (suite == "expert") expert();
    else return 2;
}
