// SPDX-License-Identifier: MIT
#include "allocations.hpp"
#include "../support/sample.hpp"
#include <iq1s/grid.hpp>

#include <cstdio>
#include <cstring>
#include <limits>
#include <string_view>

namespace {

using namespace iq1s;

#define CHECK(condition) do { if (!(condition)) { \
    std::fprintf(stderr, "failure at line %d: %s\n", __LINE__, #condition); \
    std::exit(EXIT_FAILURE); \
} } while (false)

void layout() {
    static_assert(sizeof(BlockIQ1S) == 50 && QK_K == 256 && sizeof(BlockQ8K) == 292);
    static_assert(iq1s_grid.size() == 2048 && sizeof(GridEntry) == 8);
    static_assert(iq1s_grid[256] == GridEntry{-1, 0, 1, 0, 1, -1, 0, -1});
    std::uint64_t hash = 14695981039346656037ull;
    for (const auto& entry : iq1s_grid) {
        for (auto w : entry) {
            CHECK(w >= -1 && w <= 1);
            hash = (hash ^ static_cast<std::uint8_t>(w)) * 1099511628211ull;
        }
    }
    // FNV-1a of all 16,384 signed bytes in standard decoding order.
    CHECK(hash == 0x6703ed863501ae2eull);
    std::array<Subblock, 8> parts{};
    parts[0] = {{0, 256, 1029, 2047}, 7, true};
    BlockIQ1S block{};
    CHECK(pack_iq1s(0.5f, parts, block));
    CHECK(block.d == 0x3800 && block.qh[0] == 0xff08);
    CHECK(block.qs[0] == 0 && block.qs[1] == 0 && block.qs[2] == 5 && block.qs[3] == 255);
    float decoded[256];
    dequantize(block, decoded);
    CHECK(decoded[0] == -8.4375f && decoded[16] == -0.9375f && decoded[31] == 6.5625f);
    CHECK(decoded[32] == -0.4375f);
    parts[7].indices[3] = 2048;
    CHECK(!pack_iq1s(1, parts, block));
    parts[7] = {{}, 8, false};
    CHECK(!pack_iq1s(1, parts, block));
    CHECK(!pack_iq1s(65505, {}, block));
    CHECK(pack_iq1s(-0x1p-24f, {}, block) && block.d == 0x8001);
    dequantize(block, decoded);
    CHECK(decoded[0] == 0.875f * 0x1p-24f);
    CHECK(pack_iq1s(1 + 0x1p-11f, {}, block) && block.d == 0x3c00);
    CHECK(pack_iq1s(1 + 3 * 0x1p-11f, {}, block) && block.d == 0x3c02);
    CHECK(pack_iq1s(65504, {}, block) && block.d == 0x7bff);
}

void quantization() {
    float x[256]{}, w[256];
    BlockQ8K q{};
    BlockIQ1S b{};
    CHECK(quantize_iq1s(x, b));
    CHECK(b.d == 0);
    dequantize(b, w);
    for (float v : w) CHECK(v == 0);
    quantize_q8_k(x, q);
    CHECK(q.d == 0);
    for (auto v : q.qs) CHECK(v == 0);
    for (auto v : q.bsums) CHECK(v == 0);

    for (int k = 0; k < 256; ++k) x[k] = float(std::max(k - 128, -127)) * 0.25f;
    quantize_q8_k(x, q);
    CHECK(q.d == 0.25f);
    for (int g = 0; g < 16; ++g) {
        int sum = 0;
        for (int k = 16 * g; k < 16 * g + 16; ++k) {
            CHECK(x[k] == float(q.qs[k]) * q.d);
            sum += q.qs[k];
        }
        CHECK(q.bsums[g] == sum);
    }

    std::fill_n(x, 256, 0.75f);
    CHECK(quantize_iq1s(x, b));
    dequantize(b, w);
    for (float v : w) CHECK(std::abs(v - 0.75f) < 0.001f);
    const auto data = sample::inputs(256, 19);
    std::copy(data.begin(), data.end(), x);
    CHECK(quantize_iq1s(x, b));
    dequantize(b, w);
    CHECK(sample::min_cosine(x, w, 256) > 0.83);
    x[41] = std::numeric_limits<float>::quiet_NaN();
    CHECK(!quantize_iq1s(x, b));
    quantize_q8_k(x, q);
    CHECK(q.d == 0);
    for (auto v : q.qs) CHECK(v == 0);
    for (auto v : q.bsums) CHECK(v == 0);
    std::fill_n(x, 256, 0x1p-135f);
    quantize_q8_k(x, q);
    CHECK(q.d > 0 && q.qs[0] == 127 && q.bsums[15] == 16 * 127);
}

void validation() {
    sample::Expert storage(512, 256, 7);
    const auto view = storage.view();
    CHECK(view.valid());
    CHECK(view.gate.blocks.data() == storage.weights.data());
    auto bad = view;
    bad.up.blocks = bad.up.blocks.subspan(1);
    CHECK(!bad.valid());
    CHECK(scratch_bytes(bad, 1) == 0);
    CHECK(forward_fp32(bad, 1, {}, {}, {}) == Status::invalid_view);
    bad = view;
    bad.down = view.up;
    CHECK(!bad.valid());
    bad = view;
    bad.gate.cols = 511;
    CHECK(!bad.valid());
    CHECK(!MatrixView{}.valid());
    CHECK(scratch_bytes(view, 0) == 0 && scratch_bytes(view, 9) == 0);
    const auto bytes = scratch_bytes(view, 1);
    CHECK(bytes > 0);
    std::vector<std::byte> scratch(bytes + 1);
    std::span<std::byte> work = std::span(scratch).subspan(1);
    auto input = sample::inputs(512, 53);
    std::vector<float> y(512);
    CHECK(forward_fp32(view, 1, input, y, work) == Status::ok);
    CHECK(forward_fp32(view, 1, input, y, work.first(bytes - 1)) == Status::insufficient_scratch);
    CHECK(forward_fp32(view, 0, {}, {}, work) == Status::invalid_shape);
    CHECK(forward_fp32(view, 9, input, y, work) == Status::invalid_shape);
    CHECK(forward_fp32(view, 1, {}, y, work) == Status::invalid_shape);
    CHECK(forward_fp32(view, 1, input, {}, work) == Status::invalid_shape);
    CHECK(gemv_q8(view.up, 1, {}, y, Kernel::AVX2_Baseline) == Status::invalid_shape);
    CHECK(gemv_fp32(view.up, 1, input, y) == Status::invalid_shape);
    CHECK(!supported(static_cast<Kernel>(99)));
    for (Kernel kernel : sample::kernels) {
        if (!supported(kernel)) {
            CHECK(forward(view, 1, input, y, work, kernel) == Status::unsupported_kernel);
            continue;
        }
        CHECK(forward(bad, 1, input, y, work, kernel) == Status::invalid_view);
        CHECK(forward(view, 1, input, y, work, kernel) == Status::ok);
        CHECK(forward(view, 1, input, y, {}, kernel) == Status::insufficient_scratch);
        CHECK(forward(view, 0, {}, {}, work, kernel) == Status::invalid_shape);
    }
}

void integer_dot() {
    // Each consecutive group of 64 rows traverses the complete codebook.
    // Repeat with the opposite delta. All expected results are dyadic.
    constexpr std::size_t rows = 128;
    std::array<BlockIQ1S, rows> blocks{};
    std::array<BlockQ8K, max_tokens> q{};
    std::vector<float> x(max_tokens * QK_K), expected(rows * max_tokens), got(expected.size());
    sample::Random rng{9123};
    for (std::size_t t = 0; t < max_tokens; ++t) {
        q[t].d = 0.25f;
        for (unsigned j = 0; j < QK_K; ++j) {
            const int a = t == 0 ? -128 : t == 1 ? 127 : int(rng.next() & 255) - 128;
            q[t].qs[j] = static_cast<std::int8_t>(a);
            q[t].bsums[j / 16] += q[t].qs[j];
            x[t * QK_K + j] = float(a) * q[t].d;
        }
    }
    for (unsigned r = 0; r < rows; ++r) {
        std::array<Subblock, 8> parts{};
        for (unsigned s = 0; s < 8; ++s) {
            parts[s].scale = static_cast<std::uint8_t>((s + r) % 8);
            parts[s].negative_delta = ((r / 64 + s) % 2) != 0;
            for (unsigned g = 0; g < 4; ++g) {
                const unsigned idx = (r % 64) * 32 + 4 * s + g;
                parts[s].indices[g] = static_cast<std::uint16_t>(idx);
                for (unsigned j = 0; j < 8; ++j) {
                    const int w8 = 8 * int(iq1s_grid[idx][j]) + (parts[s].negative_delta ? -1 : 1);
                    const int odd = 2 * parts[s].scale + 1;
                    for (std::size_t t = 0; t < max_tokens; ++t) {
                        const int a = q[t].qs[32 * s + 8 * g + j];
                        expected[t * rows + r] += float(w8 * odd * a) / 64.0f;
                    }
                }
            }
        }
        CHECK(pack_iq1s(0.5f, parts, blocks[r]));
    }
    const MatrixView mat{blocks, rows, QK_K};
    CHECK(gemv_fp32(mat, max_tokens, x, got) == Status::ok && got == expected);
    for (Kernel kernel : sample::kernels) {
        if (!supported(kernel)) continue;
        for (std::size_t m = 1; m <= max_tokens; ++m) {
            std::fill(got.begin(), got.end(), -1.0f);
            CHECK(gemv_q8(mat, m, std::span(q).first(m), std::span(got).first(m * rows), kernel)
                  == Status::ok);
            CHECK(std::equal(got.begin(), got.begin() + std::ptrdiff_t(m * rows), expected.begin()));
        }
    }
    // Also exercise all-positive weights at the largest scale, same sign across all subblocks.
    for (auto& block : blocks) {
        std::fill_n(block.qs, 32, std::uint8_t{255});
        std::fill_n(block.qh, 8, std::uint16_t{0x7fff});
    }
    for (Kernel kernel : sample::kernels) {
        if (!supported(kernel)) continue;
        CHECK(gemv_q8(mat, max_tokens, q, got, kernel) == Status::ok);
        CHECK(got[0] == -128 * 256 * 15 * 9 / 64.0f);
        CHECK(got[rows] == 127 * 256 * 15 * 9 / 64.0f);
    }
}

void no_allocations() {
    sample::Expert storage(512, 768, 63);
    const auto expert = storage.view();
    auto input = sample::inputs(512 * max_tokens, 11);
    std::vector<float> out(input.size());
    std::vector<std::byte> scratch(scratch_bytes(expert, max_tokens));
    allocations::counting = true;
    for (Kernel kernel : sample::kernels) {
        if (!supported(kernel)) continue;
        for (std::size_t m = 1; m <= max_tokens; ++m) {
            CHECK(forward(expert, m, std::span(input).first(m * 512), std::span(out).first(m * 512),
                          scratch, kernel) == Status::ok);
        }
    }
    CHECK(forward_fp32(expert, max_tokens, input, out, scratch) == Status::ok);
    allocations::counting = false;
    CHECK(allocations::count == 0);
}

void expert_parity() {
    constexpr std::size_t h = 5120, i = 2304;
    sample::Expert storage(h, i, 7303);
    const auto expert = storage.view();
    const auto batch = sample::inputs(h * max_tokens, 311);
    std::vector<std::byte> scratch(scratch_bytes(expert, max_tokens));
    for (std::size_t m : {1u, 2u, 4u, 5u, 8u}) {
        auto input = std::span(batch).first(m * h);
        std::vector<float> reference(m * h), first(m * h), out(m * h);
        CHECK(forward_fp32(expert, m, input, reference, scratch) == Status::ok);
        bool have_first = false;
        for (Kernel kernel : sample::kernels) {
            if (!supported(kernel)) continue;
            allocations::counting = true;
            const auto status = forward(expert, m, input, out, scratch, kernel);
            allocations::counting = false;
            CHECK(status == Status::ok && allocations::count == 0);
            if (!have_first) {
                first = out;
                have_first = true;
            }
            CHECK(std::memcmp(first.data(), out.data(), out.size() * sizeof(float)) == 0);
            const double cosine = sample::min_cosine(out, reference, h);
            std::printf("%s M=%zu min cosine %.9f\n", name(kernel), m, cosine);
            CHECK(cosine >= 0.9995);
        }
        CHECK(have_first);
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return EXIT_FAILURE;
    const std::string_view test{argv[1]};
    if (test == "layout") layout();
    else if (test == "quantization") quantization();
    else if (test == "validation") validation();
    else if (test == "allocations") no_allocations();
    else if (test == "integer_dot") integer_dot();
    else if (test == "expert_parity") expert_parity();
    else return EXIT_FAILURE;
}
