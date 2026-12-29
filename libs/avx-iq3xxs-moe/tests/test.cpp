// SPDX-License-Identifier: MIT
#include "../drivers/fixture.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string_view>

namespace {
using namespace iq3xxs;
using Floats = std::vector<float>;

#define CHECK(cond) do { if (!(cond)) { \
    std::fprintf(stderr, "check failed at line %d: %s\n", __LINE__, #cond); \
    std::exit(1); } } while (false)

double relative_error(std::span<const float> ref, std::span<const float> got) {
    CHECK(ref.size() == got.size());
    double diff = 0, norm = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double delta = static_cast<double>(got[i]) - ref[i];
        diff += delta * delta;
        norm += static_cast<double>(ref[i]) * ref[i];
    }
    return std::sqrt(diff / std::max(norm, 1e-30));
}

void check_tables() {
    static_assert(sizeof(BlockIQ3XXS) == 98 && sizeof(BlockQ8K) == 292);
    static_assert(iq3xxs_grid.size() == 256 && ksigns.size() == 128);
    std::uint32_t hash = 2166136261u;
    std::uint32_t prev = 0;
    for (auto word : iq3xxs_grid) {
        CHECK(word > prev);
        prev = word;
        for (int j = 0; j < 4; ++j) {
            const unsigned v = (word >> (8 * j)) & 255;
            CHECK((v <= 52 && v % 8 == 4) || v == 62);
            hash = (hash ^ v) * 16777619u;
        }
    }
    CHECK(hash == 0x49a45035u); // FNV-1a over the standard 1024 grid bytes
    for (unsigned i = 0; i < ksigns.size(); ++i) {
        CHECK((ksigns[i] & 127u) == i);
        CHECK(std::popcount(ksigns[i]) % 2 == 0);
    }

    // Raw little-endian fixture. d=1, ls=12, sign indices 1, 2, 127, 64.
    BlockIQ3XXS block{};
    reinterpret_cast<unsigned char*>(&block)[1] = 0x3c;
    constexpr std::uint8_t ids[]{5, 255, 64, 128, 0, 0, 0, 0};
    constexpr std::uint8_t word[]{0x01, 0xc1, 0x1f, 0xc8};
    std::copy_n(ids, 8, block.qs);
    std::copy_n(word, 4, block.qs + 64);
    std::array<float, QK_K> decoded{};
    dequantize_iq3xxs(block, decoded);
    constexpr int signed_levels[]{
        -62, 12, 4, 4, 4, 28, 52, -62, 4, -28, 4, 12, 4, 62, 28, -20,
        -4, -4, -4, -4, -4, -4, -4, -4, 4, 4, 4, 4, 4, 4, -4, -4};
    for (unsigned j = 0; j < 32; ++j) CHECK(decoded[j] == 6.25f * signed_levels[j]);
    for (unsigned j = 32; j < QK_K; ++j) CHECK(decoded[j] == 1.0f);
}

void check_halves() {
    for (unsigned i = 0; i < 65536; ++i) {
        const auto h = static_cast<std::uint16_t>(i);
        const float f = fp16_to_fp32(h);
        if ((i & 32767u) > 0x7c00u) CHECK(std::isnan(f));
        else CHECK(fp32_to_fp16(f) == h);
    }
    CHECK(fp32_to_fp16(1.0f + 0x1p-11f) == 0x3c00);
    CHECK(fp32_to_fp16(1.0f + 3 * 0x1p-11f) == 0x3c02);
    CHECK(fp32_to_fp16(0x1p-25f) == 0);
    CHECK(fp32_to_fp16(-65520) == 0xfc00);
    CHECK(fp16_to_fp32(1) == 0x1p-24f);
    CHECK(std::isnan(fp16_to_fp32(fp32_to_fp16(std::numeric_limits<float>::quiet_NaN()))));
}

void check_quantizers() {
    std::array<float, QK_K> x{}, decoded{};
    BlockIQ3XXS w{};
    std::array<BlockQ8K, 1> q{};
    CHECK(quantize_iq3xxs(x, w) && w.d == 0);
    CHECK(quantize_q8_k(x, q) && q[0].d == 0);
    for (float v : {1.0f, -1.0f}) {
        x.fill(v);
        CHECK(quantize_iq3xxs(x, w));
        dequantize_iq3xxs(w, decoded);
        CHECK(x == decoded);
    }
    std::mt19937 gen(123);
    double worst_w = 0, worst_a = 0, total_w = 0;
    for (int trial = 0; trial < 256; ++trial) {
        // Reproducible across standard libraries, alternating uniform
        // and approximately normal data over twelve orders of binary scale.
        for (float& v : x) {
            v = 0;
            for (int n = 0; n < (trial % 2 ? 12 : 1); ++n)
                v += static_cast<float>(gen() >> 8) * 0x1p-24f - 0.5f;
            v = std::ldexp(v, (trial / 2) % 12 - 6);
        }
        CHECK(quantize_iq3xxs(x, w));
        dequantize_iq3xxs(w, decoded);
        const double err = relative_error(x, decoded);
        total_w += err;
        worst_w = std::max(worst_w, err);
        CHECK(err < 0.21);
        CHECK(quantize_q8_k(x, q));
        for (int j = 0; j < 16; ++j) {
            int sum = 0;
            for (int k = j * 16; k < j * 16 + 16; ++k) {
                decoded[k] = q[0].d * q[0].qs[k];
                sum += q[0].qs[k];
                CHECK(std::abs(decoded[k] - x[k]) <= std::abs(q[0].d) * 0.501f);
            }
            CHECK(q[0].bsums[j] == sum);
        }
        const double qerr = relative_error(x, decoded);
        worst_a = std::max(worst_a, qerr);
        CHECK(qerr < 0.012);
    }
    CHECK(total_w / 256 < 0.18);
    std::printf("Mean IQ3_XXS relative L2 %.6f, worst %.6f, worst Q8_K %.6f\n",
                total_w / 256, worst_w, worst_a);
    x.fill(std::numeric_limits<float>::denorm_min());
    CHECK(quantize_q8_k(x, q) && q[0].d * q[0].qs[0] == x[0]);
    x[7] = std::numeric_limits<float>::infinity();
    CHECK(!quantize_iq3xxs(x, w) && !quantize_q8_k(x, q));
    x[7] = std::numeric_limits<float>::quiet_NaN();
    CHECK(!quantize_iq3xxs(x, w) && !quantize_q8_k(x, q));
    x[7] = 1e22f;
    CHECK(!quantize_iq3xxs(x, w));
    CHECK(!quantize_q8_k(std::span{x}.first(255), q));
    CHECK(!quantize_q8_k(x, {}));
}

void validation() {
    const fixture::Expert model(256, 512, false);
    auto e = model.view;
    CHECK(!ExpertView{}.valid() && !MatrixView{}.valid());
    CHECK(e.valid());
    const auto bytes = scratch_bytes(e, 2);
    CHECK(bytes > 0);
    std::vector<std::byte> scratch(bytes);
    Floats x(512), y(512, 7);
    auto bad = [&](ExpertView v) {
        CHECK(!v.valid() && !scratch_bytes(v, 2));
        CHECK(!forward(v, 2, x, y, scratch));
    };
    e.gate = nullptr; bad(e); e = model.view;
    e.up = nullptr; bad(e); e = model.view;
    e.down = nullptr; bad(e); e = model.view;
    e.hidden_dim = 0; bad(e); e = model.view;
    e.inter_dim = 0; bad(e); e = model.view;
    e.hidden_dim = 255; bad(e); e = model.view;
    e.inter_dim = 513; bad(e); e = model.view;
    e.gate_stride = 97; bad(e); e = model.view;
    e.up_stride = 1; bad(e); e = model.view;
    e.down_stride = 195; bad(e); e = model.view;
    e.down_stride = std::numeric_limits<std::size_t>::max() / 2; bad(e); e = model.view;
    e.inter_dim = std::numeric_limits<std::size_t>::max() - 255; bad(e); e = model.view;
    CHECK(!scratch_bytes(e, 0) && !scratch_bytes(e, 9));
    CHECK(!forward(e, 0, x, y, scratch) && !forward(e, 9, x, y, scratch));
    CHECK(!forward(e, 2, x, y, std::span{scratch}.first(bytes - 1)));
    CHECK(!forward(e, 2, x, std::span{y}.first(511), scratch));
    CHECK(!forward(e, 2, std::span{x}.first(511), y, scratch));
    CHECK(!forward(e, 2, x, y, scratch, static_cast<Backend>(123)));
    CHECK(available(Backend::Auto) && available(Backend::Scalar) && available(best_backend()));
    for (auto b : fixture::backends)
        if (!available(b)) CHECK(!forward(e, 2, x, y, scratch, b));
    CHECK(!gemv(e.gate_matrix(), 1, {}, y));
    CHECK(!gemv_reference(e.gate_matrix(), 0, x, y));
    CHECK(!gemv_reference(e.gate_matrix(), 2, x, y));
    CHECK(std::all_of(y.begin(), y.end(), [](float v) { return v == 7; }));
    CHECK(forward(e, 2, x, y, scratch));
    CHECK(std::all_of(y.begin(), y.end(), [](float v) { return v == 0; }));
}

void extremes() {
    BlockIQ3XXS w{};
    reinterpret_cast<unsigned char*>(&w)[1] = 0xbc; // d = -1
    std::fill_n(w.qs, 64, std::uint8_t{255}); // [4,28,52,62]
    std::fill_n(w.qs + 64, 32, std::uint8_t{255}); // all negative, ls=15
    std::array<BlockQ8K, 1> x{};
    x[0].d = 1;
    std::fill_n(x[0].qs, QK_K, std::int8_t{-128});
    for (auto b : fixture::backends) {
        if (!available(b)) continue;
        float out[1]{};
        CHECK(gemv({&w, 1, QK_K}, 1, x, out, b));
        CHECK(out[0] == -128 * 7.75f * 64 * (4 + 28 + 52 + 62));
    }
}

void parity(std::size_t h, std::size_t i, bool padded) {
    const fixture::Expert model(h, i, padded);
    const auto& e = model.view;
    CHECK(e.valid());
    double worst = 0;
    for (std::size_t m = 1; m <= max_batch; ++m) {
        const Floats x = fixture::activations(m * h);
        std::vector<BlockQ8K> q(m * h / QK_K);
        CHECK(quantize_q8_k(x, q));
        Floats rounded(x.size());
        for (std::size_t j = 0; j < x.size(); ++j)
            rounded[j] = q[j / QK_K].d * q[j / QK_K].qs[j % QK_K];

        Floats oracle(m * i), scalar(m * i), got(m * i);
        CHECK(gemv_reference(e.gate_matrix(), m, rounded, oracle));
        CHECK(gemv(e.gate_matrix(), m, q, scalar, Backend::Scalar));
        CHECK(relative_error(oracle, scalar) < 2e-6);

        Floats gate(m * i), up(m * i), ref(m * h), expected(m * h), out(m * h);
        CHECK(gemv_reference(e.gate_matrix(), m, x, gate));
        CHECK(gemv_reference(e.up_matrix(), m, x, up));
        for (std::size_t j = 0; j < gate.size(); ++j)
            gate[j] = gate[j] * up[j] / (1 + std::exp(-gate[j]));
        CHECK(gemv_reference(e.down_matrix(), m, gate, ref));

        const auto n = scratch_bytes(e, m);
        std::vector<std::byte> storage(n + 2, std::byte{0xab});
        auto scratch = std::span{storage}.subspan(1, n);
        CHECK(forward(e, m, x, expected, scratch, Backend::Scalar));
        const double err = relative_error(ref, expected);
        worst = std::max(worst, err);
        CHECK(err < 0.025);
        for (auto b : {Backend::Auto, Backend::AVX2, Backend::AVXVNNI}) {
            if (!available(b)) continue;
            CHECK(gemv(e.gate_matrix(), m, q, got, b));
            CHECK(got == scalar);
            CHECK(forward(e, m, x, out, scratch, b));
            CHECK(out == expected);
            CHECK(storage.front() == std::byte{0xab} && storage.back() == std::byte{0xab});
        }
    }
    std::printf("H=%zu I=%zu M=1..8, worst MLP relative L2 vs FP32 %.6f\n", h, i, worst);
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::string_view group(argv[1]);
    if (group == "format") {
        check_tables();
        check_halves();
        check_quantizers();
    } else if (group == "validation") {
        validation();
    } else if (group == "parity") {
        for (auto b : fixture::backends)
            std::printf("%s %s\n", fixture::name(b), available(b) ? "enabled" : "unavailable");
        extremes();
        parity(512, 256, true);
        parity(256, 512, false);
    } else return 2;
}
