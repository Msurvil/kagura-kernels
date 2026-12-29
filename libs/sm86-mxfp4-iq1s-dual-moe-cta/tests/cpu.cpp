#include "fixture.hpp"
#include "../src/lane.hpp"

#include <bit>
#include <limits>
#include <string_view>

namespace {

using namespace dual_moe;

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error(#expr); } while (false)

void layout() {
    constexpr Shape up{};
    constexpr Shape down{8, 4, 4, 2, Projection::down};
    static_assert(up.columns() == 5120 && up.rows() == 2304);
    static_assert(down.columns() == 2304 && down.rows() == 5120);
    static_assert(up.mx_stride() == 2720 && up.iq_stride() == 1000);
    static_assert(down.mx_stride() == 1224 && down.iq_stride() == 450);
    static_assert(mx_matrix_bytes == 6266880 && iq_matrix_bytes == 2304000);
    CHECK(up.rows() * up.mx_stride() == down.rows() * down.mx_stride());
    CHECK(up.rows() * up.iq_stride() == down.rows() * down.iq_stride());
}

void mxfp4() {
    constexpr float values[] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6,
                                -0.0f, -0.5f, -1, -1.5f, -2, -3, -4, -6};
    std::array<std::uint8_t, mx_bytes> b{};
    b[0] = 128;
    for (int j = 0; j < 16; ++j) {
        b[1 + j] = static_cast<std::uint8_t>(j + 16 * (15 - j));
    }
    auto adjacent = decode_mxfp4(b.data());
    auto split = decode_mxfp4(b.data(), Packing::split_halves);
    for (int j = 0; j < 16; ++j) {
        CHECK(adjacent[2 * j] == 2 * values[j]);
        CHECK(adjacent[2 * j + 1] == 2 * values[15 - j]);
        CHECK(split[j] == 2 * values[j]);
        CHECK(split[16 + j] == 2 * values[15 - j]);
    }
    CHECK(!std::signbit(split[0]) && std::signbit(split[8]));
}

void iq1_s() {
    // Use an odd address and distinct upper bits for all four subgroups.
    std::array<std::uint8_t, iq_bytes + 1> storage{};
    auto* b = storage.data() + 1;
    b[1] = 0x3c; // d = 1
    b[2] = 1;
    b[34] = 0x88; // high fields 0, 1, 2, 3
    b[35] = 0xb6; // scale 7, delta -1/8
    b[49] = 0x70; // last group scale 15, delta +1/8
    constexpr int expected[] = {
         1,-1,-1,-1,-1,-1,-1,-1, -1, 0, 1, 0, 1,-1, 0,-1,
         0, 0, 1,-1,-1, 0, 1,-1, -1, 0, 1,-1, 1, 0,-1, 0
    };
    auto values = decode_iq1_s(b);
    for (int i = 0; i < 32; ++i) {
        CHECK(values[i] == 7 * (float(expected[i]) - 0.125f));
    }
    CHECK(values[32] == -0.875f && values[255] == -13.125f);
}

void codebook() {
    // FNV-1a of the 16,384 original signed bytes, before repacking (NOTICE).
    std::uint64_t hash = 14695981039346656037ull;
    for (int base = 0; base < 2048; base += 32) {
        std::array<std::uint8_t, iq_bytes> b{};
        b[1] = 0x3c;
        for (int lane = 0; lane < 32; ++lane) {
            b[2 + lane] = static_cast<std::uint8_t>(base + lane);
        }
        const int high = (base / 256) * 0x249;
        for (int group = 0; group < 8; ++group) {
            b[34 + 2 * group] = static_cast<std::uint8_t>(high);
            b[35 + 2 * group] = static_cast<std::uint8_t>(high >> 8);
        }
        for (float value : decode_iq1_s(b.data())) {
            int trit = int(value - 0.125f);
            CHECK(trit >= -1 && trit <= 1);
            hash ^= static_cast<std::uint8_t>(trit);
            hash *= 1099511628211ull;
        }
    }
    CHECK(hash == 0x6703ed863501ae2eull);
}

void special_values() {
    std::array<std::uint8_t, mx_bytes> b{};
    b[1] = 0x21;
    constexpr float minimum = std::bit_cast<float>(0x00400000u);
    CHECK(decode_mxfp4(b.data())[0] == minimum / 2);
    CHECK(decode_mxfp4(b.data())[1] == minimum);
    b[0] = 254;
    CHECK(decode_mxfp4(b.data())[1] == 0x1p127f);
    b[0] = 255;
    CHECK(std::isnan(decode_mxfp4(b.data())[1]));
    CHECK(std::isnan(decode_mxfp4(b.data())[2]));

    auto iq = [](int bits) {
        std::array<std::uint8_t, iq_bytes> block{};
        block[0] = static_cast<std::uint8_t>(bits);
        block[1] = static_cast<std::uint8_t>(bits >> 8);
        return decode_iq1_s(block.data())[0];
    };
    CHECK(iq(0x0001) == -0.875f * 0x1p-24f);
    CHECK(iq(0x03ff) == -0.875f * 1023 * 0x1p-24f);
    CHECK(iq(0x0400) == -0.875f * 0x1p-14f);
    CHECK(iq(0x7bff) == -0.875f * 65504);
    CHECK(iq(0xbc00) == 0.875f);
    CHECK(std::signbit(iq(0)) && !std::signbit(iq(0x8000)));
    CHECK(std::isinf(iq(0xfc00)) && std::isnan(iq(0x7e01)));
}

void lane_values() {
    auto same = [](float a, float b) {
        return (std::isnan(a) && std::isnan(b)) ||
               std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
    };
    std::array<std::uint8_t, iq_bytes> iq{};
    for (unsigned h = 0; h < 65536; ++h) {
        iq[0] = static_cast<std::uint8_t>(h);
        iq[1] = static_cast<std::uint8_t>(h >> 8);
        CHECK(same(detail::half_scale(iq.data()) * -0.875f, decode_iq1_s(iq.data())[0]));
    }
    std::array<std::uint8_t, mx_bytes> mx{};
    for (int j = 0; j < 16; ++j) {
        mx[1 + j] = static_cast<std::uint8_t>(j | ((15 - j) << 4));
    }
    for (unsigned e = 0; e < 256; ++e) {
        mx[0] = static_cast<std::uint8_t>(e);
        const auto values = decode_mxfp4(mx.data());
        for (int j = 0; j < 32; ++j) {
            const unsigned code = mx[1 + j / 2] >> (4 * (j % 2));
            CHECK(same(detail::e8m0(e) * detail::e2m1(code), values[j]));
        }
    }
}

void validation() {
    float x = 1, y = 27;
    std::uint8_t byte = 0;
    const Batch good{Shape{1, 2, 2, 1}, &byte, &byte, &x, &y};
    CHECK(valid(good));
    auto rejects = [&](auto change) {
        Batch b = good;
        change(b);
        CHECK(!valid(b));
        CHECK(!gemv_cpu(b) && !reference(b));
        CHECK(y == 27);
    };
    rejects([](Batch& b) { b.shape.m = 0; });
    rejects([](Batch& b) { b.shape.m = 9; });
    rejects([](Batch& b) { b.shape.routes = 0; });
    rejects([](Batch& b) { b.shape.routes = 3; });
    rejects([](Batch& b) { b.shape.experts = b.shape.routes = 65536; });
    rejects([](Batch& b) { b.shape.experts = 0; });
    rejects([](Batch& b) { b.shape.n_core = -1; });
    rejects([](Batch& b) { b.shape.n_core = 3; });
    rejects([](Batch& b) { b.shape.projection = Projection(5); });
    rejects([](Batch& b) { b.shape.packing = Packing(5); });
    rejects([](Batch& b) { b.mx = nullptr; });
    rejects([](Batch& b) { b.iq = nullptr; });
    rejects([](Batch& b) { b.input = nullptr; });
    rejects([](Batch& b) { b.output = nullptr; });
}

void check(fixture::Data& data) {
    auto oracle = data.oracle();
    std::fill(data.output.begin(), data.output.end(), std::numeric_limits<float>::quiet_NaN());
    CHECK(gemv_cpu(data.batch()));
    fixture::check_parity(data, oracle);
}

void slot_edges() {
    for (int n_core : {0, 1}) {
        fixture::Data data({1, 5, 1, n_core, Projection::up, Packing::adjacent, true});
        data.slots = {std::numeric_limits<int>::min(), 0, 1, 0, std::numeric_limits<int>::max()};
        check(data);
        const auto y = data.output.begin();
        CHECK(std::equal(y + intermediate, y + 2 * intermediate, y + 3 * intermediate));
        for (int route : {0, 2, 4}) {
            for (int i = 0; i < intermediate; ++i) {
                CHECK(data.output[route * intermediate + i] == 0.0f);
            }
        }
    }
}

void projections() {
    for (auto projection : {Projection::up, Projection::down}) {
        // A single nonzero in the last column, last block, last row of each bank.
        fixture::Data data({1, 2, 2, 1, projection, Packing::adjacent, true});
        std::fill(data.mx.begin(), data.mx.end(), 0);
        std::fill(data.iq.begin(), data.iq.end(), 0);
        std::fill(data.input.begin(), data.input.end(), 0);
        data.input.back() = 2;
        data.mx[data.mx.size() - mx_bytes] = 126;
        data.mx.back() = 0xf0;
        data.iq[data.iq.size() - iq_bytes + 1] = 0x3c;
        data.iq[data.iq.size() - iq_bytes + 33] = 255;
        data.iq.back() = 0xfe; // grid 2047, odd scale 15, delta -1/8
        check(data);
        const int n = data.shape.rows();
        for (int row = 0; row < n; ++row) {
            CHECK(data.output[row] == (row == n - 1 ? -6.0f : 0.0f));
            CHECK(data.output[n + row] == (row == n - 1 ? 26.25f : 0.0f));
        }
    }
}

void mixed_parity() {
    fixture::Data data({2, 4, 4, 2});
    data.slots = {2, 0, 3, 1};
    check(data);
    data.shape.packing = Packing::split_halves;
    check(data);
}

void batch_sizes() {
    for (int m = 1; m <= max_m; ++m) {
        fixture::Data data({m, 2, 2, 1, m % 2 ? Projection::up : Projection::down});
        check(data);
    }
}

} // namespace

int main(int argc, char** argv) try {
    if (argc != 2) {
        return 2;
    }
    const std::string_view name = argv[1];
    if (name == "layout") layout();
    else if (name == "mxfp4") mxfp4();
    else if (name == "iq1_s") iq1_s();
    else if (name == "codebook") codebook();
    else if (name == "special_values") special_values();
    else if (name == "lane_values") lane_values();
    else if (name == "validation") validation();
    else if (name == "slot_edges") slot_edges();
    else if (name == "projections") projections();
    else if (name == "mixed_parity") mixed_parity();
    else if (name == "batch_sizes") batch_sizes();
    else return 2;
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
