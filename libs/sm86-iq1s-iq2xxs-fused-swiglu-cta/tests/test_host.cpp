// SPDX-License-Identifier: MIT
#include "fixture.hpp"

#include <array>
#include <bit>
#include <cstdio>
#include <limits>
#include <string_view>

namespace fs = fused_swiglu;
using fixtures::Routing;

namespace {
#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "failed at line %d: %s\n", __LINE__, #expr); return false; \
} } while (false)

bool layout_half() {
    static_assert(sizeof(fs::BlockIQ2XXS) == 66);
    static_assert(sizeof(fs::BlockIQ1S) == 50);
    static_assert(fs::tile_elements * sizeof(float) == 36 * 1024);
    static_assert(fs::Shape{}.h == 5120 && fs::Shape{}.i == 2304);
    CHECK(fs::to_half(1.f) == 0x3c00);
    CHECK(fs::to_half(0x1p-25f) == 0);
    CHECK(fs::to_half(0x1.8p-24f) == 2);
    CHECK(fs::to_half(1.f + 0x1p-11f) == 0x3c00);
    CHECK(fs::to_half(65520.f) == 0x7c00);
    CHECK(std::signbit(fs::from_half(0x8000)));
    for (unsigned i = 0; i < 65536; ++i) {
        const auto x = fs::from_half(std::uint16_t(i));
        if ((i & 0x7fffu) > 0x7c00) {
            CHECK(std::isnan(x));
        } else {
            CHECK(fs::to_half(x) == i);
        }
    }
    return true;
}

bool codebooks() {
    // Fingerprints of the original, unpacked little-endian ggml grid bytes.
    constexpr std::uint64_t offset = 14695981039346656037ULL;
    auto add = [](std::uint64_t& h, int value) {
        h = (h ^ std::uint8_t(value)) * 1099511628211ULL;
    };
    auto h2 = offset, h1 = offset;
    fs::BlockIQ2XXS b2{};
    fs::BlockIQ1S b1{};
    b2.d = fs::to_half(8);
    b1.d = fs::to_half(1);
    float decoded[fs::block_size];
    for (int k = 0; k < 256; ++k) {
        b2.groups[0].grid[0] = std::uint8_t(k);
        fs::decode(b2, decoded);
        for (int j = 0; j < 8; ++j) {
            CHECK(decoded[j] == fs::weight(b2, j));
            add(h2, int(decoded[j]));
        }
    }
    for (int k = 0; k < 2048; ++k) {
        b1.qs[0] = std::uint8_t(k);
        b1.qh[0] = std::uint16_t(k >> 8);
        fs::decode(b1, decoded);
        for (int j = 0; j < 8; ++j) {
            CHECK(decoded[j] == fs::weight(b1, j));
            add(h1, int(decoded[j] - 0.125f));
        }
    }
    CHECK(h2 == 0xbb4ee025b5ac6e8eULL);
    CHECK(h1 == 0x6703ed863501ae2eULL);

    b2.groups[0] = {{1, 0, 0, 0}, 1, 0x3000};
    fs::decode(b2, decoded);
    CHECK(decoded[0] == -43 * 7 && decoded[1] == 8 * 7 && decoded[7] == -8 * 7);
    b1.qh[0] = 0xffff;
    fs::decode(b1, decoded);
    CHECK(decoded[0] == 15.f * 0.875f);
    fixtures::Sequence seq;
    for (int n = 0; n < 32; ++n) {
        seq.fill(b1);
        seq.fill(b2);
        fs::decode(b1, decoded);
        for (int j = 0; j < 256; ++j) CHECK(decoded[j] == fs::weight(b1, j));
        fs::decode(b2, decoded);
        for (int j = 0; j < 256; ++j) CHECK(decoded[j] == fs::weight(b2, j));
    }
    return true;
}

template<class Block>
bool round_trip() {
    Block block{};
    float x[256]{}, y[256];
    CHECK(fs::encode(x, block));
    CHECK(block.d == 0);
    for (int j = 0; j < 256; ++j) x[j] = std::sin(0.13f * j) + 0.2f * std::cos(0.77f * j);
    CHECK(fs::encode(x, block));
    fs::decode(block, y);
    CHECK(fixtures::min_cosine(x, y, 256) > 0.84);
    CHECK(fixtures::relative_error(x, y) < 0.55);
    const auto d = block.d;
    x[128] = std::numeric_limits<float>::infinity();
    CHECK(!fs::encode(x, block));
    CHECK(block.d == d);
    return true;
}

bool slot_boundaries() {
    fs::LruEntry lru[2];
    fs::DualSlotTable table(3, lru);
    CHECK(table.format(0) == fs::Format::iq2_xxs);
    CHECK(table.format(2) == fs::Format::iq2_xxs);
    CHECK(table.format(3) == fs::Format::iq1_s);
    CHECK(table.format(4) == fs::Format::iq1_s);
    CHECK(!table.format(5) && !table.format(std::size_t(-1)));
    CHECK(table.acquire(1)->hit && table.acquire(2)->slot == 2);
    const auto first = table.acquire(50), next = table.acquire(51);
    CHECK(first && first->slot == 3 && !first->hit && !first->evicted);
    CHECK(next && next->slot == 4 && !next->hit);
    CHECK(table.acquire(50)->hit);
    const auto victim = table.acquire(52);
    CHECK(victim && victim->slot == 4 && victim->evicted == 51);
    CHECK(table.acquire(53)->evicted == 50);
    fs::DualSlotTable fixed(1, {});
    CHECK(!fixed.acquire(1));
    fs::DualSlotTable only_dynamic(0, lru);
    CHECK(only_dynamic.acquire(100)->slot == 0);
    return true;
}

bool invalid_inputs() {
    constexpr fs::Shape s{256, 256, 1};
    fixtures::Data data(s);
    const fs::Shape invalid[] = {{0, 256, 1}, {256, -256, 1}, {257, 256, 1},
                                 {256, 128, 1}, {256, 256, 0}, {256, 256, 9}};
    for (const auto bad : invalid) CHECK(!bad.valid());
    fs::LruEntry lru[1]{};
    fs::DualSlotTable table(1, lru);
    fs::ExpertView slots[] = {data.core.view(), data.dynamic.view(), data.dynamic.view()};
    std::size_t routes[] = {2};
    CHECK(!fs::make_plan(s, table, slots, routes));
    routes[0] = 3;
    CHECK(!fs::make_plan(s, table, slots, routes));
    routes[0] = 0;
    CHECK(!fs::make_plan(s, table, slots, {}));
    std::swap(slots[0], slots[1]);
    CHECK(!fs::make_plan(s, table, slots, routes));
    auto plan = data.plan(s, Routing::dynamic);
    float out[256]{}, inter[256]{};
    CHECK(!fs::fused(plan, {}, out));
    CHECK(!fs::fused(plan, data.x, {}));
    CHECK(!fs::unfused(plan, data.x, {}, out));
    CHECK(!fs::reference(plan, data.x, inter, {}));
    --plan.experts[0].w2_blocks;
    CHECK(!plan.valid());
    plan = data.plan(s, Routing::core);
    plan.experts[0].w13 = nullptr;
    CHECK(!fs::fused(plan, data.x, out));
    return true;
}

bool verify(fs::Shape s, Routing routing) {
    fixtures::Data data(s);
    const auto plan = data.plan(s, routing);
    std::vector<float> ri(s.inter_size()), tmp(s.inter_size());
    std::vector<float> ref(s.io_size()), two(s.io_size()), one(s.io_size());
    CHECK(fs::reference(plan, data.x, ri, ref));
    CHECK(fs::unfused(plan, data.x, tmp, two));
    CHECK(fs::fused(plan, data.x, one));
    CHECK(fixtures::min_cosine(ri, tmp, s.i) >= 0.9995);
    CHECK(fixtures::min_cosine(ref, one, s.h) >= 0.9995);
    CHECK(fixtures::min_cosine(ref, two, s.h) >= 0.9995);
    CHECK(fixtures::relative_error(ref, one) < 0.0001);
    CHECK(one == two);
    // Replaying a tiled projection must overwrite the previous result.
    std::fill(one.begin(), one.end(), std::numeric_limits<float>::quiet_NaN());
    CHECK(fs::fused(plan, data.x, one));
    CHECK(one == two);
    return true;
}

bool analytic() {
    constexpr fs::Shape s{256, 256, 2};
    fixtures::Data data(s);
    std::fill(data.x.begin(), data.x.end(), 1.f);
    for (auto& b : data.core.w13) b = {};
    for (auto& b : data.core.w2) b = {};
    for (auto& b : data.dynamic.w13) b = {};
    for (auto& b : data.dynamic.w2) b = {};
    // Grid zero produces d for IQ2_XXS and -7d/8 for IQ1_S.
    data.core.w13[0].d = fs::to_half(1.f / 256);
    data.core.w13[256].d = fs::to_half(2.f / 256);
    data.core.w2[1].d = fs::to_half(3);
    data.dynamic.w13[0].d = fs::to_half(1.f / 256);
    data.dynamic.w13[256].d = fs::to_half(2.f / 256);
    data.dynamic.w2[1].d = fs::to_half(3);
    float result[512]{};
    CHECK(fs::fused(data.plan(s, Routing::mixed), data.x, result));
    CHECK(std::abs(result[1] - 6.f / (1 + std::exp(-1.f))) < 1.e-6f);
    constexpr float v = -0.875f;
    CHECK(std::abs(result[257] - 6 * v * v * v / (1 + std::exp(-v))) < 1.e-6f);
    for (int j = 0; j < 512; ++j) {
        if (j % 256 != 1) CHECK(result[j] == 0.f);
    }
    return true;
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::string_view name(argv[1]);
    struct Test { std::string_view name; bool (*run)(); };
    static constexpr Test tests[] = {
        {"layout_half", layout_half}, {"codebooks", codebooks},
        {"encode_iq2", round_trip<fs::BlockIQ2XXS>},
        {"encode_iq1", round_trip<fs::BlockIQ1S>},
        {"slot_boundaries", slot_boundaries}, {"invalid_inputs", invalid_inputs},
        {"analytic", analytic},
        {"core_m1", [] { return verify({512, 256, 1}, Routing::core); }},
        {"dynamic_m1", [] { return verify({256, 512, 1}, Routing::dynamic); }},
        {"default_mixed_m2", [] { return verify({5120, 2304, 2}, Routing::mixed); }},
        {"mixed_m3", [] { return verify({256, 256, 3}, Routing::mixed); }},
        {"mixed_m4", [] { return verify({512, 256, 4}, Routing::mixed); }},
        {"mixed_m5", [] { return verify({256, 512, 5}, Routing::mixed); }},
        {"mixed_m6", [] { return verify({256, 256, 6}, Routing::mixed); }},
        {"mixed_m7", [] { return verify({256, 256, 7}, Routing::mixed); }},
        {"mixed_m8", [] { return verify({256, 256, 8}, Routing::mixed); }},
        {"multi_tile", [] { return verify({256, 2560, 5}, Routing::mixed); }},
    };
    for (const auto& test : tests) {
        if (name == test.name) return test.run() ? 0 : 1;
    }
    return 2;
}
