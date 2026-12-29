// SPDX-License-Identifier: MIT
#include "oracle.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string_view>

namespace {
using namespace sm86;
using workload::Data;
using workload::Pattern;

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "line %d failed: %s\n", __LINE__, #expr); return false; \
} } while (false)

template<class T>
std::uint64_t fingerprint(const T& table) {
    std::uint64_t hash = 14695981039346656037ULL;
    for (auto word : table.data) {
        for (unsigned j = 0; j < sizeof(word); ++j) {
            hash ^= (word >> (8 * j)) & 255;
            hash *= 1099511628211ULL;
        }
    }
    return hash;
}

bool layout() {
    CHECK(sizeof(BlockIQ2XXS) == 66 && sizeof(BlockIQ1S) == 50 && QK_K == 256);
    CHECK(alignof(BlockIQ2XXS) == 2 && alignof(BlockIQ1S) == 2);
    CHECK(fingerprint(iq2xxs_grid) == 0xbb4ee025b5ac6e8eULL);
    CHECK(fingerprint(iq1s_grid) == 0x6703ed863501ae2eULL);
    CHECK(fingerprint(ksigns) == 0xf19ba8f8c3292ba5ULL);
    for (unsigned i = 0; i < 128; ++i) {
        CHECK((ksigns[i] & 127u) == i);
        CHECK(std::popcount(ksigns[i]) % 2 == 0);
    }
    return true;
}

bool half() {
    for (unsigned i = 0; i < 65536; ++i) {
        const auto bits = static_cast<std::uint16_t>(i);
        const auto value = fp16_to_float(bits);
        if ((bits & 0x7c00) != 0x7c00) {
            const auto raw = std::bit_cast<std::array<std::byte, 2>>(bits);
            CHECK(value == oracle::scale(raw.data()));
        } else {
            CHECK((bits & 1023) ? std::isnan(value) : std::isinf(value));
        }
        CHECK(float_to_fp16(value) == bits);
    }
    CHECK(float_to_fp16(1.0f + 0x1p-11f) == 0x3c00);
    CHECK(float_to_fp16(1.0f + 3 * 0x1p-11f) == 0x3c02);
    CHECK(float_to_fp16(0x1p-25f) == 0);
    CHECK(float_to_fp16(-3 * 0x1p-25f) == 0x8002);
    CHECK(float_to_fp16(65519.0f) == 0x7bff && float_to_fp16(65520.0f) == 0x7c00);
    return true;
}

template<class Block>
bool wire_case(const Block& block) {
    std::array<float, 256> y;
    dequantize(block, y);
    const auto bytes = std::bit_cast<std::array<std::byte, sizeof(Block)>>(block);
    for (unsigned j = 0; j < 256; ++j) {
        const double expected = sizeof(Block) == 66 ? oracle::iq2(bytes.data(), j) :
                                                      oracle::iq1(bytes.data(), j);
        CHECK(y[j] == expected);
    }
    return true;
}

bool wire() {
    // Exercise each vector index and all parity, scale and bias bits.
    for (unsigned b = 0; b < 64; ++b) {
        BlockIQ2XXS hi{};
        BlockIQ1S lo{};
        hi.d = 0x3655;
        lo.d = 0xb001;
        for (unsigned g = 0; g < 8; ++g) {
            std::uint32_t meta = ((b + g) % 16) << 28;
            unsigned header = ((b + g) % 16) << 12;
            for (unsigned v = 0; v < 4; ++v) {
                const unsigned index = 32 * b + 4 * g + v;
                hi.qs[g * 8 + v] = static_cast<std::uint8_t>(index);
                meta |= ((index * 37) % 128) << (7 * v);
                lo.qs[4 * g + v] = static_cast<std::uint8_t>(index);
                header |= (index / 256) << (3 * v);
            }
            lo.qh[g] = static_cast<std::uint16_t>(header);
            for (unsigned j = 0; j < 4; ++j)
                hi.qs[g * 8 + 4 + j] = static_cast<std::uint8_t>(meta >> (8 * j));
        }
        CHECK(wire_case(hi));
        CHECK(wire_case(lo));
    }
    return true;
}

template<class Block>
bool quantizer(double limit) {
    std::array<float, 256> x{}, y{};
    Block block{}, other{};
    CHECK(quantize(x, block) && std::memcmp(&block, &other, sizeof(Block)) == 0);
    for (unsigned j = 0; j < x.size(); ++j)
        x[j] = static_cast<float>(static_cast<int>(j * 29 % 41) - 20) * static_cast<float>(j / 32 + 1) / 32;
    CHECK(quantize(x, block) && quantize(x, other));
    CHECK(std::memcmp(&block, &other, sizeof(Block)) == 0);
    CHECK(wire_case(block));
    dequantize(block, y);
    double error = 0, energy = 0;
    for (unsigned i = 0; i < x.size(); ++i) {
        error += (x[i] - y[i]) * (x[i] - y[i]);
        energy += x[i] * x[i];
    }
    std::printf("%zuB relative RMS %.6f\n", sizeof(Block), std::sqrt(error / energy));
    CHECK(error < limit * limit * energy);
    for (float invalid : {std::numeric_limits<float>::infinity(),
                          std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::max()}) {
        x[211] = invalid;
        CHECK(!quantize(x, block));
        CHECK(std::memcmp(&block, &other, sizeof(Block)) == 0);
    }
    // The maximal entry of the last grid fixes d exactly. For this source
    // each selected codeword, including its scale and signs, is lossless.
    Block source{};
    source.d = 0x3c00;
    std::fill(std::begin(source.qs), std::end(source.qs), std::uint8_t{255});
    if constexpr (std::is_same_v<Block, BlockIQ1S>)
        std::fill(std::begin(source.qh), std::end(source.qh), std::uint16_t{0x7fff});
    dequantize(source, x);
    CHECK(quantize(x, block));
    CHECK(std::memcmp(&source, &block, sizeof(Block)) == 0);
    dequantize(block, y);
    CHECK(x == y);
    for (float value : {1.0f, -1.0f, 0x1p-20f}) {
        x.fill(value);
        CHECK(quantize(x, block));
        dequantize(block, y);
        CHECK(x == y);
    }
    return true;
}

bool quantizers() { return quantizer<BlockIQ2XXS>(0.32) && quantizer<BlockIQ1S>(0.52); }

bool slots() {
    const Problem p{1, 4, 1, 256, {3, 4, 66, 50}};
    std::array<std::uint32_t, 4> ids{0, 2, 3, 6};
    DualSlotTable table(p, ids);
    CHECK(table.valid());
    for (unsigned rank = 0; rank < 4; ++rank) {
        const auto id = table.get(0, rank);
        CHECK(id && *id == ids[rank]);
        const auto decoded = decode_slot(p.experts, *id);
        CHECK(decoded && decoded->format == (rank < 2 ? Format::IQ2_XXS : Format::IQ1_S));
        CHECK(decoded->index == (rank < 2 ? *id : *id - 3));
        CHECK(encode_slot(p.experts, *decoded) == id);
    }
    CHECK(!decode_slot(p.experts, 7) && !decode_slot(p.experts, UINT32_MAX));
    CHECK(!table.set_slot(0, 0, 7) && !table.set_slot(1, 0, 1) && !table.get(0, 4));
    CHECK(!table.set(0, 0, {Format::IQ2_XXS, 3}) && !table.set(0, 0, {Format::IQ1_S, 4}));
    CHECK(ids[0] == 0 && table.set(0, 0, {Format::IQ1_S, 3}) && ids[0] == 6);
    CHECK(!DualSlotTable(p, std::span(ids).first(3)).valid());
    ids[2] = 7;
    CHECK(!table.valid() && !table.get(0, 2));
    CHECK(encode_slot({0, 3, 0, 50}, {Format::IQ1_S, 0}) == 0);
    CHECK(!decode_slot({0, 0, 0, 0}, 0));
    CHECK(encode_slot({UINT32_MAX, 1, 66, 50}, {Format::IQ1_S, 0}) == UINT32_MAX);
    CHECK(!decode_slot({UINT32_MAX, 2, 66, 50}, 0));
    return true;
}

bool tiles() {
    for (unsigned m = 1; m <= 8; ++m) {
        for (unsigned rows : {1u, 4u, 5u, 8u, 27u}) {
            Data data(m, rows);
            auto plan = plan_tiles(data.p);
            CHECK(plan && plan->tiles_per_route == (rows + 3) / 4);
            for (unsigned t = 0; t < m; ++t) {
                for (unsigned k = 0; k < data.p.top_k; ++k) {
                    unsigned visited = 0;
                    for (unsigned x = 0; x < plan->tiles_per_route; ++x) {
                        auto tile = plan->tile(x, k, t);
                        CHECK(tile && tile->route == t * data.p.top_k + k);
                        CHECK(tile->first_row == visited && tile->row_count >= 1 && tile->row_count <= 4);
                        visited += tile->row_count;
                    }
                    CHECK(visited == rows);
                }
            }
            CHECK(!plan->tile(plan->tiles_per_route, 0, 0));
            CHECK(!plan->tile(0, plan->ranks, 0) && !plan->tile(0, 0, m));
        }
    }
    return true;
}

bool parity() {
    for (unsigned m : workload::batches) {
        Data data(m);
        for (const auto pattern : workload::patterns) {
            data.route(pattern);
            CHECK(gemv(data.p, data.buffers()));
            CHECK(data.output == oracle::evaluate(data));
        }
    }
    for (const bool core : {true, false}) {
        Data data(2, 1, 256, 3);
        if (core) {
            data.p.experts.n_dynamic = 0;
            data.dynamic.clear();
        } else {
            data.p.experts.n_core = 0;
            data.core.clear();
        }
        data.route(core ? Pattern::core : Pattern::dynamic);
        CHECK(gemv(data.p, data.buffers()) && data.output == oracle::evaluate(data));
    }
    return true;
}

bool invalid() {
    Data data(4);
    const auto p = data.p;
    for (unsigned i = 0; i < 12; ++i) {
        auto bad = p;
        switch (i) {
            case 0: bad.tokens = 0; break;
            case 1: bad.tokens = 9; break;
            case 2: bad.top_k = 0; break;
            case 3: bad.top_k = 65536; break;
            case 4: bad.rows = 0; break;
            case 5: bad.columns = 0; break;
            case 6: bad.columns = 255; break;
            case 7: bad.experts.core_expert_stride = 2; break;
            case 8: bad.experts.dyn_expert_stride |= 1; break;
            case 9: bad.experts.dyn_expert_stride = SIZE_MAX - 1; break;
            case 10: bad.experts = {}; break;
            case 11: bad.experts.n_core = UINT32_MAX; break;
        }
        CHECK(!plan_tiles(bad) && !gemv(bad, data.buffers()));
    }
    for (unsigned i = 0; i < 5; ++i) {
        auto b = data.buffers();
        switch (i) {
            case 0: b.core = b.core.first(1); break;
            case 1: b.dynamic = b.dynamic.first(1); break;
            case 2: b.input = b.input.subspan(1); break;
            case 3: b.output = b.output.subspan(1); break;
            case 4: b.slots = b.slots.subspan(1); break;
        }
        CHECK(!gemv(p, b));
    }
    data.slots.back() = 6;
    CHECK(!gemv(p, data.buffers()));
    CHECK(std::all_of(data.output.begin(), data.output.end(), [](auto x) { return x == 0; }));
    return true;
}

bool updates() {
    Data data(5, 9, 768);
    const auto saved = data.buffers();
    CHECK(gemv(data.p, saved));
    const auto baseline = data.output;
    for (unsigned i = 0; i < 4; ++i) {
        data.route(i % 2 ? Pattern::mixed : Pattern::reversed);
        CHECK(gemv(data.p, saved));
        CHECK((data.output == baseline) == (i % 2 != 0));
        CHECK(data.output == oracle::evaluate(data));
    }
    return true;
}
} // namespace

int main(int argc, char** argv) {
    struct Test { const char* name; bool (*run)(); };
    static constexpr Test tests[] = {
        {"layout", layout}, {"half", half}, {"wire", wire}, {"quantizers", quantizers},
        {"slots", slots}, {"tiles", tiles}, {"parity", parity}, {"invalid", invalid}, {"updates", updates}
    };
    if (argc == 2) {
        for (const auto& test : tests) if (std::string_view(argv[1]) == test.name) return test.run() ? 0 : 1;
    }
    return 2;
}
