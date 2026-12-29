#include "fixtures.hpp"
#include "iq/codebooks.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string_view>
#include <type_traits>

std::size_t allocation_count() noexcept;

namespace {
using namespace iq;
using namespace fixtures;

#define CHECK(expression) do { if (!(expression)) { \
    std::fprintf(stderr, "Failed at line %d, %s\n", __LINE__, #expression); \
    std::exit(EXIT_FAILURE); \
} } while (false)

constexpr Backend backends[]{Backend::Scalar, Backend::AVX2, Backend::AVX_VNNI, Backend::Auto};
constexpr RowMode modes[]{RowMode::One, RowMode::Two};

void layouts() {
    CHECK(QK_K == 256);
    CHECK(sizeof(BlockIQ2XS) == 74);
    CHECK(sizeof(BlockIQ2S) == 82);
    CHECK(sizeof(BlockIQ3XXS) == 98);
    CHECK(sizeof(BlockQ8K) == 292);
    CHECK(std::is_trivially_copyable_v<BlockIQ2XS>);
    CHECK(std::is_trivially_copyable_v<BlockIQ2S>);
    CHECK(std::is_trivially_copyable_v<BlockIQ3XXS>);
    CHECK(offsetof(BlockIQ3XXS, qs) + 64 == 66);
}

template<class Grid>
std::uint64_t fingerprint(const Grid& grid) {
    std::uint64_t h = 14695981039346656037ull;
    for (const auto& row : grid) {
        for (auto byte : row) {
            h = (h ^ byte) * 1099511628211ull;
        }
    }
    return h;
}

void codebooks() {
    CHECK(iq2xs_grid.size() == 512 && iq2xs_grid[0].size() == 8);
    CHECK(iq2s_grid.size() == 1024 && iq2s_grid[0].size() == 8);
    CHECK(iq3xxs_grid.size() == 256 && iq3xxs_grid[0].size() == 4);
    // FNV-1a over the standard format bytes, before ordinal encoding.
    CHECK(fingerprint(iq2xs_grid) == 0xc9b1ee61e79909bdull);
    CHECK(fingerprint(iq2s_grid) == 0x123edd38a3b62b90ull);
    CHECK(fingerprint(iq3xxs_grid) == 0xdfa5dc83d6a155d5ull);
    CHECK(reinterpret_cast<std::uintptr_t>(sign_table.data()) % 32 == 0);
    CHECK(even_signs.size() == 128);
    CHECK(sign_table.size() == 256);
    for (unsigned mask = 0; mask < 256; ++mask) {
        for (unsigned i = 0; i < 8; ++i) {
            CHECK(sign_table[mask][i] == (((mask >> i) & 1) ? -1 : 1));
        }
        if (mask < 128) {
            CHECK((even_signs[mask] & 127) == mask);
            CHECK(std::popcount(even_signs[mask]) % 2 == 0);
        }
    }
}

// Independent per-weight decoder. Work in units of 1/8 for all formats.
template<class Block>
int eighths(const Block& b, unsigned i) {
    const unsigned group = i / 32;
    const unsigned octet = i / 8;
    unsigned magnitude, sign, scale;
    if constexpr (std::is_same_v<Block, BlockIQ3XXS>) {
        const auto* p = b.qs + 64 + 4 * group;
        const unsigned word = p[0] + 256u * p[1] + 65536u * p[2] + 16777216u * p[3];
        magnitude = iq3xxs_grid[b.qs[i / 4]][i % 4];
        sign = (word >> (7 * (octet % 4))) & 127;
        scale = 2 * (1 + 2 * (word >> 28));
    } else {
        if constexpr (std::is_same_v<Block, BlockIQ2S>) {
            const unsigned msb = (b.qh[group] >> (2 * (octet % 4))) % 4;
            magnitude = iq2s_grid[msb * 256 + b.qs[octet]][i % 8];
            sign = b.qs[32 + octet];
        } else {
            magnitude = iq2xs_grid[b.qs[octet] % 512][i % 8];
            sign = b.qs[octet] / 512;
        }
        const unsigned nibble = (i % 32 < 16) ? b.scales[group] % 16 : b.scales[group] / 16;
        scale = 1 + 2 * nibble;
    }
    if constexpr (!std::is_same_v<Block, BlockIQ2S>) {
        if (std::popcount(sign) % 2) {
            sign += 128;
        }
    }
    const int w = int(magnitude * scale);
    return (sign >> (i % 8)) & 1 ? -w : w;
}

float half(std::uint16_t h) {
    const int exponent = (h >> 10) & 31;
    const int mantissa = (h & 1023) + (exponent ? 1024 : 0);
    return std::ldexp(float(h >> 15 ? -mantissa : mantissa), std::max(1, exponent) - 25);
}

template<class Block>
std::vector<float> reference(const std::vector<Block>& blocks,
                             const std::vector<BlockQ8K>& input, std::size_t rows, unsigned m) {
    const std::size_t stride = blocks.size() / rows;
    std::vector<float> out(m * rows);
    for (unsigned t = 0; t < m; ++t) {
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t k = 0; k < stride; ++k) {
                const auto& b = blocks[r * stride + k];
                const auto& x = input[t * stride + k];
                int dot = 0;
                for (unsigned i = 0; i < 256; ++i) {
                    dot += eighths(b, i) * x.qs[i];
                }
                out[t * rows + r] += float(dot) * (half(b.d) * 0.125f * x.d);
            }
        }
    }
    return out;
}

void exact(std::span<const float> actual, std::span<const float> expected) {
    CHECK(actual.size() >= expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (std::bit_cast<unsigned>(actual[i]) != std::bit_cast<unsigned>(expected[i])) {
            std::fprintf(stderr, "Output %zu was %a, expected %a\n", i, actual[i], expected[i]);
            std::exit(EXIT_FAILURE);
        }
    }
}

template<class Block>
void format() {
    constexpr std::size_t rows = 9, stride = 5;
    auto blocks = weights<Block>(rows * stride, 79);
    auto input = activations(8 * stride);
    // Include maximal multipliers, extreme activations, and an odd tail row.
    std::memset(&blocks.back(), 0xff, sizeof(Block));
    blocks.back().d = 0x3c00;
    std::fill_n(input.back().qs, QK_K, std::int8_t{-128});
    if constexpr (std::is_same_v<Block, BlockIQ2S>) {
        // Distinguish all explicit sign bits, including odd parity.
        for (unsigned j = 0; j < 256; ++j) {
            blocks[j / 32].qs[32 + j % 32] = static_cast<std::uint8_t>(j);
        }
    }
    const auto w = view(blocks, rows, stride * QK_K);
    const auto expected = reference(blocks, input, rows, 8);
    for (unsigned m = 1; m <= 8; ++m) {
        for (const auto backend : backends) {
            for (const auto mode : modes) {
                std::vector<float> output(m * rows + 1, 1.75f);
                const auto result = gemv(w, input, output, m, backend, mode);
                if (!available(backend)) {
                    CHECK(result == Status::UnsupportedBackend);
                    CHECK(output[0] == 1.75f);
                    continue;
                }
                CHECK(result == Status::Ok);
                exact(output, std::span{expected}.first(m * rows));
                CHECK(output.back() == 1.75f);
            }
        }
    }
}

void quantization() {
    std::array<float, 512> x{};
    std::array<BlockQ8K, 2> out{};
    out[1].qs[5] = 42;
    for (int i = 0; i < 256; ++i) {
        x[i] = float(std::clamp(i - 128, -127, 127)) * 0.25f;
    }
    x[2] = -0.125f;
    x[3] = 0.125f;
    CHECK(quantize_q8_k(x, out) == Status::Ok);
    CHECK(out[0].d == 0.25f && out[1].d == 0.0f);
    for (unsigned g = 0; g < 16; ++g) {
        int sum = 0;
        for (unsigned i = g * 16; i < g * 16 + 16; ++i) {
            CHECK(out[0].qs[i] == std::round(x[i] * 4));
            CHECK(out[1].qs[i] == 0);
            sum += out[0].qs[i];
        }
        CHECK(sum == out[0].bsums[g] && !out[1].bsums[g]);
    }
    CHECK(quantize_q8_k(std::span{x}.first(255), out) == Status::InvalidShape);
    CHECK(quantize_q8_k(x, std::span{out}.first(1)) == Status::InvalidShape);
    x[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK(quantize_q8_k(x, out) == Status::NonFinite);
    x[0] = std::numeric_limits<float>::infinity();
    CHECK(quantize_q8_k(x, out) == Status::NonFinite);
}

struct Mixture {
    static constexpr std::size_t h = 512, i = 256, capacity = 8;
    std::vector<BlockIQ2XS> gate = weights<BlockIQ2XS>(h * i / QK_K, 111);
    std::vector<BlockIQ2S> up = weights<BlockIQ2S>(h * i / QK_K, 222);
    std::vector<BlockIQ3XXS> down = weights<BlockIQ3XXS>(h * i / QK_K, 333);
    std::vector<BlockQ8K> input = activations(capacity * h / QK_K);
    std::vector<float> output = std::vector<float>(capacity * h);
    std::vector<float> gate_buf = std::vector<float>(capacity * i);
    std::vector<float> up_buf = std::vector<float>(capacity * i);
    std::vector<BlockQ8K> hidden = std::vector<BlockQ8K>(capacity * i / QK_K);
    HeterogeneousExpertView w{view(gate, i, h), view(up, i, h), view(down, h, i)};
    ExpertWorkspace scratch{gate_buf, up_buf, hidden};
};

void mixed() {
    Mixture f;
    auto gate = reference(f.gate, f.input, f.i, f.capacity);
    const auto up = reference(f.up, f.input, f.i, f.capacity);
    for (std::size_t j = 0; j < gate.size(); ++j) {
        gate[j] = gate[j] / (1 + std::exp(-gate[j])) * up[j];
    }
    std::vector<BlockQ8K> hidden(f.hidden.size());
    CHECK(quantize_q8_k(gate, hidden) == Status::Ok);
    const auto expected = reference(f.down, hidden, f.h, f.capacity);
    CHECK(std::any_of(expected.begin(), expected.end(), [](float y) { return y != 0; }));
    for (unsigned m = 1; m <= f.capacity; ++m) {
        for (auto backend : backends) {
            for (auto mode : modes) {
                const auto s = expert(f.w, f.input, f.output, f.scratch, m, backend, mode);
                if (!available(backend)) {
                    CHECK(s == Status::UnsupportedBackend);
                    continue;
                }
                CHECK(s == Status::Ok);
                exact(f.output, std::span{expected}.first(m * f.h));
                CHECK(std::memcmp(f.hidden.data(), hidden.data(),
                                  m * f.i / QK_K * sizeof(BlockQ8K)) == 0);
            }
        }
    }
}

void no_allocations() {
    Mixture f;
    CHECK(allocation_count() > 0);
    const auto before = allocation_count();
    for (auto backend : backends) {
        if (!available(backend)) {
            continue;
        }
        for (auto mode : modes) {
            for (unsigned m = 1; m <= 8; ++m) {
                CHECK(gemv(f.w.up, f.input, f.output, m, backend, mode) == Status::Ok);
                CHECK(expert(f.w, f.input, f.output, f.scratch, m, backend, mode) == Status::Ok);
                CHECK(quantize_q8_k(f.gate_buf, f.hidden) == Status::Ok);
            }
        }
    }
    CHECK(before == allocation_count());
}

void validation() {
    Mixture f;
    CHECK(available(Backend::Scalar) && available(Backend::Auto) && available(best_backend()));
    CHECK(gemv(f.w.up, f.input, f.output, 0) == Status::InvalidShape);
    CHECK(gemv(f.w.up, f.input, f.output, 9) == Status::InvalidShape);
    CHECK(gemv(f.w.up, {}, f.output, 1) == Status::InvalidShape);
    CHECK(gemv(f.w.up, f.input, {}, 1) == Status::InvalidShape);
    auto bad = f.w.up;
    bad.cols -= 1;
    CHECK(gemv(bad, f.input, f.output, 1) == Status::InvalidShape);
    bad.cols = f.h;
    bad.rows += 1;
    CHECK(gemv(bad, f.input, f.output, 1) == Status::InvalidShape);
    CHECK(expert(f.w, f.input, f.output, {}, 1) == Status::InvalidShape);
    auto scratch = f.scratch;
    scratch.hidden = scratch.hidden.first(1);
    CHECK(expert(f.w, f.input, f.output, scratch, 2) == Status::InvalidShape);
    f.w.down.rows -= 1;
    CHECK(expert(f.w, f.input, f.output, f.scratch, 1) == Status::InvalidShape);
    CHECK(std::all_of(f.output.begin(), f.output.end(), [](float x) { return x == 0; }));
}

} // namespace

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const std::string_view name = argv[1];
    if (name == "layouts") layouts();
    else if (name == "codebooks") codebooks();
    else if (name == "iq2_xs") format<BlockIQ2XS>();
    else if (name == "iq2_s") format<BlockIQ2S>();
    else if (name == "iq3_xxs") format<BlockIQ3XXS>();
    else if (name == "quantize") quantization();
    else if (name == "expert") mixed();
    else if (name == "allocations") no_allocations();
    else if (name == "validation") validation();
    else if (name == "native_vnni") {
        if (!available(Backend::AVX_VNNI)) {
            std::puts("AVX-VNNI unavailable on this CPU");
            return 77;
        }
        format<BlockIQ2XS>();
        format<BlockIQ2S>();
        format<BlockIQ3XXS>();
        mixed();
    } else {
        return EXIT_FAILURE;
    }
}
