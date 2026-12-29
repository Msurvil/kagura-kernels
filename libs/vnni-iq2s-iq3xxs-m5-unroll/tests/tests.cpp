#include "kernel.hpp"
#include "oracle.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <source_location>
#include <string_view>
#include <vector>

namespace audit {
extern bool active;
extern std::size_t count;
}

namespace {
using namespace vnni_iq;

void check(bool ok, std::source_location loc = std::source_location::current()) {
    if (!ok) {
        std::fprintf(stderr, "Check failed at %s:%u in %s\n", loc.file_name(),
                     static_cast<unsigned>(loc.line()), loc.function_name());
        std::exit(EXIT_FAILURE);
    }
}

constexpr backend implementations[]{backend::scalar, backend::avx2, backend::avx_vnni};
constexpr row_tile tiles[]{row_tile::one, row_tile::two};

template<class F>
void for_kernels(std::size_t m, F run) {
    for (const auto isa : implementations) {
        if (!supported(isa)) continue;
        for (const auto tile : tiles) run(options{m, tile, isa});
    }
}

template<class T, std::size_t N>
std::uint64_t fingerprint(const T (&data)[N]) {
    check(reinterpret_cast<std::uintptr_t>(data) % 32 == 0);
    std::uint64_t h = 14695981039346656037ull;
    for (auto word : data) {
        for (std::size_t i = 0; i < sizeof(T); ++i) {
            h = (h ^ (word & 255)) * 1099511628211ull;
            word >>= 8;
        }
    }
    return h;
}

void layout() {
    static_assert(std::is_trivially_copyable_v<iq2_s> && sizeof(iq2_s) == 82);
    static_assert(std::is_trivially_copyable_v<iq3_xxs> && sizeof(iq3_xxs) == 98);
    static_assert(std::is_trivially_copyable_v<q8_k> && sizeof(q8_k) == 292);
    static_assert(offsetof(iq2_s, qs) == 2 && offsetof(iq3_xxs, qs) == 2);
    // FNV-1a over the little-endian entries from the upstream revision in NOTICE.
    check(fingerprint(detail::iq2s_grid) == 0x123edd38a3b62b90ull);
    check(fingerprint(detail::iq3xxs_grid) == 0xdfa5dc83d6a155d5ull);
}

void half() {
    for (unsigned i = 0; i < 65536; ++i) {
        const auto bits = static_cast<std::uint16_t>(i);
        const float actual = detail::from_half(bits);
        const double expected = oracle::half(bits);
        if (std::isnan(expected)) check(std::isnan(actual));
        else check(actual == expected && std::signbit(actual) == std::signbit(expected));
    }
}

// 32 rows cover every grid entry and sign pattern. One-hot columns
// recover every decoded value exactly, across all packed bit boundaries.
template<class W>
void basis() {
    std::array<W, 32> w{};
    for (unsigned r = 0; r < w.size(); ++r) {
        auto& b = w[r];
        b.d = 0x3c00;
        if constexpr (std::is_same_v<W, iq2_s>) {
            for (unsigned j = 0; j < 32; ++j) {
                b.qs[j] = static_cast<std::uint8_t>(r * 32 + j);
                b.qs[32 + j] = static_cast<std::uint8_t>(r * 37 + j);
                b.qh[j / 4] |= static_cast<std::uint8_t>(((r / 8 + j) % 4) << (2 * (j % 4)));
                b.scales[j / 4] = static_cast<std::uint8_t>(r * 8 + j / 4);
            }
        } else {
            for (unsigned j = 0; j < 64; ++j) b.qs[j] = static_cast<std::uint8_t>(r * 64 + j);
            for (unsigned g = 0; g < 8; ++g) {
                std::uint32_t bits = ((r + g) % 16) << 28;
                for (unsigned j = 0; j < 4; ++j) {
                    bits |= ((32 * r + 4 * g + j) % 128) << (7 * j);
                }
                for (unsigned j = 0; j < 4; ++j) {
                    b.qs[64 + 4 * g + j] = static_cast<std::uint8_t>(bits >> (8 * j));
                }
            }
        }
    }
    for (unsigned pos = 0; pos < block_size; pos += 8) {
        q8_k x[8]{};
        for (unsigned m = 0; m < 8; ++m) {
            x[m].d = 1;
            x[m].qs[pos + m] = 1;
            x[m].bsums[(pos + m) / 16] = 1;
        }
        for_kernels(8, [&](options opts) {
            float out[8 * 32]{};
            check(gemv(w, x, out, opts) == status::ok);
            for (unsigned m = 0; m < 8; ++m) {
                for (unsigned r = 0; r < w.size(); ++r) {
                    check(out[m * 32 + r] == oracle::weight(w[r], pos + m));
                }
            }
        });
    }
}

// Generated with the ggml dequantizers at the revision in NOTICE,
// followed by a double-precision dot. All answers are exact multiples of 2^-16.
template<class W>
void known_answers(const std::array<int, 15>& expected) {
    W w[3]{};
    q8_k x[5]{};
    for (unsigned r = 0; r < 3; ++r) {
        w[r].d = 0x2400;
        auto bytes = std::as_writable_bytes(std::span{w + r, 1});
        for (unsigned i = 2; i < bytes.size(); ++i) {
            bytes[i] = static_cast<std::byte>((i * 67 + 139 * r + i * i) % 256);
        }
    }
    for (int j = 0; j < 5; ++j) {
        x[j].d = 1.0f / 128;
        for (int k = 0; k < 256; ++k) {
            x[j].qs[k] = static_cast<std::int8_t>((43 * k + 101 * j + k * j) % 256 - 128);
            x[j].bsums[k / 16] += x[j].qs[k];
        }
    }
    for_kernels(5, [&](options opts) {
        float out[15]{};
        check(gemv(w, x, out, opts) == status::ok);
        for (unsigned i = 0; i < expected.size(); ++i) {
            check(out[i] * 65536 == static_cast<float>(expected[i]));
        }
    });
}

void interoperability() {
    known_answers<iq2_s>({159966, 259422, -386510, 234457, 849776, -1075221,
                          579796, 375938, -380764, 146639, -172652, 812125,
                          518090, -1459034, -383722});
    known_answers<iq3_xxs>({178204, 1687640, 722680, -924460, -1861920, 333124,
                            3734924, -220824, -106608, -2009532, -49168, -785956,
                            -924932, -1644936, 154664});
}

template<class W>
void shapes() {
    std::array<W, 2> w{};
    std::array<q8_k, 5> x{};
    std::array<float, 10> out;
    out.fill(42);
    const auto ws = std::span{w};
    check(gemv(ws, x, out, {0}) == status::invalid_options);
    check(gemv(ws, x, out, {9}) == status::invalid_options);
    check(gemv(ws, x, out, {5, static_cast<row_tile>(3)}) == status::invalid_options);
    check(gemv(ws, x, std::span{out}.first(9)) == status::invalid_shape);
    check(gemv(ws, std::span{x}.first(4), out) == status::invalid_shape);
    check(gemv(ws.first(1), x, out) == status::invalid_shape);
    check(gemv(ws, {}, out) == status::invalid_shape);
    check(gemv(ws, x, {}) == status::invalid_shape);
    check(std::all_of(out.begin(), out.end(), [](float v) { return v == 42; }));
    check(gemv(ws.first(0), x, {}) == status::ok);
    check(gemv(ws.first(0), {}, {}) == status::ok);
    check(gemv(ws.first(0), {}, out) == status::ok);
    check(std::all_of(out.begin(), out.end(), [](float v) { return v == 0; }));
}

void dispatch() {
    check(supported(backend::automatic) && supported(backend::scalar));
    check(options{}.m == 5 && options{}.tile == row_tile::two);
    check(best_backend() == (supported(backend::avx_vnni) ? backend::avx_vnni :
                             supported(backend::avx2) ? backend::avx2 : backend::scalar));
    std::printf("selected backend = %d (scalar=1, avx2=2, vnni=3)\n", static_cast<int>(best_backend()));
    iq2_s w[2]{};
    q8_k x[5]{};
    float out[10]{}, expected[10]{};
    oracle::generator gen;
    for (auto& b : w) gen.fill(b);
    for (auto& a : x) gen.fill(a);
    check(gemv(w, x, expected) == status::ok);
    for (const auto isa : {backend::avx2, backend::avx_vnni, static_cast<backend>(99)}) {
        std::fill_n(out, 10, 42.0f);
        const auto result = gemv(w, x, out, {5, row_tile::two, isa});
        if (!supported(isa)) {
            check(result == status::unsupported_backend);
            for (float v : out) check(v == 42);
        } else check(result == status::ok);
    }
    check(gemv(w, x, out, {5, row_tile::two, best_backend()}) == status::ok);
    check(std::equal(out, out + 10, expected));
}

template<class W>
void extrema() {
    W w[3]{};
    for (auto& b : w) {
        b.d = 0x3c00;
        if constexpr (std::is_same_v<W, iq2_s>) {
            std::fill_n(b.qs, 32, 255);
            std::fill_n(b.qh, 8, 255);
            std::fill_n(b.scales, 8, 255);
        } else {
            std::fill_n(b.qs, 64, 255);
            for (unsigned g = 0; g < 8; ++g) b.qs[67 + 4 * g] = 0xf0;
        }
    }
    // Full-scale magnitudes, opposite signs, and a subnormal weight delta.
    if constexpr (std::is_same_v<W, iq2_s>) std::fill_n(w[1].qs + 32, 32, 255);
    else std::fill_n(w[1].qs + 64, 32, 255);
    w[2].d = 1;
    q8_k x[5]{};
    constexpr int values[] = {-128, 127, 0, -1, 42};
    for (unsigned m = 0; m < 5; ++m) {
        x[m].d = m == 4 ? 0.0f : -1.0f;
        std::fill_n(x[m].qs, block_size, static_cast<std::int8_t>(values[m]));
        std::fill_n(x[m].bsums, 16, static_cast<std::int16_t>(values[m] * 16));
    }
    for_kernels(5, [&](options opts) {
        float out[15]{};
        check(gemv(w, x, out, opts) == status::ok);
        for (unsigned m = 0; m < 5; ++m) {
            for (unsigned r = 0; r < 3; ++r) {
                check(out[3 * m + r] == oracle::reference(w + r, x + m, 1).dot);
            }
        }
    });
}

template<class W>
void tails() {
    oracle::generator gen;
    for (std::size_t m = 1; m <= max_m; ++m) {
        for (const std::size_t rows : {1, 2, 3, 7}) {
            for (const std::size_t blocks : {1, 2, 5, 17}) {
                // Offset by a whole block, preserving only natural alignment.
                std::vector<W> storage(1 + rows * blocks);
                std::vector<q8_k> activations(1 + m * blocks);
                auto w = std::span{storage}.subspan(1);
                auto x = std::span{activations}.subspan(1);
                for (auto& b : w) gen.fill(b);
                for (auto& a : x) gen.fill(a);
                std::vector<oracle::result> expected(m * rows);
                for (std::size_t i = 0; i < expected.size(); ++i) {
                    expected[i] = oracle::reference(w.data() + (i % rows) * blocks,
                                                    x.data() + (i / rows) * blocks, blocks);
                }
                for_kernels(m, [&](options opts) {
                    std::vector<float> guard(2 + m * rows, -1234567.0f);
                    auto out = std::span{guard}.subspan(1, m * rows);
                    check(gemv(w, x, out, opts) == status::ok);
                    check(guard.front() == -1234567 && guard.back() == -1234567);
                    for (std::size_t i = 0; i < expected.size(); ++i) {
                        check(std::abs(out[i] - expected[i].dot) <= 2e-6 * expected[i].l1);
                    }
                });
            }
        }
    }
}

double similarity(const float* y, const double* ref, std::size_t n) {
    double dot = 0, aa = 0, bb = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const double a = y[i], b = ref[i];
        dot += a * b;
        aa += a * a;
        bb += b * b;
    }
    return dot / std::sqrt(aa * bb);
}

template<class W>
void cosine(const char* name) {
    constexpr std::size_t rows = 65, blocks = 32;
    std::vector<W> w(rows * blocks);
    std::vector<q8_k> x(max_m * blocks);
    std::vector<float> fp32(x.size() * block_size);
    oracle::generator gen;
    for (auto& b : w) gen.fill(b);
    for (std::size_t b = 0; b < x.size(); ++b) gen.quantize(x[b], fp32.data() + b * block_size);

    double q8_ref[max_m * rows], fp_ref[max_m * rows];
    for (std::size_t j = 0; j < max_m; ++j) {
        const auto* a = x.data() + j * blocks;
        for (std::size_t r = 0; r < rows; ++r) {
            const auto* weights = w.data() + r * blocks;
            q8_ref[j * rows + r] = oracle::reference(weights, a, blocks).dot;
            fp_ref[j * rows + r] = oracle::reference(weights, a, blocks,
                                                       fp32.data() + j * blocks * block_size).dot;
        }
    }
    double min_q8 = 1, min_fp = 1;
    for (std::size_t m = 1; m <= max_m; ++m) {
        for_kernels(m, [&](options opts) {
            std::vector<float> out(m * rows);
            check(gemv(w, std::span{x}.first(m * blocks), out, opts) == status::ok);
            for (std::size_t i = 0; i < out.size(); i += rows) {
                const double q8 = similarity(out.data() + i, q8_ref + i, rows);
                const double fp = similarity(out.data() + i, fp_ref + i, rows);
                check(q8 >= 0.9995 && fp >= 0.9995);
                min_q8 = std::min(min_q8, q8);
                min_fp = std::min(min_fp, fp);
            }
        });
    }
    std::printf("%s minimum cosine  Q8_K %.15f  original FP32 %.12f\n", name, min_q8, min_fp);
}

template<class W>
void no_alloc() {
    W weights[9]{};
    q8_k x[3 * max_m]{};
    float out[3 * max_m]{};
    oracle::generator gen;
    for (auto& b : weights) gen.fill(b);
    for (auto& a : x) gen.fill(a);
    audit::active = true;
    const auto first = gemv(weights, std::span{x}.first(15), std::span{out}.first(15));
    audit::active = false;
    check(first == status::ok && audit::count == 0);
    for (std::size_t m = 1; m <= max_m; ++m) {
        for_kernels(m, [&](options opts) {
            audit::active = true;
            const auto result = gemv(weights, std::span{x}.first(3 * m),
                                     std::span{out}.first(3 * m), opts);
            audit::active = false;
            check(result == status::ok && audit::count == 0);
        });
    }
}

} // namespace

int main(int argc, char** argv) {
    const std::string_view name = argc == 2 ? argv[1] : "";
    if (name == "layout") layout();
    else if (name == "half") half();
    else if (name == "iq2_s") basis<iq2_s>();
    else if (name == "iq3_xxs") basis<iq3_xxs>();
    else if (name == "interoperability") interoperability();
    else if (name == "shapes") { shapes<iq2_s>(); shapes<iq3_xxs>(); }
    else if (name == "dispatch") dispatch();
    else if (name == "extrema") { extrema<iq2_s>(); extrema<iq3_xxs>(); }
    else if (name == "tails") { tails<iq2_s>(); tails<iq3_xxs>(); }
    else if (name == "cosine") { cosine<iq2_s>("IQ2_S"); cosine<iq3_xxs>("IQ3_XXS"); }
    else if (name == "no_alloc") { no_alloc<iq2_s>(); no_alloc<iq3_xxs>(); }
    else return EXIT_FAILURE;
    return EXIT_SUCCESS;
}
