#include "simd_cosine.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <string_view>
#include <vector>

namespace {
using namespace simd_cosine;
using std::size_t;
using std::int8_t;

#define CHECK(condition) do { if (!(condition)) { \
    std::fprintf(stderr, "Line %d failed: %s\n", __LINE__, #condition); \
    std::exit(EXIT_FAILURE); \
} } while (false)

constexpr Backend scalar = Backend::Scalar;
constexpr Backend avx2 = Backend::AVX2;
constexpr size_t dims[] = {1, 7, 8, 15, 16, 17, 31, 128, 384, 768, 1024, 1536, 4096};

bool same(float a, float b) {
    return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
}

std::vector<float> random_values(size_t count, unsigned seed) {
    std::mt19937 rng(seed);
    std::vector<float> values(count);
    for (auto& x : values) {
        x = static_cast<float>(static_cast<int>(rng() % 4097) - 2048) / 512.0f;
    }
    return values;
}

void dispatch() {
    CHECK(resolve_backend(scalar) == scalar);
    CHECK(resolve_backend() == resolve_backend(avx2));
    CHECK(resolve_backend() == scalar || resolve_backend() == avx2);
    std::printf("Runtime backend = %s\n", resolve_backend() == avx2 ? "AVX2 + FMA" : "Scalar");
    l2_normalize_rows_f32(nullptr, 0, 128);
    l2_normalize_rows_f32(nullptr, 3, 0);
    quantize_embeddings_i8(nullptr, 0, 17, nullptr, nullptr);
    quantize_embeddings_i8(nullptr, 1, 0, nullptr, nullptr);
    for (size_t empty = 0; empty < 4; ++empty) {
        size_t args[] = {5, 2, 17, 3};
        args[empty] = 0;
        const auto [n, q, d, k] = args;
        CHECK(topk_cosine_search_f32(nullptr, nullptr, n, q, d, k, nullptr) == 0);
        CHECK(topk_cosine_search_i8(nullptr, nullptr, nullptr, nullptr,
                                    n, q, d, k, nullptr) == 0);
    }
}

void normalization() {
    constexpr size_t rows = 9;
    for (size_t d : dims) {
        auto original = random_values(rows * d, 123);
        std::fill_n(original.begin(), d, 0.0f);
        std::fill_n(original.data() + d, d, std::numeric_limits<float>::max());
        std::fill_n(original.data() + 2 * d, d, std::numeric_limits<float>::denorm_min());
        auto a = original;
        auto b = original;
        l2_normalize_rows_f32(a.data(), rows, d, scalar);
        l2_normalize_rows_f32(b.data(), rows, d, avx2);
        for (size_t r = 0; r < rows; ++r) {
            double norm2 = 0.0;
            double input2 = 0.0;
            for (size_t i = r * d; i < (r + 1) * d; ++i) {
                CHECK(same(a[i], b[i]));
                norm2 += static_cast<double>(a[i]) * a[i];
                input2 += static_cast<double>(original[i]) * original[i];
            }
            CHECK(std::abs(norm2 - (input2 > 0.0 ? 1.0 : 0.0)) < 2e-7);
            for (size_t i = r * d; i < (r + 1) * d; ++i) {
                const double expected = input2 > 0.0 ? original[i] / std::sqrt(input2) : 0.0;
                CHECK(std::abs(a[i] - expected) < 1e-7);
            }
        }
    }
}

void quantization() {
    for (size_t d : dims) {
        constexpr size_t rows = 8;
        auto data = random_values(d * rows, 321);
        std::fill_n(data.begin(), d, 0.0f);
        std::fill_n(data.data() + d, d, -std::numeric_limits<float>::denorm_min() * 190.0f);
        std::fill_n(data.data() + 2 * d, d, std::numeric_limits<float>::max());
        std::fill_n(data.data() + 3 * d, d, std::numeric_limits<float>::denorm_min());
        std::vector<int8_t> a(data.size(), 1), b(data.size(), -1);
        float sa[rows]{}, sb[rows]{};
        quantize_embeddings_i8(data.data(), rows, d, a.data(), sa, scalar);
        quantize_embeddings_i8(data.data(), rows, d, b.data(), sb, avx2);
        CHECK(a == b);
        for (size_t r = 0; r < rows; ++r) {
            CHECK(same(sa[r], sb[r]));
            float peak = 0.0f;
            for (size_t i = r * d; i < (r + 1) * d; ++i) {
                peak = std::max(peak, std::abs(data[i]));
            }
            CHECK(sa[r] == (r == 3 ? std::numeric_limits<float>::denorm_min() : peak / 127.0f));
            for (size_t i = r * d; i < (r + 1) * d; ++i) {
                CHECK(a[i] >= -127);
                if (peak == 0.0f) {
                    CHECK(a[i] == 0);
                } else if (std::isnormal(sa[r])) {
                    const double err = std::abs(static_cast<double>(a[i]) * sa[r] - data[i]);
                    CHECK(err <= 0.50001 * sa[r]);
                } else {
                    CHECK(a[i] == (r == 3 ? 1 : -127));
                }
            }
        }
    }
    const float input[] = {-127, -2.5f, -1.5f, -0.5f, 0.5f, 1.5f, 2.5f, 127, 3.5f};
    const int8_t expected[] = {-127, -2, -2, 0, 0, 2, 2, 127, 4};
    for (Backend mode : {scalar, avx2}) {
        int8_t codes[9]{};
        float scale = 0;
        quantize_embeddings_i8(input, 1, 9, codes, &scale, mode);
        CHECK(scale == 1.0f && std::equal(codes, codes + 9, expected));
    }
}

struct Quantized {
    std::vector<int8_t> codes;
    std::vector<float> scales;
    Quantized(const std::vector<float>& data, size_t d)
        : codes(data.size()), scales(data.size() / d) {
        quantize_embeddings_i8(data.data(), scales.size(), d, codes.data(), scales.data());
    }
};

// Independent reference: form every score in row order and sort all n entries.
template <class Score>
std::vector<Neighbor> reference(size_t n, size_t q, Score score) {
    std::vector<Neighbor> all(n * q);
    for (size_t r = 0; r < q; ++r) {
        Neighbor* row = all.data() + r * n;
        for (size_t id = 0; id < n; ++id) {
            row[id] = {id, static_cast<float>(score(r, id))};
        }
        std::sort(row, row + n, [](Neighbor a, Neighbor b) {
            return a.score == b.score ? a.id < b.id : a.score > b.score;
        });
    }
    return all;
}

template <class Run>
void check_topk(const std::vector<Neighbor>& expected, size_t n, size_t q, Run run) {
    for (size_t k : {size_t{1}, size_t{4}, size_t{10}, n, n + 7}) {
        const size_t width = std::min(n, k);
        std::vector<Neighbor> a(q * width), b(q * width);
        CHECK(run(a.data(), k, scalar) == width);
        CHECK(run(b.data(), k, avx2) == width);
        for (size_t i = 0; i < q * width; ++i) {
            const Neighbor ref = expected[(i / width) * n + i % width];
            CHECK(a[i].id == ref.id && a[i].score == ref.score);
            CHECK(a[i].id == b[i].id && same(a[i].score, b[i].score));
        }
    }
}

void search() {
    constexpr size_t n = 23;
    for (size_t d : dims) {
        auto db = random_values(n * d, 101);
        auto queries = random_values(7 * d, 202);
        std::fill_n(db.begin(), d, 0.0f);
        std::fill_n(queries.begin(), d, 0.0f);
        // More identical best rows than fit in k=4, including late arrivals.
        for (size_t id = 2; id < n; id += 3) {
            std::copy_n(queries.data() + d, d, db.data() + id * d);
        }
        l2_normalize_rows_f32(db.data(), n, d);
        l2_normalize_rows_f32(queries.data(), 7, d);
        const Quantized db8(db, d), q8(queries, d);
        const auto fp = reference(n, 7, [&](size_t r, size_t id) {
            double sum = 0.0;
            for (size_t i = 0; i < d; ++i) {
                sum += static_cast<double>(db[id * d + i]) * queries[r * d + i];
            }
            return sum;
        });
        const auto ip = reference(n, 7, [&](size_t r, size_t id) {
            std::int64_t sum = 0;
            for (size_t i = 0; i < d; ++i) {
                sum += db8.codes[id * d + i] * q8.codes[r * d + i];
            }
            return static_cast<double>(sum) * (static_cast<double>(db8.scales[id]) * q8.scales[r]);
        });
        for (size_t q = 4; q <= 7; ++q) {
            check_topk(fp, n, q, [&](Neighbor* out, size_t k, Backend mode) {
                return topk_cosine_search_f32(db.data(), queries.data(), n, q, d, k, out, mode);
            });
            check_topk(ip, n, q, [&](Neighbor* out, size_t k, Backend mode) {
                return topk_cosine_search_i8(db8.codes.data(), db8.scales.data(), q8.codes.data(),
                                              q8.scales.data(), n, q, d, k, out, mode);
            });
        }
    }
    const float negative[] = {-5.0f, -2.0f, -2.0f}, query = 3.0f;
    constexpr size_t wide = 150003;
    const std::vector<int8_t> extreme(wide, -128);
    const float scale = 1.0f;
    for (Backend mode : {scalar, avx2}) {
        Neighbor best{};
        CHECK(topk_cosine_search_f32(negative, &query, 3, 1, 1, 1, &best, mode) == 1);
        CHECK(best.id == 1 && best.score == -6.0f);
        CHECK(topk_cosine_search_i8(extreme.data(), &scale, extreme.data(), &scale,
                                     1, 1, wide, 1, &best, mode) == 1);
        CHECK(best.id == 0 && best.score == static_cast<float>(wide * 16384));
    }
}

void recall() {
    constexpr size_t n = 2048, q = 512, d = 384, k = 10;
    std::mt19937 rng(42);
    std::vector<float> db(n * d), queries(q * d);
    // Polar Gaussian transform with a fixed draw order across standard libraries.
    const auto uniform = [&] { return static_cast<double>(rng()) / 2147483648.0 - 1.0; };
    for (auto* table : {&db, &queries}) {
        for (size_t i = 0; i < table->size();) {
            const double x = uniform(), y = uniform();
            const double s = x * x + y * y;
            if (s >= 1.0 || s == 0.0) continue;
            const double factor = std::sqrt(-2.0 * std::log(s) / s);
            (*table)[i++] = static_cast<float>(x * factor);
            (*table)[i++] = static_cast<float>(y * factor);
        }
    }
    l2_normalize_rows_f32(db.data(), n, d);
    l2_normalize_rows_f32(queries.data(), q, d);
    const Quantized db8(db, d), q8(queries, d);
    std::vector<Neighbor> a(q * k), b(q * k);
    CHECK(topk_cosine_search_f32(db.data(), queries.data(), n, q, d, k, a.data()) == k);
    CHECK(topk_cosine_search_i8(db8.codes.data(), db8.scales.data(), q8.codes.data(),
                                 q8.scales.data(), n, q, d, k, b.data()) == k);
    size_t hits = 0;
    for (size_t r = 0; r < q; ++r) {
        for (size_t i = 0; i < k; ++i) {
            for (size_t j = 0; j < k; ++j) {
                if (a[r * k + i].id == b[r * k + j].id) {
                    ++hits;
                    break;
                }
            }
        }
    }
    std::printf("INT8 recall@10 = %zu/%zu (%.3f%%)\n", hits, q * k,
                100.0 * static_cast<double>(hits) / (q * k));
    CHECK(hits * 100 >= 98 * q * k);
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return EXIT_FAILURE;
    const std::string_view name(argv[1]);
    if (name == "dispatch") dispatch();
    else if (name == "normalization") normalization();
    else if (name == "quantization") quantization();
    else if (name == "search") search();
    else if (name == "recall") recall();
    else return EXIT_FAILURE;
}
