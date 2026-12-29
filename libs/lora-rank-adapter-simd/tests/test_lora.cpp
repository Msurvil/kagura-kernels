// SPDX-License-Identifier: MIT
#include <lora_rank_adapter_simd/lora.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <string_view>
#include <vector>

namespace {
using namespace lora;
using std::size_t;
using Floats = std::vector<float>;
using Words = std::vector<std::uint16_t>;

constexpr size_t ranks[]{4, 8, 16, 32, 64};
constexpr size_t batches[]{1, 4, 8, 16};
constexpr WeightType types[]{WeightType::FP32, WeightType::FP16, WeightType::BF16};
constexpr Backend backends[]{Backend::Scalar, Backend::AVX2, Backend::Auto};

#define CHECK(condition) do { if (!(condition)) { \
    std::fprintf(stderr, "line %d: %s\n", __LINE__, #condition); std::abort(); \
} } while (false)

std::uint32_t state = 319;
float sample(bool exact) {
    state = 1664525u * state + 1013904223u;
    if (exact) return (static_cast<float>((state >> 16) % 9) - 4.0f) * 0.125f;
    return static_cast<float>(state >> 8) * 0x1p-24f - 0.5f;
}

Floats values(size_t n, bool exact) {
    Floats data(n);
    for (auto& v : data) v = sample(exact);
    return data;
}

// Keep a separate FP32 copy of the numbers actually encoded in the view.
// Test generation truncates significands, so no library conversion is reused.
struct Matrix {
    WeightType type;
    Floats data;
    Words bits;

    Matrix(WeightType format, size_t n, bool exact) : type(format), data(values(n, exact)) {
        if (type == WeightType::FP32) return;
        for (auto& v : data) {
            auto raw = std::bit_cast<std::uint32_t>(v);
            if (type == WeightType::BF16) {
                bits.push_back(static_cast<std::uint16_t>(raw >> 16));
                raw &= 0xffff0000u;
            } else if (std::abs(v) < 0x1p-14f) {
                bits.push_back(0);
                raw = 0;
            } else {
                const auto sign = (raw >> 16) & 0x8000u;
                const auto magnitude = ((raw & 0x7fffffffu) >> 13) - (112u << 10);
                bits.push_back(static_cast<std::uint16_t>(sign | magnitude));
                raw &= 0xffffe000u;
            }
            v = std::bit_cast<float>(raw);
        }
    }

    Weights view() const {
        if (type == WeightType::FP32) return Weights::fp32(data);
        return type == WeightType::FP16 ? Weights::fp16(bits) : Weights::bf16(bits);
    }
};

struct Model {
    size_t in, out, rank;
    float alpha;
    Matrix a, b;
    Model(size_t input, size_t output, size_t r, WeightType type, bool exact)
        : in(input), out(output), rank(r), alpha(exact ? -2.0f : 3.7f),
          a(type, in * r, exact), b(type, out * r, exact) {}
    LoraAdapterView view() const { return {in, out, rank, alpha, a.view(), b.view()}; }

    // Form the dense update in FP64 before multiplying by the input.
    std::vector<double> dense() const {
        std::vector<double> d(out * in);
        for (size_t i = 0; i < out; ++i)
            for (size_t j = 0; j < in; ++j)
                for (size_t k = 0; k < rank; ++k)
                    d[i * in + j] += static_cast<double>(b.data[i * rank + k]) * a.data[k * in + j];
        return d;
    }

    void reference(const std::vector<double>& d, const float* x, double* y) const {
        for (size_t i = 0; i < out; ++i) {
            double sum = 0;
            for (size_t j = 0; j < in; ++j) sum += d[i * in + j] * x[j];
            y[i] += (static_cast<double>(alpha) / static_cast<double>(rank)) * sum;
        }
    }
};

void compare(float actual, double expected, bool exact) {
    const double tolerance = exact ? 0.0 : 2.0e-5 * (1 + std::abs(expected));
    if (!(std::abs(actual - expected) <= tolerance)) {
        std::fprintf(stderr, "got %.9g, expected %.16g, tolerance %.4g\n",
                     actual, expected, tolerance);
        std::abort();
    }
}

void single_case(size_t in, size_t out, size_t rank, WeightType type, size_t m, bool exact) {
    const Model model(in, out, rank, type, exact);
    const auto x = values(m * in, exact);
    const auto initial = values(m * out, exact);
    std::vector<double> expected(initial.begin(), initial.end());
    const auto d = model.dense();
    for (size_t t = 0; t < m; ++t)
        model.reference(d, x.data() + t * in, expected.data() + t * out);
    Floats scalar;
    for (const auto backend : backends) {
        if (!backend_available(backend)) continue;
        auto y = initial;
        Floats scratch(m * rank, std::numeric_limits<float>::quiet_NaN());
        CHECK(lora_apply_single(model.view(), m, x, y, scratch, backend) == Status::Ok);
        if (backend == Backend::Scalar) scalar = y;
        for (size_t i = 0; i < y.size(); ++i) {
            compare(y[i], expected[i], exact);
            compare(y[i], scalar[i], exact);
        }
    }
}

void single_cases(bool exact) {
    for (auto rank : ranks)
        for (auto type : types)
            for (auto m : batches)
                single_case(exact ? 39 : 137, 17, rank, type, m, exact);
    if (!exact) {
        for (auto type : types) {
            for (size_t in = 1; in <= 33; ++in) single_case(in, 3, 4, type, 3, false);
            single_case(4096, 5, 32, type, 8, false);
        }
    }
}

void mixed_case(size_t rank, size_t format, size_t m, bool exact) {
    constexpr size_t in = 53, out = 11;
    Model models[]{
        {in, out, 4, types[(format + 2) % 3], exact},
        {in, out, rank, types[format], exact},
        {in, out, 64, types[(format + 1) % 3], exact}
    };
    models[0].alpha = 1.0f;
    models[2].alpha = exact ? -4.0f : -2.5f;
    const LoraAdapterView adapters[]{models[0].view(), models[1].view(), models[2].view(), {}};
    constexpr std::int32_t map[]{1,-1,1,0,2,0,2,0,1,-1,0,1,1,2,1,0};
    const std::span<const std::int32_t> ids(map, m);
    const auto x = values(m * in, exact);
    auto initial = values(m * out, exact);
    if (m > 1) initial[out] = -0.0f;
    std::vector<double> expected(initial.begin(), initial.end());
    size_t max_rank = 0;
    for (std::int32_t id = 0; id < 3; ++id) {
        const auto& model = models[id];
        const auto d = model.dense();
        for (size_t t = 0; t < m; ++t) {
            if (ids[t] != id) continue;
            max_rank = std::max(max_rank, model.rank);
            model.reference(d, x.data() + t * in, expected.data() + t * out);
        }
    }

    Floats scalar;
    for (const auto backend : backends) {
        if (!backend_available(backend)) continue;
        auto y = initial;
        Floats scratch(m * max_rank, std::numeric_limits<float>::quiet_NaN());
        std::vector<size_t> grouping(std::size(adapters) + m);
        CHECK(lora_apply_batched_heterogeneous(adapters, ids, x, y, scratch, grouping, backend)
              == Status::Ok);
        if (backend == Backend::Scalar) scalar = y;
        for (size_t i = 0; i < y.size(); ++i) {
            compare(y[i], expected[i], exact);
            compare(y[i], scalar[i], exact);
            if (ids[i / out] == -1)
                CHECK(std::bit_cast<std::uint32_t>(y[i]) == std::bit_cast<std::uint32_t>(initial[i]));
        }
    }
}

void heterogeneous() {
    for (auto rank : ranks)
        for (size_t f = 0; f < 3; ++f)
            for (auto m : batches)
                for (const bool exact : {true, false}) mixed_case(rank, f, m, exact);
}

void validation() {
    constexpr auto huge = std::numeric_limits<size_t>::max();
    const Model model(9, 7, 8, WeightType::FP32, true);
    const auto view = model.view();
    const Floats x(18, 1.0f);
    Floats y(14, 2.0f), tmp(16);
    const auto original = y;
    std::array<size_t, 4> grouping{};
    auto reject = [&](LoraAdapterView bad) {
        CHECK(!bad.valid());
        CHECK(lora_apply_single(bad, 2, x, y, tmp) == Status::InvalidAdapter);
        CHECK(y == original);
    };
    CHECK(view.valid() && view.scale() == -0.25f);
    reject({});
    for (const size_t v : std::array<size_t, 3>{0, 128, huge}) {
        auto bad = view;
        bad.in_dim = v;
        reject(bad);
        bad = view;
        bad.out_dim = v;
        reject(bad);
        bad = view;
        bad.rank = v;
        reject(bad);
    }
    auto bad = view;
    bad.rank = 3;
    reject(bad);
    bad = view;
    bad.alpha = std::numeric_limits<float>::quiet_NaN();
    reject(bad);
    bad.alpha = std::numeric_limits<float>::infinity();
    reject(bad);
    bad = view;
    bad.a = Weights::fp32(std::span(model.a.data).first(71));
    reject(bad);
    bad = view;
    bad.b = Weights::fp32(std::span(model.b.data).first(55));
    reject(bad);
    Words bits(56);
    bad.b = Weights::fp16(bits);
    reject(bad);

    CHECK(lora_apply_single(view, 0, {}, {}, {}) == Status::Ok);
    CHECK(lora_apply_single(view, huge, x, y, tmp) == Status::BufferTooSmall);
    CHECK(lora_apply_single(view, 2, std::span(x).first(17), y, tmp) == Status::BufferTooSmall);
    CHECK(lora_apply_single(view, 2, x, std::span(y).first(13), tmp) == Status::BufferTooSmall);
    CHECK(lora_apply_single(view, 2, x, y, std::span(tmp).first(15)) == Status::BufferTooSmall);
    CHECK(backend_available(Backend::Auto) && backend_available(Backend::Scalar));
    CHECK(best_backend() == (backend_available(Backend::AVX2) ? Backend::AVX2 : Backend::Scalar));
    CHECK(lora_apply_single(view, 2, x, y, tmp, static_cast<Backend>(99)) == Status::UnsupportedBackend);
    if (!backend_available(Backend::AVX2))
        CHECK(lora_apply_single(view, 2, x, y, tmp, Backend::AVX2) == Status::UnsupportedBackend);

    LoraAdapterView views[]{view, {}};
    std::int32_t ids[]{0, 1};
    const auto batch = [&] { return lora_apply_batched_heterogeneous(views, ids, x, y, tmp, grouping); };
    CHECK(batch() == Status::InvalidAdapter);
    views[1] = view;
    --views[1].in_dim;
    CHECK(batch() == Status::DimensionMismatch);
    views[1] = view;
    --views[1].out_dim;
    CHECK(batch() == Status::DimensionMismatch);
    views[1] = view;
    CHECK(lora_apply_batched_heterogeneous(views, ids, std::span(x).first(17), y, tmp, grouping)
          == Status::BufferTooSmall);
    CHECK(lora_apply_batched_heterogeneous(views, ids, x, std::span(y).first(13), tmp, grouping)
          == Status::BufferTooSmall);
    CHECK(lora_apply_batched_heterogeneous(views, ids, x, y, tmp, std::span(grouping).first(3))
          == Status::BufferTooSmall);
    CHECK(lora_apply_batched_heterogeneous(views, ids, x, y, std::span(tmp).first(15), grouping)
          == Status::BufferTooSmall);
    ids[1] = 2;
    CHECK(batch() == Status::InvalidAdapterId);
    ids[1] = -2;
    CHECK(batch() == Status::InvalidAdapterId);
    ids[0] = ids[1] = -1;
    CHECK(lora_apply_batched_heterogeneous({}, ids, {}, y, {}, {}) == Status::Ok);
    CHECK(lora_apply_batched_heterogeneous({}, {}, {}, {}, {}, {}) == Status::Ok);
    CHECK(y == original);
}

double unpack(unsigned bits, unsigned fraction_bits, int bias) {
    const auto mask = (1u << fraction_bits) - 1;
    const int exp = static_cast<int>((bits & 0x7fffu) >> fraction_bits);
    const double fraction = std::ldexp(static_cast<double>(bits & mask), -static_cast<int>(fraction_bits));
    if (exp == 2 * bias + 1 && fraction != 0.0) return std::numeric_limits<double>::quiet_NaN();
    const double magnitude = exp == 2 * bias + 1 ? std::numeric_limits<double>::infinity()
                             : exp == 0 ? std::ldexp(fraction, 1 - bias)
                                        : std::ldexp(1 + fraction, exp - bias);
    return bits & 0x8000u ? -magnitude : magnitude;
}

void storage() {
    // Exhaust every 16-bit pattern, including subnormals, infinities and NaNs.
    constexpr size_t n = 65536;
    const float x[]{1};
    Floats scratch(4);
    for (bool half : {true, false}) {
        const auto wrap = half ? Weights::fp16 : Weights::bf16;
        Words a(4), b(4 * n);
        a[0] = half ? 0x3c00 : 0x3f80;
        for (size_t i = 0; i < n; ++i) b[4 * i] = static_cast<std::uint16_t>(i);
        const LoraAdapterView view{1, n, 4, 4, wrap(a), wrap(b)};
        for (auto backend : backends) {
            if (!backend_available(backend)) continue;
            Floats y(n);
            CHECK(lora_apply_single(view, 1, x, y, scratch, backend) == Status::Ok);
            for (unsigned i = 0; i < n; ++i) {
                const double expected = half ? unpack(i, 10, 15) : unpack(i, 7, 127);
                CHECK(std::isnan(expected) ? std::isnan(y[i]) : y[i] == expected);
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::string_view name(argv[1]);
    std::printf("auto backend = %s\n", best_backend() == Backend::AVX2 ? "AVX2" : "Scalar");
    if (name == "dense") single_cases(true);
    else if (name == "parity") single_cases(false);
    else if (name == "heterogeneous") heterogeneous();
    else if (name == "validation") validation();
    else if (name == "storage") storage();
    else return 2;
}
